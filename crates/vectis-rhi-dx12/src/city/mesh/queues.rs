//! One reusable scratch list on the direct queue. Instance streams own their
//! input batches until the final draw, so depth and diagnostics can use the
//! same source while reclassifying against current-frame Hi-Z.
use super::*;

const LIMIT: u64 = 65535;
const ROW: u64 = 512;
const TILE: u32 = 16;
const POOL_PER_TILE: u64 = 128;

#[derive(Default, Clone, Copy)]
pub(in crate::city) struct Capacity {
    clusters: u64,
    batches: u64,
}

impl Capacity {
    pub(in crate::city) fn from_counts(counts: impl Iterator<Item = u64>) -> Self {
        counts.fold(Self::default(), |mut sum, n| {
            sum.clusters += n;
            sum.batches += n.div_ceil(32);
            sum
        })
    }

    pub(in crate::city) fn from_limits(clusters: u64, batches: u64) -> Self {
        Self { clusters, batches }
    }

    fn required(s: &Storage) -> Self {
        if s.packed_lod.is_some() {
            return s.packed_capacity;
        }
        Self::from_counts(s.records.values().map(|(_, inst)| {
            inst.draws
                .iter()
                .map(|draw| {
                    let key = draw.reserved as usize;
                    let pages = s.library.mesh_pages.get(key).map_or(0, Vec::len);
                    let sparse = s.library.cluster_pages.get(key).map_or(0, Vec::len);
                    pages.max(sparse) as u64 * 16
                })
                .max()
                .unwrap_or(0)
        }))
    }
    fn covers(self, required: Self) -> bool {
        self.clusters >= required.clusters && self.batches >= required.batches
    }
    fn packets(self) -> Result<u32> {
        ensure!(
            self.batches <= ROW * 65535 && self.clusters <= (u32::MAX as u64 - 16) / 8,
            "cluster queue exceeds DX12 address or dispatch limits"
        );
        Ok(self.clusters.div_ceil(LIMIT).max(1) as u32)
    }
}

pub(in crate::city) struct Queues {
    capacity: Capacity,
    revision: Cell<u64>,
    hardware: ID3D12Resource,
    args: ID3D12Resource,
    tiles: Option<ID3D12Resource>,
    packets: u32,
}

impl Queues {
    pub(in crate::city) fn new(
        d: &ID3D12Device,
        s: &Storage,
        v: &View,
        hybrid: bool,
    ) -> Result<Self> {
        let mut capacity = Capacity::required(s);
        if s.packed_lod.is_none() {
            // Allow streaming to grow within the same allocation without a flush.
            capacity.clusters = capacity.clusters.max(8192).next_power_of_two();
            capacity.batches = capacity.batches.max(1024).next_power_of_two();
        }
        let packets = capacity.packets()?;
        let tiles = if hybrid {
            let n = u64::from(v.width.div_ceil(TILE)) * u64::from(v.height.div_ceil(TILE));
            // One count/cursor per tile, plus a shared pool of (tile, triangle ID).
            let pool = (n * POOL_PER_TILE).min(1 << 24).min(capacity.clusters);
            let bytes = n * 4 + pool * 8;
            ensure!(
                n <= u64::from(u32::MAX) / POOL_PER_TILE && bytes <= u32::MAX as u64,
                "tile queue too large"
            );
            Some(uav(d, bytes, "mesh.tile_bins")?)
        } else {
            None
        };
        Ok(Self {
            capacity,
            revision: Cell::new(s.active_revision),
            hardware: uav(d, 16 + 8 * capacity.clusters, "mesh.hardware")?,
            args: uav(
                d,
                4 + u64::from(packets) * u64::from(ARG_STRIDE),
                "mesh.indirect",
            )?,
            tiles,
            packets,
        })
    }

    pub(in crate::city) fn matches(&self, s: &Storage) -> bool {
        if self.revision.get() != s.active_revision {
            if !self.capacity.covers(Capacity::required(s)) {
                return false;
            }
            self.revision.set(s.active_revision);
        }
        true
    }

    pub(in crate::city) fn job_bytes(&self) -> u64 {
        4 + 12 * self.capacity.batches
    }

    fn indirect_compute(
        &self,
        list: &ID3D12GraphicsCommandList,
        mesh: &MeshPipelines,
        kernel: &ID3D12PipelineState,
        offset: u64,
    ) {
        record_transition(
            list,
            &self.args,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
        );
        unsafe {
            list.SetPipelineState(kernel);
            list.ExecuteIndirect(&mesh.compute_dispatch, 1, &self.args, offset, None, 0);
        }
        record_transition(
            list,
            &self.args,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        );
    }

    pub(super) fn run(
        &self,
        list: &ID3D12GraphicsCommandList,
        mesh: &MeshPipelines,
        classifier: &ID3D12PipelineState,
        draw: &ID3D12PipelineState,
        hybrid: Option<&visibility::TileShaders>,
        t: &Targets,
    ) -> Result<()> {
        let rw = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let common = D3D12_RESOURCE_STATE_COMMON;
        let bins = hybrid
            .map(|_| self.tiles.as_ref().context("missing software tile bins"))
            .transpose()?;
        record_transition(list, &self.hardware, common, rw);
        record_transition(list, &self.args, common, rw);
        unsafe {
            list.SetComputeRoot32BitConstant(0, self.capacity.clusters as u32, 1);
            list.SetComputeRootUnorderedAccessView(24, addr(&self.hardware));
            list.SetGraphicsRootUnorderedAccessView(24, addr(&self.hardware));
            list.SetComputeRootUnorderedAccessView(25, addr(&self.args));
            list.SetPipelineState(&mesh.begin);
            list.Dispatch(1, 1, 1);
            if let (Some(h), Some(b)) = (hybrid, bins) {
                record_transition(list, b, common, rw);
                list.SetComputeRootUnorderedAccessView(26, addr(b));
                list.SetPipelineState(&h.clear);
                list.Dispatch(t.width.div_ceil(TILE * 8), t.height.div_ceil(TILE * 8), 1);
                order_uav(list, b);
            }
            order_uav(list, &self.hardware);
            self.indirect_compute(list, mesh, classifier, 0);
            order_uav(list, &self.hardware);
            if let (Some(h), Some(b)) = (hybrid, bins) {
                order_uav(list, b);
                list.SetPipelineState(&h.prepare);
                list.Dispatch(t.width.div_ceil(TILE * 8), t.height.div_ceil(TILE * 8), 1);
                order_uav(list, b);
                order_uav(list, &self.hardware);
                self.indirect_compute(list, mesh, &h.scatter, 0);
                order_uav(list, b);
                self.indirect_compute(list, mesh, &h.raster, 12);
                record_transition(list, b, rw, common);
            }
            list.SetComputeRoot32BitConstant(0, self.packets, 0);
            list.SetPipelineState(&mesh.prepare_mesh);
            list.Dispatch(1, 1, 1);
            record_transition(list, &self.args, rw, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
            list.SetPipelineState(draw);
            list.ExecuteIndirect(&mesh.dispatch, self.packets, &self.args, 4, &self.args, 0);
            record_transition(
                list,
                &self.args,
                D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
                common,
            );
            record_transition(list, &self.hardware, rw, common);
        }
        Ok(())
    }
}

pub(in crate::city) fn compute_signature(d: &ID3D12Device) -> Result<ID3D12CommandSignature> {
    let arg = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH,
        ..Default::default()
    };
    let mut sig = None;
    unsafe {
        d.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: 12,
                NumArgumentDescs: 1,
                pArgumentDescs: &arg,
                NodeMask: 0,
            },
            None,
            &mut sig,
        )?;
    }
    sig.context("missing compute dispatch signature")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cluster_limits_round_each_draw_and_split_dispatches() {
        let q = Capacity::from_counts([1, 0, 31, 33, 64].into_iter());
        assert_eq!((q.batches, q.clusters), (6, 129));
        for (count, packets) in [(0, 1), (LIMIT, 1), (LIMIT + 1, 2)] {
            assert_eq!(
                Capacity::from_counts([count].into_iter())
                    .packets()
                    .unwrap(),
                packets
            );
        }
        assert!(Capacity {
            clusters: 1,
            batches: ROW * 65535 + 1
        }
        .packets()
        .is_err());
        assert!(Capacity {
            clusters: 1 << 29,
            batches: 1
        }
        .packets()
        .is_err());
    }
}
