//! The indexed city already has its vertex buffer. Keep roots and the complete
//! error tree there, and stream only 64 KiB pages of refinement records. Each
//! page has a stable descriptor. Frame slots pin the cut and its pages until
//! the graphics fence completes, including across camera cuts.
use super::*;
use serde::Deserialize;
use std::{cmp::Reverse, fs::File, os::windows::fs::FileExt};

const SLOTS: u32 = 3;
const LIVE_BATCH: usize = 32;

#[derive(Deserialize)]
struct Detail {
    error: f32,
    end: u32,
}
#[derive(Deserialize)]
struct Mesh {
    key: usize,
    roots: u32,
    first_page: usize,
    sphere_radius: f32,
    pages: Vec<Detail>,
}

impl Mesh {
    // An incomplete replacement group cannot be drawn. Nodes sharing a
    // transition have the same parent error. Use an inclusive floor even
    // when such a group straddles two or more consecutive pages.
    fn limit(&self, loaded: usize) -> [u32; 2] {
        let count = if loaded == 0 {
            self.roots
        } else {
            self.pages[loaded - 1].end
        };
        let floor = self.pages.get(loaded).map_or(0., |p| p.error);
        [count, floor.to_bits()]
    }
}
#[derive(Deserialize)]
struct Directory {
    meshes: Vec<Mesh>,
}

pub(in crate::city) struct Index {
    base: u32,
    file: File,
    total: usize,
    meshes: Vec<Mesh>,
    keys: Vec<usize>,
    instances: Vec<Instance>,
}

impl Index {
    pub(in crate::city) fn open(path: &Path, base: u32) -> Result<Self> {
        let file = File::open(path.with_extension("vg-pages"))?;
        let bytes = file.metadata()?.len();
        ensure!(
            bytes.is_multiple_of(PAGE_BYTES) && bytes <= 1 << 33,
            "bad packed page file"
        );
        let total = (bytes / PAGE_BYTES) as usize;
        ensure!(
            base + SLOTS + total as u32 <= 1_000_000,
            "packed page descriptor limit exceeded"
        );
        let directory: Directory =
            serde_json::from_slice(&std::fs::read(path.with_extension("vg-json"))?)?;
        Ok(Self {
            base,
            file,
            total,
            meshes: directory.meshes,
            keys: vec![],
            instances: vec![],
        })
    }
    pub(in crate::city) fn descriptors(&self) -> u32 {
        SLOTS + self.total as u32
    }
    pub(in crate::city) fn validate(
        &mut self,
        rows: &[[u32; 2]],
        instances: &[Instance],
    ) -> Result<()> {
        let mut next = 0;
        self.keys = vec![usize::MAX; rows.len()];
        for (i, m) in self.meshes.iter().enumerate() {
            ensure!(
                m.key < rows.len()
                    && self.keys[m.key] == usize::MAX
                    && m.first_page == next
                    && m.roots > 0
                    && m.sphere_radius.is_finite()
                    && m.sphere_radius >= 0.,
                "bad packed page mesh"
            );
            self.keys[m.key] = i;
            let mut count = m.roots;
            let mut error = f32::INFINITY;
            for p in &m.pages {
                ensure!(
                    p.end > count && p.error > 0. && p.error.is_finite() && p.error <= error,
                    "invalid refinement order for mesh {}",
                    m.key
                );
                count = p.end;
                error = p.error;
            }
            ensure!(
                count == rows[m.key][1],
                "uncovered packed clusters for mesh {}",
                m.key
            );
            next += m.pages.len();
        }
        ensure!(next == self.total, "packed page count mismatch");
        for i in instances {
            let key = i.draws[0].reserved as usize;
            ensure!(
                key < self.keys.len() && self.keys[key] != usize::MAX,
                "missing packed mesh"
            );
            if !self.meshes[self.keys[key]].pages.is_empty() {
                self.instances.push(*i);
            }
        }
        eprintln!(
            "[core VG] {} meshes, {} refinement pages, {} adaptive instances",
            self.meshes.len(),
            self.total,
            self.instances.len()
        );
        Ok(())
    }

    // The CPU only computes a conservative upper bound for the shared mesh.
    // Per-instance parent/child and Hi-Z decisions are still made by the GPU.
    fn plan(&self, v: &View, origins: &[[f32; 4]], capacity: usize) -> Result<Plan> {
        let f = v.validate()?;
        let mut scales = vec![0f32; self.meshes.len()];
        for inst in &self.instances {
            let origin = origins[inst.chunk as usize];
            let center = std::array::from_fn(|i| origin[i] + inst.center[i]);
            if f.classify(center, inst.extent, false).is_none() {
                continue;
            }
            let i = self.keys[inst.draws[0].reserved as usize];
            let scale = inst.scale.into_iter().map(f32::abs).fold(0., f32::max);
            let depth = if f.lod[3] == 1. {
                let pos = std::array::from_fn(|k| origin[k] + inst.position[k]);
                vectis_math::camera::dot3(f.planes[4], pos) - self.meshes[i].sphere_radius * scale
            } else {
                1.
            };
            let pixels = if depth <= f.lod[2] || v.cluster_lod_error == 0. {
                f32::INFINITY
            } else {
                0.5001 * f.lod[0] * scale / depth
            };
            scales[i] = scales[i].max(pixels);
        }
        let mut ranks = Vec::with_capacity(self.total);
        for (m, scale) in self.meshes.iter().zip(scales) {
            if scale == 0. {
                continue;
            }
            for (j, p) in m.pages.iter().enumerate() {
                let error = p.error * scale;
                if error <= v.cluster_lod_error {
                    break;
                }
                ranks.push((Reverse(error.to_bits()), m.first_page + j));
            }
        }
        let requested = ranks.len();
        ensure!(
            v.cluster_lod_error > 0. || requested <= capacity,
            "0 px requires {} MiB of visible detail, increase --mesh-budget-mib",
            requested.div_ceil(16)
        );
        // Break ties by page number. No child can be scheduled before the
        // earlier pages of the same mesh, even when the budget is saturated.
        ranks.sort_unstable();
        let order: Vec<_> = ranks.into_iter().take(capacity).map(|(_, id)| id).collect();
        let mut wanted = vec![false; self.total];
        for &id in &order {
            wanted[id] = true;
        }
        Ok(Plan {
            order,
            wanted,
            requested,
        })
    }
}

struct Plan {
    order: Vec<usize>,
    wanted: Vec<bool>,
    requested: usize,
}

impl Renderer {
    /// A static viewport must keep submitting until both feedback loops settle.
    pub fn packed_detail_pending(&self) -> bool {
        self.targets
            .as_ref()
            .and_then(|t| t.mesh.as_ref())
            .is_some_and(|cache| {
                let state = cache.packed_state.borrow();
                state.plan.is_some() && state.ready.is_none()
            })
    }
}

#[derive(PartialEq)]
struct Stamp {
    camera: Camera,
    size: [u32; 2],
    budget: u64,
    error: f32,
}

// A single bounded batch runs ahead of presentation. Stale results from a
// turn are discarded before publishing any bindless descriptor. Only the
// recording thread touches the heap, or recycles pages after their fence.
type Batch = Vec<(usize, Arc<Page>)>;

struct Reader {
    send: Option<mpsc::SyncSender<Vec<usize>>>,
    recv: mpsc::Receiver<Result<Batch>>,
    handle: Option<thread::JoinHandle<()>>,
    pending: bool,
}

fn load_record_page(
    device: &ID3D12Device,
    file: &File,
    id: usize,
    buf: &mut [u8],
) -> Result<Arc<Page>> {
    let mut n = 0;
    while n < buf.len() {
        let count = file.seek_read(&mut buf[n..], id as u64 * PAGE_BYTES + n as u64)?;
        ensure!(count > 0, "truncated packed detail page {id}");
        n += count;
    }
    Ok(Arc::new(Page {
        resource: create_upload_buffer(device, buf, "packed cluster page")?,
        first_word: 0,
        _block: None,
        clusters: 0,
        aligned_bytes: PAGE_BYTES,
        lease_id: None,
        last_graphics_fence: AtomicU64::new(0),
    }))
}

impl Reader {
    fn new(device: ID3D12Device, file: File) -> Result<Self> {
        let (send, request) = mpsc::sync_channel::<Vec<usize>>(1);
        let (done, recv) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name("packed-detail".into())
            .spawn(move || {
                let mut buf = vec![0u8; PAGE_BYTES as usize];
                while let Ok(ids) = request.recv() {
                    let result: Result<Batch> = ids
                        .into_iter()
                        .map(|id| Ok((id, load_record_page(&device, &file, id, &mut buf)?)))
                        .collect();
                    if done.send(result).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            send: Some(send),
            recv,
            handle: Some(handle),
            pending: false,
        })
    }
    fn take(&mut self, blocking: bool) -> Result<Batch> {
        if !self.pending {
            return Ok(vec![]);
        }
        let result = if blocking {
            self.recv.recv().context("packed reader stopped")?
        } else {
            match self.recv.try_recv() {
                Ok(pages) => pages,
                Err(mpsc::TryRecvError::Empty) => return Ok(vec![]),
                Err(mpsc::TryRecvError::Disconnected) => anyhow::bail!("packed reader stopped"),
            }
        };
        self.pending = false;
        result
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.send.take();
        if let Some(worker) = self.handle.take() {
            let _ = worker.join();
        }
    }
}

#[derive(Default)]
pub(super) struct State {
    reader: Option<Reader>,
    plan: Option<(Stamp, Plan)>,
    ready: Option<Flight>,
}

fn raw_view(d: &ID3D12Device, s: &Storage, slot: u32, resource: &ID3D12Resource, words: u32) {
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                NumElements: words,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                ..Default::default()
            },
        },
    };
    unsafe { d.CreateShaderResourceView(resource, Some(&desc), s.texture_heap.at(slot)) };
}

impl Flight {
    pub(in crate::city) fn bind_packed_cut(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        slot: u32,
    ) -> [u32; 2] {
        let (Some(table), Some(index)) = (&self.packed_cut, &s.packed_pages) else {
            return [0; 2];
        };
        debug_assert!(slot < SLOTS);
        raw_view(
            d,
            s,
            index.base + slot,
            &table.resource,
            table.data.len() as u32,
        );
        [index.base + slot, index.base + SLOTS]
    }
}
impl Cache {
    pub(super) fn packed_stream(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        v: &View,
        origins: &[[f32; 4]],
        index: &Index,
        base: &Flight,
    ) -> Result<Flight> {
        let blocking = v.capture || v.wait_for_mesh_detail || v.cluster_lod_error == 0.;
        let capacity = (v.mesh_budget / PAGE_BYTES) as usize;
        let stamp = Stamp {
            camera: v.camera,
            size: [v.width, v.height],
            budget: v.mesh_budget,
            error: v.cluster_lod_error,
        };
        let mut state = self.packed_state.borrow_mut();
        if state.plan.as_ref().is_none_or(|(old, _)| *old != stamp) {
            state.ready = None;
            state.plan = Some((stamp, index.plan(v, origins, capacity)?));
        }
        if let Some(ready) = &state.ready {
            let mut flight = ready.clone();
            flight.stats.uploads = 0;
            flight.stats.evictions = 0;
            flight.stats.reuploads = 0;
            flight.stats.read_bytes = 0;
            return Ok(flight);
        }
        let State { plan, reader, .. } = &mut *state;
        let plan = &plan.as_ref().unwrap().1;
        let mut stats = MeshStats {
            streaming: true,
            budget: v.mesh_budget,
            requested_pages: plan.requested as u32,
            ..Default::default()
        };
        let mut pages = self.pages.borrow_mut();
        let mut seen = self.seen.borrow_mut();
        let mut publish_page =
            |id: usize, page: Arc<Page>, pages: &mut BTreeMap<(usize, usize), Arc<Page>>| {
                stats.read_bytes += PAGE_BYTES;
                if plan.wanted[id] {
                    raw_view(
                        d,
                        s,
                        index.base + SLOTS + id as u32,
                        &page.resource,
                        (PAGE_BYTES / 4) as u32,
                    );
                    pages.insert((0, id), page);
                    stats.uploads += 1;
                    if !seen.insert((0, id)) {
                        stats.reuploads += 1;
                    }
                }
            };
        if let Some(reader) = reader.as_mut() {
            for (id, page) in reader.take(blocking)? {
                publish_page(id, page, &mut pages);
            }
        }
        let mut missing: Vec<_> = plan
            .order
            .iter()
            .copied()
            .filter(|&id| !pages.contains_key(&(0, id)))
            .collect();
        if !blocking {
            missing.truncate(LIVE_BATCH);
        }
        // Retain off-camera pages when space permits. An old
        // cut can still be executing; never recycle a descriptor it references.
        let mut need = (pages.len() + missing.len()).saturating_sub(capacity);
        if need > 0 {
            pages.retain(|&(_, id), p| {
                if need == 0 || plan.wanted[id] {
                    return true;
                }
                if Arc::strong_count(p) > 1 {
                    stats.pending_bytes += p.aligned_bytes;
                    return true;
                }
                need -= 1;
                stats.evictions += 1;
                false
            });
        }
        if blocking && need > 0 {
            return Err(AwaitRetirement.into());
        }
        missing.truncate(capacity.saturating_sub(pages.len()));
        missing.sort_unstable();
        if !missing.is_empty() {
            if blocking {
                let mut buf = vec![0u8; PAGE_BYTES as usize];
                for id in missing {
                    let page = load_record_page(d, &index.file, id, &mut buf)?;
                    publish_page(id, page, &mut pages);
                }
            } else {
                if reader.is_none() {
                    *reader = Some(Reader::new(d.clone(), index.file.try_clone()?)?);
                }
                let worker = reader.as_mut().unwrap();
                if !worker.pending {
                    worker
                        .send
                        .as_ref()
                        .unwrap()
                        .send(missing)
                        .context("packed reader stopped")?;
                    worker.pending = true;
                }
            }
        }
        let mut pinned = Vec::with_capacity(plan.order.len());
        let mut table = vec![0u32; index.keys.len() * 2];
        for m in &index.meshes {
            let mut count = 0;
            for (id, &wanted) in plan
                .wanted
                .iter()
                .enumerate()
                .skip(m.first_page)
                .take(m.pages.len())
            {
                if !wanted {
                    break;
                }
                let Some(p) = pages.get(&(0, id)) else { break };
                pinned.push(p.clone());
                count += 1;
            }
            table[2 * m.key..2 * m.key + 2].copy_from_slice(&m.limit(count));
        }
        let ready = pinned.len() == plan.order.len() && !reader.as_ref().is_some_and(|r| r.pending);
        stats.missing_pages = stats.requested_pages - pinned.len() as u32;
        stats.resident_bytes = pages.len() as u64 * PAGE_BYTES;
        stats.page_table_bytes = table.len() as u64 * 4;
        let mut flight = base.clone();
        flight.packed_cut = Some(self.table(d, table)?);
        flight.pinned = pinned.into();
        flight.stats = stats;
        if ready {
            state.ready = Some(flight.clone());
        }
        Ok(flight)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packed_cut_never_partially_enables_a_split_group() {
        let mesh = Mesh {
            key: 0,
            roots: 3,
            first_page: 0,
            sphere_radius: 1.,
            pages: vec![
                Detail { error: 4., end: 80 },
                Detail {
                    error: 4.,
                    end: 120,
                },
                Detail {
                    error: 1.,
                    end: 190,
                },
            ],
        };
        assert_eq!(mesh.limit(0), [3, 4f32.to_bits()]);
        assert_eq!(mesh.limit(1), [80, 4f32.to_bits()]);
        assert_eq!(mesh.limit(2), [120, 1f32.to_bits()]);
        assert_eq!(mesh.limit(3), [190, 0]);
    }
}
