//! Packed opaque visibility. Keep the early and late geometry draws in their
//! original places, then reconstruct attributes once per visible sample.
//! The private attachments return to COMMON before the next graph pass.
use super::*;

const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R32G32B32A32_UINT;
const MICRO_ROOT: u32 = 23;

fn enabled(key: &str) -> bool {
    !matches!(std::env::var(key).as_deref(), Ok("0" | "off" | "false"))
}

pub(super) fn eligible(v: &View, s: &Storage) -> bool {
    v.mesh_shaders
        && s.packed_lod.is_some()
        && Occlusion::enabled(v)
        && !v.reference
        && !v.dxr
        && v.shading_mode == ShadingMode::Pbr
        && v.channels.len() == 1
        && v.channels.contains(&Channel::Rgb)
        && v.extra_channels.is_empty()
        && s.library.ids.len() < 1 << 24
        && s.instance_slot_capacity() < 1 << 24
        && u64::from(v.width) * u64::from(v.height) < (1 << 28) - 1
        && enabled("VECTIS_VISIBILITY")
}

// SM 6.6 provides 64-bit atomics on root-descriptor raw UAVs. No atomic
// support on typed resources or on the bindless heap is required.
pub(super) fn micro_supported(d: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
    // Keep hybrid rendering explicit until the target GPU and content show
    // a repeatable benefit over fixed-function setup.
    enabled("VECTIS_VISIBILITY")
        && matches!(
            std::env::var("VECTIS_MICRO_RASTER").as_deref(),
            Ok("1" | "true" | "on")
        )
        && unsafe {
            d.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS1,
                std::ptr::from_mut(&mut options).cast(),
                size_of_val(&options) as u32,
            )
            .is_ok()
                && options.Int64ShaderOps.as_bool()
        }
}

// A hit has a 32-bit reversed-Z value and a stable 32-bit triangle ID.
// Bits 0..5 are the triangle, bit 6 is facing, bits 7..11 the local
// cluster, and bits 12..31 select [slot, directory word] for 32 clusters.
// The original packed instance padding is available to the GPU in memory.
// The slot directory covers nonresident clusters too, so loading or evicting
// a 64 KiB detail page never invalidates the ID of another cluster.
pub(super) fn micro_directory(
    directory: &[[u32; 2]],
    instances: &mut [Instance],
) -> Option<Vec<[u32; 2]>> {
    let total = instances.iter().try_fold(0u32, |sum, inst| {
        let count = directory.get(inst.material_offset as usize)?[1];
        sum.checked_add(count.div_ceil(32))
    })?;
    if total > 1 << 20 {
        return None;
    }
    let mut hits = Vec::with_capacity(total as usize);
    for (slot, inst) in instances.iter_mut().enumerate() {
        let [first, count] = directory[inst.material_offset as usize];
        inst.pad = (hits.len() as u32) << 12;
        for offset in (0..count).step_by(32) {
            hits.push([slot as u32, first + offset]);
        }
    }
    Some(hits)
}

pub(super) struct TileShaders {
    pub classify: ID3D12PipelineState,
    pub clear: ID3D12PipelineState,
    pub prepare: ID3D12PipelineState,
    pub scatter: ID3D12PipelineState,
    pub raster: ID3D12PipelineState,
}

pub(super) struct Shaders {
    pub tiles: Option<TileShaders>,
    draw: ID3D12PipelineState,
    resolve: ID3D12PipelineState,
    clear: Option<ID3D12PipelineState>,
    pub(super) reduce: Option<ID3D12PipelineState>,
}

impl Shaders {
    pub fn new(d: &ID3D12Device, dxc: &DxcToolInfo, p: &Pipelines, micro: bool) -> Result<Self> {
        let shader = |entry, profile, defs: &[&str]| {
            let mut defines = vec!["-DVECTIS_MESH=1".to_string()];
            if micro {
                defines.push("-DVECTIS_MICRO=1".into());
            }
            defines.extend(defs.iter().map(|s| format!("-D{s}")));
            compile(dxc, &p.shaders, entry, profile, &defines)
        };
        let write = &["VECTIS_LOD_DEPTH=1", "VECTIS_VIS_WRITE=1"];
        let draw = mesh_pipeline(
            d,
            &p.root,
            &shader("DrawClusters", "ms_6_6", write)?,
            &shader("VisibilityPS", "ps_6_6", write)?,
            &[FORMAT],
            MeshDepth::Write,
        )?;
        let resolve = graphics(
            d,
            &p.root,
            &compile(dxc, &p.shaders, "SkyVS", "vs_6_6", &[])?,
            &shader("PS", "ps_6_6", &["VECTIS_VIS_RESOLVE=1", "HDR=SV_Target0"])?,
            &[DXGI_FORMAT_R16G16B16A16_FLOAT],
            true,
            "visibility.resolve",
        )?;
        let clear = if micro {
            Some(compute(
                d,
                &p.root,
                &shader("ClearMicro", "cs_6_6", &[])?,
                "visibility.clear",
            )?)
        } else {
            None
        };
        let reduce = if micro {
            Some(compute(
                d,
                &p.root,
                &shader("HizReduce", "cs_6_6", &[])?,
                "visibility.hiz",
            )?)
        } else {
            None
        };
        let tiles = if micro {
            let cs = |name| compute(d, &p.root, &shader(name, "cs_6_6", &[])?, name);
            Some(TileShaders {
                classify: cs("ClassifyClusters")?,
                clear: cs("ClearTiles")?,
                prepare: cs("PrepareTiles")?,
                scatter: cs("ScatterTiles")?,
                raster: cs("RasterTiles")?,
            })
        } else {
            None
        };
        Ok(Self {
            tiles,
            draw,
            resolve,
            clear,
            reduce,
        })
    }
}

pub(super) struct Buffer {
    hits: ID3D12Resource,
    target: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub micro: Option<ID3D12Resource>,
}

impl Buffer {
    pub fn new(
        d: &ID3D12Device,
        s: &Storage,
        v: &View,
        target: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<Self> {
        let desc = texture_desc(
            v.width,
            v.height,
            FORMAT,
            D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        );
        let hits = allocate(
            d,
            &desc,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COMMON,
            "visibility",
        )?;
        unsafe {
            d.CreateRenderTargetView(&hits, None, target);
            d.CreateShaderResourceView(
                &hits,
                None,
                s.texture_heap
                    .at(s.view_base + lighting::LIGHT_VIEWS + store::VISIBILITY_SRV),
            );
        }
        // One atomic key per pixel, without an append buffer or an allocation counter.
        let micro = if s.packed_micro.is_some() {
            Some(uav(
                d,
                u64::from(v.width) * u64::from(v.height) * 8,
                "visibility.micro",
            )?)
        } else {
            None
        };
        Ok(Self {
            hits,
            target,
            micro,
        })
    }

    pub fn draw(
        &self,
        t: &Targets,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        early: bool,
    ) -> Result<()> {
        let shaders = p.visibility.as_ref().context("missing visibility PSO")?;
        let ds = t.dsv.at(if early { 2 } else { 0 });
        order_uav(list, &t.resources["mesh_stats"]);
        unsafe {
            if early {
                record_transition(
                    list,
                    &self.hits,
                    D3D12_RESOURCE_STATE_COMMON,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                );
                list.ClearRenderTargetView(self.target, &[0.; 4], None);
                list.ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 0., 0, &[]);
                if let Some(buf) = &self.micro {
                    record_transition(
                        list,
                        buf,
                        D3D12_RESOURCE_STATE_COMMON,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    );
                    list.SetComputeRootUnorderedAccessView(MICRO_ROOT, addr(buf));
                    list.SetGraphicsRootUnorderedAccessView(MICRO_ROOT, addr(buf));
                    list.SetPipelineState(
                        shaders.clear.as_ref().context("missing visibility clear")?,
                    );
                    list.Dispatch(t.width.div_ceil(8), t.height.div_ceil(8), 1);
                    order_uav(list, buf);
                }
            } else {
                let depth = &t.resources["depth"];
                record_transition(
                    list,
                    depth,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                list.CopyResource(depth, &t.resources["occluder_depth"]);
                record_transition(
                    list,
                    depth,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                );
            }
            list.OMSetRenderTargets(1, Some(&self.target), true, Some(&ds));
            t.dispatch_streams(list, p, Some(early), &shaders.draw, Some(shaders))?;
            list.OMSetRenderTargets(0, None, false, None);
            // Early writes feed the first Hi-Z reduction. Late writers need
            // the preceding reads to finish, and the resolve sees both draws.
            if let Some(buf) = &self.micro {
                order_uav(list, buf);
            }
            if !early {
                record_transition(
                    list,
                    &self.hits,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                );
            }
        }
        Ok(())
    }

    pub fn resolve(
        &self,
        t: &Targets,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        hdr: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<()> {
        let depth = &t.resources["depth"];
        let ds = t.dsv.at(0);
        // Publish the winning reversed-Z sample to ordinary depth before
        // drawing sorted transparency. Sky pixels retain the existing HDR.
        record_transition(
            list,
            depth,
            D3D12_RESOURCE_STATE_DEPTH_READ,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
        );
        unsafe {
            list.ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 0., 0, &[]);
            list.OMSetRenderTargets(1, Some(&hdr), true, Some(&ds));
            list.SetPipelineState(
                &p.visibility
                    .as_ref()
                    .context("missing visibility PSO")?
                    .resolve,
            );
            list.DrawInstanced(3, 1, 0, 0);
            list.OMSetRenderTargets(0, None, false, None);
        }
        record_transition(
            list,
            depth,
            D3D12_RESOURCE_STATE_DEPTH_WRITE,
            D3D12_RESOURCE_STATE_DEPTH_READ,
        );
        record_transition(
            list,
            &self.hits,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
            D3D12_RESOURCE_STATE_COMMON,
        );
        if let Some(buf) = &self.micro {
            record_transition(
                list,
                buf,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COMMON,
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod directory_tests {
    use super::*;

    #[test]
    fn hit_ids_round_trip_across_buckets_and_reused_meshes() {
        let directory = [[123, 33], [256, 65]];
        let mut instances = [Instance::default(); 3];
        instances[1].material_offset = 1;
        let rows = micro_directory(&directory, &mut instances).unwrap();
        assert_eq!(rows.len(), 7);
        for (slot, inst) in instances.iter().enumerate() {
            let [first, count] = directory[inst.material_offset as usize];
            for cluster in 0..count {
                for triangle in [0, 1, 63] {
                    for facing in [0, 64] {
                        let id = (inst.pad + (cluster << 7)) | facing | triangle;
                        let [owner, offset] = rows[(id >> 12) as usize];
                        assert_eq!(owner, slot as u32);
                        assert_eq!(offset + ((id >> 7) & 31), first + cluster);
                        assert_eq!(id & 63, triangle);
                        assert_eq!(id & 64, facing);
                    }
                }
            }
        }
    }

    #[test]
    fn oversized_id_space_falls_back_without_mutating_instances() {
        let mut instances = [Instance::default(); 17];
        instances[0].pad = 27;
        assert!(micro_directory(&[[64, 65535 * 32]], &mut instances).is_none());
        assert_eq!(instances[0].pad, 27);
    }
}
