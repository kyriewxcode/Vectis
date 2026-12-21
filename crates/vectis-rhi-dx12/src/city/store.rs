//! Static records use fenced ranges in persistent GPU-visible upload heaps.
//! Sampled textures use individual DEFAULT resources and transient copy sources.
use super::*;
pub(super) mod boot;
pub(in crate::city) mod packed_blend;
use bytemuck::Pod;
#[path = "full_scene.rs"]
pub(in crate::city) mod full_scene;
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use vectis_render::retire::{Fences, Retirement};
use vectis_world::{
    self as world, TextureMagFilter, TextureMinFilter, TextureSamplerDesc, TextureWrap,
};

#[derive(Debug, Clone, Serialize)]
pub struct Transfer {
    pub op: &'static str,
    pub hash: String,
    pub bytes: u64,
    pub allocation_bytes: u64,
    pub chunk: ChunkCoord,
    pub descriptor: u32,
    pub generation: u64,
    pub fence: u64,
    pub completed: Option<u64>,
}
#[derive(Default, Clone, Copy, Debug, Serialize)]
pub struct MemoryStats {
    /// Actual aligned allocation sizes, including reserved slots and retired resources.
    pub bytes: u64,
    pub pending: u64,
    pub uploading: u64,
    pub peak: u64,
    pub texture_uploads: u64,
    pub geometry_uploads: u64,
    pub material_uploads: u64,
    pub instance_uploads: u64,
    pub reclaimed: u64,
    pub upload_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::city) struct Range {
    pub(in crate::city) start: u32,
    pub(in crate::city) length: u32,
}

#[derive(Clone)]
pub(in crate::city) struct FreeList(BTreeMap<u32, u32>);
impl FreeList {
    pub(in crate::city) fn new(len: u32) -> Self {
        if len == 0 {
            Self(BTreeMap::new())
        } else {
            Self([(0, len)].into())
        }
    }
    pub(in crate::city) fn total_free(&self) -> u32 {
        self.0
            .values()
            .copied()
            .fold(0u32, u32::saturating_add)
    }
    pub(in crate::city) fn can_take(&self, length: u32) -> bool {
        length == 0 || self.0.values().any(|&n| n >= length)
    }
    /// Keep the same slot order as allocating one element at a time, even
    /// when earlier evictions left only small fragments at the start.
    fn first_run(&self, requested: usize) -> Result<usize> {
        let (_, &free) = self.0.first_key_value().context("no free fenced range")?;
        Ok(requested.min(free as usize))
    }
    pub(in crate::city) fn take(&mut self, length: u32) -> Result<Range> {
        let (&start, &count) = self
            .0
            .iter()
            .find(|(_, n)| **n >= length)
            .context("no free fenced range")?;
        self.0.remove(&start);
        if count > length {
            self.0.insert(start + length, count - length);
        }
        Ok(Range { start, length })
    }
    pub(in crate::city) fn give(
        &mut self,
        Range {
            mut start,
            mut length,
        }: Range,
    ) {
        if length == 0 {
            return;
        }
        if let Some((&a, &l)) = self.0.range(..start).next_back() {
            if a + l == start {
                start = a;
                length += l;
                self.0.remove(&a);
            }
        }
        if let Some(l) = self.0.remove(&(start + length)) {
            length += l;
        }
        self.0.insert(start, length);
    }
}
pub(in crate::city) struct Arena {
    pub(in crate::city) buf: ID3D12Resource,
    pub(in crate::city) slots: FreeList,
    stride: usize,
    mapped: std::ptr::NonNull<u8>,
    bytes: usize,
}
impl Arena {
    pub(in crate::city) fn new<T: Pod>(d: &ID3D12Device, capacity: u64, name: &str) -> Result<Self> {
        let stride = size_of::<T>();
        let count = u32::try_from(capacity.max(1))?;
        ensure!(count <= i32::MAX as u32, "{name} count exceeds i32::MAX");
        let bytes = count as u64 * stride as u64;
        ensure!(bytes <= u32::MAX as u64, "{name} allocation too large");
        let buf = allocate(
            d,
            &buffer_desc(bytes),
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            name,
        )?;
        let mut raw = std::ptr::null_mut();
        unsafe { buf.Map(0, Some(&D3D12_RANGE::default()), Some(&mut raw)) }?;
        let mapped = std::ptr::NonNull::new(raw.cast()).context("null upload mapping")?;
        Ok(Self {
            buf,
            slots: FreeList::new(count),
            stride,
            mapped,
            bytes: bytes as usize,
        })
    }
    pub(in crate::city) fn capacity(&self) -> u32 {
        (self.bytes / self.stride) as u32
    }
    pub(in crate::city) fn push<T: Pod>(&mut self, data: &[T]) -> Result<Range> {
        ensure!(
            size_of::<T>() == self.stride && !data.is_empty(),
            "invalid arena write"
        );
        let r = self.slots.take(u32::try_from(data.len())?)?;
        let offset = r.start as usize * self.stride;
        let bytes: &[u8] = bytemuck::cast_slice(data);
        ensure!(
            offset + bytes.len() <= self.bytes,
            "upload outside mapped arena"
        );
        // Each allocation is disjoint from every in-flight range. Map remains
        // valid until Drop after the direct queue is idle. Never read WC memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.mapped.as_ptr().add(offset),
                bytes.len(),
            )
        };
        Ok(r)
    }
    /// Upload `data` as one contiguous range when available, or split cleanly
    /// across free runs so fragmented arenas never stall streaming mounts.
    pub(in crate::city) fn push_fragmented<T: Pod>(&mut self, data: &[T]) -> Result<Vec<Range>> {
        if data.is_empty() {
            return Ok(Vec::new());
        }
        ensure!(size_of::<T>() == self.stride, "invalid arena write");
        let count = u32::try_from(data.len())?;
        if self.slots.can_take(count) {
            return Ok(vec![self.push(data)?]);
        }
        ensure!(self.slots.total_free() >= count, "no free fenced range");
        let mut ranges = Vec::new();
        let mut pos = 0usize;
        while pos < data.len() {
            let chunk = self.slots.first_run(data.len() - pos)?;
            ranges.push(self.push(&data[pos..pos + chunk])?);
            pos += chunk;
        }
        Ok(ranges)
    }
}
impl Drop for Arena {
    fn drop(&mut self) {
        unsafe { self.buf.Unmap(0, None) }
    }
}
pub(in crate::city) const VERTEX: usize = 0;
pub(in crate::city) const INDEX: usize = 1;
pub(in crate::city) const INSTANCE: usize = 2;
pub(in crate::city) const MATERIAL: usize = 3;
pub(in crate::city) const BINDING: usize = 4;

struct Image {
    texture: ID3D12Resource,
    upload: Transfer,
}
enum Allocation {
    Slots(usize, Range),
    ChunkSlot(u32),
    Image(Image),
    Staging(ID3D12Resource),
}
struct Mesh {
    vb: Range,
    ib: Range,
    page_key: u32,
    primitives: usize,
}
impl Mesh {
    fn draw(&self) -> Draw {
        Draw {
            first: self.ib.start,
            count: self.ib.length,
            base: self.vb.start as i32,
            reserved: self.page_key,
        }
    }
}

pub(in crate::city) struct TextureCopy {
    pub(in crate::city) target: ID3D12Resource,
    pub(in crate::city) levels: Vec<Footprint>,
}

pub(in crate::city) struct Upload {
    pub(in crate::city) source: ID3D12Resource,
    pub(in crate::city) copies: Vec<TextureCopy>,
}

pub(in crate::city) struct BufferCopy {
    pub(in crate::city) target_is_index: bool,
    pub(in crate::city) dst_offset: u64,
    pub(in crate::city) src_offset: u64,
    pub(in crate::city) bytes: u64,
}

pub(in crate::city) struct BufferUpload {
    pub(in crate::city) source: ID3D12Resource,
    pub(in crate::city) copies: Vec<BufferCopy>,
    /// True for one-off staging buffers retired on submit; false for persistent ring slots.
    pub(in crate::city) transient: bool,
}

// V0.5 Appendix A.3 reserved slots after view_base + LIGHT_VIEWS:
//   +0 occluder_depth, +1 hdr, +2 fxaa_src, +3 hdri_env_map,
//   +4..+6 local_lights[0..3] SRVs, +7..+8 cluster_grid SRV/UAV,
//   +9..+10 local_shadow_atlas / local_shadow_mats SRVs,
//   +11..+14 ibl_env_cube / ibl_irradiance / ibl_prefiltered / ibl_brdf_lut SRVs,
//   +15..+16 local_direct / shadow_mask diagnostic UAVs,
//   +17..+24 reserved IBL prefilter scratch UAV slots.
//   +25..+28 packed hierarchy paths, cone flags, visibility hits, micro hit directory.
pub(super) const TRAVERSAL_SRV: u32 = 25;
pub(super) const CONES_SRV: u32 = 26;
pub(super) const VISIBILITY_SRV: u32 = 27;
pub(super) const MICRO_SRV: u32 = 28;
pub(super) const VIEW_EXTRA_SRVS: u32 = MICRO_SRV + 1;
const SAMPLER_HEAP_CAPACITY: u32 = 128;
const INCREMENTAL_STAGING_FLUSH_BYTES: u64 = 32 << 20;

#[derive(Clone, Copy, Debug)]
pub(super) struct HdriBinding {
    pub equirect_srv: u32,
    pub equirect_max_mip: u32,
    pub env_cube_srv: u32,
    pub irradiance_srv: u32,
    pub prefiltered_srv: u32,
    pub brdf_lut_srv: u32,
    pub prefiltered_max_mip: u32,
}

pub(super) struct Storage {
    pub library: Library,
    dxc: DxcToolInfo,
    pub(in crate::city) arenas: [Arena; 5],
    pub(super) packed_cones: Option<PackedTable>,
    pub(super) packed_traversal: Option<PackedTable>,
    pub(super) packed_micro: Option<PackedTable>,
    pub(in crate::city) packed_geometry: Option<[ID3D12Resource; 2]>,
    pub(super) packed_cutouts: BTreeMap<u32, Vec<u32>>,
    /// Static scenes share one immutable index-only hierarchy across all views.
    pub(super) packed_lod: Option<mesh::Flight>,
    pub(super) packed_capacity: mesh::Capacity,
    pub(super) packed_pages: Option<mesh::packed::Index>,
    pub(super) streaming_world: Option<streaming_world::StreamingWorldState>,
    pub(super) render_pack: Option<boot::Pack>,
    pub(super) mesh_boot: mesh::boot::Prefetch,
    textures: BTreeMap<String, Image>,
    hd: Option<mips::HdManifest>,
    pub(super) vt: Option<vt::Runtime>,
    pub(in crate::city) material_anisotropy: u32,
    samplers: BTreeMap<TextureSamplerDesc, u32>,
    next_sampler: u32,
    pub fxaa_sampler: u32,
    pub env_sampler: u32,
    pub ibl_brdf_sampler: u32,
    pub ibl_cube_sampler: u32,
    env_map: Option<(PathBuf, ID3D12Resource, u32)>,
    ibl_gen: Option<ibl::IblGenerator>,
    ibl_brdf_lut: Option<ID3D12Resource>,
    ibl_resources: Option<(PathBuf, ibl::IblResources)>,
    pub texture_heap: Heap,
    pub view_base: u32,
    pub sampler_heap: Heap,
    pub(in crate::city) descriptors: FreeList,
    meshes: BTreeMap<String, Mesh>,
    materials: BTreeMap<String, Range>,
    material_alpha: HashMap<u32, u32>,
    bindings: BTreeMap<String, Range>,
    // Sparse OR of MASK and BLEND flags across all primitives in each binding.
    pub(in crate::city) binding_alpha: BTreeMap<u32, u32>,
    pub(super) blend_instances: Vec<(u32, Instance)>,
    pub(in crate::city) packed_blend: Option<Vec<packed_blend::Candidate>>,
    // A revision fixes the transform of each persistent ID.
    pub records: BTreeMap<String, (u32, Instance)>,
    pub rotations: BTreeMap<String, [f64; 4]>,
    pub collision_debug: vectis_render::diagnostics::CollisionDebugData,
    pub entities: Vec<SnapshotEntityRecord>,
    pub resident: Vec<ChunkCoord>,
    pub active: ID3D12Resource,
    /// Version of the published active slots, including same-ID replacements.
    pub active_revision: u64,
    pub(in crate::city) staged: Vec<Upload>,
    pub(in crate::city) staged_buffers: Vec<BufferUpload>,
    retired: Retirement<Allocation>,
    pub stats: MemoryStats,
    pub events: Vec<Transfer>,
    pub(in crate::city) budget: u64,
    last: Fences,
}
pub(super) struct Inputs {
    pub library: Library,
    hd: Option<mips::HdManifest>,
    pack: Option<boot::Pack>,
    excluded: BTreeSet<String>,
}
impl Inputs {
    pub fn open(library: Library) -> Result<Self> {
        let mut hd = mips::HdManifest::from_env()?;
        let mut pack = None;
        let mut excluded = BTreeSet::new();
        if let Some(hd) = hd.as_mut().filter(|_| vt::enabled()) {
            pack = boot::Pack::open(&library);
            // If any material uses non-repeating sampling, retain the complete
            // native mip chain for all bindings of that image.
            for hash in library.catalog.materials.keys() {
                let owned;
                let m = if let Some(pack) = &pack {
                    &pack.materials[hash]
                } else {
                    owned = world::load_and_validate_material_asset(&library.root, hash)?.0;
                    &owned
                };
                for (_, b) in m.all_texture_bindings() {
                    if b.sampler != TextureSamplerDesc::default() {
                        excluded.insert(b.texture_hash.clone());
                    }
                }
            }
            hd.preload_tails(&library.catalog, &excluded)?;
        }
        Ok(Self {
            library,
            hd,
            pack,
            excluded,
        })
    }
}
impl Storage {
    pub fn new(d: &ID3D12Device, dxc: DxcToolInfo, inputs: Inputs, budget: u64) -> Result<Self> {
        let Inputs {
            library,
            hd,
            pack,
            excluded,
        } = inputs;
        let startup = std::time::Instant::now();
        let count = library.ids.len().max(1) as u64;
        let cat = &library.catalog;
        // Size vertex & index arenas accurately from ArtifactRefEntry counts (V0.4 Bistro scale).
        let sum_v = cat
            .geometries
            .values()
            .map(|g| {
                if g.vertex_count > 0 {
                    u64::from(g.vertex_count)
                } else {
                    (g.decoded_bytes / 56).max(1)
                }
            })
            .sum::<u64>()
            .max(1);
        let sum_i = cat
            .geometries
            .values()
            .map(|g| {
                if g.index_count > 0 {
                    u64::from(g.index_count)
                } else {
                    (g.decoded_bytes / 4).max(1)
                }
            })
            .sum::<u64>()
            .max(1);
        let (vert_cap, idx_cap) = if sum_v >= 1_000_000 {
            let far_v = library.far.len() as u64 * 4096;
            let far_i = library.far.len() as u64 * 6144;
            (sum_v + 65_536 + far_v, sum_i + 65_536 + far_i)
        } else if sum_v >= 250_000 {
            let far_v = library.far.len() as u64 * 4096;
            let far_i = library.far.len() as u64 * 6144;
            (
                sum_v + (sum_v / 4).max(65_536) + far_v,
                sum_i + (sum_i / 4).max(65_536) + far_i,
            )
        } else {
            // Small scenes (V0.1/V0.2/V0.3): generous 4x headroom for eviction/reload + far LOD + submesh splits.
            let base = sum_v.max(sum_i);
            (base * 4 + 4096, base * 4 + 4096)
        };
        let num_bindings = cat
            .assets
            .values()
            .map(|a| a.submesh_materials.len() as u64)
            .sum::<u64>()
            .max(1);
        let num_tex = u32::try_from(cat.textures.len().max(1) * 4)?;
        let page_count = u32::try_from(library.mesh_pages.iter().map(Vec::len).sum::<usize>())?;
        let instance_slots = ((count * 4 + 64).max(512)).next_multiple_of(512);
        let arenas = [
            Arena::new::<Vertex>(d, vert_cap, "mesh vertices")?,
            Arena::new::<u32>(d, idx_cap, "mesh indices")?,
            Arena::new::<Instance>(d, instance_slots, "static instances")?,
            Arena::new::<Material>(d, cat.materials.len().max(1) as u64 * 4, "shared materials")?,
            Arena::new::<u32>(d, num_bindings * 4, "material bindings")?,
        ];
        let active = create_upload_buffer(d, &[0; 4], "active slots")?;
        let bytes = arenas.iter().map(|a| size(d, &a.buf)).sum::<u64>() + size(d, &active);
        ensure!(
            bytes <= budget,
            "scene arenas require {bytes} bytes, GPU budget is {budget}"
        );
        let mut storage = Self {
            library,
            dxc,
            arenas,
            packed_cones: None,
            packed_traversal: None,
            packed_micro: None,
            packed_geometry: None,
            packed_cutouts: BTreeMap::new(),
            packed_lod: None,
            packed_capacity: mesh::Capacity::default(),
            packed_pages: None,
            streaming_world: None,
            render_pack: pack,
            mesh_boot: Default::default(),
            textures: BTreeMap::new(),
            material_anisotropy: if hd.is_some() { 16 } else { 8 },
            vt: None,
            hd,
            samplers: BTreeMap::new(),
            next_sampler: 0,
            fxaa_sampler: 0,
            env_sampler: 1,
            ibl_brdf_sampler: 2,
            ibl_cube_sampler: 3,
            env_map: None,
            ibl_gen: None,
            ibl_brdf_lut: None,
            ibl_resources: None,
            view_base: num_tex,
            texture_heap: Heap::new(
                d,
                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                num_tex + lighting::LIGHT_VIEWS + VIEW_EXTRA_SRVS + page_count + vt::DESCRIPTORS,
                true,
                "scene textures",
            )?,
            sampler_heap: Heap::new(
                d,
                D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                SAMPLER_HEAP_CAPACITY,
                true,
                "glTF samplers",
            )?,
            descriptors: FreeList::new(num_tex),
            meshes: BTreeMap::new(),
            materials: BTreeMap::new(),
            material_alpha: HashMap::new(),
            bindings: BTreeMap::new(),
            binding_alpha: BTreeMap::new(),
            blend_instances: Vec::new(),
            packed_blend: None,
            records: BTreeMap::new(),
            rotations: BTreeMap::new(),
            collision_debug: Default::default(),
            entities: Vec::new(),
            resident: Vec::new(),
            active,
            active_revision: 0,
            staged: Vec::new(),
            staged_buffers: Vec::new(),
            retired: Retirement::default(),
            stats: MemoryStats {
                bytes,
                peak: bytes,
                ..Default::default()
            },
            events: Vec::new(),
            budget,
            last: Fences::default(),
        };
        if vt::enabled() && storage.hd.is_some() {
            if std::env::var_os("VECTIS_STARTUP_LOG").is_some() {
                eprintln!(
                    "  DX12 arenas ready ({:.3}s)",
                    startup.elapsed().as_secs_f64()
                );
            }
            let base = num_tex + lighting::LIGHT_VIEWS + VIEW_EXTRA_SRVS + page_count;
            let mut runtime = if storage.render_pack.is_some() {
                vt::Runtime::planned(d, base, num_tex)?
            } else {
                vt::Runtime::new(d, &storage.texture_heap, base, num_tex)?
            };
            runtime.excluded = excluded;
            storage.reserve(runtime.atlas_budget_bytes())?;
            storage.vt = Some(runtime);
        }
        // Pre-register engine samplers in Appendix A.3 slots 0..3:
        // 0: FXAA linear clamp, 1: equirectangular HDRI, 2: IBL BRDF LUT, 3: IBL cubemap trilinear.
        storage.fxaa_sampler = storage.sampler(
            d,
            TextureSamplerDesc {
                mag_filter: TextureMagFilter::Linear,
                min_filter: TextureMinFilter::Linear,
                wrap_s: TextureWrap::ClampToEdge,
                wrap_t: TextureWrap::ClampToEdge,
            },
        )?;
        storage.env_sampler = storage.sampler(
            d,
            TextureSamplerDesc {
                mag_filter: TextureMagFilter::Linear,
                min_filter: TextureMinFilter::LinearMipmapLinear,
                wrap_s: TextureWrap::Repeat,
                wrap_t: TextureWrap::ClampToEdge,
            },
        )?;
        storage.ibl_brdf_sampler = storage.next_sampler;
        unsafe {
            d.CreateSampler(
                &ibl::brdf_lut_sampler_desc(),
                storage.sampler_heap.at(storage.ibl_brdf_sampler),
            );
        }
        storage.next_sampler += 1;
        storage.ibl_cube_sampler = storage.next_sampler;
        unsafe {
            d.CreateSampler(
                &ibl::cube_sampler_desc(),
                storage.sampler_heap.at(storage.ibl_cube_sampler),
            );
        }
        storage.next_sampler += 1;
        debug_assert_eq!(
            (
                storage.fxaa_sampler,
                storage.env_sampler,
                storage.ibl_brdf_sampler,
                storage.ibl_cube_sampler,
            ),
            (0, 1, 2, 3)
        );
        Ok(storage)
    }
    pub fn srvs(&self, origins: &ID3D12Resource) -> [u64; 6] {
        let a = |i: usize| addr(&self.arenas[i].buf);
        [
            a(INSTANCE),
            addr(&self.active),
            addr(origins),
            self.packed_geometry
                .as_ref()
                .map_or_else(|| a(VERTEX), |g| addr(&g[0])),
            a(MATERIAL),
            a(BINDING),
        ]
    }
    pub fn index_view(&self) -> D3D12_INDEX_BUFFER_VIEW {
        let r = self
            .packed_geometry
            .as_ref()
            .map_or(&self.arenas[INDEX].buf, |g| &g[1]);
        D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: addr(r),
            SizeInBytes: unsafe { r.GetDesc().Width } as u32,
            Format: DXGI_FORMAT_R32_UINT,
        }
    }
    pub(super) fn ray_vertices(&self, base: i32) -> Option<u32> {
        self.meshes
            .values()
            .find(|m| m.vb.start == base as u32)
            .map(|m| m.vb.length)
    }
    pub(super) fn is_packed_scene(&self) -> bool {
        self.packed_geometry.is_some()
    }
    pub(super) fn is_streaming_world(&self) -> bool {
        self.streaming_world.is_some()
    }
    pub(super) fn streaming_world_dirty(&self) -> bool {
        self.streaming_world
            .as_ref()
            .is_some_and(|sw| sw.dirty || !sw.pending_vt_tail_copies.is_empty())
    }
    pub(super) fn instance_slot_capacity(&self) -> u32 {
        self.arenas[INSTANCE].capacity()
    }
    pub(super) fn active_instance_count(&self) -> usize {
        if let Some(sw) = &self.streaming_world {
            sw.stats.active_instances as usize
        } else {
            self.records.len()
        }
    }
    pub(super) fn origins_capacity(&self) -> usize {
        if let Some(sw) = &self.streaming_world {
            sw.max_resident_cells as usize
        } else {
            self.library.chunks.len()
        }
    }
    pub(super) fn origins(&self, camera: &Camera) -> Vec<[f32; 4]> {
        if let Some(sw) = &self.streaming_world {
            sw.origins(camera)
        } else {
            self.library.origins(camera)
        }
    }
    pub(super) fn target_max_commands(&self) -> u32 {
        if let Some(sw) = &self.streaming_world {
            sw.stats.max_active_instances.max(1)
        } else {
            (self.library.ids.len().max(self.records.len()) + 64).max(64) as u32
        }
    }
    pub(super) fn required_commands(&self) -> u32 {
        self.active_instance_count() as u32
    }
    pub(super) fn has_blend_draws(&self) -> bool {
        !self.blend_instances.is_empty()
            || self.packed_blend.as_ref().is_some_and(|b| !b.is_empty())
            || self.streaming_world.is_some()
    }
    pub(super) fn has_mesh_hierarchy(&self) -> bool {
        self.packed_lod.is_some()
            || self
                .library
                .cluster_lods
                .iter()
                .any(|nodes| !nodes.is_empty())
    }
    pub fn vt_stats(&self, d: &ID3D12Device) -> Option<vt::VtStats> {
        let (extra_count, extra_bytes) = self.streaming_world.as_ref().map_or((0, 0), |sw| {
            (sw.stats.resident_vt_tails as usize, sw.lazy_vt_tail_bytes)
        });
        self.vt.as_ref().map(|vt| {
            vt.stats(
                d,
                self.textures.len() + extra_count,
                self.textures
                    .values()
                    .map(|i| i.upload.allocation_bytes)
                    .sum::<u64>()
                    + extra_bytes,
            )
        })
    }
    pub(in crate::city) fn reserve(&mut self, n: u64) -> Result<()> {
        ensure!(
            n <= self.budget - self.stats.bytes,
            "GPU scene budget exhausted ({} + {n} > {})",
            self.stats.bytes,
            self.budget
        );
        self.stats.bytes += n;
        self.stats.peak = self.stats.peak.max(self.stats.bytes);
        Ok(())
    }
    pub(in crate::city) fn sampler(&mut self, d: &ID3D12Device, key: TextureSamplerDesc) -> Result<u32> {
        if let Some(&id) = self.samplers.get(&key) {
            return Ok(id);
        }
        let id = self.next_sampler;
        ensure!(id < SAMPLER_HEAP_CAPACITY, "sampler heap exhausted");
        self.next_sampler += 1;
        let address = |mode| match mode {
            TextureWrap::ClampToEdge => D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            TextureWrap::Repeat => D3D12_TEXTURE_ADDRESS_MODE_WRAP,
            TextureWrap::MirroredRepeat => D3D12_TEXTURE_ADDRESS_MODE_MIRROR,
        };
        let min = matches!(
            key.min_filter,
            TextureMinFilter::Linear
                | TextureMinFilter::LinearMipmapNearest
                | TextureMinFilter::LinearMipmapLinear
        );
        let mag = key.mag_filter == TextureMagFilter::Linear;
        let linear_mip = matches!(
            key.min_filter,
            TextureMinFilter::LinearMipmapLinear | TextureMinFilter::NearestMipmapLinear
        );
        let has_mip = !matches!(
            key.min_filter,
            TextureMinFilter::Linear | TextureMinFilter::Nearest
        );
        let desc = D3D12_SAMPLER_DESC {
            Filter: match (min, mag, linear_mip) {
                (true, true, false) => D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
                (true, false, false) => D3D12_FILTER_MIN_LINEAR_MAG_MIP_POINT,
                (false, true, false) => D3D12_FILTER_MIN_POINT_MAG_LINEAR_MIP_POINT,
                (false, false, false) => D3D12_FILTER_MIN_MAG_MIP_POINT,
                // Preserve narrow projected facade details at grazing angles.
                (true, true, true) => D3D12_FILTER_ANISOTROPIC,
                (true, false, true) => D3D12_FILTER_MIN_LINEAR_MAG_POINT_MIP_LINEAR,
                (false, true, true) => D3D12_FILTER_MIN_POINT_MAG_MIP_LINEAR,
                (false, false, true) => D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR,
            },
            AddressU: address(key.wrap_s),
            AddressV: address(key.wrap_t),
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxAnisotropy: if min && mag && linear_mip {
                self.material_anisotropy
            } else {
                1
            },
            MaxLOD: if has_mip { f32::MAX } else { 0. },
            ..Default::default()
        };
        unsafe { d.CreateSampler(&desc, self.sampler_heap.at(id)) };
        self.samplers.insert(key, id);
        Ok(id)
    }

    pub(super) fn instance_has_alpha(&self, inst: &Instance) -> bool {
        self.binding_alpha.contains_key(&inst.material_offset)
    }

    pub(super) fn any_alpha(&self) -> bool {
        !self.binding_alpha.is_empty()
    }

    pub(super) fn has_cached_hdri(&self, path: &Path) -> bool {
        self.env_map
            .as_ref()
            .is_some_and(|(cached, _, _)| cached == path)
            && self
                .ibl_resources
                .as_ref()
                .is_some_and(|(cached, _)| cached == path)
    }

    /// Load and cache an equirectangular HDRI environment map (`.exr`, `.hdr`, or `.png`)
    /// into Appendix A.3 slot `+3` (legacy equirectangular) and synchronously precompute
    /// Split-Sum IBL textures into slots `+11..+14` (0.00 ms steady-state per-frame cost).
    pub(super) fn ensure_hdri(
        &mut self,
        ctx: &mut Dx12Context,
        path: &Path,
    ) -> Result<HdriBinding> {
        let base2 = self.view_base + lighting::LIGHT_VIEWS;
        let equirect_srv = base2 + 3;
        let env_cube_srv = base2 + 11;
        let irradiance_srv = base2 + 12;
        let prefiltered_srv = base2 + 13;
        let brdf_lut_srv = base2 + 14;

        if let (Some((ref cached_eq, _, eq_max_mip)), Some((ref cached_ibl, ref ibl_res))) =
            (&self.env_map, &self.ibl_resources)
        {
            if cached_eq == path && cached_ibl == path {
                return Ok(HdriBinding {
                    equirect_srv,
                    equirect_max_mip: *eq_max_mip,
                    env_cube_srv,
                    irradiance_srv,
                    prefiltered_srv,
                    brdf_lut_srv,
                    prefiltered_max_mip: ibl_res.prefiltered_max_mip,
                });
            }
        }

        let loaded = hdri::load_hdri(path)?;
        let mip_count = loaded.mips.len() as u16;
        let max_mip = u32::from(mip_count.saturating_sub(1));
        let mut desc = texture_desc(
            loaded.width,
            loaded.height,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_RESOURCE_FLAG_NONE,
        );
        desc.MipLevels = mip_count;
        let tex = allocate(
            &ctx.device,
            &desc,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            "hdri_env_map",
        )?;

        let mut footprints = Vec::with_capacity(loaded.mips.len());
        let mut end = 0usize;
        for (i, _) in loaded.mips.iter().enumerate() {
            let off = end.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize);
            let fp = Footprint::at(&ctx.device, &tex, i as u32, off as u64);
            end = off + fp.len();
            footprints.push(fp);
        }
        let mut staging_bytes = vec![0u8; end];
        for ((_, _, pixels), fp) in loaded.mips.iter().zip(&footprints) {
            let raw: &[u8] = bytemuck::cast_slice(pixels);
            let off = fp.layout.Offset as usize;
            let dst = &mut staging_bytes[off..off + fp.len()];
            if fp.row == fp.stride() {
                dst.copy_from_slice(raw);
            } else {
                for (src_row, dst_row) in raw
                    .chunks_exact(fp.row)
                    .zip(dst.chunks_exact_mut(fp.stride()))
                {
                    dst_row[..src_row.len()].copy_from_slice(src_row);
                }
            }
        }
        let upload_buf = create_upload_buffer(&ctx.device, &staging_bytes, "hdri_staging")?;
        let allocator: ID3D12CommandAllocator = unsafe {
            ctx.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }?;
        let list: ID3D12GraphicsCommandList = unsafe {
            ctx.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }?;
        for fp in &footprints {
            fp.copy(&list, &tex, &upload_buf, true);
        }
        record_transition(
            &list,
            &tex,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
        );
        unsafe {
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            ctx.queue.ExecuteCommandLists(&[Some(cl)]);
            let fence = ctx.fence_value + 1;
            ctx.queue
                .Signal(&ctx.fence, fence)
                .map_err(|e| ctx.classify_dx12_error("signal hdri upload", e))?;
            ctx.fence_value = fence;
            ctx.wait_until(fence, 30_000)?;
        }
        unsafe {
            ctx.device
                .CreateShaderResourceView(&tex, None, self.texture_heap.at(equirect_srv));
        }

        // Precompute M27 Split-Sum IBL cubemaps once per HDRI change (BRDF LUT generated once).
        if self.ibl_gen.is_none() {
            self.ibl_gen = Some(ibl::IblGenerator::new(&ctx.device, &self.dxc)?);
        }
        let ibl_gen = self.ibl_gen.as_ref().unwrap();
        if self.ibl_brdf_lut.is_none() {
            self.ibl_brdf_lut = Some(ibl_gen.generate_brdf_lut(ctx)?);
        }
        let brdf_lut = self.ibl_brdf_lut.as_ref().unwrap().clone();
        let ibl_res = ibl_gen.precompute_from_hdri(ctx, &loaded, brdf_lut)?;
        ibl_res.write_srvs(
            &ctx.device,
            ibl::IblSrvHandles {
                env_cube: self.texture_heap.at(env_cube_srv),
                irradiance: self.texture_heap.at(irradiance_srv),
                prefiltered: self.texture_heap.at(prefiltered_srv),
                brdf_lut: self.texture_heap.at(brdf_lut_srv),
            },
        );
        let prefiltered_max_mip = ibl_res.prefiltered_max_mip;

        self.env_map = Some((path.to_path_buf(), tex, max_mip));
        self.ibl_resources = Some((path.to_path_buf(), ibl_res));
        Ok(HdriBinding {
            equirect_srv,
            equirect_max_mip: max_mip,
            env_cube_srv,
            irradiance_srv,
            prefiltered_srv,
            brdf_lut_srv,
            prefiltered_max_mip,
        })
    }

    /// Execute staged texture copies immediately and reclaim staging buffers so
    /// giant multi-gigabyte worlds (e.g. Bistro 405 textures) stay within budget.
    pub(in crate::city) fn flush_staged_immediate(&mut self, ctx: &mut Dx12Context) -> Result<()> {
        if self.staged.is_empty() {
            return Ok(());
        }
        let allocator: ID3D12CommandAllocator = unsafe {
            ctx.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }?;
        let list: ID3D12GraphicsCommandList = unsafe {
            ctx.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }?;
        self.record_uploads(&list);
        let fence = ctx.fence_value + 1;
        unsafe {
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            ctx.queue.ExecuteCommandLists(&[Some(cl)]);
            ctx.queue
                .Signal(&ctx.fence, fence)
                .map_err(|e| ctx.classify_dx12_error("signal staged texture flush", e))?;
            ctx.fence_value = fence;
            ctx.wait_until(fence, 60_000)?;
        }
        self.submitted(&ctx.device, fence);
        self.collect(&ctx.device, fence);
        Ok(())
    }

    /// Copy sources submitted together have the same fence. Share their
    /// staging allocation, never the destination texture or its lifetime.
    fn add_textures(
        &mut self,
        d: &ID3D12Device,
        mut flush_ctx: Option<&mut Dx12Context>,
        textures: Vec<(String, ChunkCoord)>,
        sources: &Sources<'_>,
    ) -> Result<()> {
        let count = textures.len();
        let trace = count >= 512 && std::env::var_os("VECTIS_STARTUP_LOG").is_some();
        let start = std::time::Instant::now();
        let mut pending = textures.into_iter();
        let mut tails = Vec::new().into_iter();
        let mut next_report = 0;
        while !pending.as_slice().is_empty() {
            // Read small mip tails in parallel. Keep the descriptor order stable
            // and bound temporary data even when streaming a whole city block.
            if let Some(vt) = &self.vt {
                if tails.len() == 0 {
                    let entries = pending.as_slice();
                    let hd = self.hd.as_ref().context("VT requires a BC7 manifest")?;
                    let catalog = &self.library.catalog.textures;
                    let excluded = &vt.excluded;
                    if trace && count - entries.len() >= next_report {
                        eprintln!(
                            "  VT mip tails {}/{} ({:.2}s)",
                            count - entries.len(),
                            count,
                            start.elapsed().as_secs_f64()
                        );
                        next_report += 1024;
                    }
                    tails = vt_source::parallel_read(
                        &entries[..entries.len().min(512)],
                        |(hash, _)| {
                            let meta = catalog.get(hash).context("missing VT catalog entry")?;
                            ensure!(
                                meta.sha256 == *hash && meta.width != 0 && meta.height != 0,
                                "invalid VT binding {hash}"
                            );
                            if excluded.contains(hash) {
                                return Ok(None);
                            }
                            hd.read_tail(hash, meta.color_space == world::ColorSpace::Srgb)
                                .map(Some)
                        },
                    )?
                    .into_iter();
                }
            }
            let mut bytes = Vec::new();
            let mut batch = Vec::new();
            let mut total = 0;
            for (hash, chunk) in pending.by_ref() {
                let owned;
                let t = if self.vt.is_some() {
                    None
                } else if let Some(t) = sources.tex.get(hash.as_str()) {
                    Some(*t)
                } else {
                    owned = world::load_and_validate_texture_asset(&self.library.root, &hash)?;
                    Some(&owned)
                };
                let srgb = if let Some(t) = t {
                    let m = &t.metadata;
                    ensure!(hash == m.texture_hash, "texture binding mismatch");
                    ensure!(m.width != 0 && m.height != 0, "empty texture");
                    m.color_space == world::ColorSpace::Srgb
                } else {
                    self.library.catalog.textures[&hash].color_space == world::ColorSpace::Srgb
                };
                let (desc, bc7, virtual_image) =
                    if let Some((image, pixels)) = tails.next().flatten() {
                        (vt::tail_desc(&image), Some(pixels), Some(image))
                    } else if let Some(hd) = &self.hd {
                        let (desc, pixels) = hd.read(&hash, srgb)?;
                        (desc, Some(pixels), None)
                    } else {
                        let m = &t.context("missing RGBA8 texture")?.metadata;
                        let format = match m.color_space {
                            world::ColorSpace::Srgb => DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
                            world::ColorSpace::Linear => DXGI_FORMAT_R8G8B8A8_UNORM,
                        };
                        let mut desc =
                            texture_desc(m.width, m.height, format, D3D12_RESOURCE_FLAG_NONE);
                        desc.MipLevels = (m.width.max(m.height).ilog2() + 1) as u16;
                        (desc, None, None)
                    };
                let (texture, allocation) = if let Some(vt) = &mut self.vt {
                    vt.allocate_tail(d, &desc)?
                } else {
                    let texture = allocate(
                        d,
                        &desc,
                        D3D12_HEAP_TYPE_DEFAULT,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        &hash,
                    )?;
                    let allocation = size(d, &texture);
                    (texture, allocation)
                };
                total += allocation;
                ensure!(
                    total <= self.budget.saturating_sub(self.stats.bytes),
                    "GPU scene budget exhausted ({} + {total} > {})",
                    self.stats.bytes,
                    self.budget
                );
                let data = if let Some(pixels) = bc7 {
                    mips::bc7(d, &texture, &pixels, &mut bytes)?
                } else {
                    mips::prepare(
                        d,
                        &texture,
                        &t.context("missing RGBA8 texture")?.rgba8_pixels,
                        srgb,
                        &mut bytes,
                    )?
                };
                batch.push((hash, chunk, texture, allocation, data, virtual_image));
                // Bound temporary host storage even on a full-world reload.
                if bytes.len() >= 4 << 20 || (self.vt.is_some() && tails.len() == 0) {
                    break;
                }
            }
            let source = create_upload_buffer(d, &bytes, "texture uploads")?;
            let staging = size(d, &source);
            self.reserve(total + staging)?;
            self.stats.uploading += staging;
            let mut copies = Vec::with_capacity(batch.len());
            for (hash, chunk, texture, allocation_bytes, data, virtual_image) in batch {
                let descriptor = self.descriptors.take(1)?.start;
                if let Some(vt) = &mut self.vt {
                    vt.bind(descriptor, virtual_image)?;
                }
                unsafe {
                    d.CreateShaderResourceView(&texture, None, self.texture_heap.at(descriptor))
                };
                copies.push(TextureCopy {
                    target: texture.clone(),
                    levels: data.levels,
                });
                self.stats.texture_uploads += 1;
                self.stats.upload_bytes += data.payload;
                let upload = Transfer {
                    op: "upload",
                    hash: hash.clone(),
                    bytes: data.payload,
                    chunk,
                    descriptor,
                    allocation_bytes,
                    generation: self.stats.texture_uploads,
                    fence: 0,
                    completed: None,
                };
                self.textures.insert(hash, Image { texture, upload });
            }
            self.staged.push(Upload { source, copies });
            // Allow one submission for small compressed tails when there is
            // ample budget. Avoid stalling the first frame on a mid-batch fence.
            let threshold = if self.render_pack.is_some()
                && self.budget.saturating_sub(self.stats.bytes) >= 128 << 20
            {
                96 << 20
            } else {
                INCREMENTAL_STAGING_FLUSH_BYTES
            };
            if self.stats.uploading >= threshold && !pending.as_slice().is_empty() {
                if let Some(ctx) = flush_ctx.as_deref_mut() {
                    self.flush_staged_immediate(ctx)?;
                }
            }
        }
        Ok(())
    }

    fn geometry(&mut self, hash: &str, s: &Sources<'_>) -> Result<()> {
        if self.meshes.contains_key(hash) {
            return Ok(());
        }
        let (vb, ib, primitives) =
            if let Some((v, i, n)) = self.render_pack.as_mut().and_then(|p| p.mesh(hash)) {
                (self.arenas[VERTEX].push(v)?, self.arenas[INDEX].push(i)?, n)
            } else {
                let owned;
                let g = if let Some(g) = s.geo.get(hash) {
                    *g
                } else {
                    owned = world::load_and_validate_geometry_asset(&self.library.root, hash)?;
                    &owned.asset
                };
                let (vertices, indices) = mesh_data(g)?;
                (
                    self.arenas[VERTEX].push(&vertices)?,
                    self.arenas[INDEX].push(&indices)?,
                    g.submeshes.len(),
                )
            };
        self.stats.geometry_uploads += 1;
        self.stats.upload_bytes +=
            vb.length as u64 * size_of::<Vertex>() as u64 + ib.length as u64 * 4;
        self.meshes.insert(
            hash.to_owned(),
            Mesh {
                vb,
                ib,
                page_key: self
                    .library
                    .mesh_keys
                    .get(hash)
                    .copied()
                    .unwrap_or(u32::MAX),
                primitives,
            },
        );
        Ok(())
    }

    fn material(&mut self, d: &ID3D12Device, hash: &str, s: &Sources<'_>) -> Result<u32> {
        if let Some(r) = self.materials.get(hash) {
            return Ok(r.start);
        }
        let owned;
        let m = if let Some(m) = self
            .render_pack
            .as_ref()
            .and_then(|p| p.materials.get(hash))
        {
            owned = m.clone();
            &owned
        } else if let Some(v) = s.mat.get(hash) {
            *v
        } else {
            owned = world::load_and_validate_material_asset(&self.library.root, hash)?.0;
            &owned
        };
        let mut resolve_slot =
            |binding: &Option<world::MaterialTextureBinding>| -> Result<(u32, u32, u32)> {
                if let Some(tb) = binding {
                    let desc = self
                        .textures
                        .get(&tb.texture_hash)
                        .with_context(|| format!("missing texture binding {}", tb.texture_hash))?
                        .upload
                        .descriptor;
                    let smp = self.sampler(d, tb.sampler)?;
                    Ok((desc, smp, tb.uv_set))
                } else {
                    Ok((u32::MAX, 0, 0))
                }
            };
        let (base_tex, base_smp, base_uv) = resolve_slot(&m.base_color_texture)?;
        let (mr_tex, mr_smp, mr_uv) = resolve_slot(&m.metallic_roughness_texture)?;
        let (normal_tex, normal_smp, normal_uv) = resolve_slot(&m.normal_texture)?;
        let (occ_tex, occ_smp, occ_uv) = resolve_slot(&m.occlusion_texture)?;
        let (emissive_tex, emissive_smp, emissive_uv) = resolve_slot(&m.emissive_texture)?;

        let uv_sets = (base_uv & 3)
            | ((mr_uv & 3) << 2)
            | ((normal_uv & 3) << 4)
            | ((occ_uv & 3) << 6)
            | ((emissive_uv & 3) << 8);
        let alpha = match m.alpha_mode {
            world::AlphaMode::Opaque => 0,
            world::AlphaMode::Mask => MAT_FLAG_ALPHA_MASK,
            world::AlphaMode::Blend => MAT_FLAG_ALPHA_BLEND,
        };
        let mut flags = alpha;
        if m.double_sided {
            flags |= MAT_FLAG_DOUBLE_SIDED;
        }
        let r = self.arenas[MATERIAL].push(&[Material {
            base_color_factor: m.base_color_factor,
            emissive_and_cutoff: [
                m.emissive_factor[0] * m.emissive_strength,
                m.emissive_factor[1] * m.emissive_strength,
                m.emissive_factor[2] * m.emissive_strength,
                m.alpha_cutoff,
            ],
            pbr_params: [
                m.metallic_factor,
                m.roughness_factor,
                m.normal_scale,
                m.occlusion_strength,
            ],
            base_tex,
            base_smp,
            mr_tex,
            mr_smp,
            normal_tex,
            normal_smp,
            occ_tex,
            occ_smp,
            emissive_tex,
            emissive_smp,
            uv_sets,
            flags,
        }])?;
        if alpha != 0 {
            self.material_alpha.insert(r.start, alpha);
        }
        self.materials.insert(hash.to_owned(), r);
        self.stats.material_uploads += 1;
        self.stats.upload_bytes += size_of::<Material>() as u64;
        Ok(r.start)
    }

    fn bind_materials(
        &mut self,
        d: &ID3D12Device,
        asset: &str,
        hashes: &[String],
        sources: &Sources<'_>,
    ) -> Result<()> {
        let mut slots = Vec::with_capacity(hashes.len());
        let mut alpha = 0;
        for hash in hashes {
            let slot = self.material(d, hash, sources)?;
            alpha |= self.material_alpha.get(&slot).copied().unwrap_or(0);
            slots.push(slot);
        }
        let r = self.arenas[BINDING].push(&slots)?;
        self.stats.upload_bytes += r.length as u64 * 4;
        if alpha != 0 {
            self.binding_alpha.insert(r.start, alpha);
        }
        self.bindings.insert(asset.to_owned(), r);
        Ok(())
    }
}

impl Storage {
    pub(in crate::city) fn next_submit_fence(&self) -> u64 {
        self.last.direct.saturating_add(1)
    }
    pub(in crate::city) fn retire_fence_for_streaming(&self) -> Fences {
        if !self.staged_buffers.is_empty() || !self.staged.is_empty() {
            Fences::direct(self.last.direct.saturating_add(1))
        } else {
            self.last
        }
    }
    pub(in crate::city) fn retire_slot_at(&mut self, index: usize, r: Range, fence: Fences) {
        if r.length == 0 {
            return;
        }
        let n = self.arenas[index].stride as u64 * r.length as u64;
        self.retired.enqueue(fence, n, Allocation::Slots(index, r));
        self.stats.pending = self.retired.bytes();
    }
    pub(in crate::city) fn retire_streaming_slot(&mut self, index: usize, r: Range) {
        let fence = self.retire_fence_for_streaming();
        self.retire_slot_at(index, r, fence);
    }
    pub(in crate::city) fn retire_chunk_slot(&mut self, slot: u32) {
        let fence = self.retire_fence_for_streaming();
        self.retired.enqueue(fence, 16, Allocation::ChunkSlot(slot));
        self.stats.pending = self.retired.bytes();
    }
    pub(in crate::city) fn rebuild_streaming_active_slots(
        &mut self,
        d: &ID3D12Device,
        ids: &[u32],
    ) -> Result<()> {
        let active = create_upload_buffer(
            d,
            if ids.is_empty() {
                &[0; 4]
            } else {
                bytemuck::cast_slice(ids)
            },
            "active slots",
        )?;
        self.reserve(size(d, &active))?;
        let old = std::mem::replace(&mut self.active, active);
        self.active_revision = self.active_revision.wrapping_add(1);
        let bytes = size(d, &old);
        self.stats.uploading += bytes;
        self.retired
            .enqueue(self.last, bytes, Allocation::Staging(old));
        self.stats.upload_bytes += (ids.len() * 4) as u64;
        self.stats.pending = self.retired.bytes();
        Ok(())
    }
    fn retire_slot(&mut self, index: usize, r: Range) {
        let n = self.arenas[index].stride as u64 * r.length as u64;
        self.retired
            .enqueue(self.last, n, Allocation::Slots(index, r));
    }
    /// A chunk change commonly removes hundreds of adjacent instances with
    /// the same last-use fence. Queue one retirement per contiguous range.
    fn retire_instances(&mut self, slots: &mut [u32]) {
        slots.sort_unstable();
        let mut remaining = slots.iter().copied().peekable();
        while let Some(start) = remaining.next() {
            let mut length = 1;
            while remaining.next_if_eq(&(start + length)).is_some() {
                length += 1;
            }
            self.retire_slot(INSTANCE, Range { start, length });
        }
    }

    fn upload_instances(&mut self, ids: &[&str], instances: &[Instance]) -> Result<()> {
        debug_assert_eq!(ids.len(), instances.len());
        let mut pos = 0;
        while pos < instances.len() {
            let arena = &mut self.arenas[INSTANCE];
            let count = arena.slots.first_run(instances.len() - pos)?;
            let range = arena.push(&instances[pos..pos + count])?;
            for slot in range.start..range.start + range.length {
                let old = self
                    .records
                    .insert(ids[pos].to_owned(), (slot, instances[pos]));
                if let Some((start, _)) = old {
                    self.retire_slot(INSTANCE, Range { start, length: 1 });
                }
                pos += 1;
            }
            self.stats.instance_uploads += count as u64;
            self.stats.upload_bytes += (count * size_of::<Instance>()) as u64;
        }
        Ok(())
    }
    pub fn collect(&mut self, d: &ID3D12Device, completed: u64) {
        for item in self.retired.collect(Fences::direct(completed)) {
            let bytes = match item {
                Allocation::Slots(index, r) => {
                    self.arenas[index].slots.give(r);
                    0
                }
                Allocation::ChunkSlot(slot) => {
                    if let Some(sw) = &mut self.streaming_world {
                        sw.free_chunk_slots.give(Range {
                            start: slot,
                            length: 1,
                        });
                    }
                    0
                }
                Allocation::Image(img) => {
                    let mut event = img.upload;
                    event.op = "release";
                    event.completed = Some(completed);
                    self.descriptors.give(Range {
                        start: event.descriptor,
                        length: 1,
                    });
                    let bytes = event.allocation_bytes;
                    if let Some(vt) = &mut self.vt {
                        vt.retire(event.descriptor, &img.texture);
                    }
                    drop(img.texture);
                    self.events.push(event);
                    bytes
                }
                Allocation::Staging(buf) => {
                    let n = size(d, &buf);
                    self.stats.uploading -= n;
                    n
                }
            };
            self.stats.bytes -= bytes;
            self.stats.reclaimed += bytes;
        }
        self.stats.pending = self.retired.bytes();
    }

    pub fn update<'a>(
        &mut self,
        ctx: &mut Dx12Context,
        completed: u64,
        entities: impl Iterator<Item = &'a SnapshotEntityRecord> + Clone,
        resident: &[ChunkCoord],
        sources: &Sources<'_>,
    ) -> Result<()> {
        self.update_with_rotations(ctx, completed, entities, None, resident, sources)
    }

    pub fn update_with_rotations<'a>(
        &mut self,
        ctx: &mut Dx12Context,
        completed: u64,
        entities: impl Iterator<Item = &'a SnapshotEntityRecord> + Clone,
        rotations: Option<&BTreeMap<String, [f64; 4]>>,
        resident: &[ChunkCoord],
        sources: &Sources<'_>,
    ) -> Result<()> {
        let d = ctx.device.clone();
        ensure!(
            self.staged.is_empty(),
            "submit staged texture copies before changing residency"
        );
        let mut assets = BTreeMap::new();
        let mut names = HashSet::with_capacity(entities.size_hint().0);
        for e in entities.clone() {
            ensure!(
                names.insert(e.entity_id.as_str()),
                "duplicate entity {}",
                e.entity_id
            );
            assets.entry(e.asset.as_str()).or_insert(e.home_chunk);
        }
        let mut geom = BTreeSet::new();
        let mut mat = BTreeSet::new();
        let mut tex = BTreeSet::new();
        let mut new_textures = Vec::new();
        for (&a, &home) in &assets {
            let b = self
                .library
                .catalog
                .assets
                .get(a)
                .context("unknown render asset")?;
            geom.insert(b.geometry_hash.clone());
            if let Some(h) = self.library.far.get(a) {
                geom.insert(h.clone());
            }
            mat.extend(b.submesh_materials.iter().cloned());
            for hash in &b.texture_hashes {
                if tex.insert(hash.clone()) && !self.textures.contains_key(hash) {
                    new_textures.push((hash.clone(), home));
                }
            }
        }
        for (_, mut image) in self.textures.extract_if(.., |k, _| !tex.contains(k)) {
            image.upload.fence = self.last.direct;
            self.retired.enqueue(
                self.last,
                image.upload.allocation_bytes,
                Allocation::Image(image),
            );
        }
        let mut removed = Vec::new();
        for (_, m) in self.meshes.extract_if(.., |k, _| !geom.contains(k)) {
            removed.push((VERTEX, m.vb));
            removed.push((INDEX, m.ib));
        }
        for (_, r) in self.materials.extract_if(.., |k, _| !mat.contains(k)) {
            self.material_alpha.remove(&r.start);
            removed.push((MATERIAL, r));
        }
        for (_, r) in self
            .bindings
            .extract_if(.., |k, _| !assets.contains_key(k.as_str()))
        {
            self.binding_alpha.remove(&r.start);
            removed.push((BINDING, r));
        }
        let mut vacated: Vec<_> = self
            .records
            .extract_if(.., |k, _| !names.contains(k.as_str()))
            .map(|(_, (slot, _))| slot)
            .collect();
        let mut active_changed = !vacated.is_empty();
        self.retire_instances(&mut vacated);
        for (heap, r) in removed {
            self.retire_slot(heap, r);
        }
        self.collect(&d, completed);
        for hash in geom {
            self.geometry(&hash, sources)?;
        }
        if let Some(pack) = &mut self.render_pack {
            pack.finish_upload();
        }
        self.add_textures(&d, Some(ctx), new_textures, sources)?;
        for &asset in assets.keys() {
            if self.bindings.contains_key(asset) {
                continue;
            }
            let b = &self.library.catalog.assets[asset];
            let hashes = b.submesh_materials.clone();
            ensure!(
                self.meshes[&b.geometry_hash].primitives == hashes.len(),
                "primitive bindings mismatch"
            );
            if let Some(f) = self.library.far.get(asset) {
                ensure!(
                    self.meshes[f].primitives == hashes.len(),
                    "far primitive bindings mismatch"
                );
            }
            self.bind_materials(&d, asset, &hashes, sources)?;
        }
        // Resolve immutable draw ranges once per asset, not once per instance.
        let mut draws = HashMap::with_capacity(assets.len());
        for &asset in assets.keys() {
            let b = &self.library.catalog.assets[asset];
            let near = self.meshes[&b.geometry_hash].draw();
            let far = self.library.far.get(asset).map(|h| self.meshes[h].draw());
            draws.insert(asset, (self.bindings[asset].start, near, far));
        }
        // Bound temporary CPU space. Occupied slots remain untouched until
        // their own fence completes, even for same-ID transform edits.
        const BATCH: usize = 512;
        let mut ids = Vec::with_capacity(BATCH);
        let mut changes = Vec::with_capacity(BATCH);
        let mut next_rotations = BTreeMap::new();
        for e in entities {
            let &(binding, near, far) = &draws[e.asset.as_str()];
            let rot = rotations
                .and_then(|m| m.get(&e.entity_id).copied())
                .unwrap_or(vectis_protocol::IDENTITY_ROTATION_XYZW);
            let inst = self
                .library
                .instance_with_rotation(e, rot, binding, near, far)?;
            if !vectis_protocol::is_identity_rotation(&rot) {
                next_rotations.insert(e.entity_id.clone(), rot);
            }
            // A persistent ID may survive a transform or material edit. Never overwrite a
            // GPU slot referenced by an in-flight indirect command.
            if self
                .records
                .get(&e.entity_id)
                .is_some_and(|(_, old)| *old == inst)
            {
                continue;
            }
            active_changed = true;
            ids.push(e.entity_id.as_str());
            changes.push(inst);
            if changes.len() == BATCH {
                self.upload_instances(&ids, &changes)?;
                ids.clear();
                changes.clear();
            }
        }
        self.upload_instances(&ids, &changes)?;
        if active_changed {
            self.rebuild_active_slots(&d)?;
        }
        self.rotations = next_rotations;
        self.entities.clear();
        self.resident = resident.to_vec();
        let completed_now = unsafe { ctx.fence.GetCompletedValue() };
        self.collect(&d, completed_now);
        Ok(())
    }

    pub(super) fn blend_commands(
        &self,
        origins: &[[f32; 4]],
        frustum: &vectis_math::Frustum,
        fallback: Option<&BTreeSet<u32>>,
    ) -> Vec<Command> {
        match &self.packed_blend {
            Some(queue) => packed_blend::commands(queue, origins, frustum),
            None => vectis_render::scene::blend_commands(
                &self.blend_instances,
                origins,
                frustum,
                fallback,
            ),
        }
    }

    // Track just the candidates when slots change, so each frame only has to
    // classify and sort these instances, even for a large opaque scene.
    fn rebuild_blend_instances(&mut self) {
        self.blend_instances.clear();
        if self
            .binding_alpha
            .values()
            .any(|a| a & MAT_FLAG_ALPHA_BLEND != 0)
        {
            self.blend_instances.extend(
                self.records
                    .values()
                    .filter(|(_, i)| {
                        self.binding_alpha
                            .get(&i.material_offset)
                            .is_some_and(|a| a & MAT_FLAG_ALPHA_BLEND != 0)
                    })
                    .copied(),
            );
        }
    }

    fn rebuild_active_slots(&mut self, d: &ID3D12Device) -> Result<()> {
        let ids: Vec<_> = self.records.values().map(|&(i, _)| i).collect();
        let active = create_upload_buffer(
            d,
            if ids.is_empty() {
                &[0; 4]
            } else {
                bytemuck::cast_slice(&ids)
            },
            "active slots",
        )?;
        self.reserve(size(d, &active))?;
        self.rebuild_blend_instances();
        let old = std::mem::replace(&mut self.active, active);
        self.active_revision = self.active_revision.wrapping_add(1);
        let bytes = size(d, &old);
        self.stats.uploading += bytes;
        self.retired
            .enqueue(self.last, bytes, Allocation::Staging(old));
        self.stats.upload_bytes += (ids.len() * 4) as u64;
        Ok(())
    }

    fn ensure_asset_resident(
        &mut self,
        d: &ID3D12Device,
        asset: &str,
        home: ChunkCoord,
        sources: &Sources<'_>,
    ) -> Result<()> {
        if self.bindings.contains_key(asset) {
            return Ok(());
        }
        let b = self
            .library
            .catalog
            .assets
            .get(asset)
            .context("unknown dynamic render asset")?;
        let geom_hash = b.geometry_hash.clone();
        let far_hash = self.library.far.get(asset).cloned();
        let submesh_materials = b.submesh_materials.clone();
        let new_textures: Vec<_> = b
            .texture_hashes
            .iter()
            .filter(|h| !self.textures.contains_key(*h))
            .map(|h| (h.clone(), home))
            .collect();
        self.geometry(&geom_hash, sources)?;
        if let Some(fh) = &far_hash {
            self.geometry(fh, sources)?;
        }
        if !new_textures.is_empty() {
            self.add_textures(d, None, new_textures, sources)?;
        }
        ensure!(
            self.meshes[&geom_hash].primitives == submesh_materials.len(),
            "primitive bindings mismatch"
        );
        if let Some(fh) = &far_hash {
            ensure!(
                self.meshes[fh].primitives == submesh_materials.len(),
                "far primitive bindings mismatch"
            );
        }
        self.bind_materials(d, asset, &submesh_materials, sources)
    }

    /// Fast M15/M16 dynamic-body add/update/remove path: upserts dynamic entities
    /// (updating existing instances via fenced slots or inserting newly spawned
    /// entities such as wheels or 7 ragdoll limbs) and retires removed entity slots
    /// without rescanning static instances or evicting static/shared assets.
    /// Returns `true` if any GPU instance slot or active slot table changed.
    pub fn sync_dynamic_instances(
        &mut self,
        d: &ID3D12Device,
        completed: u64,
        upserts: &[SnapshotEntityRecord],
        remove_ids: &[&str],
        rotations: Option<&BTreeMap<String, [f64; 4]>>,
        sources: &Sources<'_>,
    ) -> Result<bool> {
        self.collect(d, completed);
        if upserts.is_empty() && remove_ids.is_empty() {
            return Ok(false);
        }
        let mut seen = HashSet::with_capacity(upserts.len());
        for e in upserts {
            ensure!(
                seen.insert(e.entity_id.as_str()),
                "duplicate dynamic entity {}",
                e.entity_id
            );
        }
        let track_entities = !self.entities.is_empty();
        let mut vacated = Vec::new();
        let mut removed_ids = HashSet::new();
        for &id in remove_ids {
            if seen.contains(id) {
                continue;
            }
            if let Some((slot, _)) = self.records.remove(id) {
                vacated.push(slot);
                removed_ids.insert(id);
            }
            self.rotations.remove(id);
        }
        let mut active_changed = !vacated.is_empty();
        if !vacated.is_empty() {
            self.retire_instances(&mut vacated);
        }
        let mut ids = Vec::with_capacity(upserts.len());
        let mut changes = Vec::with_capacity(upserts.len());
        let mut updated_map = HashMap::new();
        for e in upserts {
            self.library.register_dynamic_id(&e.entity_id)?;
            self.ensure_asset_resident(d, &e.asset, e.home_chunk, sources)?;
            let b = &self.library.catalog.assets[&e.asset];
            let binding = self.bindings[&e.asset].start;
            let near = self.meshes[&b.geometry_hash].draw();
            let far = self
                .library
                .far
                .get(&e.asset)
                .and_then(|h| self.meshes.get(h))
                .map(Mesh::draw);
            let rot = rotations
                .and_then(|m| m.get(&e.entity_id).copied())
                .or_else(|| self.rotations.get(&e.entity_id).copied())
                .unwrap_or(vectis_protocol::IDENTITY_ROTATION_XYZW);
            let inst = self
                .library
                .instance_with_rotation(e, rot, binding, near, far)?;
            if vectis_protocol::is_identity_rotation(&rot) {
                self.rotations.remove(&e.entity_id);
            } else {
                self.rotations.insert(e.entity_id.clone(), rot);
            }
            if track_entities {
                updated_map.insert(e.entity_id.as_str(), e);
            }
            if self
                .records
                .get(&e.entity_id)
                .is_some_and(|(_, old)| *old == inst)
            {
                continue;
            }
            active_changed = true;
            ids.push(e.entity_id.as_str());
            changes.push(inst);
        }
        if track_entities {
            if !removed_ids.is_empty() {
                self.entities
                    .retain(|ent| !removed_ids.contains(ent.entity_id.as_str()));
            }
            if !updated_map.is_empty() {
                for ent in &mut self.entities {
                    if let Some(fresh) = updated_map.remove(ent.entity_id.as_str()) {
                        *ent = fresh.clone();
                    }
                }
                for e in upserts {
                    if updated_map.remove(e.entity_id.as_str()).is_some() {
                        self.entities.push(e.clone());
                    }
                }
            }
        }
        if !changes.is_empty() {
            self.upload_instances(&ids, &changes)?;
        }
        if active_changed {
            self.rebuild_active_slots(d)?;
        }
        self.collect(d, completed);
        Ok(active_changed)
    }

    /// Fast M15 dynamic-body transform update/upsert path without rescanning static
    /// entities or reloading static assets. Returns `true` if any GPU instance slot changed.
    pub fn update_dynamic_instances(
        &mut self,
        d: &ID3D12Device,
        completed: u64,
        entities: &[SnapshotEntityRecord],
        rotations: Option<&BTreeMap<String, [f64; 4]>>,
    ) -> Result<bool> {
        self.sync_dynamic_instances(d, completed, entities, &[], rotations, &Sources::default())
    }

    pub fn record_uploads(&self, list: &ID3D12GraphicsCommandList) {
        for u in &self.staged {
            for copy in &u.copies {
                for level in &copy.levels {
                    level.copy(list, &copy.target, &u.source, true);
                }
                record_transition(
                    list,
                    &copy.target,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                );
            }
        }
        if !self.staged_buffers.is_empty() {
            if let Some([vb, ib]) = &self.packed_geometry {
                let mut has_vb = false;
                let mut has_ib = false;
                for u in &self.staged_buffers {
                    for c in &u.copies {
                        if c.target_is_index {
                            has_ib = true;
                        } else {
                            has_vb = true;
                        }
                    }
                }
                let vb_srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
                if has_vb {
                    record_transition(list, vb, vb_srv, D3D12_RESOURCE_STATE_COPY_DEST);
                }
                if has_ib {
                    record_transition(
                        list,
                        ib,
                        D3D12_RESOURCE_STATE_INDEX_BUFFER,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    );
                }
                for u in &self.staged_buffers {
                    for c in &u.copies {
                        let dst = if c.target_is_index { ib } else { vb };
                        unsafe {
                            list.CopyBufferRegion(dst, c.dst_offset, &u.source, c.src_offset, c.bytes);
                        }
                    }
                }
                if has_vb {
                    record_transition(list, vb, D3D12_RESOURCE_STATE_COPY_DEST, vb_srv);
                }
                if has_ib {
                    record_transition(
                        list,
                        ib,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_INDEX_BUFFER,
                    );
                }
            }
        }
    }
    pub fn submitted(&mut self, d: &ID3D12Device, fence: u64) {
        self.last = Fences::direct(fence);
        if let Some(sw) = &mut self.streaming_world {
            sw.mark_rings_submitted(fence);
        }
        if !self.staged.is_empty() {
            for t in self.textures.values_mut().filter(|t| t.upload.fence == 0) {
                t.upload.fence = fence;
                self.events.push(t.upload.clone());
            }
        }
        for u in self.staged.drain(..) {
            self.retired
                .enqueue(self.last, size(d, &u.source), Allocation::Staging(u.source));
        }
        for u in self.staged_buffers.drain(..) {
            if u.transient {
                self.retired
                    .enqueue(self.last, size(d, &u.source), Allocation::Staging(u.source));
            }
        }
        self.stats.pending = self.retired.bytes();
    }
    pub fn mapping(&self) -> BTreeMap<u32, String> {
        if let Some(sw) = &self.streaming_world {
            sw.cells
                .values()
                .flat_map(|cell| cell.instances.iter())
                .map(|inst| (inst.short_id, format!("n{}", inst.short_id)))
                .collect()
        } else {
            self.records
                .iter()
                .map(|(k, (_, inst))| (inst.short_id, k.clone()))
                .collect()
        }
    }
    pub fn commands(&self, origins: &[[f32; 4]], frustum: &vectis_math::Frustum) -> Vec<Command> {
        if let Some(sw) = &self.streaming_world {
            sw.cells
                .values()
                .flat_map(|cell| cell.iter_slot_instances())
                .filter_map(|(slot, i)| i.reference(slot, origins, frustum))
                .collect()
        } else {
            self.records
                .values()
                .filter_map(|(slot, i)| i.reference(*slot, origins, frustum))
                .collect()
        }
    }
    pub fn slot_table(&self) -> BTreeMap<u32, (String, Instance)> {
        if let Some(sw) = &self.streaming_world {
            sw.cells
                .values()
                .flat_map(|cell| cell.iter_slot_instances())
                .map(|(slot, i)| (slot, (format!("n{}", i.short_id), *i)))
                .collect()
        } else {
            self.records
                .iter()
                .map(|(id, (slot, i))| (*slot, (id.clone(), *i)))
                .collect()
        }
    }
}
impl Storage {
    pub fn texture_addresses(&self) -> BTreeSet<u32> {
        self.textures
            .values()
            .map(|img| img.upload.descriptor)
            .collect()
    }
}

#[test]
fn fragmented_instance_batches_preserve_single_slot_order() {
    let mut single = FreeList::new(32);
    single.take(32).unwrap();
    for (start, length) in [(6, 2), (0, 3), (11, 7), (29, 3)] {
        single.give(Range { start, length });
    }
    let mut batched = FreeList(single.0.clone());
    let expected: Vec<_> = (0..13).map(|_| single.take(1).unwrap().start).collect();
    let mut actual = Vec::new();
    while actual.len() < expected.len() {
        let len = batched.first_run(expected.len() - actual.len()).unwrap();
        let range = batched.take(len as u32).unwrap();
        actual.extend(range.start..range.start + range.length);
    }
    assert_eq!(actual, expected);
    assert_eq!(single.0, batched.0);
}
