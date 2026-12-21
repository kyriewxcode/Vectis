//! Unified Fixed-Budget DX12 Open-World Streaming Renderer.
//!
//! One unified pool architecture handles every open world (both high-instance
//! shared-geometry worlds like UE5 Big City and massive multi-tile worlds like
//! GTA6 250-tile fullmap):
//! - Fixed `DEFAULT` VRAM `vb_pool` & `ib_pool` + `UPLOAD` `INSTANCE`/`MATERIAL`/`BINDING`/`origins` pools
//! - Refcounted `ResidentMesh` & `ResidentMaterial` LRU cache with fence-deferred retirement
//! - Lazy BC7 VT mip-tail loading on first referenced `tex_id` (up to 200,000 textures)
//! - Async `CopyBufferRegion` staging uploads on the direct command list (zero `wait_until` stall)
//! - Automatic Cluster LOD / Virtual Geometry acceleration when `lod` is passed and total world fits pools
//! - Dynamic VSM shadows with `f64` cell origins and dirty-rect page invalidation
use super::*;
use crate::city::store::{
    full_scene::{self, shadow_lod},
    Arena, BufferCopy, BufferUpload, FreeList, Range, TextureCopy, Upload, BINDING, INSTANCE,
    MATERIAL,
};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::os::windows::fs::FileExt;
use vectis_math::DVec3;
use vectis_world::TextureSamplerDesc;

pub const DEFAULT_MAX_STREAMING_INSTANCES: u32 = 524_288;
pub const DEFAULT_MAX_STREAMING_CELLS: u32 = 512;
pub const DEFAULT_VERTEX_POOL_BYTES: u64 = 3_221_225_472; // 3.0 GiB (100.6M packed 32B vertices)
pub const DEFAULT_INDEX_POOL_BYTES: u64 = 1_288_490_188; // 1.2 GiB (322M u32 indices)
pub const DEFAULT_MAX_STREAMING_MATERIALS: u32 = 131_072;
pub const DEFAULT_MAX_STREAMING_BINDINGS: u32 = 524_288;
/// Hard DX12 single-buffer ceiling for the streaming vertex pool (< 4 GiB `u32::MAX`).
pub const MAX_VERTEX_POOL_BYTES: u64 = 3968u64 << 20;
/// Hard DX12 single-buffer ceiling for the streaming index pool (`2048 MiB`).
pub const MAX_INDEX_POOL_BYTES: u64 = 2048u64 << 20;

const LAZY_TAIL_STAGE_BATCH_BYTES: usize = 16 << 20;
const PRELOAD_BATCH_BYTES: usize = 32 << 20;
const MESH_STAGE_CHUNK_BYTES: usize = 64 << 20;
const MESH_STAGE_RING_SLOTS: usize = 4;
const MESH_STAGE_RING_SLOT_BYTES: usize = 24 << 20; // 4 x 24 MiB = 96 MiB persistent staging ring
const EAGER_VT_TAIL_LIMIT: u32 = 16_384;
const ACTIVE_RING_SLOTS: usize = 4;

#[derive(Clone, Debug)]
pub struct StreamingWorldConfig {
    pub budget_bytes: u64,
    pub max_active_instances: u32,
    pub max_resident_cells: u32,
    pub vertex_pool_bytes: u64,
    pub index_pool_bytes: u64,
    pub max_active_materials: u32,
    pub max_active_bindings: u32,
    pub debug: bool,
}

impl Default for StreamingWorldConfig {
    fn default() -> Self {
        Self {
            budget_bytes: 11u64 << 30, // 11 GiB default on 16 GiB GPU
            max_active_instances: DEFAULT_MAX_STREAMING_INSTANCES,
            max_resident_cells: DEFAULT_MAX_STREAMING_CELLS,
            vertex_pool_bytes: DEFAULT_VERTEX_POOL_BYTES,
            index_pool_bytes: DEFAULT_INDEX_POOL_BYTES,
            max_active_materials: DEFAULT_MAX_STREAMING_MATERIALS,
            max_active_bindings: DEFAULT_MAX_STREAMING_BINDINGS,
            debug: false,
        }
    }
}

/// CPU-decoded geometry payload for a mesh not yet resident on GPU (read off-thread from mesh_packs).
pub struct StreamingMeshPayload {
    pub mesh_id: u32,
    pub vertices: Vec<[u32; 8]>,
    pub indices: Vec<u32>,
}

/// Pre-read BC7 virtual texture mip-tail payload (read off-thread from `textures.json` sources).
pub struct StreamingVtTailPayload {
    pub tex_id: u32,
    pub tail_bytes: Vec<u8>,
}

/// Thread-safe helper to read and validate the resident BC7 mip-tail bytes for
/// a `textures.json` entry off the render thread for `StreamingCellPayload::vt_tails`.
pub fn read_streaming_vt_tail(
    path: &Path,
    width: u32,
    height: u32,
    srgb: bool,
    offset: u64,
) -> Result<Vec<u8>> {
    let source = vt_source::Source {
        path: path.to_owned(),
        width,
        height,
        srgb,
        offset,
    };
    source.tail()
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StreamingCellInstance {
    pub mesh_id: u32,
    pub short_id: u32,
    pub position: [f32; 3],
    pub scale: [f32; 3],
    pub rotation: [f32; 4],
    pub center: [f32; 3],
    pub extent: [f32; 3],
}
const _: () = assert!(size_of::<StreamingCellInstance>() == 72);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StreamingCellMeshRef {
    pub mesh_id: u32,
    pub max_scale: f32,
    pub max_extent: f32,
    pub instance_count: u32,
}
const _: () = assert!(size_of::<StreamingCellMeshRef>() == 16);

/// CPU-decoded spatial cell + any missing meshes/VT tails read asynchronously off-thread.
pub struct StreamingCellPayload {
    pub cell_id: u32,
    pub tier: u32,
    pub cx: i32,
    pub cz: i32,
    pub origin: DVec3,
    pub bounds_min: DVec3,
    pub bounds_max: DVec3,
    pub instances: Vec<StreamingCellInstance>,
    pub mesh_refs: Vec<StreamingCellMeshRef>,
    /// Pre-read vertex/index payloads for meshes needed by this cell that were not yet GPU-resident.
    pub meshes: Vec<StreamingMeshPayload>,
    /// Pre-read BC7 mip-tail payloads for textures needed by this cell that were not yet GPU-resident.
    pub vt_tails: Vec<StreamingVtTailPayload>,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct StreamingWorldStats {
    pub resident_cells: u32,
    pub tier_cells: [u32; 3],
    pub active_instances: u32,
    pub max_active_instances: u32,
    pub active_blend_instances: u32,
    pub resident_meshes: u32,
    pub cached_unreferenced_meshes: u32,
    pub active_vertices: u32,
    pub max_vertices: u32,
    pub active_indices: u32,
    pub max_indices: u32,
    pub active_materials: u32,
    pub max_materials: u32,
    pub resident_vt_tails: u32,
    pub mounted_total: u64,
    pub unmounted_total: u64,
    pub mesh_uploads_total: u64,
    pub mesh_evictions_total: u64,
    pub vsm_invalidations: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct WorldMesh {
    pack_id: u32,
    vertex_count: u32,
    index_count: u32,
    binding_first: u32,
    binding_count: u32,
    flags: u32,
    vertex_byte_offset: u64,
    index_byte_offset: u64,
    local_min: [f32; 3],
    local_max: [f32; 3],
}
const _: () = assert!(size_of::<WorldMesh>() == 64);

#[derive(serde::Deserialize)]
struct WorldJson {
    format: String,
    version: u32,
    mesh_count: u32,
    material_count: u32,
    binding_count: u32,
    texture_count: u32,
    total_vertices: u64,
    total_indices: u64,
    mesh_packs: Vec<String>,
}

pub(super) struct ResidentMesh {
    pub(super) mesh_id: u32,
    pub(super) refcount: u32,
    pub(super) pinned: bool,
    pub(super) vt_tails_ensured: bool,
    pub(super) vb_range: Range,
    pub(super) ib_range: Range,
    pub(super) bind_range: Range,
    pub(super) material_ids: Vec<u32>,
    pub(super) alpha_flags: u32,
    pub(super) lru_tick: u64,
    pub(super) unreferenced_fence: u64,
}

pub(super) struct ResidentMaterial {
    pub(super) material_id: u32,
    pub(super) refcount: u32,
    pub(super) pinned: bool,
    pub(super) mat_slot: u32,
    pub(super) lru_tick: u64,
    pub(super) unreferenced_fence: u64,
}

pub(super) struct MountedCell {
    pub(super) cell_id: u32,
    pub(super) tier: u32,
    #[allow(dead_code)]
    pub(super) cx: i32,
    #[allow(dead_code)]
    pub(super) cz: i32,
    pub(super) chunk_slot: u32,
    pub(super) arena_ranges: Vec<Range>,
    pub(super) unique_mesh_ids: Vec<u32>,
    pub(super) origin: DVec3,
    pub(super) bounds_min: DVec3,
    pub(super) bounds_max: DVec3,
    pub(super) instances: Vec<Instance>,
    pub(super) blend_instances: Vec<(u32, Instance)>,
    pub(super) mesh_refs: Vec<StreamingCellMeshRef>,
}

impl MountedCell {
    pub(super) fn iter_slot_instances(&self) -> impl Iterator<Item = (u32, &Instance)> {
        self.arena_ranges
            .iter()
            .flat_map(|r| r.start..r.start + r.length)
            .zip(self.instances.iter())
    }
}

pub(super) struct ActiveRingSlot {
    pub(super) buf: ID3D12Resource,
    mapped: std::ptr::NonNull<u8>,
    bytes: usize,
    last_fence: u64,
}

impl ActiveRingSlot {
    fn new(d: &ID3D12Device, bytes: u64, name: &str) -> Result<Self> {
        let len = bytes.max(4);
        let buf = allocate(
            d,
            &buffer_desc(len),
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            name,
        )?;
        let mut raw = std::ptr::null_mut();
        unsafe { buf.Map(0, Some(&D3D12_RANGE::default()), Some(&mut raw)) }?;
        let mapped = std::ptr::NonNull::new(raw.cast()).context("null active ring mapping")?;
        Ok(Self {
            buf,
            mapped,
            bytes: len as usize,
            last_fence: 0,
        })
    }

    fn write_ids(&mut self, ids: &[u32]) -> Result<()> {
        let bytes: &[u8] = if ids.is_empty() {
            &[0u8; 4]
        } else {
            bytemuck::cast_slice(ids)
        };
        ensure!(bytes.len() <= self.bytes, "active slots exceed ring buffer");
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped.as_ptr(), bytes.len());
        }
        Ok(())
    }
}

impl Drop for ActiveRingSlot {
    fn drop(&mut self) {
        unsafe {
            self.buf.Unmap(0, None);
        }
    }
}

pub(super) struct MeshStagingRingSlot {
    pub(super) buf: ID3D12Resource,
    mapped: std::ptr::NonNull<u8>,
    bytes: usize,
    used: usize,
    last_fence: u64,
}

impl MeshStagingRingSlot {
    fn new(d: &ID3D12Device, bytes: usize, name: &str) -> Result<Self> {
        let len = (bytes as u64).max(256);
        let buf = allocate(
            d,
            &buffer_desc(len),
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            name,
        )?;
        let mut raw = std::ptr::null_mut();
        unsafe { buf.Map(0, Some(&D3D12_RANGE::default()), Some(&mut raw)) }?;
        let mapped = std::ptr::NonNull::new(raw.cast()).context("null mesh staging ring mapping")?;
        Ok(Self {
            buf,
            mapped,
            bytes: len as usize,
            used: 0,
            last_fence: 0,
        })
    }

    fn write_slice(&mut self, data: &[u8]) -> Result<u64> {
        let off = self.used;
        ensure!(
            off.saturating_add(data.len()) <= self.bytes,
            "mesh staging ring slot overflow"
        );
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.mapped.as_ptr().add(off), data.len());
        }
        self.used = off
            .saturating_add(data.len())
            .next_multiple_of(256)
            .min(self.bytes);
        Ok(off as u64)
    }
}

impl Drop for MeshStagingRingSlot {
    fn drop(&mut self) {
        unsafe {
            self.buf.Unmap(0, None);
        }
    }
}

pub(super) struct StreamingWorldState {
    pub(super) max_resident_cells: u32,
    pub(super) has_lod: bool,
    world_meshes: Vec<WorldMesh>,
    world_materials: Vec<Material>,
    world_bindings: Vec<u32>,
    pack_files: Vec<File>,
    pub(super) resident_meshes: HashMap<u32, ResidentMesh>,
    pub(super) resident_materials: HashMap<u32, ResidentMaterial>,
    /// O(log N) LRU index of unreferenced (`refcount == 0 && !pinned`) resident meshes.
    pub(super) lru_meshes: BTreeSet<(u64, u32)>,
    /// O(log N) LRU index of unreferenced (`refcount == 0 && !pinned`) resident materials.
    pub(super) lru_materials: BTreeSet<(u64, u32)>,
    lru_clock: u64,
    pub(super) cells: BTreeMap<u32, MountedCell>,
    pub(super) free_chunk_slots: FreeList,
    pub(super) slot_origins: Vec<DVec3>,
    pub(super) vb_free_list: FreeList,
    pub(super) ib_free_list: FreeList,
    pub(super) shadow_lod: shadow_lod::Shadows,
    pub(super) vt_sources: Vec<vt_source::Source>,
    pub(super) vt_tail_loaded: Vec<bool>,
    pub(super) vt_tail_textures: Vec<Option<ID3D12Resource>>,
    pub(super) lazy_vt_tail_bytes: u64,
    pub(super) pending_vt_tail_bytes: Vec<u8>,
    pub(super) pending_vt_tail_copies: Vec<TextureCopy>,
    pub(super) active_ring: Vec<ActiveRingSlot>,
    pub(super) active_ring_current: usize,
    pub(super) active_ids_scratch: Vec<u32>,
    pub(super) mesh_staging_ring: Vec<MeshStagingRingSlot>,
    pub(super) mesh_staging_ring_disabled: bool,
    pub(super) blend_dirty: bool,
    pub(super) pending_vsm_mounted: Vec<u32>,
    pub(super) pending_vsm_unmounted: Vec<u32>,
    pub(super) pending_vsm_dirty_aabbs: Vec<(u32, DVec3, DVec3)>,
    pub(super) dirty: bool,
    pub(super) stats: StreamingWorldStats,
}

impl StreamingWorldState {
    pub(super) fn origins(&self, camera: &Camera) -> Vec<[f32; 4]> {
        compute_cell_origins(&self.slot_origins, camera.position)
    }

    pub(super) fn mesh_binding_key(&self, mesh_id: u32) -> Option<usize> {
        self.world_meshes
            .get(mesh_id as usize)
            .map(|m| m.binding_first as usize)
    }

    pub(super) fn mark_rings_submitted(&mut self, fence: u64) {
        if let Some(slot) = self.active_ring.get_mut(self.active_ring_current) {
            slot.last_fence = slot.last_fence.max(fence);
        }
        for slot in &mut self.mesh_staging_ring {
            if slot.used > 0 {
                slot.last_fence = slot.last_fence.max(fence);
                slot.used = 0;
            }
        }
    }

    fn next_tick(&mut self) -> u64 {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_clock
    }

    fn insert_resident_material(&mut self, rm: ResidentMaterial) {
        if rm.refcount == 0 && !rm.pinned {
            self.lru_materials.insert((rm.lru_tick, rm.material_id));
        }
        self.resident_materials.insert(rm.material_id, rm);
    }

    fn acquire_material_ref(&mut self, mat_id: u32, tick: u64) {
        if let Some(rm) = self.resident_materials.get_mut(&mat_id) {
            if rm.refcount == 0 && !rm.pinned {
                self.lru_materials.remove(&(rm.lru_tick, mat_id));
            }
            rm.refcount += 1;
            rm.lru_tick = tick;
        }
    }

    fn release_material_ref(&mut self, mat_id: u32, fence: u64, tick: u64) {
        if let Some(rm) = self.resident_materials.get_mut(&mat_id) {
            let old_tick = rm.lru_tick;
            let was_zero = rm.refcount == 0;
            rm.refcount = rm.refcount.saturating_sub(1);
            rm.lru_tick = tick;
            if rm.refcount == 0 {
                rm.unreferenced_fence = rm.unreferenced_fence.max(fence);
                if !rm.pinned {
                    if was_zero {
                        self.lru_materials.remove(&(old_tick, mat_id));
                    }
                    self.lru_materials.insert((tick, mat_id));
                }
            }
        }
    }

    fn insert_resident_mesh(&mut self, rm: ResidentMesh) {
        if rm.refcount == 0 && !rm.pinned {
            self.lru_meshes.insert((rm.lru_tick, rm.mesh_id));
        }
        self.resident_meshes.insert(rm.mesh_id, rm);
    }

    fn touch_resident_mesh(&mut self, mesh_id: u32, tick: u64) {
        if let Some(rm) = self.resident_meshes.get_mut(&mesh_id) {
            let old_tick = rm.lru_tick;
            rm.lru_tick = tick;
            if rm.refcount == 0 && !rm.pinned {
                self.lru_meshes.remove(&(old_tick, mesh_id));
                self.lru_meshes.insert((tick, mesh_id));
            }
        }
    }

    fn acquire_mesh_ref(&mut self, mesh_id: u32, tick: u64) {
        let rm = self.resident_meshes.get_mut(&mesh_id).unwrap();
        if rm.refcount == 0 {
            if !rm.pinned {
                self.lru_meshes.remove(&(rm.lru_tick, mesh_id));
            }
            self.stats.cached_unreferenced_meshes =
                self.stats.cached_unreferenced_meshes.saturating_sub(1);
        }
        rm.refcount += 1;
        rm.vt_tails_ensured = true;
        rm.lru_tick = tick;
    }

    fn release_mesh_ref(&mut self, mesh_id: u32, fence: u64, tick: u64) {
        if let Some(rm) = self.resident_meshes.get_mut(&mesh_id) {
            let old_tick = rm.lru_tick;
            let was_zero = rm.refcount == 0;
            rm.refcount = rm.refcount.saturating_sub(1);
            rm.lru_tick = tick;
            if rm.refcount == 0 {
                rm.unreferenced_fence = rm.unreferenced_fence.max(fence);
                if !was_zero {
                    self.stats.cached_unreferenced_meshes += 1;
                }
                if !rm.pinned {
                    if was_zero {
                        self.lru_meshes.remove(&(old_tick, mesh_id));
                    }
                    self.lru_meshes.insert((tick, mesh_id));
                }
            }
        }
    }

    fn mesh_staging_ring_has_room(&self, completed: u64, bytes: usize) -> bool {
        bytes <= MESH_STAGE_RING_SLOT_BYTES
            && self
                .mesh_staging_ring
                .iter()
                .any(|s| s.last_fence <= completed && s.used.saturating_add(bytes) <= s.bytes)
    }
}

pub(super) fn compute_cell_origins(slot_origins: &[DVec3], camera_pos: DVec3) -> Vec<[f32; 4]> {
    slot_origins
        .iter()
        .map(|o| {
            [
                (o.x - camera_pos.x) as f32,
                (o.y - camera_pos.y) as f32,
                (o.z - camera_pos.z) as f32,
                0.0,
            ]
        })
        .collect()
}

fn read_exact_at(file: &File, offset: u64, mut dst: &mut [u8]) -> Result<()> {
    let mut pos = offset;
    while !dst.is_empty() {
        let n = file.seek_read(dst, pos)?;
        ensure!(n > 0, "unexpected EOF reading mesh pack at offset {pos}");
        pos += n as u64;
        dst = &mut dst[n..];
    }
    Ok(())
}

fn read_mesh_from_pack(file: &File, wm: &WorldMesh) -> Result<(Vec<[u32; 8]>, Vec<u32>)> {
    let mut vertices = vec![[0u32; 8]; wm.vertex_count as usize];
    let mut indices = vec![0u32; wm.index_count as usize];
    read_exact_at(
        file,
        wm.vertex_byte_offset,
        bytemuck::cast_slice_mut(&mut vertices),
    )?;
    read_exact_at(
        file,
        wm.index_byte_offset,
        bytemuck::cast_slice_mut(&mut indices),
    )?;
    Ok((vertices, indices))
}

fn synthesize_mesh_refs(instances: &[StreamingCellInstance]) -> Vec<StreamingCellMeshRef> {
    let mut map: BTreeMap<u32, (f32, f32, u32)> = BTreeMap::new();
    for inst in instances {
        let scale = inst.scale.into_iter().map(f32::abs).fold(0.0f32, f32::max);
        let extent = inst
            .extent
            .into_iter()
            .map(f32::abs)
            .fold(0.0f32, f32::max);
        let entry = map.entry(inst.mesh_id).or_insert((0.0, 0.0, 0));
        entry.0 = entry.0.max(scale);
        entry.1 = entry.1.max(extent);
        entry.2 = entry.2.saturating_add(1);
    }
    map.into_iter()
        .map(
            |(mesh_id, (max_scale, max_extent, instance_count))| StreamingCellMeshRef {
                mesh_id,
                max_scale,
                max_extent,
                instance_count,
            },
        )
        .collect()
}

fn collect_material_textures(mat: &Material, out: &mut Vec<u32>) {
    for tex in [
        mat.base_tex,
        mat.mr_tex,
        mat.normal_tex,
        mat.occ_tex,
        mat.emissive_tex,
    ] {
        if tex != u32::MAX {
            out.push(tex);
        }
    }
}

fn resolve_vt_index_path(dir: &Path) -> PathBuf {
    std::env::var_os("VECTIS_VT_INDEX")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| dir.join("textures.json"))
}

fn transition_pools_initial(
    ctx: &mut Dx12Context,
    vb: &ID3D12Resource,
    ib: &ID3D12Resource,
) -> Result<()> {
    let d = &ctx.device;
    let pool: ID3D12CommandAllocator =
        unsafe { d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }?;
    let list: ID3D12GraphicsCommandList =
        unsafe { d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &pool, None) }?;
    record_transition(
        &list,
        vb,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );
    record_transition(
        &list,
        ib,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_INDEX_BUFFER,
    );
    unsafe {
        list.Close()?;
        let cl: ID3D12CommandList = list.cast()?;
        ctx.queue.ExecuteCommandLists(&[Some(cl)]);
        let fence = ctx.fence_value + 1;
        ctx.queue
            .Signal(&ctx.fence, fence)
            .map_err(|e| ctx.classify_dx12_error("signal pool initial transition", e))?;
        ctx.fence_value = fence;
        ctx.wait_until(fence, 30_000)?;
    }
    Ok(())
}

/// Upload a sequence of `(dst_offset, src_data_slice)` chunks into a `DEFAULT` buffer
/// in bounded staging batches, transitioning `COMMON -> COPY_DEST -> final_state`.
fn upload_pool_batched(
    ctx: &mut Dx12Context,
    dst: &ID3D12Resource,
    final_state: D3D12_RESOURCE_STATES,
    mut write_chunks: impl FnMut(&mut Vec<u8>) -> Result<Vec<(u64, u64, u64)>>,
) -> Result<()> {
    let d = ctx.device.clone();
    let mut staging_bytes = Vec::new();
    let mut first_batch = true;
    loop {
        staging_bytes.clear();
        let copies = write_chunks(&mut staging_bytes)?;
        let done = copies.is_empty();
        if done {
            if first_batch {
                // Ensure the buffer still reaches final_state even if empty.
                let pool: ID3D12CommandAllocator =
                    unsafe { d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }?;
                let list: ID3D12GraphicsCommandList = unsafe {
                    d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &pool, None)
                }?;
                record_transition(&list, dst, D3D12_RESOURCE_STATE_COMMON, final_state);
                unsafe {
                    list.Close()?;
                    let cl: ID3D12CommandList = list.cast()?;
                    ctx.queue.ExecuteCommandLists(&[Some(cl)]);
                    let fence = ctx.fence_value + 1;
                    ctx.queue.Signal(&ctx.fence, fence)?;
                    ctx.fence_value = fence;
                    ctx.wait_until(fence, 60_000)?;
                }
            }
            break;
        }
        let src = create_upload_buffer(&d, &staging_bytes, "streaming preload staging")?;
        unsafe {
            let pool: ID3D12CommandAllocator =
                d.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            let list: ID3D12GraphicsCommandList =
                d.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &pool, None)?;
            if !first_batch {
                record_transition(&list, dst, final_state, D3D12_RESOURCE_STATE_COPY_DEST);
            }
            for (dst_off, src_off, len) in copies {
                list.CopyBufferRegion(dst, dst_off, &src, src_off, len);
            }
            record_transition(&list, dst, D3D12_RESOURCE_STATE_COPY_DEST, final_state);
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            ctx.queue.ExecuteCommandLists(&[Some(cl)]);
            let fence = ctx.fence_value + 1;
            ctx.queue.Signal(&ctx.fence, fence)?;
            ctx.fence_value = fence;
            ctx.wait_until(fence, 60_000)?;
        }
        first_batch = false;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PoolShortage {
    GeometryOrBindings,
    Materials,
    StagingBudget,
}

/// Zero-allocation pool fit check for a single mesh (avoids cloning 4 FreeList BTreeMaps!).
fn check_single_mesh_pools(
    vb_fl: &FreeList,
    ib_fl: &FreeList,
    bind_fl: &FreeList,
    mat_fl: &FreeList,
    wm: &WorldMesh,
    need_mats: u32,
    staging_bytes: u64,
    remaining_budget: u64,
) -> std::result::Result<(), PoolShortage> {
    if staging_bytes > remaining_budget {
        return Err(PoolShortage::StagingBudget);
    }
    if mat_fl.total_free() < need_mats {
        return Err(PoolShortage::Materials);
    }
    if !vb_fl.can_take(wm.vertex_count)
        || !ib_fl.can_take(wm.index_count)
        || !bind_fl.can_take(wm.binding_count)
    {
        return Err(PoolShortage::GeometryOrBindings);
    }
    Ok(())
}

fn dry_run_mount_pools(
    vb_fl: &FreeList,
    ib_fl: &FreeList,
    bind_fl: &FreeList,
    mat_fl: &FreeList,
    missing_meshes: &[&WorldMesh],
    need_mats: u32,
    staging_bytes: u64,
    remaining_budget: u64,
) -> std::result::Result<(), PoolShortage> {
    if staging_bytes > remaining_budget {
        return Err(PoolShortage::StagingBudget);
    }
    if mat_fl.total_free() < need_mats {
        return Err(PoolShortage::Materials);
    }
    if missing_meshes.is_empty() {
        return Ok(());
    }
    if missing_meshes.len() == 1 {
        return check_single_mesh_pools(
            vb_fl,
            ib_fl,
            bind_fl,
            mat_fl,
            missing_meshes[0],
            need_mats,
            staging_bytes,
            remaining_budget,
        );
    }
    let mut vb = vb_fl.clone();
    let mut ib = ib_fl.clone();
    let mut bind = bind_fl.clone();
    for wm in missing_meshes {
        if vb.take(wm.vertex_count).is_err()
            || ib.take(wm.index_count).is_err()
            || bind.take(wm.binding_count).is_err()
        {
            return Err(PoolShortage::GeometryOrBindings);
        }
    }
    Ok(())
}

impl Storage {
    /// Load streaming LOD table (`cluster-lod.vg-bin` or dense `.bin`) against
    /// preloaded unique meshes, pinning `packed_capacity` to a fixed ceiling and
    /// skipping `packed_micro` (hardware VisBuffer only).
    fn load_streaming_lod(
        &mut self,
        ctx: &mut Dx12Context,
        path: &Path,
        bindings: u32,
        unique_instances: &[Instance],
        max_active_instances: u32,
    ) -> Result<()> {
        let mut file = File::open(path)?;
        let bytes = file.metadata()?.len();
        ensure!(
            bytes.is_multiple_of(4) && bytes > u64::from(bindings) * 8 && bytes <= u32::MAX as u64,
            "invalid packed LOD table size"
        );
        ensure!(
            bytes <= self.budget - self.stats.bytes,
            "packed LOD table exceeds remaining scene budget"
        );
        let mut directory = vec![[0u32; 2]; bindings as usize];
        file.read_exact(bytemuck::cast_slice_mut(&mut directory))?;
        full_scene::validate_lod_directory(&directory, bytes / 4, unique_instances)?;
        if let Some(index) = &mut self.packed_pages {
            index.validate_with_mode(&directory, unique_instances, false)?;
        }
        let table =
            full_scene::upload_static(ctx, path, bytes, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE)?;
        let allocation = size(&ctx.device, &table);
        self.reserve(allocation)?;
        self.stats.upload_bytes += bytes;
        self.packed_lod = Some(mesh::Flight::packed(table, allocation));
        let kind = if self.packed_pages.is_some() {
            "roots and hierarchy"
        } else {
            "all clusters"
        };
        eprintln!(
            "[open-world] Resident LOD data ({kind}) {} MiB",
            allocation >> 20
        );
        let max_mesh_clusters = unique_instances
            .iter()
            .map(|inst| u64::from(directory[inst.material_offset as usize][1]))
            .max()
            .unwrap_or(64);
        let inst_cap = u64::from(max_active_instances).max(1);
        let clusters = inst_cap
            .saturating_mul(32)
            .max(max_mesh_clusters.saturating_mul(16))
            .clamp(65_536, 16_777_216);
        let batches = inst_cap
            .saturating_mul(8)
            .max(max_mesh_clusters.div_ceil(32).saturating_mul(16))
            .clamp(4_096, 4_194_304);
        self.packed_capacity = mesh::Capacity::from_limits(clusters, batches);
        self.packed_micro = None;
        Ok(())
    }

    /// Stage BC7 mip tails for `tex_ids` not yet resident, consuming pre-read
    /// `provided_tails` first (zero disk I/O!) and falling back to disk only on
    /// cache misses. Accumulates staging bytes inside `StreamingWorldState` so
    /// multiple cells mounted in one frame share ONE upload buffer on flush.
    fn stage_lazy_vt_tails(
        &mut self,
        d: &ID3D12Device,
        tex_ids: &[u32],
        provided_tails: &mut HashMap<u32, Vec<u8>>,
    ) -> Result<()> {
        let missing: Vec<u32> = {
            let sw = self
                .streaming_world
                .as_ref()
                .context("streaming world missing")?;
            if tex_ids.is_empty() || sw.vt_sources.is_empty() {
                return Ok(());
            }
            let mut seen = HashSet::new();
            let mut out = Vec::new();
            for &id in tex_ids {
                if id == u32::MAX {
                    continue;
                }
                let idx = id as usize;
                ensure!(
                    idx < sw.vt_sources.len(),
                    "texture index {id} exceeds texture_count {}",
                    sw.vt_sources.len()
                );
                if !sw.vt_tail_loaded[idx] && seen.insert(id) {
                    out.push(id);
                }
            }
            out
        };
        if missing.is_empty() {
            return Ok(());
        }

        // Partition into pre-read off-thread payloads vs rare disk fallback misses.
        let mut ready: Vec<(u32, vt_source::Source, Vec<u8>)> = Vec::with_capacity(missing.len());
        let mut disk_ids: Vec<u32> = Vec::new();
        let mut disk_sources: Vec<vt_source::Source> = Vec::new();
        {
            let sw = self.streaming_world.as_ref().unwrap();
            for &tex_id in &missing {
                let source = sw.vt_sources[tex_id as usize].clone();
                if let Some(raw) = provided_tails.remove(&tex_id) {
                    let expected = source.expected_tail_bytes();
                    ensure!(
                        raw.len() == expected,
                        "StreamingVtTailPayload byte length mismatch for tex_id {tex_id} (got {}, expected {expected})",
                        raw.len()
                    );
                    ready.push((tex_id, source, raw));
                } else {
                    disk_ids.push(tex_id);
                    disk_sources.push(source);
                }
            }
        }
        if !disk_sources.is_empty() {
            let disk_tails = vt_source::read_tails(&disk_sources)?;
            for ((tex_id, source), raw) in disk_ids
                .into_iter()
                .zip(disk_sources.into_iter())
                .zip(disk_tails.into_iter())
            {
                ready.push((tex_id, source, raw));
            }
        }

        for (tex_id, source, raw) in ready {
            let desc = vt::tail_desc(&source);
            let (tex, allocation_bytes) = if let Some(vt) = &mut self.vt {
                vt.bind(tex_id, Some(source))?;
                vt.allocate_tail(d, &desc)?
            } else {
                let tex = allocate(
                    d,
                    &desc,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    "lazy BC7 tail",
                )?;
                let allocation_bytes = size(d, &tex);
                (tex, allocation_bytes)
            };
            self.reserve(allocation_bytes)?;
            let mut pending_bytes = {
                let sw = self.streaming_world.as_mut().unwrap();
                std::mem::take(&mut sw.pending_vt_tail_bytes)
            };
            let mip = mips::bc7(d, &tex, &raw, &mut pending_bytes)?;
            unsafe {
                d.CreateShaderResourceView(&tex, None, self.texture_heap.at(tex_id));
            }
            self.stats.texture_uploads += 1;
            self.stats.upload_bytes += mip.payload;
            let should_flush = pending_bytes.len() >= LAZY_TAIL_STAGE_BATCH_BYTES;
            {
                let sw = self.streaming_world.as_mut().unwrap();
                sw.pending_vt_tail_bytes = pending_bytes;
                sw.pending_vt_tail_copies.push(TextureCopy {
                    target: tex.clone(),
                    levels: mip.levels,
                });
                sw.vt_tail_textures[tex_id as usize] = Some(tex);
                sw.vt_tail_loaded[tex_id as usize] = true;
                sw.lazy_vt_tail_bytes += allocation_bytes;
                sw.stats.resident_vt_tails += 1;
            }
            if should_flush {
                self.flush_pending_vt_tails(d)?;
            }
        }
        Ok(())
    }

    /// Commit any accumulated lazy BC7 VT tail copies into ONE staging upload buffer.
    fn flush_pending_vt_tails(&mut self, d: &ID3D12Device) -> Result<()> {
        let (bytes, copies) = {
            let Some(sw) = self.streaming_world.as_mut() else {
                return Ok(());
            };
            if sw.pending_vt_tail_copies.is_empty() {
                return Ok(());
            }
            (
                std::mem::take(&mut sw.pending_vt_tail_bytes),
                std::mem::take(&mut sw.pending_vt_tail_copies),
            )
        };
        let src = create_upload_buffer(d, &bytes, "lazy VT tail staging")?;
        let staging = size(d, &src);
        self.reserve(staging)?;
        self.stats.uploading += staging;
        self.staged.push(Upload {
            source: src,
            copies,
        });
        Ok(())
    }

    /// Lazily allocate the persistent 4 × 24 MiB ring-mapped mesh staging buffer
    /// on the first dynamic mesh upload (0 bytes allocated on preloaded LOD worlds
    /// like Big City, and safely skipped on tiny unit-test budgets < 512 MiB).
    fn ensure_mesh_staging_ring(&mut self, d: &ID3D12Device) -> Result<()> {
        let should_alloc = {
            let Some(sw) = self.streaming_world.as_mut() else {
                return Ok(());
            };
            if !sw.mesh_staging_ring.is_empty() || sw.mesh_staging_ring_disabled {
                return Ok(());
            }
            let ring_total = (MESH_STAGE_RING_SLOTS * MESH_STAGE_RING_SLOT_BYTES) as u64;
            let remaining = self.budget.saturating_sub(self.stats.bytes);
            if self.budget < (512 << 20) || remaining < ring_total.saturating_mul(2) {
                sw.mesh_staging_ring_disabled = true;
                false
            } else {
                true
            }
        };
        if !should_alloc {
            return Ok(());
        }
        let mut ring = Vec::with_capacity(MESH_STAGE_RING_SLOTS);
        let mut alloc_bytes = 0u64;
        for _ in 0..MESH_STAGE_RING_SLOTS {
            let slot = MeshStagingRingSlot::new(
                d,
                MESH_STAGE_RING_SLOT_BYTES,
                "streaming mesh staging ring",
            )?;
            alloc_bytes += size(d, &slot.buf);
            ring.push(slot);
        }
        self.reserve(alloc_bytes)?;
        self.streaming_world.as_mut().unwrap().mesh_staging_ring = ring;
        eprintln!(
            "[open-world] Allocated persistent mesh staging ring ({} x {} MiB = {} MiB)",
            MESH_STAGE_RING_SLOTS,
            MESH_STAGE_RING_SLOT_BYTES >> 20,
            alloc_bytes >> 20
        );
        Ok(())
    }

    /// O(log N) eviction of one fence-completed unreferenced (`refcount == 0 && !pinned`)
    /// `ResidentMaterial` with `lru_tick < before_tick`. Immediately reclaims its GPU slot
    /// (skipping in-flight entries whose fence > `completed` so we never spin or nuke hot cache).
    fn evict_one_lru_material_before(&mut self, completed: u64, before_tick: u64) -> bool {
        let victim = {
            let sw = self.streaming_world.as_ref().unwrap();
            let mut found = None;
            for &(tick, mat_id) in &sw.lru_materials {
                if tick >= before_tick {
                    break;
                }
                if sw
                    .resident_materials
                    .get(&mat_id)
                    .is_some_and(|m| m.refcount == 0 && !m.pinned && m.unreferenced_fence <= completed)
                {
                    found = Some((tick, mat_id));
                    break;
                }
            }
            found
        };
        let Some((tick, mat_id)) = victim else {
            return false;
        };
        let rm = {
            let sw = self.streaming_world.as_mut().unwrap();
            sw.lru_materials.remove(&(tick, mat_id));
            let rm = sw.resident_materials.remove(&mat_id).unwrap();
            sw.stats.active_materials = sw.stats.active_materials.saturating_sub(1);
            rm
        };
        // Fence already completed (`rm.unreferenced_fence <= completed`): reclaim immediately!
        self.arenas[MATERIAL].slots.give(Range {
            start: rm.mat_slot,
            length: 1,
        });
        true
    }

    /// O(log N) eviction of one fence-completed unreferenced (`refcount == 0 && !pinned`)
    /// `ResidentMesh` with `lru_tick < before_tick`. Immediately reclaims its VB/IB/Binding
    /// ranges (skipping in-flight entries whose fence > `completed` to prevent O(N^2) spins).
    fn evict_one_lru_mesh_before(&mut self, completed: u64, before_tick: u64) -> bool {
        let victim = {
            let sw = self.streaming_world.as_ref().unwrap();
            let mut found = None;
            for &(tick, mesh_id) in &sw.lru_meshes {
                if tick >= before_tick {
                    break;
                }
                if sw
                    .resident_meshes
                    .get(&mesh_id)
                    .is_some_and(|m| m.refcount == 0 && !m.pinned && m.unreferenced_fence <= completed)
                {
                    found = Some((tick, mesh_id));
                    break;
                }
            }
            found
        };
        let Some((victim_tick, mesh_id)) = victim else {
            return false;
        };
        let rm = {
            let sw = self.streaming_world.as_mut().unwrap();
            sw.lru_meshes.remove(&(victim_tick, mesh_id));
            let rm = sw.resident_meshes.remove(&mesh_id).unwrap();
            // Inherit `victim_tick` so orphaned materials keep the evicted mesh's age
            // (remaining `< before_tick` for immediate eviction when material slots are tight).
            for &mat_id in &rm.material_ids {
                sw.release_material_ref(mat_id, rm.unreferenced_fence, victim_tick);
            }
            sw.stats.resident_meshes = sw.stats.resident_meshes.saturating_sub(1);
            sw.stats.cached_unreferenced_meshes =
                sw.stats.cached_unreferenced_meshes.saturating_sub(1);
            sw.stats.active_vertices = sw.stats.active_vertices.saturating_sub(rm.vb_range.length);
            sw.stats.active_indices = sw.stats.active_indices.saturating_sub(rm.ib_range.length);
            sw.stats.mesh_evictions_total += 1;
            // Fence already completed (`rm.unreferenced_fence <= completed`): reclaim immediately!
            sw.vb_free_list.give(rm.vb_range);
            sw.ib_free_list.give(rm.ib_range);
            rm
        };
        self.binding_alpha.remove(&rm.bind_range.start);
        self.packed_cutouts.remove(&rm.bind_range.start);
        self.arenas[BINDING].slots.give(rm.bind_range);
        true
    }

    fn flush_mesh_staging_chunk(
        &mut self,
        d: &ID3D12Device,
        completed: u64,
        data: &mut Vec<u8>,
        copies: &mut Vec<BufferCopy>,
    ) -> Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.ensure_mesh_staging_ring(d)?;
        // Fast path: pure memcpy into a completed persistent ring slot (ZERO CreateCommittedResource!).
        let ring_hit = {
            let sw = self.streaming_world.as_mut().unwrap();
            if data.len() <= MESH_STAGE_RING_SLOT_BYTES {
                if let Some(slot) = sw
                    .mesh_staging_ring
                    .iter_mut()
                    .find(|s| s.last_fence <= completed && s.used.saturating_add(data.len()) <= s.bytes)
                {
                    let base_off = slot.write_slice(data)?;
                    Some((slot.buf.clone(), base_off))
                } else {
                    None
                }
            } else {
                None
            }
        };
        let mut taken_copies = std::mem::take(copies);
        if let Some((source, base_off)) = ring_hit {
            for c in &mut taken_copies {
                c.src_offset += base_off;
            }
            self.stats.geometry_uploads += 1;
            self.stats.upload_bytes += data.len() as u64;
            self.staged_buffers.push(BufferUpload {
                source,
                copies: taken_copies,
                transient: false,
            });
            data.clear();
            return Ok(());
        }
        // Fallback for >24 MiB single mesh or tiny-budget worlds: transient staging buffer.
        let source = create_upload_buffer(d, data, "streaming mesh upload")?;
        let staging_alloc = size(d, &source);
        self.reserve(staging_alloc)?;
        self.stats.uploading += staging_alloc;
        self.stats.geometry_uploads += 1;
        self.stats.upload_bytes += data.len() as u64;
        self.staged_buffers.push(BufferUpload {
            source,
            copies: taken_copies,
            transient: true,
        });
        data.clear();
        Ok(())
    }
}

impl Renderer {
    /// Open any cooked open-world directory (`world.json` + `meshes.bin` +
    /// `mesh_packs/` + `materials.bin` + `bindings.bin` + `textures.json`).
    pub fn open_streaming_world(
        dir: &Path,
        config: StreamingWorldConfig,
        lod: Option<&Path>,
    ) -> Result<Self> {
        ensure!(
            config.max_active_instances > 0 && config.max_active_instances < (1 << 24),
            "max_active_instances must be in 1..{}",
            1u32 << 24
        );
        ensure!(
            config.max_resident_cells > 0 && config.max_resident_cells <= 65_536,
            "max_resident_cells must be in 1..=65536"
        );
        ensure!(config.budget_bytes > 0, "budget_bytes must be positive");
        ensure!(
            config.max_active_materials > 0 && config.max_active_bindings > 0,
            "material and binding pool capacities must be positive"
        );
        ensure!(
            config.vertex_pool_bytes >= 32 && config.index_pool_bytes >= 4,
            "vertex and index pool capacities must be positive"
        );

        let world: WorldJson = serde_json::from_reader(
            File::open(dir.join("world.json"))
                .with_context(|| format!("opening {}", dir.join("world.json").display()))?,
        )
        .context("parsing world.json")?;
        ensure!(
            world.format == "vectis-open-world" && world.version == 1,
            "unsupported world.json format '{}' v{}",
            world.format,
            world.version
        );
        ensure!(
            world.mesh_count > 0
                && world.material_count > 0
                && world.binding_count > 0
                && world.texture_count <= 200_000
                && !world.mesh_packs.is_empty(),
            "invalid world.json counts"
        );

        let mut pack_paths = Vec::with_capacity(world.mesh_packs.len());
        let mut pack_files = Vec::with_capacity(world.mesh_packs.len());
        let mut pack_sizes = Vec::with_capacity(world.mesh_packs.len());
        for rel in &world.mesh_packs {
            let p = dir.join(rel);
            let f = File::open(&p).with_context(|| format!("opening mesh pack {}", p.display()))?;
            let len = f.metadata()?.len();
            pack_paths.push(p);
            pack_files.push(f);
            pack_sizes.push(len);
        }

        let world_meshes = full_scene::load_records::<WorldMesh>(dir, "meshes.bin", world.mesh_count)?;
        let mut world_materials =
            full_scene::load_records::<Material>(dir, "materials.bin", world.material_count)?;
        if let Some(path) = std::env::var_os("VECTIS_PACKED_DETAIL_UV").filter(|p| !p.is_empty()) {
            full_scene::detail_uv::apply(
                &mut world_materials,
                File::open(&path).with_context(|| format!("opening {path:?}"))?,
            )?;
        }
        let world_bindings =
            full_scene::load_records::<u32>(dir, "bindings.bin", world.binding_count)?;
        ensure!(
            world_bindings.iter().all(|&id| id < world.material_count),
            "bindings.bin references out-of-range material_id"
        );
        for (i, m) in world_materials.iter().enumerate() {
            ensure!(
                [m.base_tex, m.mr_tex, m.normal_tex, m.occ_tex, m.emissive_tex]
                    .iter()
                    .all(|&t| t == u32::MAX || t < world.texture_count),
                "materials.bin[{i}] texture out of range ({})",
                world.texture_count
            );
        }

        let mut sum_vertices = 0u64;
        let mut sum_indices = 0u64;
        for (i, wm) in world_meshes.iter().enumerate() {
            let pid = wm.pack_id as usize;
            ensure!(pid < pack_sizes.len(), "meshes.bin[{i}] invalid pack_id");
            let vbytes = u64::from(wm.vertex_count) * 32;
            let ibytes = u64::from(wm.index_count) * 4;
            ensure!(
                wm.vertex_count > 0
                    && wm.index_count > 0
                    && wm.index_count.is_multiple_of(3)
                    && wm.binding_count > 0
                    && wm.binding_first.saturating_add(wm.binding_count) <= world.binding_count
                    && wm.vertex_byte_offset.saturating_add(vbytes) <= pack_sizes[pid]
                    && wm.index_byte_offset.saturating_add(ibytes) <= pack_sizes[pid],
                "meshes.bin[{i}] invalid byte range or counts"
            );
            sum_vertices = sum_vertices.saturating_add(u64::from(wm.vertex_count));
            sum_indices = sum_indices.saturating_add(u64::from(wm.index_count));
        }
        let total_world_vertices = world.total_vertices.max(sum_vertices);
        let total_world_indices = world.total_indices.max(sum_indices);
        let total_world_vb_bytes = total_world_vertices.saturating_mul(32);
        let total_world_ib_bytes = total_world_indices.saturating_mul(4);

        let catalog = vectis_world::AssetCatalogManifest {
            format_version: 0,
            world_revision: "open-world".into(),
            importer_version: 0,
            import_settings: Default::default(),
            assets: Default::default(),
            geometries: Default::default(),
            materials: Default::default(),
            textures: Default::default(),
        };
        let library = Library {
            root: dir.into(),
            catalog,
            far: Default::default(),
            cluster_lods: Default::default(),
            cluster_pages: Default::default(),
            mesh_keys: Default::default(),
            mesh_pages: Vec::new(),
            chunks: vec![ChunkCoord { x: 0, z: 0 }],
            chunk_size: 1024.,
            sun: [123., 51.],
            ids: Default::default(),
        };
        let shader_path =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/city_packed.hlsl");
        let mut r = Self::load_with_shader_and_origins(
            || Ok(library),
            &AdapterSelection::default(),
            config.debug,
            false,
            config.budget_bytes,
            shader_path,
            Some(config.max_resident_cells as usize),
        )?;

        let effective_vb_pool_bytes = config.vertex_pool_bytes.min(MAX_VERTEX_POOL_BYTES);
        let effective_ib_pool_bytes = config.index_pool_bytes.min(MAX_INDEX_POOL_BYTES);
        if effective_vb_pool_bytes < config.vertex_pool_bytes
            || effective_ib_pool_bytes < config.index_pool_bytes
        {
            eprintln!(
                "[open-world] Clamping streaming pools to DX12 single-buffer ceiling: VB={} MiB (max {}), IB={} MiB (max {})",
                effective_vb_pool_bytes >> 20,
                MAX_VERTEX_POOL_BYTES >> 20,
                effective_ib_pool_bytes >> 20,
                MAX_INDEX_POOL_BYTES >> 20,
            );
        }

        let supports_mesh = r
            .adapter()
            .capabilities
            .as_ref()
            .is_some_and(|c| c.supports_mesh_shaders);
        let can_enable_lod = lod.is_some()
            && supports_mesh
            && total_world_vb_bytes <= effective_vb_pool_bytes
            && total_world_ib_bytes <= effective_ib_pool_bytes
            && total_world_vb_bytes <= MAX_VERTEX_POOL_BYTES
            && total_world_ib_bytes <= MAX_INDEX_POOL_BYTES
            && total_world_vertices <= i32::MAX as u64
            && world.material_count <= config.max_active_materials
            && world.binding_count <= config.max_active_bindings;
        let active_lod = if can_enable_lod { lod } else { None };
        if lod.is_some() && active_lod.is_none() {
            eprintln!(
                "[open-world] Cluster LOD skipped (world VB={} MiB, IB={} MiB, mats={}, bindings={} or no mesh shader support); streaming dynamically via indexed Hi-Z",
                total_world_vb_bytes >> 20,
                total_world_ib_bytes >> 20,
                world.material_count,
                world.binding_count
            );
        }

        // Pool capacities: capped at the smaller of config ceiling and total world size.
        let mat_slots = config.max_active_materials.min(world.material_count).max(1);
        let bind_slots = config.max_active_bindings.min(world.binding_count).max(1);
        let max_vertices = u32::try_from(
            effective_vb_pool_bytes
                .min(total_world_vb_bytes.max(32))
                .min(MAX_VERTEX_POOL_BYTES)
                / 32,
        )?
        .min(i32::MAX as u32)
        .max(1);

        let d = r.ctx.device.clone();
        let s = &mut r.storage;
        s.material_anisotropy = 16;
        let default_sampler = s.sampler(&d, TextureSamplerDesc::default())?;
        for m in &mut world_materials {
            m.base_smp = default_sampler;
            m.mr_smp = default_sampler;
            m.normal_smp = default_sampler;
            m.occ_smp = default_sampler;
            m.emissive_smp = default_sampler;
        }

        for (slot, arena) in [
            (
                INSTANCE,
                Arena::new::<Instance>(
                    &d,
                    u64::from(config.max_active_instances),
                    "streaming instances",
                )?,
            ),
            (
                MATERIAL,
                Arena::new::<Material>(&d, u64::from(mat_slots), "streaming materials")?,
            ),
            (
                BINDING,
                Arena::new::<u32>(&d, u64::from(bind_slots), "streaming bindings")?,
            ),
        ] {
            s.stats.bytes -= size(&d, &s.arenas[slot].buf);
            s.reserve(size(&d, &arena.buf))?;
            s.arenas[slot] = arena;
        }

        let tex_descriptors = world.texture_count.max(1);
        s.view_base = tex_descriptors;
        let extra =
            if let Some(path) = active_lod.filter(|p| p.extension().is_some_and(|e| e == "vg-bin"))
            {
                let base = tex_descriptors
                    + lighting::LIGHT_VIEWS
                    + store::VIEW_EXTRA_SRVS
                    + vt::DESCRIPTORS;
                let index = mesh::packed::Index::open(path, base)?;
                let descriptors = index.descriptors();
                s.packed_pages = Some(index);
                descriptors
            } else {
                0
            };
        s.texture_heap = Heap::new(
            &d,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            tex_descriptors
                + lighting::LIGHT_VIEWS
                + store::VIEW_EXTRA_SRVS
                + vt::DESCRIPTORS
                + extra,
            true,
            "streaming texture table",
        )?;
        s.descriptors = FreeList::new(tex_descriptors);
        if vt::enabled() && world.texture_count > 0 {
            let vt_runtime = vt::Runtime::new(
                &d,
                &s.texture_heap,
                tex_descriptors + lighting::LIGHT_VIEWS + store::VIEW_EXTRA_SRVS,
                world.texture_count,
            )?;
            s.reserve(vt_runtime.atlas_budget_bytes())?;
            s.vt = Some(vt_runtime);
        }

        // Parse textures.json metadata; eagerly preload tails in parallel at startup
        // for worlds with <= 16,384 textures (e.g. Big City 8,255 -> 0 in-flight tail I/O!).
        // Larger texture libraries (e.g. GTA6 71,407) keep zero-boot-read lazy VT tails.
        let vt_sources = if world.texture_count > 0 {
            let index = resolve_vt_index_path(dir);
            let sources = vt_source::load_packed(&index, world.texture_count)?;
            let reserved = s.descriptors.take(world.texture_count)?;
            ensure!(reserved.start == 0, "non-zero streaming texture base");
            sources
        } else {
            Vec::new()
        };

        let vt_count = vt_sources.len();
        let mut vt_tail_loaded = vec![false; vt_count];
        let mut vt_tail_textures: Vec<Option<ID3D12Resource>> = vec![None; vt_count];
        let mut lazy_vt_tail_bytes = 0u64;
        let mut resident_vt_tails = 0u32;
        let eager_vt_limit = std::env::var("VECTIS_STREAMING_EAGER_VT_MAX")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(EAGER_VT_TAIL_LIMIT);
        let eager_vt_preload = !vt_sources.is_empty()
            && vt_sources.len() <= eager_vt_limit as usize
            && (s.vt.is_some() || (vt_sources.len() as u64 * 65_536) <= s.budget / 2);
        if eager_vt_preload {
            let t_vt = std::time::Instant::now();
            let tails = vt_source::read_tails(&vt_sources)?;
            let mut bytes = Vec::new();
            let mut copies = Vec::new();
            for (i, (source, raw)) in vt_sources.iter().zip(tails.into_iter()).enumerate() {
                let tex_id = i as u32;
                let desc = vt::tail_desc(source);
                let (tex, allocation_bytes) = if let Some(vt) = &mut s.vt {
                    vt.bind(tex_id, Some(source.clone()))?;
                    vt.allocate_tail(&d, &desc)?
                } else {
                    let tex = allocate(
                        &d,
                        &desc,
                        D3D12_HEAP_TYPE_DEFAULT,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        "preloaded BC7 tail",
                    )?;
                    let allocation_bytes = size(&d, &tex);
                    (tex, allocation_bytes)
                };
                s.reserve(allocation_bytes)?;
                let mip = mips::bc7(&d, &tex, &raw, &mut bytes)?;
                unsafe {
                    d.CreateShaderResourceView(&tex, None, s.texture_heap.at(tex_id));
                }
                copies.push(TextureCopy {
                    target: tex.clone(),
                    levels: mip.levels,
                });
                s.stats.texture_uploads += 1;
                s.stats.upload_bytes += mip.payload;
                vt_tail_textures[i] = Some(tex);
                vt_tail_loaded[i] = true;
                lazy_vt_tail_bytes += allocation_bytes;
                resident_vt_tails += 1;
                if bytes.len() >= PRELOAD_BATCH_BYTES || i + 1 == vt_count {
                    let src = create_upload_buffer(&d, &bytes, "preloaded VT tail staging")?;
                    let staging = size(&d, &src);
                    s.reserve(staging)?;
                    s.stats.uploading += staging;
                    s.staged.push(Upload {
                        source: src,
                        copies: std::mem::take(&mut copies),
                    });
                    s.flush_staged_immediate(&mut r.ctx)?;
                    bytes.clear();
                }
            }
            eprintln!(
                "[open-world] Preloaded {} BC7 VT mip tails ({} MiB) in {:.3}s",
                resident_vt_tails,
                lazy_vt_tail_bytes >> 20,
                t_vt.elapsed().as_secs_f64()
            );
        }

        let mut resident_meshes = HashMap::new();
        let mut resident_materials = HashMap::new();
        let mut shadow_lod_table = shadow_lod::Shadows::default();

        let (vb_pool, ib_pool, vb_free_list, ib_free_list, max_indices, active_v, active_i, active_m) =
            if let Some(lod_path) = active_lod {
                // Preload all unique meshes sequentially so Cluster LOD / VG / Cones /
                // Traversal / Shadow LOD offsets stay immutable and pinned in VRAM.
                let mut unique_instances = Vec::with_capacity(world_meshes.len());
                let mut cone_specs = Vec::with_capacity(world_meshes.len());
                let mut vb_cursor = 0u32;
                let mut ib_cursor = 0u32;
                let mut seen_binding_keys = BTreeSet::new();
                for (mesh_id, wm) in world_meshes.iter().enumerate() {
                    ensure!(
                        seen_binding_keys.insert(wm.binding_first),
                        "duplicate binding_first {} for LOD mesh {mesh_id}",
                        wm.binding_first
                    );
                    let center =
                        std::array::from_fn(|k| 0.5 * (wm.local_min[k] + wm.local_max[k]));
                    let extent = std::array::from_fn(|k| {
                        (0.5 * (wm.local_max[k] - wm.local_min[k])).max(0.0)
                    });
                    let draw = Draw {
                        count: wm.index_count,
                        first: ib_cursor,
                        base: vb_cursor as i32,
                        reserved: wm.binding_first,
                    };
                    let mut inst = Instance::default();
                    inst.scale = [1.0, 1.0, 1.0];
                    inst.rotation = [0.0, 0.0, 0.0, 1.0];
                    inst.center = center;
                    inst.extent = extent;
                    inst.material_offset = wm.binding_first;
                    inst.draws[0] = draw;
                    unique_instances.push(inst);
                    cone_specs.push(cones::PackMeshSpec {
                        key: wm.binding_first as usize,
                        draw,
                        pack_id: wm.pack_id as usize,
                        vertex_byte_offset: wm.vertex_byte_offset,
                    });
                    vb_cursor += wm.vertex_count;
                    ib_cursor += wm.index_count;
                }
                let mut lod_sorted_instances = unique_instances.clone();
                lod_sorted_instances.sort_unstable_by_key(|i| i.material_offset);

                // Allocate & preload vb_pool.
                let vb_bytes = u64::from(vb_cursor).max(1) * 32;
                let vb_pool = allocate(
                    &d,
                    &buffer_desc(vb_bytes),
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COMMON,
                    "streaming vertex pool",
                )?;
                if let (Ok(device), Ok(resource)) = (
                    d.cast::<ID3D12Device1>(),
                    vb_pool.cast::<ID3D12Pageable>(),
                ) {
                    unsafe {
                        let _ = device.SetResidencyPriority(
                            1,
                            &Some(resource),
                            &D3D12_RESIDENCY_PRIORITY_HIGH,
                        );
                    }
                }
                s.reserve(size(&d, &vb_pool))?;

                let mut next_mesh = 0usize;
                let mut cur_vb = 0u64;
                upload_pool_batched(
                    &mut r.ctx,
                    &vb_pool,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                        | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    |buf| {
                        let mut copies = Vec::new();
                        while next_mesh < world_meshes.len() {
                            let wm = &world_meshes[next_mesh];
                            let len = u64::from(wm.vertex_count) * 32;
                            if !copies.is_empty()
                                && buf.len() + len as usize > PRELOAD_BATCH_BYTES
                            {
                                break;
                            }
                            let src_off = buf.len();
                            buf.resize(src_off + len as usize, 0);
                            read_exact_at(
                                &pack_files[wm.pack_id as usize],
                                wm.vertex_byte_offset,
                                &mut buf[src_off..],
                            )?;
                            copies.push((cur_vb, src_off as u64, len));
                            cur_vb += len;
                            next_mesh += 1;
                        }
                        Ok(copies)
                    },
                )?;
                s.stats.upload_bytes += cur_vb;

                // Load Cluster LOD / VG root table before optional shadow tail.
                s.load_streaming_lod(
                    &mut r.ctx,
                    lod_path,
                    world.binding_count,
                    &lod_sorted_instances,
                    config.max_active_instances,
                )?;

                // Push all materials & bindings at identity offsets (0..N).
                s.arenas[MATERIAL].push(&world_materials)?;
                s.arenas[BINDING].push(&world_bindings)?;
                s.stats.material_uploads = u64::from(world.material_count);

                // Optional shadow LOD tail appended directly after world indices in ib_pool.
                let base_ib_bytes = u64::from(ib_cursor).max(1) * 4;
                let spare_ib = effective_ib_pool_bytes
                    .saturating_sub(base_ib_bytes)
                    .min(MAX_INDEX_POOL_BYTES.saturating_sub(base_ib_bytes))
                    .min(s.budget.saturating_sub(s.stats.bytes));
                let shadows = shadow_lod::prepare_streaming(
                    Some(lod_path),
                    u64::from(vb_cursor),
                    u64::from(ib_cursor) / 3,
                    world.binding_count,
                    &lod_sorted_instances,
                    spare_ib,
                );
                let shadow_bytes = shadows.indices.len() as u64 * 4;
                let total_ib_bytes = base_ib_bytes + shadow_bytes;
                let fits_shadows = shadow_bytes > 0
                    && total_ib_bytes <= effective_ib_pool_bytes
                    && total_ib_bytes <= MAX_INDEX_POOL_BYTES;
                let final_ib_bytes = if fits_shadows {
                    total_ib_bytes
                } else {
                    base_ib_bytes
                };
                let ib_pool = allocate(
                    &d,
                    &buffer_desc(final_ib_bytes),
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COMMON,
                    "streaming index pool",
                )?;
                s.reserve(size(&d, &ib_pool))?;

                let mut next_ib_mesh = 0usize;
                let mut cur_ib = 0u64;
                let mut shadow_written = !fits_shadows;
                upload_pool_batched(
                    &mut r.ctx,
                    &ib_pool,
                    D3D12_RESOURCE_STATE_INDEX_BUFFER,
                    |buf| {
                        let mut copies = Vec::new();
                        while next_ib_mesh < world_meshes.len() {
                            let wm = &world_meshes[next_ib_mesh];
                            let len = u64::from(wm.index_count) * 4;
                            if !copies.is_empty()
                                && buf.len() + len as usize > PRELOAD_BATCH_BYTES
                            {
                                break;
                            }
                            let src_off = buf.len();
                            buf.resize(src_off + len as usize, 0);
                            read_exact_at(
                                &pack_files[wm.pack_id as usize],
                                wm.index_byte_offset,
                                &mut buf[src_off..],
                            )?;
                            copies.push((cur_ib, src_off as u64, len));
                            cur_ib += len;
                            next_ib_mesh += 1;
                        }
                        if next_ib_mesh == world_meshes.len() && !shadow_written {
                            let sbytes: &[u8] = bytemuck::cast_slice(&shadows.indices);
                            if copies.is_empty()
                                || buf.len() + sbytes.len() <= PRELOAD_BATCH_BYTES
                            {
                                let src_off = buf.len();
                                buf.extend_from_slice(sbytes);
                                copies.push((cur_ib, src_off as u64, sbytes.len() as u64));
                                cur_ib += sbytes.len() as u64;
                                shadow_written = true;
                            }
                        }
                        Ok(copies)
                    },
                )?;
                s.stats.upload_bytes += cur_ib;
                if fits_shadows {
                    shadow_lod_table = shadows;
                }

                // Load traversal & cones from mesh_packs.
                let base_srv = s.view_base + lighting::LIGHT_VIEWS;
                if let Some(data) = traversal::load(
                    &mut r.ctx,
                    lod_path,
                    world.binding_count,
                    &lod_sorted_instances,
                    s.texture_heap.at(base_srv + store::TRAVERSAL_SRV),
                    s.budget - s.stats.bytes,
                )? {
                    s.reserve(data.bytes)?;
                    s.stats.upload_bytes += data.payload;
                    s.packed_traversal = Some(data);
                }
                if let Some(data) = cones::load_from_packs(
                    &mut r.ctx,
                    &pack_paths,
                    lod_path,
                    &cone_specs,
                    &world_materials,
                    &world_bindings,
                    s.texture_heap.at(base_srv + store::CONES_SRV),
                    s.budget - s.stats.bytes,
                )? {
                    s.reserve(data.bytes)?;
                    s.stats.upload_bytes += data.payload;
                    s.packed_cones = Some(data);
                }

                // Register pinned ResidentMaterials and ResidentMeshes.
                for mat_id in 0..world.material_count {
                    resident_materials.insert(
                        mat_id,
                        ResidentMaterial {
                            material_id: mat_id,
                            refcount: 0,
                            pinned: true,
                            mat_slot: mat_id,
                            lru_tick: 0,
                            unreferenced_fence: 0,
                        },
                    );
                }
                let mut vc = 0u32;
                let mut ic = 0u32;
                for (mesh_id, wm) in world_meshes.iter().enumerate() {
                    let b0 = wm.binding_first as usize;
                    let b1 = b0 + wm.binding_count as usize;
                    let mut mat_ids: Vec<u32> = world_bindings[b0..b1].to_vec();
                    mat_ids.sort_unstable();
                    mat_ids.dedup();
                    let mut alpha_flags = 0u32;
                    let mut cutouts = Vec::new();
                    for &mid in &mat_ids {
                        let m = &world_materials[mid as usize];
                        alpha_flags |= m.flags & (MAT_FLAG_ALPHA_MASK | MAT_FLAG_ALPHA_BLEND);
                        if m.flags & MAT_FLAG_ALPHA_MASK != 0 && m.base_tex != u32::MAX {
                            cutouts.push(m.base_tex);
                        }
                        if let Some(rm) = resident_materials.get_mut(&mid) {
                            rm.refcount += 1;
                        }
                    }
                    if alpha_flags != 0 {
                        s.binding_alpha.insert(wm.binding_first, alpha_flags);
                    }
                    if !cutouts.is_empty() {
                        cutouts.sort_unstable();
                        cutouts.dedup();
                        s.packed_cutouts.insert(wm.binding_first, cutouts);
                    }
                    resident_meshes.insert(
                        mesh_id as u32,
                        ResidentMesh {
                            mesh_id: mesh_id as u32,
                            refcount: 0,
                            pinned: true,
                            vt_tails_ensured: eager_vt_preload || vt_count == 0,
                            vb_range: Range {
                                start: vc,
                                length: wm.vertex_count,
                            },
                            ib_range: Range {
                                start: ic,
                                length: wm.index_count,
                            },
                            bind_range: Range {
                                start: wm.binding_first,
                                length: wm.binding_count,
                            },
                            material_ids: mat_ids,
                            alpha_flags,
                            lru_tick: 0,
                            unreferenced_fence: 0,
                        },
                    );
                    vc += wm.vertex_count;
                    ic += wm.index_count;
                }
                let total_ib_slots = (final_ib_bytes / 4) as u32;
                (
                    vb_pool,
                    ib_pool,
                    FreeList::new(0),
                    FreeList::new(0),
                    total_ib_slots,
                    vc,
                    ic,
                    world.material_count,
                )
            } else {
                // Dynamic streaming pool: start empty and stream meshes/materials on demand.
                let max_indices = u32::try_from(
                    effective_ib_pool_bytes
                        .min(total_world_ib_bytes.max(4))
                        .min(MAX_INDEX_POOL_BYTES)
                        / 4,
                )?
                .max(1);
                let vb_bytes = u64::from(max_vertices) * 32;
                let ib_bytes = u64::from(max_indices) * 4;
                let vb_pool = allocate(
                    &d,
                    &buffer_desc(vb_bytes),
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COMMON,
                    "streaming vertex pool",
                )?;
                let ib_pool = allocate(
                    &d,
                    &buffer_desc(ib_bytes),
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_COMMON,
                    "streaming index pool",
                )?;
                if let (Ok(device), Ok(resource)) = (
                    d.cast::<ID3D12Device1>(),
                    vb_pool.cast::<ID3D12Pageable>(),
                ) {
                    unsafe {
                        let _ = device.SetResidencyPriority(
                            1,
                            &Some(resource),
                            &D3D12_RESIDENCY_PRIORITY_HIGH,
                        );
                    }
                }
                s.reserve(size(&d, &vb_pool) + size(&d, &ib_pool))?;
                transition_pools_initial(&mut r.ctx, &vb_pool, &ib_pool)?;
                (
                    vb_pool,
                    ib_pool,
                    FreeList::new(max_vertices),
                    FreeList::new(max_indices),
                    max_indices,
                    0,
                    0,
                    0,
                )
            };

        s.packed_geometry = Some([vb_pool, ib_pool]);
        s.packed_blend = None;
        s.stats.geometry_uploads = u64::from(active_lod.is_some());

        // Pre-allocate persistent 4-slot mapped ring buffer for `active_slots`
        // (zero CreateCommittedResource churn across mount/unmount flushes!).
        let active_ring_bytes = (u64::from(config.max_active_instances).max(1) * 4).max(4);
        let mut active_ring = Vec::with_capacity(ACTIVE_RING_SLOTS);
        let mut active_ring_alloc = 0u64;
        for i in 0..ACTIVE_RING_SLOTS {
            let mut slot = ActiveRingSlot::new(&d, active_ring_bytes, "streaming active ring")?;
            if i == 0 {
                slot.write_ids(&[])?;
            }
            active_ring_alloc += size(&d, &slot.buf);
            active_ring.push(slot);
        }
        let old_active_bytes = size(&d, &s.active);
        s.stats.bytes = s.stats.bytes.saturating_sub(old_active_bytes);
        s.reserve(active_ring_alloc)?;
        s.active = active_ring[0].buf.clone();

        let preloaded_mesh_count = resident_meshes.len() as u32;
        s.streaming_world = Some(StreamingWorldState {
            max_resident_cells: config.max_resident_cells,
            has_lod: active_lod.is_some(),
            world_meshes,
            world_materials,
            world_bindings,
            pack_files,
            resident_meshes,
            resident_materials,
            lru_meshes: BTreeSet::new(),
            lru_materials: BTreeSet::new(),
            lru_clock: 0,
            cells: BTreeMap::new(),
            free_chunk_slots: FreeList::new(config.max_resident_cells),
            slot_origins: vec![DVec3::ZERO; config.max_resident_cells as usize],
            vb_free_list,
            ib_free_list,
            shadow_lod: shadow_lod_table,
            vt_sources,
            vt_tail_loaded,
            vt_tail_textures,
            lazy_vt_tail_bytes,
            pending_vt_tail_bytes: Vec::new(),
            pending_vt_tail_copies: Vec::new(),
            active_ring,
            active_ring_current: 0,
            active_ids_scratch: Vec::with_capacity(config.max_active_instances.min(65_536) as usize),
            mesh_staging_ring: Vec::new(),
            mesh_staging_ring_disabled: active_lod.is_some(),
            blend_dirty: false,
            pending_vsm_mounted: Vec::new(),
            pending_vsm_unmounted: Vec::new(),
            pending_vsm_dirty_aabbs: Vec::new(),
            dirty: false,
            stats: StreamingWorldStats {
                max_active_instances: config.max_active_instances,
                resident_meshes: preloaded_mesh_count,
                cached_unreferenced_meshes: preloaded_mesh_count,
                active_vertices: active_v,
                max_vertices: if active_lod.is_some() {
                    active_v.max(1)
                } else {
                    max_vertices
                },
                active_indices: active_i,
                max_indices,
                active_materials: active_m,
                max_materials: mat_slots,
                resident_vt_tails,
                mesh_uploads_total: u64::from(preloaded_mesh_count),
                ..Default::default()
            },
        });

        let vt_mode = if eager_vt_preload {
            "preloaded VT"
        } else {
            "lazy VT"
        };
        eprintln!(
            "[open-world] Ready: {} world meshes ({} preloaded, lod={}), VB pool={} MiB, IB pool={} MiB, mats={}, bindings={}, instances={}, cells={}, textures={} ({vt_mode})",
            world.mesh_count,
            preloaded_mesh_count,
            active_lod.is_some(),
            (u64::from(if active_lod.is_some() { active_v } else { max_vertices }) * 32) >> 20,
            (u64::from(max_indices) * 4) >> 20,
            mat_slots,
            bind_slots,
            config.max_active_instances,
            config.max_resident_cells,
            world.texture_count,
        );
        Ok(r)
    }

    /// Query whether `mesh_id` is currently resident (or cached) on GPU so
    /// background I/O only reads missing meshes from `mesh_packs/`.
    pub fn is_streaming_mesh_resident(&self, mesh_id: u32) -> bool {
        self.storage
            .streaming_world
            .as_ref()
            .is_some_and(|sw| sw.resident_meshes.contains_key(&mesh_id))
    }

    /// Query whether `tex_id`'s resident BC7 mip tail is already uploaded on GPU.
    pub fn is_vt_tail_resident(&self, tex_id: u32) -> bool {
        self.storage
            .streaming_world
            .as_ref()
            .and_then(|sw| sw.vt_tail_loaded.get(tex_id as usize).copied())
            .unwrap_or(false)
    }

    /// Return deduplicated, sorted texture IDs referenced by `mesh_ids` whose BC7
    /// mip tails are not yet resident on GPU so background I/O threads can read
    /// `.dds`/`.bc7` tails off the render thread for `StreamingCellPayload::vt_tails`.
    pub fn missing_vt_textures_for_meshes(&self, mesh_ids: &[u32]) -> Vec<u32> {
        let Some(sw) = self.storage.streaming_world.as_ref() else {
            return Vec::new();
        };
        if sw.vt_sources.is_empty()
            || (sw.stats.resident_vt_tails as usize) >= sw.vt_sources.len()
        {
            return Vec::new();
        }
        let mut seen_mats = HashSet::new();
        let mut missing = BTreeSet::new();
        for &mesh_id in mesh_ids {
            let Some(wm) = sw.world_meshes.get(mesh_id as usize) else {
                continue;
            };
            let b0 = wm.binding_first as usize;
            let b1 = b0 + wm.binding_count as usize;
            for &mat_id in &sw.world_bindings[b0..b1] {
                if !seen_mats.insert(mat_id) {
                    continue;
                }
                let mat = &sw.world_materials[mat_id as usize];
                for tex in [
                    mat.base_tex,
                    mat.mr_tex,
                    mat.normal_tex,
                    mat.occ_tex,
                    mat.emissive_tex,
                ] {
                    if tex != u32::MAX
                        && !sw.vt_tail_loaded.get(tex as usize).copied().unwrap_or(true)
                    {
                        missing.insert(tex);
                    }
                }
            }
        }
        missing.into_iter().collect()
    }

    /// Incrementally upload a bounded batch of meshes (and any pre-read BC7 VT tails)
    /// into the refcounted GPU LRU cache with `refcount = 0` and fresh LRU ticks so
    /// giant cells can be drip-fed over multiple frames (e.g. 32–48 MiB/frame) before
    /// calling `mount_streaming_cell`.
    ///
    /// Returns the number of entries from `meshes` that are now resident on GPU (stopping
    /// cleanly without error if active pools run out of room after LRU eviction).
    pub fn preupload_streaming_meshes(
        &mut self,
        meshes: Vec<StreamingMeshPayload>,
        vt_tails: Vec<StreamingVtTailPayload>,
    ) -> Result<usize> {
        let completed = self.completed();
        let d = self.ctx.device.clone();
        self.storage.collect(&d, completed);

        let batch_start_tick = {
            let sw = self
                .storage
                .streaming_world
                .as_mut()
                .context("renderer was not opened with open_streaming_world")?;
            sw.next_tick()
        };
        if !meshes.is_empty() {
            self.storage.ensure_mesh_staging_ring(&d)?;
        }
        let chunk_limit = if !self
            .storage
            .streaming_world
            .as_ref()
            .unwrap()
            .mesh_staging_ring
            .is_empty()
        {
            MESH_STAGE_RING_SLOT_BYTES
        } else {
            MESH_STAGE_CHUNK_BYTES
        };

        let mut provided_tails: HashMap<u32, Vec<u8>> = vt_tails
            .into_iter()
            .map(|t| (t.tex_id, t.tail_bytes))
            .collect();

        let mut chunk_data = Vec::<u8>::new();
        let mut chunk_copies = Vec::<BufferCopy>::new();
        let mut accepted = 0usize;

        for payload in meshes {
            let mesh_id = payload.mesh_id;
            let wm_copy = {
                let sw = self.storage.streaming_world.as_ref().unwrap();
                ensure!(
                    (mesh_id as usize) < sw.world_meshes.len(),
                    "preupload mesh_id {mesh_id} out of range ({})",
                    sw.world_meshes.len()
                );
                let wm = sw.world_meshes[mesh_id as usize];
                ensure!(
                    payload.vertices.len() == wm.vertex_count as usize
                        && payload.indices.len() == wm.index_count as usize,
                    "StreamingMeshPayload mismatch for mesh_id {mesh_id}"
                );
                wm
            };

            // Already resident: refresh LRU tick in O(log N) so it stays hot until cell mount.
            if self
                .storage
                .streaming_world
                .as_ref()
                .unwrap()
                .resident_meshes
                .contains_key(&mesh_id)
            {
                let needed_tex = {
                    let sw = self.storage.streaming_world.as_mut().unwrap();
                    let tick = sw.next_tick();
                    sw.touch_resident_mesh(mesh_id, tick);
                    let rm = &sw.resident_meshes[&mesh_id];
                    if rm.vt_tails_ensured {
                        Vec::new()
                    } else {
                        let mut out = Vec::new();
                        for &mid in &rm.material_ids {
                            collect_material_textures(&sw.world_materials[mid as usize], &mut out);
                        }
                        out
                    }
                };
                if !needed_tex.is_empty() {
                    self.storage
                        .stage_lazy_vt_tails(&d, &needed_tex, &mut provided_tails)?;
                }
                if let Some(rm) = self
                    .storage
                    .streaming_world
                    .as_mut()
                    .unwrap()
                    .resident_meshes
                    .get_mut(&mesh_id)
                {
                    rm.vt_tails_ensured = true;
                }
                accepted += 1;
                continue;
            }

            let mesh_bytes = u64::from(wm_copy.vertex_count) * 32 + u64::from(wm_copy.index_count) * 4;
            if !chunk_data.is_empty()
                && chunk_data.len() as u64 + mesh_bytes > chunk_limit as u64
            {
                self.storage.flush_mesh_staging_chunk(
                    &d,
                    completed,
                    &mut chunk_data,
                    &mut chunk_copies,
                )?;
            }

            // Ensure pool room for this single mesh using O(1) zero-clone checks + O(log N) LRU.
            let missing_mat_ids = loop {
                let (missing_mat_ids, check) = {
                    let sw = self.storage.streaming_world.as_ref().unwrap();
                    let b0 = wm_copy.binding_first as usize;
                    let b1 = b0 + wm_copy.binding_count as usize;
                    let mut mat_set = BTreeSet::new();
                    for &mat_id in &sw.world_bindings[b0..b1] {
                        if !sw.resident_materials.contains_key(&mat_id) {
                            mat_set.insert(mat_id);
                        }
                    }
                    let missing_mat_ids: Vec<u32> = mat_set.into_iter().collect();
                    let combined_chunk = chunk_data.len().saturating_add(mesh_bytes as usize);
                    let staging_bytes = if sw.mesh_staging_ring_has_room(completed, combined_chunk)
                    {
                        0
                    } else {
                        (chunk_data.len() as u64 + mesh_bytes).next_multiple_of(65_536)
                    };
                    let remaining = self
                        .storage
                        .budget
                        .saturating_sub(self.storage.stats.bytes);
                    let check = check_single_mesh_pools(
                        &sw.vb_free_list,
                        &sw.ib_free_list,
                        &self.storage.arenas[BINDING].slots,
                        &self.storage.arenas[MATERIAL].slots,
                        &wm_copy,
                        missing_mat_ids.len() as u32,
                        staging_bytes,
                        remaining,
                    );
                    (missing_mat_ids, check)
                };
                match check {
                    Ok(()) => break Some(missing_mat_ids),
                    Err(PoolShortage::StagingBudget) => break None,
                    Err(PoolShortage::Materials) => {
                        let evicted = self
                            .storage
                            .evict_one_lru_material_before(completed, batch_start_tick)
                            || self
                                .storage
                                .evict_one_lru_mesh_before(completed, batch_start_tick);
                        if !evicted {
                            break None;
                        }
                    }
                    Err(PoolShortage::GeometryOrBindings) => {
                        if !self
                            .storage
                            .evict_one_lru_mesh_before(completed, batch_start_tick)
                        {
                            break None;
                        }
                    }
                }
            };
            let Some(missing_mat_ids) = missing_mat_ids else {
                break;
            };

            // Stage any needed BC7 VT tails (preferring caller-provided off-thread bytes).
            let needed_textures: Vec<u32> = {
                let sw = self.storage.streaming_world.as_ref().unwrap();
                let mut out = Vec::new();
                for &mat_id in &missing_mat_ids {
                    collect_material_textures(&sw.world_materials[mat_id as usize], &mut out);
                }
                out
            };
            self.storage
                .stage_lazy_vt_tails(&d, &needed_textures, &mut provided_tails)?;

            // Upload newly required materials.
            for &mat_id in &missing_mat_ids {
                let mat = self
                    .storage
                    .streaming_world
                    .as_ref()
                    .unwrap()
                    .world_materials[mat_id as usize];
                let r = self.storage.arenas[MATERIAL].push(&[mat])?;
                self.storage.stats.material_uploads += 1;
                self.storage.stats.upload_bytes += size_of::<Material>() as u64;
                let sw = self.storage.streaming_world.as_mut().unwrap();
                let tick = sw.next_tick();
                sw.insert_resident_material(ResidentMaterial {
                    material_id: mat_id,
                    refcount: 0,
                    pinned: false,
                    mat_slot: r.start,
                    lru_tick: tick,
                    unreferenced_fence: 0,
                });
                sw.stats.active_materials += 1;
            }

            // Allocate VB/IB/Binding slots and append mesh bytes into current staging chunk.
            let (vb_range, ib_range) = {
                let sw = self.storage.streaming_world.as_mut().unwrap();
                (
                    sw.vb_free_list.take(wm_copy.vertex_count)?,
                    sw.ib_free_list.take(wm_copy.index_count)?,
                )
            };
            let vbytes: &[u8] = bytemuck::cast_slice(&payload.vertices);
            let v_src_off = chunk_data.len() as u64;
            chunk_data.extend_from_slice(vbytes);
            let ibytes: &[u8] = bytemuck::cast_slice(&payload.indices);
            let i_src_off = chunk_data.len() as u64;
            chunk_data.extend_from_slice(ibytes);
            chunk_copies.push(BufferCopy {
                target_is_index: false,
                dst_offset: u64::from(vb_range.start) * 32,
                src_offset: v_src_off,
                bytes: vbytes.len() as u64,
            });
            chunk_copies.push(BufferCopy {
                target_is_index: true,
                dst_offset: u64::from(ib_range.start) * 4,
                src_offset: i_src_off,
                bytes: ibytes.len() as u64,
            });

            let (relocated_bindings, unique_mats, alpha_flags, cutouts) = {
                let sw = self.storage.streaming_world.as_ref().unwrap();
                let b0 = wm_copy.binding_first as usize;
                let b1 = b0 + wm_copy.binding_count as usize;
                let raw = &sw.world_bindings[b0..b1];
                let mut relocated = Vec::with_capacity(raw.len());
                let mut mat_set = BTreeSet::new();
                let mut flags = 0u32;
                let mut cutouts = Vec::new();
                for &mid in raw {
                    let slot = sw.resident_materials[&mid].mat_slot;
                    relocated.push(slot);
                    if mat_set.insert(mid) {
                        let m = &sw.world_materials[mid as usize];
                        flags |= m.flags & (MAT_FLAG_ALPHA_MASK | MAT_FLAG_ALPHA_BLEND);
                        if m.flags & MAT_FLAG_ALPHA_MASK != 0 && m.base_tex != u32::MAX {
                            cutouts.push(m.base_tex);
                        }
                    }
                }
                cutouts.sort_unstable();
                cutouts.dedup();
                (
                    relocated,
                    mat_set.into_iter().collect::<Vec<u32>>(),
                    flags,
                    cutouts,
                )
            };
            let bind_range = self.storage.arenas[BINDING].push(&relocated_bindings)?;
            self.storage.stats.upload_bytes += u64::from(bind_range.length) * 4;
            if alpha_flags != 0 {
                self.storage
                    .binding_alpha
                    .insert(bind_range.start, alpha_flags);
            }
            if !cutouts.is_empty() {
                self.storage
                    .packed_cutouts
                    .insert(bind_range.start, cutouts);
            }

            let copy_fence = self.storage.next_submit_fence();
            let sw = self.storage.streaming_world.as_mut().unwrap();
            let tick = sw.next_tick();
            for &mid in &unique_mats {
                sw.acquire_material_ref(mid, tick);
            }
            sw.insert_resident_mesh(ResidentMesh {
                mesh_id,
                refcount: 0,
                pinned: false,
                vt_tails_ensured: true,
                vb_range,
                ib_range,
                bind_range,
                material_ids: unique_mats,
                alpha_flags,
                lru_tick: tick,
                unreferenced_fence: copy_fence,
            });
            sw.stats.resident_meshes += 1;
            sw.stats.cached_unreferenced_meshes += 1;
            sw.stats.active_vertices += wm_copy.vertex_count;
            sw.stats.active_indices += wm_copy.index_count;
            sw.stats.mesh_uploads_total += 1;
            accepted += 1;

            if chunk_data.len() >= chunk_limit {
                self.storage.flush_mesh_staging_chunk(
                    &d,
                    completed,
                    &mut chunk_data,
                    &mut chunk_copies,
                )?;
            }
        }

        self.storage.flush_mesh_staging_chunk(
            &d,
            completed,
            &mut chunk_data,
            &mut chunk_copies,
        )?;
        Ok(accepted)
    }

    /// Mount a decoded cell (and any newly loaded meshes) into the fixed GPU pools.
    /// Evicts unreferenced LRU meshes/materials automatically when pool space is tight.
    /// Returns `Ok(false)` if active pools still lack room (caller should evict farthest cells and retry).
    pub fn mount_streaming_cell(&mut self, payload: StreamingCellPayload) -> Result<bool> {
        let completed = self.completed();
        let d = self.ctx.device.clone();
        self.storage.collect(&d, completed);

        let inst_count = u32::try_from(payload.instances.len())
            .context("cell instance count exceeds u32")?;

        // Validate cell metadata & instance bounds before touching any pool.
        let (has_lod, unique_mesh_ids) = {
            let sw = self
                .storage
                .streaming_world
                .as_ref()
                .context("renderer was not opened with open_streaming_world")?;
            ensure!(
                !sw.cells.contains_key(&payload.cell_id),
                "streaming cell {} is already mounted",
                payload.cell_id
            );
            ensure!(
                payload.tier < 3,
                "invalid streaming cell tier {}",
                payload.tier
            );
            ensure!(
                payload.origin.to_array().iter().all(|v| v.is_finite())
                    && payload.bounds_min.to_array().iter().all(|v| v.is_finite())
                    && payload.bounds_max.to_array().iter().all(|v| v.is_finite()),
                "non-finite streaming cell bounds or origin"
            );
            let mut seen_meshes = BTreeSet::new();
            for (i, inst) in payload.instances.iter().enumerate() {
                ensure!(
                    (inst.mesh_id as usize) < sw.world_meshes.len()
                        && inst.position.iter().all(|v| v.is_finite())
                        && inst.center.iter().all(|v| v.is_finite())
                        && inst.extent.iter().all(|v| v.is_finite())
                        && inst.scale.iter().all(|v| v.is_finite() && *v != 0.0)
                        && inst.rotation.iter().all(|v| v.is_finite()),
                    "invalid cell {} instance {i}",
                    payload.cell_id
                );
                seen_meshes.insert(inst.mesh_id);
            }
            // Fast check for chunk slot & instance arena capacity.
            if !sw.free_chunk_slots.can_take(1)
                || sw.stats.active_instances.saturating_add(inst_count)
                    > sw.stats.max_active_instances
                || self.storage.arenas[INSTANCE].slots.total_free() < inst_count
            {
                return Ok(false);
            }
            (sw.has_lod, seen_meshes.into_iter().collect::<Vec<u32>>())
        };

        // Transactional capacity check + automatic LRU eviction of unreferenced meshes/materials.
        let (missing_mesh_ids, missing_mat_ids) = loop {
            let (missing_mesh_ids, missing_mat_ids, staging_bytes, check) = {
                let sw = self.storage.streaming_world.as_ref().unwrap();
                let missing_mesh_ids: Vec<u32> = unique_mesh_ids
                    .iter()
                    .copied()
                    .filter(|id| !sw.resident_meshes.contains_key(id))
                    .collect();
                let mut mat_set = BTreeSet::new();
                let mut missing_world_meshes = Vec::with_capacity(missing_mesh_ids.len());
                let mut upload_bytes = 0u64;
                for &mid in &missing_mesh_ids {
                    let wm = &sw.world_meshes[mid as usize];
                    missing_world_meshes.push(wm);
                    upload_bytes = upload_bytes
                        .saturating_add(u64::from(wm.vertex_count) * 32)
                        .saturating_add(u64::from(wm.index_count) * 4);
                    let b0 = wm.binding_first as usize;
                    let b1 = b0 + wm.binding_count as usize;
                    for &mat_id in &sw.world_bindings[b0..b1] {
                        if !sw.resident_materials.contains_key(&mat_id) {
                            mat_set.insert(mat_id);
                        }
                    }
                }
                let missing_mat_ids: Vec<u32> = mat_set.into_iter().collect();
                let staging_bytes = if upload_bytes > 0 {
                    upload_bytes.next_multiple_of(65_536)
                } else {
                    0
                };
                let remaining = self
                    .storage
                    .budget
                    .saturating_sub(self.storage.stats.bytes);
                let check = dry_run_mount_pools(
                    &sw.vb_free_list,
                    &sw.ib_free_list,
                    &self.storage.arenas[BINDING].slots,
                    &self.storage.arenas[MATERIAL].slots,
                    &missing_world_meshes,
                    missing_mat_ids.len() as u32,
                    staging_bytes,
                    remaining,
                );
                (missing_mesh_ids, missing_mat_ids, staging_bytes, check)
            };
            match check {
                Ok(()) => break (missing_mesh_ids, missing_mat_ids),
                Err(PoolShortage::StagingBudget) => {
                    let _ = staging_bytes;
                    return Ok(false);
                }
                Err(PoolShortage::Materials) => {
                    let evicted = self
                        .storage
                        .evict_one_lru_material_before(completed, u64::MAX)
                        || self
                            .storage
                            .evict_one_lru_mesh_before(completed, u64::MAX);
                    if !evicted {
                        return Ok(false);
                    }
                }
                Err(PoolShortage::GeometryOrBindings) => {
                    if !self
                        .storage
                        .evict_one_lru_mesh_before(completed, u64::MAX)
                    {
                        return Ok(false);
                    }
                }
            }
        };

        // Index caller-provided mesh & VT tail payloads (read off-thread).
        let mut provided_meshes: HashMap<u32, StreamingMeshPayload> = payload
            .meshes
            .into_iter()
            .map(|m| (m.mesh_id, m))
            .collect();
        let mut provided_tails: HashMap<u32, Vec<u8>> = payload
            .vt_tails
            .into_iter()
            .map(|t| (t.tex_id, t.tail_bytes))
            .collect();

        // Prepare vertex/index data for missing meshes (fallback-read from mesh_packs on rare LRU race).
        let mut mesh_blobs: Vec<(u32, Vec<[u32; 8]>, Vec<u32>)> =
            Vec::with_capacity(missing_mesh_ids.len());
        {
            let sw = self.storage.streaming_world.as_ref().unwrap();
            for &mesh_id in &missing_mesh_ids {
                let wm = &sw.world_meshes[mesh_id as usize];
                let (verts, idxs) = if let Some(p) = provided_meshes.remove(&mesh_id) {
                    ensure!(
                        p.vertices.len() == wm.vertex_count as usize
                            && p.indices.len() == wm.index_count as usize,
                        "StreamingMeshPayload mismatch for mesh_id {mesh_id}"
                    );
                    (p.vertices, p.indices)
                } else {
                    read_mesh_from_pack(&sw.pack_files[wm.pack_id as usize], wm)?
                };
                mesh_blobs.push((mesh_id, verts, idxs));
            }
        }

        // Collect all texture IDs needed by newly uploaded materials AND any already-resident
        // meshes whose lazy BC7 VT tails haven't been ensured yet.
        let needed_textures: Vec<u32> = {
            let sw = self.storage.streaming_world.as_ref().unwrap();
            let mut out = Vec::new();
            for &mat_id in &missing_mat_ids {
                collect_material_textures(&sw.world_materials[mat_id as usize], &mut out);
            }
            for &mesh_id in &unique_mesh_ids {
                if let Some(rm) = sw.resident_meshes.get(&mesh_id) {
                    if !rm.vt_tails_ensured {
                        for &mat_id in &rm.material_ids {
                            collect_material_textures(
                                &sw.world_materials[mat_id as usize],
                                &mut out,
                            );
                        }
                    }
                }
            }
            out
        };
        self.storage
            .stage_lazy_vt_tails(&d, &needed_textures, &mut provided_tails)?;

        // Partition missing meshes into bounded staging chunks (routing <= 24 MiB chunks
        // through the persistent mapped staging ring when available -> zero CreateCommittedResource!)
        // and verify remaining budget BEFORE mutating any pool so `mount_streaming_cell` stays
        // 100% transactional with zero partial allocations.
        struct StagedChunk {
            source: ID3D12Resource,
            base_src_off: u64,
            alloc_bytes: u64,
            payload_bytes: u64,
            transient: bool,
            spans: Vec<(u32, u64, u64, u64, u64)>,
        }
        let mut staged_chunks: Vec<StagedChunk> = Vec::new();
        if !mesh_blobs.is_empty() {
            self.storage.ensure_mesh_staging_ring(&d)?;
            let ring_active = !self
                .storage
                .streaming_world
                .as_ref()
                .unwrap()
                .mesh_staging_ring
                .is_empty();
            let chunk_limit = if ring_active {
                MESH_STAGE_RING_SLOT_BYTES
            } else {
                MESH_STAGE_CHUNK_BYTES
            };
            let mut raw_chunks: Vec<(Vec<u8>, Vec<(u32, u64, u64, u64, u64)>)> = Vec::new();
            let mut cur_data = Vec::<u8>::new();
            let mut cur_spans = Vec::<(u32, u64, u64, u64, u64)>::new();
            for (mesh_id, verts, idxs) in &mesh_blobs {
                let vbytes: &[u8] = bytemuck::cast_slice(verts);
                let ibytes: &[u8] = bytemuck::cast_slice(idxs);
                let need = vbytes.len() + ibytes.len();
                if !cur_data.is_empty() && cur_data.len() + need > chunk_limit {
                    raw_chunks.push((std::mem::take(&mut cur_data), std::mem::take(&mut cur_spans)));
                }
                let v_src_off = cur_data.len() as u64;
                cur_data.extend_from_slice(vbytes);
                let i_src_off = cur_data.len() as u64;
                cur_data.extend_from_slice(ibytes);
                cur_spans.push((
                    *mesh_id,
                    v_src_off,
                    vbytes.len() as u64,
                    i_src_off,
                    ibytes.len() as u64,
                ));
            }
            if !cur_data.is_empty() {
                raw_chunks.push((cur_data, cur_spans));
            }
            // Dry-run ring vs transient allocation so we NEVER touch ring slots if budget fails!
            let mut sim_ring_used: Vec<(bool, usize, usize)> = self
                .storage
                .streaming_world
                .as_ref()
                .unwrap()
                .mesh_staging_ring
                .iter()
                .map(|s| (s.last_fence <= completed, s.used, s.bytes))
                .collect();
            let mut chunk_ring_plan: Vec<Option<usize>> = Vec::with_capacity(raw_chunks.len());
            let mut estimated_transient = 0u64;
            for (data, _) in &raw_chunks {
                let mut picked = None;
                if data.len() <= MESH_STAGE_RING_SLOT_BYTES {
                    for (idx, (ready, used, cap)) in sim_ring_used.iter_mut().enumerate() {
                        if *ready && used.saturating_add(data.len()) <= *cap {
                            *used = used
                                .saturating_add(data.len())
                                .next_multiple_of(256)
                                .min(*cap);
                            picked = Some(idx);
                            break;
                        }
                    }
                }
                if picked.is_none() {
                    estimated_transient = estimated_transient
                        .saturating_add((data.len() as u64).next_multiple_of(65_536));
                }
                chunk_ring_plan.push(picked);
            }
            let remaining = self
                .storage
                .budget
                .saturating_sub(self.storage.stats.bytes);
            if estimated_transient > remaining {
                return Ok(false);
            }
            // Allocate transient buffers first so any OOM/budget abort happens before writing ring slots.
            let mut transient_bufs: Vec<Option<(ID3D12Resource, u64)>> =
                Vec::with_capacity(raw_chunks.len());
            let mut total_alloc = 0u64;
            for ((data, _), &ring_idx) in raw_chunks.iter().zip(&chunk_ring_plan) {
                if ring_idx.is_some() {
                    transient_bufs.push(None);
                } else {
                    let source = create_upload_buffer(&d, data, "streaming mesh upload")?;
                    let alloc_bytes = size(&d, &source);
                    total_alloc = total_alloc.saturating_add(alloc_bytes);
                    if total_alloc > remaining {
                        return Ok(false);
                    }
                    transient_bufs.push(Some((source, alloc_bytes)));
                }
            }
            for ((data, spans), (ring_idx, trans)) in raw_chunks
                .into_iter()
                .zip(chunk_ring_plan.into_iter().zip(transient_bufs))
            {
                let payload_bytes = data.len() as u64;
                if let Some(slot_idx) = ring_idx {
                    let sw = self.storage.streaming_world.as_mut().unwrap();
                    let slot = &mut sw.mesh_staging_ring[slot_idx];
                    let base_src_off = slot.write_slice(&data)?;
                    staged_chunks.push(StagedChunk {
                        source: slot.buf.clone(),
                        base_src_off,
                        alloc_bytes: 0,
                        payload_bytes,
                        transient: false,
                        spans,
                    });
                } else {
                    let (source, alloc_bytes) = trans.unwrap();
                    staged_chunks.push(StagedChunk {
                        source,
                        base_src_off: 0,
                        alloc_bytes,
                        payload_bytes,
                        transient: true,
                        spans,
                    });
                }
            }
            for chunk in &staged_chunks {
                if chunk.transient {
                    self.storage.reserve(chunk.alloc_bytes)?;
                    self.storage.stats.uploading += chunk.alloc_bytes;
                }
                self.storage.stats.geometry_uploads += 1;
                self.storage.stats.upload_bytes += chunk.payload_bytes;
            }
        }

        // Upload newly required materials into `arenas[MATERIAL]`.
        for &mat_id in &missing_mat_ids {
            let mat = self.storage.streaming_world.as_ref().unwrap().world_materials[mat_id as usize];
            let r = self.storage.arenas[MATERIAL].push(&[mat])?;
            self.storage.stats.material_uploads += 1;
            self.storage.stats.upload_bytes += size_of::<Material>() as u64;
            let sw = self.storage.streaming_world.as_mut().unwrap();
            let tick = sw.next_tick();
            sw.insert_resident_material(ResidentMaterial {
                material_id: mat_id,
                refcount: 0,
                pinned: false,
                mat_slot: r.start,
                lru_tick: tick,
                unreferenced_fence: 0,
            });
            sw.stats.active_materials += 1;
        }

        // Upload newly required meshes into `vb_pool`, `ib_pool` (async CopyBufferRegion), and `arenas[BINDING]`.
        for chunk in staged_chunks {
            let mut copies = Vec::with_capacity(chunk.spans.len() * 2);
            for (mesh_id, v_src_off, v_len, i_src_off, i_len) in chunk.spans {
                let (wm_bind_first, wm_bind_count, vcount, icount) = {
                    let wm = &self.storage.streaming_world.as_ref().unwrap().world_meshes
                        [mesh_id as usize];
                    (
                        wm.binding_first as usize,
                        wm.binding_count as usize,
                        wm.vertex_count,
                        wm.index_count,
                    )
                };
                let (vb_range, ib_range) = {
                    let sw = self.storage.streaming_world.as_mut().unwrap();
                    (
                        sw.vb_free_list.take(vcount)?,
                        sw.ib_free_list.take(icount)?,
                    )
                };
                copies.push(BufferCopy {
                    target_is_index: false,
                    dst_offset: u64::from(vb_range.start) * 32,
                    src_offset: chunk.base_src_off + v_src_off,
                    bytes: v_len,
                });
                copies.push(BufferCopy {
                    target_is_index: true,
                    dst_offset: u64::from(ib_range.start) * 4,
                    src_offset: chunk.base_src_off + i_src_off,
                    bytes: i_len,
                });

                // Relocate mesh's material bindings to GPU `arenas[MATERIAL]` slots.
                let (relocated_bindings, unique_mats, alpha_flags, cutouts) = {
                    let sw = self.storage.streaming_world.as_ref().unwrap();
                    let raw = &sw.world_bindings[wm_bind_first..wm_bind_first + wm_bind_count];
                    let mut relocated = Vec::with_capacity(raw.len());
                    let mut mat_set = BTreeSet::new();
                    let mut flags = 0u32;
                    let mut cutouts = Vec::new();
                    for &mid in raw {
                        let slot = sw.resident_materials[&mid].mat_slot;
                        relocated.push(slot);
                        if mat_set.insert(mid) {
                            let m = &sw.world_materials[mid as usize];
                            flags |= m.flags & (MAT_FLAG_ALPHA_MASK | MAT_FLAG_ALPHA_BLEND);
                            if m.flags & MAT_FLAG_ALPHA_MASK != 0 && m.base_tex != u32::MAX {
                                cutouts.push(m.base_tex);
                            }
                        }
                    }
                    cutouts.sort_unstable();
                    cutouts.dedup();
                    (
                        relocated,
                        mat_set.into_iter().collect::<Vec<u32>>(),
                        flags,
                        cutouts,
                    )
                };
                let bind_range = self.storage.arenas[BINDING].push(&relocated_bindings)?;
                self.storage.stats.upload_bytes += u64::from(bind_range.length) * 4;
                if alpha_flags != 0 {
                    self.storage
                        .binding_alpha
                        .insert(bind_range.start, alpha_flags);
                }
                if !cutouts.is_empty() {
                    self.storage
                        .packed_cutouts
                        .insert(bind_range.start, cutouts);
                }

                let sw = self.storage.streaming_world.as_mut().unwrap();
                let tick = sw.next_tick();
                for &mid in &unique_mats {
                    sw.acquire_material_ref(mid, tick);
                }
                sw.insert_resident_mesh(ResidentMesh {
                    mesh_id,
                    refcount: 0,
                    pinned: false,
                    vt_tails_ensured: true,
                    vb_range,
                    ib_range,
                    bind_range,
                    material_ids: unique_mats,
                    alpha_flags,
                    lru_tick: tick,
                    unreferenced_fence: 0,
                });
                sw.stats.resident_meshes += 1;
                sw.stats.cached_unreferenced_meshes += 1;
                sw.stats.active_vertices += vcount;
                sw.stats.active_indices += icount;
                sw.stats.mesh_uploads_total += 1;
            }

            self.storage.staged_buffers.push(BufferUpload {
                source: chunk.source,
                copies,
                transient: chunk.transient,
            });
        }

        // Assign chunk slot, bump mesh refcounts, and materialize 128B GPU Instances.
        let chunk_slot = self
            .storage
            .streaming_world
            .as_mut()
            .unwrap()
            .free_chunk_slots
            .take(1)?
            .start;

        let mut gpu_instances = Vec::with_capacity(payload.instances.len());
        {
            let sw = self.storage.streaming_world.as_mut().unwrap();
            let tick = sw.next_tick();
            for &mesh_id in &unique_mesh_ids {
                sw.acquire_mesh_ref(mesh_id, tick);
            }
            for src in &payload.instances {
                let rm = &sw.resident_meshes[&src.mesh_id];
                gpu_instances.push(Instance {
                    position: src.position,
                    chunk: chunk_slot,
                    scale: src.scale,
                    short_id: src.short_id,
                    center: src.center,
                    material_offset: rm.bind_range.start,
                    extent: src.extent,
                    has_far: 0,
                    tint: [1.0, 1.0, 1.0],
                    pad: rm.alpha_flags,
                    draws: [
                        Draw {
                            count: rm.ib_range.length,
                            first: rm.ib_range.start,
                            base: rm.vb_range.start as i32,
                            reserved: if has_lod { rm.bind_range.start } else { 0 },
                        },
                        Draw::default(),
                    ],
                    rotation: src.rotation,
                });
            }
            if !sw.shadow_lod.is_empty() {
                sw.shadow_lod.apply(&mut gpu_instances);
            }
        }

        // Push into fixed GPU Instance Arena (contiguous fast path, fragmented fallback).
        let arena_ranges = self.storage.arenas[INSTANCE].push_fragmented(&gpu_instances)?;
        self.storage.stats.instance_uploads += u64::from(inst_count);
        self.storage.stats.upload_bytes += u64::from(inst_count) * size_of::<Instance>() as u64;

        let mut blend_instances = Vec::new();
        for (slot, inst) in arena_ranges
            .iter()
            .flat_map(|r| r.start..r.start + r.length)
            .zip(gpu_instances.iter())
        {
            if inst.pad & MAT_FLAG_ALPHA_BLEND != 0 {
                blend_instances.push((slot, *inst));
            }
        }

        let mesh_refs = if payload.mesh_refs.is_empty() && !payload.instances.is_empty() {
            synthesize_mesh_refs(&payload.instances)
        } else {
            payload.mesh_refs
        };

        let sw = self.storage.streaming_world.as_mut().unwrap();
        sw.slot_origins[chunk_slot as usize] = payload.origin;
        let blend_delta = blend_instances.len() as u32;
        let cell = MountedCell {
            cell_id: payload.cell_id,
            tier: payload.tier,
            cx: payload.cx,
            cz: payload.cz,
            chunk_slot,
            arena_ranges,
            unique_mesh_ids,
            origin: payload.origin,
            bounds_min: payload.bounds_min,
            bounds_max: payload.bounds_max,
            instances: gpu_instances,
            blend_instances,
            mesh_refs,
        };
        sw.pending_vsm_mounted.push(cell.cell_id);
        sw.pending_vsm_dirty_aabbs
            .push((cell.tier, cell.bounds_min, cell.bounds_max));
        sw.stats.resident_cells += 1;
        sw.stats.tier_cells[cell.tier as usize] += 1;
        sw.stats.active_instances += inst_count;
        sw.stats.active_blend_instances += blend_delta;
        if blend_delta > 0 {
            sw.blend_dirty = true;
        }
        sw.stats.mounted_total += 1;
        sw.cells.insert(cell.cell_id, cell);
        sw.dirty = true;
        Ok(true)
    }

    /// Unmount a resident cell by `cell_id`, decrementing mesh refcounts and
    /// retiring GPU instance/chunk slots behind the active DX12 graphics fence.
    pub fn unmount_streaming_cell(&mut self, cell_id: u32) -> Result<bool> {
        let completed = self.completed();
        self.storage.collect(&self.ctx.device, completed);

        let retire_fence = self.storage.retire_fence_for_streaming();
        let cell = {
            let sw = self
                .storage
                .streaming_world
                .as_mut()
                .context("renderer was not opened with open_streaming_world")?;
            let Some(cell) = sw.cells.remove(&cell_id) else {
                return Ok(false);
            };
            let tick = sw.next_tick();
            for &mesh_id in &cell.unique_mesh_ids {
                sw.release_mesh_ref(mesh_id, retire_fence.direct, tick);
            }
            let inst_count = cell.instances.len() as u32;
            let blend_delta = cell.blend_instances.len() as u32;
            sw.stats.resident_cells = sw.stats.resident_cells.saturating_sub(1);
            sw.stats.tier_cells[cell.tier as usize] =
                sw.stats.tier_cells[cell.tier as usize].saturating_sub(1);
            sw.stats.active_instances = sw.stats.active_instances.saturating_sub(inst_count);
            sw.stats.active_blend_instances =
                sw.stats.active_blend_instances.saturating_sub(blend_delta);
            if blend_delta > 0 {
                sw.blend_dirty = true;
            }
            sw.stats.unmounted_total += 1;
            sw.pending_vsm_unmounted.push(cell.cell_id);
            sw.pending_vsm_dirty_aabbs
                .push((cell.tier, cell.bounds_min, cell.bounds_max));
            sw.dirty = true;
            cell
        };

        for r in &cell.arena_ranges {
            self.storage.retire_streaming_slot(INSTANCE, *r);
        }
        self.storage.retire_chunk_slot(cell.chunk_slot);
        Ok(true)
    }

    /// Commit batched mount/unmount changes (single batched lazy VT tail upload,
    /// zero-alloc persistent ring `active_slots` copy, incremental blend queue
    /// refresh, and tier-aware VSM dirty-rect invalidation).
    pub fn flush_streaming_world_updates(&mut self) -> Result<()> {
        let completed = self.completed();
        let d = self.ctx.device.clone();
        self.storage.collect(&d, completed);

        // Flush any batched lazy BC7 VT tails into ONE upload buffer per frame.
        self.storage.flush_pending_vt_tails(&d)?;

        let Some(sw) = self.storage.streaming_world.as_mut() else {
            return Ok(());
        };
        if !sw.dirty {
            return Ok(());
        }

        let blend_dirty = sw.blend_dirty;
        sw.blend_dirty = false;
        let mounted_ids = std::mem::take(&mut sw.pending_vsm_mounted);
        let unmounted_ids = std::mem::take(&mut sw.pending_vsm_unmounted);
        let dirty_aabbs = std::mem::take(&mut sw.pending_vsm_dirty_aabbs);
        sw.dirty = false;

        let mut active_ids = std::mem::take(&mut sw.active_ids_scratch);
        active_ids.clear();
        active_ids.reserve(sw.stats.active_instances as usize);
        for cell in sw.cells.values() {
            for r in &cell.arena_ranges {
                active_ids.extend(r.start..r.start + r.length);
            }
        }

        // Write `active_ids` into a fence-completed slot of the persistent 4-slot
        // mapped upload ring (zero CreateCommittedResource churn!).
        let ring_idx = if sw
            .active_ring
            .get(sw.active_ring_current)
            .is_some_and(|s| s.last_fence <= completed)
        {
            Some(sw.active_ring_current)
        } else {
            sw.active_ring
                .iter()
                .position(|s| s.last_fence <= completed)
        };
        if let Some(idx) = ring_idx {
            let slot = &mut sw.active_ring[idx];
            slot.write_ids(&active_ids)?;
            let next_active = slot.buf.clone();
            sw.active_ring_current = idx;
            let upload_bytes = (active_ids.len() * 4) as u64;
            sw.active_ids_scratch = active_ids;
            self.storage.active = next_active;
            self.storage.active_revision = self.storage.active_revision.wrapping_add(1);
            self.storage.stats.upload_bytes += upload_bytes;
        } else {
            // Defensive fallback if >4 flushes are somehow concurrently in flight.
            let ids_copy = active_ids;
            let res = self.storage.rebuild_streaming_active_slots(&d, &ids_copy);
            self.storage
                .streaming_world
                .as_mut()
                .unwrap()
                .active_ids_scratch = ids_copy;
            res?;
        }

        if blend_dirty {
            self.storage.packed_blend = None;
            let sw = self.storage.streaming_world.as_ref().unwrap();
            let blend_instances = &mut self.storage.blend_instances;
            blend_instances.clear();
            blend_instances.reserve(sw.stats.active_blend_instances as usize);
            for cell in sw.cells.values() {
                if !cell.blend_instances.is_empty() {
                    blend_instances.extend_from_slice(&cell.blend_instances);
                }
            }
        }

        if let Some(vsm_cache) = self.targets.as_mut().and_then(|t| t.vsm.as_mut()) {
            let sw = self.storage.streaming_world.as_ref().unwrap();
            let invalidated = vsm_cache.apply_streaming_updates(
                sw,
                &mounted_ids,
                &unmounted_ids,
                &dirty_aabbs,
            );
            self.storage
                .streaming_world
                .as_mut()
                .unwrap()
                .stats
                .vsm_invalidations += invalidated;
        }
        Ok(())
    }

    /// Current residency statistics for HUD and profiling.
    pub fn streaming_world_stats(&self) -> StreamingWorldStats {
        self.storage
            .streaming_world
            .as_ref()
            .map(|sw| sw.stats)
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f64_cell_origins_preserve_sub_millimeter_precision_at_23km() {
        let cell_origin = DVec3::new(16_384.0, 0.0, -13_312.0);
        let far_origin = DVec3::new(-8_192.0, 12.5, 10_240.0);
        // Camera standing 0.123456 m from the 16.4 km cell origin.
        let camera_pos = DVec3::new(16_384.123_456, 4.5, -13_312.0 + 0.987_654);
        let origins = compute_cell_origins(&[cell_origin, far_origin], camera_pos);
        assert_eq!(origins.len(), 2);
        // Local offset must remain accurate to < 1e-6 m even at 16+ km world coordinates.
        assert!((f64::from(origins[0][0]) - (-0.123_456)).abs() < 1e-6);
        assert!((f64::from(origins[0][1]) - (-4.5)).abs() < 1e-6);
        assert!((f64::from(origins[0][2]) - (-0.987_654)).abs() < 1e-6);
        assert_eq!(origins[0][3], 0.0);
        // Distant cell 24 km away still has finite exact f32 delta.
        assert!((f64::from(origins[1][0]) - (far_origin.x - camera_pos.x)).abs() < 0.01);
        assert!((f64::from(origins[1][2]) - (far_origin.z - camera_pos.z)).abs() < 0.01);
    }

    #[test]
    fn dry_run_detects_exact_pool_shortages_and_fragmentation() {
        let mut vb = FreeList::new(100);
        let ib = FreeList::new(300);
        let bind = FreeList::new(20);
        let mat = FreeList::new(10);
        // Fragment vb into [0..30] (free), [30..60] (used), [60..100] (free).
        let _r0 = vb.take(30).unwrap();
        let _r1 = vb.take(30).unwrap();
        vb.give(_r0);
        assert_eq!(vb.total_free(), 70);

        let big_mesh = WorldMesh {
            vertex_count: 50,
            index_count: 30,
            binding_count: 2,
            ..Default::default()
        };
        let two_medium = [
            WorldMesh {
                vertex_count: 30,
                index_count: 30,
                binding_count: 2,
                ..Default::default()
            },
            WorldMesh {
                vertex_count: 40,
                index_count: 30,
                binding_count: 2,
                ..Default::default()
            },
        ];
        // A single 50-vertex mesh cannot fit across 30 + 40 fragments.
        assert_eq!(
            dry_run_mount_pools(&vb, &ib, &bind, &mat, &[&big_mesh], 1, 1024, 4096),
            Err(PoolShortage::GeometryOrBindings)
        );
        // Two meshes (30 + 40) fit cleanly across the two fragments without mutating originals.
        assert!(dry_run_mount_pools(
            &vb,
            &ib,
            &bind,
            &mat,
            &[&two_medium[0], &two_medium[1]],
            2,
            1024,
            4096
        )
        .is_ok());
        // Material shortage reported distinctly.
        assert_eq!(
            dry_run_mount_pools(&vb, &ib, &bind, &mat, &[&two_medium[0]], 11, 1024, 4096),
            Err(PoolShortage::Materials)
        );
        // Staging budget shortage reported distinctly.
        assert_eq!(
            dry_run_mount_pools(&vb, &ib, &bind, &mat, &[&two_medium[0]], 1, 8192, 4096),
            Err(PoolShortage::StagingBudget)
        );
    }
}
