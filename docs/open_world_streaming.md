# Vectis Open-World Streaming Architecture

This document defines the **single unified open-world streaming format and DX12 streaming runtime** in Vectis. There is **no** mode split between "shared geometry" and "streamed geometry" worlds: every open world uses the **exact same on-disk layout** (deduplicated shared asset packs + lightweight spatial cells referencing `mesh_id`) and the **exact same fixed-budget GPU streaming pools**.

Both target mega-worlds run through this one unified pipeline:
1. **UE5 `CitySample_BigCity_glTF`**: 18 km × 23 km, 8.81M instances, 10.56B instanced triangles, 20,842 unique meshes (~1.4 GiB total packed geometry), 3,936 materials, 8,542 textures. Because total geometry fits inside the fixed VRAM pool, mounted meshes stay resident with near-zero eviction while 8.81M instances stream across 3 spatial tiers.
2. **GTA6 250-tile `gta6_fullmap_gltf`**: 23 km × 20 km, 250 × 1 km tiles, 1.55M instances, 7.32B instanced triangles, 121,452 unique meshes (55.8 GiB packed VB + 23.6 GiB packed IB), 1.15M raw materials (deduplicated on cook), 71,400 PNG textures. The exact same runtime naturally streams and LRU-evicts meshes, materials, bindings, instances, and BC7 VT mip tails within the fixed 16 GiB GPU budget.

---

## 1. Unified On-Disk Layout (`out/<world>/`)

```text
out/<world>/
├── world.json                  # Spatial index, world bounds, pack list, landmarks, cells[]
├── meshes.bin                  # Fixed 64-byte WorldMesh[] indexed by mesh_id (0..mesh_count)
├── mesh_packs/
│   ├── pack_0000.bin           # Packed 32B vertices + u32 indices chunks (<= 2 GiB each, random-access by WorldMesh)
│   └── pack_0001.bin ...       # Zero cross-cell mesh duplication (BigCity: 1 pack; GTA6 250-tile: ~40 packs)
├── materials.bin               # Deduplicated 96-byte vectis_render::scene::Material[] indexed by material_id
├── bindings.bin                # u32 material_id[] indexed by WorldMesh.binding_first..+binding_count
├── texture_inputs.json         # [tex_id, source_abs_path, srgb] manifest emitted by cooker for cook_textures.py
├── textures.json               # Global BC7 VT texture index ([index, path, w, h, offset, size, srgb], up to 200,000)
├── bc7/{srgb,linear}/*.dds     # Full-mip DX10 BC7 DDS files (textures.json may also point directly to reused .dds/.bc7 caches!)
├── cluster_lod/                # Optional Cluster LOD / Virtual Geometry acceleration (auto-used when present & total VB fits pool)
│   ├── cluster-lod.vg-bin
│   ├── cluster-lod.vg-pages
│   └── cluster-lod.vg-json
└── cells/
    ├── t0_X_Z.cell             # Tier 0 macro cells (1024 m): header + compact WorldCellInstance[] + unique mesh_id[]
    ├── t1_X_Z.cell             # Tier 1 mid cells (256 m)
    └── t2_X_Z.cell             # Tier 2 near cells (256 m)
```

### 1.1 `meshes.bin` Record (`64` bytes, little-endian, `#[repr(C)]`)

```rust
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WorldMesh {
    pub pack_id: u32,            // index into world.json `mesh_packs[]`
    pub vertex_count: u32,       // packed 32-byte vertices ([u32; 8])
    pub index_count: u32,        // u32 triangle indices (local to vertex 0 of this mesh)
    pub binding_first: u32,      // first offset in bindings.bin
    pub binding_count: u32,      // primitive count (= length in bindings.bin)
    /// Bit 0: has alpha MASK, Bit 1: has alpha BLEND, Bit 2: mirrored copy (flipped winding).
    pub flags: u32,
    pub vertex_byte_offset: u64, // byte offset of vertex data inside mesh_packs[pack_id]
    pub index_byte_offset: u64,  // byte offset of index data inside mesh_packs[pack_id]
    pub local_min: [f32; 3],
    pub local_max: [f32; 3],
}
```
*(Size check: `6*4 + 2*8 + 6*4 = 64` bytes, 8-byte aligned.)*

### 1.2 `cells/*.cell` Binary Layout (little-endian)

1. **Header (`64` bytes)**:
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
   pub struct WorldCellHeader {
       pub magic: [u8; 4],        // *b"VWCL"
       pub version: u32,          // 1
       pub tier: u32,             // 0 = macro (1024 m), 1 = mid (256 m), 2 = near (256 m)
       pub cx: i32,
       pub cz: i32,
       pub instance_count: u32,
       pub unique_mesh_count: u32,
       pub blend_instance_count: u32,
       pub origin_x: f64,
       pub origin_y: f64,
       pub origin_z: f64,
       pub _pad: [u32; 2],
   }
   ```
2. **Instances (`instance_count` × `72` bytes)**:
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
   pub struct WorldCellInstance {
       pub mesh_id: u32,          // index into meshes.bin
       pub short_id: u32,         // globally unique non-zero u32 ID
       pub position: [f32; 3],    // cell-local f32 relative to header.origin
       pub scale: [f32; 3],       // strictly positive (> 0)
       pub rotation: [f32; 4],    // normalized [x, y, z, w] quaternion
       pub center: [f32; 3],      // cell-local oriented AABB center
       pub extent: [f32; 3],      // world-oriented AABB half-extents
   }
   ```
   - Sorted by **descending world AABB diagonal**.
   - Contains **no** hardcoded GPU VB/IB/Material offsets; the runtime patches offsets dynamically from the refcounted GPU mesh/material residency cache on mount.
3. **Unique Mesh Refs (`unique_mesh_count` × `16` bytes)**:
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
   pub struct WorldCellMeshRef {
       pub mesh_id: u32,
       pub max_scale: f32,
       pub max_extent: f32,
       pub instance_count: u32,
   }
   ```

### 1.3 Three Spatial Streaming Tiers (with Hysteresis)
- **Tier 0 (`macro`, 1024 m cells)**: world AABB diagonal `>= 35.0 m` (skyscrapers, highways, bridges, terrain, distant skyline). Default load radius `16_000 m` (auto-capped by VB pool budget if needed).
- **Tier 1 (`mid`, 256 m cells)**: `8.0 m <= diag < 35.0 m`. Default load radius `900 m`, unload `1100 m`.
- **Tier 2 (`near`, 256 m cells)**: `diag < 8.0 m`. Default load radius `380 m`, unload `500 m`.

### 1.4 `world.json` Schema
```json
{
  "format": "vectis-open-world",
  "version": 1,
  "source": "...",
  "cell_size_m": 256.0,
  "macro_cell_size_m": 1024.0,
  "mesh_count": 20842,
  "material_count": 3936,
  "binding_count": 50666,
  "texture_count": 8542,
  "total_vertices": 34029080,
  "total_indices": 94333236,
  "total_instances": 8808538,
  "total_triangles": 10555000000,
  "tier_counts": [24000, 180000, 8604538],
  "world_min": [-8716.8, -3.5, -13158.1],
  "world_max": [16660.3, 1076.8, 10747.1],
  "mesh_packs": ["mesh_packs/pack_0000.bin"],
  "default_spawn": { "name": "Downtown Street", "eye": [0, 4.5, 0], "target": [10, 5, 0], "fov": 60.0 },
  "landmarks": [ ... ],
  "cells": [
    {
      "id": 0,
      "tier": 0,
      "cx": -2,
      "cz": -2,
      "file": "cells/t0_-2_-2.cell",
      "origin": [-2048.0, 0.0, -2048.0],
      "bounds_min": [...],
      "bounds_max": [...],
      "instance_count": 1234,
      "unique_mesh_count": 420,
      "triangle_count": 5678901,
      "byte_size": 95680
    }
  ]
}
```

---

## 2. Unified Texture Indexing & BC7 Cache Reuse

1. **Single-glTF input (`--mode gltf`, BigCity)**:
   - Scan `materials[0..N]` for `baseColorTexture` (`srgb=1`), `metallicRoughnessTexture` (`0`), `normalTexture` (`0`), `occlusionTexture` (`0`), `emissiveTexture` (`1`).
   - Collect unique `(image_idx, srgb)` pairs, sort ascending by `(image_idx, srgb)`, assign compacted ID `0..K-1`.
   - Write `bc7/{srgb|linear}/t{image_idx:05d}.dds` and `textures.json` (100% unchanged from existing BigCity cook!).
2. **Multi-tile input (`--mode tiles`, GTA6 `world_tiles.json`)**:
   - Collect unique `(canonical_image_path, srgb)` across all bound material slots across all tiles (ignoring optional `KHR_materials_*` except `KHR_materials_emissive_strength.emissiveStrength`, and ignoring extra vertex attributes `TEXCOORD_2/3`, `_COLOR0/1`).
   - Sort ascending and assign global ID `0..K-1` (supporting up to `200_000` textures).
   - Emit `texture_inputs.json` (`[[tex_id, source_abs_path, srgb], ...]`).
   - `cook_textures.py --from-manifest <dir>/texture_inputs.json --reuse-dds-dir out/vice_preview/hd_bc --reuse-bc7-dir out/vice_preview/city/bc` reuses existing valid BC7 DDS (by filename stem in `srgb/` or `linear/`) and raw `v1-<sha256>.bc7` files directly (recording absolute/relative paths and exact `offset` `148` or `0` in `textures.json` — supported natively by `vt_source::load_packed`!), encoding only uncached images with GPU `texconv.exe`!
   - Both `.jpg` and `.png` are supported; dimensions `< 4` (e.g. `1×1`) or non-power-of-two are resized to valid power-of-two in `[4, 16384]` (`1×1 -> 4×4`).

---

## 3. Unified Fixed-Budget DX12 Streaming Runtime API (`vectis_rhi_dx12::city`)

Defined in `crates/vectis-rhi-dx12/src/city/streaming_world.rs` and re-exported from `crates/vectis-rhi-dx12/src/city/mod.rs`.

**One single pool architecture** — no mode enum:
- `vb_pool` (`DEFAULT` VRAM, capped at `min(config.vertex_pool_bytes, world_vb_bytes)`, `<= 3.5 GiB`) + `FreeList`
- `ib_pool` (`DEFAULT` VRAM, capped at `min(config.index_pool_bytes, world_ib_bytes)`, `<= 1.5 GiB`) + `FreeList`
- `arenas[INSTANCE]` (`UPLOAD`, `config.max_active_instances` slots, default `524_288`) + `FreeList`
- `arenas[MATERIAL]` (`UPLOAD`, `min(config.max_active_materials, world_materials)`, default `131_072`) + `FreeList`
- `arenas[BINDING]` (`UPLOAD`, `min(config.max_active_bindings, world_bindings)`, default `524_288`) + `FreeList`
- `origins` (`UPLOAD`, `config.max_resident_cells` slots, default `512`) + `FreeList`
- **Refcounted Mesh & Material LRU Cache**:
  - `mesh_id -> ResidentMesh { refcount, vb_range, ib_range, bind_range, material_ids, alpha_flags, lru_tick }`
  - `material_id -> ResidentMaterial { refcount, mat_slot, tex_ids, lru_tick }`
  - Unreferenced (`refcount == 0`) meshes and materials remain cached until pool space is needed, then evict LRU and retire behind `self.last` graphics fence!
- **Lazy BC7 VT Mip Tails**:
  - At startup, `textures.json` metadata is parsed without reading 71,400 DDS files from disk.
  - Whenever a newly mounted material references a `tex_id` whose ≤64px tail is not yet uploaded, `runtime` loads its tail and creates its SRV at slot `tex_id` (and binds its `vt_source::Source` to `vt::Runtime`).
  - `vt_source::load_packed` supports up to `200_000` textures cleanly.
- **Async GPU Staging Uploads**:
  - Newly mounted mesh vertices/indices are copied into `vb_pool`/`ib_pool` via `CopyBufferRegion` recorded on the direct command list at the start of the frame (transition `SRV/IB -> COPY_DEST -> copy -> SRV/IB`, staging buffer retired behind fence) — **zero synchronous `wait_until` GPU stalls!**
- **Optional Cluster LOD / VG Acceleration**:
  - If `lod` (`cluster_lod/cluster-lod.vg-bin`) is passed AND all world geometry fits in `vb_pool`/`ib_pool`, `open_streaming_world` automatically enables Mesh Shader + VG 64 KiB page streaming + Visibility Buffer + GPU Cluster Traversal + Cones + Shadow LOD on the exact same pools!
- **Dynamic VSM Shadows**:
  - Projects casters with their cell's `f64` origin and invalidates only VSM pages overlapping mounted/unmounted cell bounds.
- **Zero Target Rebuilds**:
  - `max_commands` is pinned to `config.max_active_instances` and `packed_capacity` is pinned at startup; mounting/unmounting cells never flushes the GPU or rebuilds `Targets`.

### Locked Public Rust API

```rust
pub const DEFAULT_MAX_STREAMING_INSTANCES: u32 = 524_288;
pub const DEFAULT_MAX_STREAMING_CELLS: u32 = 512;
pub const DEFAULT_VERTEX_POOL_BYTES: u64 = 3_221_225_472; // 3.0 GiB (100.6M packed 32B vertices)
pub const DEFAULT_INDEX_POOL_BYTES: u64 = 1_288_490_188;  // 1.2 GiB (322M u32 indices)
pub const DEFAULT_MAX_STREAMING_MATERIALS: u32 = 131_072;
pub const DEFAULT_MAX_STREAMING_BINDINGS: u32 = 524_288;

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

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct StreamingCellMeshRef {
    pub mesh_id: u32,
    pub max_scale: f32,
    pub max_extent: f32,
    pub instance_count: u32,
}

/// CPU-decoded spatial cell + any missing meshes read asynchronously from mesh_packs.
pub struct StreamingCellPayload {
    pub cell_id: u32,
    pub tier: u32,
    pub cx: i32,
    pub cz: i32,
    pub origin: vectis_math::DVec3,
    pub bounds_min: vectis_math::DVec3,
    pub bounds_max: vectis_math::DVec3,
    pub instances: Vec<StreamingCellInstance>,
    pub mesh_refs: Vec<StreamingCellMeshRef>,
    /// Pre-read vertex/index payloads for meshes needed by this cell that were not yet GPU-resident.
    pub meshes: Vec<StreamingMeshPayload>,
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
```

Methods on `vectis_rhi_dx12::city::Renderer`:
```rust
impl Renderer {
    /// Open any cooked open-world directory (`world.json` + `meshes.bin` + `mesh_packs/` + `materials.bin` + `bindings.bin` + `textures.json`).
    pub fn open_streaming_world(
        dir: &Path,
        config: StreamingWorldConfig,
        lod: Option<&Path>,
    ) -> Result<Self>;

    /// Query which mesh IDs are currently resident (or cached) on GPU so background I/O only reads missing meshes.
    pub fn is_streaming_mesh_resident(&self, mesh_id: u32) -> bool;

    /// Mount a decoded cell (and any newly loaded meshes) into the fixed GPU pools.
    /// Evicts unreferenced LRU meshes/materials automatically when pool space is tight.
    /// Returns `Ok(false)` if active pools still lack room (caller should evict farthest cells and retry).
    pub fn mount_streaming_cell(&mut self, payload: StreamingCellPayload) -> Result<bool>;

    /// Unmount a resident cell by `cell_id`, decrementing mesh/material refcounts and retiring GPU instance/chunk slots behind the fence.
    pub fn unmount_streaming_cell(&mut self, cell_id: u32) -> Result<bool>;

    /// Commit batched mount/unmount changes (queue async VB/IB copies, rebuild `active_slots`, refresh blend queue, push VSM dirty rects).
    pub fn flush_streaming_world_updates(&mut self) -> Result<()>;

    /// Current residency statistics for HUD and profiling.
    pub fn streaming_world_stats(&self) -> StreamingWorldStats;
}
```

---

## 4. Verification & Delivery Targets

- **World 1 (`out/big_city_world/`)**: FULL 18 km × 23 km UE5 `CitySample_BigCity_glTF` (8.81M instances, 20.8K unique meshes, 8,542 BC7 VT textures) cooked, launched, visually verified, and multi-km flythrough benchmarked on RTX 5080.
- **World 2 (`out/gta6_world/`)**: FULL 23 km × 20 km GTA6 250-tile `gta6_fullmap_gltf` (1.55M instances, 121.5K unique meshes / 55.8 GiB VB / 23.6 GiB IB, deduplicated materials, 71,400 BC7 VT textures reusing `out/vice_preview/hd_bc` + `city/bc`) cooked and verified on the **exact same `open_world.exe` binary** with real mesh/material/cell streaming & LRU eviction under fixed VRAM pools!
- **Workspace hygiene**: Never touch sibling work (`tools/packed_city/geometry.py`, `examples/vice_city/view_core_fixed.cmd`, `out/vice_preview/city_fixed/`).
