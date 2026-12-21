//! Unified open-world manifest (`world.json`), mesh table (`meshes.bin`),
//! random-access `mesh_packs/pack_NNNN.bin` reader, BC7 VT tail reader, and `VWCL` cell decoder.
//!
//! Matches `docs/open_world_streaming.md` §1 byte-for-byte.
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut, pod_read_unaligned, Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::mem::size_of;
use std::path::{Path, PathBuf};
use vectis_math::DVec3;
use vectis_render::controls::Pose;
use vectis_render::scene::Material;

pub const WORLD_FORMAT: &str = "vectis-open-world";
pub const WORLD_VERSION: u32 = 1;
pub const CELL_MAGIC: [u8; 4] = *b"VWCL";
pub const CELL_VERSION: u32 = 1;
pub const TIER_COUNT: usize = 3;
const BC7_BLOCK_BYTES: u64 = 16;

/// Fixed 64-byte mesh descriptor stored in `meshes.bin` (indexed by `mesh_id`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WorldMesh {
    pub pack_id: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub binding_first: u32,
    pub binding_count: u32,
    /// Bit 0: has alpha MASK, Bit 1: has alpha BLEND, Bit 2: mirrored copy.
    pub flags: u32,
    pub vertex_byte_offset: u64,
    pub index_byte_offset: u64,
    pub local_min: [f32; 3],
    pub local_max: [f32; 3],
}

/// 64-byte little-endian binary header at the start of every `cells/*.cell` file.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WorldCellHeader {
    pub magic: [u8; 4],
    pub version: u32,
    pub tier: u32,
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

/// Compact 72-byte cell-local instance record (no hardcoded GPU offsets).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CellInstance {
    pub mesh_id: u32,
    pub short_id: u32,
    pub position: [f32; 3],
    pub scale: [f32; 3],
    pub rotation: [f32; 4],
    pub center: [f32; 3],
    pub extent: [f32; 3],
}

/// 16-byte unique mesh reference trailing each `.cell` instance array.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CellMeshRef {
    pub mesh_id: u32,
    pub max_scale: f32,
    pub max_extent: f32,
    pub instance_count: u32,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Landmark {
    pub name: String,
    pub eye: [f64; 3],
    pub target: [f64; 3],
    #[serde(default = "default_fov")]
    pub fov: f32,
}

fn default_fov() -> f32 {
    60.0
}

impl Landmark {
    pub fn to_pose(&self) -> Result<(Pose, f32)> {
        ensure!(
            self.eye.iter().all(|v| v.is_finite())
                && self.target.iter().all(|v| v.is_finite())
                && self.fov.is_finite()
                && (10.0..=150.0).contains(&self.fov),
            "invalid landmark '{}': non-finite camera or out-of-range fov",
            self.name
        );
        let position = DVec3::new(self.eye[0], self.eye[1], self.eye[2]);
        let target = DVec3::new(self.target[0], self.target[1], self.target[2]);
        let dir = (target - position).try_normalize().unwrap_or(DVec3::UNIT_Z);
        let pose = Pose {
            position,
            yaw: dir.x.atan2(dir.z),
            pitch: dir.y.clamp(-1.0, 1.0).asin().clamp(-1.55, 1.55),
        };
        Ok((pose, self.fov))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CellMeta {
    pub id: u32,
    pub tier: u32,
    pub cx: i32,
    pub cz: i32,
    pub file: String,
    pub origin: [f64; 3],
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
    pub instance_count: u32,
    #[serde(default)]
    pub unique_mesh_count: u32,
    #[serde(default)]
    pub triangle_count: u64,
    #[serde(default)]
    pub byte_size: u64,
}

impl CellMeta {
    /// Minimum Euclidean distance in meters from `pos` to this cell's world AABB.
    #[inline]
    pub fn aabb_distance(&self, pos: DVec3) -> f64 {
        self.aabb_distance_sq(pos).sqrt()
    }

    #[inline]
    pub fn aabb_distance_sq(&self, pos: DVec3) -> f64 {
        let dx = if pos.x < self.bounds_min[0] {
            self.bounds_min[0] - pos.x
        } else if pos.x > self.bounds_max[0] {
            pos.x - self.bounds_max[0]
        } else {
            0.0
        };
        let dy = if pos.y < self.bounds_min[1] {
            self.bounds_min[1] - pos.y
        } else if pos.y > self.bounds_max[1] {
            pos.y - self.bounds_max[1]
        } else {
            0.0
        };
        let dz = if pos.z < self.bounds_min[2] {
            self.bounds_min[2] - pos.z
        } else if pos.z > self.bounds_max[2] {
            pos.z - self.bounds_max[2]
        } else {
            0.0
        };
        dx * dx + dy * dy + dz * dz
    }

    #[inline]
    pub fn center(&self) -> DVec3 {
        DVec3::new(
            0.5 * (self.bounds_min[0] + self.bounds_max[0]),
            0.5 * (self.bounds_min[1] + self.bounds_max[1]),
            0.5 * (self.bounds_min[2] + self.bounds_max[2]),
        )
    }

    #[inline]
    pub fn origin_dvec3(&self) -> DVec3 {
        DVec3::new(self.origin[0], self.origin[1], self.origin[2])
    }

    #[inline]
    pub fn bounds_min_dvec3(&self) -> DVec3 {
        DVec3::new(self.bounds_min[0], self.bounds_min[1], self.bounds_min[2])
    }

    #[inline]
    pub fn bounds_max_dvec3(&self) -> DVec3 {
        DVec3::new(self.bounds_max[0], self.bounds_max[1], self.bounds_max[2])
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct WorldManifest {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub source: String,
    pub cell_size_m: f64,
    pub macro_cell_size_m: f64,
    #[serde(default)]
    pub recommended_radii: Option<[f64; 3]>,
    pub mesh_count: u32,
    pub material_count: u32,
    pub binding_count: u32,
    pub texture_count: u32,
    #[serde(default)]
    pub total_vertices: u64,
    #[serde(default)]
    pub total_indices: u64,
    pub total_instances: u64,
    #[serde(default)]
    pub total_triangles: u64,
    #[serde(default)]
    pub tier_counts: [u64; 3],
    pub world_min: [f64; 3],
    pub world_max: [f64; 3],
    pub mesh_packs: Vec<String>,
    pub default_spawn: Landmark,
    #[serde(default)]
    pub landmarks: Vec<Landmark>,
    pub cells: Vec<CellMeta>,
}

impl WorldManifest {
    /// Load and validate `world.json` from a cooked open-world directory.
    pub fn load(world_dir: &Path) -> Result<Self> {
        let path = world_dir.join("world.json");
        let bytes = fs::read(&path)
            .with_context(|| format!("failed to read world manifest {}", path.display()))?;
        Self::from_json_bytes(&bytes)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self> {
        let manifest: Self =
            serde_json::from_slice(bytes).context("failed to parse world.json")?;
        manifest.validate()?;
        Ok(manifest)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.format == WORLD_FORMAT && self.version == WORLD_VERSION,
            "unsupported world manifest format '{}' v{} (expected '{}' v{})",
            self.format,
            self.version,
            WORLD_FORMAT,
            WORLD_VERSION
        );
        ensure!(
            self.cell_size_m.is_finite()
                && self.cell_size_m > 0.0
                && self.macro_cell_size_m.is_finite()
                && self.macro_cell_size_m > 0.0,
            "invalid cell sizes in world.json"
        );
        if let Some(radii) = self.recommended_radii {
            ensure!(
                radii.iter().all(|r| r.is_finite() && *r >= 0.0),
                "invalid recommended_radii {:?} in world.json",
                radii
            );
        }
        ensure!(
            !self.mesh_packs.is_empty() || self.mesh_count == 0,
            "world.json has {} meshes but empty mesh_packs",
            self.mesh_count
        );
        for pack in &self.mesh_packs {
            ensure!(
                !pack.is_empty() && !pack.contains(".."),
                "invalid mesh_pack path '{pack}'"
            );
        }
        for i in 0..3 {
            ensure!(
                self.world_min[i].is_finite()
                    && self.world_max[i].is_finite()
                    && self.world_min[i] <= self.world_max[i],
                "invalid world bounds on axis {i}"
            );
        }
        let _ = self.default_spawn.to_pose()?;
        for lm in &self.landmarks {
            let _ = lm.to_pose()?;
        }
        let mut seen_ids = HashSet::with_capacity(self.cells.len());
        for cell in &self.cells {
            ensure!(
                (cell.tier as usize) < TIER_COUNT,
                "invalid tier {} on cell {}",
                cell.tier,
                cell.id
            );
            ensure!(
                seen_ids.insert(cell.id),
                "duplicate cell id {} in world.json",
                cell.id
            );
            ensure!(
                !cell.file.is_empty() && !cell.file.contains(".."),
                "invalid cell file path '{}' on cell {}",
                cell.file,
                cell.id
            );
            for i in 0..3 {
                ensure!(
                    cell.origin[i].is_finite()
                        && cell.bounds_min[i].is_finite()
                        && cell.bounds_max[i].is_finite()
                        && cell.bounds_min[i] <= cell.bounds_max[i],
                    "invalid bounds/origin on cell {} axis {i}",
                    cell.id
                );
            }
        }
        Ok(())
    }

    pub fn effective_landmarks(&self) -> Vec<Landmark> {
        if self.landmarks.is_empty() {
            vec![self.default_spawn.clone()]
        } else {
            self.landmarks.clone()
        }
    }

    pub fn total_vb_bytes(&self) -> u64 {
        self.total_vertices.saturating_mul(32)
    }

    pub fn total_ib_bytes(&self) -> u64 {
        self.total_indices.saturating_mul(4)
    }
}

/// Compact metadata for one BC7 virtual texture entry parsed from `textures.json`.
#[derive(Clone, Debug)]
pub struct VtTextureMeta {
    pub path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub srgb: bool,
    pub offset: u64,
    pub tail_len: usize,
}

impl VtTextureMeta {
    pub fn from_row(
        world_dir: &Path,
        rel: &str,
        width: u32,
        height: u32,
        offset: u64,
        srgb: bool,
    ) -> Result<Self> {
        ensure!(
            width.is_power_of_two()
                && height.is_power_of_two()
                && width.min(height) >= 4
                && width.max(height) <= 16384,
            "invalid VT dimensions {width}x{height} for '{rel}'"
        );
        ensure!(
            offset == 0 || offset == 148,
            "unsupported BC7 offset {offset} for '{rel}'"
        );
        let mip = vt_tail_mip(width, height);
        let tail_start = vt_bytes_before(width, height, mip);
        let total = vt_bytes_before(width, height, width.max(height).ilog2() + 1);
        ensure!(total > tail_start, "empty VT mip tail for '{rel}'");
        let p = Path::new(rel);
        let path = if p.is_absolute() {
            p.to_path_buf()
        } else {
            world_dir.join(p)
        };
        Ok(Self {
            path,
            width,
            height,
            srgb,
            offset,
            tail_len: (total - tail_start) as usize,
        })
    }

    pub fn read_tail_bytes(&self) -> Result<Vec<u8>> {
        let bytes = vectis_rhi_dx12::city::read_streaming_vt_tail(
            &self.path,
            self.width,
            self.height,
            self.srgb,
            self.offset,
        )?;
        ensure!(
            bytes.len() == self.tail_len,
            "VT tail length mismatch for {}: got {}, expected {}",
            self.path.display(),
            bytes.len(),
            self.tail_len
        );
        Ok(bytes)
    }
}

/// Matches `vt_source::Source::tail_mip` in `vectis-rhi-dx12`.
pub fn vt_tail_mip(width: u32, height: u32) -> u32 {
    let mut w = width;
    let mut h = height;
    let mut mip = 0;
    while w.max(h) > 64 && w.min(h) >= 8 {
        w >>= 1;
        h >>= 1;
        mip += 1;
    }
    mip
}

/// Matches `vt_source::Source::bytes_before` in `vectis-rhi-dx12`.
pub fn vt_bytes_before(width: u32, height: u32, mip: u32) -> u64 {
    (0..mip)
        .map(|i| {
            let blocks = |n: u32| u64::from((n >> (i + 2)).max(1));
            blocks(width) * blocks(height) * BC7_BLOCK_BYTES
        })
        .sum()
}

/// Shared read-only tables used by the 4-thread background I/O pool.
#[derive(Clone, Debug, Default)]
pub struct WorldAssetTables {
    pub meshes: Vec<WorldMesh>,
    /// Deduplicated valid `tex_id` list per `mesh_id` for off-thread lazy VT tail pre-reads.
    pub mesh_textures: Vec<Vec<u32>>,
    /// Indexed by `tex_id` (`0..texture_count`), populated when `textures.json` is present.
    pub textures: Vec<VtTextureMeta>,
}

/// Load and validate `meshes.bin` plus optional `materials.bin`/`bindings.bin`/`textures.json`
/// lookup tables so background I/O threads can read missing meshes AND missing VT mip tails off-thread.
pub fn load_world_assets(world_dir: &Path, manifest: &WorldManifest) -> Result<WorldAssetTables> {
    let meshes = load_mesh_table(world_dir, manifest)?;

    let textures_path = world_dir.join("textures.json");
    let mut textures = Vec::new();
    if manifest.texture_count > 0 && textures_path.exists() {
        let raw = fs::read(&textures_path)
            .with_context(|| format!("failed to read {}", textures_path.display()))?;
        let rows: Vec<(u32, String, u32, u32, u64, u64, u32)> = serde_json::from_slice(&raw)
            .with_context(|| format!("failed to parse {}", textures_path.display()))?;
        if rows.len() == manifest.texture_count as usize {
            textures.reserve(rows.len());
            for (expected, (idx, rel, w, h, offset, _size, srgb)) in rows.into_iter().enumerate() {
                ensure!(
                    idx as usize == expected,
                    "textures.json index mismatch at row {expected}: got {idx}"
                );
                textures.push(VtTextureMeta::from_row(
                    world_dir,
                    &rel,
                    w,
                    h,
                    offset,
                    srgb != 0,
                )?);
            }
        }
    }

    let mut mesh_textures = vec![Vec::new(); meshes.len()];
    if !textures.is_empty() && manifest.material_count > 0 && manifest.binding_count > 0 {
        let mats_path = world_dir.join("materials.bin");
        let binds_path = world_dir.join("bindings.bin");
        if mats_path.exists() && binds_path.exists() {
            let mats_raw = fs::read(&mats_path)?;
            let binds_raw = fs::read(&binds_path)?;
            if mats_raw.len() == manifest.material_count as usize * size_of::<Material>()
                && binds_raw.len() == manifest.binding_count as usize * size_of::<u32>()
            {
                let mut materials = vec![Material::default(); manifest.material_count as usize];
                cast_slice_mut::<Material, u8>(&mut materials).copy_from_slice(&mats_raw);
                let mut bindings = vec![0u32; manifest.binding_count as usize];
                cast_slice_mut::<u32, u8>(&mut bindings).copy_from_slice(&binds_raw);
                let tex_limit = textures.len() as u32;
                for (mesh_id, m) in meshes.iter().enumerate() {
                    let start = m.binding_first as usize;
                    let end = start + m.binding_count as usize;
                    let mut tids = Vec::new();
                    for &mat_id in &bindings[start..end] {
                        if let Some(mat) = materials.get(mat_id as usize) {
                            for tid in [
                                mat.base_tex,
                                mat.mr_tex,
                                mat.normal_tex,
                                mat.occ_tex,
                                mat.emissive_tex,
                            ] {
                                if tid < tex_limit {
                                    tids.push(tid);
                                }
                            }
                        }
                    }
                    tids.sort_unstable();
                    tids.dedup();
                    mesh_textures[mesh_id] = tids;
                }
            }
        }
    }

    Ok(WorldAssetTables {
        meshes,
        mesh_textures,
        textures,
    })
}

/// Load and validate `meshes.bin` (`manifest.mesh_count` × 64 bytes) and verify offsets against pack files.
pub fn load_mesh_table(world_dir: &Path, manifest: &WorldManifest) -> Result<Vec<WorldMesh>> {
    let path = world_dir.join("meshes.bin");
    let bytes =
        fs::read(&path).with_context(|| format!("failed to read mesh table {}", path.display()))?;
    let expected = (manifest.mesh_count as usize)
        .checked_mul(size_of::<WorldMesh>())
        .context("meshes.bin length overflow")?;
    ensure!(
        bytes.len() == expected,
        "meshes.bin byte length mismatch: got {}, expected {} ({} meshes * 64 B)",
        bytes.len(),
        expected,
        manifest.mesh_count
    );

    let pack_sizes: Vec<u64> = manifest
        .mesh_packs
        .iter()
        .map(|rel| {
            let p = world_dir.join(rel);
            Ok(fs::metadata(&p)
                .with_context(|| format!("missing mesh pack {}", p.display()))?
                .len())
        })
        .collect::<Result<_>>()?;

    let mut meshes = vec![WorldMesh::default(); manifest.mesh_count as usize];
    if expected > 0 {
        cast_slice_mut::<WorldMesh, u8>(&mut meshes).copy_from_slice(&bytes);
    }
    for (mesh_id, m) in meshes.iter().enumerate() {
        let pack_len = *pack_sizes.get(m.pack_id as usize).with_context(|| {
            format!("mesh {mesh_id} references out-of-range pack_id {}", m.pack_id)
        })?;
        ensure!(
            m.vertex_count > 0 && m.index_count > 0 && m.index_count.is_multiple_of(3),
            "mesh {mesh_id} has invalid vertex/index counts ({}, {})",
            m.vertex_count,
            m.index_count
        );
        let vb_end = m
            .vertex_byte_offset
            .checked_add(u64::from(m.vertex_count) * 32)
            .context("mesh vertex range overflow")?;
        let ib_end = m
            .index_byte_offset
            .checked_add(u64::from(m.index_count) * 4)
            .context("mesh index range overflow")?;
        ensure!(
            vb_end <= pack_len && ib_end <= pack_len,
            "mesh {mesh_id} pack {} range (vb..{vb_end}, ib..{ib_end}) exceeds pack size {pack_len}",
            m.pack_id
        );
        ensure!(
            u64::from(m.binding_first) + u64::from(m.binding_count)
                <= u64::from(manifest.binding_count),
            "mesh {mesh_id} binding range {}..+{} exceeds binding_count {}",
            m.binding_first,
            m.binding_count,
            manifest.binding_count
        );
        for axis in 0..3 {
            ensure!(
                m.local_min[axis].is_finite()
                    && m.local_max[axis].is_finite()
                    && m.local_min[axis] <= m.local_max[axis],
                "mesh {mesh_id} has invalid local bounds on axis {axis}"
            );
        }
    }
    Ok(meshes)
}

/// CPU-decoded geometry payload for a mesh read off-thread from `mesh_packs/pack_NNNN.bin`.
#[derive(Clone, Debug)]
pub struct DecodedMesh {
    pub mesh_id: u32,
    pub vertices: Vec<[u32; 8]>,
    pub indices: Vec<u32>,
}

/// CPU-decoded BC7 VT mip tail read off-thread for a texture not yet resident on GPU.
#[derive(Clone, Debug)]
pub struct DecodedVtTail {
    pub tex_id: u32,
    pub tail_bytes: Vec<u8>,
}

/// CPU-decoded `.cell` + any missing meshes and VT mip tails read asynchronously.
#[derive(Clone, Debug)]
pub struct DecodedCell {
    pub cell_id: u32,
    pub tier: u32,
    pub cx: i32,
    pub cz: i32,
    pub origin: DVec3,
    pub bounds_min: DVec3,
    pub bounds_max: DVec3,
    pub instances: Vec<CellInstance>,
    pub mesh_refs: Vec<CellMeshRef>,
    pub meshes: Vec<DecodedMesh>,
    pub vt_tails: Vec<DecodedVtTail>,
    pub byte_size: u64,
}

/// Decode and strictly validate a `VWCL` binary cell buffer against its manifest entry.
pub fn decode_cell(bytes: &[u8], meta: &CellMeta, mesh_count: u32) -> Result<DecodedCell> {
    let header_size = size_of::<WorldCellHeader>();
    ensure!(
        bytes.len() >= header_size,
        "cell '{}' truncated: {} bytes < {header_size} header bytes",
        meta.file,
        bytes.len()
    );
    let header: WorldCellHeader = pod_read_unaligned(&bytes[..header_size]);
    ensure!(
        header.magic == CELL_MAGIC,
        "cell '{}' bad magic {:?} (expected {:?})",
        meta.file,
        header.magic,
        CELL_MAGIC
    );
    ensure!(
        header.version == CELL_VERSION,
        "cell '{}' unsupported version {} (expected {})",
        meta.file,
        header.version,
        CELL_VERSION
    );
    ensure!(
        header.tier == meta.tier && (header.tier as usize) < TIER_COUNT,
        "cell '{}' tier mismatch: header {} vs manifest {}",
        meta.file,
        header.tier,
        meta.tier
    );
    ensure!(
        header.cx == meta.cx && header.cz == meta.cz,
        "cell '{}' coord mismatch: header ({}, {}) vs manifest ({}, {})",
        meta.file,
        header.cx,
        header.cz,
        meta.cx,
        meta.cz
    );
    ensure!(
        header.instance_count == meta.instance_count,
        "cell '{}' instance count mismatch: header {} vs manifest {}",
        meta.file,
        header.instance_count,
        meta.instance_count
    );
    ensure!(
        header.blend_instance_count <= header.instance_count,
        "cell '{}' blend_instance_count {} exceeds instance_count {}",
        meta.file,
        header.blend_instance_count,
        header.instance_count
    );
    ensure!(
        header.origin_x.is_finite() && header.origin_y.is_finite() && header.origin_z.is_finite(),
        "cell '{}' has non-finite origin",
        meta.file
    );
    let origin = DVec3::new(header.origin_x, header.origin_y, header.origin_z);
    ensure!(
        (origin - meta.origin_dvec3()).length() <= 1e-2,
        "cell '{}' origin mismatch: header {:?} vs manifest {:?}",
        meta.file,
        origin.to_array(),
        meta.origin
    );

    let inst_count = header.instance_count as usize;
    let mesh_ref_count = header.unique_mesh_count as usize;
    let inst_bytes = inst_count
        .checked_mul(size_of::<CellInstance>())
        .context("cell instance section overflow")?;
    let mesh_bytes = mesh_ref_count
        .checked_mul(size_of::<CellMeshRef>())
        .context("cell mesh_ref section overflow")?;
    let expected_len = header_size
        .checked_add(inst_bytes)
        .and_then(|n| n.checked_add(mesh_bytes))
        .context("cell byte length overflow")?;
    ensure!(
        bytes.len() == expected_len,
        "cell '{}' byte length mismatch: got {}, expected {} (64 + {}*72 + {}*16)",
        meta.file,
        bytes.len(),
        expected_len,
        inst_count,
        mesh_ref_count
    );

    let mut instances = vec![CellInstance::default(); inst_count];
    if inst_bytes > 0 {
        cast_slice_mut::<CellInstance, u8>(&mut instances)
            .copy_from_slice(&bytes[header_size..header_size + inst_bytes]);
    }
    for (idx, inst) in instances.iter().enumerate() {
        ensure!(
            inst.mesh_id < mesh_count,
            "cell '{}' instance {idx} mesh_id {} >= mesh_count {mesh_count}",
            meta.file,
            inst.mesh_id
        );
        ensure!(
            inst.short_id != 0,
            "cell '{}' instance {idx} has zero short_id",
            meta.file
        );
        ensure!(
            inst.position.iter().all(|v| v.is_finite())
                && inst.center.iter().all(|v| v.is_finite())
                && inst.extent.iter().all(|v| v.is_finite() && *v >= 0.0)
                && inst.scale.iter().all(|v| v.is_finite() && *v > 0.0)
                && inst.rotation.iter().all(|v| v.is_finite()),
            "cell '{}' instance {idx} has invalid transform or bounds",
            meta.file
        );
    }

    let mut mesh_refs = vec![CellMeshRef::default(); mesh_ref_count];
    if mesh_bytes > 0 {
        cast_slice_mut::<CellMeshRef, u8>(&mut mesh_refs)
            .copy_from_slice(&bytes[header_size + inst_bytes..expected_len]);
    }
    for (idx, m) in mesh_refs.iter().enumerate() {
        ensure!(
            m.mesh_id < mesh_count
                && m.max_scale.is_finite()
                && m.max_scale >= 0.0
                && m.max_extent.is_finite()
                && m.max_extent >= 0.0
                && m.instance_count > 0,
            "cell '{}' mesh_ref {idx} invalid: {:?}",
            meta.file,
            m
        );
    }

    Ok(DecodedCell {
        cell_id: meta.id,
        tier: header.tier,
        cx: header.cx,
        cz: header.cz,
        origin,
        bounds_min: meta.bounds_min_dvec3(),
        bounds_max: meta.bounds_max_dvec3(),
        instances,
        mesh_refs,
        meshes: Vec::new(),
        vt_tails: Vec::new(),
        byte_size: bytes.len() as u64,
    })
}

/// Per-worker random-access pack reader caching open read-only pack file handles.
pub struct PackReader {
    world_dir: PathBuf,
    pack_paths: Vec<String>,
    open_packs: HashMap<u32, File>,
}

impl PackReader {
    pub fn new(world_dir: PathBuf, pack_paths: Vec<String>) -> Self {
        Self {
            world_dir,
            pack_paths,
            open_packs: HashMap::new(),
        }
    }

    /// Read a batch of meshes from `mesh_packs`, sorted by `(pack_id, vertex_byte_offset)` for sequential NVMe I/O.
    pub fn read_meshes(
        &mut self,
        mesh_table: &[WorldMesh],
        mut mesh_ids: Vec<u32>,
    ) -> Result<(Vec<DecodedMesh>, u64)> {
        if mesh_ids.is_empty() {
            return Ok((Vec::new(), 0));
        }
        mesh_ids.sort_unstable_by_key(|&id| {
            let m = &mesh_table[id as usize];
            (m.pack_id, m.vertex_byte_offset)
        });
        mesh_ids.dedup();

        let mut out = Vec::with_capacity(mesh_ids.len());
        let mut total_bytes: u64 = 0;
        for mesh_id in mesh_ids {
            let m = &mesh_table[mesh_id as usize];
            let file = match self.open_packs.entry(m.pack_id) {
                std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
                std::collections::hash_map::Entry::Vacant(e) => {
                    let rel = self
                        .pack_paths
                        .get(m.pack_id as usize)
                        .with_context(|| format!("missing pack path for pack_id {}", m.pack_id))?;
                    let path = self.world_dir.join(rel);
                    let f = File::open(&path)
                        .with_context(|| format!("failed to open mesh pack {}", path.display()))?;
                    e.insert(f)
                }
            };

            let mut vertices = vec![[0u32; 8]; m.vertex_count as usize];
            file.seek(SeekFrom::Start(m.vertex_byte_offset))?;
            file.read_exact(cast_slice_mut(&mut vertices))?;

            let mut indices = vec![0u32; m.index_count as usize];
            file.seek(SeekFrom::Start(m.index_byte_offset))?;
            file.read_exact(cast_slice_mut(&mut indices))?;

            total_bytes = total_bytes
                .saturating_add(u64::from(m.vertex_count) * 32)
                .saturating_add(u64::from(m.index_count) * 4);
            out.push(DecodedMesh {
                mesh_id,
                vertices,
                indices,
            });
        }
        Ok((out, total_bytes))
    }
}

/// Read `.cell` from disk, fetch all non-resident meshes from `mesh_packs/`, and pre-read any
/// non-resident BC7 VT mip tails off-thread so mounting never stalls the main render thread on disk I/O.
pub fn load_cell_and_missing_assets(
    world_dir: &Path,
    meta: &CellMeta,
    assets: &WorldAssetTables,
    pack_reader: &mut PackReader,
    is_mesh_resident: impl Fn(u32) -> bool,
    is_vt_tail_resident: impl Fn(u32) -> bool,
) -> Result<DecodedCell> {
    let cell_path = world_dir.join(&meta.file);
    let cell_bytes = fs::read(&cell_path)
        .with_context(|| format!("failed to read cell {}", cell_path.display()))?;
    let mut decoded = decode_cell(&cell_bytes, meta, assets.meshes.len() as u32)?;

    let mut cell_mesh_ids = Vec::new();
    if !decoded.mesh_refs.is_empty() {
        cell_mesh_ids.extend(decoded.mesh_refs.iter().map(|r| r.mesh_id));
    } else {
        cell_mesh_ids.extend(decoded.instances.iter().map(|i| i.mesh_id));
        cell_mesh_ids.sort_unstable();
        cell_mesh_ids.dedup();
    }

    let missing_meshes: Vec<u32> = cell_mesh_ids
        .iter()
        .copied()
        .filter(|&id| !is_mesh_resident(id))
        .collect();
    let (meshes, mesh_bytes) = pack_reader.read_meshes(&assets.meshes, missing_meshes)?;
    decoded.meshes = meshes;
    decoded.byte_size = decoded.byte_size.saturating_add(mesh_bytes);

    if !assets.textures.is_empty() && !assets.mesh_textures.is_empty() {
        let mut missing_tex_ids = Vec::new();
        for &mesh_id in &cell_mesh_ids {
            if let Some(tids) = assets.mesh_textures.get(mesh_id as usize) {
                for &tid in tids {
                    if !is_vt_tail_resident(tid) {
                        missing_tex_ids.push(tid);
                    }
                }
            }
        }
        missing_tex_ids.sort_unstable();
        missing_tex_ids.dedup();
        if !missing_tex_ids.is_empty() {
            let mut tails = Vec::with_capacity(missing_tex_ids.len());
            let mut tail_bytes_total: u64 = 0;
            for tex_id in missing_tex_ids {
                if let Some(tmeta) = assets.textures.get(tex_id as usize) {
                    if let Ok(bytes) = tmeta.read_tail_bytes() {
                        tail_bytes_total = tail_bytes_total.saturating_add(bytes.len() as u64);
                        tails.push(DecodedVtTail {
                            tex_id,
                            tail_bytes: bytes,
                        });
                    }
                }
            }
            decoded.vt_tails = tails;
            decoded.byte_size = decoded.byte_size.saturating_add(tail_bytes_total);
        }
    }

    Ok(decoded)
}

/// Encode a `VWCL` binary cell into bytes (used by tests and diagnostics).
#[allow(dead_code)]
pub fn encode_cell(
    header: &WorldCellHeader,
    instances: &[CellInstance],
    mesh_refs: &[CellMeshRef],
) -> Vec<u8> {
    let total = size_of::<WorldCellHeader>()
        + std::mem::size_of_val(instances)
        + std::mem::size_of_val(mesh_refs);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(bytemuck::bytes_of(header));
    out.extend_from_slice(cast_slice(instances));
    out.extend_from_slice(cast_slice(mesh_refs));
    out
}

/// Convert a landmark display name into a deterministic filesystem-safe slug.
pub fn slugify(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut prev_sep = false;
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_sep = false;
        } else if !prev_sep && !out.is_empty() {
            out.push('_');
            prev_sep = true;
        }
    }
    let trimmed = out.trim_end_matches('_').to_owned();
    if trimmed.is_empty() {
        "view".to_owned()
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    fn sample_meta() -> CellMeta {
        CellMeta {
            id: 7,
            tier: 1,
            cx: -3,
            cz: 5,
            file: "cells/t1_-3_5.cell".into(),
            origin: [-768.0, 0.0, 1280.0],
            bounds_min: [-768.0, -2.0, 1280.0],
            bounds_max: [-512.0, 48.0, 1536.0],
            instance_count: 2,
            unique_mesh_count: 1,
            triangle_count: 24,
            byte_size: 64 + 2 * 72 + 16,
        }
    }

    fn sample_instance(mesh_id: u32, short_id: u32) -> CellInstance {
        CellInstance {
            mesh_id,
            short_id,
            position: [12.5, 3.0, 45.0],
            scale: [1.0, 1.0, 1.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            center: [12.5, 4.0, 45.0],
            extent: [2.0, 2.0, 2.0],
        }
    }

    #[test]
    fn unified_binary_layout_sizes_and_offsets() {
        assert_eq!(size_of::<WorldMesh>(), 64);
        assert_eq!(offset_of!(WorldMesh, pack_id), 0);
        assert_eq!(offset_of!(WorldMesh, vertex_count), 4);
        assert_eq!(offset_of!(WorldMesh, index_count), 8);
        assert_eq!(offset_of!(WorldMesh, binding_first), 12);
        assert_eq!(offset_of!(WorldMesh, binding_count), 16);
        assert_eq!(offset_of!(WorldMesh, flags), 20);
        assert_eq!(offset_of!(WorldMesh, vertex_byte_offset), 24);
        assert_eq!(offset_of!(WorldMesh, index_byte_offset), 32);
        assert_eq!(offset_of!(WorldMesh, local_min), 40);
        assert_eq!(offset_of!(WorldMesh, local_max), 52);

        assert_eq!(size_of::<WorldCellHeader>(), 64);
        assert_eq!(offset_of!(WorldCellHeader, magic), 0);
        assert_eq!(offset_of!(WorldCellHeader, origin_x), 32);
        assert_eq!(size_of::<CellInstance>(), 72);
        assert_eq!(offset_of!(CellInstance, mesh_id), 0);
        assert_eq!(offset_of!(CellInstance, short_id), 4);
        assert_eq!(offset_of!(CellInstance, position), 8);
        assert_eq!(offset_of!(CellInstance, scale), 20);
        assert_eq!(offset_of!(CellInstance, rotation), 32);
        assert_eq!(offset_of!(CellInstance, center), 48);
        assert_eq!(offset_of!(CellInstance, extent), 60);
        assert_eq!(size_of::<CellMeshRef>(), 16);
    }

    #[test]
    fn vt_tail_offset_matches_bc7_mip_chain_math() {
        // 4x4: 3 mips (4x4=16B, 2x2=16B, 1x1=16B) => total 48B, tail_mip=0, tail_len=48
        assert_eq!(vt_tail_mip(4, 4), 0);
        assert_eq!(vt_bytes_before(4, 4, 3), 48);
        // 512x512: mips 0(512), 1(256), 2(128) tiled; tail starts at mip 3 (64x64)
        assert_eq!(vt_tail_mip(512, 512), 3);
        let dir = tempfile::tempdir().unwrap();
        let meta = VtTextureMeta::from_row(dir.path(), "t.dds", 512, 512, 148, true).unwrap();
        // Tail = 64x64 (4096) + 32x32 (1024) + 16x16 (256) + 8x8 (64) + 4x4 (16) + 2x2 (16) + 1x1 (16) = 5488 B
        assert_eq!(meta.tail_len, 5488);
    }

    #[test]
    fn vwcl_cell_and_pack_reader_roundtrip_and_validation() {
        let meta = sample_meta();
        let header = WorldCellHeader {
            magic: CELL_MAGIC,
            version: CELL_VERSION,
            tier: meta.tier,
            cx: meta.cx,
            cz: meta.cz,
            instance_count: 2,
            unique_mesh_count: 1,
            blend_instance_count: 1,
            origin_x: meta.origin[0],
            origin_y: meta.origin[1],
            origin_z: meta.origin[2],
            _pad: [0; 2],
        };
        let insts = [sample_instance(0, 101), sample_instance(0, 102)];
        let refs = [CellMeshRef {
            mesh_id: 0,
            max_scale: 1.5,
            max_extent: 4.0,
            instance_count: 2,
        }];
        let bytes = encode_cell(&header, &insts, &refs);
        let decoded = decode_cell(&bytes, &meta, 4).unwrap();
        assert_eq!(decoded.cell_id, 7);
        assert_eq!(decoded.instances.len(), 2);
        assert_eq!(decoded.instances[0].short_id, 101);
        assert_eq!(decoded.mesh_refs[0].mesh_id, 0);

        let mut bad = bytes.clone();
        bad[0] = b'X';
        assert!(decode_cell(&bad, &meta, 4).is_err());

        let mut bad_ver = header;
        bad_ver.version = 2;
        assert!(decode_cell(&encode_cell(&bad_ver, &insts, &refs), &meta, 4).is_err());
        assert!(decode_cell(&bytes[..bytes.len() - 4], &meta, 4).is_err());

        let mut extra = bytes.clone();
        extra.push(0);
        assert!(decode_cell(&extra, &meta, 4).is_err());

        let mut bad_mesh = insts;
        bad_mesh[0].mesh_id = 99;
        assert!(decode_cell(&encode_cell(&header, &bad_mesh, &refs), &meta, 4).is_err());

        let mut bad_sid = insts;
        bad_sid[1].short_id = 0;
        assert!(decode_cell(&encode_cell(&header, &bad_sid, &refs), &meta, 4).is_err());

        let mut neg_scale = insts;
        neg_scale[0].scale[1] = -1.0;
        assert!(decode_cell(&encode_cell(&header, &neg_scale, &refs), &meta, 4).is_err());

        let mut shifted = vec![0xAAu8];
        shifted.extend_from_slice(&bytes);
        assert!(decode_cell(&shifted[1..], &meta, 4).is_ok());

        // End-to-end mesh pack + off-thread VT tail read & skip-resident check
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("mesh_packs")).unwrap();
        fs::create_dir_all(dir.path().join("cells")).unwrap();
        let verts = [[11u32; 8], [22u32; 8], [33u32; 8]];
        let inds = [0u32, 1, 2];
        let mut pack = Vec::new();
        pack.extend_from_slice(cast_slice(&verts));
        let idx_off = pack.len() as u64;
        pack.extend_from_slice(cast_slice(&inds));
        fs::write(dir.path().join("mesh_packs/pack_0000.bin"), &pack).unwrap();
        fs::write(dir.path().join(&meta.file), &bytes).unwrap();
        let raw_bc7 = vec![0x5Au8; 48];
        fs::write(dir.path().join("t0.bc7"), &raw_bc7).unwrap();

        let assets = WorldAssetTables {
            meshes: vec![WorldMesh {
                pack_id: 0,
                vertex_count: 3,
                index_count: 3,
                binding_first: 0,
                binding_count: 1,
                flags: 0,
                vertex_byte_offset: 0,
                index_byte_offset: idx_off,
                local_min: [-1.0; 3],
                local_max: [1.0; 3],
            }],
            mesh_textures: vec![vec![0]],
            textures: vec![VtTextureMeta::from_row(dir.path(), "t0.bc7", 4, 4, 0, false).unwrap()],
        };
        let mut reader = PackReader::new(
            dir.path().to_path_buf(),
            vec!["mesh_packs/pack_0000.bin".into()],
        );
        let loaded = load_cell_and_missing_assets(
            dir.path(),
            &meta,
            &assets,
            &mut reader,
            |_| false,
            |_| false,
        )
        .unwrap();
        assert_eq!(loaded.meshes.len(), 1);
        assert_eq!(loaded.meshes[0].vertices, verts);
        assert_eq!(loaded.meshes[0].indices, inds);
        assert_eq!(loaded.vt_tails.len(), 1);
        assert_eq!(loaded.vt_tails[0].tex_id, 0);
        assert_eq!(loaded.vt_tails[0].tail_bytes, raw_bc7);

        let skipped = load_cell_and_missing_assets(
            dir.path(),
            &meta,
            &assets,
            &mut reader,
            |_| true,
            |_| true,
        )
        .unwrap();
        assert!(skipped.meshes.is_empty());
        assert!(skipped.vt_tails.is_empty());
    }

    #[test]
    fn world_manifest_validation_and_recommended_radii() {
        let json = serde_json::json!({
            "format": "vectis-open-world",
            "version": 1,
            "cell_size_m": 256.0,
            "macro_cell_size_m": 1024.0,
            "recommended_radii": [16000.0, 1400.0, 280.0],
            "mesh_count": 2,
            "material_count": 1,
            "binding_count": 2,
            "texture_count": 8255,
            "total_vertices": 34029080,
            "total_indices": 94333236,
            "total_instances": 8808538,
            "world_min": [-8716.8, -3.5, -13158.1],
            "world_max": [16660.3, 1076.8, 10747.1],
            "mesh_packs": ["mesh_packs/pack_0000.bin"],
            "default_spawn": {
                "name": "Downtown Street",
                "eye": [0.0, 4.5, 0.0],
                "target": [10.0, 5.0, 0.0],
                "fov": 60.0
            },
            "landmarks": [],
            "cells": [sample_meta()]
        });
        let manifest =
            WorldManifest::from_json_bytes(&serde_json::to_vec(&json).unwrap()).unwrap();
        assert_eq!(manifest.recommended_radii, Some([16000.0, 1400.0, 280.0]));
        assert_eq!(manifest.texture_count, 8255);
        assert_eq!(manifest.effective_landmarks().len(), 1);
        let cell = &manifest.cells[0];
        assert_eq!(cell.aabb_distance(DVec3::new(-600.0, 10.0, 1400.0)), 0.0);
        assert!((cell.aabb_distance(DVec3::new(-502.0, 10.0, 1400.0)) - 10.0).abs() < 1e-9);
        assert_eq!(slugify("Downtown Street (North)!"), "downtown_street_north");
    }
}
