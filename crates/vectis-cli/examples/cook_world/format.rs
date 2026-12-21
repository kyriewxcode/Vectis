//! Unified binary & JSON data structures for the Vectis Open-World Streaming format.
//! Matches `docs/open_world_streaming.md` §1 byte-for-byte.

use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut, Pod, Zeroable};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use vectis_render::scene::Material;

pub const WORLD_FORMAT: &str = "vectis-open-world";
pub const WORLD_VERSION: u32 = 1;

pub const VWCL_MAGIC: [u8; 4] = *b"VWCL";
pub const VWCL_VERSION: u32 = 1;

pub const MESH_FLAG_ALPHA_MASK: u32 = 1 << 0;
pub const MESH_FLAG_ALPHA_BLEND: u32 = 1 << 1;
pub const MESH_FLAG_MIRRORED: u32 = 1 << 2;

/// 64-byte unified mesh directory record (`meshes.bin`), indexed by `mesh_id` (`0..mesh_count`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WorldMesh {
    pub pack_id: u32,
    pub vertex_count: u32,
    pub index_count: u32,
    pub binding_first: u32,
    pub binding_count: u32,
    /// Bit 0: has alpha MASK, Bit 1: has alpha BLEND, Bit 2: mirrored copy (flipped winding).
    pub flags: u32,
    pub vertex_byte_offset: u64,
    pub index_byte_offset: u64,
    pub local_min: [f32; 3],
    pub local_max: [f32; 3],
}

/// 64-byte binary header for `cells/*.cell` (`VWCL`).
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

/// 72-byte compact spatial cell instance (`cells/*.cell`), free of baked GPU pool offsets.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WorldCellInstance {
    pub mesh_id: u32,
    pub short_id: u32,
    pub position: [f32; 3],
    pub scale: [f32; 3],
    pub rotation: [f32; 4],
    pub center: [f32; 3],
    pub extent: [f32; 3],
}

/// 16-byte per-cell unique mesh reference appended after `WorldCellInstance` records in `.cell`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct WorldCellMeshRef {
    pub mesh_id: u32,
    pub max_scale: f32,
    pub max_extent: f32,
    pub instance_count: u32,
}

const _: () = {
    assert!(std::mem::size_of::<WorldMesh>() == 64);
    assert!(std::mem::size_of::<WorldCellHeader>() == 64);
    assert!(std::mem::size_of::<WorldCellInstance>() == 72);
    assert!(std::mem::size_of::<WorldCellMeshRef>() == 16);
    assert!(std::mem::size_of::<Material>() == 96);
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Landmark {
    pub name: String,
    pub eye: [f64; 3],
    pub target: [f64; 3],
    pub fov: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CellManifestEntry {
    pub id: u32,
    pub tier: u32,
    pub cx: i32,
    pub cz: i32,
    pub file: String,
    pub origin: [f64; 3],
    pub bounds_min: [f64; 3],
    pub bounds_max: [f64; 3],
    pub instance_count: u32,
    pub unique_mesh_count: u32,
    pub triangle_count: u64,
    pub byte_size: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WorldJson {
    pub format: String,
    pub version: u32,
    pub source: String,
    pub cell_size_m: f64,
    pub macro_cell_size_m: f64,
    pub recommended_radii: [f64; 3],
    pub mesh_count: u32,
    pub material_count: u32,
    pub binding_count: u32,
    pub texture_count: u32,
    pub total_vertices: u64,
    pub total_indices: u64,
    pub total_instances: u64,
    pub total_triangles: u64,
    pub tier_counts: [u64; 3],
    pub world_min: [f64; 3],
    pub world_max: [f64; 3],
    pub mesh_packs: Vec<String>,
    pub default_spawn: Landmark,
    pub landmarks: Vec<Landmark>,
    pub cells: Vec<CellManifestEntry>,
}

/// Write a `VWCL` cell file and return exact byte length written.
pub fn write_cell(
    path: &Path,
    header: &WorldCellHeader,
    instances: &[WorldCellInstance],
    mesh_refs: &[WorldCellMeshRef],
) -> Result<u64> {
    ensure!(header.magic == VWCL_MAGIC, "invalid VWCL magic");
    ensure!(header.version == VWCL_VERSION, "invalid VWCL version");
    ensure!(
        header.instance_count as usize == instances.len(),
        "VWCL instance count mismatch"
    );
    ensure!(
        header.unique_mesh_count as usize == mesh_refs.len(),
        "VWCL mesh_ref count mismatch"
    );

    let file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
    let mut w = BufWriter::with_capacity(256 * 1024, file);
    w.write_all(bytemuck::bytes_of(header))?;
    w.write_all(cast_slice(instances))?;
    w.write_all(cast_slice(mesh_refs))?;
    w.flush()?;

    let expected_bytes = std::mem::size_of::<WorldCellHeader>() as u64
        + instances.len() as u64 * std::mem::size_of::<WorldCellInstance>() as u64
        + mesh_refs.len() as u64 * std::mem::size_of::<WorldCellMeshRef>() as u64;
    Ok(expected_bytes)
}

/// Read and strictly validate a `VWCL` cell file.
pub fn read_cell(
    path: &Path,
) -> Result<(WorldCellHeader, Vec<WorldCellInstance>, Vec<WorldCellMeshRef>)> {
    let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let file_len = file.metadata()?.len();
    ensure!(
        file_len >= std::mem::size_of::<WorldCellHeader>() as u64,
        "truncated VWCL file {}",
        path.display()
    );
    let mut header = WorldCellHeader::zeroed();
    file.read_exact(bytemuck::bytes_of_mut(&mut header))?;
    ensure!(header.magic == VWCL_MAGIC, "bad VWCL magic");
    ensure!(header.version == VWCL_VERSION, "bad VWCL version");
    ensure!(header.tier <= 2, "bad VWCL tier {}", header.tier);

    let expected = std::mem::size_of::<WorldCellHeader>() as u64
        + u64::from(header.instance_count) * std::mem::size_of::<WorldCellInstance>() as u64
        + u64::from(header.unique_mesh_count) * std::mem::size_of::<WorldCellMeshRef>() as u64;
    ensure!(
        file_len == expected,
        "VWCL length mismatch for {}: expected {expected}, got {file_len}",
        path.display()
    );

    let mut instances = vec![WorldCellInstance::zeroed(); header.instance_count as usize];
    file.read_exact(cast_slice_mut(&mut instances))?;
    let mut refs = vec![WorldCellMeshRef::zeroed(); header.unique_mesh_count as usize];
    file.read_exact(cast_slice_mut(&mut refs))?;
    Ok((header, instances, refs))
}
