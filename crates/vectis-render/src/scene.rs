//! Data shared by the CPU reference and D3D12. Structured records correspond
//! field-for-field to shaders/city.hlsl. All GPU addresses are camera relative.
use anyhow::{ensure, Context, Result};
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use vectis_math::{Camera, ChunkCoord, Frustum, Quat};
use vectis_protocol::{SnapshotEntityRecord, SnapshotManifest, IDENTITY_ROTATION_XYZW};
use vectis_streaming::io::{LoadedChunk, Resource};
use vectis_world::{
    load_asset_catalog, AssetCatalogManifest, ChunkStaticInstance, GeometryAsset,
    LoadedTextureAsset, MaterialAsset, WorldManifest,
};

/// GPU material flag bit 0: glTF `alphaMode == "MASK"` (discard when `alpha < alphaCutoff`).
pub const MAT_FLAG_ALPHA_MASK: u32 = 1 << 0;
/// GPU material flag bit 1: glTF `doubleSided == true` (flip TBN on back faces).
pub const MAT_FLAG_DOUBLE_SIDED: u32 = 1 << 1;

/// GPU local light flag bit 0: spot light (otherwise point light).
pub const LIGHT_FLAG_SPOT: u32 = 1 << 0;
/// GPU local light flag bit 1: local light casts shadows.
pub const LIGHT_FLAG_CAST_SHADOWS: u32 = 1 << 1;
/// Sentinel slot index (`0xFF`) indicating no raster spot shadow atlas tile assigned.
pub const LIGHT_SHADOW_SLOT_NONE: u32 = 0xFF;

/// 64-byte camera-relative GPU punctual light record (V0.5 M25.3).
/// Matches `struct GpuLocalLight` in `shaders/local_lights.hlsli`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct GpuLocalLight {
    /// `xyz = light_position - camera_position` (f64->f32, meters), `w = 1.0 / (range * range)`.
    pub pos_inv_range_sq: [f32; 4],
    /// `rgb = color * intensity` (linear candela), `w = range` (meters).
    pub color_range: [f32; 4],
    /// `xyz = unit spot emission direction` (`[0, -1, 0]` for point), `w = cos(outer_cone_rad)`.
    pub dir_cos_outer: [f32; 4],
    /// `x = 1.0 / max(cos_inner - cos_outer, 1e-4)`, `y = source_radius`, `z = shadow_bias`,
    /// `w = f32::from_bits(flags | (shadow_slot << 8) | (light_idx << 16))`.
    pub spot_shadow_flags: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub primitive: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Material {
    pub base_color_factor: [f32; 4],
    /// `xyz = emissiveFactor * emissiveStrength` (linear HDR), `w = alphaCutoff`.
    pub emissive_and_cutoff: [f32; 4],
    /// `[metallicFactor, roughnessFactor, normalScale, occlusionStrength]`.
    pub pbr_params: [f32; 4],
    pub base_tex: u32,
    pub base_smp: u32,
    pub mr_tex: u32,
    pub mr_smp: u32,
    pub normal_tex: u32,
    pub normal_smp: u32,
    pub occ_tex: u32,
    pub occ_smp: u32,
    pub emissive_tex: u32,
    pub emissive_smp: u32,
    /// Packed 2-bit UV set selectors: bits 0..1 base, 2..3 mr, 4..5 normal, 6..7 occ, 8..9 emissive.
    pub uv_sets: u32,
    /// Bitmask of `MAT_FLAG_*` constants.
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Draw {
    pub count: u32,
    pub first: u32,
    pub base: i32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Instance {
    pub position: [f32; 3],
    pub chunk: u32,
    pub scale: [f32; 3],
    pub short_id: u32,
    pub center: [f32; 3],
    pub material_offset: u32,
    pub extent: [f32; 3],
    pub has_far: u32,
    pub tint: [f32; 3],
    pub pad: u32,
    pub draws: [Draw; 2],
    /// Unit orientation quaternion `[x, y, z, w]` (offset 112, total stride 128 B).
    pub rotation: [f32; 4],
}

impl Default for Instance {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            chunk: 0,
            scale: [0.0; 3],
            short_id: 0,
            center: [0.0; 3],
            material_offset: 0,
            extent: [0.0; 3],
            has_far: 0,
            tint: [0.0; 3],
            pad: 0,
            draws: [Draw::default(); 2],
            rotation: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Validate and canonicalize a 64-bit `[x, y, z, w]` unit quaternion for GPU upload.
/// Preserves exact `[0.0, 0.0, 0.0, 1.0]` for identity and rejects non-finite or zero-length inputs.
pub fn normalize_rotation_f32(rotation: [f64; 4]) -> Result<[f32; 4]> {
    let q = Quat::from_xyzw(rotation)
        .try_normalize()
        .context("non-finite or degenerate instance quaternion")?;
    if q.is_identity() {
        return Ok([0.0, 0.0, 0.0, 1.0]);
    }
    let c = q.canonicalize();
    let out = [c.x as f32, c.y as f32, c.z as f32, c.w as f32];
    ensure!(
        out.iter().all(|v| v.is_finite()),
        "non-finite f32 instance quaternion"
    );
    Ok(out)
}

/// Two root constants followed immediately by D3D12_DRAW_INDEXED_ARGUMENTS.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Command {
    pub slot: u32,
    pub lod: u32,
    pub count: u32,
    pub instances: u32,
    pub first: u32,
    pub base: i32,
    pub start: u32,
}

#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct ViewData {
    pub rows: [[f32; 4]; 4],
    pub planes: [[f32; 4]; 6],
    pub lod: [f32; 4],
    pub sun: [f32; 4],
    pub counts: [u32; 4],
    pub eye: [f32; 4],
    pub right: [f32; 4],
    pub up: [f32; 4],
}

impl Instance {
    pub fn command(&self, slot: u32, lod: u32) -> Command {
        let d = self.draws[lod as usize];
        Command {
            slot,
            lod,
            count: d.count,
            instances: 1,
            first: d.first,
            base: d.base,
            start: 0,
        }
    }
    pub fn reference(&self, slot: u32, origins: &[[f32; 4]], f: &Frustum) -> Option<Command> {
        let origin = origins[self.chunk as usize];
        let center = std::array::from_fn(|i| origin[i] + self.center[i]);
        f.classify(center, self.extent, self.has_far != 0)
            .map(|lod| self.command(slot, lod))
    }
}

pub struct Library {
    pub root: PathBuf,
    pub catalog: AssetCatalogManifest,
    pub far: BTreeMap<String, String>,
    /// Stable page-table key per geometry, including the coarse representation.
    pub mesh_keys: BTreeMap<String, u32>,
    pub mesh_pages: Vec<Vec<String>>,
    pub chunks: Vec<ChunkCoord>,
    pub chunk_size: f64,
    pub sun: [f64; 2],
    pub ids: BTreeMap<String, u32>,
}

impl Library {
    pub fn open(root: &Path, world: &WorldManifest) -> Result<Self> {
        let catalog = load_asset_catalog(root, &world.world_revision)?;
        let mut pages = BTreeMap::<&str, BTreeMap<usize, String>>::new();
        for dep in world
            .dependencies
            .iter()
            .filter(|d| d.kind == "meshlet_page")
        {
            let (geometry, page) = dep
                .name
                .split_once('.')
                .context("invalid meshlet page key")?;
            ensure!(
                dep.sha256.len() == 64
                    && dep.sha256.bytes().all(|x| x.is_ascii_hexdigit())
                    && dep.path
                        == Path::new("shared/meshlets").join(format!("{}.vpage", dep.sha256)),
                "invalid meshlet page digest or path"
            );
            ensure!(
                pages
                    .entry(geometry)
                    .or_default()
                    .insert(page.parse()?, dep.sha256.clone())
                    .is_none(),
                "duplicate page in meshlet LOD"
            );
        }
        let mut mesh_keys = BTreeMap::new();
        let mut mesh_pages = Vec::new();
        for (geometry, chain) in pages {
            ensure!(
                chain.keys().copied().eq(0..chain.len()),
                "incomplete meshlet LOD"
            );
            mesh_keys.insert(geometry.to_owned(), u32::try_from(mesh_pages.len())?);
            mesh_pages.push(chain.into_values().collect());
        }
        let far = world
            .dependencies
            .iter()
            .filter(|d| d.kind == "lod_geometry")
            .map(|d| (d.name.clone(), d.sha256.clone()))
            .collect();
        let mut chunks = world.chunks.clone();
        chunks.sort();
        ensure!(
            world.entity_chunk_index.len() < u32::MAX as usize,
            "too many IDs"
        );
        let ids = world
            .entity_chunk_index
            .keys()
            .enumerate()
            .map(|(i, k)| (k.clone(), (i + 1) as u32))
            .collect();
        Ok(Self {
            mesh_keys,
            mesh_pages,
            root: root.into(),
            catalog,
            far,
            chunks,
            chunk_size: world.chunk_size,
            sun: world.sun_angle_deg,
            ids,
        })
    }
    pub fn origins(&self, camera: &Camera) -> Vec<[f32; 4]> {
        self.chunks
            .iter()
            .map(|c| {
                let [x, y, z] = c.relative_origin_f32(self.chunk_size, camera.position);
                [x, y, z, 0.]
            })
            .collect()
    }
    /// Ensure `entity_id` has a persistent non-zero short ID, allocating the next
    /// available ID for runtime-spawned dynamic entities (e.g. wheels, ragdoll limbs)
    /// while preserving all static entity IDs unchanged.
    pub fn register_dynamic_id(&mut self, entity_id: &str) -> Result<u32> {
        if let Some(&id) = self.ids.get(entity_id) {
            return Ok(id);
        }
        let next = self
            .ids
            .values()
            .copied()
            .max()
            .unwrap_or(0)
            .checked_add(1)
            .context("too many IDs")?;
        ensure!(next < u32::MAX, "too many IDs");
        self.ids.insert(entity_id.to_owned(), next);
        Ok(next)
    }
    pub fn instance(
        &self,
        e: &SnapshotEntityRecord,
        material_offset: u32,
        detail: Draw,
        far: Option<Draw>,
    ) -> Result<Instance> {
        self.instance_with_rotation(e, IDENTITY_ROTATION_XYZW, material_offset, detail, far)
    }

    pub fn instance_from_snapshot(
        &self,
        snapshot: &SnapshotManifest,
        e: &SnapshotEntityRecord,
        material_offset: u32,
        detail: Draw,
        far: Option<Draw>,
    ) -> Result<Instance> {
        self.instance_with_rotation(
            e,
            snapshot.entity_rotation(&e.entity_id),
            material_offset,
            detail,
            far,
        )
    }

    pub fn instance_from_static(
        &self,
        inst: &ChunkStaticInstance,
        material_offset: u32,
        detail: Draw,
        far: Option<Draw>,
    ) -> Result<Instance> {
        self.instance_with_rotation(
            &inst.to_snapshot_record(),
            inst.rotation,
            material_offset,
            detail,
            far,
        )
    }

    pub fn instance_with_rotation(
        &self,
        e: &SnapshotEntityRecord,
        rotation: [f64; 4],
        material_offset: u32,
        detail: Draw,
        far: Option<Draw>,
    ) -> Result<Instance> {
        let origin = e.home_chunk.origin(self.chunk_size);
        let binding = self
            .catalog
            .assets
            .get(&e.asset)
            .context("missing asset binding")?;
        ensure!(
            binding.shared_mesh_hash == e.mesh_hash,
            "mesh mismatch for {}",
            e.entity_id
        );
        let rotation = normalize_rotation_f32(rotation)
            .with_context(|| format!("invalid instance rotation {}", e.entity_id))?;
        let data = Instance {
            position: (e.position - origin).to_f32_array(),
            chunk: self
                .chunks
                .binary_search(&e.home_chunk)
                .ok()
                .context("unknown home chunk")? as u32,
            scale: e.half_extents.to_f32_array(),
            short_id: *self.ids.get(&e.entity_id).context("unregistered entity")?,
            center: (e.aabb.center() - origin).to_f32_array(),
            material_offset,
            extent: e.aabb.half_extents().to_f32_array(),
            has_far: u32::from(far.is_some()),
            tint: e.color,
            pad: 0,
            draws: [detail, far.unwrap_or(detail)],
            rotation,
        };
        ensure!(
            [
                data.position,
                data.scale,
                data.center,
                data.extent,
                data.tint
            ]
            .into_iter()
            .flatten()
            .all(f32::is_finite)
                && data.rotation.iter().all(|x| x.is_finite())
                && data.scale.iter().all(|&x| x > 0.),
            "invalid instance transform {}",
            e.entity_id
        );
        Ok(data)
    }
}

/// Borrow resident payloads for the duration of an upload. No long-lived CPU
/// texture cache in the renderer. The scheduler controls their lifetime.
#[derive(Default)]
pub struct Sources<'a> {
    pub geo: BTreeMap<&'a str, &'a GeometryAsset>,
    pub tex: BTreeMap<&'a str, &'a LoadedTextureAsset>,
    pub mat: BTreeMap<&'a str, &'a MaterialAsset>,
}
impl<'a> Sources<'a> {
    pub fn from_chunks(chunks: &'a BTreeMap<ChunkCoord, LoadedChunk>) -> Self {
        let mut s = Self::default();
        for chunk in chunks.values() {
            for r in chunk.resources.values() {
                match r.as_ref() {
                    Resource::Geometry(g) => {
                        s.geo.insert(&g.asset.geometry_hash, &g.asset);
                    }
                    Resource::Texture(t) => {
                        s.tex.insert(&t.metadata.texture_hash, t);
                    }
                    Resource::Material(m) => {
                        s.mat.insert(&m.material_hash, m);
                    }
                }
            }
        }
        s
    }
}

/// Preserve indexed reuse inside a primitive. Split any vertices shared across
/// material boundaries to make the primitive index unambiguous in the shader.
pub fn mesh_data(g: &GeometryAsset) -> Result<(Vec<Vertex>, Vec<u32>)> {
    let mut vertices = Vec::new();
    let mut indices = Vec::with_capacity(g.indices.len());
    for (primitive, range) in g.submeshes.iter().enumerate() {
        let first = range.first_index as usize;
        let end = first + range.index_count as usize;
        ensure!(
            first == indices.len() && end <= g.indices.len() && range.index_count.is_multiple_of(3),
            "invalid primitive index range"
        );
        let mut remap = BTreeMap::new();
        for &index in &g.indices[first..end] {
            let v = g
                .vertices
                .get(index as usize)
                .context("index outside vertex buffer")?;
            indices.push(*remap.entry(index).or_insert_with(|| {
                let id = vertices.len() as u32;
                vertices.push(Vertex {
                    position: v.position,
                    normal: v.normal,
                    tangent: v.tangent,
                    uv0: v.uv0,
                    uv1: v.uv1,
                    primitive: primitive as u32,
                });
                id
            }));
        }
    }
    ensure!(
        !indices.is_empty() && indices.len() == g.indices.len(),
        "uncovered indices"
    );
    Ok((vertices, indices))
}

#[test]
fn m3_scene_layout() {
    use std::mem::{offset_of, size_of};
    assert_eq!(size_of::<Instance>(), 128);
    assert_eq!(offset_of!(Instance, chunk), 12);
    assert_eq!(offset_of!(Instance, short_id), 28);
    assert_eq!(offset_of!(Instance, center), 32);
    assert_eq!(offset_of!(Instance, extent), 48);
    assert_eq!(offset_of!(Instance, draws), 80);
    assert_eq!(offset_of!(Instance, rotation), 112);
    assert_eq!(Instance::default().rotation, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(size_of::<Vertex>(), 60);
    assert_eq!(offset_of!(Vertex, tangent), 24);
    assert_eq!(offset_of!(Vertex, uv0), 40);
    assert_eq!(offset_of!(Vertex, uv1), 48);
    assert_eq!(offset_of!(Vertex, primitive), 56);
    assert_eq!(size_of::<Material>(), 96);
    assert_eq!(offset_of!(Material, emissive_and_cutoff), 16);
    assert_eq!(offset_of!(Material, pbr_params), 32);
    assert_eq!(offset_of!(Material, base_tex), 48);
    assert_eq!(offset_of!(Material, normal_tex), 64);
    assert_eq!(offset_of!(Material, emissive_tex), 80);
    assert_eq!(offset_of!(Material, uv_sets), 88);
    assert_eq!(offset_of!(Material, flags), 92);
    assert_eq!(size_of::<Command>(), 28);
    assert_eq!(offset_of!(Command, count), 8);
    assert_eq!(offset_of!(Command, base), 20);
    assert_eq!(size_of::<ViewData>(), 256);
    assert_eq!(offset_of!(ViewData, counts), 192);
    assert_eq!(size_of::<GpuLocalLight>(), 64);
    assert_eq!(offset_of!(GpuLocalLight, pos_inv_range_sq), 0);
    assert_eq!(offset_of!(GpuLocalLight, color_range), 16);
    assert_eq!(offset_of!(GpuLocalLight, dir_cos_outer), 32);
    assert_eq!(offset_of!(GpuLocalLight, spot_shadow_flags), 48);
}

#[test]
fn m13_instance_rotation_validation() {
    assert_eq!(
        normalize_rotation_f32(IDENTITY_ROTATION_XYZW).unwrap(),
        [0.0, 0.0, 0.0, 1.0]
    );
    assert_eq!(
        normalize_rotation_f32([0.0, 0.0, 0.0, -1.0]).unwrap(),
        [0.0, 0.0, 0.0, 1.0]
    );
    let q = Quat::from_euler_deg(15.0, 45.0, -30.0);
    let pos = normalize_rotation_f32(q.to_xyzw()).unwrap();
    let neg = normalize_rotation_f32([-q.x, -q.y, -q.z, -q.w]).unwrap();
    assert_eq!(pos, neg);
    let scaled = normalize_rotation_f32([q.x * 3.0, q.y * 3.0, q.z * 3.0, q.w * 3.0]).unwrap();
    for (a, b) in pos.into_iter().zip(scaled) {
        assert!((a - b).abs() < 1e-6);
    }
    assert!(normalize_rotation_f32([0.0, 0.0, 0.0, 0.0]).is_err());
    assert!(normalize_rotation_f32([f64::NAN, 0.0, 0.0, 1.0]).is_err());
    assert!(normalize_rotation_f32([f64::INFINITY, 0.0, 0.0, 1.0]).is_err());
}
