//! Content-addressed geometry, material, and texture artifacts, versioned asset reference
//! catalogs (`revisions/<world_revision>/assets.json`), disk vs decoded byte accounting,
//! consistent asset-to-world bounds transformation, and deduplicated CPU asset loading.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vectis_math::{Aabb64, ChunkCoord, DVec3, Obb64, Quat};
use vectis_protocol::{ErrorCode, ProtocolError};

use crate::format::{SharedMeshAsset, CHUNK_FORMAT_VERSION};
use crate::gltf_import::{
    AlphaMode, ColorSpace, GltfImportSettings, GltfVertex, ImportedGltfAsset, ImportedGltfGeometry,
    ImportedGltfMaterial, ImportedGltfTexture, TextureMagFilter, TextureMinFilter,
    TexturePixelFormat, TextureSamplerDesc, TextureWrap, GLTF_IMPORTER_VERSION,
    GLTF_VERTEX_STRIDE_BYTES,
};
use crate::kdl_parse::sha256_hex;
use crate::residency::compute_shared_mesh_hash;

/// Latest VGEO version. Geometry with an implicit white tint still uses v2.
pub const GEOMETRY_ARTIFACT_VERSION: u32 = 3;
pub const MATERIAL_ARTIFACT_VERSION: u32 = 2;
pub const TEXTURE_ARTIFACT_VERSION: u32 = 1;
pub const ASSET_CATALOG_FORMAT_VERSION: u32 = 2;

const LEGACY_ARTIFACT_VERSION_V1: u32 = 1;
const LEGACY_GEOMETRY_VERTEX_STRIDE_BYTES: u64 = 32;
const GEOMETRY_VERSION_V2: u32 = 2;
const GEOMETRY_STRIDE_V2: usize = 56;

/// Binary magic header for framed `.vgeom` geometry artifacts.
pub const GEOMETRY_BINARY_MAGIC: &[u8; 4] = b"VGEO";

/// Canonical asset-local bounds of `builtin:box` (`[-1, 1]^3`).
pub const UNIT_BOX_LOCAL_BOUNDS: Aabb64 = Aabb64 {
    min: DVec3::new(-1.0, -1.0, -1.0),
    max: DVec3::new(1.0, 1.0, 1.0),
};

/// Transform asset-local bounds `[min, max]` into world space using KDL entity `position` and
/// positive per-axis scale `half_extents`:
///
/// `v_world = position + v_local * half_extents`
///
/// For `builtin:box` (`local_bounds = [-1, 1]^3`), this reduces identically to
/// `[position - half_extents, position + half_extents]`, matching `box_mrt.hlsl`.
pub fn transform_local_bounds_to_world(
    local_bounds: Aabb64,
    position: DVec3,
    half_extents: DVec3,
) -> Aabb64 {
    Aabb64 {
        min: DVec3::new(
            position.x + local_bounds.min.x * half_extents.x,
            position.y + local_bounds.min.y * half_extents.y,
            position.z + local_bounds.min.z * half_extents.z,
        ),
        max: DVec3::new(
            position.x + local_bounds.max.x * half_extents.x,
            position.y + local_bounds.max.y * half_extents.y,
            position.z + local_bounds.max.z * half_extents.z,
        ),
    }
}

/// Transform asset-local bounds `[min, max]` into world space using KDL entity `position`,
/// positive per-axis scale `half_extents`, and unit orientation quaternion `rotation`:
///
/// `v_world = position + rotation.rotate_vec3(v_local * half_extents)`
///
/// When `rotation.is_identity()`, delegates directly to [`transform_local_bounds_to_world`]
/// to guarantee bit-for-bit V0.1/V0.2 compatibility.
pub fn transform_local_bounds_to_world_rotated(
    local_bounds: Aabb64,
    position: DVec3,
    half_extents: DVec3,
    rotation: Quat,
) -> Aabb64 {
    if rotation.is_identity() {
        return transform_local_bounds_to_world(local_bounds, position, half_extents);
    }
    let lc = local_bounds.center();
    let le = local_bounds.half_extents();
    let scaled_center = DVec3::new(
        lc.x * half_extents.x,
        lc.y * half_extents.y,
        lc.z * half_extents.z,
    );
    let scaled_extents = DVec3::new(
        le.x * half_extents.x,
        le.y * half_extents.y,
        le.z * half_extents.z,
    );
    let world_center = position + rotation.rotate_vec3(scaled_center);
    Obb64::new(world_center, scaled_extents, rotation).world_aabb()
}

/// Compute the deterministic primary (`home_chunk`) owning a world-space AABB, guaranteeing
/// that `home_chunk` always lies inside `aabb.intersected_chunks(chunk_size)`.
pub fn home_chunk_for_aabb(aabb: &Aabb64, chunk_size: f64) -> ChunkCoord {
    let center_chunk = ChunkCoord::from_world_pos(aabb.center(), chunk_size);
    let intersected = aabb.intersected_chunks(chunk_size);
    if intersected.contains(&center_chunk) {
        center_chunk
    } else {
        let min_cx = intersected
            .iter()
            .map(|c| c.x)
            .min()
            .unwrap_or(center_chunk.x);
        let max_cx = intersected
            .iter()
            .map(|c| c.x)
            .max()
            .unwrap_or(center_chunk.x);
        let min_cz = intersected
            .iter()
            .map(|c| c.z)
            .min()
            .unwrap_or(center_chunk.z);
        let max_cz = intersected
            .iter()
            .map(|c| c.z)
            .max()
            .unwrap_or(center_chunk.z);
        ChunkCoord::new(
            center_chunk.x.clamp(min_cx, max_cx),
            center_chunk.z.clamp(min_cz, max_cz),
        )
    }
}

/// Resolved classification of an entity's KDL `asset "..."` reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WorldAssetKind {
    /// Canonical built-in unit box (`"builtin:box"`).
    BuiltinBox,
    /// Legacy M1/M2 virtual box-proxy handle (`"asset:<ident>"`), retained strictly for
    /// compatibility with existing M2 residency tests that substitute custom `.vmesh` files.
    LegacyProxyBox,
    /// External local glTF 2.0 asset resolved relative to the `.vworld` root directory.
    /// When `mesh_index` is `None`, imports the flattened default scene (V0.4 behavior).
    /// When `mesh_index` is `Some(idx)` (from `path.gltf#mesh=<idx>`), imports only
    /// `meshes[idx]` in local space (`Mat4d::IDENTITY`) for multi-node instancing (M24).
    Gltf {
        path: PathBuf,
        mesh_index: Option<usize>,
    },
}

fn is_legacy_proxy_asset_id(asset_id: &str) -> bool {
    let Some(rest) = asset_id.strip_prefix("asset:") else {
        return false;
    };
    !rest.is_empty()
        && rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

/// Classify a KDL `asset` value against `world_dir`.
///
/// Preserves `"builtin:box"` and resolves relative `.gltf` paths (with optional
/// `#mesh=<u32>` fragment for M24 instancing) against `world_dir`.
/// Explicitly rejects unknown builtins, unknown URI schemes, invalid fragments,
/// unsupported file extensions, absolute paths, and arbitrary unknown names —
/// never silently falling back to a box.
pub fn classify_world_asset(world_dir: &Path, asset_id: &str) -> Result<WorldAssetKind, String> {
    if asset_id.is_empty() {
        return Err("asset identifier must not be empty".to_string());
    }
    if asset_id == "builtin:box" {
        return Ok(WorldAssetKind::BuiltinBox);
    }
    if asset_id.starts_with("builtin:") {
        return Err(format!(
            "unknown builtin asset '{asset_id}' (only 'builtin:box' is supported)"
        ));
    }
    if is_legacy_proxy_asset_id(asset_id) {
        return Ok(WorldAssetKind::LegacyProxyBox);
    }
    if asset_id.contains('\0') {
        return Err("asset path must not contain NUL byte".to_string());
    }

    let (base_path, mesh_index) = match asset_id.split_once('#') {
        None => (asset_id, None),
        Some((path_part, frag)) => {
            if path_part.is_empty() {
                return Err(format!(
                    "asset reference '{asset_id}' must specify a relative '.gltf' path before '#'"
                ));
            }
            if frag.contains('#') {
                return Err(format!(
                    "invalid asset fragment in '{asset_id}' (expected single '#mesh=<u32>' fragment)"
                ));
            }
            let Some(idx_str) = frag.strip_prefix("mesh=") else {
                return Err(format!(
                    "invalid asset fragment '#{frag}' in '{asset_id}' (expected '#mesh=<u32>')"
                ));
            };
            if idx_str.is_empty() || !idx_str.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "invalid mesh index '{idx_str}' in '{asset_id}' (expected non-negative base-10 integer '#mesh=<u32>')"
                ));
            }
            let idx_u32: u32 = idx_str
                .parse()
                .map_err(|_| format!("mesh index '{idx_str}' in '{asset_id}' exceeds u32 range"))?;
            let idx = usize::try_from(idx_u32).map_err(|_| {
                format!("mesh index '{idx_u32}' in '{asset_id}' exceeds platform usize")
            })?;
            (path_part, Some(idx))
        }
    };

    if base_path.contains("://") || base_path.contains(':') {
        return Err(format!(
            "unknown or unsupported asset scheme '{asset_id}' (expected 'builtin:box' or a relative '.gltf' path)"
        ));
    }
    if base_path.starts_with('/') || base_path.starts_with('\\') {
        return Err(format!(
            "asset path '{asset_id}' must be relative to the world root directory"
        ));
    }
    let rel = Path::new(base_path);
    for comp in rel.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => {
                return Err(format!(
                    "asset path '{asset_id}' must be relative to the world root directory"
                ));
            }
            Component::CurDir | Component::ParentDir | Component::Normal(_) => {}
        }
    }
    let is_gltf = rel
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gltf"));
    if !is_gltf {
        return Err(format!(
            "unknown or unsupported asset '{asset_id}' (expected 'builtin:box' or a relative '.gltf' path)"
        ));
    }
    Ok(WorldAssetKind::Gltf {
        path: world_dir.join(rel),
        mesh_index,
    })
}

// -----------------------------------------------------------------------------
// Content-addressed artifact structs & canonical hashes
// -----------------------------------------------------------------------------

fn canonical_f32_bits(v: f32) -> [u8; 4] {
    let norm = if v == 0.0 { 0.0 } else { v };
    norm.to_bits().to_le_bytes()
}

fn color_space_tag(cs: ColorSpace) -> u8 {
    match cs {
        ColorSpace::Srgb => 0,
        ColorSpace::Linear => 1,
    }
}

fn pixel_format_tag(pf: TexturePixelFormat) -> u8 {
    match pf {
        TexturePixelFormat::Rgba8UnormSrgb => 0,
        TexturePixelFormat::Rgba8UnormLinear => 1,
    }
}

fn alpha_mode_tag(mode: AlphaMode) -> u8 {
    match mode {
        AlphaMode::Opaque => 0,
        AlphaMode::Mask => 1,
        AlphaMode::Blend => 2,
    }
}

fn default_alpha_cutoff() -> f32 {
    0.5
}

fn default_one_f32() -> f32 {
    1.0
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

fn mag_filter_tag(f: TextureMagFilter) -> u8 {
    match f {
        TextureMagFilter::Nearest => 0,
        TextureMagFilter::Linear => 1,
    }
}

fn min_filter_tag(f: TextureMinFilter) -> u8 {
    match f {
        TextureMinFilter::Nearest => 0,
        TextureMinFilter::Linear => 1,
        TextureMinFilter::NearestMipmapNearest => 2,
        TextureMinFilter::LinearMipmapNearest => 3,
        TextureMinFilter::NearestMipmapLinear => 4,
        TextureMinFilter::LinearMipmapLinear => 5,
    }
}

fn wrap_tag(w: TextureWrap) -> u8 {
    match w {
        TextureWrap::ClampToEdge => 0,
        TextureWrap::MirroredRepeat => 1,
        TextureWrap::Repeat => 2,
    }
}

fn finish_hex(hasher: Sha256) -> String {
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Geometry-only submesh range inside a [`GeometryAsset`].
/// Intentionally excludes material hashes, texture names, and entity IDs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometrySubmesh {
    pub first_index: u32,
    pub index_count: u32,
    pub local_bounds: Aabb64,
}

fn geometry_version(vertices: &[GltfVertex]) -> u32 {
    if vertices.iter().any(|v| v.color != [255; 4]) {
        GEOMETRY_ARTIFACT_VERSION
    } else {
        GEOMETRY_VERSION_V2
    }
}

/// Compute the pure geometry identity hash from geometry buffers and import settings ONLY.
///
/// Explicitly excludes texture filenames, material parameters/hashes, glTF paths, and entity IDs.
pub fn compute_geometry_hash(
    import_settings: &GltfImportSettings,
    vertices: &[GltfVertex],
    indices: &[u32],
    submeshes: &[GeometrySubmesh],
) -> String {
    let mut hasher = Sha256::new();
    let version = geometry_version(vertices);
    let has_colors = version == GEOMETRY_ARTIFACT_VERSION;
    hasher.update(if has_colors {
        b"VECTIS_GEOMETRY_ASSET_V3"
    } else {
        b"VECTIS_GEOMETRY_ASSET_V2"
    });
    hasher.update(version.to_le_bytes());
    hasher.update(import_settings.importer_version.to_le_bytes());
    hasher.update([
        u8::from(import_settings.generate_flat_normals),
        u8::from(import_settings.bake_node_transforms),
    ]);

    // Batch vertex and index payloads into a 64 KiB scratch buffer so 2.83M-tri assets
    // hash at full SHA-256 throughput without millions of tiny update() calls.
    let mut scratch = Vec::with_capacity(64 * 1024);

    hasher.update((vertices.len() as u64).to_le_bytes());
    for v in vertices {
        if scratch.len() + GLTF_VERTEX_STRIDE_BYTES > scratch.capacity() {
            hasher.update(&scratch);
            scratch.clear();
        }
        for c in v.position {
            scratch.extend_from_slice(&canonical_f32_bits(c));
        }
        for c in v.normal {
            scratch.extend_from_slice(&canonical_f32_bits(c));
        }
        for c in v.tangent {
            scratch.extend_from_slice(&canonical_f32_bits(c));
        }
        for c in v.uv0 {
            scratch.extend_from_slice(&canonical_f32_bits(c));
        }
        for c in v.uv1 {
            scratch.extend_from_slice(&canonical_f32_bits(c));
        }
        if has_colors {
            scratch.extend_from_slice(&v.color);
        }
    }
    if !scratch.is_empty() {
        hasher.update(&scratch);
        scratch.clear();
    }

    hasher.update((indices.len() as u64).to_le_bytes());
    for &idx in indices {
        if scratch.len() + 4 > scratch.capacity() {
            hasher.update(&scratch);
            scratch.clear();
        }
        scratch.extend_from_slice(&idx.to_le_bytes());
    }
    if !scratch.is_empty() {
        hasher.update(&scratch);
        scratch.clear();
    }

    hasher.update((submeshes.len() as u64).to_le_bytes());
    for sm in submeshes {
        hasher.update(sm.first_index.to_le_bytes());
        hasher.update(sm.index_count.to_le_bytes());
    }

    finish_hex(hasher)
}

/// Legacy V0.2/V0.3 (`format_version == 1`) geometry content SHA-256 formula for read-only
/// validation of archived v1 `.vgeom` artifacts (`position + normal + uv0`, 32 B/vertex).
fn compute_geometry_hash_v1(
    import_settings: &GltfImportSettings,
    vertices: &[GltfVertex],
    indices: &[u32],
    submeshes: &[GeometrySubmesh],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_GEOMETRY_ASSET_V1");
    hasher.update(LEGACY_ARTIFACT_VERSION_V1.to_le_bytes());
    hasher.update(import_settings.importer_version.to_le_bytes());
    hasher.update([
        u8::from(import_settings.generate_flat_normals),
        u8::from(import_settings.bake_node_transforms),
    ]);

    let mut scratch = Vec::with_capacity(64 * 1024);

    hasher.update((vertices.len() as u64).to_le_bytes());
    for v in vertices {
        if scratch.len() + 32 > scratch.capacity() {
            hasher.update(&scratch);
            scratch.clear();
        }
        for c in v.position {
            scratch.extend_from_slice(&canonical_f32_bits(c));
        }
        for c in v.normal {
            scratch.extend_from_slice(&canonical_f32_bits(c));
        }
        for c in v.uv0 {
            scratch.extend_from_slice(&canonical_f32_bits(c));
        }
    }
    if !scratch.is_empty() {
        hasher.update(&scratch);
        scratch.clear();
    }

    hasher.update((indices.len() as u64).to_le_bytes());
    for &idx in indices {
        if scratch.len() + 4 > scratch.capacity() {
            hasher.update(&scratch);
            scratch.clear();
        }
        scratch.extend_from_slice(&idx.to_le_bytes());
    }
    if !scratch.is_empty() {
        hasher.update(&scratch);
        scratch.clear();
    }

    hasher.update((submeshes.len() as u64).to_le_bytes());
    for sm in submeshes {
        hasher.update(sm.first_index.to_le_bytes());
        hasher.update(sm.index_count.to_le_bytes());
    }

    finish_hex(hasher)
}

/// Compute the content hash of a decoded RGBA8 texture payload + color space + pixel format.
///
/// Explicitly excludes source filenames and entity IDs so identical textures deduplicate.
pub fn compute_texture_hash(
    width: u32,
    height: u32,
    color_space: ColorSpace,
    pixel_format: TexturePixelFormat,
    rgba8_pixels: &[u8],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_TEXTURE_ASSET_V1");
    hasher.update(TEXTURE_ARTIFACT_VERSION.to_le_bytes());
    hasher.update(width.to_le_bytes());
    hasher.update(height.to_le_bytes());
    hasher.update([color_space_tag(color_space), pixel_format_tag(pixel_format)]);
    hasher.update((rgba8_pixels.len() as u64).to_le_bytes());
    hasher.update(rgba8_pixels);
    finish_hex(hasher)
}

/// Content-addressed texture slot binding inside a [`MaterialAsset`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MaterialTextureBinding {
    pub texture_hash: String,
    pub uv_set: u32,
    pub color_space: ColorSpace,
    pub sampler: TextureSamplerDesc,
}

/// Parameters hashed into [`MaterialAsset::material_hash`].
/// Explicitly excludes display names, source glTF paths, and texture filenames.
#[derive(Debug, Clone, PartialEq)]
pub struct MaterialHashParams<'a> {
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub base_color_factor: [f32; 4],
    pub base_color_factor_color_space: ColorSpace,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub emissive_factor: [f32; 3],
    pub emissive_strength: f32,
    pub base_color_texture: Option<&'a MaterialTextureBinding>,
    pub metallic_roughness_texture: Option<&'a MaterialTextureBinding>,
    pub normal_texture: Option<&'a MaterialTextureBinding>,
    pub occlusion_texture: Option<&'a MaterialTextureBinding>,
    pub emissive_texture: Option<&'a MaterialTextureBinding>,
}

fn hash_texture_binding(hasher: &mut Sha256, binding: Option<&MaterialTextureBinding>) {
    match binding {
        None => hasher.update([0u8]),
        Some(binding) => {
            hasher.update([1u8]);
            hasher.update((binding.texture_hash.len() as u64).to_le_bytes());
            hasher.update(binding.texture_hash.as_bytes());
            hasher.update(binding.uv_set.to_le_bytes());
            hasher.update([
                color_space_tag(binding.color_space),
                mag_filter_tag(binding.sampler.mag_filter),
                min_filter_tag(binding.sampler.min_filter),
                wrap_tag(binding.sampler.wrap_s),
                wrap_tag(binding.sampler.wrap_t),
            ]);
        }
    }
}

/// Compute the content hash of a PBR metallic-roughness material from its values and
/// referenced `texture_hash` + sampling parameters (excluding source filenames and names).
pub fn compute_material_hash(params: &MaterialHashParams<'_>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_MATERIAL_ASSET_V2");
    hasher.update(MATERIAL_ARTIFACT_VERSION.to_le_bytes());
    let eff_cutoff = if params.alpha_mode == AlphaMode::Mask {
        params.alpha_cutoff
    } else {
        0.5
    };
    hasher.update([
        alpha_mode_tag(params.alpha_mode),
        u8::from(params.double_sided),
        color_space_tag(params.base_color_factor_color_space),
    ]);
    hasher.update(canonical_f32_bits(eff_cutoff));
    for c in params.base_color_factor {
        hasher.update(canonical_f32_bits(c));
    }
    hasher.update(canonical_f32_bits(params.metallic_factor));
    hasher.update(canonical_f32_bits(params.roughness_factor));
    hasher.update(canonical_f32_bits(params.normal_scale));
    hasher.update(canonical_f32_bits(params.occlusion_strength));
    for c in params.emissive_factor {
        hasher.update(canonical_f32_bits(c));
    }
    hasher.update(canonical_f32_bits(params.emissive_strength));

    hash_texture_binding(&mut hasher, params.base_color_texture);
    hash_texture_binding(&mut hasher, params.metallic_roughness_texture);
    hash_texture_binding(&mut hasher, params.normal_texture);
    hash_texture_binding(&mut hasher, params.occlusion_texture);
    hash_texture_binding(&mut hasher, params.emissive_texture);
    finish_hex(hasher)
}

/// Legacy V0.2/V0.3 (`format_version == 1`) material content SHA-256 formula for read-only
/// validation of archived v1 `.vmat` artifacts.
fn compute_material_hash_v1(asset: &MaterialAsset) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_MATERIAL_ASSET_V1");
    hasher.update(LEGACY_ARTIFACT_VERSION_V1.to_le_bytes());
    hasher.update([
        alpha_mode_tag(asset.alpha_mode),
        u8::from(asset.double_sided),
        color_space_tag(asset.base_color_factor_color_space),
    ]);
    for c in asset.base_color_factor {
        hasher.update(canonical_f32_bits(c));
    }
    hasher.update(canonical_f32_bits(asset.metallic_factor));
    hasher.update(canonical_f32_bits(asset.roughness_factor));
    hash_texture_binding(&mut hasher, asset.base_color_texture.as_ref());
    finish_hex(hasher)
}

/// Deterministic SHA-256 digest of [`GltfImportSettings`] for manifest invalidation tracking.
pub fn compute_import_config_hash(settings: &GltfImportSettings) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_IMPORT_CONFIG_V1");
    hasher.update(settings.importer_version.to_le_bytes());
    hasher.update([
        u8::from(settings.generate_flat_normals),
        u8::from(settings.bake_node_transforms),
    ]);
    finish_hex(hasher)
}

/// Deterministic SHA-256 digest covering all baked artifact format versions.
pub fn compute_bake_format_versions_hash() -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_BAKE_FORMAT_VERSIONS_V1");
    hasher.update(CHUNK_FORMAT_VERSION.to_le_bytes());
    hasher.update(GLTF_IMPORTER_VERSION.to_le_bytes());
    hasher.update(GEOMETRY_ARTIFACT_VERSION.to_le_bytes());
    hasher.update(MATERIAL_ARTIFACT_VERSION.to_le_bytes());
    hasher.update(TEXTURE_ARTIFACT_VERSION.to_le_bytes());
    hasher.update(ASSET_CATALOG_FORMAT_VERSION.to_le_bytes());
    finish_hex(hasher)
}

/// Content-addressed static geometry artifact (`shared/geometries/<geometry_hash>.vgeom`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeometryAsset {
    pub format_version: u32,
    pub geometry_hash: String,
    pub shared_mesh_hash: String,
    pub import_settings: GltfImportSettings,
    pub vertex_count: u32,
    pub index_count: u32,
    pub local_bounds: Aabb64,
    pub decoded_vertex_bytes: u64,
    pub decoded_index_bytes: u64,
    pub decoded_bytes: u64,
    pub vertices: Vec<GltfVertex>,
    pub indices: Vec<u32>,
    pub submeshes: Vec<GeometrySubmesh>,
}

impl GeometryAsset {
    pub fn from_imported_geometry(
        geom: &ImportedGltfGeometry,
        import_settings: &GltfImportSettings,
    ) -> Self {
        let submeshes: Vec<GeometrySubmesh> = geom
            .primitives
            .iter()
            .map(|p| GeometrySubmesh {
                first_index: p.first_index,
                index_count: p.index_count,
                local_bounds: p.local_bounds,
            })
            .collect();
        let geometry_hash =
            compute_geometry_hash(import_settings, &geom.vertices, &geom.indices, &submeshes);
        let shared_vertices: Vec<[f32; 6]> = geom
            .vertices
            .iter()
            .map(|v| {
                [
                    v.position[0],
                    v.position[1],
                    v.position[2],
                    v.normal[0],
                    v.normal[1],
                    v.normal[2],
                ]
            })
            .collect();
        let shared_mesh_hash = compute_shared_mesh_hash(&shared_vertices, &geom.indices);
        let decoded_vertex_bytes = (geom.vertices.len() as u64) * (GLTF_VERTEX_STRIDE_BYTES as u64);
        let decoded_index_bytes = (geom.indices.len() as u64) * (std::mem::size_of::<u32>() as u64);

        Self {
            format_version: geometry_version(&geom.vertices),
            geometry_hash,
            shared_mesh_hash,
            import_settings: import_settings.clone(),
            vertex_count: geom.vertices.len() as u32,
            index_count: geom.indices.len() as u32,
            local_bounds: geom.local_bounds,
            decoded_vertex_bytes,
            decoded_index_bytes,
            decoded_bytes: decoded_vertex_bytes + decoded_index_bytes,
            vertices: geom.vertices.clone(),
            indices: geom.indices.clone(),
            submeshes,
        }
    }

    /// Canonical unit box `[-1, 1]^3` geometry artifact matching `vectis-baker::build_unit_box_mesh`.
    pub fn unit_box(import_settings: &GltfImportSettings) -> Self {
        let raw_pn: [[f32; 6]; 24] = [
            // +Y
            [-1.0, 1.0, -1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, -1.0, 0.0, 1.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
            [-1.0, 1.0, 1.0, 0.0, 1.0, 0.0],
            // -Y
            [-1.0, -1.0, 1.0, 0.0, -1.0, 0.0],
            [1.0, -1.0, 1.0, 0.0, -1.0, 0.0],
            [1.0, -1.0, -1.0, 0.0, -1.0, 0.0],
            [-1.0, -1.0, -1.0, 0.0, -1.0, 0.0],
            // +X
            [1.0, -1.0, -1.0, 1.0, 0.0, 0.0],
            [1.0, -1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, -1.0, 1.0, 0.0, 0.0],
            // -X
            [-1.0, -1.0, 1.0, -1.0, 0.0, 0.0],
            [-1.0, -1.0, -1.0, -1.0, 0.0, 0.0],
            [-1.0, 1.0, -1.0, -1.0, 0.0, 0.0],
            [-1.0, 1.0, 1.0, -1.0, 0.0, 0.0],
            // +Z
            [-1.0, -1.0, 1.0, 0.0, 0.0, 1.0],
            [1.0, -1.0, 1.0, 0.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            [-1.0, 1.0, 1.0, 0.0, 0.0, 1.0],
            // -Z
            [1.0, -1.0, -1.0, 0.0, 0.0, -1.0],
            [-1.0, -1.0, -1.0, 0.0, 0.0, -1.0],
            [-1.0, 1.0, -1.0, 0.0, 0.0, -1.0],
            [1.0, 1.0, -1.0, 0.0, 0.0, -1.0],
        ];
        let face_tangents: [[f32; 4]; 6] = [
            [1.0, 0.0, 0.0, 1.0],   // +Y
            [1.0, 0.0, 0.0, 1.0],   // -Y
            [0.0, 0.0, 1.0, 1.0],   // +X
            [0.0, 0.0, -1.0, 1.0],  // -X
            [1.0, 0.0, 0.0, -1.0],  // +Z
            [-1.0, 0.0, 0.0, -1.0], // -Z
        ];
        let quad_uvs: [[f32; 2]; 4] = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let vertices: Vec<GltfVertex> = raw_pn
            .iter()
            .enumerate()
            .map(|(i, pn)| {
                let uv = quad_uvs[i % 4];
                GltfVertex {
                    position: [pn[0], pn[1], pn[2]],
                    normal: [pn[3], pn[4], pn[5]],
                    tangent: face_tangents[i / 4],
                    uv0: uv,
                    uv1: uv,
                    color: [255; 4],
                }
            })
            .collect();
        let mut indices = Vec::with_capacity(36);
        for face in 0..6u32 {
            let base = face * 4;
            // The UV order winds inward on the Y and X faces. Keep the
            // original diagonal and make all six faces agree with their normals.
            let order = if face < 4 {
                [0, 2, 1, 0, 3, 2]
            } else {
                [0, 1, 2, 0, 2, 3]
            };
            indices.extend(order.map(|i| base + i));
        }
        let submeshes = vec![GeometrySubmesh {
            first_index: 0,
            index_count: indices.len() as u32,
            local_bounds: UNIT_BOX_LOCAL_BOUNDS,
        }];
        let geometry_hash = compute_geometry_hash(import_settings, &vertices, &indices, &submeshes);
        let shared_mesh_hash = compute_shared_mesh_hash(&raw_pn, &indices);
        let decoded_vertex_bytes = (vertices.len() as u64) * (GLTF_VERTEX_STRIDE_BYTES as u64);
        let decoded_index_bytes = (indices.len() as u64) * (std::mem::size_of::<u32>() as u64);

        Self {
            format_version: GEOMETRY_VERSION_V2,
            geometry_hash,
            shared_mesh_hash,
            import_settings: import_settings.clone(),
            vertex_count: vertices.len() as u32,
            index_count: indices.len() as u32,
            local_bounds: UNIT_BOX_LOCAL_BOUNDS,
            decoded_vertex_bytes,
            decoded_index_bytes,
            decoded_bytes: decoded_vertex_bytes + decoded_index_bytes,
            vertices,
            indices,
            submeshes,
        }
    }

    /// Project to the existing M1/M2 [`SharedMeshAsset`] format (`shared/meshes/<hash>.vmesh`).
    pub fn to_shared_mesh_asset(&self, asset_id: &str) -> SharedMeshAsset {
        let vertices: Vec<[f32; 6]> = self
            .vertices
            .iter()
            .map(|v| {
                [
                    v.position[0],
                    v.position[1],
                    v.position[2],
                    v.normal[0],
                    v.normal[1],
                    v.normal[2],
                ]
            })
            .collect();
        let indices = self.indices.clone();
        let mesh_hash = compute_shared_mesh_hash(&vertices, &indices);
        SharedMeshAsset {
            mesh_hash,
            asset_id: asset_id.to_string(),
            vertex_count: vertices.len() as u32,
            index_count: indices.len() as u32,
            vertices,
            indices,
        }
    }
}

/// Loaded and verified [`GeometryAsset`] paired with its on-disk byte size vs decoded buffer size.
#[derive(Debug, Clone, PartialEq)]
pub struct LoadedGeometryAsset {
    pub asset: GeometryAsset,
    pub disk_bytes: u64,
    pub decoded_bytes: u64,
}

/// Content-addressed glTF 2.0 PBR metallic-roughness material (`shared/materials/<material_hash>.vmat`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialAsset {
    pub format_version: u32,
    pub material_hash: String,
    pub alpha_mode: AlphaMode,
    #[serde(default = "default_alpha_cutoff")]
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub base_color_factor: [f32; 4],
    pub base_color_factor_color_space: ColorSpace,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    #[serde(default = "default_one_f32")]
    pub normal_scale: f32,
    #[serde(default = "default_one_f32")]
    pub occlusion_strength: f32,
    #[serde(default)]
    pub emissive_factor: [f32; 3],
    #[serde(default = "default_one_f32")]
    pub emissive_strength: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub base_color_texture: Option<MaterialTextureBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metallic_roughness_texture: Option<MaterialTextureBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normal_texture: Option<MaterialTextureBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub occlusion_texture: Option<MaterialTextureBinding>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_texture: Option<MaterialTextureBinding>,
}

impl MaterialAsset {
    fn map_tex_ref(
        tref: &Option<crate::gltf_import::ImportedMaterialTextureRef>,
        texture_hashes: &[String],
    ) -> Option<MaterialTextureBinding> {
        tref.as_ref().map(|r| MaterialTextureBinding {
            texture_hash: texture_hashes[r.imported_texture_index].clone(),
            uv_set: r.uv_set,
            color_space: r.color_space,
            sampler: r.sampler,
        })
    }

    pub fn from_imported(mat: &ImportedGltfMaterial, texture_hashes: &[String]) -> Self {
        let base_color_texture = Self::map_tex_ref(&mat.base_color_texture, texture_hashes);
        let metallic_roughness_texture =
            Self::map_tex_ref(&mat.metallic_roughness_texture, texture_hashes);
        let normal_texture = Self::map_tex_ref(&mat.normal_texture, texture_hashes);
        let occlusion_texture = Self::map_tex_ref(&mat.occlusion_texture, texture_hashes);
        let emissive_texture = Self::map_tex_ref(&mat.emissive_texture, texture_hashes);
        let alpha_cutoff = if mat.alpha_mode == AlphaMode::Mask {
            mat.alpha_cutoff
        } else {
            0.5
        };
        let material_hash = compute_material_hash(&MaterialHashParams {
            alpha_mode: mat.alpha_mode,
            alpha_cutoff,
            double_sided: mat.double_sided,
            base_color_factor: mat.base_color_factor,
            base_color_factor_color_space: mat.base_color_factor_color_space,
            metallic_factor: mat.metallic_factor,
            roughness_factor: mat.roughness_factor,
            normal_scale: mat.normal_scale,
            occlusion_strength: mat.occlusion_strength,
            emissive_factor: mat.emissive_factor,
            emissive_strength: mat.emissive_strength,
            base_color_texture: base_color_texture.as_ref(),
            metallic_roughness_texture: metallic_roughness_texture.as_ref(),
            normal_texture: normal_texture.as_ref(),
            occlusion_texture: occlusion_texture.as_ref(),
            emissive_texture: emissive_texture.as_ref(),
        });
        Self {
            format_version: MATERIAL_ARTIFACT_VERSION,
            material_hash,
            alpha_mode: mat.alpha_mode,
            alpha_cutoff,
            double_sided: mat.double_sided,
            base_color_factor: mat.base_color_factor,
            base_color_factor_color_space: mat.base_color_factor_color_space,
            metallic_factor: mat.metallic_factor,
            roughness_factor: mat.roughness_factor,
            normal_scale: mat.normal_scale,
            occlusion_strength: mat.occlusion_strength,
            emissive_factor: mat.emissive_factor,
            emissive_strength: mat.emissive_strength,
            base_color_texture,
            metallic_roughness_texture,
            normal_texture,
            occlusion_texture,
            emissive_texture,
        }
    }

    pub fn hash_params(&self) -> MaterialHashParams<'_> {
        MaterialHashParams {
            alpha_mode: self.alpha_mode,
            alpha_cutoff: self.alpha_cutoff,
            double_sided: self.double_sided,
            base_color_factor: self.base_color_factor,
            base_color_factor_color_space: self.base_color_factor_color_space,
            metallic_factor: self.metallic_factor,
            roughness_factor: self.roughness_factor,
            normal_scale: self.normal_scale,
            occlusion_strength: self.occlusion_strength,
            emissive_factor: self.emissive_factor,
            emissive_strength: self.emissive_strength,
            base_color_texture: self.base_color_texture.as_ref(),
            metallic_roughness_texture: self.metallic_roughness_texture.as_ref(),
            normal_texture: self.normal_texture.as_ref(),
            occlusion_texture: self.occlusion_texture.as_ref(),
            emissive_texture: self.emissive_texture.as_ref(),
        }
    }

    /// Return all active `(slot_name, binding)` pairs across the 5 glTF 2.0 PBR texture slots.
    pub fn all_texture_bindings(&self) -> Vec<(&'static str, &MaterialTextureBinding)> {
        let mut out = Vec::with_capacity(5);
        if let Some(ref b) = self.base_color_texture {
            out.push(("baseColorTexture", b));
        }
        if let Some(ref b) = self.metallic_roughness_texture {
            out.push(("metallicRoughnessTexture", b));
        }
        if let Some(ref b) = self.normal_texture {
            out.push(("normalTexture", b));
        }
        if let Some(ref b) = self.occlusion_texture {
            out.push(("occlusionTexture", b));
        }
        if let Some(ref b) = self.emissive_texture {
            out.push(("emissiveTexture", b));
        }
        out
    }

    pub fn default_opaque() -> Self {
        Self::from_imported(&ImportedGltfMaterial::default_opaque(), &[])
    }
}

/// Content-addressed texture metadata (`shared/textures/<texture_hash>.vtex`) pointing to
/// tightly-packed decoded RGBA8 pixel data (`shared/textures/<texture_hash>.rgba8`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureAsset {
    pub format_version: u32,
    pub texture_hash: String,
    pub width: u32,
    pub height: u32,
    pub color_space: ColorSpace,
    pub pixel_format: TexturePixelFormat,
    /// Size of the compressed external PNG file on disk when imported.
    pub source_png_disk_bytes: u64,
    /// Exact decoded RGBA8 pixel payload bytes (`width * height * 4`).
    pub decoded_bytes: u64,
    /// Relative path inside `build_dir` to raw tightly-packed RGBA8 pixel bytes.
    pub pixels_file: PathBuf,
    pub pixels_sha256: String,
}

impl TextureAsset {
    pub fn from_imported(tex: &ImportedGltfTexture) -> Self {
        let texture_hash = compute_texture_hash(
            tex.width,
            tex.height,
            tex.color_space,
            tex.pixel_format,
            &tex.rgba8_pixels,
        );
        let pixels_sha256 = sha256_hex(&tex.rgba8_pixels);
        let pixels_file = PathBuf::from("shared")
            .join("textures")
            .join(format!("{texture_hash}.rgba8"));
        Self {
            format_version: TEXTURE_ARTIFACT_VERSION,
            texture_hash,
            width: tex.width,
            height: tex.height,
            color_space: tex.color_space,
            pixel_format: tex.pixel_format,
            source_png_disk_bytes: tex.source_png_disk_bytes,
            decoded_bytes: tex.decoded_bytes,
            pixels_file,
            pixels_sha256,
        }
    }
}

/// Independently loaded & verified texture artifact distinguishing compressed source PNG disk bytes,
/// stored artifact disk bytes, and decoded RGBA8 pixel bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedTextureAsset {
    pub metadata: TextureAsset,
    pub rgba8_pixels: Vec<u8>,
    pub source_png_disk_bytes: u64,
    pub metadata_disk_bytes: u64,
    pub pixels_disk_bytes: u64,
    pub decoded_bytes: u64,
}

impl LoadedTextureAsset {
    pub fn artifact_disk_bytes(&self) -> u64 {
        self.metadata_disk_bytes + self.pixels_disk_bytes
    }
}

/// Non-hashed source metadata for one glTF texture slot, recorded in `assets.json`
/// so M23 pixel tracing can report exact source texture filenames & channel roles
/// without breaking content-addressed deduplication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureSlotSourceInfo {
    /// glTF slot name: `"baseColorTexture"`, `"metallicRoughnessTexture"`,
    /// `"normalTexture"`, `"occlusionTexture"`, or `"emissiveTexture"`.
    pub slot: String,
    /// Relative URI as written in the glTF `images[i].uri`.
    pub source_uri: String,
    /// Resolved filesystem path of the source PNG at import time.
    pub resolved_path: PathBuf,
    pub texture_hash: String,
    pub uv_set: u32,
    pub color_space: ColorSpace,
    /// Explicit channel semantics (e.g. `"R=occlusion, G=roughness, B=metallic"`).
    pub channel_roles: String,
}

/// Non-hashed per-submesh material source metadata preserved in `assets.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubmeshMaterialSourceInfo {
    pub submesh_index: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gltf_material_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_name: Option<String>,
    pub material_hash: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub texture_slots: Vec<TextureSlotSourceInfo>,
}

/// Describe explicit channel semantics for a glTF 2.0 PBR texture slot.
pub fn texture_slot_channel_roles(slot: &str, shared_orm: bool) -> &'static str {
    match slot {
        "baseColorTexture" => "RGB=baseColor(sRGB), A=alpha(linear)",
        "metallicRoughnessTexture" => {
            if shared_orm {
                "R=occlusion, G=roughness, B=metallic"
            } else {
                "G=roughness(linear), B=metallic(linear)"
            }
        }
        "occlusionTexture" => {
            if shared_orm {
                "R=occlusion, G=roughness, B=metallic"
            } else {
                "R=occlusion(linear)"
            }
        }
        "normalTexture" => "RGB=tangentNormal(linear, +X right, +Y up, +Z out)",
        "emissiveTexture" => "RGB=emissive(sRGB)",
        _ => "RGBA",
    }
}

/// Build non-hashed per-submesh source metadata for an imported glTF asset.
pub fn build_submesh_material_sources(
    imported: &ImportedGltfAsset,
    material_hashes: &[String],
    texture_hashes: &[String],
) -> Vec<SubmeshMaterialSourceInfo> {
    let mut out = Vec::with_capacity(imported.geometry.primitives.len());
    for (submesh_index, prim) in imported.geometry.primitives.iter().enumerate() {
        let mat = &imported.materials[prim.material_slot];
        let material_hash = material_hashes[prim.material_slot].clone();
        let mr_hash = mat
            .metallic_roughness_texture
            .as_ref()
            .map(|r| texture_hashes[r.imported_texture_index].as_str());
        let occ_hash = mat
            .occlusion_texture
            .as_ref()
            .map(|r| texture_hashes[r.imported_texture_index].as_str());
        let shared_orm = mr_hash.is_some() && mr_hash == occ_hash;

        let mut texture_slots = Vec::new();
        for (slot_name, _json_path, tref) in mat.texture_slots() {
            let tex = &imported.textures[tref.imported_texture_index];
            texture_slots.push(TextureSlotSourceInfo {
                slot: slot_name.to_string(),
                source_uri: tex.uri.clone(),
                resolved_path: tex.resolved_path.clone(),
                texture_hash: texture_hashes[tref.imported_texture_index].clone(),
                uv_set: tref.uv_set,
                color_space: tref.color_space,
                channel_roles: texture_slot_channel_roles(slot_name, shared_orm).to_string(),
            });
        }
        out.push(SubmeshMaterialSourceInfo {
            submesh_index,
            gltf_material_index: mat.gltf_material_index,
            material_name: mat.name.clone(),
            material_hash,
            texture_slots,
        });
    }
    out
}

/// Per-logical-asset binding inside a versioned [`AssetCatalogManifest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssetBindingRecord {
    pub asset_id: String,
    pub kind: String,
    pub geometry_hash: String,
    pub shared_mesh_hash: String,
    pub local_bounds: Aabb64,
    /// Material hash per geometry submesh (parallel to `GeometryAsset::submeshes`).
    pub submesh_materials: Vec<String>,
    /// Deduplicated sorted list of texture hashes referenced by `submesh_materials`.
    pub texture_hashes: Vec<String>,
    /// Non-hashed per-submesh material & texture source metadata for M23 pixel provenance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub submesh_material_sources: Vec<SubmeshMaterialSourceInfo>,
}

/// Versioned reference entry for a geometry or material artifact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ArtifactRefEntry {
    pub path: PathBuf,
    pub sha256: String,
    pub disk_bytes: u64,
    pub decoded_bytes: u64,
    /// Exact vertex count (populated for geometry artifacts so GPU arenas size accurately).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub vertex_count: u32,
    /// Exact index count (populated for geometry artifacts so GPU arenas size accurately).
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub index_count: u32,
}

/// Versioned reference entry for a texture artifact distinguishing source PNG disk bytes,
/// artifact disk bytes, and decoded RGBA8 bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextureArtifactRefEntry {
    pub metadata_path: PathBuf,
    pub pixels_path: PathBuf,
    pub sha256: String,
    pub width: u32,
    pub height: u32,
    pub color_space: ColorSpace,
    pub pixel_format: TexturePixelFormat,
    pub source_png_disk_bytes: u64,
    pub artifact_disk_bytes: u64,
    pub decoded_bytes: u64,
}

/// Versioned content-addressed reference table (`revisions/<world_revision>/assets.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssetCatalogManifest {
    pub format_version: u32,
    pub world_revision: String,
    pub importer_version: u32,
    pub import_settings: GltfImportSettings,
    pub assets: BTreeMap<String, AssetBindingRecord>,
    pub geometries: BTreeMap<String, ArtifactRefEntry>,
    pub materials: BTreeMap<String, ArtifactRefEntry>,
    pub textures: BTreeMap<String, TextureArtifactRefEntry>,
}

// -----------------------------------------------------------------------------
// Artifact path helpers & strict loaders/validators
// -----------------------------------------------------------------------------

pub fn shared_geometry_path(build_dir: &Path, geometry_hash: &str) -> PathBuf {
    build_dir
        .join("shared")
        .join("geometries")
        .join(format!("{geometry_hash}.vgeom"))
}

pub fn shared_material_path(build_dir: &Path, material_hash: &str) -> PathBuf {
    build_dir
        .join("shared")
        .join("materials")
        .join(format!("{material_hash}.vmat"))
}

pub fn shared_texture_meta_path(build_dir: &Path, texture_hash: &str) -> PathBuf {
    build_dir
        .join("shared")
        .join("textures")
        .join(format!("{texture_hash}.vtex"))
}

pub fn shared_texture_pixels_path(build_dir: &Path, texture_hash: &str) -> PathBuf {
    build_dir
        .join("shared")
        .join("textures")
        .join(format!("{texture_hash}.rgba8"))
}

pub fn asset_catalog_path(build_dir: &Path, world_revision: &str) -> PathBuf {
    build_dir
        .join("revisions")
        .join(world_revision)
        .join("assets.json")
}

fn validate_hash_token(kind: &str, hash: &str) -> Result<(), ProtocolError> {
    if hash.is_empty()
        || !hash
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!("invalid {kind} hash token '{hash}'"),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GeometryBinaryHeader {
    format_version: u32,
    geometry_hash: String,
    shared_mesh_hash: String,
    import_settings: GltfImportSettings,
    vertex_count: u32,
    index_count: u32,
    local_bounds: Aabb64,
    decoded_vertex_bytes: u64,
    decoded_index_bytes: u64,
    decoded_bytes: u64,
    submeshes: Vec<GeometrySubmesh>,
}

/// Serialize a framed `.vgeom` with a compact JSON header, interleaved vertices
/// and LE u32 indices. V2 stays byte-identical, including its 56-byte accounting.
/// V3 appends linear RGBA8 to each vertex.
pub fn encode_geometry_binary(asset: &GeometryAsset) -> Result<Vec<u8>, ProtocolError> {
    let version = geometry_version(&asset.vertices);
    let has_colors = version == GEOMETRY_ARTIFACT_VERSION;
    let stride = if has_colors {
        GLTF_VERTEX_STRIDE_BYTES
    } else {
        GEOMETRY_STRIDE_V2
    };
    let vertex_bytes = asset.vertices.len() * stride;
    let header = GeometryBinaryHeader {
        format_version: version,
        geometry_hash: asset.geometry_hash.clone(),
        shared_mesh_hash: asset.shared_mesh_hash.clone(),
        import_settings: asset.import_settings.clone(),
        vertex_count: asset.vertex_count,
        index_count: asset.index_count,
        local_bounds: asset.local_bounds,
        decoded_vertex_bytes: vertex_bytes as u64,
        decoded_index_bytes: asset.decoded_index_bytes,
        decoded_bytes: vertex_bytes as u64 + asset.decoded_index_bytes,
        submeshes: asset.submeshes.clone(),
    };
    let header_json = serde_json::to_vec(&header).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize binary geometry header failed: {e}"),
        )
    })?;
    let header_len = u32::try_from(header_json.len()).map_err(|_| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            "binary geometry header length exceeded u32::MAX",
        )
    })?;

    let index_bytes = asset.indices.len() * std::mem::size_of::<u32>();
    let total = 12usize
        .checked_add(header_json.len())
        .and_then(|n| n.checked_add(vertex_bytes))
        .and_then(|n| n.checked_add(index_bytes))
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::BakeFailed,
                "binary geometry payload byte size overflow",
            )
        })?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(GEOMETRY_BINARY_MAGIC);
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_json);

    for v in &asset.vertices {
        for c in v.position {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in v.normal {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in v.tangent {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in v.uv0 {
            out.extend_from_slice(&c.to_le_bytes());
        }
        for c in v.uv1 {
            out.extend_from_slice(&c.to_le_bytes());
        }
        if has_colors {
            out.extend_from_slice(&v.color);
        }
    }
    for &idx in &asset.indices {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    Ok(out)
}

#[derive(Debug, Clone, Deserialize)]
struct LegacyGltfVertexV1 {
    position: [f32; 3],
    normal: [f32; 3],
    uv0: [f32; 2],
}

#[derive(Debug, Clone, Deserialize)]
struct LegacyGeometryAssetV1 {
    format_version: u32,
    geometry_hash: String,
    shared_mesh_hash: String,
    import_settings: GltfImportSettings,
    vertex_count: u32,
    index_count: u32,
    local_bounds: Aabb64,
    decoded_vertex_bytes: u64,
    decoded_index_bytes: u64,
    decoded_bytes: u64,
    vertices: Vec<LegacyGltfVertexV1>,
    indices: Vec<u32>,
    submeshes: Vec<GeometrySubmesh>,
}

/// Decode a `.vgeom` payload from either framed binary (`b"VGEO"`) or legacy JSON (`'{'`).
pub fn decode_geometry_bytes(
    raw_bytes: &[u8],
    path_label: &str,
) -> Result<GeometryAsset, ProtocolError> {
    let first_non_ws = raw_bytes.iter().copied().find(|b| !b.is_ascii_whitespace());
    if first_non_ws == Some(b'{') {
        match serde_json::from_slice::<GeometryAsset>(raw_bytes) {
            Ok(mut asset) => {
                // Archived v2 JSON was serialized before GltfVertex grew by four bytes.
                let old_bytes = u64::from(asset.vertex_count) * GEOMETRY_STRIDE_V2 as u64;
                if asset.format_version == GEOMETRY_VERSION_V2
                    && asset.decoded_vertex_bytes == old_bytes
                    && asset.decoded_bytes == old_bytes + u64::from(asset.index_count) * 4
                {
                    asset.decoded_vertex_bytes += u64::from(asset.vertex_count) * 4;
                    asset.decoded_bytes += u64::from(asset.vertex_count) * 4;
                }
                return Ok(asset);
            }
            Err(v2_err) => {
                if let Ok(v1) = serde_json::from_slice::<LegacyGeometryAssetV1>(raw_bytes) {
                    if v1.format_version == LEGACY_ARTIFACT_VERSION_V1 {
                        // Match `shaders/mesh.hlsli`'s legacy VMS1 vertex defaults bit-for-bit:
                        // tangent = [1, 0, 0, 1], uv1 = uv0.
                        let vertices = v1
                            .vertices
                            .into_iter()
                            .map(|v| GltfVertex {
                                position: v.position,
                                normal: v.normal,
                                tangent: [1.0, 0.0, 0.0, 1.0],
                                uv0: v.uv0,
                                uv1: v.uv0,
                                color: [255; 4],
                            })
                            .collect();
                        return Ok(GeometryAsset {
                            format_version: v1.format_version,
                            geometry_hash: v1.geometry_hash,
                            shared_mesh_hash: v1.shared_mesh_hash,
                            import_settings: v1.import_settings,
                            vertex_count: v1.vertex_count,
                            index_count: v1.index_count,
                            local_bounds: v1.local_bounds,
                            decoded_vertex_bytes: v1.decoded_vertex_bytes,
                            decoded_index_bytes: v1.decoded_index_bytes,
                            decoded_bytes: v1.decoded_bytes,
                            vertices,
                            indices: v1.indices,
                            submeshes: v1.submeshes,
                        });
                    }
                }
                return Err(ProtocolError::new(
                    ErrorCode::InternalError,
                    format!("invalid JSON geometry artifact {path_label}: {v2_err}"),
                ));
            }
        }
    }

    if raw_bytes.len() < 12 || &raw_bytes[0..4] != GEOMETRY_BINARY_MAGIC {
        return Err(ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid geometry artifact {path_label}: unrecognized header magic"),
        ));
    }
    let version = u32::from_le_bytes([raw_bytes[4], raw_bytes[5], raw_bytes[6], raw_bytes[7]]);
    let stride = match version {
        GEOMETRY_VERSION_V2 => GEOMETRY_STRIDE_V2,
        GEOMETRY_ARTIFACT_VERSION => GLTF_VERTEX_STRIDE_BYTES,
        _ => {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("geometry {path_label} binary header has unsupported version {version}"),
            ))
        }
    };
    let header_len =
        u32::from_le_bytes([raw_bytes[8], raw_bytes[9], raw_bytes[10], raw_bytes[11]]) as usize;
    let header_end = 12usize.checked_add(header_len).ok_or_else(|| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("geometry {path_label} header length overflow"),
        )
    })?;
    if raw_bytes.len() < header_end {
        return Err(ProtocolError::new(
            ErrorCode::InternalError,
            format!("truncated binary geometry header in {path_label}"),
        ));
    }

    let header: GeometryBinaryHeader =
        serde_json::from_slice(&raw_bytes[12..header_end]).map_err(|e| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!("invalid binary geometry JSON header in {path_label}: {e}"),
            )
        })?;

    let vcount = header.vertex_count as usize;
    let icount = header.index_count as usize;
    let vertex_bytes = vcount.checked_mul(stride).ok_or_else(|| {
        ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!("geometry {path_label} vertex byte length overflow"),
        )
    })?;
    let index_bytes = icount
        .checked_mul(std::mem::size_of::<u32>())
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("geometry {path_label} index byte length overflow"),
            )
        })?;
    if header.format_version != version
        || header.decoded_vertex_bytes != vertex_bytes as u64
        || header.decoded_index_bytes != index_bytes as u64
        || header.decoded_bytes != vertex_bytes as u64 + index_bytes as u64
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!("geometry {path_label} binary header version or byte accounting mismatch"),
        ));
    }
    let expected_total = header_end
        .checked_add(vertex_bytes)
        .and_then(|n| n.checked_add(index_bytes))
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("geometry {path_label} total payload overflow"),
            )
        })?;
    if raw_bytes.len() != expected_total {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "geometry {path_label} binary payload length mismatch: actual={}, expected={expected_total}",
                raw_bytes.len()
            ),
        ));
    }

    let v_slice = &raw_bytes[header_end..header_end + vertex_bytes];
    let i_slice = &raw_bytes[header_end + vertex_bytes..expected_total];

    let read_f32 = |buf: &[u8], off: usize| -> f32 {
        f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };

    let mut vertices = Vec::with_capacity(vcount);
    for chunk in v_slice.chunks_exact(stride) {
        vertices.push(GltfVertex {
            position: [read_f32(chunk, 0), read_f32(chunk, 4), read_f32(chunk, 8)],
            normal: [
                read_f32(chunk, 12),
                read_f32(chunk, 16),
                read_f32(chunk, 20),
            ],
            tangent: [
                read_f32(chunk, 24),
                read_f32(chunk, 28),
                read_f32(chunk, 32),
                read_f32(chunk, 36),
            ],
            uv0: [read_f32(chunk, 40), read_f32(chunk, 44)],
            uv1: [read_f32(chunk, 48), read_f32(chunk, 52)],
            color: if version == GEOMETRY_VERSION_V2 {
                [255; 4]
            } else {
                chunk[GEOMETRY_STRIDE_V2..].try_into().unwrap()
            },
        });
    }

    let mut indices = Vec::with_capacity(icount);
    for &chunk in i_slice.as_chunks::<4>().0 {
        indices.push(u32::from_le_bytes(chunk));
    }

    let decoded_vertex_bytes = u64::from(header.vertex_count) * GLTF_VERTEX_STRIDE_BYTES as u64;
    Ok(GeometryAsset {
        format_version: header.format_version,
        geometry_hash: header.geometry_hash,
        shared_mesh_hash: header.shared_mesh_hash,
        import_settings: header.import_settings,
        vertex_count: header.vertex_count,
        index_count: header.index_count,
        local_bounds: header.local_bounds,
        decoded_vertex_bytes,
        decoded_index_bytes: header.decoded_index_bytes,
        decoded_bytes: decoded_vertex_bytes + header.decoded_index_bytes,
        vertices,
        indices,
        submeshes: header.submeshes,
    })
}

/// Load and strictly validate `shared/geometries/<expected_hash>.vgeom`.
pub fn load_and_validate_geometry_asset(
    build_dir: &Path,
    expected_hash: &str,
) -> Result<LoadedGeometryAsset, ProtocolError> {
    load_geometry_with_reader(build_dir, expected_hash, |path| fs::read(path))
}

/// Same validation as [`load_and_validate_geometry_asset`], with observable reads.
pub fn load_geometry_with_reader(
    build_dir: &Path,
    expected_hash: &str,
    mut read: impl FnMut(&Path) -> std::io::Result<Vec<u8>>,
) -> Result<LoadedGeometryAsset, ProtocolError> {
    validate_hash_token("geometry", expected_hash)?;
    let path = shared_geometry_path(build_dir, expected_hash);
    let raw_bytes = read(&path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read geometry artifact {}: {e}", path.display()),
        )
    })?;
    let disk_bytes = raw_bytes.len() as u64;
    let mut asset = decode_geometry_bytes(&raw_bytes, &path.display().to_string())?;

    if asset.format_version != geometry_version(&asset.vertices)
        && asset.format_version != LEGACY_ARTIFACT_VERSION_V1
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "geometry {} has unsupported format_version {} for its vertex attributes",
                path.display(),
                asset.format_version
            ),
        ));
    }
    if asset.geometry_hash != expected_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "geometry {} declared hash '{}', expected '{expected_hash}'",
                path.display(),
                asset.geometry_hash
            ),
        ));
    }
    if asset.vertices.len() != asset.vertex_count as usize {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "geometry {} vertex_count mismatch: header={}, actual={}",
                path.display(),
                asset.vertex_count,
                asset.vertices.len()
            ),
        ));
    }
    if asset.indices.len() != asset.index_count as usize || !asset.indices.len().is_multiple_of(3) {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "geometry {} index_count invalid: header={}, actual={}",
                path.display(),
                asset.index_count,
                asset.indices.len()
            ),
        ));
    }
    for (v_idx, v) in asset.vertices.iter().enumerate() {
        if !v.position.iter().all(|c| c.is_finite())
            || !v.normal.iter().all(|c| c.is_finite())
            || !v.tangent.iter().all(|c| c.is_finite())
            || !v.uv0.iter().all(|c| c.is_finite())
            || !v.uv1.iter().all(|c| c.is_finite())
        {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "geometry {} vertex {v_idx} contains non-finite float",
                    path.display()
                ),
            ));
        }
        if (v.tangent[3].abs() - 1.0).abs() > 1e-5 {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "geometry {} vertex {v_idx} has invalid tangent handedness w={}",
                    path.display(),
                    v.tangent[3]
                ),
            ));
        }
    }
    for (i_pos, &idx) in asset.indices.iter().enumerate() {
        if (idx as usize) >= asset.vertices.len() {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "geometry {} index[{i_pos}]={idx} out of bounds for vertex_count={}",
                    path.display(),
                    asset.vertex_count
                ),
            ));
        }
    }
    if asset.submeshes.is_empty() {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!("geometry {} has no submeshes", path.display()),
        ));
    }
    for (sm_idx, sm) in asset.submeshes.iter().enumerate() {
        let end = (sm.first_index as usize).saturating_add(sm.index_count as usize);
        if end > asset.indices.len() || sm.index_count % 3 != 0 {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "geometry {} submesh[{sm_idx}] range {}..{end} invalid for index_count={}",
                    path.display(),
                    sm.first_index,
                    asset.index_count
                ),
            ));
        }
    }
    let vertex_stride = if asset.format_version == LEGACY_ARTIFACT_VERSION_V1 {
        LEGACY_GEOMETRY_VERTEX_STRIDE_BYTES
    } else {
        GLTF_VERTEX_STRIDE_BYTES as u64
    };
    let expected_vb = (asset.vertices.len() as u64) * vertex_stride;
    let expected_ib = (asset.indices.len() as u64) * (std::mem::size_of::<u32>() as u64);
    let expected_decoded = expected_vb + expected_ib;
    if asset.decoded_vertex_bytes != expected_vb
        || asset.decoded_index_bytes != expected_ib
        || asset.decoded_bytes != expected_decoded
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "geometry {} decoded byte accounting mismatch: header={}, expected={expected_decoded}",
                path.display(),
                asset.decoded_bytes
            ),
        ));
    }

    let recomputed = if asset.format_version == LEGACY_ARTIFACT_VERSION_V1 {
        compute_geometry_hash_v1(
            &asset.import_settings,
            &asset.vertices,
            &asset.indices,
            &asset.submeshes,
        )
    } else {
        compute_geometry_hash(
            &asset.import_settings,
            &asset.vertices,
            &asset.indices,
            &asset.submeshes,
        )
    };
    if recomputed != expected_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "geometry {} content SHA-256 mismatch: computed '{recomputed}', expected '{expected_hash}'",
                path.display()
            ),
        ));
    }
    let projected_vertices: Vec<[f32; 6]> = asset
        .vertices
        .iter()
        .map(|v| {
            [
                v.position[0],
                v.position[1],
                v.position[2],
                v.normal[0],
                v.normal[1],
                v.normal[2],
            ]
        })
        .collect();
    let recomputed_shared = compute_shared_mesh_hash(&projected_vertices, &asset.indices);
    if recomputed_shared != asset.shared_mesh_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "geometry {} shared_mesh_hash mismatch: declared '{}', computed '{recomputed_shared}'",
                path.display(),
                asset.shared_mesh_hash
            ),
        ));
    }

    asset.vertices.shrink_to_fit();
    asset.indices.shrink_to_fit();
    asset.submeshes.shrink_to_fit();

    Ok(LoadedGeometryAsset {
        decoded_bytes: asset.decoded_bytes,
        asset,
        disk_bytes,
    })
}

/// Load and strictly validate `shared/materials/<expected_hash>.vmat`, returning `(asset, disk_bytes)`.
pub fn load_and_validate_material_asset(
    build_dir: &Path,
    expected_hash: &str,
) -> Result<(MaterialAsset, u64), ProtocolError> {
    load_material_with_reader(build_dir, expected_hash, |path| fs::read(path))
}

/// Same validation as [`load_and_validate_material_asset`], with observable reads.
pub fn load_material_with_reader(
    build_dir: &Path,
    expected_hash: &str,
    mut read: impl FnMut(&Path) -> std::io::Result<Vec<u8>>,
) -> Result<(MaterialAsset, u64), ProtocolError> {
    validate_hash_token("material", expected_hash)?;
    let path = shared_material_path(build_dir, expected_hash);
    let raw_bytes = read(&path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read material artifact {}: {e}", path.display()),
        )
    })?;
    let disk_bytes = raw_bytes.len() as u64;
    let asset: MaterialAsset = serde_json::from_slice(&raw_bytes).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid material artifact {}: {e}", path.display()),
        )
    })?;

    if asset.format_version != MATERIAL_ARTIFACT_VERSION
        && asset.format_version != LEGACY_ARTIFACT_VERSION_V1
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "material {} has unsupported format_version {}, expected {MATERIAL_ARTIFACT_VERSION} (or legacy {LEGACY_ARTIFACT_VERSION_V1})",
                path.display(),
                asset.format_version
            ),
        ));
    }
    if asset.material_hash != expected_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "material {} declared hash '{}', expected '{expected_hash}'",
                path.display(),
                asset.material_hash
            ),
        ));
    }
    if !asset
        .base_color_factor
        .iter()
        .all(|c| c.is_finite() && (0.0..=1.0).contains(c))
        || !asset.metallic_factor.is_finite()
        || !(0.0..=1.0).contains(&asset.metallic_factor)
        || !asset.roughness_factor.is_finite()
        || !(0.0..=1.0).contains(&asset.roughness_factor)
        || !asset.alpha_cutoff.is_finite()
        || asset.alpha_cutoff < 0.0
        || !asset.normal_scale.is_finite()
        || !asset.occlusion_strength.is_finite()
        || !(0.0..=1.0).contains(&asset.occlusion_strength)
        || !asset
            .emissive_factor
            .iter()
            .all(|c| c.is_finite() && (0.0..=1.0).contains(c))
        || !asset.emissive_strength.is_finite()
        || asset.emissive_strength < 0.0
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!("material {} has out-of-range PBR factor", path.display()),
        ));
    }
    for (slot_name, tex) in asset.all_texture_bindings() {
        validate_hash_token("texture", &tex.texture_hash)?;
        if tex.uv_set >= 2 {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "material {} slot '{slot_name}' references unsupported uv_set {}",
                    path.display(),
                    tex.uv_set
                ),
            ));
        }
    }

    let recomputed = if asset.format_version == LEGACY_ARTIFACT_VERSION_V1 {
        compute_material_hash_v1(&asset)
    } else {
        compute_material_hash(&asset.hash_params())
    };
    if recomputed != expected_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "material {} content SHA-256 mismatch: computed '{recomputed}', expected '{expected_hash}'",
                path.display()
            ),
        ));
    }

    Ok((asset, disk_bytes))
}

/// Independently load and strictly validate `shared/textures/<expected_hash>.vtex` and its
/// decoded RGBA8 payload `shared/textures/<expected_hash>.rgba8`.
pub fn load_and_validate_texture_asset(
    build_dir: &Path,
    expected_hash: &str,
) -> Result<LoadedTextureAsset, ProtocolError> {
    load_texture_with_reader(build_dir, expected_hash, |path| fs::read(path))
}

/// Observes both file reads even when the second fails or content validation rejects the data.
pub fn load_texture_with_reader(
    build_dir: &Path,
    expected_hash: &str,
    mut read: impl FnMut(&Path) -> std::io::Result<Vec<u8>>,
) -> Result<LoadedTextureAsset, ProtocolError> {
    validate_hash_token("texture", expected_hash)?;
    let meta_path = shared_texture_meta_path(build_dir, expected_hash);
    let raw_meta = read(&meta_path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!(
                "failed to read texture metadata {}: {e}",
                meta_path.display()
            ),
        )
    })?;
    let metadata_disk_bytes = raw_meta.len() as u64;
    let metadata: TextureAsset = serde_json::from_slice(&raw_meta).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid texture metadata {}: {e}", meta_path.display()),
        )
    })?;

    if metadata.format_version != TEXTURE_ARTIFACT_VERSION {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "texture {} has unsupported format_version {}, expected {TEXTURE_ARTIFACT_VERSION}",
                meta_path.display(),
                metadata.format_version
            ),
        ));
    }
    if metadata.texture_hash != expected_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "texture {} declared hash '{}', expected '{expected_hash}'",
                meta_path.display(),
                metadata.texture_hash
            ),
        ));
    }
    if metadata.width == 0 || metadata.height == 0 {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "texture {} has zero dimensions {}x{}",
                meta_path.display(),
                metadata.width,
                metadata.height
            ),
        ));
    }
    let expected_pixels_rel = PathBuf::from("shared")
        .join("textures")
        .join(format!("{expected_hash}.rgba8"));
    if metadata.pixels_file != expected_pixels_rel {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "texture {} pixels_file '{}' does not match expected '{}'",
                meta_path.display(),
                metadata.pixels_file.display(),
                expected_pixels_rel.display()
            ),
        ));
    }

    let expected_decoded = (metadata.width as u64)
        .checked_mul(metadata.height as u64)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("texture {} byte size overflow", meta_path.display()),
            )
        })?;
    if metadata.decoded_bytes != expected_decoded {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "texture {} decoded_bytes mismatch: header={}, expected={expected_decoded}",
                meta_path.display(),
                metadata.decoded_bytes
            ),
        ));
    }

    let pixels_path = shared_texture_pixels_path(build_dir, expected_hash);
    let mut rgba8_pixels = read(&pixels_path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!(
                "failed to read texture pixel payload {}: {e}",
                pixels_path.display()
            ),
        )
    })?;
    let pixels_disk_bytes = rgba8_pixels.len() as u64;
    if pixels_disk_bytes != expected_decoded {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "texture {} pixel payload length mismatch: actual={pixels_disk_bytes}, expected={expected_decoded}",
                pixels_path.display()
            ),
        ));
    }
    let actual_pixels_sha = sha256_hex(&rgba8_pixels);
    if actual_pixels_sha != metadata.pixels_sha256 {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "texture {} pixel payload SHA-256 mismatch: computed '{actual_pixels_sha}', expected '{}'",
                pixels_path.display(),
                metadata.pixels_sha256
            ),
        ));
    }
    let recomputed_hash = compute_texture_hash(
        metadata.width,
        metadata.height,
        metadata.color_space,
        metadata.pixel_format,
        &rgba8_pixels,
    );
    if recomputed_hash != expected_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "texture {} content hash mismatch: computed '{recomputed_hash}', expected '{expected_hash}'",
                meta_path.display()
            ),
        ));
    }

    rgba8_pixels.shrink_to_fit();

    Ok(LoadedTextureAsset {
        source_png_disk_bytes: metadata.source_png_disk_bytes,
        decoded_bytes: metadata.decoded_bytes,
        metadata,
        rgba8_pixels,
        metadata_disk_bytes,
        pixels_disk_bytes,
    })
}

fn parse_json_u32_field(prefix: &str, key: &str) -> Option<u32> {
    let needle = format!("\"{key}\"");
    let pos = prefix.find(&needle)?;
    let rest = prefix[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u32>().ok()
}

fn fill_legacy_geometry_counts(build_dir: &Path, entry: &mut ArtifactRefEntry) {
    use std::io::Read;

    if entry.vertex_count > 0 && entry.index_count > 0 {
        return;
    }

    let candidate_paths = [
        build_dir.join(&entry.path),
        shared_geometry_path(build_dir, &entry.sha256),
    ];
    for path in candidate_paths {
        let Ok(mut file) = fs::File::open(&path) else {
            continue;
        };
        let mut head = [0u8; 4096];
        let Ok(n) = file.read(&mut head) else {
            continue;
        };
        if let Ok(prefix) = std::str::from_utf8(&head[..n]) {
            if let (Some(vc), Some(ic)) = (
                parse_json_u32_field(prefix, "vertex_count"),
                parse_json_u32_field(prefix, "index_count"),
            ) {
                if entry.vertex_count == 0 {
                    entry.vertex_count = vc;
                }
                if entry.index_count == 0 {
                    entry.index_count = ic;
                }
                return;
            }
        }
        #[derive(Deserialize)]
        struct LegacyCountsOnly {
            vertex_count: u32,
            index_count: u32,
        }
        if let Ok(raw) = fs::read(&path) {
            if let Ok(counts) = serde_json::from_slice::<LegacyCountsOnly>(&raw) {
                if entry.vertex_count == 0 {
                    entry.vertex_count = counts.vertex_count;
                }
                if entry.index_count == 0 {
                    entry.index_count = counts.index_count;
                }
                return;
            }
        }
    }

    // Fallback when only `assets.json` exists without geometry files on disk:
    // v1 geometry used 32-byte vertices, so `decoded_bytes / 32` is a safe upper bound.
    if entry.vertex_count == 0 && entry.decoded_bytes > 0 {
        entry.vertex_count = (entry.decoded_bytes / LEGACY_GEOMETRY_VERTEX_STRIDE_BYTES)
            .clamp(1, u32::MAX as u64) as u32;
    }
    if entry.index_count == 0 && entry.decoded_bytes > 0 {
        entry.index_count = (entry.decoded_bytes / 4).clamp(1, u32::MAX as u64) as u32;
    }
}

/// Load the versioned asset reference table `revisions/<world_revision>/assets.json`.
pub fn load_asset_catalog(
    build_dir: &Path,
    world_revision: &str,
) -> Result<AssetCatalogManifest, ProtocolError> {
    let path = asset_catalog_path(build_dir, world_revision);
    let raw = fs::read_to_string(&path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read asset catalog {}: {e}", path.display()),
        )
    })?;
    let mut catalog: AssetCatalogManifest = serde_json::from_str(&raw).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid asset catalog {}: {e}", path.display()),
        )
    })?;
    if catalog.format_version != ASSET_CATALOG_FORMAT_VERSION
        && catalog.format_version != LEGACY_ARTIFACT_VERSION_V1
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "asset catalog {} has unsupported format_version {}, expected {ASSET_CATALOG_FORMAT_VERSION} (or legacy {LEGACY_ARTIFACT_VERSION_V1})",
                path.display(),
                catalog.format_version
            ),
        ));
    }
    if catalog.world_revision != world_revision {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "asset catalog {} declared world_revision '{}', expected '{world_revision}'",
                path.display(),
                catalog.world_revision
            ),
        ));
    }
    if catalog.format_version == LEGACY_ARTIFACT_VERSION_V1 {
        for entry in catalog.geometries.values_mut() {
            fill_legacy_geometry_counts(build_dir, entry);
        }
    } else {
        // Streaming budgets track expanded CPU bytes, even for archived v2 builds.
        for entry in catalog.geometries.values_mut() {
            let count = u64::from(entry.vertex_count);
            if entry.decoded_bytes
                == count * GEOMETRY_STRIDE_V2 as u64 + u64::from(entry.index_count) * 4
            {
                entry.decoded_bytes += count * 4;
            }
        }
    }
    Ok(catalog)
}

// -----------------------------------------------------------------------------
// Deduplicated CPU cache for geometry, material, and texture artifacts
// -----------------------------------------------------------------------------

/// Read-only accounting snapshot for [`SharedAssetCache`], separating disk and decoded bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SharedAssetCacheStats {
    pub resident_geometry_count: usize,
    pub resident_material_count: usize,
    pub resident_texture_count: usize,
    pub geometry_disk_loads: u64,
    pub geometry_cache_reuses: u64,
    pub geometry_disk_bytes: u64,
    pub geometry_decoded_bytes: u64,
    pub material_disk_loads: u64,
    pub material_cache_reuses: u64,
    pub material_disk_bytes: u64,
    pub texture_disk_loads: u64,
    pub texture_cache_reuses: u64,
    pub texture_source_png_disk_bytes: u64,
    pub texture_artifact_disk_bytes: u64,
    pub texture_decoded_bytes: u64,
}

/// Complete set of deduplicated handles resolved for one logical asset in an [`AssetCatalogManifest`].
#[derive(Debug, Clone)]
pub struct LoadedCatalogAsset {
    pub asset_id: String,
    pub geometry: Arc<LoadedGeometryAsset>,
    pub submesh_materials: Vec<Arc<MaterialAsset>>,
    pub textures: BTreeMap<String, Arc<LoadedTextureAsset>>,
}

/// Content-addressed CPU cache ensuring repeated references to the same geometry, material,
/// or texture hash share one in-memory `Arc` allocation without duplicate reads or billing.
#[derive(Debug, Default)]
pub struct SharedAssetCache {
    geometries: BTreeMap<String, Arc<LoadedGeometryAsset>>,
    materials: BTreeMap<String, Arc<MaterialAsset>>,
    textures: BTreeMap<String, Arc<LoadedTextureAsset>>,
    stats: SharedAssetCacheStats,
}

impl SharedAssetCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn load_geometry(
        &mut self,
        build_dir: &Path,
        geometry_hash: &str,
    ) -> Result<Arc<LoadedGeometryAsset>, ProtocolError> {
        if let Some(existing) = self.geometries.get(geometry_hash) {
            self.stats.geometry_cache_reuses += 1;
            return Ok(Arc::clone(existing));
        }
        let loaded = load_and_validate_geometry_asset(build_dir, geometry_hash)?;
        let disk = loaded.disk_bytes;
        let decoded = loaded.decoded_bytes;
        let arc = Arc::new(loaded);
        self.geometries
            .insert(geometry_hash.to_string(), Arc::clone(&arc));
        self.stats.resident_geometry_count = self.geometries.len();
        self.stats.geometry_disk_loads += 1;
        self.stats.geometry_disk_bytes += disk;
        self.stats.geometry_decoded_bytes += decoded;
        Ok(arc)
    }

    pub fn load_material(
        &mut self,
        build_dir: &Path,
        material_hash: &str,
    ) -> Result<Arc<MaterialAsset>, ProtocolError> {
        if let Some(existing) = self.materials.get(material_hash) {
            self.stats.material_cache_reuses += 1;
            return Ok(Arc::clone(existing));
        }
        let (mat, disk) = load_and_validate_material_asset(build_dir, material_hash)?;
        let arc = Arc::new(mat);
        self.materials
            .insert(material_hash.to_string(), Arc::clone(&arc));
        self.stats.resident_material_count = self.materials.len();
        self.stats.material_disk_loads += 1;
        self.stats.material_disk_bytes += disk;
        Ok(arc)
    }

    pub fn load_texture(
        &mut self,
        build_dir: &Path,
        texture_hash: &str,
    ) -> Result<Arc<LoadedTextureAsset>, ProtocolError> {
        if let Some(existing) = self.textures.get(texture_hash) {
            self.stats.texture_cache_reuses += 1;
            return Ok(Arc::clone(existing));
        }
        let loaded = load_and_validate_texture_asset(build_dir, texture_hash)?;
        let src_png = loaded.source_png_disk_bytes;
        let art_disk = loaded.artifact_disk_bytes();
        let decoded = loaded.decoded_bytes;
        let arc = Arc::new(loaded);
        self.textures
            .insert(texture_hash.to_string(), Arc::clone(&arc));
        self.stats.resident_texture_count = self.textures.len();
        self.stats.texture_disk_loads += 1;
        self.stats.texture_source_png_disk_bytes += src_png;
        self.stats.texture_artifact_disk_bytes += art_disk;
        self.stats.texture_decoded_bytes += decoded;
        Ok(arc)
    }

    /// Resolve an entire logical asset from `catalog`, sharing resident geometry, material,
    /// and texture allocations across calls.
    pub fn load_from_catalog(
        &mut self,
        build_dir: &Path,
        catalog: &AssetCatalogManifest,
        asset_id: &str,
    ) -> Result<LoadedCatalogAsset, ProtocolError> {
        let binding = catalog.assets.get(asset_id).ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "asset '{asset_id}' not declared in asset catalog '{}'",
                    catalog.world_revision
                ),
            )
        })?;
        let geometry = self.load_geometry(build_dir, &binding.geometry_hash)?;
        if binding.submesh_materials.len() != geometry.asset.submeshes.len() {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "asset '{asset_id}' submesh_materials length ({}) does not match geometry submeshes ({})",
                    binding.submesh_materials.len(),
                    geometry.asset.submeshes.len()
                ),
            ));
        }
        let mut submesh_materials = Vec::with_capacity(binding.submesh_materials.len());
        let mut textures = BTreeMap::new();
        for mat_hash in &binding.submesh_materials {
            let mat = self.load_material(build_dir, mat_hash)?;
            for (_slot, tex_binding) in mat.all_texture_bindings() {
                let tex = self.load_texture(build_dir, &tex_binding.texture_hash)?;
                textures.insert(tex_binding.texture_hash.clone(), tex);
            }
            submesh_materials.push(mat);
        }
        Ok(LoadedCatalogAsset {
            asset_id: asset_id.to_string(),
            geometry,
            submesh_materials,
            textures,
        })
    }

    pub fn stats(&self) -> SharedAssetCacheStats {
        self.stats
    }
}
