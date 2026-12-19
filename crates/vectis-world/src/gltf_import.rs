//! Standalone static glTF 2.0 geometry, opaque metallic-roughness material,
//! and external PNG texture importer with strict validation and source-attributed errors.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Cursor;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use vectis_math::{Aabb64, DVec3};
use vectis_protocol::{ErrorCode, ProtocolError};

use crate::format::SharedMeshAsset;
use crate::kdl_parse::sha256_hex;
use crate::residency::compute_shared_mesh_hash;

/// Version of the static glTF importer logic included in geometry hashes and manifests.
pub const GLTF_IMPORTER_VERSION: u32 = 1;

const COMPONENT_BYTE: u32 = 5120;
const COMPONENT_UNSIGNED_BYTE: u32 = 5121;
const COMPONENT_SHORT: u32 = 5122;
const COMPONENT_UNSIGNED_SHORT: u32 = 5123;
const COMPONENT_UNSIGNED_INT: u32 = 5125;
const COMPONENT_FLOAT: u32 = 5126;

const TARGET_ARRAY_BUFFER: u32 = 34962;
const TARGET_ELEMENT_ARRAY_BUFFER: u32 = 34963;

const MODE_TRIANGLES: u32 = 4;

const FILTER_NEAREST: u32 = 9728;
const FILTER_LINEAR: u32 = 9729;
const FILTER_NEAREST_MIPMAP_NEAREST: u32 = 9984;
const FILTER_LINEAR_MIPMAP_NEAREST: u32 = 9985;
const FILTER_NEAREST_MIPMAP_LINEAR: u32 = 9986;
const FILTER_LINEAR_MIPMAP_LINEAR: u32 = 9987;

const WRAP_CLAMP_TO_EDGE: u32 = 33071;
const WRAP_MIRRORED_REPEAT: u32 = 33648;
const WRAP_REPEAT: u32 = 10497;

/// Deterministic import configuration affecting baked geometry identity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GltfImportSettings {
    pub importer_version: u32,
    /// Generate flat geometric face normals when a primitive omits `NORMAL`.
    pub generate_flat_normals: bool,
    /// Apply default scene node hierarchy transforms (`matrix` / TRS) into asset-local space.
    pub bake_node_transforms: bool,
}

impl Default for GltfImportSettings {
    fn default() -> Self {
        Self {
            importer_version: GLTF_IMPORTER_VERSION,
            generate_flat_normals: true,
            bake_node_transforms: true,
        }
    }
}

/// Static vertex emitted by the glTF importer (`position + normal + uv0`, 32 bytes unpacked).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GltfVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv0: [f32; 2],
}

/// Byte stride of one [`GltfVertex`] payload in CPU/GPU buffers (`32` bytes).
pub const GLTF_VERTEX_STRIDE_BYTES: usize = std::mem::size_of::<GltfVertex>();

/// Color space distinction for material factors and texture pixel data.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    Srgb,
    Linear,
}

/// Decoded RGBA8 pixel format encoding color space semantics explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TexturePixelFormat {
    Rgba8UnormSrgb,
    Rgba8UnormLinear,
}

/// Supported glTF material alpha modes (M2 supports opaque metallic-roughness only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    Opaque,
}

/// Texture magnification filter decoded from glTF sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureMagFilter {
    Nearest,
    Linear,
}

/// Texture minification filter decoded from glTF sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureMinFilter {
    Nearest,
    Linear,
    NearestMipmapNearest,
    LinearMipmapNearest,
    NearestMipmapLinear,
    LinearMipmapLinear,
}

/// Texture coordinate wrap mode decoded from glTF sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TextureWrap {
    ClampToEdge,
    MirroredRepeat,
    Repeat,
}

/// Sampling parameters associated with a glTF texture binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TextureSamplerDesc {
    pub mag_filter: TextureMagFilter,
    pub min_filter: TextureMinFilter,
    pub wrap_s: TextureWrap,
    pub wrap_t: TextureWrap,
}

impl Default for TextureSamplerDesc {
    fn default() -> Self {
        Self {
            mag_filter: TextureMagFilter::Linear,
            min_filter: TextureMinFilter::LinearMipmapLinear,
            wrap_s: TextureWrap::Repeat,
            wrap_t: TextureWrap::Repeat,
        }
    }
}

/// Decoded external PNG image keeping compressed disk byte size distinct from RGBA8 decoded bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedPng {
    pub width: u32,
    pub height: u32,
    pub rgba8_pixels: Vec<u8>,
    pub disk_bytes: u64,
    pub decoded_bytes: u64,
    pub source_sha256: String,
}

/// Decoded external PNG texture referenced by one or more glTF materials.
/// Source indices and sampler identify the first reference. Each material
/// keeps its own sampler even when several texture entries use the same PNG.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedGltfTexture {
    pub gltf_texture_index: usize,
    pub gltf_image_index: usize,
    pub uri: String,
    pub resolved_path: PathBuf,
    pub width: u32,
    pub height: u32,
    pub color_space: ColorSpace,
    pub pixel_format: TexturePixelFormat,
    pub sampler: TextureSamplerDesc,
    pub source_png_disk_bytes: u64,
    pub decoded_bytes: u64,
    pub source_sha256: String,
    pub rgba8_pixels: Vec<u8>,
}

/// Reference from an imported material into `ImportedGltfAsset::textures`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedMaterialTextureRef {
    pub imported_texture_index: usize,
    pub uv_set: u32,
    pub color_space: ColorSpace,
    pub sampler: TextureSamplerDesc,
}

/// Validated opaque metallic-roughness material imported from glTF.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedGltfMaterial {
    pub gltf_material_index: Option<usize>,
    pub name: Option<String>,
    pub alpha_mode: AlphaMode,
    pub double_sided: bool,
    pub base_color_factor: [f32; 4],
    pub base_color_factor_color_space: ColorSpace,
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub base_color_texture: Option<ImportedMaterialTextureRef>,
}

impl ImportedGltfMaterial {
    /// Default glTF 2.0 opaque metallic-roughness material used when a primitive omits `material`.
    pub fn default_opaque() -> Self {
        Self {
            gltf_material_index: None,
            name: None,
            alpha_mode: AlphaMode::Opaque,
            double_sided: false,
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            base_color_factor_color_space: ColorSpace::Linear,
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            base_color_texture: None,
        }
    }
}

/// Metadata for a single imported triangle primitive within `ImportedGltfGeometry`.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedPrimitive {
    pub node_index: usize,
    pub mesh_index: usize,
    pub primitive_index: usize,
    pub first_index: u32,
    pub index_count: u32,
    /// Index into `ImportedGltfAsset::materials`.
    pub material_slot: usize,
    pub gltf_material_index: Option<usize>,
    pub had_normals: bool,
    pub had_texcoord0: bool,
    pub reflected_winding: bool,
    pub local_bounds: Aabb64,
}

/// Combined transformed static triangle geometry extracted from a glTF default scene.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedGltfGeometry {
    pub vertices: Vec<GltfVertex>,
    pub indices: Vec<u32>,
    pub primitives: Vec<ImportedPrimitive>,
    pub local_bounds: Aabb64,
}

impl ImportedGltfGeometry {
    pub fn vertex_count(&self) -> usize {
        self.vertices.len()
    }

    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn decoded_vertex_bytes(&self) -> u64 {
        (self.vertices.len() as u64) * (GLTF_VERTEX_STRIDE_BYTES as u64)
    }

    pub fn decoded_index_bytes(&self) -> u64 {
        (self.indices.len() as u64) * (std::mem::size_of::<u32>() as u64)
    }

    pub fn decoded_bytes(&self) -> u64 {
        self.decoded_vertex_bytes() + self.decoded_index_bytes()
    }

    /// Project this geometry into the existing M1/M2 [`SharedMeshAsset`] `[px,py,pz,nx,ny,nz]` layout
    /// so `SharedMeshResidency` and legacy mesh readers remain fully compatible.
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

/// Source dependency (`.gltf`, external `.bin`, external `.png`) recorded by the importer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImportedGltfDependency {
    pub kind: String,
    pub uri: String,
    pub path: PathBuf,
    pub sha256: String,
    pub disk_bytes: u64,
}

/// Complete output of static glTF 2.0 import ready for artifact baking and world bounds computation.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedGltfAsset {
    pub source_gltf: PathBuf,
    pub import_settings: GltfImportSettings,
    pub geometry: ImportedGltfGeometry,
    pub local_bounds: Aabb64,
    pub materials: Vec<ImportedGltfMaterial>,
    pub textures: Vec<ImportedGltfTexture>,
    pub dependencies: Vec<ImportedGltfDependency>,
}

// -----------------------------------------------------------------------------
// Raw glTF 2.0 JSON schema
// -----------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawGltf {
    asset: RawAsset,
    scene: Option<usize>,
    #[serde(default)]
    scenes: Vec<RawScene>,
    #[serde(default)]
    nodes: Vec<RawNode>,
    #[serde(default)]
    meshes: Vec<RawMesh>,
    #[serde(default)]
    buffers: Vec<RawBuffer>,
    #[serde(default)]
    buffer_views: Vec<RawBufferView>,
    #[serde(default)]
    accessors: Vec<RawAccessor>,
    #[serde(default)]
    materials: Vec<RawMaterial>,
    #[serde(default)]
    textures: Vec<RawTexture>,
    #[serde(default)]
    images: Vec<RawImage>,
    #[serde(default)]
    samplers: Vec<RawSampler>,
    #[serde(default)]
    skins: Vec<Value>,
    #[serde(default)]
    animations: Vec<Value>,
    #[serde(default)]
    extensions_used: Vec<String>,
    #[serde(default)]
    extensions_required: Vec<String>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawAsset {
    version: String,
    min_version: Option<String>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawScene {
    #[serde(default)]
    nodes: Vec<usize>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawNode {
    mesh: Option<usize>,
    #[serde(default)]
    children: Vec<usize>,
    matrix: Option<Vec<f64>>,
    translation: Option<Vec<f64>>,
    rotation: Option<Vec<f64>>,
    scale: Option<Vec<f64>>,
    skin: Option<usize>,
    weights: Option<Vec<f64>>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawMesh {
    #[serde(default)]
    primitives: Vec<RawPrimitive>,
    weights: Option<Vec<f64>>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawPrimitive {
    #[serde(default)]
    attributes: BTreeMap<String, usize>,
    indices: Option<usize>,
    material: Option<usize>,
    #[serde(default = "default_triangles_mode")]
    mode: u32,
    #[serde(default)]
    targets: Vec<Value>,
    extensions: Option<BTreeMap<String, Value>>,
}

fn default_triangles_mode() -> u32 {
    MODE_TRIANGLES
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawBuffer {
    uri: Option<String>,
    byte_length: usize,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawBufferView {
    buffer: usize,
    #[serde(default)]
    byte_offset: usize,
    byte_length: usize,
    byte_stride: Option<usize>,
    target: Option<u32>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawAccessor {
    buffer_view: Option<usize>,
    #[serde(default)]
    byte_offset: usize,
    component_type: u32,
    #[serde(default)]
    normalized: bool,
    count: usize,
    #[serde(rename = "type")]
    accessor_type: String,
    sparse: Option<Value>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawMaterial {
    name: Option<String>,
    pbr_metallic_roughness: Option<RawPbrMetallicRoughness>,
    normal_texture: Option<Value>,
    occlusion_texture: Option<Value>,
    emissive_texture: Option<Value>,
    emissive_factor: Option<Vec<f64>>,
    alpha_mode: Option<String>,
    alpha_cutoff: Option<f64>,
    #[serde(default)]
    double_sided: bool,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawPbrMetallicRoughness {
    base_color_factor: Option<Vec<f64>>,
    base_color_texture: Option<RawTextureInfo>,
    metallic_factor: Option<f64>,
    roughness_factor: Option<f64>,
    metallic_roughness_texture: Option<Value>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTextureInfo {
    index: usize,
    #[serde(default)]
    tex_coord: u32,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTexture {
    sampler: Option<usize>,
    source: Option<usize>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawImage {
    uri: Option<String>,
    mime_type: Option<String>,
    buffer_view: Option<usize>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawSampler {
    mag_filter: Option<u32>,
    min_filter: Option<u32>,
    wrap_s: Option<u32>,
    wrap_t: Option<u32>,
    extensions: Option<BTreeMap<String, Value>>,
}

// -----------------------------------------------------------------------------
// Column-major 64-bit 4x4 affine matrix math
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct Mat4d {
    cols: [[f64; 4]; 4],
}

impl Mat4d {
    const IDENTITY: Self = Self {
        cols: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
    };

    fn from_column_major_slice(
        vals: &[f64],
        source: &Path,
        node_idx: usize,
    ) -> Result<Self, ProtocolError> {
        if vals.len() != 16 {
            return Err(gltf_err(
                source,
                format!(
                    "node[{node_idx}].matrix must have 16 elements, got {}",
                    vals.len()
                ),
            ));
        }
        if !vals.iter().all(|v| v.is_finite()) {
            return Err(gltf_err(
                source,
                format!("node[{node_idx}].matrix contains non-finite value"),
            ));
        }
        let cols = [
            [vals[0], vals[1], vals[2], vals[3]],
            [vals[4], vals[5], vals[6], vals[7]],
            [vals[8], vals[9], vals[10], vals[11]],
            [vals[12], vals[13], vals[14], vals[15]],
        ];
        if cols[0][3].abs() > 1e-5
            || cols[1][3].abs() > 1e-5
            || cols[2][3].abs() > 1e-5
            || (cols[3][3] - 1.0).abs() > 1e-5
        {
            return Err(gltf_err(
                source,
                format!(
                    "node[{node_idx}].matrix is projective (non-affine bottom row unsupported)"
                ),
            ));
        }
        Ok(Self { cols })
    }

    fn from_trs(t: [f64; 3], r_xyzw: [f64; 4], s: [f64; 3]) -> Self {
        let [x, y, z, w] = r_xyzw;
        let r00 = 1.0 - 2.0 * (y * y + z * z);
        let r01 = 2.0 * (x * y - z * w);
        let r02 = 2.0 * (x * z + y * w);

        let r10 = 2.0 * (x * y + z * w);
        let r11 = 1.0 - 2.0 * (x * x + z * z);
        let r12 = 2.0 * (y * z - x * w);

        let r20 = 2.0 * (x * z - y * w);
        let r21 = 2.0 * (y * z + x * w);
        let r22 = 1.0 - 2.0 * (x * x + y * y);

        Self {
            cols: [
                [r00 * s[0], r10 * s[0], r20 * s[0], 0.0],
                [r01 * s[1], r11 * s[1], r21 * s[1], 0.0],
                [r02 * s[2], r12 * s[2], r22 * s[2], 0.0],
                [t[0], t[1], t[2], 1.0],
            ],
        }
    }

    fn mul(self, rhs: Self) -> Self {
        let mut out = [[0.0_f64; 4]; 4];
        for (j, out_col) in out.iter_mut().enumerate() {
            for (i, cell) in out_col.iter_mut().enumerate() {
                *cell = self.cols[0][i] * rhs.cols[j][0]
                    + self.cols[1][i] * rhs.cols[j][1]
                    + self.cols[2][i] * rhs.cols[j][2]
                    + self.cols[3][i] * rhs.cols[j][3];
            }
        }
        Self { cols: out }
    }

    fn transform_point(self, p: [f64; 3]) -> [f64; 3] {
        [
            self.cols[0][0] * p[0]
                + self.cols[1][0] * p[1]
                + self.cols[2][0] * p[2]
                + self.cols[3][0],
            self.cols[0][1] * p[0]
                + self.cols[1][1] * p[1]
                + self.cols[2][1] * p[2]
                + self.cols[3][1],
            self.cols[0][2] * p[0]
                + self.cols[1][2] * p[1]
                + self.cols[2][2] * p[2]
                + self.cols[3][2],
        ]
    }

    /// Compute the upper-left 3x3 determinant and the inverse-transpose normal matrix `(A^-1)^T`.
    fn normal_matrix_and_det(self) -> Option<([[f64; 3]; 3], f64)> {
        let c0 = [self.cols[0][0], self.cols[0][1], self.cols[0][2]];
        let c1 = [self.cols[1][0], self.cols[1][1], self.cols[1][2]];
        let c2 = [self.cols[2][0], self.cols[2][1], self.cols[2][2]];

        let cof0 = cross3d(c1, c2);
        let cof1 = cross3d(c2, c0);
        let cof2 = cross3d(c0, c1);

        let det = dot3d(c0, cof0);
        if !det.is_finite() || det.abs() < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        // Columns of (A^-1)^T = cofactor(A) / det(A).
        let n_cols = [
            [cof0[0] * inv_det, cof0[1] * inv_det, cof0[2] * inv_det],
            [cof1[0] * inv_det, cof1[1] * inv_det, cof1[2] * inv_det],
            [cof2[0] * inv_det, cof2[1] * inv_det, cof2[2] * inv_det],
        ];
        Some((n_cols, det))
    }
}

fn dot3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross3d(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub3d(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn transform_vec3_cols(cols: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        cols[0][0] * v[0] + cols[1][0] * v[1] + cols[2][0] * v[2],
        cols[0][1] * v[0] + cols[1][1] * v[1] + cols[2][1] * v[2],
        cols[0][2] * v[0] + cols[1][2] * v[1] + cols[2][2] * v[2],
    ]
}

fn normalize3d(v: [f64; 3]) -> Option<[f64; 3]> {
    let len_sq = dot3d(v, v);
    if !len_sq.is_finite() || len_sq <= 1e-24 {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    Some([v[0] * inv, v[1] * inv, v[2] * inv])
}

fn canon_f32(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn gltf_err(source: &Path, msg: impl Into<String>) -> ProtocolError {
    ProtocolError::new(
        ErrorCode::BakeFailed,
        format!("glTF '{}': {}", source.display(), msg.into()),
    )
}

fn gltf_io_err(source: &Path, msg: impl Into<String>) -> ProtocolError {
    ProtocolError::new(
        ErrorCode::IoError,
        format!("glTF '{}': {}", source.display(), msg.into()),
    )
}

fn reject_extensions(
    source: &Path,
    owner: &str,
    exts: Option<&BTreeMap<String, Value>>,
) -> Result<(), ProtocolError> {
    if let Some(map) = exts {
        if !map.is_empty() {
            let names: Vec<&str> = map.keys().map(String::as_str).collect();
            return Err(gltf_err(
                source,
                format!("unsupported extension(s) on {owner}: {}", names.join(", ")),
            ));
        }
    }
    Ok(())
}

/// Resolve a local relative glTF external resource URI (`.bin` or `.png`) against `base_dir`.
fn resolve_local_relative_uri(
    source_gltf: &Path,
    base_dir: &Path,
    uri: &str,
    label: &str,
) -> Result<PathBuf, ProtocolError> {
    if uri.is_empty() {
        return Err(gltf_err(source_gltf, format!("{label} has empty URI")));
    }
    if uri.contains('\0') {
        return Err(gltf_err(
            source_gltf,
            format!("{label} URI contains NUL byte"),
        ));
    }
    let lower = uri.to_ascii_lowercase();
    if lower.starts_with("data:") {
        return Err(gltf_err(
            source_gltf,
            format!("{label} uses embedded data: URI, which is not supported (use external local files)"),
        ));
    }
    if lower.contains("://") || lower.starts_with("file:") || uri.contains(':') {
        return Err(gltf_err(
            source_gltf,
            format!("{label} URI '{uri}' uses an unsupported scheme or drive prefix"),
        ));
    }
    if uri.starts_with('/') || uri.starts_with('\\') {
        return Err(gltf_err(
            source_gltf,
            format!("{label} URI '{uri}' must be a relative local path"),
        ));
    }
    let rel = Path::new(uri);
    for comp in rel.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => {
                return Err(gltf_err(
                    source_gltf,
                    format!("{label} URI '{uri}' must be a relative local path"),
                ));
            }
            Component::CurDir | Component::ParentDir | Component::Normal(_) => {}
        }
    }
    Ok(base_dir.join(rel))
}

fn validate_png_chunk_framing(bytes: &[u8], source_label: &str) -> Result<(), ProtocolError> {
    const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 8 || bytes[..8] != PNG_SIG {
        return Err(ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("invalid PNG signature in '{source_label}'"),
        ));
    }
    let mut offset = 8usize;
    let mut saw_ihdr = false;
    let mut saw_iend = false;
    while offset < bytes.len() {
        if bytes.len() - offset < 12 {
            return Err(ProtocolError::new(
                ErrorCode::BakeFailed,
                format!("truncated PNG chunk header in '{source_label}' at byte {offset}"),
            ));
        }
        let chunk_len = u32::from_be_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]) as usize;
        let chunk_type = &bytes[offset + 4..offset + 8];
        let total_chunk = 12usize.checked_add(chunk_len).ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::BakeFailed,
                format!("PNG chunk length overflow in '{source_label}'"),
            )
        })?;
        if bytes.len() - offset < total_chunk {
            return Err(ProtocolError::new(
                ErrorCode::BakeFailed,
                format!(
                    "truncated PNG chunk '{}' in '{source_label}' at byte {offset}",
                    String::from_utf8_lossy(chunk_type)
                ),
            ));
        }
        if offset == 8 {
            if chunk_type != b"IHDR" {
                return Err(ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!("PNG '{source_label}' does not start with IHDR chunk"),
                ));
            }
            saw_ihdr = true;
        }
        offset += total_chunk;
        if chunk_type == b"IEND" {
            saw_iend = true;
            break;
        }
    }
    if !saw_ihdr || !saw_iend {
        return Err(ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("incomplete PNG stream (missing IHDR or IEND) in '{source_label}'"),
        ));
    }
    Ok(())
}

/// Strictly decode raw PNG bytes into tightly-packed 8-bit RGBA (`width * height * 4` bytes).
pub fn decode_png_bytes_rgba8(
    png_bytes: &[u8],
    source_label: &str,
) -> Result<DecodedPng, ProtocolError> {
    validate_png_chunk_framing(png_bytes, source_label)?;

    let mut decoder = png::Decoder::new(Cursor::new(png_bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);

    let mut reader = decoder.read_info().map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("failed to decode PNG header '{source_label}': {e}"),
        )
    })?;

    let mut raw_buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut raw_buf).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("failed to decode PNG pixel stream '{source_label}': {e}"),
        )
    })?;
    reader.finish().map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("invalid PNG trailer '{source_label}': {e}"),
        )
    })?;

    if info.width == 0 || info.height == 0 {
        return Err(ProtocolError::new(
            ErrorCode::BakeFailed,
            format!(
                "PNG '{source_label}' has zero dimensions ({}x{})",
                info.width, info.height
            ),
        ));
    }
    if info.bit_depth != png::BitDepth::Eight {
        return Err(ProtocolError::new(
            ErrorCode::BakeFailed,
            format!(
                "PNG '{source_label}' decoded to unsupported bit depth {:?}",
                info.bit_depth
            ),
        ));
    }

    let pixel_count = (info.width as usize)
        .checked_mul(info.height as usize)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::BakeFailed,
                format!("PNG '{source_label}' pixel count overflow"),
            )
        })?;
    let expected_rgba_len = pixel_count.checked_mul(4).ok_or_else(|| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("PNG '{source_label}' RGBA8 byte length overflow"),
        )
    })?;

    let frame = &raw_buf[..info.buffer_size()];
    let rgba8_pixels = match info.color_type {
        png::ColorType::Rgba => {
            if frame.len() != expected_rgba_len {
                return Err(ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!(
                        "PNG '{source_label}' RGBA frame length mismatch: got {}, expected {expected_rgba_len}",
                        frame.len()
                    ),
                ));
            }
            frame.to_vec()
        }
        png::ColorType::Rgb => {
            let expected_rgb = pixel_count.checked_mul(3).ok_or_else(|| {
                ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!("PNG '{source_label}' RGB byte length overflow"),
                )
            })?;
            if frame.len() != expected_rgb {
                return Err(ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!(
                        "PNG '{source_label}' RGB frame length mismatch: got {}, expected {expected_rgb}",
                        frame.len()
                    ),
                ));
            }
            let mut out = Vec::with_capacity(expected_rgba_len);
            for &[r, g, b] in frame.as_chunks::<3>().0 {
                out.extend_from_slice(&[r, g, b, 255]);
            }
            out
        }
        png::ColorType::Grayscale => {
            if frame.len() != pixel_count {
                return Err(ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!(
                        "PNG '{source_label}' grayscale frame length mismatch: got {}, expected {pixel_count}",
                        frame.len()
                    ),
                ));
            }
            let mut out = Vec::with_capacity(expected_rgba_len);
            for &g in frame {
                out.extend_from_slice(&[g, g, g, 255]);
            }
            out
        }
        png::ColorType::GrayscaleAlpha => {
            let expected_ga = pixel_count.checked_mul(2).ok_or_else(|| {
                ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!("PNG '{source_label}' grayscale-alpha length overflow"),
                )
            })?;
            if frame.len() != expected_ga {
                return Err(ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!(
                        "PNG '{source_label}' grayscale-alpha length mismatch: got {}, expected {expected_ga}",
                        frame.len()
                    ),
                ));
            }
            let mut out = Vec::with_capacity(expected_rgba_len);
            for &[g, a] in frame.as_chunks::<2>().0 {
                out.extend_from_slice(&[g, g, g, a]);
            }
            out
        }
        png::ColorType::Indexed => {
            return Err(ProtocolError::new(
                ErrorCode::BakeFailed,
                format!("PNG '{source_label}' remained indexed after expansion"),
            ));
        }
    };

    Ok(DecodedPng {
        width: info.width,
        height: info.height,
        decoded_bytes: rgba8_pixels.len() as u64,
        rgba8_pixels,
        disk_bytes: png_bytes.len() as u64,
        source_sha256: sha256_hex(png_bytes),
    })
}

/// Read and strictly decode an external PNG file into tightly-packed RGBA8 pixels.
pub fn decode_png_rgba8(png_path: &Path) -> Result<DecodedPng, ProtocolError> {
    let bytes = fs::read(png_path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read PNG '{}': {e}", png_path.display()),
        )
    })?;
    let label = png_path.display().to_string();
    decode_png_bytes_rgba8(&bytes, &label)
}

fn component_byte_size(component_type: u32) -> Option<usize> {
    match component_type {
        COMPONENT_BYTE | COMPONENT_UNSIGNED_BYTE => Some(1),
        COMPONENT_SHORT | COMPONENT_UNSIGNED_SHORT => Some(2),
        COMPONENT_UNSIGNED_INT | COMPONENT_FLOAT => Some(4),
        _ => None,
    }
}

fn accessor_component_count(accessor_type: &str) -> Option<usize> {
    match accessor_type {
        "SCALAR" => Some(1),
        "VEC2" => Some(2),
        "VEC3" => Some(3),
        "VEC4" => Some(4),
        "MAT2" => Some(4),
        "MAT3" => Some(9),
        "MAT4" => Some(16),
        _ => None,
    }
}

struct LoadedBuffer {
    uri: String,
    path: PathBuf,
    declared_byte_length: usize,
    bytes: Vec<u8>,
    sha256: String,
}

struct AccessorSlice<'a> {
    bytes: &'a [u8],
    count: usize,
    stride: usize,
    component_type: u32,
    normalized: bool,
}

struct AccessorValidationSpec<'a> {
    acc_idx: usize,
    expected_type: &'a str,
    allowed_components: &'a [u32],
    is_index: bool,
    allow_normalized: bool,
}

struct SceneGeomAccumulator {
    active_ancestors: BTreeSet<usize>,
    visited_nodes: BTreeSet<usize>,
    vertices: Vec<GltfVertex>,
    indices: Vec<u32>,
    primitives: Vec<ImportedPrimitive>,
}

impl SceneGeomAccumulator {
    fn new() -> Self {
        Self {
            active_ancestors: BTreeSet::new(),
            visited_nodes: BTreeSet::new(),
            vertices: Vec::new(),
            indices: Vec::new(),
            primitives: Vec::new(),
        }
    }
}

struct GltfImportContext<'a> {
    source_gltf: &'a Path,
    base_dir: &'a Path,
    raw: &'a RawGltf,
    settings: &'a GltfImportSettings,
    buffers: BTreeMap<usize, LoadedBuffer>,
    /// Decoded pixels are independent of texture slot and sampler choice.
    texture_lookup: BTreeMap<(PathBuf, ColorSpace), usize>,
    imported_textures: Vec<ImportedGltfTexture>,
    /// Map `Option<gltf_material_index>` -> index in `imported_materials`.
    material_lookup: BTreeMap<Option<usize>, usize>,
    imported_materials: Vec<ImportedGltfMaterial>,
    image_dependencies: BTreeMap<PathBuf, ImportedGltfDependency>,
}

impl<'a> GltfImportContext<'a> {
    fn load_buffer(&mut self, buf_idx: usize) -> Result<(), ProtocolError> {
        if self.buffers.contains_key(&buf_idx) {
            return Ok(());
        }
        let raw = self.raw;
        let source_gltf = self.source_gltf;
        let raw_buf = raw.buffers.get(buf_idx).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "buffer[{buf_idx}] out of range (buffers.len = {})",
                    raw.buffers.len()
                ),
            )
        })?;
        reject_extensions(
            source_gltf,
            &format!("buffers[{buf_idx}]"),
            raw_buf.extensions.as_ref(),
        )?;
        if raw_buf.byte_length == 0 {
            return Err(gltf_err(
                source_gltf,
                format!("buffers[{buf_idx}].byteLength must be > 0"),
            ));
        }
        let uri = raw_buf.uri.as_deref().ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "buffers[{buf_idx}] omits `uri` (GLB embedded binary buffers are not supported)"
                ),
            )
        })?;
        let path = resolve_local_relative_uri(
            source_gltf,
            self.base_dir,
            uri,
            &format!("buffers[{buf_idx}]"),
        )?;
        let bytes = fs::read(&path).map_err(|e| {
            gltf_io_err(
                source_gltf,
                format!(
                    "failed to read external buffer '{}' ({}): {e}",
                    uri,
                    path.display()
                ),
            )
        })?;
        if bytes.len() < raw_buf.byte_length {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "truncated buffer '{}' ({}): declared byteLength={}, actual={} bytes",
                    uri,
                    path.display(),
                    raw_buf.byte_length,
                    bytes.len()
                ),
            ));
        }
        let sha256 = sha256_hex(&bytes);
        self.buffers.insert(
            buf_idx,
            LoadedBuffer {
                uri: uri.to_string(),
                path,
                declared_byte_length: raw_buf.byte_length,
                bytes,
                sha256,
            },
        );
        Ok(())
    }

    fn resolve_accessor(
        &mut self,
        spec: &AccessorValidationSpec<'_>,
    ) -> Result<AccessorSlice<'_>, ProtocolError> {
        let raw = self.raw;
        let source_gltf = self.source_gltf;
        let acc_idx = spec.acc_idx;
        let acc = raw.accessors.get(acc_idx).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "accessor[{acc_idx}] out of range (accessors.len = {})",
                    raw.accessors.len()
                ),
            )
        })?;
        reject_extensions(
            source_gltf,
            &format!("accessors[{acc_idx}]"),
            acc.extensions.as_ref(),
        )?;
        if acc.sparse.is_some() {
            return Err(gltf_err(
                source_gltf,
                format!("accessors[{acc_idx}] uses sparse storage, which is not supported"),
            ));
        }
        if acc.count == 0 {
            return Err(gltf_err(
                source_gltf,
                format!("accessors[{acc_idx}].count must be > 0"),
            ));
        }
        if acc.accessor_type != spec.expected_type {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] has type '{}', expected '{}'",
                    acc.accessor_type, spec.expected_type
                ),
            ));
        }
        if !spec.allowed_components.contains(&acc.component_type) {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] has unsupported componentType {} for '{}'",
                    acc.component_type, spec.expected_type
                ),
            ));
        }
        if acc.normalized && !spec.allow_normalized {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] sets normalized=true, which is not allowed for this attribute"
                ),
            ));
        }
        if !acc.normalized && spec.allow_normalized && acc.component_type != COMPONENT_FLOAT {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] integer UV componentType {} must have normalized=true",
                    acc.component_type
                ),
            ));
        }
        if acc.normalized && acc.component_type == COMPONENT_FLOAT {
            return Err(gltf_err(
                source_gltf,
                format!("accessors[{acc_idx}] FLOAT accessor cannot set normalized=true"),
            ));
        }

        let bv_idx = acc.buffer_view.ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] omits bufferView (zero-initialized accessors unsupported)"
                ),
            )
        })?;
        let bv = raw.buffer_views.get(bv_idx).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] references bufferView[{bv_idx}] out of range (bufferViews.len = {})",
                    raw.buffer_views.len()
                ),
            )
        })?;
        reject_extensions(
            source_gltf,
            &format!("bufferViews[{bv_idx}]"),
            bv.extensions.as_ref(),
        )?;
        if bv.byte_length == 0 {
            return Err(gltf_err(
                source_gltf,
                format!("bufferViews[{bv_idx}].byteLength must be > 0"),
            ));
        }

        let comp_size = component_byte_size(acc.component_type).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] unknown componentType {}",
                    acc.component_type
                ),
            )
        })?;
        let comp_count = accessor_component_count(&acc.accessor_type).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!("accessors[{acc_idx}] unknown type '{}'", acc.accessor_type),
            )
        })?;
        let elem_size = comp_size * comp_count;

        if acc.byte_offset % comp_size != 0 {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}].byteOffset ({}) is not aligned to component size ({comp_size})",
                    acc.byte_offset
                ),
            ));
        }
        let total_start = bv.byte_offset.checked_add(acc.byte_offset).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!("accessors[{acc_idx}] offset overflow with bufferView[{bv_idx}]"),
            )
        })?;
        if total_start % comp_size != 0 {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] combined byte offset ({total_start}) is not aligned to component size ({comp_size})"
                ),
            ));
        }

        if spec.is_index {
            if bv.target == Some(TARGET_ARRAY_BUFFER) {
                return Err(gltf_err(
                    source_gltf,
                    format!(
                        "index accessor[{acc_idx}] references ARRAY_BUFFER bufferView[{bv_idx}]"
                    ),
                ));
            }
            if bv.byte_stride.is_some() {
                return Err(gltf_err(
                    source_gltf,
                    format!("index bufferView[{bv_idx}] must not define byteStride"),
                ));
            }
        } else {
            if bv.target == Some(TARGET_ELEMENT_ARRAY_BUFFER) {
                return Err(gltf_err(
                    source_gltf,
                    format!(
                        "vertex attribute accessor[{acc_idx}] references ELEMENT_ARRAY_BUFFER bufferView[{bv_idx}]"
                    ),
                ));
            }
            if let Some(stride) = bv.byte_stride {
                if !(4..=252).contains(&stride) || stride % 4 != 0 {
                    return Err(gltf_err(
                        source_gltf,
                        format!(
                            "bufferViews[{bv_idx}].byteStride ({stride}) must be in 4..=252 and a multiple of 4"
                        ),
                    ));
                }
                if stride < elem_size {
                    return Err(gltf_err(
                        source_gltf,
                        format!(
                            "bufferViews[{bv_idx}].byteStride ({stride}) is smaller than accessor[{acc_idx}] element size ({elem_size})"
                        ),
                    ));
                }
            }
        }

        let stride = bv.byte_stride.unwrap_or(elem_size);
        let acc_end = acc
            .count
            .checked_sub(1)
            .and_then(|last| last.checked_mul(stride))
            .and_then(|span| acc.byte_offset.checked_add(span))
            .and_then(|start| start.checked_add(elem_size))
            .ok_or_else(|| {
                gltf_err(
                    source_gltf,
                    format!("accessors[{acc_idx}] byte span overflow"),
                )
            })?;
        if acc_end > bv.byte_length {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "accessors[{acc_idx}] exceeds bufferView[{bv_idx}] length: needs {acc_end} bytes, bufferView has {} bytes",
                    bv.byte_length
                ),
            ));
        }

        let buf_idx = bv.buffer;
        self.load_buffer(buf_idx)?;
        let loaded = self.buffers.get(&buf_idx).expect("buffer just loaded");
        let bv_end = bv.byte_offset.checked_add(bv.byte_length).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!("bufferViews[{bv_idx}] byte range overflow"),
            )
        })?;
        if bv_end > loaded.declared_byte_length || bv_end > loaded.bytes.len() {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "bufferViews[{bv_idx}] range {}..{} exceeds buffer[{buf_idx}] '{}' length {}",
                    bv.byte_offset, bv_end, loaded.uri, loaded.declared_byte_length
                ),
            ));
        }

        let slice_start = bv.byte_offset + acc.byte_offset;
        let slice_end = bv.byte_offset + acc_end;
        Ok(AccessorSlice {
            bytes: &loaded.bytes[slice_start..slice_end],
            count: acc.count,
            stride,
            component_type: acc.component_type,
            normalized: acc.normalized,
        })
    }

    fn read_vec3_f32(
        &mut self,
        acc_idx: usize,
        attr_name: &str,
    ) -> Result<Vec<[f32; 3]>, ProtocolError> {
        let source_gltf = self.source_gltf;
        let slice = self.resolve_accessor(&AccessorValidationSpec {
            acc_idx,
            expected_type: "VEC3",
            allowed_components: &[COMPONENT_FLOAT],
            is_index: false,
            allow_normalized: false,
        })?;
        let mut out = Vec::with_capacity(slice.count);
        for i in 0..slice.count {
            let off = i * slice.stride;
            let x = f32::from_le_bytes([
                slice.bytes[off],
                slice.bytes[off + 1],
                slice.bytes[off + 2],
                slice.bytes[off + 3],
            ]);
            let y = f32::from_le_bytes([
                slice.bytes[off + 4],
                slice.bytes[off + 5],
                slice.bytes[off + 6],
                slice.bytes[off + 7],
            ]);
            let z = f32::from_le_bytes([
                slice.bytes[off + 8],
                slice.bytes[off + 9],
                slice.bytes[off + 10],
                slice.bytes[off + 11],
            ]);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(gltf_err(
                    source_gltf,
                    format!("{attr_name} accessor[{acc_idx}] vertex {i} contains non-finite float"),
                ));
            }
            out.push([x, y, z]);
        }
        Ok(out)
    }

    fn read_uv0(&mut self, acc_idx: usize) -> Result<Vec<[f32; 2]>, ProtocolError> {
        let source_gltf = self.source_gltf;
        let slice = self.resolve_accessor(&AccessorValidationSpec {
            acc_idx,
            expected_type: "VEC2",
            allowed_components: &[
                COMPONENT_FLOAT,
                COMPONENT_UNSIGNED_BYTE,
                COMPONENT_UNSIGNED_SHORT,
            ],
            is_index: false,
            allow_normalized: true,
        })?;
        let mut out = Vec::with_capacity(slice.count);
        for i in 0..slice.count {
            let off = i * slice.stride;
            let (u, v) = match (slice.component_type, slice.normalized) {
                (COMPONENT_FLOAT, false) => {
                    let u = f32::from_le_bytes([
                        slice.bytes[off],
                        slice.bytes[off + 1],
                        slice.bytes[off + 2],
                        slice.bytes[off + 3],
                    ]);
                    let v = f32::from_le_bytes([
                        slice.bytes[off + 4],
                        slice.bytes[off + 5],
                        slice.bytes[off + 6],
                        slice.bytes[off + 7],
                    ]);
                    if !u.is_finite() || !v.is_finite() {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "TEXCOORD_0 accessor[{acc_idx}] vertex {i} contains non-finite float"
                            ),
                        ));
                    }
                    (u, v)
                }
                (COMPONENT_UNSIGNED_BYTE, true) => {
                    let u = (slice.bytes[off] as f32) / 255.0;
                    let v = (slice.bytes[off + 1] as f32) / 255.0;
                    (u, v)
                }
                (COMPONENT_UNSIGNED_SHORT, true) => {
                    let u = (u16::from_le_bytes([slice.bytes[off], slice.bytes[off + 1]]) as f32)
                        / 65535.0;
                    let v = (u16::from_le_bytes([slice.bytes[off + 2], slice.bytes[off + 3]])
                        as f32)
                        / 65535.0;
                    (u, v)
                }
                _ => {
                    return Err(gltf_err(
                        source_gltf,
                        format!(
                            "TEXCOORD_0 accessor[{acc_idx}] unsupported componentType={}/normalized={}",
                            slice.component_type, slice.normalized
                        ),
                    ));
                }
            };
            out.push([canon_f32(u), canon_f32(v)]);
        }
        Ok(out)
    }

    fn read_indices(
        &mut self,
        acc_idx: usize,
        vertex_count: usize,
    ) -> Result<Vec<u32>, ProtocolError> {
        let source_gltf = self.source_gltf;
        let slice = self.resolve_accessor(&AccessorValidationSpec {
            acc_idx,
            expected_type: "SCALAR",
            allowed_components: &[
                COMPONENT_UNSIGNED_BYTE,
                COMPONENT_UNSIGNED_SHORT,
                COMPONENT_UNSIGNED_INT,
            ],
            is_index: true,
            allow_normalized: false,
        })?;
        if slice.count < 3 || slice.count % 3 != 0 {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "triangle index accessor[{acc_idx}] count ({}) must be a positive multiple of 3",
                    slice.count
                ),
            ));
        }
        let mut out = Vec::with_capacity(slice.count);
        for i in 0..slice.count {
            let off = i * slice.stride;
            let idx = match slice.component_type {
                COMPONENT_UNSIGNED_BYTE => u32::from(slice.bytes[off]),
                COMPONENT_UNSIGNED_SHORT => {
                    u32::from(u16::from_le_bytes([slice.bytes[off], slice.bytes[off + 1]]))
                }
                COMPONENT_UNSIGNED_INT => u32::from_le_bytes([
                    slice.bytes[off],
                    slice.bytes[off + 1],
                    slice.bytes[off + 2],
                    slice.bytes[off + 3],
                ]),
                other => {
                    return Err(gltf_err(
                        source_gltf,
                        format!("index accessor[{acc_idx}] unsupported componentType {other}"),
                    ));
                }
            };
            if (idx as usize) >= vertex_count {
                return Err(gltf_err(
                    source_gltf,
                    format!(
                        "index accessor[{acc_idx}] entry[{i}]={idx} out of bounds for vertex count {vertex_count}"
                    ),
                ));
            }
            out.push(idx);
        }
        Ok(out)
    }

    fn decode_sampler(
        &self,
        sampler_idx: Option<usize>,
    ) -> Result<TextureSamplerDesc, ProtocolError> {
        let Some(idx) = sampler_idx else {
            return Ok(TextureSamplerDesc::default());
        };
        let raw_s = self.raw.samplers.get(idx).ok_or_else(|| {
            gltf_err(
                self.source_gltf,
                format!(
                    "sampler[{idx}] out of range (samplers.len = {})",
                    self.raw.samplers.len()
                ),
            )
        })?;
        reject_extensions(
            self.source_gltf,
            &format!("samplers[{idx}]"),
            raw_s.extensions.as_ref(),
        )?;

        let mag_filter = match raw_s.mag_filter {
            None | Some(FILTER_LINEAR) => TextureMagFilter::Linear,
            Some(FILTER_NEAREST) => TextureMagFilter::Nearest,
            Some(other) => {
                return Err(gltf_err(
                    self.source_gltf,
                    format!("samplers[{idx}] has invalid magFilter {other}"),
                ));
            }
        };
        let min_filter = match raw_s.min_filter {
            None | Some(FILTER_LINEAR_MIPMAP_LINEAR) => TextureMinFilter::LinearMipmapLinear,
            Some(FILTER_NEAREST) => TextureMinFilter::Nearest,
            Some(FILTER_LINEAR) => TextureMinFilter::Linear,
            Some(FILTER_NEAREST_MIPMAP_NEAREST) => TextureMinFilter::NearestMipmapNearest,
            Some(FILTER_LINEAR_MIPMAP_NEAREST) => TextureMinFilter::LinearMipmapNearest,
            Some(FILTER_NEAREST_MIPMAP_LINEAR) => TextureMinFilter::NearestMipmapLinear,
            Some(other) => {
                return Err(gltf_err(
                    self.source_gltf,
                    format!("samplers[{idx}] has invalid minFilter {other}"),
                ));
            }
        };
        let parse_wrap = |val: Option<u32>, axis: &str| -> Result<TextureWrap, ProtocolError> {
            match val {
                None | Some(WRAP_REPEAT) => Ok(TextureWrap::Repeat),
                Some(WRAP_CLAMP_TO_EDGE) => Ok(TextureWrap::ClampToEdge),
                Some(WRAP_MIRRORED_REPEAT) => Ok(TextureWrap::MirroredRepeat),
                Some(other) => Err(gltf_err(
                    self.source_gltf,
                    format!("samplers[{idx}] has invalid {axis} {other}"),
                )),
            }
        };
        let wrap_s = parse_wrap(raw_s.wrap_s, "wrapS")?;
        let wrap_t = parse_wrap(raw_s.wrap_t, "wrapT")?;
        Ok(TextureSamplerDesc {
            mag_filter,
            min_filter,
            wrap_s,
            wrap_t,
        })
    }

    fn resolve_texture(
        &mut self,
        tex_idx: usize,
        color_space: ColorSpace,
    ) -> Result<(usize, TextureSamplerDesc), ProtocolError> {
        let raw = self.raw;
        let source_gltf = self.source_gltf;
        let base_dir = self.base_dir;

        let raw_tex = raw.textures.get(tex_idx).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "textures[{tex_idx}] out of range (textures.len = {})",
                    raw.textures.len()
                ),
            )
        })?;
        reject_extensions(
            source_gltf,
            &format!("textures[{tex_idx}]"),
            raw_tex.extensions.as_ref(),
        )?;
        let sampler = self.decode_sampler(raw_tex.sampler)?;

        let img_idx = raw_tex.source.ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!("textures[{tex_idx}] omits image `source`"),
            )
        })?;
        let raw_img = raw.images.get(img_idx).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "textures[{tex_idx}] references images[{img_idx}] out of range (images.len = {})",
                    raw.images.len()
                ),
            )
        })?;
        reject_extensions(
            source_gltf,
            &format!("images[{img_idx}]"),
            raw_img.extensions.as_ref(),
        )?;
        if raw_img.buffer_view.is_some() {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "images[{img_idx}] uses embedded bufferView image storage, which is not supported (use external PNG)"
                ),
            ));
        }
        if let Some(ref mime) = raw_img.mime_type {
            if mime != "image/png" {
                return Err(gltf_err(
                    source_gltf,
                    format!(
                        "images[{img_idx}] has unsupported mimeType '{mime}' (only 'image/png' is supported)"
                    ),
                ));
            }
        }
        let uri = raw_img.uri.as_deref().ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!("images[{img_idx}] must declare an external PNG `uri`"),
            )
        })?;
        let resolved_path =
            resolve_local_relative_uri(source_gltf, base_dir, uri, &format!("images[{img_idx}]"))?;
        let ext_is_png = resolved_path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("png"));
        if !ext_is_png {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "images[{img_idx}] URI '{uri}' is not a PNG file (only external .png images are supported)"
                ),
            ));
        }

        let key = (resolved_path.clone(), color_space);
        if let Some(&slot) = self.texture_lookup.get(&key) {
            return Ok((slot, sampler));
        }
        let decoded = decode_png_rgba8(&resolved_path).map_err(|e| {
            ProtocolError::new(
                e.code,
                format!(
                    "glTF '{}' images[{img_idx}] ('{uri}'): {}",
                    source_gltf.display(),
                    e.message
                ),
            )
        })?;

        self.image_dependencies
            .entry(resolved_path.clone())
            .or_insert_with(|| ImportedGltfDependency {
                kind: "gltf_image".to_string(),
                uri: uri.to_string(),
                path: resolved_path.clone(),
                sha256: decoded.source_sha256.clone(),
                disk_bytes: decoded.disk_bytes,
            });

        let pixel_format = match color_space {
            ColorSpace::Srgb => TexturePixelFormat::Rgba8UnormSrgb,
            ColorSpace::Linear => TexturePixelFormat::Rgba8UnormLinear,
        };

        let slot = self.imported_textures.len();
        self.imported_textures.push(ImportedGltfTexture {
            gltf_texture_index: tex_idx,
            gltf_image_index: img_idx,
            uri: uri.to_string(),
            resolved_path,
            width: decoded.width,
            height: decoded.height,
            color_space,
            pixel_format,
            sampler,
            source_png_disk_bytes: decoded.disk_bytes,
            decoded_bytes: decoded.decoded_bytes,
            source_sha256: decoded.source_sha256,
            rgba8_pixels: decoded.rgba8_pixels,
        });
        self.texture_lookup.insert(key, slot);
        Ok((slot, sampler))
    }

    fn resolve_material(&mut self, mat_idx: Option<usize>) -> Result<usize, ProtocolError> {
        if let Some(&slot) = self.material_lookup.get(&mat_idx) {
            return Ok(slot);
        }
        let raw = self.raw;
        let source_gltf = self.source_gltf;

        let imported = match mat_idx {
            None => ImportedGltfMaterial::default_opaque(),
            Some(idx) => {
                let raw_mat = raw.materials.get(idx).ok_or_else(|| {
                    gltf_err(
                        source_gltf,
                        format!(
                            "materials[{idx}] out of range (materials.len = {})",
                            raw.materials.len()
                        ),
                    )
                })?;
                reject_extensions(
                    source_gltf,
                    &format!("materials[{idx}]"),
                    raw_mat.extensions.as_ref(),
                )?;
                if raw_mat.normal_texture.is_some() {
                    return Err(gltf_err(
                        source_gltf,
                        format!("materials[{idx}].normalTexture is not supported"),
                    ));
                }
                if raw_mat.occlusion_texture.is_some() {
                    return Err(gltf_err(
                        source_gltf,
                        format!("materials[{idx}].occlusionTexture is not supported"),
                    ));
                }
                if raw_mat.emissive_texture.is_some() {
                    return Err(gltf_err(
                        source_gltf,
                        format!("materials[{idx}].emissiveTexture is not supported"),
                    ));
                }
                if let Some(ref ef) = raw_mat.emissive_factor {
                    if ef.len() != 3 || !ef.iter().all(|v| v.is_finite()) {
                        return Err(gltf_err(
                            source_gltf,
                            format!("materials[{idx}].emissiveFactor must be 3 finite floats"),
                        ));
                    }
                    if ef.iter().any(|&v| v.abs() > 1e-6) {
                        return Err(gltf_err(
                            source_gltf,
                            format!("materials[{idx}] non-zero emissiveFactor is not supported"),
                        ));
                    }
                }
                let alpha_mode = match raw_mat.alpha_mode.as_deref() {
                    None | Some("OPAQUE") => AlphaMode::Opaque,
                    Some(other) => {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "materials[{idx}] alphaMode '{other}' is not supported (only OPAQUE is supported)"
                            ),
                        ));
                    }
                };
                if let Some(cutoff) = raw_mat.alpha_cutoff {
                    if !cutoff.is_finite() {
                        return Err(gltf_err(
                            source_gltf,
                            format!("materials[{idx}].alphaCutoff must be finite"),
                        ));
                    }
                }

                let mut base_color_factor = [1.0_f32, 1.0, 1.0, 1.0];
                let mut metallic_factor = 1.0_f32;
                let mut roughness_factor = 1.0_f32;
                let mut base_color_texture = None;

                if let Some(ref pbr) = raw_mat.pbr_metallic_roughness {
                    reject_extensions(
                        source_gltf,
                        &format!("materials[{idx}].pbrMetallicRoughness"),
                        pbr.extensions.as_ref(),
                    )?;
                    if pbr.metallic_roughness_texture.is_some() {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "materials[{idx}].pbrMetallicRoughness.metallicRoughnessTexture is not supported"
                            ),
                        ));
                    }
                    if let Some(ref bcf) = pbr.base_color_factor {
                        if bcf.len() != 4 {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].baseColorFactor must have 4 elements, got {}",
                                    bcf.len()
                                ),
                            ));
                        }
                        for (c_idx, &val) in bcf.iter().enumerate() {
                            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                                return Err(gltf_err(
                                    source_gltf,
                                    format!(
                                        "materials[{idx}].baseColorFactor[{c_idx}]={val} must be finite and in [0, 1]"
                                    ),
                                ));
                            }
                            base_color_factor[c_idx] = canon_f32(val as f32);
                        }
                    }
                    if let Some(mf) = pbr.metallic_factor {
                        if !mf.is_finite() || !(0.0..=1.0).contains(&mf) {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].metallicFactor={mf} must be finite and in [0, 1]"
                                ),
                            ));
                        }
                        metallic_factor = canon_f32(mf as f32);
                    }
                    if let Some(rf) = pbr.roughness_factor {
                        if !rf.is_finite() || !(0.0..=1.0).contains(&rf) {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].roughnessFactor={rf} must be finite and in [0, 1]"
                                ),
                            ));
                        }
                        roughness_factor = canon_f32(rf as f32);
                    }
                    if let Some(ref tex_info) = pbr.base_color_texture {
                        reject_extensions(
                            source_gltf,
                            &format!("materials[{idx}].pbrMetallicRoughness.baseColorTexture"),
                            tex_info.extensions.as_ref(),
                        )?;
                        if tex_info.tex_coord != 0 {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].baseColorTexture.texCoord={} is not supported (only UV set 0 is supported)",
                                    tex_info.tex_coord
                                ),
                            ));
                        }
                        // Per glTF 2.0 spec, baseColorTexture pixels are sRGB encoded.
                        let (imported_texture_index, sampler) =
                            self.resolve_texture(tex_info.index, ColorSpace::Srgb)?;
                        base_color_texture = Some(ImportedMaterialTextureRef {
                            imported_texture_index,
                            uv_set: 0,
                            color_space: ColorSpace::Srgb,
                            sampler,
                        });
                    }
                }

                ImportedGltfMaterial {
                    gltf_material_index: Some(idx),
                    name: raw_mat.name.clone(),
                    alpha_mode,
                    double_sided: raw_mat.double_sided,
                    base_color_factor,
                    // Per glTF 2.0 spec, baseColorFactor is linear.
                    base_color_factor_color_space: ColorSpace::Linear,
                    metallic_factor,
                    roughness_factor,
                    base_color_texture,
                }
            }
        };

        let slot = self.imported_materials.len();
        self.imported_materials.push(imported);
        self.material_lookup.insert(mat_idx, slot);
        Ok(slot)
    }

    fn compute_node_local_matrix(&self, node_idx: usize) -> Result<Mat4d, ProtocolError> {
        let node = &self.raw.nodes[node_idx];
        let has_trs = node.translation.is_some() || node.rotation.is_some() || node.scale.is_some();
        if node.matrix.is_some() && has_trs {
            return Err(gltf_err(
                self.source_gltf,
                format!("nodes[{node_idx}] cannot specify both `matrix` and TRS properties"),
            ));
        }
        if let Some(ref m) = node.matrix {
            return Mat4d::from_column_major_slice(m, self.source_gltf, node_idx);
        }

        let t = match node.translation {
            None => [0.0, 0.0, 0.0],
            Some(ref v) => {
                if v.len() != 3 || !v.iter().all(|c| c.is_finite()) {
                    return Err(gltf_err(
                        self.source_gltf,
                        format!("nodes[{node_idx}].translation must be 3 finite numbers"),
                    ));
                }
                [v[0], v[1], v[2]]
            }
        };
        let r = match node.rotation {
            None => [0.0, 0.0, 0.0, 1.0],
            Some(ref v) => {
                if v.len() != 4 || !v.iter().all(|c| c.is_finite()) {
                    return Err(gltf_err(
                        self.source_gltf,
                        format!("nodes[{node_idx}].rotation must be a 4-element finite quaternion"),
                    ));
                }
                let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
                if !norm.is_finite() || norm <= 1e-8 {
                    return Err(gltf_err(
                        self.source_gltf,
                        format!("nodes[{node_idx}].rotation quaternion has zero length"),
                    ));
                }
                [v[0] / norm, v[1] / norm, v[2] / norm, v[3] / norm]
            }
        };
        let s = match node.scale {
            None => [1.0, 1.0, 1.0],
            Some(ref v) => {
                if v.len() != 3 || !v.iter().all(|c| c.is_finite()) {
                    return Err(gltf_err(
                        self.source_gltf,
                        format!("nodes[{node_idx}].scale must be 3 finite numbers"),
                    ));
                }
                [v[0], v[1], v[2]]
            }
        };

        Ok(Mat4d::from_trs(t, r, s))
    }

    fn traverse_node(
        &mut self,
        node_idx: usize,
        parent_matrix: Mat4d,
        acc: &mut SceneGeomAccumulator,
    ) -> Result<(), ProtocolError> {
        let raw = self.raw;
        let source_gltf = self.source_gltf;
        if node_idx >= raw.nodes.len() {
            return Err(gltf_err(
                source_gltf,
                format!(
                    "node index {node_idx} out of range (nodes.len = {})",
                    raw.nodes.len()
                ),
            ));
        }
        if !acc.active_ancestors.insert(node_idx) {
            return Err(gltf_err(
                source_gltf,
                format!("cycle detected in node hierarchy at nodes[{node_idx}]"),
            ));
        }
        if !acc.visited_nodes.insert(node_idx) {
            acc.active_ancestors.remove(&node_idx);
            return Err(gltf_err(
                source_gltf,
                format!("nodes[{node_idx}] is referenced by multiple parents or scene roots"),
            ));
        }

        let node = &raw.nodes[node_idx];
        reject_extensions(
            source_gltf,
            &format!("nodes[{node_idx}]"),
            node.extensions.as_ref(),
        )?;
        if node.skin.is_some() {
            return Err(gltf_err(
                source_gltf,
                format!("nodes[{node_idx}] uses skeletal `skin`, which is not supported"),
            ));
        }
        if node.weights.as_ref().is_some_and(|w| !w.is_empty()) {
            return Err(gltf_err(
                source_gltf,
                format!("nodes[{node_idx}] uses morph `weights`, which is not supported"),
            ));
        }

        let local_matrix = self.compute_node_local_matrix(node_idx)?;
        let world_matrix = if self.settings.bake_node_transforms {
            parent_matrix.mul(local_matrix)
        } else {
            Mat4d::IDENTITY
        };

        if let Some(mesh_idx) = node.mesh {
            self.import_mesh_at_node(node_idx, mesh_idx, world_matrix, acc)?;
        }

        for &child_idx in &node.children {
            self.traverse_node(child_idx, world_matrix, acc)?;
        }

        acc.active_ancestors.remove(&node_idx);
        Ok(())
    }

    fn import_mesh_at_node(
        &mut self,
        node_idx: usize,
        mesh_idx: usize,
        world_matrix: Mat4d,
        acc: &mut SceneGeomAccumulator,
    ) -> Result<(), ProtocolError> {
        let raw = self.raw;
        let source_gltf = self.source_gltf;
        let raw_mesh = raw.meshes.get(mesh_idx).ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!(
                    "nodes[{node_idx}] references meshes[{mesh_idx}] out of range (meshes.len = {})",
                    raw.meshes.len()
                ),
            )
        })?;
        reject_extensions(
            source_gltf,
            &format!("meshes[{mesh_idx}]"),
            raw_mesh.extensions.as_ref(),
        )?;
        if raw_mesh.weights.as_ref().is_some_and(|w| !w.is_empty()) {
            return Err(gltf_err(
                source_gltf,
                format!("meshes[{mesh_idx}] uses morph `weights`, which is not supported"),
            ));
        }
        if raw_mesh.primitives.is_empty() {
            return Err(gltf_err(
                source_gltf,
                format!("meshes[{mesh_idx}] has no primitives"),
            ));
        }

        let (normal_matrix, det) = world_matrix.normal_matrix_and_det().ok_or_else(|| {
            gltf_err(
                source_gltf,
                format!("nodes[{node_idx}] has singular/degenerate transform matrix (det ~= 0)"),
            )
        })?;
        let flip_winding = det < 0.0;

        for (prim_idx, prim) in raw_mesh.primitives.iter().enumerate() {
            reject_extensions(
                source_gltf,
                &format!("meshes[{mesh_idx}].primitives[{prim_idx}]"),
                prim.extensions.as_ref(),
            )?;
            if prim.mode != MODE_TRIANGLES {
                return Err(gltf_err(
                    source_gltf,
                    format!(
                        "meshes[{mesh_idx}].primitives[{prim_idx}] mode {} is not supported (only TRIANGLES=4 is supported)",
                        prim.mode
                    ),
                ));
            }
            if !prim.targets.is_empty() {
                return Err(gltf_err(
                    source_gltf,
                    format!(
                        "meshes[{mesh_idx}].primitives[{prim_idx}] morph targets are not supported"
                    ),
                ));
            }

            for attr_key in prim.attributes.keys() {
                match attr_key.as_str() {
                    "POSITION" | "NORMAL" | "TEXCOORD_0" => {}
                    other => {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "meshes[{mesh_idx}].primitives[{prim_idx}] attribute '{other}' is not supported"
                            ),
                        ));
                    }
                }
            }

            let pos_acc = *prim.attributes.get("POSITION").ok_or_else(|| {
                gltf_err(
                    source_gltf,
                    format!(
                        "meshes[{mesh_idx}].primitives[{prim_idx}] missing required POSITION attribute"
                    ),
                )
            })?;
            let positions = self.read_vec3_f32(pos_acc, "POSITION")?;
            let vcount = positions.len();

            let normals = if let Some(&norm_acc) = prim.attributes.get("NORMAL") {
                let n = self.read_vec3_f32(norm_acc, "NORMAL")?;
                if n.len() != vcount {
                    return Err(gltf_err(
                        source_gltf,
                        format!(
                            "meshes[{mesh_idx}].primitives[{prim_idx}] NORMAL count ({}) != POSITION count ({vcount})",
                            n.len()
                        ),
                    ));
                }
                Some(n)
            } else {
                None
            };

            let uvs = if let Some(&uv_acc) = prim.attributes.get("TEXCOORD_0") {
                let u = self.read_uv0(uv_acc)?;
                if u.len() != vcount {
                    return Err(gltf_err(
                        source_gltf,
                        format!(
                            "meshes[{mesh_idx}].primitives[{prim_idx}] TEXCOORD_0 count ({}) != POSITION count ({vcount})",
                            u.len()
                        ),
                    ));
                }
                Some(u)
            } else {
                None
            };

            let indices = if let Some(idx_acc) = prim.indices {
                self.read_indices(idx_acc, vcount)?
            } else {
                if vcount < 3 || vcount % 3 != 0 {
                    return Err(gltf_err(
                        source_gltf,
                        format!(
                            "meshes[{mesh_idx}].primitives[{prim_idx}] non-indexed POSITION count ({vcount}) must be a positive multiple of 3"
                        ),
                    ));
                }
                (0..vcount as u32).collect()
            };

            let material_slot = self.resolve_material(prim.material)?;

            let first_index = u32::try_from(acc.indices.len())
                .map_err(|_| gltf_err(source_gltf, "combined index count exceeded u32::MAX"))?;

            if let Some(ref raw_normals) = normals {
                let base_vertex = u32::try_from(acc.vertices.len()).map_err(|_| {
                    gltf_err(source_gltf, "combined vertex count exceeded u32::MAX")
                })?;
                for (i, (&p_raw, &n_raw)) in positions.iter().zip(raw_normals.iter()).enumerate() {
                    let p_tr = world_matrix.transform_point([
                        f64::from(p_raw[0]),
                        f64::from(p_raw[1]),
                        f64::from(p_raw[2]),
                    ]);
                    let pos = [
                        canon_f32(p_tr[0] as f32),
                        canon_f32(p_tr[1] as f32),
                        canon_f32(p_tr[2] as f32),
                    ];
                    if !pos.iter().all(|c| c.is_finite()) {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "meshes[{mesh_idx}].primitives[{prim_idx}] transformed vertex {i} overflowed f32"
                            ),
                        ));
                    }

                    let n_tr = transform_vec3_cols(
                        normal_matrix,
                        [
                            f64::from(n_raw[0]),
                            f64::from(n_raw[1]),
                            f64::from(n_raw[2]),
                        ],
                    );
                    let n_unit = normalize3d(n_tr).ok_or_else(|| {
                        gltf_err(
                            source_gltf,
                            format!(
                                "meshes[{mesh_idx}].primitives[{prim_idx}] vertex {i} has zero-length NORMAL"
                            ),
                        )
                    })?;
                    let norm = [
                        canon_f32(n_unit[0] as f32),
                        canon_f32(n_unit[1] as f32),
                        canon_f32(n_unit[2] as f32),
                    ];
                    let uv0 = uvs.as_ref().map_or([0.0, 0.0], |u| u[i]);

                    acc.vertices.push(GltfVertex {
                        position: pos,
                        normal: norm,
                        uv0,
                    });
                }

                for tri in indices.as_chunks::<3>().0 {
                    let (a, b, c) = if flip_winding {
                        (tri[0], tri[2], tri[1])
                    } else {
                        (tri[0], tri[1], tri[2])
                    };
                    acc.indices.push(base_vertex + a);
                    acc.indices.push(base_vertex + b);
                    acc.indices.push(base_vertex + c);
                }
            } else if self.settings.generate_flat_normals {
                for tri in indices.as_chunks::<3>().0 {
                    let (ia, ib, ic) = if flip_winding {
                        (tri[0] as usize, tri[2] as usize, tri[1] as usize)
                    } else {
                        (tri[0] as usize, tri[1] as usize, tri[2] as usize)
                    };
                    let pa = world_matrix.transform_point([
                        f64::from(positions[ia][0]),
                        f64::from(positions[ia][1]),
                        f64::from(positions[ia][2]),
                    ]);
                    let pb = world_matrix.transform_point([
                        f64::from(positions[ib][0]),
                        f64::from(positions[ib][1]),
                        f64::from(positions[ib][2]),
                    ]);
                    let pc = world_matrix.transform_point([
                        f64::from(positions[ic][0]),
                        f64::from(positions[ic][1]),
                        f64::from(positions[ic][2]),
                    ]);
                    let face_n = normalize3d(cross3d(sub3d(pb, pa), sub3d(pc, pa)))
                        .unwrap_or([0.0, 1.0, 0.0]);
                    let norm = [
                        canon_f32(face_n[0] as f32),
                        canon_f32(face_n[1] as f32),
                        canon_f32(face_n[2] as f32),
                    ];

                    let base = u32::try_from(acc.vertices.len()).map_err(|_| {
                        gltf_err(source_gltf, "combined vertex count exceeded u32::MAX")
                    })?;
                    for (vi, pt) in [(ia, pa), (ib, pb), (ic, pc)] {
                        let pos = [
                            canon_f32(pt[0] as f32),
                            canon_f32(pt[1] as f32),
                            canon_f32(pt[2] as f32),
                        ];
                        if !pos.iter().all(|c| c.is_finite()) {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "meshes[{mesh_idx}].primitives[{prim_idx}] transformed vertex {vi} overflowed f32"
                                ),
                            ));
                        }
                        let uv0 = uvs.as_ref().map_or([0.0, 0.0], |u| u[vi]);
                        acc.vertices.push(GltfVertex {
                            position: pos,
                            normal: norm,
                            uv0,
                        });
                    }
                    acc.indices.push(base);
                    acc.indices.push(base + 1);
                    acc.indices.push(base + 2);
                }
            } else {
                let base_vertex = u32::try_from(acc.vertices.len()).map_err(|_| {
                    gltf_err(source_gltf, "combined vertex count exceeded u32::MAX")
                })?;
                for (i, &p_raw) in positions.iter().enumerate() {
                    let p_tr = world_matrix.transform_point([
                        f64::from(p_raw[0]),
                        f64::from(p_raw[1]),
                        f64::from(p_raw[2]),
                    ]);
                    let pos = [
                        canon_f32(p_tr[0] as f32),
                        canon_f32(p_tr[1] as f32),
                        canon_f32(p_tr[2] as f32),
                    ];
                    if !pos.iter().all(|c| c.is_finite()) {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "meshes[{mesh_idx}].primitives[{prim_idx}] transformed vertex {i} overflowed f32"
                            ),
                        ));
                    }
                    let uv0 = uvs.as_ref().map_or([0.0, 0.0], |u| u[i]);
                    acc.vertices.push(GltfVertex {
                        position: pos,
                        normal: [0.0, 1.0, 0.0],
                        uv0,
                    });
                }
                for tri in indices.as_chunks::<3>().0 {
                    let (a, b, c) = if flip_winding {
                        (tri[0], tri[2], tri[1])
                    } else {
                        (tri[0], tri[1], tri[2])
                    };
                    acc.indices.push(base_vertex + a);
                    acc.indices.push(base_vertex + b);
                    acc.indices.push(base_vertex + c);
                }
            }

            // An indexed primitive may reference only a subset of its accessor.
            // Bounds must describe the actual triangles for both normal paths.
            let mut prim_bounds = None;
            for &index in &acc.indices[first_index as usize..] {
                expand_bounds(&mut prim_bounds, acc.vertices[index as usize].position);
            }
            let local_bounds = prim_bounds.ok_or_else(|| {
                gltf_err(
                    source_gltf,
                    format!("meshes[{mesh_idx}].primitives[{prim_idx}] emitted zero vertices"),
                )
            })?;
            let index_count = u32::try_from(indices.len())
                .map_err(|_| gltf_err(source_gltf, "primitive index count exceeded u32::MAX"))?;

            acc.primitives.push(ImportedPrimitive {
                node_index: node_idx,
                mesh_index: mesh_idx,
                primitive_index: prim_idx,
                first_index,
                index_count,
                material_slot,
                gltf_material_index: prim.material,
                had_normals: normals.is_some(),
                had_texcoord0: uvs.is_some(),
                reflected_winding: flip_winding,
                local_bounds,
            });
        }
        Ok(())
    }
}

fn expand_bounds(bounds: &mut Option<Aabb64>, pos: [f32; 3]) {
    let p = DVec3::new(f64::from(pos[0]), f64::from(pos[1]), f64::from(pos[2]));
    match bounds {
        None => {
            *bounds = Some(Aabb64 { min: p, max: p });
        }
        Some(b) => {
            b.min.x = b.min.x.min(p.x);
            b.min.y = b.min.y.min(p.y);
            b.min.z = b.min.z.min(p.z);
            b.max.x = b.max.x.max(p.x);
            b.max.y = b.max.y.max(p.y);
            b.max.z = b.max.z.max(p.z);
        }
    }
}

fn merge_bounds(a: Aabb64, b: Aabb64) -> Aabb64 {
    Aabb64 {
        min: DVec3::new(
            a.min.x.min(b.min.x),
            a.min.y.min(b.min.y),
            a.min.z.min(b.min.z),
        ),
        max: DVec3::new(
            a.max.x.max(b.max.x),
            a.max.y.max(b.max.y),
            a.max.z.max(b.max.z),
        ),
    }
}

/// Import a local static glTF 2.0 (`.gltf` + external `.bin` + optional external `.png`)
/// using default [`GltfImportSettings`].
pub fn import_gltf_static(gltf_path: &Path) -> Result<ImportedGltfAsset, ProtocolError> {
    import_gltf_static_with_settings(gltf_path, &GltfImportSettings::default())
}

/// Import a local static glTF 2.0 (`.gltf` + external `.bin` + optional external `.png`)
/// with explicit [`GltfImportSettings`].
pub fn import_gltf_static_with_settings(
    gltf_path: &Path,
    settings: &GltfImportSettings,
) -> Result<ImportedGltfAsset, ProtocolError> {
    let raw_bytes = fs::read(gltf_path)
        .map_err(|e| gltf_io_err(gltf_path, format!("failed to read glTF file: {e}")))?;
    let gltf_sha256 = sha256_hex(&raw_bytes);
    let gltf_disk_bytes = raw_bytes.len() as u64;

    let raw: RawGltf = serde_json::from_slice(&raw_bytes)
        .map_err(|e| gltf_err(gltf_path, format!("invalid glTF JSON: {e}")))?;

    if raw.asset.version != "2.0" {
        return Err(gltf_err(
            gltf_path,
            format!(
                "unsupported glTF asset.version '{}' (expected '2.0')",
                raw.asset.version
            ),
        ));
    }
    if let Some(ref min_ver) = raw.asset.min_version {
        if min_ver != "2.0" {
            return Err(gltf_err(
                gltf_path,
                format!("unsupported glTF asset.minVersion '{min_ver}' (expected '2.0')"),
            ));
        }
    }
    reject_extensions(gltf_path, "asset", raw.asset.extensions.as_ref())?;
    reject_extensions(gltf_path, "root", raw.extensions.as_ref())?;
    if !raw.extensions_required.is_empty() {
        return Err(gltf_err(
            gltf_path,
            format!(
                "unsupported extensionsRequired: {}",
                raw.extensions_required.join(", ")
            ),
        ));
    }
    if !raw.extensions_used.is_empty() {
        return Err(gltf_err(
            gltf_path,
            format!(
                "unsupported extensionsUsed: {}",
                raw.extensions_used.join(", ")
            ),
        ));
    }
    if !raw.skins.is_empty() {
        return Err(gltf_err(
            gltf_path,
            "glTF `skins` are not supported by the static geometry importer",
        ));
    }
    if !raw.animations.is_empty() {
        return Err(gltf_err(
            gltf_path,
            "glTF `animations` are not supported by the static geometry importer",
        ));
    }

    let scene_idx = match raw.scene {
        Some(idx) => {
            if idx >= raw.scenes.len() {
                return Err(gltf_err(
                    gltf_path,
                    format!(
                        "default scene index {idx} out of range (scenes.len = {})",
                        raw.scenes.len()
                    ),
                ));
            }
            idx
        }
        None => match raw.scenes.len() {
            0 => {
                return Err(gltf_err(gltf_path, "glTF contains no scenes to import"));
            }
            1 => 0,
            n => {
                return Err(gltf_err(
                    gltf_path,
                    format!("glTF defines {n} scenes without a default `scene` index"),
                ));
            }
        },
    };
    let scene = &raw.scenes[scene_idx];
    reject_extensions(
        gltf_path,
        &format!("scenes[{scene_idx}]"),
        scene.extensions.as_ref(),
    )?;
    if scene.nodes.is_empty() {
        return Err(gltf_err(
            gltf_path,
            format!("default scenes[{scene_idx}] contains no root nodes"),
        ));
    }

    let base_dir = gltf_path.parent().unwrap_or_else(|| Path::new("."));
    let mut ctx = GltfImportContext {
        source_gltf: gltf_path,
        base_dir,
        raw: &raw,
        settings,
        buffers: BTreeMap::new(),
        texture_lookup: BTreeMap::new(),
        imported_textures: Vec::new(),
        material_lookup: BTreeMap::new(),
        imported_materials: Vec::new(),
        image_dependencies: BTreeMap::new(),
    };

    let mut acc = SceneGeomAccumulator::new();

    for &root_node in &scene.nodes {
        ctx.traverse_node(root_node, Mat4d::IDENTITY, &mut acc)?;
    }

    if acc.primitives.is_empty() || acc.vertices.is_empty() || acc.indices.is_empty() {
        return Err(gltf_err(
            gltf_path,
            format!("default scenes[{scene_idx}] produced no triangle geometry"),
        ));
    }

    let mut local_bounds = acc.primitives[0].local_bounds;
    for prim in acc.primitives.iter().skip(1) {
        local_bounds = merge_bounds(local_bounds, prim.local_bounds);
    }

    let mut dependencies = vec![ImportedGltfDependency {
        kind: "gltf".to_string(),
        uri: gltf_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("asset.gltf")
            .to_string(),
        path: gltf_path.to_path_buf(),
        sha256: gltf_sha256,
        disk_bytes: gltf_disk_bytes,
    }];

    let mut seen_buf_paths = BTreeSet::new();
    for buf in ctx.buffers.values() {
        if seen_buf_paths.insert(buf.path.clone()) {
            dependencies.push(ImportedGltfDependency {
                kind: "gltf_buffer".to_string(),
                uri: buf.uri.clone(),
                path: buf.path.clone(),
                sha256: buf.sha256.clone(),
                disk_bytes: buf.bytes.len() as u64,
            });
        }
    }
    for img_dep in ctx.image_dependencies.into_values() {
        dependencies.push(img_dep);
    }
    dependencies.sort_by(|a, b| (&a.kind, &a.uri, &a.path).cmp(&(&b.kind, &b.uri, &b.path)));

    let geometry = ImportedGltfGeometry {
        vertices: acc.vertices,
        indices: acc.indices,
        primitives: acc.primitives,
        local_bounds,
    };

    Ok(ImportedGltfAsset {
        source_gltf: gltf_path.to_path_buf(),
        import_settings: settings.clone(),
        geometry,
        local_bounds,
        materials: ctx.imported_materials,
        textures: ctx.imported_textures,
        dependencies,
    })
}
