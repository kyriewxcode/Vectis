//! Standalone static glTF 2.0 geometry, metallic-roughness material,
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
pub const GLTF_IMPORTER_VERSION: u32 = 2;

const SUPPORTED_GLTF_EXTENSIONS: &[&str] = &["KHR_materials_emissive_strength"];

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

/// Static vertex emitted by the glTF importer.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GltfVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    /// Unit tangent `xyz` orthogonal to `normal`, with handedness `w in {-1.0, +1.0}`
    /// such that `B = cross(N, T.xyz) * T.w` aligns with OpenGL `+Y` (`-dP/dv`).
    pub tangent: [f32; 4],
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    /// Linear RGBA8 UNORM multiplier from COLOR_0. Older JSON assets omit it.
    #[serde(default = "white_vertex_color")]
    pub color: [u8; 4],
}

fn white_vertex_color() -> [u8; 4] {
    [255; 4]
}

/// Byte stride of one decoded [`GltfVertex`] in memory.
pub const GLTF_VERTEX_STRIDE_BYTES: usize = std::mem::size_of::<GltfVertex>();

const _: () = assert!(GLTF_VERTEX_STRIDE_BYTES == 60);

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

/// Supported glTF material alpha modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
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

/// Validated PBR metallic-roughness material imported from glTF 2.0.
#[derive(Debug, Clone, PartialEq)]
pub struct ImportedGltfMaterial {
    pub gltf_material_index: Option<usize>,
    pub name: Option<String>,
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
    pub base_color_texture: Option<ImportedMaterialTextureRef>,
    pub metallic_roughness_texture: Option<ImportedMaterialTextureRef>,
    pub normal_texture: Option<ImportedMaterialTextureRef>,
    pub occlusion_texture: Option<ImportedMaterialTextureRef>,
    pub emissive_texture: Option<ImportedMaterialTextureRef>,
}

impl ImportedGltfMaterial {
    /// Default glTF 2.0 opaque metallic-roughness material used when a primitive omits `material`.
    pub fn default_opaque() -> Self {
        Self {
            gltf_material_index: None,
            name: None,
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            base_color_factor_color_space: ColorSpace::Linear,
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            emissive_factor: [0.0, 0.0, 0.0],
            emissive_strength: 1.0,
            base_color_texture: None,
            metallic_roughness_texture: None,
            normal_texture: None,
            occlusion_texture: None,
            emissive_texture: None,
        }
    }

    /// Iterate all active texture slot bindings as `(slot_name, gltf_json_path, ref)`.
    pub fn texture_slots(&self) -> Vec<(&'static str, &'static str, &ImportedMaterialTextureRef)> {
        let mut out = Vec::with_capacity(5);
        if let Some(ref r) = self.base_color_texture {
            out.push((
                "baseColorTexture",
                "pbrMetallicRoughness.baseColorTexture",
                r,
            ));
        }
        if let Some(ref r) = self.metallic_roughness_texture {
            out.push((
                "metallicRoughnessTexture",
                "pbrMetallicRoughness.metallicRoughnessTexture",
                r,
            ));
        }
        if let Some(ref r) = self.normal_texture {
            out.push(("normalTexture", "normalTexture", r));
        }
        if let Some(ref r) = self.occlusion_texture {
            out.push(("occlusionTexture", "occlusionTexture", r));
        }
        if let Some(ref r) = self.emissive_texture {
            out.push(("emissiveTexture", "emissiveTexture", r));
        }
        out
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
    pub had_tangents: bool,
    pub had_texcoord0: bool,
    pub had_texcoord1: bool,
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
    normal_texture: Option<RawNormalTextureInfo>,
    occlusion_texture: Option<RawOcclusionTextureInfo>,
    emissive_texture: Option<RawTextureInfo>,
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
    metallic_roughness_texture: Option<RawTextureInfo>,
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
struct RawNormalTextureInfo {
    index: usize,
    #[serde(default)]
    tex_coord: u32,
    scale: Option<f64>,
    extensions: Option<BTreeMap<String, Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawOcclusionTextureInfo {
    index: usize,
    #[serde(default)]
    tex_coord: u32,
    strength: Option<f64>,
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

    /// Extract the upper-left 3x3 linear transform columns (for transforming tangents).
    fn linear_3x3(self) -> [[f64; 3]; 3] {
        [
            [self.cols[0][0], self.cols[0][1], self.cols[0][2]],
            [self.cols[1][0], self.cols[1][1], self.cols[1][2]],
            [self.cols[2][0], self.cols[2][1], self.cols[2][2]],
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

/// Deterministic finite unit tangent strictly orthogonal to unit normal `n`, with `w = +1.0`.
fn fallback_orthogonal_tangent(n: [f64; 3]) -> [f32; 4] {
    let helper = if n[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    let t = normalize3d(cross3d(helper, n))
        .or_else(|| normalize3d(cross3d([0.0, 0.0, 1.0], n)))
        .unwrap_or([1.0, 0.0, 0.0]);
    [
        canon_f32(t[0] as f32),
        canon_f32(t[1] as f32),
        canon_f32(t[2] as f32),
        1.0,
    ]
}

/// Transform an explicit glTF `TANGENT` by the upper-3x3 linear matrix, Gram-Schmidt
/// orthogonalize against transformed unit normal `n_unit`, normalize, and flip `w`
/// when `det(linear) < 0`.
fn transform_explicit_tangent(
    linear_matrix: [[f64; 3]; 3],
    det: f64,
    n_unit: [f64; 3],
    raw_t: [f32; 4],
) -> [f32; 4] {
    let t_tr = transform_vec3_cols(
        linear_matrix,
        [
            f64::from(raw_t[0]),
            f64::from(raw_t[1]),
            f64::from(raw_t[2]),
        ],
    );
    let dot_nt = dot3d(n_unit, t_tr);
    let t_ortho = [
        t_tr[0] - n_unit[0] * dot_nt,
        t_tr[1] - n_unit[1] * dot_nt,
        t_tr[2] - n_unit[2] * dot_nt,
    ];
    let w_sign = if raw_t[3] < 0.0 { -1.0_f32 } else { 1.0_f32 };
    let final_w = if det < 0.0 { -w_sign } else { w_sign };
    if let Some(t_unit) = normalize3d(t_ortho) {
        [
            canon_f32(t_unit[0] as f32),
            canon_f32(t_unit[1] as f32),
            canon_f32(t_unit[2] as f32),
            canon_f32(final_w),
        ]
    } else {
        let mut fb = fallback_orthogonal_tangent(n_unit);
        fb[3] = canon_f32(final_w);
        fb
    }
}

fn finalize_tangent_against_normal(acc_t: [f64; 3], n: [f64; 3], w: f32) -> [f32; 4] {
    let dot_nt = dot3d(n, acc_t);
    let ortho = [
        acc_t[0] - n[0] * dot_nt,
        acc_t[1] - n[1] * dot_nt,
        acc_t[2] - n[2] * dot_nt,
    ];
    if let Some(u) = normalize3d(ortho) {
        [
            canon_f32(u[0] as f32),
            canon_f32(u[1] as f32),
            canon_f32(u[2] as f32),
            canon_f32(w),
        ]
    } else {
        let mut fb = fallback_orthogonal_tangent(n);
        fb[3] = canon_f32(w);
        fb
    }
}

/// Generate orthogonal unit tangents and handedness `w in {-1.0, +1.0}` for a primitive whose
/// source omitted `TANGENT`, using the UV channel referenced by `normalTexture` (default UV0).
///
/// - Preserves mirrored-UV seams by splitting any shared vertex touched by both `+1` and `-1`
///   handedness triangles (never averaging opposing handedness across a seam).
/// - Emits a deterministic finite unit orthogonal tangent fallback on degenerate / zero-area UV
///   triangles or when the primitive has no UVs.
fn generate_tangents_with_seam_split(
    verts: &mut Vec<GltfVertex>,
    local_indices: &mut [u32],
    normal_uv_set: u32,
    has_normal_uv: bool,
) {
    let orig_vcount = verts.len();
    if !has_normal_uv || local_indices.len() < 3 {
        for v in verts.iter_mut() {
            let n = [
                f64::from(v.normal[0]),
                f64::from(v.normal[1]),
                f64::from(v.normal[2]),
            ];
            v.tangent = fallback_orthogonal_tangent(n);
        }
        return;
    }

    let get_uv = |v: &GltfVertex| -> [f64; 2] {
        let uv = if normal_uv_set == 1 { v.uv1 } else { v.uv0 };
        [f64::from(uv[0]), f64::from(uv[1])]
    };

    let mut pos_t = vec![[0.0_f64; 3]; orig_vcount];
    let mut pos_cnt = vec![0u32; orig_vcount];
    let mut neg_t = vec![[0.0_f64; 3]; orig_vcount];
    let mut neg_cnt = vec![0u32; orig_vcount];

    let tri_count = local_indices.len() / 3;
    let mut tri_corner_neg = vec![[false; 3]; tri_count];

    for (tri_i, tri) in local_indices.as_chunks::<3>().0.iter().enumerate() {
        let i0 = tri[0] as usize;
        let i1 = tri[1] as usize;
        let i2 = tri[2] as usize;
        let p0 = [
            f64::from(verts[i0].position[0]),
            f64::from(verts[i0].position[1]),
            f64::from(verts[i0].position[2]),
        ];
        let p1 = [
            f64::from(verts[i1].position[0]),
            f64::from(verts[i1].position[1]),
            f64::from(verts[i1].position[2]),
        ];
        let p2 = [
            f64::from(verts[i2].position[0]),
            f64::from(verts[i2].position[1]),
            f64::from(verts[i2].position[2]),
        ];
        let uv0 = get_uv(&verts[i0]);
        let uv1 = get_uv(&verts[i1]);
        let uv2 = get_uv(&verts[i2]);

        let e1 = sub3d(p1, p0);
        let e2 = sub3d(p2, p0);
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1 * dv2 - du2 * dv1;
        if !det.is_finite() || det.abs() <= 1e-12 {
            continue;
        }
        let inv_det = 1.0 / det;
        // +dP/du (OpenGL +X right)
        let tri_t_raw = [
            (dv2 * e1[0] - dv1 * e2[0]) * inv_det,
            (dv2 * e1[1] - dv1 * e2[1]) * inv_det,
            (dv2 * e1[2] - dv1 * e2[2]) * inv_det,
        ];
        // -dP/dv (OpenGL +Y up, matching glTF 2.0 / MikkTSpace B = cross(N, T) * w)
        let tri_b_raw = [
            (du2 * e1[0] - du1 * e2[0]) * inv_det,
            (du2 * e1[1] - du1 * e2[1]) * inv_det,
            (du2 * e1[2] - du1 * e2[2]) * inv_det,
        ];
        let geom_cross = cross3d(e1, e2);
        let area2 = dot3d(geom_cross, geom_cross).sqrt();
        let weight = if area2.is_finite() && area2 > 1e-12 {
            area2
        } else {
            1.0
        };

        for (k, &vi) in [i0, i1, i2].iter().enumerate() {
            let n = [
                f64::from(verts[vi].normal[0]),
                f64::from(verts[vi].normal[1]),
                f64::from(verts[vi].normal[2]),
            ];
            let dot_nt = dot3d(n, tri_t_raw);
            let t_ortho = [
                tri_t_raw[0] - n[0] * dot_nt,
                tri_t_raw[1] - n[1] * dot_nt,
                tri_t_raw[2] - n[2] * dot_nt,
            ];
            let Some(t_unit) = normalize3d(t_ortho) else {
                continue;
            };
            let w_is_neg = dot3d(cross3d(n, t_unit), tri_b_raw) < 0.0;
            tri_corner_neg[tri_i][k] = w_is_neg;
            if w_is_neg {
                neg_t[vi][0] += t_unit[0] * weight;
                neg_t[vi][1] += t_unit[1] * weight;
                neg_t[vi][2] += t_unit[2] * weight;
                neg_cnt[vi] += 1;
            } else {
                pos_t[vi][0] += t_unit[0] * weight;
                pos_t[vi][1] += t_unit[1] * weight;
                pos_t[vi][2] += t_unit[2] * weight;
                pos_cnt[vi] += 1;
            }
        }
    }

    let mut split_neg_idx: Vec<Option<u32>> = vec![None; orig_vcount];
    for vi in 0..orig_vcount {
        let n = [
            f64::from(verts[vi].normal[0]),
            f64::from(verts[vi].normal[1]),
            f64::from(verts[vi].normal[2]),
        ];
        match (pos_cnt[vi] > 0, neg_cnt[vi] > 0) {
            (true, false) => {
                verts[vi].tangent = finalize_tangent_against_normal(pos_t[vi], n, 1.0);
            }
            (false, true) => {
                verts[vi].tangent = finalize_tangent_against_normal(neg_t[vi], n, -1.0);
            }
            (false, false) => {
                verts[vi].tangent = fallback_orthogonal_tangent(n);
            }
            (true, true) => {
                // Mirrored-UV seam on a shared vertex: preserve +1 on original vertex and
                // split a dedicated -1 vertex so opposing handedness is never averaged.
                verts[vi].tangent = finalize_tangent_against_normal(pos_t[vi], n, 1.0);
                let mut v_neg = verts[vi];
                v_neg.tangent = finalize_tangent_against_normal(neg_t[vi], n, -1.0);
                let new_idx = verts.len() as u32;
                verts.push(v_neg);
                split_neg_idx[vi] = Some(new_idx);
            }
        }
    }

    for (tri_i, flags) in tri_corner_neg.iter().enumerate() {
        for (k, &is_neg) in flags.iter().enumerate() {
            if is_neg {
                let old_vi = local_indices[tri_i * 3 + k] as usize;
                if let Some(new_idx) = split_neg_idx[old_vi] {
                    local_indices[tri_i * 3 + k] = new_idx;
                }
            }
        }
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
            let paths: Vec<String> = map
                .keys()
                .map(|name| format!("{owner}.extensions.{name}"))
                .collect();
            return Err(gltf_err(
                source,
                format!("unsupported extension(s): {}", paths.join(", ")),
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

const PNG_PIXEL_CACHE_BUDGET_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone)]
struct CachedPngEntry {
    width: u32,
    height: u32,
    disk_bytes: u64,
    decoded_bytes: u64,
    source_sha256: String,
    rgba8_pixels: Option<Vec<u8>>,
}

/// Parsed and validated glTF 2.0 document with lazily cached external `.bin` buffers
/// and decoded `.png` images.
///
/// Reusing a single `ParsedGltfFile` across multiple [`import_gltf_mesh_local`] calls
/// (from `#mesh=<idx>` asset references in KDL) shares one JSON parse, one `.bin` read,
/// and deduplicated PNG decoding across all referenced meshes.
pub struct ParsedGltfFile {
    source_gltf: PathBuf,
    base_dir: PathBuf,
    gltf_sha256: String,
    gltf_disk_bytes: u64,
    raw: RawGltf,
    buffers: BTreeMap<usize, LoadedBuffer>,
    png_cache: BTreeMap<PathBuf, CachedPngEntry>,
    cached_png_pixel_bytes: u64,
    png_decode_calls: usize,
}

impl ParsedGltfFile {
    /// Read, parse, and validate the root glTF 2.0 JSON document without loading
    /// external buffers or decoding images until referenced by an import call.
    pub fn open(gltf_path: &Path) -> Result<Self, ProtocolError> {
        let raw_bytes = fs::read(gltf_path)
            .map_err(|e| gltf_io_err(gltf_path, format!("failed to read glTF file: {e}")))?;
        let gltf_sha256 = sha256_hex(&raw_bytes);
        let gltf_disk_bytes = raw_bytes.len() as u64;

        let raw: RawGltf = serde_json::from_slice(&raw_bytes)
            .map_err(|e| gltf_err(gltf_path, format!("invalid glTF JSON: {e}")))?;

        validate_raw_gltf_root(gltf_path, &raw)?;

        let base_dir = gltf_path
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        Ok(Self {
            source_gltf: gltf_path.to_path_buf(),
            base_dir,
            gltf_sha256,
            gltf_disk_bytes,
            raw,
            buffers: BTreeMap::new(),
            png_cache: BTreeMap::new(),
            cached_png_pixel_bytes: 0,
            png_decode_calls: 0,
        })
    }

    pub fn source_gltf(&self) -> &Path {
        &self.source_gltf
    }

    pub fn mesh_count(&self) -> usize {
        self.raw.meshes.len()
    }

    pub fn cached_buffer_count(&self) -> usize {
        self.buffers.len()
    }

    pub fn cached_png_count(&self) -> usize {
        self.png_cache.len()
    }

    pub fn png_decode_calls(&self) -> usize {
        self.png_decode_calls
    }

    /// Import the entire flattened default scene (identical to V0.4 `import_gltf_static_with_settings`).
    pub fn import_default_scene(
        &mut self,
        settings: &GltfImportSettings,
    ) -> Result<ImportedGltfAsset, ProtocolError> {
        self.import_default_scene_inner(settings, true, None)
    }

    /// Import the default scene while skipping pixel payloads for textures already captured in
    /// `skip_pixels_for` (used by `vectis-baker` to bound peak RAM on multi-GiB texture sets).
    pub fn import_default_scene_skipping_pixels(
        &mut self,
        settings: &GltfImportSettings,
        skip_pixels_for: &BTreeSet<(PathBuf, ColorSpace)>,
    ) -> Result<ImportedGltfAsset, ProtocolError> {
        self.import_default_scene_inner(settings, true, Some(skip_pixels_for))
    }

    /// Validate default scene geometry, materials, and referenced PNGs (decoding each unique
    /// PNG at most once without retaining decoded pixel buffers) and return local bounds.
    pub fn validate_default_scene_bounds(
        &mut self,
        settings: &GltfImportSettings,
    ) -> Result<Aabb64, ProtocolError> {
        let imported = self.import_default_scene_inner(settings, false, None)?;
        Ok(imported.local_bounds)
    }

    /// Import only `meshes[mesh_index]` in mesh-local space (`Mat4d::IDENTITY`) along with
    /// only the materials, textures, and source dependencies referenced by that mesh.
    pub fn import_mesh_local(
        &mut self,
        mesh_index: usize,
        settings: &GltfImportSettings,
    ) -> Result<ImportedGltfAsset, ProtocolError> {
        self.import_mesh_local_inner(mesh_index, settings, true, None)
    }

    /// Import only `meshes[mesh_index]` in local space while skipping decoded pixel payloads
    /// for `(resolved_path, color_space)` entries already captured by the caller.
    pub fn import_mesh_local_skipping_pixels(
        &mut self,
        mesh_index: usize,
        settings: &GltfImportSettings,
        skip_pixels_for: &BTreeSet<(PathBuf, ColorSpace)>,
    ) -> Result<ImportedGltfAsset, ProtocolError> {
        self.import_mesh_local_inner(mesh_index, settings, true, Some(skip_pixels_for))
    }

    /// Validate `meshes[mesh_index]` geometry, materials, and referenced PNGs without retaining
    /// decoded pixel buffers, returning the mesh's local-space bounding box.
    pub fn validate_mesh_local_bounds(
        &mut self,
        mesh_index: usize,
        settings: &GltfImportSettings,
    ) -> Result<Aabb64, ProtocolError> {
        let imported = self.import_mesh_local_inner(mesh_index, settings, false, None)?;
        Ok(imported.local_bounds)
    }

    fn import_default_scene_inner(
        &mut self,
        settings: &GltfImportSettings,
        retain_pixels: bool,
        skip_pixels_for: Option<&BTreeSet<(PathBuf, ColorSpace)>>,
    ) -> Result<ImportedGltfAsset, ProtocolError> {
        let scene_idx = resolve_default_scene_index(&self.source_gltf, &self.raw)?;
        let scene = &self.raw.scenes[scene_idx];
        reject_extensions(
            &self.source_gltf,
            &format!("scenes[{scene_idx}]"),
            scene.extensions.as_ref(),
        )?;
        if scene.nodes.is_empty() {
            return Err(gltf_err(
                &self.source_gltf,
                format!("default scenes[{scene_idx}] contains no root nodes"),
            ));
        }
        let root_nodes = scene.nodes.clone();

        let mut ctx = GltfImportContext {
            source_gltf: &self.source_gltf,
            base_dir: &self.base_dir,
            raw: &self.raw,
            settings,
            buffers: &mut self.buffers,
            used_buffers: BTreeSet::new(),
            png_cache: &mut self.png_cache,
            cached_png_pixel_bytes: &mut self.cached_png_pixel_bytes,
            png_decode_calls: &mut self.png_decode_calls,
            retain_pixels,
            skip_pixels_for,
            texture_lookup: BTreeMap::new(),
            imported_textures: Vec::new(),
            material_lookup: BTreeMap::new(),
            imported_materials: Vec::new(),
            image_dependencies: BTreeMap::new(),
        };

        let mut acc = SceneGeomAccumulator::new();
        for root_node in root_nodes {
            ctx.traverse_node(root_node, Mat4d::IDENTITY, &mut acc)?;
        }

        if acc.primitives.is_empty() || acc.vertices.is_empty() || acc.indices.is_empty() {
            return Err(gltf_err(
                &self.source_gltf,
                format!("default scenes[{scene_idx}] produced no triangle geometry"),
            ));
        }

        Ok(ctx.finish_asset(self.gltf_sha256.clone(), self.gltf_disk_bytes, acc))
    }

    fn import_mesh_local_inner(
        &mut self,
        mesh_index: usize,
        settings: &GltfImportSettings,
        retain_pixels: bool,
        skip_pixels_for: Option<&BTreeSet<(PathBuf, ColorSpace)>>,
    ) -> Result<ImportedGltfAsset, ProtocolError> {
        if mesh_index >= self.raw.meshes.len() {
            return Err(gltf_err(
                &self.source_gltf,
                format!(
                    "mesh index {mesh_index} out of range (meshes.len = {})",
                    self.raw.meshes.len()
                ),
            ));
        }

        let mut ctx = GltfImportContext {
            source_gltf: &self.source_gltf,
            base_dir: &self.base_dir,
            raw: &self.raw,
            settings,
            buffers: &mut self.buffers,
            used_buffers: BTreeSet::new(),
            png_cache: &mut self.png_cache,
            cached_png_pixel_bytes: &mut self.cached_png_pixel_bytes,
            png_decode_calls: &mut self.png_decode_calls,
            retain_pixels,
            skip_pixels_for,
            texture_lookup: BTreeMap::new(),
            imported_textures: Vec::new(),
            material_lookup: BTreeMap::new(),
            imported_materials: Vec::new(),
            image_dependencies: BTreeMap::new(),
        };

        let mut acc = SceneGeomAccumulator::new();
        ctx.import_mesh_at_node(0, mesh_index, Mat4d::IDENTITY, &mut acc)?;

        if acc.primitives.is_empty() || acc.vertices.is_empty() || acc.indices.is_empty() {
            return Err(gltf_err(
                &self.source_gltf,
                format!("meshes[{mesh_index}] produced no triangle geometry"),
            ));
        }

        Ok(ctx.finish_asset(self.gltf_sha256.clone(), self.gltf_disk_bytes, acc))
    }
}

struct GltfImportContext<'a> {
    source_gltf: &'a Path,
    base_dir: &'a Path,
    raw: &'a RawGltf,
    settings: &'a GltfImportSettings,
    buffers: &'a mut BTreeMap<usize, LoadedBuffer>,
    used_buffers: BTreeSet<usize>,
    png_cache: &'a mut BTreeMap<PathBuf, CachedPngEntry>,
    cached_png_pixel_bytes: &'a mut u64,
    png_decode_calls: &'a mut usize,
    retain_pixels: bool,
    skip_pixels_for: Option<&'a BTreeSet<(PathBuf, ColorSpace)>>,
    /// Decoded pixels are independent of texture slot and sampler choice.
    texture_lookup: BTreeMap<(PathBuf, ColorSpace), usize>,
    imported_textures: Vec<ImportedGltfTexture>,
    /// Map `Option<gltf_material_index>` -> index in `imported_materials`.
    material_lookup: BTreeMap<Option<usize>, usize>,
    imported_materials: Vec<ImportedGltfMaterial>,
    image_dependencies: BTreeMap<PathBuf, ImportedGltfDependency>,
}

impl<'a> GltfImportContext<'a> {
    fn finish_asset(
        self,
        gltf_sha256: String,
        gltf_disk_bytes: u64,
        acc: SceneGeomAccumulator,
    ) -> ImportedGltfAsset {
        let mut local_bounds = acc.primitives[0].local_bounds;
        for prim in acc.primitives.iter().skip(1) {
            local_bounds = merge_bounds(local_bounds, prim.local_bounds);
        }

        let mut dependencies = vec![ImportedGltfDependency {
            kind: "gltf".to_string(),
            uri: self
                .source_gltf
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("asset.gltf")
                .to_string(),
            path: self.source_gltf.to_path_buf(),
            sha256: gltf_sha256,
            disk_bytes: gltf_disk_bytes,
        }];

        let mut seen_buf_paths = BTreeSet::new();
        for buf_idx in &self.used_buffers {
            if let Some(buf) = self.buffers.get(buf_idx) {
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
        }
        for img_dep in self.image_dependencies.into_values() {
            dependencies.push(img_dep);
        }
        dependencies.sort_by(|a, b| (&a.kind, &a.uri, &a.path).cmp(&(&b.kind, &b.uri, &b.path)));

        let geometry = ImportedGltfGeometry {
            vertices: acc.vertices,
            indices: acc.indices,
            primitives: acc.primitives,
            local_bounds,
        };

        ImportedGltfAsset {
            source_gltf: self.source_gltf.to_path_buf(),
            import_settings: self.settings.clone(),
            geometry,
            local_bounds,
            materials: self.imported_materials,
            textures: self.imported_textures,
            dependencies,
        }
    }

    fn load_buffer(&mut self, buf_idx: usize) -> Result<(), ProtocolError> {
        self.used_buffers.insert(buf_idx);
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
                    "accessors[{acc_idx}] integer attribute componentType {} must have normalized=true",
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

    fn read_vec4_tangent(&mut self, acc_idx: usize) -> Result<Vec<[f32; 4]>, ProtocolError> {
        let source_gltf = self.source_gltf;
        let slice = self.resolve_accessor(&AccessorValidationSpec {
            acc_idx,
            expected_type: "VEC4",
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
            let w = f32::from_le_bytes([
                slice.bytes[off + 12],
                slice.bytes[off + 13],
                slice.bytes[off + 14],
                slice.bytes[off + 15],
            ]);
            if !x.is_finite() || !y.is_finite() || !z.is_finite() || !w.is_finite() {
                return Err(gltf_err(
                    source_gltf,
                    format!("TANGENT accessor[{acc_idx}] vertex {i} contains non-finite float"),
                ));
            }
            if (w.abs() - 1.0).abs() > 1e-3 {
                return Err(gltf_err(
                    source_gltf,
                    format!(
                        "TANGENT accessor[{acc_idx}] vertex {i} has invalid handedness w={w} (expected -1.0 or +1.0)"
                    ),
                ));
            }
            let w_sign = if w < 0.0 { -1.0_f32 } else { 1.0_f32 };
            out.push([x, y, z, w_sign]);
        }
        Ok(out)
    }

    fn read_uv(&mut self, acc_idx: usize, attr_name: &str) -> Result<Vec<[f32; 2]>, ProtocolError> {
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
                                "{attr_name} accessor[{acc_idx}] vertex {i} contains non-finite float"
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
                            "{attr_name} accessor[{acc_idx}] unsupported componentType={}/normalized={}",
                            slice.component_type, slice.normalized
                        ),
                    ));
                }
            };
            out.push([canon_f32(u), canon_f32(v)]);
        }
        Ok(out)
    }

    fn read_colors(
        &mut self,
        acc_idx: usize,
        vertex_count: usize,
    ) -> Result<Vec<[u8; 4]>, ProtocolError> {
        let source = self.source_gltf;
        let (expected_type, channels) = match self
            .raw
            .accessors
            .get(acc_idx)
            .map(|a| a.accessor_type.as_str())
        {
            Some("VEC3") => ("VEC3", 3),
            Some("VEC4") => ("VEC4", 4),
            _ => {
                return Err(gltf_err(
                    source,
                    format!("COLOR_0 requires a VEC3 or VEC4 accessor at accessors[{acc_idx}]"),
                ))
            }
        };
        let slice = self.resolve_accessor(&AccessorValidationSpec {
            acc_idx,
            expected_type,
            allowed_components: &[
                COMPONENT_UNSIGNED_BYTE,
                COMPONENT_UNSIGNED_SHORT,
                COMPONENT_FLOAT,
            ],
            is_index: false,
            allow_normalized: true,
        })?;
        if slice.count != vertex_count {
            return Err(gltf_err(
                source,
                format!(
                    "COLOR_0 count ({}) != POSITION count ({vertex_count})",
                    slice.count
                ),
            ));
        }
        let mut colors = Vec::with_capacity(vertex_count);
        for (i, element) in slice.bytes.chunks(slice.stride).enumerate() {
            let mut color = white_vertex_color();
            match slice.component_type {
                COMPONENT_UNSIGNED_BYTE => color[..channels].copy_from_slice(&element[..channels]),
                COMPONENT_UNSIGNED_SHORT => {
                    for (dst, &bytes) in
                        color[..channels].iter_mut().zip(element.as_chunks::<2>().0)
                    {
                        // Round UNORM16 to the nearest UNORM8 value (65535 = 255 * 257).
                        *dst = ((u32::from(u16::from_le_bytes(bytes)) + 128) / 257) as u8;
                    }
                }
                COMPONENT_FLOAT => {
                    for (dst, &bytes) in
                        color[..channels].iter_mut().zip(element.as_chunks::<4>().0)
                    {
                        let c = f32::from_le_bytes(bytes);
                        if !(0.0..=1.0).contains(&c) {
                            return Err(gltf_err(source, format!("COLOR_0 accessors[{acc_idx}] vertex {i} component {c} must be in [0, 1]")));
                        }
                        *dst = (c * 255.0).round() as u8;
                    }
                }
                _ => unreachable!("validated COLOR_0 component type"),
            }
            colors.push(color);
        }
        Ok(colors)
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

        let need_pixels =
            self.retain_pixels && !self.skip_pixels_for.is_some_and(|set| set.contains(&key));

        let (width, height, disk_bytes, decoded_bytes, source_sha256, rgba8_pixels) =
            if let Some(cached) = self.png_cache.get(&resolved_path) {
                if !need_pixels {
                    (
                        cached.width,
                        cached.height,
                        cached.disk_bytes,
                        cached.decoded_bytes,
                        cached.source_sha256.clone(),
                        Vec::new(),
                    )
                } else if let Some(ref px) = cached.rgba8_pixels {
                    (
                        cached.width,
                        cached.height,
                        cached.disk_bytes,
                        cached.decoded_bytes,
                        cached.source_sha256.clone(),
                        px.clone(),
                    )
                } else {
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
                    *self.png_decode_calls += 1;
                    (
                        decoded.width,
                        decoded.height,
                        decoded.disk_bytes,
                        decoded.decoded_bytes,
                        decoded.source_sha256,
                        decoded.rgba8_pixels,
                    )
                }
            } else {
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
                *self.png_decode_calls += 1;
                let cached_pixels = if need_pixels
                    && *self.cached_png_pixel_bytes + decoded.decoded_bytes
                        <= PNG_PIXEL_CACHE_BUDGET_BYTES
                {
                    *self.cached_png_pixel_bytes += decoded.decoded_bytes;
                    Some(decoded.rgba8_pixels.clone())
                } else {
                    None
                };
                self.png_cache.insert(
                    resolved_path.clone(),
                    CachedPngEntry {
                        width: decoded.width,
                        height: decoded.height,
                        disk_bytes: decoded.disk_bytes,
                        decoded_bytes: decoded.decoded_bytes,
                        source_sha256: decoded.source_sha256.clone(),
                        rgba8_pixels: cached_pixels,
                    },
                );
                let out_pixels = if need_pixels {
                    decoded.rgba8_pixels
                } else {
                    Vec::new()
                };
                (
                    decoded.width,
                    decoded.height,
                    decoded.disk_bytes,
                    decoded.decoded_bytes,
                    decoded.source_sha256,
                    out_pixels,
                )
            };

        self.image_dependencies
            .entry(resolved_path.clone())
            .or_insert_with(|| ImportedGltfDependency {
                kind: "gltf_image".to_string(),
                uri: uri.to_string(),
                path: resolved_path.clone(),
                sha256: source_sha256.clone(),
                disk_bytes,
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
            width,
            height,
            color_space,
            pixel_format,
            sampler,
            source_png_disk_bytes: disk_bytes,
            decoded_bytes,
            source_sha256,
            rgba8_pixels,
        });
        self.texture_lookup.insert(key, slot);
        Ok((slot, sampler))
    }

    fn resolve_texture_slot(
        &mut self,
        mat_idx: usize,
        slot_path: &str,
        tex_index: usize,
        tex_coord: u32,
        exts: Option<&BTreeMap<String, Value>>,
        color_space: ColorSpace,
    ) -> Result<ImportedMaterialTextureRef, ProtocolError> {
        reject_extensions(
            self.source_gltf,
            &format!("materials[{mat_idx}].{slot_path}"),
            exts,
        )?;
        if tex_coord >= 2 {
            return Err(gltf_err(
                self.source_gltf,
                format!(
                    "materials[{mat_idx}].{slot_path}.texCoord={tex_coord} is not supported (only UV sets 0 and 1 are supported)"
                ),
            ));
        }
        let (imported_texture_index, sampler) = self.resolve_texture(tex_index, color_space)?;
        Ok(ImportedMaterialTextureRef {
            imported_texture_index,
            uv_set: tex_coord,
            color_space,
            sampler,
        })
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

                // Parse allowed material extensions (`KHR_materials_emissive_strength`) and strictly
                // reject any unknown extension with explicit JSON path.
                let mut emissive_strength = 1.0_f32;
                if let Some(ref ext_map) = raw_mat.extensions {
                    for (ext_name, ext_val) in ext_map {
                        if ext_name == "KHR_materials_emissive_strength" {
                            let obj = ext_val.as_object().ok_or_else(|| {
                                gltf_err(
                                    source_gltf,
                                    format!(
                                        "materials[{idx}].extensions.KHR_materials_emissive_strength must be a JSON object"
                                    ),
                                )
                            })?;
                            for key in obj.keys() {
                                if key != "emissiveStrength" {
                                    return Err(gltf_err(
                                        source_gltf,
                                        format!(
                                            "materials[{idx}].extensions.KHR_materials_emissive_strength.{key} is not supported"
                                        ),
                                    ));
                                }
                            }
                            if let Some(raw_es) = obj.get("emissiveStrength") {
                                let es = raw_es.as_f64().ok_or_else(|| {
                                    gltf_err(
                                        source_gltf,
                                        format!(
                                            "materials[{idx}].extensions.KHR_materials_emissive_strength.emissiveStrength must be a number"
                                        ),
                                    )
                                })?;
                                if !es.is_finite() || es < 0.0 {
                                    return Err(gltf_err(
                                        source_gltf,
                                        format!(
                                            "materials[{idx}].extensions.KHR_materials_emissive_strength.emissiveStrength={es} must be finite and >= 0.0"
                                        ),
                                    ));
                                }
                                emissive_strength = canon_f32(es as f32);
                            }
                        } else {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "unsupported material extension at materials[{idx}].extensions.{ext_name}"
                                ),
                            ));
                        }
                    }
                }

                let alpha_mode = match raw_mat.alpha_mode.as_deref() {
                    None | Some("OPAQUE") => AlphaMode::Opaque,
                    Some("MASK") => AlphaMode::Mask,
                    Some("BLEND") => AlphaMode::Blend,
                    Some(other) => {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "materials[{idx}].alphaMode '{other}' is not supported (supported: OPAQUE, MASK, BLEND)"
                            ),
                        ));
                    }
                };
                let alpha_cutoff = match raw_mat.alpha_cutoff {
                    None => 0.5_f32,
                    Some(cutoff) => {
                        if !cutoff.is_finite() || cutoff < 0.0 {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].alphaCutoff={cutoff} must be finite and >= 0.0"
                                ),
                            ));
                        }
                        if alpha_mode == AlphaMode::Mask {
                            canon_f32(cutoff as f32)
                        } else {
                            // glTF 2.0 ignores alphaCutoff for OPAQUE and BLEND.
                            0.5_f32
                        }
                    }
                };

                let mut emissive_factor = [0.0_f32, 0.0, 0.0];
                if let Some(ref ef) = raw_mat.emissive_factor {
                    if ef.len() != 3 {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "materials[{idx}].emissiveFactor must have 3 elements, got {}",
                                ef.len()
                            ),
                        ));
                    }
                    for (c_idx, &val) in ef.iter().enumerate() {
                        if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].emissiveFactor[{c_idx}]={val} must be finite and in [0, 1]"
                                ),
                            ));
                        }
                        emissive_factor[c_idx] = canon_f32(val as f32);
                    }
                }

                let mut base_color_factor = [1.0_f32, 1.0, 1.0, 1.0];
                let mut metallic_factor = 1.0_f32;
                let mut roughness_factor = 1.0_f32;
                let mut base_color_texture = None;
                let mut metallic_roughness_texture = None;

                if let Some(ref pbr) = raw_mat.pbr_metallic_roughness {
                    reject_extensions(
                        source_gltf,
                        &format!("materials[{idx}].pbrMetallicRoughness"),
                        pbr.extensions.as_ref(),
                    )?;
                    if let Some(ref bcf) = pbr.base_color_factor {
                        if bcf.len() != 4 {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].pbrMetallicRoughness.baseColorFactor must have 4 elements, got {}",
                                    bcf.len()
                                ),
                            ));
                        }
                        for (c_idx, &val) in bcf.iter().enumerate() {
                            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                                return Err(gltf_err(
                                    source_gltf,
                                    format!(
                                        "materials[{idx}].pbrMetallicRoughness.baseColorFactor[{c_idx}]={val} must be finite and in [0, 1]"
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
                                    "materials[{idx}].pbrMetallicRoughness.metallicFactor={mf} must be finite and in [0, 1]"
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
                                    "materials[{idx}].pbrMetallicRoughness.roughnessFactor={rf} must be finite and in [0, 1]"
                                ),
                            ));
                        }
                        roughness_factor = canon_f32(rf as f32);
                    }
                    if let Some(ref tex_info) = pbr.base_color_texture {
                        // glTF 2.0: baseColorTexture RGB is sRGB (alpha linear).
                        base_color_texture = Some(self.resolve_texture_slot(
                            idx,
                            "pbrMetallicRoughness.baseColorTexture",
                            tex_info.index,
                            tex_info.tex_coord,
                            tex_info.extensions.as_ref(),
                            ColorSpace::Srgb,
                        )?);
                    }
                    if let Some(ref tex_info) = pbr.metallic_roughness_texture {
                        // glTF 2.0: metallicRoughnessTexture (G=roughness, B=metallic) is linear.
                        metallic_roughness_texture = Some(self.resolve_texture_slot(
                            idx,
                            "pbrMetallicRoughness.metallicRoughnessTexture",
                            tex_info.index,
                            tex_info.tex_coord,
                            tex_info.extensions.as_ref(),
                            ColorSpace::Linear,
                        )?);
                    }
                }

                let mut normal_scale = 1.0_f32;
                let normal_texture = if let Some(ref nt) = raw_mat.normal_texture {
                    if let Some(scale) = nt.scale {
                        if !scale.is_finite() {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].normalTexture.scale={scale} must be finite"
                                ),
                            ));
                        }
                        normal_scale = canon_f32(scale as f32);
                    }
                    Some(self.resolve_texture_slot(
                        idx,
                        "normalTexture",
                        nt.index,
                        nt.tex_coord,
                        nt.extensions.as_ref(),
                        ColorSpace::Linear,
                    )?)
                } else {
                    None
                };

                let mut occlusion_strength = 1.0_f32;
                let occlusion_texture = if let Some(ref ot) = raw_mat.occlusion_texture {
                    if let Some(strength) = ot.strength {
                        if !strength.is_finite() || !(0.0..=1.0).contains(&strength) {
                            return Err(gltf_err(
                                source_gltf,
                                format!(
                                    "materials[{idx}].occlusionTexture.strength={strength} must be finite and in [0, 1]"
                                ),
                            ));
                        }
                        occlusion_strength = canon_f32(strength as f32);
                    }
                    Some(self.resolve_texture_slot(
                        idx,
                        "occlusionTexture",
                        ot.index,
                        ot.tex_coord,
                        ot.extensions.as_ref(),
                        ColorSpace::Linear,
                    )?)
                } else {
                    None
                };

                let emissive_texture = if let Some(ref et) = raw_mat.emissive_texture {
                    // glTF 2.0: emissiveTexture RGB is sRGB.
                    Some(self.resolve_texture_slot(
                        idx,
                        "emissiveTexture",
                        et.index,
                        et.tex_coord,
                        et.extensions.as_ref(),
                        ColorSpace::Srgb,
                    )?)
                } else {
                    None
                };

                ImportedGltfMaterial {
                    gltf_material_index: Some(idx),
                    name: raw_mat.name.clone(),
                    alpha_mode,
                    alpha_cutoff,
                    double_sided: raw_mat.double_sided,
                    base_color_factor,
                    // Per glTF 2.0 spec, baseColorFactor is linear.
                    base_color_factor_color_space: ColorSpace::Linear,
                    metallic_factor,
                    roughness_factor,
                    normal_scale,
                    occlusion_strength,
                    emissive_factor,
                    emissive_strength,
                    base_color_texture,
                    metallic_roughness_texture,
                    normal_texture,
                    occlusion_texture,
                    emissive_texture,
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

        let linear_matrix = world_matrix.linear_3x3();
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
                    "POSITION" | "NORMAL" | "TANGENT" | "TEXCOORD_0" | "TEXCOORD_1" | "COLOR_0" => {
                    }
                    other => {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "meshes[{mesh_idx}].primitives[{prim_idx}].attributes.{other} is not supported"
                            ),
                        ));
                    }
                }
            }

            let pos_acc = *prim.attributes.get("POSITION").ok_or_else(|| {
                gltf_err(
                    source_gltf,
                    format!(
                        "meshes[{mesh_idx}].primitives[{prim_idx}].attributes missing required POSITION attribute"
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

            let tangents = if let Some(&tan_acc) = prim.attributes.get("TANGENT") {
                let t = self.read_vec4_tangent(tan_acc)?;
                if t.len() != vcount {
                    return Err(gltf_err(
                        source_gltf,
                        format!(
                            "meshes[{mesh_idx}].primitives[{prim_idx}] TANGENT count ({}) != POSITION count ({vcount})",
                            t.len()
                        ),
                    ));
                }
                Some(t)
            } else {
                None
            };

            let uv0s = if let Some(&uv_acc) = prim.attributes.get("TEXCOORD_0") {
                let u = self.read_uv(uv_acc, "TEXCOORD_0")?;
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

            let uv1s = if let Some(&uv_acc) = prim.attributes.get("TEXCOORD_1") {
                let u = self.read_uv(uv_acc, "TEXCOORD_1")?;
                if u.len() != vcount {
                    return Err(gltf_err(
                        source_gltf,
                        format!(
                            "meshes[{mesh_idx}].primitives[{prim_idx}] TEXCOORD_1 count ({}) != POSITION count ({vcount})",
                            u.len()
                        ),
                    ));
                }
                Some(u)
            } else {
                None
            };

            let colors = prim
                .attributes
                .get("COLOR_0")
                .map(|&idx| self.read_colors(idx, vcount))
                .transpose()?;
            let color_at = |i: usize| colors.as_ref().map_or([255; 4], |c| c[i]);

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

            // Strictly validate that every texture slot referenced by the bound material has
            // its required TEXCOORD_0 / TEXCOORD_1 attribute on this primitive.
            {
                let mat = &self.imported_materials[material_slot];
                let mat_label = mat
                    .gltf_material_index
                    .map(|i| format!("materials[{i}]"))
                    .unwrap_or_else(|| "materials[default]".to_string());
                for (_slot_name, json_path, tex_ref) in mat.texture_slots() {
                    let has_uv = match tex_ref.uv_set {
                        0 => uv0s.is_some(),
                        1 => uv1s.is_some(),
                        _ => false,
                    };
                    if !has_uv {
                        return Err(gltf_err(
                            source_gltf,
                            format!(
                                "meshes[{mesh_idx}].primitives[{prim_idx}].attributes missing TEXCOORD_{} required by {mat_label}.{json_path}.texCoord={}",
                                tex_ref.uv_set, tex_ref.uv_set
                            ),
                        ));
                    }
                }
            }

            let normal_uv_set = self.imported_materials[material_slot]
                .normal_texture
                .as_ref()
                .map_or(0, |t| t.uv_set);
            let has_normal_uv = if normal_uv_set == 1 {
                uv1s.is_some()
            } else {
                uv0s.is_some()
            };

            let first_index = u32::try_from(acc.indices.len())
                .map_err(|_| gltf_err(source_gltf, "combined index count exceeded u32::MAX"))?;

            let mut prim_verts: Vec<GltfVertex>;
            let mut prim_indices: Vec<u32>;

            if let Some(ref raw_normals) = normals {
                prim_verts = Vec::with_capacity(vcount);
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
                    let tangent = match tangents {
                        Some(ref raw_t) => {
                            transform_explicit_tangent(linear_matrix, det, n_unit, raw_t[i])
                        }
                        None => [1.0, 0.0, 0.0, 1.0],
                    };
                    let uv0 = uv0s.as_ref().map_or([0.0, 0.0], |u| u[i]);
                    let uv1 = uv1s.as_ref().map_or([0.0, 0.0], |u| u[i]);

                    prim_verts.push(GltfVertex {
                        position: pos,
                        normal: norm,
                        tangent,
                        uv0,
                        uv1,
                        color: color_at(i),
                    });
                }

                prim_indices = Vec::with_capacity(indices.len());
                for tri in indices.as_chunks::<3>().0 {
                    let (a, b, c) = if flip_winding {
                        (tri[0], tri[2], tri[1])
                    } else {
                        (tri[0], tri[1], tri[2])
                    };
                    prim_indices.push(a);
                    prim_indices.push(b);
                    prim_indices.push(c);
                }
            } else if self.settings.generate_flat_normals {
                prim_verts = Vec::with_capacity(indices.len());
                prim_indices = Vec::with_capacity(indices.len());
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

                    let base = u32::try_from(prim_verts.len()).map_err(|_| {
                        gltf_err(source_gltf, "primitive vertex count exceeded u32::MAX")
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
                        let tangent = match tangents {
                            Some(ref raw_t) => {
                                transform_explicit_tangent(linear_matrix, det, face_n, raw_t[vi])
                            }
                            None => [1.0, 0.0, 0.0, 1.0],
                        };
                        let uv0 = uv0s.as_ref().map_or([0.0, 0.0], |u| u[vi]);
                        let uv1 = uv1s.as_ref().map_or([0.0, 0.0], |u| u[vi]);
                        prim_verts.push(GltfVertex {
                            position: pos,
                            normal: norm,
                            tangent,
                            uv0,
                            uv1,
                            color: color_at(vi),
                        });
                    }
                    prim_indices.push(base);
                    prim_indices.push(base + 1);
                    prim_indices.push(base + 2);
                }
            } else {
                prim_verts = Vec::with_capacity(vcount);
                let default_n = [0.0_f64, 1.0, 0.0];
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
                    let tangent = match tangents {
                        Some(ref raw_t) => {
                            transform_explicit_tangent(linear_matrix, det, default_n, raw_t[i])
                        }
                        None => [1.0, 0.0, 0.0, 1.0],
                    };
                    let uv0 = uv0s.as_ref().map_or([0.0, 0.0], |u| u[i]);
                    let uv1 = uv1s.as_ref().map_or([0.0, 0.0], |u| u[i]);
                    prim_verts.push(GltfVertex {
                        position: pos,
                        normal: [0.0, 1.0, 0.0],
                        tangent,
                        uv0,
                        uv1,
                        color: color_at(i),
                    });
                }
                prim_indices = Vec::with_capacity(indices.len());
                for tri in indices.as_chunks::<3>().0 {
                    let (a, b, c) = if flip_winding {
                        (tri[0], tri[2], tri[1])
                    } else {
                        (tri[0], tri[1], tri[2])
                    };
                    prim_indices.push(a);
                    prim_indices.push(b);
                    prim_indices.push(c);
                }
            }

            if tangents.is_none() {
                generate_tangents_with_seam_split(
                    &mut prim_verts,
                    &mut prim_indices,
                    normal_uv_set,
                    has_normal_uv,
                );
            }

            let base_vertex = u32::try_from(acc.vertices.len())
                .map_err(|_| gltf_err(source_gltf, "combined vertex count exceeded u32::MAX"))?;
            let _ = base_vertex
                .checked_add(u32::try_from(prim_verts.len()).unwrap_or(u32::MAX))
                .ok_or_else(|| gltf_err(source_gltf, "combined vertex count exceeded u32::MAX"))?;
            acc.vertices.extend_from_slice(&prim_verts);
            acc.indices.reserve(prim_indices.len());
            for idx in prim_indices {
                acc.indices.push(base_vertex + idx);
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
                had_tangents: tangents.is_some(),
                had_texcoord0: uv0s.is_some(),
                had_texcoord1: uv1s.is_some(),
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

fn validate_raw_gltf_root(gltf_path: &Path, raw: &RawGltf) -> Result<(), ProtocolError> {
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
    let collect_material_ext_sites = |ext_name: &str| -> Vec<String> {
        raw.materials
            .iter()
            .enumerate()
            .filter_map(|(mi, mat)| {
                mat.extensions.as_ref().and_then(|m| {
                    m.contains_key(ext_name)
                        .then(|| format!("materials[{mi}].extensions.{ext_name}"))
                })
            })
            .collect()
    };
    let unsupported_req: Vec<&str> = raw
        .extensions_required
        .iter()
        .map(String::as_str)
        .filter(|e| !SUPPORTED_GLTF_EXTENSIONS.contains(e))
        .collect();
    if !unsupported_req.is_empty() {
        let mut sites = Vec::new();
        for ext in &unsupported_req {
            sites.extend(collect_material_ext_sites(ext));
        }
        let detail = if sites.is_empty() {
            String::new()
        } else {
            format!(" (referenced at {})", sites.join(", "))
        };
        return Err(gltf_err(
            gltf_path,
            format!(
                "unsupported extensionsRequired: {}{detail}",
                unsupported_req.join(", ")
            ),
        ));
    }
    let unsupported_used: Vec<&str> = raw
        .extensions_used
        .iter()
        .map(String::as_str)
        .filter(|e| !SUPPORTED_GLTF_EXTENSIONS.contains(e))
        .collect();
    if !unsupported_used.is_empty() {
        let mut sites = Vec::new();
        for ext in &unsupported_used {
            sites.extend(collect_material_ext_sites(ext));
        }
        let detail = if sites.is_empty() {
            String::new()
        } else {
            format!(" (referenced at {})", sites.join(", "))
        };
        return Err(gltf_err(
            gltf_path,
            format!(
                "unsupported extensionsUsed: {}{detail}",
                unsupported_used.join(", ")
            ),
        ));
    }
    if !raw.skins.is_empty() {
        return Err(gltf_err(
            gltf_path,
            "glTF `skins` are not supported by the static geometry importer",
        ));
    }
    // Optional keyframe `animations` (e.g. lantern wind sway in BistroExterior) are ignored
    // by the static importer, which bakes the canonical rest pose from the node hierarchy.
    let _ = &raw.animations;
    Ok(())
}

fn resolve_default_scene_index(gltf_path: &Path, raw: &RawGltf) -> Result<usize, ProtocolError> {
    match raw.scene {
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
            Ok(idx)
        }
        None => match raw.scenes.len() {
            0 => Err(gltf_err(gltf_path, "glTF contains no scenes to import")),
            1 => Ok(0),
            n => Err(gltf_err(
                gltf_path,
                format!("glTF defines {n} scenes without a default `scene` index"),
            )),
        },
    }
}

/// Import a single glTF mesh (`meshes[mesh_index]`) in mesh-local space (`Mat4d::IDENTITY`)
/// from an already-parsed [`ParsedGltfFile`], importing only the materials, textures, and
/// buffers referenced by that mesh while sharing parsed JSON/`.bin`/PNG caches across calls.
pub fn import_gltf_mesh_local(
    parsed: &mut ParsedGltfFile,
    mesh_index: usize,
    settings: &GltfImportSettings,
) -> Result<ImportedGltfAsset, ProtocolError> {
    parsed.import_mesh_local(mesh_index, settings)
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
    let mut parsed = ParsedGltfFile::open(gltf_path)?;
    parsed.import_default_scene(settings)
}
