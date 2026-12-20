//! M1 shared protocol contracts for KDL world validation, incremental baking,
//! immutable snapshots, lossless `entity_id` picking, spatial queries, and inspection.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use vectis_math::{Aabb64, Camera, ChunkCoord, DVec3, Obb64, OrthoCamera, Projection, Quat, Vec3};

pub use crate::lighting::{
    InspectedLight, LightKind, LightProvenance, LocalLightSpec, PickLightContributor,
    DEFAULT_LIGHT_COLOR, DEFAULT_LIGHT_SHADOW_BIAS, DEFAULT_LIGHT_SOURCE_RADIUS,
    DEFAULT_SPOT_INNER_CONE_DEG, DEFAULT_SPOT_OUTER_CONE_DEG, IBL_MODES, LIGHT_PROVENANCE_FIELDS,
};
use crate::{
    identity_rotation_xyzw, is_identity_rotation, validate_render_v05_fields, AdapterInfo,
    AdapterSelection, DxcToolInfo, EntityInitialParams, PhysicsBackendInfo, PhysicsBodyState,
    PhysicsConfig, PhysicsContact, DEFAULT_SUN_ANGULAR_RADIUS_DEG,
};

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

/// Exact source span inside a `.vworld` or `.vlayer` file (1-based line & column).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceLocation {
    pub file: PathBuf,
    pub layer: String,
    pub field_path: String,
    pub byte_start: usize,
    pub byte_end: usize,
    pub start_line: usize,
    pub start_col: usize,
    pub end_line: usize,
    pub end_col: usize,
    pub source_sha256: String,
}

/// Validation diagnostic pointing to an exact KDL source location.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldValidationIssue {
    pub code: String,
    pub message: String,
    pub location: Option<SourceLocation>,
}

/// Output of `vectis_world_validate`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldValidateReport {
    pub valid: bool,
    pub world_file: PathBuf,
    pub schema_version: u32,
    pub layers_checked: Vec<String>,
    pub entity_count: usize,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub light_count: usize,
    pub chunk_count: usize,
    pub issues: Vec<WorldValidationIssue>,
}

/// Request for `vectis_build` (incremental or full world bake).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldBuildRequest {
    pub world_file: PathBuf,
    pub build_dir: PathBuf,
    #[serde(default)]
    pub full_rebake: bool,
    #[serde(default)]
    pub compile_shaders: bool,
}

/// Output of `vectis_build`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorldBuildReport {
    pub world_revision: String,
    pub previous_revision: Option<String>,
    pub build_dir: PathBuf,
    pub incremental: bool,
    pub rust_rebuilt: bool,
    pub shaders_recompiled: bool,
    #[serde(default)]
    pub shaders_compiled: usize,
    #[serde(default)]
    pub shaders_reused: usize,
    pub updated_chunks: Vec<ChunkCoord>,
    pub total_chunks: usize,
    pub total_entities: usize,
    pub shared_meshes_reused: usize,
    pub shared_meshes_written: usize,
    #[serde(default)]
    pub geometries_reused: usize,
    #[serde(default)]
    pub geometries_written: usize,
    #[serde(default)]
    pub materials_reused: usize,
    #[serde(default)]
    pub materials_written: usize,
    #[serde(default)]
    pub textures_reused: usize,
    #[serde(default)]
    pub textures_written: usize,
    pub bake_ms: u64,
}

/// Simulation run mode (Section 3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RunMode {
    #[default]
    Replay,
    Bench,
}

/// Diagnostic render channel names shared by RenderGraph, CLI, MCP, and HUD.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticChannel {
    Rgb,
    EntityId,
    Albedo,
    Normal,
    Depth,
    WireframeBounds,
    OverdrawLod,
}

/// Extra V0.4/V0.5 linear HDR, lighting decomposition, and shadow diagnostic channel names.
pub const EXTRA_DIAGNOSTIC_CHANNELS: &[&str] = &[
    "hdr",
    "direct",
    "ambient",
    "reflection",
    "emissive",
    "ao",
    "local_direct",
    "shadow_mask",
];

/// Valid V0.4 shading modes.
pub const SHADING_MODES: &[&str] = &["pbr", "pure_texture"];

/// Perspective camera specification for V0.4+ offscreen views (Right-handed, Y-up, Reversed-Z).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PerspectiveCamera {
    pub eye: [f64; 3],
    pub target: [f64; 3],
    #[serde(default = "default_camera_up")]
    pub up: [f32; 3],
    pub fov_y_deg: f32,
    #[serde(default = "default_camera_near")]
    pub near: f32,
    #[serde(default = "default_camera_far")]
    pub far: f32,
}

fn default_camera_up() -> [f32; 3] {
    [0.0, 1.0, 0.0]
}

fn default_camera_near() -> f32 {
    0.25
}

fn default_camera_far() -> f32 {
    8192.0
}

/// Valid placeholder ortho camera used only when JSON specifies `perspective_camera` without legacy `camera`.
pub fn default_compat_ortho_camera() -> OrthoCamera {
    OrthoCamera::top_down(0.0, 50.0, 0.0, 24.0, 24.0, 0.25, 1000.0)
}

impl PerspectiveCamera {
    pub fn new(eye: [f64; 3], target: [f64; 3], fov_y_deg: f32) -> Self {
        Self {
            eye,
            target,
            up: default_camera_up(),
            fov_y_deg,
            near: default_camera_near(),
            far: default_camera_far(),
        }
    }

    pub fn validate(&self) -> Result<(), crate::ProtocolError> {
        let bad = |msg: &str| crate::ProtocolError::new(crate::ErrorCode::InvalidArgument, msg);
        if !self.eye.iter().all(|v| v.is_finite()) || !self.target.iter().all(|v| v.is_finite()) {
            return Err(bad("perspective_camera eye/target must be finite"));
        }
        if !self.up.iter().all(|v| v.is_finite()) {
            return Err(bad("perspective_camera up must be finite"));
        }
        if !self.fov_y_deg.is_finite() || self.fov_y_deg <= 0.0 || self.fov_y_deg >= 180.0 {
            return Err(bad(
                "perspective_camera fov_y_deg must be finite and in (0, 180)",
            ));
        }
        if !self.near.is_finite()
            || !self.far.is_finite()
            || self.near <= 0.0
            || self.far <= self.near
        {
            return Err(bad("perspective_camera requires finite 0 < near < far"));
        }
        let diff = DVec3::from_array(self.target) - DVec3::from_array(self.eye);
        let fwd_len = diff.length();
        if !fwd_len.is_finite() || fwd_len <= 1e-9 {
            return Err(bad("perspective_camera target must differ from eye"));
        }
        let fwd = Vec3::new(
            (diff.x / fwd_len) as f32,
            (diff.y / fwd_len) as f32,
            (diff.z / fwd_len) as f32,
        );
        let up = Vec3::new(self.up[0], self.up[1], self.up[2]);
        let axis = fwd.cross(up).length();
        if !axis.is_finite() || axis <= 1e-6 {
            return Err(bad(
                "perspective_camera forward and up vectors must be non-parallel",
            ));
        }
        Ok(())
    }

    /// Convert to [`vectis_math::Camera`] matching DX12 Reversed-Z viewport projection.
    pub fn to_math_camera(&self, width: u32, height: u32) -> Result<Camera, crate::ProtocolError> {
        self.validate()?;
        if width == 0 || height == 0 {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                "viewport width and height must be positive",
            ));
        }
        let eye = DVec3::from_array(self.eye);
        let target = DVec3::from_array(self.target);
        let diff = target - eye;
        let len = diff.length();
        let forward = Vec3::new(
            (diff.x / len) as f32,
            (diff.y / len) as f32,
            (diff.z / len) as f32,
        )
        .normalize();
        let up = Vec3::new(self.up[0], self.up[1], self.up[2]).normalize();
        let aspect = (width as f32) / (height as f32);
        Ok(Camera {
            position: eye,
            forward,
            up,
            near: self.near,
            far: self.far,
            projection: Projection::Perspective {
                vertical_fov_deg: self.fov_y_deg,
                aspect,
            },
        })
    }
}

pub fn validate_render_v04_fields(
    prefix: &str,
    exposure: Option<f32>,
    shading_mode: Option<&str>,
    extra_channels: &[String],
) -> Result<(), crate::ProtocolError> {
    if let Some(exp) = exposure {
        if !exp.is_finite() || exp <= 0.0 {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                format!("{prefix}exposure must be finite and > 0.0, got {exp}"),
            ));
        }
    }
    if let Some(mode) = shading_mode {
        if !SHADING_MODES.contains(&mode) {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                format!(
                    "{prefix}shading_mode '{mode}' is invalid (expected one of: {})",
                    SHADING_MODES.join(", ")
                ),
            ));
        }
    }
    let mut seen = BTreeSet::new();
    for ch in extra_channels {
        if !EXTRA_DIAGNOSTIC_CHANNELS.contains(&ch.as_str()) {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                format!(
                    "{prefix}extra_channels contains unknown channel '{ch}' (expected one of: {})",
                    EXTRA_DIAGNOSTIC_CHANNELS.join(", ")
                ),
            ));
        }
        if !seen.insert(ch.as_str()) {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                format!("{prefix}extra_channels contains duplicate channel '{ch}'"),
            ));
        }
    }
    Ok(())
}

/// Camera and render-option configuration for offscreen view capture.
///
/// Keeps legacy `OrthoCamera` 100% JSON-backwards-compatible while supporting V0.4
/// `perspective_camera` and per-view HDR/PBR/FXAA/extra-channel overrides.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureViewRequest {
    pub name: String,
    pub width: u32,
    pub height: u32,
    #[serde(default = "default_compat_ortho_camera")]
    pub camera: OrthoCamera,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perspective_camera: Option<PerspectiveCamera>,
    pub channels: Vec<DiagnosticChannel>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_channels: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shading_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fxaa: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdri_path: Option<String>,
}

impl CaptureViewRequest {
    pub fn ortho(
        name: impl Into<String>,
        width: u32,
        height: u32,
        camera: OrthoCamera,
        channels: Vec<DiagnosticChannel>,
    ) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            camera,
            perspective_camera: None,
            channels,
            extra_channels: Vec::new(),
            exposure: None,
            shading_mode: None,
            fxaa: None,
            hdri_path: None,
        }
    }

    pub fn perspective(
        name: impl Into<String>,
        width: u32,
        height: u32,
        perspective_camera: PerspectiveCamera,
        channels: Vec<DiagnosticChannel>,
    ) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            camera: default_compat_ortho_camera(),
            perspective_camera: Some(perspective_camera),
            channels,
            extra_channels: Vec::new(),
            exposure: None,
            shading_mode: None,
            fxaa: None,
            hdri_path: None,
        }
    }

    /// Resolve effective camera (`perspective_camera` when present, otherwise legacy `OrthoCamera`).
    pub fn effective_camera(&self) -> Result<Camera, crate::ProtocolError> {
        if let Some(ref p) = self.perspective_camera {
            p.to_math_camera(self.width, self.height)
        } else {
            Ok(Camera::from(self.camera))
        }
    }

    pub fn validate_v04(&self, index: usize) -> Result<(), crate::ProtocolError> {
        if let Some(ref p) = self.perspective_camera {
            p.validate().map_err(|mut e| {
                e.message = format!("views[{index}].{}", e.message);
                e
            })?;
        }
        validate_render_v04_fields(
            &format!("views[{index}]."),
            self.exposure,
            self.shading_mode.as_deref(),
            &self.extra_channels,
        )
    }
}

/// Validate V0.4 extensions on a slice of [`CaptureViewRequest`] (call alongside [`crate::validate_views`]).
pub fn validate_v04_views(views: &[CaptureViewRequest]) -> Result<(), crate::ProtocolError> {
    for (i, v) in views.iter().enumerate() {
        v.validate_v04(i)?;
    }
    Ok(())
}

/// Requested quality settings. Actual hardware selection is recorded per view.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderOptions {
    pub mesh_shaders: bool,
    pub virtual_geometry: bool,
    pub mesh_budget: u64,
    pub dxr: bool,
    pub hi_z: bool,
    pub shadows: bool,
    pub physical_sky: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shading_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fxaa: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hdri_path: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_channels: Vec<String>,
    /// Enable V0.5 clustered local lighting (defaults to enabled when scene defines local lights).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_lights: Option<bool>,
    /// Enable V0.5 soft solar shadows (PCSS on raster path or cone-sampled inline DXR 1.1).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub soft_shadows: Option<bool>,
    /// Optional solar angular half-radius in degrees overriding world `lighting.sun_angular_radius_deg`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_angular_radius_deg: Option<f64>,
    /// Enable V0.5 local-light shadows (inline DXR 1.1 or non-DXR 4x4 spot shadow atlas fallback).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local_shadows: Option<bool>,
    /// V0.5 IBL shading mode when `hdri_path` is active (`"split_sum"` default, or `"legacy"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ibl_mode: Option<String>,
    /// HDRI lighting multiplier, independent of the displayed sky and camera exposure.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ibl_intensity: Option<f32>,
    /// Finite DXR diffuse occlusion ray length in metres. Omit to disable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rtao_radius: Option<f32>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            mesh_shaders: false,
            virtual_geometry: false,
            mesh_budget: 16 << 20,
            dxr: false,
            hi_z: false,
            shadows: false,
            physical_sky: false,
            exposure: None,
            shading_mode: None,
            fxaa: None,
            hdri_path: None,
            extra_channels: Vec::new(),
            local_lights: None,
            soft_shadows: None,
            sun_angular_radius_deg: None,
            local_shadows: None,
            ibl_mode: None,
            ibl_intensity: None,
            rtao_radius: None,
        }
    }
}

impl RenderOptions {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn effective_exposure(&self) -> f32 {
        self.exposure.unwrap_or(1.0)
    }

    pub fn effective_shading_mode(&self) -> &str {
        self.shading_mode.as_deref().unwrap_or("pbr")
    }

    pub fn effective_fxaa(&self) -> bool {
        self.fxaa.unwrap_or(false)
    }

    pub fn effective_local_lights(&self) -> bool {
        self.local_lights.unwrap_or(true)
    }

    pub fn effective_soft_shadows(&self) -> bool {
        self.soft_shadows.unwrap_or(false)
    }

    pub fn effective_sun_angular_radius_deg(&self, world_default: Option<f64>) -> f64 {
        self.sun_angular_radius_deg
            .or(world_default)
            .unwrap_or(DEFAULT_SUN_ANGULAR_RADIUS_DEG)
    }

    pub fn effective_local_shadows(&self) -> bool {
        self.local_shadows.unwrap_or(false)
    }

    pub fn effective_ibl_mode(&self) -> &str {
        self.ibl_mode.as_deref().unwrap_or("split_sum")
    }

    pub fn validate(&self) -> Result<(), crate::ProtocolError> {
        if self.mesh_budget == 0 {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                "rendering.mesh_budget must be positive",
            ));
        }
        validate_render_v04_fields(
            "rendering.",
            self.exposure,
            self.shading_mode.as_deref(),
            &self.extra_channels,
        )?;
        if self
            .ibl_intensity
            .is_some_and(|v| !(0.0..=64.0).contains(&v))
        {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                "rendering.ibl_intensity must be in [0, 64]",
            ));
        }
        if self
            .rtao_radius
            .is_some_and(|v| !self.dxr || !(0.05..=100.0).contains(&v))
        {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                "rendering.rtao_radius requires dxr and must be in [0.05, 100] metres",
            ));
        }
        validate_render_v05_fields(
            "rendering.",
            self.sun_angular_radius_deg,
            self.ibl_mode.as_deref(),
        )
    }
}

/// Request for `vectis_session_run` executed inside an isolated `vectis-worker`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRunRequest {
    pub build_dir: PathBuf,
    /// Optional explicit revision; defaults to latest published revision in `build_dir`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub world_revision: Option<String>,
    /// Directory where immutable snapshots are atomically published.
    pub snapshot_root: PathBuf,
    #[serde(default)]
    pub mode: RunMode,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_target_tick")]
    pub target_tick: u64,
    /// Weather phase at tick zero. Historical captures sample the pinned target_tick.
    #[serde(default, skip_serializing_if = "crate::Weather::is_default")]
    pub weather: crate::Weather,
    #[serde(default, skip_serializing_if = "RenderOptions::is_default")]
    pub rendering: RenderOptions,
    /// Optional physics simulation configuration (disabled by default for V0.1/V0.2 compat).
    #[serde(default, skip_serializing_if = "PhysicsConfig::is_default")]
    pub physics: PhysicsConfig,
    /// Explicit set of chunks to load for this run (if `None`, loads all chunks in manifest).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_chunks: Option<Vec<ChunkCoord>>,
    /// Whether missing chunks may be backfilled automatically (false for missing-chunk tests).
    #[serde(default)]
    pub allow_backfill: bool,
    #[serde(default)]
    pub adapter: AdapterSelection,
    #[serde(default = "default_true")]
    pub enable_debug_layer: bool,
    #[serde(default)]
    pub enable_gbv: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shader_dir: Option<PathBuf>,
    #[serde(default)]
    pub views: Vec<CaptureViewRequest>,
    /// Optional inline spatial query executed on the frozen snapshot before returning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_query: Option<SpatialQueryKind>,
    /// Optional testing hook: write worker PID to `ready_file` and sleep BEFORE atomic
    /// snapshot publication so a kill test can verify `WORKER_EXITED` + hidden unpublished state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold_before_publish_ready_file: Option<PathBuf>,
    #[serde(default)]
    pub hold_before_publish_ms: u64,
}

fn default_seed() -> u64 {
    42
}

fn default_target_tick() -> u64 {
    300
}

fn default_true() -> bool {
    true
}

/// Bounds of a crossing instance that is absent from the visible set.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialDependency {
    pub entity_id: String,
    pub home_chunk: ChunkCoord,
    pub aabb: Aabb64,
}

/// Keep the existing Rust snapshot literals and timing accessors. On the wire the
/// optional dependency list is a sibling of timings_ms, never part of its timings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SnapshotDiagnostics {
    pub timings_ms: PhaseTimingsMs,
    /// Weather sampled at the published tick, flattened into the snapshot.
    #[serde(default, skip_serializing_if = "crate::Weather::is_default")]
    pub weather: crate::Weather,
    #[serde(default, skip_serializing_if = "RenderOptions::is_default")]
    pub rendering: RenderOptions,
    /// Physics configuration active when this snapshot was produced (omitted when disabled/default).
    #[serde(default, skip_serializing_if = "PhysicsConfig::is_default")]
    pub physics: PhysicsConfig,
    /// Active physics backend metadata (omitted when physics is disabled).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics_backend: Option<PhysicsBackendInfo>,
    /// Per-entity non-identity orientation quaternions `[x, y, z, w]` keyed by persistent `EntityId`.
    /// Side-tabled here so existing `SnapshotEntityRecord` struct literals remain 100% compatible.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub entity_rotations: BTreeMap<String, [f64; 4]>,
    /// Per-entity runtime physics state keyed by persistent `EntityId`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub entity_physics: BTreeMap<String, PhysicsBodyState>,
    /// Authored initial entity parameters preserved separately from runtime physics state.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub initial_entity_params: BTreeMap<String, EntityInitialParams>,
    /// Active contact pairs at the snapshot tick in deterministic sorted order.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub physics_contacts: Vec<PhysicsContact>,
    /// Missing collision chunks that stalled physics stepping (M14).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub physics_stalled_chunks: Vec<ChunkCoord>,
    /// None identifies a legacy snapshot without a frozen dependency index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_dependencies: Option<Vec<SpatialDependency>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frozen: Option<crate::FrozenInfo>,
    /// Effective local lights active in this snapshot (omitted when empty for V0.1–V0.4 compat).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub local_lights: Vec<LocalLightSpec>,
}

pub type SessionTimingsMs = SnapshotDiagnostics;

impl std::ops::Deref for SnapshotDiagnostics {
    type Target = PhaseTimingsMs;
    fn deref(&self) -> &Self::Target {
        &self.timings_ms
    }
}

impl std::ops::DerefMut for SnapshotDiagnostics {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.timings_ms
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct PhaseTimingsMs {
    pub load_world_ms: u64,
    pub simulate_ms: u64,
    pub render_readback_ms: u64,
    pub spatial_query_ms: u64,
    pub publish_ms: u64,
    pub total_worker_ms: u64,
}

/// Per-view metadata stored inside a published immutable snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViewManifest {
    pub view_id: String,
    pub name: String,
    pub snapshot_id: String,
    pub width: u32,
    pub height: u32,
    #[serde(default = "default_compat_ortho_camera")]
    pub camera: OrthoCamera,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub perspective_camera: Option<PerspectiveCamera>,
    pub channels: BTreeMap<DiagnosticChannel, PathBuf>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub extra_channels: BTreeMap<String, PathBuf>,
    /// Dense short ID (`"1"..="N"`) -> persistent `EntityId`. `0` always denotes background.
    pub short_id_to_entity: BTreeMap<String, String>,
    /// Renderer-selected feature flags and any hardware fallback reasons.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub render_path: Option<serde_json::Value>,
}

impl ViewManifest {
    pub fn resolve_short_id(&self, short_id: u32) -> Option<&str> {
        self.short_id_to_entity
            .get(&short_id.to_string())
            .map(String::as_str)
    }

    /// Resolve effective camera (`perspective_camera` when present, otherwise legacy `OrthoCamera`).
    pub fn effective_camera(&self) -> Result<Camera, crate::ProtocolError> {
        if let Some(ref p) = self.perspective_camera {
            p.to_math_camera(self.width, self.height)
        } else {
            Ok(Camera::from(self.camera))
        }
    }
}

/// Frozen static entity record captured inside an immutable snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotEntityRecord {
    pub entity_id: String,
    pub home_chunk: ChunkCoord,
    pub intersected_chunks: Vec<ChunkCoord>,
    pub asset: String,
    pub mesh_hash: String,
    pub position: DVec3,
    pub half_extents: DVec3,
    pub color: [f32; 3],
    pub aabb: Aabb64,
}

/// Immutable published snapshot manifest written atomically on disk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotManifest {
    pub snapshot_id: String,
    pub world_revision: String,
    pub run_id: String,
    pub mode: RunMode,
    pub seed: u64,
    pub tick: u64,
    pub logic_hash: String,
    pub build_dir: PathBuf,
    pub chunk_size: f64,
    pub all_world_chunks: Vec<ChunkCoord>,
    pub resident_chunks: Vec<ChunkCoord>,
    pub sun_angle_deg: [f64; 2],
    pub entities: Vec<SnapshotEntityRecord>,
    pub views: Vec<ViewManifest>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adapter: Option<AdapterInfo>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dxc: Option<DxcToolInfo>,
    pub debug_layer_messages: Vec<String>,
    #[serde(flatten)]
    pub timings_ms: SnapshotDiagnostics,
}

impl SnapshotManifest {
    /// Return an entity's orientation quaternion `[x, y, z, w]`, defaulting to identity `[0, 0, 0, 1]`.
    pub fn entity_rotation(&self, entity_id: &str) -> [f64; 4] {
        self.timings_ms
            .entity_rotations
            .get(entity_id)
            .copied()
            .unwrap_or_else(identity_rotation_xyzw)
    }

    /// Return an entity's normalized unit [`Quat`], defaulting to [`Quat::IDENTITY`].
    pub fn entity_quat(&self, entity_id: &str) -> Quat {
        let rot = self.entity_rotation(entity_id);
        if is_identity_rotation(&rot) {
            Quat::IDENTITY
        } else {
            Quat::from_xyzw(rot).normalize()
        }
    }

    /// Set an entity's orientation quaternion `[x, y, z, w]`. Identity rotations are omitted from
    /// the sparse side-table to preserve compact V0.2 serialization.
    pub fn set_entity_rotation(&mut self, entity_id: impl Into<String>, rotation: [f64; 4]) {
        let id = entity_id.into();
        let canonical = Quat::from_xyzw(rotation).canonicalize().to_xyzw();
        if is_identity_rotation(&canonical) {
            self.timings_ms.entity_rotations.remove(&id);
        } else {
            self.timings_ms.entity_rotations.insert(id, canonical);
        }
    }

    /// Build the 64-bit world-space [`Obb64`] for an entity in this snapshot.
    pub fn entity_obb(&self, entity: &SnapshotEntityRecord) -> Obb64 {
        Obb64::new(
            entity.position,
            entity.half_extents,
            self.entity_quat(&entity.entity_id),
        )
    }

    /// Return runtime physics state for `entity_id`, if simulated.
    pub fn entity_physics_state(&self, entity_id: &str) -> Option<&PhysicsBodyState> {
        self.timings_ms.entity_physics.get(entity_id)
    }

    /// Record runtime physics state for `entity_id`.
    pub fn set_entity_physics_state(
        &mut self,
        entity_id: impl Into<String>,
        state: PhysicsBodyState,
    ) {
        self.timings_ms
            .entity_physics
            .insert(entity_id.into(), state);
    }

    /// Return preserved authored initial parameters for `entity_id`, if recorded.
    pub fn entity_initial_params(&self, entity_id: &str) -> Option<&EntityInitialParams> {
        self.timings_ms.initial_entity_params.get(entity_id)
    }

    /// Record authored initial parameters for `entity_id` separately from runtime physics state.
    pub fn set_entity_initial_params(
        &mut self,
        entity_id: impl Into<String>,
        params: EntityInitialParams,
    ) {
        self.timings_ms
            .initial_entity_params
            .insert(entity_id.into(), params);
    }

    /// Return all active contact records involving `entity_id`.
    pub fn entity_contacts(&self, entity_id: &str) -> Vec<&PhysicsContact> {
        self.timings_ms
            .physics_contacts
            .iter()
            .filter(|c| c.entity_a == entity_id || c.entity_b == entity_id)
            .collect()
    }

    pub fn has_non_identity_rotations(&self) -> bool {
        self.timings_ms
            .entity_rotations
            .values()
            .any(|r| !is_identity_rotation(r))
    }

    pub fn has_physics_state(&self) -> bool {
        self.timings_ms.physics.enabled
            || !self.timings_ms.entity_physics.is_empty()
            || !self.timings_ms.physics_contacts.is_empty()
    }

    /// Return all local lights frozen in this snapshot (sorted by `light_id`).
    pub fn local_lights(&self) -> &[LocalLightSpec] {
        &self.timings_ms.local_lights
    }
}

/// Result returned by `vectis_session_run`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRunReport {
    pub snapshot: SnapshotManifest,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spatial_result: Option<SpatialQueryResult>,
}

/// Request for `vectis_pick`: map pixel `(x, y)` on `(snapshot_id, view_id)` back to source.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PickRequest {
    pub snapshot_root: PathBuf,
    pub snapshot_id: String,
    pub view_id: String,
    pub x: u32,
    pub y: u32,
    /// Optional field path (e.g. `"position.x"`, `"position.z"`, `"asset"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_path: Option<String>,
}

/// Sampled texture slot provenance reported by M23 pixel-to-material tracing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PickTextureSlotProvenance {
    /// glTF texture slot name (`"baseColorTexture"`, `"metallicRoughnessTexture"`,
    /// `"normalTexture"`, `"occlusionTexture"`, `"emissiveTexture"`).
    pub slot: String,
    /// Relative texture URI from the source glTF file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_uri: Option<String>,
    /// Resolved filesystem path of the source texture when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resolved_path: Option<PathBuf>,
    /// Content-addressed baked texture SHA-256 hash.
    pub texture_hash: String,
    /// Color space (`"srgb"` or `"linear"`).
    pub color_space: String,
    /// UV channel index (`0` or `1`).
    pub tex_coord: u32,
    /// Interpolated UV coordinate used to sample this slot (`[u, v]`).
    pub uv: [f32; 2],
    /// Integer texel coordinate sampled after applying wrap mode (`[tx, ty]`).
    pub texel_xy: [u32; 2],
    /// Texture dimensions (`[width, height]`).
    pub dimensions: [u32; 2],
    /// Explicit channel semantics (e.g. `"R=occlusion, G=roughness, B=metallic"`).
    pub channel_roles: String,
    /// Sampled raw RGBA8 texel bytes (`[r, g, b, a]`).
    pub sampled_rgba8: [u8; 4],
    /// Decoded linear floating-point RGBA values (IEC 61966-2-1 sRGB EOTF on RGB when `srgb`).
    pub decoded_linear: [f32; 4],
}

/// M23 pixel-to-material, UV, texture channel, and KDL layer provenance for a picked pixel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialProvenance {
    pub asset: String,
    pub geometry_hash: String,
    pub submesh_index: usize,
    pub triangle_index: u32,
    pub material_hash: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_name: Option<String>,
    pub alpha_mode: String,
    pub alpha_cutoff: f32,
    pub double_sided: bool,
    pub base_color_factor: [f32; 4],
    pub metallic_factor: f32,
    pub roughness_factor: f32,
    pub normal_scale: f32,
    pub occlusion_strength: f32,
    pub emissive_factor: [f32; 3],
    pub emissive_strength: f32,
    /// Exact ray-triangle hit point in 64-bit world meters.
    pub world_hit_position: DVec3,
    /// Interpolated UV0 at the hit point.
    pub uv0: [f32; 2],
    /// Interpolated UV1 at the hit point.
    pub uv1: [f32; 2],
    /// Active texture slots with source URIs, channel roles, and sampled texel readbacks.
    pub textures: Vec<PickTextureSlotProvenance>,
    /// KDL source provenance for the entity's `asset` binding (identifying active override layers).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_provenance: Option<SourceLocation>,
    /// True if the entity's `asset` KDL file changed on disk since `world_revision` was baked.
    pub asset_source_stale: bool,
}

/// Result of `vectis_pick`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PickResult {
    pub snapshot_id: String,
    pub view_id: String,
    pub world_revision: String,
    pub x: u32,
    pub y: u32,
    pub hit: bool,
    pub short_id: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_value: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<SourceLocation>,
    /// True if the file on disk has been modified since `world_revision` was baked.
    pub source_stale: bool,
    /// Optional M23 pixel-to-material, texture, UV, and channel provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_provenance: Option<MaterialProvenance>,
    /// Optional M28 pixel-to-local-light radiance, occlusion, and `.vlayer` provenance.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_provenance: Option<LightProvenance>,
}

/// Spatial query kinds supported on a published snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum SpatialQueryKind {
    /// Detect all pairwise AABB overlaps across the requested world region (or entire world).
    OverlapAll {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        region: Option<Aabb64>,
    },
    /// Detect all entities overlapping a target entity by persistent `EntityId`.
    OverlapEntity { entity_id: String },
    /// Query all entities intersecting an axis-aligned world box.
    Region { region: Aabb64 },
    /// Raycast from `origin` along `direction` up to `max_distance`.
    Raycast {
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
    },
}

/// Request for `vectis_spatial_query`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialQueryRequest {
    pub snapshot_root: PathBuf,
    pub snapshot_id: String,
    pub query: SpatialQueryKind,
}

/// Individual spatial hit record (overlap pair, region hit, or raycast hit).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialHit {
    pub entity_a: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_b: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlap_extents: Option<DVec3>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ray_distance: Option<f64>,
    pub aabb_a: Aabb64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aabb_b: Option<Aabb64>,
}

/// Result of `vectis_spatial_query`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialQueryResult {
    pub snapshot_id: String,
    pub world_revision: String,
    pub complete: bool,
    pub missing_chunks: Vec<ChunkCoord>,
    pub precision: String,
    pub hits: Vec<SpatialHit>,
}

/// Request for `vectis_ecs_inspect` (works over V0.1 static instance tables & future dynamic ECS).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InspectRequest {
    pub snapshot_root: PathBuf,
    pub snapshot_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub entity_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub light_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chunk: Option<ChunkCoord>,
    #[serde(default)]
    pub include_world_globals: bool,
}

/// Field value paired with its final effective source provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectedField {
    pub field_path: String,
    pub value: serde_json::Value,
    pub provenance: Option<SourceLocation>,
    pub source_stale: bool,
}

/// Inspected entity details from a published snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectedEntity {
    pub entity_id: String,
    pub home_chunk: ChunkCoord,
    pub intersected_chunks: Vec<ChunkCoord>,
    pub mesh_hash: String,
    pub aabb: Aabb64,
    #[serde(
        default = "identity_rotation_xyzw",
        skip_serializing_if = "is_identity_rotation"
    )]
    pub rotation: [f64; 4],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics_state: Option<PhysicsBodyState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_params: Option<EntityInitialParams>,
    pub fields: Vec<InspectedField>,
}

/// Result of `vectis_ecs_inspect`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectResult {
    pub snapshot_id: String,
    pub world_revision: String,
    pub resident_chunks: Vec<ChunkCoord>,
    pub entities: Vec<InspectedEntity>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lights: Vec<InspectedLight>,
    pub world_globals: Vec<InspectedField>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_ortho_view_and_render_options_json_backwards_compatible() {
        let legacy_view_json = serde_json::json!({
            "name": "top_down",
            "width": 512,
            "height": 512,
            "camera": {
                "position": { "x": 10.0, "y": 50.0, "z": 20.0 },
                "forward": { "x": 0.0, "y": -1.0, "z": 0.0 },
                "up": { "x": 0.0, "y": 0.0, "z": -1.0 },
                "ortho_width": 24.0,
                "ortho_height": 24.0,
                "near_plane": 1.0,
                "far_plane": 100.0
            },
            "channels": ["rgb", "entity_id"]
        });
        let req: CaptureViewRequest =
            serde_json::from_value(legacy_view_json).expect("decode legacy ortho view");
        assert!(req.perspective_camera.is_none());
        assert!(req.extra_channels.is_empty());
        assert!(req.exposure.is_none());
        assert!(req.shading_mode.is_none());
        assert!(req.fxaa.is_none());
        assert!(req.hdri_path.is_none());
        crate::validate_views(std::slice::from_ref(&req)).unwrap();
        validate_v04_views(std::slice::from_ref(&req)).unwrap();
        let cam = req.effective_camera().unwrap();
        assert!(matches!(cam.projection, Projection::Ortho { .. }));

        let legacy_opts: RenderOptions =
            serde_json::from_str(r#"{"shadows":true}"#).expect("decode legacy RenderOptions");
        assert!(legacy_opts.shadows);
        assert_eq!(legacy_opts.effective_exposure(), 1.0);
        assert_eq!(legacy_opts.effective_shading_mode(), "pbr");
        assert!(!legacy_opts.effective_fxaa());
        legacy_opts.validate().unwrap();
    }

    #[test]
    fn perspective_view_and_v04_options_roundtrip_and_validate() {
        let persp_json = serde_json::json!({
            "name": "cam_street_corner_8m",
            "width": 1920,
            "height": 1080,
            "perspective_camera": {
                "eye": [0.0, 1.5, 8.0],
                "target": [0.0, 0.75, 0.0],
                "up": [0.0, 1.0, 0.0],
                "fov_y_deg": 50.0,
                "near": 0.25,
                "far": 200.0
            },
            "channels": ["rgb", "entity_id"],
            "extra_channels": ["hdr", "direct", "ambient", "reflection", "emissive", "ao"],
            "exposure": 2.0,
            "shading_mode": "pure_texture",
            "fxaa": true,
            "hdri_path": "artifacts/v04/assets/downloaded/hdri/bistro.hdr"
        });
        let req: CaptureViewRequest =
            serde_json::from_value(persp_json).expect("decode perspective view");
        crate::validate_views(std::slice::from_ref(&req)).unwrap();
        validate_v04_views(std::slice::from_ref(&req)).unwrap();
        let cam = req.effective_camera().unwrap();
        match cam.projection {
            Projection::Perspective {
                vertical_fov_deg,
                aspect,
            } => {
                assert!((vertical_fov_deg - 50.0).abs() < 1e-6);
                assert!((aspect - 1920.0 / 1080.0).abs() < 1e-5);
            }
            other => panic!("expected Perspective projection, got {other:?}"),
        }

        // Invalid shading mode / exposure / extra channel rejected.
        let mut bad = req.clone();
        bad.shading_mode = Some("wireframe_invalid".to_string());
        assert!(validate_v04_views(&[bad]).is_err());

        let mut bad_exp = req.clone();
        bad_exp.exposure = Some(0.0);
        assert!(validate_v04_views(&[bad_exp]).is_err());

        let mut bad_ch = req.clone();
        bad_ch.extra_channels = vec!["hdr".to_string(), "bogus".to_string()];
        assert!(validate_v04_views(&[bad_ch]).is_err());

        let mut bad_cam = req;
        bad_cam.perspective_camera.as_mut().unwrap().fov_y_deg = 180.0;
        assert!(validate_v04_views(&[bad_cam]).is_err());
    }

    #[test]
    fn v055_indirect_controls_are_opt_in_and_bounded() {
        let mut opts = RenderOptions::default();
        let default_json = serde_json::to_value(&opts).unwrap();
        assert!(default_json.get("rtao_radius").is_none());
        assert!(default_json.get("ibl_intensity").is_none());
        opts.rtao_radius = Some(3.0);
        assert!(opts.validate().is_err());
        opts.dxr = true;
        opts.ibl_intensity = Some(0.0);
        opts.validate().unwrap();
        for bad in [0.0, 101.0, f32::NAN] {
            opts.rtao_radius = Some(bad);
            assert!(opts.validate().is_err());
        }
        opts.rtao_radius = None;
        for bad in [-1.0, 65.0, f32::INFINITY] {
            opts.ibl_intensity = Some(bad);
            assert!(opts.validate().is_err());
        }
    }

    #[test]
    fn v05_render_options_and_extra_channels_roundtrip_and_validate() {
        let opts_json = serde_json::json!({
            "shadows": true,
            "local_lights": true,
            "soft_shadows": true,
            "sun_angular_radius_deg": 0.5,
            "local_shadows": true,
            "ibl_mode": "split_sum",
            "extra_channels": ["hdr", "local_direct", "shadow_mask"]
        });
        let opts: RenderOptions =
            serde_json::from_value(opts_json).expect("decode v05 RenderOptions");
        opts.validate().expect("valid v05 RenderOptions");
        assert!(opts.effective_local_lights());
        assert!(opts.effective_soft_shadows());
        assert!(opts.effective_local_shadows());
        assert_eq!(opts.effective_sun_angular_radius_deg(Some(0.3)), 0.5);
        assert_eq!(opts.effective_ibl_mode(), "split_sum");

        let mut bad_ibl = opts.clone();
        bad_ibl.ibl_mode = Some("invalid_ibl".to_string());
        assert!(bad_ibl.validate().is_err());

        let mut bad_radius = opts;
        bad_radius.sun_angular_radius_deg = Some(0.0);
        assert!(bad_radius.validate().is_err());
    }
}
