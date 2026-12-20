//! M1 shared protocol contracts for KDL world validation, incremental baking,
//! immutable snapshots, lossless `entity_id` picking, spatial queries, and inspection.

use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use vectis_math::{Aabb64, ChunkCoord, DVec3, Obb64, OrthoCamera, Quat};

use crate::{
    identity_rotation_xyzw, is_identity_rotation, AdapterInfo, AdapterSelection, DxcToolInfo,
    EntityInitialParams, PhysicsBackendInfo, PhysicsBodyState, PhysicsConfig, PhysicsContact,
};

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

/// Camera configuration for offscreen view capture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureViewRequest {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub camera: OrthoCamera,
    pub channels: Vec<DiagnosticChannel>,
}

/// Requested quality settings. Actual hardware selection is recorded per view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct RenderOptions {
    pub mesh_shaders: bool,
    pub virtual_geometry: bool,
    pub mesh_budget: u64,
    pub dxr: bool,
    pub hi_z: bool,
    pub shadows: bool,
    pub physical_sky: bool,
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
        }
    }
}

impl RenderOptions {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn validate(self) -> Result<(), crate::ProtocolError> {
        if self.mesh_budget == 0 {
            return Err(crate::ProtocolError::new(
                crate::ErrorCode::InvalidArgument,
                "rendering.mesh_budget must be positive",
            ));
        }
        Ok(())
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
    pub camera: OrthoCamera,
    pub channels: BTreeMap<DiagnosticChannel, PathBuf>,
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
    pub world_globals: Vec<InspectedField>,
}
