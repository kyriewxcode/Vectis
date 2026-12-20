//! Shared V0.3 physics configuration, rigid-body/collider specifications, runtime physics
//! state, initial authored parameters, contact records, and structured physics diagnostics.

use serde::{Deserialize, Serialize};
use vectis_math::{ChunkCoord, DVec3};

use crate::{ErrorCode, ProtocolError};

/// Canonical identity orientation quaternion `[x, y, z, w]`.
pub const IDENTITY_ROTATION_XYZW: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// Default fixed physics simulation rate in Hz.
pub const DEFAULT_PHYSICS_FIXED_DT_HZ: u32 = 60;

/// Default world gravity vector `(m/s^2)` in Y-up coordinates.
pub const DEFAULT_GRAVITY: [f64; 3] = [0.0, -9.81, 0.0];

/// Default material friction coefficient.
pub const DEFAULT_FRICTION: f64 = 0.5;

/// Default collision layer bitmask (collides with all groups).
pub const DEFAULT_COLLISION_MASK: u32 = u32::MAX;

#[inline]
pub fn identity_rotation_xyzw() -> [f64; 4] {
    IDENTITY_ROTATION_XYZW
}

#[inline]
pub fn is_identity_rotation(rot: &[f64; 4]) -> bool {
    rot[0] == 0.0 && rot[1] == 0.0 && rot[2] == 0.0 && rot[3] == 1.0
}

fn default_fixed_dt_hz() -> u32 {
    DEFAULT_PHYSICS_FIXED_DT_HZ
}

fn default_gravity() -> [f64; 3] {
    DEFAULT_GRAVITY
}

fn default_substeps() -> u32 {
    1
}

fn default_friction() -> f64 {
    DEFAULT_FRICTION
}

fn default_collision_mask() -> u32 {
    DEFAULT_COLLISION_MASK
}

/// Selectable physics backend implementation.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum PhysicsBackendKind {
    /// Physics disabled (V0.1/V0.2 default).
    #[default]
    Disabled,
    /// Jolt Physics backend (`vectis-physics-jolt`).
    Jolt,
}

impl std::fmt::Display for PhysicsBackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Disabled => f.write_str("disabled"),
            Self::Jolt => f.write_str("jolt"),
        }
    }
}

/// Coordinate precision strategy for large-world physics (M14).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum PhysicsWorldSpaceMode {
    /// Backend selects its preferred mode (double precision if compiled in, else local origin).
    #[default]
    Auto,
    /// Native 64-bit world coordinates in the physics engine.
    WorldF64,
    /// Shifted local f32 origin with 64-bit world translation bridge.
    LocalOrigin,
}

/// Physics simulation configuration on session requests, world defaults, and snapshots.
///
/// Physics is OFF (`enabled = false`, `backend = Disabled`) by default to preserve 100%
/// V0.1 & V0.2 backward compatibility.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PhysicsConfig {
    pub enabled: bool,
    pub backend: PhysicsBackendKind,
    #[serde(default = "default_fixed_dt_hz")]
    pub fixed_dt_hz: u32,
    #[serde(default = "default_gravity")]
    pub gravity: [f64; 3],
    #[serde(default = "default_substeps")]
    pub substeps: u32,
    #[serde(default)]
    pub large_world_mode: PhysicsWorldSpaceMode,
}

impl Default for PhysicsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            backend: PhysicsBackendKind::Disabled,
            fixed_dt_hz: DEFAULT_PHYSICS_FIXED_DT_HZ,
            gravity: DEFAULT_GRAVITY,
            substeps: 1,
            large_world_mode: PhysicsWorldSpaceMode::Auto,
        }
    }
}

impl PhysicsConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn fixed_dt_seconds(&self) -> f64 {
        1.0 / f64::from(self.fixed_dt_hz.max(1))
    }

    /// Validate configuration parameters, returning [`ErrorCode::InvalidPhysicsParams`] with
    /// structured diagnostics on invalid values.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.enabled && self.backend == PhysicsBackendKind::Disabled {
            return Err(ProtocolError::invalid_physics_params(
                None,
                "physics.backend",
                "physics.enabled is true but physics.backend is 'disabled'",
            ));
        }
        if self.fixed_dt_hz == 0 || self.fixed_dt_hz > 1000 {
            return Err(ProtocolError::invalid_physics_params(
                None,
                "physics.fixed_dt_hz",
                format!(
                    "physics.fixed_dt_hz must be in 1..=1000, got {}",
                    self.fixed_dt_hz
                ),
            ));
        }
        if self.substeps == 0 || self.substeps > 32 {
            return Err(ProtocolError::invalid_physics_params(
                None,
                "physics.substeps",
                format!("physics.substeps must be in 1..=32, got {}", self.substeps),
            ));
        }
        if !self.gravity.iter().all(|g| g.is_finite()) {
            return Err(ProtocolError::invalid_physics_params(
                None,
                "physics.gravity",
                "physics.gravity components must all be finite",
            ));
        }
        Ok(())
    }
}

/// Active physics backend metadata recorded into frozen snapshots and regression reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhysicsBackendInfo {
    pub backend: PhysicsBackendKind,
    pub backend_name: String,
    pub backend_version: String,
    pub double_precision: bool,
    pub deterministic_order: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// Rigid body motion class.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum PhysicsBodyKind {
    #[default]
    Static,
    Dynamic,
    Kinematic,
}

impl std::fmt::Display for PhysicsBodyKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Static => f.write_str("static"),
            Self::Dynamic => f.write_str("dynamic"),
            Self::Kinematic => f.write_str("kinematic"),
        }
    }
}

/// Authored collider geometry primitive (M12 box, M13 ramp/mesh, M15 wheel, M16 capsule).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum PhysicsColliderShape {
    Box { half_extents: DVec3 },
    Sphere { radius: f64 },
    Capsule { radius: f64, half_height: f64 },
    Mesh,
}

impl PhysicsColliderShape {
    pub fn shape_name(&self) -> &'static str {
        match self {
            Self::Box { .. } => "box",
            Self::Sphere { .. } => "sphere",
            Self::Capsule { .. } => "capsule",
            Self::Mesh => "mesh",
        }
    }

    pub fn validate(&self, entity_id: &str) -> Result<(), ProtocolError> {
        match *self {
            Self::Box { half_extents } => {
                if !half_extents.is_finite()
                    || half_extents.x <= 0.0
                    || half_extents.y <= 0.0
                    || half_extents.z <= 0.0
                {
                    return Err(ProtocolError::invalid_physics_params(
                        Some(entity_id.to_string()),
                        "physics.collider",
                        "box collider half_extents must be finite and strictly positive",
                    ));
                }
            }
            Self::Sphere { radius } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(ProtocolError::invalid_physics_params(
                        Some(entity_id.to_string()),
                        "physics.collider.radius",
                        "sphere collider radius must be finite and strictly positive",
                    ));
                }
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                if !radius.is_finite() || radius <= 0.0 {
                    return Err(ProtocolError::invalid_physics_params(
                        Some(entity_id.to_string()),
                        "physics.collider.radius",
                        "capsule collider radius must be finite and strictly positive",
                    ));
                }
                if !half_height.is_finite() || half_height < 0.0 {
                    return Err(ProtocolError::invalid_physics_params(
                        Some(entity_id.to_string()),
                        "physics.collider.half_height",
                        "capsule collider half_height must be finite and non-negative",
                    ));
                }
            }
            Self::Mesh => {}
        }
        Ok(())
    }
}

/// Authored vehicle suspension & drivetrain parameters (M15/M18 source-traceable prep).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VehicleSuspensionParams {
    pub rest_length: f64,
    pub max_travel: f64,
    pub stiffness: f64,
    pub damping: f64,
    pub wheel_radius: f64,
    pub wheel_width: f64,
    pub max_steer_deg: f64,
    pub max_drive_torque: f64,
    pub max_brake_torque: f64,
}

impl Default for VehicleSuspensionParams {
    fn default() -> Self {
        Self {
            rest_length: 0.35,
            max_travel: 0.25,
            stiffness: 28_000.0,
            damping: 3_500.0,
            wheel_radius: 0.34,
            wheel_width: 0.22,
            max_steer_deg: 32.0,
            max_drive_torque: 1_800.0,
            max_brake_torque: 3_200.0,
        }
    }
}

impl VehicleSuspensionParams {
    pub fn validate(&self, entity_id: &str) -> Result<(), ProtocolError> {
        let checks = [
            ("physics.suspension.rest_length", self.rest_length, true),
            ("physics.suspension.max_travel", self.max_travel, true),
            ("physics.suspension.stiffness", self.stiffness, true),
            ("physics.suspension.damping", self.damping, false),
            ("physics.suspension.wheel_radius", self.wheel_radius, true),
            ("physics.suspension.wheel_width", self.wheel_width, true),
            (
                "physics.suspension.max_steer_deg",
                self.max_steer_deg,
                false,
            ),
            (
                "physics.suspension.max_drive_torque",
                self.max_drive_torque,
                false,
            ),
            (
                "physics.suspension.max_brake_torque",
                self.max_brake_torque,
                false,
            ),
        ];
        for (path, val, strictly_positive) in checks {
            let valid = if strictly_positive {
                val.is_finite() && val > 0.0
            } else {
                val.is_finite() && val >= 0.0
            };
            if !valid {
                return Err(ProtocolError::invalid_physics_params(
                    Some(entity_id.to_string()),
                    path,
                    if strictly_positive {
                        "must be a finite positive number"
                    } else {
                        "must be a finite non-negative number"
                    },
                ));
            }
        }
        if self.max_steer_deg > 89.0 {
            return Err(ProtocolError::invalid_physics_params(
                Some(entity_id.to_string()),
                "physics.suspension.max_steer_deg",
                "max_steer_deg must be <= 89.0",
            ));
        }
        Ok(())
    }
}

/// Authored initial physics parameters declared in `.vlayer` and baked into `.vchunk`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityPhysicsSpec {
    pub body_kind: PhysicsBodyKind,
    /// Optional explicit collider shape; when `None`, defaults to a box matching `half_extents`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub collider: Option<PhysicsColliderShape>,
    /// Body mass in kilograms (positive for dynamic bodies; omitted or ignored for static bodies).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass: Option<f64>,
    #[serde(default)]
    pub restitution: f64,
    #[serde(default = "default_friction")]
    pub friction: f64,
    #[serde(default)]
    pub linear_damping: f64,
    #[serde(default)]
    pub angular_damping: f64,
    #[serde(default)]
    pub lock_rotation: bool,
    #[serde(default)]
    pub collision_group: u32,
    #[serde(default = "default_collision_mask")]
    pub collision_mask: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_linear_velocity: Option<DVec3>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub initial_angular_velocity: Option<DVec3>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suspension: Option<VehicleSuspensionParams>,
}

impl Default for EntityPhysicsSpec {
    fn default() -> Self {
        Self {
            body_kind: PhysicsBodyKind::Static,
            collider: None,
            mass: None,
            restitution: 0.0,
            friction: DEFAULT_FRICTION,
            linear_damping: 0.0,
            angular_damping: 0.0,
            lock_rotation: false,
            collision_group: 0,
            collision_mask: DEFAULT_COLLISION_MASK,
            initial_linear_velocity: None,
            initial_angular_velocity: None,
            suspension: None,
        }
    }
}

impl EntityPhysicsSpec {
    pub fn validate(&self, entity_id: &str) -> Result<(), ProtocolError> {
        if let Some(ref collider) = self.collider {
            collider.validate(entity_id)?;
        }
        if let Some(mass) = self.mass {
            if !mass.is_finite() || mass <= 0.0 {
                return Err(ProtocolError::invalid_physics_params(
                    Some(entity_id.to_string()),
                    "physics.mass",
                    "mass must be a finite strictly positive number",
                ));
            }
        }
        if !self.restitution.is_finite() || !(0.0..=1.0).contains(&self.restitution) {
            return Err(ProtocolError::invalid_physics_params(
                Some(entity_id.to_string()),
                "physics.restitution",
                "restitution must be finite and in [0.0, 1.0]",
            ));
        }
        if !self.friction.is_finite() || self.friction < 0.0 {
            return Err(ProtocolError::invalid_physics_params(
                Some(entity_id.to_string()),
                "physics.friction",
                "friction must be finite and >= 0.0",
            ));
        }
        if !self.linear_damping.is_finite() || self.linear_damping < 0.0 {
            return Err(ProtocolError::invalid_physics_params(
                Some(entity_id.to_string()),
                "physics.linear_damping",
                "linear_damping must be finite and >= 0.0",
            ));
        }
        if !self.angular_damping.is_finite() || self.angular_damping < 0.0 {
            return Err(ProtocolError::invalid_physics_params(
                Some(entity_id.to_string()),
                "physics.angular_damping",
                "angular_damping must be finite and >= 0.0",
            ));
        }
        if let Some(v) = self.initial_linear_velocity {
            if !v.is_finite() {
                return Err(ProtocolError::invalid_physics_params(
                    Some(entity_id.to_string()),
                    "physics.linear_velocity",
                    "initial_linear_velocity components must be finite",
                ));
            }
        }
        if let Some(w) = self.initial_angular_velocity {
            if !w.is_finite() {
                return Err(ProtocolError::invalid_physics_params(
                    Some(entity_id.to_string()),
                    "physics.angular_velocity",
                    "initial_angular_velocity components must be finite",
                ));
            }
        }
        if let Some(ref susp) = self.suspension {
            susp.validate(entity_id)?;
        }
        Ok(())
    }
}

/// Authored initial entity parameters preserved separately from mutable runtime physics state
/// so runtime state, initial authored parameters, and KDL source provenance remain independently
/// queryable after simulation advances.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EntityInitialParams {
    pub position: DVec3,
    #[serde(
        default = "identity_rotation_xyzw",
        skip_serializing_if = "is_identity_rotation"
    )]
    pub rotation: [f64; 4],
    pub half_extents: DVec3,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics: Option<EntityPhysicsSpec>,
}

/// Canonical contact pair record exported by a physics backend.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsContact {
    pub entity_a: String,
    pub entity_b: String,
    pub point: DVec3,
    pub normal: DVec3,
    pub penetration_depth: f64,
    #[serde(default)]
    pub normal_impulse: f64,
}

/// Per-entity runtime physics state exported per simulation tick and frozen into snapshots.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicsBodyState {
    pub body_kind: PhysicsBodyKind,
    pub linear_velocity: DVec3,
    pub angular_velocity: DVec3,
    #[serde(default)]
    pub sleeping: bool,
    #[serde(default)]
    pub grounded: bool,
    /// Persistent `EntityId`s currently in contact with this body (sorted ascending, deduplicated).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contacts: Vec<String>,
}

impl Default for PhysicsBodyState {
    fn default() -> Self {
        Self {
            body_kind: PhysicsBodyKind::Static,
            linear_velocity: DVec3::ZERO,
            angular_velocity: DVec3::ZERO,
            sleeping: false,
            grounded: false,
            contacts: Vec::new(),
        }
    }
}

/// Structured diagnostics for physics-specific error conditions across process boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum PhysicsDiagnostic {
    /// Requested physics backend is not compiled in or unavailable on this build/host.
    BackendUnavailable {
        requested_backend: PhysicsBackendKind,
        available_backends: Vec<PhysicsBackendKind>,
        reason: String,
    },
    /// Invalid physics configuration or entity rigid-body/collider parameter.
    InvalidParams {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        entity_id: Option<String>,
        field_path: String,
        reason: String,
    },
    /// Physics stepping stalled because required collision chunks are not resident yet (M14).
    MissingCollisionChunkStall {
        tick: u64,
        missing_chunks: Vec<ChunkCoord>,
        affected_entities: Vec<String>,
        reason: String,
    },
}

impl ProtocolError {
    pub fn physics_backend_unavailable(
        requested_backend: PhysicsBackendKind,
        available_backends: Vec<PhysicsBackendKind>,
        reason: impl Into<String>,
    ) -> Self {
        let reason_str = reason.into();
        let message = format!("physics backend '{requested_backend}' is unavailable: {reason_str}");
        Self::new(ErrorCode::PhysicsBackendUnavailable, message).with_physics_diagnostic(
            PhysicsDiagnostic::BackendUnavailable {
                requested_backend,
                available_backends,
                reason: reason_str,
            },
        )
    }

    pub fn invalid_physics_params(
        entity_id: Option<String>,
        field_path: impl Into<String>,
        reason: impl Into<String>,
    ) -> Self {
        let field_path_str = field_path.into();
        let reason_str = reason.into();
        let message = match &entity_id {
            Some(eid) => {
                format!("invalid physics parameter '{field_path_str}' on '{eid}': {reason_str}")
            }
            None => format!("invalid physics parameter '{field_path_str}': {reason_str}"),
        };
        Self::new(ErrorCode::InvalidPhysicsParams, message).with_physics_diagnostic(
            PhysicsDiagnostic::InvalidParams {
                entity_id,
                field_path: field_path_str,
                reason: reason_str,
            },
        )
    }

    pub fn physics_chunk_stalled(
        tick: u64,
        missing_chunks: Vec<ChunkCoord>,
        affected_entities: Vec<String>,
        reason: impl Into<String>,
    ) -> Self {
        let reason_str = reason.into();
        let message = format!(
            "physics step stalled at tick {tick}: {} missing collision chunk(s): {reason_str}",
            missing_chunks.len()
        );
        Self::new(ErrorCode::PhysicsChunkStalled, message).with_physics_diagnostic(
            PhysicsDiagnostic::MissingCollisionChunkStall {
                tick,
                missing_chunks,
                affected_entities,
                reason: reason_str,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        InspectedEntity, RunMode, SessionRunRequest, SessionTimingsMs, SnapshotEntityRecord,
        SnapshotManifest,
    };
    use std::path::PathBuf;
    use vectis_math::{Aabb64, Quat};

    #[test]
    fn physics_config_defaults_off_and_validates_invalid_params() {
        let cfg = PhysicsConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.backend, PhysicsBackendKind::Disabled);
        assert_eq!(cfg.fixed_dt_hz, 60);
        assert!(cfg.is_default());
        assert!(cfg.validate().is_ok());

        // Enabled with disabled backend -> InvalidPhysicsParams
        let bad_backend = PhysicsConfig {
            enabled: true,
            backend: PhysicsBackendKind::Disabled,
            ..Default::default()
        };
        let err = bad_backend.validate().unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidPhysicsParams);
        assert!(matches!(
            err.physics_diagnostic.as_deref(),
            Some(PhysicsDiagnostic::InvalidParams { field_path, .. }) if field_path == "physics.backend"
        ));

        // Zero fixed_dt_hz -> InvalidPhysicsParams
        let bad_hz = PhysicsConfig {
            fixed_dt_hz: 0,
            ..Default::default()
        };
        assert_eq!(
            bad_hz.validate().unwrap_err().code,
            ErrorCode::InvalidPhysicsParams
        );

        // Non-finite gravity -> InvalidPhysicsParams
        let bad_grav = PhysicsConfig {
            gravity: [0.0, f64::NAN, 0.0],
            ..Default::default()
        };
        assert_eq!(
            bad_grav.validate().unwrap_err().code,
            ErrorCode::InvalidPhysicsParams
        );
    }

    #[test]
    fn entity_physics_spec_and_suspension_validation() {
        let valid = EntityPhysicsSpec {
            body_kind: PhysicsBodyKind::Dynamic,
            collider: Some(PhysicsColliderShape::Box {
                half_extents: DVec3::new(0.5, 0.5, 0.5),
            }),
            mass: Some(10.0),
            restitution: 0.0,
            friction: 0.6,
            lock_rotation: true,
            suspension: Some(VehicleSuspensionParams::default()),
            ..Default::default()
        };
        assert!(valid.validate("falling_box").is_ok());

        let mut bad_mass = valid.clone();
        bad_mass.mass = Some(0.0);
        let err = bad_mass.validate("falling_box").unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidPhysicsParams);
        assert!(matches!(
            err.physics_diagnostic.as_deref(),
            Some(PhysicsDiagnostic::InvalidParams { entity_id: Some(id), field_path, .. })
                if id == "falling_box" && field_path == "physics.mass"
        ));

        let mut bad_rest = valid.clone();
        bad_rest.restitution = 1.5;
        assert_eq!(
            bad_rest.validate("falling_box").unwrap_err().code,
            ErrorCode::InvalidPhysicsParams
        );

        let mut bad_susp = valid.clone();
        bad_susp.suspension.as_mut().unwrap().stiffness = -10.0;
        assert_eq!(
            bad_susp.validate("car").unwrap_err().code,
            ErrorCode::InvalidPhysicsParams
        );
    }

    #[test]
    fn structured_physics_error_diagnostics_roundtrip() {
        let e1 = ProtocolError::physics_backend_unavailable(
            PhysicsBackendKind::Jolt,
            vec![PhysicsBackendKind::Disabled],
            "built without --features jolt",
        );
        assert_eq!(e1.code, ErrorCode::PhysicsBackendUnavailable);
        let j1 = serde_json::to_string(&e1).unwrap();
        let d1: ProtocolError = serde_json::from_str(&j1).unwrap();
        assert_eq!(d1, e1);

        let e2 = ProtocolError::physics_chunk_stalled(
            42,
            vec![ChunkCoord::new(1, 0)],
            vec!["vehicle_0".to_string()],
            "collision chunk (1, 0) not yet resident",
        );
        assert_eq!(e2.code, ErrorCode::PhysicsChunkStalled);
        let j2 = serde_json::to_string(&e2).unwrap();
        let d2: ProtocolError = serde_json::from_str(&j2).unwrap();
        assert_eq!(d2, e2);
    }

    #[test]
    fn legacy_v02_json_compat_and_v03_snapshot_physics_roundtrip() {
        // Deserialize a V0.2 SessionRunRequest JSON that has no `physics` field.
        let req_json = serde_json::json!({
            "build_dir": "build",
            "snapshot_root": "snaps"
        });
        let req: SessionRunRequest = serde_json::from_value(req_json).unwrap();
        assert!(!req.physics.enabled);
        assert!(req.physics.is_default());
        let serialized_req = serde_json::to_value(&req).unwrap();
        assert!(
            serialized_req.get("physics").is_none(),
            "default disabled physics must be omitted from JSON for V0.2 compatibility"
        );

        // Build a SnapshotManifest using exact V0.2 struct literal syntax.
        let pos = DVec3::new(32.0, 2.5, 32.0);
        let ext = DVec3::new(0.5, 0.5, 0.5);
        let mut snap = SnapshotManifest {
            snapshot_id: "snap-compat".to_string(),
            world_revision: "rev-1".to_string(),
            run_id: "run-1".to_string(),
            mode: RunMode::Replay,
            seed: 42,
            tick: 0,
            logic_hash: "h".to_string(),
            build_dir: PathBuf::from("build"),
            chunk_size: 256.0,
            all_world_chunks: vec![ChunkCoord::new(0, 0)],
            resident_chunks: vec![ChunkCoord::new(0, 0)],
            sun_angle_deg: [35.0, 55.0],
            entities: vec![SnapshotEntityRecord {
                entity_id: "falling_box".to_string(),
                home_chunk: ChunkCoord::new(0, 0),
                intersected_chunks: vec![ChunkCoord::new(0, 0)],
                asset: "builtin:box".to_string(),
                mesh_hash: "box".to_string(),
                position: pos,
                half_extents: ext,
                color: [0.9, 0.4, 0.2],
                aabb: Aabb64::from_center_half_extents(pos, ext),
            }],
            views: Vec::new(),
            adapter: None,
            dxc: None,
            debug_layer_messages: Vec::new(),
            timings_ms: SessionTimingsMs::default(),
        };

        // When physics is off and rotation is identity, none of the V0.3 keys appear in JSON.
        let v02_val = serde_json::to_value(&snap).unwrap();
        for key in [
            "physics",
            "physics_backend",
            "entity_rotations",
            "entity_physics",
            "initial_entity_params",
            "physics_contacts",
            "physics_stalled_chunks",
        ] {
            assert!(
                v02_val.get(key).is_none(),
                "V0.2 snapshot should omit default key '{key}'"
            );
        }

        // Now populate V0.3 rotation, runtime physics state, and initial authored params.
        let rot = Quat::from_euler_deg(0.0, 45.0, 0.0).to_xyzw();
        snap.set_entity_rotation("falling_box", rot);
        snap.timings_ms.physics = PhysicsConfig {
            enabled: true,
            backend: PhysicsBackendKind::Jolt,
            ..Default::default()
        };
        snap.timings_ms.physics_backend = Some(PhysicsBackendInfo {
            backend: PhysicsBackendKind::Jolt,
            backend_name: "JoltPhysics".to_string(),
            backend_version: "5.2.0".to_string(),
            double_precision: true,
            deterministic_order: true,
            notes: None,
        });
        snap.set_entity_physics_state(
            "falling_box",
            PhysicsBodyState {
                body_kind: PhysicsBodyKind::Dynamic,
                linear_velocity: DVec3::new(0.0, -3.2, 0.0),
                angular_velocity: DVec3::ZERO,
                sleeping: false,
                grounded: false,
                contacts: Vec::new(),
            },
        );
        snap.set_entity_initial_params(
            "falling_box",
            EntityInitialParams {
                position: DVec3::new(32.0, 2.5, 32.0),
                rotation: IDENTITY_ROTATION_XYZW,
                half_extents: ext,
                physics: Some(EntityPhysicsSpec {
                    body_kind: PhysicsBodyKind::Dynamic,
                    mass: Some(10.0),
                    restitution: 0.0,
                    lock_rotation: true,
                    ..Default::default()
                }),
            },
        );

        let encoded = serde_json::to_string(&snap).unwrap();
        let decoded: SnapshotManifest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded, snap);
        assert!(decoded.has_non_identity_rotations());
        assert!(decoded.has_physics_state());
        assert_eq!(
            decoded.entity_rotation("falling_box"),
            snap.entity_rotation("falling_box")
        );
        assert_eq!(
            decoded.entity_rotation("missing_entity"),
            IDENTITY_ROTATION_XYZW
        );

        // InspectedEntity omits identity rotation and absent physics/initial_params.
        let inspected = InspectedEntity {
            entity_id: "b".to_string(),
            home_chunk: ChunkCoord::new(0, 0),
            intersected_chunks: vec![ChunkCoord::new(0, 0)],
            mesh_hash: "box".to_string(),
            aabb: Aabb64::from_center_half_extents(pos, ext),
            rotation: IDENTITY_ROTATION_XYZW,
            physics_state: None,
            initial_params: None,
            fields: Vec::new(),
        };
        let iv = serde_json::to_value(&inspected).unwrap();
        assert!(iv.get("rotation").is_none());
        assert!(iv.get("physics_state").is_none());
        assert!(iv.get("initial_params").is_none());
    }
}
