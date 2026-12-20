use serde::{Deserialize, Serialize};

/// Pinned JoltPhysics upstream release tag.
pub const JOLT_VERSION: &str = "5.7.0";
/// Pinned JoltPhysics Git tag.
pub const JOLT_GIT_TAG: &str = "v5.7.0";
/// Pinned JoltPhysics Git commit SHA.
pub const JOLT_GIT_COMMIT: &str = "cf16769bb0ede9c45d57d06068ff0689e9702f5c";
/// Standard Vectis fixed physics timestep (60 Hz).
pub const DEFAULT_FIXED_DT_SECONDS: f64 = 1.0 / 60.0;
/// Identity quaternion in `[x, y, z, w]` layout.
pub const IDENTITY_QUAT: [f64; 4] = [0.0, 0.0, 0.0, 1.0];

/// Explicit backend version and build configuration metadata for M12+ regression reports.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendMetadata {
    pub backend_name: String,
    pub available: bool,
    pub jolt_version: String,
    pub jolt_git_tag: String,
    pub jolt_git_commit: String,
    pub jolt_abi_configuration: String,
    pub double_precision: bool,
    pub cross_platform_deterministic: bool,
    pub single_threaded_default: bool,
    pub target_triple: String,
    pub crate_version: String,
}

/// Configuration for creating a [`crate::JoltPhysicsWorld`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldConfig {
    /// Maximum rigid bodies in the world.
    pub max_bodies: u32,
    /// Number of body mutexes (0 = Jolt auto default).
    pub num_body_mutexes: u32,
    /// Maximum queued broad-phase body pairs.
    pub max_body_pairs: u32,
    /// Maximum contact constraints per step.
    pub max_contact_constraints: u32,
    /// Pre-allocated temporary allocator size in bytes (fallback to malloc if exceeded).
    pub temp_allocator_bytes: u32,
    /// Worker threads for Jolt job system. `0` (default) uses `JobSystemSingleThreaded`
    /// for strict deterministic execution.
    pub worker_threads: u32,
    /// Sub-steps per `PhysicsSystem::Update` call (default `1` at 60 Hz).
    pub collision_steps: u32,
    /// Solver velocity iterations (must be >= 2; default `10`).
    pub velocity_steps: u32,
    /// Solver position iterations (default `2`).
    pub position_steps: u32,
    /// Allow bodies to sleep when stationary (default `true`).
    pub allow_sleeping: bool,
    /// World gravity acceleration in m/s^2 (Y-up default `[0.0, -9.81, 0.0]`).
    pub gravity: [f64; 3],
    /// Optional local origin subtracted from external f64 coordinates before entering Jolt
    /// and added back when reading positions/contacts/AABBs/raycasts. Enables M14 comparison
    /// between native `JPH_DOUBLE_PRECISION` and local-origin shifting.
    pub world_origin: [f64; 3],
    /// Penetration slop in meters (default `0.002` m = 2 mm so resting bodies settle well within 1 cm).
    pub penetration_slop: f32,
    /// Speculative contact distance in meters (default `0.01` m).
    pub speculative_contact_distance: f32,
    /// Baumgarte position stabilization factor in `(0, 1]` (default `0.2`).
    pub baumgarte: f32,
    /// Time in seconds before a stationary body sleeps (default `0.5`).
    pub time_before_sleep: f32,
    /// Velocity threshold in m/s below which a body may sleep (default `0.03`).
    pub point_velocity_sleep_threshold: f32,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            max_bodies: 16_384,
            num_body_mutexes: 0,
            max_body_pairs: 16_384,
            max_contact_constraints: 16_384,
            temp_allocator_bytes: 10 * 1024 * 1024,
            worker_threads: 0,
            collision_steps: 1,
            velocity_steps: 10,
            position_steps: 2,
            allow_sleeping: true,
            gravity: [0.0, -9.81, 0.0],
            world_origin: [0.0, 0.0, 0.0],
            penetration_slop: 0.002,
            speculative_contact_distance: 0.01,
            baumgarte: 0.2,
            time_before_sleep: 0.5,
            point_velocity_sleep_threshold: 0.03,
        }
    }
}

/// Rigid body motion type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionType {
    Static,
    Kinematic,
    Dynamic,
}

/// Allowed degrees of freedom bitmask for non-static bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AllowedDofs {
    /// Full 6-DOF translation + rotation (M13+).
    All,
    /// Translation only, rotation locked on X/Y/Z (M12).
    TranslationOnly,
    /// Raw Jolt `EAllowedDOFs` bitmask (bits 0..2 = Tx/Ty/Tz, bits 3..5 = Rx/Ry/Rz; non-zero).
    Custom(u8),
}

impl AllowedDofs {
    pub const TRANSLATION_X: u8 = 0b000001;
    pub const TRANSLATION_Y: u8 = 0b000010;
    pub const TRANSLATION_Z: u8 = 0b000100;
    pub const ROTATION_X: u8 = 0b001000;
    pub const ROTATION_Y: u8 = 0b010000;
    pub const ROTATION_Z: u8 = 0b100000;
    pub const ALL_BITS: u8 = 0b111111;
    pub const TRANSLATION_ONLY_BITS: u8 = 0b000111;

    pub fn to_bits(self) -> u8 {
        match self {
            Self::All => Self::ALL_BITS,
            Self::TranslationOnly => Self::TRANSLATION_ONLY_BITS,
            Self::Custom(bits) => bits,
        }
    }
}

/// Object collision layers supporting M12–M16 (static geometry, dynamic props,
/// vehicles, characters, ragdoll limbs, and non-colliding/seated entities).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CollisionLayer {
    Static,
    Dynamic,
    Vehicle,
    Character,
    Ragdoll,
    NoCollide,
}

impl CollisionLayer {
    pub fn to_raw(self) -> u32 {
        match self {
            Self::Static => 0,
            Self::Dynamic => 1,
            Self::Vehicle => 2,
            Self::Character => 3,
            Self::Ragdoll => 4,
            Self::NoCollide => 5,
        }
    }
}

/// Collision detection quality for moving bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotionQuality {
    Discrete,
    LinearCast,
}

/// Collision group assignment backed by a registered Jolt `GroupFilterTable` (M16 ragdolls/seats).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CollisionGroupSpec {
    pub group_id: u32,
    pub sub_group_id: u32,
}

/// Child primitive inside a [`ColliderShape::Compound`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompoundChild {
    pub local_position: [f64; 3],
    pub local_rotation: [f64; 4],
    pub shape: ColliderShape,
}

/// Supported Jolt collision shapes covering M12–M16.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ColliderShape {
    /// Axis-aligned box in local space with positive half-extents `[hx, hy, hz]` in meters.
    Box { half_extents: [f64; 3] },
    /// Sphere with positive `radius` in meters.
    Sphere { radius: f64 },
    /// Y-aligned capsule with `half_height` (cylinder half-height, >= 0) and positive `radius`.
    Capsule { half_height: f64, radius: f64 },
    /// Convex hull built from 3D points (at least 4 non-coplanar points).
    ConvexHull { points: Vec<[f64; 3]> },
    /// Indexed triangle mesh for static geometry (floors, roads, ramps, curbs).
    TriangleMesh {
        vertices: Vec<[f64; 3]>,
        indices: Vec<[u32; 3]>,
    },
    /// Static compound of primitive child shapes (`Box`, `Sphere`, `Capsule`, `ConvexHull`).
    Compound { children: Vec<CompoundChild> },
}

/// Full rigid body descriptor with persistent Vectis `entity_id`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyDesc {
    pub entity_id: String,
    pub motion_type: MotionType,
    pub shape: ColliderShape,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    /// Optional explicit mass in kg (Dynamic bodies only; if `None`, computed from shape density).
    pub mass_kg: Option<f64>,
    /// Coefficient of restitution in `[0.0, 1.0]`.
    pub restitution: f64,
    /// Friction coefficient `>= 0.0`.
    pub friction: f64,
    pub linear_damping: f64,
    pub angular_damping: f64,
    pub gravity_factor: f64,
    pub allowed_dofs: AllowedDofs,
    /// Optional override; defaults to `Static` for static bodies and `Dynamic` otherwise.
    pub collision_layer: Option<CollisionLayer>,
    pub collision_group: Option<CollisionGroupSpec>,
    pub motion_quality: MotionQuality,
    pub allow_sleeping: bool,
    pub is_sensor: bool,
}

impl BodyDesc {
    /// Convenience constructor for a static box body (floor, wall, ramp).
    pub fn static_box(
        entity_id: impl Into<String>,
        position: [f64; 3],
        half_extents: [f64; 3],
    ) -> Self {
        Self {
            entity_id: entity_id.into(),
            motion_type: MotionType::Static,
            shape: ColliderShape::Box { half_extents },
            position,
            rotation: IDENTITY_QUAT,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            mass_kg: None,
            restitution: 0.0,
            friction: 0.5,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_factor: 1.0,
            allowed_dofs: AllowedDofs::All,
            collision_layer: Some(CollisionLayer::Static),
            collision_group: None,
            motion_quality: MotionQuality::Discrete,
            allow_sleeping: true,
            is_sensor: false,
        }
    }

    /// Convenience constructor for a dynamic box body.
    pub fn dynamic_box(
        entity_id: impl Into<String>,
        position: [f64; 3],
        half_extents: [f64; 3],
        mass_kg: f64,
    ) -> Self {
        Self {
            entity_id: entity_id.into(),
            motion_type: MotionType::Dynamic,
            shape: ColliderShape::Box { half_extents },
            position,
            rotation: IDENTITY_QUAT,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            mass_kg: Some(mass_kg),
            restitution: 0.0,
            friction: 0.5,
            linear_damping: 0.05,
            angular_damping: 0.05,
            gravity_factor: 1.0,
            allowed_dofs: AllowedDofs::All,
            collision_layer: Some(CollisionLayer::Dynamic),
            collision_group: None,
            motion_quality: MotionQuality::Discrete,
            allow_sleeping: true,
            is_sensor: false,
        }
    }

    /// Convenience constructor for a static triangle-mesh body (roads, ramps, curbs).
    pub fn static_mesh(
        entity_id: impl Into<String>,
        position: [f64; 3],
        vertices: Vec<[f64; 3]>,
        indices: Vec<[u32; 3]>,
    ) -> Self {
        Self {
            entity_id: entity_id.into(),
            motion_type: MotionType::Static,
            shape: ColliderShape::TriangleMesh { vertices, indices },
            position,
            rotation: IDENTITY_QUAT,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            mass_kg: None,
            restitution: 0.0,
            friction: 0.6,
            linear_damping: 0.0,
            angular_damping: 0.0,
            gravity_factor: 1.0,
            allowed_dofs: AllowedDofs::All,
            collision_layer: Some(CollisionLayer::Static),
            collision_group: None,
            motion_quality: MotionQuality::Discrete,
            allow_sleeping: true,
            is_sensor: false,
        }
    }

    /// Convenience constructor for a dynamic capsule body (character/ragdoll limb).
    pub fn dynamic_capsule(
        entity_id: impl Into<String>,
        position: [f64; 3],
        half_height: f64,
        radius: f64,
        mass_kg: f64,
    ) -> Self {
        Self {
            entity_id: entity_id.into(),
            motion_type: MotionType::Dynamic,
            shape: ColliderShape::Capsule {
                half_height,
                radius,
            },
            position,
            rotation: IDENTITY_QUAT,
            linear_velocity: [0.0; 3],
            angular_velocity: [0.0; 3],
            mass_kg: Some(mass_kg),
            restitution: 0.0,
            friction: 0.5,
            linear_damping: 0.05,
            angular_damping: 0.05,
            gravity_factor: 1.0,
            allowed_dofs: AllowedDofs::All,
            collision_layer: Some(CollisionLayer::Dynamic),
            collision_group: None,
            motion_quality: MotionQuality::Discrete,
            allow_sleeping: true,
            is_sensor: false,
        }
    }

    pub fn with_rotation(mut self, quat_xyzw: [f64; 4]) -> Self {
        self.rotation = quat_xyzw;
        self
    }

    pub fn with_restitution(mut self, restitution: f64) -> Self {
        self.restitution = restitution;
        self
    }

    pub fn with_friction(mut self, friction: f64) -> Self {
        self.friction = friction;
        self
    }

    pub fn with_locked_rotation(mut self, locked: bool) -> Self {
        self.allowed_dofs = if locked {
            AllowedDofs::TranslationOnly
        } else {
            AllowedDofs::All
        };
        self
    }

    pub fn with_collision_layer(mut self, layer: CollisionLayer) -> Self {
        self.collision_layer = Some(layer);
        self
    }

    pub fn with_collision_group(mut self, group_id: u32, sub_group_id: u32) -> Self {
        self.collision_group = Some(CollisionGroupSpec {
            group_id,
            sub_group_id,
        });
        self
    }

    pub fn effective_layer(&self) -> CollisionLayer {
        self.collision_layer.unwrap_or(match self.motion_type {
            MotionType::Static => CollisionLayer::Static,
            MotionType::Kinematic | MotionType::Dynamic => CollisionLayer::Dynamic,
        })
    }
}

/// Handle returned when a rigid body is added to a [`crate::JoltPhysicsWorld`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BodyHandle {
    pub entity_id: String,
    pub internal_key: u64,
    pub jolt_body_id: u32,
}

/// Snapshot of a rigid body's world-space physics state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BodyState {
    pub entity_id: String,
    pub motion_type: MotionType,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub aabb_min: [f64; 3],
    pub aabb_max: [f64; 3],
    pub is_active: bool,
}

/// Canonicalized contact pair between two persistent bodies (`entity_a <= entity_b`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactPair {
    pub entity_a: String,
    pub entity_b: String,
    pub sub_shape_a: u32,
    pub sub_shape_b: u32,
    pub world_point_a: [f64; 3],
    pub world_point_b: [f64; 3],
    /// Unit normal pointing from `entity_a` toward `entity_b` (separating direction for B).
    pub world_normal: [f64; 3],
    pub penetration_depth: f64,
    /// True when the contact persists between sleeping bodies (e.g. box resting on floor).
    pub is_sleeping: bool,
}

/// Exact narrow-phase raycast hit against a body's oriented shape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RaycastHit {
    pub entity_id: String,
    pub distance: f64,
    pub fraction: f64,
    pub world_point: [f64; 3],
    pub world_normal: [f64; 3],
}

/// Summary statistics returned from a single fixed simulation step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepStats {
    pub step_index: u64,
    pub dt_seconds: f64,
    pub active_body_count: usize,
    pub contact_count: usize,
    pub update_error_bits: u32,
}

/// World-space swing-twist joint descriptor (M16 ragdoll shoulders/hips/spine).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SwingTwistJointDesc {
    pub entity_a: String,
    pub entity_b: String,
    pub anchor: [f64; 3],
    pub twist_axis: [f64; 3],
    pub plane_axis: [f64; 3],
    pub normal_half_cone_rad: f32,
    pub plane_half_cone_rad: f32,
    pub twist_min_rad: f32,
    pub twist_max_rad: f32,
    pub max_friction_torque: f32,
}

/// World-space hinge joint descriptor (M16 ragdoll knees/elbows, doors).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HingeJointDesc {
    pub entity_a: String,
    pub entity_b: String,
    pub anchor: [f64; 3],
    pub hinge_axis: [f64; 3],
    pub normal_axis: [f64; 3],
    pub limits_min_rad: f32,
    pub limits_max_rad: f32,
    pub max_friction_torque: f32,
}

/// Per-step snapshot used for determinism verification and M12 regression reports.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepTraceEntry {
    pub step: u64,
    pub bodies: Vec<BodyState>,
    pub contacts: Vec<ContactPair>,
}

/// First mismatch reported when comparing repeated simulation runs step-by-step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeterminismDiff {
    pub run_index: usize,
    pub step: u64,
    pub field: String,
    pub detail: String,
}

/// Helper to construct a unit quaternion `[x, y, z, w]` from axis and angle in radians.
pub fn quat_from_axis_angle(axis: [f64; 3], angle_rad: f64) -> [f64; 4] {
    let len = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
    if !len.is_finite() || len <= 1e-12 || !angle_rad.is_finite() {
        return IDENTITY_QUAT;
    }
    let half = 0.5 * angle_rad;
    let s = half.sin() / len;
    [axis[0] * s, axis[1] * s, axis[2] * s, half.cos()]
}

/// Rotate a 3D vector by a unit quaternion `[x, y, z, w]`.
pub fn quat_rotate_vec3(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let tx = 2.0 * (q[1] * v[2] - q[2] * v[1]);
    let ty = 2.0 * (q[2] * v[0] - q[0] * v[2]);
    let tz = 2.0 * (q[0] * v[1] - q[1] * v[0]);
    [
        v[0] + q[3] * tx + (q[1] * tz - q[2] * ty),
        v[1] + q[3] * ty + (q[2] * tx - q[0] * tz),
        v[2] + q[3] * tz + (q[0] * ty - q[1] * tx),
    ]
}

// ============================================================================
// M15 Four-Wheeled Vehicle Types
// ============================================================================

/// Drivetrain layout for [`VehicleDesc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriveLayout {
    RearWheelDrive,
    FrontWheelDrive,
    AllWheelDrive,
}

impl DriveLayout {
    pub fn to_raw(self) -> u32 {
        match self {
            Self::RearWheelDrive => 0,
            Self::FrontWheelDrive => 1,
            Self::AllWheelDrive => 2,
        }
    }
}

/// Wheel-vs-road collision test mode for Jolt `VehicleConstraint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WheelCollisionMode {
    Ray,
    CastSphere,
    CastCylinder,
}

impl WheelCollisionMode {
    pub fn to_raw(self) -> u32 {
        match self {
            Self::Ray => 0,
            Self::CastSphere => 1,
            Self::CastCylinder => 2,
        }
    }
}

/// Per-wheel suspension, geometry, steering, and braking parameters (editable in `.vlayer` for M18).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WheelConfig {
    /// Suspension attachment hard-point in chassis local space (`+Z` forward, `+Y` up).
    pub attachment_point: [f64; 3],
    /// Minimum suspension length at full bump compression (meters).
    pub suspension_min_length: f64,
    /// Maximum suspension length at full droop extension (meters).
    pub suspension_max_length: f64,
    /// Preload length added to natural spring length (meters, >= 0).
    pub suspension_preload_length: f64,
    /// Suspension spring natural frequency in Hz (stiffness control).
    pub suspension_frequency: f64,
    /// Suspension damping ratio (0 = undamped, 1 = critically damped).
    pub suspension_damping: f64,
    /// Wheel tire radius in meters.
    pub radius: f64,
    /// Wheel tire width in meters.
    pub width: f64,
    /// Maximum steering angle in radians (0 for non-steerable rear wheels).
    pub max_steer_angle_rad: f64,
    /// Maximum foot-brake torque in N·m.
    pub max_brake_torque: f64,
    /// Maximum handbrake torque in N·m.
    pub max_handbrake_torque: f64,
    /// Multiplier on longitudinal tire friction curve (default `1.2`).
    pub longitudinal_friction: f64,
    /// Multiplier on lateral tire friction curve (default `1.3`).
    pub lateral_friction: f64,
    /// Rotational inertia of wheel in kg·m² (default `0.9`).
    pub inertia: f64,
}

/// Complete four-wheeled vehicle descriptor (`wheels` ordered `[FL, FR, RL, RR]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VehicleDesc {
    pub entity_id: String,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub chassis_half_extents: [f64; 3],
    pub center_of_mass_offset: [f64; 3],
    pub mass_kg: f64,
    pub max_pitch_roll_angle_rad: f64,
    pub engine_max_torque: f64,
    pub engine_min_rpm: f64,
    pub engine_max_rpm: f64,
    pub differential_ratio: f64,
    pub anti_roll_bar_stiffness: f64,
    pub drive_layout: DriveLayout,
    pub wheel_collision_mode: WheelCollisionMode,
    /// Canonical order: `[0]=FL, [1]=FR, [2]=RL, [3]=RR`.
    pub wheels: [WheelConfig; 4],
    /// Local seat offsets for M16 character entry/exit (at least 1 driver seat).
    pub seat_offsets: Vec<[f64; 3]>,
}

impl VehicleDesc {
    /// Well-tuned 4-wheel sedan baseline aligned to `+Z` forward, `+Y` up.
    ///
    /// At `position.y = 0.85`, chassis bottom sits at `0.50 m` and wheels (`radius = 0.35 m`,
    /// attachment `y = -0.10 m`, `max_length = 0.45 m`) rest cleanly on `y = 0.0` road.
    pub fn default_sedan(entity_id: impl Into<String>, position: [f64; 3]) -> Self {
        let make_wheel = |attachment_point: [f64; 3], is_front: bool| WheelConfig {
            attachment_point,
            suspension_min_length: 0.12,
            suspension_max_length: 0.45,
            suspension_preload_length: 0.0,
            suspension_frequency: 2.2,
            suspension_damping: 0.55,
            radius: 0.35,
            width: 0.24,
            max_steer_angle_rad: if is_front { 32.0_f64.to_radians() } else { 0.0 },
            max_brake_torque: 2600.0,
            max_handbrake_torque: if is_front { 0.0 } else { 5000.0 },
            longitudinal_friction: 1.25,
            lateral_friction: 1.35,
            inertia: 0.9,
        };
        Self {
            entity_id: entity_id.into(),
            position,
            rotation: IDENTITY_QUAT,
            chassis_half_extents: [0.92, 0.35, 2.15],
            center_of_mass_offset: [0.0, -0.32, 0.0],
            mass_kg: 1400.0,
            max_pitch_roll_angle_rad: 60.0_f64.to_radians(),
            engine_max_torque: 550.0,
            engine_min_rpm: 1000.0,
            engine_max_rpm: 6500.0,
            differential_ratio: 3.42,
            anti_roll_bar_stiffness: 1800.0,
            drive_layout: DriveLayout::AllWheelDrive,
            wheel_collision_mode: WheelCollisionMode::CastSphere,
            wheels: [
                make_wheel([-0.82, -0.10, 1.35], true),   // FL
                make_wheel([0.82, -0.10, 1.35], true),    // FR
                make_wheel([-0.82, -0.10, -1.35], false), // RL
                make_wheel([0.82, -0.10, -1.35], false),  // RR
            ],
            seat_offsets: vec![[-0.42, 0.15, 0.10], [0.42, 0.15, 0.10]],
        }
    }
}

/// Per-tick driver input applied to a vehicle at 60 Hz.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct VehicleInput {
    /// Forward/reverse throttle in `[-1.0, 1.0]`.
    pub throttle: f32,
    /// Foot brake pedal in `[0.0, 1.0]`.
    pub brake: f32,
    /// Steering input in `[-1.0, 1.0]` (`+1.0` = steer right, `-1.0` = steer left).
    pub steer: f32,
    /// Handbrake input in `[0.0, 1.0]`.
    pub handbrake: f32,
}

/// Per-wheel telemetry exported at each physics step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WheelState {
    pub grounded: bool,
    pub suspension_length: f64,
    /// Normalized compression in `[0.0, 1.0]` (`0` = full droop, `1` = full bump).
    pub suspension_compression: f64,
    pub contact_position: Option<[f64; 3]>,
    pub contact_normal: Option<[f64; 3]>,
    pub contact_entity_id: Option<String>,
    pub wheel_world_position: [f64; 3],
    pub wheel_world_rotation: [f64; 4],
    pub steer_angle_rad: f64,
    pub rotation_angle_rad: f64,
    pub angular_velocity: f64,
}

/// Full vehicle runtime telemetry for M15 driving, replay verification, and rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VehicleState {
    pub entity_id: String,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub speed_mps: f64,
    pub forward_speed_mps: f64,
    pub engine_rpm: f64,
    pub current_gear: i32,
    pub is_active: bool,
    pub wheels: [WheelState; 4],
}

// ============================================================================
// M16 Capsule Character & Constrained Ragdoll Types
// ============================================================================

/// Configuration for a capsule `CharacterVirtual` controller.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterDesc {
    pub entity_id: String,
    /// Initial foot position in world f64 coordinates (bottom of capsule sits at `position`).
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    /// Cylinder half-height (total height = `2 * (capsule_half_height + capsule_radius)`).
    pub capsule_half_height: f64,
    pub capsule_radius: f64,
    pub mass_kg: f64,
    pub max_strength: f64,
    pub max_slope_angle_rad: f64,
    /// Maximum stair/curb height handled automatically by `WalkStairs` (default `0.35 m`).
    pub step_up_height: f64,
    /// Downward snap distance keeping character grounded when walking off small steps.
    pub stick_to_floor_step_down: f64,
    pub collision_layer: CollisionLayer,
}

impl CharacterDesc {
    /// Humanoid capsule baseline (`1.76 m` total height, `0.30 m` radius, `0.35 m` step-up).
    pub fn default_humanoid(entity_id: impl Into<String>, foot_position: [f64; 3]) -> Self {
        Self {
            entity_id: entity_id.into(),
            position: foot_position,
            rotation: IDENTITY_QUAT,
            capsule_half_height: 0.58,
            capsule_radius: 0.30,
            mass_kg: 75.0,
            max_strength: 150.0,
            max_slope_angle_rad: 50.0_f64.to_radians(),
            step_up_height: 0.35,
            stick_to_floor_step_down: 0.45,
            collision_layer: CollisionLayer::Character,
        }
    }
}

/// Per-step character locomotion input.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct CharacterInput {
    /// Desired world-space horizontal velocity `[vx, vz]` in m/s.
    pub desired_velocity_xz: [f64; 2],
    /// Optional upward jump impulse velocity in m/s (applied when grounded and > 0).
    pub jump_velocity_y: f64,
    /// Optional facing quaternion update (`[x, y, z, w]`).
    pub rotation: Option<[f64; 4]>,
}

/// Ground support status reported by Jolt `CharacterVirtual`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CharacterGroundState {
    OnGround,
    OnSteepGround,
    NotSupported,
    InAir,
}

/// Strict mutually exclusive character control mode (guarantees zero dual control
/// and zero duplicate rigid bodies across all M16 state transitions).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum CharacterControlState {
    Walking,
    Seated {
        vehicle_id: String,
        seat_index: usize,
    },
    Ragdoll {
        limb_entity_ids: Vec<String>,
        constraint_ids: Vec<u64>,
    },
    Recovering,
}

/// Current character runtime state across walking, seated, and ragdoll modes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CharacterState {
    pub entity_id: String,
    pub control_state: CharacterControlState,
    /// Foot position when Walking/Seated, or pelvis world position when Ragdoll.
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub ground_state: CharacterGroundState,
    pub is_supported: bool,
    pub ground_entity_id: Option<String>,
    pub ground_position: Option<[f64; 3]>,
    pub ground_normal: Option<[f64; 3]>,
}

/// Configuration for spawning a constrained multi-body ragdoll from a character.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RagdollConfig {
    /// Dedicated Jolt `CollisionGroup` ID for limb self-collision filtering.
    pub collision_group_id: u32,
    pub total_mass_kg: f64,
    pub joint_friction_torque: f32,
    pub spine_cone_limit_rad: f32,
    pub neck_cone_limit_rad: f32,
    pub shoulder_cone_limit_rad: f32,
    pub hip_hinge_min_rad: f32,
    pub hip_hinge_max_rad: f32,
}

impl Default for RagdollConfig {
    fn default() -> Self {
        Self {
            collision_group_id: 100,
            total_mass_kg: 75.0,
            joint_friction_torque: 2.0,
            spine_cone_limit_rad: 0.50,
            neck_cone_limit_rad: 0.55,
            shoulder_cone_limit_rad: 1.05,
            hip_hinge_min_rad: -1.20,
            hip_hinge_max_rad: 0.65,
        }
    }
}

/// Individual limb state in an active ragdoll.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RagdollLimbState {
    pub limb_name: String,
    pub entity_id: String,
    pub body_state: BodyState,
}

/// Full active ragdoll snapshot (7 articulated capsule limbs + 6 bounded Jolt joints).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RagdollState {
    pub character_id: String,
    pub collision_group_id: u32,
    pub constraint_ids: Vec<u64>,
    pub limbs: Vec<RagdollLimbState>,
}
