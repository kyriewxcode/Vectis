//! Shared V0.3 driving, character, and ragdoll simulation harness.
//!
//! Used by `vectis drive` (interactive viewport), `vectis demo-v03` (headless
//! end-to-end verification + screenshots), and `vectis bench-drive` (1080p/1440p
//! physics-off vs physics-on benchmark).
#![allow(dead_code)]

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use vectis_math::{Aabb64, ChunkCoord, DVec3, Obb64, Quat};
#[cfg(feature = "jolt")]
use vectis_protocol::IDENTITY_ROTATION_XYZW;
use vectis_protocol::{
    ErrorCode, PhysicsBodyKind, PhysicsColliderShape, ProtocolError, SnapshotEntityRecord,
};
#[cfg(feature = "jolt")]
use vectis_render::controls::{FollowCamera, RenderPose};
use vectis_render::scene::Library;
use vectis_world::{load_baked_chunk, ChunkStaticInstance, WorldManifest};

#[cfg(feature = "jolt")]
use std::time::Instant;
#[cfg(feature = "jolt")]
use vectis_physics_jolt::{
    quat_rotate_vec3, BackendMetadata, BodyDesc, CharacterControlState, CharacterDesc,
    CharacterGroundState, CharacterInput, CharacterState, ColliderShape, ContactPair,
    JoltPhysicsWorld, RagdollConfig, RagdollState, VehicleDesc, VehicleInput, VehicleState,
    WorldConfig, DEFAULT_FIXED_DT_SECONDS,
};
#[cfg(feature = "jolt")]
use vectis_render::diagnostics::{CollisionDebugData, DebugShape};

pub const WHEEL_SUFFIXES: [&str; 4] = ["fl", "fr", "rl", "rr"];

/// Exact 7 ragdoll limb names, capsule `(half_height, radius)`, and visual RGB tint,
/// matching `vectis_physics_jolt::JoltPhysicsWorld::character_trigger_ragdoll`.
pub const RAGDOLL_LIMB_SPECS: [(&str, f64, f64, [f32; 3]); 7] = [
    ("pelvis", 0.08, 0.15, [0.16, 0.34, 0.72]),
    ("torso", 0.16, 0.16, [0.18, 0.52, 0.88]),
    ("head", 0.05, 0.12, [0.92, 0.74, 0.58]),
    ("left_arm", 0.20, 0.07, [0.22, 0.58, 0.92]),
    ("right_arm", 0.20, 0.07, [0.22, 0.58, 0.92]),
    ("left_leg", 0.34, 0.09, [0.14, 0.26, 0.48]),
    ("right_leg", 0.34, 0.09, [0.14, 0.26, 0.48]),
];

/// Out-of-frustum parking position for inactive visual slots (e.g. seated character or dormant ragdoll).
pub const PARKED_POS: DVec3 = DVec3::new(-500.0, -500.0, -500.0);
pub const PARKED_HALF_EXTENTS: DVec3 = DVec3::new(0.05, 0.05, 0.05);

/// Per-chunk procedural road collision slabs in `examples/driving_city` match `shaders/city.hlsl`
/// `streetSurface` at `y = 0.0 m`. Omitting them from the visual renderer lets `SkyPS` draw
/// antialiased asphalt, lane lines, crosswalks, and cascaded shadows while Jolt keeps them solid.
pub fn is_sky_ground_collider(entity_id: &str) -> bool {
    entity_id.starts_with("ground_chunk_")
}

pub fn wheel_entity_id(vehicle_id: &str, idx: usize) -> String {
    format!("{vehicle_id}__wheel_{}", WHEEL_SUFFIXES[idx])
}

pub fn ragdoll_limb_entity_id(character_id: &str, idx: usize) -> String {
    format!(
        "{character_id}__ragdoll_{idx}_{}",
        RAGDOLL_LIMB_SPECS[idx].0
    )
}

/// Register the 4 wheel and 7 ragdoll visual sub-entity IDs in `Library::ids` before creating `Renderer`.
pub fn register_dynamic_visual_ids(
    library: &mut Library,
    vehicle_id: Option<&str>,
    character_id: Option<&str>,
) {
    let mut next_id = library.ids.values().copied().max().unwrap_or(0) + 1;
    if let Some(vid) = vehicle_id {
        for idx in 0..4 {
            let id = wheel_entity_id(vid, idx);
            library.ids.entry(id).or_insert_with(|| {
                let assigned = next_id;
                next_id += 1;
                assigned
            });
        }
    }
    if let Some(cid) = character_id {
        for idx in 0..RAGDOLL_LIMB_SPECS.len() {
            let id = ragdoll_limb_entity_id(cid, idx);
            library.ids.entry(id).or_insert_with(|| {
                let assigned = next_id;
                next_id += 1;
                assigned
            });
        }
    }
}

/// Diagnostic error returned when a Jolt physics subcommand runs on a `--no-default-features` build.
pub fn jolt_unavailable_error() -> anyhow::Error {
    ProtocolError::new(
        ErrorCode::PhysicsBackendUnavailable,
        "Jolt physics backend ('jolt' feature) is not compiled into this vectis binary; rebuild with `--features jolt` (default)",
    )
    .into()
}

/// Recorded 60 Hz M15 driving input segment (matches `examples/driving_city/tracks/v03_drive_track.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriveTrackSegment {
    pub name: String,
    pub start_tick: u64,
    pub end_tick: u64,
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub handbrake: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriveTrackFile {
    pub schema_version: u32,
    pub world: String,
    pub vehicle_entity_id: String,
    pub fixed_dt_hz: u32,
    pub total_ticks: u64,
    #[serde(default)]
    pub description: String,
    pub segments: Vec<DriveTrackSegment>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DriveControlInput {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub handbrake: f32,
}

impl DriveTrackFile {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("failed to read drive track {}", path.display()))?;
        let track: Self = serde_json::from_str(&raw)
            .with_context(|| format!("failed to parse drive track {}", path.display()))?;
        ensure!(track.total_ticks > 0, "drive track has 0 ticks");
        ensure!(!track.segments.is_empty(), "drive track has no segments");
        Ok(track)
    }

    pub fn default_path_for_world(world_file: &Path) -> Option<PathBuf> {
        let candidate = world_file
            .parent()?
            .join("tracks")
            .join("v03_drive_track.json");
        candidate.exists().then_some(candidate)
    }

    pub fn input_at_tick(&self, tick: u64) -> DriveControlInput {
        for seg in &self.segments {
            if tick >= seg.start_tick && tick < seg.end_tick {
                return DriveControlInput {
                    throttle: seg.throttle,
                    brake: seg.brake,
                    steer: seg.steer,
                    handbrake: seg.handbrake,
                };
            }
        }
        DriveControlInput {
            throttle: 0.0,
            brake: 1.0,
            steer: 0.0,
            handbrake: 1.0,
        }
    }

    pub fn segment_name_at_tick(&self, tick: u64) -> &str {
        for seg in &self.segments {
            if tick >= seg.start_tick && tick < seg.end_tick {
                return &seg.name;
            }
        }
        "stopped"
    }
}

/// Load all baked `.vchunk` instances with full authored rotation and `EntityPhysicsSpec`.
pub fn load_baked_instances(dir: &Path, world: &WorldManifest) -> Result<Vec<ChunkStaticInstance>> {
    let mut out = Vec::new();
    for &c in &world.chunks {
        let chunk = load_baked_chunk(dir, world, c)?.context("missing baked chunk")?;
        out.extend(chunk.instances);
    }
    out.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
    ensure!(
        out.len() == world.entity_chunk_index.len(),
        "baked instance count mismatch ({} != {})",
        out.len(),
        world.entity_chunk_index.len()
    );
    Ok(out)
}

pub fn clamped_home_chunk(pos: DVec3, chunk_size: f64, chunks: &[ChunkCoord]) -> ChunkCoord {
    let c = ChunkCoord::from_world_pos(pos, chunk_size);
    if chunks.binary_search(&c).is_ok() {
        return c;
    }
    chunks
        .iter()
        .copied()
        .min_by(|a, b| {
            let da = (a.origin(chunk_size) - pos).length_squared();
            let db = (b.origin(chunk_size) - pos).length_squared();
            da.total_cmp(&db)
        })
        .unwrap_or(ChunkCoord::new(0, 0))
}

pub fn rotated_aabb(center: DVec3, half_extents: DVec3, rotation: [f64; 4]) -> Aabb64 {
    Obb64::new(center, half_extents, Quat::from_xyzw(rotation)).world_aabb()
}

#[allow(clippy::too_many_arguments)]
pub fn make_entity_record(
    entity_id: &str,
    asset: &str,
    mesh_hash: &str,
    position: DVec3,
    half_extents: DVec3,
    rotation: [f64; 4],
    color: [f32; 3],
    chunk_size: f64,
    chunks: &[ChunkCoord],
) -> SnapshotEntityRecord {
    let home_chunk = clamped_home_chunk(position, chunk_size, chunks);
    let aabb = rotated_aabb(position, half_extents, rotation);
    SnapshotEntityRecord {
        entity_id: entity_id.to_string(),
        home_chunk,
        intersected_chunks: vec![home_chunk],
        asset: asset.to_string(),
        mesh_hash: mesh_hash.to_string(),
        position,
        half_extents,
        color,
        aabb,
    }
}

/// Identify primary vehicle and character IDs from authored baked instances.
pub fn detect_actors(instances: &[ChunkStaticInstance]) -> (Option<String>, Option<String>) {
    let vehicle_id = instances
        .iter()
        .find(|i| i.physics.as_ref().is_some_and(|p| p.suspension.is_some()))
        .or_else(|| instances.iter().find(|i| i.entity_id == "sedan_01"))
        .map(|i| i.entity_id.clone());

    let character_id = instances
        .iter()
        .find(|i| {
            i.physics.as_ref().is_some_and(|p| {
                p.body_kind == PhysicsBodyKind::Kinematic
                    && matches!(p.collider, Some(PhysicsColliderShape::Capsule { .. }))
            })
        })
        .or_else(|| instances.iter().find(|i| i.entity_id == "driver_01"))
        .map(|i| i.entity_id.clone());

    (vehicle_id, character_id)
}

/// Serializable per-wheel telemetry snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WheelTelemetry {
    pub name: String,
    pub grounded: bool,
    pub suspension_length: f64,
    pub suspension_compression: f64,
    pub steer_angle_deg: f64,
    pub rotation_angle_rad: f64,
    pub angular_velocity: f64,
    pub contact_entity_id: Option<String>,
    pub world_position: [f64; 3],
    pub world_rotation: [f64; 4],
}

/// Serializable per-tick telemetry record for `demo-v03`, HUD, and regression inspection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DriveTickTelemetry {
    pub tick: u64,
    pub phase: String,
    pub control_mode: String,
    pub physics_step_ms: f64,
    pub vehicle_position: [f64; 3],
    pub vehicle_rotation: [f64; 4],
    pub vehicle_speed_mps: f64,
    pub vehicle_forward_speed_mps: f64,
    pub engine_rpm: f64,
    pub gear: i32,
    pub wheels: Vec<WheelTelemetry>,
    pub character_foot_position: [f64; 3],
    pub character_ground_state: String,
    pub character_ground_entity: Option<String>,
    pub chunk_coord: [i32; 2],
    pub active_colliders: usize,
    pub live_body_count: usize,
    pub constraint_count: usize,
    pub contact_count: usize,
}

/// Pre-recorded single frame of visual dynamic poses + chase camera (used by `bench-drive --physics off`).
#[derive(Debug, Clone)]
pub struct RecordedFramePose {
    pub tick: u64,
    pub eye: DVec3,
    pub target: DVec3,
    pub vehicle_pos: DVec3,
    pub speed_mps: f64,
    pub chunk_coord: [i32; 2],
    pub dynamic_entities: Vec<SnapshotEntityRecord>,
    pub dynamic_rotations: BTreeMap<String, [f64; 4]>,
}

/// Analytic fallback driving corridor route when compiled without the `jolt` feature.
pub fn analytic_corridor_pose(
    frame_idx: u64,
    total_frames: u64,
    chunk_size: f64,
    chunks: &[ChunkCoord],
    vehicle_template: Option<&ChunkStaticInstance>,
) -> RecordedFramePose {
    let t = (frame_idx as f64) / (total_frames.max(1) as f64);
    // Leg 1 (0..0.72): West Ave from x=48..256 at z=256 facing +X; Leg 2 (0.72..1.0): turn south to z=216.
    let (pos, yaw_rad, speed) = if t < 0.72 {
        let u = t / 0.72;
        let x = 48.0 + u * (256.0 - 48.0);
        let y = if (134.0..=162.0).contains(&x) {
            let d = (x - 148.0).abs();
            0.85 + (1.39 * (1.0 - (d / 14.0).clamp(0.0, 1.0)))
        } else {
            0.85
        };
        (DVec3::new(x, y, 256.0), std::f64::consts::FRAC_PI_2, 16.0)
    } else {
        let u = (t - 0.72) / 0.28;
        let x = 256.0 + (u * 4.0).min(4.0);
        let z = 256.0 - u * 40.0;
        let yaw = std::f64::consts::FRAC_PI_2 + (u * 3.0).min(1.0) * std::f64::consts::FRAC_PI_2;
        (DVec3::new(x, 0.85, z), yaw, (1.0 - u) * 10.0)
    };
    let q = Quat::from_euler_deg(0.0, yaw_rad.to_degrees(), 0.0);
    let fwd = q.rotate_vec3(DVec3::UNIT_Z);
    let eye = pos - fwd.scale(7.5) + DVec3::UNIT_Y.scale(2.8);
    let target = pos + fwd.scale(3.0) + DVec3::UNIT_Y.scale(1.1);
    let cc = clamped_home_chunk(pos, chunk_size, chunks);

    let mut dynamic_entities = Vec::new();
    let mut dynamic_rotations = BTreeMap::new();
    if let Some(vt) = vehicle_template {
        let rot = q.to_xyzw();
        dynamic_entities.push(make_entity_record(
            &vt.entity_id,
            &vt.asset,
            &vt.mesh_hash,
            pos,
            vt.half_extents,
            rot,
            vt.color,
            chunk_size,
            chunks,
        ));
        dynamic_rotations.insert(vt.entity_id.clone(), rot);
    }

    RecordedFramePose {
        tick: frame_idx,
        eye,
        target,
        vehicle_pos: pos,
        speed_mps: speed,
        chunk_coord: [cc.x, cc.z],
        dynamic_entities,
        dynamic_rotations,
    }
}

// ============================================================================
// Live Jolt Physics Simulation Engine (gated on `feature = "jolt"`)
// ============================================================================

#[cfg(feature = "jolt")]
#[derive(Clone)]
struct DynamicVisualSlot {
    entity_id: String,
    asset: String,
    mesh_hash: String,
    half_extents: DVec3,
    color: [f32; 3],
    prev: RenderPose,
    curr: RenderPose,
    active: bool,
}

#[cfg(feature = "jolt")]
impl DynamicVisualSlot {
    fn new(
        entity_id: String,
        asset: String,
        mesh_hash: String,
        half_extents: DVec3,
        color: [f32; 3],
        initial: RenderPose,
        active: bool,
    ) -> Self {
        Self {
            entity_id,
            asset,
            mesh_hash,
            half_extents,
            color,
            prev: initial,
            curr: initial,
            active,
        }
    }

    fn set_pose(&mut self, pos: DVec3, rot: [f64; 4], active: bool) {
        if !self.active && active {
            // Avoid interpolating from parked [-500, -500, -500] on spawn!
            let p = RenderPose::new(pos, rot);
            self.prev = p;
            self.curr = p;
        } else if active {
            self.prev = self.curr;
            self.curr = RenderPose::new(pos, rot);
        } else {
            let parked = RenderPose::new(PARKED_POS, IDENTITY_ROTATION_XYZW);
            self.prev = parked;
            self.curr = parked;
        }
        self.active = active;
    }

    fn snap_pose(&mut self, pos: DVec3, rot: [f64; 4], active: bool) {
        let p = if active {
            RenderPose::new(pos, rot)
        } else {
            RenderPose::new(PARKED_POS, IDENTITY_ROTATION_XYZW)
        };
        self.prev = p;
        self.curr = p;
        self.active = active;
    }

    fn interpolated_record(
        &self,
        alpha: f64,
        chunk_size: f64,
        chunks: &[ChunkCoord],
    ) -> (SnapshotEntityRecord, [f64; 4]) {
        if !self.active {
            let rec = make_entity_record(
                &self.entity_id,
                &self.asset,
                &self.mesh_hash,
                PARKED_POS,
                PARKED_HALF_EXTENTS,
                IDENTITY_ROTATION_XYZW,
                self.color,
                chunk_size,
                chunks,
            );
            return (rec, IDENTITY_ROTATION_XYZW);
        }
        let pose = RenderPose::interpolate(self.prev, self.curr, alpha);
        let rec = make_entity_record(
            &self.entity_id,
            &self.asset,
            &self.mesh_hash,
            pose.position,
            self.half_extents,
            pose.rotation,
            self.color,
            chunk_size,
            chunks,
        );
        (rec, pose.rotation)
    }
}

#[cfg(feature = "jolt")]
pub struct DriveSim {
    pub world: JoltPhysicsWorld,
    pub manifest: WorldManifest,
    pub instances: Vec<ChunkStaticInstance>,
    pub vehicle_id: String,
    pub character_id: String,
    pub dynamic_prop_ids: Vec<String>,
    pub vehicle_desc: VehicleDesc,
    pub character_desc: CharacterDesc,
    pub character_center_offset_y: f64,
    pub follow_cam: FollowCamera,
    pub tick: u64,
    pub last_physics_step_ms: f64,
    pub static_collider_count: usize,
    pub missing_chunk_stalls: u64,
    box_mesh_hash: String,
    slots: BTreeMap<String, DynamicVisualSlot>,
}

#[cfg(feature = "jolt")]
impl DriveSim {
    /// Build a live deterministic Jolt simulation from a baked world manifest and chunk instances.
    pub fn from_baked(
        manifest: WorldManifest,
        instances: Vec<ChunkStaticInstance>,
    ) -> Result<Self> {
        let (vehicle_opt, character_opt) = detect_actors(&instances);
        let vehicle_id = vehicle_opt.context("world has no vehicle entity (sedan_01)")?;
        let character_id = character_opt.context("world has no character entity (driver_01)")?;

        let box_mesh_hash = manifest
            .shared_meshes
            .get("builtin:box")
            .cloned()
            .or_else(|| {
                instances
                    .iter()
                    .find(|i| i.asset == "builtin:box")
                    .map(|i| i.mesh_hash.clone())
            })
            .context("world is missing builtin:box shared mesh hash")?;

        let gravity = manifest
            .physics
            .as_ref()
            .map(|p| p.gravity)
            .unwrap_or([0.0, -9.81, 0.0]);
        let mut world = JoltPhysicsWorld::new(WorldConfig {
            gravity,
            ..WorldConfig::default()
        })?;

        let mut static_and_dynamic_bodies = Vec::new();
        let mut dynamic_prop_ids = Vec::new();
        let mut vehicle_inst: Option<&ChunkStaticInstance> = None;
        let mut character_inst: Option<&ChunkStaticInstance> = None;
        let mut static_collider_count = 0usize;

        for inst in &instances {
            if inst.entity_id == vehicle_id {
                vehicle_inst = Some(inst);
                continue;
            }
            if inst.entity_id == character_id {
                character_inst = Some(inst);
                continue;
            }
            let Some(phys) = &inst.physics else {
                continue;
            };
            let shape = match &phys.collider {
                Some(PhysicsColliderShape::Box { half_extents }) => ColliderShape::Box {
                    half_extents: [half_extents.x, half_extents.y, half_extents.z],
                },
                Some(PhysicsColliderShape::Sphere { radius }) => {
                    ColliderShape::Sphere { radius: *radius }
                }
                Some(PhysicsColliderShape::Capsule {
                    radius,
                    half_height,
                }) => ColliderShape::Capsule {
                    half_height: *half_height,
                    radius: *radius,
                },
                Some(PhysicsColliderShape::Mesh) | None => ColliderShape::Box {
                    half_extents: [
                        inst.half_extents.x,
                        inst.half_extents.y,
                        inst.half_extents.z,
                    ],
                },
            };
            let pos = [
                inst.world_position.x,
                inst.world_position.y,
                inst.world_position.z,
            ];
            let mut desc = match phys.body_kind {
                PhysicsBodyKind::Static => {
                    static_collider_count += 1;
                    BodyDesc::static_box(&inst.entity_id, pos, [1.0, 1.0, 1.0])
                }
                PhysicsBodyKind::Dynamic => {
                    dynamic_prop_ids.push(inst.entity_id.clone());
                    BodyDesc::dynamic_box(
                        &inst.entity_id,
                        pos,
                        [1.0, 1.0, 1.0],
                        phys.mass.unwrap_or(50.0),
                    )
                }
                PhysicsBodyKind::Kinematic => {
                    let mut b = BodyDesc::static_box(&inst.entity_id, pos, [1.0, 1.0, 1.0]);
                    b.motion_type = vectis_physics_jolt::MotionType::Kinematic;
                    b
                }
            };
            desc.shape = shape;
            desc.rotation = inst.rotation;
            desc.restitution = phys.restitution;
            desc.friction = phys.friction;
            desc.linear_damping = phys.linear_damping;
            desc.angular_damping = phys.angular_damping;
            desc = desc.with_locked_rotation(phys.lock_rotation);
            if let Some(lv) = phys.initial_linear_velocity {
                desc.linear_velocity = [lv.x, lv.y, lv.z];
            }
            if let Some(av) = phys.initial_angular_velocity {
                desc.angular_velocity = [av.x, av.y, av.z];
            }
            static_and_dynamic_bodies.push(desc);
        }

        world.add_bodies_sorted(&static_and_dynamic_bodies)?;

        // Build VehicleDesc directly from authored KDL parameters so layer overrides take effect.
        let v_inst = vehicle_inst.context("vehicle instance missing")?;
        let mut vehicle_desc = VehicleDesc::default_sedan(
            &v_inst.entity_id,
            [
                v_inst.world_position.x,
                v_inst.world_position.y,
                v_inst.world_position.z,
            ],
        );
        vehicle_desc.rotation = v_inst.rotation;
        vehicle_desc.chassis_half_extents = [
            v_inst.half_extents.x,
            v_inst.half_extents.y,
            v_inst.half_extents.z,
        ];
        if let Some(phys) = &v_inst.physics {
            if let Some(mass) = phys.mass {
                vehicle_desc.mass_kg = mass;
            }
            if let Some(susp) = &phys.suspension {
                vehicle_desc.engine_max_torque = susp.max_drive_torque;
                let max_len = (0.12 + susp.max_travel).max(0.15);
                for (wi, w) in vehicle_desc.wheels.iter_mut().enumerate() {
                    w.suspension_min_length = 0.12;
                    w.suspension_max_length = max_len;
                    w.suspension_frequency = susp.stiffness;
                    w.suspension_damping = susp.damping;
                    w.radius = susp.wheel_radius;
                    w.width = susp.wheel_width;
                    w.max_brake_torque = susp.max_brake_torque;
                    if wi < 2 {
                        w.max_steer_angle_rad = susp.max_steer_deg.to_radians();
                    }
                }
            }
        }
        world.add_vehicle(&vehicle_desc)?;

        // Build CharacterDesc from authored KDL, converting capsule center -> Jolt foot position!
        let c_inst = character_inst.context("character instance missing")?;
        let (cap_radius, cap_half_height) =
            match c_inst.physics.as_ref().and_then(|p| p.collider.as_ref()) {
                Some(PhysicsColliderShape::Capsule {
                    radius,
                    half_height,
                }) => (*radius, *half_height),
                _ => (0.30, 0.58),
            };
        let character_center_offset_y = cap_half_height + cap_radius;
        let foot_y = (c_inst.world_position.y - character_center_offset_y).max(0.0);
        let mut character_desc = CharacterDesc::default_humanoid(
            &c_inst.entity_id,
            [c_inst.world_position.x, foot_y, c_inst.world_position.z],
        );
        character_desc.capsule_radius = cap_radius;
        character_desc.capsule_half_height = cap_half_height;
        character_desc.rotation = c_inst.rotation;
        if let Some(mass) = c_inst.physics.as_ref().and_then(|p| p.mass) {
            character_desc.mass_kg = mass;
        }
        world.add_character(&character_desc)?;
        world.optimize_broad_phase()?;

        // Initialize dynamic visual slots for chassis, 4 wheels, character, 7 ragdoll limbs, and dynamic props.
        let mut slots = BTreeMap::new();
        let v_state = world.vehicle_state(&vehicle_id)?;
        slots.insert(
            vehicle_id.clone(),
            DynamicVisualSlot::new(
                vehicle_id.clone(),
                v_inst.asset.clone(),
                v_inst.mesh_hash.clone(),
                v_inst.half_extents,
                v_inst.color,
                RenderPose::new(DVec3::from_array(v_state.position), v_state.rotation),
                true,
            ),
        );

        let wheel_half_extents = DVec3::new(
            vehicle_desc.wheels[0].width * 0.5,
            vehicle_desc.wheels[0].radius,
            vehicle_desc.wheels[0].radius,
        );
        for (idx, w) in v_state.wheels.iter().enumerate() {
            let wid = wheel_entity_id(&vehicle_id, idx);
            slots.insert(
                wid.clone(),
                DynamicVisualSlot::new(
                    wid,
                    "builtin:box".to_string(),
                    box_mesh_hash.clone(),
                    wheel_half_extents,
                    [0.11, 0.12, 0.14],
                    RenderPose::new(
                        DVec3::from_array(w.wheel_world_position),
                        w.wheel_world_rotation,
                    ),
                    true,
                ),
            );
        }

        let c_state = world.character_state(&character_id)?;
        let c_center = DVec3::new(
            c_state.position[0],
            c_state.position[1] + character_center_offset_y,
            c_state.position[2],
        );
        slots.insert(
            character_id.clone(),
            DynamicVisualSlot::new(
                character_id.clone(),
                c_inst.asset.clone(),
                c_inst.mesh_hash.clone(),
                c_inst.half_extents,
                c_inst.color,
                RenderPose::new(c_center, c_state.rotation),
                true,
            ),
        );

        for (idx, &(_, half_h, radius, color)) in RAGDOLL_LIMB_SPECS.iter().enumerate() {
            let lid = ragdoll_limb_entity_id(&character_id, idx);
            slots.insert(
                lid.clone(),
                DynamicVisualSlot::new(
                    lid,
                    "builtin:box".to_string(),
                    box_mesh_hash.clone(),
                    DVec3::new(radius, half_h + radius, radius),
                    color,
                    RenderPose::new(PARKED_POS, IDENTITY_ROTATION_XYZW),
                    false,
                ),
            );
        }

        for pid in &dynamic_prop_ids {
            let p_inst = instances
                .iter()
                .find(|i| &i.entity_id == pid)
                .context("dynamic prop instance missing")?;
            let p_state = world.body_state(pid)?;
            slots.insert(
                pid.clone(),
                DynamicVisualSlot::new(
                    pid.clone(),
                    p_inst.asset.clone(),
                    p_inst.mesh_hash.clone(),
                    p_inst.half_extents,
                    p_inst.color,
                    RenderPose::new(DVec3::from_array(p_state.position), p_state.rotation),
                    true,
                ),
            );
        }

        let mut follow_cam = FollowCamera::default();
        let v_fwd = DVec3::from_array(quat_rotate_vec3(v_state.rotation, [0.0, 0.0, 1.0]));
        follow_cam.snap(DVec3::from_array(v_state.position), v_fwd);

        Ok(Self {
            world,
            manifest,
            instances,
            vehicle_id,
            character_id,
            dynamic_prop_ids,
            vehicle_desc,
            character_desc,
            character_center_offset_y,
            follow_cam,
            tick: 0,
            last_physics_step_ms: 0.0,
            static_collider_count,
            missing_chunk_stalls: 0,
            box_mesh_hash,
            slots,
        })
    }

    pub fn backend_metadata() -> BackendMetadata {
        vectis_physics_jolt::backend_metadata()
    }

    pub fn dynamic_entity_count(&self) -> usize {
        self.slots.len()
    }

    pub fn static_visual_count(&self, hide_sky_ground: bool) -> usize {
        self.instances
            .iter()
            .filter(|i| {
                !self.slots.contains_key(&i.entity_id)
                    && !(hide_sky_ground && is_sky_ground_collider(&i.entity_id))
            })
            .count()
    }

    /// Build the full initial scene entity list and rotations map for `Renderer::update_with_rotations`.
    pub fn initial_scene_records(
        &self,
        hide_sky_ground: bool,
    ) -> (Vec<SnapshotEntityRecord>, BTreeMap<String, [f64; 4]>) {
        let mut records = Vec::with_capacity(self.instances.len() + 11);
        let mut rotations = BTreeMap::new();
        for inst in &self.instances {
            if self.slots.contains_key(&inst.entity_id) {
                continue;
            }
            if hide_sky_ground && is_sky_ground_collider(&inst.entity_id) {
                continue;
            }
            records.push(inst.to_snapshot_record());
            if !vectis_protocol::is_identity_rotation(&inst.rotation) {
                rotations.insert(inst.entity_id.clone(), inst.rotation);
            }
        }
        let (dyn_records, dyn_rots) = self.interpolated_dynamic_updates(1.0);
        records.extend(dyn_records);
        rotations.extend(dyn_rots);
        records.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
        (records, rotations)
    }

    /// Build interpolated dynamic visual entity records for fast `Renderer::update_dynamic_instances`.
    pub fn interpolated_dynamic_updates(
        &self,
        alpha: f64,
    ) -> (Vec<SnapshotEntityRecord>, BTreeMap<String, [f64; 4]>) {
        let mut records = Vec::with_capacity(self.slots.len());
        let mut rotations = BTreeMap::new();
        for slot in self.slots.values() {
            let (rec, rot) =
                slot.interpolated_record(alpha, self.manifest.chunk_size, &self.manifest.chunks);
            rotations.insert(rec.entity_id.clone(), rot);
            records.push(rec);
        }
        (records, rotations)
    }

    pub fn vehicle_state(&self) -> Result<VehicleState> {
        Ok(self.world.vehicle_state(&self.vehicle_id)?)
    }

    pub fn character_state(&self) -> Result<CharacterState> {
        Ok(self.world.character_state(&self.character_id)?)
    }

    pub fn ragdoll_state(&self) -> Result<Option<RagdollState>> {
        Ok(self.world.character_ragdoll_state(&self.character_id)?)
    }

    pub fn control_mode_label(&self) -> &'static str {
        match self.world.character_state(&self.character_id) {
            Ok(st) => match st.control_state {
                CharacterControlState::Walking => "WALKING",
                CharacterControlState::Seated { .. } => "SEATED",
                CharacterControlState::Ragdoll { .. } => "RAGDOLL",
                CharacterControlState::Recovering => "RECOVERING",
            },
            Err(_) => "UNKNOWN",
        }
    }

    pub fn is_seated(&self) -> bool {
        matches!(
            self.world
                .character_state(&self.character_id)
                .map(|s| s.control_state),
            Ok(CharacterControlState::Seated { .. })
        )
    }

    pub fn is_ragdoll(&self) -> bool {
        matches!(
            self.world
                .character_state(&self.character_id)
                .map(|s| s.control_state),
            Ok(CharacterControlState::Ragdoll { .. })
        )
    }

    /// Enter `sedan_01` seat 0 (must currently be `Walking`).
    pub fn enter_vehicle(&mut self) -> Result<CharacterState> {
        let st = self
            .world
            .character_enter_vehicle(&self.character_id, &self.vehicle_id, 0)?;
        self.sync_slots_snap()?;
        self.snap_follow_camera()?;
        Ok(st)
    }

    /// Exit `sedan_01` at a local offset (defaults to `[-1.75, 0.0, 0.0]` so the driver lands
    /// cleanly on `y = 0.0` asphalt just outside the chassis and west of the `0.15 m` curb).
    pub fn exit_vehicle(&mut self, exit_offset_local: [f64; 3]) -> Result<CharacterState> {
        let st = self
            .world
            .character_exit_vehicle(&self.character_id, exit_offset_local)?;
        self.sync_slots_snap()?;
        self.snap_follow_camera()?;
        Ok(st)
    }

    /// Toggle seat: `Walking` -> `Seated`, or `Seated` -> `Walking`.
    pub fn toggle_seat(&mut self) -> Result<bool> {
        if self.is_seated() {
            self.exit_vehicle([-1.75, 0.0, 0.0])?;
            Ok(false)
        } else if !self.is_ragdoll() {
            self.enter_vehicle()?;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Trigger constrained 7-limb / 6-joint ragdoll from `Walking`.
    pub fn trigger_ragdoll(
        &mut self,
        impact_velocity: [f64; 3],
        config: Option<&RagdollConfig>,
    ) -> Result<RagdollState> {
        let rag =
            self.world
                .character_trigger_ragdoll(&self.character_id, impact_velocity, config)?;
        self.sync_slots_snap()?;
        Ok(rag)
    }

    /// Recover from `Ragdoll` back to `Walking` (destroys all 7 limbs + 6 constraints).
    pub fn recover_from_ragdoll(&mut self) -> Result<CharacterState> {
        let st = self
            .world
            .character_recover_from_ragdoll(&self.character_id)?;
        self.sync_slots_snap()?;
        self.snap_follow_camera()?;
        Ok(st)
    }

    /// Snap follow camera cleanly to current active actor (`sedan_01` when seated, else `driver_01`).
    pub fn snap_follow_camera(&mut self) -> Result<()> {
        let (target_pos, fwd) = self.active_camera_anchor()?;
        self.follow_cam.snap(target_pos, fwd);
        Ok(())
    }

    fn active_camera_anchor(&self) -> Result<(DVec3, DVec3)> {
        let c_state = self.character_state()?;
        match c_state.control_state {
            CharacterControlState::Seated { .. } => {
                let v = self.vehicle_state()?;
                let fwd = DVec3::from_array(quat_rotate_vec3(v.rotation, [0.0, 0.0, 1.0]));
                Ok((DVec3::from_array(v.position), fwd))
            }
            CharacterControlState::Walking | CharacterControlState::Recovering => {
                let foot = DVec3::from_array(c_state.position);
                let fwd = DVec3::from_array(quat_rotate_vec3(c_state.rotation, [0.0, 0.0, 1.0]));
                Ok((foot + DVec3::new(0.0, 0.85, 0.0), fwd))
            }
            CharacterControlState::Ragdoll { .. } => {
                let pelvis = DVec3::from_array(c_state.position);
                Ok((pelvis, DVec3::new(0.0, 0.0, -1.0)))
            }
        }
    }

    /// Execute exactly one fixed 60 Hz simulation step (applying vehicle input if seated, or
    /// character input if walking; never applying dual control).
    pub fn step_60hz(
        &mut self,
        phase: &str,
        vehicle_input: Option<DriveControlInput>,
        character_input: Option<CharacterInput>,
    ) -> Result<DriveTickTelemetry> {
        let t0 = Instant::now();
        let mode = self.character_state()?.control_state;
        match mode {
            CharacterControlState::Seated { .. } => {
                let vi = vehicle_input.unwrap_or_default();
                self.world.set_vehicle_input(
                    &self.vehicle_id,
                    VehicleInput {
                        throttle: vi.throttle,
                        brake: vi.brake,
                        steer: vi.steer,
                        handbrake: vi.handbrake,
                    },
                )?;
            }
            CharacterControlState::Walking => {
                // Keep parked vehicle held steady when driver is on foot.
                let vi = vehicle_input.unwrap_or(DriveControlInput {
                    throttle: 0.0,
                    brake: 1.0,
                    steer: 0.0,
                    handbrake: 1.0,
                });
                self.world.set_vehicle_input(
                    &self.vehicle_id,
                    VehicleInput {
                        throttle: vi.throttle,
                        brake: vi.brake,
                        steer: vi.steer,
                        handbrake: vi.handbrake,
                    },
                )?;
                let ci = character_input.unwrap_or_default();
                self.world
                    .step_character(&self.character_id, ci, DEFAULT_FIXED_DT_SECONDS)?;
            }
            CharacterControlState::Ragdoll { .. } | CharacterControlState::Recovering => {
                let vi = vehicle_input.unwrap_or(DriveControlInput {
                    throttle: 0.0,
                    brake: 1.0,
                    steer: 0.0,
                    handbrake: 1.0,
                });
                self.world.set_vehicle_input(
                    &self.vehicle_id,
                    VehicleInput {
                        throttle: vi.throttle,
                        brake: vi.brake,
                        steer: vi.steer,
                        handbrake: vi.handbrake,
                    },
                )?;
            }
        }

        let step_stats = self.world.step_fixed_60hz()?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_physics_step_ms = step_ms;
        self.tick += 1;

        self.sync_slots_step()?;
        let (cam_pos, cam_fwd) = self.active_camera_anchor()?;
        self.follow_cam.step_tick(cam_pos, cam_fwd);

        self.collect_telemetry(phase, step_ms, step_stats.contact_count)
    }

    fn sync_slots_step(&mut self) -> Result<()> {
        self.sync_slots_inner(false)
    }

    fn sync_slots_snap(&mut self) -> Result<()> {
        self.sync_slots_inner(true)
    }

    fn sync_slots_inner(&mut self, snap: bool) -> Result<()> {
        let v = self.world.vehicle_state(&self.vehicle_id)?;
        if let Some(slot) = self.slots.get_mut(&self.vehicle_id) {
            if snap {
                slot.snap_pose(DVec3::from_array(v.position), v.rotation, true);
            } else {
                slot.set_pose(DVec3::from_array(v.position), v.rotation, true);
            }
        }
        for (idx, w) in v.wheels.iter().enumerate() {
            let wid = wheel_entity_id(&self.vehicle_id, idx);
            if let Some(slot) = self.slots.get_mut(&wid) {
                if snap {
                    slot.snap_pose(
                        DVec3::from_array(w.wheel_world_position),
                        w.wheel_world_rotation,
                        true,
                    );
                } else {
                    slot.set_pose(
                        DVec3::from_array(w.wheel_world_position),
                        w.wheel_world_rotation,
                        true,
                    );
                }
            }
        }

        let c = self.world.character_state(&self.character_id)?;
        let walking = c.control_state == CharacterControlState::Walking;
        if let Some(slot) = self.slots.get_mut(&self.character_id) {
            let center = DVec3::new(
                c.position[0],
                c.position[1] + self.character_center_offset_y,
                c.position[2],
            );
            if snap {
                slot.snap_pose(center, c.rotation, walking);
            } else {
                slot.set_pose(center, c.rotation, walking);
            }
        }

        let rag_opt = self.world.character_ragdoll_state(&self.character_id)?;
        for idx in 0..RAGDOLL_LIMB_SPECS.len() {
            let lid = ragdoll_limb_entity_id(&self.character_id, idx);
            if let Some(slot) = self.slots.get_mut(&lid) {
                if let Some(rag) = &rag_opt {
                    let limb = &rag.limbs[idx];
                    let pos = DVec3::from_array(limb.body_state.position);
                    let rot = limb.body_state.rotation;
                    if snap {
                        slot.snap_pose(pos, rot, true);
                    } else {
                        slot.set_pose(pos, rot, true);
                    }
                } else if snap {
                    slot.snap_pose(PARKED_POS, IDENTITY_ROTATION_XYZW, false);
                } else {
                    slot.set_pose(PARKED_POS, IDENTITY_ROTATION_XYZW, false);
                }
            }
        }

        for pid in &self.dynamic_prop_ids {
            let st = self.world.body_state(pid)?;
            if let Some(slot) = self.slots.get_mut(pid) {
                if snap {
                    slot.snap_pose(DVec3::from_array(st.position), st.rotation, true);
                } else {
                    slot.set_pose(DVec3::from_array(st.position), st.rotation, true);
                }
            }
        }

        Ok(())
    }

    pub fn collect_telemetry(
        &self,
        phase: &str,
        physics_step_ms: f64,
        contact_count: usize,
    ) -> Result<DriveTickTelemetry> {
        let v = self.vehicle_state()?;
        let c = self.character_state()?;
        let focus_pos = match c.control_state {
            CharacterControlState::Seated { .. } => DVec3::from_array(v.position),
            _ => DVec3::from_array(c.position),
        };
        let chunk = ChunkCoord::from_world_pos(focus_pos, self.manifest.chunk_size);
        let wheels = v
            .wheels
            .iter()
            .enumerate()
            .map(|(i, w)| WheelTelemetry {
                name: WHEEL_SUFFIXES[i].to_uppercase(),
                grounded: w.grounded,
                suspension_length: w.suspension_length,
                suspension_compression: w.suspension_compression,
                steer_angle_deg: w.steer_angle_rad.to_degrees(),
                rotation_angle_rad: w.rotation_angle_rad,
                angular_velocity: w.angular_velocity,
                contact_entity_id: w.contact_entity_id.clone(),
                world_position: w.wheel_world_position,
                world_rotation: w.wheel_world_rotation,
            })
            .collect();
        let ground_state = match c.ground_state {
            CharacterGroundState::OnGround => "on_ground",
            CharacterGroundState::OnSteepGround => "on_steep_ground",
            CharacterGroundState::NotSupported => "not_supported",
            CharacterGroundState::InAir => "in_air",
        };
        let live_bodies = self.world.jolt_live_body_count();
        Ok(DriveTickTelemetry {
            tick: self.tick,
            phase: phase.to_string(),
            control_mode: self.control_mode_label().to_string(),
            physics_step_ms,
            vehicle_position: v.position,
            vehicle_rotation: v.rotation,
            vehicle_speed_mps: v.speed_mps,
            vehicle_forward_speed_mps: v.forward_speed_mps,
            engine_rpm: v.engine_rpm,
            gear: v.current_gear,
            wheels,
            character_foot_position: c.position,
            character_ground_state: ground_state.to_string(),
            character_ground_entity: c.ground_entity_id,
            chunk_coord: [chunk.x, chunk.z],
            active_colliders: live_bodies,
            live_body_count: live_bodies,
            constraint_count: self.world.constraint_count(),
            contact_count,
        })
    }

    /// Build `CollisionDebugData` (vehicle chassis OBB, 4 wheel cylinders + suspension rays,
    /// walking capsule or 7 ragdoll capsules, dynamic props, nearby static obstacle colliders,
    /// and active Jolt contacts) for `WireframeBounds` captures and interactive F1 inspection.
    pub fn build_collision_debug(&self, alpha: f64) -> Result<CollisionDebugData> {
        let mut data = CollisionDebugData::default();
        let v = self.vehicle_state()?;
        let v_slot = &self.slots[&self.vehicle_id];
        let v_pose = RenderPose::interpolate(v_slot.prev, v_slot.curr, alpha);

        // Chassis OBB
        data.shapes.push(DebugShape::Obb {
            center: v_pose.position,
            half_extents: v_slot.half_extents,
            rotation: v_pose.rotation,
            is_static: false,
        });

        // 4 wheels + suspension rays
        let v_quat = Quat::from_xyzw(v_pose.rotation);
        for (idx, w) in v.wheels.iter().enumerate() {
            let w_slot = &self.slots[&wheel_entity_id(&self.vehicle_id, idx)];
            let w_pose = RenderPose::interpolate(w_slot.prev, w_slot.curr, alpha);
            let local_attach = DVec3::from_array(self.vehicle_desc.wheels[idx].attachment_point);
            let anchor = v_pose.position + v_quat.rotate_vec3(local_attach);
            data.shapes.push(DebugShape::Wheel {
                hub_center: w_pose.position,
                rotation: w_pose.rotation,
                radius: self.vehicle_desc.wheels[idx].radius,
                half_width: self.vehicle_desc.wheels[idx].width * 0.5,
                suspension_anchor: anchor,
                contact_point: w.contact_position.map(DVec3::from_array),
            });
        }

        // Character capsule OR 7 ragdoll limb capsules
        let c = self.character_state()?;
        match c.control_state {
            CharacterControlState::Walking => {
                let c_slot = &self.slots[&self.character_id];
                let c_pose = RenderPose::interpolate(c_slot.prev, c_slot.curr, alpha);
                data.shapes.push(DebugShape::Capsule {
                    center: c_pose.position,
                    half_height: self.character_desc.capsule_half_height,
                    radius: self.character_desc.capsule_radius,
                    rotation: c_pose.rotation,
                });
            }
            CharacterControlState::Ragdoll { .. } => {
                for (idx, &(_, half_h, radius, _)) in RAGDOLL_LIMB_SPECS.iter().enumerate() {
                    let l_slot = &self.slots[&ragdoll_limb_entity_id(&self.character_id, idx)];
                    if l_slot.active {
                        let l_pose = RenderPose::interpolate(l_slot.prev, l_slot.curr, alpha);
                        data.shapes.push(DebugShape::Capsule {
                            center: l_pose.position,
                            half_height: half_h,
                            radius,
                            rotation: l_pose.rotation,
                        });
                    }
                }
            }
            _ => {}
        }

        // Dynamic props
        for pid in &self.dynamic_prop_ids {
            let p_slot = &self.slots[pid];
            let p_pose = RenderPose::interpolate(p_slot.prev, p_slot.curr, alpha);
            data.shapes.push(DebugShape::Obb {
                center: p_pose.position,
                half_extents: p_slot.half_extents,
                rotation: p_pose.rotation,
                is_static: false,
            });
        }

        // Key static obstacle colliders (ramps, speed bump, curbs, plaza stairs)
        for inst in &self.instances {
            let id = inst.entity_id.as_str();
            if id.starts_with("speed_bump_")
                || id.starts_with("ramp_")
                || id.starts_with("sidewalk_plaza_")
                || id.starts_with("plaza_stair_")
            {
                data.shapes.push(DebugShape::Obb {
                    center: inst.world_position,
                    half_extents: inst.half_extents,
                    rotation: inst.rotation,
                    is_static: true,
                });
            }
        }

        // Active Jolt rigid-body contact points & normals
        for contact in self.world.active_contacts() {
            data.shapes.push(DebugShape::Contact {
                point: DVec3::from_array(contact.world_point_a),
                normal: DVec3::from_array(contact.world_normal),
                depth: contact.penetration_depth,
            });
        }

        Ok(data)
    }

    pub fn active_contacts(&self) -> Vec<ContactPair> {
        self.world.active_contacts()
    }
}
