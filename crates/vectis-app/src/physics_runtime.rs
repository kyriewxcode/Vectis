//! Worker physics runtime integration, real JoltPhysics (`vectis-physics-jolt`) backend
//! implementing `vectis_spatial::PhysicsWorld` & `vectis_streaming::physics::PhysicsStepper`,
//! driving input tracks, vehicle telemetry export, and pure-Rust unavailable-backend diagnostics.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use vectis_math::Quat;
use vectis_protocol::{
    is_identity_rotation, EntityInitialParams, EntityPhysicsSpec, PhysicsBackendInfo,
    PhysicsBackendKind, PhysicsBodyKind, PhysicsConfig, PhysicsContact, ProtocolError,
    SnapshotEntityRecord,
};
use vectis_spatial::{PhysicsBodyDesc, PhysicsWorld};
use vectis_streaming::physics::{
    canonicalize_contacts, DynamicBodyPose, MergedPhysicsFrame, PhysicsStepper, StreamingBodyDesc,
};
use vectis_world::{home_chunk_for_aabb, DeterministicRng};

#[cfg(feature = "jolt")]
use vectis_math::{Aabb64, ChunkCoord, DVec3, Obb64};
#[cfg(feature = "jolt")]
use vectis_protocol::{
    ErrorCode, PhysicsBodyState, PhysicsColliderShape, PhysicsWorldSpaceMode, SpatialHit,
    SpatialQueryKind, SpatialQueryResult, VehicleSuspensionParams,
};
#[cfg(feature = "jolt")]
use vectis_spatial::{
    PhysicsBodyHandle, PhysicsBodySnapshot, PhysicsBodyTransform, PhysicsRaycastHit,
    PhysicsStepSummary, SpatialBackend,
};

/// Injectable factory constructing a [`PhysicsWorld`] backend from a validated [`PhysicsConfig`].
pub type PhysicsWorldFactory = fn(&PhysicsConfig) -> Result<Box<dyn PhysicsWorld>, ProtocolError>;

/// Single constant-input time segment inside a recorded 60 Hz driving track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrivingTrackSegment {
    #[serde(default)]
    pub name: String,
    pub start_tick: u64,
    pub end_tick: u64,
    #[serde(default)]
    pub throttle: f32,
    #[serde(default)]
    pub brake: f32,
    #[serde(default)]
    pub steer: f32,
    #[serde(default)]
    pub handbrake: f32,
}

/// Recorded 60 Hz vehicle driving input track (matches `examples/driving_city/tracks/v03_drive_track.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrivingInputTrack {
    #[serde(default = "default_track_schema_version")]
    pub schema_version: u32,
    pub vehicle_entity_id: String,
    #[serde(default = "default_track_hz")]
    pub fixed_dt_hz: u32,
    #[serde(default)]
    pub total_ticks: u64,
    pub segments: Vec<DrivingTrackSegment>,
}

fn default_track_schema_version() -> u32 {
    1
}

fn default_track_hz() -> u32 {
    vectis_protocol::DEFAULT_PHYSICS_FIXED_DT_HZ
}

impl DrivingInputTrack {
    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self.vehicle_entity_id.trim().is_empty() {
            return Err(ProtocolError::invalid_physics_params(
                None,
                "physics_input_track.vehicle_entity_id",
                "vehicle_entity_id must not be empty",
            ));
        }
        if self.fixed_dt_hz == 0 || self.fixed_dt_hz > 1000 {
            return Err(ProtocolError::invalid_physics_params(
                Some(self.vehicle_entity_id.clone()),
                "physics_input_track.fixed_dt_hz",
                "fixed_dt_hz must be in 1..=1000",
            ));
        }
        for (idx, seg) in self.segments.iter().enumerate() {
            if seg.end_tick < seg.start_tick {
                return Err(ProtocolError::invalid_physics_params(
                    Some(self.vehicle_entity_id.clone()),
                    format!("physics_input_track.segments[{idx}]"),
                    "end_tick must be >= start_tick",
                ));
            }
            for (name, val, lo, hi) in [
                ("throttle", seg.throttle, -1.0_f32, 1.0_f32),
                ("brake", seg.brake, 0.0_f32, 1.0_f32),
                ("steer", seg.steer, -1.0_f32, 1.0_f32),
                ("handbrake", seg.handbrake, 0.0_f32, 1.0_f32),
            ] {
                if !val.is_finite() || val < lo || val > hi {
                    return Err(ProtocolError::invalid_physics_params(
                        Some(self.vehicle_entity_id.clone()),
                        format!("physics_input_track.segments[{idx}].{name}"),
                        format!("{name} must be finite and in [{lo}, {hi}], got {val}"),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Sample `(throttle, brake, steer, handbrake)` at zero-based step index `tick`.
    #[cfg(feature = "jolt")]
    pub fn sample_at_tick(&self, tick: u64) -> (f32, f32, f32, f32) {
        if let Some(seg) = self
            .segments
            .iter()
            .find(|s| tick >= s.start_tick && tick < s.end_tick)
        {
            (seg.throttle, seg.brake, seg.steer, seg.handbrake)
        } else {
            (0.0, 0.0, 0.0, 0.0)
        }
    }
}

/// Per-wheel telemetry exported into `<snapshot>/vehicle-telemetry.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WheelTelemetryRecord {
    pub grounded: bool,
    pub suspension_length: f64,
    pub suspension_compression: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact_position: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact_normal: Option<[f64; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub contact_entity_id: Option<String>,
    pub wheel_world_position: [f64; 3],
    pub wheel_world_rotation: [f64; 4],
    pub steer_angle_rad: f64,
    pub rotation_angle_rad: f64,
    pub angular_velocity: f64,
}

/// Full 4-wheel vehicle telemetry record frozen alongside the immutable snapshot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VehicleTelemetryRecord {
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
    pub wheels: [WheelTelemetryRecord; 4],
}

/// Output of fixed-residency physics stepping including optional vehicle telemetry.
#[derive(Debug, Clone, Default)]
pub struct FixedPhysicsRunOutput {
    pub frame: MergedPhysicsFrame,
    pub vehicles: BTreeMap<String, VehicleTelemetryRecord>,
}

/// Real JoltPhysics (`vectis-physics-jolt`) implementation of [`vectis_spatial::PhysicsWorld`]
/// and [`vectis_streaming::physics::PhysicsStepper`].
#[cfg(feature = "jolt")]
pub struct JoltSpatialPhysicsWorld {
    world: Option<vectis_physics_jolt::JoltPhysicsWorld>,
    effective_mode: PhysicsWorldSpaceMode,
    handles: BTreeMap<String, PhysicsBodyHandle>,
    body_kinds: BTreeMap<String, PhysicsBodyKind>,
    body_half_extents: BTreeMap<String, DVec3>,
    vehicles: BTreeSet<String>,
    driving_tracks: BTreeMap<String, DrivingInputTrack>,
    broad_phase_dirty: bool,
    local_origin_initialized: bool,
    next_handle: u64,
    /// Diagnostic lifecycle counters (used to assert zero body recreation across M14 crossings).
    pub create_counts: BTreeMap<String, usize>,
    pub remove_counts: BTreeMap<String, usize>,
}

#[cfg(feature = "jolt")]
impl JoltSpatialPhysicsWorld {
    pub fn new(config: &PhysicsConfig) -> Result<Self, ProtocolError> {
        Self::with_driving_track(config, None)
    }

    pub fn with_driving_track(
        config: &PhysicsConfig,
        driving_track: Option<&DrivingInputTrack>,
    ) -> Result<Self, ProtocolError> {
        config.validate()?;
        if let Some(track) = driving_track {
            track.validate()?;
        }

        let meta = vectis_physics_jolt::backend_metadata();
        let effective_mode = match config.large_world_mode {
            PhysicsWorldSpaceMode::Auto => {
                if meta.double_precision {
                    PhysicsWorldSpaceMode::WorldF64
                } else {
                    PhysicsWorldSpaceMode::LocalOrigin
                }
            }
            explicit => explicit,
        };

        let jolt_cfg = vectis_physics_jolt::WorldConfig {
            collision_steps: config.substeps,
            gravity: config.gravity,
            worker_threads: 0,
            ..Default::default()
        };
        let world = vectis_physics_jolt::JoltPhysicsWorld::new(jolt_cfg)
            .map_err(|e| map_jolt_error(e, None))?;

        let mut driving_tracks = BTreeMap::new();
        if let Some(track) = driving_track {
            driving_tracks.insert(track.vehicle_entity_id.clone(), track.clone());
        }

        Ok(Self {
            world: Some(world),
            effective_mode,
            handles: BTreeMap::new(),
            body_kinds: BTreeMap::new(),
            body_half_extents: BTreeMap::new(),
            vehicles: BTreeSet::new(),
            driving_tracks,
            broad_phase_dirty: false,
            local_origin_initialized: false,
            next_handle: 1,
            create_counts: BTreeMap::new(),
            remove_counts: BTreeMap::new(),
        })
    }

    #[cfg(test)]
    pub fn world_origin(&self) -> [f64; 3] {
        self.world
            .as_ref()
            .map(|w| w.world_origin())
            .unwrap_or([0.0; 3])
    }

    /// Export full 4-wheel telemetry for all registered vehicles in ascending `entity_id` order.
    pub fn export_vehicle_telemetry(&self) -> BTreeMap<String, VehicleTelemetryRecord> {
        let mut out = BTreeMap::new();
        let Some(world) = self.world.as_ref() else {
            return out;
        };
        for eid in &self.vehicles {
            if let Ok(vs) = world.vehicle_state(eid) {
                let wheels: [WheelTelemetryRecord; 4] = std::array::from_fn(|i| {
                    let w = &vs.wheels[i];
                    WheelTelemetryRecord {
                        grounded: w.grounded,
                        suspension_length: w.suspension_length,
                        suspension_compression: w.suspension_compression,
                        contact_position: w.contact_position,
                        contact_normal: w.contact_normal,
                        contact_entity_id: w.contact_entity_id.clone(),
                        wheel_world_position: w.wheel_world_position,
                        wheel_world_rotation: w.wheel_world_rotation,
                        steer_angle_rad: w.steer_angle_rad,
                        rotation_angle_rad: w.rotation_angle_rad,
                        angular_velocity: w.angular_velocity,
                    }
                });
                out.insert(
                    eid.clone(),
                    VehicleTelemetryRecord {
                        entity_id: vs.entity_id,
                        position: vs.position,
                        rotation: vs.rotation,
                        linear_velocity: vs.linear_velocity,
                        angular_velocity: vs.angular_velocity,
                        speed_mps: vs.speed_mps,
                        forward_speed_mps: vs.forward_speed_mps,
                        engine_rpm: vs.engine_rpm,
                        current_gear: vs.current_gear,
                        is_active: vs.is_active,
                        wheels,
                    },
                );
            }
        }
        out
    }

    fn maybe_init_local_origin(&mut self, pos: DVec3) -> Result<(), ProtocolError> {
        if self.effective_mode != PhysicsWorldSpaceMode::LocalOrigin
            || self.local_origin_initialized
        {
            return Ok(());
        }
        if let Some(world) = self.world.as_mut() {
            // Quantize initial origin to a clean 64 m grid cell near the first body so
            // coordinates near origin remain exact [0, 0, 0] while far bodies stay local.
            let ox = (pos.x / 64.0).round() * 64.0;
            let oz = (pos.z / 64.0).round() * 64.0;
            if ox != 0.0 || oz != 0.0 {
                world
                    .shift_world_origin([ox, 0.0, oz])
                    .map_err(|e| map_jolt_error(e, None))?;
            }
            self.local_origin_initialized = true;
        }
        Ok(())
    }

    fn maybe_recenter_local_origin(&mut self) -> Result<(), ProtocolError> {
        if self.effective_mode != PhysicsWorldSpaceMode::LocalOrigin {
            return Ok(());
        }
        let Some(world) = self.world.as_mut() else {
            return Ok(());
        };
        let states = world
            .all_body_states()
            .map_err(|e| map_jolt_error(e, None))?;
        let mut sum_x = 0.0;
        let mut sum_z = 0.0;
        let mut count = 0usize;
        for st in &states {
            if st.motion_type == vectis_physics_jolt::MotionType::Dynamic {
                sum_x += st.position[0];
                sum_z += st.position[2];
                count += 1;
            }
        }
        if count == 0 {
            return Ok(());
        }
        let mean_x = sum_x / count as f64;
        let mean_z = sum_z / count as f64;
        let cur = world.world_origin();
        if (mean_x - cur[0]).abs() > 512.0 || (mean_z - cur[2]).abs() > 512.0 {
            let nx = (mean_x / 256.0).round() * 256.0;
            let nz = (mean_z / 256.0).round() * 256.0;
            world
                .shift_world_origin([nx, 0.0, nz])
                .map_err(|e| map_jolt_error(e, None))?;
        }
        Ok(())
    }

    fn build_vehicle_desc(
        desc: &PhysicsBodyDesc,
        susp: &VehicleSuspensionParams,
    ) -> vectis_physics_jolt::VehicleDesc {
        let mut v = vectis_physics_jolt::VehicleDesc::default_sedan(
            &desc.entity_id,
            [desc.position.x, desc.position.y, desc.position.z],
        );
        v.rotation = desc.rotation.normalize().to_xyzw();
        let half = match desc.spec.collider {
            Some(PhysicsColliderShape::Box { half_extents }) => half_extents,
            _ => desc.half_extents,
        };
        v.chassis_half_extents = [half.x, half.y, half.z];
        if let Some(m) = desc.spec.mass {
            v.mass_kg = m;
        }
        v.engine_max_torque = susp.max_drive_torque;

        // Match `VehicleDesc::default_sedan` exact geometry:
        // rest_length = 0.33, max_travel = 0.33 => min_length = 0.12, max_length = 0.45.
        let compression_from_rest = (susp.max_travel * (0.21 / 0.33)).min(susp.rest_length - 0.05);
        let min_len = (susp.rest_length - compression_from_rest).max(0.05);
        let max_len = (min_len + susp.max_travel).max(min_len + 0.01);
        for (idx, w) in v.wheels.iter_mut().enumerate() {
            let is_front = idx < 2;
            w.suspension_min_length = min_len;
            w.suspension_max_length = max_len;
            w.suspension_frequency = susp.stiffness;
            w.suspension_damping = susp.damping;
            w.radius = susp.wheel_radius;
            w.width = susp.wheel_width;
            w.max_steer_angle_rad = if is_front {
                susp.max_steer_deg.to_radians()
            } else {
                0.0
            };
            w.max_brake_torque = susp.max_brake_torque;
        }
        v
    }

    fn build_body_desc(desc: &PhysicsBodyDesc) -> vectis_physics_jolt::BodyDesc {
        let motion_type = match desc.spec.body_kind {
            PhysicsBodyKind::Static => vectis_physics_jolt::MotionType::Static,
            PhysicsBodyKind::Dynamic => vectis_physics_jolt::MotionType::Dynamic,
            PhysicsBodyKind::Kinematic => vectis_physics_jolt::MotionType::Kinematic,
        };
        let shape = match &desc.spec.collider {
            Some(PhysicsColliderShape::Box { half_extents }) => {
                vectis_physics_jolt::ColliderShape::Box {
                    half_extents: [half_extents.x, half_extents.y, half_extents.z],
                }
            }
            Some(PhysicsColliderShape::Sphere { radius }) => {
                vectis_physics_jolt::ColliderShape::Sphere { radius: *radius }
            }
            Some(PhysicsColliderShape::Capsule {
                radius,
                half_height,
            }) => vectis_physics_jolt::ColliderShape::Capsule {
                half_height: *half_height,
                radius: *radius,
            },
            Some(PhysicsColliderShape::Mesh) | None => vectis_physics_jolt::ColliderShape::Box {
                half_extents: [
                    desc.half_extents.x,
                    desc.half_extents.y,
                    desc.half_extents.z,
                ],
            },
        };
        let collision_layer = match (desc.spec.body_kind, desc.spec.collision_group) {
            (PhysicsBodyKind::Static, _) => vectis_physics_jolt::CollisionLayer::Static,
            (_, 2) => vectis_physics_jolt::CollisionLayer::Vehicle,
            (_, 3) => vectis_physics_jolt::CollisionLayer::Character,
            _ => vectis_physics_jolt::CollisionLayer::Dynamic,
        };
        let lin_vel = desc
            .spec
            .initial_linear_velocity
            .map(|v| [v.x, v.y, v.z])
            .unwrap_or([0.0; 3]);
        let ang_vel = desc
            .spec
            .initial_angular_velocity
            .map(|v| [v.x, v.y, v.z])
            .unwrap_or([0.0; 3]);

        vectis_physics_jolt::BodyDesc {
            entity_id: desc.entity_id.clone(),
            motion_type,
            shape,
            position: [desc.position.x, desc.position.y, desc.position.z],
            rotation: desc.rotation.normalize().to_xyzw(),
            linear_velocity: lin_vel,
            angular_velocity: ang_vel,
            mass_kg: if motion_type == vectis_physics_jolt::MotionType::Dynamic {
                desc.spec.mass
            } else {
                None
            },
            restitution: desc.spec.restitution,
            friction: desc.spec.friction,
            linear_damping: desc.spec.linear_damping,
            angular_damping: desc.spec.angular_damping,
            gravity_factor: 1.0,
            allowed_dofs: if desc.spec.lock_rotation {
                vectis_physics_jolt::AllowedDofs::TranslationOnly
            } else {
                vectis_physics_jolt::AllowedDofs::All
            },
            collision_layer: Some(collision_layer),
            collision_group: None,
            motion_quality: vectis_physics_jolt::MotionQuality::Discrete,
            allow_sleeping: true,
            is_sensor: false,
        }
    }

    fn export_contacts_raw(&self) -> Vec<PhysicsContact> {
        let Some(world) = self.world.as_ref() else {
            return Vec::new();
        };
        let mut out: Vec<PhysicsContact> = world
            .active_contacts()
            .into_iter()
            .map(|c| PhysicsContact {
                entity_a: c.entity_a,
                entity_b: c.entity_b,
                point: DVec3::new(
                    0.5 * (c.world_point_a[0] + c.world_point_b[0]),
                    0.5 * (c.world_point_a[1] + c.world_point_b[1]),
                    0.5 * (c.world_point_a[2] + c.world_point_b[2]),
                ),
                normal: DVec3::new(c.world_normal[0], c.world_normal[1], c.world_normal[2]),
                penetration_depth: c.penetration_depth,
                normal_impulse: 0.0,
            })
            .collect();

        // Include grounded wheel-road contacts from active Jolt vehicles.
        for eid in &self.vehicles {
            if let Ok(vs) = world.vehicle_state(eid) {
                for w in &vs.wheels {
                    if !w.grounded {
                        continue;
                    }
                    let (Some(other), Some(pt), Some(norm)) = (
                        w.contact_entity_id.as_ref(),
                        w.contact_position,
                        w.contact_normal,
                    ) else {
                        continue;
                    };
                    let (a, b, n) = if eid.as_str() <= other.as_str() {
                        (eid.clone(), other.clone(), [-norm[0], -norm[1], -norm[2]])
                    } else {
                        (other.clone(), eid.clone(), norm)
                    };
                    out.push(PhysicsContact {
                        entity_a: a,
                        entity_b: b,
                        point: DVec3::new(pt[0], pt[1], pt[2]),
                        normal: DVec3::new(n[0], n[1], n[2]),
                        penetration_depth: 0.0,
                        normal_impulse: 0.0,
                    });
                }
            }
        }

        canonicalize_contacts(&mut out);
        out
    }
}

#[cfg(feature = "jolt")]
fn map_jolt_error(
    err: vectis_physics_jolt::PhysicsError,
    entity_id: Option<&str>,
) -> ProtocolError {
    match err {
        vectis_physics_jolt::PhysicsError::BackendUnavailable { reason, .. } => {
            ProtocolError::physics_backend_unavailable(
                PhysicsBackendKind::Jolt,
                vec![PhysicsBackendKind::Disabled],
                reason,
            )
        }
        vectis_physics_jolt::PhysicsError::InvalidParameter { field, reason } => {
            ProtocolError::invalid_physics_params(entity_id.map(str::to_string), field, reason)
        }
        other => ProtocolError::new(ErrorCode::InternalError, other.to_string()),
    }
}

#[cfg(feature = "jolt")]
impl SpatialBackend for JoltSpatialPhysicsWorld {
    fn execute_query(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        query: &SpatialQueryKind,
    ) -> Result<SpatialQueryResult, ProtocolError> {
        let states = self.export_body_states();
        let mut hits = Vec::new();
        match query {
            SpatialQueryKind::Raycast {
                origin,
                direction,
                max_distance,
            } => {
                let ray_hits = self.raycast(*origin, *direction, *max_distance)?;
                let aabbs: BTreeMap<&str, Aabb64> = states
                    .iter()
                    .map(|s| (s.entity_id.as_str(), s.transform.aabb))
                    .collect();
                for h in ray_hits {
                    let aabb = aabbs.get(h.entity_id.as_str()).copied().unwrap_or(Aabb64 {
                        min: h.point,
                        max: h.point,
                    });
                    hits.push(SpatialHit {
                        entity_a: h.entity_id,
                        entity_b: None,
                        ray_distance: Some(h.distance),
                        overlap_extents: None,
                        aabb_a: aabb,
                        aabb_b: None,
                    });
                }
            }
            SpatialQueryKind::Region { region } => {
                let region_obb = Obb64::from_aabb(region);
                for st in &states {
                    let half = self
                        .body_half_extents
                        .get(&st.entity_id)
                        .copied()
                        .unwrap_or_else(|| st.transform.aabb.half_extents());
                    let obb = Obb64::new(st.transform.position, half, st.transform.rotation);
                    if obb.overlaps_obb(&region_obb) {
                        hits.push(SpatialHit {
                            entity_a: st.entity_id.clone(),
                            entity_b: None,
                            ray_distance: None,
                            overlap_extents: st.transform.aabb.overlap_extents(region),
                            aabb_a: st.transform.aabb,
                            aabb_b: None,
                        });
                    }
                }
            }
            SpatialQueryKind::OverlapEntity { entity_id } => {
                let Some(target) = states.iter().find(|s| s.entity_id == *entity_id) else {
                    return Err(ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        format!("entity '{entity_id}' not found in physics world"),
                    ));
                };
                let target_half = self
                    .body_half_extents
                    .get(entity_id)
                    .copied()
                    .unwrap_or_else(|| target.transform.aabb.half_extents());
                let target_obb = Obb64::new(
                    target.transform.position,
                    target_half,
                    target.transform.rotation,
                );
                for other in &states {
                    if other.entity_id == *entity_id {
                        continue;
                    }
                    let half = self
                        .body_half_extents
                        .get(&other.entity_id)
                        .copied()
                        .unwrap_or_else(|| other.transform.aabb.half_extents());
                    let obb = Obb64::new(other.transform.position, half, other.transform.rotation);
                    if target_obb.overlaps_obb(&obb) {
                        hits.push(SpatialHit {
                            entity_a: target.entity_id.clone(),
                            entity_b: Some(other.entity_id.clone()),
                            ray_distance: None,
                            overlap_extents: target
                                .transform
                                .aabb
                                .overlap_extents(&other.transform.aabb),
                            aabb_a: target.transform.aabb,
                            aabb_b: Some(other.transform.aabb),
                        });
                    }
                }
            }
            SpatialQueryKind::OverlapAll { region } => {
                for i in 0..states.len() {
                    let a = &states[i];
                    if let Some(reg) = region {
                        if a.transform.aabb.overlap_extents(reg).is_none() {
                            continue;
                        }
                    }
                    let ha = self
                        .body_half_extents
                        .get(&a.entity_id)
                        .copied()
                        .unwrap_or_else(|| a.transform.aabb.half_extents());
                    let obb_a = Obb64::new(a.transform.position, ha, a.transform.rotation);
                    for b in &states[(i + 1)..] {
                        if a.transform
                            .aabb
                            .overlap_extents(&b.transform.aabb)
                            .is_none()
                        {
                            continue;
                        }
                        let hb = self
                            .body_half_extents
                            .get(&b.entity_id)
                            .copied()
                            .unwrap_or_else(|| b.transform.aabb.half_extents());
                        let obb_b = Obb64::new(b.transform.position, hb, b.transform.rotation);
                        if obb_a.overlaps_obb(&obb_b) {
                            hits.push(SpatialHit {
                                entity_a: a.entity_id.clone(),
                                entity_b: Some(b.entity_id.clone()),
                                ray_distance: None,
                                overlap_extents: a
                                    .transform
                                    .aabb
                                    .overlap_extents(&b.transform.aabb),
                                aabb_a: a.transform.aabb,
                                aabb_b: Some(b.transform.aabb),
                            });
                        }
                    }
                }
            }
        }
        Ok(SpatialQueryResult {
            snapshot_id: snapshot_id.to_string(),
            world_revision: world_revision.to_string(),
            complete: true,
            missing_chunks: Vec::<ChunkCoord>::new(),
            precision: "jolt_exact".to_string(),
            hits,
        })
    }
}

#[cfg(feature = "jolt")]
impl PhysicsWorld for JoltSpatialPhysicsWorld {
    fn backend_info(&self) -> PhysicsBackendInfo {
        let meta = vectis_physics_jolt::backend_metadata();
        PhysicsBackendInfo {
            backend: PhysicsBackendKind::Jolt,
            backend_name: meta.backend_name,
            backend_version: meta.jolt_version,
            double_precision: meta.double_precision,
            deterministic_order: meta.cross_platform_deterministic,
            notes: Some(format!(
                "abi={} mode={:?}",
                meta.jolt_abi_configuration, self.effective_mode
            )),
        }
    }

    fn create_body(&mut self, desc: &PhysicsBodyDesc) -> Result<PhysicsBodyHandle, ProtocolError> {
        desc.validate()?;
        self.maybe_init_local_origin(desc.position)?;
        let Some(world) = self.world.as_mut() else {
            return Err(ProtocolError::new(
                ErrorCode::InternalError,
                "JoltPhysicsWorld has already been released",
            ));
        };

        if desc.spec.body_kind == PhysicsBodyKind::Dynamic {
            if let Some(ref susp) = desc.spec.suspension {
                let vdesc = Self::build_vehicle_desc(desc, susp);
                world
                    .add_vehicle(&vdesc)
                    .map_err(|e| map_jolt_error(e, Some(&desc.entity_id)))?;
                self.vehicles.insert(desc.entity_id.clone());
            } else {
                let bdesc = Self::build_body_desc(desc);
                world
                    .add_body(&bdesc)
                    .map_err(|e| map_jolt_error(e, Some(&desc.entity_id)))?;
            }
        } else {
            let bdesc = Self::build_body_desc(desc);
            world
                .add_body(&bdesc)
                .map_err(|e| map_jolt_error(e, Some(&desc.entity_id)))?;
        }

        let handle = PhysicsBodyHandle(self.next_handle);
        self.next_handle += 1;
        self.handles.insert(desc.entity_id.clone(), handle);
        self.body_kinds
            .insert(desc.entity_id.clone(), desc.spec.body_kind);
        self.body_half_extents
            .insert(desc.entity_id.clone(), desc.half_extents);
        *self
            .create_counts
            .entry(desc.entity_id.clone())
            .or_insert(0) += 1;
        self.broad_phase_dirty = true;
        Ok(handle)
    }

    fn remove_body(&mut self, entity_id: &str) -> Result<bool, ProtocolError> {
        let Some(world) = self.world.as_mut() else {
            return Ok(false);
        };
        if !self.handles.contains_key(entity_id) {
            return Ok(false);
        }
        world
            .remove_body(entity_id)
            .map_err(|e| map_jolt_error(e, Some(entity_id)))?;
        self.handles.remove(entity_id);
        self.body_kinds.remove(entity_id);
        self.body_half_extents.remove(entity_id);
        self.vehicles.remove(entity_id);
        *self.remove_counts.entry(entity_id.to_string()).or_insert(0) += 1;
        self.broad_phase_dirty = true;
        Ok(true)
    }

    fn step_fixed(&mut self, dt_seconds: f64) -> Result<PhysicsStepSummary, ProtocolError> {
        if !dt_seconds.is_finite() || dt_seconds <= 0.0 {
            return Err(ProtocolError::invalid_physics_params(
                None,
                "dt_seconds",
                format!("dt_seconds must be finite and > 0, got {dt_seconds}"),
            ));
        }
        self.maybe_recenter_local_origin()?;
        let Some(world) = self.world.as_mut() else {
            return Err(ProtocolError::new(
                ErrorCode::InternalError,
                "JoltPhysicsWorld has already been released",
            ));
        };
        if self.broad_phase_dirty {
            world
                .optimize_broad_phase()
                .map_err(|e| map_jolt_error(e, None))?;
            self.broad_phase_dirty = false;
        }
        let current_tick = world.step_index();
        for eid in &self.vehicles {
            let input = if let Some(track) = self.driving_tracks.get(eid) {
                let (throttle, brake, steer, handbrake) = track.sample_at_tick(current_tick);
                vectis_physics_jolt::VehicleInput {
                    throttle,
                    brake,
                    steer,
                    handbrake,
                }
            } else {
                vectis_physics_jolt::VehicleInput::default()
            };
            world
                .set_vehicle_input(eid, input)
                .map_err(|e| map_jolt_error(e, Some(eid)))?;
        }

        let stats = world
            .step(dt_seconds)
            .map_err(|e| map_jolt_error(e, None))?;

        Ok(PhysicsStepSummary {
            step_index: stats.step_index,
            body_count: world.body_count(),
            active_dynamic_bodies: stats.active_body_count,
            contact_count: stats.contact_count,
        })
    }

    fn body_transform(&self, entity_id: &str) -> Option<PhysicsBodyTransform> {
        let world = self.world.as_ref()?;
        let st = world.body_state(entity_id).ok()?;
        let pos = DVec3::new(st.position[0], st.position[1], st.position[2]);
        let rot = Quat::from_xyzw(st.rotation).canonicalize();
        let aabb = if let Some(&half) = self.body_half_extents.get(entity_id) {
            Obb64::new(pos, half, rot).world_aabb()
        } else {
            Aabb64 {
                min: DVec3::new(st.aabb_min[0], st.aabb_min[1], st.aabb_min[2]),
                max: DVec3::new(st.aabb_max[0], st.aabb_max[1], st.aabb_max[2]),
            }
        };
        Some(PhysicsBodyTransform {
            position: pos,
            rotation: rot,
            aabb,
        })
    }

    fn export_body_states(&self) -> Vec<PhysicsBodySnapshot> {
        let Some(world) = self.world.as_ref() else {
            return Vec::new();
        };
        let Ok(raw_states) = world.all_body_states() else {
            return Vec::new();
        };
        let contacts = self.export_contacts_raw();
        let mut peers: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        let mut grounded_set: BTreeSet<&str> = BTreeSet::new();
        for c in &contacts {
            peers
                .entry(c.entity_a.as_str())
                .or_default()
                .insert(c.entity_b.as_str());
            peers
                .entry(c.entity_b.as_str())
                .or_default()
                .insert(c.entity_a.as_str());
            // `normal` points from entity_a toward entity_b:
            // - if normal.y < -0.5, entity_a rests above entity_b
            // - if normal.y >  0.5, entity_b rests above entity_a
            if c.normal.y < -0.5 {
                grounded_set.insert(c.entity_a.as_str());
            } else if c.normal.y > 0.5 {
                grounded_set.insert(c.entity_b.as_str());
            }
        }
        let mut vehicle_grounded: BTreeSet<String> = BTreeSet::new();
        for eid in &self.vehicles {
            if let Ok(vs) = world.vehicle_state(eid) {
                if vs.wheels.iter().any(|w| w.grounded) {
                    vehicle_grounded.insert(eid.clone());
                }
            }
        }

        let mut out = Vec::with_capacity(raw_states.len());
        for st in raw_states {
            let handle = self
                .handles
                .get(&st.entity_id)
                .copied()
                .unwrap_or(PhysicsBodyHandle(0));
            let body_kind =
                self.body_kinds
                    .get(&st.entity_id)
                    .copied()
                    .unwrap_or(match st.motion_type {
                        vectis_physics_jolt::MotionType::Static => PhysicsBodyKind::Static,
                        vectis_physics_jolt::MotionType::Kinematic => PhysicsBodyKind::Kinematic,
                        vectis_physics_jolt::MotionType::Dynamic => PhysicsBodyKind::Dynamic,
                    });
            let pos = DVec3::new(st.position[0], st.position[1], st.position[2]);
            let rot = Quat::from_xyzw(st.rotation).canonicalize();
            let aabb = if let Some(&half) = self.body_half_extents.get(&st.entity_id) {
                Obb64::new(pos, half, rot).world_aabb()
            } else {
                Aabb64 {
                    min: DVec3::new(st.aabb_min[0], st.aabb_min[1], st.aabb_min[2]),
                    max: DVec3::new(st.aabb_max[0], st.aabb_max[1], st.aabb_max[2]),
                }
            };
            let entity_contacts: Vec<String> = peers
                .get(st.entity_id.as_str())
                .map(|set| set.iter().map(|s| (*s).to_string()).collect())
                .unwrap_or_default();
            let grounded = grounded_set.contains(st.entity_id.as_str())
                || vehicle_grounded.contains(&st.entity_id);
            let sleeping = body_kind == PhysicsBodyKind::Dynamic && !st.is_active;

            out.push(PhysicsBodySnapshot {
                entity_id: st.entity_id,
                handle,
                transform: PhysicsBodyTransform {
                    position: pos,
                    rotation: rot,
                    aabb,
                },
                state: PhysicsBodyState {
                    body_kind,
                    linear_velocity: DVec3::new(
                        st.linear_velocity[0],
                        st.linear_velocity[1],
                        st.linear_velocity[2],
                    ),
                    angular_velocity: DVec3::new(
                        st.angular_velocity[0],
                        st.angular_velocity[1],
                        st.angular_velocity[2],
                    ),
                    sleeping,
                    grounded,
                    contacts: entity_contacts,
                },
            });
        }
        out
    }

    fn export_dynamic_transforms(&self) -> Vec<(String, PhysicsBodyTransform)> {
        self.export_body_states()
            .into_iter()
            .filter(|s| s.state.body_kind == PhysicsBodyKind::Dynamic)
            .map(|s| (s.entity_id, s.transform))
            .collect()
    }

    fn export_contacts(&self) -> Vec<PhysicsContact> {
        self.export_contacts_raw()
    }

    fn raycast(
        &self,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
    ) -> Result<Vec<PhysicsRaycastHit>, ProtocolError> {
        let Some(world) = self.world.as_ref() else {
            return Ok(Vec::new());
        };
        let hits = world
            .raycast_all(
                [origin.x, origin.y, origin.z],
                [direction.x, direction.y, direction.z],
                max_distance,
                None,
            )
            .map_err(|e| map_jolt_error(e, None))?;
        Ok(hits
            .into_iter()
            .map(|h| {
                let handle = self
                    .handles
                    .get(&h.entity_id)
                    .copied()
                    .unwrap_or(PhysicsBodyHandle(0));
                PhysicsRaycastHit {
                    entity_id: h.entity_id,
                    handle,
                    distance: h.distance,
                    point: DVec3::new(h.world_point[0], h.world_point[1], h.world_point[2]),
                    normal: DVec3::new(h.world_normal[0], h.world_normal[1], h.world_normal[2]),
                }
            })
            .collect())
    }

    fn release(&mut self) {
        self.world = None;
        self.handles.clear();
        self.body_kinds.clear();
        self.body_half_extents.clear();
        self.vehicles.clear();
        self.broad_phase_dirty = false;
    }
}

#[cfg(feature = "jolt")]
impl PhysicsStepper for JoltSpatialPhysicsWorld {
    fn backend_info(&self) -> PhysicsBackendInfo {
        PhysicsWorld::backend_info(self)
    }

    fn create_body(&mut self, desc: &StreamingBodyDesc) -> Result<(), ProtocolError> {
        let spatial_desc = PhysicsBodyDesc {
            entity_id: desc.entity_id.clone(),
            position: desc.position,
            rotation: desc.rotation,
            half_extents: desc.half_extents,
            spec: desc.spec.clone(),
            home_chunk: Some(desc.home_chunk),
        };
        PhysicsWorld::create_body(self, &spatial_desc)?;
        Ok(())
    }

    fn remove_body(&mut self, entity_id: &str) -> Result<bool, ProtocolError> {
        PhysicsWorld::remove_body(self, entity_id)
    }

    fn apply_input(
        &mut self,
        input: &vectis_streaming::physics::PhysicsStepInput,
    ) -> Result<(), ProtocolError> {
        let Some(world) = self.world.as_mut() else {
            return Ok(());
        };
        for (entity_id, cmd) in &input.commands {
            if !self.handles.contains_key(entity_id) {
                continue;
            }
            if self.vehicles.contains(entity_id) {
                world
                    .set_vehicle_input(
                        entity_id,
                        vectis_physics_jolt::VehicleInput {
                            throttle: cmd.throttle as f32,
                            brake: cmd.brake as f32,
                            steer: cmd.steer as f32,
                            handbrake: 0.0,
                        },
                    )
                    .map_err(|e| map_jolt_error(e, Some(entity_id)))?;
            }
            if let Some(target_v) = cmd.target_velocity {
                let current = world
                    .body_state(entity_id)
                    .map_err(|e| map_jolt_error(e, Some(entity_id)))?;
                world
                    .set_body_velocities(
                        entity_id,
                        [target_v.x, current.linear_velocity[1], target_v.z],
                        current.angular_velocity,
                    )
                    .map_err(|e| map_jolt_error(e, Some(entity_id)))?;
            }
            if cmd.force.length() > 0.0 {
                world
                    .add_force(entity_id, [cmd.force.x, cmd.force.y, cmd.force.z])
                    .map_err(|e| map_jolt_error(e, Some(entity_id)))?;
            }
            if cmd.impulse.length() > 0.0 {
                world
                    .add_impulse(entity_id, [cmd.impulse.x, cmd.impulse.y, cmd.impulse.z])
                    .map_err(|e| map_jolt_error(e, Some(entity_id)))?;
            }
        }
        Ok(())
    }

    fn step_fixed(&mut self, dt_seconds: f64) -> Result<(), ProtocolError> {
        PhysicsWorld::step_fixed(self, dt_seconds)?;
        Ok(())
    }

    fn export_dynamic_poses(&self) -> Vec<DynamicBodyPose> {
        PhysicsWorld::export_body_states(self)
            .into_iter()
            .filter(|snap| snap.state.body_kind == PhysicsBodyKind::Dynamic)
            .map(|snap| DynamicBodyPose {
                entity_id: snap.entity_id,
                position: snap.transform.position,
                rotation: snap.transform.rotation,
                aabb: snap.transform.aabb,
                state: snap.state,
            })
            .collect()
    }

    fn export_contacts(&self) -> Vec<PhysicsContact> {
        PhysicsWorld::export_contacts(self)
    }

    fn release(&mut self) {
        PhysicsWorld::release(self);
    }
}

/// Default worker physics backend factory.
///
/// - With the `jolt` feature enabled (default), instantiates [`JoltSpatialPhysicsWorld`] backed by
///   pinned JoltPhysics v5.7.0 (`JPH_DOUBLE_PRECISION` + `JPH_CROSS_PLATFORM_DETERMINISTIC`).
/// - With `--no-default-features`, returns structured [`vectis_protocol::ErrorCode::PhysicsBackendUnavailable`]
///   and never silently falls back to a no-op.
pub fn default_physics_world_factory(
    config: &PhysicsConfig,
) -> Result<Box<dyn PhysicsWorld>, ProtocolError> {
    config.validate()?;
    match config.backend {
        PhysicsBackendKind::Disabled => Err(ProtocolError::invalid_physics_params(
            None,
            "physics.backend",
            "physics.enabled is true but physics.backend is 'disabled'",
        )),
        PhysicsBackendKind::Jolt => {
            #[cfg(feature = "jolt")]
            {
                Ok(Box::new(JoltSpatialPhysicsWorld::new(config)?))
            }
            #[cfg(not(feature = "jolt"))]
            {
                Err(ProtocolError::physics_backend_unavailable(
                    PhysicsBackendKind::Jolt,
                    vec![PhysicsBackendKind::Disabled],
                    "Jolt physics backend is not enabled in this build (compile with `--features jolt`)",
                ))
            }
        }
    }
}

/// Bridges any [`vectis_spatial::PhysicsWorld`] implementation into
/// [`vectis_streaming::physics::PhysicsStepper`] for M14 streaming simulation runs.
pub struct PhysicsWorldStepperAdapter {
    world: Box<dyn PhysicsWorld>,
}

impl PhysicsWorldStepperAdapter {
    pub fn new(world: Box<dyn PhysicsWorld>) -> Self {
        Self { world }
    }
}

impl PhysicsStepper for PhysicsWorldStepperAdapter {
    fn backend_info(&self) -> PhysicsBackendInfo {
        self.world.backend_info()
    }

    fn create_body(&mut self, desc: &StreamingBodyDesc) -> Result<(), ProtocolError> {
        let spatial_desc = PhysicsBodyDesc {
            entity_id: desc.entity_id.clone(),
            position: desc.position,
            rotation: desc.rotation,
            half_extents: desc.half_extents,
            spec: desc.spec.clone(),
            home_chunk: Some(desc.home_chunk),
        };
        self.world.create_body(&spatial_desc)?;
        Ok(())
    }

    fn remove_body(&mut self, entity_id: &str) -> Result<bool, ProtocolError> {
        self.world.remove_body(entity_id)
    }

    fn step_fixed(&mut self, dt_seconds: f64) -> Result<(), ProtocolError> {
        self.world.step_fixed(dt_seconds)?;
        Ok(())
    }

    fn export_dynamic_poses(&self) -> Vec<DynamicBodyPose> {
        self.world
            .export_body_states()
            .into_iter()
            .filter(|snap| snap.state.body_kind == PhysicsBodyKind::Dynamic)
            .map(|snap| DynamicBodyPose {
                entity_id: snap.entity_id,
                position: snap.transform.position,
                rotation: snap.transform.rotation,
                aabb: snap.transform.aabb,
                state: snap.state,
            })
            .collect()
    }

    fn export_contacts(&self) -> Vec<PhysicsContact> {
        self.world.export_contacts()
    }

    fn release(&mut self) {
        self.world.release();
    }
}

/// Same as fixed-residency physics with optional recorded 60 Hz vehicle driving track and
/// 4-wheel telemetry export for M15/M18 vehicle entities.
#[allow(clippy::too_many_arguments)]
pub fn step_fixed_residency_physics_with_track(
    chunk_size: f64,
    target_tick: u64,
    physics_config: &PhysicsConfig,
    base_entities: &[SnapshotEntityRecord],
    base_rotations: &BTreeMap<String, [f64; 4]>,
    physics_specs: &BTreeMap<String, EntityPhysicsSpec>,
    base_initial_params: &BTreeMap<String, EntityInitialParams>,
    driving_track: Option<&DrivingInputTrack>,
    rng: &mut DeterministicRng,
    factory: PhysicsWorldFactory,
) -> Result<FixedPhysicsRunOutput, ProtocolError> {
    physics_config.validate()?;
    if let Some(track) = driving_track {
        track.validate()?;
    }

    // Use the concrete `JoltSpatialPhysicsWorld` path when running the default factory with Jolt
    // compiled in so recorded vehicle tracks and 4-wheel telemetry export without extra trait API.
    #[cfg(feature = "jolt")]
    let use_concrete_jolt = std::ptr::fn_addr_eq(
        factory as fn(&PhysicsConfig) -> Result<Box<dyn PhysicsWorld>, ProtocolError>,
        default_physics_world_factory
            as fn(&PhysicsConfig) -> Result<Box<dyn PhysicsWorld>, ProtocolError>,
    ) && physics_config.backend == PhysicsBackendKind::Jolt;
    #[cfg(not(feature = "jolt"))]
    let use_concrete_jolt = false;

    if use_concrete_jolt {
        #[cfg(feature = "jolt")]
        {
            let mut world =
                JoltSpatialPhysicsWorld::with_driving_track(physics_config, driving_track)?;
            let frame = run_fixed_world_loop(
                chunk_size,
                target_tick,
                physics_config,
                base_entities,
                base_rotations,
                physics_specs,
                base_initial_params,
                rng,
                &mut world,
            )?;
            let vehicles = world.export_vehicle_telemetry();
            PhysicsWorld::release(&mut world);
            return Ok(FixedPhysicsRunOutput { frame, vehicles });
        }
    }

    let mut world = factory(physics_config)?;
    let frame = run_fixed_world_loop(
        chunk_size,
        target_tick,
        physics_config,
        base_entities,
        base_rotations,
        physics_specs,
        base_initial_params,
        rng,
        world.as_mut(),
    )?;
    world.release();
    Ok(FixedPhysicsRunOutput {
        frame,
        vehicles: BTreeMap::new(),
    })
}

#[allow(clippy::too_many_arguments)]
fn run_fixed_world_loop(
    chunk_size: f64,
    target_tick: u64,
    physics_config: &PhysicsConfig,
    base_entities: &[SnapshotEntityRecord],
    base_rotations: &BTreeMap<String, [f64; 4]>,
    physics_specs: &BTreeMap<String, EntityPhysicsSpec>,
    base_initial_params: &BTreeMap<String, EntityInitialParams>,
    rng: &mut DeterministicRng,
    world: &mut dyn PhysicsWorld,
) -> Result<MergedPhysicsFrame, ProtocolError> {
    let backend_info = world.backend_info();

    // Sort deterministically by persistent EntityId before registering rigid bodies.
    let mut sorted_entities: Vec<SnapshotEntityRecord> = base_entities.to_vec();
    sorted_entities.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));

    let mut initial_params = base_initial_params.clone();
    for entity in &sorted_entities {
        let Some(spec) = physics_specs.get(&entity.entity_id) else {
            continue;
        };
        let rot = base_rotations
            .get(&entity.entity_id)
            .copied()
            .map(|r| Quat::from_xyzw(r).normalize())
            .unwrap_or(Quat::IDENTITY);
        initial_params
            .entry(entity.entity_id.clone())
            .or_insert_with(|| EntityInitialParams {
                position: entity.position,
                rotation: rot.canonicalize().to_xyzw(),
                half_extents: entity.half_extents,
                physics: Some(spec.clone()),
            });
        let desc = PhysicsBodyDesc {
            entity_id: entity.entity_id.clone(),
            position: entity.position,
            rotation: rot,
            half_extents: entity.half_extents,
            spec: spec.clone(),
            home_chunk: Some(entity.home_chunk),
        };
        world.create_body(&desc)?;
    }

    let dt = physics_config.fixed_dt_seconds();
    for _ in 0..target_tick {
        rng.next_u64();
        world.step_fixed(dt)?;
    }

    let body_states = world.export_body_states();
    let mut contacts = world.export_contacts();
    canonicalize_contacts(&mut contacts);

    let mut contact_peers: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for c in &contacts {
        contact_peers
            .entry(c.entity_a.as_str())
            .or_default()
            .insert(c.entity_b.as_str());
        contact_peers
            .entry(c.entity_b.as_str())
            .or_default()
            .insert(c.entity_a.as_str());
    }

    let mut entity_map: BTreeMap<String, SnapshotEntityRecord> = sorted_entities
        .into_iter()
        .map(|e| (e.entity_id.clone(), e))
        .collect();
    let mut rotations = base_rotations.clone();
    let mut entity_physics = BTreeMap::new();

    for snap in body_states {
        let mut st = snap.state;
        if st.contacts.is_empty() {
            if let Some(peers) = contact_peers.get(snap.entity_id.as_str()) {
                st.contacts = peers.iter().map(|s| (*s).to_string()).collect();
            }
        } else {
            st.contacts.sort();
            st.contacts.dedup();
        }

        if let Some(rec) = entity_map.get_mut(&snap.entity_id) {
            if st.body_kind != PhysicsBodyKind::Static {
                rec.position = snap.transform.position;
                rec.aabb = snap.transform.aabb;
                rec.home_chunk = home_chunk_for_aabb(&rec.aabb, chunk_size);
                rec.intersected_chunks = rec.aabb.intersected_chunks(chunk_size);
            }
            let rot_arr = snap.transform.rotation.canonicalize().to_xyzw();
            if is_identity_rotation(&rot_arr) {
                rotations.remove(&snap.entity_id);
            } else {
                rotations.insert(snap.entity_id.clone(), rot_arr);
            }
        }
        entity_physics.insert(snap.entity_id, st);
    }

    Ok(MergedPhysicsFrame {
        entities: entity_map.into_values().collect(),
        entity_rotations: rotations,
        entity_physics,
        initial_entity_params: initial_params,
        physics_contacts: contacts,
        physics_stalled_chunks: Vec::new(),
        physics_backend: Some(backend_info),
    })
}
