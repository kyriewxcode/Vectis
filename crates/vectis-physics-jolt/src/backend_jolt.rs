use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::{c_char, CStr};
use std::ptr;

use crate::error::PhysicsError;
use crate::ffi;
use crate::types::{
    quat_rotate_vec3, BackendMetadata, BodyDesc, BodyHandle, BodyState, CharacterControlState,
    CharacterDesc, CharacterGroundState, CharacterInput, CharacterState, ColliderShape,
    CollisionLayer, ContactPair, HingeJointDesc, MotionQuality, MotionType, RagdollConfig,
    RagdollLimbState, RagdollState, RaycastHit, StepStats, SwingTwistJointDesc, VehicleDesc,
    VehicleInput, VehicleState, WheelState, WorldConfig, DEFAULT_FIXED_DT_SECONDS, IDENTITY_QUAT,
    JOLT_GIT_COMMIT, JOLT_GIT_TAG, JOLT_VERSION,
};
use crate::validate::{
    validate_and_normalize_quat, validate_body_desc, validate_character_desc,
    validate_character_input, validate_dt, validate_hinge_joint, validate_ragdoll_config,
    validate_raycast, validate_swing_twist_joint, validate_vec3_finite, validate_vehicle_desc,
    validate_vehicle_input, validate_world_config,
};

#[derive(Debug, Clone)]
struct BodyRecord {
    internal_key: u64,
    jolt_body_id: u32,
}

#[derive(Debug, Clone)]
struct VehicleRecord {
    chassis_body_id: u32,
    seat_offsets: Vec<[f64; 3]>,
    seat_occupants: Vec<Option<String>>,
}

#[derive(Debug, Clone)]
struct RagdollRecord {
    collision_group_id: u32,
    limbs: Vec<(String, String)>,
    constraint_ids: Vec<u64>,
}

#[derive(Debug, Clone)]
struct CharacterRecord {
    desc: CharacterDesc,
    internal_key: u64,
    jolt_handle: Option<u64>,
    control_state: CharacterControlState,
    ragdoll: Option<RagdollRecord>,
}

/// Safe RAII wrapper around an isolated JoltPhysics `PhysicsSystem` world.
pub struct JoltPhysicsWorld {
    raw: *mut ffi::VectisJoltWorld,
    config: WorldConfig,
    world_origin: [f64; 3],
    step_index: u64,
    next_internal_key: u64,
    entities: BTreeMap<String, BodyRecord>,
    key_to_entity: HashMap<u64, String>,
    vehicles: BTreeMap<String, VehicleRecord>,
    characters: BTreeMap<String, CharacterRecord>,
}

// Each `JoltPhysicsWorld` owns its C++ PhysicsSystem, TempAllocator, and JobSystem exclusively.
unsafe impl Send for JoltPhysicsWorld {}

impl Drop for JoltPhysicsWorld {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            unsafe {
                ffi::vectis_jolt_world_destroy(self.raw);
            }
            self.raw = ptr::null_mut();
        }
    }
}

pub fn is_jolt_available() -> bool {
    true
}

pub fn backend_metadata() -> BackendMetadata {
    let config_str = unsafe {
        let ptr = ffi::vectis_jolt_configuration_string();
        if ptr.is_null() {
            "unknown".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().trim().to_string()
        }
    };
    let double_precision = unsafe { ffi::vectis_jolt_is_double_precision() != 0 };
    let deterministic = unsafe { ffi::vectis_jolt_is_cross_platform_deterministic() != 0 };

    BackendMetadata {
        backend_name: "jolt".to_string(),
        available: true,
        jolt_version: JOLT_VERSION.to_string(),
        jolt_git_tag: JOLT_GIT_TAG.to_string(),
        jolt_git_commit: JOLT_GIT_COMMIT.to_string(),
        jolt_abi_configuration: config_str,
        double_precision,
        cross_platform_deterministic: deterministic,
        single_threaded_default: true,
        target_triple: option_env!("VECTIS_PHYSICS_TARGET")
            .unwrap_or("unknown")
            .to_string(),
        crate_version: env!("CARGO_PKG_VERSION").to_string(),
    }
}

fn c_err_to_string(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

fn sub_origin(world_pos: [f64; 3], origin: [f64; 3]) -> [f64; 3] {
    [
        world_pos[0] - origin[0],
        world_pos[1] - origin[1],
        world_pos[2] - origin[2],
    ]
}

fn add_origin(local_pos: [f64; 3], origin: [f64; 3]) -> [f64; 3] {
    [
        local_pos[0] + origin[0],
        local_pos[1] + origin[1],
        local_pos[2] + origin[2],
    ]
}

fn motion_to_raw(m: MotionType) -> u32 {
    match m {
        MotionType::Static => ffi::VECTIS_MOTION_STATIC,
        MotionType::Kinematic => ffi::VECTIS_MOTION_KINEMATIC,
        MotionType::Dynamic => ffi::VECTIS_MOTION_DYNAMIC,
    }
}

fn motion_from_raw(raw: u32) -> MotionType {
    match raw {
        ffi::VECTIS_MOTION_STATIC => MotionType::Static,
        ffi::VECTIS_MOTION_KINEMATIC => MotionType::Kinematic,
        _ => MotionType::Dynamic,
    }
}

/// Owned backing buffers keeping FFI shape pointers alive for the duration of `vectis_jolt_add_body`.
struct PreparedShape {
    points_flat: Vec<f64>,
    indices_flat: Vec<u32>,
    child_points: Vec<Vec<f64>>,
    children_c: Vec<ffi::VectisCompoundChildC>,
    desc: ffi::VectisShapeDescC,
}

impl PreparedShape {
    fn from_shape(shape: &ColliderShape) -> Self {
        let mut prepared = Self {
            points_flat: Vec::new(),
            indices_flat: Vec::new(),
            child_points: Vec::new(),
            children_c: Vec::new(),
            desc: ffi::VectisShapeDescC {
                kind: ffi::VECTIS_SHAPE_BOX,
                params: [0.0; 3],
                points_xyz: ptr::null(),
                num_points: 0,
                triangle_indices: ptr::null(),
                num_triangles: 0,
                compound_children: ptr::null(),
                num_compound_children: 0,
            },
        };

        match shape {
            ColliderShape::Box { half_extents } => {
                prepared.desc.kind = ffi::VECTIS_SHAPE_BOX;
                prepared.desc.params = *half_extents;
            }
            ColliderShape::Sphere { radius } => {
                prepared.desc.kind = ffi::VECTIS_SHAPE_SPHERE;
                prepared.desc.params = [*radius, 0.0, 0.0];
            }
            ColliderShape::Capsule {
                half_height,
                radius,
            } => {
                prepared.desc.kind = ffi::VECTIS_SHAPE_CAPSULE;
                prepared.desc.params = [*half_height, *radius, 0.0];
            }
            ColliderShape::ConvexHull { points } => {
                prepared.points_flat.reserve(points.len() * 3);
                for p in points {
                    prepared.points_flat.extend_from_slice(p);
                }
                prepared.desc.kind = ffi::VECTIS_SHAPE_CONVEX_HULL;
                prepared.desc.points_xyz = prepared.points_flat.as_ptr();
                prepared.desc.num_points = points.len() as u32;
            }
            ColliderShape::TriangleMesh { vertices, indices } => {
                prepared.points_flat.reserve(vertices.len() * 3);
                for v in vertices {
                    prepared.points_flat.extend_from_slice(v);
                }
                prepared.indices_flat.reserve(indices.len() * 3);
                for tri in indices {
                    prepared.indices_flat.extend_from_slice(tri);
                }
                prepared.desc.kind = ffi::VECTIS_SHAPE_TRIANGLE_MESH;
                prepared.desc.points_xyz = prepared.points_flat.as_ptr();
                prepared.desc.num_points = vertices.len() as u32;
                prepared.desc.triangle_indices = prepared.indices_flat.as_ptr();
                prepared.desc.num_triangles = indices.len() as u32;
            }
            ColliderShape::Compound { children } => {
                // Pre-allocate child_points so inner Vec pointers stay stable.
                prepared.child_points.reserve(children.len());
                for child in children {
                    if let ColliderShape::ConvexHull { points } = &child.shape {
                        let mut flat = Vec::with_capacity(points.len() * 3);
                        for p in points {
                            flat.extend_from_slice(p);
                        }
                        prepared.child_points.push(flat);
                    } else {
                        prepared.child_points.push(Vec::new());
                    }
                }
                prepared.children_c.reserve(children.len());
                for (idx, child) in children.iter().enumerate() {
                    let (kind, params, pts_ptr, num_pts) = match &child.shape {
                        ColliderShape::Box { half_extents } => {
                            (ffi::VECTIS_SHAPE_BOX, *half_extents, ptr::null(), 0u32)
                        }
                        ColliderShape::Sphere { radius } => (
                            ffi::VECTIS_SHAPE_SPHERE,
                            [*radius, 0.0, 0.0],
                            ptr::null(),
                            0u32,
                        ),
                        ColliderShape::Capsule {
                            half_height,
                            radius,
                        } => (
                            ffi::VECTIS_SHAPE_CAPSULE,
                            [*half_height, *radius, 0.0],
                            ptr::null(),
                            0u32,
                        ),
                        ColliderShape::ConvexHull { points } => (
                            ffi::VECTIS_SHAPE_CONVEX_HULL,
                            [0.0; 3],
                            prepared.child_points[idx].as_ptr(),
                            points.len() as u32,
                        ),
                        _ => (ffi::VECTIS_SHAPE_BOX, [0.0; 3], ptr::null(), 0u32),
                    };
                    prepared.children_c.push(ffi::VectisCompoundChildC {
                        shape_kind: kind,
                        position: child.local_position,
                        rotation: child.local_rotation,
                        params,
                        points_xyz: pts_ptr,
                        num_points: num_pts,
                    });
                }
                prepared.desc.kind = ffi::VECTIS_SHAPE_COMPOUND;
                prepared.desc.compound_children = prepared.children_c.as_ptr();
                prepared.desc.num_compound_children = prepared.children_c.len() as u32;
            }
        }

        prepared
    }
}

impl JoltPhysicsWorld {
    /// Create a new isolated Jolt physics world with explicit validated settings.
    pub fn new(config: WorldConfig) -> Result<Self, PhysicsError> {
        validate_world_config(&config)?;

        let cfg_c = ffi::VectisWorldConfigC {
            max_bodies: config.max_bodies,
            num_body_mutexes: config.num_body_mutexes,
            max_body_pairs: config.max_body_pairs,
            max_contact_constraints: config.max_contact_constraints,
            temp_allocator_bytes: config.temp_allocator_bytes,
            worker_threads: config.worker_threads,
            collision_steps: config.collision_steps,
            velocity_steps: config.velocity_steps,
            position_steps: config.position_steps,
            allow_sleeping: u8::from(config.allow_sleeping),
            gravity: config.gravity,
            penetration_slop: config.penetration_slop,
            speculative_contact_distance: config.speculative_contact_distance,
            baumgarte: config.baumgarte,
            time_before_sleep: config.time_before_sleep,
            point_velocity_sleep_threshold: config.point_velocity_sleep_threshold,
        };

        let mut raw: *mut ffi::VectisJoltWorld = ptr::null_mut();
        let mut err_buf = [0 as c_char; 256];
        let status = unsafe {
            ffi::vectis_jolt_world_create(&cfg_c, &mut raw, err_buf.as_mut_ptr(), err_buf.len())
        };
        if status != ffi::VECTIS_JOLT_OK || raw.is_null() {
            let detail = c_err_to_string(&err_buf);
            return Err(match status {
                ffi::VECTIS_JOLT_ERR_INVALID_PARAM => PhysicsError::invalid("config", detail),
                _ => PhysicsError::InternalError { detail },
            });
        }

        let world_origin = config.world_origin;
        Ok(Self {
            raw,
            config,
            world_origin,
            step_index: 0,
            next_internal_key: 1,
            entities: BTreeMap::new(),
            key_to_entity: HashMap::new(),
            vehicles: BTreeMap::new(),
            characters: BTreeMap::new(),
        })
    }

    pub fn config(&self) -> &WorldConfig {
        &self.config
    }

    pub fn world_origin(&self) -> [f64; 3] {
        self.world_origin
    }

    pub fn step_index(&self) -> u64 {
        self.step_index
    }

    pub fn body_count(&self) -> usize {
        self.entities.len()
    }

    pub fn contains_entity(&self, entity_id: &str) -> bool {
        self.entities.contains_key(entity_id)
    }

    /// Register a `GroupFilterTable` for a collision group ID (M16 ragdoll/vehicle filtering).
    /// Subgroups listed in `disabled_pairs` will not collide with each other inside `group_id`.
    pub fn register_collision_group_filter(
        &mut self,
        group_id: u32,
        num_sub_groups: u32,
        disabled_pairs: &[(u32, u32)],
    ) -> Result<(), PhysicsError> {
        if num_sub_groups == 0 {
            return Err(PhysicsError::invalid("num_sub_groups", "must be > 0"));
        }
        let mut flat = Vec::with_capacity(disabled_pairs.len() * 2);
        for &(a, b) in disabled_pairs {
            if a >= num_sub_groups || b >= num_sub_groups {
                return Err(PhysicsError::invalid(
                    "disabled_pairs",
                    format!("subgroup pair ({a}, {b}) exceeds num_sub_groups ({num_sub_groups})"),
                ));
            }
            flat.push(a);
            flat.push(b);
        }

        let mut err_buf = [0 as c_char; 256];
        let status = unsafe {
            ffi::vectis_jolt_register_group_filter(
                self.raw,
                group_id,
                num_sub_groups,
                if flat.is_empty() {
                    ptr::null()
                } else {
                    flat.as_ptr()
                },
                disabled_pairs.len() as u32,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::invalid(
                "collision_group_filter",
                c_err_to_string(&err_buf),
            ));
        }
        Ok(())
    }

    /// Add a single rigid body with a unique persistent `entity_id`.
    pub fn add_body(&mut self, desc: &BodyDesc) -> Result<BodyHandle, PhysicsError> {
        validate_body_desc(desc)?;
        if self.entities.contains_key(&desc.entity_id) {
            return Err(PhysicsError::DuplicateEntity {
                entity_id: desc.entity_id.clone(),
            });
        }

        let internal_key = self.next_internal_key;
        let prepared = PreparedShape::from_shape(&desc.shape);
        let norm_rot = validate_and_normalize_quat("rotation", desc.rotation)?;
        let local_pos = sub_origin(desc.position, self.world_origin);

        let (has_group, group_id, sub_group_id) = match desc.collision_group {
            Some(g) => (1u8, g.group_id, g.sub_group_id),
            None => (0u8, 0u32, 0u32),
        };

        let desc_c = ffi::VectisBodyDescC {
            user_data: internal_key,
            motion_type: motion_to_raw(desc.motion_type),
            collision_layer: desc.effective_layer().to_raw(),
            motion_quality: match desc.motion_quality {
                MotionQuality::Discrete => ffi::VECTIS_QUALITY_DISCRETE,
                MotionQuality::LinearCast => ffi::VECTIS_QUALITY_LINEAR_CAST,
            },
            allowed_dofs: desc.allowed_dofs.to_bits(),
            has_mass_override: u8::from(desc.mass_kg.is_some()),
            allow_sleeping: u8::from(desc.allow_sleeping),
            is_sensor: u8::from(desc.is_sensor),
            has_collision_group: has_group,
            collision_group_id: group_id,
            collision_sub_group_id: sub_group_id,
            position: local_pos,
            rotation: norm_rot,
            linear_velocity: desc.linear_velocity,
            angular_velocity: desc.angular_velocity,
            mass_kg: desc.mass_kg.unwrap_or(0.0),
            restitution: desc.restitution,
            friction: desc.friction,
            linear_damping: desc.linear_damping,
            angular_damping: desc.angular_damping,
            gravity_factor: desc.gravity_factor,
            shape: prepared.desc,
        };

        let mut jolt_body_id = 0u32;
        let mut err_buf = [0 as c_char; 256];
        let status = unsafe {
            ffi::vectis_jolt_add_body(
                self.raw,
                &desc_c,
                &mut jolt_body_id,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        drop(prepared);

        if status != ffi::VECTIS_JOLT_OK {
            let detail = c_err_to_string(&err_buf);
            return Err(match status {
                ffi::VECTIS_JOLT_ERR_SHAPE_CREATE => PhysicsError::ShapeCreationFailed { detail },
                ffi::VECTIS_JOLT_ERR_BODY_LIMIT => PhysicsError::BodyLimitReached {
                    max_bodies: self.config.max_bodies,
                },
                ffi::VECTIS_JOLT_ERR_INVALID_PARAM => PhysicsError::invalid("body_desc", detail),
                _ => PhysicsError::InternalError { detail },
            });
        }

        self.next_internal_key += 1;
        self.entities.insert(
            desc.entity_id.clone(),
            BodyRecord {
                internal_key,
                jolt_body_id,
            },
        );
        self.key_to_entity
            .insert(internal_key, desc.entity_id.clone());

        Ok(BodyHandle {
            entity_id: desc.entity_id.clone(),
            internal_key,
            jolt_body_id,
        })
    }

    /// Deterministically validate, sort by persistent `entity_id` ascending, add all bodies
    /// in stable persistent-ID order, and optimize the broad phase.
    pub fn add_bodies_sorted(
        &mut self,
        bodies: &[BodyDesc],
    ) -> Result<Vec<BodyHandle>, PhysicsError> {
        let mut seen = BTreeSet::new();
        for desc in bodies {
            validate_body_desc(desc)?;
            if self.entities.contains_key(&desc.entity_id) || !seen.insert(desc.entity_id.as_str())
            {
                return Err(PhysicsError::DuplicateEntity {
                    entity_id: desc.entity_id.clone(),
                });
            }
        }

        let mut ordered: Vec<&BodyDesc> = bodies.iter().collect();
        ordered.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));

        let mut handles = Vec::with_capacity(ordered.len());
        for desc in ordered {
            handles.push(self.add_body(desc)?);
        }
        self.optimize_broad_phase()?;
        Ok(handles)
    }

    /// Remove and destroy a body by persistent `entity_id`.
    pub fn remove_body(&mut self, entity_id: &str) -> Result<(), PhysicsError> {
        let rec = self
            .entities
            .remove(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        self.key_to_entity.remove(&rec.internal_key);

        let status = unsafe { ffi::vectis_jolt_remove_body(self.raw, rec.jolt_body_id) };
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::InternalError {
                detail: format!(
                    "failed to remove Jolt body {} (status={status})",
                    rec.jolt_body_id
                ),
            });
        }
        Ok(())
    }

    /// Rebuild/rebalance Jolt's broad-phase quadtree after bulk geometry loading.
    pub fn optimize_broad_phase(&mut self) -> Result<(), PhysicsError> {
        let status = unsafe { ffi::vectis_jolt_optimize_broad_phase(self.raw) };
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::InternalError {
                detail: format!("optimize_broad_phase failed (status={status})"),
            });
        }
        Ok(())
    }

    /// Advance the physics simulation by one fixed timestep in seconds.
    pub fn step(&mut self, dt_seconds: f64) -> Result<StepStats, PhysicsError> {
        validate_dt(dt_seconds)?;

        let mut res = ffi::VectisStepResultC::default();
        let status = unsafe { ffi::vectis_jolt_step(self.raw, dt_seconds as f32, &mut res) };
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::InternalError {
                detail: format!("vectis_jolt_step failed (status={status})"),
            });
        }
        if res.update_error_bits != 0 {
            return Err(PhysicsError::StepFailed {
                error_bits: res.update_error_bits,
                detail: "Jolt PhysicsSystem::Update reported capacity/manifold overflow"
                    .to_string(),
            });
        }

        self.step_index += 1;
        Ok(StepStats {
            step_index: self.step_index,
            dt_seconds,
            active_body_count: res.active_body_count as usize,
            contact_count: res.contact_count as usize,
            update_error_bits: res.update_error_bits,
        })
    }

    /// Convenience helper for Vectis's fixed 60 Hz (`1.0 / 60.0` s) simulation tick.
    pub fn step_fixed_60hz(&mut self) -> Result<StepStats, PhysicsError> {
        self.step(DEFAULT_FIXED_DT_SECONDS)
    }

    /// Query a body's current world-space transform, velocities, AABB, and sleep status.
    pub fn body_state(&self, entity_id: &str) -> Result<BodyState, PhysicsError> {
        let rec = self
            .entities
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        self.read_body_state(entity_id, rec.jolt_body_id)
    }

    /// Read all bodies' current states in deterministic sorted `entity_id` order.
    pub fn all_body_states(&self) -> Result<Vec<BodyState>, PhysicsError> {
        let mut out = Vec::with_capacity(self.entities.len());
        for (entity_id, rec) in &self.entities {
            out.push(self.read_body_state(entity_id, rec.jolt_body_id)?);
        }
        Ok(out)
    }

    fn read_body_state(
        &self,
        entity_id: &str,
        jolt_body_id: u32,
    ) -> Result<BodyState, PhysicsError> {
        let mut state_c = ffi::VectisBodyStateC::default();
        let status =
            unsafe { ffi::vectis_jolt_get_body_state(self.raw, jolt_body_id, &mut state_c) };
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            });
        }

        Ok(BodyState {
            entity_id: entity_id.to_string(),
            motion_type: motion_from_raw(state_c.motion_type),
            position: add_origin(state_c.position, self.world_origin),
            rotation: state_c.rotation,
            linear_velocity: state_c.linear_velocity,
            angular_velocity: state_c.angular_velocity,
            aabb_min: add_origin(state_c.aabb_min, self.world_origin),
            aabb_max: add_origin(state_c.aabb_max, self.world_origin),
            is_active: state_c.is_active != 0,
        })
    }

    /// Update a body's world transform in place (without rebuilding the body).
    pub fn set_body_transform(
        &mut self,
        entity_id: &str,
        position: [f64; 3],
        rotation: [f64; 4],
        activate: bool,
    ) -> Result<(), PhysicsError> {
        validate_vec3_finite("position", position)?;
        let norm_rot = validate_and_normalize_quat("rotation", rotation)?;
        let rec = self
            .entities
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let local_pos = sub_origin(position, self.world_origin);
        let status = unsafe {
            ffi::vectis_jolt_set_body_transform(
                self.raw,
                rec.jolt_body_id,
                local_pos.as_ptr(),
                norm_rot.as_ptr(),
                u8::from(activate),
            )
        };
        map_simple_status(status, entity_id)
    }

    /// Set linear and angular velocity on a non-static body.
    pub fn set_body_velocities(
        &mut self,
        entity_id: &str,
        linear_velocity: [f64; 3],
        angular_velocity: [f64; 3],
    ) -> Result<(), PhysicsError> {
        validate_vec3_finite("linear_velocity", linear_velocity)?;
        validate_vec3_finite("angular_velocity", angular_velocity)?;
        let rec = self
            .entities
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let status = unsafe {
            ffi::vectis_jolt_set_body_velocities(
                self.raw,
                rec.jolt_body_id,
                linear_velocity.as_ptr(),
                angular_velocity.as_ptr(),
            )
        };
        map_simple_status(status, entity_id)
    }

    /// Apply a continuous world-space force (Newtons) to a dynamic body for the next step.
    pub fn add_force(&mut self, entity_id: &str, force: [f64; 3]) -> Result<(), PhysicsError> {
        validate_vec3_finite("force", force)?;
        let rec = self
            .entities
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let status =
            unsafe { ffi::vectis_jolt_add_force(self.raw, rec.jolt_body_id, force.as_ptr()) };
        map_simple_status(status, entity_id)
    }

    /// Apply an instantaneous world-space impulse (N·s) to a dynamic body.
    pub fn add_impulse(&mut self, entity_id: &str, impulse: [f64; 3]) -> Result<(), PhysicsError> {
        validate_vec3_finite("impulse", impulse)?;
        let rec = self
            .entities
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let status =
            unsafe { ffi::vectis_jolt_add_impulse(self.raw, rec.jolt_body_id, impulse.as_ptr()) };
        map_simple_status(status, entity_id)
    }

    /// Apply a world-space torque (N·m) to a dynamic body for the next step.
    pub fn add_torque(&mut self, entity_id: &str, torque: [f64; 3]) -> Result<(), PhysicsError> {
        validate_vec3_finite("torque", torque)?;
        let rec = self
            .entities
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let status =
            unsafe { ffi::vectis_jolt_add_torque(self.raw, rec.jolt_body_id, torque.as_ptr()) };
        map_simple_status(status, entity_id)
    }

    /// Wake or put to sleep a non-static body.
    pub fn set_body_active(&mut self, entity_id: &str, active: bool) -> Result<(), PhysicsError> {
        let rec = self
            .entities
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let status = unsafe {
            ffi::vectis_jolt_set_body_active(self.raw, rec.jolt_body_id, u8::from(active))
        };
        map_simple_status(status, entity_id)
    }

    /// Dynamically switch a body's collision layer (e.g., character entering/exiting vehicle seat).
    pub fn set_collision_layer(
        &mut self,
        entity_id: &str,
        layer: CollisionLayer,
    ) -> Result<(), PhysicsError> {
        let rec = self
            .entities
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let status = unsafe {
            ffi::vectis_jolt_set_body_collision_layer(self.raw, rec.jolt_body_id, layer.to_raw())
        };
        map_simple_status(status, entity_id)
    }

    /// Shift the internal Jolt origin in-place without rebuilding bodies, losing velocities,
    /// or breaking constraints (supports M14 local-origin shifting vs native f64 comparison).
    pub fn shift_world_origin(&mut self, new_origin: [f64; 3]) -> Result<(), PhysicsError> {
        validate_vec3_finite("new_origin", new_origin)?;
        let delta_local = [
            self.world_origin[0] - new_origin[0],
            self.world_origin[1] - new_origin[1],
            self.world_origin[2] - new_origin[2],
        ];
        let status = unsafe { ffi::vectis_jolt_shift_all_bodies(self.raw, delta_local.as_ptr()) };
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::InternalError {
                detail: format!("shift_world_origin failed (status={status})"),
            });
        }
        self.world_origin = new_origin;
        self.config.world_origin = new_origin;
        Ok(())
    }

    /// Return all active and sleeping resting contact pairs in deterministic canonical order
    /// (`entity_a <= entity_b`, sorted by `(entity_a, entity_b, sub_shape_a, sub_shape_b)`).
    pub fn active_contacts(&self) -> Vec<ContactPair> {
        let count = unsafe { ffi::vectis_jolt_contact_count(self.raw) };
        if count == 0 {
            return Vec::new();
        }
        let mut raw_buf = vec![ffi::VectisContactPairC::default(); count as usize];
        let written = unsafe {
            ffi::vectis_jolt_get_contacts(self.raw, raw_buf.as_mut_ptr(), raw_buf.len() as u32)
        } as usize;

        let mut contacts = Vec::with_capacity(written);
        for c in &raw_buf[..written] {
            let (Some(name_a), Some(name_b)) = (
                self.key_to_entity.get(&c.user_data_a),
                self.key_to_entity.get(&c.user_data_b),
            ) else {
                continue;
            };
            let pt_a = add_origin(c.world_point_a, self.world_origin);
            let pt_b = add_origin(c.world_point_b, self.world_origin);
            let swap = name_a > name_b || (name_a == name_b && c.sub_shape_a > c.sub_shape_b);
            let pair = if !swap {
                ContactPair {
                    entity_a: name_a.clone(),
                    entity_b: name_b.clone(),
                    sub_shape_a: c.sub_shape_a,
                    sub_shape_b: c.sub_shape_b,
                    world_point_a: pt_a,
                    world_point_b: pt_b,
                    world_normal: c.world_normal,
                    penetration_depth: c.penetration_depth,
                    is_sleeping: c.is_sleeping != 0,
                }
            } else {
                ContactPair {
                    entity_a: name_b.clone(),
                    entity_b: name_a.clone(),
                    sub_shape_a: c.sub_shape_b,
                    sub_shape_b: c.sub_shape_a,
                    world_point_a: pt_b,
                    world_point_b: pt_a,
                    world_normal: [-c.world_normal[0], -c.world_normal[1], -c.world_normal[2]],
                    penetration_depth: c.penetration_depth,
                    is_sleeping: c.is_sleeping != 0,
                }
            };
            contacts.push(pair);
        }

        contacts.sort_by(|a, b| {
            a.entity_a
                .cmp(&b.entity_a)
                .then_with(|| a.entity_b.cmp(&b.entity_b))
                .then_with(|| a.sub_shape_a.cmp(&b.sub_shape_a))
                .then_with(|| a.sub_shape_b.cmp(&b.sub_shape_b))
        });
        contacts
    }

    /// Return all active/resting contacts involving `entity_id`.
    pub fn contacts_for_entity(&self, entity_id: &str) -> Vec<ContactPair> {
        self.active_contacts()
            .into_iter()
            .filter(|c| c.entity_a == entity_id || c.entity_b == entity_id)
            .collect()
    }

    /// Cast a ray against exact oriented collision shapes and return the closest hit.
    pub fn raycast_closest(
        &self,
        origin: [f64; 3],
        direction: [f64; 3],
        max_distance: f64,
    ) -> Result<Option<RaycastHit>, PhysicsError> {
        self.raycast_closest_filtered(origin, direction, max_distance, None)
    }

    /// Cast a ray against exact oriented collision shapes, optionally ignoring one entity
    /// (e.g., vehicle chassis during M15 wheel suspension raycasts).
    pub fn raycast_closest_filtered(
        &self,
        origin: [f64; 3],
        direction: [f64; 3],
        max_distance: f64,
        ignore_entity_id: Option<&str>,
    ) -> Result<Option<RaycastHit>, PhysicsError> {
        let unit_dir = validate_raycast(origin, direction, max_distance)?;
        let (has_ignore, ignore_id) = match ignore_entity_id {
            Some(eid) => match self.entities.get(eid) {
                Some(rec) => (1u8, rec.jolt_body_id),
                None => {
                    return Err(PhysicsError::EntityNotFound {
                        entity_id: eid.to_string(),
                    })
                }
            },
            None => (0u8, 0u32),
        };

        let local_origin = sub_origin(origin, self.world_origin);
        let mut has_hit = 0u8;
        let mut hit_c = ffi::VectisRaycastHitC::default();
        let status = unsafe {
            ffi::vectis_jolt_raycast_closest(
                self.raw,
                local_origin.as_ptr(),
                unit_dir.as_ptr(),
                max_distance,
                has_ignore,
                ignore_id,
                &mut has_hit,
                &mut hit_c,
            )
        };
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::InternalError {
                detail: format!("raycast_closest failed (status={status})"),
            });
        }
        if has_hit == 0 {
            return Ok(None);
        }
        let Some(entity_id) = self.key_to_entity.get(&hit_c.user_data) else {
            return Ok(None);
        };
        Ok(Some(RaycastHit {
            entity_id: entity_id.clone(),
            distance: hit_c.distance,
            fraction: hit_c.fraction,
            world_point: add_origin(hit_c.world_point, self.world_origin),
            world_normal: hit_c.world_normal,
        }))
    }

    /// Cast a ray and return all shape hits sorted deterministically by `(distance, entity_id)`.
    pub fn raycast_all(
        &self,
        origin: [f64; 3],
        direction: [f64; 3],
        max_distance: f64,
        ignore_entity_id: Option<&str>,
    ) -> Result<Vec<RaycastHit>, PhysicsError> {
        let unit_dir = validate_raycast(origin, direction, max_distance)?;
        let (has_ignore, ignore_id) = match ignore_entity_id {
            Some(eid) => match self.entities.get(eid) {
                Some(rec) => (1u8, rec.jolt_body_id),
                None => {
                    return Err(PhysicsError::EntityNotFound {
                        entity_id: eid.to_string(),
                    })
                }
            },
            None => (0u8, 0u32),
        };

        let local_origin = sub_origin(origin, self.world_origin);
        let mut capacity = 64u32;
        let mut hits_c = vec![ffi::VectisRaycastHitC::default(); capacity as usize];
        let mut total = 0u32;
        let status = unsafe {
            ffi::vectis_jolt_raycast_all(
                self.raw,
                local_origin.as_ptr(),
                unit_dir.as_ptr(),
                max_distance,
                has_ignore,
                ignore_id,
                hits_c.as_mut_ptr(),
                capacity,
                &mut total,
            )
        };
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::InternalError {
                detail: format!("raycast_all failed (status={status})"),
            });
        }
        if total > capacity {
            capacity = total;
            hits_c.resize(capacity as usize, ffi::VectisRaycastHitC::default());
            let status2 = unsafe {
                ffi::vectis_jolt_raycast_all(
                    self.raw,
                    local_origin.as_ptr(),
                    unit_dir.as_ptr(),
                    max_distance,
                    has_ignore,
                    ignore_id,
                    hits_c.as_mut_ptr(),
                    capacity,
                    &mut total,
                )
            };
            if status2 != ffi::VECTIS_JOLT_OK {
                return Err(PhysicsError::InternalError {
                    detail: format!("raycast_all resize retry failed (status={status2})"),
                });
            }
        }

        let mut out = Vec::with_capacity(total as usize);
        for h in &hits_c[..total as usize] {
            if let Some(entity_id) = self.key_to_entity.get(&h.user_data) {
                out.push(RaycastHit {
                    entity_id: entity_id.clone(),
                    distance: h.distance,
                    fraction: h.fraction,
                    world_point: add_origin(h.world_point, self.world_origin),
                    world_normal: h.world_normal,
                });
            }
        }
        out.sort_by(|a, b| {
            a.distance
                .total_cmp(&b.distance)
                .then_with(|| a.entity_id.cmp(&b.entity_id))
        });
        Ok(out)
    }

    /// Create a swing-twist joint connecting two bodies (M16 ragdoll hips/shoulders/spine).
    pub fn add_swing_twist_joint(
        &mut self,
        desc: &SwingTwistJointDesc,
    ) -> Result<u64, PhysicsError> {
        validate_swing_twist_joint(desc)?;
        let r1 = self
            .entities
            .get(&desc.entity_a)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: desc.entity_a.clone(),
            })?;
        let r2 = self
            .entities
            .get(&desc.entity_b)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: desc.entity_b.clone(),
            })?;

        let desc_c = ffi::VectisSwingTwistDescC {
            body_id_1: r1.jolt_body_id,
            body_id_2: r2.jolt_body_id,
            anchor: sub_origin(desc.anchor, self.world_origin),
            twist_axis: desc.twist_axis,
            plane_axis: desc.plane_axis,
            normal_half_cone_rad: desc.normal_half_cone_rad,
            plane_half_cone_rad: desc.plane_half_cone_rad,
            twist_min_rad: desc.twist_min_rad,
            twist_max_rad: desc.twist_max_rad,
            max_friction_torque: desc.max_friction_torque,
        };

        let mut cid = 0u64;
        let mut err_buf = [0 as c_char; 256];
        let status = unsafe {
            ffi::vectis_jolt_add_swing_twist_joint(
                self.raw,
                &desc_c,
                &mut cid,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != ffi::VECTIS_JOLT_OK {
            let detail = c_err_to_string(&err_buf);
            return Err(match status {
                ffi::VECTIS_JOLT_ERR_BODY_NOT_FOUND => PhysicsError::EntityNotFound {
                    entity_id: format!("{} or {}", desc.entity_a, desc.entity_b),
                },
                ffi::VECTIS_JOLT_ERR_CONSTRAINT_CREATE => PhysicsError::ConstraintFailed { detail },
                _ => PhysicsError::ConstraintFailed { detail },
            });
        }
        Ok(cid)
    }

    /// Create a hinge joint connecting two bodies (M16 ragdoll knees/elbows).
    pub fn add_hinge_joint(&mut self, desc: &HingeJointDesc) -> Result<u64, PhysicsError> {
        validate_hinge_joint(desc)?;
        let r1 = self
            .entities
            .get(&desc.entity_a)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: desc.entity_a.clone(),
            })?;
        let r2 = self
            .entities
            .get(&desc.entity_b)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: desc.entity_b.clone(),
            })?;

        let desc_c = ffi::VectisHingeDescC {
            body_id_1: r1.jolt_body_id,
            body_id_2: r2.jolt_body_id,
            anchor: sub_origin(desc.anchor, self.world_origin),
            hinge_axis: desc.hinge_axis,
            normal_axis: desc.normal_axis,
            limits_min_rad: desc.limits_min_rad,
            limits_max_rad: desc.limits_max_rad,
            max_friction_torque: desc.max_friction_torque,
        };

        let mut cid = 0u64;
        let mut err_buf = [0 as c_char; 256];
        let status = unsafe {
            ffi::vectis_jolt_add_hinge_joint(
                self.raw,
                &desc_c,
                &mut cid,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != ffi::VECTIS_JOLT_OK {
            let detail = c_err_to_string(&err_buf);
            return Err(match status {
                ffi::VECTIS_JOLT_ERR_BODY_NOT_FOUND => PhysicsError::EntityNotFound {
                    entity_id: format!("{} or {}", desc.entity_a, desc.entity_b),
                },
                ffi::VECTIS_JOLT_ERR_CONSTRAINT_CREATE => PhysicsError::ConstraintFailed { detail },
                _ => PhysicsError::ConstraintFailed { detail },
            });
        }
        Ok(cid)
    }

    /// Remove an existing joint/constraint by its ID.
    pub fn remove_constraint(&mut self, constraint_id: u64) -> Result<(), PhysicsError> {
        let status = unsafe { ffi::vectis_jolt_remove_constraint(self.raw, constraint_id) };
        if status == ffi::VECTIS_JOLT_ERR_CONSTRAINT_NOT_FOUND {
            return Err(PhysicsError::ConstraintFailed {
                detail: format!("constraint {constraint_id} not found"),
            });
        }
        if status != ffi::VECTIS_JOLT_OK {
            return Err(PhysicsError::ConstraintFailed {
                detail: format!("constraint {constraint_id} removal failed (status={status})"),
            });
        }
        Ok(())
    }

    /// Exact number of live rigid bodies currently inside Jolt's `PhysicsSystem`
    /// (includes static/dynamic bodies, vehicle chassis, ragdoll limbs, and active
    /// `CharacterVirtual` inner bodies).
    pub fn jolt_live_body_count(&self) -> usize {
        unsafe { ffi::vectis_jolt_total_physics_bodies(self.raw) as usize }
    }

    /// Exact number of active joint constraints currently registered in Jolt.
    pub fn constraint_count(&self) -> usize {
        unsafe { ffi::vectis_jolt_total_constraints(self.raw) as usize }
    }

    // ========================================================================
    // M15 Four-Wheeled Vehicle API
    // ========================================================================

    /// Create a four-wheeled vehicle backed by Jolt `VehicleConstraint` and
    /// `WheeledVehicleController`. Its chassis is registered under `desc.entity_id`.
    pub fn add_vehicle(&mut self, desc: &VehicleDesc) -> Result<BodyHandle, PhysicsError> {
        validate_vehicle_desc(desc)?;
        if self.entities.contains_key(&desc.entity_id)
            || self.characters.contains_key(&desc.entity_id)
        {
            return Err(PhysicsError::DuplicateEntity {
                entity_id: desc.entity_id.clone(),
            });
        }

        let internal_key = self.next_internal_key;
        let norm_rot = validate_and_normalize_quat("vehicle.rotation", desc.rotation)?;
        let local_pos = sub_origin(desc.position, self.world_origin);

        let wheels_c: [ffi::VectisWheelConfigC; 4] = std::array::from_fn(|i| {
            let w = &desc.wheels[i];
            ffi::VectisWheelConfigC {
                attachment_point: w.attachment_point,
                suspension_min_length: w.suspension_min_length as f32,
                suspension_max_length: w.suspension_max_length as f32,
                suspension_preload_length: w.suspension_preload_length as f32,
                suspension_frequency: w.suspension_frequency as f32,
                suspension_damping: w.suspension_damping as f32,
                radius: w.radius as f32,
                width: w.width as f32,
                max_steer_angle_rad: w.max_steer_angle_rad as f32,
                max_brake_torque: w.max_brake_torque as f32,
                max_handbrake_torque: w.max_handbrake_torque as f32,
                longitudinal_friction: w.longitudinal_friction as f32,
                lateral_friction: w.lateral_friction as f32,
                inertia: w.inertia as f32,
            }
        });

        let desc_c = ffi::VectisVehicleDescC {
            user_data: internal_key,
            position: local_pos,
            rotation: norm_rot,
            chassis_half_extents: desc.chassis_half_extents,
            center_of_mass_offset: desc.center_of_mass_offset,
            mass_kg: desc.mass_kg as f32,
            max_pitch_roll_angle_rad: desc.max_pitch_roll_angle_rad as f32,
            engine_max_torque: desc.engine_max_torque as f32,
            engine_min_rpm: desc.engine_min_rpm as f32,
            engine_max_rpm: desc.engine_max_rpm as f32,
            differential_ratio: desc.differential_ratio as f32,
            anti_roll_bar_stiffness: desc.anti_roll_bar_stiffness as f32,
            drive_layout: desc.drive_layout.to_raw(),
            wheel_collision_mode: desc.wheel_collision_mode.to_raw(),
            wheels: wheels_c,
        };

        let mut chassis_body_id = 0u32;
        let mut err_buf = [0 as c_char; 256];
        let status = unsafe {
            ffi::vectis_jolt_add_vehicle(
                self.raw,
                &desc_c,
                &mut chassis_body_id,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != ffi::VECTIS_JOLT_OK {
            let detail = c_err_to_string(&err_buf);
            return Err(match status {
                ffi::VECTIS_JOLT_ERR_SHAPE_CREATE => PhysicsError::ShapeCreationFailed { detail },
                ffi::VECTIS_JOLT_ERR_BODY_LIMIT => PhysicsError::BodyLimitReached {
                    max_bodies: self.config.max_bodies,
                },
                ffi::VECTIS_JOLT_ERR_INVALID_PARAM => PhysicsError::invalid("vehicle_desc", detail),
                _ => PhysicsError::InternalError { detail },
            });
        }

        self.next_internal_key += 1;
        self.entities.insert(
            desc.entity_id.clone(),
            BodyRecord {
                internal_key,
                jolt_body_id: chassis_body_id,
            },
        );
        self.key_to_entity
            .insert(internal_key, desc.entity_id.clone());
        self.vehicles.insert(
            desc.entity_id.clone(),
            VehicleRecord {
                chassis_body_id,
                seat_offsets: desc.seat_offsets.clone(),
                seat_occupants: vec![None; desc.seat_offsets.len()],
            },
        );

        Ok(BodyHandle {
            entity_id: desc.entity_id.clone(),
            internal_key,
            jolt_body_id: chassis_body_id,
        })
    }

    /// Remove a vehicle, detaching its `VehicleConstraint` and `StepListener` before destroying its chassis.
    pub fn remove_vehicle(&mut self, entity_id: &str) -> Result<(), PhysicsError> {
        let Some(vrec) = self.vehicles.get(entity_id) else {
            return Err(PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            });
        };
        if vrec.seat_occupants.iter().any(Option::is_some) {
            return Err(PhysicsError::invalid(
                "vehicle",
                format!("cannot remove vehicle '{entity_id}' while seats are occupied"),
            ));
        }
        let vrec = self.vehicles.remove(entity_id).expect("checked above");
        if let Some(brec) = self.entities.remove(entity_id) {
            self.key_to_entity.remove(&brec.internal_key);
        }
        let status = unsafe { ffi::vectis_jolt_remove_vehicle(self.raw, vrec.chassis_body_id) };
        map_simple_status(status, entity_id)
    }

    /// Apply per-tick driver input (`throttle`, `brake`, `steer`, `handbrake`) to a vehicle.
    pub fn set_vehicle_input(
        &mut self,
        entity_id: &str,
        input: VehicleInput,
    ) -> Result<(), PhysicsError> {
        validate_vehicle_input(&input)?;
        let vrec = self
            .vehicles
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let input_c = ffi::VectisVehicleInputC {
            throttle: input.throttle,
            brake: input.brake,
            steer: input.steer,
            handbrake: input.handbrake,
        };
        let status =
            unsafe { ffi::vectis_jolt_set_vehicle_input(self.raw, vrec.chassis_body_id, &input_c) };
        map_simple_status(status, entity_id)
    }

    /// Query full chassis and 4-wheel telemetry for a vehicle in world f64 coordinates.
    pub fn vehicle_state(&self, entity_id: &str) -> Result<VehicleState, PhysicsError> {
        let vrec = self
            .vehicles
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let mut state_c = ffi::VectisVehicleStateC::default();
        let status = unsafe {
            ffi::vectis_jolt_get_vehicle_state(self.raw, vrec.chassis_body_id, &mut state_c)
        };
        map_simple_status(status, entity_id)?;

        let wheels: [WheelState; 4] = std::array::from_fn(|i| {
            let w = &state_c.wheels[i];
            let grounded = w.grounded != 0;
            WheelState {
                grounded,
                suspension_length: w.suspension_length,
                suspension_compression: w.suspension_compression,
                contact_position: grounded
                    .then(|| add_origin(w.contact_position, self.world_origin)),
                contact_normal: grounded.then_some(w.contact_normal),
                contact_entity_id: if grounded && w.has_contact_body != 0 {
                    self.key_to_entity.get(&w.contact_user_data).cloned()
                } else {
                    None
                },
                wheel_world_position: add_origin(w.world_position, self.world_origin),
                wheel_world_rotation: w.world_rotation,
                steer_angle_rad: w.steer_angle_rad,
                rotation_angle_rad: w.rotation_angle_rad,
                angular_velocity: w.angular_velocity,
            }
        });

        Ok(VehicleState {
            entity_id: entity_id.to_string(),
            position: add_origin(state_c.position, self.world_origin),
            rotation: state_c.rotation,
            linear_velocity: state_c.linear_velocity,
            angular_velocity: state_c.angular_velocity,
            speed_mps: state_c.speed_mps,
            forward_speed_mps: state_c.forward_speed_mps,
            engine_rpm: state_c.engine_rpm,
            current_gear: state_c.current_gear,
            is_active: state_c.is_active != 0,
            wheels,
        })
    }

    /// Inspect which character (if any) currently occupies `seat_index` on `vehicle_id`.
    pub fn vehicle_seat_occupant(
        &self,
        vehicle_id: &str,
        seat_index: usize,
    ) -> Result<Option<&str>, PhysicsError> {
        let vrec = self
            .vehicles
            .get(vehicle_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: vehicle_id.to_string(),
            })?;
        let slot = vrec.seat_occupants.get(seat_index).ok_or_else(|| {
            PhysicsError::invalid(
                "seat_index",
                format!(
                    "seat_index {seat_index} out of bounds for vehicle '{vehicle_id}' (seats={})",
                    vrec.seat_occupants.len()
                ),
            )
        })?;
        Ok(slot.as_deref())
    }

    // ========================================================================
    // M16 Capsule Character (`CharacterVirtual`) + Ragdoll + Control State Machine
    // ========================================================================

    fn spawn_jolt_character(
        &mut self,
        desc: &CharacterDesc,
        internal_key: u64,
        world_foot_pos: [f64; 3],
        rotation: [f64; 4],
    ) -> Result<u64, PhysicsError> {
        let norm_rot = validate_and_normalize_quat("character.rotation", rotation)?;
        let local_pos = sub_origin(world_foot_pos, self.world_origin);
        let desc_c = ffi::VectisCharacterDescC {
            user_data: internal_key,
            position: local_pos,
            rotation: norm_rot,
            capsule_half_height: desc.capsule_half_height as f32,
            capsule_radius: desc.capsule_radius as f32,
            mass_kg: desc.mass_kg as f32,
            max_strength: desc.max_strength as f32,
            max_slope_angle_rad: desc.max_slope_angle_rad as f32,
            step_up_height: desc.step_up_height as f32,
            stick_to_floor_step_down: desc.stick_to_floor_step_down as f32,
            collision_layer: desc.collision_layer.to_raw(),
        };
        let mut handle = 0u64;
        let mut err_buf = [0 as c_char; 256];
        let status = unsafe {
            ffi::vectis_jolt_add_character(
                self.raw,
                &desc_c,
                &mut handle,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if status != ffi::VECTIS_JOLT_OK {
            let detail = c_err_to_string(&err_buf);
            return Err(match status {
                ffi::VECTIS_JOLT_ERR_SHAPE_CREATE => PhysicsError::ShapeCreationFailed { detail },
                ffi::VECTIS_JOLT_ERR_INVALID_PARAM => {
                    PhysicsError::invalid("character_desc", detail)
                }
                _ => PhysicsError::InternalError { detail },
            });
        }
        Ok(handle)
    }

    /// Spawn a capsule `CharacterVirtual` controller starting in [`CharacterControlState::Walking`].
    pub fn add_character(&mut self, desc: &CharacterDesc) -> Result<u64, PhysicsError> {
        validate_character_desc(desc)?;
        if self.entities.contains_key(&desc.entity_id)
            || self.characters.contains_key(&desc.entity_id)
        {
            return Err(PhysicsError::DuplicateEntity {
                entity_id: desc.entity_id.clone(),
            });
        }

        let internal_key = self.next_internal_key;
        let handle = self.spawn_jolt_character(desc, internal_key, desc.position, desc.rotation)?;

        self.next_internal_key += 1;
        self.key_to_entity
            .insert(internal_key, desc.entity_id.clone());
        self.characters.insert(
            desc.entity_id.clone(),
            CharacterRecord {
                desc: desc.clone(),
                internal_key,
                jolt_handle: Some(handle),
                control_state: CharacterControlState::Walking,
                ragdoll: None,
            },
        );
        Ok(internal_key)
    }

    /// Remove a character cleanly regardless of whether it is `Walking`, `Seated`, or `Ragdoll`.
    pub fn remove_character(&mut self, entity_id: &str) -> Result<(), PhysicsError> {
        let rec =
            self.characters
                .remove(entity_id)
                .ok_or_else(|| PhysicsError::EntityNotFound {
                    entity_id: entity_id.to_string(),
                })?;

        if let Some(handle) = rec.jolt_handle {
            let _ = unsafe { ffi::vectis_jolt_remove_character(self.raw, handle) };
        }
        if let CharacterControlState::Seated {
            ref vehicle_id,
            seat_index,
        } = rec.control_state
        {
            if let Some(vrec) = self.vehicles.get_mut(vehicle_id) {
                if let Some(slot) = vrec.seat_occupants.get_mut(seat_index) {
                    *slot = None;
                }
            }
        }
        if let Some(rag) = rec.ragdoll {
            for cid in rag.constraint_ids {
                let _ = self.remove_constraint(cid);
            }
            for (_, limb_eid) in rag.limbs {
                let _ = self.remove_body(&limb_eid);
            }
        }
        self.key_to_entity.remove(&rec.internal_key);
        Ok(())
    }

    fn convert_character_state_c(
        &self,
        entity_id: &str,
        control_state: CharacterControlState,
        c: &ffi::VectisCharacterStateC,
    ) -> CharacterState {
        let ground_state = match c.ground_state {
            ffi::VECTIS_GROUND_ON_GROUND => CharacterGroundState::OnGround,
            ffi::VECTIS_GROUND_ON_STEEP_GROUND => CharacterGroundState::OnSteepGround,
            ffi::VECTIS_GROUND_NOT_SUPPORTED => CharacterGroundState::NotSupported,
            _ => CharacterGroundState::InAir,
        };
        let has_ground = c.has_ground_body != 0;
        CharacterState {
            entity_id: entity_id.to_string(),
            control_state,
            position: add_origin(c.position, self.world_origin),
            rotation: c.rotation,
            linear_velocity: c.linear_velocity,
            ground_state,
            is_supported: c.is_supported != 0,
            ground_entity_id: if has_ground {
                self.key_to_entity.get(&c.ground_user_data).cloned()
            } else {
                None
            },
            ground_position: has_ground.then(|| add_origin(c.ground_position, self.world_origin)),
            ground_normal: has_ground.then_some(c.ground_normal),
        }
    }

    /// Advance a walking capsule character using Jolt `CharacterVirtual::ExtendedUpdate`
    /// (gravity, ground adhesion, and automatic `WalkStairs` step-up over curbs/stairs).
    ///
    /// Rejects walking input when the character is `Seated` or `Ragdoll` (enforcing zero dual control).
    pub fn step_character(
        &mut self,
        entity_id: &str,
        input: CharacterInput,
        dt_seconds: f64,
    ) -> Result<CharacterState, PhysicsError> {
        validate_character_input(&input)?;
        validate_dt(dt_seconds)?;

        let rec = self
            .characters
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;
        let Some(handle) = rec.jolt_handle else {
            return Err(PhysicsError::invalid(
                "character.control_state",
                format!(
                    "character '{entity_id}' is not in Walking state ({:?}); dual control is forbidden",
                    rec.control_state
                ),
            ));
        };
        if rec.control_state != CharacterControlState::Walking {
            return Err(PhysicsError::invalid(
                "character.control_state",
                format!(
                    "character '{entity_id}' cannot walk while in {:?}",
                    rec.control_state
                ),
            ));
        }

        let (update_rot, rot) = match input.rotation {
            Some(q) => (
                1u8,
                validate_and_normalize_quat("character_input.rotation", q)?,
            ),
            None => (0u8, IDENTITY_QUAT),
        };
        let input_c = ffi::VectisCharacterInputC {
            desired_velocity_xz: input.desired_velocity_xz,
            jump_velocity_y: input.jump_velocity_y,
            rotation: rot,
            update_rotation: update_rot,
        };
        let mut state_c = ffi::VectisCharacterStateC::default();
        let status = unsafe {
            ffi::vectis_jolt_step_character(
                self.raw,
                handle,
                &input_c,
                dt_seconds as f32,
                &mut state_c,
            )
        };
        map_simple_status(status, entity_id)?;
        Ok(self.convert_character_state_c(entity_id, CharacterControlState::Walking, &state_c))
    }

    /// Query a character's current state across Walking, Seated, and Ragdoll control modes.
    pub fn character_state(&self, entity_id: &str) -> Result<CharacterState, PhysicsError> {
        let rec = self
            .characters
            .get(entity_id)
            .ok_or_else(|| PhysicsError::EntityNotFound {
                entity_id: entity_id.to_string(),
            })?;

        match &rec.control_state {
            CharacterControlState::Walking => {
                let handle = rec.jolt_handle.ok_or_else(|| PhysicsError::InternalError {
                    detail: format!("walking character '{entity_id}' missing Jolt handle"),
                })?;
                let mut state_c = ffi::VectisCharacterStateC::default();
                let status =
                    unsafe { ffi::vectis_jolt_get_character_state(self.raw, handle, &mut state_c) };
                map_simple_status(status, entity_id)?;
                Ok(self.convert_character_state_c(
                    entity_id,
                    CharacterControlState::Walking,
                    &state_c,
                ))
            }
            CharacterControlState::Seated {
                vehicle_id,
                seat_index,
            } => {
                let vstate = self.vehicle_state(vehicle_id)?;
                let vrec =
                    self.vehicles
                        .get(vehicle_id)
                        .ok_or_else(|| PhysicsError::EntityNotFound {
                            entity_id: vehicle_id.clone(),
                        })?;
                let local_seat = vrec.seat_offsets[*seat_index];
                let offset_w = quat_rotate_vec3(vstate.rotation, local_seat);
                let seat_pos = [
                    vstate.position[0] + offset_w[0],
                    vstate.position[1] + offset_w[1],
                    vstate.position[2] + offset_w[2],
                ];
                Ok(CharacterState {
                    entity_id: entity_id.to_string(),
                    control_state: rec.control_state.clone(),
                    position: seat_pos,
                    rotation: vstate.rotation,
                    linear_velocity: vstate.linear_velocity,
                    ground_state: CharacterGroundState::OnGround,
                    is_supported: true,
                    ground_entity_id: Some(vehicle_id.clone()),
                    ground_position: Some(seat_pos),
                    ground_normal: Some([0.0, 1.0, 0.0]),
                })
            }
            CharacterControlState::Ragdoll { .. } => {
                let rag = rec
                    .ragdoll
                    .as_ref()
                    .ok_or_else(|| PhysicsError::InternalError {
                        detail: format!("ragdoll character '{entity_id}' missing ragdoll record"),
                    })?;
                let pelvis_eid = &rag.limbs[0].1;
                let pelvis = self.body_state(pelvis_eid)?;
                Ok(CharacterState {
                    entity_id: entity_id.to_string(),
                    control_state: rec.control_state.clone(),
                    position: pelvis.position,
                    rotation: pelvis.rotation,
                    linear_velocity: pelvis.linear_velocity,
                    ground_state: CharacterGroundState::NotSupported,
                    is_supported: false,
                    ground_entity_id: None,
                    ground_position: None,
                    ground_normal: None,
                })
            }
            CharacterControlState::Recovering => Ok(CharacterState {
                entity_id: entity_id.to_string(),
                control_state: CharacterControlState::Recovering,
                position: rec.desc.position,
                rotation: rec.desc.rotation,
                linear_velocity: [0.0; 3],
                ground_state: CharacterGroundState::InAir,
                is_supported: false,
                ground_entity_id: None,
                ground_position: None,
                ground_normal: None,
            }),
        }
    }

    /// Transition a `Walking` character into an unoccupied vehicle seat, destroying its
    /// `CharacterVirtual` inner body so zero duplicate rigid bodies or collision fights occur.
    pub fn character_enter_vehicle(
        &mut self,
        character_id: &str,
        vehicle_id: &str,
        seat_index: usize,
    ) -> Result<CharacterState, PhysicsError> {
        let Some(crec) = self.characters.get(character_id) else {
            return Err(PhysicsError::EntityNotFound {
                entity_id: character_id.to_string(),
            });
        };
        if crec.control_state != CharacterControlState::Walking {
            return Err(PhysicsError::invalid(
                "character.control_state",
                format!(
                    "character '{character_id}' must be Walking to enter vehicle (current: {:?})",
                    crec.control_state
                ),
            ));
        }

        let Some(vrec) = self.vehicles.get(vehicle_id) else {
            return Err(PhysicsError::EntityNotFound {
                entity_id: vehicle_id.to_string(),
            });
        };
        let Some(slot) = vrec.seat_occupants.get(seat_index) else {
            return Err(PhysicsError::invalid(
                "seat_index",
                format!("seat_index {seat_index} out of range for vehicle '{vehicle_id}'"),
            ));
        };
        if let Some(occupant) = slot {
            return Err(PhysicsError::invalid(
                "seat_index",
                format!(
                    "seat {seat_index} of vehicle '{vehicle_id}' is already occupied by '{occupant}'"
                ),
            ));
        }

        // Destroy CharacterVirtual (removes inner kinematic body -> zero duplicate rigid bodies).
        let handle = self
            .characters
            .get_mut(character_id)
            .expect("checked")
            .jolt_handle
            .take()
            .ok_or_else(|| PhysicsError::InternalError {
                detail: "walking character missing handle".to_string(),
            })?;
        let status = unsafe { ffi::vectis_jolt_remove_character(self.raw, handle) };
        map_simple_status(status, character_id)?;

        self.vehicles
            .get_mut(vehicle_id)
            .expect("checked")
            .seat_occupants[seat_index] = Some(character_id.to_string());
        self.characters
            .get_mut(character_id)
            .expect("checked")
            .control_state = CharacterControlState::Seated {
            vehicle_id: vehicle_id.to_string(),
            seat_index,
        };

        self.character_state(character_id)
    }

    /// Exit a `Seated` character from its vehicle, vacating the seat and re-spawning the
    /// capsule `CharacterVirtual` grounded at `exit_offset_local` relative to the vehicle.
    pub fn character_exit_vehicle(
        &mut self,
        character_id: &str,
        exit_offset_local: [f64; 3],
    ) -> Result<CharacterState, PhysicsError> {
        validate_vec3_finite("exit_offset_local", exit_offset_local)?;

        let (vehicle_id, seat_index, desc, internal_key) = {
            let crec =
                self.characters
                    .get(character_id)
                    .ok_or_else(|| PhysicsError::EntityNotFound {
                        entity_id: character_id.to_string(),
                    })?;
            match &crec.control_state {
                CharacterControlState::Seated {
                    vehicle_id,
                    seat_index,
                } => (
                    vehicle_id.clone(),
                    *seat_index,
                    crec.desc.clone(),
                    crec.internal_key,
                ),
                other => {
                    return Err(PhysicsError::invalid(
                        "character.control_state",
                        format!("character '{character_id}' is not Seated (current: {other:?})"),
                    ))
                }
            }
        };

        let vstate = self.vehicle_state(&vehicle_id)?;
        let world_off = quat_rotate_vec3(vstate.rotation, exit_offset_local);
        let raw_exit = [
            vstate.position[0] + world_off[0],
            vstate.position[1] + world_off[1],
            vstate.position[2] + world_off[2],
        ];
        // Raycast downward (ignoring the vehicle chassis) so the character spawns cleanly on the road.
        let ground_y = self
            .raycast_closest_filtered(
                [raw_exit[0], raw_exit[1] + 1.5, raw_exit[2]],
                [0.0, -1.0, 0.0],
                10.0,
                Some(&vehicle_id),
            )?
            .map(|h| h.world_point[1])
            .unwrap_or_else(|| (vstate.position[1] - 0.85).max(0.0));
        let spawn_foot = [raw_exit[0], ground_y + 0.02, raw_exit[2]];

        let handle = self.spawn_jolt_character(&desc, internal_key, spawn_foot, vstate.rotation)?;

        if let Some(vrec) = self.vehicles.get_mut(&vehicle_id) {
            if let Some(slot) = vrec.seat_occupants.get_mut(seat_index) {
                *slot = None;
            }
        }
        let crec = self.characters.get_mut(character_id).expect("checked");
        crec.jolt_handle = Some(handle);
        crec.control_state = CharacterControlState::Walking;

        self.character_state(character_id)
    }

    /// Hand off a `Walking` character to a 7-body, 6-joint constrained Jolt ragdoll
    /// (pelvis, torso, head, 2 arms, 2 legs; `GroupFilterTable` disables adjacent self-collision).
    ///
    /// Destroys the `CharacterVirtual` inner body before spawning ragdoll limbs so zero
    /// duplicate rigid bodies exist.
    pub fn character_trigger_ragdoll(
        &mut self,
        character_id: &str,
        impact_velocity: [f64; 3],
        config: Option<&RagdollConfig>,
    ) -> Result<RagdollState, PhysicsError> {
        validate_vec3_finite("impact_velocity", impact_velocity)?;
        let cfg = config.cloned().unwrap_or_default();
        validate_ragdoll_config(&cfg)?;

        let cur_state = self.character_state(character_id)?;
        if cur_state.control_state != CharacterControlState::Walking {
            return Err(PhysicsError::invalid(
                "character.control_state",
                format!(
                    "character '{character_id}' must be Walking to enter Ragdoll (current: {:?})",
                    cur_state.control_state
                ),
            ));
        }

        // 1. Destroy CharacterVirtual first -> zero duplicate rigid bodies.
        let handle = self
            .characters
            .get_mut(character_id)
            .expect("checked")
            .jolt_handle
            .take()
            .ok_or_else(|| PhysicsError::InternalError {
                detail: "walking character missing Jolt handle".to_string(),
            })?;
        let status = unsafe { ffi::vectis_jolt_remove_character(self.raw, handle) };
        map_simple_status(status, character_id)?;

        // 2. Register GroupFilterTable disabling self-collisions between adjacent/torso limb pairs.
        // Subgroups: 0=pelvis, 1=torso, 2=head, 3=left_arm, 4=right_arm, 5=left_leg, 6=right_leg.
        let disabled_pairs: &[(u32, u32)] = &[
            (0, 1),
            (0, 5),
            (0, 6),
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 6),
            (2, 3),
            (2, 4),
            (5, 6),
        ];
        self.register_collision_group_filter(cfg.collision_group_id, 7, disabled_pairs)?;

        let foot = cur_state.position;
        let rot = cur_state.rotation;
        let init_vel = [
            cur_state.linear_velocity[0] + impact_velocity[0],
            cur_state.linear_velocity[1] + impact_velocity[1],
            cur_state.linear_velocity[2] + impact_velocity[2],
        ];
        let to_world = |local: [f64; 3]| -> [f64; 3] {
            let r = quat_rotate_vec3(rot, local);
            [foot[0] + r[0], foot[1] + r[1], foot[2] + r[2]]
        };

        // 3. Spawn 7 articulated capsule limbs in deterministic subgroup order.
        let limb_specs: [(&str, [f64; 3], f64, f64, f64); 7] = [
            ("pelvis", [0.0, 0.92, 0.0], 0.08, 0.15, 0.20),
            ("torso", [0.0, 1.26, 0.0], 0.16, 0.16, 0.30),
            ("head", [0.0, 1.62, 0.0], 0.05, 0.12, 0.08),
            ("left_arm", [-0.30, 1.24, 0.0], 0.20, 0.07, 0.07),
            ("right_arm", [0.30, 1.24, 0.0], 0.20, 0.07, 0.07),
            ("left_leg", [-0.14, 0.44, 0.0], 0.34, 0.09, 0.14),
            ("right_leg", [0.14, 0.44, 0.0], 0.34, 0.09, 0.14),
        ];

        let mut limbs = Vec::with_capacity(7);
        for (idx, &(limb_name, local_pos, half_h, radius, mass_frac)) in
            limb_specs.iter().enumerate()
        {
            let eid = format!("{character_id}__ragdoll_{idx}_{limb_name}");
            let mut desc = BodyDesc::dynamic_capsule(
                eid.clone(),
                to_world(local_pos),
                half_h,
                radius,
                cfg.total_mass_kg * mass_frac,
            )
            .with_rotation(rot)
            .with_friction(0.6)
            .with_restitution(0.05)
            .with_collision_layer(CollisionLayer::Ragdoll)
            .with_collision_group(cfg.collision_group_id, idx as u32);
            desc.linear_velocity = init_vel;
            desc.linear_damping = 0.08;
            desc.angular_damping = 0.12;
            self.add_body(&desc)?;
            limbs.push((limb_name.to_string(), eid));
        }

        // 4. Connect 6 bounded Jolt joints (4 SwingTwist + 2 Hinge).
        let axis_x = quat_rotate_vec3(rot, [1.0, 0.0, 0.0]);
        let axis_y = quat_rotate_vec3(rot, [0.0, 1.0, 0.0]);
        let axis_neg_y = [-axis_y[0], -axis_y[1], -axis_y[2]];

        let constraint_ids = vec![
            self.add_swing_twist_joint(&SwingTwistJointDesc {
                entity_a: limbs[0].1.clone(),
                entity_b: limbs[1].1.clone(),
                anchor: to_world([0.0, 1.05, 0.0]),
                twist_axis: axis_y,
                plane_axis: axis_x,
                normal_half_cone_rad: cfg.spine_cone_limit_rad,
                plane_half_cone_rad: cfg.spine_cone_limit_rad,
                twist_min_rad: -0.4,
                twist_max_rad: 0.4,
                max_friction_torque: cfg.joint_friction_torque,
            })?,
            self.add_swing_twist_joint(&SwingTwistJointDesc {
                entity_a: limbs[1].1.clone(),
                entity_b: limbs[2].1.clone(),
                anchor: to_world([0.0, 1.48, 0.0]),
                twist_axis: axis_y,
                plane_axis: axis_x,
                normal_half_cone_rad: cfg.neck_cone_limit_rad,
                plane_half_cone_rad: cfg.neck_cone_limit_rad,
                twist_min_rad: -0.6,
                twist_max_rad: 0.6,
                max_friction_torque: cfg.joint_friction_torque,
            })?,
            self.add_swing_twist_joint(&SwingTwistJointDesc {
                entity_a: limbs[1].1.clone(),
                entity_b: limbs[3].1.clone(),
                anchor: to_world([-0.22, 1.40, 0.0]),
                twist_axis: axis_neg_y,
                plane_axis: axis_x,
                normal_half_cone_rad: cfg.shoulder_cone_limit_rad,
                plane_half_cone_rad: cfg.shoulder_cone_limit_rad,
                twist_min_rad: -0.6,
                twist_max_rad: 0.6,
                max_friction_torque: cfg.joint_friction_torque,
            })?,
            self.add_swing_twist_joint(&SwingTwistJointDesc {
                entity_a: limbs[1].1.clone(),
                entity_b: limbs[4].1.clone(),
                anchor: to_world([0.22, 1.40, 0.0]),
                twist_axis: axis_neg_y,
                plane_axis: axis_x,
                normal_half_cone_rad: cfg.shoulder_cone_limit_rad,
                plane_half_cone_rad: cfg.shoulder_cone_limit_rad,
                twist_min_rad: -0.6,
                twist_max_rad: 0.6,
                max_friction_torque: cfg.joint_friction_torque,
            })?,
            self.add_hinge_joint(&HingeJointDesc {
                entity_a: limbs[0].1.clone(),
                entity_b: limbs[5].1.clone(),
                anchor: to_world([-0.14, 0.84, 0.0]),
                hinge_axis: axis_x,
                normal_axis: axis_neg_y,
                limits_min_rad: cfg.hip_hinge_min_rad,
                limits_max_rad: cfg.hip_hinge_max_rad,
                max_friction_torque: cfg.joint_friction_torque,
            })?,
            self.add_hinge_joint(&HingeJointDesc {
                entity_a: limbs[0].1.clone(),
                entity_b: limbs[6].1.clone(),
                anchor: to_world([0.14, 0.84, 0.0]),
                hinge_axis: axis_x,
                normal_axis: axis_neg_y,
                limits_min_rad: cfg.hip_hinge_min_rad,
                limits_max_rad: cfg.hip_hinge_max_rad,
                max_friction_torque: cfg.joint_friction_torque,
            })?,
        ];

        let limb_entity_ids: Vec<String> = limbs.iter().map(|(_, eid)| eid.clone()).collect();
        let crec = self.characters.get_mut(character_id).expect("checked");
        crec.control_state = CharacterControlState::Ragdoll {
            limb_entity_ids,
            constraint_ids: constraint_ids.clone(),
        };
        crec.ragdoll = Some(RagdollRecord {
            collision_group_id: cfg.collision_group_id,
            limbs,
            constraint_ids,
        });

        self.character_ragdoll_state(character_id)?
            .ok_or_else(|| PhysicsError::InternalError {
                detail: "ragdoll state missing right after creation".to_string(),
            })
    }

    /// Read all limb states and joint IDs of an active ragdoll, or `None` if not in ragdoll mode.
    pub fn character_ragdoll_state(
        &self,
        character_id: &str,
    ) -> Result<Option<RagdollState>, PhysicsError> {
        let crec =
            self.characters
                .get(character_id)
                .ok_or_else(|| PhysicsError::EntityNotFound {
                    entity_id: character_id.to_string(),
                })?;
        let Some(rag) = &crec.ragdoll else {
            return Ok(None);
        };
        let mut limb_states = Vec::with_capacity(rag.limbs.len());
        for (limb_name, eid) in &rag.limbs {
            limb_states.push(RagdollLimbState {
                limb_name: limb_name.clone(),
                entity_id: eid.clone(),
                body_state: self.body_state(eid)?,
            });
        }
        Ok(Some(RagdollState {
            character_id: character_id.to_string(),
            collision_group_id: rag.collision_group_id,
            constraint_ids: rag.constraint_ids.clone(),
            limbs: limb_states,
        }))
    }

    /// Tear down all ragdoll constraints BEFORE destroying all ragdoll bodies, then
    /// re-spawn the capsule `CharacterVirtual` grounded at the pelvis XZ position.
    pub fn character_recover_from_ragdoll(
        &mut self,
        character_id: &str,
    ) -> Result<CharacterState, PhysicsError> {
        let (rag, desc, internal_key) = {
            let crec = self.characters.get_mut(character_id).ok_or_else(|| {
                PhysicsError::EntityNotFound {
                    entity_id: character_id.to_string(),
                }
            })?;
            if !matches!(crec.control_state, CharacterControlState::Ragdoll { .. }) {
                return Err(PhysicsError::invalid(
                    "character.control_state",
                    format!(
                        "character '{character_id}' is not in Ragdoll state (current: {:?})",
                        crec.control_state
                    ),
                ));
            }
            crec.control_state = CharacterControlState::Recovering;
            let rag = crec
                .ragdoll
                .take()
                .ok_or_else(|| PhysicsError::InternalError {
                    detail: "ragdoll record missing during recovery".to_string(),
                })?;
            (rag, crec.desc.clone(), crec.internal_key)
        };

        let pelvis_pos = self.body_state(&rag.limbs[0].1)?.position;

        // 1. Remove ALL constraints BEFORE removing bodies (clean Jolt teardown order).
        for cid in rag.constraint_ids {
            self.remove_constraint(cid)?;
        }
        // 2. Remove ALL ragdoll limb bodies.
        for (_, limb_eid) in rag.limbs {
            self.remove_body(&limb_eid)?;
        }

        // 3. Snap recovered foot position cleanly to ground below pelvis.
        let ground_y = self
            .raycast_closest(
                [pelvis_pos[0], pelvis_pos[1] + 1.5, pelvis_pos[2]],
                [0.0, -1.0, 0.0],
                10.0,
            )?
            .map(|h| h.world_point[1])
            .unwrap_or(0.0);
        let recover_foot = [pelvis_pos[0], ground_y + 0.02, pelvis_pos[2]];

        let handle = self.spawn_jolt_character(&desc, internal_key, recover_foot, IDENTITY_QUAT)?;
        let crec = self.characters.get_mut(character_id).expect("checked");
        crec.jolt_handle = Some(handle);
        crec.control_state = CharacterControlState::Walking;

        self.character_state(character_id)
    }
}

fn map_simple_status(status: i32, entity_id: &str) -> Result<(), PhysicsError> {
    match status {
        ffi::VECTIS_JOLT_OK => Ok(()),
        ffi::VECTIS_JOLT_ERR_BODY_NOT_FOUND => Err(PhysicsError::EntityNotFound {
            entity_id: entity_id.to_string(),
        }),
        ffi::VECTIS_JOLT_ERR_INVALID_PARAM => Err(PhysicsError::invalid(
            entity_id,
            "operation not permitted for this body's motion type or parameter",
        )),
        ffi::VECTIS_JOLT_ERR_NULL_ARG => Err(PhysicsError::InternalError {
            detail: "unexpected null argument in FFI call".to_string(),
        }),
        other => Err(PhysicsError::InternalError {
            detail: format!("Jolt FFI error code {other} for entity '{entity_id}'"),
        }),
    }
}
