#![allow(non_camel_case_types)]

use std::ffi::c_char;

#[repr(C)]
pub struct VectisJoltWorld {
    _private: [u8; 0],
}

pub const VECTIS_JOLT_OK: i32 = 0;
pub const VECTIS_JOLT_ERR_NULL_ARG: i32 = 1;
pub const VECTIS_JOLT_ERR_INVALID_PARAM: i32 = 2;
pub const VECTIS_JOLT_ERR_SHAPE_CREATE: i32 = 3;
pub const VECTIS_JOLT_ERR_BODY_LIMIT: i32 = 4;
pub const VECTIS_JOLT_ERR_BODY_NOT_FOUND: i32 = 5;
pub const VECTIS_JOLT_ERR_CONSTRAINT_CREATE: i32 = 6;
pub const VECTIS_JOLT_ERR_CONSTRAINT_NOT_FOUND: i32 = 7;

pub const VECTIS_MOTION_STATIC: u32 = 0;
pub const VECTIS_MOTION_KINEMATIC: u32 = 1;
pub const VECTIS_MOTION_DYNAMIC: u32 = 2;

pub const VECTIS_QUALITY_DISCRETE: u32 = 0;
pub const VECTIS_QUALITY_LINEAR_CAST: u32 = 1;

pub const VECTIS_SHAPE_BOX: u32 = 0;
pub const VECTIS_SHAPE_SPHERE: u32 = 1;
pub const VECTIS_SHAPE_CAPSULE: u32 = 2;
pub const VECTIS_SHAPE_CONVEX_HULL: u32 = 3;
pub const VECTIS_SHAPE_TRIANGLE_MESH: u32 = 4;
pub const VECTIS_SHAPE_COMPOUND: u32 = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisWorldConfigC {
    pub max_bodies: u32,
    pub num_body_mutexes: u32,
    pub max_body_pairs: u32,
    pub max_contact_constraints: u32,
    pub temp_allocator_bytes: u32,
    pub worker_threads: u32,
    pub collision_steps: u32,
    pub velocity_steps: u32,
    pub position_steps: u32,
    pub allow_sleeping: u8,
    pub gravity: [f64; 3],
    pub penetration_slop: f32,
    pub speculative_contact_distance: f32,
    pub baumgarte: f32,
    pub time_before_sleep: f32,
    pub point_velocity_sleep_threshold: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisCompoundChildC {
    pub shape_kind: u32,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub params: [f64; 3],
    pub points_xyz: *const f64,
    pub num_points: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisShapeDescC {
    pub kind: u32,
    pub params: [f64; 3],
    pub points_xyz: *const f64,
    pub num_points: u32,
    pub triangle_indices: *const u32,
    pub num_triangles: u32,
    pub compound_children: *const VectisCompoundChildC,
    pub num_compound_children: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisBodyDescC {
    pub user_data: u64,
    pub motion_type: u32,
    pub collision_layer: u32,
    pub motion_quality: u32,
    pub allowed_dofs: u8,
    pub has_mass_override: u8,
    pub allow_sleeping: u8,
    pub is_sensor: u8,
    pub has_collision_group: u8,
    pub collision_group_id: u32,
    pub collision_sub_group_id: u32,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub mass_kg: f64,
    pub restitution: f64,
    pub friction: f64,
    pub linear_damping: f64,
    pub angular_damping: f64,
    pub gravity_factor: f64,
    pub shape: VectisShapeDescC,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VectisBodyStateC {
    pub user_data: u64,
    pub jolt_body_id: u32,
    pub motion_type: u32,
    pub is_active: u8,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub aabb_min: [f64; 3],
    pub aabb_max: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VectisContactPairC {
    pub user_data_a: u64,
    pub user_data_b: u64,
    pub sub_shape_a: u32,
    pub sub_shape_b: u32,
    pub world_point_a: [f64; 3],
    pub world_point_b: [f64; 3],
    pub world_normal: [f64; 3],
    pub penetration_depth: f64,
    pub is_sleeping: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VectisRaycastHitC {
    pub user_data: u64,
    pub jolt_body_id: u32,
    pub distance: f64,
    pub fraction: f64,
    pub world_point: [f64; 3],
    pub world_normal: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VectisStepResultC {
    pub update_error_bits: u32,
    pub active_body_count: u32,
    pub contact_count: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisSwingTwistDescC {
    pub body_id_1: u32,
    pub body_id_2: u32,
    pub anchor: [f64; 3],
    pub twist_axis: [f64; 3],
    pub plane_axis: [f64; 3],
    pub normal_half_cone_rad: f32,
    pub plane_half_cone_rad: f32,
    pub twist_min_rad: f32,
    pub twist_max_rad: f32,
    pub max_friction_torque: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisHingeDescC {
    pub body_id_1: u32,
    pub body_id_2: u32,
    pub anchor: [f64; 3],
    pub hinge_axis: [f64; 3],
    pub normal_axis: [f64; 3],
    pub limits_min_rad: f32,
    pub limits_max_rad: f32,
    pub max_friction_torque: f32,
}

pub const VECTIS_GROUND_ON_GROUND: u32 = 0;
pub const VECTIS_GROUND_ON_STEEP_GROUND: u32 = 1;
pub const VECTIS_GROUND_NOT_SUPPORTED: u32 = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisWheelConfigC {
    pub attachment_point: [f64; 3],
    pub suspension_min_length: f32,
    pub suspension_max_length: f32,
    pub suspension_preload_length: f32,
    pub suspension_frequency: f32,
    pub suspension_damping: f32,
    pub radius: f32,
    pub width: f32,
    pub max_steer_angle_rad: f32,
    pub max_brake_torque: f32,
    pub max_handbrake_torque: f32,
    pub longitudinal_friction: f32,
    pub lateral_friction: f32,
    pub inertia: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisVehicleDescC {
    pub user_data: u64,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub chassis_half_extents: [f64; 3],
    pub center_of_mass_offset: [f64; 3],
    pub mass_kg: f32,
    pub max_pitch_roll_angle_rad: f32,
    pub engine_max_torque: f32,
    pub engine_min_rpm: f32,
    pub engine_max_rpm: f32,
    pub differential_ratio: f32,
    pub anti_roll_bar_stiffness: f32,
    pub drive_layout: u32,
    pub wheel_collision_mode: u32,
    pub wheels: [VectisWheelConfigC; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisVehicleInputC {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub handbrake: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VectisWheelStateC {
    pub grounded: u8,
    pub has_contact_body: u8,
    pub contact_user_data: u64,
    pub suspension_length: f64,
    pub suspension_compression: f64,
    pub contact_position: [f64; 3],
    pub contact_normal: [f64; 3],
    pub world_position: [f64; 3],
    pub world_rotation: [f64; 4],
    pub steer_angle_rad: f64,
    pub rotation_angle_rad: f64,
    pub angular_velocity: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VectisVehicleStateC {
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub angular_velocity: [f64; 3],
    pub speed_mps: f64,
    pub forward_speed_mps: f64,
    pub engine_rpm: f64,
    pub current_gear: i32,
    pub is_active: u8,
    pub wheels: [VectisWheelStateC; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisCharacterDescC {
    pub user_data: u64,
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub capsule_half_height: f32,
    pub capsule_radius: f32,
    pub mass_kg: f32,
    pub max_strength: f32,
    pub max_slope_angle_rad: f32,
    pub step_up_height: f32,
    pub stick_to_floor_step_down: f32,
    pub collision_layer: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VectisCharacterInputC {
    pub desired_velocity_xz: [f64; 2],
    pub jump_velocity_y: f64,
    pub rotation: [f64; 4],
    pub update_rotation: u8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct VectisCharacterStateC {
    pub position: [f64; 3],
    pub rotation: [f64; 4],
    pub linear_velocity: [f64; 3],
    pub ground_state: u32,
    pub is_supported: u8,
    pub has_ground_body: u8,
    pub ground_user_data: u64,
    pub ground_position: [f64; 3],
    pub ground_normal: [f64; 3],
}

extern "C" {
    pub fn vectis_jolt_configuration_string() -> *const c_char;
    pub fn vectis_jolt_is_double_precision() -> u8;
    pub fn vectis_jolt_is_cross_platform_deterministic() -> u8;

    pub fn vectis_jolt_world_create(
        config: *const VectisWorldConfigC,
        out_world: *mut *mut VectisJoltWorld,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;
    pub fn vectis_jolt_world_destroy(world: *mut VectisJoltWorld);

    pub fn vectis_jolt_register_group_filter(
        world: *mut VectisJoltWorld,
        group_id: u32,
        num_sub_groups: u32,
        disabled_pairs_flat: *const u32,
        num_disabled_pairs: u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    pub fn vectis_jolt_add_body(
        world: *mut VectisJoltWorld,
        desc: *const VectisBodyDescC,
        out_jolt_body_id: *mut u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;
    pub fn vectis_jolt_remove_body(world: *mut VectisJoltWorld, jolt_body_id: u32) -> i32;
    pub fn vectis_jolt_optimize_broad_phase(world: *mut VectisJoltWorld) -> i32;

    pub fn vectis_jolt_step(
        world: *mut VectisJoltWorld,
        dt_seconds: f32,
        out_result: *mut VectisStepResultC,
    ) -> i32;

    pub fn vectis_jolt_get_body_state(
        world: *const VectisJoltWorld,
        jolt_body_id: u32,
        out_state: *mut VectisBodyStateC,
    ) -> i32;
    pub fn vectis_jolt_set_body_transform(
        world: *mut VectisJoltWorld,
        jolt_body_id: u32,
        position: *const f64,
        rotation: *const f64,
        activate: u8,
    ) -> i32;
    pub fn vectis_jolt_set_body_velocities(
        world: *mut VectisJoltWorld,
        jolt_body_id: u32,
        linear_velocity: *const f64,
        angular_velocity: *const f64,
    ) -> i32;
    pub fn vectis_jolt_add_force(
        world: *mut VectisJoltWorld,
        jolt_body_id: u32,
        force: *const f64,
    ) -> i32;
    pub fn vectis_jolt_add_impulse(
        world: *mut VectisJoltWorld,
        jolt_body_id: u32,
        impulse: *const f64,
    ) -> i32;
    pub fn vectis_jolt_add_torque(
        world: *mut VectisJoltWorld,
        jolt_body_id: u32,
        torque: *const f64,
    ) -> i32;
    pub fn vectis_jolt_set_body_active(
        world: *mut VectisJoltWorld,
        jolt_body_id: u32,
        active: u8,
    ) -> i32;
    pub fn vectis_jolt_set_body_collision_layer(
        world: *mut VectisJoltWorld,
        jolt_body_id: u32,
        collision_layer: u32,
    ) -> i32;
    pub fn vectis_jolt_shift_all_bodies(world: *mut VectisJoltWorld, delta: *const f64) -> i32;

    pub fn vectis_jolt_contact_count(world: *const VectisJoltWorld) -> u32;
    pub fn vectis_jolt_get_contacts(
        world: *const VectisJoltWorld,
        out_contacts: *mut VectisContactPairC,
        capacity: u32,
    ) -> u32;

    pub fn vectis_jolt_raycast_closest(
        world: *const VectisJoltWorld,
        origin: *const f64,
        unit_direction: *const f64,
        max_distance: f64,
        has_ignore_body: u8,
        ignore_jolt_body_id: u32,
        out_has_hit: *mut u8,
        out_hit: *mut VectisRaycastHitC,
    ) -> i32;
    pub fn vectis_jolt_raycast_all(
        world: *const VectisJoltWorld,
        origin: *const f64,
        unit_direction: *const f64,
        max_distance: f64,
        has_ignore_body: u8,
        ignore_jolt_body_id: u32,
        out_hits: *mut VectisRaycastHitC,
        capacity: u32,
        out_total_hits: *mut u32,
    ) -> i32;

    pub fn vectis_jolt_add_swing_twist_joint(
        world: *mut VectisJoltWorld,
        desc: *const VectisSwingTwistDescC,
        out_constraint_id: *mut u64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;
    pub fn vectis_jolt_add_hinge_joint(
        world: *mut VectisJoltWorld,
        desc: *const VectisHingeDescC,
        out_constraint_id: *mut u64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;
    pub fn vectis_jolt_remove_constraint(world: *mut VectisJoltWorld, constraint_id: u64) -> i32;

    pub fn vectis_jolt_total_physics_bodies(world: *const VectisJoltWorld) -> u32;
    pub fn vectis_jolt_total_constraints(world: *const VectisJoltWorld) -> u32;

    pub fn vectis_jolt_add_vehicle(
        world: *mut VectisJoltWorld,
        desc: *const VectisVehicleDescC,
        out_chassis_body_id: *mut u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;
    pub fn vectis_jolt_remove_vehicle(world: *mut VectisJoltWorld, chassis_body_id: u32) -> i32;
    pub fn vectis_jolt_set_vehicle_input(
        world: *mut VectisJoltWorld,
        chassis_body_id: u32,
        input: *const VectisVehicleInputC,
    ) -> i32;
    pub fn vectis_jolt_get_vehicle_state(
        world: *const VectisJoltWorld,
        chassis_body_id: u32,
        out_state: *mut VectisVehicleStateC,
    ) -> i32;

    pub fn vectis_jolt_add_character(
        world: *mut VectisJoltWorld,
        desc: *const VectisCharacterDescC,
        out_character_handle: *mut u64,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;
    pub fn vectis_jolt_remove_character(world: *mut VectisJoltWorld, character_handle: u64) -> i32;
    pub fn vectis_jolt_step_character(
        world: *mut VectisJoltWorld,
        character_handle: u64,
        input: *const VectisCharacterInputC,
        dt_seconds: f32,
        out_state: *mut VectisCharacterStateC,
    ) -> i32;
    pub fn vectis_jolt_get_character_state(
        world: *const VectisJoltWorld,
        character_handle: u64,
        out_state: *mut VectisCharacterStateC,
    ) -> i32;
}
