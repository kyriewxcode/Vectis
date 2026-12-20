#ifndef VECTIS_JOLT_BRIDGE_H
#define VECTIS_JOLT_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VectisJoltWorld VectisJoltWorld;

typedef enum VectisJoltStatus {
    VECTIS_JOLT_OK = 0,
    VECTIS_JOLT_ERR_NULL_ARG = 1,
    VECTIS_JOLT_ERR_INVALID_PARAM = 2,
    VECTIS_JOLT_ERR_SHAPE_CREATE = 3,
    VECTIS_JOLT_ERR_BODY_LIMIT = 4,
    VECTIS_JOLT_ERR_BODY_NOT_FOUND = 5,
    VECTIS_JOLT_ERR_CONSTRAINT_CREATE = 6,
    VECTIS_JOLT_ERR_CONSTRAINT_NOT_FOUND = 7,
    VECTIS_JOLT_ERR_INTERNAL = 8
} VectisJoltStatus;

typedef enum VectisMotionType {
    VECTIS_MOTION_STATIC = 0,
    VECTIS_MOTION_KINEMATIC = 1,
    VECTIS_MOTION_DYNAMIC = 2
} VectisMotionType;

typedef enum VectisCollisionLayer {
    VECTIS_LAYER_STATIC = 0,
    VECTIS_LAYER_DYNAMIC = 1,
    VECTIS_LAYER_VEHICLE = 2,
    VECTIS_LAYER_CHARACTER = 3,
    VECTIS_LAYER_RAGDOLL = 4,
    VECTIS_LAYER_NO_COLLIDE = 5
} VectisCollisionLayer;

typedef enum VectisMotionQuality {
    VECTIS_QUALITY_DISCRETE = 0,
    VECTIS_QUALITY_LINEAR_CAST = 1
} VectisMotionQuality;

typedef enum VectisShapeKind {
    VECTIS_SHAPE_BOX = 0,
    VECTIS_SHAPE_SPHERE = 1,
    VECTIS_SHAPE_CAPSULE = 2,
    VECTIS_SHAPE_CONVEX_HULL = 3,
    VECTIS_SHAPE_TRIANGLE_MESH = 4,
    VECTIS_SHAPE_COMPOUND = 5
} VectisShapeKind;

typedef struct VectisWorldConfigC {
    uint32_t max_bodies;
    uint32_t num_body_mutexes;
    uint32_t max_body_pairs;
    uint32_t max_contact_constraints;
    uint32_t temp_allocator_bytes;
    uint32_t worker_threads;
    uint32_t collision_steps;
    uint32_t velocity_steps;
    uint32_t position_steps;
    uint8_t allow_sleeping;
    double gravity[3];
    float penetration_slop;
    float speculative_contact_distance;
    float baumgarte;
    float time_before_sleep;
    float point_velocity_sleep_threshold;
} VectisWorldConfigC;

typedef struct VectisCompoundChildC {
    uint32_t shape_kind; /* BOX, SPHERE, CAPSULE, CONVEX_HULL */
    double position[3];
    double rotation[4]; /* xyzw */
    double params[3];   /* box half extents; sphere [r,0,0]; capsule [half_h, r, 0] */
    const double *points_xyz;
    uint32_t num_points;
} VectisCompoundChildC;

typedef struct VectisShapeDescC {
    uint32_t kind;
    double params[3]; /* box half extents; sphere [r,0,0]; capsule [half_h, r, 0] */
    const double *points_xyz;
    uint32_t num_points;
    const uint32_t *triangle_indices;
    uint32_t num_triangles;
    const VectisCompoundChildC *compound_children;
    uint32_t num_compound_children;
} VectisShapeDescC;

typedef struct VectisBodyDescC {
    uint64_t user_data;
    uint32_t motion_type;
    uint32_t collision_layer;
    uint32_t motion_quality;
    uint8_t allowed_dofs;
    uint8_t has_mass_override;
    uint8_t allow_sleeping;
    uint8_t is_sensor;
    uint8_t has_collision_group;
    uint32_t collision_group_id;
    uint32_t collision_sub_group_id;
    double position[3];
    double rotation[4]; /* xyzw */
    double linear_velocity[3];
    double angular_velocity[3];
    double mass_kg;
    double restitution;
    double friction;
    double linear_damping;
    double angular_damping;
    double gravity_factor;
    VectisShapeDescC shape;
} VectisBodyDescC;

typedef struct VectisBodyStateC {
    uint64_t user_data;
    uint32_t jolt_body_id;
    uint32_t motion_type;
    uint8_t is_active;
    double position[3];
    double rotation[4]; /* xyzw */
    double linear_velocity[3];
    double angular_velocity[3];
    double aabb_min[3];
    double aabb_max[3];
} VectisBodyStateC;

typedef struct VectisContactPairC {
    uint64_t user_data_a;
    uint64_t user_data_b;
    uint32_t sub_shape_a;
    uint32_t sub_shape_b;
    double world_point_a[3];
    double world_point_b[3];
    double world_normal[3];
    double penetration_depth;
    uint8_t is_sleeping;
} VectisContactPairC;

typedef struct VectisRaycastHitC {
    uint64_t user_data;
    uint32_t jolt_body_id;
    double distance;
    double fraction;
    double world_point[3];
    double world_normal[3];
} VectisRaycastHitC;

typedef struct VectisStepResultC {
    uint32_t update_error_bits;
    uint32_t active_body_count;
    uint32_t contact_count;
} VectisStepResultC;

typedef struct VectisSwingTwistDescC {
    uint32_t body_id_1;
    uint32_t body_id_2;
    double anchor[3];
    double twist_axis[3];
    double plane_axis[3];
    float normal_half_cone_rad;
    float plane_half_cone_rad;
    float twist_min_rad;
    float twist_max_rad;
    float max_friction_torque;
} VectisSwingTwistDescC;

typedef struct VectisHingeDescC {
    uint32_t body_id_1;
    uint32_t body_id_2;
    double anchor[3];
    double hinge_axis[3];
    double normal_axis[3];
    float limits_min_rad;
    float limits_max_rad;
    float max_friction_torque;
} VectisHingeDescC;

/* M15 Vehicle types */
typedef enum VectisDriveLayout {
    VECTIS_DRIVE_RWD = 0,
    VECTIS_DRIVE_FWD = 1,
    VECTIS_DRIVE_AWD = 2
} VectisDriveLayout;

typedef enum VectisWheelCollisionMode {
    VECTIS_WHEEL_COLLISION_RAY = 0,
    VECTIS_WHEEL_COLLISION_SPHERE = 1,
    VECTIS_WHEEL_COLLISION_CYLINDER = 2
} VectisWheelCollisionMode;

typedef struct VectisWheelConfigC {
    double attachment_point[3];
    float suspension_min_length;
    float suspension_max_length;
    float suspension_preload_length;
    float suspension_frequency;
    float suspension_damping;
    float radius;
    float width;
    float max_steer_angle_rad;
    float max_brake_torque;
    float max_handbrake_torque;
    float longitudinal_friction;
    float lateral_friction;
    float inertia;
} VectisWheelConfigC;

typedef struct VectisVehicleDescC {
    uint64_t user_data;
    double position[3];
    double rotation[4]; /* xyzw */
    double chassis_half_extents[3];
    double center_of_mass_offset[3];
    float mass_kg;
    float max_pitch_roll_angle_rad;
    float engine_max_torque;
    float engine_min_rpm;
    float engine_max_rpm;
    float differential_ratio;
    float anti_roll_bar_stiffness;
    uint32_t drive_layout;
    uint32_t wheel_collision_mode;
    VectisWheelConfigC wheels[4];
} VectisVehicleDescC;

typedef struct VectisVehicleInputC {
    float throttle;
    float brake;
    float steer;
    float handbrake;
} VectisVehicleInputC;

typedef struct VectisWheelStateC {
    uint8_t grounded;
    uint8_t has_contact_body;
    uint64_t contact_user_data;
    double suspension_length;
    double suspension_compression;
    double contact_position[3];
    double contact_normal[3];
    double world_position[3];
    double world_rotation[4]; /* xyzw */
    double steer_angle_rad;
    double rotation_angle_rad;
    double angular_velocity;
} VectisWheelStateC;

typedef struct VectisVehicleStateC {
    double position[3];
    double rotation[4]; /* xyzw */
    double linear_velocity[3];
    double angular_velocity[3];
    double speed_mps;
    double forward_speed_mps;
    double engine_rpm;
    int32_t current_gear;
    uint8_t is_active;
    VectisWheelStateC wheels[4];
} VectisVehicleStateC;

/* M16 CharacterVirtual types */
typedef enum VectisGroundState {
    VECTIS_GROUND_ON_GROUND = 0,
    VECTIS_GROUND_ON_STEEP_GROUND = 1,
    VECTIS_GROUND_NOT_SUPPORTED = 2,
    VECTIS_GROUND_IN_AIR = 3
} VectisGroundState;

typedef struct VectisCharacterDescC {
    uint64_t user_data;
    double position[3]; /* bottom of capsule (foot position) */
    double rotation[4]; /* xyzw */
    float capsule_half_height;
    float capsule_radius;
    float mass_kg;
    float max_strength;
    float max_slope_angle_rad;
    float step_up_height;
    float stick_to_floor_step_down;
    uint32_t collision_layer;
} VectisCharacterDescC;

typedef struct VectisCharacterInputC {
    double desired_velocity_xz[2];
    double jump_velocity_y;
    double rotation[4]; /* xyzw */
    uint8_t update_rotation;
} VectisCharacterInputC;

typedef struct VectisCharacterStateC {
    double position[3]; /* foot position */
    double rotation[4]; /* xyzw */
    double linear_velocity[3];
    uint32_t ground_state;
    uint8_t is_supported;
    uint8_t has_ground_body;
    uint64_t ground_user_data;
    double ground_position[3];
    double ground_normal[3];
} VectisCharacterStateC;

/* Metadata & global runtime info */
const char *vectis_jolt_configuration_string(void);
uint8_t vectis_jolt_is_double_precision(void);
uint8_t vectis_jolt_is_cross_platform_deterministic(void);

/* World lifecycle */
VectisJoltStatus vectis_jolt_world_create(
    const VectisWorldConfigC *config,
    VectisJoltWorld **out_world,
    char *err_buf,
    size_t err_buf_len
);
void vectis_jolt_world_destroy(VectisJoltWorld *world);

/* Collision group filters */
VectisJoltStatus vectis_jolt_register_group_filter(
    VectisJoltWorld *world,
    uint32_t group_id,
    uint32_t num_sub_groups,
    const uint32_t *disabled_pairs_flat,
    uint32_t num_disabled_pairs,
    char *err_buf,
    size_t err_buf_len
);

/* Body management */
VectisJoltStatus vectis_jolt_add_body(
    VectisJoltWorld *world,
    const VectisBodyDescC *desc,
    uint32_t *out_jolt_body_id,
    char *err_buf,
    size_t err_buf_len
);
VectisJoltStatus vectis_jolt_remove_body(
    VectisJoltWorld *world,
    uint32_t jolt_body_id
);
VectisJoltStatus vectis_jolt_optimize_broad_phase(VectisJoltWorld *world);

/* Stepping */
VectisJoltStatus vectis_jolt_step(
    VectisJoltWorld *world,
    float dt_seconds,
    VectisStepResultC *out_result
);

/* Body state & mutation */
VectisJoltStatus vectis_jolt_get_body_state(
    const VectisJoltWorld *world,
    uint32_t jolt_body_id,
    VectisBodyStateC *out_state
);
VectisJoltStatus vectis_jolt_set_body_transform(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double position[3],
    const double rotation[4],
    uint8_t activate
);
VectisJoltStatus vectis_jolt_set_body_velocities(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double linear_velocity[3],
    const double angular_velocity[3]
);
VectisJoltStatus vectis_jolt_add_force(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double force[3]
);
VectisJoltStatus vectis_jolt_add_impulse(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double impulse[3]
);
VectisJoltStatus vectis_jolt_add_torque(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    const double torque[3]
);
VectisJoltStatus vectis_jolt_set_body_active(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    uint8_t active
);
VectisJoltStatus vectis_jolt_set_body_collision_layer(
    VectisJoltWorld *world,
    uint32_t jolt_body_id,
    uint32_t collision_layer
);
VectisJoltStatus vectis_jolt_shift_all_bodies(
    VectisJoltWorld *world,
    const double delta[3]
);

/* Contacts */
uint32_t vectis_jolt_contact_count(const VectisJoltWorld *world);
uint32_t vectis_jolt_get_contacts(
    const VectisJoltWorld *world,
    VectisContactPairC *out_contacts,
    uint32_t capacity
);

/* Narrow-phase exact shape raycasts */
VectisJoltStatus vectis_jolt_raycast_closest(
    const VectisJoltWorld *world,
    const double origin[3],
    const double unit_direction[3],
    double max_distance,
    uint8_t has_ignore_body,
    uint32_t ignore_jolt_body_id,
    uint8_t *out_has_hit,
    VectisRaycastHitC *out_hit
);
VectisJoltStatus vectis_jolt_raycast_all(
    const VectisJoltWorld *world,
    const double origin[3],
    const double unit_direction[3],
    double max_distance,
    uint8_t has_ignore_body,
    uint32_t ignore_jolt_body_id,
    VectisRaycastHitC *out_hits,
    uint32_t capacity,
    uint32_t *out_total_hits
);

/* Constraints / joints (M16 ragdoll & articulated bodies) */
VectisJoltStatus vectis_jolt_add_swing_twist_joint(
    VectisJoltWorld *world,
    const VectisSwingTwistDescC *desc,
    uint64_t *out_constraint_id,
    char *err_buf,
    size_t err_buf_len
);
VectisJoltStatus vectis_jolt_add_hinge_joint(
    VectisJoltWorld *world,
    const VectisHingeDescC *desc,
    uint64_t *out_constraint_id,
    char *err_buf,
    size_t err_buf_len
);
VectisJoltStatus vectis_jolt_remove_constraint(
    VectisJoltWorld *world,
    uint64_t constraint_id
);

/* Diagnostics (exact Jolt PhysicsSystem counts) */
uint32_t vectis_jolt_total_physics_bodies(const VectisJoltWorld *world);
uint32_t vectis_jolt_total_constraints(const VectisJoltWorld *world);

/* M15 Four-wheeled vehicles */
VectisJoltStatus vectis_jolt_add_vehicle(
    VectisJoltWorld *world,
    const VectisVehicleDescC *desc,
    uint32_t *out_chassis_body_id,
    char *err_buf,
    size_t err_buf_len
);
VectisJoltStatus vectis_jolt_remove_vehicle(
    VectisJoltWorld *world,
    uint32_t chassis_body_id
);
VectisJoltStatus vectis_jolt_set_vehicle_input(
    VectisJoltWorld *world,
    uint32_t chassis_body_id,
    const VectisVehicleInputC *input
);
VectisJoltStatus vectis_jolt_get_vehicle_state(
    const VectisJoltWorld *world,
    uint32_t chassis_body_id,
    VectisVehicleStateC *out_state
);

/* M16 Capsule character controller (CharacterVirtual) */
VectisJoltStatus vectis_jolt_add_character(
    VectisJoltWorld *world,
    const VectisCharacterDescC *desc,
    uint64_t *out_character_handle,
    char *err_buf,
    size_t err_buf_len
);
VectisJoltStatus vectis_jolt_remove_character(
    VectisJoltWorld *world,
    uint64_t character_handle
);
VectisJoltStatus vectis_jolt_step_character(
    VectisJoltWorld *world,
    uint64_t character_handle,
    const VectisCharacterInputC *input,
    float dt_seconds,
    VectisCharacterStateC *out_state
);
VectisJoltStatus vectis_jolt_get_character_state(
    const VectisJoltWorld *world,
    uint64_t character_handle,
    VectisCharacterStateC *out_state
);
VectisJoltStatus vectis_jolt_set_character_position(
    VectisJoltWorld *world,
    uint64_t character_handle,
    const double position[3],
    const double rotation[4]
);

#ifdef __cplusplus
}
#endif

#endif /* VECTIS_JOLT_BRIDGE_H */
