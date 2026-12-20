use crate::error::PhysicsError;
use crate::types::{
    BodyDesc, CharacterDesc, CharacterInput, ColliderShape, HingeJointDesc, MotionType,
    RagdollConfig, SwingTwistJointDesc, VehicleDesc, VehicleInput, WheelConfig, WorldConfig,
};

pub fn validate_vec3_finite(field: &str, v: [f64; 3]) -> Result<(), PhysicsError> {
    if v.iter().all(|c| c.is_finite()) {
        Ok(())
    } else {
        Err(PhysicsError::invalid(
            field,
            format!("vector contains non-finite component: {v:?}"),
        ))
    }
}

pub fn validate_and_normalize_quat(field: &str, q: [f64; 4]) -> Result<[f64; 4], PhysicsError> {
    if !q.iter().all(|c| c.is_finite()) {
        return Err(PhysicsError::invalid(
            field,
            format!("quaternion contains non-finite component: {q:?}"),
        ));
    }
    let len_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    if !len_sq.is_finite() || len_sq <= 1e-18 {
        return Err(PhysicsError::invalid(
            field,
            "quaternion must have non-zero length",
        ));
    }
    let inv = 1.0 / len_sq.sqrt();
    Ok([q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv])
}

pub fn validate_and_normalize_dir(field: &str, dir: [f64; 3]) -> Result<[f64; 3], PhysicsError> {
    validate_vec3_finite(field, dir)?;
    let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if !len_sq.is_finite() || len_sq <= 1e-24 {
        return Err(PhysicsError::invalid(
            field,
            "direction vector must have non-zero length",
        ));
    }
    let inv = 1.0 / len_sq.sqrt();
    Ok([dir[0] * inv, dir[1] * inv, dir[2] * inv])
}

pub fn validate_world_config(config: &WorldConfig) -> Result<(), PhysicsError> {
    if config.max_bodies == 0 {
        return Err(PhysicsError::invalid("max_bodies", "must be > 0"));
    }
    if config.max_body_pairs == 0 {
        return Err(PhysicsError::invalid("max_body_pairs", "must be > 0"));
    }
    if config.max_contact_constraints == 0 {
        return Err(PhysicsError::invalid(
            "max_contact_constraints",
            "must be > 0",
        ));
    }
    if config.collision_steps == 0 {
        return Err(PhysicsError::invalid("collision_steps", "must be >= 1"));
    }
    if config.velocity_steps < 2 {
        return Err(PhysicsError::invalid("velocity_steps", "must be >= 2"));
    }
    if config.position_steps == 0 {
        return Err(PhysicsError::invalid("position_steps", "must be >= 1"));
    }
    validate_vec3_finite("gravity", config.gravity)?;
    validate_vec3_finite("world_origin", config.world_origin)?;
    if !config.penetration_slop.is_finite() || config.penetration_slop < 0.0 {
        return Err(PhysicsError::invalid(
            "penetration_slop",
            "must be finite and >= 0",
        ));
    }
    if !config.speculative_contact_distance.is_finite() || config.speculative_contact_distance < 0.0
    {
        return Err(PhysicsError::invalid(
            "speculative_contact_distance",
            "must be finite and >= 0",
        ));
    }
    if !config.baumgarte.is_finite() || config.baumgarte <= 0.0 || config.baumgarte > 1.0 {
        return Err(PhysicsError::invalid(
            "baumgarte",
            "must be finite and in (0, 1]",
        ));
    }
    if !config.time_before_sleep.is_finite() || config.time_before_sleep < 0.0 {
        return Err(PhysicsError::invalid(
            "time_before_sleep",
            "must be finite and >= 0",
        ));
    }
    if !config.point_velocity_sleep_threshold.is_finite()
        || config.point_velocity_sleep_threshold <= 0.0
    {
        return Err(PhysicsError::invalid(
            "point_velocity_sleep_threshold",
            "must be finite and > 0",
        ));
    }
    Ok(())
}

pub fn validate_shape(
    shape: &ColliderShape,
    motion_type: MotionType,
    allow_nested_compound: bool,
) -> Result<(), PhysicsError> {
    match shape {
        ColliderShape::Box { half_extents } => {
            validate_vec3_finite("shape.half_extents", *half_extents)?;
            if half_extents.iter().any(|&e| e <= 0.0) {
                return Err(PhysicsError::invalid(
                    "shape.half_extents",
                    format!("all half-extents must be > 0, got {half_extents:?}"),
                ));
            }
        }
        ColliderShape::Sphere { radius } => {
            if !radius.is_finite() || *radius <= 0.0 {
                return Err(PhysicsError::invalid(
                    "shape.radius",
                    format!("sphere radius must be finite and > 0, got {radius}"),
                ));
            }
        }
        ColliderShape::Capsule {
            half_height,
            radius,
        } => {
            if !half_height.is_finite() || *half_height < 0.0 {
                return Err(PhysicsError::invalid(
                    "shape.half_height",
                    format!("capsule half_height must be finite and >= 0, got {half_height}"),
                ));
            }
            if !radius.is_finite() || *radius <= 0.0 {
                return Err(PhysicsError::invalid(
                    "shape.radius",
                    format!("capsule radius must be finite and > 0, got {radius}"),
                ));
            }
        }
        ColliderShape::ConvexHull { points } => {
            if points.len() < 4 {
                return Err(PhysicsError::invalid(
                    "shape.points",
                    "convex hull requires at least 4 points",
                ));
            }
            for (idx, p) in points.iter().enumerate() {
                if !p.iter().all(|c| c.is_finite()) {
                    return Err(PhysicsError::invalid(
                        format!("shape.points[{idx}]"),
                        "point contains non-finite component",
                    ));
                }
            }
        }
        ColliderShape::TriangleMesh { vertices, indices } => {
            if motion_type != MotionType::Static {
                return Err(PhysicsError::invalid(
                    "shape",
                    "TriangleMesh collider is only valid for Static bodies",
                ));
            }
            if !allow_nested_compound {
                return Err(PhysicsError::invalid(
                    "shape",
                    "TriangleMesh cannot be nested inside a Compound shape",
                ));
            }
            if vertices.len() < 3 {
                return Err(PhysicsError::invalid(
                    "shape.vertices",
                    "triangle mesh requires at least 3 vertices",
                ));
            }
            if indices.is_empty() {
                return Err(PhysicsError::invalid(
                    "shape.indices",
                    "triangle mesh requires at least 1 triangle",
                ));
            }
            for (idx, v) in vertices.iter().enumerate() {
                if !v.iter().all(|c| c.is_finite()) {
                    return Err(PhysicsError::invalid(
                        format!("shape.vertices[{idx}]"),
                        "vertex contains non-finite component",
                    ));
                }
            }
            let num_verts = vertices.len() as u32;
            for (t_idx, tri) in indices.iter().enumerate() {
                if tri.iter().any(|&i| i >= num_verts) {
                    return Err(PhysicsError::invalid(
                        format!("shape.indices[{t_idx}]"),
                        format!("triangle index out of bounds (vertices={num_verts})"),
                    ));
                }
            }
        }
        ColliderShape::Compound { children } => {
            if !allow_nested_compound {
                return Err(PhysicsError::invalid(
                    "shape.children",
                    "nested Compound shapes are not supported",
                ));
            }
            if children.is_empty() {
                return Err(PhysicsError::invalid(
                    "shape.children",
                    "compound shape requires at least 1 child",
                ));
            }
            for (idx, child) in children.iter().enumerate() {
                validate_vec3_finite(
                    &format!("shape.children[{idx}].local_position"),
                    child.local_position,
                )?;
                validate_and_normalize_quat(
                    &format!("shape.children[{idx}].local_rotation"),
                    child.local_rotation,
                )?;
                validate_shape(&child.shape, motion_type, false)?;
            }
        }
    }
    Ok(())
}

pub fn validate_body_desc(desc: &BodyDesc) -> Result<(), PhysicsError> {
    if desc.entity_id.trim().is_empty() {
        return Err(PhysicsError::invalid(
            "entity_id",
            "entity_id must be non-empty",
        ));
    }
    validate_vec3_finite("position", desc.position)?;
    validate_and_normalize_quat("rotation", desc.rotation)?;
    validate_vec3_finite("linear_velocity", desc.linear_velocity)?;
    validate_vec3_finite("angular_velocity", desc.angular_velocity)?;

    if let Some(mass) = desc.mass_kg {
        if !mass.is_finite() || mass <= 0.0 {
            return Err(PhysicsError::invalid(
                "mass_kg",
                format!("mass must be finite and > 0, got {mass}"),
            ));
        }
    }
    if !desc.restitution.is_finite() || !(0.0..=1.0).contains(&desc.restitution) {
        return Err(PhysicsError::invalid(
            "restitution",
            format!(
                "restitution must be finite and in [0.0, 1.0], got {}",
                desc.restitution
            ),
        ));
    }
    if !desc.friction.is_finite() || desc.friction < 0.0 {
        return Err(PhysicsError::invalid(
            "friction",
            format!("friction must be finite and >= 0.0, got {}", desc.friction),
        ));
    }
    if !desc.linear_damping.is_finite() || desc.linear_damping < 0.0 {
        return Err(PhysicsError::invalid(
            "linear_damping",
            format!(
                "linear_damping must be finite and >= 0.0, got {}",
                desc.linear_damping
            ),
        ));
    }
    if !desc.angular_damping.is_finite() || desc.angular_damping < 0.0 {
        return Err(PhysicsError::invalid(
            "angular_damping",
            format!(
                "angular_damping must be finite and >= 0.0, got {}",
                desc.angular_damping
            ),
        ));
    }
    if !desc.gravity_factor.is_finite() {
        return Err(PhysicsError::invalid(
            "gravity_factor",
            "gravity_factor must be finite",
        ));
    }
    if desc.motion_type != MotionType::Static {
        let bits = desc.allowed_dofs.to_bits();
        if bits == 0 || (bits & !0b0011_1111) != 0 {
            return Err(PhysicsError::invalid(
                "allowed_dofs",
                format!("invalid allowed_dofs bitmask 0x{bits:02x} for non-static body"),
            ));
        }
    }
    validate_shape(&desc.shape, desc.motion_type, true)?;
    Ok(())
}

pub fn validate_dt(dt_seconds: f64) -> Result<(), PhysicsError> {
    if !dt_seconds.is_finite() || dt_seconds <= 0.0 || dt_seconds > 1.0 {
        return Err(PhysicsError::invalid(
            "dt_seconds",
            format!("dt_seconds must be finite and in (0.0, 1.0], got {dt_seconds}"),
        ));
    }
    Ok(())
}

pub fn validate_raycast(
    origin: [f64; 3],
    direction: [f64; 3],
    max_distance: f64,
) -> Result<[f64; 3], PhysicsError> {
    validate_vec3_finite("ray.origin", origin)?;
    let unit_dir = validate_and_normalize_dir("ray.direction", direction)?;
    if !max_distance.is_finite() || max_distance <= 0.0 {
        return Err(PhysicsError::invalid(
            "ray.max_distance",
            format!("max_distance must be finite and > 0, got {max_distance}"),
        ));
    }
    Ok(unit_dir)
}

pub fn validate_swing_twist_joint(desc: &SwingTwistJointDesc) -> Result<(), PhysicsError> {
    if desc.entity_a.trim().is_empty() || desc.entity_b.trim().is_empty() {
        return Err(PhysicsError::invalid(
            "joint.entity",
            "entity_a and entity_b must be non-empty",
        ));
    }
    if desc.entity_a == desc.entity_b {
        return Err(PhysicsError::invalid(
            "joint.entity",
            "cannot constrain an entity to itself",
        ));
    }
    validate_vec3_finite("joint.anchor", desc.anchor)?;
    validate_and_normalize_dir("joint.twist_axis", desc.twist_axis)?;
    validate_and_normalize_dir("joint.plane_axis", desc.plane_axis)?;
    let pi = std::f32::consts::PI;
    if !desc.normal_half_cone_rad.is_finite()
        || desc.normal_half_cone_rad < 0.0
        || desc.normal_half_cone_rad > pi
    {
        return Err(PhysicsError::invalid(
            "joint.normal_half_cone_rad",
            "must be finite and in [0, pi]",
        ));
    }
    if !desc.plane_half_cone_rad.is_finite()
        || desc.plane_half_cone_rad < 0.0
        || desc.plane_half_cone_rad > pi
    {
        return Err(PhysicsError::invalid(
            "joint.plane_half_cone_rad",
            "must be finite and in [0, pi]",
        ));
    }
    if !desc.twist_min_rad.is_finite()
        || !desc.twist_max_rad.is_finite()
        || desc.twist_min_rad > desc.twist_max_rad
        || desc.twist_min_rad < -pi
        || desc.twist_max_rad > pi
    {
        return Err(PhysicsError::invalid(
            "joint.twist_limits",
            "twist limits must satisfy -pi <= min <= max <= pi",
        ));
    }
    if !desc.max_friction_torque.is_finite() || desc.max_friction_torque < 0.0 {
        return Err(PhysicsError::invalid(
            "joint.max_friction_torque",
            "must be finite and >= 0",
        ));
    }
    Ok(())
}

pub fn validate_hinge_joint(desc: &HingeJointDesc) -> Result<(), PhysicsError> {
    if desc.entity_a.trim().is_empty() || desc.entity_b.trim().is_empty() {
        return Err(PhysicsError::invalid(
            "joint.entity",
            "entity_a and entity_b must be non-empty",
        ));
    }
    if desc.entity_a == desc.entity_b {
        return Err(PhysicsError::invalid(
            "joint.entity",
            "cannot constrain an entity to itself",
        ));
    }
    validate_vec3_finite("joint.anchor", desc.anchor)?;
    validate_and_normalize_dir("joint.hinge_axis", desc.hinge_axis)?;
    validate_and_normalize_dir("joint.normal_axis", desc.normal_axis)?;
    let pi = std::f32::consts::PI;
    if !desc.limits_min_rad.is_finite()
        || !desc.limits_max_rad.is_finite()
        || desc.limits_min_rad > desc.limits_max_rad
        || desc.limits_min_rad < -pi
        || desc.limits_max_rad > pi
    {
        return Err(PhysicsError::invalid(
            "joint.limits",
            "hinge limits must satisfy -pi <= min <= max <= pi",
        ));
    }
    if !desc.max_friction_torque.is_finite() || desc.max_friction_torque < 0.0 {
        return Err(PhysicsError::invalid(
            "joint.max_friction_torque",
            "must be finite and >= 0",
        ));
    }
    Ok(())
}

pub fn validate_wheel_config(idx: usize, w: &WheelConfig) -> Result<(), PhysicsError> {
    validate_vec3_finite(
        &format!("wheels[{idx}].attachment_point"),
        w.attachment_point,
    )?;
    if !w.suspension_min_length.is_finite() || w.suspension_min_length < 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].suspension_min_length"),
            "must be finite and >= 0",
        ));
    }
    if !w.suspension_max_length.is_finite() || w.suspension_max_length <= w.suspension_min_length {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].suspension_max_length"),
            "must be finite and > suspension_min_length",
        ));
    }
    if !w.suspension_preload_length.is_finite() || w.suspension_preload_length < 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].suspension_preload_length"),
            "must be finite and >= 0",
        ));
    }
    if !w.suspension_frequency.is_finite() || w.suspension_frequency <= 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].suspension_frequency"),
            "must be finite and > 0",
        ));
    }
    if !w.suspension_damping.is_finite() || w.suspension_damping < 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].suspension_damping"),
            "must be finite and >= 0",
        ));
    }
    if !w.radius.is_finite() || w.radius <= 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].radius"),
            "must be finite and > 0",
        ));
    }
    if !w.width.is_finite() || w.width <= 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].width"),
            "must be finite and > 0",
        ));
    }
    let half_pi = std::f64::consts::FRAC_PI_2;
    if !w.max_steer_angle_rad.is_finite()
        || w.max_steer_angle_rad < 0.0
        || w.max_steer_angle_rad >= half_pi
    {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].max_steer_angle_rad"),
            "must be finite and in [0, pi/2)",
        ));
    }
    if !w.max_brake_torque.is_finite() || w.max_brake_torque < 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].max_brake_torque"),
            "must be finite and >= 0",
        ));
    }
    if !w.max_handbrake_torque.is_finite() || w.max_handbrake_torque < 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].max_handbrake_torque"),
            "must be finite and >= 0",
        ));
    }
    if !w.longitudinal_friction.is_finite() || w.longitudinal_friction <= 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].longitudinal_friction"),
            "must be finite and > 0",
        ));
    }
    if !w.lateral_friction.is_finite() || w.lateral_friction <= 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].lateral_friction"),
            "must be finite and > 0",
        ));
    }
    if !w.inertia.is_finite() || w.inertia <= 0.0 {
        return Err(PhysicsError::invalid(
            format!("wheels[{idx}].inertia"),
            "must be finite and > 0",
        ));
    }
    Ok(())
}

pub fn validate_vehicle_desc(desc: &VehicleDesc) -> Result<(), PhysicsError> {
    if desc.entity_id.trim().is_empty() {
        return Err(PhysicsError::invalid(
            "vehicle.entity_id",
            "entity_id must be non-empty",
        ));
    }
    validate_vec3_finite("vehicle.position", desc.position)?;
    validate_and_normalize_quat("vehicle.rotation", desc.rotation)?;
    validate_vec3_finite("vehicle.chassis_half_extents", desc.chassis_half_extents)?;
    if desc.chassis_half_extents.iter().any(|&e| e <= 0.0) {
        return Err(PhysicsError::invalid(
            "vehicle.chassis_half_extents",
            "all half-extents must be > 0",
        ));
    }
    validate_vec3_finite("vehicle.center_of_mass_offset", desc.center_of_mass_offset)?;
    if !desc.mass_kg.is_finite() || desc.mass_kg <= 0.0 {
        return Err(PhysicsError::invalid(
            "vehicle.mass_kg",
            "mass_kg must be finite and > 0",
        ));
    }
    if !desc.max_pitch_roll_angle_rad.is_finite()
        || desc.max_pitch_roll_angle_rad <= 0.0
        || desc.max_pitch_roll_angle_rad > std::f64::consts::PI
    {
        return Err(PhysicsError::invalid(
            "vehicle.max_pitch_roll_angle_rad",
            "must be finite and in (0, pi]",
        ));
    }
    if !desc.engine_max_torque.is_finite() || desc.engine_max_torque <= 0.0 {
        return Err(PhysicsError::invalid(
            "vehicle.engine_max_torque",
            "must be finite and > 0",
        ));
    }
    if !desc.engine_min_rpm.is_finite()
        || !desc.engine_max_rpm.is_finite()
        || desc.engine_min_rpm <= 0.0
        || desc.engine_max_rpm <= desc.engine_min_rpm
    {
        return Err(PhysicsError::invalid(
            "vehicle.engine_rpm",
            "must satisfy 0 < engine_min_rpm < engine_max_rpm",
        ));
    }
    if !desc.differential_ratio.is_finite() || desc.differential_ratio <= 0.0 {
        return Err(PhysicsError::invalid(
            "vehicle.differential_ratio",
            "must be finite and > 0",
        ));
    }
    if !desc.anti_roll_bar_stiffness.is_finite() || desc.anti_roll_bar_stiffness < 0.0 {
        return Err(PhysicsError::invalid(
            "vehicle.anti_roll_bar_stiffness",
            "must be finite and >= 0",
        ));
    }
    if desc.seat_offsets.is_empty() {
        return Err(PhysicsError::invalid(
            "vehicle.seat_offsets",
            "vehicle must define at least 1 seat",
        ));
    }
    for (idx, s) in desc.seat_offsets.iter().enumerate() {
        validate_vec3_finite(&format!("vehicle.seat_offsets[{idx}]"), *s)?;
    }
    for (idx, w) in desc.wheels.iter().enumerate() {
        validate_wheel_config(idx, w)?;
    }
    Ok(())
}

pub fn validate_vehicle_input(input: &VehicleInput) -> Result<(), PhysicsError> {
    if !input.throttle.is_finite() || !(-1.0..=1.0).contains(&input.throttle) {
        return Err(PhysicsError::invalid(
            "vehicle_input.throttle",
            "must be finite and in [-1.0, 1.0]",
        ));
    }
    if !input.brake.is_finite() || !(0.0..=1.0).contains(&input.brake) {
        return Err(PhysicsError::invalid(
            "vehicle_input.brake",
            "must be finite and in [0.0, 1.0]",
        ));
    }
    if !input.steer.is_finite() || !(-1.0..=1.0).contains(&input.steer) {
        return Err(PhysicsError::invalid(
            "vehicle_input.steer",
            "must be finite and in [-1.0, 1.0]",
        ));
    }
    if !input.handbrake.is_finite() || !(0.0..=1.0).contains(&input.handbrake) {
        return Err(PhysicsError::invalid(
            "vehicle_input.handbrake",
            "must be finite and in [0.0, 1.0]",
        ));
    }
    Ok(())
}

pub fn validate_character_desc(desc: &CharacterDesc) -> Result<(), PhysicsError> {
    if desc.entity_id.trim().is_empty() {
        return Err(PhysicsError::invalid(
            "character.entity_id",
            "entity_id must be non-empty",
        ));
    }
    validate_vec3_finite("character.position", desc.position)?;
    validate_and_normalize_quat("character.rotation", desc.rotation)?;
    if !desc.capsule_half_height.is_finite() || desc.capsule_half_height <= 0.0 {
        return Err(PhysicsError::invalid(
            "character.capsule_half_height",
            "must be finite and > 0",
        ));
    }
    if !desc.capsule_radius.is_finite() || desc.capsule_radius <= 0.0 {
        return Err(PhysicsError::invalid(
            "character.capsule_radius",
            "must be finite and > 0",
        ));
    }
    if !desc.mass_kg.is_finite() || desc.mass_kg <= 0.0 {
        return Err(PhysicsError::invalid(
            "character.mass_kg",
            "must be finite and > 0",
        ));
    }
    if !desc.max_strength.is_finite() || desc.max_strength < 0.0 {
        return Err(PhysicsError::invalid(
            "character.max_strength",
            "must be finite and >= 0",
        ));
    }
    if !desc.max_slope_angle_rad.is_finite()
        || desc.max_slope_angle_rad <= 0.0
        || desc.max_slope_angle_rad >= std::f64::consts::FRAC_PI_2
    {
        return Err(PhysicsError::invalid(
            "character.max_slope_angle_rad",
            "must be finite and in (0, pi/2)",
        ));
    }
    if !desc.step_up_height.is_finite() || desc.step_up_height < 0.0 {
        return Err(PhysicsError::invalid(
            "character.step_up_height",
            "must be finite and >= 0",
        ));
    }
    if !desc.stick_to_floor_step_down.is_finite() || desc.stick_to_floor_step_down < 0.0 {
        return Err(PhysicsError::invalid(
            "character.stick_to_floor_step_down",
            "must be finite and >= 0",
        ));
    }
    Ok(())
}

pub fn validate_character_input(input: &CharacterInput) -> Result<(), PhysicsError> {
    if !input.desired_velocity_xz.iter().all(|v| v.is_finite()) {
        return Err(PhysicsError::invalid(
            "character_input.desired_velocity_xz",
            "must be finite",
        ));
    }
    if !input.jump_velocity_y.is_finite() || input.jump_velocity_y < 0.0 {
        return Err(PhysicsError::invalid(
            "character_input.jump_velocity_y",
            "must be finite and >= 0",
        ));
    }
    if let Some(q) = input.rotation {
        validate_and_normalize_quat("character_input.rotation", q)?;
    }
    Ok(())
}

pub fn validate_ragdoll_config(cfg: &RagdollConfig) -> Result<(), PhysicsError> {
    if !cfg.total_mass_kg.is_finite() || cfg.total_mass_kg <= 0.0 {
        return Err(PhysicsError::invalid(
            "ragdoll.total_mass_kg",
            "must be finite and > 0",
        ));
    }
    if !cfg.joint_friction_torque.is_finite() || cfg.joint_friction_torque < 0.0 {
        return Err(PhysicsError::invalid(
            "ragdoll.joint_friction_torque",
            "must be finite and >= 0",
        ));
    }
    let pi = std::f32::consts::PI;
    for (name, v) in [
        ("spine_cone_limit_rad", cfg.spine_cone_limit_rad),
        ("neck_cone_limit_rad", cfg.neck_cone_limit_rad),
        ("shoulder_cone_limit_rad", cfg.shoulder_cone_limit_rad),
    ] {
        if !v.is_finite() || v <= 0.0 || v > pi {
            return Err(PhysicsError::invalid(
                format!("ragdoll.{name}"),
                "must be finite and in (0, pi]",
            ));
        }
    }
    if !cfg.hip_hinge_min_rad.is_finite()
        || !cfg.hip_hinge_max_rad.is_finite()
        || cfg.hip_hinge_min_rad > cfg.hip_hinge_max_rad
        || cfg.hip_hinge_min_rad < -pi
        || cfg.hip_hinge_max_rad > pi
    {
        return Err(PhysicsError::invalid(
            "ragdoll.hip_hinge_limits",
            "must satisfy -pi <= min <= max <= pi",
        ));
    }
    Ok(())
}
