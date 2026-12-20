//! Pinned JoltPhysics `v5.7.0` rigid-body physics backend (and pure-Rust fallback)
//! for Vectis V0.3 (M12–M16).
//!
//! - Default features (`jolt`, `double-precision`) compile vendored JoltPhysics `v5.7.0`
//!   (`cf16769bb0ede9c45d57d06068ff0689e9702f5c`) with `JPH_DOUBLE_PRECISION` and
//!   `JPH_CROSS_PLATFORM_DETERMINISTIC` via CMake and link a thin, safe `extern "C"` bridge.
//! - Compiling with `--no-default-features` skips C++/CMake completely and exposes the
//!   same public API returning [`PhysicsError::BackendUnavailable`] when requesting Jolt.

mod error;
mod types;
mod validate;

#[cfg(feature = "jolt")]
mod backend_jolt;
#[cfg(feature = "jolt")]
mod ffi;

#[cfg(not(feature = "jolt"))]
mod backend_stub;

pub use error::PhysicsError;
pub use types::{
    quat_from_axis_angle, quat_rotate_vec3, AllowedDofs, BackendMetadata, BodyDesc, BodyHandle,
    BodyState, CharacterControlState, CharacterDesc, CharacterGroundState, CharacterInput,
    CharacterState, ColliderShape, CollisionGroupSpec, CollisionLayer, CompoundChild, ContactPair,
    DeterminismDiff, DriveLayout, HingeJointDesc, MotionQuality, MotionType, RagdollConfig,
    RagdollLimbState, RagdollState, RaycastHit, StepStats, StepTraceEntry, SwingTwistJointDesc,
    VehicleDesc, VehicleInput, VehicleState, WheelCollisionMode, WheelConfig, WheelState,
    WorldConfig, DEFAULT_FIXED_DT_SECONDS, IDENTITY_QUAT, JOLT_GIT_COMMIT, JOLT_GIT_TAG,
    JOLT_VERSION,
};

#[cfg(feature = "jolt")]
pub use backend_jolt::{backend_metadata, is_jolt_available, JoltPhysicsWorld};

#[cfg(not(feature = "jolt"))]
pub use backend_stub::{backend_metadata, is_jolt_available, JoltPhysicsWorld};

/// Compare two recorded step traces bit-for-bit across positions, rotations, velocities,
/// AABBs, sleep flags, and canonicalized contacts, returning the first mismatch if any.
pub fn compare_step_traces(
    baseline: &[StepTraceEntry],
    candidate: &[StepTraceEntry],
    run_index: usize,
) -> Option<DeterminismDiff> {
    if baseline.len() != candidate.len() {
        return Some(DeterminismDiff {
            run_index,
            step: baseline.len().min(candidate.len()) as u64,
            field: "trace.len".to_string(),
            detail: format!(
                "baseline len {} != candidate len {}",
                baseline.len(),
                candidate.len()
            ),
        });
    }

    for (a, b) in baseline.iter().zip(candidate.iter()) {
        if a.step != b.step {
            return Some(DeterminismDiff {
                run_index,
                step: a.step,
                field: "step".to_string(),
                detail: format!("step {} != {}", a.step, b.step),
            });
        }
        if a.bodies.len() != b.bodies.len() {
            return Some(DeterminismDiff {
                run_index,
                step: a.step,
                field: "bodies.len".to_string(),
                detail: format!("{} != {}", a.bodies.len(), b.bodies.len()),
            });
        }
        for (ba, bb) in a.bodies.iter().zip(b.bodies.iter()) {
            if ba.entity_id != bb.entity_id {
                return Some(DeterminismDiff {
                    run_index,
                    step: a.step,
                    field: "body.entity_id".to_string(),
                    detail: format!("{} != {}", ba.entity_id, bb.entity_id),
                });
            }
            if !arr3_bits_eq(ba.position, bb.position) {
                return Some(DeterminismDiff {
                    run_index,
                    step: a.step,
                    field: format!("{}.position", ba.entity_id),
                    detail: format!("{:?} != {:?}", ba.position, bb.position),
                });
            }
            if !arr4_bits_eq(ba.rotation, bb.rotation) {
                return Some(DeterminismDiff {
                    run_index,
                    step: a.step,
                    field: format!("{}.rotation", ba.entity_id),
                    detail: format!("{:?} != {:?}", ba.rotation, bb.rotation),
                });
            }
            if !arr3_bits_eq(ba.linear_velocity, bb.linear_velocity) {
                return Some(DeterminismDiff {
                    run_index,
                    step: a.step,
                    field: format!("{}.linear_velocity", ba.entity_id),
                    detail: format!("{:?} != {:?}", ba.linear_velocity, bb.linear_velocity),
                });
            }
            if !arr3_bits_eq(ba.angular_velocity, bb.angular_velocity) {
                return Some(DeterminismDiff {
                    run_index,
                    step: a.step,
                    field: format!("{}.angular_velocity", ba.entity_id),
                    detail: format!("{:?} != {:?}", ba.angular_velocity, bb.angular_velocity),
                });
            }
            if !arr3_bits_eq(ba.aabb_min, bb.aabb_min) || !arr3_bits_eq(ba.aabb_max, bb.aabb_max) {
                return Some(DeterminismDiff {
                    run_index,
                    step: a.step,
                    field: format!("{}.aabb", ba.entity_id),
                    detail: format!(
                        "({:?}, {:?}) != ({:?}, {:?})",
                        ba.aabb_min, ba.aabb_max, bb.aabb_min, bb.aabb_max
                    ),
                });
            }
            if ba.is_active != bb.is_active {
                return Some(DeterminismDiff {
                    run_index,
                    step: a.step,
                    field: format!("{}.is_active", ba.entity_id),
                    detail: format!("{} != {}", ba.is_active, bb.is_active),
                });
            }
        }

        if a.contacts.len() != b.contacts.len() {
            return Some(DeterminismDiff {
                run_index,
                step: a.step,
                field: "contacts.len".to_string(),
                detail: format!("{} != {}", a.contacts.len(), b.contacts.len()),
            });
        }
        for (idx, (ca, cb)) in a.contacts.iter().zip(b.contacts.iter()).enumerate() {
            if ca.entity_a != cb.entity_a
                || ca.entity_b != cb.entity_b
                || ca.sub_shape_a != cb.sub_shape_a
                || ca.sub_shape_b != cb.sub_shape_b
                || ca.is_sleeping != cb.is_sleeping
                || !arr3_bits_eq(ca.world_point_a, cb.world_point_a)
                || !arr3_bits_eq(ca.world_point_b, cb.world_point_b)
                || !arr3_bits_eq(ca.world_normal, cb.world_normal)
                || ca.penetration_depth.to_bits() != cb.penetration_depth.to_bits()
            {
                return Some(DeterminismDiff {
                    run_index,
                    step: a.step,
                    field: format!("contacts[{idx}]"),
                    detail: format!("{ca:?} != {cb:?}"),
                });
            }
        }
    }

    None
}

fn arr3_bits_eq(a: [f64; 3], b: [f64; 3]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
}

fn arr4_bits_eq(a: [f64; 4], b: [f64; 4]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
        && a[3].to_bits() == b[3].to_bits()
}

fn opt_arr3_bits_eq(a: Option<[f64; 3]>, b: Option<[f64; 3]>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(va), Some(vb)) => arr3_bits_eq(va, vb),
        _ => false,
    }
}

/// Compare two recorded M15 vehicle step traces bit-for-bit across chassis pose/velocities
/// and all four wheels' grounded status, suspension travel, contacts, and wheel transforms.
pub fn compare_vehicle_traces(
    baseline: &[VehicleState],
    candidate: &[VehicleState],
    run_index: usize,
) -> Option<DeterminismDiff> {
    if baseline.len() != candidate.len() {
        return Some(DeterminismDiff {
            run_index,
            step: baseline.len().min(candidate.len()) as u64,
            field: "vehicle_trace.len".to_string(),
            detail: format!("{} != {}", baseline.len(), candidate.len()),
        });
    }
    for (step_idx, (a, b)) in baseline.iter().zip(candidate.iter()).enumerate() {
        let step = step_idx as u64;
        if a.entity_id != b.entity_id
            || !arr3_bits_eq(a.position, b.position)
            || !arr4_bits_eq(a.rotation, b.rotation)
            || !arr3_bits_eq(a.linear_velocity, b.linear_velocity)
            || !arr3_bits_eq(a.angular_velocity, b.angular_velocity)
            || a.speed_mps.to_bits() != b.speed_mps.to_bits()
            || a.forward_speed_mps.to_bits() != b.forward_speed_mps.to_bits()
            || a.engine_rpm.to_bits() != b.engine_rpm.to_bits()
            || a.current_gear != b.current_gear
            || a.is_active != b.is_active
        {
            return Some(DeterminismDiff {
                run_index,
                step,
                field: format!("{}.chassis", a.entity_id),
                detail: format!(
                    "pos={:?} vs {:?}, speed={} vs {}",
                    a.position, b.position, a.speed_mps, b.speed_mps
                ),
            });
        }
        for wi in 0..4 {
            let wa = &a.wheels[wi];
            let wb = &b.wheels[wi];
            if wa.grounded != wb.grounded
                || wa.suspension_length.to_bits() != wb.suspension_length.to_bits()
                || wa.suspension_compression.to_bits() != wb.suspension_compression.to_bits()
                || !opt_arr3_bits_eq(wa.contact_position, wb.contact_position)
                || !opt_arr3_bits_eq(wa.contact_normal, wb.contact_normal)
                || wa.contact_entity_id != wb.contact_entity_id
                || !arr3_bits_eq(wa.wheel_world_position, wb.wheel_world_position)
                || !arr4_bits_eq(wa.wheel_world_rotation, wb.wheel_world_rotation)
                || wa.steer_angle_rad.to_bits() != wb.steer_angle_rad.to_bits()
                || wa.rotation_angle_rad.to_bits() != wb.rotation_angle_rad.to_bits()
                || wa.angular_velocity.to_bits() != wb.angular_velocity.to_bits()
            {
                return Some(DeterminismDiff {
                    run_index,
                    step,
                    field: format!("{}.wheels[{wi}]", a.entity_id),
                    detail: format!("{wa:?} != {wb:?}"),
                });
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_reports_pinned_jolt_version_and_serializes() {
        let meta = backend_metadata();
        assert_eq!(meta.jolt_version, "5.7.0");
        assert_eq!(meta.jolt_git_tag, "v5.7.0");
        assert_eq!(
            meta.jolt_git_commit,
            "cf16769bb0ede9c45d57d06068ff0689e9702f5c"
        );
        assert_eq!(meta.available, is_jolt_available());

        let json = serde_json::to_string(&meta).expect("serialize metadata");
        let back: BackendMetadata = serde_json::from_str(&json).expect("deserialize metadata");
        assert_eq!(back, meta);
    }

    #[test]
    fn invalid_world_config_is_rejected() {
        let cfg = WorldConfig {
            max_bodies: 0,
            ..Default::default()
        };
        assert!(matches!(
            JoltPhysicsWorld::new(cfg),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let cfg = WorldConfig {
            gravity: [0.0, f64::NAN, 0.0],
            ..Default::default()
        };
        assert!(matches!(
            JoltPhysicsWorld::new(cfg),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let cfg = WorldConfig {
            velocity_steps: 1,
            ..Default::default()
        };
        assert!(matches!(
            JoltPhysicsWorld::new(cfg),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let cfg = WorldConfig {
            penetration_slop: -0.01,
            ..Default::default()
        };
        assert!(matches!(
            JoltPhysicsWorld::new(cfg),
            Err(PhysicsError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn invalid_body_and_query_parameters_are_rejected() {
        use crate::validate::{validate_body_desc, validate_dt, validate_raycast};

        let mut bad = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [0.5, 0.5, 0.5], 10.0);
        bad.entity_id = "   ".to_string();
        assert!(matches!(
            validate_body_desc(&bad),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_ext = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [0.5, 0.0, 0.5], 10.0);
        assert!(matches!(
            validate_body_desc(&bad_ext),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_neg_ext = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [-0.5, 0.5, 0.5], 10.0);
        assert!(matches!(
            validate_body_desc(&bad_neg_ext),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_nan_pos = BodyDesc::dynamic_box("box", [f64::NAN, 2.0, 0.0], [0.5, 0.5, 0.5], 10.0);
        assert!(matches!(
            validate_body_desc(&bad_nan_pos),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_mass = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [0.5, 0.5, 0.5], 0.0);
        assert!(matches!(
            validate_body_desc(&bad_mass),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_neg_mass = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [0.5, 0.5, 0.5], -5.0);
        assert!(matches!(
            validate_body_desc(&bad_neg_mass),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_rest = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [0.5, 0.5, 0.5], 10.0)
            .with_restitution(1.5);
        assert!(matches!(
            validate_body_desc(&bad_rest),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_fric = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [0.5, 0.5, 0.5], 10.0)
            .with_friction(-0.1);
        assert!(matches!(
            validate_body_desc(&bad_fric),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_quat = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [0.5, 0.5, 0.5], 10.0)
            .with_rotation([0.0, 0.0, 0.0, 0.0]);
        assert!(matches!(
            validate_body_desc(&bad_quat),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let mut bad_dofs = BodyDesc::dynamic_box("box", [0.0, 2.0, 0.0], [0.5, 0.5, 0.5], 10.0);
        bad_dofs.allowed_dofs = AllowedDofs::Custom(0);
        assert!(matches!(
            validate_body_desc(&bad_dofs),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let mut dynamic_mesh = BodyDesc::static_mesh(
            "mesh",
            [0.0; 3],
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            vec![[0, 1, 2]],
        );
        dynamic_mesh.motion_type = MotionType::Dynamic;
        assert!(matches!(
            validate_body_desc(&dynamic_mesh),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        assert!(matches!(
            validate_dt(0.0),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            validate_dt(-1.0 / 60.0),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            validate_dt(f64::NAN),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            validate_raycast([0.0; 3], [0.0; 3], 10.0),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            validate_raycast([0.0; 3], [0.0, -1.0, 0.0], 0.0),
            Err(PhysicsError::InvalidParameter { .. })
        ));
    }

    #[test]
    fn invalid_m15_vehicle_and_m16_character_params_are_rejected() {
        use crate::validate::{
            validate_character_desc, validate_character_input, validate_ragdoll_config,
            validate_vehicle_desc, validate_vehicle_input,
        };

        let mut bad_veh = VehicleDesc::default_sedan("car", [0.0, 1.0, 0.0]);
        bad_veh.wheels[0].suspension_frequency = 0.0;
        assert!(matches!(
            validate_vehicle_desc(&bad_veh),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let mut bad_susp = VehicleDesc::default_sedan("car", [0.0, 1.0, 0.0]);
        bad_susp.wheels[1].suspension_max_length = bad_susp.wheels[1].suspension_min_length;
        assert!(matches!(
            validate_vehicle_desc(&bad_susp),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let mut no_seats = VehicleDesc::default_sedan("car", [0.0, 1.0, 0.0]);
        no_seats.seat_offsets.clear();
        assert!(matches!(
            validate_vehicle_desc(&no_seats),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        assert!(matches!(
            validate_vehicle_input(&VehicleInput {
                throttle: 1.5,
                ..Default::default()
            }),
            Err(PhysicsError::InvalidParameter { .. })
        ));
        assert!(matches!(
            validate_vehicle_input(&VehicleInput {
                brake: -0.1,
                ..Default::default()
            }),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let mut bad_char = CharacterDesc::default_humanoid("player", [0.0; 3]);
        bad_char.capsule_radius = 0.0;
        assert!(matches!(
            validate_character_desc(&bad_char),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        assert!(matches!(
            validate_character_input(&CharacterInput {
                desired_velocity_xz: [f64::NAN, 0.0],
                ..Default::default()
            }),
            Err(PhysicsError::InvalidParameter { .. })
        ));

        let bad_rag = RagdollConfig {
            total_mass_kg: -10.0,
            ..Default::default()
        };
        assert!(matches!(
            validate_ragdoll_config(&bad_rag),
            Err(PhysicsError::InvalidParameter { .. })
        ));
    }

    #[cfg(not(feature = "jolt"))]
    #[test]
    fn stub_backend_returns_clear_unavailable_error() {
        assert!(!is_jolt_available());
        let meta = backend_metadata();
        assert!(!meta.available);
        assert_eq!(meta.backend_name, "unavailable");

        let err = JoltPhysicsWorld::new(WorldConfig::default())
            .expect_err("stub build must return BackendUnavailable");
        match &err {
            PhysicsError::BackendUnavailable {
                backend,
                reason,
                hint,
            } => {
                assert_eq!(backend, "jolt");
                assert!(reason.contains("jolt"));
                assert!(hint.contains("--features jolt"));
            }
            other => panic!("expected BackendUnavailable, got {other:?}"),
        }
    }

    #[cfg(feature = "jolt")]
    mod jolt_tests {
        use super::*;

        fn build_m12_bodies(offset: [f64; 3], reversed_input: bool) -> Vec<BodyDesc> {
            let floor = BodyDesc::static_box(
                "floor_01",
                [offset[0], offset[1] - 0.5, offset[2]],
                [50.0, 0.5, 50.0],
            )
            .with_restitution(0.0)
            .with_friction(0.6);

            // Box half-height = 0.5 m, so center at y = 2.5 m places box bottom exactly 2.0 m above y = 0.
            let crate_box = BodyDesc::dynamic_box(
                "crate_01",
                [offset[0], offset[1] + 2.5, offset[2]],
                [0.5, 0.5, 0.5],
                10.0,
            )
            .with_restitution(0.0)
            .with_friction(0.6)
            .with_locked_rotation(true);

            if reversed_input {
                vec![floor, crate_box]
            } else {
                vec![crate_box, floor]
            }
        }

        fn run_m12_trace(
            config: WorldConfig,
            offset: [f64; 3],
            reversed_input: bool,
        ) -> Vec<StepTraceEntry> {
            let mut world = JoltPhysicsWorld::new(config).expect("create Jolt world");
            let bodies = build_m12_bodies(offset, reversed_input);
            world
                .add_bodies_sorted(&bodies)
                .expect("add M12 bodies sorted");

            let mut trace = Vec::with_capacity(181);
            trace.push(StepTraceEntry {
                step: 0,
                bodies: world.all_body_states().expect("step 0 states"),
                contacts: world.active_contacts(),
            });

            for _ in 1..=180 {
                world.step_fixed_60hz().expect("step 60Hz");
                trace.push(StepTraceEntry {
                    step: world.step_index(),
                    bodies: world.all_body_states().expect("body states"),
                    contacts: world.active_contacts(),
                });
            }
            trace
        }

        #[test]
        fn m12_box_drop_headless_acceptance() {
            let meta = backend_metadata();
            assert!(meta.available);
            assert!(meta.cross_platform_deterministic);
            assert_eq!(meta.double_precision, cfg!(feature = "double-precision"));
            assert!(!meta.jolt_abi_configuration.is_empty());

            let mut world = JoltPhysicsWorld::new(WorldConfig::default()).expect("create world");
            let bodies = build_m12_bodies([0.0, 0.0, 0.0], false);
            world.add_bodies_sorted(&bodies).expect("add sorted bodies");

            let mut step15_ray_y = None;
            let mut max_bottom_err_last30 = 0.0_f64;
            let mut max_abs_vy_last30 = 0.0_f64;

            for step in 1..=180 {
                world.step_fixed_60hz().expect("step 60Hz");
                let crate_state = world.body_state("crate_01").expect("crate state");

                // Rotation must remain locked to identity throughout M12.
                assert!((crate_state.rotation[0]).abs() < 1e-6);
                assert!((crate_state.rotation[1]).abs() < 1e-6);
                assert!((crate_state.rotation[2]).abs() < 1e-6);
                assert!((crate_state.rotation[3] - 1.0).abs() < 1e-6);
                assert!(crate_state.angular_velocity.iter().all(|&w| w.abs() < 1e-6));

                if step == 15 {
                    let hit = world
                        .raycast_closest([0.0, 10.0, 0.0], [0.0, -1.0, 0.0], 20.0)
                        .expect("raycast step 15")
                        .expect("must hit falling crate at step 15");
                    assert_eq!(hit.entity_id, "crate_01");
                    step15_ray_y = Some(hit.world_point[1]);
                }

                if step >= 151 {
                    let bottom_y = crate_state.position[1] - 0.5;
                    let bottom_err = bottom_y.abs();
                    let abs_vy = crate_state.linear_velocity[1].abs();
                    max_bottom_err_last30 = max_bottom_err_last30.max(bottom_err);
                    max_abs_vy_last30 = max_abs_vy_last30.max(abs_vy);

                    assert!(
                        bottom_err <= 0.01,
                        "step {step}: bottom height error {bottom_err:.6} m exceeds 0.01 m (bottom_y={bottom_y:.6})"
                    );
                    assert!(
                        abs_vy <= 0.01,
                        "step {step}: |vy| {abs_vy:.6} m/s exceeds 0.01 m/s"
                    );
                }
            }

            // Step 180 raycast must hit same entity at lower resting height (~1.0 m top face).
            let step180_hit = world
                .raycast_closest([0.0, 10.0, 0.0], [0.0, -1.0, 0.0], 20.0)
                .expect("raycast step 180")
                .expect("must hit resting crate at step 180");
            assert_eq!(step180_hit.entity_id, "crate_01");
            assert!(
                step15_ray_y.unwrap() > step180_hit.world_point[1] + 1.0,
                "falling crate ray hit y={} should be well above resting hit y={}",
                step15_ray_y.unwrap(),
                step180_hit.world_point[1]
            );
            assert!(
                (step180_hit.world_point[1] - 1.0).abs() <= 0.01,
                "resting top face ray hit should be ~1.0 m, got {}",
                step180_hit.world_point[1]
            );
            assert!((step180_hit.world_normal[1] - 1.0).abs() < 1e-4);

            // Step 180 must still report resting contact between crate_01 and floor_01 (even if asleep).
            let contacts = world.contacts_for_entity("crate_01");
            assert!(
                !contacts.is_empty(),
                "resting crate at step 180 must still report contact with floor_01"
            );
            assert_eq!(contacts[0].entity_a, "crate_01");
            assert_eq!(contacts[0].entity_b, "floor_01");
            assert!(
                contacts[0].world_normal[1].abs() > 0.99,
                "floor contact normal should be vertical, got {:?}",
                contacts[0].world_normal
            );

            eprintln!(
                "[M12_METRICS] abi='{}' max_bottom_err_last30={:.3e}m max_abs_vy_last30={:.3e}m/s step15_top_y={:.6}m step180_top_y={:.6}m contacts_at_180={} sleeping={}",
                meta.jolt_abi_configuration,
                max_bottom_err_last30,
                max_abs_vy_last30,
                step15_ray_y.unwrap(),
                step180_hit.world_point[1],
                contacts.len(),
                contacts[0].is_sleeping,
            );
        }

        #[test]
        fn m12_determinism_three_runs_exact_match() {
            let run1 = run_m12_trace(WorldConfig::default(), [0.0; 3], false);
            let run2 = run_m12_trace(WorldConfig::default(), [0.0; 3], false);
            let run3 = run_m12_trace(WorldConfig::default(), [0.0; 3], false);
            // Also verify reversed input body ordering produces bit-identical trace via `add_bodies_sorted`.
            let run_reordered = run_m12_trace(WorldConfig::default(), [0.0; 3], true);

            let diff2 = compare_step_traces(&run1, &run2, 2);
            let diff3 = compare_step_traces(&run1, &run3, 3);
            let diff_reordered = compare_step_traces(&run1, &run_reordered, 4);

            assert!(diff2.is_none(), "run 2 diverged from run 1: {diff2:?}");
            assert!(diff3.is_none(), "run 3 diverged from run 1: {diff3:?}");
            assert!(
                diff_reordered.is_none(),
                "reordered input diverged from run 1: {diff_reordered:?}"
            );
        }

        #[test]
        fn m12_lifecycle_repeated_create_destroy_and_error_paths() {
            for iter in 0..50 {
                let mut world =
                    JoltPhysicsWorld::new(WorldConfig::default()).expect("create world");
                let floor = BodyDesc::static_box("floor", [0.0, -0.5, 0.0], [10.0, 0.5, 10.0]);
                let crate_b = BodyDesc::dynamic_box("crate", [0.0, 2.0, 0.0], [0.5, 0.5, 0.5], 5.0);
                world
                    .add_bodies_sorted(&[crate_b, floor])
                    .expect("add bodies");
                assert_eq!(world.body_count(), 2);

                if iter == 0 {
                    // Duplicate entity rejected.
                    let dup = BodyDesc::dynamic_box("crate", [0.0, 5.0, 0.0], [0.5, 0.5, 0.5], 1.0);
                    assert!(matches!(
                        world.add_body(&dup),
                        Err(PhysicsError::DuplicateEntity { .. })
                    ));
                    // Unknown entity rejected.
                    assert!(matches!(
                        world.body_state("missing"),
                        Err(PhysicsError::EntityNotFound { .. })
                    ));
                }

                for _ in 0..10 {
                    world.step_fixed_60hz().expect("step");
                }
                let _ = world
                    .raycast_closest([0.0, 5.0, 0.0], [0.0, -1.0, 0.0], 10.0)
                    .unwrap();
                world.remove_body("crate").expect("remove crate");
                assert_eq!(world.body_count(), 1);
                assert!(world.contacts_for_entity("crate").is_empty());
            }

            // Verify body capacity limit error.
            let tiny_cfg = WorldConfig {
                max_bodies: 1,
                ..Default::default()
            };
            let mut world = JoltPhysicsWorld::new(tiny_cfg).expect("tiny world");
            world
                .add_body(&BodyDesc::static_box("b1", [0.0; 3], [1.0; 3]))
                .expect("first body fits");
            assert!(matches!(
                world.add_body(&BodyDesc::static_box("b2", [5.0, 0.0, 0.0], [1.0; 3])),
                Err(PhysicsError::BodyLimitReached { max_bodies: 1 })
            ));
        }

        #[test]
        fn m13_rotated_box_tumbles_on_ramp_and_exact_obb_raycast_no_false_hit() {
            // Part A: Non-equilateral box tumbling down a 30-degree inclined ramp (TriangleMesh + Box).
            let mut world = JoltPhysicsWorld::new(WorldConfig::default()).expect("create world");
            let slope_rad = 30.0_f64.to_radians();
            let ramp_box = BodyDesc::static_box("ramp_box", [0.0, 2.0, 0.0], [6.0, 0.25, 4.0])
                .with_rotation(quat_from_axis_angle([0.0, 0.0, 1.0], -slope_rad))
                .with_friction(0.35);

            // Also add a static TriangleMesh floor below the ramp to verify mesh collider creation & collision.
            let mesh_floor = BodyDesc::static_mesh(
                "mesh_floor",
                [0.0, -2.0, 0.0],
                vec![
                    [-30.0, 0.0, -30.0],
                    [-30.0, 0.0, 30.0],
                    [30.0, 0.0, 30.0],
                    [30.0, 0.0, -30.0],
                ],
                vec![[0, 1, 2], [0, 2, 3]],
            );

            // Non-equilateral dynamic box starting tilted slightly above the ramp, full 6-DOF rotation.
            let tumbler = BodyDesc::dynamic_box("tumbler", [-1.5, 4.2, 0.0], [0.8, 0.3, 0.4], 12.0)
                .with_rotation(quat_from_axis_angle([0.3, 0.5, 0.8], 0.6))
                .with_friction(0.35);

            world
                .add_bodies_sorted(&[ramp_box, mesh_floor, tumbler])
                .expect("add M13 ramp scene");

            let initial = world.body_state("tumbler").unwrap();
            let mut max_ang_speed = 0.0_f64;
            for _ in 0..120 {
                world.step_fixed_60hz().expect("step");
                let st = world.body_state("tumbler").unwrap();
                let ang = (st.angular_velocity[0].powi(2)
                    + st.angular_velocity[1].powi(2)
                    + st.angular_velocity[2].powi(2))
                .sqrt();
                max_ang_speed = max_ang_speed.max(ang);
            }
            let final_st = world.body_state("tumbler").unwrap();
            assert!(
                final_st.position[0] > initial.position[0] + 0.5,
                "box should slide/tumble downslope (+X), initial_x={} final_x={}",
                initial.position[0],
                final_st.position[0]
            );
            assert!(
                max_ang_speed > 0.25,
                "box should acquire non-trivial angular velocity on ramp, got {max_ang_speed}"
            );
            let rot_dot = (initial.rotation[0] * final_st.rotation[0]
                + initial.rotation[1] * final_st.rotation[1]
                + initial.rotation[2] * final_st.rotation[2]
                + initial.rotation[3] * final_st.rotation[3])
                .abs();
            assert!(
                rot_dot < 0.99,
                "box orientation must change while tumbling, |dot|={rot_dot}"
            );

            // Part B: Rotated box AABB-corner ray MUST NOT false-hit (M13 exact OBB raycast check).
            let mut obb_world =
                JoltPhysicsWorld::new(WorldConfig::default()).expect("create obb world");
            let rot45 = quat_from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_4);
            let thin_box = BodyDesc::static_box("rotated_panel", [0.0, 2.0, 0.0], [2.0, 1.0, 0.2])
                .with_rotation(rot45);
            obb_world.add_body(&thin_box).expect("add rotated panel");
            obb_world.optimize_broad_phase().unwrap();

            let panel_st = obb_world.body_state("rotated_panel").unwrap();
            // Corner inside expanded world AABB: (+1.35, 2.0, +1.35) is well inside the AABB
            // (half-extent ~1.55 in X and Z), yet far outside the thin 45-degree rotated panel!
            assert!(panel_st.aabb_max[0] > 1.4 && panel_st.aabb_max[2] > 1.4);
            let corner_ray_hit = obb_world
                .raycast_closest([1.35, 5.0, 1.35], [0.0, -1.0, 0.0], 10.0)
                .expect("corner raycast");
            assert!(
                corner_ray_hit.is_none(),
                "ray hitting only outer AABB corner of rotated box must NOT false-hit, got {corner_ray_hit:?}"
            );

            // Ray aimed at the actual rotated face must hit and return the 45-degree rotated normal.
            let face_hit = obb_world
                .raycast_closest([0.0, 2.0, 3.0], [0.0, 0.0, -1.0], 10.0)
                .expect("face raycast")
                .expect("must hit rotated panel face");
            assert_eq!(face_hit.entity_id, "rotated_panel");
            assert!(
                (face_hit.world_normal[0].abs() - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-3
                    && (face_hit.world_normal[2].abs() - std::f64::consts::FRAC_1_SQRT_2).abs()
                        < 1e-3,
                "expected 45-degree face normal, got {:?}",
                face_hit.world_normal
            );
        }

        #[test]
        fn m14_large_world_coordinates_and_origin_shift() {
            let near_trace = run_m12_trace(WorldConfig::default(), [0.0, 0.0, 0.0], false);
            let neg_offset = [-512.0, 0.0, -512.0];
            let neg_trace = run_m12_trace(WorldConfig::default(), neg_offset, false);

            let far_offset = [100_000.0, 0.0, -100_000.0];
            let shifted_cfg = WorldConfig {
                world_origin: far_offset,
                ..Default::default()
            };
            let far_shifted_trace = run_m12_trace(shifted_cfg, far_offset, false);

            let near_end = &near_trace.last().unwrap().bodies[0];
            let neg_end = &neg_trace.last().unwrap().bodies[0];
            let far_shifted_end = &far_shifted_trace.last().unwrap().bodies[0];

            // With world_origin set to far_offset, local simulation is identical to near-origin!
            let shifted_dx =
                ((far_shifted_end.position[0] - far_offset[0]) - near_end.position[0]).abs();
            let shifted_dy = (far_shifted_end.position[1] - near_end.position[1]).abs();
            let shifted_dz =
                ((far_shifted_end.position[2] - far_offset[2]) - near_end.position[2]).abs();
            assert!(
                shifted_dx < 1e-9 && shifted_dy < 1e-9 && shifted_dz < 1e-9,
                "origin-shifted far world should match near world trajectory exactly: dx={shifted_dx:.3e} dy={shifted_dy:.3e} dz={shifted_dz:.3e}"
            );
            assert!((neg_end.position[1] - near_end.position[1]).abs() < 1e-4);

            // In native JPH_DOUBLE_PRECISION mode, even WITHOUT world_origin shifting,
            // simulation at (100_000, 0, -100_000) stays accurate to sub-millimeter!
            if backend_metadata().double_precision {
                let far_native_trace = run_m12_trace(WorldConfig::default(), far_offset, false);
                let far_native_end = &far_native_trace.last().unwrap().bodies[0];
                let dy = (far_native_end.position[1] - near_end.position[1]).abs();
                let dx =
                    ((far_native_end.position[0] - far_offset[0]) - near_end.position[0]).abs();
                let dz =
                    ((far_native_end.position[2] - far_offset[2]) - near_end.position[2]).abs();
                let aabb_width = far_native_end.aabb_max[0] - far_native_end.aabb_min[0];
                eprintln!(
                    "[M14_METRICS] native_f64_at_100km: dx={dx:.3e}m dy={dy:.3e}m dz={dz:.3e}m aabb_width={aabb_width:.6}m | shifted_at_100km: dx={shifted_dx:.3e}m dy={shifted_dy:.3e}m"
                );
                assert!(
                    dy < 1e-4 && dx < 1e-4 && dz < 1e-4,
                    "JPH_DOUBLE_PRECISION native far-world deviation too large: dx={dx} dy={dy} dz={dz}"
                );
                assert!((aabb_width - 1.0).abs() < 1e-4);
            }

            // Mid-flight dynamic world_origin shift must preserve world position, velocity, and landing!
            let mut mid_cfg = WorldConfig::default();
            if !backend_metadata().double_precision {
                // In f32 mode, start one chunk (256 m) from far_offset to simulate cross-chunk origin rebasing.
                mid_cfg.world_origin = [far_offset[0] - 256.0, 0.0, far_offset[2] + 256.0];
            }
            let mut mid_world = JoltPhysicsWorld::new(mid_cfg).unwrap();
            mid_world
                .add_bodies_sorted(&build_m12_bodies(far_offset, false))
                .unwrap();
            for step in 1..=180 {
                if step == 20 {
                    let before = mid_world.body_state("crate_01").unwrap();
                    mid_world.shift_world_origin(far_offset).unwrap();
                    let after = mid_world.body_state("crate_01").unwrap();
                    assert!((before.position[0] - after.position[0]).abs() < 1e-4);
                    assert!((before.position[1] - after.position[1]).abs() < 1e-4);
                    assert!((before.linear_velocity[1] - after.linear_velocity[1]).abs() < 1e-6);
                }
                mid_world.step_fixed_60hz().unwrap();
            }
            let landed = mid_world.body_state("crate_01").unwrap();
            assert!((landed.position[1] - 0.5).abs() <= 0.01);
        }

        #[test]
        fn m15_body_mutation_layers_and_raycast_all() {
            let mut world = JoltPhysicsWorld::new(WorldConfig::default()).unwrap();
            let floor = BodyDesc::static_box("floor", [0.0, -0.5, 0.0], [20.0, 0.5, 20.0]);
            let chassis =
                BodyDesc::dynamic_box("car_chassis", [0.0, 1.0, 0.0], [1.0, 0.4, 2.0], 1200.0)
                    .with_collision_layer(CollisionLayer::Vehicle);
            let driver = BodyDesc::dynamic_capsule("driver", [0.0, 1.2, 0.0], 0.4, 0.25, 75.0)
                .with_collision_layer(CollisionLayer::NoCollide);
            world.add_bodies_sorted(&[floor, chassis, driver]).unwrap();

            // Raycast downward should ignore NoCollide driver and return both car_chassis and floor.
            let all_hits = world
                .raycast_all([0.0, 5.0, 0.0], [0.0, -1.0, 0.0], 10.0, None)
                .unwrap();
            assert_eq!(all_hits.len(), 2);
            assert_eq!(all_hits[0].entity_id, "car_chassis");
            assert_eq!(all_hits[1].entity_id, "floor");
            assert!(all_hits[0].distance < all_hits[1].distance);

            // Force, torque, velocity, transform, and collision-layer switching work cleanly.
            world.add_force("car_chassis", [0.0, 0.0, 2400.0]).unwrap();
            world.add_torque("car_chassis", [0.0, 300.0, 0.0]).unwrap();
            world.step_fixed_60hz().unwrap();
            let st = world.body_state("car_chassis").unwrap();
            assert!(st.linear_velocity[2] > 0.0);
            assert!(st.angular_velocity[1].abs() > 0.0);

            world
                .set_body_velocities("car_chassis", [0.0, 0.0, 5.0], [0.0, 0.0, 0.0])
                .unwrap();
            world
                .set_body_transform("driver", [3.0, 1.0, 0.0], IDENTITY_QUAT, true)
                .unwrap();
            world
                .set_collision_layer("driver", CollisionLayer::Character)
                .unwrap();
            world.set_body_active("driver", true).unwrap();
            let driver_hit = world
                .raycast_closest([3.0, 5.0, 0.0], [0.0, -1.0, 0.0], 10.0)
                .unwrap()
                .expect("driver now on Character layer should be raycast-hittable");
            assert_eq!(driver_hit.entity_id, "driver");
        }

        #[test]
        fn m16_capsule_ragdoll_joints_group_filtering_and_all_shapes() {
            let mut world = JoltPhysicsWorld::new(WorldConfig::default()).expect("create world");

            // Group 7: 3 limbs, disable self-collision between (0, 1) and (1, 2).
            world
                .register_collision_group_filter(7, 3, &[(0, 1), (1, 2)])
                .expect("register group filter");

            let floor = BodyDesc::static_box("floor", [0.0, -0.5, 0.0], [20.0, 0.5, 20.0]);
            // Pelvis (subgroup 0), torso (subgroup 1, slightly overlapping pelvis), forearm (subgroup 2).
            let pelvis =
                BodyDesc::dynamic_capsule("limb_0_pelvis", [0.0, 3.0, 0.0], 0.25, 0.18, 15.0)
                    .with_collision_layer(CollisionLayer::Ragdoll)
                    .with_collision_group(7, 0);
            let torso =
                BodyDesc::dynamic_capsule("limb_1_torso", [0.0, 3.5, 0.0], 0.30, 0.18, 18.0)
                    .with_collision_layer(CollisionLayer::Ragdoll)
                    .with_collision_group(7, 1);
            let arm = BodyDesc::dynamic_capsule("limb_2_arm", [0.45, 3.7, 0.0], 0.22, 0.10, 4.0)
                .with_collision_layer(CollisionLayer::Ragdoll)
                .with_collision_group(7, 2);

            // Also verify Sphere, ConvexHull, and Compound shapes build & simulate cleanly.
            let ball = BodyDesc {
                entity_id: "prop_sphere".to_string(),
                motion_type: MotionType::Dynamic,
                shape: ColliderShape::Sphere { radius: 0.35 },
                position: [3.0, 2.0, 0.0],
                rotation: IDENTITY_QUAT,
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                mass_kg: Some(2.0),
                restitution: 0.2,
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
            };
            let wedge = BodyDesc {
                entity_id: "prop_hull".to_string(),
                motion_type: MotionType::Dynamic,
                shape: ColliderShape::ConvexHull {
                    points: vec![
                        [-0.5, -0.5, -0.5],
                        [0.5, -0.5, -0.5],
                        [0.5, -0.5, 0.5],
                        [-0.5, -0.5, 0.5],
                        [0.0, 0.5, 0.0],
                    ],
                },
                position: [-3.0, 2.0, 0.0],
                rotation: IDENTITY_QUAT,
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                mass_kg: Some(5.0),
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
            };
            let compound = BodyDesc {
                entity_id: "prop_compound".to_string(),
                motion_type: MotionType::Dynamic,
                shape: ColliderShape::Compound {
                    children: vec![
                        CompoundChild {
                            local_position: [0.0, 0.0, 0.0],
                            local_rotation: IDENTITY_QUAT,
                            shape: ColliderShape::Box {
                                half_extents: [0.6, 0.2, 0.3],
                            },
                        },
                        CompoundChild {
                            local_position: [0.0, 0.35, 0.0],
                            local_rotation: IDENTITY_QUAT,
                            shape: ColliderShape::Box {
                                half_extents: [0.3, 0.15, 0.25],
                            },
                        },
                    ],
                },
                position: [0.0, 2.0, 3.0],
                rotation: IDENTITY_QUAT,
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                mass_kg: Some(25.0),
                restitution: 0.0,
                friction: 0.5,
                linear_damping: 0.05,
                angular_damping: 0.05,
                gravity_factor: 1.0,
                allowed_dofs: AllowedDofs::All,
                collision_layer: Some(CollisionLayer::Vehicle),
                collision_group: None,
                motion_quality: MotionQuality::LinearCast,
                allow_sleeping: true,
                is_sensor: false,
            };

            world
                .add_bodies_sorted(&[floor, pelvis, torso, arm, ball, wedge, compound])
                .expect("add M16 & shape showcase bodies");

            let spine_joint = world
                .add_swing_twist_joint(&SwingTwistJointDesc {
                    entity_a: "limb_0_pelvis".to_string(),
                    entity_b: "limb_1_torso".to_string(),
                    anchor: [0.0, 3.25, 0.0],
                    twist_axis: [0.0, 1.0, 0.0],
                    plane_axis: [1.0, 0.0, 0.0],
                    normal_half_cone_rad: 0.5,
                    plane_half_cone_rad: 0.5,
                    twist_min_rad: -0.4,
                    twist_max_rad: 0.4,
                    max_friction_torque: 1.0,
                })
                .expect("add swing-twist joint");

            let elbow_joint = world
                .add_hinge_joint(&HingeJointDesc {
                    entity_a: "limb_1_torso".to_string(),
                    entity_b: "limb_2_arm".to_string(),
                    anchor: [0.22, 3.7, 0.0],
                    hinge_axis: [0.0, 0.0, 1.0],
                    normal_axis: [1.0, 0.0, 0.0],
                    limits_min_rad: -1.2,
                    limits_max_rad: 1.2,
                    max_friction_torque: 0.5,
                })
                .expect("add hinge joint");

            // Give the ragdoll a side impulse (simulating impact) and step 90 ticks.
            world
                .add_impulse("limb_1_torso", [40.0, 0.0, 10.0])
                .unwrap();
            for _ in 0..90 {
                world.step_fixed_60hz().unwrap();
                // Disabled subgroup pairs must NEVER report contacts with each other!
                for c in world.active_contacts() {
                    assert!(
                        !(c.entity_a == "limb_0_pelvis" && c.entity_b == "limb_1_torso"),
                        "disabled ragdoll pair pelvis-torso collided!"
                    );
                    assert!(
                        !(c.entity_a == "limb_1_torso" && c.entity_b == "limb_2_arm"),
                        "disabled ragdoll pair torso-arm collided!"
                    );
                }
            }

            // Constrained limbs must remain bound close together.
            let p0 = world.body_state("limb_0_pelvis").unwrap().position;
            let p1 = world.body_state("limb_1_torso").unwrap().position;
            let dist01 =
                ((p1[0] - p0[0]).powi(2) + (p1[1] - p0[1]).powi(2) + (p1[2] - p0[2]).powi(2))
                    .sqrt();
            assert!(
                dist01 < 0.75,
                "swing-twist joint should keep pelvis and torso bound, dist={dist01}"
            );

            // Filtered raycast ignoring compound chassis must hit floor underneath.
            let ignore_hit = world
                .raycast_closest_filtered(
                    [0.0, 5.0, 3.0],
                    [0.0, -1.0, 0.0],
                    10.0,
                    Some("prop_compound"),
                )
                .unwrap()
                .expect("raycast ignoring compound should hit floor");
            assert_eq!(ignore_hit.entity_id, "floor");

            world.remove_constraint(spine_joint).unwrap();
            world.remove_constraint(elbow_joint).unwrap();
        }

        fn build_m15_track_world(suspension_frequency_hz: f64) -> JoltPhysicsWorld {
            let mut world = JoltPhysicsWorld::new(WorldConfig::default()).expect("create world");

            // Two contiguous static road chunks meeting seamlessly at X = 256.0 m (top y = 0.0 m).
            let road_0 =
                BodyDesc::static_box("road_chunk_0", [96.0, -0.5, 64.0], [160.0, 0.5, 128.0])
                    .with_friction(1.0);
            let road_1 =
                BodyDesc::static_box("road_chunk_1", [384.0, -0.5, 64.0], [128.0, 0.5, 128.0])
                    .with_friction(1.0);

            // Beveled trapezoidal speed bump at x = 30.0 m: 0.11 m peak height, 1.2 m chord.
            let bump = BodyDesc {
                entity_id: "speed_bump_01".to_string(),
                motion_type: MotionType::Static,
                shape: ColliderShape::ConvexHull {
                    points: vec![
                        [-0.60, 0.0, -10.0],
                        [0.60, 0.0, -10.0],
                        [0.20, 0.11, -10.0],
                        [-0.20, 0.11, -10.0],
                        [-0.60, 0.0, 10.0],
                        [0.60, 0.0, 10.0],
                        [0.20, 0.11, 10.0],
                        [-0.20, 0.11, 10.0],
                    ],
                },
                position: [30.0, 0.0, 0.0],
                rotation: IDENTITY_QUAT,
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                mass_kg: None,
                restitution: 0.0,
                friction: 1.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                gravity_factor: 1.0,
                allowed_dofs: AllowedDofs::All,
                collision_layer: Some(CollisionLayer::Static),
                collision_group: None,
                motion_quality: MotionQuality::Discrete,
                allow_sleeping: true,
                is_sensor: false,
            };

            // Seamless entry/exit ramp (8 deg) + elevated deck using y_center = L*sin(t) - h*cos(t).
            let theta = 8.0_f64.to_radians();
            let half_len = 5.0_f64;
            let half_thick = 0.20_f64;
            let ramp_y = half_len * theta.sin() - half_thick * theta.cos();
            let top_y = 2.0 * half_len * theta.sin();
            let run_x = 2.0 * half_len * theta.cos();
            let deck_len = 8.0_f64;

            let ramp_up =
                BodyDesc::static_box("ramp_up", [80.0, ramp_y, 0.0], [half_len, half_thick, 8.0])
                    .with_rotation(quat_from_axis_angle([0.0, 0.0, 1.0], theta))
                    .with_friction(1.0);
            let deck_x = 80.0 + half_len * theta.cos() + deck_len * 0.5;
            let ramp_deck = BodyDesc::static_box(
                "ramp_deck",
                [deck_x, top_y - half_thick, 0.0],
                [deck_len * 0.5 + 0.15, half_thick, 8.0],
            )
            .with_friction(1.0);
            let ramp_down_x = 80.0 + run_x + deck_len;
            let ramp_down = BodyDesc::static_box(
                "ramp_down",
                [ramp_down_x, ramp_y, 0.0],
                [half_len, half_thick, 8.0],
            )
            .with_rotation(quat_from_axis_angle([0.0, 0.0, 1.0], -theta))
            .with_friction(1.0);

            world
                .add_bodies_sorted(&[road_0, road_1, bump, ramp_up, ramp_deck, ramp_down])
                .expect("add M15 track geometry");

            // Sedan aligned along +X (rotate +90 deg around +Y so local +Z points to +X).
            let mut sedan = VehicleDesc::default_sedan("sedan_01", [0.0, 0.85, 0.0]);
            sedan.rotation = quat_from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2);
            for w in &mut sedan.wheels {
                w.suspension_frequency = suspension_frequency_hz;
            }
            world.add_vehicle(&sedan).expect("add sedan");
            world.optimize_broad_phase().unwrap();
            world
        }

        fn run_m15_track_simulation(
            suspension_frequency_hz: f64,
        ) -> (Vec<VehicleState>, f64, f64, f64, f64, f64, bool, bool) {
            let mut world = build_m15_track_world(suspension_frequency_hz);
            let mut trace = Vec::with_capacity(1200);

            let mut baseline_comp_max = 0.0_f64;
            let mut bump_comp_max = 0.0_f64;
            let mut max_chassis_y = 0.0_f64;
            let mut max_lateral_z = 0.0_f64;
            let mut crossed_chunk_256 = false;
            let mut touched_chunk_1 = false;
            let mut brake_start_pos: Option<[f64; 3]> = None;
            let mut brake_entry_speed = 0.0_f64;
            let mut braking_distance = 0.0_f64;

            for step in 0..1200 {
                let st = world.vehicle_state("sedan_01").unwrap();
                let x = st.position[0];

                let input = if step < 30 {
                    // Settle on flat road.
                    VehicleInput::default()
                } else if step < 520 {
                    // Launch, cross speed bump (x=30), climb/descend ramp (x=80..108), build speed.
                    VehicleInput {
                        throttle: 0.72,
                        brake: 0.0,
                        steer: 0.0,
                        handbrake: 0.0,
                    }
                } else if step < 580 {
                    // Right turn maneuver.
                    VehicleInput {
                        throttle: 0.45,
                        brake: 0.0,
                        steer: 0.35,
                        handbrake: 0.0,
                    }
                } else if step < 640 {
                    // Counter-steer back to +X heading.
                    VehicleInput {
                        throttle: 0.45,
                        brake: 0.0,
                        steer: -0.35,
                        handbrake: 0.0,
                    }
                } else if step < 840 && x < 275.0 {
                    // Cruise across X = 256 m chunk boundary onto road_chunk_1.
                    VehicleInput {
                        throttle: 0.85,
                        brake: 0.0,
                        steer: 0.0,
                        handbrake: 0.0,
                    }
                } else {
                    // Emergency brake to complete stop.
                    if brake_start_pos.is_none() {
                        brake_start_pos = Some(st.position);
                        brake_entry_speed = st.speed_mps;
                    }
                    VehicleInput {
                        throttle: 0.0,
                        brake: 1.0,
                        steer: 0.0,
                        handbrake: 1.0,
                    }
                };

                world.set_vehicle_input("sedan_01", input).unwrap();
                world.step_fixed_60hz().unwrap();

                let post = world.vehicle_state("sedan_01").unwrap();
                max_chassis_y = max_chassis_y.max(post.position[1]);
                max_lateral_z = max_lateral_z.max(post.position[2].abs());
                if post.position[0] > 256.0 {
                    crossed_chunk_256 = true;
                }
                for w in &post.wheels {
                    if step == 29 {
                        baseline_comp_max = baseline_comp_max.max(w.suspension_compression);
                    }
                    if (28.0..=33.0).contains(&post.position[0]) {
                        bump_comp_max = bump_comp_max.max(w.suspension_compression);
                    }
                    if w.contact_entity_id.as_deref() == Some("road_chunk_1") {
                        touched_chunk_1 = true;
                    }
                }
                if let Some(start) = brake_start_pos {
                    if post.speed_mps > 0.01 {
                        let dx = post.position[0] - start[0];
                        let dz = post.position[2] - start[2];
                        braking_distance = (dx * dx + dz * dz).sqrt();
                    }
                }
                trace.push(post);
            }

            // Verify raycast selects the stopped vehicle chassis.
            let last = trace.last().unwrap();
            let pick = world
                .raycast_closest(
                    [last.position[0], last.position[1] + 5.0, last.position[2]],
                    [0.0, -1.0, 0.0],
                    10.0,
                )
                .unwrap()
                .expect("raycast should hit sedan chassis");
            assert_eq!(pick.entity_id, "sedan_01");

            (
                trace,
                bump_comp_max - baseline_comp_max,
                max_chassis_y,
                max_lateral_z,
                brake_entry_speed,
                braking_distance,
                crossed_chunk_256,
                touched_chunk_1,
            )
        }

        #[test]
        fn m15_vehicle_full_track_and_3x_determinism() {
            let (
                run1,
                bump_delta_comp,
                max_y,
                max_z,
                brake_entry_v,
                brake_dist,
                crossed_256,
                touched_chunk1,
            ) = run_m15_track_simulation(2.2);
            let (run2, ..) = run_m15_track_simulation(2.2);
            let (run3, ..) = run_m15_track_simulation(2.2);

            // 3x bit-exact replay determinism across chassis + all 4 wheels at every step!
            let diff2 = compare_vehicle_traces(&run1, &run2, 2);
            let diff3 = compare_vehicle_traces(&run1, &run3, 3);
            assert!(diff2.is_none(), "M15 run 2 diverged: {diff2:?}");
            assert!(diff3.is_none(), "M15 run 3 diverged: {diff3:?}");

            // Check settled start, speed-bump travel spike, ramp climb, turn, chunk crossing, & full stop.
            assert!(
                run1[29].wheels.iter().all(|w| w.grounded),
                "all 4 wheels should be grounded after settle"
            );
            assert!(
                bump_delta_comp > 0.08,
                "speed bump must trigger measurable suspension compression spike, delta={bump_delta_comp:.4}"
            );
            assert!(
                max_y > 1.80,
                "vehicle must climb elevated ramp deck (top y ~1.39 m -> chassis y ~2.1 m), got max_y={max_y:.3}"
            );
            assert!(
                max_z > 2.0,
                "steering maneuver must produce lateral displacement, got max_z={max_z:.3}"
            );
            assert!(crossed_256, "vehicle must cross X = 256.0 m boundary");
            assert!(
                touched_chunk1,
                "wheels must report contact with road_chunk_1 past X = 256 m"
            );

            let final_st = run1.last().unwrap();
            assert!(
                final_st.speed_mps <= 0.01,
                "emergency brake must bring vehicle to <= 0.01 m/s stop, got {:.4} m/s",
                final_st.speed_mps
            );
            assert!(
                final_st.wheels.iter().all(|w| w.grounded),
                "all 4 wheels should remain grounded at final stop"
            );
            assert!(
                brake_dist > 1.0 && brake_dist < 120.0,
                "realistic braking distance expected, got {brake_dist:.2} m"
            );

            eprintln!(
                "[M15_METRICS] final_pos=({:.2},{:.3},{:.2}) final_speed={:.5}m/s bump_comp_delta={:.3} max_ramp_y={:.3}m max_lat_z={:.2}m brake_entry_v={:.2}m/s brake_dist={:.2}m 3x_diffs=0",
                final_st.position[0],
                final_st.position[1],
                final_st.position[2],
                final_st.speed_mps,
                bump_delta_comp,
                max_y,
                max_z,
                brake_entry_v,
                brake_dist
            );
        }

        #[test]
        fn m15_suspension_parameter_sensitivity_and_restore() {
            let run_short = |freq_hz: f64| -> Vec<VehicleState> {
                let mut world = build_m15_track_world(freq_hz);
                let mut out = Vec::with_capacity(220);
                for step in 0..220 {
                    let input = if step < 30 {
                        VehicleInput::default()
                    } else {
                        VehicleInput {
                            throttle: 0.70,
                            brake: 0.0,
                            steer: 0.0,
                            handbrake: 0.0,
                        }
                    };
                    world.set_vehicle_input("sedan_01", input).unwrap();
                    world.step_fixed_60hz().unwrap();
                    out.push(world.vehicle_state("sedan_01").unwrap());
                }
                out
            };

            let baseline = run_short(2.2);
            let stiffened = run_short(4.5);
            let restored = run_short(2.2);

            let max_y_diff = baseline
                .iter()
                .zip(stiffened.iter())
                .map(|(a, b)| (a.position[1] - b.position[1]).abs())
                .fold(0.0_f64, f64::max);
            let max_susp_diff = baseline
                .iter()
                .zip(stiffened.iter())
                .flat_map(|(a, b)| {
                    (0..4).map(move |i| {
                        (a.wheels[i].suspension_length - b.wheels[i].suspension_length).abs()
                    })
                })
                .fold(0.0_f64, f64::max);

            assert!(
                max_y_diff > 0.02 && max_susp_diff > 0.02,
                "changing suspension_frequency (2.2 -> 4.5 Hz) must measurably alter chassis & suspension response (dy={max_y_diff:.4}, dsusp={max_susp_diff:.4})"
            );
            assert!(
                compare_vehicle_traces(&baseline, &restored, 2).is_none(),
                "restoring suspension_frequency back to 2.2 Hz must reproduce baseline bit-for-bit"
            );

            eprintln!(
                "[M15_SENSITIVITY] freq 2.2->4.5 Hz: max_chassis_dy={:.4}m max_susp_diff={:.4}m restore_diffs=0",
                max_y_diff, max_susp_diff
            );
        }

        #[derive(Debug, Clone, PartialEq)]
        struct M16ChainTrace {
            curb_top_foot_y: f64,
            seated_pos: [f64; 3],
            stopped_car_pos: [f64; 3],
            exit_foot_pos: [f64; 3],
            ragdoll_pelvis_end: [f64; 3],
            ragdoll_max_joint_dist: f64,
            recovered_walk_end: [f64; 3],
        }

        fn run_m16_full_chain() -> M16ChainTrace {
            let mut world = JoltPhysicsWorld::new(WorldConfig::default()).expect("create world");

            // Static geometry: road at y=0, 0.15 m curb step at x in [2.0, 6.0], 0.30 m second step at x in [4.0, 6.0].
            let road = BodyDesc::static_box("road", [20.0, -0.5, 0.0], [60.0, 0.5, 30.0])
                .with_friction(1.0);
            let curb_1 = BodyDesc::static_box("curb_15cm", [4.0, 0.075, 0.0], [2.0, 0.075, 4.0])
                .with_friction(1.0);
            let curb_2 = BodyDesc::static_box("curb_30cm", [5.0, 0.225, 0.0], [1.0, 0.075, 4.0])
                .with_friction(1.0);
            world.add_bodies_sorted(&[road, curb_1, curb_2]).unwrap();
            let static_bodies = world.jolt_live_body_count();
            assert_eq!(static_bodies, 3);

            // Parked sedan at x = 10.0 m facing +X.
            let mut sedan = VehicleDesc::default_sedan("sedan_m16", [10.0, 0.85, 0.0]);
            sedan.rotation = quat_from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2);
            world.add_vehicle(&sedan).unwrap();
            world.optimize_broad_phase().unwrap();
            assert_eq!(world.jolt_live_body_count(), static_bodies + 1);

            // Let vehicle settle 20 steps.
            for _ in 0..20 {
                world.step_fixed_60hz().unwrap();
            }

            // Spawn humanoid capsule character at (0.0, 0.02, 0.0).
            let hero = CharacterDesc::default_humanoid("hero", [0.0, 0.02, 0.0]);
            world.add_character(&hero).unwrap();
            // Exactly 1 CharacterVirtual inner body added!
            assert_eq!(world.jolt_live_body_count(), static_bodies + 2);
            assert_eq!(world.constraint_count(), 0);

            // Stage 1: Walk forward (+X) up the 0.15 m curb AND 0.30 m second stair step, then down onto road.
            let mut curb_top_foot_y = 0.0_f64;
            for _ in 0..160 {
                let st = world
                    .step_character(
                        "hero",
                        CharacterInput {
                            desired_velocity_xz: [2.5, 0.0],
                            jump_velocity_y: 0.0,
                            rotation: None,
                        },
                        DEFAULT_FIXED_DT_SECONDS,
                    )
                    .unwrap();
                world.step_fixed_60hz().unwrap();
                curb_top_foot_y = curb_top_foot_y.max(st.position[1]);
            }
            assert!(
                curb_top_foot_y >= 0.28,
                "character should step smoothly up 0.15 m curb and 0.30 m step, max foot y={curb_top_foot_y:.4}"
            );

            // Stage 2: Enter vehicle seat 0. Verify inner body destroyed (zero duplicate rigid bodies)
            // and seat occupancy + zero dual control are strictly enforced!
            let seated = world
                .character_enter_vehicle("hero", "sedan_m16", 0)
                .unwrap();
            assert_eq!(
                seated.control_state,
                CharacterControlState::Seated {
                    vehicle_id: "sedan_m16".to_string(),
                    seat_index: 0,
                }
            );
            assert_eq!(
                world.vehicle_seat_occupant("sedan_m16", 0).unwrap(),
                Some("hero")
            );
            assert_eq!(
                world.jolt_live_body_count(),
                static_bodies + 1,
                "character inner body must be removed while seated (zero duplicate rigid bodies)"
            );

            // Dual-control prohibition: walking while seated must fail!
            assert!(matches!(
                world.step_character(
                    "hero",
                    CharacterInput {
                        desired_velocity_xz: [1.0, 0.0],
                        ..Default::default()
                    },
                    DEFAULT_FIXED_DT_SECONDS
                ),
                Err(PhysicsError::InvalidParameter { .. })
            ));

            // Seat occupancy enforcement: second character trying to take seat 0 must fail!
            let passenger = CharacterDesc::default_humanoid("passenger", [8.0, 0.02, 3.0]);
            world.add_character(&passenger).unwrap();
            assert!(matches!(
                world.character_enter_vehicle("passenger", "sedan_m16", 0),
                Err(PhysicsError::InvalidParameter { .. })
            ));
            world.remove_character("passenger").unwrap();
            assert_eq!(world.jolt_live_body_count(), static_bodies + 1);

            // Stage 3: Drive vehicle forward then brake to full stop.
            for step in 0..240 {
                let input = if step < 110 {
                    VehicleInput {
                        throttle: 0.70,
                        brake: 0.0,
                        steer: 0.0,
                        handbrake: 0.0,
                    }
                } else {
                    VehicleInput {
                        throttle: 0.0,
                        brake: 1.0,
                        steer: 0.0,
                        handbrake: 1.0,
                    }
                };
                world.set_vehicle_input("sedan_m16", input).unwrap();
                world.step_fixed_60hz().unwrap();
            }
            let car_stopped = world.vehicle_state("sedan_m16").unwrap();
            assert!(
                car_stopped.position[0] > 16.0,
                "car should drive forward while hero is seated"
            );
            assert!(
                car_stopped.speed_mps <= 0.01,
                "car must come to full stop before exit, speed={:.4}",
                car_stopped.speed_mps
            );
            let seated_pos = world.character_state("hero").unwrap().position;

            // Stage 4: Exit car onto road to the left of the car (local -X -> world -Z).
            let exited = world
                .character_exit_vehicle("hero", [-2.2, 0.0, 0.0])
                .unwrap();
            assert_eq!(exited.control_state, CharacterControlState::Walking);
            assert_eq!(world.vehicle_seat_occupant("sedan_m16", 0).unwrap(), None);
            assert_eq!(world.jolt_live_body_count(), static_bodies + 2);
            let exit_foot_pos = exited.position;
            assert!(
                exit_foot_pos[1].abs() < 0.10,
                "exit foot should be near road y=0"
            );

            // Stage 5: Impact hit -> Ragdoll handoff (7 limbs, 6 bounded joints, 0 capsule duplicate).
            let rag_init = world
                .character_trigger_ragdoll("hero", [0.0, 1.5, -5.0], None)
                .unwrap();
            assert_eq!(rag_init.limbs.len(), 7);
            assert_eq!(rag_init.constraint_ids.len(), 6);
            assert_eq!(world.constraint_count(), 6);
            assert_eq!(
                world.jolt_live_body_count(),
                static_bodies + 1 + 7,
                "ragdoll handoff must destroy capsule inner body and spawn exactly 7 limbs"
            );

            // Walking while in Ragdoll must be rejected (zero dual control)!
            assert!(matches!(
                world.step_character(
                    "hero",
                    CharacterInput {
                        desired_velocity_xz: [1.0, 0.0],
                        ..Default::default()
                    },
                    DEFAULT_FIXED_DT_SECONDS
                ),
                Err(PhysicsError::InvalidParameter { .. })
            ));

            // Simulate 90 ticks of ragdoll collapse & verify adjacent limbs never self-collide and stay bound.
            let mut max_joint_dist = 0.0_f64;
            let limb_pairs = [(0, 1), (1, 2), (1, 3), (1, 4), (0, 5), (0, 6)];
            for _ in 0..90 {
                world.step_fixed_60hz().unwrap();
                let rag = world.character_ragdoll_state("hero").unwrap().unwrap();
                for &(a, b) in &limb_pairs {
                    let pa = rag.limbs[a].body_state.position;
                    let pb = rag.limbs[b].body_state.position;
                    let d = ((pa[0] - pb[0]).powi(2)
                        + (pa[1] - pb[1]).powi(2)
                        + (pa[2] - pb[2]).powi(2))
                    .sqrt();
                    max_joint_dist = max_joint_dist.max(d);
                    assert!(
                        d < 0.90,
                        "ragdoll joint ({a},{b}) stretched excessively: {d:.3} m"
                    );
                }
                // Verify GroupFilterTable prevents adjacent limb self-collisions.
                for c in world.active_contacts() {
                    let is_adj = limb_pairs.iter().any(|&(a, b)| {
                        let ea = &rag.limbs[a].entity_id;
                        let eb = &rag.limbs[b].entity_id;
                        (&c.entity_a == ea && &c.entity_b == eb)
                            || (&c.entity_a == eb && &c.entity_b == ea)
                    });
                    assert!(!is_adj, "disabled adjacent ragdoll limbs collided: {c:?}");
                }
            }
            let rag_end = world.character_ragdoll_state("hero").unwrap().unwrap();
            let ragdoll_pelvis_end = rag_end.limbs[0].body_state.position;
            assert!(
                ragdoll_pelvis_end[2] < exit_foot_pos[2] - 0.5,
                "ragdoll should be knocked along impact velocity (-Z)"
            );

            // Stage 6: Recover control -> all 6 constraints and 7 ragdoll bodies destroyed, capsule walks again!
            let recovered = world.character_recover_from_ragdoll("hero").unwrap();
            assert_eq!(recovered.control_state, CharacterControlState::Walking);
            assert_eq!(
                world.constraint_count(),
                0,
                "all 6 ragdoll constraints must be removed on recovery"
            );
            assert_eq!(
                world.jolt_live_body_count(),
                static_bodies + 2,
                "all 7 ragdoll bodies must be destroyed and exactly 1 capsule body restored"
            );
            assert!(world.character_ragdoll_state("hero").unwrap().is_none());

            let start_rec = recovered.position;
            let mut end_rec = start_rec;
            for _ in 0..45 {
                let st = world
                    .step_character(
                        "hero",
                        CharacterInput {
                            desired_velocity_xz: [2.0, 0.0],
                            jump_velocity_y: 0.0,
                            rotation: None,
                        },
                        DEFAULT_FIXED_DT_SECONDS,
                    )
                    .unwrap();
                world.step_fixed_60hz().unwrap();
                end_rec = st.position;
            }
            assert!(
                end_rec[0] > start_rec[0] + 1.0,
                "recovered character must walk forward again, dx={:.3}",
                end_rec[0] - start_rec[0]
            );

            M16ChainTrace {
                curb_top_foot_y,
                seated_pos,
                stopped_car_pos: car_stopped.position,
                exit_foot_pos,
                ragdoll_pelvis_end,
                ragdoll_max_joint_dist: max_joint_dist,
                recovered_walk_end: end_rec,
            }
        }

        #[test]
        fn m16_character_vehicle_ragdoll_full_chain_and_3x_determinism() {
            let run1 = run_m16_full_chain();
            let run2 = run_m16_full_chain();
            let run3 = run_m16_full_chain();

            assert_eq!(run1, run2, "M16 full-chain run 2 diverged from run 1");
            assert_eq!(run1, run3, "M16 full-chain run 3 diverged from run 1");

            eprintln!(
                "[M16_METRICS] curb_top_y={:.3}m car_stop_x={:.2}m ragdoll_pelvis_end=({:.2},{:.2},{:.2}) max_joint_dist={:.3}m recovered_end_x={:.2}m 3x_diffs=0",
                run1.curb_top_foot_y,
                run1.stopped_car_pos[0],
                run1.ragdoll_pelvis_end[0],
                run1.ragdoll_pelvis_end[1],
                run1.ragdoll_pelvis_end[2],
                run1.ragdoll_max_joint_dist,
                run1.recovered_walk_end[0],
            );
        }

        #[test]
        fn m15_driving_city_recorded_track_runs_cleanly_on_exact_street_layout() {
            let track_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/driving_city/tracks/v03_drive_track.json");
            let track_json =
                std::fs::read_to_string(&track_path).expect("read v03_drive_track.json");
            let track: serde_json::Value =
                serde_json::from_str(&track_json).expect("parse v03_drive_track.json");
            let total_ticks = track["total_ticks"].as_u64().expect("total_ticks") as usize;
            let segments = track["segments"].as_array().expect("segments");

            // Mirror the exact geometry from examples/driving_city/layers/roads_and_obstacles.vlayer.
            let mut world = JoltPhysicsWorld::new(WorldConfig::default()).expect("create world");
            let bodies = vec![
                BodyDesc::static_box(
                    "ground_chunk_0_0",
                    [128.0, -0.5, 128.0],
                    [128.0, 0.5, 128.0],
                )
                .with_friction(1.0),
                BodyDesc::static_box(
                    "ground_chunk_1_0",
                    [384.0, -0.5, 128.0],
                    [128.0, 0.5, 128.0],
                )
                .with_friction(1.0),
                BodyDesc::static_box(
                    "ground_chunk_0_1",
                    [128.0, -0.5, 384.0],
                    [128.0, 0.5, 128.0],
                )
                .with_friction(1.0),
                BodyDesc::static_box(
                    "ground_chunk_1_1",
                    [384.0, -0.5, 384.0],
                    [128.0, 0.5, 128.0],
                )
                .with_friction(1.0),
                BodyDesc::static_box(
                    "speed_bump_entry",
                    [81.7586, 0.01593, 256.0],
                    [0.25598, 0.04, 5.8],
                )
                .with_rotation(quat_from_axis_angle(
                    [0.0, 0.0, 1.0],
                    12.4074_f64.to_radians(),
                ))
                .with_friction(1.0),
                BodyDesc::static_box("speed_bump_crown", [82.0, 0.055, 256.0], [0.25, 0.055, 5.8])
                    .with_friction(1.0),
                BodyDesc::static_box(
                    "speed_bump_exit",
                    [82.2414, 0.01593, 256.0],
                    [0.25598, 0.04, 5.8],
                )
                .with_rotation(quat_from_axis_angle(
                    [0.0, 0.0, 1.0],
                    -12.4074_f64.to_radians(),
                ))
                .with_friction(1.0),
                BodyDesc::static_box("ramp_up_01", [139.0, 0.497812, 256.0], [5.0, 0.20, 5.6])
                    .with_rotation(quat_from_axis_angle([0.0, 0.0, 1.0], 8.0_f64.to_radians()))
                    .with_friction(1.0),
                BodyDesc::static_box("ramp_deck_01", [148.0, 1.191731, 256.0], [4.20, 0.20, 5.6])
                    .with_friction(1.0),
                BodyDesc::static_box("ramp_down_01", [157.0, 0.497812, 256.0], [5.0, 0.20, 5.6])
                    .with_rotation(quat_from_axis_angle([0.0, 0.0, 1.0], -8.0_f64.to_radians()))
                    .with_friction(1.0),
                BodyDesc::static_box(
                    "curb_west_south",
                    [129.6, 0.075, 249.66],
                    [117.6, 0.075, 0.18],
                )
                .with_friction(0.85),
                BodyDesc::static_box(
                    "curb_west_north",
                    [129.6, 0.075, 262.34],
                    [117.6, 0.075, 0.18],
                )
                .with_friction(0.85),
                BodyDesc::static_box(
                    "curb_east_south",
                    [382.4, 0.075, 249.66],
                    [117.6, 0.075, 0.18],
                )
                .with_friction(0.85),
                BodyDesc::static_box(
                    "curb_east_north",
                    [382.4, 0.075, 262.34],
                    [117.6, 0.075, 0.18],
                )
                .with_friction(0.85),
                BodyDesc::static_box(
                    "curb_south_west",
                    [249.66, 0.075, 129.6],
                    [0.18, 0.075, 117.6],
                )
                .with_friction(0.85),
                BodyDesc::static_box(
                    "curb_south_east",
                    [262.34, 0.075, 129.6],
                    [0.18, 0.075, 117.6],
                )
                .with_friction(0.85),
                BodyDesc::static_box(
                    "curb_north_west",
                    [249.66, 0.075, 382.4],
                    [0.18, 0.075, 117.6],
                )
                .with_friction(0.85),
                BodyDesc::static_box(
                    "curb_north_east",
                    [262.34, 0.075, 382.4],
                    [0.18, 0.075, 117.6],
                )
                .with_friction(0.85),
            ];
            world.add_bodies_sorted(&bodies).unwrap();

            let mut sedan = VehicleDesc::default_sedan("sedan_01", [48.0, 0.85, 256.0]);
            sedan.rotation = quat_from_axis_angle([0.0, 1.0, 0.0], std::f64::consts::FRAC_PI_2);
            world.add_vehicle(&sedan).unwrap();
            world.optimize_broad_phase().unwrap();

            let mut max_y = 0.0_f64;
            let mut crossed_x256 = false;
            let mut crossed_z256 = false;
            let mut touched_ground_1_0 = false;
            let mut turn_start_pos = [0.0; 3];

            for tick in 0..total_ticks {
                let seg = segments
                    .iter()
                    .find(|s| {
                        let a = s["start_tick"].as_u64().unwrap() as usize;
                        let b = s["end_tick"].as_u64().unwrap() as usize;
                        tick >= a && tick < b
                    })
                    .expect("tick covered by segment");
                let input = VehicleInput {
                    throttle: seg["throttle"].as_f64().unwrap() as f32,
                    brake: seg["brake"].as_f64().unwrap() as f32,
                    steer: seg["steer"].as_f64().unwrap() as f32,
                    handbrake: seg["handbrake"].as_f64().unwrap() as f32,
                };
                if seg["name"].as_str() == Some("turn_onto_south_avenue_crossing_256")
                    && tick == seg["start_tick"].as_u64().unwrap() as usize
                {
                    turn_start_pos = world.vehicle_state("sedan_01").unwrap().position;
                }
                world.set_vehicle_input("sedan_01", input).unwrap();
                world.step_fixed_60hz().unwrap();
                let st = world.vehicle_state("sedan_01").unwrap();
                max_y = max_y.max(st.position[1]);
                if st.position[0] > 256.0 {
                    crossed_x256 = true;
                }
                if st.position[2] < 250.0 {
                    crossed_z256 = true;
                }
                if st
                    .wheels
                    .iter()
                    .any(|w| w.contact_entity_id.as_deref() == Some("ground_chunk_1_0"))
                {
                    touched_ground_1_0 = true;
                }
            }

            let end = world.vehicle_state("sedan_01").unwrap();
            let fwd = quat_rotate_vec3(end.rotation, [0.0, 0.0, 1.0]);
            eprintln!(
                "[DRIVING_CITY_TRACK] turn_start=({:.2},{:.2}) end_pos=({:.2},{:.3},{:.2}) end_fwd=({:.2},{:.2}) end_speed={:.5}m/s max_y={:.3}m x256={} z256={} chunk10={}",
                turn_start_pos[0],
                turn_start_pos[2],
                end.position[0],
                end.position[1],
                end.position[2],
                fwd[0],
                fwd[2],
                end.speed_mps,
                max_y,
                crossed_x256,
                crossed_z256,
                touched_ground_1_0,
            );
            assert!(max_y > 1.80, "sedan must climb ramp deck, max_y={max_y:.3}");
            assert!(
                crossed_x256 && crossed_z256,
                "sedan must cross X=256 and turn south across Z=256"
            );
            assert!(
                touched_ground_1_0,
                "sedan wheels must touch ground_chunk_1_0"
            );
            assert!(
                end.speed_mps <= 0.01,
                "sedan must stop cleanly, got {:.4}",
                end.speed_mps
            );
            assert!(
                (251.0..=261.0).contains(&end.position[0]) && (170.0..=240.0).contains(&end.position[2]),
                "sedan should stop cleanly inside South Avenue carriageway near M16 plaza, got ({:.2}, {:.2})",
                end.position[0],
                end.position[2]
            );
        }
    }
}
