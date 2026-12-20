//! Wave 3B real-Jolt end-to-end tests covering M12 (`examples/physics_box`),
//! M13 (`examples/physics_ramp`), M14 (`JoltSpatialPhysicsWorld` inside `vectis-streaming`
//! across `X=-256, 0, +256`, `WorldF64` vs `LocalOrigin` at 51.2 km, and delayed chunk stalls),
//! and `--no-default-features` pure-Rust `PhysicsBackendUnavailable` verification.

use super::*;

#[cfg(not(feature = "jolt"))]
#[test]
fn m12_no_default_features_returns_physics_backend_unavailable() {
    let cfg = vectis_protocol::PhysicsConfig {
        enabled: true,
        backend: vectis_protocol::PhysicsBackendKind::Jolt,
        ..Default::default()
    };
    let err = physics_runtime::default_physics_world_factory(&cfg)
        .err()
        .expect("default_physics_world_factory must fail without `jolt` feature");
    assert_eq!(err.code, ErrorCode::PhysicsBackendUnavailable);
    assert!(matches!(
        err.physics_diagnostic.as_deref(),
        Some(vectis_protocol::PhysicsDiagnostic::BackendUnavailable {
            requested_backend: vectis_protocol::PhysicsBackendKind::Jolt,
            ..
        })
    ));
}

#[cfg(feature = "jolt")]
mod jolt_e2e {
    use super::*;
    use std::collections::{BTreeMap, BTreeSet};
    use vectis_math::{Aabb64, ChunkCoord, DVec3, Obb64, OrthoCamera, Quat, Vec3};
    use vectis_protocol::{
        AdapterSelection, CaptureViewRequest, DiagnosticChannel, EntityInitialParams,
        EntityPhysicsSpec, InspectRequest, PhysicsBackendKind, PhysicsBodyKind, PhysicsConfig,
        PhysicsWorldSpaceMode, RunMode, SessionRunRequest, SnapshotEntityRecord, SpatialQueryKind,
        SpatialQueryRequest, StreamConfig, WorldBuildRequest,
    };
    use vectis_spatial::PhysicsWorld;
    use vectis_streaming::io::LoadedChunk;
    use vectis_streaming::physics::{
        BodyInputCommand, CollisionPrefetchConfig, PhysicsStepInput, PhysicsStepper,
        PhysicsStreamCoordinator,
    };
    use vectis_streaming::simulation::{Dispatch, Simulation};

    fn unique_dir(tag: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "vectis_v03_jolt_{tag}_{}_{stamp}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_session_input(
        build_dir: PathBuf,
        world_revision: String,
        snapshot_root: PathBuf,
        target_tick: u64,
        physics: PhysicsConfig,
        views: Vec<CaptureViewRequest>,
    ) -> ReplayInput {
        ReplayInput {
            session: SessionRunRequest {
                build_dir,
                world_revision: Some(world_revision),
                snapshot_root,
                mode: RunMode::Replay,
                seed: 42,
                target_tick,
                weather: Default::default(),
                rendering: Default::default(),
                physics,
                load_chunks: None,
                allow_backfill: false,
                adapter: AdapterSelection::Warp,
                enable_debug_layer: false,
                enable_gbv: false,
                shader_dir: None,
                views,
                spatial_query: None,
                hold_before_publish_ready_file: None,
                hold_before_publish_ms: 0,
            },
            stream: None,
            retention_secs: None,
        }
    }

    fn side_camera(center_x: f64, center_y: f64, center_z: f64) -> OrthoCamera {
        OrthoCamera {
            position: DVec3::new(center_x, center_y, center_z + 10.0),
            forward: Vec3::new(0.0, 0.0, -1.0),
            up: Vec3::new(0.0, 1.0, 0.0),
            ortho_width: 6.0,
            ortho_height: 6.0,
            near_plane: 0.1,
            far_plane: 40.0,
        }
    }

    #[test]
    fn m12_real_jolt_box_drop_3x_determinism_raycast_pick_and_provenance() {
        let root = unique_dir("m12_box");
        let build_dir = root.join("build");
        let snap_root = root.join("snapshots");
        let world_file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/physics_box/world.vworld");
        let built = vectis_baker::build_world(&WorldBuildRequest {
            world_file,
            build_dir: build_dir.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .expect("bake physics_box");

        let jolt_cfg = PhysicsConfig {
            enabled: true,
            backend: PhysicsBackendKind::Jolt,
            ..Default::default()
        };

        // 1. Physics OFF keeps exact V0.2 behavior & deterministic V1 logic hash.
        let off_a = execute_session_run(
            "m12-off-a",
            &make_session_input(
                build_dir.clone(),
                built.world_revision.clone(),
                snap_root.clone(),
                180,
                PhysicsConfig::default(),
                Vec::new(),
            ),
            None,
            None,
        )
        .expect("physics off run A");
        let off_b = execute_session_run(
            "m12-off-b",
            &make_session_input(
                build_dir.clone(),
                built.world_revision.clone(),
                snap_root.clone(),
                180,
                PhysicsConfig::default(),
                Vec::new(),
            ),
            None,
            None,
        )
        .expect("physics off run B");
        assert_eq!(off_a.snapshot.logic_hash, off_b.snapshot.logic_hash);
        assert!(off_a.snapshot.timings_ms.physics_backend.is_none());
        assert!(off_a.snapshot.timings_ms.entity_physics.is_empty());

        // 2. Invalid physics config rejected with INVALID_PHYSICS_PARAMS.
        let bad_cfg = PhysicsConfig {
            enabled: true,
            backend: PhysicsBackendKind::Disabled,
            ..Default::default()
        };
        let err = execute_session_run(
            "m12-bad",
            &make_session_input(
                build_dir.clone(),
                built.world_revision.clone(),
                snap_root.clone(),
                10,
                bad_cfg,
                Vec::new(),
            ),
            None,
            None,
        )
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidPhysicsParams);

        // 3. Real Jolt runs at ticks 0, 15, and 180 with side MRT views (WARP).
        let cam = side_camera(32.0, 1.5, 32.0);
        let side_view = CaptureViewRequest {
            name: "side".to_string(),
            width: 128,
            height: 128,
            camera: cam,
            channels: vec![DiagnosticChannel::Rgb, DiagnosticChannel::EntityId],
        };

        let mut snaps_by_tick = BTreeMap::new();
        for tick in [0u64, 15, 180] {
            let mut hashes = Vec::new();
            let mut first_snap = None;
            for rep in 0..3 {
                let views = if rep == 0 {
                    vec![side_view.clone()]
                } else {
                    Vec::new()
                };
                let report = execute_session_run(
                    &format!("m12-t{tick}-r{rep}"),
                    &make_session_input(
                        build_dir.clone(),
                        built.world_revision.clone(),
                        snap_root.clone(),
                        tick,
                        jolt_cfg.clone(),
                        views,
                    ),
                    None,
                    None,
                )
                .expect("real jolt run");
                let snap =
                    vectis_supervisor::load_snapshot(&snap_root, &report.snapshot.snapshot_id)
                        .expect("load frozen snapshot");
                hashes.push(snap.logic_hash.clone());
                if let Some(ref base) = first_snap {
                    let base: &SnapshotManifest = base;
                    assert_eq!(
                        snap.entities, base.entities,
                        "3x determinism entity diff at tick {tick} repeat {rep}"
                    );
                    assert_eq!(
                        snap.timings_ms.entity_physics, base.timings_ms.entity_physics,
                        "3x determinism physics state diff at tick {tick} repeat {rep}"
                    );
                    assert_eq!(
                        snap.timings_ms.physics_contacts, base.timings_ms.physics_contacts,
                        "3x determinism contacts diff at tick {tick} repeat {rep}"
                    );
                } else {
                    first_snap = Some(snap);
                }
            }
            assert_eq!(hashes[0], hashes[1], "tick {tick}: run 0 vs 1 logic_hash");
            assert_eq!(hashes[0], hashes[2], "tick {tick}: run 0 vs 2 logic_hash");
            snaps_by_tick.insert(tick, first_snap.unwrap());
        }

        // Step-by-step 1..=180 3x determinism trace directly via JoltSpatialPhysicsWorld.
        let run_step_trace = || -> Vec<(u64, DVec3, DVec3)> {
            let mut w = physics_runtime::JoltSpatialPhysicsWorld::new(&jolt_cfg).unwrap();
            PhysicsWorld::create_body(
                &mut w,
                &vectis_spatial::PhysicsBodyDesc {
                    entity_id: "falling_box".into(),
                    position: DVec3::new(32.0, 2.5, 32.0),
                    rotation: Quat::IDENTITY,
                    half_extents: DVec3::new(0.5, 0.5, 0.5),
                    spec: EntityPhysicsSpec {
                        body_kind: PhysicsBodyKind::Dynamic,
                        mass: Some(10.0),
                        restitution: 0.0,
                        friction: 0.6,
                        lock_rotation: true,
                        ..Default::default()
                    },
                    home_chunk: Some(ChunkCoord::new(0, 0)),
                },
            )
            .unwrap();
            PhysicsWorld::create_body(
                &mut w,
                &vectis_spatial::PhysicsBodyDesc {
                    entity_id: "static_floor".into(),
                    position: DVec3::new(32.0, -0.5, 32.0),
                    rotation: Quat::IDENTITY,
                    half_extents: DVec3::new(16.0, 0.5, 16.0),
                    spec: EntityPhysicsSpec {
                        body_kind: PhysicsBodyKind::Static,
                        restitution: 0.0,
                        friction: 0.6,
                        ..Default::default()
                    },
                    home_chunk: Some(ChunkCoord::new(0, 0)),
                },
            )
            .unwrap();
            let mut trace = Vec::with_capacity(180);
            for step in 1..=180u64 {
                PhysicsWorld::step_fixed(&mut w, 1.0 / 60.0).unwrap();
                let states = w.export_body_states();
                let bx = states
                    .iter()
                    .find(|s| s.entity_id == "falling_box")
                    .unwrap();
                trace.push((step, bx.transform.position, bx.state.linear_velocity));
            }
            PhysicsWorld::release(&mut w);
            trace
        };
        let trace0 = run_step_trace();
        let trace1 = run_step_trace();
        let trace2 = run_step_trace();
        let first_diff = trace0
            .iter()
            .zip(&trace1)
            .zip(&trace2)
            .find(|((a, b), c)| a != b || a != c);
        assert!(
            first_diff.is_none(),
            "3x step-by-step determinism mismatch: {first_diff:?}"
        );

        // Plan M12: LAST 30 steps (151..=180) bottom error <= 1 cm and |vy| <= 0.01 m/s.
        // Box half-height is 0.5 m, so bottom = pos.y - 0.5 and the floor top is y = 0.
        assert_eq!(trace0.len(), 180);
        let mut worst_bottom_err_last30 = 0.0_f64;
        let mut worst_vy_last30 = 0.0_f64;
        for &(step, pos, vel) in &trace0[150..180] {
            let bottom_err = (pos.y - 0.5).abs();
            let vy = vel.y.abs();
            assert!(
                bottom_err <= 0.01,
                "step {step}: bottom error {bottom_err:.6} m > 0.01 m (pos.y={:.6})",
                pos.y
            );
            assert!(vy <= 0.01, "step {step}: |vy| {vy:.6} m/s > 0.01 m/s");
            worst_bottom_err_last30 = worst_bottom_err_last30.max(bottom_err);
            worst_vy_last30 = worst_vy_last30.max(vy);
        }
        assert_eq!(trace0[150].0, 151);
        assert_eq!(trace0[179].0, 180);

        let s0 = &snaps_by_tick[&0];
        let s15 = &snaps_by_tick[&15];
        let s180 = &snaps_by_tick[&180];

        let box0 = s0
            .entities
            .iter()
            .find(|e| e.entity_id == "falling_box")
            .unwrap();
        let box15 = s15
            .entities
            .iter()
            .find(|e| e.entity_id == "falling_box")
            .unwrap();
        let box180 = s180
            .entities
            .iter()
            .find(|e| e.entity_id == "falling_box")
            .unwrap();

        assert!((box0.position.y - 2.5).abs() < 1e-9);
        assert!(
            box15.position.y < 2.4 && box15.position.y > 1.5,
            "expected mid-air box at tick 15, got y={}",
            box15.position.y
        );
        let bottom_err_180 = box180.aabb.min.y.abs();
        let st180 = s180.entity_physics_state("falling_box").unwrap();
        assert!(
            bottom_err_180 <= 0.01,
            "tick 180 bottom error {bottom_err_180:.6} m > 0.01 m"
        );
        assert!(
            st180.linear_velocity.y.abs() <= 0.01,
            "tick 180 |vy| {} > 0.01 m/s",
            st180.linear_velocity.y.abs()
        );
        assert!(st180.grounded, "tick 180 box must be grounded");
        assert!(
            st180.contacts.contains(&"static_floor".to_string()),
            "tick 180 box contacts must include static_floor: {:?}",
            st180.contacts
        );
        assert!(
            !s180.has_non_identity_rotations(),
            "locked_rotation box must remain identity rotation"
        );

        // Downward spatial raycast at tick 15 vs tick 180 hits SAME EntityId at DIFFERENT heights.
        let down_ray = SpatialQueryKind::Raycast {
            origin: DVec3::new(32.0, 10.0, 32.0),
            direction: DVec3::new(0.0, -1.0, 0.0),
            max_distance: 20.0,
        };
        let q15 = vectis_supervisor::query_snapshot_spatial(&SpatialQueryRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: s15.snapshot_id.clone(),
            query: down_ray.clone(),
        })
        .unwrap();
        let q180 = vectis_supervisor::query_snapshot_spatial(&SpatialQueryRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: s180.snapshot_id.clone(),
            query: down_ray,
        })
        .unwrap();
        assert_eq!(q15.hits[0].entity_a, "falling_box");
        assert_eq!(q180.hits[0].entity_a, "falling_box");
        assert!(
            q180.hits[0].ray_distance.unwrap() > q15.hits[0].ray_distance.unwrap() + 1.0,
            "tick 180 hit distance {:?} should exceed tick 15 {:?} by > 1.0 m",
            q180.hits[0].ray_distance,
            q15.hits[0].ray_distance
        );

        // DX12 side-view pixel pick at tick 15 vs tick 180 hits SAME EntityId at DIFFERENT rows!
        let (px15, py15, _) = cam.project_world_to_pixel(box15.position, 128, 128);
        let (px180, py180, _) = cam.project_world_to_pixel(box180.position, 128, 128);
        assert!(
            py180 > py15 + 20,
            "box should fall >20 pixels lower between tick 15 (py={py15}) and tick 180 (py={py180})"
        );
        let pick15 = vectis_supervisor::pick_snapshot(&vectis_protocol::PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: s15.snapshot_id.clone(),
            view_id: s15.views[0].view_id.clone(),
            x: px15 as u32,
            y: py15 as u32,
            field_path: Some("physics.restitution".to_string()),
        })
        .unwrap();
        assert_eq!(pick15.entity_id.as_deref(), Some("falling_box"));
        assert_eq!(pick15.effective_value, Some(serde_json::json!(0.0)));
        assert_eq!(pick15.provenance.as_ref().unwrap().layer, "base_physics");

        let pick180 = vectis_supervisor::pick_snapshot(&vectis_protocol::PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: s180.snapshot_id.clone(),
            view_id: s180.views[0].view_id.clone(),
            x: px180 as u32,
            y: py180 as u32,
            field_path: Some("position.y".to_string()),
        })
        .unwrap();
        assert_eq!(pick180.entity_id.as_deref(), Some("falling_box"));
        assert!((pick180.effective_value.unwrap().as_f64().unwrap() - 0.5).abs() <= 0.01);
        assert_eq!(pick180.provenance.as_ref().unwrap().layer, "base_physics");

        // Old tick-15 pixel now misses falling_box at tick 180!
        let pick180_at_old_px = vectis_supervisor::pick_snapshot(&vectis_protocol::PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: s180.snapshot_id.clone(),
            view_id: s180.views[0].view_id.clone(),
            x: px15 as u32,
            y: py15 as u32,
            field_path: None,
        })
        .unwrap();
        assert_ne!(
            pick180_at_old_px.entity_id.as_deref(),
            Some("falling_box"),
            "box should no longer occupy tick 15 screen pixel at tick 180"
        );

        // Inspect verifies independent runtime state, initial authored params, and provenance.
        let inspected = vectis_supervisor::inspect_snapshot(&InspectRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: s180.snapshot_id.clone(),
            entity_id: Some("falling_box".to_string()),
            chunk: None,
            include_world_globals: false,
        })
        .unwrap();
        let ent = &inspected.entities[0];
        assert_eq!(ent.initial_params.as_ref().unwrap().position.y, 2.5);
        assert!(ent.physics_state.as_ref().unwrap().grounded);
        assert!(ent
            .fields
            .iter()
            .find(|f| f.field_path == "physics.mass")
            .unwrap()
            .provenance
            .as_ref()
            .unwrap()
            .file
            .ends_with("base_physics.vlayer"));

        eprintln!(
            "[V03_M12_E2E] tick0_y={:.4} tick15_y={:.4} tick180_y={:.4} bottom_err={:.3e}m |vy|={:.3e}m/s last30_worst_bottom_err={:.3e}m last30_worst_|vy|={:.3e}m/s py15={} py180={} 3x_diffs=0",
            box0.position.y,
            box15.position.y,
            box180.position.y,
            bottom_err_180,
            st180.linear_velocity.y.abs(),
            worst_bottom_err_last30,
            worst_vy_last30,
            py15,
            py180
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn m13_real_jolt_physics_ramp_tumble_obb_wireframe_and_mrt() {
        let root = unique_dir("m13_ramp");
        let build_dir = root.join("build");
        let snap_root = root.join("snapshots");
        let world_file = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/physics_ramp/world.vworld");
        let built = vectis_baker::build_world(&WorldBuildRequest {
            world_file,
            build_dir: build_dir.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .expect("bake physics_ramp");

        let jolt_cfg = PhysicsConfig {
            enabled: true,
            backend: PhysicsBackendKind::Jolt,
            ..Default::default()
        };
        let view = CaptureViewRequest {
            name: "ramp_diag".to_string(),
            width: 128,
            height: 128,
            camera: OrthoCamera::top_down(34.0, 20.0, 32.0, 28.0, 28.0, 0.1, 60.0),
            channels: vec![
                DiagnosticChannel::Rgb,
                DiagnosticChannel::EntityId,
                DiagnosticChannel::Depth,
                DiagnosticChannel::Normal,
                DiagnosticChannel::WireframeBounds,
            ],
        };

        let rep = execute_session_run(
            "m13-ramp-t90",
            &make_session_input(
                build_dir,
                built.world_revision,
                snap_root.clone(),
                90,
                jolt_cfg,
                vec![view],
            ),
            None,
            None,
        )
        .expect("run physics_ramp with real Jolt");

        let snap = vectis_supervisor::load_snapshot(&snap_root, &rep.snapshot.snapshot_id).unwrap();
        assert!(snap.debug_layer_messages.is_empty());
        assert_eq!(snap.views.len(), 1);
        for ch in [
            DiagnosticChannel::Rgb,
            DiagnosticChannel::EntityId,
            DiagnosticChannel::Depth,
            DiagnosticChannel::Normal,
            DiagnosticChannel::WireframeBounds,
        ] {
            let p = snap.views[0]
                .channels
                .get(&ch)
                .unwrap_or_else(|| panic!("missing channel {ch:?}"));
            assert!(p.is_file(), "channel file missing: {}", p.display());
        }

        let box_rec = snap
            .entities
            .iter()
            .find(|e| e.entity_id == "tumbling_box")
            .unwrap();
        let box_st = snap.entity_physics_state("tumbling_box").unwrap();
        let box_init = snap.entity_initial_params("tumbling_box").unwrap();
        let box_rot = snap.entity_rotation("tumbling_box");

        assert!(
            box_rec.position.y < box_init.position.y - 1.0,
            "tumbling_box should descend ramp: init_y={} cur_y={}",
            box_init.position.y,
            box_rec.position.y
        );
        assert!(
            box_rec.position.z > box_init.position.z + 0.3,
            "tumbling_box should travel downslope along +Z: init_z={} cur_z={}",
            box_init.position.z,
            box_rec.position.z
        );
        assert!(
            !vectis_protocol::is_identity_rotation(&box_rot),
            "tumbling_box must have non-identity rotation: {box_rot:?}"
        );
        assert_ne!(
            box_rot, box_init.rotation,
            "tumbling_box must rotate during ramp descent"
        );
        assert!(
            box_st.angular_velocity.length() > 0.01 || box_st.linear_velocity.length() > 0.1,
            "tumbling_box must have dynamic velocity: lin={:?} ang={:?}",
            box_st.linear_velocity,
            box_st.angular_velocity
        );

        // Outer-AABB corner of 45 deg rotated_marker MUST NOT false-hit via spatial query.
        let marker_corner = vectis_supervisor::query_snapshot_spatial(&SpatialQueryRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: snap.snapshot_id.clone(),
            query: SpatialQueryKind::Raycast {
                origin: DVec3::new(45.2, 5.0, 33.2),
                direction: DVec3::new(0.0, -1.0, 0.0),
                max_distance: 4.9,
            },
        })
        .unwrap();
        assert!(
            !marker_corner
                .hits
                .iter()
                .any(|h| h.entity_a == "rotated_marker"),
            "outer-AABB corner ray must not false-hit rotated_marker: {:?}",
            marker_corner.hits
        );

        // Outer-AABB corner of the live tumbled `tumbling_box` MUST NOT false-hit either!
        let box_obb = Obb64::new(
            box_rec.position,
            box_rec.half_extents,
            Quat::from_xyzw(box_rot).normalize(),
        );
        let box_aabb = box_obb.world_aabb();
        let aabb_corners = [
            DVec3::new(
                box_aabb.min.x + 0.02,
                box_aabb.max.y + 5.0,
                box_aabb.min.z + 0.02,
            ),
            DVec3::new(
                box_aabb.max.x - 0.02,
                box_aabb.max.y + 5.0,
                box_aabb.min.z + 0.02,
            ),
            DVec3::new(
                box_aabb.min.x + 0.02,
                box_aabb.max.y + 5.0,
                box_aabb.max.z - 0.02,
            ),
            DVec3::new(
                box_aabb.max.x - 0.02,
                box_aabb.max.y + 5.0,
                box_aabb.max.z - 0.02,
            ),
        ];
        let mut tested_outside_corner = false;
        for origin in aabb_corners {
            if box_obb
                .intersect_ray(origin, DVec3::new(0.0, -1.0, 0.0), 20.0)
                .is_none()
            {
                tested_outside_corner = true;
                let q = vectis_supervisor::query_snapshot_spatial(&SpatialQueryRequest {
                    snapshot_root: snap_root.clone(),
                    snapshot_id: snap.snapshot_id.clone(),
                    query: SpatialQueryKind::Raycast {
                        origin,
                        direction: DVec3::new(0.0, -1.0, 0.0),
                        max_distance: 20.0,
                    },
                })
                .unwrap();
                assert!(
                    !q.hits.iter().any(|h| h.entity_a == "tumbling_box"),
                    "ray through rotated tumbling_box outer-AABB corner must not false-hit: {:?}",
                    q.hits
                );
            }
        }
        assert!(
            tested_outside_corner,
            "rotated tumbling_box should have at least one outer-AABB corner outside its OBB"
        );

        eprintln!(
            "[V03_M13_E2E] tumbling_box pos=({:.3},{:.3},{:.3}) rot={:?} lin_v={:.3}m/s ang_v={:.3}rad/s",
            box_rec.position.x,
            box_rec.position.y,
            box_rec.position.z,
            box_rot,
            box_st.linear_velocity.length(),
            box_st.angular_velocity.length()
        );

        let _ = fs::remove_dir_all(&root);
    }

    fn make_floor_loaded_chunk(
        chunk: ChunkCoord,
        chunk_size: f64,
        rover_pos: Option<DVec3>,
    ) -> LoadedChunk {
        let min_x = f64::from(chunk.x) * chunk_size;
        let min_z = f64::from(chunk.z) * chunk_size;
        let floor_id = format!("floor_{}_{}", chunk.x, chunk.z);
        let floor_pos = DVec3::new(min_x + chunk_size * 0.5, -0.5, min_z + chunk_size * 0.5);
        let floor_half = DVec3::new(chunk_size * 0.5, 0.5, chunk_size * 0.5);
        let floor_aabb = Aabb64::from_center_half_extents(floor_pos, floor_half);

        let mut entities = vec![SnapshotEntityRecord {
            entity_id: floor_id.clone(),
            home_chunk: chunk,
            intersected_chunks: vec![chunk],
            asset: "builtin:box".into(),
            mesh_hash: "floor_mesh".into(),
            position: floor_pos,
            half_extents: floor_half,
            color: [0.4, 0.4, 0.4],
            aabb: floor_aabb,
        }];
        let mut physics_specs = BTreeMap::new();
        let floor_spec = EntityPhysicsSpec {
            body_kind: PhysicsBodyKind::Static,
            restitution: 0.0,
            friction: 0.5,
            ..Default::default()
        };
        physics_specs.insert(floor_id.clone(), floor_spec.clone());
        let mut initial_params = BTreeMap::new();
        initial_params.insert(
            floor_id,
            EntityInitialParams {
                position: floor_pos,
                rotation: vectis_protocol::IDENTITY_ROTATION_XYZW,
                half_extents: floor_half,
                physics: Some(floor_spec),
            },
        );

        if let Some(pos) = rover_pos {
            let half = DVec3::new(0.5, 0.5, 0.5);
            let aabb = Aabb64::from_center_half_extents(pos, half);
            let spec = EntityPhysicsSpec {
                body_kind: PhysicsBodyKind::Dynamic,
                mass: Some(10.0),
                restitution: 0.0,
                friction: 0.0,
                linear_damping: 0.0,
                angular_damping: 0.0,
                lock_rotation: true,
                ..Default::default()
            };
            entities.push(SnapshotEntityRecord {
                entity_id: "rover".into(),
                home_chunk: chunk,
                intersected_chunks: vec![chunk],
                asset: "builtin:box".into(),
                mesh_hash: "rover_mesh".into(),
                position: pos,
                half_extents: half,
                color: [0.9, 0.3, 0.2],
                aabb,
            });
            physics_specs.insert("rover".into(), spec.clone());
            initial_params.insert(
                "rover".into(),
                EntityInitialParams {
                    position: pos,
                    rotation: vectis_protocol::IDENTITY_ROTATION_XYZW,
                    half_extents: half,
                    physics: Some(spec),
                },
            );
        }

        LoadedChunk {
            chunk,
            entities,
            rotations: BTreeMap::new(),
            physics_specs,
            initial_params,
            instance_bytes: 0,
            binding_digest: [0u8; 32],
            resources: BTreeMap::new(),
        }
    }

    #[test]
    fn m14_real_jolt_streaming_100_round_trips_world_f64_vs_local_origin_and_stall() {
        let chunk_size = 256.0;
        let dt = 1.0 / 60.0;

        // A. REAL JoltPhysicsWorld across X=-256, X=0, X=+256: 100 round-trips (200 crossings)!
        let chunks = [
            ChunkCoord::new(-2, 0),
            ChunkCoord::new(-1, 0),
            ChunkCoord::new(0, 0),
            ChunkCoord::new(1, 0),
        ];
        let known: BTreeSet<ChunkCoord> = chunks.into_iter().collect();
        let jolt_f64 = PhysicsConfig {
            enabled: true,
            backend: PhysicsBackendKind::Jolt,
            large_world_mode: PhysicsWorldSpaceMode::WorldF64,
            ..Default::default()
        };

        for (label, start_x, left_chunk, right_chunk) in [
            ("X=0", -1.5, ChunkCoord::new(-1, 0), ChunkCoord::new(0, 0)),
            (
                "X=+256",
                254.5,
                ChunkCoord::new(0, 0),
                ChunkCoord::new(1, 0),
            ),
            (
                "X=-256",
                -257.5,
                ChunkCoord::new(-2, 0),
                ChunkCoord::new(-1, 0),
            ),
        ] {
            let mut jolt = physics_runtime::JoltSpatialPhysicsWorld::new(&jolt_f64).unwrap();
            let mut coord = PhysicsStreamCoordinator::new(
                chunk_size,
                known.clone(),
                CollisionPrefetchConfig::default(),
            );
            for &c in &chunks {
                let rover = (c == left_chunk).then(|| DVec3::new(start_x, 0.5, 32.0));
                coord
                    .commit_collision_chunk(
                        &mut jolt,
                        &make_floor_loaded_chunk(c, chunk_size, rover),
                    )
                    .unwrap();
            }
            coord.set_body_constrained("rover", true);

            let mut tick = 0u64;
            for _trip in 0..100 {
                for vx in [6.0_f64, -6.0_f64] {
                    for _ in 0..30 {
                        tick += 1;
                        let mut commands = BTreeMap::new();
                        commands.insert(
                            "rover".to_string(),
                            BodyInputCommand {
                                target_velocity: Some(DVec3::new(vx, 0.0, 0.0)),
                                ..Default::default()
                            },
                        );
                        let outcome = coord
                            .step_tick(&mut jolt, tick, dt, &PhysicsStepInput { tick, commands })
                            .unwrap();
                        assert!(!outcome.stalled, "{label}: unexpected stall at tick {tick}");
                        let body = &coord.dynamic_bodies()["rover"];
                        assert!(
                            body.pose.aabb.min.y >= -0.01,
                            "{label}: Jolt floor tunneling at tick {tick}: min.y={}",
                            body.pose.aabb.min.y
                        );
                        assert!(
                            body.owner_chunk == left_chunk || body.owner_chunk == right_chunk,
                            "{label}: unexpected chunk {:?}",
                            body.owner_chunk
                        );
                    }
                }
            }
            let rover = &coord.dynamic_bodies()["rover"];
            assert_eq!(
                rover.migration_count, 200,
                "{label}: expected 200 crossings"
            );
            assert_eq!(
                jolt.create_counts.get("rover").copied(),
                Some(1),
                "{label}: real Jolt body must NEVER be recreated"
            );
            assert_eq!(
                jolt.remove_counts.get("rover").copied().unwrap_or(0),
                0,
                "{label}: real Jolt body must NEVER be removed during crossing"
            );
            PhysicsStepper::release(&mut jolt);
        }

        // B. Near (0), Negative (-1024 m), and Far (51.2 km) comparison: WorldF64 vs LocalOrigin!
        let run_origin_probe = |origin_chunk_x: i32, mode: PhysicsWorldSpaceMode| {
            let base_x = f64::from(origin_chunk_x) * chunk_size;
            let c0 = ChunkCoord::new(origin_chunk_x, 0);
            let c1 = ChunkCoord::new(origin_chunk_x + 1, 0);
            let known_pair = BTreeSet::from([c0, c1]);
            let cfg = PhysicsConfig {
                enabled: true,
                backend: PhysicsBackendKind::Jolt,
                large_world_mode: mode,
                ..Default::default()
            };
            let mut jolt = physics_runtime::JoltSpatialPhysicsWorld::new(&cfg).unwrap();
            let mut coord = PhysicsStreamCoordinator::new(
                chunk_size,
                known_pair,
                CollisionPrefetchConfig::default(),
            );
            coord
                .commit_collision_chunk(
                    &mut jolt,
                    &make_floor_loaded_chunk(
                        c0,
                        chunk_size,
                        Some(DVec3::new(base_x + 254.0, 2.5, 32.0)),
                    ),
                )
                .unwrap();
            coord
                .commit_collision_chunk(&mut jolt, &make_floor_loaded_chunk(c1, chunk_size, None))
                .unwrap();

            for tick in 1..=180u64 {
                let mut commands = BTreeMap::new();
                commands.insert(
                    "rover".to_string(),
                    BodyInputCommand {
                        target_velocity: Some(DVec3::new(3.0, 0.0, 0.0)),
                        ..Default::default()
                    },
                );
                coord
                    .step_tick(&mut jolt, tick, dt, &PhysicsStepInput { tick, commands })
                    .unwrap();
            }
            let body = &coord.dynamic_bodies()["rover"];
            let rel_pos = DVec3::new(
                body.pose.position.x - base_x,
                body.pose.position.y,
                body.pose.position.z,
            );
            let vel = body.pose.state.linear_velocity;
            let grounded = body.pose.state.grounded;
            let contacts = body.pose.state.contacts.len();
            let origin_used = jolt.world_origin();
            PhysicsStepper::release(&mut jolt);
            (rel_pos, vel, grounded, contacts, origin_used)
        };

        let (near_p, near_v, near_g, near_c, _) =
            run_origin_probe(0, PhysicsWorldSpaceMode::WorldF64);
        let (neg_p, neg_v, neg_g, neg_c, _) = run_origin_probe(-4, PhysicsWorldSpaceMode::WorldF64);
        let (far_f64_p, far_f64_v, far_f64_g, far_f64_c, _) =
            run_origin_probe(200, PhysicsWorldSpaceMode::WorldF64);
        let (far_loc_p, far_loc_v, far_loc_g, far_loc_c, loc_origin) =
            run_origin_probe(200, PhysicsWorldSpaceMode::LocalOrigin);

        let neg_pos_dev = (neg_p.x - near_p.x)
            .abs()
            .max((neg_p.y - near_p.y).abs())
            .max((neg_p.z - near_p.z).abs());
        let far_f64_pos_dev = (far_f64_p.x - near_p.x)
            .abs()
            .max((far_f64_p.y - near_p.y).abs())
            .max((far_f64_p.z - near_p.z).abs());
        let far_loc_pos_dev = (far_loc_p.x - near_p.x)
            .abs()
            .max((far_loc_p.y - near_p.y).abs())
            .max((far_loc_p.z - near_p.z).abs());
        let far_f64_vs_loc_pos_dev = (far_f64_p.x - far_loc_p.x)
            .abs()
            .max((far_f64_p.y - far_loc_p.y).abs())
            .max((far_f64_p.z - far_loc_p.z).abs());
        let far_f64_vs_loc_vel_dev = (far_f64_v.x - far_loc_v.x)
            .abs()
            .max((far_f64_v.y - far_loc_v.y).abs())
            .max((far_f64_v.z - far_loc_v.z).abs());

        eprintln!(
            "[V03_M14_LARGE_WORLD] neg_pos_dev={:.3e}m far51km_f64_dev={:.3e}m far51km_local_dev={:.3e}m f64_vs_local_pos={:.3e}m f64_vs_local_vel={:.3e}m/s local_origin={:?} contacts=(near:{},neg:{},f64:{},loc:{})",
            neg_pos_dev,
            far_f64_pos_dev,
            far_loc_pos_dev,
            far_f64_vs_loc_pos_dev,
            far_f64_vs_loc_vel_dev,
            loc_origin,
            near_c,
            neg_c,
            far_f64_c,
            far_loc_c
        );
        assert!(near_g && neg_g && far_f64_g && far_loc_g);
        assert!(
            neg_pos_dev < 1e-3,
            "negative-coord drift too large: {neg_pos_dev}"
        );
        assert!(
            far_f64_pos_dev < 1e-3,
            "far 51.2 km WorldF64 drift too large: {far_f64_pos_dev}"
        );
        assert!(
            far_loc_pos_dev < 1e-3,
            "far 51.2 km LocalOrigin drift too large: {far_loc_pos_dev}"
        );
        assert!(
            loc_origin[0] > 50_000.0,
            "LocalOrigin should shift near 51.2 km"
        );
        assert!((neg_v.y - near_v.y).abs() < 1e-3);

        // C. Deliberate delayed adjacent chunk stalls safely and resumes cleanly with real Jolt
        //    plus end-to-end `Simulation::execute_with_physics` verification!
        let c0 = ChunkCoord::new(0, 0);
        let c1 = ChunkCoord::new(1, 0);
        let mut stall_jolt = physics_runtime::JoltSpatialPhysicsWorld::new(&jolt_f64).unwrap();
        let mut stall_coord = PhysicsStreamCoordinator::new(
            chunk_size,
            BTreeSet::from([c0, c1]),
            CollisionPrefetchConfig::default(),
        );
        stall_coord
            .commit_collision_chunk(
                &mut stall_jolt,
                &make_floor_loaded_chunk(c0, chunk_size, Some(DVec3::new(254.0, 0.5, 32.0))),
            )
            .unwrap();

        let mut stalled_ticks = 0u64;
        let mut stall_pos = DVec3::ZERO;
        for tick in 1..=35u64 {
            let mut commands = BTreeMap::new();
            commands.insert(
                "rover".to_string(),
                BodyInputCommand {
                    target_velocity: Some(DVec3::new(8.0, 0.0, 0.0)),
                    ..Default::default()
                },
            );
            let outcome = stall_coord
                .step_tick(
                    &mut stall_jolt,
                    tick,
                    dt,
                    &PhysicsStepInput { tick, commands },
                )
                .unwrap();
            if outcome.stalled {
                stalled_ticks += 1;
                assert_eq!(outcome.missing_chunks, vec![c1]);
                let p = stall_coord.dynamic_bodies()["rover"].pose.position;
                if stalled_ticks == 1 {
                    stall_pos = p;
                } else {
                    assert_eq!(
                        p, stall_pos,
                        "stalled Jolt body must freeze without tunneling"
                    );
                }
            }
        }
        assert!(
            stalled_ticks >= 5,
            "expected real Jolt stall before c1 arrives"
        );

        // Commit delayed chunk (1,0) and resume stepping -> rover crosses cleanly into (1,0)!
        stall_coord
            .commit_collision_chunk(
                &mut stall_jolt,
                &make_floor_loaded_chunk(c1, chunk_size, None),
            )
            .unwrap();
        for tick in 36..=95u64 {
            let mut commands = BTreeMap::new();
            commands.insert(
                "rover".to_string(),
                BodyInputCommand {
                    target_velocity: Some(DVec3::new(8.0, 0.0, 0.0)),
                    ..Default::default()
                },
            );
            let outcome = stall_coord
                .step_tick(
                    &mut stall_jolt,
                    tick,
                    dt,
                    &PhysicsStepInput { tick, commands },
                )
                .unwrap();
            assert!(!outcome.stalled);
            assert!(stall_coord.dynamic_bodies()["rover"].pose.aabb.min.y >= -0.01);
        }
        let resumed = &stall_coord.dynamic_bodies()["rover"];
        assert_eq!(resumed.owner_chunk, c1);
        assert!(resumed.pose.position.x > 258.0);
        assert_eq!(stall_jolt.create_counts.get("rover").copied(), Some(1));
        PhysicsStepper::release(&mut stall_jolt);

        // D. Full `Simulation::execute_with_physics` with real Jolt across baked 2-chunk world.
        let dir = unique_dir("m14_sim");
        let src = dir.join("src");
        let build = dir.join("build");
        fs::create_dir_all(src.join("layers")).unwrap();
        let world_file = src.join("world.vworld");
        fs::write(
            &world_file,
            r#"
schema_version 1
chunk_size 256.0
units "meters"
layers {
    layer "base" path="layers/base.vlayer"
}
"#,
        )
        .unwrap();
        fs::write(
            src.join("layers/base.vlayer"),
            r#"
schema_version 1
entity "floor_0" {
    asset "builtin:box"
    position x=128.0 y=-0.5 z=128.0
    half_extents x=128.0 y=0.5 z=128.0
    physics { body "static" restitution 0.0 friction 0.5 }
}
entity "floor_1" {
    asset "builtin:box"
    position x=384.0 y=-0.5 z=128.0
    half_extents x=128.0 y=0.5 z=128.0
    physics { body "static" restitution 0.0 friction 0.5 }
}
entity "rover" {
    asset "builtin:box"
    position x=254.0 y=0.5 z=128.0
    half_extents x=0.5 y=0.5 z=0.5
    physics { body "dynamic" mass 10.0 restitution 0.0 friction 0.0 lock_rotation #true }
}
"#,
        )
        .unwrap();
        let built = vectis_baker::build_world(&WorldBuildRequest {
            world_file,
            build_dir: build.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap();
        let manifest = load_world_manifest(&build, Some(&built.world_revision)).unwrap();
        let ticks = 60usize;
        let stream_cfg = StreamConfig {
            mode: RunMode::Replay,
            seed: 55,
            track: (0..ticks).map(|_| [256.0, 20.0, 128.0]).collect(),
            radius: 1,
            max_chunks: 4,
            cpu_budget: 16 << 20,
            gpu_budget: 0,
            timeout_ms: 5000,
        };
        let inputs: Vec<PhysicsStepInput> = (1..=ticks as u64)
            .map(|tick| {
                let mut commands = BTreeMap::new();
                commands.insert(
                    "rover".to_string(),
                    BodyInputCommand {
                        target_velocity: Some(DVec3::new(6.0, 0.0, 0.0)),
                        ..Default::default()
                    },
                );
                PhysicsStepInput { tick, commands }
            })
            .collect();
        let mut sim = Simulation::new(&build, &manifest, &stream_cfg, 2).unwrap();
        let mut jolt_sim = physics_runtime::JoltSpatialPhysicsWorld::new(&jolt_f64).unwrap();
        sim.execute_with_physics(
            &manifest,
            &stream_cfg,
            &jolt_f64,
            CollisionPrefetchConfig::default(),
            &mut jolt_sim,
            &inputs,
            Dispatch::ByDistance,
            None,
        )
        .unwrap();
        let frame = sim.physics_frame.as_ref().unwrap();
        let sim_rover = frame
            .entities
            .iter()
            .find(|e| e.entity_id == "rover")
            .unwrap();
        assert_eq!(sim_rover.home_chunk, ChunkCoord::new(1, 0));
        assert!(sim_rover.position.x > 259.0);
        assert_eq!(jolt_sim.create_counts.get("rover").copied(), Some(1));
        PhysicsStepper::release(&mut jolt_sim);

        let _ = fs::remove_dir_all(&dir);
    }
}
