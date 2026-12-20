//! M14 Cross-Chunk Physics Streaming verification tests:
//! - 100x round-trip across X=0 and X=±256 m without body recreation, duplication, tunneling, or state reset
//! - Near-origin vs negative vs far-from-origin (50 km) f64 trajectory parity
//! - Deliberate adjacent-chunk delay -> missing-collision-chunk stall -> commit -> resume
//! - Velocity + braking-distance + latency prefetching and IO-order / camera-movement invariance

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;

use vectis_baker::build_world;
use vectis_math::{Aabb64, ChunkCoord, DVec3, Obb64};
use vectis_protocol::{
    EntityInitialParams, EntityPhysicsSpec, PhysicsBackendInfo, PhysicsBackendKind,
    PhysicsBodyKind, PhysicsBodyState, PhysicsConfig, PhysicsContact, PhysicsDiagnostic,
    ProtocolError, RunMode, SnapshotEntityRecord, StreamConfig, WorldBuildRequest,
};
use vectis_streaming::io::LoadedChunk;
use vectis_streaming::physics::{
    BodyInputCommand, CollisionPrefetchConfig, CollisionPrefetcher, DynamicBodyPose,
    PhysicsStepInput, PhysicsStepper, PhysicsStreamCoordinator, StreamingBodyDesc,
};
use vectis_streaming::simulation::{Dispatch, Simulation};
use vectis_world::load_world_manifest;

/// Deterministic pure-Rust floor+box physics stepper for M14 cross-chunk contract testing.
/// Enforces real static floor support (zero tunneling when floor chunk is resident, falling
/// into void if floor chunk were missing) and tracks exact create/remove counts per EntityId.
struct TestRigidBodyStepper {
    gravity_y: f64,
    static_bodies: BTreeMap<String, StreamingBodyDesc>,
    dynamic_bodies: BTreeMap<String, (StreamingBodyDesc, PhysicsBodyState)>,
    contacts: Vec<PhysicsContact>,
    pub create_counts: BTreeMap<String, usize>,
    pub remove_counts: BTreeMap<String, usize>,
    pub step_count: u64,
}

impl TestRigidBodyStepper {
    fn new() -> Self {
        Self {
            gravity_y: -9.81,
            static_bodies: BTreeMap::new(),
            dynamic_bodies: BTreeMap::new(),
            contacts: Vec::new(),
            create_counts: BTreeMap::new(),
            remove_counts: BTreeMap::new(),
            step_count: 0,
        }
    }
}

impl PhysicsStepper for TestRigidBodyStepper {
    fn backend_info(&self) -> PhysicsBackendInfo {
        PhysicsBackendInfo {
            backend: PhysicsBackendKind::Jolt,
            backend_name: "m14-test-stepper".to_string(),
            backend_version: "1.0.0".to_string(),
            double_precision: true,
            deterministic_order: true,
            notes: None,
        }
    }

    fn create_body(&mut self, desc: &StreamingBodyDesc) -> Result<(), ProtocolError> {
        *self
            .create_counts
            .entry(desc.entity_id.clone())
            .or_insert(0) += 1;
        match desc.spec.body_kind {
            PhysicsBodyKind::Dynamic => {
                let st = PhysicsBodyState {
                    body_kind: PhysicsBodyKind::Dynamic,
                    linear_velocity: desc.spec.initial_linear_velocity.unwrap_or(DVec3::ZERO),
                    angular_velocity: desc.spec.initial_angular_velocity.unwrap_or(DVec3::ZERO),
                    sleeping: false,
                    grounded: false,
                    contacts: Vec::new(),
                };
                self.dynamic_bodies
                    .insert(desc.entity_id.clone(), (desc.clone(), st));
            }
            PhysicsBodyKind::Static | PhysicsBodyKind::Kinematic => {
                self.static_bodies
                    .insert(desc.entity_id.clone(), desc.clone());
            }
        }
        Ok(())
    }

    fn remove_body(&mut self, entity_id: &str) -> Result<bool, ProtocolError> {
        *self.remove_counts.entry(entity_id.to_string()).or_insert(0) += 1;
        let removed_s = self.static_bodies.remove(entity_id).is_some();
        let removed_d = self.dynamic_bodies.remove(entity_id).is_some();
        Ok(removed_s || removed_d)
    }

    fn apply_input(&mut self, input: &PhysicsStepInput) -> Result<(), ProtocolError> {
        for (entity_id, cmd) in &input.commands {
            if let Some((_, st)) = self.dynamic_bodies.get_mut(entity_id) {
                if let Some(tv) = cmd.target_velocity {
                    st.linear_velocity.x = tv.x;
                    st.linear_velocity.z = tv.z;
                }
                st.linear_velocity = st.linear_velocity + cmd.impulse;
            }
        }
        Ok(())
    }

    fn step_fixed(&mut self, dt_seconds: f64) -> Result<(), ProtocolError> {
        self.step_count += 1;
        self.contacts.clear();
        for (id, (desc, st)) in &mut self.dynamic_bodies {
            st.linear_velocity.y += self.gravity_y * dt_seconds;
            desc.position = desc.position + st.linear_velocity.scale(dt_seconds);
            st.grounded = false;
            st.contacts.clear();

            let mut aabb = Obb64::new(desc.position, desc.half_extents, desc.rotation).world_aabb();

            // Check horizontal + vertical contact with resident static floor colliders.
            for (sid, sdesc) in &self.static_bodies {
                let saabb =
                    Obb64::new(sdesc.position, sdesc.half_extents, sdesc.rotation).world_aabb();
                let horiz_overlap = aabb.max.x > saabb.min.x
                    && aabb.min.x < saabb.max.x
                    && aabb.max.z > saabb.min.z
                    && aabb.min.z < saabb.max.z;
                if horiz_overlap && aabb.min.y <= saabb.max.y && aabb.max.y > saabb.min.y {
                    let pen = saabb.max.y - aabb.min.y;
                    desc.position.y += pen;
                    if st.linear_velocity.y < 0.0 {
                        st.linear_velocity.y = 0.0;
                    }
                    st.grounded = true;
                    st.contacts.push(sid.clone());
                    aabb = Obb64::new(desc.position, desc.half_extents, desc.rotation).world_aabb();
                    self.contacts.push(PhysicsContact {
                        entity_a: id.clone(),
                        entity_b: sid.clone(),
                        point: DVec3::new(desc.position.x, saabb.max.y, desc.position.z),
                        normal: DVec3::UNIT_Y,
                        penetration_depth: pen,
                        normal_impulse: 0.0,
                    });
                }
            }
        }
        Ok(())
    }

    fn export_dynamic_poses(&self) -> Vec<DynamicBodyPose> {
        self.dynamic_bodies
            .iter()
            .map(|(id, (desc, st))| DynamicBodyPose {
                entity_id: id.clone(),
                position: desc.position,
                rotation: desc.rotation,
                aabb: Obb64::new(desc.position, desc.half_extents, desc.rotation).world_aabb(),
                state: st.clone(),
            })
            .collect()
    }

    fn export_contacts(&self) -> Vec<PhysicsContact> {
        self.contacts.clone()
    }

    fn release(&mut self) {
        self.static_bodies.clear();
        self.dynamic_bodies.clear();
        self.contacts.clear();
    }
}

fn make_floor_chunk(chunk: ChunkCoord, chunk_size: f64, rover: Option<DVec3>) -> LoadedChunk {
    let origin = chunk.origin(chunk_size);
    let floor_id = format!("floor_{}_{}", chunk.x, chunk.z);
    let floor_pos = DVec3::new(
        origin.x + 0.5 * chunk_size,
        -0.5,
        origin.z + 0.5 * chunk_size,
    );
    let floor_ext = DVec3::new(0.5 * chunk_size, 0.5, 0.5 * chunk_size);
    let floor_aabb = Aabb64::from_center_half_extents(floor_pos, floor_ext);
    let floor_spec = EntityPhysicsSpec {
        body_kind: PhysicsBodyKind::Static,
        restitution: 0.0,
        friction: 0.6,
        ..Default::default()
    };

    let mut entities = vec![SnapshotEntityRecord {
        entity_id: floor_id.clone(),
        home_chunk: chunk,
        intersected_chunks: vec![chunk],
        asset: "builtin:box".to_string(),
        mesh_hash: "box".to_string(),
        position: floor_pos,
        half_extents: floor_ext,
        color: [0.4, 0.4, 0.4],
        aabb: floor_aabb,
    }];
    let mut physics_specs = BTreeMap::from([(floor_id.clone(), floor_spec.clone())]);
    let mut initial_params = BTreeMap::from([(
        floor_id,
        EntityInitialParams {
            position: floor_pos,
            rotation: vectis_protocol::IDENTITY_ROTATION_XYZW,
            half_extents: floor_ext,
            physics: Some(floor_spec),
        },
    )]);

    if let Some(rpos) = rover {
        let rext = DVec3::new(0.5, 0.5, 0.5);
        let raabb = Aabb64::from_center_half_extents(rpos, rext);
        let rspec = EntityPhysicsSpec {
            body_kind: PhysicsBodyKind::Dynamic,
            mass: Some(10.0),
            restitution: 0.0,
            lock_rotation: true,
            ..Default::default()
        };
        entities.push(SnapshotEntityRecord {
            entity_id: "rover".to_string(),
            home_chunk: chunk,
            intersected_chunks: raabb.intersected_chunks(chunk_size),
            asset: "builtin:box".to_string(),
            mesh_hash: "box".to_string(),
            position: rpos,
            half_extents: rext,
            color: [0.9, 0.3, 0.1],
            aabb: raabb,
        });
        physics_specs.insert("rover".to_string(), rspec.clone());
        initial_params.insert(
            "rover".to_string(),
            EntityInitialParams {
                position: rpos,
                rotation: vectis_protocol::IDENTITY_ROTATION_XYZW,
                half_extents: rext,
                physics: Some(rspec),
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
fn m14_hundred_round_trips_across_zero_and_256m_boundaries_without_recreation_or_tunneling() {
    let chunk_size = 256.0;
    let dt = 1.0 / 60.0;
    // Test boundaries X = -256, X = 0, and X = +256 with chunks (-2,0), (-1,0), (0,0), (1,0).
    let chunks = [
        ChunkCoord::new(-2, 0),
        ChunkCoord::new(-1, 0),
        ChunkCoord::new(0, 0),
        ChunkCoord::new(1, 0),
    ];
    let known: BTreeSet<ChunkCoord> = chunks.into_iter().collect();

    for (label, start_x, boundary_x, left_chunk, right_chunk) in [
        (
            "X=0",
            -1.5,
            0.0,
            ChunkCoord::new(-1, 0),
            ChunkCoord::new(0, 0),
        ),
        (
            "X=+256",
            254.5,
            256.0,
            ChunkCoord::new(0, 0),
            ChunkCoord::new(1, 0),
        ),
        (
            "X=-256",
            -257.5,
            -256.0,
            ChunkCoord::new(-2, 0),
            ChunkCoord::new(-1, 0),
        ),
    ] {
        let mut stepper = TestRigidBodyStepper::new();
        let mut coord = PhysicsStreamCoordinator::new(
            chunk_size,
            known.clone(),
            CollisionPrefetchConfig::default(),
        );

        for &c in &chunks {
            let rover = (c == left_chunk).then(|| DVec3::new(start_x, 0.5, 32.0));
            let loaded = make_floor_chunk(c, chunk_size, rover);
            coord.commit_collision_chunk(&mut stepper, &loaded).unwrap();
        }
        // Mark constrained to also prove constrained bodies are never torn down on migration.
        coord.set_body_constrained("rover", true);

        // 100 full round trips (200 boundary crossings): 30 ticks right (+6 m/s -> +3 m),
        // 30 ticks left (-6 m/s -> -3 m) around boundary_x.
        let mut tick = 0u64;
        for _trip in 0..100 {
            for vx in [6.0_f64, -6.0_f64] {
                for _ in 0..30 {
                    tick += 1;
                    let mut cmds = BTreeMap::new();
                    cmds.insert(
                        "rover".to_string(),
                        BodyInputCommand {
                            target_velocity: Some(DVec3::new(vx, 0.0, 0.0)),
                            ..Default::default()
                        },
                    );
                    let outcome = coord
                        .step_tick(
                            &mut stepper,
                            tick,
                            dt,
                            &PhysicsStepInput {
                                tick,
                                commands: cmds,
                            },
                        )
                        .unwrap();
                    assert!(!outcome.stalled, "{label}: unexpected stall at tick {tick}");

                    let body = &coord.dynamic_bodies()["rover"];
                    assert!(
                        body.pose.aabb.min.y >= -1e-9,
                        "{label}: floor tunneling at tick {tick}: min.y={}",
                        body.pose.aabb.min.y
                    );
                    assert!(
                        body.pose.state.grounded,
                        "{label}: lost ground contact at tick {tick}"
                    );
                    assert!(
                        !body.pose.state.contacts.is_empty(),
                        "{label}: lost floor contact pair at tick {tick}"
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
            "{label} (boundary {boundary_x}): expected exactly 200 chunk migrations for 100 round trips"
        );
        assert_eq!(
            stepper.create_counts.get("rover").copied(),
            Some(1),
            "{label}: moving/constrained body must NEVER be recreated"
        );
        assert_eq!(
            stepper.remove_counts.get("rover").copied().unwrap_or(0),
            0,
            "{label}: moving/constrained body must NEVER be removed during migration"
        );
        // Initial authored position remains preserved verbatim after 6,000 ticks.
        assert_eq!(rover.initial_params.position.x, start_x);
    }
}

#[test]
fn m14_near_negative_and_far_from_origin_trajectories_match_in_f64() {
    let chunk_size = 256.0;
    let dt = 1.0 / 60.0;

    let run_trajectory = |origin_chunk_x: i32| -> (DVec3, DVec3, usize) {
        let base_x = f64::from(origin_chunk_x) * chunk_size;
        let c0 = ChunkCoord::new(origin_chunk_x, 0);
        let c1 = ChunkCoord::new(origin_chunk_x + 1, 0);
        let known = BTreeSet::from([c0, c1]);
        let mut stepper = TestRigidBodyStepper::new();
        let mut coord =
            PhysicsStreamCoordinator::new(chunk_size, known, CollisionPrefetchConfig::default());
        coord
            .commit_collision_chunk(
                &mut stepper,
                &make_floor_chunk(c0, chunk_size, Some(DVec3::new(base_x + 254.0, 2.5, 32.0))),
            )
            .unwrap();
        coord
            .commit_collision_chunk(&mut stepper, &make_floor_chunk(c1, chunk_size, None))
            .unwrap();

        for tick in 1..=180u64 {
            let mut cmds = BTreeMap::new();
            cmds.insert(
                "rover".to_string(),
                BodyInputCommand {
                    target_velocity: Some(DVec3::new(3.0, 0.0, 0.0)),
                    ..Default::default()
                },
            );
            coord
                .step_tick(
                    &mut stepper,
                    tick,
                    dt,
                    &PhysicsStepInput {
                        tick,
                        commands: cmds,
                    },
                )
                .unwrap();
        }
        let body = &coord.dynamic_bodies()["rover"];
        assert_eq!(body.owner_chunk, c1);
        let rel_pos = DVec3::new(
            body.pose.position.x - base_x,
            body.pose.position.y,
            body.pose.position.z,
        );
        (
            rel_pos,
            body.pose.state.linear_velocity,
            coord.active_contacts().len(),
        )
    };

    let (near_p, near_v, near_c) = run_trajectory(0);
    let (neg_p, neg_v, neg_c) = run_trajectory(-2);
    // 51.2 km from origin (chunk 200).
    let (far_p, far_v, far_c) = run_trajectory(200);

    for (tag, p, v, c) in [
        ("negative", neg_p, neg_v, neg_c),
        ("far-51km", far_p, far_v, far_c),
    ] {
        assert!(
            (p.x - near_p.x).abs() < 1e-8,
            "{tag} dx={}",
            (p.x - near_p.x).abs()
        );
        assert!(
            (p.y - near_p.y).abs() < 1e-12,
            "{tag} dy={}",
            (p.y - near_p.y).abs()
        );
        assert!(
            (p.z - near_p.z).abs() < 1e-12,
            "{tag} dz={}",
            (p.z - near_p.z).abs()
        );
        assert!((v.x - near_v.x).abs() < 1e-12);
        assert!((v.y - near_v.y).abs() < 1e-12);
        assert_eq!(c, near_c);
    }
}

#[test]
fn m14_delayed_adjacent_chunk_stalls_safely_and_resumes_after_commit() {
    let chunk_size = 256.0;
    let dt = 1.0 / 60.0;
    let c0 = ChunkCoord::new(0, 0);
    let c1 = ChunkCoord::new(1, 0);
    let known = BTreeSet::from([c0, c1]);

    let mut stepper = TestRigidBodyStepper::new();
    let mut coord = PhysicsStreamCoordinator::new(
        chunk_size,
        known.clone(),
        CollisionPrefetchConfig {
            max_deceleration_mps2: 6.0,
            measured_load_latency_secs: 0.25,
            safety_margin_meters: 2.0,
        },
    );

    // Commit ONLY chunk (0, 0); deliberately delay chunk (1, 0)!
    coord
        .commit_collision_chunk(
            &mut stepper,
            &make_floor_chunk(c0, chunk_size, Some(DVec3::new(253.0, 0.5, 32.0))),
        )
        .unwrap();

    // Prefetcher predicts chunk (1, 0) ahead of time based on velocity + braking distance + latency.
    let prefetcher = CollisionPrefetcher::new(CollisionPrefetchConfig {
        max_deceleration_mps2: 6.0,
        measured_load_latency_secs: 0.25,
        safety_margin_meters: 2.0,
    });
    let predicted = prefetcher.predict_chunks(
        &Aabb64::from_center_half_extents(DVec3::new(250.0, 0.5, 32.0), DVec3::new(0.5, 0.5, 0.5)),
        DVec3::new(12.0, 0.0, 0.0),
        chunk_size,
        &known,
    );
    assert!(
        predicted.contains(&c1),
        "velocity+braking+latency prefetcher must request chunk (1, 0) ahead of crossing: {predicted:?}"
    );

    // Drive toward x=256.0: must advance inside (0,0), then STALL before entering uncollided (1,0)!
    let mut stalled_tick = None;
    let mut paused_pos_x = 0.0;
    for tick in 1..=40u64 {
        let mut cmds = BTreeMap::new();
        cmds.insert(
            "rover".to_string(),
            BodyInputCommand {
                target_velocity: Some(DVec3::new(12.0, 0.0, 0.0)),
                ..Default::default()
            },
        );
        let outcome = coord
            .step_tick(
                &mut stepper,
                tick,
                dt,
                &PhysicsStepInput {
                    tick,
                    commands: cmds,
                },
            )
            .unwrap();
        if outcome.stalled {
            if stalled_tick.is_none() {
                stalled_tick = Some(tick);
                paused_pos_x = coord.dynamic_bodies()["rover"].pose.position.x;
            }
            assert_eq!(outcome.missing_chunks, vec![c1]);
            assert_eq!(
                coord.dynamic_bodies()["rover"].pose.position.x,
                paused_pos_x,
                "stalled body must not move into uncollided chunk"
            );
            assert!(
                paused_pos_x < 256.0,
                "body must stall BEFORE entering missing chunk (1,0): x={paused_pos_x}"
            );
        }
    }
    assert!(
        stalled_tick.is_some(),
        "expected missing-collision-chunk stall"
    );
    assert!(coord.stall_tick_count() > 0);
    assert!(matches!(
        coord.stall_diagnostics().first(),
        Some(PhysicsDiagnostic::MissingCollisionChunkStall { missing_chunks, .. })
            if missing_chunks == &vec![c1]
    ));
    let steps_before_resume = stepper.step_count;

    // Now deliver delayed chunk (1, 0) -> stepping resumes seamlessly and crosses onto (1, 0)'s floor!
    coord
        .commit_collision_chunk(&mut stepper, &make_floor_chunk(c1, chunk_size, None))
        .unwrap();

    for tick in 41..=80u64 {
        let mut cmds = BTreeMap::new();
        cmds.insert(
            "rover".to_string(),
            BodyInputCommand {
                target_velocity: Some(DVec3::new(12.0, 0.0, 0.0)),
                ..Default::default()
            },
        );
        let outcome = coord
            .step_tick(
                &mut stepper,
                tick,
                dt,
                &PhysicsStepInput {
                    tick,
                    commands: cmds,
                },
            )
            .unwrap();
        assert!(
            !outcome.stalled,
            "must not stall once chunk (1,0) is resident"
        );
    }

    assert!(stepper.step_count > steps_before_resume);
    assert!(coord.stalled_chunks().is_empty());
    let final_rover = &coord.dynamic_bodies()["rover"];
    assert_eq!(final_rover.owner_chunk, c1);
    assert!(final_rover.pose.position.x > 258.0);
    assert!(final_rover.pose.state.grounded);
    assert!(final_rover.pose.aabb.min.y >= -1e-9);
    assert_eq!(stepper.create_counts.get("rover").copied(), Some(1));
}

#[test]
fn m14_streaming_physics_is_invariant_to_io_dispatch_order_and_camera_path() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "vectis_m14_invariance_{}_{stamp}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    let src = dir.join("src");
    let build = dir.join("build");
    fs::create_dir_all(src.join("layers")).unwrap();

    let world_file = src.join("world.vworld");
    let layer_file = src.join("layers/base.vlayer");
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
        &layer_file,
        r#"
schema_version 1
entity "floor_0" {
    asset "builtin:box"
    position x=128.0 y=-0.5 z=128.0
    half_extents x=128.0 y=0.5 z=128.0
    physics {
        body "static"
        restitution 0.0
    }
}
entity "floor_1" {
    asset "builtin:box"
    position x=384.0 y=-0.5 z=128.0
    half_extents x=128.0 y=0.5 z=128.0
    physics {
        body "static"
        restitution 0.0
    }
}
entity "rover" {
    asset "builtin:box"
    position x=254.0 y=1.5 z=128.0
    half_extents x=0.5 y=0.5 z=0.5
    physics {
        body "dynamic"
        mass 10.0
        restitution 0.0
        lock_rotation #true
    }
}
"#,
    )
    .unwrap();

    let built = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .unwrap();
    let manifest = load_world_manifest(&build, Some(&built.world_revision)).unwrap();

    let ticks = 60usize;
    let phys_cfg = PhysicsConfig {
        enabled: true,
        backend: PhysicsBackendKind::Jolt,
        ..Default::default()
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

    // Run A: ByDistance IO + camera moving forward along X.
    let cfg_a = StreamConfig {
        mode: RunMode::Replay,
        seed: 77,
        track: (0..ticks)
            .map(|t| [250.0 + t as f64 * 0.2, 15.0, 128.0])
            .collect(),
        radius: 1,
        max_chunks: 4,
        cpu_budget: 16 << 20,
        gpu_budget: 0,
        timeout_ms: 5000,
    };
    let mut sim_a = Simulation::new(&build, &manifest, &cfg_a, 2).unwrap();
    let mut step_a = TestRigidBodyStepper::new();
    sim_a
        .execute_with_physics(
            &manifest,
            &cfg_a,
            &phys_cfg,
            CollisionPrefetchConfig::default(),
            &mut step_a,
            &inputs,
            Dispatch::ByDistance,
            None,
        )
        .unwrap();

    // Run B: Shuffled IO dispatch order + completely different camera look/sweep path.
    let cfg_b = StreamConfig {
        mode: RunMode::Replay,
        seed: 77,
        track: (0..ticks)
            .map(|t| {
                [
                    260.0 - (t as f64 * 0.15).sin() * 20.0,
                    40.0,
                    80.0 + t as f64 * 1.2,
                ]
            })
            .collect(),
        radius: 1,
        max_chunks: 4,
        cpu_budget: 16 << 20,
        gpu_budget: 0,
        timeout_ms: 5000,
    };
    let mut sim_b = Simulation::new(&build, &manifest, &cfg_b, 2).unwrap();
    let mut step_b = TestRigidBodyStepper::new();
    sim_b
        .execute_with_physics(
            &manifest,
            &cfg_b,
            &phys_cfg,
            CollisionPrefetchConfig::default(),
            &mut step_b,
            &inputs,
            Dispatch::Shuffled(999),
            None,
        )
        .unwrap();

    let frame_a = sim_a.physics_frame.as_ref().unwrap();
    let frame_b = sim_b.physics_frame.as_ref().unwrap();
    let rover_a = frame_a
        .entities
        .iter()
        .find(|e| e.entity_id == "rover")
        .unwrap();
    let rover_b = frame_b
        .entities
        .iter()
        .find(|e| e.entity_id == "rover")
        .unwrap();

    assert_eq!(rover_a.position, rover_b.position);
    assert_eq!(rover_a.home_chunk, ChunkCoord::new(1, 0));
    assert_eq!(rover_b.home_chunk, ChunkCoord::new(1, 0));
    assert_eq!(
        frame_a.entity_physics["rover"],
        frame_b.entity_physics["rover"]
    );
    assert_eq!(frame_a.physics_contacts, frame_b.physics_contacts);
    assert_eq!(
        frame_a.initial_entity_params["rover"].position,
        DVec3::new(254.0, 1.5, 128.0)
    );
    assert_eq!(step_a.create_counts["rover"], 1);
    assert_eq!(step_b.create_counts["rover"], 1);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m14_large_world_pins_collision_chunks_over_camera_only_chunks_under_tight_max_chunks() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "vectis_m14_large_world_pin_{}_{stamp}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    let layers_dir = dir.join("layers");
    let build = dir.join("build");
    fs::create_dir_all(&layers_dir).unwrap();

    let world_file = dir.join("world.vworld");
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

    // 6 chunks total (> max_chunks = 3): physics corridor (-1,0),(0,0),(1,0) plus
    // distant camera cluster (4,0),(5,0),(6,0).
    let mut layer = String::from("schema_version 1\n");
    for cx in [-1, 0, 1, 4, 5, 6] {
        let center_x = f64::from(cx) * 256.0 + 128.0;
        let name = if cx < 0 {
            format!("floor_neg_{}", -cx)
        } else {
            format!("floor_{cx}")
        };
        layer.push_str(&format!(
            r#"
entity "{name}" {{
    asset "builtin:box"
    position x={center_x:.1} y=-0.5 z=128.0
    half_extents x=128.0 y=0.5 z=128.0
    physics {{
        body "static"
        restitution 0.0
    }}
}}
"#
        ));
    }
    layer.push_str(
        r#"
entity "rover" {
    asset "builtin:box"
    position x=254.0 y=0.5 z=128.0
    half_extents x=0.5 y=0.5 z=0.5
    physics {
        body "dynamic"
        mass 10.0
        restitution 0.0
        lock_rotation #true
    }
}
"#,
    );
    fs::write(layers_dir.join("base.vlayer"), layer).unwrap();

    let built = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .unwrap();
    let manifest = load_world_manifest(&build, Some(&built.world_revision)).unwrap();
    assert_eq!(manifest.chunks.len(), 6);

    // Tick 1 camera is near rover (0,0) so rover loads; ticks 2..=60 camera jumps far away
    // to (5,0) where 3 camera-only chunks ((4,0),(5,0),(6,0)) compete for max_chunks = 3.
    let ticks = 60usize;
    let mut track = Vec::with_capacity(ticks);
    track.push([250.0, 20.0, 128.0]);
    for _ in 1..ticks {
        track.push([5.0 * 256.0 + 128.0, 20.0, 128.0]);
    }

    let cfg = StreamConfig {
        mode: RunMode::Replay,
        seed: 91,
        track,
        radius: 1,
        max_chunks: 3,
        cpu_budget: 16 << 20,
        gpu_budget: 0,
        timeout_ms: 5000,
    };
    let phys_cfg = PhysicsConfig {
        enabled: true,
        backend: PhysicsBackendKind::Jolt,
        ..Default::default()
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

    let mut sim = Simulation::new(&build, &manifest, &cfg, 2).unwrap();
    let mut stepper = TestRigidBodyStepper::new();
    sim.execute_with_physics(
        &manifest,
        &cfg,
        &phys_cfg,
        CollisionPrefetchConfig::default(),
        &mut stepper,
        &inputs,
        Dispatch::ByDistance,
        None,
    )
    .unwrap();

    // Verify rover never stalled, never recreated, and crossed X=256 into (1,0) while
    // respecting max_chunks = 3 even though the camera stayed at distant chunk (5,0).
    let frame = sim.physics_frame.as_ref().unwrap();
    let rover = frame
        .entities
        .iter()
        .find(|e| e.entity_id == "rover")
        .expect("rover must remain resident");
    assert_eq!(rover.home_chunk, ChunkCoord::new(1, 0));
    assert!(
        rover.position.x > 259.0,
        "rover should advance across X=256 without stalling, got x={}",
        rover.position.x
    );
    assert!(
        rover.aabb.min.y >= -1e-9,
        "rover must not tunnel through floor: min.y={}",
        rover.aabb.min.y
    );
    assert!(
        frame.physics_stalled_chunks.is_empty(),
        "pinned collision chunks must prevent stalls: {:?}",
        frame.physics_stalled_chunks
    );
    assert_eq!(stepper.create_counts.get("rover").copied(), Some(1));
    assert!(
        sim.scheduler.visible().len() <= cfg.max_chunks,
        "resident chunks {} exceeded max_chunks {}",
        sim.scheduler.visible().len(),
        cfg.max_chunks
    );
    assert!(
        sim.scheduler.visible().contains_key(&ChunkCoord::new(1, 0)),
        "rover's active collision chunk (1,0) must stay resident"
    );

    let _ = fs::remove_dir_all(&dir);
}
