//! Headless clean-launch V0.3 end-to-end demo (`vectis demo-v03 --out <dir>`).
//!
//! Runs the full M15 + M16 + M18 scenario on `examples/driving_city`, proves 3x
//! bit-exact determinism, verifies pixel-picking on `sedan_01`, captures RTX
//! hardware screenshots (`Rgb` + `WireframeBounds` + `EntityId`) at key milestones
//! (plus an optional M13 tumbling-box ramp capture), and exports structured JSON
//! telemetry and acceptance assertions.

#[cfg(feature = "jolt")]
use super::gpu;
use super::Cli;
use anyhow::Result;
use std::path::PathBuf;

#[derive(Debug, clap::Args)]
pub struct DemoV03Args {
    #[command(flatten)]
    pub appearance: super::gpu::Appearance,
    /// Path to the driving city `.vworld` file.
    #[arg(long, default_value = "examples/driving_city/world.vworld")]
    pub world: PathBuf,
    /// Optional 60 Hz recorded driving track JSON (defaults to `<world_dir>/tracks/v03_drive_track.json`).
    #[arg(long)]
    pub track: Option<PathBuf>,
    /// Empty output directory for report, telemetry, determinism diff, and milestone PNGs.
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 1280)]
    pub width: u32,
    #[arg(long, default_value_t = 720)]
    pub height: u32,
    /// Skip the M13 `examples/physics_ramp` tumbling-box screenshot capture.
    #[arg(long)]
    pub no_m13: bool,
    /// Path to the M13 physics ramp `.vworld` file.
    #[arg(long, default_value = "examples/physics_ramp/world.vworld")]
    pub m13_world: PathBuf,
}

#[cfg(not(feature = "jolt"))]
pub fn execute(_cli: &Cli, _args: &DemoV03Args) -> Result<()> {
    Err(super::drive_sim::jolt_unavailable_error())
}

#[cfg(feature = "jolt")]
pub fn execute(cli: &Cli, args: &DemoV03Args) -> Result<()> {
    inner::execute(cli, args)
}

#[cfg(feature = "jolt")]
mod inner {
    use super::*;
    use crate::drive_sim::{
        load_baked_instances, make_entity_record, register_dynamic_visual_ids, DriveSim,
        DriveTickTelemetry, DriveTrackFile,
    };
    use crate::resolve_adapter_selection;
    use anyhow::{ensure, Context};
    use serde::{Deserialize, Serialize};
    use serde_json::{json, Value};
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;
    use vectis_math::{Camera, DVec3};
    use vectis_physics_jolt::{
        compare_vehicle_traces, quat_rotate_vec3, BodyDesc, CharacterControlState, CharacterInput,
        ColliderShape, JoltPhysicsWorld, PhysicsError, VehicleState, WorldConfig,
        DEFAULT_FIXED_DT_SECONDS,
    };
    use vectis_protocol::{DiagnosticChannel as Ch, PhysicsBodyKind, PhysicsColliderShape};
    use vectis_render::diagnostics::{CollisionDebugData, DebugShape};
    use vectis_render::scene::{Library, Sources};
    use vectis_rhi_dx12::city::{FrameResult, Renderer, View};
    use vectis_world::{ChunkStaticInstance, WorldManifest};

    const EXIT_OFFSET_ROAD_SAFE: [f64; 3] = [-1.75, 0.0, 0.0];
    const RAGDOLL_IMPACT_VEL: [f64; 3] = [0.0, 1.8, -5.5];

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct DeterminismTickDigest {
        tick: u64,
        phase: String,
        control_mode: String,
        char_pos_bits: [u64; 3],
        char_rot_bits: [u64; 4],
        prop_pos_bits: [u64; 3],
        ragdoll_pelvis_bits: Option<[u64; 3]>,
    }

    struct ScenarioRunResult {
        telemetry: Vec<DriveTickTelemetry>,
        vehicle_trace: Vec<VehicleState>,
        digests: Vec<DeterminismTickDigest>,
        summary: Value,
        milestones: Vec<Value>,
        sedan_pick: Value,
        debug_messages: Vec<String>,
        adapter: Value,
    }

    fn bits3(v: [f64; 3]) -> [u64; 3] {
        [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()]
    }

    fn bits4(v: [f64; 4]) -> [u64; 4] {
        [
            v[0].to_bits(),
            v[1].to_bits(),
            v[2].to_bits(),
            v[3].to_bits(),
        ]
    }

    fn check_pick(frame: &FrameResult, v: &View, entity: &str) -> Result<Value> {
        let ids = frame.ids()?;
        let (&short, _) = frame
            .mapping
            .iter()
            .find(|(_, id)| id.as_str() == entity)
            .with_context(|| format!("pick target '{entity}' missing from short_id mapping"))?;
        let mut count = 0usize;
        let mut best: Option<(usize, usize)> = None;
        let cx = v.width as usize / 2;
        let cy = v.height as usize / 2;
        for (i, &sid) in ids.iter().enumerate() {
            if sid == short {
                count += 1;
                let x = i % v.width as usize;
                let y = i / v.width as usize;
                let d = x.abs_diff(cx) + y.abs_diff(cy);
                if best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((i, d));
                }
            }
        }
        let (idx, _) =
            best.with_context(|| format!("pick target '{entity}' not visible in EntityId buffer"))?;
        ensure!(
            frame.gpu.iter().any(|(id, _)| id == entity),
            "pick target '{entity}' was culled from GPU draw list"
        );
        Ok(json!({
            "entity_id": entity,
            "short_id": short,
            "x": idx as u32 % v.width,
            "y": idx as u32 / v.width,
            "pixel_count": count,
        }))
    }

    fn demo_view(args: &DemoV03Args, camera: Camera) -> View {
        let mut view = View::new(args.width, args.height, camera);
        args.appearance.apply(&mut view);
        // Default to crisp physical sky + cascaded shadows when no rendering flags are specified.
        if !args.appearance.physical_sky && !args.appearance.shadows {
            view.physical_sky = true;
            view.shadows = true;
        }
        view.channels = [Ch::Rgb, Ch::WireframeBounds, Ch::EntityId].into();
        view.capture = true;
        view.lod_pixels = 24.0;
        view
    }

    #[allow(clippy::too_many_arguments)]
    fn capture_milestone(
        renderer: &mut Renderer,
        sim: &DriveSim,
        args: &DemoV03Args,
        out_root: &Path,
        label: &str,
        camera: Camera,
        pick_entity: Option<&str>,
    ) -> Result<(Value, Option<Value>)> {
        let (dyn_ents, dyn_rots) = sim.interpolated_dynamic_updates(1.0);
        renderer.update_dynamic_instances(&dyn_ents, Some(&dyn_rots))?;
        renderer.set_collision_debug(sim.build_collision_debug(1.0)?);
        let view = demo_view(args, camera);
        if view.hi_z {
            renderer.capture(&view)?.verify()?;
        }
        let frame = renderer.capture(&view)?;
        frame.verify()?;
        let pick = match pick_entity {
            Some(target) => Some(check_pick(&frame, &view, target)?),
            None => None,
        };
        let dest = out_root.join("milestones").join(label);
        let files = frame.export(&view, &dest)?;
        let rel_files: BTreeMap<_, _> = files
            .into_iter()
            .map(|(ch, p)| (ch, Path::new("milestones").join(label).join(p)))
            .collect();
        let entry = json!({
            "label": label,
            "tick": sim.tick,
            "camera": camera,
            "channels": rel_files,
            "gpu_ms": frame.telemetry.gpu_ms,
            "visible": frame.telemetry.visible,
            "instances": frame.telemetry.instances,
            "pick": pick,
        });
        Ok((entry, pick))
    }

    fn run_full_scenario(
        manifest: &WorldManifest,
        instances: &[ChunkStaticInstance],
        track: &DriveTrackFile,
        mut renderer: Option<&mut Renderer>,
        args: &DemoV03Args,
        out_root: &Path,
    ) -> Result<ScenarioRunResult> {
        let mut sim = DriveSim::from_baked(manifest.clone(), instances.to_vec())?;
        let mut telemetry = Vec::with_capacity(1650);
        let mut vehicle_trace = Vec::with_capacity(1650);
        let mut digests = Vec::with_capacity(1650);
        let mut milestones = Vec::new();
        let mut sedan_pick: Option<Value> = None;

        let record_step = |sim: &DriveSim,
                           t: DriveTickTelemetry,
                           telemetry: &mut Vec<DriveTickTelemetry>,
                           vehicle_trace: &mut Vec<VehicleState>,
                           digests: &mut Vec<DeterminismTickDigest>|
         -> Result<()> {
            let v = sim.vehicle_state()?;
            let c = sim.character_state()?;
            let prop_pos = sim
                .world
                .body_state("impact_prop_01")
                .map(|b| b.position)
                .unwrap_or([0.0; 3]);
            let rag_pelvis = sim
                .ragdoll_state()?
                .map(|r| bits3(r.limbs[0].body_state.position));
            digests.push(DeterminismTickDigest {
                tick: t.tick,
                phase: t.phase.clone(),
                control_mode: t.control_mode.clone(),
                char_pos_bits: bits3(c.position),
                char_rot_bits: bits4(c.rotation),
                prop_pos_bits: bits3(prop_pos),
                ragdoll_pelvis_bits: rag_pelvis,
            });
            vehicle_trace.push(v);
            telemetry.push(t);
            Ok(())
        };

        let initial_bodies = sim.world.jolt_live_body_count();
        let initial_char = sim.character_state()?;
        ensure!(
            initial_char.position[1].abs() <= 0.05,
            "driver_01 must spawn with foot on ground y=0.0 (not center y=0.88), got {:.3}",
            initial_char.position[1]
        );

        // Phase 1: Walk from sidewalk/road toward sedan_01 (60 ticks).
        let walk_start_pos = initial_char.position;
        for _ in 0..60 {
            let t = sim.step_60hz(
                "walk_to_sedan",
                None,
                Some(CharacterInput {
                    desired_velocity_xz: [1.5, 1.5],
                    jump_velocity_y: 0.0,
                    rotation: None,
                }),
            )?;
            record_step(&sim, t, &mut telemetry, &mut vehicle_trace, &mut digests)?;
        }
        let pre_board_char = sim.character_state()?;
        ensure!(
            pre_board_char.position[0] > walk_start_pos[0] + 0.8,
            "driver_01 did not walk toward sedan_01"
        );

        // Phase 2: Enter sedan_01 -> verify zero duplicate body & zero dual control.
        let seated_state = sim.enter_vehicle()?;
        ensure!(
            matches!(
                seated_state.control_state,
                CharacterControlState::Seated { .. }
            ),
            "expected Seated control state"
        );
        let seated_bodies = sim.world.jolt_live_body_count();
        ensure!(
            seated_bodies + 1 == initial_bodies,
            "boarding vehicle must destroy CharacterVirtual body (before={initial_bodies}, after={seated_bodies})"
        );
        let dual_ctrl_seated = sim.world.step_character(
            &sim.character_id,
            CharacterInput {
                desired_velocity_xz: [1.0, 0.0],
                ..Default::default()
            },
            DEFAULT_FIXED_DT_SECONDS,
        );
        ensure!(
            matches!(dual_ctrl_seated, Err(PhysicsError::InvalidParameter { .. })),
            "dual control while seated must be rejected"
        );

        // Phase 3: Replay 1,170-tick M15 driving track across speed bump, 8° ramp, 90° intersection turn,
        // X=256 & Z=256 chunk boundaries, and full emergency stop.
        let mut speed_bump_peak_compression = 0.0_f64;
        let mut max_chassis_y = 0.0_f64;
        let mut max_speed_mps = 0.0_f64;
        let mut crossed_x256 = false;
        let mut crossed_z256 = false;
        let mut touched_ground_chunk_1_0 = false;
        let mut braking_start_pos: Option<[f64; 3]> = None;
        let mut braking_stop_pos: Option<[f64; 3]> = None;
        let mut captured_ramp = false;
        let mut captured_turn = false;
        let aspect = args.width as f32 / args.height as f32;

        for track_tick in 0..track.total_ticks {
            let inp = track.input_at_tick(track_tick);
            let seg_name = track.segment_name_at_tick(track_tick);
            let t = sim.step_60hz(seg_name, Some(inp), None)?;

            if (80.0..=84.5).contains(&t.vehicle_position[0]) {
                for w in &t.wheels {
                    speed_bump_peak_compression =
                        speed_bump_peak_compression.max(w.suspension_compression);
                }
            }
            max_chassis_y = max_chassis_y.max(t.vehicle_position[1]);
            max_speed_mps = max_speed_mps.max(t.vehicle_speed_mps);
            if t.vehicle_position[0] > 256.0 {
                crossed_x256 = true;
            }
            if t.vehicle_position[2] < 250.0 {
                crossed_z256 = true;
            }
            if t.wheels
                .iter()
                .any(|w| w.contact_entity_id.as_deref() == Some("ground_chunk_1_0"))
            {
                touched_ground_chunk_1_0 = true;
            }
            if seg_name == "emergency_brake_full_stop" {
                if braking_start_pos.is_none() {
                    braking_start_pos = Some(t.vehicle_position);
                }
                if braking_stop_pos.is_none() && t.vehicle_speed_mps <= 0.05 {
                    braking_stop_pos = Some(t.vehicle_position);
                }
            }

            if let Some(r) = renderer.as_deref_mut() {
                if !captured_ramp && t.vehicle_position[0] >= 141.5 {
                    captured_ramp = true;
                    let vpos = DVec3::from_array(t.vehicle_position);
                    let cam = Camera::look_at(
                        vpos + DVec3::new(-9.0, 3.6, -6.5),
                        vpos + DVec3::new(2.0, 0.3, 0.0),
                        50.0,
                        aspect,
                    );
                    let (m, pick) = capture_milestone(
                        r,
                        &sim,
                        args,
                        out_root,
                        "01_ramp_climb",
                        cam,
                        Some(&sim.vehicle_id),
                    )?;
                    sedan_pick = pick;
                    milestones.push(m);
                }
                if !captured_turn && track_tick == 805 {
                    captured_turn = true;
                    let vpos = DVec3::from_array(t.vehicle_position);
                    let cam = Camera::look_at(
                        vpos + DVec3::new(-11.0, 6.0, 10.5),
                        vpos + DVec3::new(1.5, 0.5, -2.0),
                        52.0,
                        aspect,
                    );
                    let (m, _) = capture_milestone(
                        r,
                        &sim,
                        args,
                        out_root,
                        "02_intersection_turn",
                        cam,
                        Some(&sim.vehicle_id),
                    )?;
                    milestones.push(m);
                }
            }

            record_step(&sim, t, &mut telemetry, &mut vehicle_trace, &mut digests)?;
        }

        let stop_state = sim.vehicle_state()?;
        ensure!(
            max_chassis_y > 1.80,
            "sedan did not climb 8 deg ramp deck (max_y={max_chassis_y:.3})"
        );
        ensure!(
            crossed_x256 && crossed_z256 && touched_ground_chunk_1_0,
            "sedan did not cross X=256 & Z=256 onto ground_chunk_1_0"
        );
        ensure!(
            stop_state.speed_mps <= 0.01,
            "sedan did not come to full stop (speed={:.5} m/s)",
            stop_state.speed_mps
        );
        let b_start = braking_start_pos.unwrap_or(stop_state.position);
        let b_end = braking_stop_pos.unwrap_or(stop_state.position);
        let braking_distance_m =
            ((b_end[0] - b_start[0]).powi(2) + (b_end[2] - b_start[2]).powi(2)).sqrt();

        // Phase 4: Exit sedan_01 onto asphalt road (y=0.0) just west of curb_south_east.
        let exit_state = sim.exit_vehicle(EXIT_OFFSET_ROAD_SAFE)?;
        ensure!(
            exit_state.control_state == CharacterControlState::Walking,
            "expected Walking after exit"
        );
        ensure!(
            exit_state.position[1] <= 0.04,
            "driver_01 must exit onto y=0.0 asphalt road before climbing 0.15 m curb, got foot_y={:.3} at x={:.2}",
            exit_state.position[1],
            exit_state.position[0]
        );
        ensure!(
            sim.world.jolt_live_body_count() == initial_bodies,
            "exiting vehicle must restore exact body count"
        );

        if let Some(r) = renderer.as_deref_mut() {
            let vpos = DVec3::from_array(stop_state.position);
            let cam = Camera::look_at(
                vpos + DVec3::new(-4.5, 3.8, 9.5),
                vpos + DVec3::new(3.5, 0.7, -1.0),
                50.0,
                aspect,
            );
            let (m, _) = capture_milestone(
                r,
                &sim,
                args,
                out_root,
                "03_braking_stop_and_exit",
                cam,
                Some(&sim.vehicle_id),
            )?;
            milestones.push(m);
        }

        // Phase 5: Walk East (+X) from asphalt y=0.0 up 0.15 m curb -> sidewalk_plaza_step1 -> 0.30 m plaza_stair_step2.
        let mut climbed_curb_0_15m = false;
        let mut climbed_plaza_0_30m = false;
        let mut max_char_foot_y = exit_state.position[1];
        for _ in 0..180 {
            let t = sim.step_60hz(
                "walk_up_curb_and_plaza",
                None,
                Some(CharacterInput {
                    desired_velocity_xz: [2.2, 0.0],
                    jump_velocity_y: 0.0,
                    rotation: None,
                }),
            )?;
            let fy = t.character_foot_position[1];
            max_char_foot_y = max_char_foot_y.max(fy);
            if fy >= 0.13
                && matches!(
                    t.character_ground_entity.as_deref(),
                    Some("curb_south_east" | "sidewalk_plaza_step1")
                )
            {
                climbed_curb_0_15m = true;
            }
            if fy >= 0.28 && t.character_ground_entity.as_deref() == Some("plaza_stair_step2") {
                climbed_plaza_0_30m = true;
            }
            record_step(&sim, t, &mut telemetry, &mut vehicle_trace, &mut digests)?;
        }
        ensure!(
            climbed_curb_0_15m,
            "driver_01 did not climb 0.15 m curb_south_east / sidewalk_plaza_step1"
        );
        ensure!(
            climbed_plaza_0_30m,
            "driver_01 did not climb 0.30 m plaza_stair_step2 (max_foot_y={max_char_foot_y:.3})"
        );

        // Phase 6: Dynamic impact_prop_01 collision -> constrained 7-limb / 6-joint ragdoll handoff!
        let pre_impact_char = sim.character_state()?;
        let pre_ragdoll_bodies = sim.world.jolt_live_body_count();
        sim.world.set_body_transform(
            "impact_prop_01",
            [
                pre_impact_char.position[0],
                pre_impact_char.position[1] + 0.65,
                pre_impact_char.position[2] + 3.0,
            ],
            vectis_protocol::IDENTITY_ROTATION_XYZW,
            true,
        )?;
        sim.world
            .set_body_velocities("impact_prop_01", [0.0, 0.0, -9.0], [0.0, 0.0, 0.0])?;

        let mut impact_detected = false;
        for _ in 0..40 {
            let t = sim.step_60hz("impact_approach", None, None)?;
            record_step(&sim, t, &mut telemetry, &mut vehicle_trace, &mut digests)?;
            let prop = sim.world.body_state("impact_prop_01")?;
            let ch = sim.character_state()?;
            let dx = prop.position[0] - ch.position[0];
            let dz = prop.position[2] - ch.position[2];
            if (dx * dx + dz * dz).sqrt() <= 1.25 {
                impact_detected = true;
                break;
            }
        }
        ensure!(
            impact_detected,
            "impact_prop_01 failed to reach driver_01 for physical impact"
        );

        let rag_init = sim.trigger_ragdoll(RAGDOLL_IMPACT_VEL, None)?;
        // Apply realistic off-center torso impact torque from the low-center block collision.
        let _ = sim
            .world
            .add_impulse(&rag_init.limbs[1].entity_id, [18.0, 22.0, -55.0]);
        let _ = sim
            .world
            .add_impulse(&rag_init.limbs[2].entity_id, [-10.0, 12.0, -32.0]);
        ensure!(rag_init.limbs.len() == 7, "ragdoll must have 7 limbs");
        ensure!(
            rag_init.constraint_ids.len() == 6 && sim.world.constraint_count() == 6,
            "ragdoll must have 6 active constraints"
        );
        let ragdoll_bodies = sim.world.jolt_live_body_count();
        ensure!(
            ragdoll_bodies == pre_ragdoll_bodies - 1 + 7,
            "ragdoll handoff must destroy capsule and spawn exactly 7 limbs (before={pre_ragdoll_bodies}, after={ragdoll_bodies})"
        );
        let dual_ctrl_ragdoll = sim.world.step_character(
            &sim.character_id,
            CharacterInput {
                desired_velocity_xz: [1.0, 0.0],
                ..Default::default()
            },
            DEFAULT_FIXED_DT_SECONDS,
        );
        ensure!(
            matches!(
                dual_ctrl_ragdoll,
                Err(PhysicsError::InvalidParameter { .. })
            ),
            "dual control during ragdoll must be rejected"
        );

        let limb_pairs = [(0, 1), (1, 2), (1, 3), (1, 4), (0, 5), (0, 6)];
        let mut max_joint_distance_m = 0.0_f64;
        let mut adjacent_self_collisions = 0usize;
        for rag_tick in 0..90 {
            let t = sim.step_60hz("ragdoll_tumble", None, None)?;
            let rag = sim.ragdoll_state()?.context("missing active ragdoll")?;
            for &(a, b) in &limb_pairs {
                let pa = rag.limbs[a].body_state.position;
                let pb = rag.limbs[b].body_state.position;
                let d =
                    ((pa[0] - pb[0]).powi(2) + (pa[1] - pb[1]).powi(2) + (pa[2] - pb[2]).powi(2))
                        .sqrt();
                max_joint_distance_m = max_joint_distance_m.max(d);
                ensure!(d < 0.90, "ragdoll joint ({a},{b}) overstretched: {d:.3} m");
            }
            for c in sim.active_contacts() {
                let is_adj = limb_pairs.iter().any(|&(a, b)| {
                    let ea = &rag.limbs[a].entity_id;
                    let eb = &rag.limbs[b].entity_id;
                    (&c.entity_a == ea && &c.entity_b == eb)
                        || (&c.entity_a == eb && &c.entity_b == ea)
                });
                if is_adj {
                    adjacent_self_collisions += 1;
                }
            }

            if rag_tick == 48 {
                if let Some(r) = renderer.as_deref_mut() {
                    let pelvis = DVec3::from_array(rag.limbs[0].body_state.position);
                    let cam = Camera::look_at(
                        pelvis + DVec3::new(-4.8, 2.5, 4.4),
                        pelvis + DVec3::new(0.2, 0.1, -0.3),
                        48.0,
                        aspect,
                    );
                    let (m, _) =
                        capture_milestone(r, &sim, args, out_root, "04_ragdoll_impact", cam, None)?;
                    milestones.push(m);
                }
            }
            record_step(&sim, t, &mut telemetry, &mut vehicle_trace, &mut digests)?;
        }
        ensure!(
            adjacent_self_collisions == 0,
            "adjacent ragdoll limbs self-collided {adjacent_self_collisions} times"
        );

        // Phase 7: Recover control -> verify 0 leaked constraints/bodies -> walk again!
        let recovered = sim.recover_from_ragdoll()?;
        ensure!(
            recovered.control_state == CharacterControlState::Walking,
            "expected Walking after recovery"
        );
        ensure!(
            sim.world.constraint_count() == 0,
            "constraints leaked after ragdoll recovery"
        );
        ensure!(
            sim.world.jolt_live_body_count() == pre_ragdoll_bodies,
            "ragdoll bodies leaked after recovery"
        );

        let rec_start = recovered.position;
        for _ in 0..60 {
            let t = sim.step_60hz(
                "post_recovery_walk",
                None,
                Some(CharacterInput {
                    desired_velocity_xz: [0.0, 2.0],
                    jump_velocity_y: 0.0,
                    rotation: None,
                }),
            )?;
            record_step(&sim, t, &mut telemetry, &mut vehicle_trace, &mut digests)?;
        }
        let rec_end = sim.character_state()?.position;
        let rec_dist =
            ((rec_end[0] - rec_start[0]).powi(2) + (rec_end[2] - rec_start[2]).powi(2)).sqrt();
        ensure!(
            rec_dist >= 1.0,
            "recovered character did not walk freely (dist={rec_dist:.3} m)"
        );

        let (debug_messages, adapter) = match renderer {
            Some(r) => (r.messages(), json!(r.adapter())),
            None => (Vec::new(), json!(null)),
        };

        let fwd_end = quat_rotate_vec3(stop_state.rotation, [0.0, 0.0, 1.0]);
        let summary = json!({
            "total_ticks": telemetry.len(),
            "speed_bump_peak_suspension_compression": speed_bump_peak_compression,
            "ramp_max_chassis_y_m": max_chassis_y,
            "max_vehicle_speed_mps": max_speed_mps,
            "crossed_x256": crossed_x256,
            "crossed_z256": crossed_z256,
            "touched_ground_chunk_1_0": touched_ground_chunk_1_0,
            "braking_start_pos": b_start,
            "braking_stop_pos": b_end,
            "braking_distance_m": braking_distance_m,
            "stopped_speed_mps": stop_state.speed_mps,
            "stopped_forward_xz": [fwd_end[0], fwd_end[2]],
            "exit_foot_position": exit_state.position,
            "climbed_0_15m_curb": climbed_curb_0_15m,
            "climbed_0_30m_plaza_stair": climbed_plaza_0_30m,
            "max_character_foot_y_m": max_char_foot_y,
            "impact_prop_collision_detected": impact_detected,
            "ragdoll_limbs": 7,
            "ragdoll_constraints": 6,
            "ragdoll_max_joint_distance_m": max_joint_distance_m,
            "ragdoll_adjacent_self_collisions": adjacent_self_collisions,
            "post_recovery_walk_distance_m": rec_dist,
            "zero_dual_control_verified": true,
            "zero_duplicate_bodies_verified": true,
            "initial_live_bodies": initial_bodies,
            "seated_live_bodies": seated_bodies,
            "ragdoll_live_bodies": ragdoll_bodies,
            "recovered_live_bodies": sim.world.jolt_live_body_count(),
            "final_constraints": sim.world.constraint_count(),
        });

        Ok(ScenarioRunResult {
            telemetry,
            vehicle_trace,
            digests,
            summary,
            milestones,
            sedan_pick: sedan_pick.unwrap_or(json!(null)),
            debug_messages,
            adapter,
        })
    }

    fn compare_digests(
        base: &[DeterminismTickDigest],
        cand: &[DeterminismTickDigest],
        run_idx: usize,
    ) -> Option<Value> {
        if base.len() != cand.len() {
            return Some(json!({
                "run_index": run_idx,
                "field": "len",
                "detail": format!("{} != {}", base.len(), cand.len()),
            }));
        }
        for (a, b) in base.iter().zip(cand.iter()) {
            if a.tick != b.tick
                || a.phase != b.phase
                || a.control_mode != b.control_mode
                || a.char_pos_bits != b.char_pos_bits
                || a.char_rot_bits != b.char_rot_bits
                || a.prop_pos_bits != b.prop_pos_bits
                || a.ragdoll_pelvis_bits != b.ragdoll_pelvis_bits
            {
                return Some(json!({
                    "run_index": run_idx,
                    "tick": a.tick,
                    "phase": a.phase,
                    "detail": format!("{a:?} != {b:?}"),
                }));
            }
        }
        None
    }

    fn capture_m13_ramp(cli: &Cli, args: &DemoV03Args, out_root: &Path) -> Result<Value> {
        let dir = out_root.join("build-m13");
        let manifest = gpu::bake(&args.m13_world, &dir)?;
        let instances = load_baked_instances(&dir, &manifest)?;

        let mut world = JoltPhysicsWorld::new(WorldConfig::default())?;
        let mut bodies = Vec::new();
        for inst in &instances {
            let Some(phys) = &inst.physics else {
                continue;
            };
            let pos = [
                inst.world_position.x,
                inst.world_position.y,
                inst.world_position.z,
            ];
            let he = match &phys.collider {
                Some(PhysicsColliderShape::Box { half_extents }) => {
                    [half_extents.x, half_extents.y, half_extents.z]
                }
                _ => [
                    inst.half_extents.x,
                    inst.half_extents.y,
                    inst.half_extents.z,
                ],
            };
            let mut desc = match phys.body_kind {
                PhysicsBodyKind::Static => BodyDesc::static_box(&inst.entity_id, pos, he),
                PhysicsBodyKind::Dynamic => {
                    BodyDesc::dynamic_box(&inst.entity_id, pos, he, phys.mass.unwrap_or(15.0))
                }
                PhysicsBodyKind::Kinematic => BodyDesc::static_box(&inst.entity_id, pos, he),
            };
            desc.shape = ColliderShape::Box { half_extents: he };
            desc.rotation = inst.rotation;
            desc.restitution = phys.restitution;
            desc.friction = phys.friction;
            desc = desc.with_locked_rotation(phys.lock_rotation);
            bodies.push(desc);
        }
        world.add_bodies_sorted(&bodies)?;

        for _ in 0..55 {
            world.step_fixed_60hz()?;
        }

        let mut records = Vec::new();
        let mut rotations = BTreeMap::new();
        let mut dbg = CollisionDebugData::default();
        for inst in &instances {
            let st = world.body_state(&inst.entity_id)?;
            let pos = DVec3::from_array(st.position);
            records.push(make_entity_record(
                &inst.entity_id,
                &inst.asset,
                &inst.mesh_hash,
                pos,
                inst.half_extents,
                st.rotation,
                inst.color,
                manifest.chunk_size,
                &manifest.chunks,
            ));
            rotations.insert(inst.entity_id.clone(), st.rotation);
            let is_static = inst
                .physics
                .as_ref()
                .is_none_or(|p| p.body_kind == PhysicsBodyKind::Static);
            if inst.entity_id != "static_floor" {
                dbg.shapes.push(DebugShape::Obb {
                    center: pos,
                    half_extents: inst.half_extents,
                    rotation: st.rotation,
                    is_static,
                });
            }
        }
        for c in world.active_contacts() {
            dbg.shapes.push(DebugShape::Contact {
                point: DVec3::from_array(c.world_point_a),
                normal: DVec3::from_array(c.world_normal),
                depth: c.penetration_depth,
            });
        }

        let adapter =
            resolve_adapter_selection(cli.adapter.as_deref(), cli.adapter_luid.as_deref())?;
        let library = Library::open(&dir, &manifest)?;
        let mut renderer =
            Renderer::new(library, &adapter, !cli.no_debug_layer, cli.gbv, 192 << 20)?;
        renderer.update_with_rotations(
            &records,
            &rotations,
            &manifest.chunks,
            &Sources::default(),
        )?;
        renderer.set_collision_debug(dbg);

        let box_st = world.body_state("tumbling_box")?;
        let target = DVec3::from_array(box_st.position);
        let cam = Camera::look_at(
            DVec3::new(22.0, 7.5, 42.0),
            DVec3::new(33.5, 2.2, 32.0),
            44.0,
            args.width as f32 / args.height as f32,
        );
        let view = demo_view(args, cam);
        let frame = renderer.capture(&view)?;
        frame.verify()?;
        let pick = check_pick(&frame, &view, "tumbling_box")?;
        let dest = out_root.join("milestones").join("05_m13_ramp_tumble");
        let files = frame.export(&view, &dest)?;
        let rel_files: BTreeMap<_, _> = files
            .into_iter()
            .map(|(ch, p)| {
                (
                    ch,
                    Path::new("milestones").join("05_m13_ramp_tumble").join(p),
                )
            })
            .collect();
        let messages = renderer.messages();
        ensure!(
            messages.is_empty(),
            "M13 capture DX12 diagnostics: {messages:?}"
        );

        Ok(json!({
            "label": "05_m13_ramp_tumble",
            "tick": 55,
            "tumbling_box_position": [target.x, target.y, target.z],
            "tumbling_box_rotation": box_st.rotation,
            "tumbling_box_angular_velocity": box_st.angular_velocity,
            "pick": pick,
            "channels": rel_files,
            "debug_messages": messages,
        }))
    }

    pub fn execute(cli: &Cli, args: &DemoV03Args) -> Result<()> {
        gpu::fresh(&args.out)?;
        let build_dir = args.out.join("build");
        let manifest = gpu::bake(&args.world, &build_dir)?;
        let instances = load_baked_instances(&build_dir, &manifest)?;

        let track_path = args
            .track
            .clone()
            .or_else(|| DriveTrackFile::default_path_for_world(&args.world))
            .context("could not find v03_drive_track.json; specify --track")?;
        let track = DriveTrackFile::load(&track_path)?;

        // Copy recorded input track into output directory for self-contained reproducibility.
        fs::write(
            args.out.join("input_track.json"),
            serde_json::to_vec_pretty(&track)?,
        )?;

        let adapter =
            resolve_adapter_selection(cli.adapter.as_deref(), cli.adapter_luid.as_deref())?;
        let (vehicle_id, character_id) = crate::drive_sim::detect_actors(&instances);
        let mut library = Library::open(&build_dir, &manifest)?;
        register_dynamic_visual_ids(&mut library, vehicle_id.as_deref(), character_id.as_deref());
        let mut renderer =
            Renderer::new(library, &adapter, !cli.no_debug_layer, cli.gbv, 192 << 20)?;

        let boot_sim = DriveSim::from_baked(manifest.clone(), instances.clone())?;
        let (init_records, init_rots) = boot_sim.initial_scene_records(true);
        renderer.update_with_rotations(
            &init_records,
            &init_rots,
            &manifest.chunks,
            &Sources::default(),
        )?;
        drop(boot_sim);

        // Run 1: Full clean-launch scenario with RTX hardware milestone screenshots + pixel pick.
        let run1 = run_full_scenario(
            &manifest,
            &instances,
            &track,
            Some(&mut renderer),
            args,
            &args.out,
        )?;
        ensure!(
            run1.debug_messages.is_empty(),
            "demo-v03 DX12 diagnostics: {:?}",
            run1.debug_messages
        );

        // Runs 2 & 3: Headless bit-exact determinism verification across all phases.
        let run2 = run_full_scenario(&manifest, &instances, &track, None, args, &args.out)?;
        let run3 = run_full_scenario(&manifest, &instances, &track, None, args, &args.out)?;

        let v_diff_2 = compare_vehicle_traces(&run1.vehicle_trace, &run2.vehicle_trace, 2);
        let v_diff_3 = compare_vehicle_traces(&run1.vehicle_trace, &run3.vehicle_trace, 3);
        let d_diff_2 = compare_digests(&run1.digests, &run2.digests, 2);
        let d_diff_3 = compare_digests(&run1.digests, &run3.digests, 3);
        let first_diff = v_diff_2
            .as_ref()
            .map(|d| json!(d))
            .or_else(|| v_diff_3.as_ref().map(|d| json!(d)))
            .or(d_diff_2.clone())
            .or(d_diff_3.clone());
        let determinism = json!({
            "runs": 3,
            "ticks_compared": run1.telemetry.len(),
            "diffs": usize::from(first_diff.is_some()),
            "exact_match": first_diff.is_none(),
            "first_diff": first_diff,
        });
        ensure!(
            first_diff.is_none(),
            "3x replay determinism diverged: {determinism}"
        );

        let m13 = if !args.no_m13 && args.m13_world.exists() {
            Some(capture_m13_ramp(cli, args, &args.out)?)
        } else {
            None
        };

        fs::write(
            args.out.join("telemetry.json"),
            serde_json::to_vec_pretty(&run1.telemetry)?,
        )?;
        fs::write(
            args.out.join("determinism_3x.json"),
            serde_json::to_vec_pretty(&determinism)?,
        )?;

        let report = json!({
            "world": args.world,
            "revision": manifest.world_revision,
            "adapter": run1.adapter,
            "physics_backend": DriveSim::backend_metadata(),
            "summary": run1.summary,
            "determinism_3x": determinism,
            "sedan_pixel_pick": run1.sedan_pick,
            "milestones": run1.milestones,
            "m13_ramp_capture": m13,
            "debug_messages": run1.debug_messages,
            "all_checks_passed": true,
        });
        fs::write(
            args.out.join("report.json"),
            serde_json::to_vec_pretty(&report)?,
        )?;

        if cli.json {
            println!("{report}");
        } else {
            println!(
                "V0.3 DEMO PASS  rev={}  ticks={}  3x_diffs=0  ramp_max_y={:.2}m  stop_dist={:.2}m  milestones={}  {}",
                manifest.world_revision,
                run1.telemetry.len(),
                run1.summary["ramp_max_chassis_y_m"].as_f64().unwrap_or(0.0),
                run1.summary["braking_distance_m"].as_f64().unwrap_or(0.0),
                run1.milestones.len() + usize::from(m13.is_some()),
                args.out.join("report.json").display()
            );
        }
        Ok(())
    }
}
