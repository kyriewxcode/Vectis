#![cfg(windows)]
mod support;

use serde_json::{json, Value};
use std::{fs, path::Path};
use support::Client;
use vectis_math::{DVec3, OrthoCamera, Vec3};

fn copy_dir_files(src: &Path, dst: &Path, rel_paths: &[&str]) {
    for rel in rel_paths {
        let from = src.join(rel);
        let to = dst.join(rel);
        if let Some(parent) = to.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::copy(&from, &to)
            .unwrap_or_else(|e| panic!("copy {} -> {} failed: {e}", from.display(), to.display()));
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
fn m12_m13_live_mcp_jolt_frozen_snapshots_camera_capture_and_missing_chunk() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let repo_examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let mut server = Client::new();

    // --- M12: examples/physics_box over live MCP + isolated vectis-worker ---
    let box_dir = root.join("physics_box");
    copy_dir_files(
        &repo_examples.join("physics_box"),
        &box_dir,
        &[
            "world.vworld",
            "layers/base_physics.vlayer",
            "layers/physics_override.vlayer",
        ],
    );
    let box_build = box_dir.join("build");
    let box_snaps = root.join("box_snaps");
    let baked_box = server.call(
        "build",
        json!({"world_file": box_dir.join("world.vworld"), "build_dir": box_build}),
    );

    let run_box = |server: &mut Client, tick: u64| -> Value {
        server.call(
            "session_run",
            json!({
                "snapshot_root": box_snaps,
                "build_dir": box_build,
                "world_revision": baked_box["world_revision"],
                "adapter": {"mode": "warp"},
                "target_tick": tick,
                "physics": {"enabled": true, "backend": "jolt", "fixed_dt_hz": 60}
            }),
        )["snapshot"]
            .take()
    };

    // Frozen snapshots at ticks 0, 15, and 180 + 3x determinism repeat on tick 180.
    let s0 = run_box(&mut server, 0);
    let s15 = run_box(&mut server, 15);
    let s180_a = run_box(&mut server, 180);
    let s180_b = run_box(&mut server, 180);
    let s180_c = run_box(&mut server, 180);
    assert_eq!(s180_a["logic_hash"], s180_b["logic_hash"]);
    assert_eq!(s180_a["logic_hash"], s180_c["logic_hash"]);
    assert_eq!(s180_a["physics_backend"]["backend"], "jolt");

    // Verify tick 180 box bottom error <= 0.01 m and |vy| <= 0.01 m/s.
    let find_ent = |snap: &Value, id: &str| -> Value {
        snap["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["entity_id"] == id)
            .cloned()
            .unwrap()
    };
    let b0 = find_ent(&s0, "falling_box");
    let b15 = find_ent(&s15, "falling_box");
    let b180 = find_ent(&s180_a, "falling_box");
    assert!((b0["position"]["y"].as_f64().unwrap() - 2.5).abs() < 1e-9);
    assert!(b15["position"]["y"].as_f64().unwrap() < 2.4);
    assert!(b180["aabb"]["min"]["y"].as_f64().unwrap().abs() <= 0.01);
    assert!(
        s180_a["entity_physics"]["falling_box"]["linear_velocity"]["y"]
            .as_f64()
            .unwrap()
            .abs()
            <= 0.01
    );
    assert_eq!(s180_a["entity_physics"]["falling_box"]["grounded"], true);

    // Worker has exited after each `session_run`. Now call `vectis_camera_capture` on the
    // frozen tick 15 & tick 180 snapshots and confirm simulation does NOT advance!
    let cam = side_camera(32.0, 1.5, 32.0);
    let before_json_15 = fs::read(
        box_snaps
            .join(s15["snapshot_id"].as_str().unwrap())
            .join("snapshot.json"),
    )
    .unwrap();
    let cap15 = server.call(
        "camera_capture",
        json!({
            "snapshot_root": box_snaps,
            "snapshot_id": s15["snapshot_id"],
            "action": "capture",
            "adapter": {"mode": "warp"},
            "views": [{
                "name": "side15",
                "width": 128,
                "height": 128,
                "channels": ["rgb", "entity_id"],
                "camera": cam
            }]
        }),
    );
    let after_json_15 = fs::read(
        box_snaps
            .join(s15["snapshot_id"].as_str().unwrap())
            .join("snapshot.json"),
    )
    .unwrap();
    assert_eq!(
        before_json_15, after_json_15,
        "camera_capture on frozen snapshot must not mutate or advance simulation"
    );

    let cap180 = server.call(
        "camera_capture",
        json!({
            "snapshot_root": box_snaps,
            "snapshot_id": s180_a["snapshot_id"],
            "action": "capture",
            "adapter": {"mode": "warp"},
            "views": [{
                "name": "side180",
                "width": 128,
                "height": 128,
                "channels": ["rgb", "entity_id"],
                "camera": cam
            }]
        }),
    );

    // Pixel pick hits SAME `falling_box` at DIFFERENT heights on tick 15 vs tick 180!
    let pos15 = DVec3::new(
        b15["position"]["x"].as_f64().unwrap(),
        b15["position"]["y"].as_f64().unwrap(),
        b15["position"]["z"].as_f64().unwrap(),
    );
    let pos180 = DVec3::new(
        b180["position"]["x"].as_f64().unwrap(),
        b180["position"]["y"].as_f64().unwrap(),
        b180["position"]["z"].as_f64().unwrap(),
    );
    let (px15, py15, _) = cam.project_world_to_pixel(pos15, 128, 128);
    let (px180, py180, _) = cam.project_world_to_pixel(pos180, 128, 128);
    assert!(py180 > py15 + 20);

    let pick15 = server.call(
        "pick",
        json!({
            "snapshot_root": box_snaps,
            "snapshot_id": s15["snapshot_id"],
            "view_id": cap15["views"][0]["view_id"],
            "x": px15,
            "y": py15,
            "field_path": "physics.mass"
        }),
    );
    assert_eq!(pick15["entity_id"], "falling_box");
    assert_eq!(pick15["effective_value"], 10.0);
    assert!(pick15["provenance"]["file"]
        .as_str()
        .unwrap()
        .ends_with("base_physics.vlayer"));

    let pick180 = server.call(
        "pick",
        json!({
            "snapshot_root": box_snaps,
            "snapshot_id": s180_a["snapshot_id"],
            "view_id": cap180["views"][0]["view_id"],
            "x": px180,
            "y": py180,
            "field_path": "position.y"
        }),
    );
    assert_eq!(pick180["entity_id"], "falling_box");
    assert!((pick180["effective_value"].as_f64().unwrap() - 0.5).abs() <= 0.01);

    // Raycast on tick 15 vs tick 180 hits same entity at different distances.
    let ray_q = json!({
        "kind": "raycast",
        "origin": {"x": 32.0, "y": 10.0, "z": 32.0},
        "direction": {"x": 0.0, "y": -1.0, "z": 0.0},
        "max_distance": 20.0
    });
    let r15 = server.call(
        "spatial_query",
        json!({"snapshot_root": box_snaps, "snapshot_id": s15["snapshot_id"], "query": ray_q}),
    );
    let r180 = server.call(
        "spatial_query",
        json!({"snapshot_root": box_snaps, "snapshot_id": s180_a["snapshot_id"], "query": ray_q}),
    );
    assert_eq!(r15["hits"][0]["entity_a"], "falling_box");
    assert_eq!(r180["hits"][0]["entity_a"], "falling_box");
    assert!(
        r180["hits"][0]["ray_distance"].as_f64().unwrap()
            > r15["hits"][0]["ray_distance"].as_f64().unwrap() + 1.0
    );

    // Independent runtime physics_state, initial_params, and KDL source provenance via ecs_inspect.
    let inspected = server.call(
        "ecs_inspect",
        json!({
            "snapshot_root": box_snaps,
            "snapshot_id": s180_a["snapshot_id"],
            "entity_id": "falling_box"
        }),
    );
    let ie = &inspected["entities"][0];
    assert_eq!(ie["initial_params"]["position"]["y"], 2.5);
    assert_eq!(ie["physics_state"]["grounded"], true);
    assert!(ie["fields"]
        .as_array()
        .unwrap()
        .iter()
        .any(|f| f["field_path"] == "physics.restitution"
            && f["provenance"]["file"]
                .as_str()
                .unwrap()
                .ends_with("base_physics.vlayer")));

    // Missing-chunk spatial query on multi-chunk `cross_chunk_edit` preserves complete=false + missing_chunks.
    let multi_dir = root.join("cross_chunk_edit");
    copy_dir_files(
        &repo_examples.join("cross_chunk_edit"),
        &multi_dir,
        &[
            "world.vworld",
            "layers/base_city.vlayer",
            "layers/props_override.vlayer",
        ],
    );
    let multi_build = multi_dir.join("build");
    let multi_baked = server.call(
        "build",
        json!({"world_file": multi_dir.join("world.vworld"), "build_dir": multi_build}),
    );
    let partial_snap = server.call(
        "session_run",
        json!({
            "snapshot_root": root.join("multi_snaps"),
            "build_dir": multi_build,
            "world_revision": multi_baked["world_revision"],
            "load_chunks": [{"x": 0, "z": 0}],
            "allow_backfill": false,
            "target_tick": 10,
            "adapter": {"mode": "warp"}
        }),
    )["snapshot"]
        .take();
    let partial_q = server.call(
        "spatial_query",
        json!({
            "snapshot_root": root.join("multi_snaps"),
            "snapshot_id": partial_snap["snapshot_id"],
            "query": {
                "kind": "region",
                "region": {
                    "min": {"x": 240.0, "y": -5.0, "z": 110.0},
                    "max": {"x": 280.0, "y": 40.0, "z": 150.0}
                }
            }
        }),
    );
    assert_eq!(partial_q["complete"], false);
    assert!(!partial_q["missing_chunks"].as_array().unwrap().is_empty());

    // --- M13: examples/physics_ramp real Jolt tumbling box over live MCP ---
    let ramp_dir = root.join("physics_ramp");
    copy_dir_files(
        &repo_examples.join("physics_ramp"),
        &ramp_dir,
        &[
            "world.vworld",
            "layers/base_ramp.vlayer",
            "layers/ramp_override.vlayer",
        ],
    );
    let ramp_build = ramp_dir.join("build");
    let ramp_snaps = root.join("ramp_snaps");
    let baked_ramp = server.call(
        "build",
        json!({"world_file": ramp_dir.join("world.vworld"), "build_dir": ramp_build}),
    );
    let ramp_snap_23 = server.call(
        "session_run",
        json!({
            "snapshot_root": ramp_snaps,
            "build_dir": ramp_build,
            "world_revision": baked_ramp["world_revision"],
            "adapter": {"mode": "warp"},
            "target_tick": 23,
            "physics": {"enabled": true, "backend": "jolt", "fixed_dt_hz": 60}
        }),
    )["snapshot"]
        .take();
    let ang_v_23 = &ramp_snap_23["entity_physics"]["tumbling_box"]["angular_velocity"];
    let ang_mag_23 = (ang_v_23["x"].as_f64().unwrap().powi(2)
        + ang_v_23["y"].as_f64().unwrap().powi(2)
        + ang_v_23["z"].as_f64().unwrap().powi(2))
    .sqrt();
    eprintln!("[V03_M13_MCP] tick23_ang_mag={ang_mag_23:.4} rad/s ang_v={ang_v_23}");
    let ramp_snap = server.call(
        "session_run",
        json!({
            "snapshot_root": ramp_snaps,
            "build_dir": ramp_build,
            "world_revision": baked_ramp["world_revision"],
            "adapter": {"mode": "warp"},
            "target_tick": 90,
            "physics": {"enabled": true, "backend": "jolt", "fixed_dt_hz": 60}
        }),
    )["snapshot"]
        .take();
    let tbox = find_ent(&ramp_snap, "tumbling_box");
    assert!(tbox["position"]["y"].as_f64().unwrap() < 4.5);
    assert!(ramp_snap["entity_rotations"]["tumbling_box"].is_array());
    assert_ne!(
        ramp_snap["entity_rotations"]["tumbling_box"],
        ramp_snap["initial_entity_params"]["tumbling_box"]["rotation"],
        "tumbling_box orientation must change during ramp impact/descent"
    );
    assert!(
        ang_mag_23 > 0.1,
        "expected non-zero tumbling angular velocity on ramp impact at tick 23, got {ang_v_23}"
    );
}

#[test]
fn m18_live_mcp_driving_city_pick_trace_edit_replay_undo_loop() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let repo_examples = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples");
    let city_dir = root.join("driving_city");
    copy_dir_files(
        &repo_examples.join("driving_city"),
        &city_dir,
        &[
            "world.vworld",
            "layers/roads_and_obstacles.vlayer",
            "layers/buildings.vlayer",
            "layers/vehicles.vlayer",
            "layers/vehicle_override.vlayer",
            "tracks/v03_drive_track.json",
        ],
    );

    let build_dir = city_dir.join("build");
    let snap_root = root.join("driving_snaps");
    let track_path = city_dir.join("tracks/v03_drive_track.json");
    let override_path = city_dir.join("layers/vehicle_override.vlayer");
    let original_override_bytes = fs::read(&override_path).unwrap();
    let world_file = city_dir.join("world.vworld");
    let mut server = Client::new();

    // 1. Initial build of `examples/driving_city`.
    let build_base = server.call(
        "build",
        json!({"world_file": world_file, "build_dir": build_dir}),
    );
    let rev_base = build_base["world_revision"].as_str().unwrap().to_owned();

    // 2. Run real JoltPhysics with recorded `v03_drive_track.json` over the X=82 m speed bump (tick 280).
    let run_drive = |server: &mut Client, revision: &str| -> Value {
        server.call(
            "session_run",
            json!({
                "snapshot_root": snap_root,
                "build_dir": build_dir,
                "world_revision": revision,
                "adapter": {"mode": "warp"},
                "target_tick": 280,
                "physics": {"enabled": true, "backend": "jolt", "fixed_dt_hz": 60},
                "physics_input_track": track_path
            }),
        )
    };

    let base_res = run_drive(&mut server, &rev_base);
    let base_snap = &base_res["snapshot"];
    let base_telem = &base_res["vehicle_telemetry"]["sedan_01"];
    assert!(
        base_telem.is_object(),
        "vehicle_telemetry['sedan_01'] must be exported: {base_res}"
    );
    let base_wheels = base_telem["wheels"].as_array().unwrap();
    assert_eq!(base_wheels.len(), 4);
    assert!(
        base_wheels.iter().any(|w| w["grounded"] == true),
        "sedan_01 must have grounded wheels: {base_telem}"
    );
    assert!(
        base_telem["speed_mps"].as_f64().unwrap() > 1.0,
        "sedan_01 should accelerate along driving track: {base_telem}"
    );

    let sedan_pos = |snap: &Value| -> DVec3 {
        let e = snap["entities"]
            .as_array()
            .unwrap()
            .iter()
            .find(|e| e["entity_id"] == "sedan_01")
            .expect("sedan_01 in snapshot");
        DVec3::new(
            e["position"]["x"].as_f64().unwrap(),
            e["position"]["y"].as_f64().unwrap(),
            e["position"]["z"].as_f64().unwrap(),
        )
    };
    let base_pos = sedan_pos(base_snap);
    assert!(
        base_pos.x > 65.0,
        "sedan_01 must drive forward along +X from x=48.0, got x={}",
        base_pos.x
    );

    // 3. Capture top-down WARP MRT view centered on simulated `sedan_01` and pixel-pick
    //    `physics.suspension.stiffness` -> trace exact KDL provenance to `layers/vehicles.vlayer`!
    let cap = server.call(
        "camera_capture",
        json!({
            "snapshot_root": snap_root,
            "snapshot_id": base_snap["snapshot_id"],
            "action": "capture",
            "adapter": {"mode": "warp"},
            "views": [{
                "name": "sedan_top",
                "width": 128,
                "height": 128,
                "channels": ["rgb", "entity_id"],
                "camera": OrthoCamera::top_down(base_pos.x, 15.0, base_pos.z, 8.0, 8.0, 0.1, 40.0)
            }]
        }),
    );
    let pick = server.call(
        "pick",
        json!({
            "snapshot_root": snap_root,
            "snapshot_id": base_snap["snapshot_id"],
            "view_id": cap["views"][0]["view_id"],
            "x": 64,
            "y": 64,
            "field_path": "physics.suspension.stiffness"
        }),
    );
    assert_eq!(pick["hit"], true);
    assert_eq!(pick["entity_id"], "sedan_01");
    assert_eq!(pick["effective_value"], 2.2);
    assert!(
        pick["provenance"]["file"]
            .as_str()
            .unwrap()
            .ends_with("vehicles.vlayer"),
        "expected provenance in vehicles.vlayer, got {pick}"
    );

    // Also verify `vectis_ecs_inspect` exposes vehicle_telemetry, physics_state, and untouched initial_params.
    let insp_base = server.call(
        "ecs_inspect",
        json!({
            "snapshot_root": snap_root,
            "snapshot_id": base_snap["snapshot_id"],
            "entity_id": "sedan_01",
            "fields": ["physics.suspension.stiffness", "position.x"]
        }),
    );
    let ie = &insp_base["entities"][0];
    assert_eq!(ie["initial_params"]["position"]["x"], 48.0);
    assert!(ie["vehicle_telemetry"]["wheels"].is_array());

    // 4. Edit `layers/vehicle_override.vlayer` (`stiffness 2.2 -> 4.5`), incremental `vectis_build`
    //    (0 Rust recompile!), replay SAME driving input track, verify measurable delta!
    fs::write(
        &override_path,
        r#"schema_version 1
override "sedan_01" {
    physics {
        suspension {
            stiffness 4.5
        }
    }
}
"#,
    )
    .unwrap();
    let build_stiff = server.call(
        "build",
        json!({"world_file": world_file, "build_dir": build_dir}),
    );
    assert_eq!(build_stiff["incremental"], true);
    assert_eq!(build_stiff["rust_rebuilt"], false);
    assert_eq!(build_stiff["shaders_recompiled"], false);
    let rev_stiff = build_stiff["world_revision"].as_str().unwrap().to_owned();
    assert_ne!(rev_stiff, rev_base);

    let stiff_res = run_drive(&mut server, &rev_stiff);
    let stiff_snap = &stiff_res["snapshot"];
    let stiff_telem = &stiff_res["vehicle_telemetry"]["sedan_01"];
    let stiff_pos = sedan_pos(stiff_snap);

    let dy = (stiff_pos.y - base_pos.y).abs();
    let max_susp_delta = base_telem["wheels"]
        .as_array()
        .unwrap()
        .iter()
        .zip(stiff_telem["wheels"].as_array().unwrap())
        .map(|(a, b)| {
            (a["suspension_compression"].as_f64().unwrap()
                - b["suspension_compression"].as_f64().unwrap())
            .abs()
        })
        .fold(0.0_f64, f64::max);

    eprintln!(
        "[V03_M18_MCP_LOOP] base_pos=({:.3},{:.4},{:.3}) stiff_pos=({:.3},{:.4},{:.3}) dy={:.4}m max_susp_delta={:.4}",
        base_pos.x,
        base_pos.y,
        base_pos.z,
        stiff_pos.x,
        stiff_pos.y,
        stiff_pos.z,
        dy,
        max_susp_delta
    );
    assert_ne!(
        stiff_snap["logic_hash"], base_snap["logic_hash"],
        "stiffness 2.2 -> 4.5 must measurably change logic_hash"
    );
    assert!(
        dy > 0.01 || max_susp_delta > 0.02,
        "expected measurable chassis/suspension delta from stiffness 2.2 -> 4.5 (dy={dy}, max_susp_delta={max_susp_delta})"
    );

    let insp_stiff = server.call(
        "ecs_inspect",
        json!({
            "snapshot_root": snap_root,
            "snapshot_id": stiff_snap["snapshot_id"],
            "entity_id": "sedan_01",
            "fields": ["physics.suspension.stiffness"]
        }),
    );
    let stiff_field = &insp_stiff["entities"][0]["fields"][0];
    assert_eq!(stiff_field["value"], 4.5);
    assert!(stiff_field["provenance"]["file"]
        .as_str()
        .unwrap()
        .ends_with("vehicle_override.vlayer"));

    // 5. Undo override (restore exact original `layers/vehicle_override.vlayer`), incremental
    //    `vectis_build`, replay SAME driving input track -> BIT-EXACT match back to baseline!
    fs::write(&override_path, &original_override_bytes).unwrap();
    let build_undo = server.call(
        "build",
        json!({"world_file": world_file, "build_dir": build_dir}),
    );
    assert_eq!(build_undo["incremental"], true);
    assert_eq!(build_undo["rust_rebuilt"], false);
    assert_eq!(
        build_undo["world_revision"].as_str().unwrap(),
        rev_base,
        "reverting override must reproduce exact baseline world_revision"
    );

    let undo_res = run_drive(&mut server, &rev_base);
    let undo_snap = &undo_res["snapshot"];
    let undo_telem = &undo_res["vehicle_telemetry"]["sedan_01"];
    assert_eq!(
        undo_snap["logic_hash"], base_snap["logic_hash"],
        "undo replay must bit-exact match baseline logic_hash"
    );
    assert_eq!(sedan_pos(undo_snap), base_pos);
    assert_eq!(
        undo_snap["entity_physics"]["sedan_01"],
        base_snap["entity_physics"]["sedan_01"]
    );
    assert_eq!(undo_telem, base_telem);
}
