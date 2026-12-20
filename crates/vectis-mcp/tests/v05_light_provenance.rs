#![cfg(windows)]
//! V0.5 M28 real stdio JSON-RPC 2.0 `vectis-mcp` end-to-end test:
//! 1. Validate, build, and capture a compact multi-light world with a fault override layer.
//! 2. Verify `vectis_pick` returns `light_provenance` identifying the dominant fault light ID,
//!    radiance/color shift, `shadow_factor` (with `fixture_entity` self-ignore & wall occlusion),
//!    and exact `.vlayer` file/line/col provenance; verify `vectis_ecs_inspect` light listing.
//! 3. Remove the fault override -> incremental `vectis_build` asserts zero geometry/mesh/material/
//!    texture/chunk writes and `rust_rebuilt == false`.
//! 4. Re-run `vectis_session_run` -> verify restored base light provenance & RGB change, verify
//!    old `snap1` remains queryable with old fault values, and verify `vectis_ecs_inspect` with
//!    `compare_snapshot_id=snap1` reports exact light field diffs.
//! 5. Restore fault override (undo) -> incremental `vectis_build` (0 asset/chunk writes) ->
//!    re-run asserts exact baseline `world_revision`, `logic_hash`, and RGB PNG SHA-256.

mod support;

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use support::Client;
use vectis_protocol::{
    CaptureViewRequest, DiagnosticChannel, LightKind, PerspectiveCamera, PickResult,
    SessionRunReport, WorldBuildReport, WorldValidateReport,
};
use vectis_world::sha256_hex;

const WORLD_KDL: &str = r#"schema_version 1
chunk_size 256.0
units "meters"

lighting {
    sun_angle azimuth=135.0 elevation=-6.0
}

layers {
    layer "base_scene" path="layers/base_scene.vlayer"
    layer "lights_dusk" path="layers/lights_dusk.vlayer"
    layer "lamp_fault_override" path="layers/lamp_fault_override.vlayer"
}
"#;

const BASE_SCENE_KDL: &str = r#"schema_version 1

entity "plaza_ground" {
    asset "builtin:box"
    position x=0.0 y=-0.5 z=0.0
    half_extents x=12.0 y=0.5 z=12.0
    color r=0.85 g=0.85 b=0.85
}

entity "lamp_fixture_01" {
    asset "builtin:box"
    position x=0.0 y=4.0 z=0.0
    half_extents x=0.35 y=0.35 z=0.35
    color r=0.4 g=0.4 b=0.4
}

entity "occluder_wall" {
    asset "builtin:box"
    position x=3.0 y=1.5 z=0.0
    half_extents x=0.25 y=2.0 z=3.0
    color r=0.4 g=0.4 b=0.4
}
"#;

const LIGHTS_DUSK_KDL: &str = r#"schema_version 1

light "plaza_lamp_01" {
    kind "point"
    position x=0.0 y=4.0 z=0.0
    color r=1.0 g=0.72 b=0.34
    intensity 420.0
    range 18.0
    cast_shadows #true
    shadow_bias 0.004
    source_radius 0.14
    enabled #true
    fixture_entity "lamp_fixture_01"
}

light "plaza_lamp_02" {
    kind "spot"
    position x=-4.0 y=4.0 z=0.0
    color r=1.0 g=0.80 b=0.50
    intensity 180.0
    range 18.0
    direction x=0.707107 y=-0.707107 z=0.0
    inner_cone_deg 20.0
    outer_cone_deg 55.0
    cast_shadows #true
    shadow_bias 0.004
    source_radius 0.10
    enabled #true
}

light "occluded_lamp_03" {
    kind "point"
    position x=6.0 y=2.5 z=0.0
    color r=0.2 g=0.3 b=1.0
    intensity 800.0
    range 18.0
    cast_shadows #true
    shadow_bias 0.004
    source_radius 0.10
    enabled #true
}
"#;

const FAULT_OVERRIDE_KDL: &str = "schema_version 1\n\noverride \"plaza_lamp_01\" {\n    intensity 2500.0\n    color r=0.10 g=1.00 b=0.15\n}\n";
const CLEAN_OVERRIDE_KDL: &str = "schema_version 1\n";

fn write_test_world(world_dir: &Path) -> (PathBuf, PathBuf) {
    let layers_dir = world_dir.join("layers");
    fs::create_dir_all(&layers_dir).unwrap();
    let world_file = world_dir.join("world.vworld");
    let override_file = layers_dir.join("lamp_fault_override.vlayer");
    fs::write(&world_file, WORLD_KDL).unwrap();
    fs::write(layers_dir.join("base_scene.vlayer"), BASE_SCENE_KDL).unwrap();
    fs::write(layers_dir.join("lights_dusk.vlayer"), LIGHTS_DUSK_KDL).unwrap();
    fs::write(&override_file, FAULT_OVERRIDE_KDL).unwrap();
    (world_file, override_file)
}

fn dusk_view() -> CaptureViewRequest {
    let mut v = CaptureViewRequest::perspective(
        "cam_dusk",
        256,
        256,
        PerspectiveCamera {
            eye: [0.0, 2.5, 6.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_deg: 50.0,
            near: 0.1,
            far: 200.0,
        },
        vec![DiagnosticChannel::Rgb, DiagnosticChannel::EntityId],
    );
    v.extra_channels = vec!["local_direct".to_string(), "shadow_mask".to_string()];
    v
}

fn run_dusk_session(
    mcp: &mut Client,
    build_dir: &Path,
    snapshot_root: &Path,
    adapter: &Value,
) -> SessionRunReport {
    let raw = mcp.call(
        "session_run",
        json!({
            "build_dir": build_dir,
            "snapshot_root": snapshot_root,
            "mode": "replay",
            "seed": 42,
            "target_tick": 1,
            "adapter": adapter,
            "enable_debug_layer": true,
            "rendering": {
                "shadows": true,
                "local_lights": true,
                "soft_shadows": true,
                "local_shadows": true,
                "ibl_mode": "split_sum"
            },
            "views": [dusk_view()],
        }),
    );
    serde_json::from_value(raw).expect("deserialize SessionRunReport")
}

#[test]
fn v05_light_provenance_edit_repair_diff_and_undo_over_live_mcp() {
    let temp = tempfile::tempdir().expect("tempdir");
    let root = temp.path();
    let world_dir = root.join("world");
    let build_dir = root.join("build");
    let snapshot_root = root.join("snapshots");

    let (world_file, override_file) = write_test_world(&world_dir);
    let mut mcp = Client::new();
    let adapter = if std::env::var_os("CI").is_some() {
        json!({"mode": "warp"})
    } else {
        json!({"mode": "high_performance"})
    };

    // -------------------------------------------------------------------------
    // Step 1: Validate, build, capture fault baseline -> pick & ecs_inspect
    // -------------------------------------------------------------------------
    let val: WorldValidateReport =
        serde_json::from_value(mcp.call("world_validate", json!({ "world_file": world_file })))
            .expect("deserialize WorldValidateReport");
    assert!(val.valid, "world invalid: {:?}", val.issues);
    assert_eq!(val.entity_count, 3);
    assert_eq!(val.light_count, 3);

    let b1: WorldBuildReport = serde_json::from_value(mcp.call(
        "build",
        json!({
            "world_file": world_file,
            "build_dir": build_dir,
            "full_rebake": false
        }),
    ))
    .expect("deserialize WorldBuildReport b1");
    assert!(!b1.rust_rebuilt);

    let run1 = run_dusk_session(&mut mcp, &build_dir, &snapshot_root, &adapter);
    let snap1_id = run1.snapshot.snapshot_id.clone();
    let view1 = &run1.snapshot.views[0];
    assert!(run1.snapshot.debug_layer_messages.is_empty());
    assert_eq!(run1.snapshot.local_lights().len(), 3);
    assert!(view1.extra_channels.contains_key("local_direct"));
    assert!(view1.extra_channels.contains_key("shadow_mask"));

    let rgb1_bytes = fs::read(view1.channels.get(&DiagnosticChannel::Rgb).unwrap()).unwrap();
    let rgb1_sha = sha256_hex(&rgb1_bytes);

    let pick1: PickResult = serde_json::from_value(mcp.call(
        "pick",
        json!({
            "snapshot_root": snapshot_root,
            "snapshot_id": snap1_id,
            "view_id": view1.view_id,
            "x": 128,
            "y": 128
        }),
    ))
    .expect("deserialize PickResult pick1");
    assert!(pick1.hit);
    assert_eq!(pick1.entity_id.as_deref(), Some("plaza_ground"));

    let lp1 = pick1
        .light_provenance
        .as_ref()
        .expect("light_provenance must be populated");
    assert_eq!(
        lp1.dominant_local_light_id.as_deref(),
        Some("plaza_lamp_01")
    );
    assert!(
        lp1.gpu_shadow_mask.is_some(),
        "gpu_shadow_mask should be read back when shadow_mask extra channel is captured"
    );
    assert_eq!(lp1.contributors.len(), 3);

    let dom1 = &lp1.contributors[0];
    assert_eq!(dom1.light_id, "plaza_lamp_01");
    assert_eq!(dom1.kind, LightKind::Point);
    assert!(
        (dom1.shadow_factor - 1.0).abs() < 1e-6,
        "fixture_entity self-ignore must keep plaza_lamp_01 unoccluded, got {}",
        dom1.shadow_factor
    );
    assert!(dom1.contribution_share > 0.90);
    assert!(
        dom1.shadowed_radiance_rgb[1] > dom1.shadowed_radiance_rgb[0] * 5.0,
        "fault override must produce strongly green-dominant radiance: {:?}",
        dom1.shadowed_radiance_rgb
    );
    let int_prov1 = dom1
        .intensity_provenance
        .as_ref()
        .expect("intensity provenance");
    assert_eq!(int_prov1.layer, "lamp_fault_override");
    assert_eq!(
        int_prov1.file.file_name().and_then(|s| s.to_str()),
        Some("lamp_fault_override.vlayer")
    );
    assert_eq!(int_prov1.start_line, 4);
    assert!(int_prov1.start_col > 1);
    let col_prov1 = dom1.color_provenance.as_ref().expect("color provenance");
    assert_eq!(col_prov1.layer, "lamp_fault_override");
    assert_eq!(col_prov1.start_line, 5);
    assert!(!dom1.source_stale);

    let occ1 = lp1
        .contributors
        .iter()
        .find(|c| c.light_id == "occluded_lamp_03")
        .expect("occluded_lamp_03 contributor");
    assert_eq!(occ1.shadow_factor, 0.0, "occluder_wall must block lamp 03");

    // Inspect lights via `vectis_ecs_inspect` (all lights + single `light_id` filter).
    let inspect_all1 = mcp.call(
        "ecs_inspect",
        json!({
            "snapshot_root": snapshot_root,
            "snapshot_id": snap1_id
        }),
    );
    assert_eq!(inspect_all1["lights"].as_array().unwrap().len(), 3);

    let inspect_hero1 = mcp.call(
        "ecs_inspect",
        json!({
            "snapshot_root": snapshot_root,
            "snapshot_id": snap1_id,
            "light_id": "plaza_lamp_01"
        }),
    );
    assert!(inspect_hero1["entities"].as_array().unwrap().is_empty());
    assert_eq!(inspect_hero1["lights"].as_array().unwrap().len(), 1);
    assert_eq!(inspect_hero1["lights"][0]["spec"]["intensity"], 2500.0);
    assert_eq!(
        inspect_hero1["lights"][0]["spec"]["color"],
        json!([0.1, 1.0, 0.15])
    );

    // -------------------------------------------------------------------------
    // Step 2: Remove fault override -> incremental build (ZERO asset/chunk writes)
    // -------------------------------------------------------------------------
    fs::write(&override_file, CLEAN_OVERRIDE_KDL).unwrap();

    let b2: WorldBuildReport = serde_json::from_value(mcp.call(
        "build",
        json!({
            "world_file": world_file,
            "build_dir": build_dir,
            "full_rebake": false
        }),
    ))
    .expect("deserialize WorldBuildReport b2");
    assert!(b2.incremental);
    assert!(!b2.rust_rebuilt);
    assert_eq!(b2.geometries_written, 0);
    assert_eq!(b2.shared_meshes_written, 0);
    assert_eq!(b2.materials_written, 0);
    assert_eq!(b2.textures_written, 0);
    assert!(
        b2.updated_chunks.is_empty(),
        "light-only edit must not rewrite any chunks, got {:?}",
        b2.updated_chunks
    );
    assert_ne!(b2.world_revision, b1.world_revision);

    // -------------------------------------------------------------------------
    // Step 3: Re-run -> verify clean light provenance, RGB changed, old snap1 readable,
    // and cross-snapshot light diff via `vectis_ecs_inspect(compare_snapshot_id=snap1)`.
    // -------------------------------------------------------------------------
    let run2 = run_dusk_session(&mut mcp, &build_dir, &snapshot_root, &adapter);
    let snap2_id = run2.snapshot.snapshot_id.clone();
    let view2 = &run2.snapshot.views[0];
    assert!(run2.snapshot.debug_layer_messages.is_empty());
    assert_ne!(run2.snapshot.logic_hash, run1.snapshot.logic_hash);

    let rgb2_bytes = fs::read(view2.channels.get(&DiagnosticChannel::Rgb).unwrap()).unwrap();
    let rgb2_sha = sha256_hex(&rgb2_bytes);
    assert_ne!(
        rgb2_sha, rgb1_sha,
        "repairing overexposed green light override must change rendered RGB output"
    );

    let pick2: PickResult = serde_json::from_value(mcp.call(
        "pick",
        json!({
            "snapshot_root": snapshot_root,
            "snapshot_id": snap2_id,
            "view_id": view2.view_id,
            "x": 128,
            "y": 128
        }),
    ))
    .expect("deserialize PickResult pick2");
    let lp2 = pick2.light_provenance.as_ref().unwrap();
    assert_eq!(
        lp2.dominant_local_light_id.as_deref(),
        Some("plaza_lamp_01")
    );
    let dom2 = &lp2.contributors[0];
    assert_eq!(
        dom2.intensity_provenance.as_ref().unwrap().layer,
        "lights_dusk"
    );
    assert_eq!(dom2.color_provenance.as_ref().unwrap().layer, "lights_dusk");
    assert!(!dom2.source_stale);
    assert!(
        lp1.total_local_radiance_rgb[1] > lp2.total_local_radiance_rgb[1] * 4.0,
        "clean radiance green channel should drop sharply from fault ({:?} vs {:?})",
        lp1.total_local_radiance_rgb,
        lp2.total_local_radiance_rgb
    );

    // Old snap1 MUST remain queryable and still report fault values (now marked source_stale).
    let pick1_again: PickResult = serde_json::from_value(mcp.call(
        "pick",
        json!({
            "snapshot_root": snapshot_root,
            "snapshot_id": snap1_id,
            "view_id": view1.view_id,
            "x": 128,
            "y": 128
        }),
    ))
    .expect("old snap1 pick must still succeed");
    let lp1_again = pick1_again.light_provenance.as_ref().unwrap();
    assert_eq!(
        lp1_again.contributors[0]
            .intensity_provenance
            .as_ref()
            .unwrap()
            .layer,
        "lamp_fault_override"
    );
    assert!(lp1_again.contributors[0].source_stale);
    assert_eq!(
        lp1_again.total_local_radiance_rgb,
        lp1.total_local_radiance_rgb
    );

    // Cross-snapshot light diff: compare snap2 against snap1.
    let diff = mcp.call(
        "ecs_inspect",
        json!({
            "snapshot_root": snapshot_root,
            "snapshot_id": snap2_id,
            "light_id": "plaza_lamp_01",
            "compare_snapshot_id": snap1_id
        }),
    );
    assert_eq!(diff["compare_snapshot_id"], snap1_id);
    assert_eq!(diff["lights"][0]["spec"]["intensity"], 420.0);
    let changes = diff["changes"].as_array().expect("changes array");
    let int_change = changes
        .iter()
        .find(|c| c["light_id"] == "plaza_lamp_01" && c["field_path"] == "intensity")
        .expect("expected intensity change in diff");
    assert_eq!(int_change["before"]["value"], 2500.0);
    assert_eq!(int_change["after"]["value"], 420.0);
    assert_eq!(
        int_change["before"]["provenance"]["layer"],
        "lamp_fault_override"
    );
    assert_eq!(int_change["after"]["provenance"]["layer"], "lights_dusk");
    assert!(
        changes
            .iter()
            .any(|c| c["light_id"] == "plaza_lamp_01" && c["field_path"] == "color"),
        "expected color change in diff: {changes:?}"
    );

    // -------------------------------------------------------------------------
    // Step 4: Restore fault override (undo) -> incremental build (0 writes) ->
    // exact baseline world_revision, logic_hash, and RGB SHA-256!
    // -------------------------------------------------------------------------
    fs::write(&override_file, FAULT_OVERRIDE_KDL).unwrap();

    let b3: WorldBuildReport = serde_json::from_value(mcp.call(
        "build",
        json!({
            "world_file": world_file,
            "build_dir": build_dir,
            "full_rebake": false
        }),
    ))
    .expect("deserialize WorldBuildReport b3");
    assert!(b3.incremental);
    assert!(!b3.rust_rebuilt);
    assert_eq!(b3.geometries_written, 0);
    assert_eq!(b3.shared_meshes_written, 0);
    assert_eq!(b3.materials_written, 0);
    assert_eq!(b3.textures_written, 0);
    assert!(b3.updated_chunks.is_empty());
    assert_eq!(
        b3.world_revision, b1.world_revision,
        "undoing light override must restore exact baseline world_revision"
    );

    let run3 = run_dusk_session(&mut mcp, &build_dir, &snapshot_root, &adapter);
    assert!(run3.snapshot.debug_layer_messages.is_empty());
    assert_eq!(
        run3.snapshot.logic_hash, run1.snapshot.logic_hash,
        "undoing light override must restore exact baseline logic_hash"
    );
    let rgb3_bytes = fs::read(
        run3.snapshot.views[0]
            .channels
            .get(&DiagnosticChannel::Rgb)
            .unwrap(),
    )
    .unwrap();
    let rgb3_sha = sha256_hex(&rgb3_bytes);
    assert_eq!(
        rgb3_sha, rgb1_sha,
        "undoing light override must restore byte-identical RGB PNG SHA-256"
    );

    // Snap2 (clean) also remains queryable after undo!
    let inspect_snap2 = mcp.call(
        "ecs_inspect",
        json!({
            "snapshot_root": snapshot_root,
            "snapshot_id": snap2_id,
            "light_id": "plaza_lamp_01"
        }),
    );
    assert_eq!(inspect_snap2["lights"][0]["spec"]["intensity"], 420.0);
}
