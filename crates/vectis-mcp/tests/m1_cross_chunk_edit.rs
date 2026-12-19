//! Full M1 end-to-end acceptance suite executed over a live `vectis-mcp` stdio JSON-RPC 2.0
//! server driving isolated `vectis-worker` processes on `examples/cross_chunk_edit`.
//!
//! Covers all 5 main assertions, full-vs-incremental equivalence, missing-chunk completeness,
//! worker kill-before-publish recovery on the SAME MCP connection, and timing breakdown.

use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::OnceLock;
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use vectis_math::{ChunkCoord, DVec3, OrthoCamera};
use vectis_protocol::{
    AdapterSelection, CaptureViewRequest, DiagnosticChannel, PickResult, ProtocolError,
    SessionRunReport, SpatialQueryKind, SpatialQueryResult, WorldBuildReport, WorldValidateReport,
};
use vectis_world::{load_baked_chunk, load_world_manifest};

static WORKER_BIN: OnceLock<PathBuf> = OnceLock::new();

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn ensure_worker_exe() -> PathBuf {
    WORKER_BIN
        .get_or_init(|| {
            let mcp_exe = PathBuf::from(env!("CARGO_BIN_EXE_vectis-mcp"));
            let exe_name = if cfg!(windows) {
                "vectis-worker.exe"
            } else {
                "vectis-worker"
            };
            if let Some(dir) = mcp_exe.parent() {
                let candidate = dir.join(exe_name);
                if candidate.is_file() {
                    return candidate;
                }
            }
            let status = Command::new("cargo")
                .args(["build", "-p", "vectis-app", "--bin", "vectis-worker"])
                .current_dir(workspace_root())
                .status()
                .expect("build vectis-worker");
            assert!(status.success(), "cargo build vectis-worker failed");

            let built = mcp_exe.parent().expect("mcp bin dir").join(exe_name);
            assert!(
                built.is_file(),
                "expected built vectis-worker at {}",
                built.display()
            );
            built
        })
        .clone()
}

struct LiveMcpClient {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl LiveMcpClient {
    fn spawn() -> Self {
        let mcp_exe = PathBuf::from(env!("CARGO_BIN_EXE_vectis-mcp"));
        let worker_exe = ensure_worker_exe();

        let mut child = Command::new(&mcp_exe)
            .env("VECTIS_WORKER_EXE", &worker_exe)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn vectis-mcp");

        let stdin = child.stdin.take().expect("mcp stdin");
        let stdout = BufReader::new(child.stdout.take().expect("mcp stdout"));

        let mut client = Self {
            child,
            stdin,
            stdout,
            next_id: 1,
        };

        let init = client.rpc("initialize", json!({}));
        assert_eq!(init["serverInfo"]["name"], "vectis-mcp");
        client.notify("notifications/initialized", json!({}));

        let list = client.rpc("tools/list", json!({}));
        let tool_names: Vec<&str> = list["tools"]
            .as_array()
            .expect("tools array")
            .iter()
            .filter_map(|t| t["name"].as_str())
            .collect();
        for required in [
            "vectis_world_validate",
            "vectis_build",
            "vectis_session_run",
            "vectis_pick",
            "vectis_spatial_query",
            "vectis_ecs_inspect",
        ] {
            assert!(
                tool_names.contains(&required),
                "missing MCP tool {required}, got {tool_names:?}"
            );
        }

        client
    }

    fn notify(&mut self, method: &str, params: Value) {
        let msg = json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        });
        let line = serde_json::to_string(&msg).unwrap();
        writeln!(self.stdin, "{line}").expect("write mcp notification");
        self.stdin.flush().expect("flush mcp notification");
    }

    fn rpc(&mut self, method: &str, params: Value) -> Value {
        let id = self.next_id;
        self.next_id += 1;
        let msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        });
        let line = serde_json::to_string(&msg).unwrap();
        writeln!(self.stdin, "{line}").expect("write mcp request");
        self.stdin.flush().expect("flush mcp request");

        let mut resp_line = String::new();
        let n = self
            .stdout
            .read_line(&mut resp_line)
            .expect("read mcp response line");
        assert!(n > 0, "vectis-mcp closed stdout unexpectedly");
        let parsed: Value = serde_json::from_str(resp_line.trim()).expect("valid JSON-RPC");
        assert_eq!(parsed["id"], json!(id));
        assert!(
            parsed.get("error").is_none(),
            "unexpected JSON-RPC error: {parsed}"
        );
        parsed["result"].clone()
    }

    fn call_tool_raw(&mut self, name: &str, arguments: Value) -> (bool, Value) {
        let res = self.rpc(
            "tools/call",
            json!({
                "name": name,
                "arguments": arguments,
            }),
        );
        let is_error = res["isError"].as_bool().unwrap_or(false);
        let payload = res["structuredContent"].clone();
        (is_error, payload)
    }

    fn call_tool<T: serde::de::DeserializeOwned>(&mut self, name: &str, arguments: Value) -> T {
        let (is_error, payload) = self.call_tool_raw(name, arguments);
        assert!(
            !is_error,
            "MCP tool '{name}' returned error: {}",
            serde_json::to_string_pretty(&payload).unwrap()
        );
        serde_json::from_value(payload).expect("deserialize MCP tool payload")
    }
}

impl Drop for LiveMcpClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn copy_example_world(dst: &Path) {
    let src = workspace_root().join("examples").join("cross_chunk_edit");
    fs::create_dir_all(dst.join("layers")).unwrap();
    fs::copy(src.join("world.vworld"), dst.join("world.vworld")).unwrap();
    fs::copy(
        src.join("layers/base_city.vlayer"),
        dst.join("layers/base_city.vlayer"),
    )
    .unwrap();
    fs::copy(
        src.join("layers/props_override.vlayer"),
        dst.join("layers/props_override.vlayer"),
    )
    .unwrap();
}

fn m1_top_down_camera() -> OrthoCamera {
    OrthoCamera::top_down(256.0, 50.0, 128.0, 24.0, 24.0, 1.0, 100.0)
}

fn run_m1_session(
    mcp: &mut LiveMcpClient,
    build_dir: &Path,
    snapshot_root: &Path,
    load_chunks: Vec<ChunkCoord>,
    adapter: AdapterSelection,
    hold_ready_file: Option<PathBuf>,
) -> (bool, Value) {
    let view = CaptureViewRequest {
        name: "top_down".to_string(),
        width: 512,
        height: 512,
        camera: m1_top_down_camera(),
        channels: vec![DiagnosticChannel::Rgb, DiagnosticChannel::EntityId],
    };

    let mut args = json!({
        "build_dir": build_dir,
        "snapshot_root": snapshot_root,
        "mode": "replay",
        "seed": 42,
        "target_tick": 300,
        "load_chunks": load_chunks,
        "allow_backfill": false,
        "adapter": adapter,
        "enable_debug_layer": true,
        "views": [view],
        "spatial_query": SpatialQueryKind::OverlapAll { region: None },
    });

    if let Some(rf) = hold_ready_file {
        args["hold_before_publish_ready_file"] = json!(rf);
        args["hold_before_publish_ms"] = json!(15_000);
    }

    mcp.call_tool_raw("vectis_session_run", args)
}

#[test]
fn m1_cross_chunk_edit_full_acceptance_over_live_mcp() {
    let root = std::env::temp_dir().join(format!("vectis_m1_acceptance_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let world_dir = root.join("world");
    let build_inc = root.join("build_inc");
    let build_full = root.join("build_full");
    let snapshots = root.join("snapshots");
    copy_example_world(&world_dir);

    let world_file = world_dir.join("world.vworld");
    let ov_file = world_dir.join("layers/props_override.vlayer");

    let cam = m1_top_down_camera();
    let (qx, qy, _) = cam.project_world_to_pixel(DVec3::new(252.0, 12.0, 128.0), 512, 512);
    let (px, py, _) = cam.project_world_to_pixel(DVec3::new(260.0, 12.0, 128.0), 512, 512);
    let (qx, qy) = (qx as u32, qy as u32);
    let (px, py) = (px as u32, py as u32);

    let mut mcp = LiveMcpClient::spawn();
    let adapter = if std::env::var_os("CI").is_some() {
        AdapterSelection::Warp
    } else {
        AdapterSelection::HighPerformance
    };
    let two_chunks = vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)];

    // -------------------------------------------------------------------------
    // Assertion 1: Validate, build baseline, capture at tick 300, pick Q & P
    // -------------------------------------------------------------------------
    let val: WorldValidateReport =
        mcp.call_tool("vectis_world_validate", json!({ "world_file": world_file }));
    assert!(val.valid, "baseline world invalid: {:?}", val.issues);
    assert_eq!(val.entity_count, 2);
    assert_eq!(val.chunk_count, 2);

    let b0: WorldBuildReport = mcp.call_tool(
        "vectis_build",
        json!({
            "world_file": world_file,
            "build_dir": build_inc,
            "full_rebake": false
        }),
    );
    assert!(!b0.rust_rebuilt);
    assert_eq!(b0.total_entities, 2);
    assert_eq!(b0.total_chunks, 2);
    assert_eq!(b0.shared_meshes_written, 1);

    let (err0, val0) = run_m1_session(
        &mut mcp,
        &build_inc,
        &snapshots,
        two_chunks.clone(),
        adapter.clone(),
        None,
    );
    assert!(!err0, "baseline session_run failed: {val0}");
    let run0: SessionRunReport = serde_json::from_value(val0).unwrap();
    let snap0 = &run0.snapshot;
    let view0 = &snap0.views[0];
    assert!(
        snap0.debug_layer_messages.is_empty(),
        "DX12 Debug Layer messages: {:?}",
        snap0.debug_layer_messages
    );
    assert_eq!(snap0.tick, 300);

    let sq0 = run0.spatial_result.as_ref().expect("inline spatial result");
    assert!(sq0.complete);
    assert!(sq0.missing_chunks.is_empty());
    assert!(sq0.hits.is_empty(), "baseline A & B must not overlap");

    // Pick Q -> building_a, position.x == 252.0 in base_city.vlayer
    let pick_q0: PickResult = mcp.call_tool(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap0.snapshot_id,
            "view_id": view0.view_id,
            "x": qx,
            "y": qy,
            "field_path": "position.x"
        }),
    );
    assert!(pick_q0.hit, "Q ({qx},{qy}) must hit building_a");
    let discovered_id = pick_q0.entity_id.clone().expect("entity_id");
    assert_eq!(discovered_id, "building_a");
    assert_eq!(pick_q0.effective_value, Some(json!(252.0)));
    let prov_q0 = pick_q0
        .provenance
        .as_ref()
        .expect("provenance for position.x");
    assert_eq!(prov_q0.layer, "base_city");
    assert!(prov_q0.file.ends_with("base_city.vlayer"));
    assert!(!pick_q0.source_stale);

    // Pick P -> background (ID 0)
    let pick_p0: PickResult = mcp.call_tool(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap0.snapshot_id,
            "view_id": view0.view_id,
            "x": px,
            "y": py
        }),
    );
    assert!(!pick_p0.hit, "P ({px},{py}) must be background before edit");
    assert_eq!(pick_p0.short_id, 0);

    // Negative check: out-of-bounds pixel & mismatched view_id must error explicitly.
    let (oob_err, _) = mcp.call_tool_raw(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap0.snapshot_id,
            "view_id": view0.view_id,
            "x": 999,
            "y": 999
        }),
    );
    assert!(oob_err, "out-of-bounds pick must return error");
    let (bad_view_err, _) = mcp.call_tool_raw(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap0.snapshot_id,
            "view_id": "view-nonexistent",
            "x": qx,
            "y": qy
        }),
    );
    assert!(bad_view_err, "mismatched view_id must return error");

    let baseline_logic_hash = snap0.logic_hash.clone();
    let baseline_mesh_hash = snap0
        .entities
        .iter()
        .find(|e| e.entity_id == discovered_id)
        .unwrap()
        .mesh_hash
        .clone();

    // -------------------------------------------------------------------------
    // Assertion 2: Agent overrides position.x = 260.0 using discovered EntityId
    // -------------------------------------------------------------------------
    let edit_feedback_start = Instant::now();
    fs::write(
        &ov_file,
        format!("schema_version 1\n\noverride \"{discovered_id}\" {{\n    position x=260.0\n}}\n"),
    )
    .unwrap();

    let b1: WorldBuildReport = mcp.call_tool(
        "vectis_build",
        json!({
            "world_file": world_file,
            "build_dir": build_inc,
            "full_rebake": false
        }),
    );
    assert!(b1.incremental);
    assert!(
        !b1.rust_rebuilt,
        "editing .vlayer must NOT trigger Rust compile"
    );
    assert_eq!(
        b1.updated_chunks,
        vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]
    );
    assert_eq!(b1.shared_meshes_reused, 1, "shared mesh must be reused");
    assert_eq!(b1.shared_meshes_written, 0);

    let m_inc = load_world_manifest(&build_inc, Some(&b1.world_revision)).unwrap();
    assert!(
        load_baked_chunk(&build_inc, &m_inc, ChunkCoord::new(0, 0))
            .unwrap()
            .is_none(),
        "old chunk (0,0) must have no building_a"
    );
    let c1 = load_baked_chunk(&build_inc, &m_inc, ChunkCoord::new(1, 0))
        .unwrap()
        .expect("chunk (1,0) must exist");
    let a_in_c1: Vec<_> = c1
        .instances
        .iter()
        .filter(|i| i.entity_id == discovered_id)
        .collect();
    assert_eq!(
        a_in_c1.len(),
        1,
        "new chunk (1,0) must hold exactly one copy of A"
    );
    assert_eq!(a_in_c1[0].mesh_hash, baseline_mesh_hash);

    // -------------------------------------------------------------------------
    // Assertion 3: Re-capture at tick 300, pick Q (bg) & P (A -> Override/Base), 0.5m overlap
    // -------------------------------------------------------------------------
    let (err1, val1) = run_m1_session(
        &mut mcp,
        &build_inc,
        &snapshots,
        two_chunks.clone(),
        adapter.clone(),
        None,
    );
    assert!(!err1, "edited session_run failed: {val1}");
    let run1: SessionRunReport = serde_json::from_value(val1).unwrap();
    let snap1 = &run1.snapshot;
    let view1 = &snap1.views[0];
    assert!(snap1.debug_layer_messages.is_empty());

    let pick_start = Instant::now();
    let pick_q1: PickResult = mcp.call_tool(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap1.snapshot_id,
            "view_id": view1.view_id,
            "x": qx,
            "y": qy
        }),
    );
    assert!(!pick_q1.hit, "Q must now be background");
    assert_eq!(pick_q1.short_id, 0);

    let pick_p1_x: PickResult = mcp.call_tool(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap1.snapshot_id,
            "view_id": view1.view_id,
            "x": px,
            "y": py,
            "field_path": "position.x"
        }),
    );
    assert!(pick_p1_x.hit, "P must now hit building_a");
    assert_eq!(pick_p1_x.entity_id.as_deref(), Some("building_a"));
    assert_eq!(pick_p1_x.effective_value, Some(json!(260.0)));
    assert_eq!(
        pick_p1_x.provenance.as_ref().unwrap().layer,
        "props_override"
    );

    let pick_p1_z: PickResult = mcp.call_tool(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap1.snapshot_id,
            "view_id": view1.view_id,
            "x": px,
            "y": py,
            "field_path": "position.z"
        }),
    );
    assert_eq!(pick_p1_z.entity_id.as_deref(), Some("building_a"));
    assert_eq!(pick_p1_z.effective_value, Some(json!(128.0)));
    assert_eq!(pick_p1_z.provenance.as_ref().unwrap().layer, "base_city");
    let pick_ms = pick_start.elapsed().as_millis();
    let total_feedback_ms = edit_feedback_start.elapsed().as_millis();

    let sq1: SpatialQueryResult = mcp.call_tool(
        "vectis_spatial_query",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap1.snapshot_id,
            "query": SpatialQueryKind::OverlapAll { region: None }
        }),
    );
    assert!(sq1.complete);
    assert!(sq1.missing_chunks.is_empty());
    assert_eq!(sq1.precision, "exact_box");
    assert_eq!(sq1.hits.len(), 1);
    let hit = &sq1.hits[0];
    let ov = hit.overlap_extents.expect("overlap extents");
    assert!(
        (ov.x - 0.5).abs() < 1e-12,
        "expected exact 0.5m X overlap, got {}",
        ov.x
    );
    assert!((hit.aabb_a.min.x - 259.0).abs() < 1e-12);
    assert!((hit.aabb_a.max.x - 261.0).abs() < 1e-12);

    // Print developer feedback latency breakdown per M1 spec.
    eprintln!(
        "[M1 Timing Breakdown] total_edit_to_pick={}ms | bake={}ms | load={}ms | sim={}ms | render_readback={}ms | spatial={}ms | pick={}ms",
        total_feedback_ms,
        b1.bake_ms,
        snap1.timings_ms.load_world_ms,
        snap1.timings_ms.simulate_ms,
        snap1.timings_ms.render_readback_ms,
        snap1.timings_ms.spatial_query_ms,
        pick_ms
    );

    // -------------------------------------------------------------------------
    // Assertion 4: Full rebake matches incremental build 100%
    // -------------------------------------------------------------------------
    let b_full: WorldBuildReport = mcp.call_tool(
        "vectis_build",
        json!({
            "world_file": world_file,
            "build_dir": build_full,
            "full_rebake": true
        }),
    );
    let m_full = load_world_manifest(&build_full, Some(&b_full.world_revision)).unwrap();
    assert_eq!(m_inc.world_revision, m_full.world_revision);
    assert_eq!(m_inc.chunks, m_full.chunks);
    assert_eq!(m_inc.entity_chunk_index, m_full.entity_chunk_index);
    assert_eq!(m_inc.shared_meshes, m_full.shared_meshes);

    let (err_full, val_full) = run_m1_session(
        &mut mcp,
        &build_full,
        &snapshots,
        two_chunks.clone(),
        adapter.clone(),
        None,
    );
    assert!(!err_full, "full-rebake session_run failed: {val_full}");
    let run_full: SessionRunReport = serde_json::from_value(val_full).unwrap();
    assert_eq!(run_full.snapshot.logic_hash, snap1.logic_hash);
    assert_eq!(run_full.spatial_result.as_ref().unwrap().hits, sq1.hits);

    // -------------------------------------------------------------------------
    // Assertion 5: Undo override -> Q hits A, P bg, provenance Base, no overlap, baseline hash!
    // -------------------------------------------------------------------------
    fs::write(&ov_file, "schema_version 1\n").unwrap();

    // Verify stale detection on snap1's override provenance after undo edit!
    let stale_check: PickResult = mcp.call_tool(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap1.snapshot_id,
            "view_id": view1.view_id,
            "x": px,
            "y": py,
            "field_path": "position.x"
        }),
    );
    assert!(
        stale_check.source_stale,
        "picking historical snap1 after editing props_override.vlayer must flag source_stale=true"
    );

    let b2: WorldBuildReport = mcp.call_tool(
        "vectis_build",
        json!({
            "world_file": world_file,
            "build_dir": build_inc,
            "full_rebake": false
        }),
    );
    assert!(!b2.rust_rebuilt);
    assert_eq!(b2.shared_meshes_reused, 1);

    let (err2, val2) = run_m1_session(
        &mut mcp,
        &build_inc,
        &snapshots,
        two_chunks.clone(),
        adapter.clone(),
        None,
    );
    assert!(!err2, "undo session_run failed: {val2}");
    let run2: SessionRunReport = serde_json::from_value(val2).unwrap();
    let snap2 = &run2.snapshot;
    let view2 = &snap2.views[0];
    assert_eq!(
        snap2.logic_hash, baseline_logic_hash,
        "after undo, logic_hash must match exact baseline"
    );

    let pick_q2: PickResult = mcp.call_tool(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap2.snapshot_id,
            "view_id": view2.view_id,
            "x": qx,
            "y": qy,
            "field_path": "position.x"
        }),
    );
    assert!(pick_q2.hit);
    assert_eq!(pick_q2.entity_id.as_deref(), Some("building_a"));
    assert_eq!(pick_q2.effective_value, Some(json!(252.0)));
    assert_eq!(pick_q2.provenance.as_ref().unwrap().layer, "base_city");

    let pick_p2: PickResult = mcp.call_tool(
        "vectis_pick",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": snap2.snapshot_id,
            "view_id": view2.view_id,
            "x": px,
            "y": py
        }),
    );
    assert!(!pick_p2.hit);
    assert_eq!(pick_p2.short_id, 0);

    let sq2 = run2.spatial_result.as_ref().unwrap();
    assert!(sq2.complete);
    assert!(sq2.hits.is_empty(), "overlap must disappear after undo");
    let a_restored = snap2
        .entities
        .iter()
        .find(|e| e.entity_id == "building_a")
        .unwrap();
    assert_eq!(a_restored.home_chunk, ChunkCoord::new(0, 0));

    // -------------------------------------------------------------------------
    // Exception Test 1: Missing chunk with backfill disabled -> complete=false + missing_chunks
    // -------------------------------------------------------------------------
    let (err_miss, val_miss) = run_m1_session(
        &mut mcp,
        &build_inc,
        &snapshots,
        vec![ChunkCoord::new(0, 0)], // intentionally omit chunk (1,0)
        adapter.clone(),
        None,
    );
    assert!(!err_miss, "missing-chunk session_run failed: {val_miss}");
    let run_miss: SessionRunReport = serde_json::from_value(val_miss).unwrap();
    let sq_miss: SpatialQueryResult = mcp.call_tool(
        "vectis_spatial_query",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": run_miss.snapshot.snapshot_id,
            "query": SpatialQueryKind::OverlapAll { region: None }
        }),
    );
    assert!(
        !sq_miss.complete,
        "missing chunk query MUST report complete=false"
    );
    assert_eq!(sq_miss.missing_chunks, vec![ChunkCoord::new(1, 0)]);

    // -------------------------------------------------------------------------
    // Exception Test 2: Kill Worker before snapshot publish -> WORKER_EXITED,
    // unpublished snapshot invisible, SAME MCP connection recovers with identical logic_hash!
    // -------------------------------------------------------------------------
    let ready_file = root.join("kill_before_publish.ready");
    let ready_clone = ready_file.clone();
    let killer = thread::spawn(move || {
        let start = Instant::now();
        while !ready_clone.is_file() {
            if start.elapsed() > Duration::from_secs(15) {
                panic!("timed out waiting for worker ready_file before publish");
            }
            thread::sleep(Duration::from_millis(15));
        }
        let content = fs::read_to_string(&ready_clone).expect("read ready_file");
        let (pid_str, snap_id) = content
            .trim()
            .split_once(':')
            .expect("ready_file format <pid>:<snapshot_id>");
        let pid: u32 = pid_str.parse().expect("parse worker pid");
        let status = Command::new("taskkill")
            .args(["/F", "/PID", &pid.to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .expect("invoke taskkill");
        assert!(status.success(), "taskkill failed for pid {pid}");
        snap_id.to_string()
    });

    let (kill_is_err, kill_payload) = run_m1_session(
        &mut mcp,
        &build_inc,
        &snapshots,
        two_chunks.clone(),
        adapter.clone(),
        Some(ready_file),
    );
    let unpublished_snap_id = killer.join().expect("killer thread");
    assert!(kill_is_err, "killed worker must return MCP error");
    let kill_err: ProtocolError = serde_json::from_value(kill_payload).unwrap();
    assert_eq!(kill_err.code, vectis_protocol::ErrorCode::WorkerExited);

    // Unpublished snapshot must NOT be queryable!
    let (unpub_err, unpub_payload) = mcp.call_tool_raw(
        "vectis_spatial_query",
        json!({
            "snapshot_root": snapshots,
            "snapshot_id": unpublished_snap_id,
            "query": SpatialQueryKind::OverlapAll { region: None }
        }),
    );
    assert!(unpub_err, "unpublished snapshot must not be queryable");
    let unpub_pe: ProtocolError = serde_json::from_value(unpub_payload).unwrap();
    assert_eq!(unpub_pe.code, vectis_protocol::ErrorCode::SnapshotExpired);

    // Exact same live MCP stdio session immediately runs baseline again with new run_id!
    let (rec_err, rec_val) =
        run_m1_session(&mut mcp, &build_inc, &snapshots, two_chunks, adapter, None);
    assert!(
        !rec_err,
        "recovery run on same MCP session failed: {rec_val}"
    );
    let run_rec: SessionRunReport = serde_json::from_value(rec_val).unwrap();
    assert_ne!(run_rec.snapshot.run_id, snap0.run_id);
    assert_eq!(
        run_rec.snapshot.logic_hash, baseline_logic_hash,
        "recovered run on same MCP connection must match exact baseline logic_hash"
    );

    let _ = fs::remove_dir_all(&root);
}
