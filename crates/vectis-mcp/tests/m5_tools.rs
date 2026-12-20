#![cfg(windows)]
mod support;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    thread,
    time::{Duration, Instant},
};
use support::{sibling, Client};
use vectis_math::OrthoCamera;

struct Test {
    _temp: tempfile::TempDir,
    root: PathBuf,
    server: Client,
    bake: Value,
    session: Value,
}
impl Test {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_owned();
        let example = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/cross_chunk_edit");
        fs::create_dir(root.join("layers")).unwrap();
        for p in [
            "world.vworld",
            "layers/base_city.vlayer",
            "layers/props_override.vlayer",
        ] {
            fs::copy(example.join(p), root.join(p)).unwrap();
        }
        let mut server = Client::new();
        let bake = json!({"world_file":root.join("world.vworld"),"build_dir":root.join("build")});
        let report = server.call("build", bake.clone());
        let session = json!({"snapshot_root":root.join("history"),"build_dir":bake["build_dir"],
            "world_revision":report["world_revision"],"adapter":{"mode":"warp"}});
        Self {
            _temp: temp,
            root,
            server,
            bake,
            session,
        }
    }
    fn edit(&mut self, x: f64, y: f64) {
        fs::write(
            self.root.join("layers/props_override.vlayer"),
            format!(
                "schema_version 1\noverride \"building_a\" {{\n position x={x:.2} y={y:.2}\n}}\n"
            ),
        )
        .unwrap();
        let rev = self.server.call("build", self.bake.clone());
        self.session["world_revision"] = rev["world_revision"].clone();
    }
    fn run(&mut self) -> Value {
        self.server.call("session_run", self.session.clone())["snapshot"].take()
    }
    fn reference(&self, s: &Value) -> Value {
        json!({"snapshot_root":self.session["snapshot_root"],"snapshot_id":s["snapshot_id"]})
    }
    fn fail(&mut self, name: &str, args: Value, code: &str) -> Value {
        let mut r = self.server.request(name, args);
        assert_eq!(r["isError"], true, "should fail {name}");
        assert_eq!(
            r["structuredContent"]["code"], code,
            "{}",
            r["structuredContent"]
        );
        r["structuredContent"].take()
    }
    fn cli(&self, name: &str, args: &Value) -> Value {
        let file = self.root.join("args.json");
        fs::write(&file, serde_json::to_vec(args).unwrap()).unwrap();
        let out = Command::new(sibling("vectis"))
            .args(["tool", name, "--input"])
            .arg(file)
            .arg("--json")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn block(&mut self, name: &str, ms: u64, timeout: u64) -> (u64, PathBuf) {
        let mut args = self.session.clone();
        let ready = self.root.join(name);
        args["hold_before_publish_ready_file"] = json!(ready);
        args["hold_before_publish_ms"] = json!(ms);
        args["timeout_ms"] = json!(timeout);
        let id = self.server.start(
            "tools/call",
            json!({"name":"vectis_session_run","arguments":args}),
        );
        (id, ready)
    }
    fn cancel(&mut self, id: u64) {
        self.server
            .send(json!({"jsonrpc":"2.0","method":"notifications/cancelled",
            "params":{"requestId":id,"reason":"integration test"}}));
    }
    fn job_error(&mut self, id: u64, code: &str, pid: u32, sid: &str) {
        let reply = self.server.read();
        assert_eq!(reply["id"], id);
        let result = &reply["result"];
        assert_eq!(result["isError"], true);
        assert_eq!(result["structuredContent"]["code"], code, "{reply}");
        assert!(sid.contains(result["_meta"]["run_id"].as_str().unwrap()));
        let dir = self.root.join("history");
        assert!(!dir.join(sid).exists());
        assert!(fs::read_dir(&dir).unwrap().all(|i| !i
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".staging")));
        let output = Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .output()
            .unwrap();
        assert!(output.status.success());
        assert!(!String::from_utf8_lossy(&output.stdout).contains("vectis-worker"));
        assert_eq!(self.server.rpc("ping", json!({})), json!({}));
    }
}
fn ready(path: &Path) -> (u32, String) {
    let start = Instant::now();
    loop {
        if let Ok(input) = fs::read_to_string(path) {
            if let Some((pid, sid)) = input.split_once(':') {
                if sid.ends_with("-t300") {
                    return (pid.parse().unwrap(), sid.into());
                }
            }
        }
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "did not reach publication barrier"
        );
        thread::sleep(Duration::from_millis(10));
    }
}
fn view() -> Value {
    json!({"name":"test","width":128,"height":128,"channels":["rgb","entity_id"],
        "camera":OrthoCamera::top_down(252.,80.,128.,16.,16.,1.,160.)})
}

#[test]
fn m10_weather_history_and_meshlet_replay() {
    use std::collections::BTreeSet;
    let mut t = Test::new();
    let city = t.root.join("cloud_city");
    let build = city.join("cache");
    vectis_city::generate(&city, 256).unwrap();
    let baked = t.server.call(
        "build",
        json!({"world_file":city.join("world.vworld"),"build_dir":build}),
    );
    t.session["build_dir"] = json!(build);
    t.session["world_revision"] = baked["world_revision"].clone();
    t.session["weather"] = json!({"enabled":true,"coverage":1.2});
    t.fail("session_run", t.session.clone(), "INVALID_ARGUMENT");
    t.session["weather"] = json!({"enabled":true,"coverage":0.6,"time_seconds":27.5,"seed":91});
    t.session["rendering"] = json!({"virtual_geometry":true,"mesh_budget":0});
    t.fail("session_run", t.session.clone(), "INVALID_ARGUMENT");
    t.session["rendering"] =
        json!({"virtual_geometry":true,"mesh_budget":2097152,"dxr":true,"physical_sky":true});
    t.session["capture_tick"] = json!(120);
    t.session["target_tick"] = json!(300);
    let mut sky = OrthoCamera::top_down(1024., 80., 1024., 8192., 4096., 0.1, 5000.);
    sky.forward.y = 1.;
    let cameras = json!([
        {"name":"clouds", "width":121, "height":63, "camera":sky, "channels":["rgb","entity_id"]},
        view()
    ]);
    t.session["views"] = cameras.clone();
    let snap = t.run();
    assert_eq!(snap["tick"], 120);
    assert_eq!(snap["rendering"]["virtual_geometry"], true);
    assert_eq!(snap["rendering"]["mesh_budget"], 2097152);
    assert_eq!(snap["rendering"]["dxr"], true);
    for v in snap["views"].as_array().unwrap() {
        let path = &v["render_path"];
        assert_eq!(path["clouds"], true);
        for (flag, reason) in [("dxr", "DXR"), ("mesh_shaders", "Mesh Shader")] {
            assert!(
                path[flag] == true
                    || path["fallback"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|message| message.as_str().unwrap().contains(reason)),
                "{path}"
            );
        }
    }
    assert_eq!(
        snap["weather"],
        json!({"enabled":true,"coverage":0.6,"time_seconds":29.5,"seed":91})
    );
    let root = t
        .root
        .join("history")
        .join(snap["snapshot_id"].as_str().unwrap());
    let pack = root.join("render");
    let input: Value =
        serde_json::from_slice(&fs::read(root.join("replay.json")).unwrap()).unwrap();
    assert_eq!(input["session"]["weather"], t.session["weather"]);
    for shader in [
        "city.hlsl",
        "weather.hlsli",
        "mesh.hlsli",
        "raytracing.hlsli",
    ] {
        assert!(pack.join(shader).is_file());
    }
    // Verify that every near and far geometry has a complete, readable page
    // chain after moving the source build away from its original location.
    let moved = city.join("relocated");
    fs::rename(&build, &moved).unwrap();
    // The frozen manifest is adjacent to the render package, not a latest pointer.
    let world: vectis_world::WorldManifest =
        serde_json::from_slice(&fs::read(root.join("manifest.json")).unwrap()).unwrap();
    let catalog = vectis_world::load_asset_catalog(&pack, &world.world_revision).unwrap();
    let near: BTreeSet<_> = catalog
        .assets
        .values()
        .map(|a| a.geometry_hash.as_str())
        .collect();
    let far: BTreeSet<_> = world
        .dependencies
        .iter()
        .filter(|d| d.kind == "lod_geometry")
        .map(|d| d.sha256.as_str())
        .collect();
    assert!(!near.is_empty() && !far.is_empty());
    let mut pages = BTreeSet::new();
    let mut far_page = None;
    for dep in world
        .dependencies
        .iter()
        .filter(|d| d.kind == "meshlet_page")
    {
        let (id, _) = dep.name.split_once('.').unwrap();
        let path = pack.join(&dep.path);
        assert_eq!(
            vectis_world::sha256_hex(&fs::read(&path).unwrap()),
            dep.sha256
        );
        if far.contains(id) {
            far_page = Some(path);
        }
        pages.insert(id);
    }
    assert!(near.is_subset(&pages) && far.is_subset(&pages));
    let mut append = t.reference(&snap);
    append["adapter"] = json!({"mode":"warp"});
    append["views"] = cameras;
    let compare = |batch: &Value| {
        for i in [0, 1] {
            let original = &snap["views"][i];
            assert_ne!(batch["views"][i]["view_id"], original["view_id"]);
            assert_eq!(batch["views"][i]["render_path"], original["render_path"]);
            for key in ["rgb", "entity_id"] {
                let data = |v: &Value| fs::read(v["channels"][key].as_str().unwrap()).unwrap();
                assert!(
                    data(&batch["views"][i]) == data(original),
                    "view {i}, {key}"
                );
            }
        }
    };
    let added = t.server.call("camera_capture", append.clone());
    compare(&added);
    let mut override_request = append.clone();
    override_request["weather"] = json!({"enabled":false});
    t.fail("camera_capture", override_request, "INVALID_ARGUMENT");
    fs::write(far_page.unwrap(), b"bad far meshlet").unwrap();
    t.fail("camera_capture", append, "VERIFICATION_FAILED");
    let mut action = t.reference(&snap);
    action["action"] = json!("release");
    t.server.call("camera_capture", action.clone());
    assert!(!pack.exists());
    action["action"] = json!("replay");
    action["adapter"] = json!({"mode":"warp"});
    action["replay_build_dir"] = json!(moved);
    let replay = t.cli("vectis_camera_capture", &action)["snapshot"].take();
    assert_ne!(snap["snapshot_id"], replay["snapshot_id"]);
    assert_eq!(snap["weather"], replay["weather"]);
    assert_eq!(snap["rendering"], replay["rendering"]);
    assert_eq!(snap["logic_hash"], replay["logic_hash"]);
    assert_eq!(
        snap["frozen"]["render_index_sha256"],
        replay["frozen"]["render_index_sha256"]
    );
    compare(&replay);
}

#[test]
fn m5_contract_tools() {
    let mut t = Test::new();
    let catalog = &t.server.catalog;
    let list = catalog["tools"].as_array().unwrap();
    assert_eq!(list.len(), 7);
    for name in [
        "world_validate",
        "build",
        "session_run",
        "camera_capture",
        "pick",
        "spatial_query",
        "ecs_inspect",
    ] {
        let tool = list
            .iter()
            .find(|v| v["name"] == format!("vectis_{name}"))
            .unwrap();
        assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    }
    let out = Command::new(sibling("vectis"))
        .arg("tools")
        .output()
        .unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&out.stdout).unwrap(),
        *catalog
    );
    let req = json!({"world_file":t.bake["world_file"]});
    let valid = t.server.call("world_validate", req.clone());
    assert_eq!(valid["valid"], true);
    assert_eq!(valid, t.cli("world_validate", &req));
    let s = t.run();
    assert_eq!(s["tick"], 300);
    assert_eq!(s["seed"], 42);
    let mut args = t.reference(&s);
    args["views"] = json!([view()]);
    let added = t.server.call("camera_capture", args);
    let mut pick = t.reference(&s);
    pick["view_id"] = added["views"][0]["view_id"].clone();
    pick["x"] = json!(64);
    pick["y"] = json!(64);
    pick["field_path"] = json!("position.x");
    let hit = t.server.call("pick", pick.clone());
    assert_eq!(hit["entity_id"], "building_a");
    assert_eq!(hit, t.cli("vectis_pick", &pick));
    let mut q = t.reference(&s);
    q["query"] = json!({"kind":"overlap_all"});
    let res = t.server.call("spatial_query", q.clone());
    assert_eq!(res, t.cli("spatial_query", &q));
    let inspect = t.reference(&s);
    let result = t.server.call("ecs_inspect", inspect.clone());
    assert_eq!(result, t.cli("ecs_inspect", &inspect));
    let mut bad = t.session.clone();
    bad["typo"] = json!(1);
    let err = t.fail("session_run", bad, "INVALID_ARGUMENT");
    assert!(err["message"].as_str().unwrap().contains("typo"));
    let mut bad = t.session.clone();
    bad["views"] = json!([view()]);
    bad["views"][0]["width"] = json!(0);
    assert_eq!(
        t.fail("session_run", bad, "INVALID_ARGUMENT")["details"],
        "arguments/views/0/width"
    );
    let mut expire = t.reference(&s);
    expire["action"] = json!("expire");
    t.server.call("camera_capture", expire);
    t.fail("pick", pick, "SNAPSHOT_EXPIRED");
}

#[test]
fn m5_contract_batch() {
    let mut t = Test::new();
    t.edit(252., 6.25);
    let s = t.run();
    let mut args = t.reference(&s);
    args["queries"] = json!([
        {"kind":"floating","entity_id":"building_a","tolerance":0.1,"support_range":0.5},
        {"kind":"overlap_all"},
        {"kind":"floating","entity_id":"building_a","tolerance":0.25,"support_range":0.5},
        {"kind":"raycast","origin":{"x":252,"y":30,"z":128},"direction":{"x":0,"y":-1,"z":0},"max_distance":50}
    ]);
    let batch = t.server.call("spatial_query", args.clone());
    assert_eq!(batch["complete"], true);
    assert_eq!(batch, t.cli("spatial_query", &args));
    let rows = &batch["results"];
    assert_eq!(rows[0]["kind"], "floating");
    assert_eq!(rows[0]["hits"][0]["gap"], 0.25);
    assert_eq!(rows[1]["kind"], "overlap_all");
    assert_eq!(rows[2]["hits"], json!([]));
    assert_eq!(rows[3]["hits"][0]["entity_a"], "building_a");
    args["queries"][2]["support_range"] = json!(0.05);
    let error = t.fail("spatial_query", args, "INVALID_ARGUMENT");
    assert!(error["message"].as_str().unwrap().contains("queries[2]"));
    t.session["load_chunks"] = json!([{"x":0,"z":0}]);
    let partial = t.run();
    let mut q = t.reference(&partial);
    q["queries"] = json!([{"kind":"overlap_all"},{"kind":"floating"}]);
    let incomplete = t.server.call("spatial_query", q);
    assert_eq!(incomplete["complete"], false);
    for item in incomplete["results"].as_array().unwrap() {
        assert_eq!(item["complete"], false);
        assert_eq!(item["missing_chunks"], json!([{"x":1,"z":0}]));
    }
}

#[test]
fn m5_contract_diff() {
    let mut t = Test::new();
    let a = t.run();
    t.edit(260., 6.);
    let b = t.run();
    let mut q = t.reference(&b);
    q["fields"] = json!(["position.x", "position.z"]);
    q["entity_id"] = json!("building_a");
    q["compare_snapshot_id"] = a["snapshot_id"].clone();
    let res = t.server.call("ecs_inspect", q.clone());
    assert_eq!(res["entities"][0]["fields"].as_array().unwrap().len(), 2);
    assert_eq!(res["changes"].as_array().unwrap().len(), 1);
    let change = &res["changes"][0];
    assert_eq!(change["before"]["value"], 252.);
    assert_eq!(change["after"]["value"], 260.);
    assert_eq!(change["after"]["provenance"]["layer"], "props_override");
    assert_eq!(res, t.cli("ecs_inspect", &q));
    q["chunk"] = json!({"x":0,"z":0});
    assert_eq!(
        t.server.call("ecs_inspect", q.clone())["entities"],
        json!([])
    );
    q["fields"] = json!(["nonexistent"]);
    t.fail("ecs_inspect", q, "INVALID_ARGUMENT");
}

#[test]
fn m5_contract_precision() {
    let mut t = Test::new();
    t.edit(260., 6.);
    let s = t.run();
    let mut q = t.reference(&s);
    q["query"] = json!({"kind":"overlap_all"});
    let boxes = t.server.call("spatial_query", q.clone());
    assert_eq!(boxes["precision"], "exact_box");
    assert_eq!(boxes["hits"][0]["precision"], "exact_box");
    let city = t.root.join("city");
    vectis_city::generate(&city, 256).unwrap();
    let baked = t.server.call(
        "build",
        json!({"world_file":city.join("world.vworld"),"build_dir":t.bake["build_dir"]}),
    );
    t.session["world_revision"] = baked["world_revision"].clone();
    let city_snap = t.run();
    q["snapshot_id"] = city_snap["snapshot_id"].clone();
    q["query"] = json!({"kind":"region","region":{"min":{"x":251,"y":0,"z":127},"max":{"x":253,"y":12,"z":129}}});
    let result = t.server.call("spatial_query", q.clone());
    assert_eq!(result["hits"][0]["entity_a"], "city_A");
    assert_eq!(result["hits"][0]["precision"], "aabb_candidate");
    assert_eq!(result["precision"], "aabb_candidate");
    q["query"]["region"]["min"]["x"] = json!(270);
    t.fail("spatial_query", q, "INVALID_ARGUMENT");
}

#[test]
fn m5_contract_capture_step_replay() {
    let mut t = Test::new();
    t.session["stream_config"] =
        json!({"track":[[200,10,128],[254,10,128],[270,10,128],[280,10,128]],"seed":3});
    t.session["capture_tick"] = json!(3);
    let s = t.run();
    assert_eq!(s["tick"], 3);
    assert_eq!(s["seed"], 3);
    let mut a = t.reference(&s);
    a["action"] = json!("release");
    t.server.call("camera_capture", a.clone());
    a["action"] = json!("replay");
    let replay = t.server.call("camera_capture", a.clone());
    assert_eq!(replay["snapshot"]["logic_hash"], s["logic_hash"]);
    assert_ne!(replay["snapshot"]["snapshot_id"], s["snapshot_id"]);
    fs::write(
        t.root
            .join("history")
            .join(s["snapshot_id"].as_str().unwrap())
            .join("stream-log.json"),
        "{}",
    )
    .unwrap();
    t.fail("camera_capture", a, "VERIFICATION_FAILED");
    t.session["capture_tick"] = json!(5);
    t.fail("session_run", t.session.clone(), "INVALID_ARGUMENT");
}

#[test]
fn m5_recovery_restart() {
    let mut t = Test::new();
    let first = t.run();
    let (id, path) = t.block("kill.ready", 30000, 45000);
    let (pid, sid) = ready(&path);
    assert_eq!(t.server.rpc("ping", json!({})), json!({}));
    let kill = Command::new("taskkill")
        .args([
            "/F",
            "/PID",
            &pid.to_string(),
            "/FI",
            "IMAGENAME eq vectis-worker.exe",
        ])
        .output()
        .unwrap();
    assert!(kill.status.success(), "{kill:?}");
    t.job_error(id, "WORKER_EXITED", pid, &sid);
    let next = t.run();
    assert_eq!(next["logic_hash"], first["logic_hash"]);
    assert_ne!(next["run_id"], first["run_id"]);
    assert_ne!(next["snapshot_id"], first["snapshot_id"]);
    assert_eq!(fs::read_dir(t.root.join("history")).unwrap().count(), 2);
}

#[test]
fn m5_recovery_cancel() {
    let mut t = Test::new();
    let (id, path) = t.block("cancel.ready", 30000, 45000);
    let (pid, sid) = ready(&path);
    let other = t.run();
    t.cancel(id);
    t.job_error(id, "CANCELLED", pid, &sid);
    let rerun = t.run();
    assert_eq!(other["logic_hash"], rerun["logic_hash"]);
    assert_ne!(other["run_id"], rerun["run_id"]);
    // A late duplicate cancellation must never address a neighbor or cause a second reply.
    t.cancel(id);
    assert_eq!(t.server.rpc("ping", json!({})), json!({}));
    let (race, ready_path) = t.block("race.ready", 250, 15000);
    let (_, sid) = ready(&ready_path);
    thread::sleep(Duration::from_millis(245));
    t.cancel(race);
    let r = t.server.read();
    assert_eq!(r["id"], race);
    let published = t.root.join("history").join(&sid).join("snapshot.json");
    if r["result"]["isError"] == true {
        assert_eq!(r["result"]["structuredContent"]["code"], "CANCELLED");
        assert!(!published.exists());
    } else {
        let actual: Value = serde_json::from_slice(&fs::read(published).unwrap()).unwrap();
        assert_eq!(actual["snapshot_id"], sid);
        assert_eq!(actual["logic_hash"], other["logic_hash"]);
        assert_eq!(
            r["result"]["structuredContent"]["snapshot"]["snapshot_id"],
            actual["snapshot_id"]
        );
    }
    assert_eq!(t.server.rpc("ping", json!({})), json!({}));
    assert!(fs::read_dir(t.root.join("history")).unwrap().all(|e| !e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .ends_with(".staging")));
}

#[test]
fn m5_recovery_timeout() {
    let mut t = Test::new();
    let (id, path) = t.block("deadline.ready", 30000, 3500);
    let (pid, sid) = ready(&path);
    t.job_error(id, "WORKER_TIMEOUT", pid, &sid);
    let normal = t.run();
    assert_eq!(normal["tick"], 300);
    assert_eq!(fs::read_dir(t.root.join("history")).unwrap().count(), 1);
}

#[test]
fn m5_contract_capture_prefix_from_full_log() {
    let mut t = Test::new();
    t.session["stream_config"] =
        json!({"track":[[210,5,99],[235,5,99],[270,5,99],[290,5,99]],"seed":37});
    let full = t.run();
    let dir = t.root.join("history");
    let log = dir
        .join(full["snapshot_id"].as_str().unwrap())
        .join("stream-log.json");
    let mut committed: Value = serde_json::from_slice(&fs::read(&log).unwrap()).unwrap();
    t.session["capture_tick"] = json!(2);
    t.session["replay_log"] = json!(log);
    let snapshot = t.run();
    assert_eq!(snapshot["logic_hash"], committed["ticks"][1]["hash"]);
    assert_eq!(snapshot["tick"], 2);
    let root = dir.join(snapshot["snapshot_id"].as_str().unwrap());
    let original: Value =
        serde_json::from_slice(&fs::read(root.join("replay.json")).unwrap()).unwrap();
    let published: Value =
        serde_json::from_slice(&fs::read(root.join("stream-log.json")).unwrap()).unwrap();
    assert_eq!(original["stream"]["track"].as_array().unwrap().len(), 4);
    assert_eq!(published["ticks"].as_array().unwrap().len(), 2);
    let mut action = t.reference(&snapshot);
    action["action"] = json!("replay");
    assert_eq!(
        t.server.call("camera_capture", action)["snapshot"]["logic_hash"],
        snapshot["logic_hash"]
    );
    let altered = t.root.join("unrelated.json");
    t.session["replay_log"] = json!(altered);
    committed["ticks"][3]["camera"][0] = json!(888);
    fs::write(&altered, serde_json::to_vec(&committed).unwrap()).unwrap();
    t.fail("session_run", t.session.clone(), "VERIFICATION_FAILED");
    committed["ticks"].as_array_mut().unwrap().pop();
    fs::write(&altered, serde_json::to_vec(&committed).unwrap()).unwrap();
    t.fail("session_run", t.session.clone(), "VERIFICATION_FAILED");
}

#[test]
fn m5_recovery_locked_bake_and_capture() {
    let mut t = Test::new();
    let snapshot = t.run();
    let dir = t
        .root
        .join("history")
        .join(snapshot["snapshot_id"].as_str().unwrap());
    let build = t.root.join("build");
    let current = fs::read(build.join("latest_revision.json")).unwrap();
    let old = fs::read(dir.join("snapshot.json")).unwrap();
    let mut capture = t.reference(&snapshot);
    capture["views"] = json!([view()]);
    capture["adapter"] = json!({"mode":"warp"});
    let mut previous = Value::Null;
    for (name, args, lock) in [
        ("vectis_build", t.bake.clone(), build.join(".writer.lock")),
        (
            "vectis_camera_capture",
            capture.clone(),
            dir.join("state.lock"),
        ),
    ] {
        let guard = fs::File::options()
            .read(true)
            .write(true)
            .open(&lock)
            .unwrap();
        guard.lock().unwrap();
        let id = t
            .server
            .start("tools/call", json!({"name":name,"arguments":args}));
        // The reader remains responsive even if another process owns the lock.
        assert_eq!(t.server.rpc("ping", json!({})), json!({}));
        let adjacent = t.run();
        assert_eq!(adjacent["logic_hash"], snapshot["logic_hash"]);
        t.cancel(id);
        let reply = t.server.read();
        assert_eq!(reply["id"], id);
        assert_eq!(
            reply["result"]["structuredContent"]["code"], "CANCELLED",
            "{reply}"
        );
        let run = &reply["result"]["_meta"]["run_id"];
        assert!(run.is_string() && *run != previous && *run != adjacent["run_id"]);
        previous = run.clone();
        assert_eq!(
            fs::read(build.join("latest_revision.json")).unwrap(),
            current
        );
        assert_eq!(fs::read(dir.join("snapshot.json")).unwrap(), old);
        assert!(
            !dir.join("captures").is_dir()
                || fs::read_dir(dir.join("captures")).unwrap().count() == 0
        );
        assert!(fs::read_dir(&build).unwrap().all(|entry| !entry
            .unwrap()
            .file_name()
            .to_string_lossy()
            .ends_with(".baking")));
    }
    let result = t.server.call("build", t.bake.clone());
    assert_eq!(result["world_revision"], snapshot["world_revision"]);
    let batch = t.server.call("camera_capture", capture);
    assert_eq!(batch["views"].as_array().unwrap().len(), 1);
    assert_eq!(fs::read(dir.join("snapshot.json")).unwrap(), old);
}

#[test]
fn m12_m13_physics_mcp_contract_and_obb_raycast() {
    let mut t = Test::new();

    // Verify `vectis_session_run` schema exposes the optional `physics` configuration object.
    let tools = t.server.rpc("tools/list", json!({}));
    let session_tool = tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|tool| tool["name"] == "vectis_session_run")
        .expect("vectis_session_run must exist in tools/list");
    assert!(
        session_tool["inputSchema"]["properties"]["physics"].is_object(),
        "vectis_session_run must declare physics schema"
    );

    // Copy and bake `examples/physics_ramp` (contains rotated ramp, dynamic tumbling box, and 45 deg rotated_marker).
    let ramp_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/physics_ramp");
    let ramp_root = t.root.join("physics_ramp");
    fs::create_dir_all(ramp_root.join("layers")).unwrap();
    for p in [
        "world.vworld",
        "layers/base_ramp.vlayer",
        "layers/ramp_override.vlayer",
    ] {
        fs::copy(ramp_src.join(p), ramp_root.join(p)).unwrap();
    }
    let build_dir = ramp_root.join("build");
    let baked = t.server.call(
        "build",
        json!({"world_file": ramp_root.join("world.vworld"), "build_dir": build_dir}),
    );

    let mut session = json!({
        "snapshot_root": t.root.join("physics_history"),
        "build_dir": build_dir,
        "world_revision": baked["world_revision"],
        "adapter": {"mode": "warp"},
        "target_tick": 10,
        "views": [{
            "name": "marker_top",
            "width": 128,
            "height": 128,
            "channels": ["rgb", "entity_id"],
            "camera": OrthoCamera::top_down(44.0, 10.0, 32.0, 4.0, 4.0, 0.1, 40.0)
        }]
    });

    // 1. Default run (physics OFF) succeeds and preserves rotation, initial_params, and KDL provenance.
    let snap = t.server.call("session_run", session.clone())["snapshot"].take();
    assert_eq!(snap["tick"], 10);
    let view_id = snap["views"][0]["view_id"].as_str().unwrap().to_owned();

    // Pick center of 45 deg rotated_marker -> hits rotated_marker with rotation.qy KDL provenance.
    let center_pick = t.server.call(
        "pick",
        json!({
            "snapshot_root": session["snapshot_root"],
            "snapshot_id": snap["snapshot_id"],
            "view_id": view_id,
            "x": 64,
            "y": 64,
            "field_path": "rotation.qy"
        }),
    );
    assert_eq!(center_pick["hit"], true);
    assert_eq!(center_pick["entity_id"], "rotated_marker");
    assert!(
        (center_pick["effective_value"].as_f64().unwrap() - std::f64::consts::FRAC_PI_8.sin())
            .abs()
            < 1e-6
    );
    assert!(center_pick["provenance"]["file"]
        .as_str()
        .unwrap()
        .ends_with("base_ramp.vlayer"));

    // Pick pixel at (26, 26) -> world offset (-1.1875, -1.1875) lies INSIDE the outer AABB
    // (+/-1.414 m) but OUTSIDE the 45 deg rotated OBB -> MUST NOT pick rotated_marker!
    let corner_pick = t.server.call(
        "pick",
        json!({
            "snapshot_root": session["snapshot_root"],
            "snapshot_id": snap["snapshot_id"],
            "view_id": view_id,
            "x": 26,
            "y": 26
        }),
    );
    assert_eq!(corner_pick["hit"], true);
    assert_eq!(
        corner_pick["entity_id"], "static_floor",
        "rotated MRT pixel inside outer AABB corner must not false-pick rotated_marker: {corner_pick}"
    );

    let inspected = t.server.call(
        "ecs_inspect",
        json!({
            "snapshot_root": session["snapshot_root"],
            "snapshot_id": snap["snapshot_id"],
            "entity_id": "rotated_marker",
            "fields": ["rotation.qy", "physics.body", "physics.restitution"]
        }),
    );
    let marker = &inspected["entities"][0];
    assert_eq!(marker["entity_id"], "rotated_marker");
    assert!(marker["rotation"].is_array());
    assert_eq!(marker["initial_params"]["physics"]["body_kind"], "static");
    let qy_field = marker["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["field_path"] == "rotation.qy")
        .expect("rotation.qy field must be inspected");
    assert!((qy_field["value"].as_f64().unwrap() - std::f64::consts::FRAC_PI_8.sin()).abs() < 1e-6);
    assert!(qy_field["provenance"]["file"]
        .as_str()
        .unwrap()
        .ends_with("base_ramp.vlayer"));

    // 2. Exact OBB raycast via MCP: ray through rotated_marker's expanded outer AABB corner MUST MISS,
    // while ray through its center MUST HIT `rotated_marker`.
    let batch = t.server.call(
        "spatial_query",
        json!({
            "snapshot_root": session["snapshot_root"],
            "snapshot_id": snap["snapshot_id"],
            "queries": [
                {
                    "kind": "raycast",
                    "origin": {"x": 45.2, "y": 5.0, "z": 33.2},
                    "direction": {"x": 0.0, "y": -1.0, "z": 0.0},
                    "max_distance": 4.9
                },
                {
                    "kind": "raycast",
                    "origin": {"x": 44.0, "y": 5.0, "z": 32.0},
                    "direction": {"x": 0.0, "y": -1.0, "z": 0.0},
                    "max_distance": 10.0
                }
            ]
        }),
    );
    let results = batch["results"].as_array().unwrap();
    assert!(
        results[0]["hits"].as_array().unwrap().is_empty(),
        "ray through outer AABB corner of 45 deg rotated_marker must not false-hit: {}",
        results[0]
    );
    assert_eq!(results[1]["hits"][0]["entity_a"], "rotated_marker");

    // 3. Invalid physics params (enabled=true, backend=disabled) rejected cleanly.
    session["views"] = json!([]);
    session["physics"] = json!({"enabled": true, "backend": "disabled"});
    let invalid_err = t.fail("session_run", session.clone(), "INVALID_PHYSICS_PARAMS");
    assert_eq!(
        invalid_err["physics_diagnostic"]["field_path"],
        "physics.backend"
    );

    // 4. Requesting Jolt executes real JoltPhysics v5.7.0 and simulates `tumbling_box` on the ramp.
    session["physics"] = json!({"enabled": true, "backend": "jolt", "fixed_dt_hz": 60});
    session["target_tick"] = json!(60);
    let jolt_snap = t.server.call("session_run", session)["snapshot"].take();
    assert_eq!(jolt_snap["physics_backend"]["backend"], "jolt");
    assert!(jolt_snap["physics_backend"]["backend_version"]
        .as_str()
        .unwrap()
        .starts_with("5.7.0"));
    let box_ent = jolt_snap["entities"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["entity_id"] == "tumbling_box")
        .expect("tumbling_box present");
    assert!(
        box_ent["position"]["y"].as_f64().unwrap() < 5.5,
        "real Jolt must drop tumbling_box onto tilted_ramp: {box_ent}"
    );
}
