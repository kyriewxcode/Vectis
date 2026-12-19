//! An isolated studio edit, observed exclusively through real MCP stdio calls.
#![cfg(windows)]
mod support;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};
use support::Client;
use vectis_math::OrthoCamera;

fn copy_world(src: &Path, dst: &Path) {
    fs::create_dir(dst).unwrap();
    for item in fs::read_dir(src).unwrap() {
        let entry = item.unwrap();
        let out = dst.join(entry.file_name());
        let ty = entry.file_type().unwrap();
        if ty.is_dir() {
            copy_world(&entry.path(), &out);
        } else {
            assert!(ty.is_file(), "unexpected link in fixture");
            fs::copy(entry.path(), out).unwrap();
        }
    }
}
fn write(dir: &Path, name: &str, v: &Value) {
    fs::write(dir.join(name), serde_json::to_vec_pretty(v).unwrap()).unwrap();
}
fn from_view(view: &Value, channel: &str) -> Vec<u8> {
    fs::read(view["channels"][channel].as_str().unwrap()).unwrap()
}
fn scan(view: &Value, x: usize) -> u32 {
    let bytes = from_view(view, "entity_id");
    assert_eq!(bytes.len(), 512 * 512 * 4);
    let index = (256 * 512 + x) * 4;
    u32::from_le_bytes(bytes[index..index + 4].try_into().unwrap())
}
struct Editor {
    client: Client,
    root: PathBuf,
    world: PathBuf,
    count: usize,
}

impl Editor {
    fn phase(&mut self, name: &str) -> Value {
        let moved = name == "layout";
        let full = name == "full";
        let active = if moved { 320 } else { 192 };
        let empty = 512 - active;
        let dir = self.root.join(name);
        fs::create_dir(&dir).unwrap();
        let builds = self.root.join(if full { "full-build" } else { "cache" });
        let snapshots = self.root.join("snapshots");
        let valid = self
            .client
            .call("world_validate", json!({"world_file":self.world}));
        assert_eq!(valid["valid"], true, "{valid}");
        let build = self.client.call(
            "build",
            json!({"world_file":self.world,"build_dir":builds,"full_rebake":full}),
        );
        assert_eq!(build["total_chunks"], 64);
        assert_eq!(build["total_entities"], self.count);
        assert_eq!(build["rust_rebuilt"], false);
        if name == "layout" || name == "repair" {
            assert_eq!(build["incremental"], true);
            assert_eq!(build["shared_meshes_written"], 0);
            for x in [0, 1] {
                assert!(build["updated_chunks"]
                    .as_array()
                    .unwrap()
                    .contains(&json!({"x":x,"z":0})));
            }
        }
        write(&dir, "build.json", &build);
        let ortho = OrthoCamera::top_down(256., 100., 128., 32., 32., 0.1, 500.);
        let camera: Value = serde_json::from_slice(&serde_json::to_vec(&ortho).unwrap()).unwrap();
        let req = json!({"build_dir":builds,"snapshot_root":snapshots,"world_revision":build["world_revision"],
            "adapter":{"mode":"warp"},"target_tick":300,"seed":42,"mode":"replay",
            "views":[{"name":"city","camera":camera,"width":512,"height":512,"channels":["rgb","entity_id","wireframe_bounds"]}]});
        write(&dir, "session-request.json", &req);
        let mut session = self.client.call("session_run", req);
        let s = session["snapshot"].take();
        assert_eq!(s["tick"], 300);
        assert_eq!(s["entities"].as_array().unwrap().len(), self.count);
        assert_eq!(s["resident_chunks"].as_array().unwrap().len(), 64);
        assert_eq!(s["world_revision"], build["world_revision"]);
        assert_eq!(s["debug_layer_messages"], json!([]));
        let sun = if name == "base" {
            [35., 55.]
        } else {
            [65., 42.]
        };
        assert_eq!(s["sun_angle_deg"], json!(sun));
        let v = &s["views"][0];
        assert_eq!(v["snapshot_id"], s["snapshot_id"]);
        assert_eq!(v["camera"], json!(camera));
        let rgb = from_view(v, "rgb");
        let wire = from_view(v, "wireframe_bounds");
        for png in [&rgb, &wire] {
            assert!(png.starts_with(b"\x89PNG"));
            assert_eq!(&png[16..24], &[0, 0, 2, 0, 0, 0, 2, 0]);
        }
        assert_ne!(rgb, wire);
        let id = scan(v, active);
        assert_eq!(v["short_id_to_entity"][id.to_string()], "city_A");
        assert_eq!(scan(v, empty), 0);
        let mut pick = |x, field: &str| {
            self.client.call(
                "pick",
                json!({"snapshot_id":s["snapshot_id"],
            "snapshot_root":snapshots,"view_id":v["view_id"],"x":x,"y":256,"field_path":field}),
            )
        };
        let x = pick(active, "position.x");
        let z = pick(active, "position.z");
        let background = pick(empty, "position.x");
        assert_eq!(background["hit"], false);
        for p in [&x, &z] {
            assert_eq!(p["entity_id"], "city_A");
            assert_eq!(p["source_stale"], false);
            assert!(
                p["provenance"]["byte_end"].as_u64().unwrap()
                    > p["provenance"]["byte_start"].as_u64().unwrap()
            );
        }
        assert_eq!(x["effective_value"], if moved { 260. } else { 252. });
        assert_eq!(
            x["provenance"]["layer"],
            if moved { "props_override" } else { "base_city" }
        );
        assert_eq!(z["effective_value"], 128.);
        assert_eq!(z["provenance"]["layer"], "base_city");
        let overlap=self.client.call("spatial_query",json!({"snapshot_root":snapshots,"snapshot_id":s["snapshot_id"],
            "query":{"kind":"overlap_all","region":{"min":{"x":250,"y":-1,"z":126},"max":{"x":264,"y":100,"z":130}}}}));
        assert_eq!(overlap["complete"], true);
        assert_eq!(overlap["missing_chunks"], json!([]));
        let pair = overlap["hits"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|v| v["entity_a"] == "city_A" && v["entity_b"] == "city_B")
            .collect::<Vec<_>>();
        assert_eq!(pair.len(), usize::from(moved));
        if moved {
            assert_eq!(pair[0]["overlap_extents"]["x"], 0.5);
            assert_eq!(pair[0]["precision"], "aabb_candidate");
        }
        let report = json!({"world_revision":build["world_revision"],"snapshot_id":s["snapshot_id"],"view_id":v["view_id"],
            "logic_hash":s["logic_hash"],"tick":s["tick"],"camera":v["camera"],"channels":v["channels"],
            "entity_id":id,"x":x,"z":z,"background":background,"overlap":overlap,"sun_angle_deg":sun});
        write(&dir, "result.json", &report);
        report
    }
}

fn exercise(root: &Path, fixture: Option<PathBuf>) -> Value {
    let local = root.join("city");
    let world = local.join("world.vworld");
    let count = if let Some(ref supplied) = fixture {
        assert!(supplied.is_file());
        let source = supplied.parent().unwrap().canonicalize().unwrap();
        assert!(!root.canonicalize().unwrap().starts_with(&source));
        copy_world(&source, &local);
        assert_eq!(fs::read(supplied).unwrap(), fs::read(&world).unwrap());
        10000
    } else {
        vectis_city::generate(&local, 256).unwrap();
        256
    };
    let layer = local.join("layers/props_override.vlayer");
    let original = fs::read_to_string(&layer).unwrap();
    let mut app = Editor {
        client: Client::new(),
        root: root.to_owned(),
        world,
        count,
    };
    let base = app.phase("base");
    let id = base["x"]["entity_id"].as_str().unwrap();
    let lighting =
        format!("{original}\nlighting {{\n    sun_angle azimuth=65.0 elevation=42.0\n}}\n");
    let layout = format!("{lighting}\noverride \"{id}\" {{\n    position x=260.0\n}}\n");
    fs::write(&layer, &layout).unwrap();
    let moved = app.phase("layout");
    fs::write(root.join("layout/props_override.vlayer"), &layout).unwrap();
    fs::write(&layer, &lighting).unwrap();
    let fixed = app.phase("repair");
    let full = app.phase("full");
    for v in [&moved, &fixed, &full] {
        assert_eq!(v["entity_id"], base["entity_id"]);
    }
    for key in ["world_revision", "logic_hash"] {
        assert_ne!(base[key], moved[key]);
        assert_ne!(base[key], fixed[key]);
        assert_ne!(moved[key], fixed[key]);
        assert_eq!(fixed[key], full[key]);
    }
    for ch in ["rgb", "wireframe_bounds", "entity_id"] {
        assert_eq!(from_view(&fixed, ch), from_view(&full, ch));
    }
    if let Some(supplied) = fixture {
        assert_eq!(
            original,
            fs::read_to_string(
                supplied
                    .parent()
                    .unwrap()
                    .join("layers/props_override.vlayer")
            )
            .unwrap()
        );
    }
    let review = json!({"driver":"stdio","instances":count,"snapshots":[base,moved,fixed,full]});
    write(root, "evidence.json", &review);
    review
}

#[test]
fn m5_city_mcp_live() {
    let tmp = tempfile::tempdir().unwrap();
    let dest = std::env::var_os("VECTIS_CITY_EVIDENCE")
        .map(PathBuf::from)
        .unwrap_or_else(|| tmp.path().to_owned());
    fs::create_dir_all(&dest).unwrap();
    assert!(
        fs::read_dir(&dest).unwrap().next().is_none(),
        "evidence output must be empty"
    );
    exercise(
        &dest,
        std::env::var_os("VECTIS_CITY_WORLD").map(PathBuf::from),
    );
}
#[test]
fn m5_city_evidence() {
    let tmp = tempfile::tempdir().unwrap();
    let evidence = exercise(tmp.path(), None);
    let saved: Value =
        serde_json::from_slice(&fs::read(tmp.path().join("evidence.json")).unwrap()).unwrap();
    assert_eq!(saved, evidence);
    let ids = saved["snapshots"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["snapshot_id"].as_str().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(ids.len(), 4);
    for s in saved["snapshots"].as_array().unwrap() {
        let p = tmp
            .path()
            .join("snapshots")
            .join(s["snapshot_id"].as_str().unwrap());
        let snapshot: Value =
            serde_json::from_slice(&fs::read(p.join("snapshot.json")).unwrap()).unwrap();
        assert_eq!(snapshot["logic_hash"], s["logic_hash"]);
        assert_eq!(snapshot["views"][0]["channels"], s["channels"]);
    }
}
