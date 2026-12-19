//! Exercise the user-facing city commands and cross-check their evidence against
//! the independently loaded, versioned bake artifacts.
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use vectis_world::{load_asset_catalog, load_world_manifest};

struct Project {
    root: PathBuf,
    instances: usize,
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn success(output: Output) {
    assert!(
        output.status.success(),
        "vectis exited with {}\n{}\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

fn json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

fn rows(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn sha(value: &Value) -> &str {
    let hash = value.as_str().unwrap();
    assert_eq!(hash.len(), 64);
    assert!(hash.bytes().all(|c| c.is_ascii_hexdigit()));
    hash
}

fn unique_hashes(list: &Value) -> BTreeSet<&str> {
    let values = list.as_array().unwrap();
    let hashes: BTreeSet<_> = values.iter().map(sha).collect();
    assert_eq!(hashes.len(), values.len(), "duplicate content hash");
    hashes
}

impl Project {
    fn generate(instances: usize) -> Self {
        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root =
            std::env::temp_dir().join(format!("vstream-{}-{id}-{instances}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let project = Self { root, instances };
        success(
            Command::new(env!("CARGO_BIN_EXE_vectis"))
                .args(["city", "generate", "--out"])
                .arg(project.root.join("city"))
                .arg("--instances")
                .arg(instances.to_string())
                .output()
                .unwrap(),
        );
        project
    }

    fn stream(&self, out: &Path) -> Output {
        Command::new(env!("CARGO_BIN_EXE_vectis"))
            .args(["city", "stream", "--world"])
            .arg(self.root.join("city/world.vworld"))
            .arg("--out")
            .arg(out)
            .arg("--build-dir")
            .arg(self.root.join("cache"))
            .args(["--ticks", "1000"])
            .output()
            .unwrap()
    }

    fn run(&self, name: &str) -> Value {
        let out = self.root.join(name);
        success(self.stream(&out));
        let report = json(&out.join("report.json"));
        let cache = self.root.join("cache");
        let world = load_world_manifest(&cache, None).unwrap();
        let catalog = load_asset_catalog(&cache, &world.world_revision).unwrap();
        assert_eq!(report["revision"], world.world_revision);
        assert_eq!(report["instances"], self.instances);
        assert_eq!(report["chunks"], 64);
        let meshes = unique_hashes(&report["mesh_hashes"]);
        assert!(meshes.len() >= 2);
        assert_eq!(
            meshes,
            catalog.geometries.keys().map(String::as_str).collect()
        );
        let textures = unique_hashes(&report["texture_hashes"]);
        assert_eq!(
            textures,
            catalog.textures.keys().map(String::as_str).collect()
        );
        assert!(textures.len() >= 64);

        let peak = report["cpu_peak"].as_u64().unwrap();
        assert!(peak > 0 && peak <= report["cpu_budget"].as_u64().unwrap());
        assert_eq!(report["cpu_final"].as_u64().unwrap(), 0);
        let [first, second]: [Vec<[i32; 2]>; 2] =
            serde_json::from_value(report["read_orders"].clone()).unwrap();
        assert_ne!(first, second);
        let visited: BTreeSet<_> = first.into_iter().collect();
        assert!(visited.len() > 1);
        assert_eq!(visited, second.into_iter().collect());

        let start: [i32; 2] = serde_json::from_value(report["start"].clone()).unwrap();
        assert_eq!(start, [0, 0]);
        let start_asset = &catalog.assets["assets/district_0_0.gltf"];
        let texture = &start_asset.texture_hashes[0];
        let meta = &catalog.textures[texture];
        let bytes = fs::metadata(cache.join(&meta.pixels_path)).unwrap().len()
            + fs::metadata(cache.join(&meta.metadata_path)).unwrap().len();
        // A chunk can share the civic texture with its neighbors. Look for the
        // unique district atlas by content hash and measure both physical files.
        let mut cycle = Vec::new();
        let mut shared_reads = 0;
        for event in rows(&out.join("events.jsonl")) {
            let tick = event["tick"].as_u64().unwrap();
            assert!((1..=1000).contains(&tick));
            // Every working set along the diagonal retains houses in a neighbor.
            if event["asset"] == start_asset.geometry_hash && event["op"] == "read" {
                shared_reads += 1;
            }
            if event["chunk"] != report["start"] {
                continue;
            }
            match event["op"].as_str().unwrap() {
                "read" if event["asset"] == *texture => {
                    assert_eq!(event["bytes"], bytes);
                    cycle.push("read");
                }
                "commit" => cycle.push("commit"),
                "evict" => cycle.push("evict"),
                "release" if event["asset"] == *texture => {
                    assert_eq!(event["bytes"], meta.decoded_bytes);
                    cycle.push("release");
                }
                _ => {}
            }
        }
        assert_eq!(shared_reads, 1, "shared housing mesh was lost in transit");
        assert!(
            cycle.starts_with(&["read", "commit", "evict", "release", "read", "commit"]),
            "missing physical eviction or reload of {texture}: {cycle:?}"
        );
        report
    }
}

#[test]
fn m2_stream_thousand_ticks() {
    let project = Project::generate(1024);
    let report = project.run("run");
    let out = project.root.join("run");
    let log = json(&out.join("bench-log.json"));
    assert_eq!(log["revision"], report["revision"]);
    let steps = log["ticks"].as_array().unwrap();
    let hashes = rows(&out.join("hashes.jsonl"));
    assert_eq!(steps.len(), 1000);
    assert_eq!(hashes.len(), 1000);
    let mut planned = BTreeSet::new();
    let mut observed = BTreeSet::new();
    for (i, (step, row)) in steps.iter().zip(&hashes).enumerate() {
        let tick = i + 1;
        assert_eq!(step["tick"], tick);
        assert_eq!(row["tick"], tick);
        assert_eq!(row["first"], row["second"], "plan diverged at tick {tick}");
        assert_eq!(row["bench"], row["replay"], "log diverged at tick {tick}");
        assert_eq!(step["hash"], row["bench"], "recorded hash at tick {tick}");
        assert!(planned.insert(sha(&row["first"])));
        assert!(observed.insert(sha(&row["bench"])));
    }
}

#[test]
fn m2_stream_reload() {
    let project = Project::generate(256);
    let city = project.root.join("city");
    let generated = json(&city.join("report.json"));
    let texture = city.join(generated["texture"].as_str().unwrap());
    let before = project.run("before");
    assert!(before["mesh_writes"].as_u64().unwrap() > 0);
    {
        let mut encoder = png::Encoder::new(fs::File::create(&texture).unwrap(), 2, 2);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut writer = encoder.write_header().unwrap();
        writer
            .write_image_data(&[90, 45, 180, 255].repeat(4))
            .unwrap();
        writer.finish().unwrap();
    }
    let after = project.run("after");
    assert_ne!(before["revision"], after["revision"]);
    let a = unique_hashes(&before["texture_hashes"]);
    let b = unique_hashes(&after["texture_hashes"]);
    assert_eq!(a.difference(&b).count(), 1);
    assert_eq!(b.difference(&a).count(), 1);
    assert_eq!(
        unique_hashes(&before["mesh_hashes"]),
        unique_hashes(&after["mesh_hashes"])
    );
    assert_eq!(after["mesh_writes"], 0);

    fs::write(texture, b"not PNG").unwrap();
    let failed = project.root.join("invalid");
    let failure = project.stream(&failed);
    assert!(!failure.status.success());
    assert!(!failed.join("report.json").exists());
    let latest = load_world_manifest(&project.root.join("cache"), None).unwrap();
    assert_eq!(after["revision"], latest.world_revision);
}
