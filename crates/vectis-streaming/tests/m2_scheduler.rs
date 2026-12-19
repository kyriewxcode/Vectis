//! Exercise chunk leases, budget admission and replay against real on-disk worlds.
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use vectis_math::ChunkCoord;
use vectis_protocol::{RunMode, StreamConfig, WorldBuildRequest};
use vectis_streaming::io::ResourceKey;
use vectis_streaming::scheduler::Scheduler;
use vectis_streaming::simulation::{Dispatch, RunLog, Simulation};
use vectis_world::{load_world_manifest, WorldManifest};

const A: ChunkCoord = ChunkCoord::new(0, 0);
const B: ChunkCoord = ChunkCoord::new(1, 0);
const WAIT: Duration = Duration::from_secs(10);

struct World {
    dir: PathBuf,
    manifest: WorldManifest,
    config: StreamConfig,
}

impl World {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("vectis-sim-{}-{tag}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let world_file = dir.join("world.vworld");
        fs::write(&world_file, "schema_version 1\nchunk_size 256.0\nlayers {\n layer \"base\" path=\"base.vlayer\"\n}\n").unwrap();
        let mut layer = String::from("schema_version 1\n");
        for (name, x) in [("west", -20), ("bridge", 255), ("east", 380), ("far", 670)] {
            layer.push_str(&format!(
                r#"entity "{name}" {{
    asset "builtin:box"
    position x={x}.0 y=2.0 z=128.0
    half_extents x=3.0 y=2.0 z=1.0
}}
"#
            ));
        }
        fs::write(dir.join("base.vlayer"), layer).unwrap();
        vectis_baker::build_world(&WorldBuildRequest {
            world_file,
            build_dir: dir.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap();
        let manifest = load_world_manifest(&dir, None).unwrap();
        let config = StreamConfig {
            mode: RunMode::Replay,
            seed: 17,
            radius: 1,
            max_chunks: 2,
            cpu_budget: 8192,
            gpu_budget: 1024,
            timeout_ms: 10_000,
            track: [128., 350., 650., 350., 128.]
                .into_iter()
                .flat_map(|x| [[x, 5., 128.]; 4])
                .collect(),
        };
        Self {
            dir,
            manifest,
            config,
        }
    }
    fn scheduler(&self) -> Scheduler {
        Scheduler::new(&self.dir, &self.manifest, &self.config, 2).unwrap()
    }
    fn run(&self, dispatch: Dispatch, log: Option<&RunLog>) -> Result<Simulation, String> {
        let mut sim = Simulation::new(&self.dir, &self.manifest, &self.config, 1)?;
        sim.execute(&self.manifest, &self.config, dispatch, log)?;
        Ok(sim)
    }
}

impl Drop for World {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn m2_budget_round_trip() {
    let w = World::new("roundtrip");
    let mut s = w.scheduler();
    assert_eq!(
        s.select([-0.01, 0., 0.], 0, &BTreeMap::new()).unwrap(),
        [ChunkCoord::new(-1, 0)]
    );
    assert_eq!(
        s.select([128., 0., 0.], 1, &BTreeMap::from([(B, 7)]))
            .unwrap(),
        [A, B]
    );
    s.request(B, 0).unwrap();
    s.request(A, 1).unwrap();
    let reserved = s.usage().cpu_bytes;
    s.wait_for(&[A, B], WAIT).unwrap();
    assert!(s.entities().is_empty());
    assert!(s.commit(&[B, A]).is_err());
    s.commit(&[A, B]).unwrap();
    let a = &s.visible()[&A];
    let b = &s.visible()[&B];
    assert_eq!(s.entities().len(), 2);
    assert_eq!(a.entities[0].entity_id, "bridge");
    let bytes = a.resources.values().map(|r| r.cpu_bytes()).sum::<u64>();
    assert_eq!(reserved, bytes + a.instance_bytes + b.instance_bytes);
    assert_eq!(s.usage().cpu_bytes, reserved);
    for (k, v) in &a.resources {
        assert!(Arc::ptr_eq(v, &b.resources[k]));
    }
    for _ in 0..4 {
        s.evict(A).unwrap();
        assert!(s
            .entities()
            .iter()
            .any(|e| e.entity_id == "bridge" && e.home_chunk == A));
        s.request(A, 1).unwrap();
        s.wait_for(&[A], WAIT).unwrap();
        s.commit(&[A]).unwrap();
        assert_eq!(s.usage().cpu_bytes, reserved);
    }
    assert!(
        s.events
            .iter()
            .filter(|e| e.chunk == [0, 0] && e.op == "read" && e.asset.is_none())
            .count()
            >= 5
    );
    assert_eq!(
        s.events
            .iter()
            .filter(|e| e.op == "read" && e.asset.is_some())
            .count(),
        2
    );
    s.evict(A).unwrap();
    s.evict(B).unwrap();
    assert_eq!(s.usage().cpu_bytes, 0);
}

#[test]
fn m2_budget_pinned() {
    let w = World::new("pinned");
    let mut s = w.scheduler();
    s.request(A, 1).unwrap();
    s.wait_for(&[A], WAIT).unwrap();
    s.commit(&[A]).unwrap();
    let keys = &s.visible()[&A].resources;
    let g = keys
        .keys()
        .find(|k| matches!(k, ResourceKey::Geometry(_)))
        .unwrap()
        .clone();
    let m = keys
        .keys()
        .find(|k| matches!(k, ResourceKey::Material(_)))
        .unwrap()
        .clone();
    let weak = Arc::downgrade(&keys[&g]);
    s.begin_upload(&g, 900, 10).unwrap();
    assert!(s.begin_upload(&m, 125, 11).is_err());
    s.mark_used(&g, 20).unwrap();
    s.evict(A).unwrap();
    assert_eq!(s.usage().resident_chunks, 0);
    assert_eq!(s.usage().uploading_bytes, 900);
    assert_eq!(s.usage().retiring_bytes, 900);
    assert_eq!(s.usage().gpu_bytes, 900);
    assert_eq!(s.usage().cpu_bytes, weak.upgrade().unwrap().cpu_bytes());
    s.complete(10).unwrap();
    assert!(weak.upgrade().is_none());
    assert_eq!(s.usage().cpu_bytes, 0);
    assert_eq!(s.usage().uploading_bytes, 0);
    assert_eq!(s.usage().gpu_bytes, 900);
    assert!(s.complete(9).is_err());
    s.complete(20).unwrap();
    assert_eq!(s.usage().gpu_bytes, 0);
}

#[test]
fn m2_budget_over_budget() {
    let mut w = World::new("oversize");
    w.config.cpu_budget = 1;
    let mut s = w.scheduler();
    assert!(s
        .select([10., 0., 0.], 1, &BTreeMap::new())
        .unwrap_err()
        .contains("budget"));
    assert!(s.request(A, 1).is_err());
    assert!(s.events.is_empty());
    assert_eq!(s.usage().cpu_bytes, 0);
    w.config.cpu_budget = 8192;
    w.config.max_chunks = 1;
    let mut s = w.scheduler();
    s.request(A, 1).unwrap();
    assert!(s.request(B, 0).is_err());
    s.discard(&[A], WAIT).unwrap();
    assert_eq!(s.usage().cpu_bytes, 0);
}

#[test]
fn m2_replay_out_of_order() {
    let mut w = World::new("shuffle");
    w.config.max_chunks = 4;
    w.config.radius = 3;
    let mut first = w.run(Dispatch::ByDistance, None).unwrap();
    let other = w.run(Dispatch::Shuffled(71), None).unwrap();
    assert_ne!(first.scheduler.read_order, other.scheduler.read_order);
    assert_eq!(first.log, other.log);
    assert!(first
        .log
        .ticks
        .iter()
        .all(|entry| entry.commits.windows(2).all(|w| w[0] < w[1])));
    first.drain(WAIT).unwrap();
    assert_eq!(first.scheduler.usage().cpu_bytes, 0);
}

#[test]
fn m2_replay_bench_log() {
    let mut w = World::new("bench");
    w.config.mode = RunMode::Bench;
    let bench = w.run(Dispatch::ByDistance, None).unwrap();
    assert!(bench.log.ticks[0].commits.is_empty());
    assert!(bench
        .log
        .ticks
        .iter()
        .any(|entry| !entry.commits.is_empty()));
    assert!(bench
        .log
        .ticks
        .iter()
        .any(|entry| !entry.evictions.is_empty()));
    let encoded = serde_json::to_vec(&bench.log).unwrap();
    let source: RunLog = serde_json::from_slice(&encoded).unwrap();
    w.config.mode = RunMode::Replay;
    let replay = w.run(Dispatch::Shuffled(71), Some(&source)).unwrap();
    assert_eq!(source, replay.log);
    for i in 0..6 {
        let mut wrong = source.clone();
        match i {
            0 => wrong.revision.push('x'),
            1 => {
                wrong.ticks.pop();
            }
            2 => wrong.ticks[3].tick = 2,
            3 => wrong.ticks[0].commits = vec![A, A],
            4 => wrong.ticks[2].evictions.push(A),
            _ => wrong.ticks[2].hash.clear(),
        }
        let err = w
            .run(Dispatch::ByDistance, Some(&wrong))
            .err()
            .expect("invalid log accepted");
        if i == 5 {
            assert!(err.contains("tick 3") && err.contains("hash"));
        }
    }
}

#[test]
fn m2_replay_timeout() {
    let mut w = World::new("timeout");
    w.config.timeout_ms = 0;
    let mut sim = Simulation::new(&w.dir, &w.manifest, &w.config, 1).unwrap();
    let err = sim
        .execute(&w.manifest, &w.config, Dispatch::ByDistance, None)
        .unwrap_err();
    assert!(err.contains("timeout") && err.contains("tick 1"));
    assert!(sim.scheduler.visible().is_empty());
    assert!(sim.scheduler.events.iter().any(|e| e.op == "error"));
}
