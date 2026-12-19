//! Spatial completeness after a real Worker has published and exited.
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use vectis_baker::build_world;
use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    SessionRunReport, SessionRunRequest, SnapshotManifest, SpatialQueryKind, SpatialQueryRequest,
    SpatialQueryResult, WorkerPayload, WorkerRequest, WorldBuildRequest,
};
use vectis_spatial::run_spatial_query;
use vectis_supervisor::{load_snapshot, query_snapshot_spatial, RunOptions, Supervisor};

const OWNER: ChunkCoord = ChunkCoord::new(0, 0);
const SECONDARY: ChunkCoord = ChunkCoord::new(1, 0);
const REMOTE: ChunkCoord = ChunkCoord::new(2, 0);

fn region(x: f64) -> SpatialQueryKind {
    SpatialQueryKind::Region {
        region: Aabb64::from_center_half_extents(
            DVec3::new(x, 3., 128.),
            DVec3::new(0.25, 0.25, 0.25),
        ),
    }
}

fn check(result: &SpatialQueryResult, missing: &[ChunkCoord], hits: &[&str]) {
    assert_eq!(result.complete, missing.is_empty(), "{result:?}");
    assert_eq!(result.missing_chunks, missing, "{result:?}");
    assert_eq!(
        result
            .hits
            .iter()
            .map(|hit| hit.entity_a.as_str())
            .collect::<Vec<_>>(),
        hits,
        "{result:?}"
    );
}

struct Project {
    root: PathBuf,
    build: PathBuf,
    snapshots: PathBuf,
}

impl Project {
    fn new(tag: &str) -> Self {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("vx-{tag}-{}-{stamp}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let world_file = root.join("world.vworld");
        let build = root.join("build");
        let snapshots = root.join("published");
        fs::write(
            &world_file,
            r#"schema_version 1
chunk_size 256.0
layers {
    layer "base" path="base.vlayer"
}
"#,
        )
        .unwrap();
        fs::write(
            root.join("base.vlayer"),
            r#"schema_version 1
entity "bridge" {
    asset "builtin:box"
    position x=255.5 y=3.0 z=128.0
    half_extents x=4.0 y=3.0 z=1.0
}
entity "remote" {
    asset "builtin:box"
    position x=540.0 y=3.0 z=128.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
        )
        .unwrap();
        let report = build_world(&WorldBuildRequest {
            world_file,
            build_dir: build.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap();
        assert_eq!(report.total_chunks, 3);
        Self {
            root,
            build,
            snapshots,
        }
    }

    fn publish(&self, chunks: &[ChunkCoord]) -> SessionRunReport {
        let supervisor = Supervisor::new(env!("CARGO_BIN_EXE_vectis-worker").into()).unwrap();
        let mut session: SessionRunRequest = serde_json::from_value(json!({
            "build_dir": self.build,
            "snapshot_root": self.snapshots,
            "load_chunks": chunks,
            "allow_backfill": false
        }))
        .unwrap();
        session.spatial_query = Some(region(258.));
        let request = WorkerRequest::SessionRun {
            run_id: supervisor.next_run_id("cross-cell"),
            request: Box::new(session),
        };
        let WorkerPayload::SessionRun { report } = supervisor
            .execute(&request, &RunOptions::default())
            .unwrap()
        else {
            panic!("missing session report")
        };
        assert_eq!(report.snapshot.resident_chunks, chunks);
        *report
    }

    fn request(&self, report: &SessionRunReport) -> SpatialQueryRequest {
        SpatialQueryRequest {
            snapshot_root: self.snapshots.clone(),
            snapshot_id: report.snapshot.snapshot_id.clone(),
            query: region(258.),
        }
    }

    fn published_json(&self, report: &SessionRunReport) -> Value {
        let path = self
            .snapshots
            .join(&report.snapshot.snapshot_id)
            .join("snapshot.json");
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    /// Create an old-format copy, preserving the actual published snapshot.
    fn legacy_request(&self, report: &SessionRunReport) -> SpatialQueryRequest {
        let mut request = self.request(report);
        request.snapshot_root = self.root.join("legacy");
        request.snapshot_id = format!("old-{}", request.snapshot_id);
        let mut json = self.published_json(report);
        json.as_object_mut().unwrap().remove("spatial_dependencies");
        json["snapshot_id"] = json!(request.snapshot_id);
        let folder = request.snapshot_root.join(&request.snapshot_id);
        fs::create_dir_all(&folder).unwrap();
        fs::write(
            folder.join("snapshot.json"),
            serde_json::to_vec(&json).unwrap(),
        )
        .unwrap();
        request
    }

    fn park_build(&self) {
        fs::rename(&self.build, self.root.join("parked")).unwrap();
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn m2_worker_stream_replay() {
    let project = Project::new("worker-stream");
    let supervisor = Supervisor::new(env!("CARGO_BIN_EXE_vectis-worker").into()).unwrap();
    let run = |mode: vectis_protocol::RunMode, replay_log: Option<PathBuf>| {
        let config = vectis_protocol::StreamConfig {
            mode,
            seed: 73,
            track: [[540., 12., 128.], [260., 12., 128.]]
                .into_iter()
                .flat_map(|camera| [camera; 8])
                .collect(),
            radius: 0,
            max_chunks: 1,
            cpu_budget: 8192,
            gpu_budget: 0,
            timeout_ms: 5000,
        };
        let request = WorkerRequest::StreamRun {
            run_id: supervisor.next_run_id("stream"),
            request: Box::new(
                serde_json::from_value(json!({
                    "build_dir": project.build,
                    "snapshot_root": project.snapshots,
                    "mode": mode,
                    "seed": config.seed,
                    "target_tick": config.track.len(),
                    "spatial_query": region(258.),
                }))
                .unwrap(),
            ),
            config: Box::new(config),
            replay_log,
        };
        let WorkerPayload::SessionRun { report } = supervisor
            .execute(&request, &RunOptions::default())
            .unwrap()
        else {
            panic!("missing worker report")
        };
        check(report.spatial_result.as_ref().unwrap(), &[], &["bridge"]);
        assert_eq!(report.snapshot.resident_chunks, [SECONDARY]);
        let folder = project.snapshots.join(&report.snapshot.snapshot_id);
        assert!(folder.join("stream-events.json").is_file());
        (report.snapshot.logic_hash, folder.join("stream-log.json"))
    };
    let (hash, log) = run(vectis_protocol::RunMode::Bench, None);
    let (replayed, recorded) = run(vectis_protocol::RunMode::Replay, Some(log.clone()));
    assert_eq!(hash, replayed);
    assert_eq!(fs::read(log).unwrap(), fs::read(recorded).unwrap());
}

#[test]
fn m5_completeness_remote_ref() {
    let project = Project::new("remote");
    for (resident, missing) in [(REMOTE, vec![OWNER, SECONDARY]), (SECONDARY, vec![OWNER])] {
        let report = project.publish(&[resident]);
        let request = project.request(&report);
        let inline = report.spatial_result.as_ref().unwrap();
        check(inline, &missing, &[]);
        let loaded = load_snapshot(&request.snapshot_root, &request.snapshot_id).unwrap();
        assert_eq!(&run_spatial_query(&loaded, &request.query).unwrap(), inline);
        assert_eq!(&query_snapshot_spatial(&request).unwrap(), inline);

        // Same secondary cell, but far from the bridge's actual extent.
        let unrelated = run_spatial_query(&loaded, &region(400.)).unwrap();
        if resident == REMOTE {
            check(&unrelated, &[SECONDARY], &[]);
            check(
                &run_spatial_query(&loaded, &region(540.)).unwrap(),
                &[],
                &["remote"],
            );
        } else {
            check(&unrelated, &[], &[]);
        }
    }
}

#[test]
fn m5_completeness_serde() {
    // Deserialize in a fresh process so an in-memory lookup keyed by run ID
    // cannot stand in for persisted dependency data.
    const INPUT: &str = "VECTIS_TEST_OFFLINE_SNAPSHOT_JSON";
    if let Some(path) = std::env::var_os(INPUT) {
        let direct: SnapshotManifest = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        let round_trip: SnapshotManifest =
            serde_json::from_value(serde_json::to_value(&direct).unwrap()).unwrap();
        for snapshot in [&direct, &round_trip] {
            assert!(!snapshot.build_dir.exists());
            check(
                &run_spatial_query(snapshot, &region(258.)).unwrap(),
                &[OWNER],
                &[],
            );
            check(
                &run_spatial_query(snapshot, &region(400.)).unwrap(),
                &[],
                &[],
            );
        }
        println!("verified standalone dependency data");
        return;
    }

    let project = Project::new("serde");
    let report = project.publish(&[SECONDARY]);
    let published = project.published_json(&report);
    let deps = published["spatial_dependencies"]
        .as_array()
        .expect("dependency list");
    assert!(!deps.is_empty());
    let standalone = project.root.join("standalone.json");
    fs::write(&standalone, serde_json::to_vec(&published).unwrap()).unwrap();
    project.park_build();
    fs::rename(&project.snapshots, project.root.join("parked-snapshots")).unwrap();
    let child = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "m5_completeness_serde", "--nocapture"])
        .env(INPUT, standalone)
        .output()
        .unwrap();
    assert!(
        child.status.success()
            && String::from_utf8_lossy(&child.stdout)
                .contains("verified standalone dependency data"),
        "{child:?}"
    );
}

#[test]
fn m5_completeness_offline() {
    let project = Project::new("offline");
    let partial = project.publish(&[SECONDARY]);
    let full = project.publish(&[OWNER, SECONDARY, REMOTE]);
    let legacy_partial = project.legacy_request(&partial);
    let legacy_full = project.legacy_request(&full);
    project.park_build();

    let request = project.request(&partial);
    check(&query_snapshot_spatial(&request).unwrap(), &[OWNER], &[]);
    let loaded = load_snapshot(&request.snapshot_root, &request.snapshot_id).unwrap();
    check(
        &run_spatial_query(&loaded, &request.query).unwrap(),
        &[OWNER],
        &[],
    );
    check(
        &query_snapshot_spatial(&legacy_full).unwrap(),
        &[],
        &["bridge"],
    );
    let error = query_snapshot_spatial(&legacy_partial)
        .expect_err("legacy partial snapshot cannot establish cross-cell coverage without cache");
    assert!(!error.message.trim().is_empty());
}
