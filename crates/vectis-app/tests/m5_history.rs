//! Historical data must work after the actual producing process and build are gone.
#![cfg(windows)]
use serde_json::json;
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};
use vectis_math::OrthoCamera;
use vectis_protocol::*;
use vectis_supervisor::{
    inspect_snapshot, load_snapshot, pick_snapshot, query_snapshot_spatial, RunOptions, Supervisor,
};

fn view(center: f64) -> CaptureViewRequest {
    CaptureViewRequest {
        name: "roof".into(),
        width: 128,
        height: 128,
        camera: OrthoCamera::top_down(center, 80., 128., 16., 16., 0.25, 200.),
        channels: vec![DiagnosticChannel::Rgb, DiagnosticChannel::EntityId],
    }
}

struct Case {
    _tmp: tempfile::TempDir,
    root: PathBuf,
    supervisor: Supervisor,
    build: PathBuf,
    snapshots: PathBuf,
}
impl Case {
    fn new() -> Self {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().to_owned();
        let supervisor =
            Supervisor::new(PathBuf::from(env!("CARGO_BIN_EXE_vectis-worker"))).unwrap();
        let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/cross_chunk_edit");
        fs::create_dir(root.join("layers")).unwrap();
        for file in [
            "world.vworld",
            "layers/base_city.vlayer",
            "layers/props_override.vlayer",
        ] {
            fs::copy(src.join(file), root.join(file)).unwrap();
        }
        let c = Self {
            _tmp: tmp,
            build: root.join("build"),
            snapshots: root.join("history"),
            root,
            supervisor,
        };
        c.bake();
        c
    }
    fn exec(&self, req: WorkerRequest) -> Result<WorkerPayload, ProtocolError> {
        self.supervisor.execute(&req, &RunOptions::default())
    }
    fn bake(&self) -> String {
        let report = self
            .exec(WorkerRequest::Build {
                run_id: self.supervisor.next_run_id("bake"),
                request: WorldBuildRequest {
                    world_file: self.root.join("world.vworld"),
                    build_dir: self.build.clone(),
                    full_rebake: false,
                    compile_shaders: false,
                },
            })
            .unwrap();
        let WorkerPayload::Build { report } = report else {
            panic!()
        };
        report.world_revision
    }
    fn edit(&self, x: f64) {
        fs::write(
            self.root.join("layers/props_override.vlayer"),
            format!("schema_version 1\noverride \"building_a\" {{\n position x={x:.2}\n}}\n"),
        )
        .unwrap();
    }
    fn job(&self) -> WorkerRequest {
        WorkerRequest::SessionRun {
            run_id: self.supervisor.next_run_id("history"),
            request: Box::new(
                serde_json::from_value(json!({"build_dir":self.build,
                "snapshot_root":self.snapshots,"adapter":{"mode":"warp"},"views":[view(252.)],
                "spatial_query":{"kind":"overlap_all"}}))
                .unwrap(),
            ),
        }
    }
    fn snap(&self) -> SnapshotManifest {
        session(self.exec(self.job()).unwrap())
    }
    fn pick(&self, s: &SnapshotManifest, v: &ViewManifest, x: u32) -> PickRequest {
        PickRequest {
            snapshot_root: self.snapshots.clone(),
            snapshot_id: s.snapshot_id.clone(),
            view_id: v.view_id.clone(),
            x,
            y: 64,
            field_path: Some("position.x".into()),
        }
    }
    fn action(
        &self,
        s: &SnapshotManifest,
        action: CaptureAction,
        views: Vec<CaptureViewRequest>,
    ) -> WorkerRequest {
        WorkerRequest::CameraCapture {
            run_id: self.supervisor.next_run_id("camera"),
            request: Box::new(CameraCaptureRequest {
                snapshot_root: self.snapshots.clone(),
                snapshot_id: s.snapshot_id.clone(),
                world_revision: Some(s.world_revision.clone()),
                views,
                adapter: AdapterSelection::Warp,
                enable_debug_layer: true,
                enable_gbv: false,
                replay_build_dir: None,
                action,
            }),
        }
    }
    fn dir(&self, s: &SnapshotManifest) -> PathBuf {
        self.snapshots.join(&s.snapshot_id)
    }
    fn append(&self, s: &SnapshotManifest, vs: Vec<CaptureViewRequest>) -> Vec<ViewManifest> {
        let WorkerPayload::CameraCapture { report } = self
            .exec(self.action(s, CaptureAction::Capture, vs))
            .unwrap()
        else {
            panic!()
        };
        assert_eq!(report.tick, s.tick);
        assert_eq!(report.snapshot_id, s.snapshot_id);
        assert_eq!(report.world_revision, s.world_revision);
        report.views
    }
}
fn session(payload: WorkerPayload) -> SnapshotManifest {
    let WorkerPayload::SessionRun { report } = payload else {
        panic!()
    };
    report.snapshot
}
fn pixels(s: &SnapshotManifest) -> Vec<u8> {
    fs::read(&s.views[0].channels[&DiagnosticChannel::Rgb]).unwrap()
}

#[test]
fn m5_freeze_provenance() {
    let c = Case::new();
    let a = c.snap();
    c.edit(252.25);
    c.bake();
    let b = c.snap();
    c.edit(270.);
    let base = c.root.join("layers/base_city.vlayer");
    let bytes = fs::read_to_string(&base).unwrap();
    fs::write(&base, bytes.replace("252.0", "220.0")).unwrap();
    fs::rename(&c.build, c.root.join("removed")).unwrap();
    assert_ne!(a.world_revision, b.world_revision);
    for (s, x, layer) in [(&a, 252., "base_city"), (&b, 252.25, "props_override")] {
        let hit = pick_snapshot(&c.pick(s, &s.views[0], 64)).unwrap();
        assert_eq!(hit.entity_id.as_deref(), Some("building_a"));
        assert_eq!(hit.effective_value, Some(json!(x)));
        assert_eq!(hit.provenance.unwrap().layer, layer);
        assert!(hit.source_stale);
        let i = inspect_snapshot(&InspectRequest {
            snapshot_root: c.snapshots.clone(),
            snapshot_id: s.snapshot_id.clone(),
            entity_id: Some("building_a".into()),
            chunk: None,
            include_world_globals: true,
        })
        .unwrap();
        let field = i.entities[0]
            .fields
            .iter()
            .find(|f| f.field_path == "position.x")
            .unwrap();
        assert_eq!(field.value, json!(x));
        assert!(field.source_stale);
        let r = query_snapshot_spatial(&SpatialQueryRequest {
            snapshot_id: s.snapshot_id.clone(),
            snapshot_root: c.snapshots.clone(),
            query: SpatialQueryKind::OverlapAll { region: None },
        })
        .unwrap();
        assert!(r.complete);
        for name in [
            "manifest.json",
            "provenance.json",
            "commits.json",
            "query.json",
            "replay.json",
        ] {
            assert!(c.dir(s).join(name).is_file());
        }
        assert!(pixels(s).starts_with(b"\x89PNG"));
    }
    assert_eq!(
        pick_snapshot(&c.pick(&a, &b.views[0], 64))
            .unwrap_err()
            .code,
        ErrorCode::InvalidArgument
    );
    assert_eq!(
        pick_snapshot(&c.pick(&b, &b.views[0], 128))
            .unwrap_err()
            .code,
        ErrorCode::InvalidArgument
    );
}
#[test]
fn m5_freeze_immutable() {
    let c = Case::new();
    let job = c.job();
    let a = session(c.exec(job.clone()).unwrap());
    let file = c.dir(&a).join("snapshot.json");
    let before = fs::read(&file).unwrap();
    assert_eq!(c.exec(job).unwrap_err().code, ErrorCode::InvalidArgument);
    let ready = c.root.join("ready");
    let mut killed = c.job();
    let id = format!("snap-{}-t300", killed.run_id());
    let WorkerRequest::SessionRun { request, .. } = &mut killed else {
        panic!()
    };
    request.hold_before_publish_ms = 20000;
    request.hold_before_publish_ready_file = Some(ready.clone());
    let mut active = c.supervisor.spawn(&killed).unwrap();
    let start = std::time::Instant::now();
    while !ready.is_file() {
        assert!(start.elapsed() < Duration::from_secs(15));
        std::thread::sleep(Duration::from_millis(10));
    }
    active.kill().unwrap();
    assert_eq!(
        active
            .wait_with_timeout(Duration::from_secs(4))
            .unwrap_err()
            .code,
        ErrorCode::WorkerExited
    );
    assert_eq!(
        load_snapshot(&c.snapshots, &id).unwrap_err().code,
        ErrorCode::SnapshotExpired
    );
    assert_eq!(fs::read_dir(&c.snapshots).unwrap().count(), 1);
    assert_eq!(fs::read(&file).unwrap(), before);
    assert!(pick_snapshot(&c.pick(&a, &a.views[0], 64)).unwrap().hit);
}
#[test]
fn m5_freeze_expired() {
    let c = Case::new();
    let s = c.snap();
    c.exec(c.action(&s, CaptureAction::Expire, vec![])).unwrap();
    assert_eq!(
        pick_snapshot(&c.pick(&s, &s.views[0], 64))
            .unwrap_err()
            .code,
        ErrorCode::SnapshotExpired
    );
    assert_eq!(
        c.exec(c.action(&s, CaptureAction::Capture, vec![view(252.)]))
            .unwrap_err()
            .code,
        ErrorCode::SnapshotExpired
    );
    assert_eq!(
        load_snapshot(&c.snapshots, "../build").unwrap_err().code,
        ErrorCode::InvalidArgument
    );
    let WorkerRequest::SessionRun {
        mut request,
        run_id,
    } = c.job()
    else {
        panic!()
    };
    request.views.clear();
    let s = session(
        c.exec(WorkerRequest::SessionJob {
            run_id,
            input: Box::new(ReplayInput {
                session: *request,
                stream: None,
                retention_secs: Some(1),
            }),
            replay_log: None,
        })
        .unwrap(),
    );
    let f = s.timings_ms.frozen.as_ref().unwrap();
    assert!(f.expires_unix_ms.unwrap() >= f.published_unix_ms + 1000);
    std::thread::sleep(Duration::from_millis(1050));
    assert_eq!(
        load_snapshot(&c.snapshots, &s.snapshot_id)
            .unwrap_err()
            .code,
        ErrorCode::SnapshotExpired
    );
}

#[test]
fn m5_capture_same_tick() {
    let c = Case::new();
    let s = c.snap();
    let original = pixels(&s);
    let meta = fs::read(c.dir(&s).join("snapshot.json")).unwrap();
    c.edit(280.);
    c.bake();
    fs::rename(&c.build, c.root.join("removed")).unwrap();
    fs::rename(c.root.join("layers"), c.root.join("away")).unwrap();
    let added = c.append(&s, vec![view(252.), view(254.)]);
    for (v, x) in added.iter().zip([64, 48]) {
        let p = pick_snapshot(&c.pick(&s, v, x)).unwrap();
        assert_eq!(p.entity_id.as_deref(), Some("building_a"));
        assert_eq!(p.effective_value, Some(json!(252.0)));
        assert!(p.source_stale);
    }
    assert_eq!(
        fs::read(&added[0].channels[&DiagnosticChannel::Rgb]).unwrap(),
        original
    );
    let extra = c.append(&s, vec![view(251.)]);
    assert_ne!(extra[0].view_id, added[0].view_id);
    assert_eq!(
        load_snapshot(&c.snapshots, &s.snapshot_id)
            .unwrap()
            .views
            .len(),
        4
    );
    assert_eq!(fs::read(c.dir(&s).join("snapshot.json")).unwrap(), meta);
    assert_eq!(pixels(&s), original);
}

#[test]
fn m5_capture_released() {
    let c = Case::new();
    let s = c.snap();
    let original = pixels(&s);
    c.exec(c.action(&s, CaptureAction::Release, vec![]))
        .unwrap();
    assert!(!c.dir(&s).join("render").exists());
    assert!(pick_snapshot(&c.pick(&s, &s.views[0], 64)).unwrap().hit);
    let err = c
        .exec(c.action(&s, CaptureAction::Capture, vec![view(252.)]))
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::RenderStateExpired);
    c.edit(267.);
    let different = c.bake();
    let mut wrong = c.action(&s, CaptureAction::Replay, vec![]);
    let WorkerRequest::CameraCapture { request, .. } = &mut wrong else {
        panic!()
    };
    request.world_revision = Some(different);
    assert_eq!(
        c.exec(wrong).unwrap_err().code,
        ErrorCode::VerificationFailed
    );
    let replay = session(c.exec(c.action(&s, CaptureAction::Replay, vec![])).unwrap());
    assert_ne!(replay.snapshot_id, s.snapshot_id);
    assert_eq!(replay.world_revision, s.world_revision);
    assert_eq!(replay.logic_hash, s.logic_hash);
    assert_eq!(pixels(&replay), original);
    fs::rename(
        c.build.join("revisions").join(&s.world_revision),
        c.root.join("retired"),
    )
    .unwrap();
    assert!(c.exec(c.action(&s, CaptureAction::Replay, vec![])).is_err());
    assert_eq!(fs::read_dir(&c.snapshots).unwrap().count(), 2);
}

#[test]
fn m5_capture_atomic_batch() {
    let c = Case::new();
    let s = c.snap();
    let original = pixels(&s);
    let mut broken = view(252.);
    broken.width = 0;
    let r = c
        .exec(c.action(&s, CaptureAction::Capture, vec![view(252.), broken]))
        .unwrap_err();
    assert_eq!(r.code, ErrorCode::InvalidArgument);
    assert!(r.message.contains("views[1].width"));
    assert_eq!(
        load_snapshot(&c.snapshots, &s.snapshot_id)
            .unwrap()
            .views
            .len(),
        1
    );
    let added = c.append(&s, vec![view(252.)]);
    fs::write(c.dir(&s).join("render/box_mrt.hlsl"), b"changed").unwrap();
    let err = c
        .exec(c.action(&s, CaptureAction::Capture, vec![view(252.), view(253.)]))
        .unwrap_err();
    assert_eq!(err.code, ErrorCode::VerificationFailed);
    assert_eq!(fs::read_dir(c.dir(&s).join("captures")).unwrap().count(), 1);
    assert!(pick_snapshot(&c.pick(&s, &added[0], 64)).unwrap().hit);
    assert_eq!(pixels(&s), original);
}
