use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};
use vectis_baker::build_world;
use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    SessionRunRequest, SpatialQueryKind, SpatialQueryRequest, SpatialQueryResult, WorkerPayload,
    WorkerRequest, WorldBuildRequest,
};
use vectis_supervisor::{query_snapshot_spatial, RunOptions, Supervisor};
use vectis_world::load_world_manifest;

fn run_scenarios() -> (bool, bool) {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("vx-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let world = dir.join("world.vworld");
    let build_dir = dir.join("build");
    let snapshot_root = dir.join("snapshots");
    fs::write(
        &world,
        "schema_version 1\nchunk_size 256.0\nlayers {\n layer \"base\" path=\"base.vlayer\"\n}\n",
    )
    .unwrap();
    fs::write(
        dir.join("base.vlayer"),
        r#"schema_version 1
entity "bridge" {
    asset "builtin:box"
    position x=255.5 y=3.0 z=128.0
    half_extents x=4.0 y=3.0 z=1.0
}
entity "east_pillar" {
    asset "builtin:box"
    position x=540.0 y=3.0 z=128.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
    )
    .unwrap();
    build_world(&WorldBuildRequest {
        world_file: world,
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .unwrap();
    let primary = ChunkCoord::new(0, 0);
    let resident = ChunkCoord::new(1, 0);
    let query = SpatialQueryKind::Region {
        region: Aabb64 {
            min: DVec3::new(256.25, 1.0, 127.8),
            max: DVec3::new(258.0, 2.0, 128.2),
        },
    };
    let mut req: SessionRunRequest = serde_json::from_value(serde_json::json!({
        "build_dir":build_dir, "snapshot_root":snapshot_root, "allow_backfill":false
    }))
    .unwrap();
    req.load_chunks = Some(vec![resident]);
    req.spatial_query = Some(query.clone());
    let supervisor = Supervisor::new(env!("CARGO_BIN_EXE_vectis-worker").into()).unwrap();
    let request = WorkerRequest::SessionRun {
        run_id: supervisor.next_run_id("xref"),
        request: Box::new(req.clone()),
    };
    let WorkerPayload::SessionRun { report } = supervisor
        .execute(&request, &RunOptions::default())
        .unwrap()
    else {
        panic!("expected a session result")
    };
    let manifest = load_world_manifest(&build_dir, Some(&report.snapshot.world_revision)).unwrap();
    assert_eq!(manifest.entity_chunk_index["bridge"], primary);
    let frozen = SpatialQueryRequest {
        snapshot_root,
        snapshot_id: report.snapshot.snapshot_id,
        query,
    };
    let valid = |r: &SpatialQueryResult| {
        r.hits.iter().any(|h| h.entity_a == "bridge")
            || (!r.complete && r.missing_chunks.contains(&primary))
    };
    let inline = report.spatial_result.unwrap();
    let baseline = query_snapshot_spatial(&frozen).unwrap();
    assert!(
        valid(&inline) && valid(&baseline),
        "inline={inline:?} baseline={baseline:?}"
    );

    let direct =
        vectis_supervisor::load_snapshot(&frozen.snapshot_root, &frozen.snapshot_id).unwrap();
    let res = vectis_spatial::run_spatial_query(&direct, &frozen.query).unwrap();
    println!(
        "direct complete={} missing={:?} hits={}",
        res.complete,
        res.missing_chunks,
        res.hits.len()
    );
    req.load_chunks = Some(vec![ChunkCoord::new(2, 0)]);
    let second = WorkerRequest::SessionRun {
        run_id: supervisor.next_run_id("xref2"),
        request: Box::new(req),
    };
    let WorkerPayload::SessionRun { report: next } =
        supervisor.execute(&second, &RunOptions::default()).unwrap()
    else {
        panic!()
    };
    let q = next.spatial_result.unwrap();
    println!(
        "only east complete={} missing={:?} hits={}",
        q.complete,
        q.missing_chunks,
        q.hits.len()
    );
    assert!(next
        .snapshot
        .entities
        .iter()
        .any(|e| e.entity_id == "east_pillar"));
    fs::remove_dir_all(&dir).unwrap();
    (valid(&res), valid(&q))
}

#[test]
fn review_loaded_snapshot_preserves_missing_owner() {
    assert!(
        run_scenarios().0,
        "load_snapshot followed by run_spatial_query must preserve the missing primary chunk"
    );
}

#[test]
fn review_non_resident_secondary_reports_missing_owner() {
    assert!(
        run_scenarios().1,
        "query over a non-resident secondary chunk must report its missing primary owner"
    );
}
