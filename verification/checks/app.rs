use std::fs;
use vectis_baker::build_world;
use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    SessionRunRequest, SpatialQueryKind, WorkerPayload, WorkerRequest, WorldBuildRequest,
};
use vectis_supervisor::{RunOptions, Supervisor};

#[test]
fn review_external_ref_never_makes_a_false_complete_empty_result() {
    let stamp = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("vectis-region-{}-{stamp}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let world = dir.join("world.vworld");
    fs::write(
        &world,
        "schema_version 1\nchunk_size 256.0\nlayers {\n layer \"base\" path=\"base.vlayer\"\n}\n",
    )
    .unwrap();
    fs::write(dir.join("base.vlayer"), "schema_version 1\nentity \"bridge\" {\n asset \"builtin:box\"\n position x=255.5 y=3.0 z=128.0\n half_extents x=1.0 y=3.0 z=1.0\n}\n").unwrap();
    let build_dir = dir.join("build");
    build_world(&WorldBuildRequest {
        world_file: world,
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .unwrap();
    let supervisor = Supervisor::new(env!("CARGO_BIN_EXE_vectis-worker").into()).unwrap();
    for backfill in [true, false] {
        let mut req: SessionRunRequest = serde_json::from_value(serde_json::json!({
            "build_dir":build_dir, "snapshot_root":dir.join("snapshots"), "allow_backfill":backfill
        }))
        .unwrap();
        req.load_chunks = Some(vec![ChunkCoord::new(1, 0)]);
        req.spatial_query = Some(SpatialQueryKind::Region {
            region: Aabb64 {
                min: DVec3::new(256.1, 1.0, 127.8),
                max: DVec3::new(256.4, 2.0, 128.2),
            },
        });
        let request = WorkerRequest::SessionRun {
            run_id: supervisor.next_run_id("cross-region"),
            request: Box::new(req),
        };
        let WorkerPayload::SessionRun { report } = supervisor
            .execute(&request, &RunOptions::default())
            .unwrap()
        else {
            panic!("expected a session result")
        };
        let result = report.spatial_result.unwrap();
        if backfill || result.complete {
            assert!(
                result.hits.iter().any(|h| h.entity_a == "bridge"),
                "backfill={backfill} {result:?}"
            );
        } else {
            assert!(
                result.missing_chunks.contains(&ChunkCoord::new(0, 0)),
                "{result:?}"
            );
        }
    }
}
