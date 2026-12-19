use std::path::PathBuf;
use vectis_math::{ChunkCoord, DVec3};
use vectis_protocol::{RunMode, SessionTimingsMs, SnapshotManifest, SpatialQueryKind};
use vectis_spatial::run_spatial_query;

#[test]
fn review_raycast_missing_chunk_independent_of_direction_scale() {
    let missing = ChunkCoord::new(1, 0);
    let first = ChunkCoord::new(0, 0);
    let snapshot = SnapshotManifest {
        snapshot_id: "frozen".into(),
        world_revision: "revision".into(),
        run_id: "run".into(),
        mode: RunMode::Replay,
        seed: 42,
        tick: 300,
        logic_hash: "test".into(),
        build_dir: PathBuf::from("build"),
        chunk_size: 256.0,
        all_world_chunks: vec![first, missing],
        resident_chunks: vec![first],
        sun_angle_deg: [35.0, 55.0],
        entities: Vec::new(),
        views: Vec::new(),
        adapter: None,
        dxc: None,
        debug_layer_messages: Vec::new(),
        timings_ms: SessionTimingsMs::default(),
    };
    for dx in [1.0, 0.1, 2.0] {
        let q = SpatialQueryKind::Raycast {
            origin: DVec3::new(254.0, 3.0, 128.0),
            direction: DVec3::new(dx, 0.0, 0.0),
            max_distance: 10.0,
        };
        let result = run_spatial_query(&snapshot, &q).unwrap();
        assert!(!result.complete, "x=254..264, dx={dx}, result={result:?}");
        assert_eq!(result.missing_chunks, vec![missing]);
    }
}
