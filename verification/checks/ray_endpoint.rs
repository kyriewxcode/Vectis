use std::path::PathBuf;
use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    RunMode, SessionTimingsMs, SnapshotEntityRecord, SnapshotManifest, SpatialQueryKind,
};
use vectis_spatial::run_spatial_query;

#[test]
fn review_closed_ray_endpoint_requires_the_chunk_containing_the_hit() {
    let first = ChunkCoord::new(0, 0);
    let next = ChunkCoord::new(1, 0);
    let position = DVec3::new(257.0, 3.0, 128.0);
    let half_extents = DVec3::new(1.0, 1.0, 1.0);
    let aabb = Aabb64::from_center_half_extents(position, half_extents);
    assert_eq!(aabb.intersected_chunks(256.0), vec![next]);
    let target = SnapshotEntityRecord {
        entity_id: "edge".into(),
        home_chunk: next,
        intersected_chunks: vec![next],
        position,
        half_extents,
        aabb,
        asset: "builtin:box".into(),
        mesh_hash: "box".into(),
        color: [1.0, 0.5, 0.2],
    };
    let full = SnapshotManifest {
        snapshot_id: "full".into(),
        world_revision: "rev".into(),
        run_id: "run".into(),
        mode: RunMode::Replay,
        seed: 42,
        tick: 300,
        logic_hash: "full".into(),
        build_dir: PathBuf::from("build"),
        chunk_size: 256.0,
        all_world_chunks: vec![first, next],
        resident_chunks: vec![first, next],
        sun_angle_deg: [35.0, 55.0],
        entities: vec![target],
        views: Vec::new(),
        adapter: None,
        dxc: None,
        debug_layer_messages: Vec::new(),
        timings_ms: SessionTimingsMs::default(),
    };
    let mut partial = full.clone();
    partial.snapshot_id = "partial".into();
    partial.logic_hash = "partial".into();
    partial.resident_chunks = vec![first];
    partial.entities.clear();
    let mut failures = Vec::new();
    for dx in [1.0, 0.1, 10.0] {
        let ray = |max_distance| SpatialQueryKind::Raycast {
            origin: DVec3::new(254.0, 3.0, 128.0),
            direction: DVec3::new(dx, 0.0, 0.0),
            max_distance,
        };
        let short = run_spatial_query(&partial, &ray(1.999)).unwrap();
        assert!(
            short.complete && short.hits.is_empty() && short.missing_chunks.is_empty(),
            "{short:?}"
        );
        let hit = run_spatial_query(&full, &ray(2.0)).unwrap();
        assert!(hit.complete && hit.hits.len() == 1, "{hit:?}");
        assert_eq!(hit.hits[0].entity_a, "edge");
        assert_eq!(hit.hits[0].ray_distance, Some(2.0));
        let missing = run_spatial_query(&partial, &ray(2.0)).unwrap();
        if missing.complete || missing.missing_chunks != [next] {
            failures.push(format!("dx={dx}: full hit at t=2.0, partial={missing:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
