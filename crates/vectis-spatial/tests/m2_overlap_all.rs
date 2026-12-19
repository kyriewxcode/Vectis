use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    RunMode, SessionTimingsMs, SnapshotEntityRecord, SnapshotManifest, SpatialHit,
    SpatialQueryKind, SpatialQueryResult,
};
use vectis_spatial::{
    run_spatial_query, ExactBoxSpatialIndex, SpatialBackend, PRECISION_EXACT_BOX,
};

const CHUNK_SIZE: f64 = 256.0;

fn box_entity(id: &str, min: DVec3, max: DVec3) -> SnapshotEntityRecord {
    let aabb = Aabb64 { min, max };
    let center = aabb.center();
    let half_extents = aabb.half_extents();
    SnapshotEntityRecord {
        entity_id: id.to_string(),
        home_chunk: ChunkCoord::from_world_pos(center, CHUNK_SIZE),
        intersected_chunks: aabb.intersected_chunks(CHUNK_SIZE),
        asset: "builtin:box".to_string(),
        mesh_hash: "boxhash".to_string(),
        position: center,
        half_extents,
        color: [0.5, 0.5, 0.5],
        aabb,
    }
}

fn brute_force_overlap_all(
    snapshot: &SnapshotManifest,
    region: Option<Aabb64>,
) -> SpatialQueryResult {
    let all_world: BTreeSet<ChunkCoord> = snapshot.all_world_chunks.iter().copied().collect();
    let resident: BTreeSet<ChunkCoord> = snapshot.resident_chunks.iter().copied().collect();
    let required: BTreeSet<ChunkCoord> = match region {
        None => all_world,
        Some(r) => r
            .intersected_chunks(snapshot.chunk_size)
            .into_iter()
            .filter(|c| all_world.contains(c))
            .collect(),
    };
    let missing_chunks: Vec<ChunkCoord> = required
        .iter()
        .filter(|c| !resident.contains(c))
        .copied()
        .collect();
    let complete = missing_chunks.is_empty();

    let mut dedup = BTreeMap::new();
    for e in &snapshot.entities {
        dedup
            .entry(e.entity_id.clone())
            .or_insert_with(|| e.clone());
    }
    let candidates: Vec<&SnapshotEntityRecord> = dedup
        .values()
        .filter(|e| match region {
            Some(r) => e.aabb.overlap_extents(&r).is_some(),
            None => true,
        })
        .collect();

    let mut hits = Vec::new();
    for i in 0..candidates.len() {
        for j in (i + 1)..candidates.len() {
            let a = candidates[i];
            let b = candidates[j];
            if let Some(ov) = a.aabb.overlap_extents(&b.aabb) {
                hits.push(SpatialHit {
                    entity_a: a.entity_id.clone(),
                    entity_b: Some(b.entity_id.clone()),
                    overlap_extents: Some(ov),
                    ray_distance: None,
                    aabb_a: a.aabb,
                    aabb_b: Some(b.aabb),
                });
            }
        }
    }

    SpatialQueryResult {
        snapshot_id: snapshot.snapshot_id.clone(),
        world_revision: snapshot.world_revision.clone(),
        complete,
        missing_chunks,
        precision: PRECISION_EXACT_BOX.to_string(),
        hits,
    }
}

#[test]
fn public_api_overlap_all_matches_brute_force_across_scenarios() {
    let snap = SnapshotManifest {
        snapshot_id: "snap-int-1".to_string(),
        world_revision: "rev-int-1".to_string(),
        run_id: "run-int-1".to_string(),
        mode: RunMode::Replay,
        seed: 7,
        tick: 120,
        logic_hash: "int-hash".to_string(),
        build_dir: PathBuf::from("build"),
        chunk_size: CHUNK_SIZE,
        all_world_chunks: vec![
            ChunkCoord::new(-1, 0),
            ChunkCoord::new(0, 0),
            ChunkCoord::new(1, 0),
        ],
        resident_chunks: vec![ChunkCoord::new(-1, 0), ChunkCoord::new(0, 0)],
        sun_angle_deg: [35.0, 55.0],
        entities: vec![
            // Unsorted IDs, negative coordinates, duplicates, face-touching, and region edges.
            box_entity(
                "z_wall",
                DVec3::new(-5.0, 0.0, 0.0),
                DVec3::new(5.0, 4.0, 4.0),
            ),
            box_entity(
                "a_pillar",
                DVec3::new(-1.0, 1.0, 1.0),
                DVec3::new(3.0, 5.0, 5.0),
            ),
            // Duplicate of a_pillar far away (first occurrence must win).
            box_entity(
                "a_pillar",
                DVec3::new(100.0, 1.0, 1.0),
                DVec3::new(102.0, 5.0, 5.0),
            ),
            // Touches z_wall on x == 5.0 (must NOT overlap).
            box_entity(
                "b_touch",
                DVec3::new(5.0, 0.0, 0.0),
                DVec3::new(8.0, 4.0, 4.0),
            ),
            // Overlaps z_wall on [-5, -2], outside region [0, 10]^3.
            box_entity(
                "c_outside_reg",
                DVec3::new(-6.0, 0.0, 0.0),
                DVec3::new(-2.0, 4.0, 4.0),
            ),
        ],
        views: Vec::new(),
        adapter: None,
        dxc: None,
        debug_layer_messages: Vec::new(),
        timings_ms: SessionTimingsMs::default(),
    };

    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    let full = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: None },
        )
        .expect("full overlap_all");
    assert_eq!(full, brute_force_overlap_all(&snap, None));
    assert!(!full.complete);
    assert_eq!(full.missing_chunks, vec![ChunkCoord::new(1, 0)]);
    assert_eq!(full.hits.len(), 2);

    let region = Aabb64 {
        min: DVec3::new(0.0, 0.0, 0.0),
        max: DVec3::new(10.0, 10.0, 10.0),
    };
    let in_region = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(region),
            },
        )
        .expect("region overlap_all");
    assert_eq!(in_region, brute_force_overlap_all(&snap, Some(region)));
    assert!(in_region.complete);
    assert!(in_region.missing_chunks.is_empty());
    assert_eq!(in_region.hits.len(), 1);
    assert_eq!(in_region.hits[0].entity_a, "a_pillar");
    assert_eq!(in_region.hits[0].entity_b.as_deref(), Some("z_wall"));

    let via_helper = run_spatial_query(
        &snap,
        &SpatialQueryKind::OverlapAll {
            region: Some(region),
        },
    )
    .expect("run_spatial_query helper");
    assert_eq!(via_helper, in_region);
}
