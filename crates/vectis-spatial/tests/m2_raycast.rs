use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    ErrorCode, ProtocolError, RunMode, SessionTimingsMs, SnapshotEntityRecord, SnapshotManifest,
    SpatialHit, SpatialQueryKind, SpatialQueryResult,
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

fn brute_force_raycast(
    snapshot: &SnapshotManifest,
    origin: DVec3,
    direction: DVec3,
    max_distance: f64,
) -> Result<SpatialQueryResult, ProtocolError> {
    let len =
        (direction.x * direction.x + direction.y * direction.y + direction.z * direction.z).sqrt();
    if !len.is_finite() || len < 1e-12 || max_distance <= 0.0 {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "raycast direction must be non-zero and max_distance > 0",
        ));
    }

    let all_world: BTreeSet<ChunkCoord> = snapshot.all_world_chunks.iter().copied().collect();
    let resident: BTreeSet<ChunkCoord> = snapshot.resident_chunks.iter().copied().collect();
    let end = DVec3::new(
        origin.x + direction.x * max_distance,
        origin.y + direction.y * max_distance,
        origin.z + direction.z * max_distance,
    );
    let ray_aabb = Aabb64 {
        min: DVec3::new(
            origin.x.min(end.x),
            origin.y.min(end.y),
            origin.z.min(end.z),
        ),
        max: DVec3::new(
            origin.x.max(end.x),
            origin.y.max(end.y),
            origin.z.max(end.z),
        ),
    };
    let required: BTreeSet<ChunkCoord> = ray_aabb
        .intersected_chunks(snapshot.chunk_size)
        .into_iter()
        .filter(|c| all_world.contains(c))
        .collect();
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

    let dir = DVec3::new(direction.x / len, direction.y / len, direction.z / len);
    let mut hits = Vec::new();
    for e in dedup.values() {
        if let Some(dist) = e.aabb.intersect_ray(origin, dir, max_distance) {
            hits.push(SpatialHit {
                entity_a: e.entity_id.clone(),
                entity_b: None,
                overlap_extents: None,
                ray_distance: Some(dist),
                aabb_a: e.aabb,
                aabb_b: None,
            });
        }
    }
    hits.sort_by(|a, b| {
        a.ray_distance
            .unwrap_or(f64::INFINITY)
            .total_cmp(&b.ray_distance.unwrap_or(f64::INFINITY))
            .then_with(|| a.entity_a.cmp(&b.entity_a))
    });

    Ok(SpatialQueryResult {
        snapshot_id: snapshot.snapshot_id.clone(),
        world_revision: snapshot.world_revision.clone(),
        complete,
        missing_chunks,
        precision: PRECISION_EXACT_BOX.to_string(),
        hits,
    })
}

#[test]
fn public_api_raycast_matches_brute_force_across_scenarios() {
    let snap = SnapshotManifest {
        snapshot_id: "snap-int-ray".to_string(),
        world_revision: "rev-int-3".to_string(),
        run_id: "run-int-3".to_string(),
        mode: RunMode::Replay,
        seed: 17,
        tick: 240,
        logic_hash: "int-ray-hash".to_string(),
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
            // Origin-enclosing box + negative-coordinate box + equal-distance pair + endpoint box
            // + duplicate IDs (first occurrence must win).
            box_entity(
                "z_origin_box",
                DVec3::new(-4.0, 0.0, 0.0),
                DVec3::new(4.0, 4.0, 4.0),
            ),
            box_entity(
                "b_tie",
                DVec3::new(20.0, 0.0, 2.0),
                DVec3::new(24.0, 4.0, 6.0),
            ),
            box_entity(
                "a_tie",
                DVec3::new(20.0, 0.0, -2.0),
                DVec3::new(24.0, 4.0, 2.0),
            ),
            // Duplicate of a_tie far off-ray (ignored).
            box_entity(
                "a_tie",
                DVec3::new(200.0, 100.0, 200.0),
                DVec3::new(204.0, 104.0, 204.0),
            ),
            // Duplicate of ghost_off placed directly on the ray (ignored).
            box_entity(
                "ghost_off",
                DVec3::new(50.0, 50.0, 50.0),
                DVec3::new(54.0, 54.0, 54.0),
            ),
            box_entity(
                "ghost_off",
                DVec3::new(10.0, 0.0, 0.0),
                DVec3::new(14.0, 4.0, 4.0),
            ),
            box_entity(
                "c_endpoint",
                DVec3::new(100.0, 0.0, 0.0),
                DVec3::new(104.0, 4.0, 4.0),
            ),
            box_entity(
                "neg_target",
                DVec3::new(-60.0, 0.0, 0.0),
                DVec3::new(-50.0, 4.0, 4.0),
            ),
        ],
        views: Vec::new(),
        adapter: None,
        dxc: None,
        debug_layer_messages: Vec::new(),
        timings_ms: SessionTimingsMs::default(),
    };

    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    // 1) +X ray starting inside z_origin_box, grazing equal-distance seam (a_tie, b_tie) at t=20,
    //    and hitting exact endpoint c_endpoint at t=100 while staying inside resident (0, 0).
    let q_pos = SpatialQueryKind::Raycast {
        origin: DVec3::new(0.0, 2.0, 2.0),
        direction: DVec3::new(1.0, 0.0, 0.0),
        max_distance: 100.0,
    };
    let res_pos = index
        .execute_query(&snap.snapshot_id, &snap.world_revision, &q_pos)
        .expect("positive raycast");
    assert_eq!(
        res_pos,
        brute_force_raycast(
            &snap,
            DVec3::new(0.0, 2.0, 2.0),
            DVec3::new(1.0, 0.0, 0.0),
            100.0
        )
        .unwrap()
    );
    assert!(res_pos.complete);
    assert!(res_pos.missing_chunks.is_empty());
    let summary: Vec<(&str, f64)> = res_pos
        .hits
        .iter()
        .map(|h| (h.entity_a.as_str(), h.ray_distance.unwrap()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("z_origin_box", 0.0),
            ("a_tie", 20.0),
            ("b_tie", 20.0),
            ("c_endpoint", 100.0),
        ]
    );

    // 2) Unnormalized ray crossing into missing chunk (1, 0): preserves raw-direction missing-chunk
    //    semantics while normalizing direction for exact ray intersection.
    let q_cross = SpatialQueryKind::Raycast {
        origin: DVec3::new(0.0, 2.0, 2.0),
        direction: DVec3::new(5.0, 0.0, 0.0),
        max_distance: 100.0,
    };
    let res_cross = index
        .execute_query(&snap.snapshot_id, &snap.world_revision, &q_cross)
        .expect("unnormalized cross-chunk raycast");
    assert_eq!(
        res_cross,
        brute_force_raycast(
            &snap,
            DVec3::new(0.0, 2.0, 2.0),
            DVec3::new(5.0, 0.0, 0.0),
            100.0
        )
        .unwrap()
    );
    assert!(!res_cross.complete);
    assert_eq!(res_cross.missing_chunks, vec![ChunkCoord::new(1, 0)]);
    assert_eq!(res_cross.hits, res_pos.hits);

    // 3) Negative direction ray into chunk (-1, 0) via `run_spatial_query` helper.
    let q_neg = SpatialQueryKind::Raycast {
        origin: DVec3::new(0.0, 2.0, 2.0),
        direction: DVec3::new(-2.0, 0.0, 0.0),
        max_distance: 80.0,
    };
    let res_neg = run_spatial_query(&snap, &q_neg).expect("negative raycast");
    assert_eq!(
        res_neg,
        brute_force_raycast(
            &snap,
            DVec3::new(0.0, 2.0, 2.0),
            DVec3::new(-2.0, 0.0, 0.0),
            80.0
        )
        .unwrap()
    );
    assert!(res_neg.complete);
    let neg_ids: Vec<&str> = res_neg.hits.iter().map(|h| h.entity_a.as_str()).collect();
    assert_eq!(neg_ids, vec!["z_origin_box", "neg_target"]);

    // 4) Invalid zero direction and non-positive max_distance return Err(InvalidArgument).
    for (dir, max_d) in [
        (DVec3::ZERO, 10.0),
        (DVec3::new(1.0, 0.0, 0.0), 0.0),
        (DVec3::new(1.0, 0.0, 0.0), -1.0),
    ] {
        let err = index
            .execute_query(
                &snap.snapshot_id,
                &snap.world_revision,
                &SpatialQueryKind::Raycast {
                    origin: DVec3::ZERO,
                    direction: dir,
                    max_distance: max_d,
                },
            )
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidArgument);
        assert_eq!(
            err,
            brute_force_raycast(&snap, DVec3::ZERO, dir, max_d).unwrap_err()
        );
    }

    // 5) Shared built-once index still serves OverlapAll, Region, and OverlapEntity cleanly.
    let reg = Aabb64 {
        min: DVec3::new(-10.0, 0.0, -5.0),
        max: DVec3::new(30.0, 5.0, 10.0),
    };
    let res_reg = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Region { region: reg },
        )
        .expect("Region on shared index");
    assert!(res_reg.complete);
    let reg_ids: Vec<&str> = res_reg.hits.iter().map(|h| h.entity_a.as_str()).collect();
    assert_eq!(reg_ids, vec!["a_tie", "b_tie", "z_origin_box"]);

    let res_ov_all = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: Some(reg) },
        )
        .expect("OverlapAll on shared index");
    assert!(res_ov_all.complete);
    assert!(res_ov_all.hits.is_empty());

    let res_ov_ent = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: "z_origin_box".to_string(),
            },
        )
        .expect("OverlapEntity on shared index");
    assert!(!res_ov_ent.complete);
    assert_eq!(res_ov_ent.missing_chunks, vec![ChunkCoord::new(1, 0)]);
    assert!(res_ov_ent.hits.is_empty());
}
