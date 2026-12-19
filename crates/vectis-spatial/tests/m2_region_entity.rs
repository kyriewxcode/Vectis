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

fn brute_force_region(snapshot: &SnapshotManifest, region: Aabb64) -> SpatialQueryResult {
    let all_world: BTreeSet<ChunkCoord> = snapshot.all_world_chunks.iter().copied().collect();
    let resident: BTreeSet<ChunkCoord> = snapshot.resident_chunks.iter().copied().collect();
    let required: BTreeSet<ChunkCoord> = region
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

    let mut hits = Vec::new();
    for e in dedup.values() {
        if let Some(ov) = e.aabb.overlap_extents(&region) {
            hits.push(SpatialHit {
                entity_a: e.entity_id.clone(),
                entity_b: None,
                overlap_extents: Some(ov),
                ray_distance: None,
                aabb_a: e.aabb,
                aabb_b: None,
            });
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

fn brute_force_overlap_entity(
    snapshot: &SnapshotManifest,
    entity_id: &str,
) -> Result<SpatialQueryResult, ProtocolError> {
    let all_world: BTreeSet<ChunkCoord> = snapshot.all_world_chunks.iter().copied().collect();
    let resident: BTreeSet<ChunkCoord> = snapshot.resident_chunks.iter().copied().collect();

    let mut dedup = BTreeMap::new();
    for e in &snapshot.entities {
        dedup
            .entry(e.entity_id.clone())
            .or_insert_with(|| e.clone());
    }

    let required: BTreeSet<ChunkCoord> = if let Some(target) = dedup.get(entity_id) {
        let mut req: BTreeSet<ChunkCoord> = target.intersected_chunks.iter().copied().collect();
        for c in &target.intersected_chunks {
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let n = ChunkCoord::new(c.x + dx, c.z + dz);
                    if all_world.contains(&n) {
                        req.insert(n);
                    }
                }
            }
        }
        req
    } else {
        all_world
    };

    let missing_chunks: Vec<ChunkCoord> = required
        .iter()
        .filter(|c| !resident.contains(c))
        .copied()
        .collect();
    let complete = missing_chunks.is_empty();

    let Some(target) = dedup.get(entity_id) else {
        if !complete {
            return Ok(SpatialQueryResult {
                snapshot_id: snapshot.snapshot_id.clone(),
                world_revision: snapshot.world_revision.clone(),
                complete: false,
                missing_chunks,
                precision: PRECISION_EXACT_BOX.to_string(),
                hits: Vec::new(),
            });
        }
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            format!(
                "entity '{entity_id}' not found in snapshot '{}'",
                snapshot.snapshot_id
            ),
        ));
    };

    let mut hits = Vec::new();
    for other in dedup.values() {
        if other.entity_id == target.entity_id {
            continue;
        }
        if let Some(ov) = target.aabb.overlap_extents(&other.aabb) {
            hits.push(SpatialHit {
                entity_a: target.entity_id.clone(),
                entity_b: Some(other.entity_id.clone()),
                overlap_extents: Some(ov),
                ray_distance: None,
                aabb_a: target.aabb,
                aabb_b: Some(other.aabb),
            });
        }
    }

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
fn public_api_region_and_overlap_entity_match_brute_force() {
    let partial_snap = SnapshotManifest {
        snapshot_id: "snap-int-region-partial".to_string(),
        world_revision: "rev-int-2".to_string(),
        run_id: "run-int-2".to_string(),
        mode: RunMode::Replay,
        seed: 11,
        tick: 180,
        logic_hash: "int-region-hash".to_string(),
        build_dir: PathBuf::from("build"),
        chunk_size: CHUNK_SIZE,
        all_world_chunks: vec![
            ChunkCoord::new(-2, 0),
            ChunkCoord::new(-1, 0),
            ChunkCoord::new(0, 0),
            ChunkCoord::new(1, 0),
        ],
        resident_chunks: vec![
            ChunkCoord::new(-2, 0),
            ChunkCoord::new(-1, 0),
            ChunkCoord::new(0, 0),
        ],
        sun_angle_deg: [35.0, 55.0],
        entities: vec![
            box_entity(
                "m_wall",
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
                DVec3::new(120.0, 1.0, 1.0),
                DVec3::new(124.0, 5.0, 5.0),
            ),
            box_entity(
                "z_beam",
                DVec3::new(-4.0, 0.5, 0.5),
                DVec3::new(-0.5, 3.5, 3.5),
            ),
            // Face-touching m_wall at x == 5.0 (must NOT overlap).
            box_entity(
                "b_touch",
                DVec3::new(5.0, 0.0, 0.0),
                DVec3::new(8.0, 4.0, 4.0),
            ),
            // Isolated entity in (-2, 0), far from missing chunk (1, 0).
            box_entity(
                "d_far_isolated",
                DVec3::new(-400.0, 0.0, 10.0),
                DVec3::new(-396.0, 4.0, 14.0),
            ),
        ],
        views: Vec::new(),
        adapter: None,
        dxc: None,
        debug_layer_messages: Vec::new(),
        timings_ms: SessionTimingsMs::default(),
    };

    let partial_index = ExactBoxSpatialIndex::from_snapshot(&partial_snap);

    // 1) Region crossing loaded (0, 0) and missing (1, 0).
    let reg_cross = Aabb64 {
        min: DVec3::new(0.0, 0.0, 0.0),
        max: DVec3::new(300.0, 10.0, 10.0),
    };
    let res_reg = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::Region { region: reg_cross },
        )
        .expect("region cross missing");
    assert_eq!(res_reg, brute_force_region(&partial_snap, reg_cross));
    assert!(!res_reg.complete);
    assert_eq!(res_reg.missing_chunks, vec![ChunkCoord::new(1, 0)]);
    let reg_ids: Vec<&str> = res_reg.hits.iter().map(|h| h.entity_a.as_str()).collect();
    assert_eq!(reg_ids, vec!["a_pillar", "b_touch", "m_wall"]);

    // 2) OverlapEntity on "m_wall" (spans (-1, 0) and (0, 0), adjacent to missing (1, 0)).
    let res_ent = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: "m_wall".to_string(),
            },
        )
        .expect("overlap_entity m_wall");
    assert_eq!(
        res_ent,
        brute_force_overlap_entity(&partial_snap, "m_wall").expect("brute force m_wall")
    );
    assert!(!res_ent.complete);
    assert_eq!(res_ent.missing_chunks, vec![ChunkCoord::new(1, 0)]);
    let ent_neighbors: Vec<&str> = res_ent
        .hits
        .iter()
        .map(|h| h.entity_b.as_deref().unwrap())
        .collect();
    assert_eq!(ent_neighbors, vec!["a_pillar", "z_beam"]);

    // 2b) OverlapEntity on "d_far_isolated" in (-2, 0), far from missing (1, 0): complete & empty.
    let res_far = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: "d_far_isolated".to_string(),
            },
        )
        .expect("overlap_entity d_far_isolated");
    assert_eq!(
        res_far,
        brute_force_overlap_entity(&partial_snap, "d_far_isolated").expect("brute force far")
    );
    assert!(res_far.complete);
    assert!(res_far.missing_chunks.is_empty());
    assert!(res_far.hits.is_empty());

    // 3) OverlapEntity on absent target with missing chunks -> Ok(complete=false).
    let res_absent_partial = run_spatial_query(
        &partial_snap,
        &SpatialQueryKind::OverlapEntity {
            entity_id: "maybe_unloaded".to_string(),
        },
    )
    .expect("absent target on partial snapshot returns Ok(complete=false)");
    assert_eq!(
        res_absent_partial,
        brute_force_overlap_entity(&partial_snap, "maybe_unloaded").expect("brute force absent")
    );
    assert!(!res_absent_partial.complete);
    assert!(res_absent_partial.hits.is_empty());

    // 4) Complete snapshot: absent target returns Err(InvalidArgument).
    let mut complete_snap = partial_snap.clone();
    complete_snap.snapshot_id = "snap-int-region-complete".to_string();
    complete_snap.resident_chunks = complete_snap.all_world_chunks.clone();
    let complete_index = ExactBoxSpatialIndex::from_snapshot(&complete_snap);

    let err_absent = complete_index.execute_query(
        &complete_snap.snapshot_id,
        &complete_snap.world_revision,
        &SpatialQueryKind::OverlapEntity {
            entity_id: "truly_missing".to_string(),
        },
    );
    assert_eq!(
        err_absent,
        brute_force_overlap_entity(&complete_snap, "truly_missing")
    );
    assert_eq!(err_absent.unwrap_err().code, ErrorCode::InvalidArgument);

    // 5) Shared index reuse: OverlapAll still succeeds on the same index.
    let res_all = complete_index
        .execute_query(
            &complete_snap.snapshot_id,
            &complete_snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: None },
        )
        .expect("OverlapAll on shared index");
    assert!(res_all.complete);
    let pairs: Vec<(&str, &str)> = res_all
        .hits
        .iter()
        .map(|h| (h.entity_a.as_str(), h.entity_b.as_deref().unwrap()))
        .collect();
    assert_eq!(
        pairs,
        vec![
            ("a_pillar", "m_wall"),
            ("a_pillar", "z_beam"),
            ("m_wall", "z_beam"),
        ]
    );
}
