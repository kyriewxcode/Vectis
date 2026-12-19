use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    ErrorCode, ProtocolError, RunMode, SessionTimingsMs, SnapshotEntityRecord, SnapshotManifest,
    SpatialHit, SpatialQueryKind, SpatialQueryResult,
};

use crate::{run_spatial_query, ExactBoxSpatialIndex, SpatialBackend, PRECISION_EXACT_BOX};

const CHUNK_SIZE: f64 = 256.0;

fn make_box_entity(id: &str, center: DVec3, half_extents: DVec3) -> SnapshotEntityRecord {
    let aabb = Aabb64::from_center_half_extents(center, half_extents);
    let home = ChunkCoord::from_world_pos(center, CHUNK_SIZE);
    SnapshotEntityRecord {
        entity_id: id.to_string(),
        home_chunk: home,
        intersected_chunks: aabb.intersected_chunks(CHUNK_SIZE),
        asset: "builtin:box".to_string(),
        mesh_hash: "boxhash".to_string(),
        position: center,
        half_extents,
        color: [0.8, 0.5, 0.2],
        aabb,
    }
}

fn make_aabb_entity(id: &str, aabb: Aabb64) -> SnapshotEntityRecord {
    let center = aabb.center();
    let half_extents = aabb.half_extents();
    let home = ChunkCoord::from_world_pos(center, CHUNK_SIZE);
    SnapshotEntityRecord {
        entity_id: id.to_string(),
        home_chunk: home,
        intersected_chunks: aabb.intersected_chunks(CHUNK_SIZE),
        asset: "builtin:box".to_string(),
        mesh_hash: "boxhash".to_string(),
        position: center,
        half_extents,
        color: [0.2, 0.6, 0.9],
        aabb,
    }
}

fn make_snapshot(
    snapshot_id: &str,
    all_world_chunks: Vec<ChunkCoord>,
    resident_chunks: Vec<ChunkCoord>,
    entities: Vec<SnapshotEntityRecord>,
) -> SnapshotManifest {
    SnapshotManifest {
        snapshot_id: snapshot_id.to_string(),
        world_revision: "rev-m2-region".to_string(),
        run_id: "run-m2-region".to_string(),
        mode: RunMode::Replay,
        seed: 42,
        tick: 300,
        logic_hash: "m2-region-hash".to_string(),
        build_dir: PathBuf::from("build"),
        chunk_size: CHUNK_SIZE,
        all_world_chunks,
        resident_chunks,
        sun_angle_deg: [35.0, 55.0],
        entities,
        views: Vec::new(),
        adapter: None,
        dxc: None,
        debug_layer_messages: Vec::new(),
        timings_ms: SessionTimingsMs::default(),
    }
}

/// Independent brute-force oracle for `SpatialQueryKind::Region` matching the exact M1 contract.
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

/// Independent brute-force oracle for `SpatialQueryKind::OverlapEntity` matching the exact M1
/// contract (first-wins EntityId dedup, 1-chunk neighborhood missing check, missing-target
/// error vs partial residency, self-skip, and ascending neighbor EntityId order).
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

fn assert_region_hits_canonical(hits: &[SpatialHit]) {
    for hit in hits {
        assert!(hit.entity_b.is_none(), "Region hit must not set entity_b");
        assert!(hit.aabb_b.is_none(), "Region hit must not set aabb_b");
        assert!(
            hit.ray_distance.is_none(),
            "Region hit must not set ray_distance"
        );
        let ov = hit
            .overlap_extents
            .expect("Region hit must have overlap_extents");
        assert!(ov.x > 0.0 && ov.y > 0.0 && ov.z > 0.0);
    }
    for pair in hits.windows(2) {
        assert!(
            pair[0].entity_a < pair[1].entity_a,
            "Region hits must be strictly ascending without duplicates: {} vs {}",
            pair[0].entity_a,
            pair[1].entity_a
        );
    }
}

fn assert_overlap_entity_hits_canonical(target_id: &str, hits: &[SpatialHit]) {
    for hit in hits {
        assert_eq!(
            hit.entity_a, target_id,
            "OverlapEntity hit entity_a must always be target"
        );
        let other = hit
            .entity_b
            .as_ref()
            .expect("OverlapEntity hit must set entity_b");
        assert_ne!(
            other, target_id,
            "OverlapEntity must never report self-overlap for '{target_id}'"
        );
        assert!(hit.aabb_b.is_some(), "OverlapEntity hit must set aabb_b");
        assert!(
            hit.ray_distance.is_none(),
            "OverlapEntity hit must not set ray_distance"
        );
        let ov = hit
            .overlap_extents
            .expect("OverlapEntity hit must have overlap_extents");
        assert!(ov.x > 0.0 && ov.y > 0.0 && ov.z > 0.0);
    }
    for pair in hits.windows(2) {
        let left_b = pair[0].entity_b.as_ref().unwrap();
        let right_b = pair[1].entity_b.as_ref().unwrap();
        assert!(
            left_b < right_b,
            "OverlapEntity hits must be strictly ascending by entity_b: {left_b} vs {right_b}"
        );
    }
}

#[test]
fn m2_region_prune() {
    // 8x8 chunk sparse world spanning [-1024, 1024)^2 across negative and positive coordinates.
    let mut chunks = Vec::with_capacity(64);
    for cz in -4..4 {
        for cx in -4..4 {
            chunks.push(ChunkCoord::new(cx, cz));
        }
    }

    // 4096 sparse boxes (64 per chunk on an 8x8 sub-grid with 32m spacing).
    let half = DVec3::new(1.25, 2.0, 1.25);
    let mut raw_entities = Vec::with_capacity(4096);
    let mut slot = 0usize;

    let mut cross_overlap_id = String::new();
    let mut multi_overlap_target_id = String::new();
    let mut face_touch_left_id = String::new();
    let mut isolated_far_id = String::new();
    let mut border_chunk_overlap_id = String::new();

    for cz in -4_i32..4 {
        for cx in -4_i32..4 {
            for gz in 0_usize..8 {
                for gx in 0_usize..8 {
                    let mut x = (cx as f64) * CHUNK_SIZE + (gx as f64) * 32.0 + 16.0;
                    let mut y = 4.0 + ((gx + gz) % 3) as f64 * 0.5;
                    let mut z = (cz as f64) * CHUNK_SIZE + (gz as f64) * 32.0 + 16.0;

                    // Deterministic non-spatial ID permutation decoupling ID order from locality.
                    let scrambled_id = (slot * 2657 + 137) % 4096;
                    let id = format!("sparse_{scrambled_id:04}");

                    // 16 in-chunk overlaps across the 8x8 world: shift (3, 3) to overlap (2, 3).
                    if (cx + cz).rem_euclid(4) == 0 && gx == 3 && gz == 3 {
                        x = (cx as f64) * CHUNK_SIZE + 2.0 * 32.0 + 16.0 + 2.0;
                        y = 4.0 + ((2 + 3) % 3) as f64 * 0.5;
                    }

                    // Multi-overlap cluster inside chunk (0, 0) around (2, 3): shift (1, 3) and (2, 4)
                    // onto (2, 3) so (2, 3) overlaps 3 distinct neighbors simultaneously.
                    if cx == 0 && cz == 0 {
                        let base_x = 2.0 * 32.0 + 16.0;
                        let base_y = 4.0 + ((2 + 3) % 3) as f64 * 0.5;
                        let base_z = 3.0 * 32.0 + 16.0;
                        if gx == 2 && gz == 3 {
                            multi_overlap_target_id = id.clone();
                        } else if gx == 1 && gz == 3 {
                            x = base_x - 1.5;
                            y = base_y;
                            z = base_z;
                        } else if gx == 2 && gz == 4 {
                            x = base_x;
                            y = base_y;
                            z = base_z + 1.75;
                        }
                    }

                    // 4 cross-chunk overlaps straddling x = 0.0 (overlap = 1.0m on X).
                    if matches!(cz, -3 | -1 | 1 | 3) && gz == 4 {
                        if cx == -1 && gx == 7 {
                            x = -0.75;
                            y = 6.0;
                            if cz == -1 {
                                cross_overlap_id = id.clone();
                            }
                        } else if cx == 0 && gx == 0 {
                            x = 0.75;
                            y = 6.0;
                        }
                    }

                    // 4 face-touching pairs at exact chunk boundary x = 256.0 (dx == 0.0).
                    if matches!(cz, -4 | -2 | 0 | 2) && gz == 5 {
                        if cx == 0 && gx == 7 {
                            x = 256.0 - half.x;
                            y = 6.0;
                            if cz == 0 {
                                face_touch_left_id = id.clone();
                            }
                        } else if cx == 1 && gx == 0 {
                            x = 256.0 + half.x;
                            y = 6.0;
                        }
                    }

                    // Track an isolated entity far from chunk (1, 0) and (-2, 2).
                    if cx == -4 && cz == -4 && gx == 0 && gz == 0 {
                        isolated_far_id = id.clone();
                    }

                    // Track an overlapping entity in chunk (0, 0) adjacent to chunk (1, 0).
                    if cx == 0 && cz == 0 && gx == 2 && gz == 3 {
                        border_chunk_overlap_id = id.clone();
                    }

                    raw_entities.push(make_box_entity(&id, DVec3::new(x, y, z), half));
                    slot += 1;
                }
            }
        }
    }
    assert_eq!(raw_entities.len(), 4096);
    assert!(!cross_overlap_id.is_empty());
    assert!(!multi_overlap_target_id.is_empty());
    assert!(!face_touch_left_id.is_empty());
    assert!(!isolated_far_id.is_empty());
    assert!(!border_chunk_overlap_id.is_empty());

    // Scramble snapshot insertion order to verify order-independence.
    let mut entities = Vec::with_capacity(4096);
    for k in 0..4096 {
        let src_idx = (k * 1031 + 509) % 4096;
        entities.push(raw_entities[src_idx].clone());
    }

    let snap = make_snapshot(
        "snap-m2-region-prune",
        chunks.clone(),
        chunks.clone(),
        entities.clone(),
    );
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);
    let total_nodes = index.bvh_node_count();
    assert!(
        total_nodes > 500,
        "expected deep BVH over 4096 sparse boxes"
    );

    // -------------------------------------------------------------------------
    // 1. Path A (Region): local cross-chunk query proves real BVH pruning + brute-force match.
    // -------------------------------------------------------------------------
    let local_region = Aabb64 {
        min: DVec3::new(-48.0, 0.0, -140.0),
        max: DVec3::new(48.0, 12.0, -40.0),
    };
    let (reg_stats_res, reg_stats) = index
        .execute_region_with_stats(&snap.snapshot_id, &snap.world_revision, local_region)
        .expect("region stats query");
    let reg_public = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Region {
                region: local_region,
            },
        )
        .expect("region public query");
    let reg_expected = brute_force_region(&snap, local_region);

    assert_eq!(reg_public, reg_stats_res);
    assert_eq!(reg_public, reg_expected);
    assert_region_hits_canonical(&reg_public.hits);
    assert!(reg_public.complete);
    assert!(reg_public.missing_chunks.is_empty());
    assert!(
        reg_public.hits.len() >= 4,
        "local region should hit several real boxes, got {}",
        reg_public.hits.len()
    );
    assert!(
        reg_stats.nodes_pruned > 0,
        "Region traversal must prune disjoint BVH subtrees"
    );
    assert!(
        reg_stats.node_visits * 10 < total_nodes,
        "Region node visits ({}) must be < 10% of total BVH nodes ({})",
        reg_stats.node_visits,
        total_nodes
    );
    assert!(
        reg_stats.exact_entity_tests >= reg_public.hits.len(),
        "counter must record actual exact entity checks"
    );
    assert!(
        reg_stats.exact_entity_tests * 20 < 4096,
        "Region exact checks ({}) must be < 5% of brute-force scan (4096)",
        reg_stats.exact_entity_tests
    );

    // -------------------------------------------------------------------------
    // 2. Path B (OverlapEntity): cross-chunk & multi-hit targets on SAME index prove real pruning.
    // -------------------------------------------------------------------------
    for (label, target_id, min_hits) in [
        ("cross_chunk_target", cross_overlap_id.as_str(), 1usize),
        (
            "multi_overlap_target",
            multi_overlap_target_id.as_str(),
            3usize,
        ),
    ] {
        let (ent_stats_res, ent_stats) = index
            .execute_overlap_entity_with_stats(&snap.snapshot_id, &snap.world_revision, target_id)
            .expect("overlap_entity stats query");
        let ent_public = index
            .execute_query(
                &snap.snapshot_id,
                &snap.world_revision,
                &SpatialQueryKind::OverlapEntity {
                    entity_id: target_id.to_string(),
                },
            )
            .expect("overlap_entity public query");
        let ent_expected =
            brute_force_overlap_entity(&snap, target_id).expect("brute force overlap_entity");

        assert_eq!(
            ent_public, ent_stats_res,
            "{label}: stats vs public mismatch"
        );
        assert_eq!(
            ent_public, ent_expected,
            "{label}: BVH vs brute-force mismatch"
        );
        assert_overlap_entity_hits_canonical(target_id, &ent_public.hits);
        assert!(ent_public.complete);
        assert!(ent_public.missing_chunks.is_empty());
        assert!(
            ent_public.hits.len() >= min_hits,
            "{label}: expected at least {min_hits} hits, got {}",
            ent_public.hits.len()
        );
        assert!(
            ent_stats.nodes_pruned > 0,
            "{label}: OverlapEntity must prune disjoint BVH subtrees"
        );
        assert!(
            ent_stats.node_visits * 10 < total_nodes,
            "{label}: OverlapEntity node visits ({}) must be < 10% of total nodes ({})",
            ent_stats.node_visits,
            total_nodes
        );
        assert!(
            ent_stats.exact_entity_tests >= ent_public.hits.len(),
            "{label}: counter must record real exact entity checks"
        );
        assert!(
            ent_stats.exact_entity_tests * 20 < 4095,
            "{label}: OverlapEntity exact checks ({}) must be < 5% of brute-force (4095)",
            ent_stats.exact_entity_tests
        );
    }

    // -------------------------------------------------------------------------
    // 3. No-hit coverage: interior empty gap, exterior outside world, isolated entity.
    // -------------------------------------------------------------------------
    let interior_empty_region = Aabb64 {
        min: DVec3::new(24.0, 0.0, 24.0),
        max: DVec3::new(28.0, 10.0, 28.0),
    };
    let (gap_res, gap_stats) = index
        .execute_region_with_stats(
            &snap.snapshot_id,
            &snap.world_revision,
            interior_empty_region,
        )
        .expect("interior no-hit region");
    assert_eq!(gap_res, brute_force_region(&snap, interior_empty_region));
    assert!(gap_res.hits.is_empty());
    assert!(gap_res.complete);
    assert!(gap_stats.nodes_pruned > 0);
    assert!(
        gap_stats.exact_entity_tests * 20 < 4096,
        "interior no-hit exact checks ({}) must be heavily pruned",
        gap_stats.exact_entity_tests
    );

    let exterior_region = Aabb64 {
        min: DVec3::new(5000.0, 0.0, 5000.0),
        max: DVec3::new(5100.0, 10.0, 5100.0),
    };
    let (ext_res, ext_stats) = index
        .execute_region_with_stats(&snap.snapshot_id, &snap.world_revision, exterior_region)
        .expect("exterior no-hit region");
    assert_eq!(ext_res, brute_force_region(&snap, exterior_region));
    assert!(ext_res.hits.is_empty());
    assert!(ext_res.complete);
    assert_eq!(ext_stats.node_visits, 1);
    assert_eq!(ext_stats.nodes_pruned, 1);
    assert_eq!(ext_stats.leaf_visits, 0);
    assert_eq!(ext_stats.exact_entity_tests, 0);

    let (iso_res, iso_stats) = index
        .execute_overlap_entity_with_stats(
            &snap.snapshot_id,
            &snap.world_revision,
            &isolated_far_id,
        )
        .expect("isolated overlap_entity");
    let iso_expected =
        brute_force_overlap_entity(&snap, &isolated_far_id).expect("brute force isolated");
    assert_eq!(iso_res, iso_expected);
    assert!(iso_res.hits.is_empty());
    assert!(iso_stats.nodes_pruned > 0);
    assert!(iso_stats.node_visits * 10 < total_nodes);
    assert!(iso_stats.exact_entity_tests * 20 < 4095);

    // -------------------------------------------------------------------------
    // 4. Boundary coverage: face-touching at x = 256.0, edge/corner touch, flat region.
    // -------------------------------------------------------------------------
    // OverlapEntity on box touching its neighbor strictly on x == 256.0 must return 0 hits.
    let (touch_ent_res, touch_ent_stats) = index
        .execute_overlap_entity_with_stats(
            &snap.snapshot_id,
            &snap.world_revision,
            &face_touch_left_id,
        )
        .expect("face-touch overlap_entity");
    let touch_ent_expected =
        brute_force_overlap_entity(&snap, &face_touch_left_id).expect("brute force face-touch");
    assert_eq!(touch_ent_res, touch_ent_expected);
    assert!(
        touch_ent_res.hits.is_empty(),
        "face-touching neighbor at x = 256.0 must not be reported as overlap"
    );
    assert!(touch_ent_stats.nodes_pruned > 0);
    assert!(touch_ent_stats.exact_entity_tests * 20 < 4095);

    // Region whose upper X plane is exactly x = 256.0: overlaps `face_touch_left_id`,
    // only touches `face_touch_right` (min.x == 256.0 -> MUST NOT hit).
    let boundary_region = Aabb64 {
        min: DVec3::new(250.0, 0.0, 160.0),
        max: DVec3::new(256.0, 12.0, 192.0),
    };
    let (bnd_res, bnd_stats) = index
        .execute_region_with_stats(&snap.snapshot_id, &snap.world_revision, boundary_region)
        .expect("boundary region");
    assert_eq!(bnd_res, brute_force_region(&snap, boundary_region));
    assert_region_hits_canonical(&bnd_res.hits);
    assert_eq!(bnd_res.hits.len(), 1);
    assert_eq!(bnd_res.hits[0].entity_a, face_touch_left_id);
    assert!(bnd_stats.nodes_pruned > 0);
    assert!(bnd_stats.exact_entity_tests * 20 < 4096);

    // Zero-thickness flat region must return 0 hits and prune at root.
    let flat_region = Aabb64 {
        min: DVec3::new(16.0, 0.0, 0.0),
        max: DVec3::new(16.0, 12.0, 256.0),
    };
    let (flat_res, flat_stats) = index
        .execute_region_with_stats(&snap.snapshot_id, &snap.world_revision, flat_region)
        .expect("flat region");
    assert_eq!(flat_res, brute_force_region(&snap, flat_region));
    assert!(flat_res.hits.is_empty());
    assert_eq!(flat_stats.leaf_visits, 0);
    assert_eq!(flat_stats.exact_entity_tests, 0);

    // -------------------------------------------------------------------------
    // 5. Invalid target coverage on complete snapshot -> InvalidArgument error.
    // -------------------------------------------------------------------------
    let invalid_id = "nonexistent_target_id";
    let invalid_public = index.execute_query(
        &snap.snapshot_id,
        &snap.world_revision,
        &SpatialQueryKind::OverlapEntity {
            entity_id: invalid_id.to_string(),
        },
    );
    let invalid_stats = index.execute_overlap_entity_with_stats(
        &snap.snapshot_id,
        &snap.world_revision,
        invalid_id,
    );
    let invalid_expected = brute_force_overlap_entity(&snap, invalid_id);

    assert_eq!(invalid_public, invalid_expected);
    assert_eq!(invalid_stats.unwrap_err(), invalid_expected.unwrap_err());
    let err = invalid_public.unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidArgument);

    // -------------------------------------------------------------------------
    // 6. Missing-chunk / partial residency coverage on 8x8 sparse world.
    // -------------------------------------------------------------------------
    let unloaded = BTreeSet::from([ChunkCoord::new(1, 0), ChunkCoord::new(-2, 2)]);
    let resident_chunks: Vec<ChunkCoord> = chunks
        .iter()
        .copied()
        .filter(|c| !unloaded.contains(c))
        .collect();
    let partial_entities: Vec<SnapshotEntityRecord> = entities
        .into_iter()
        .filter(|e| !unloaded.contains(&e.home_chunk))
        .collect();
    let partial_snap = make_snapshot(
        "snap-m2-region-partial",
        chunks,
        resident_chunks,
        partial_entities,
    );
    let partial_index = ExactBoxSpatialIndex::from_snapshot(&partial_snap);
    let partial_nodes = partial_index.bvh_node_count();

    // 6a) Region spanning resident (0, 0) and missing (1, 0) -> incomplete, exact missing chunk,
    // still returns resident hits and prunes.
    let partial_reg = Aabb64 {
        min: DVec3::new(200.0, 0.0, 160.0),
        max: DVec3::new(300.0, 12.0, 192.0),
    };
    let (preg_res, preg_stats) = partial_index
        .execute_region_with_stats(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            partial_reg,
        )
        .expect("partial region query");
    let preg_public = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::Region {
                region: partial_reg,
            },
        )
        .expect("partial region public");
    assert_eq!(preg_public, preg_res);
    assert_eq!(preg_public, brute_force_region(&partial_snap, partial_reg));
    assert!(!preg_public.complete);
    assert_eq!(preg_public.missing_chunks, vec![ChunkCoord::new(1, 0)]);
    assert!(!preg_public.hits.is_empty());
    assert!(preg_stats.nodes_pruned > 0);
    assert!(preg_stats.node_visits * 10 < partial_nodes);
    assert!(preg_stats.exact_entity_tests * 20 < partial_snap.entities.len());

    // 6b) Region ending strictly at half-open edge x == 256.0 stays inside resident (0, 0): complete!
    let half_open_res = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::Region {
                region: boundary_region,
            },
        )
        .expect("half-open boundary region on partial");
    assert_eq!(
        half_open_res,
        brute_force_region(&partial_snap, boundary_region)
    );
    assert!(half_open_res.complete);
    assert!(half_open_res.missing_chunks.is_empty());

    // 6c) OverlapEntity on resident entity in (0, 0) adjacent to missing (1, 0):
    // incomplete with missing (1, 0), still returns resident overlaps and prunes.
    let (pent_adj_res, pent_adj_stats) = partial_index
        .execute_overlap_entity_with_stats(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &border_chunk_overlap_id,
        )
        .expect("partial adjacent overlap_entity");
    let pent_adj_public = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: border_chunk_overlap_id.clone(),
            },
        )
        .expect("partial adjacent public");
    assert_eq!(pent_adj_public, pent_adj_res);
    assert_eq!(
        pent_adj_public,
        brute_force_overlap_entity(&partial_snap, &border_chunk_overlap_id)
            .expect("brute force partial adj")
    );
    assert!(!pent_adj_public.complete);
    assert_eq!(pent_adj_public.missing_chunks, vec![ChunkCoord::new(1, 0)]);
    assert!(pent_adj_public.hits.len() >= 3);
    assert_overlap_entity_hits_canonical(&border_chunk_overlap_id, &pent_adj_public.hits);
    assert!(pent_adj_stats.nodes_pruned > 0);
    assert!(pent_adj_stats.node_visits * 10 < partial_nodes);
    assert!(pent_adj_stats.exact_entity_tests * 20 < partial_snap.entities.len());

    // 6d) OverlapEntity on resident entity in (-4, -4), far from missing chunks: complete!
    let pent_far = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: isolated_far_id.clone(),
            },
        )
        .expect("partial far overlap_entity");
    assert_eq!(
        pent_far,
        brute_force_overlap_entity(&partial_snap, &isolated_far_id)
            .expect("brute force partial far")
    );
    assert!(pent_far.complete);
    assert!(pent_far.missing_chunks.is_empty());

    // 6e) OverlapEntity on absent target in partially loaded snapshot -> Ok(complete: false, empty hits).
    let (missing_ent_res, missing_ent_stats) = partial_index
        .execute_overlap_entity_with_stats(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            "absent_entity_in_unloaded_chunk",
        )
        .expect("absent target on partial snapshot returns Ok(complete=false)");
    let missing_ent_public = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: "absent_entity_in_unloaded_chunk".to_string(),
            },
        )
        .expect("absent target public on partial snapshot");
    assert_eq!(missing_ent_public, missing_ent_res);
    assert_eq!(
        missing_ent_public,
        brute_force_overlap_entity(&partial_snap, "absent_entity_in_unloaded_chunk")
            .expect("brute force absent target on partial")
    );
    assert!(!missing_ent_public.complete);
    assert_eq!(
        missing_ent_public.missing_chunks,
        vec![ChunkCoord::new(-2, 2), ChunkCoord::new(1, 0)]
    );
    assert!(missing_ent_public.hits.is_empty());
    assert_eq!(missing_ent_stats.node_visits, 0);
    assert_eq!(missing_ent_stats.exact_entity_tests, 0);

    // -------------------------------------------------------------------------
    // 7. Shared BVH sanity check: OverlapAll continues to work on the exact same index.
    // -------------------------------------------------------------------------
    let overlap_all_local = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(local_region),
            },
        )
        .expect("OverlapAll preserved on shared BVH index");
    assert!(overlap_all_local.complete);
    assert!(!overlap_all_local.hits.is_empty());
}

#[test]
fn m2_region_and_entity_duplicates_and_order() {
    let chunks = vec![ChunkCoord::new(-1, -1), ChunkCoord::new(0, 0)];
    let entities = vec![
        // Scrambled IDs; "mid_target" overlaps both smaller ("alpha", "beta") and larger ("omega", "zeta").
        make_box_entity(
            "zeta",
            DVec3::new(11.5, 5.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "mid_target",
            DVec3::new(10.0, 5.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        // Duplicate of "mid_target" far away — first occurrence MUST win.
        make_box_entity(
            "mid_target",
            DVec3::new(-150.0, 5.0, -150.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "alpha",
            DVec3::new(9.0, 5.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        // Duplicate of "alpha" far away — ignored.
        make_box_entity(
            "alpha",
            DVec3::new(200.0, 5.0, 200.0),
            DVec3::new(1.0, 1.0, 1.0),
        ),
        make_box_entity(
            "omega",
            DVec3::new(10.0, 5.0, 11.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "beta",
            DVec3::new(10.5, 4.5, 10.5),
            DVec3::new(1.5, 1.5, 1.5),
        ),
        // First occurrence far away; duplicate placed directly on "mid_target" MUST be ignored!
        make_box_entity(
            "ghost_dup",
            DVec3::new(-150.0, 5.0, -150.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "ghost_dup",
            DVec3::new(10.0, 5.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
    ];

    let snap = make_snapshot("snap-dup-region", chunks.clone(), chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    // OverlapEntity on "mid_target": must skip self, ignore duplicate of "ghost_dup",
    // keep entity_a == "mid_target", and emit entity_b in strict ascending order.
    let res_mid = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: "mid_target".to_string(),
            },
        )
        .expect("mid_target overlap_entity");
    let exp_mid = brute_force_overlap_entity(&snap, "mid_target").expect("brute force mid");
    assert_eq!(res_mid, exp_mid);
    assert_overlap_entity_hits_canonical("mid_target", &res_mid.hits);
    let hit_ids: Vec<&str> = res_mid
        .hits
        .iter()
        .map(|h| h.entity_b.as_deref().unwrap())
        .collect();
    assert_eq!(hit_ids, vec!["alpha", "beta", "omega", "zeta"]);

    // OverlapEntity on "ghost_dup": its first occurrence is at (-150, 5, -150),
    // where only the IGNORED second occurrence of "mid_target" was placed -> 0 hits!
    let res_ghost = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: "ghost_dup".to_string(),
            },
        )
        .expect("ghost_dup overlap_entity");
    assert_eq!(
        res_ghost,
        brute_force_overlap_entity(&snap, "ghost_dup").expect("brute force ghost")
    );
    assert!(res_ghost.hits.is_empty());

    // Region around (10, 5, 10) must return strictly ascending unique IDs without "ghost_dup".
    let reg_main = Aabb64 {
        min: DVec3::new(0.0, 0.0, 0.0),
        max: DVec3::new(20.0, 10.0, 20.0),
    };
    let res_reg = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Region { region: reg_main },
        )
        .expect("region main");
    assert_eq!(res_reg, brute_force_region(&snap, reg_main));
    assert_region_hits_canonical(&res_reg.hits);
    let reg_ids: Vec<&str> = res_reg.hits.iter().map(|h| h.entity_a.as_str()).collect();
    assert_eq!(
        reg_ids,
        vec!["alpha", "beta", "mid_target", "omega", "zeta"]
    );

    // Region around (-150, 5, -150) must return only "ghost_dup" (not duplicate "mid_target").
    let reg_far = Aabb64 {
        min: DVec3::new(-160.0, 0.0, -160.0),
        max: DVec3::new(-140.0, 10.0, -140.0),
    };
    let res_reg_far = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Region { region: reg_far },
        )
        .expect("region far");
    assert_eq!(res_reg_far, brute_force_region(&snap, reg_far));
    assert_eq!(res_reg_far.hits.len(), 1);
    assert_eq!(res_reg_far.hits[0].entity_a, "ghost_dup");
}

#[test]
fn m2_region_and_entity_boundaries_and_f64_precision() {
    let chunks = vec![ChunkCoord::new(-400, -1000), ChunkCoord::new(0, 0)];
    let base = Aabb64 {
        min: DVec3::new(0.0, 0.0, 0.0),
        max: DVec3::new(2.0, 2.0, 2.0),
    };
    let eps = 2.0_f64.powi(-20);

    let entities = vec![
        make_aabb_entity("base", base),
        // Face-touching, edge-touching, corner-touching around `base`
        make_aabb_entity(
            "touch_face_x",
            Aabb64 {
                min: DVec3::new(2.0, 0.0, 0.0),
                max: DVec3::new(4.0, 2.0, 2.0),
            },
        ),
        make_aabb_entity(
            "touch_edge_xy",
            Aabb64 {
                min: DVec3::new(2.0, 2.0, 0.0),
                max: DVec3::new(4.0, 4.0, 2.0),
            },
        ),
        make_aabb_entity(
            "touch_corner",
            Aabb64 {
                min: DVec3::new(2.0, 2.0, 2.0),
                max: DVec3::new(4.0, 4.0, 4.0),
            },
        ),
        // Degenerate flat and inverted entities overlapping `base`'s interior
        make_aabb_entity(
            "flat_inside",
            Aabb64 {
                min: DVec3::new(0.5, 1.0, 0.5),
                max: DVec3::new(1.5, 1.0, 1.5),
            },
        ),
        make_aabb_entity(
            "inverted_inside",
            Aabb64 {
                min: DVec3::new(1.5, 1.5, 1.5),
                max: DVec3::new(0.5, 0.5, 0.5),
            },
        ),
        // Large negative coordinates with exact sub-f32-ULP overlap (2^-20 m at -250 km)
        make_aabb_entity(
            "far_neg_a",
            Aabb64 {
                min: DVec3::new(-100_000.0, -500.0, -250_000.0),
                max: DVec3::new(-99_998.0, -498.0, -249_998.0),
            },
        ),
        make_aabb_entity(
            "far_neg_b",
            Aabb64 {
                min: DVec3::new(-99_998.0 - eps, -498.0 - eps, -249_998.0 - eps),
                max: DVec3::new(-99_996.0, -496.0, -249_996.0),
            },
        ),
        make_aabb_entity(
            "far_neg_touch",
            Aabb64 {
                min: DVec3::new(-100_002.0, -500.0, -250_000.0),
                max: DVec3::new(-100_000.0, -498.0, -249_998.0),
            },
        ),
    ];

    let snap = make_snapshot("snap-precision", chunks.clone(), chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    // 1) OverlapEntity on `base`: none of face/edge/corner/flat/inverted may overlap.
    for target in ["base", "flat_inside", "inverted_inside"] {
        let res = index
            .execute_query(
                &snap.snapshot_id,
                &snap.world_revision,
                &SpatialQueryKind::OverlapEntity {
                    entity_id: target.to_string(),
                },
            )
            .expect("overlap_entity precision");
        assert_eq!(
            res,
            brute_force_overlap_entity(&snap, target).expect("brute force precision")
        );
        assert!(
            res.hits.is_empty(),
            "{target} must have zero strict overlaps"
        );
    }

    // 2) OverlapEntity on `far_neg_a` and `far_neg_b`: must report exact 2^-20 overlap.
    let res_far_a = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: "far_neg_a".to_string(),
            },
        )
        .expect("far_neg_a overlap");
    assert_eq!(
        res_far_a,
        brute_force_overlap_entity(&snap, "far_neg_a").expect("brute force far_neg_a")
    );
    assert_eq!(res_far_a.hits.len(), 1);
    assert_eq!(res_far_a.hits[0].entity_b.as_deref(), Some("far_neg_b"));
    let ov = res_far_a.hits[0].overlap_extents.unwrap();
    assert!((ov.x - eps).abs() < 1e-12);
    assert!((ov.y - eps).abs() < 1e-12);
    assert!((ov.z - eps).abs() < 1e-12);

    // 3) Region matching tiny 2^-20 overlap window around (-99998, -498, -249998).
    let tiny_region = Aabb64 {
        min: DVec3::new(-99_998.0 - eps, -498.0 - eps, -249_998.0 - eps),
        max: DVec3::new(-99_998.0, -498.0, -249_998.0),
    };
    let res_tiny_reg = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Region {
                region: tiny_region,
            },
        )
        .expect("tiny negative region");
    assert_eq!(res_tiny_reg, brute_force_region(&snap, tiny_region));
    assert_region_hits_canonical(&res_tiny_reg.hits);
    assert_eq!(res_tiny_reg.hits.len(), 2);
    assert_eq!(res_tiny_reg.hits[0].entity_a, "far_neg_a");
    assert_eq!(res_tiny_reg.hits[1].entity_a, "far_neg_b");

    // 4) Inverted region and face-touching region must return 0 hits.
    for reg in [
        Aabb64 {
            min: DVec3::new(2.0, 2.0, 2.0),
            max: DVec3::new(0.0, 0.0, 0.0),
        },
        Aabb64 {
            min: DVec3::new(-2.0, 0.0, 0.0),
            max: DVec3::new(0.0, 2.0, 2.0),
        },
    ] {
        let (res, stats) = index
            .execute_region_with_stats(&snap.snapshot_id, &snap.world_revision, reg)
            .expect("degenerate/touching region");
        assert_eq!(res, brute_force_region(&snap, reg));
        assert!(res.hits.is_empty());
        if reg.min.x > reg.max.x {
            assert_eq!(stats.exact_entity_tests, 0);
        }
    }
}

#[test]
fn m2_region_and_entity_identical_centers_empty_single_and_determinism() {
    // 1) Empty scene: Region succeeds with empty hits; OverlapEntity errors on complete snapshot
    //    and returns Ok(complete=false) on incomplete snapshot.
    let empty_complete = make_snapshot(
        "snap-empty-complete",
        vec![ChunkCoord::new(0, 0)],
        vec![ChunkCoord::new(0, 0)],
        Vec::new(),
    );
    let idx_empty = ExactBoxSpatialIndex::from_snapshot(&empty_complete);
    let probe_region = Aabb64 {
        min: DVec3::new(-10.0, -10.0, -10.0),
        max: DVec3::new(10.0, 10.0, 10.0),
    };
    let (res_empty_reg, stats_empty_reg) = idx_empty
        .execute_region_with_stats(
            &empty_complete.snapshot_id,
            &empty_complete.world_revision,
            probe_region,
        )
        .expect("empty region");
    assert_eq!(
        res_empty_reg,
        brute_force_region(&empty_complete, probe_region)
    );
    assert!(res_empty_reg.hits.is_empty());
    assert_eq!(stats_empty_reg.node_visits, 0);
    assert_eq!(stats_empty_reg.exact_entity_tests, 0);

    let err_empty_ent = idx_empty.execute_query(
        &empty_complete.snapshot_id,
        &empty_complete.world_revision,
        &SpatialQueryKind::OverlapEntity {
            entity_id: "missing".to_string(),
        },
    );
    assert_eq!(
        err_empty_ent,
        brute_force_overlap_entity(&empty_complete, "missing")
    );
    assert_eq!(err_empty_ent.unwrap_err().code, ErrorCode::InvalidArgument);

    let empty_incomplete = make_snapshot(
        "snap-empty-incomplete",
        vec![ChunkCoord::new(0, 0)],
        Vec::new(),
        Vec::new(),
    );
    let res_empty_inc = run_spatial_query(
        &empty_incomplete,
        &SpatialQueryKind::OverlapEntity {
            entity_id: "missing".to_string(),
        },
    )
    .expect("incomplete empty snapshot returns Ok(complete=false)");
    assert_eq!(
        res_empty_inc,
        brute_force_overlap_entity(&empty_incomplete, "missing").expect("brute force")
    );
    assert!(!res_empty_inc.complete);
    assert_eq!(res_empty_inc.missing_chunks, vec![ChunkCoord::new(0, 0)]);

    // 2) Single entity scene: OverlapEntity skips self with 0 exact tests; Region matches.
    let single_snap = make_snapshot(
        "snap-single",
        vec![ChunkCoord::new(0, 0)],
        vec![ChunkCoord::new(0, 0)],
        vec![make_box_entity(
            "solo",
            DVec3::new(5.0, 2.0, 5.0),
            DVec3::new(1.0, 1.0, 1.0),
        )],
    );
    let idx_single = ExactBoxSpatialIndex::from_snapshot(&single_snap);
    let (res_solo_ent, stats_solo_ent) = idx_single
        .execute_overlap_entity_with_stats(
            &single_snap.snapshot_id,
            &single_snap.world_revision,
            "solo",
        )
        .expect("single entity overlap_entity");
    assert_eq!(
        res_solo_ent,
        brute_force_overlap_entity(&single_snap, "solo").expect("brute force solo")
    );
    assert!(res_solo_ent.hits.is_empty());
    assert_eq!(stats_solo_ent.exact_entity_tests, 0);

    let res_solo_reg = idx_single
        .execute_query(
            &single_snap.snapshot_id,
            &single_snap.world_revision,
            &SpatialQueryKind::Region {
                region: probe_region,
            },
        )
        .expect("single entity region");
    assert_eq!(res_solo_reg, brute_force_region(&single_snap, probe_region));
    assert_eq!(res_solo_reg.hits.len(), 1);

    // 3) Worst-case identical centers (64 at origin + flat boxes + 32 at negative cluster)
    //    and determinism across reversed input order.
    let chunks = vec![ChunkCoord::new(-3, -3), ChunkCoord::new(0, 0)];
    let mut entities_fwd = Vec::new();
    for i in 0..64 {
        let ext = 1.0 + (i % 7) as f64 * 0.5;
        entities_fwd.push(make_box_entity(
            &format!("origin_{:03}", 63 - i),
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(ext, ext, ext),
        ));
    }
    entities_fwd.push(make_box_entity(
        "origin_flat",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(0.0, 5.0, 5.0),
    ));
    for i in 0..32 {
        entities_fwd.push(make_box_entity(
            &format!("neg_same_{i:02}"),
            DVec3::new(-600.0, -25.0, -600.0),
            DVec3::new(2.0, 2.0, 2.0),
        ));
    }
    let mut entities_rev = entities_fwd.clone();
    entities_rev.reverse();

    let snap_fwd = make_snapshot(
        "snap-same-ctr",
        chunks.clone(),
        chunks.clone(),
        entities_fwd,
    );
    let snap_rev = make_snapshot("snap-same-ctr", chunks.clone(), chunks, entities_rev);
    let idx_fwd = ExactBoxSpatialIndex::from_snapshot(&snap_fwd);
    let idx_rev = ExactBoxSpatialIndex::from_snapshot(&snap_rev);

    assert!(idx_fwd.bvh_max_depth() <= 16);

    let (r_fwd, sr_fwd) = idx_fwd
        .execute_region_with_stats(
            &snap_fwd.snapshot_id,
            &snap_fwd.world_revision,
            probe_region,
        )
        .expect("same-center region fwd");
    let (r_rev, sr_rev) = idx_rev
        .execute_region_with_stats(
            &snap_rev.snapshot_id,
            &snap_rev.world_revision,
            probe_region,
        )
        .expect("same-center region rev");
    assert_eq!(r_fwd, r_rev);
    assert_eq!(sr_fwd, sr_rev);
    assert_eq!(r_fwd, brute_force_region(&snap_fwd, probe_region));
    assert_region_hits_canonical(&r_fwd.hits);
    assert_eq!(r_fwd.hits.len(), 64);
    assert!(sr_fwd.nodes_pruned > 0);

    let (e_fwd, se_fwd) = idx_fwd
        .execute_overlap_entity_with_stats(
            &snap_fwd.snapshot_id,
            &snap_fwd.world_revision,
            "origin_032",
        )
        .expect("same-center entity fwd");
    let (e_rev, se_rev) = idx_rev
        .execute_overlap_entity_with_stats(
            &snap_rev.snapshot_id,
            &snap_rev.world_revision,
            "origin_032",
        )
        .expect("same-center entity rev");
    assert_eq!(e_fwd, e_rev);
    assert_eq!(se_fwd, se_rev);
    assert_eq!(
        e_fwd,
        brute_force_overlap_entity(&snap_fwd, "origin_032").expect("brute force origin_032")
    );
    assert_overlap_entity_hits_canonical("origin_032", &e_fwd.hits);
    assert_eq!(e_fwd.hits.len(), 63);
    assert!(se_fwd.nodes_pruned > 0);
}
