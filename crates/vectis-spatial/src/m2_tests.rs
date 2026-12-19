use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    RunMode, SessionTimingsMs, SnapshotEntityRecord, SnapshotManifest, SpatialHit,
    SpatialQueryKind, SpatialQueryResult,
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
        world_revision: "rev-m2".to_string(),
        run_id: "run-m2".to_string(),
        mode: RunMode::Replay,
        seed: 42,
        tick: 300,
        logic_hash: "m2-hash".to_string(),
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

/// Independent brute-force oracle for `SpatialQueryKind::OverlapAll` matching the exact M1
/// contract (first-wins EntityId deduplication, ascending ID order, strict `overlap_extents`,
/// individual region filtering on both instances, and missing-chunk completeness reporting).
fn brute_force_overlap_all(
    snapshot: &SnapshotManifest,
    region: Option<Aabb64>,
) -> SpatialQueryResult {
    let all_world: BTreeSet<ChunkCoord> = snapshot.all_world_chunks.iter().copied().collect();
    let resident: BTreeSet<ChunkCoord> = snapshot.resident_chunks.iter().copied().collect();
    let required: BTreeSet<ChunkCoord> = match region {
        None => all_world.clone(),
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

fn assert_hits_strictly_canonical(hits: &[SpatialHit]) {
    for hit in hits {
        let b = hit
            .entity_b
            .as_ref()
            .expect("OverlapAll hit must have entity_b");
        assert!(
            hit.entity_a < *b,
            "pair must be ordered entity_a < entity_b, got ({}, {})",
            hit.entity_a,
            b
        );
        let ov = hit
            .overlap_extents
            .expect("OverlapAll hit must have overlap_extents");
        assert!(ov.x > 0.0 && ov.y > 0.0 && ov.z > 0.0);
        assert!(hit.ray_distance.is_none());
        assert!(hit.aabb_b.is_some());
    }
    for pair in hits.windows(2) {
        let left_key = (&pair[0].entity_a, pair[0].entity_b.as_ref().unwrap());
        let right_key = (&pair[1].entity_a, pair[1].entity_b.as_ref().unwrap());
        assert!(
            left_key < right_key,
            "hits must be strictly ascending without duplicates: {:?} vs {:?}",
            left_key,
            right_key
        );
    }
}

#[test]
fn m2_pairs_prune() {
    // 8x8 chunks spanning negative and positive world coordinates: [-1024, 1024)^2.
    let mut chunks = Vec::with_capacity(64);
    for cz in -4..4 {
        for cx in -4..4 {
            chunks.push(ChunkCoord::new(cx, cz));
        }
    }

    // Place exactly 4096 sparse boxes (64 per chunk on an 8x8 sub-grid with 32m spacing).
    // Deterministically inject:
    // - 16 in-chunk real overlaps
    // - 4 cross-chunk-boundary real overlaps (straddling x = 0.0)
    // - 4 cross-chunk face-touching pairs (at x = 256.0, must NOT be reported)
    let half = DVec3::new(1.25, 2.0, 1.25);
    let mut raw_entities = Vec::with_capacity(4096);
    let mut slot = 0usize;
    for cz in -4_i32..4 {
        for cx in -4_i32..4 {
            for gz in 0_usize..8 {
                for gx in 0_usize..8 {
                    let mut x = (cx as f64) * CHUNK_SIZE + (gx as f64) * 32.0 + 16.0;
                    let mut y = 4.0 + ((gx + gz) % 3) as f64 * 0.5;
                    let z = (cz as f64) * CHUNK_SIZE + (gz as f64) * 32.0 + 16.0;

                    // 16 in-chunk overlaps: shift (3, 3) to overlap (2, 3) by 0.5m along X.
                    if (cx + cz).rem_euclid(4) == 0 && gx == 3 && gz == 3 {
                        x = (cx as f64) * CHUNK_SIZE + 2.0 * 32.0 + 16.0 + 2.0;
                        y = 4.0 + ((2 + 3) % 3) as f64 * 0.5;
                    }

                    // 4 cross-chunk real overlaps across x = 0.0 (overlap = 1.0m on X).
                    if matches!(cz, -3 | -1 | 1 | 3) && gz == 4 {
                        if cx == -1 && gx == 7 {
                            x = -0.75;
                            y = 6.0;
                        } else if cx == 0 && gx == 0 {
                            x = 0.75;
                            y = 6.0;
                        }
                    }

                    // 4 face-touching pairs at x = 256.0 (dx = 0.0, must NOT be reported).
                    if matches!(cz, -4 | -2 | 0 | 2) && gz == 5 {
                        if cx == 0 && gx == 7 {
                            x = 256.0 - half.x;
                            y = 6.0;
                        } else if cx == 1 && gx == 0 {
                            x = 256.0 + half.x;
                            y = 6.0;
                        }
                    }

                    // Deterministic non-spatial ID permutation so lexicographical ID order
                    // is decoupled from spatial locality.
                    let scrambled_id = (slot * 2657 + 137) % 4096;
                    let id = format!("sparse_{scrambled_id:04}");
                    raw_entities.push(make_box_entity(&id, DVec3::new(x, y, z), half));
                    slot += 1;
                }
            }
        }
    }
    assert_eq!(raw_entities.len(), 4096);

    // Also scramble insertion order in the snapshot.
    let mut entities = Vec::with_capacity(4096);
    for k in 0..4096 {
        let src_idx = (k * 1031 + 509) % 4096;
        entities.push(raw_entities[src_idx].clone());
    }

    let snap = make_snapshot("snap-m2-prune", chunks.clone(), chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    let (res_stats, stats) = index
        .execute_overlap_all_with_stats(&snap.snapshot_id, &snap.world_revision, None)
        .expect("stats overlap_all query");
    let res_public = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: None },
        )
        .expect("public overlap_all query");
    let expected = brute_force_overlap_all(&snap, None);

    assert_eq!(res_public, res_stats);
    assert_eq!(res_public, expected);
    assert_hits_strictly_canonical(&res_public.hits);
    assert!(res_public.complete);
    assert!(res_public.missing_chunks.is_empty());
    assert_eq!(
        res_public.hits.len(),
        20,
        "expected 16 in-chunk + 4 cross-chunk real overlaps"
    );

    let brute_pairs = 4096usize * 4095 / 2;
    assert!(
        stats.exact_pair_tests > 0,
        "traversal counter must record real exact pairwise checks"
    );
    assert!(
        stats.exact_pair_tests * 20 < brute_pairs,
        "exact pair checks ({}) must be < 5% of brute-force comparisons ({})",
        stats.exact_pair_tests,
        brute_pairs
    );
    assert!(
        stats.node_pair_tests * 20 < brute_pairs,
        "node pair checks ({}) should also stay well below 5% of brute-force comparisons ({})",
        stats.node_pair_tests,
        brute_pairs
    );

    // Reuse the SAME built-once index with a region query covering 2x2 chunks around origin.
    let region = Aabb64 {
        min: DVec3::new(-256.0, 0.0, -256.0),
        max: DVec3::new(256.0, 12.0, 256.0),
    };
    let (res_reg_stats, reg_stats) = index
        .execute_overlap_all_with_stats(&snap.snapshot_id, &snap.world_revision, Some(region))
        .expect("stats region overlap_all query");
    let res_reg_public = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(region),
            },
        )
        .expect("public region overlap_all query");
    let expected_reg = brute_force_overlap_all(&snap, Some(region));

    assert_eq!(res_reg_public, res_reg_stats);
    assert_eq!(res_reg_public, expected_reg);
    assert_hits_strictly_canonical(&res_reg_public.hits);
    assert!(
        !res_reg_public.hits.is_empty(),
        "region query should contain real overlaps"
    );
    assert!(
        reg_stats.exact_pair_tests < stats.exact_pair_tests,
        "region pruning should reduce exact pair checks ({} < {})",
        reg_stats.exact_pair_tests,
        stats.exact_pair_tests
    );
}

#[test]
fn m2_out_of_order_and_duplicate_entity_ids() {
    let chunks = vec![ChunkCoord::new(-1, -1), ChunkCoord::new(0, 0)];
    let entities = vec![
        // Reverse/scrambled order + duplicate IDs where later duplicates must be ignored.
        make_box_entity(
            "zeta",
            DVec3::new(10.0, 5.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "alpha",
            DVec3::new(11.0, 5.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        // Duplicate of "alpha" far away — must NOT override first occurrence!
        make_box_entity(
            "alpha",
            DVec3::new(200.0, 5.0, 200.0),
            DVec3::new(1.0, 1.0, 1.0),
        ),
        make_box_entity(
            "middle",
            DVec3::new(10.5, 5.0, 10.5),
            DVec3::new(1.5, 1.5, 1.5),
        ),
        // Duplicate of "isolated" moved on top of "zeta" — must NOT create a false overlap!
        make_box_entity(
            "isolated",
            DVec3::new(-100.0, 5.0, -100.0),
            DVec3::new(1.0, 1.0, 1.0),
        ),
        make_box_entity(
            "isolated",
            DVec3::new(10.0, 5.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "beta",
            DVec3::new(-100.5, 5.0, -100.5),
            DVec3::new(1.0, 1.0, 1.0),
        ),
    ];

    let snap = make_snapshot("snap-dup", chunks.clone(), chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    let res_all = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: None },
        )
        .expect("overlap all");
    let expected_all = brute_force_overlap_all(&snap, None);
    assert_eq!(res_all, expected_all);
    assert_hits_strictly_canonical(&res_all.hits);
    assert_eq!(res_all.hits.len(), 4);

    let region = Aabb64 {
        min: DVec3::new(0.0, 0.0, 0.0),
        max: DVec3::new(20.0, 10.0, 20.0),
    };
    let res_reg = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(region),
            },
        )
        .expect("overlap all region");
    let expected_reg = brute_force_overlap_all(&snap, Some(region));
    assert_eq!(res_reg, expected_reg);
    assert_hits_strictly_canonical(&res_reg.hits);
    assert_eq!(res_reg.hits.len(), 3);
}

#[test]
fn m2_identical_centers_and_pathological_distributions() {
    let chunks = vec![ChunkCoord::new(-3, -3), ChunkCoord::new(0, 0)];
    let mut entities = Vec::new();

    // Cluster 1: 64 boxes at exact center (0, 0, 0) with varying and identical sizes.
    for i in 0..64 {
        let ext = 1.0 + (i % 7) as f64 * 0.5;
        entities.push(make_box_entity(
            &format!("origin_{:03}", 63 - i),
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(ext, ext, ext),
        ));
    }
    // Zero-thickness flat boxes at the exact same center (must overlap nothing).
    entities.push(make_box_entity(
        "origin_flat_x",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(0.0, 5.0, 5.0),
    ));
    entities.push(make_box_entity(
        "origin_flat_y",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(5.0, 0.0, 5.0),
    ));

    // Cluster 2: 32 identical boxes at negative center (-600, -25, -600).
    for i in 0..32 {
        entities.push(make_box_entity(
            &format!("neg_same_{i:02}"),
            DVec3::new(-600.0, -25.0, -600.0),
            DVec3::new(2.0, 2.0, 2.0),
        ));
    }

    let snap = make_snapshot("snap-same-center", chunks.clone(), chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    // Depth must remain logarithmically bounded even when many boxes share exact centers.
    assert!(
        index.bvh_max_depth() <= 16,
        "BVH depth should stay balanced for identical centers, got {}",
        index.bvh_max_depth()
    );

    let res = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: None },
        )
        .expect("identical center overlap_all");
    let expected = brute_force_overlap_all(&snap, None);
    assert_eq!(res, expected);
    assert_hits_strictly_canonical(&res.hits);
    assert_eq!(res.hits.len(), 64 * 63 / 2 + 32 * 31 / 2);

    // Also verify exponential spacing (worst case for pure spatial binning) stays depth-bounded.
    let mut exp_entities = Vec::new();
    for i in 0..80_i32 {
        let x = 1.25_f64.powi(i);
        exp_entities.push(make_box_entity(
            &format!("exp_{i:03}"),
            DVec3::new(x, 0.0, 0.0),
            DVec3::new(0.3, 1.0, 1.0),
        ));
    }
    let exp_snap = make_snapshot(
        "snap-exp",
        vec![ChunkCoord::new(0, 0)],
        vec![ChunkCoord::new(0, 0)],
        exp_entities,
    );
    let exp_index = ExactBoxSpatialIndex::from_snapshot(&exp_snap);
    assert!(
        exp_index.bvh_max_depth() <= 72,
        "BVH depth must remain bounded on exponential coordinates, got {}",
        exp_index.bvh_max_depth()
    );
    let exp_res = exp_index
        .execute_query(
            &exp_snap.snapshot_id,
            &exp_snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: None },
        )
        .expect("exponential overlap_all");
    let exp_expected = brute_force_overlap_all(&exp_snap, None);
    assert_eq!(exp_res, exp_expected);
    assert_hits_strictly_canonical(&exp_res.hits);
}

#[test]
fn m2_partial_loading_completeness_and_missing_chunks() {
    let all_chunks = vec![
        ChunkCoord::new(-1, -1),
        ChunkCoord::new(0, -1),
        ChunkCoord::new(-1, 0),
        ChunkCoord::new(0, 0),
        ChunkCoord::new(1, 0),
    ];
    let resident_chunks = vec![
        ChunkCoord::new(-1, -1),
        ChunkCoord::new(0, 0),
        ChunkCoord::new(1, 0),
    ];

    let entities = vec![
        make_box_entity(
            "neg_a",
            DVec3::new(-120.0, 5.0, -120.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "neg_b",
            DVec3::new(-119.0, 5.0, -120.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "pos_a",
            DVec3::new(255.0, 5.0, 50.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "pos_b",
            DVec3::new(256.5, 5.0, 50.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
    ];

    let snap = make_snapshot("snap-partial", all_chunks, resident_chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    // 1) Full world query: missing (-1, 0) and (0, -1), still returns both resident overlaps.
    let res_all = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: None },
        )
        .expect("partial full query");
    let expected_all = brute_force_overlap_all(&snap, None);
    assert_eq!(res_all, expected_all);
    assert!(!res_all.complete);
    assert_eq!(
        res_all.missing_chunks,
        vec![ChunkCoord::new(-1, 0), ChunkCoord::new(0, -1)]
    );
    assert_eq!(res_all.hits.len(), 2);

    // 2) Region covering only resident chunks (0, 0) and (1, 0): complete == true.
    let reg_loaded = Aabb64 {
        min: DVec3::new(100.0, 0.0, 10.0),
        max: DVec3::new(300.0, 10.0, 100.0),
    };
    let res_loaded = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(reg_loaded),
            },
        )
        .expect("partial loaded region");
    let expected_loaded = brute_force_overlap_all(&snap, Some(reg_loaded));
    assert_eq!(res_loaded, expected_loaded);
    assert!(res_loaded.complete);
    assert!(res_loaded.missing_chunks.is_empty());
    assert_eq!(res_loaded.hits.len(), 1);

    // 3) Region straddling loaded (-1, -1) and missing (-1, 0): reports only (-1, 0).
    let reg_mixed = Aabb64 {
        min: DVec3::new(-200.0, 0.0, -200.0),
        max: DVec3::new(-10.0, 10.0, 50.0),
    };
    let res_mixed = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(reg_mixed),
            },
        )
        .expect("partial mixed region");
    let expected_mixed = brute_force_overlap_all(&snap, Some(reg_mixed));
    assert_eq!(res_mixed, expected_mixed);
    assert!(!res_mixed.complete);
    assert_eq!(res_mixed.missing_chunks, vec![ChunkCoord::new(-1, 0)]);
    assert_eq!(res_mixed.hits.len(), 1);

    // 4) Region outside all_world_chunks: complete == true, 0 hits.
    let reg_outside = Aabb64 {
        min: DVec3::new(5000.0, 0.0, 5000.0),
        max: DVec3::new(5100.0, 10.0, 5100.0),
    };
    let res_outside = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(reg_outside),
            },
        )
        .expect("outside region");
    let expected_outside = brute_force_overlap_all(&snap, Some(reg_outside));
    assert_eq!(res_outside, expected_outside);
    assert!(res_outside.complete);
    assert!(res_outside.missing_chunks.is_empty());
    assert!(res_outside.hits.is_empty());
}

#[test]
fn m2_region_filters_both_instances_and_respects_touching() {
    let chunks = vec![ChunkCoord::new(-1, 0), ChunkCoord::new(0, 0)];
    let region = Aabb64 {
        min: DVec3::new(0.0, 0.0, 0.0),
        max: DVec3::new(10.0, 10.0, 10.0),
    };

    let entities = vec![
        // Pair 1 (MUST report): both strictly overlap `region` AND overlap each other
        // (even extending outside `region`; overlap_extents must be the exact full box overlap).
        make_aabb_entity(
            "both_in_a",
            Aabb64 {
                min: DVec3::new(-4.0, 1.0, 1.0),
                max: DVec3::new(4.0, 5.0, 5.0),
            },
        ),
        make_aabb_entity(
            "both_in_b",
            Aabb64 {
                min: DVec3::new(-2.0, 2.0, 2.0),
                max: DVec3::new(3.0, 6.0, 6.0),
            },
        ),
        // Pair 2 (MUST NOT report): `one_in` overlaps `region`, `one_out` does NOT overlap `region`,
        // yet `one_in` and `one_out` strongly overlap each other outside `region`.
        make_aabb_entity(
            "one_in",
            Aabb64 {
                min: DVec3::new(-10.0, 1.0, 6.0),
                max: DVec3::new(2.0, 5.0, 9.0),
            },
        ),
        make_aabb_entity(
            "one_out",
            Aabb64 {
                min: DVec3::new(-8.0, 1.0, 6.0),
                max: DVec3::new(-1.0, 5.0, 9.0),
            },
        ),
        // Pair 3 (MUST NOT report): `touch_reg_a` overlaps `region`, `touch_reg_b` only touches
        // `region` on face x == 0.0 (dx == 0), while both overlap each other on [-3, 0].
        make_aabb_entity(
            "touch_reg_a",
            Aabb64 {
                min: DVec3::new(-3.0, 6.0, 6.0),
                max: DVec3::new(2.0, 9.0, 9.0),
            },
        ),
        make_aabb_entity(
            "touch_reg_b",
            Aabb64 {
                min: DVec3::new(-4.0, 6.0, 6.0),
                max: DVec3::new(0.0, 9.0, 9.0),
            },
        ),
        // Pair 4 (MUST NOT report): both strictly inside `region`, only face-touching each other.
        make_aabb_entity(
            "touch_each_a",
            Aabb64 {
                min: DVec3::new(5.0, 1.0, 1.0),
                max: DVec3::new(7.0, 3.0, 3.0),
            },
        ),
        make_aabb_entity(
            "touch_each_b",
            Aabb64 {
                min: DVec3::new(7.0, 1.0, 1.0),
                max: DVec3::new(9.0, 3.0, 3.0),
            },
        ),
        // Pair 5 (MUST NOT report): neither overlaps `region`, both overlap each other.
        make_aabb_entity(
            "outside_a",
            Aabb64 {
                min: DVec3::new(50.0, 1.0, 1.0),
                max: DVec3::new(54.0, 4.0, 4.0),
            },
        ),
        make_aabb_entity(
            "outside_b",
            Aabb64 {
                min: DVec3::new(52.0, 1.0, 1.0),
                max: DVec3::new(56.0, 4.0, 4.0),
            },
        ),
    ];

    let snap = make_snapshot("snap-region-filter", chunks.clone(), chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    let res_reg = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(region),
            },
        )
        .expect("region filtered overlap_all");
    let expected_reg = brute_force_overlap_all(&snap, Some(region));

    assert_eq!(res_reg, expected_reg);
    assert_hits_strictly_canonical(&res_reg.hits);
    assert_eq!(res_reg.hits.len(), 1);
    assert_eq!(res_reg.hits[0].entity_a, "both_in_a");
    assert_eq!(res_reg.hits[0].entity_b.as_deref(), Some("both_in_b"));
    let ov = res_reg.hits[0].overlap_extents.unwrap();
    // Full exact overlap between [-4, 4] and [-2, 3] is 5.0 on X (not clipped to region).
    assert!((ov.x - 5.0).abs() < 1e-12);
    assert!((ov.y - 3.0).abs() < 1e-12);
    assert!((ov.z - 3.0).abs() < 1e-12);

    // Without region, all genuinely overlapping pairs across the scene must be reported.
    let res_all = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll { region: None },
        )
        .expect("unfiltered overlap_all");
    let expected_all = brute_force_overlap_all(&snap, None);
    assert_eq!(res_all, expected_all);
    assert_hits_strictly_canonical(&res_all.hits);

    // Zero-thickness (flat) region must yield zero hits and zero pairwise checks.
    let flat_region = Aabb64 {
        min: DVec3::new(2.0, 0.0, 0.0),
        max: DVec3::new(2.0, 10.0, 10.0),
    };
    let (res_flat, flat_stats) = index
        .execute_overlap_all_with_stats(&snap.snapshot_id, &snap.world_revision, Some(flat_region))
        .expect("flat region query");
    let expected_flat = brute_force_overlap_all(&snap, Some(flat_region));
    assert_eq!(res_flat, expected_flat);
    assert!(res_flat.hits.is_empty());
    assert_eq!(flat_stats.exact_pair_tests, 0);
}

#[test]
fn m2_face_edge_corner_touching_and_tiny_f64_overlap() {
    let chunks = vec![ChunkCoord::new(-400, -1000), ChunkCoord::new(0, 0)];
    let base = Aabb64 {
        min: DVec3::new(0.0, 0.0, 0.0),
        max: DVec3::new(2.0, 2.0, 2.0),
    };
    let entities = vec![
        make_aabb_entity("base", base),
        // Face-touching on +X, +Y, +Z, -X
        make_aabb_entity(
            "touch_px",
            Aabb64 {
                min: DVec3::new(2.0, 0.0, 0.0),
                max: DVec3::new(4.0, 2.0, 2.0),
            },
        ),
        make_aabb_entity(
            "touch_py",
            Aabb64 {
                min: DVec3::new(0.0, 2.0, 0.0),
                max: DVec3::new(2.0, 4.0, 2.0),
            },
        ),
        make_aabb_entity(
            "touch_pz",
            Aabb64 {
                min: DVec3::new(0.0, 0.0, 2.0),
                max: DVec3::new(2.0, 2.0, 4.0),
            },
        ),
        make_aabb_entity(
            "touch_nx",
            Aabb64 {
                min: DVec3::new(-2.0, 0.0, 0.0),
                max: DVec3::new(0.0, 2.0, 2.0),
            },
        ),
        // Edge-touching and corner-touching
        make_aabb_entity(
            "touch_edge",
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
        // Degenerate zero-volume box inside `base` (must NOT overlap)
        make_aabb_entity(
            "flat_inside",
            Aabb64 {
                min: DVec3::new(0.5, 1.0, 0.5),
                max: DVec3::new(1.5, 1.0, 1.5),
            },
        ),
        // Inverted AABB (min > max, must NOT overlap anything)
        make_aabb_entity(
            "inverted",
            Aabb64 {
                min: DVec3::new(1.5, 1.5, 1.5),
                max: DVec3::new(0.5, 0.5, 0.5),
            },
        ),
        // Large negative coordinates with tiny exact f64 overlap (2^-20 m, below f32 ULP at 250 km).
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
                min: DVec3::new(
                    -99_998.0 - 2.0_f64.powi(-20),
                    -498.0 - 2.0_f64.powi(-20),
                    -249_998.0 - 2.0_f64.powi(-20),
                ),
                max: DVec3::new(-99_996.0, -496.0, -249_996.0),
            },
        ),
        // Face-touching partner on the -X side of `far_neg_a` (must NOT overlap either box).
        make_aabb_entity(
            "far_neg_touch",
            Aabb64 {
                min: DVec3::new(-100_002.0, -500.0, -250_000.0),
                max: DVec3::new(-100_000.0, -498.0, -249_998.0),
            },
        ),
    ];

    let snap = make_snapshot("snap-touch", chunks.clone(), chunks, entities);
    let res = run_spatial_query(&snap, &SpatialQueryKind::OverlapAll { region: None })
        .expect("touching query");
    let expected = brute_force_overlap_all(&snap, None);

    assert_eq!(res, expected);
    assert_hits_strictly_canonical(&res.hits);
    assert_eq!(res.hits.len(), 1);
    assert_eq!(res.hits[0].entity_a, "far_neg_a");
    assert_eq!(res.hits[0].entity_b.as_deref(), Some("far_neg_b"));
    let eps = 2.0_f64.powi(-20);
    let ov = res.hits[0].overlap_extents.unwrap();
    assert!((ov.x - eps).abs() < 1e-12);
    assert!((ov.y - eps).abs() < 1e-12);
    assert!((ov.z - eps).abs() < 1e-12);
}

#[test]
fn m2_empty_single_and_determinism_and_other_queries_preserved() {
    // 1) Empty scene
    let empty_snap = make_snapshot(
        "snap-empty",
        vec![ChunkCoord::new(0, 0)],
        vec![ChunkCoord::new(0, 0)],
        Vec::new(),
    );
    let empty_index = ExactBoxSpatialIndex::from_snapshot(&empty_snap);
    let (res_empty, stats_empty) = empty_index
        .execute_overlap_all_with_stats(&empty_snap.snapshot_id, &empty_snap.world_revision, None)
        .expect("empty query");
    assert_eq!(res_empty, brute_force_overlap_all(&empty_snap, None));
    assert!(res_empty.hits.is_empty());
    assert!(res_empty.complete);
    assert_eq!(stats_empty.exact_pair_tests, 0);

    // 2) Single entity scene
    let single_snap = make_snapshot(
        "snap-single",
        vec![ChunkCoord::new(0, 0)],
        vec![ChunkCoord::new(0, 0)],
        vec![make_box_entity(
            "solo",
            DVec3::new(10.0, 2.0, 10.0),
            DVec3::new(1.0, 1.0, 1.0),
        )],
    );
    let single_index = ExactBoxSpatialIndex::from_snapshot(&single_snap);
    let (res_single, stats_single) = single_index
        .execute_overlap_all_with_stats(&single_snap.snapshot_id, &single_snap.world_revision, None)
        .expect("single query");
    assert_eq!(res_single, brute_force_overlap_all(&single_snap, None));
    assert!(res_single.hits.is_empty());
    assert_eq!(stats_single.exact_pair_tests, 0);

    // 3) Determinism across input permutations + other query kinds still intact.
    let entities_a = vec![
        make_box_entity(
            "e_1",
            DVec3::new(10.0, 2.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "e_2",
            DVec3::new(11.0, 2.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "e_3",
            DVec3::new(30.0, 2.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "e_4",
            DVec3::new(31.0, 2.0, 10.0),
            DVec3::new(2.0, 2.0, 2.0),
        ),
        make_box_entity(
            "e_5",
            DVec3::new(-20.0, 2.0, -5.0),
            DVec3::new(1.5, 2.0, 1.5),
        ),
        make_box_entity(
            "e_6",
            DVec3::new(-19.0, 2.0, -5.0),
            DVec3::new(1.5, 2.0, 1.5),
        ),
    ];
    let mut entities_b = entities_a.clone();
    entities_b.reverse();

    let chunks = vec![ChunkCoord::new(-1, -1), ChunkCoord::new(0, 0)];
    let snap_a = make_snapshot("snap-det", chunks.clone(), chunks.clone(), entities_a);
    let snap_b = make_snapshot("snap-det", chunks.clone(), chunks, entities_b);

    let idx_a = ExactBoxSpatialIndex::from_snapshot(&snap_a);
    let idx_b = ExactBoxSpatialIndex::from_snapshot(&snap_b);

    let (ra, sa) = idx_a
        .execute_overlap_all_with_stats(&snap_a.snapshot_id, &snap_a.world_revision, None)
        .expect("det a");
    let (rb, sb) = idx_b
        .execute_overlap_all_with_stats(&snap_b.snapshot_id, &snap_b.world_revision, None)
        .expect("det b");
    assert_eq!(ra, rb);
    assert_eq!(sa, sb);
    assert_eq!(ra, brute_force_overlap_all(&snap_a, None));

    // Verify untouched query kinds still work cleanly on ExactBoxSpatialIndex.
    let overlap_ent = idx_a
        .execute_query(
            &snap_a.snapshot_id,
            &snap_a.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: "e_1".to_string(),
            },
        )
        .expect("OverlapEntity still works");
    assert_eq!(overlap_ent.hits.len(), 1);
    assert_eq!(overlap_ent.hits[0].entity_b.as_deref(), Some("e_2"));

    let region_res = idx_a
        .execute_query(
            &snap_a.snapshot_id,
            &snap_a.world_revision,
            &SpatialQueryKind::Region {
                region: Aabb64 {
                    min: DVec3::new(0.0, 0.0, 0.0),
                    max: DVec3::new(15.0, 5.0, 15.0),
                },
            },
        )
        .expect("Region still works");
    assert_eq!(region_res.hits.len(), 2);

    let ray_res = idx_a
        .execute_query(
            &snap_a.snapshot_id,
            &snap_a.world_revision,
            &SpatialQueryKind::Raycast {
                origin: DVec3::new(0.0, 2.0, 10.0),
                direction: DVec3::new(1.0, 0.0, 0.0),
                max_distance: 50.0,
            },
        )
        .expect("Raycast still works");
    assert_eq!(ray_res.hits.len(), 4);
}
