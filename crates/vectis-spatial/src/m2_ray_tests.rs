use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    ErrorCode, ProtocolError, RunMode, SessionTimingsMs, SnapshotEntityRecord, SnapshotManifest,
    SpatialHit, SpatialQueryKind, SpatialQueryResult,
};

use crate::bvh::RaySlab;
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
        world_revision: "rev-m2-ray".to_string(),
        run_id: "run-m2-ray".to_string(),
        mode: RunMode::Replay,
        seed: 42,
        tick: 300,
        logic_hash: "m2-ray-hash".to_string(),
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

/// Independent brute-force linear oracle for `SpatialQueryKind::Raycast` matching the exact M1
/// contract (direction validation & normalization, raw-direction missing-chunk computation,
/// first-wins EntityId deduplication, `Aabb64::intersect_ray`, and `(ray_distance, entity_a)`
/// ascending sort order).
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

fn assert_ray_hits_canonical(hits: &[SpatialHit], max_distance: f64) {
    let mut seen = BTreeSet::new();
    for hit in hits {
        assert!(hit.entity_b.is_none(), "Raycast hit must not set entity_b");
        assert!(hit.aabb_b.is_none(), "Raycast hit must not set aabb_b");
        assert!(
            hit.overlap_extents.is_none(),
            "Raycast hit must not set overlap_extents"
        );
        let dist = hit.ray_distance.expect("Raycast hit must set ray_distance");
        assert!(
            (0.0..=max_distance).contains(&dist),
            "ray_distance {dist} out of [0, {max_distance}]"
        );
        assert!(
            seen.insert(hit.entity_a.as_str()),
            "duplicate entity_a in raycast hits: {}",
            hit.entity_a
        );
    }
    for pair in hits.windows(2) {
        let d0 = pair[0].ray_distance.unwrap();
        let d1 = pair[1].ray_distance.unwrap();
        let ord = d0
            .total_cmp(&d1)
            .then_with(|| pair[0].entity_a.cmp(&pair[1].entity_a));
        assert!(
            ord.is_lt(),
            "Raycast hits must be strictly ascending by (ray_distance, entity_a): ({d0}, {}) vs ({d1}, {})",
            pair[0].entity_a,
            pair[1].entity_a
        );
    }
}

#[test]
fn m2_ray_prune() {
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

    let mut seam_pair_ids = Vec::new();
    let mut origin_inside_id = String::new();
    let mut endpoint_target_id = String::new();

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

                    // Inject an equal-distance grazing pair along z = 80.0 in chunk (0, 0) at x = 80.0:
                    // both share min.x == 78.75 and touch on z == 80.0 so a +X or -Y ray along z = 80.0
                    // hits both at the exact same distance.
                    if cx == 0 && cz == 0 && gx == 2 && gz == 2 {
                        x = 80.0;
                        y = 4.5;
                        z = 80.0 - half.z;
                        seam_pair_ids.push(id.clone());
                    } else if cx == 0 && cz == 0 && gx == 2 && gz == 3 {
                        x = 80.0;
                        y = 4.5;
                        z = 80.0 + half.z;
                        seam_pair_ids.push(id.clone());
                    }

                    // Track origin-inside box at (16, y, 16) and endpoint target at (112, y, 16).
                    if cx == 0 && cz == 0 && gx == 0 && gz == 0 {
                        origin_inside_id = id.clone();
                    }
                    if cx == 0 && cz == 0 && gx == 3 && gz == 0 {
                        endpoint_target_id = id.clone();
                    }

                    raw_entities.push(make_box_entity(&id, DVec3::new(x, y, z), half));
                    slot += 1;
                }
            }
        }
    }
    assert_eq!(raw_entities.len(), 4096);
    assert_eq!(seam_pair_ids.len(), 2);
    seam_pair_ids.sort();
    assert!(!origin_inside_id.is_empty());
    assert!(!endpoint_target_id.is_empty());

    // Scramble snapshot insertion order to verify order-independence.
    let mut entities = Vec::with_capacity(4096);
    for k in 0..4096 {
        let src_idx = (k * 1031 + 509) % 4096;
        entities.push(raw_entities[src_idx].clone());
    }

    let snap = make_snapshot(
        "snap-m2-ray-prune",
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
    // 1. Axis-parallel (+X, -X, -Z, -Y) and diagonal (+X/+Z, -X/-Z) rays:
    //    verify exact parity with linear brute-force oracle and real BVH pruning.
    // -------------------------------------------------------------------------
    struct RayCase {
        label: &'static str,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
        min_hits: usize,
        max_exact_ratio_denom: usize, // exact_entity_tests * denom < 4096
        max_node_ratio_denom: usize,  // node_visits * denom < total_nodes
    }

    let cases = [
        RayCase {
            label: "pos_x_multi_chunk",
            origin: DVec3::new(-520.0, 4.5, 16.0),
            direction: DVec3::new(1.0, 0.0, 0.0),
            max_distance: 1040.0,
            min_hits: 30,
            max_exact_ratio_denom: 10,
            max_node_ratio_denom: 5,
        },
        RayCase {
            label: "neg_x_multi_chunk",
            origin: DVec3::new(520.0, 4.5, 16.0),
            direction: DVec3::new(-1.0, 0.0, 0.0),
            max_distance: 1040.0,
            min_hits: 30,
            max_exact_ratio_denom: 10,
            max_node_ratio_denom: 5,
        },
        RayCase {
            label: "neg_z_multi_chunk",
            origin: DVec3::new(-240.0, 4.5, 500.0),
            direction: DVec3::new(0.0, 0.0, -1.0),
            max_distance: 900.0,
            min_hits: 25,
            max_exact_ratio_denom: 10,
            max_node_ratio_denom: 5,
        },
        RayCase {
            label: "top_down_neg_y_seam",
            origin: DVec3::new(80.0, 50.0, 80.0),
            direction: DVec3::new(0.0, -1.0, 0.0),
            max_distance: 100.0,
            min_hits: 2,
            max_exact_ratio_denom: 50,
            max_node_ratio_denom: 20,
        },
        RayCase {
            label: "local_diag_neg_xz",
            origin: DVec3::new(200.0, 4.5, 200.0),
            direction: DVec3::new(-1.0, 0.0, -1.0),
            max_distance: 350.0,
            min_hits: 7,
            max_exact_ratio_denom: 15,
            max_node_ratio_denom: 8,
        },
        RayCase {
            label: "diag_pos_xz",
            origin: DVec3::new(-900.0, 4.5, -900.0),
            direction: DVec3::new(1.0, 0.0, 1.0),
            max_distance: 2600.0,
            min_hits: 40,
            max_exact_ratio_denom: 5,
            max_node_ratio_denom: 3,
        },
        RayCase {
            label: "diag_neg_xz_unnormalized",
            origin: DVec3::new(900.0, 4.5, 900.0),
            direction: DVec3::new(-3.0, 0.0, -3.0),
            max_distance: 2600.0,
            min_hits: 40,
            max_exact_ratio_denom: 5,
            max_node_ratio_denom: 3,
        },
        RayCase {
            label: "short_steep_3d_negative",
            origin: DVec3::new(-352.0, 9.5, 416.0),
            direction: DVec3::new(-4.0, -0.25, -4.0),
            max_distance: 220.0,
            min_hits: 1,
            max_exact_ratio_denom: 20,
            max_node_ratio_denom: 10,
        },
    ];

    for case in &cases {
        let (stats_res, stats) = index
            .execute_raycast_with_stats(
                &snap.snapshot_id,
                &snap.world_revision,
                case.origin,
                case.direction,
                case.max_distance,
            )
            .expect(case.label);
        let public_res = index
            .execute_query(
                &snap.snapshot_id,
                &snap.world_revision,
                &SpatialQueryKind::Raycast {
                    origin: case.origin,
                    direction: case.direction,
                    max_distance: case.max_distance,
                },
            )
            .expect(case.label);
        let expected = brute_force_raycast(&snap, case.origin, case.direction, case.max_distance)
            .expect(case.label);

        assert_eq!(
            public_res, stats_res,
            "{}: stats vs public mismatch",
            case.label
        );
        assert_eq!(
            public_res, expected,
            "{}: BVH vs brute-force mismatch",
            case.label
        );
        assert_ray_hits_canonical(&public_res.hits, case.max_distance);
        assert!(public_res.complete);
        assert!(public_res.missing_chunks.is_empty());
        assert!(
            public_res.hits.len() >= case.min_hits,
            "{}: expected >= {} hits, got {}",
            case.label,
            case.min_hits,
            public_res.hits.len()
        );
        assert!(
            stats.nodes_pruned > 0,
            "{}: BVH raycast must prune disjoint subtrees",
            case.label
        );
        assert!(
            stats.exact_entity_tests >= public_res.hits.len(),
            "{}: counter must record real exact entity checks",
            case.label
        );
        assert!(
            stats.exact_entity_tests * case.max_exact_ratio_denom < 4096,
            "{}: exact checks ({}) must be < 1/{} of brute-force (4096)",
            case.label,
            stats.exact_entity_tests,
            case.max_exact_ratio_denom
        );
        assert!(
            stats.node_visits * case.max_node_ratio_denom < total_nodes,
            "{}: node visits ({}) must be < 1/{} of total BVH nodes ({})",
            case.label,
            stats.node_visits,
            case.max_node_ratio_denom,
            total_nodes
        );
    }

    // -------------------------------------------------------------------------
    // 2. Magnitude invariance + equal-distance tie-break on the 8x8 sparse world.
    // -------------------------------------------------------------------------
    let seam_origin = DVec3::new(-200.0, 4.5, 80.0);
    let seam_max_dist = 350.0;
    let unit_expected =
        brute_force_raycast(&snap, seam_origin, DVec3::new(1.0, 0.0, 0.0), seam_max_dist)
            .expect("unit seam oracle");
    let mut prev_hits: Option<Vec<SpatialHit>> = None;
    for scale in [1e-8_f64, 1e-3, 1.0, 250.0] {
        let dir = DVec3::new(scale, 0.0, 0.0);
        let (res, stats) = index
            .execute_raycast_with_stats(
                &snap.snapshot_id,
                &snap.world_revision,
                seam_origin,
                dir,
                seam_max_dist,
            )
            .expect("scaled seam ray");
        let expected = brute_force_raycast(&snap, seam_origin, dir, seam_max_dist)
            .expect("scaled seam oracle");
        assert_eq!(res, expected);
        assert_eq!(res.hits, unit_expected.hits);
        if let Some(ref p) = prev_hits {
            assert_eq!(&res.hits, p);
        }
        prev_hits = Some(res.hits.clone());
        assert_ray_hits_canonical(&res.hits, seam_max_dist);
        assert!(stats.nodes_pruned > 0);
        assert!(stats.exact_entity_tests * 20 < 4096);

        // Both seam-grazing boxes at x = 80.0 (min.x = 78.75 -> dist = 278.75) must appear
        // consecutively with equal distance, ordered strictly ascending by EntityId.
        let tied: Vec<&SpatialHit> = res
            .hits
            .iter()
            .filter(|h| (h.ray_distance.unwrap() - 278.75).abs() < 1e-12)
            .collect();
        assert_eq!(
            tied.len(),
            2,
            "must not drop either equal-distance seam box"
        );
        assert_eq!(tied[0].entity_a, seam_pair_ids[0]);
        assert_eq!(tied[1].entity_a, seam_pair_ids[1]);
        assert_eq!(
            tied[0].ray_distance.unwrap().to_bits(),
            tied[1].ray_distance.unwrap().to_bits()
        );
    }

    // -------------------------------------------------------------------------
    // 3. Origin inside box + exact endpoint hit vs just-before-endpoint miss.
    // -------------------------------------------------------------------------
    let inside_origin = DVec3::new(16.0, 4.5, 16.0);
    let (inside_res, inside_stats) = index
        .execute_raycast_with_stats(
            &snap.snapshot_id,
            &snap.world_revision,
            inside_origin,
            DVec3::new(1.0, 0.0, 0.0),
            200.0,
        )
        .expect("origin inside ray");
    let inside_expected =
        brute_force_raycast(&snap, inside_origin, DVec3::new(1.0, 0.0, 0.0), 200.0)
            .expect("origin inside oracle");
    assert_eq!(inside_res, inside_expected);
    assert_ray_hits_canonical(&inside_res.hits, 200.0);
    assert_eq!(inside_res.hits[0].entity_a, origin_inside_id);
    assert!(inside_res.hits[0].ray_distance.unwrap().abs() < 1e-15);
    assert!(inside_res.hits.len() >= 5);
    assert!(inside_stats.nodes_pruned > 0);
    assert!(inside_stats.exact_entity_tests * 20 < 4096);

    // Endpoint target box is at center.x = 112.0, half.x = 1.25 -> min.x = 110.75.
    let ep_origin = DVec3::new(10.75, 4.5, 16.0);
    let ep_dist = 100.0;
    let (ep_hit_res, ep_hit_stats) = index
        .execute_raycast_with_stats(
            &snap.snapshot_id,
            &snap.world_revision,
            ep_origin,
            DVec3::new(1.0, 0.0, 0.0),
            ep_dist,
        )
        .expect("exact endpoint ray");
    assert_eq!(
        ep_hit_res,
        brute_force_raycast(&snap, ep_origin, DVec3::new(1.0, 0.0, 0.0), ep_dist).unwrap()
    );
    assert_ray_hits_canonical(&ep_hit_res.hits, ep_dist);
    let last_hit = ep_hit_res.hits.last().expect("endpoint hit present");
    assert_eq!(last_hit.entity_a, endpoint_target_id);
    assert_eq!(
        last_hit.ray_distance.unwrap().to_bits(),
        ep_dist.to_bits(),
        "exact max_distance endpoint hit must be preserved"
    );
    assert!(ep_hit_stats.nodes_pruned > 0);
    assert!(ep_hit_stats.exact_entity_tests * 20 < 4096);

    let short_dist = ep_dist - 1e-9;
    let (ep_short_res, ep_short_stats) = index
        .execute_raycast_with_stats(
            &snap.snapshot_id,
            &snap.world_revision,
            ep_origin,
            DVec3::new(1.0, 0.0, 0.0),
            short_dist,
        )
        .expect("short endpoint ray");
    assert_eq!(
        ep_short_res,
        brute_force_raycast(&snap, ep_origin, DVec3::new(1.0, 0.0, 0.0), short_dist).unwrap()
    );
    assert_eq!(ep_short_res.hits.len() + 1, ep_hit_res.hits.len());
    assert!(ep_short_res
        .hits
        .iter()
        .all(|h| h.entity_a != endpoint_target_id));
    assert!(ep_short_stats.exact_entity_tests * 20 < 4096);

    // -------------------------------------------------------------------------
    // 4. No-hit interior corridor miss + exterior root-prune miss.
    // -------------------------------------------------------------------------
    let (corridor_res, corridor_stats) = index
        .execute_raycast_with_stats(
            &snap.snapshot_id,
            &snap.world_revision,
            DVec3::new(-500.0, 4.5, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            1000.0,
        )
        .expect("interior corridor miss");
    assert_eq!(
        corridor_res,
        brute_force_raycast(
            &snap,
            DVec3::new(-500.0, 4.5, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            1000.0,
        )
        .unwrap()
    );
    assert!(corridor_res.hits.is_empty());
    assert!(corridor_stats.nodes_pruned > 0);
    assert!(corridor_stats.exact_entity_tests * 20 < 4096);

    let (ext_res, ext_stats) = index
        .execute_raycast_with_stats(
            &snap.snapshot_id,
            &snap.world_revision,
            DVec3::new(5000.0, 4.5, 5000.0),
            DVec3::new(1.0, 0.0, 0.0),
            500.0,
        )
        .expect("exterior root prune");
    assert_eq!(
        ext_res,
        brute_force_raycast(
            &snap,
            DVec3::new(5000.0, 4.5, 5000.0),
            DVec3::new(1.0, 0.0, 0.0),
            500.0,
        )
        .unwrap()
    );
    assert!(ext_res.hits.is_empty());
    assert_eq!(ext_stats.node_visits, 1);
    assert_eq!(ext_stats.nodes_pruned, 1);
    assert_eq!(ext_stats.leaf_visits, 0);
    assert_eq!(ext_stats.exact_entity_tests, 0);

    // -------------------------------------------------------------------------
    // 5. Partial residency / missing-chunk reporting on 8x8 sparse world.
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
        "snap-m2-ray-partial",
        chunks,
        resident_chunks,
        partial_entities,
    );
    let partial_index = ExactBoxSpatialIndex::from_snapshot(&partial_snap);
    let partial_nodes = partial_index.bvh_node_count();

    // 5a) Ray entering unloaded (1, 0) from resident (0, 0): complete=false, exact missing chunk,
    //     still returns resident hits and prunes.
    let (part_res, part_stats) = partial_index
        .execute_raycast_with_stats(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            DVec3::new(100.0, 4.5, 16.0),
            DVec3::new(1.0, 0.0, 0.0),
            260.0,
        )
        .expect("partial missing ray");
    let part_public = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::Raycast {
                origin: DVec3::new(100.0, 4.5, 16.0),
                direction: DVec3::new(1.0, 0.0, 0.0),
                max_distance: 260.0,
            },
        )
        .expect("partial missing public ray");
    assert_eq!(part_public, part_res);
    assert_eq!(
        part_public,
        brute_force_raycast(
            &partial_snap,
            DVec3::new(100.0, 4.5, 16.0),
            DVec3::new(1.0, 0.0, 0.0),
            260.0,
        )
        .unwrap()
    );
    assert!(!part_public.complete);
    assert_eq!(part_public.missing_chunks, vec![ChunkCoord::new(1, 0)]);
    assert!(!part_public.hits.is_empty());
    assert!(part_stats.nodes_pruned > 0);
    assert!(part_stats.node_visits * 10 < partial_nodes);
    assert!(part_stats.exact_entity_tests * 20 < partial_snap.entities.len());

    // 5b) Ray ending strictly on half-open boundary x == 256.0 stays in resident (0, 0): complete!
    let half_open_res = partial_index
        .execute_query(
            &partial_snap.snapshot_id,
            &partial_snap.world_revision,
            &SpatialQueryKind::Raycast {
                origin: DVec3::new(100.0, 4.5, 16.0),
                direction: DVec3::new(1.0, 0.0, 0.0),
                max_distance: 156.0,
            },
        )
        .expect("half-open boundary ray");
    assert_eq!(
        half_open_res,
        brute_force_raycast(
            &partial_snap,
            DVec3::new(100.0, 4.5, 16.0),
            DVec3::new(1.0, 0.0, 0.0),
            156.0,
        )
        .unwrap()
    );
    assert!(half_open_res.complete);
    assert!(half_open_res.missing_chunks.is_empty());

    // -------------------------------------------------------------------------
    // 6. Shared BVH sanity check: OverlapAll, Region, OverlapEntity continue working
    //    on the exact same built-once ExactBoxSpatialIndex.
    // -------------------------------------------------------------------------
    let local_region = Aabb64 {
        min: DVec3::new(0.0, 0.0, 0.0),
        max: DVec3::new(96.0, 12.0, 96.0),
    };
    let region_res = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Region {
                region: local_region,
            },
        )
        .expect("Region preserved on shared BVH");
    assert!(region_res.complete);
    assert!(!region_res.hits.is_empty());

    let overlap_all_res = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapAll {
                region: Some(local_region),
            },
        )
        .expect("OverlapAll preserved on shared BVH");
    assert!(overlap_all_res.complete);

    let overlap_entity_res = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::OverlapEntity {
                entity_id: origin_inside_id,
            },
        )
        .expect("OverlapEntity preserved on shared BVH");
    assert!(overlap_entity_res.complete);
}

#[test]
fn m2_ray_directions_magnitudes_and_validation() {
    let chunks = vec![
        ChunkCoord::new(-1, -1),
        ChunkCoord::new(0, -1),
        ChunkCoord::new(-1, 0),
        ChunkCoord::new(0, 0),
    ];

    // Populate 3D grid of 27 boxes around origin plus dedicated near-parallel boxes so the BVH
    // has multiple internal levels and exercises both node and leaf ray tests.
    let mut entities = Vec::new();
    let mut seq = 0usize;
    for iz in -1_i32..=1 {
        for iy in -1_i32..=1 {
            for ix in -1_i32..=1 {
                let c = DVec3::new((ix as f64) * 12.0, (iy as f64) * 12.0, (iz as f64) * 12.0);
                let id = format!("grid_{:02}", (seq * 11 + 5) % 27);
                entities.push(make_box_entity(&id, c, DVec3::new(2.0, 2.0, 2.0)));
                seq += 1;
            }
        }
    }
    // Box targeted by near-parallel ray at x == 1.0, y in [100, 101], z in [-1, 1].
    entities.push(make_aabb_entity(
        "near_parallel_target",
        Aabb64 {
            min: DVec3::new(1.0, 100.0, -1.0),
            max: DVec3::new(2.0, 101.0, 1.0),
        },
    ));
    entities.push(make_aabb_entity(
        "near_parallel_neighbor",
        Aabb64 {
            min: DVec3::new(1.0, 110.0, -1.0),
            max: DVec3::new(2.0, 111.0, 1.0),
        },
    ));

    let snap = make_snapshot("snap-ray-dirs", chunks.clone(), chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    // 1) Sweep all 26 principal/2D-diagonal/3D-diagonal directions + asymmetric slopes
    //    from both origin-inside (0,0,0) and exterior offset (-30, 5, 25).
    let origins = [
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(-30.0, 5.0, 25.0),
        DVec3::new(20.0, -20.0, -20.0),
    ];
    let mut directions = Vec::new();
    for dz in -1_i32..=1 {
        for dy in -1_i32..=1 {
            for dx in -1_i32..=1 {
                if dx == 0 && dy == 0 && dz == 0 {
                    continue;
                }
                directions.push(DVec3::new(dx as f64, dy as f64, dz as f64));
            }
        }
    }
    directions.push(DVec3::new(-7.0, 1.5, -3.0));
    directions.push(DVec3::new(0.3, -2.7, 5.1));
    directions.push(DVec3::new(1e-11, 0.0, 0.0));
    directions.push(DVec3::new(-3e-9, 4e-9, 0.0));
    directions.push(DVec3::new(300.0, -400.0, 500.0));

    for &origin in &origins {
        for &direction in &directions {
            for &max_distance in &[1.5_f64, 15.0, 80.0] {
                let actual = index
                    .execute_query(
                        &snap.snapshot_id,
                        &snap.world_revision,
                        &SpatialQueryKind::Raycast {
                            origin,
                            direction,
                            max_distance,
                        },
                    )
                    .expect("valid ray");
                let expected =
                    brute_force_raycast(&snap, origin, direction, max_distance).expect("oracle");
                assert_eq!(
                    actual, expected,
                    "mismatch for origin={origin:?}, dir={direction:?}, max_t={max_distance}"
                );
                assert_ray_hits_canonical(&actual.hits, max_distance);
            }
        }
    }

    // 2) Critical near-parallel threshold check (`|d| < 1e-12` vs `|d| >= 1e-12`):
    //    `origin.x == 1.0` sits on `near_parallel_target.min.x == 1.0`.
    //    With `dir.x == -1e-13`, `Aabb64::intersect_ray` treats X as parallel and HITS at t=100;
    //    a non-conservative branchless `1/d` node test would wrongly prune this node!
    let np_origin = DVec3::new(1.0, 0.0, 0.0);
    for dx in [-1e-13_f64, 1e-13, -5e-13, 5e-13, -1e-11, 1e-11] {
        let dir = DVec3::new(dx, 1.0, 0.0);
        let actual = index
            .execute_query(
                &snap.snapshot_id,
                &snap.world_revision,
                &SpatialQueryKind::Raycast {
                    origin: np_origin,
                    direction: dir,
                    max_distance: 200.0,
                },
            )
            .expect("near-parallel ray");
        let expected =
            brute_force_raycast(&snap, np_origin, dir, 200.0).expect("near-parallel oracle");
        assert_eq!(actual, expected, "near-parallel mismatch for dx={dx:e}");
        if dx.abs() < 1e-12 {
            assert!(
                actual
                    .hits
                    .iter()
                    .any(|h| h.entity_a == "near_parallel_target"),
                "parallel-branch hit must never be pruned for dx={dx:e}"
            );
        }
    }

    // 3) Invalid directions and non-positive max_distance must return Err(InvalidArgument),
    //    matching brute-force oracle on both complete and incomplete snapshots.
    let mut partial_snap = snap.clone();
    partial_snap.resident_chunks = vec![ChunkCoord::new(0, 0)];
    let partial_index = ExactBoxSpatialIndex::from_snapshot(&partial_snap);

    let invalid_cases = [
        (DVec3::ZERO, 10.0),
        (DVec3::new(1e-13, 0.0, 0.0), 10.0),
        (DVec3::new(5e-13, -5e-13, 5e-13), 10.0),
        (DVec3::new(f64::NAN, 1.0, 0.0), 10.0),
        (DVec3::new(f64::INFINITY, 0.0, 0.0), 10.0),
        (DVec3::new(f64::NEG_INFINITY, 1.0, 0.0), 10.0),
        (DVec3::new(1e200, 0.0, 0.0), 10.0),
        (DVec3::new(1.0, 0.0, 0.0), 0.0),
        (DVec3::new(1.0, 0.0, 0.0), -0.0),
        (DVec3::new(1.0, 0.0, 0.0), -5.0),
        (DVec3::new(1.0, 0.0, 0.0), f64::NEG_INFINITY),
    ];

    for (dir, max_dist) in invalid_cases {
        let origin = DVec3::new(0.0, 0.0, 0.0);
        let expected_err = brute_force_raycast(&snap, origin, dir, max_dist).unwrap_err();
        assert_eq!(expected_err.code, ErrorCode::InvalidArgument);

        let err_complete = index
            .execute_query(
                &snap.snapshot_id,
                &snap.world_revision,
                &SpatialQueryKind::Raycast {
                    origin,
                    direction: dir,
                    max_distance: max_dist,
                },
            )
            .unwrap_err();
        assert_eq!(err_complete, expected_err);

        let err_stats = index
            .execute_raycast_with_stats(
                &snap.snapshot_id,
                &snap.world_revision,
                origin,
                dir,
                max_dist,
            )
            .unwrap_err();
        assert_eq!(err_stats, expected_err);

        let err_partial = partial_index
            .execute_query(
                &partial_snap.snapshot_id,
                &partial_snap.world_revision,
                &SpatialQueryKind::Raycast {
                    origin,
                    direction: dir,
                    max_distance: max_dist,
                },
            )
            .unwrap_err();
        assert_eq!(err_partial, expected_err);
    }
}

#[test]
fn m2_ray_origin_inside_boundaries_endpoints_and_equal_distance() {
    let chunks = vec![
        ChunkCoord::new(-400, -1000),
        ChunkCoord::new(-1, 0),
        ChunkCoord::new(0, 0),
    ];
    let eps = 2.0_f64.powi(-20);

    let entities = vec![
        // 4 nested / overlapping boxes containing (0, 0, 0), inserted out of ID order + duplicate.
        make_aabb_entity(
            "nest_zeta",
            Aabb64 {
                min: DVec3::new(-3.0, -3.0, -3.0),
                max: DVec3::new(3.0, 3.0, 3.0),
            },
        ),
        make_aabb_entity(
            "nest_alpha",
            Aabb64 {
                min: DVec3::new(-1.0, -1.0, -1.0),
                max: DVec3::new(1.0, 1.0, 1.0),
            },
        ),
        // Duplicate of nest_alpha far away (first occurrence MUST win!).
        make_aabb_entity(
            "nest_alpha",
            Aabb64 {
                min: DVec3::new(500.0, 500.0, 500.0),
                max: DVec3::new(502.0, 502.0, 502.0),
            },
        ),
        make_aabb_entity(
            "nest_mid",
            Aabb64 {
                min: DVec3::new(-2.0, -2.0, -2.0),
                max: DVec3::new(2.0, 2.0, 2.0),
            },
        ),
        // Ghost entity whose first occurrence is off-ray; duplicate placed on-ray MUST be ignored!
        make_aabb_entity(
            "ghost_dup",
            Aabb64 {
                min: DVec3::new(0.0, 80.0, 0.0),
                max: DVec3::new(2.0, 82.0, 2.0),
            },
        ),
        make_aabb_entity(
            "ghost_dup",
            Aabb64 {
                min: DVec3::new(5.0, -1.0, -1.0),
                max: DVec3::new(7.0, 1.0, 1.0),
            },
        ),
        // Equal-distance pair at exact x == 10.0 sharing face/edge/corner along y == 0, z == 0.
        make_aabb_entity(
            "tie_second",
            Aabb64 {
                min: DVec3::new(10.0, 0.0, 0.0),
                max: DVec3::new(12.0, 2.0, 2.0),
            },
        ),
        make_aabb_entity(
            "tie_first",
            Aabb64 {
                min: DVec3::new(10.0, -2.0, -2.0),
                max: DVec3::new(12.0, 0.0, 0.0),
            },
        ),
        make_aabb_entity(
            "tie_flat_plane",
            Aabb64 {
                min: DVec3::new(10.0, -1.0, -1.0),
                max: DVec3::new(10.0, 1.0, 1.0),
            },
        ),
        // Exact endpoint pair at x == 25.0 (one solid, one flat zero-thickness plane).
        make_aabb_entity(
            "end_solid",
            Aabb64 {
                min: DVec3::new(25.0, -1.0, -1.0),
                max: DVec3::new(27.0, 1.0, 1.0),
            },
        ),
        make_aabb_entity(
            "end_flat",
            Aabb64 {
                min: DVec3::new(25.0, -1.0, -1.0),
                max: DVec3::new(25.0, 1.0, 1.0),
            },
        ),
        // Inverted AABB placed away from origin boxes so it lands in its own subtree.
        make_aabb_entity(
            "inverted_box",
            Aabb64 {
                min: DVec3::new(-40.0, -40.0, -40.0),
                max: DVec3::new(-44.0, -44.0, -44.0),
            },
        ),
        // Far-negative f64 precision pair separated by 2^-20 m at -250 km.
        make_aabb_entity(
            "far_neg_near",
            Aabb64 {
                min: DVec3::new(-100_000.0, -500.0, -250_000.0),
                max: DVec3::new(-99_998.0, -498.0, -249_998.0),
            },
        ),
        make_aabb_entity(
            "far_neg_far",
            Aabb64 {
                min: DVec3::new(-99_998.0 + eps, -500.0, -250_000.0),
                max: DVec3::new(-99_996.0, -498.0, -249_998.0),
            },
        ),
    ];

    let snap = make_snapshot("snap-ray-edge", chunks.clone(), chunks, entities);
    let index = ExactBoxSpatialIndex::from_snapshot(&snap);

    // 1) Ray from (0,0,0) along +X up to exact endpoint 25.0:
    //    hits 3 nested boxes at t=0.0, 3 equal-distance/edge/corner/flat boxes at t=10.0,
    //    and 2 exact-endpoint boxes at t=25.0, all in exact ascending (dist, entity_a) order.
    let res_main = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Raycast {
                origin: DVec3::ZERO,
                direction: DVec3::new(1.0, 0.0, 0.0),
                max_distance: 25.0,
            },
        )
        .expect("main edge ray");
    assert_eq!(
        res_main,
        brute_force_raycast(&snap, DVec3::ZERO, DVec3::new(1.0, 0.0, 0.0), 25.0).unwrap()
    );
    assert_ray_hits_canonical(&res_main.hits, 25.0);
    let summary: Vec<(&str, f64)> = res_main
        .hits
        .iter()
        .map(|h| (h.entity_a.as_str(), h.ray_distance.unwrap()))
        .collect();
    assert_eq!(
        summary,
        vec![
            ("nest_alpha", 0.0),
            ("nest_mid", 0.0),
            ("nest_zeta", 0.0),
            ("tie_first", 10.0),
            ("tie_flat_plane", 10.0),
            ("tie_second", 10.0),
            ("end_flat", 25.0),
            ("end_solid", 25.0),
        ]
    );

    // 2) Origin ON back face x == 3.0 pointing OUTWARD (+X): must still hit `nest_zeta` at t=0.0!
    //    Origin ON front face x == -3.0 pointing OUTWARD (-X): must still hit `nest_zeta` at t=0.0!
    for (origin, dir) in [
        (DVec3::new(3.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0)),
        (DVec3::new(-3.0, 0.0, 0.0), DVec3::new(-1.0, 0.0, 0.0)),
        (DVec3::new(1.0, 1.0, 1.0), DVec3::new(1.0, 1.0, 1.0)),
        (DVec3::new(10.0, 0.0, 0.0), DVec3::new(-1.0, 0.0, 0.0)),
    ] {
        let res = index
            .execute_query(
                &snap.snapshot_id,
                &snap.world_revision,
                &SpatialQueryKind::Raycast {
                    origin,
                    direction: dir,
                    max_distance: 20.0,
                },
            )
            .expect("boundary origin ray");
        assert_eq!(
            res,
            brute_force_raycast(&snap, origin, dir, 20.0).unwrap(),
            "boundary origin mismatch for {origin:?}, {dir:?}"
        );
        assert_ray_hits_canonical(&res.hits, 20.0);
        assert!(!res.hits.is_empty());
        assert!(res.hits[0].ray_distance.unwrap().abs() < 1e-15);
    }

    // 3) Inverted AABB: diagonal ray hits via Aabb64::intersect_ray swap; axis-parallel ray misses.
    for (origin, dir, expect_hit) in [
        (
            DVec3::new(-38.0, -38.0, -38.0),
            DVec3::new(-1.0, -1.0, -1.0),
            true,
        ),
        (
            DVec3::new(-38.0, -42.0, -42.0),
            DVec3::new(-1.0, 0.0, 0.0),
            false,
        ),
    ] {
        let res = index
            .execute_query(
                &snap.snapshot_id,
                &snap.world_revision,
                &SpatialQueryKind::Raycast {
                    origin,
                    direction: dir,
                    max_distance: 30.0,
                },
            )
            .expect("inverted box ray");
        assert_eq!(res, brute_force_raycast(&snap, origin, dir, 30.0).unwrap());
        assert_eq!(
            res.hits.iter().any(|h| h.entity_a == "inverted_box"),
            expect_hit
        );
    }

    // 4) Far-negative f64 precision: distinguish 2^-20 m gap at -250 km.
    let far_origin = DVec3::new(-100_005.0, -499.0, -249_999.0);
    // Exact distance to far_neg_near.min.x = 5.0; to far_neg_far.min.x = 7.0 + eps.
    let res_only_near = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Raycast {
                origin: far_origin,
                direction: DVec3::new(1.0, 0.0, 0.0),
                max_distance: 7.0,
            },
        )
        .expect("far neg near only");
    assert_eq!(
        res_only_near,
        brute_force_raycast(&snap, far_origin, DVec3::new(1.0, 0.0, 0.0), 7.0).unwrap()
    );
    assert_eq!(res_only_near.hits.len(), 1);
    assert_eq!(res_only_near.hits[0].entity_a, "far_neg_near");

    let res_both_far = index
        .execute_query(
            &snap.snapshot_id,
            &snap.world_revision,
            &SpatialQueryKind::Raycast {
                origin: far_origin,
                direction: DVec3::new(1.0, 0.0, 0.0),
                max_distance: 7.0 + eps,
            },
        )
        .expect("far neg both");
    assert_eq!(
        res_both_far,
        brute_force_raycast(&snap, far_origin, DVec3::new(1.0, 0.0, 0.0), 7.0 + eps).unwrap()
    );
    assert_eq!(res_both_far.hits.len(), 2);
    assert_eq!(res_both_far.hits[0].entity_a, "far_neg_near");
    assert_eq!(res_both_far.hits[1].entity_a, "far_neg_far");
    assert!((res_both_far.hits[1].ray_distance.unwrap() - (7.0 + eps)).abs() < 1e-12);
}

#[test]
fn m2_ray_identical_centers_empty_single_and_determinism() {
    // 1) Empty scene (complete & incomplete).
    let empty_complete = make_snapshot(
        "snap-ray-empty",
        vec![ChunkCoord::new(0, 0)],
        vec![ChunkCoord::new(0, 0)],
        Vec::new(),
    );
    let idx_empty = ExactBoxSpatialIndex::from_snapshot(&empty_complete);
    let (res_empty, stats_empty) = idx_empty
        .execute_raycast_with_stats(
            &empty_complete.snapshot_id,
            &empty_complete.world_revision,
            DVec3::new(10.0, 5.0, 10.0),
            DVec3::new(1.0, 0.0, 0.0),
            50.0,
        )
        .expect("empty ray");
    assert_eq!(
        res_empty,
        brute_force_raycast(
            &empty_complete,
            DVec3::new(10.0, 5.0, 10.0),
            DVec3::new(1.0, 0.0, 0.0),
            50.0,
        )
        .unwrap()
    );
    assert!(res_empty.hits.is_empty());
    assert!(res_empty.complete);
    assert_eq!(stats_empty.node_visits, 0);
    assert_eq!(stats_empty.exact_entity_tests, 0);

    let empty_incomplete = make_snapshot(
        "snap-ray-empty-inc",
        vec![ChunkCoord::new(0, 0)],
        Vec::new(),
        Vec::new(),
    );
    let res_empty_inc = run_spatial_query(
        &empty_incomplete,
        &SpatialQueryKind::Raycast {
            origin: DVec3::new(10.0, 5.0, 10.0),
            direction: DVec3::new(1.0, 0.0, 0.0),
            max_distance: 50.0,
        },
    )
    .expect("empty incomplete ray");
    assert_eq!(
        res_empty_inc,
        brute_force_raycast(
            &empty_incomplete,
            DVec3::new(10.0, 5.0, 10.0),
            DVec3::new(1.0, 0.0, 0.0),
            50.0,
        )
        .unwrap()
    );
    assert!(!res_empty_inc.complete);
    assert_eq!(res_empty_inc.missing_chunks, vec![ChunkCoord::new(0, 0)]);

    // 2) Single-entity scene (hit, origin-inside, miss).
    let single_snap = make_snapshot(
        "snap-ray-single",
        vec![ChunkCoord::new(0, 0)],
        vec![ChunkCoord::new(0, 0)],
        vec![make_box_entity(
            "solo",
            DVec3::new(10.0, 2.0, 10.0),
            DVec3::new(1.0, 1.0, 1.0),
        )],
    );
    let idx_single = ExactBoxSpatialIndex::from_snapshot(&single_snap);
    for (origin, dir, max_t, expected_hits) in [
        (
            DVec3::new(0.0, 2.0, 10.0),
            DVec3::new(1.0, 0.0, 0.0),
            20.0,
            1,
        ),
        (
            DVec3::new(10.0, 2.0, 10.0),
            DVec3::new(-1.0, 0.0, 0.0),
            5.0,
            1,
        ),
        (
            DVec3::new(0.0, 2.0, 20.0),
            DVec3::new(1.0, 0.0, 0.0),
            20.0,
            0,
        ),
    ] {
        let (res, stats) = idx_single
            .execute_raycast_with_stats(
                &single_snap.snapshot_id,
                &single_snap.world_revision,
                origin,
                dir,
                max_t,
            )
            .expect("single ray");
        assert_eq!(
            res,
            brute_force_raycast(&single_snap, origin, dir, max_t).unwrap()
        );
        assert_eq!(res.hits.len(), expected_hits);
        if expected_hits == 0 {
            assert_eq!(stats.nodes_pruned, 1);
            assert_eq!(stats.exact_entity_tests, 0);
        }
    }

    // 3) Worst-case identical centers (64 + 2 flat at origin, 32 at (-600, -25, -600))
    //    and determinism across reversed snapshot entity order.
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
        "origin_flat_x",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(0.0, 5.0, 5.0),
    ));
    entities_fwd.push(make_box_entity(
        "origin_flat_y",
        DVec3::new(0.0, 0.0, 0.0),
        DVec3::new(5.0, 0.0, 5.0),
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
        "snap-ray-same",
        chunks.clone(),
        chunks.clone(),
        entities_fwd,
    );
    let snap_rev = make_snapshot("snap-ray-same", chunks.clone(), chunks, entities_rev);
    let idx_fwd = ExactBoxSpatialIndex::from_snapshot(&snap_fwd);
    let idx_rev = ExactBoxSpatialIndex::from_snapshot(&snap_rev);

    assert!(idx_fwd.bvh_max_depth() <= 16);

    // 3a) External ray hitting the origin cluster (different entry distances + equal-distance ties).
    let (r_fwd, s_fwd) = idx_fwd
        .execute_raycast_with_stats(
            &snap_fwd.snapshot_id,
            &snap_fwd.world_revision,
            DVec3::new(-10.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            20.0,
        )
        .expect("same-center origin ray fwd");
    let (r_rev, s_rev) = idx_rev
        .execute_raycast_with_stats(
            &snap_rev.snapshot_id,
            &snap_rev.world_revision,
            DVec3::new(-10.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            20.0,
        )
        .expect("same-center origin ray rev");
    assert_eq!(r_fwd, r_rev);
    assert_eq!(s_fwd, s_rev);
    assert_eq!(
        r_fwd,
        brute_force_raycast(
            &snap_fwd,
            DVec3::new(-10.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            20.0,
        )
        .unwrap()
    );
    assert_ray_hits_canonical(&r_fwd.hits, 20.0);
    assert_eq!(r_fwd.hits.len(), 66);
    assert!(s_fwd.nodes_pruned > 0);
    assert_eq!(
        s_fwd.exact_entity_tests, 66,
        "negative cluster at (-600,-25,-600) must be completely pruned"
    );

    // 3b) Origin directly at (0,0,0): all 66 origin boxes hit at t == 0.0 in strict ascending ID order.
    let (inside_fwd, inside_s) = idx_fwd
        .execute_raycast_with_stats(
            &snap_fwd.snapshot_id,
            &snap_fwd.world_revision,
            DVec3::ZERO,
            DVec3::new(1.0, 0.0, 0.0),
            5.0,
        )
        .expect("same-center inside origin");
    assert_eq!(
        inside_fwd,
        brute_force_raycast(&snap_fwd, DVec3::ZERO, DVec3::new(1.0, 0.0, 0.0), 5.0).unwrap()
    );
    assert_ray_hits_canonical(&inside_fwd.hits, 5.0);
    assert_eq!(inside_fwd.hits.len(), 66);
    assert!(inside_fwd
        .hits
        .iter()
        .all(|h| h.ray_distance.unwrap().abs() < 1e-15));
    assert_eq!(inside_s.exact_entity_tests, 66);

    // 3c) Negative cluster ray prunes the entire 66-box origin cluster.
    let (neg_res, neg_stats) = idx_fwd
        .execute_raycast_with_stats(
            &snap_fwd.snapshot_id,
            &snap_fwd.world_revision,
            DVec3::new(-590.0, -25.0, -600.0),
            DVec3::new(-1.0, 0.0, 0.0),
            20.0,
        )
        .expect("same-center neg cluster ray");
    assert_eq!(
        neg_res,
        brute_force_raycast(
            &snap_fwd,
            DVec3::new(-590.0, -25.0, -600.0),
            DVec3::new(-1.0, 0.0, 0.0),
            20.0,
        )
        .unwrap()
    );
    assert_ray_hits_canonical(&neg_res.hits, 20.0);
    assert_eq!(neg_res.hits.len(), 32);
    assert_eq!(neg_stats.exact_entity_tests, 32);
}

#[test]
fn m2_ray_slab_matches_math_intersect_ray() {
    let boxes = [
        Aabb64 {
            min: DVec3::new(-2.0, -2.0, -2.0),
            max: DVec3::new(2.0, 2.0, 2.0),
        },
        Aabb64 {
            min: DVec3::new(1.0, 100.0, -1.0),
            max: DVec3::new(2.0, 101.0, 1.0),
        },
        Aabb64 {
            min: DVec3::new(10.0, 0.0, 0.0),
            max: DVec3::new(10.0, 5.0, 5.0),
        },
        Aabb64 {
            min: DVec3::new(-250_000.0, -500.0, -100_000.0),
            max: DVec3::new(-249_998.0, -498.0, -99_998.0),
        },
    ];
    let rays = [
        (DVec3::ZERO, DVec3::new(1.0, 0.0, 0.0), 10.0),
        (DVec3::new(2.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0), 10.0),
        (
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(-1e-13, 1.0, 0.0),
            200.0,
        ),
        (
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1e-13, 1.0, 0.0),
            200.0,
        ),
        (
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(-1e-11, 1.0, 0.0),
            200.0,
        ),
        (
            DVec3::new(-250_010.0, -499.0, -99_999.0),
            DVec3::new(1.0, 0.0, 0.0),
            10.0,
        ),
        (DVec3::new(20.0, 2.5, 2.5), DVec3::new(-1.0, 0.0, 0.0), 10.0),
        (
            DVec3::new(-5.0, -5.0, -5.0),
            DVec3::new(
                1.0 / 3.0_f64.sqrt(),
                1.0 / 3.0_f64.sqrt(),
                1.0 / 3.0_f64.sqrt(),
            ),
            20.0,
        ),
    ];

    for (origin, dir, max_t) in rays {
        let slab = RaySlab::new(origin, dir, max_t);
        for b in &boxes {
            let expected = b.intersect_ray(origin, dir, max_t).map(f64::to_bits);
            let actual = slab.intersect_bounds(b).map(f64::to_bits);
            assert_eq!(
                actual, expected,
                "RaySlab diverged from Aabb64::intersect_ray for origin={origin:?}, dir={dir:?}, max_t={max_t}, box={b:?}"
            );
        }
    }
}
