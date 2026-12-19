//! Black-box BVH regression checks. Only the public spatial API is exercised.
use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    ErrorCode, RunMode, SessionTimingsMs, SnapshotEntityRecord as Entity,
    SnapshotManifest as Snapshot, SpatialHit, SpatialQueryKind as Query,
};
use vectis_spatial::{run_spatial_query, ExactBoxSpatialIndex, SpatialBackend};

const EAST: ChunkCoord = ChunkCoord::new(1, 0);
const FAR: ChunkCoord = ChunkCoord::new(-4, -4);

fn v(x: f64, y: f64, z: f64) -> DVec3 {
    DVec3::new(x, y, z)
}

fn entity(id: &str, position: DVec3, half_extents: DVec3) -> Entity {
    let aabb = Aabb64::from_center_half_extents(position, half_extents);
    Entity {
        entity_id: id.into(),
        home_chunk: ChunkCoord::from_world_pos(position, 256.0),
        intersected_chunks: aabb.intersected_chunks(256.0),
        asset: "builtin:box".into(),
        mesh_hash: "box".into(),
        position,
        half_extents,
        color: [0.3, 0.5, 0.8],
        aabb,
    }
}

fn city() -> Snapshot {
    let mut chunks = Vec::new();
    let mut entities = Vec::new();
    for x in -4..4 {
        for z in -4..4 {
            chunks.push(ChunkCoord::new(x, z));
            for i in 0..6 {
                let px = f64::from(x) * 256.0 + 32.0 + f64::from(i % 3) * 88.0;
                let pz = f64::from(z) * 256.0 + 32.0 + f64::from(i / 3) * 160.0;
                let ext = v(3.0, 6.0 + f64::from(i), 4.0);
                let id = format!("{x}/{z}/{i}");
                entities.push(entity(&id, v(px, 6.0, pz), ext));
                entities.push(entity(&format!("{id}b"), v(px + 5.5, 8.0, pz), ext));
            }
        }
    }
    // At x=256, left and right touch. The bridge overlaps both. Equal bounds
    // test distance ties, and the tiny x penetration must survive f64 indexing.
    let unit = v(1.0, 1.0, 1.0);
    for (id, p) in [
        ("left", v(255.0, 3.0, 128.0)),
        ("right", v(257.0, 3.0, 128.0)),
        ("twin", v(257.0, 3.0, 128.0)),
        ("bridge", v(255.5, 3.0, 128.0)),
        ("top", v(257.0, 5.0, 128.0)),
        ("edge", v(257.0, 5.0, 130.0)),
        ("tiny", v(259.0 - 1e-9, 3.0, 128.0)),
    ] {
        entities.push(entity(id, p, unit));
    }
    entities.push(entity("span", v(-20.0, 3.0, 128.0), v(300.0, 0.5, 0.5)));
    entities.push(
        entities
            .iter()
            .find(|e| e.entity_id == "bridge")
            .unwrap()
            .clone(),
    );
    Snapshot {
        snapshot_id: "m2-city".into(),
        world_revision: "m2-revision".into(),
        run_id: "m2-run".into(),
        mode: RunMode::Replay,
        seed: 42,
        tick: 1000,
        logic_hash: "fixture".into(),
        build_dir: "unused".into(),
        chunk_size: 256.0,
        resident_chunks: chunks.clone(),
        all_world_chunks: chunks,
        sun_angle_deg: [35.0, 55.0],
        entities,
        views: vec![],
        adapter: None,
        dxc: None,
        debug_layer_messages: vec![],
        timings_ms: SessionTimingsMs::default(),
    }
}

fn partial(mut s: Snapshot) -> Snapshot {
    s.resident_chunks.retain(|c| *c != EAST && *c != FAR);
    s.entities
        .retain(|e| s.resident_chunks.contains(&e.home_chunk));
    s
}

// Independent strict overlap and unnormalized ray parameter reference math.
fn overlap(a: Aabb64, b: Aabb64) -> Option<DVec3> {
    let x = a.max.x.min(b.max.x) - a.min.x.max(b.min.x);
    let y = a.max.y.min(b.max.y) - a.min.y.max(b.min.y);
    let z = a.max.z.min(b.max.z) - a.min.z.max(b.min.z);
    (x > 0.0 && y > 0.0 && z > 0.0).then_some(v(x, y, z))
}

fn distance(b: Aabb64, o: DVec3, d: DVec3, limit: f64) -> Option<f64> {
    let mut near = 0.0_f64;
    let mut far = f64::INFINITY;
    for (start, delta, low, high) in [
        (o.x, d.x, b.min.x, b.max.x),
        (o.y, d.y, b.min.y, b.max.y),
        (o.z, d.z, b.min.z, b.max.z),
    ] {
        if delta == 0.0 {
            if !(low..=high).contains(&start) {
                return None;
            }
        } else {
            let a = (low - start) / delta;
            let b = (high - start) / delta;
            near = near.max(a.min(b));
            far = far.min(a.max(b));
        }
    }
    let meters = near * d.x.hypot(d.y).hypot(d.z);
    (near <= far && meters <= limit).then_some(meters)
}

fn reference(s: &Snapshot, query: &Query) -> Vec<SpatialHit> {
    let mut rows: Vec<_> = s.entities.iter().collect();
    rows.sort_by_key(|e| &e.entity_id);
    rows.dedup_by_key(|e| &e.entity_id);
    let mut hits = vec![];
    let mut record = |a: &Entity, b: Option<&Entity>, ext, ray| {
        hits.push(SpatialHit {
            entity_a: a.entity_id.clone(),
            entity_b: b.map(|e| e.entity_id.clone()),
            overlap_extents: ext,
            ray_distance: ray,
            aabb_a: a.aabb,
            aabb_b: b.map(|e| e.aabb),
        });
    };
    match query {
        Query::OverlapAll { region } => {
            if let Some(r) = region {
                rows.retain(|e| overlap(e.aabb, *r).is_some());
            }
            for (i, a) in rows.iter().enumerate() {
                for b in &rows[i + 1..] {
                    if let Some(ext) = overlap(a.aabb, b.aabb) {
                        record(a, Some(b), Some(ext), None);
                    }
                }
            }
        }
        Query::Region { region } => {
            for a in rows {
                if let Some(ext) = overlap(a.aabb, *region) {
                    record(a, None, Some(ext), None);
                }
            }
        }
        Query::OverlapEntity { entity_id } => {
            if let Some(a) = rows.iter().find(|e| e.entity_id == *entity_id) {
                for b in &rows {
                    if a.entity_id != b.entity_id {
                        if let Some(ext) = overlap(a.aabb, b.aabb) {
                            record(a, Some(b), Some(ext), None);
                        }
                    }
                }
            }
        }
        Query::Raycast {
            origin,
            direction,
            max_distance,
        } => {
            for a in rows {
                if let Some(t) = distance(a.aabb, *origin, *direction, *max_distance) {
                    record(a, None, None, Some(t));
                }
            }
            // Stable sorting preserves entity ID order at equal distances.
            hits.sort_by(|a, b| a.ray_distance.unwrap().total_cmp(&b.ray_distance.unwrap()));
        }
    }
    hits
}

fn check(s: &Snapshot, q: Query, missing: &[ChunkCoord]) {
    let expected = reference(s, &q);
    let actual = run_spatial_query(s, &q).unwrap();
    assert_eq!(actual.snapshot_id, s.snapshot_id);
    assert_eq!(actual.world_revision, s.world_revision);
    assert_eq!(actual.precision, "exact_box");
    assert_eq!(actual.complete, missing.is_empty(), "{q:?}");
    assert_eq!(actual.missing_chunks, missing, "{q:?}");
    assert_eq!(actual.hits.len(), expected.len(), "{q:?}");
    for (hit, mut want) in actual.hits.iter().zip(expected) {
        if let Some(t) = want.ray_distance {
            assert!(
                (hit.ray_distance.unwrap() - t).abs() <= 1e-10,
                "{q:?}: {hit:?}"
            );
            want.ray_distance = hit.ray_distance;
        }
        assert_eq!(hit, &want, "{q:?}");
    }
    // Independently construct the public reusable backend from a seeded permutation.
    let mut shuffled = s.clone();
    let mut state = s.seed;
    for i in (1..shuffled.entities.len()).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        shuffled.entities.swap(i, (state >> 32) as usize % (i + 1));
    }
    let index = ExactBoxSpatialIndex::from_snapshot(&shuffled);
    for _ in 0..2 {
        let again = index
            .execute_query(&s.snapshot_id, &s.world_revision, &q)
            .unwrap();
        assert_eq!(again, actual, "unstable result for {q:?}");
    }
}

fn window(x0: f64, x1: f64) -> Aabb64 {
    Aabb64 {
        min: v(x0, 2.0, 127.0),
        max: v(x1, 4.0, 129.0),
    }
}

#[test]
fn m2_overlap_all() {
    let s = city();
    let query = |region| Query::OverlapAll { region };
    check(&s, query(None), &[]);
    check(&s, query(Some(window(255.75, 256.25))), &[]);
    check(&s, query(Some(window(256.0, 258.0))), &[]);
    let mut p = partial(s);
    check(&p, query(None), &[FAR, EAST]);
    check(&p, query(Some(window(255.0, 257.0))), &[EAST]);
    check(&p, query(Some(window(255.0, 256.0))), &[]);
    p.entities.clear();
    check(&p, query(None), &[FAR, EAST]);
}

#[test]
fn m2_region_entity() {
    let s = city();
    let target = |id: &str| Query::OverlapEntity {
        entity_id: id.into(),
    };
    let region = |r| Query::Region { region: r };
    for id in ["bridge", "right", "span", "tiny", "-4/-4/0"] {
        check(&s, target(id), &[]);
    }
    check(&s, region(window(256.0, 258.0)), &[]);
    check(&s, region(window(300.0, 301.0)), &[]);
    check(
        &s,
        region(Aabb64 {
            min: v(-1024.0, -10.0, -1024.0),
            max: v(0.0, 30.0, 0.0),
        }),
        &[],
    );
    assert_eq!(
        run_spatial_query(&s, &target("absent")).unwrap_err().code,
        ErrorCode::InvalidArgument
    );
    let p = partial(s);
    check(&p, target("bridge"), &[EAST]);
    check(&p, target("right"), &[FAR, EAST]);
    check(&p, target("3/3/0"), &[]);
    check(&p, region(window(255.0, 256.0)), &[]);
    check(&p, region(window(255.0, 257.0)), &[EAST]);
}

#[test]
fn m2_raycast() {
    let s = city();
    let ray = |origin, direction, max_distance| Query::Raycast {
        origin,
        direction,
        max_distance,
    };
    let start = v(245.0, 3.0, 128.0);
    let x = v(1.0, 0.0, 0.0);
    // The two boxes beginning at x=256 are hit exactly at max_distance=11.
    for distance in [10.999, 11.0, 25.0] {
        check(&s, ray(start, x, distance), &[]);
    }
    for scale in [0.125, 10.0] {
        check(&s, ray(start, v(scale, 0.0, 0.0), 25.0), &[]);
    }
    for (origin, direction) in [
        (v(270.0, 4.0, 129.0), v(-1.0, 0.0, 0.0)),
        (v(257.0, 20.0, 128.0), v(0.0, -2.0, 0.0)),
        (v(257.0, 3.0, 128.0), v(0.0, 0.0, -1.0)),
        (v(-1024.0, 6.0, -1024.0), v(1.0, 0.0, 1.0)),
        (v(-1024.0, 6.0, 32.0), x),
        (v(-1024.0, 200.0, 32.0), x),
    ] {
        check(&s, ray(origin, direction, 3000.0), &[]);
    }
    for invalid in [ray(start, DVec3::ZERO, 1.0), ray(start, x, 0.0)] {
        assert_eq!(
            run_spatial_query(&s, &invalid).unwrap_err().code,
            ErrorCode::InvalidArgument
        );
    }
    // Partial-residency checks use unit rays ending strictly inside a chunk.
    let p = partial(s);
    check(&p, ray(start, x, 10.0), &[]);
    check(&p, ray(start, x, 25.0), &[EAST]);
}
