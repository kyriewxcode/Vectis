//! Pure-Rust 64-bit exact box spatial queries, missing-chunk completeness tracking,
//! EntityId deduplication, and stable `SpatialBackend` / `PhysicsWorld` trait boundaries
//! for future physics integration.

use std::collections::{BTreeMap, BTreeSet};

use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    ErrorCode, ProtocolError, SnapshotEntityRecord, SnapshotManifest, SpatialDependency,
    SpatialHit, SpatialQueryKind, SpatialQueryResult,
};

mod bvh;
#[cfg(test)]
mod m2_ray_tests;
#[cfg(test)]
mod m2_region_tests;
#[cfg(test)]
mod m2_tests;

pub const PRECISION_EXACT_BOX: &str = "exact_box";

/// Stable spatial query backend boundary (M1 exact box -> M2 BVH).
pub trait SpatialBackend {
    fn execute_query(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        query: &SpatialQueryKind,
    ) -> Result<SpatialQueryResult, ProtocolError>;
}

/// Reserved physics backend trait for the planned Jolt evaluation.
pub trait PhysicsWorld: SpatialBackend {
    fn step_fixed(&mut self, dt_seconds: f64);
}

/// Pure-Rust exact-box spatial index over a frozen snapshot's loaded chunks,
/// backed by a deterministic static f64 BVH built once in `from_snapshot`.
pub struct ExactBoxSpatialIndex {
    chunk_size: f64,
    all_world_chunks: BTreeSet<ChunkCoord>,
    resident_chunks: BTreeSet<ChunkCoord>,
    unresolved: Vec<SpatialDependency>,
    metric_rays: bool,
    /// Deduplicated entities sorted strictly ascending by persistent `EntityId`.
    entities: Vec<SnapshotEntityRecord>,
    /// Lookup from persistent `EntityId` to dense index in `entities`.
    entity_indices: BTreeMap<String, usize>,
    /// Shared static f64 BVH built once over `entities`.
    bvh: bvh::Bvh64,
}

/// The same deterministic f64 tree as spatial queries, for a frozen render set.
pub fn diagnostic_tree(
    entities: &[SnapshotEntityRecord],
    max_depth: usize,
) -> Vec<(usize, Aabb64)> {
    bvh::Bvh64::build(entities).debug_bounds(max_depth)
}

impl ExactBoxSpatialIndex {
    pub fn debug_bounds(&self, max_depth: usize) -> Vec<(usize, Aabb64)> {
        self.bvh.debug_bounds(max_depth)
    }
    pub fn from_snapshot(snapshot: &SnapshotManifest) -> Self {
        let mut dedup = BTreeMap::new();
        for e in &snapshot.entities {
            // Deduplicate by persistent EntityId (first occurrence wins).
            dedup
                .entry(e.entity_id.clone())
                .or_insert_with(|| e.clone());
        }
        let entities: Vec<SnapshotEntityRecord> = dedup.into_values().collect();
        let entity_indices: BTreeMap<String, usize> = entities
            .iter()
            .enumerate()
            .map(|(idx, e)| (e.entity_id.clone(), idx))
            .collect();
        let bvh = bvh::Bvh64::build(&entities);
        Self {
            chunk_size: snapshot.chunk_size,
            all_world_chunks: snapshot.all_world_chunks.iter().copied().collect(),
            resident_chunks: snapshot.resident_chunks.iter().copied().collect(),
            unresolved: snapshot
                .timings_ms
                .spatial_dependencies
                .clone()
                .unwrap_or_default(),
            metric_rays: snapshot.timings_ms.spatial_dependencies.is_some(),
            entities,
            entity_indices,
            bvh,
        }
    }

    pub fn hit_precision(&self, hit: &SpatialHit) -> &'static str {
        let mesh = |id: &str| {
            self.get_entity(id)
                .is_some_and(|e| e.asset.to_ascii_lowercase().ends_with(".gltf"))
        };
        if mesh(&hit.entity_a) || hit.entity_b.as_deref().is_some_and(mesh) {
            "aabb_candidate"
        } else {
            PRECISION_EXACT_BOX
        }
    }
    pub fn for_queries(snapshot: &SnapshotManifest) -> Self {
        let mut index = Self::from_snapshot(snapshot);
        index.metric_rays = true;
        index
    }
    fn get_entity(&self, entity_id: &str) -> Option<&SnapshotEntityRecord> {
        self.entity_indices
            .get(entity_id)
            .map(|&idx| &self.entities[idx])
    }

    fn collect_overlap_all_hits<C: bvh::TraversalCounter>(
        &self,
        region: Option<&Aabb64>,
        counter: &mut C,
    ) -> Vec<SpatialHit> {
        let pairs = self.bvh.overlap_all_pairs(&self.entities, region, counter);
        let mut hits = Vec::with_capacity(pairs.len());
        for (lo, hi, ov) in pairs {
            let a = &self.entities[lo];
            let b = &self.entities[hi];
            hits.push(SpatialHit {
                entity_a: a.entity_id.clone(),
                entity_b: Some(b.entity_id.clone()),
                overlap_extents: Some(ov),
                ray_distance: None,
                aabb_a: a.aabb,
                aabb_b: Some(b.aabb),
            });
        }
        hits
    }

    fn collect_region_hits<C: bvh::BoxQueryCounter>(
        &self,
        region: &Aabb64,
        counter: &mut C,
    ) -> Vec<SpatialHit> {
        let matches = self
            .bvh
            .query_aabb_overlaps(&self.entities, region, None, counter);
        let mut hits = Vec::with_capacity(matches.len());
        for (idx, ov) in matches {
            let e = &self.entities[idx];
            hits.push(SpatialHit {
                entity_a: e.entity_id.clone(),
                entity_b: None,
                overlap_extents: Some(ov),
                ray_distance: None,
                aabb_a: e.aabb,
                aabb_b: None,
            });
        }
        hits
    }

    fn collect_overlap_entity_hits<C: bvh::BoxQueryCounter>(
        &self,
        target_idx: usize,
        counter: &mut C,
    ) -> Vec<SpatialHit> {
        let target = &self.entities[target_idx];
        let matches =
            self.bvh
                .query_aabb_overlaps(&self.entities, &target.aabb, Some(target_idx), counter);
        let mut hits = Vec::with_capacity(matches.len());
        for (idx, ov) in matches {
            let other = &self.entities[idx];
            hits.push(SpatialHit {
                entity_a: target.entity_id.clone(),
                entity_b: Some(other.entity_id.clone()),
                overlap_extents: Some(ov),
                ray_distance: None,
                aabb_a: target.aabb,
                aabb_b: Some(other.aabb),
            });
        }
        hits
    }

    fn collect_raycast_hits<C: bvh::RayQueryCounter>(
        &self,
        origin: DVec3,
        dir: DVec3,
        max_distance: f64,
        counter: &mut C,
    ) -> Vec<SpatialHit> {
        let matches = self
            .bvh
            .query_ray(&self.entities, origin, dir, max_distance, counter);
        let mut hits = Vec::with_capacity(matches.len());
        for (idx, dist) in matches {
            let e = &self.entities[idx];
            hits.push(SpatialHit {
                entity_a: e.entity_id.clone(),
                entity_b: None,
                overlap_extents: None,
                ray_distance: Some(dist),
                aabb_a: e.aabb,
                aabb_b: None,
            });
        }
        hits
    }

    #[cfg(test)]
    pub(crate) fn execute_overlap_all_with_stats(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        region: Option<Aabb64>,
    ) -> Result<(SpatialQueryResult, bvh::OverlapTraversalStats), ProtocolError> {
        let query = SpatialQueryKind::OverlapAll { region };
        let required = self.required_chunks_for_query(&query);
        let missing_chunks = self.compute_missing_chunks(&required);
        let complete = missing_chunks.is_empty();
        let mut stats = bvh::OverlapTraversalStats::default();
        let hits = self.collect_overlap_all_hits(region.as_ref(), &mut stats);
        Ok((
            SpatialQueryResult {
                snapshot_id: snapshot_id.to_string(),
                world_revision: world_revision.to_string(),
                complete,
                missing_chunks,
                precision: PRECISION_EXACT_BOX.to_string(),
                hits,
            },
            stats,
        ))
    }

    #[cfg(test)]
    pub(crate) fn execute_region_with_stats(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        region: Aabb64,
    ) -> Result<(SpatialQueryResult, bvh::BoxQueryTraversalStats), ProtocolError> {
        let query = SpatialQueryKind::Region { region };
        let required = self.required_chunks_for_query(&query);
        let missing_chunks = self.compute_missing_chunks(&required);
        let complete = missing_chunks.is_empty();
        let mut stats = bvh::BoxQueryTraversalStats::default();
        let hits = self.collect_region_hits(&region, &mut stats);
        Ok((
            SpatialQueryResult {
                snapshot_id: snapshot_id.to_string(),
                world_revision: world_revision.to_string(),
                complete,
                missing_chunks,
                precision: PRECISION_EXACT_BOX.to_string(),
                hits,
            },
            stats,
        ))
    }

    #[cfg(test)]
    pub(crate) fn execute_overlap_entity_with_stats(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        entity_id: &str,
    ) -> Result<(SpatialQueryResult, bvh::BoxQueryTraversalStats), ProtocolError> {
        let query = SpatialQueryKind::OverlapEntity {
            entity_id: entity_id.to_string(),
        };
        let required = self.required_chunks_for_query(&query);
        let missing_chunks = self.compute_missing_chunks(&required);
        let complete = missing_chunks.is_empty();
        let mut stats = bvh::BoxQueryTraversalStats::default();

        let Some(target_idx) = self.entity_indices.get(entity_id).copied() else {
            if !complete {
                return Ok((
                    SpatialQueryResult {
                        snapshot_id: snapshot_id.to_string(),
                        world_revision: world_revision.to_string(),
                        complete: false,
                        missing_chunks,
                        precision: PRECISION_EXACT_BOX.to_string(),
                        hits: Vec::new(),
                    },
                    stats,
                ));
            }
            return Err(ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("entity '{entity_id}' not found in snapshot '{snapshot_id}'"),
            ));
        };

        let hits = self.collect_overlap_entity_hits(target_idx, &mut stats);
        Ok((
            SpatialQueryResult {
                snapshot_id: snapshot_id.to_string(),
                world_revision: world_revision.to_string(),
                complete,
                missing_chunks,
                precision: PRECISION_EXACT_BOX.to_string(),
                hits,
            },
            stats,
        ))
    }

    #[cfg(test)]
    pub(crate) fn execute_raycast_with_stats(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        origin: DVec3,
        direction: DVec3,
        max_distance: f64,
    ) -> Result<(SpatialQueryResult, bvh::RayQueryTraversalStats), ProtocolError> {
        let dir = validate_and_normalize_ray(direction, max_distance)?;
        let query = SpatialQueryKind::Raycast {
            origin,
            direction,
            max_distance,
        };
        let required = self.required_chunks_for_query(&query);
        let missing_chunks = self.compute_missing_chunks(&required);
        let complete = missing_chunks.is_empty();
        let mut stats = bvh::RayQueryTraversalStats::default();
        let hits = self.collect_raycast_hits(origin, dir, max_distance, &mut stats);
        Ok((
            SpatialQueryResult {
                snapshot_id: snapshot_id.to_string(),
                world_revision: world_revision.to_string(),
                complete,
                missing_chunks,
                precision: PRECISION_EXACT_BOX.to_string(),
                hits,
            },
            stats,
        ))
    }

    #[cfg(test)]
    pub(crate) fn bvh_max_depth(&self) -> usize {
        self.bvh.max_depth()
    }

    #[cfg(test)]
    pub(crate) fn bvh_node_count(&self) -> usize {
        self.bvh.node_count()
    }

    fn compute_missing_chunks(&self, required: &BTreeSet<ChunkCoord>) -> Vec<ChunkCoord> {
        required
            .iter()
            .filter(|c| !self.resident_chunks.contains(c))
            .copied()
            .collect()
    }

    fn query_coverage(&self, query: &SpatialQueryKind, ray: Option<DVec3>) -> BTreeSet<ChunkCoord> {
        let mut required = match (query, ray) {
            (
                SpatialQueryKind::Raycast {
                    origin,
                    max_distance,
                    ..
                },
                Some(dir),
            ) if self.metric_rays => {
                // A closed segment can hit a box exactly on either face. Test known
                // columns directly, including parallel axes and exact endpoints.
                self.all_world_chunks
                    .iter()
                    .copied()
                    .filter(|c| {
                        let p = c.origin(self.chunk_size);
                        let column = Aabb64 {
                            min: DVec3::new(p.x, f64::NEG_INFINITY, p.z),
                            max: DVec3::new(
                                p.x + self.chunk_size,
                                f64::INFINITY,
                                p.z + self.chunk_size,
                            ),
                        };
                        column.intersect_ray(*origin, dir, *max_distance).is_some()
                    })
                    .collect()
            }
            _ => self.required_chunks_for_query(query),
        };
        for dep in &self.unresolved {
            let intersects = match query {
                SpatialQueryKind::OverlapAll { region: None } => true,
                SpatialQueryKind::OverlapAll { region: Some(area) }
                | SpatialQueryKind::Region { region: area } => {
                    dep.aabb.overlap_extents(area).is_some()
                }
                SpatialQueryKind::OverlapEntity { entity_id } => self
                    .get_entity(entity_id)
                    .is_none_or(|e| dep.aabb.overlap_extents(&e.aabb).is_some()),
                SpatialQueryKind::Raycast {
                    origin,
                    max_distance,
                    ..
                } => ray.is_some_and(|dir| {
                    dep.aabb
                        .intersect_ray(*origin, dir, *max_distance)
                        .is_some()
                }),
            };
            if intersects {
                required.insert(dep.home_chunk);
            }
        }
        required
    }

    fn required_chunks_for_query(&self, query: &SpatialQueryKind) -> BTreeSet<ChunkCoord> {
        match query {
            SpatialQueryKind::OverlapAll { region: None } => self.all_world_chunks.clone(),
            SpatialQueryKind::OverlapAll {
                region: Some(region),
            }
            | SpatialQueryKind::Region { region } => self
                .all_world_chunks
                .iter()
                .copied()
                .filter(|c| region.covers_chunk(*c, self.chunk_size))
                .collect(),
            SpatialQueryKind::OverlapEntity { entity_id } => {
                if let Some(e) = self.get_entity(entity_id) {
                    let mut req: BTreeSet<ChunkCoord> =
                        e.intersected_chunks.iter().copied().collect();
                    // Include 1-chunk neighborhood present in world so cross-boundary neighbors
                    // that aren't loaded yet are faithfully reported as missing.
                    for c in &e.intersected_chunks {
                        for dz in -1..=1 {
                            for dx in -1..=1 {
                                let n =
                                    ChunkCoord::new(c.x.saturating_add(dx), c.z.saturating_add(dz));
                                if self.all_world_chunks.contains(&n) {
                                    req.insert(n);
                                }
                            }
                        }
                    }
                    req
                } else {
                    self.all_world_chunks.clone()
                }
            }
            SpatialQueryKind::Raycast {
                origin,
                direction,
                max_distance,
            } => {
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
                ray_aabb
                    .intersected_chunks(self.chunk_size)
                    .into_iter()
                    .filter(|c| self.all_world_chunks.contains(c))
                    .collect()
            }
        }
    }
}

fn metric_direction(
    origin: DVec3,
    direction: DVec3,
    max_distance: f64,
) -> Result<DVec3, ProtocolError> {
    let scale = direction
        .x
        .abs()
        .max(direction.y.abs())
        .max(direction.z.abs());
    if ![
        direction.x,
        direction.y,
        direction.z,
        origin.x,
        origin.y,
        origin.z,
        max_distance,
    ]
    .into_iter()
    .all(f64::is_finite)
        || scale == 0.0
        || max_distance <= 0.0
    {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "raycast requires a finite origin, finite non-zero direction and finite positive distance",
        ));
    }
    let d = DVec3::new(
        direction.x / scale,
        direction.y / scale,
        direction.z / scale,
    );
    let length = (d.x * d.x + d.y * d.y + d.z * d.z).sqrt();
    Ok(DVec3::new(d.x / length, d.y / length, d.z / length))
}

fn validate_and_normalize_ray(direction: DVec3, max_distance: f64) -> Result<DVec3, ProtocolError> {
    let len =
        (direction.x * direction.x + direction.y * direction.y + direction.z * direction.z).sqrt();
    if !len.is_finite() || len < 1e-12 || max_distance <= 0.0 {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "raycast direction must be non-zero and max_distance > 0",
        ));
    }
    Ok(DVec3::new(
        direction.x / len,
        direction.y / len,
        direction.z / len,
    ))
}

impl SpatialBackend for ExactBoxSpatialIndex {
    fn execute_query(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        query: &SpatialQueryKind,
    ) -> Result<SpatialQueryResult, ProtocolError> {
        let normalized_ray_dir = if let SpatialQueryKind::Raycast {
            origin,
            direction,
            max_distance,
        } = query
        {
            // Old low-level indexes retain their raw-direction coverage convention.
            // Published snapshots and the snapshot API use world-space distances.
            Some(if self.metric_rays {
                metric_direction(*origin, *direction, *max_distance)?
            } else {
                validate_and_normalize_ray(*direction, *max_distance)?
            })
        } else {
            None
        };

        let required = self.query_coverage(query, normalized_ray_dir);
        let missing_chunks = self.compute_missing_chunks(&required);
        let complete = missing_chunks.is_empty();

        let mut hits = Vec::new();

        match query {
            SpatialQueryKind::OverlapAll { region } => {
                let mut counter = bvh::NoopCounter;
                hits = self.collect_overlap_all_hits(region.as_ref(), &mut counter);
            }
            SpatialQueryKind::OverlapEntity { entity_id } => {
                let Some(target_idx) = self.entity_indices.get(entity_id).copied() else {
                    if !complete {
                        return Ok(SpatialQueryResult {
                            snapshot_id: snapshot_id.to_string(),
                            world_revision: world_revision.to_string(),
                            complete: false,
                            missing_chunks,
                            precision: PRECISION_EXACT_BOX.to_string(),
                            hits,
                        });
                    }
                    return Err(ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        format!("entity '{entity_id}' not found in snapshot '{snapshot_id}'"),
                    ));
                };

                let mut counter = bvh::NoopCounter;
                hits = self.collect_overlap_entity_hits(target_idx, &mut counter);
            }
            SpatialQueryKind::Region { region } => {
                let mut counter = bvh::NoopCounter;
                hits = self.collect_region_hits(region, &mut counter);
            }
            SpatialQueryKind::Raycast {
                origin,
                max_distance,
                ..
            } => {
                let dir = normalized_ray_dir.expect("raycast direction validated above");
                let mut counter = bvh::NoopCounter;
                hits = self.collect_raycast_hits(*origin, dir, *max_distance, &mut counter);
            }
        }

        Ok(SpatialQueryResult {
            snapshot_id: snapshot_id.to_string(),
            world_revision: world_revision.to_string(),
            complete,
            missing_chunks,
            precision: if hits
                .iter()
                .any(|h| self.hit_precision(h) == "aabb_candidate")
            {
                "aabb_candidate".into()
            } else {
                PRECISION_EXACT_BOX.into()
            },
            hits,
        })
    }
}

/// Convenience entrypoint to execute a spatial query against a published `SnapshotManifest`.
pub fn run_spatial_query(
    snapshot: &SnapshotManifest,
    query: &SpatialQueryKind,
) -> Result<SpatialQueryResult, ProtocolError> {
    let index = ExactBoxSpatialIndex::for_queries(snapshot);
    index.execute_query(&snapshot.snapshot_id, &snapshot.world_revision, query)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use vectis_protocol::{RunMode, SessionTimingsMs};

    #[test]
    fn m5_completeness_boundary() {
        let origin = DVec3::new(254., 1., 128.);
        let mut index = ExactBoxSpatialIndex {
            chunk_size: 256.,
            all_world_chunks: BTreeSet::from([ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]),
            resident_chunks: BTreeSet::from([ChunkCoord::new(0, 0)]),
            unresolved: Vec::new(),
            metric_rays: true,
            entities: Vec::new(),
            entity_indices: BTreeMap::new(),
            bvh: bvh::Bvh64::build(&[]),
        };
        for dx in [1e-250, 0.1, 1., 10., 1e250] {
            for (distance, complete) in [(1.999, true), (2., false), (3., false)] {
                let query = SpatialQueryKind::Raycast {
                    origin,
                    direction: DVec3::new(dx, 0., 0.),
                    max_distance: distance,
                };
                let res = index.execute_query("snap", "world", &query).unwrap();
                assert_eq!(res.complete, complete);
                if !complete {
                    assert_eq!(res.missing_chunks, [ChunkCoord::new(1, 0)]);
                }
            }
        }
        index.resident_chunks.insert(ChunkCoord::new(1, 0));
        assert!(index
            .execute_query(
                "snap",
                "world",
                &SpatialQueryKind::Raycast {
                    origin,
                    direction: DVec3::ZERO,
                    max_distance: 10.
                }
            )
            .is_err());
    }

    fn make_entity(id: &str, x: f64, y: f64, ey: f64) -> SnapshotEntityRecord {
        let pos = DVec3::new(x, y, 128.0);
        let ext = DVec3::new(1.0, ey, 1.0);
        let aabb = Aabb64::from_center_half_extents(pos, ext);
        let home = ChunkCoord::from_world_pos(pos, 256.0);
        SnapshotEntityRecord {
            entity_id: id.to_string(),
            home_chunk: home,
            intersected_chunks: aabb.intersected_chunks(256.0),
            asset: "builtin:box".to_string(),
            mesh_hash: "boxhash".to_string(),
            position: pos,
            half_extents: ext,
            color: [1.0, 0.5, 0.2],
            aabb,
        }
    }

    #[test]
    fn missing_chunk_reports_complete_false_with_exact_missing_chunk_id() {
        let snap = SnapshotManifest {
            snapshot_id: "snap-1".to_string(),
            world_revision: "rev-1".to_string(),
            run_id: "run-1".to_string(),
            mode: RunMode::Replay,
            seed: 42,
            tick: 300,
            logic_hash: "abc".to_string(),
            build_dir: PathBuf::from("build"),
            chunk_size: 256.0,
            all_world_chunks: vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)],
            resident_chunks: vec![ChunkCoord::new(0, 0)],
            sun_angle_deg: [35.0, 55.0],
            entities: vec![make_entity("building_a", 252.0, 6.0, 6.0)],
            views: Vec::new(),
            adapter: None,
            dxc: None,
            debug_layer_messages: Vec::new(),
            timings_ms: SessionTimingsMs::default(),
        };

        let res = run_spatial_query(&snap, &SpatialQueryKind::OverlapAll { region: None })
            .expect("query succeeds with incomplete flag");
        assert!(!res.complete);
        assert_eq!(res.missing_chunks, vec![ChunkCoord::new(1, 0)]);
        assert_eq!(res.precision, "exact_box");
    }

    #[test]
    fn exact_box_overlap_reports_half_meter_on_x() {
        let snap = SnapshotManifest {
            snapshot_id: "snap-2".to_string(),
            world_revision: "rev-2".to_string(),
            run_id: "run-2".to_string(),
            mode: RunMode::Replay,
            seed: 42,
            tick: 300,
            logic_hash: "def".to_string(),
            build_dir: PathBuf::from("build"),
            chunk_size: 256.0,
            all_world_chunks: vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)],
            resident_chunks: vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)],
            sun_angle_deg: [35.0, 55.0],
            entities: vec![
                make_entity("building_a", 260.0, 6.0, 6.0),
                make_entity("building_b", 261.5, 4.0, 4.0),
            ],
            views: Vec::new(),
            adapter: None,
            dxc: None,
            debug_layer_messages: Vec::new(),
            timings_ms: SessionTimingsMs::default(),
        };

        let res = run_spatial_query(&snap, &SpatialQueryKind::OverlapAll { region: None })
            .expect("overlap query");
        assert!(res.complete);
        assert!(res.missing_chunks.is_empty());
        assert_eq!(res.hits.len(), 1);
        let ov = res.hits[0].overlap_extents.unwrap();
        assert!((ov.x - 0.5).abs() < 1e-12);
    }
}
