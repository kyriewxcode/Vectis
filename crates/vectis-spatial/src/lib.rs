//! Pure-Rust 64-bit exact box spatial queries, missing-chunk completeness tracking,
//! EntityId deduplication, and stable `SpatialBackend` / `PhysicsWorld` trait boundaries
//! for V0.2 Jolt Physics integration.

use std::collections::{BTreeMap, BTreeSet};

use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    ErrorCode, ProtocolError, SnapshotEntityRecord, SnapshotManifest, SpatialHit, SpatialQueryKind,
    SpatialQueryResult,
};

pub const PRECISION_EXACT_BOX: &str = "exact_box";

/// Stable spatial query backend boundary (M1 exact box -> M2 BVH -> V0.2 Jolt).
pub trait SpatialBackend {
    fn execute_query(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        query: &SpatialQueryKind,
    ) -> Result<SpatialQueryResult, ProtocolError>;
}

/// Reserved V0.2 physics backend trait (`vectis-physics-jolt` will implement this).
pub trait PhysicsWorld: SpatialBackend {
    fn step_fixed(&mut self, dt_seconds: f64);
}

/// Pure-Rust M1 exact-box spatial index over a frozen snapshot's loaded chunks.
pub struct ExactBoxSpatialIndex {
    chunk_size: f64,
    all_world_chunks: BTreeSet<ChunkCoord>,
    resident_chunks: BTreeSet<ChunkCoord>,
    /// Deduplicated entities by persistent `EntityId`.
    entities: BTreeMap<String, SnapshotEntityRecord>,
}

impl ExactBoxSpatialIndex {
    pub fn from_snapshot(snapshot: &SnapshotManifest) -> Self {
        let mut entities = BTreeMap::new();
        for e in &snapshot.entities {
            // Deduplicate by persistent EntityId.
            entities
                .entry(e.entity_id.clone())
                .or_insert_with(|| e.clone());
        }
        Self {
            chunk_size: snapshot.chunk_size,
            all_world_chunks: snapshot.all_world_chunks.iter().copied().collect(),
            resident_chunks: snapshot.resident_chunks.iter().copied().collect(),
            entities,
        }
    }

    fn compute_missing_chunks(&self, required: &BTreeSet<ChunkCoord>) -> Vec<ChunkCoord> {
        required
            .iter()
            .filter(|c| !self.resident_chunks.contains(c))
            .copied()
            .collect()
    }

    fn required_chunks_for_query(&self, query: &SpatialQueryKind) -> BTreeSet<ChunkCoord> {
        match query {
            SpatialQueryKind::OverlapAll { region: None } => self.all_world_chunks.clone(),
            SpatialQueryKind::OverlapAll {
                region: Some(region),
            }
            | SpatialQueryKind::Region { region } => region
                .intersected_chunks(self.chunk_size)
                .into_iter()
                .filter(|c| self.all_world_chunks.contains(c))
                .collect(),
            SpatialQueryKind::OverlapEntity { entity_id } => {
                if let Some(e) = self.entities.get(entity_id) {
                    let mut req: BTreeSet<ChunkCoord> =
                        e.intersected_chunks.iter().copied().collect();
                    // Include 1-chunk neighborhood present in world so cross-boundary neighbors
                    // that aren't loaded yet are faithfully reported as missing.
                    for c in &e.intersected_chunks {
                        for dz in -1..=1 {
                            for dx in -1..=1 {
                                let n = ChunkCoord::new(c.x + dx, c.z + dz);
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

impl SpatialBackend for ExactBoxSpatialIndex {
    fn execute_query(
        &self,
        snapshot_id: &str,
        world_revision: &str,
        query: &SpatialQueryKind,
    ) -> Result<SpatialQueryResult, ProtocolError> {
        let required = self.required_chunks_for_query(query);
        let missing_chunks = self.compute_missing_chunks(&required);
        let complete = missing_chunks.is_empty();

        let mut hits = Vec::new();

        match query {
            SpatialQueryKind::OverlapAll { region } => {
                let candidates: Vec<&SnapshotEntityRecord> = self
                    .entities
                    .values()
                    .filter(|e| match region {
                        Some(r) => e.aabb.overlap_extents(r).is_some(),
                        None => true,
                    })
                    .collect();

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
            }
            SpatialQueryKind::OverlapEntity { entity_id } => {
                let Some(target) = self.entities.get(entity_id) else {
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

                for other in self.entities.values() {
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
            }
            SpatialQueryKind::Region { region } => {
                for e in self.entities.values() {
                    if let Some(ov) = e.aabb.overlap_extents(region) {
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
            }
            SpatialQueryKind::Raycast {
                origin,
                direction,
                max_distance,
            } => {
                let len = (direction.x * direction.x
                    + direction.y * direction.y
                    + direction.z * direction.z)
                    .sqrt();
                if !len.is_finite() || len < 1e-12 || *max_distance <= 0.0 {
                    return Err(ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        "raycast direction must be non-zero and max_distance > 0",
                    ));
                }
                let dir = DVec3::new(direction.x / len, direction.y / len, direction.z / len);
                for e in self.entities.values() {
                    if let Some(dist) = e.aabb.intersect_ray(*origin, dir, *max_distance) {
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
            }
        }

        Ok(SpatialQueryResult {
            snapshot_id: snapshot_id.to_string(),
            world_revision: world_revision.to_string(),
            complete,
            missing_chunks,
            precision: PRECISION_EXACT_BOX.to_string(),
            hits,
        })
    }
}

/// Convenience entrypoint to execute a spatial query against a published `SnapshotManifest`.
pub fn run_spatial_query(
    snapshot: &SnapshotManifest,
    query: &SpatialQueryKind,
) -> Result<SpatialQueryResult, ProtocolError> {
    let index = ExactBoxSpatialIndex::from_snapshot(snapshot);
    index.execute_query(&snapshot.snapshot_id, &snapshot.world_revision, query)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use vectis_protocol::{RunMode, SessionTimingsMs};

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
