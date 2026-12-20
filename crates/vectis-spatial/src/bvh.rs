//! Deterministic 64-bit static BVH over deduplicated snapshot entities.
//!
//! Built once per `ExactBoxSpatialIndex` in `from_snapshot` and shared across queries.

use std::cmp::Ordering;

use vectis_math::{Aabb64, DVec3, Obb64, Quat, RayObbHit};
use vectis_protocol::SnapshotEntityRecord;

/// Maximum number of entities stored directly in a BVH leaf.
const MAX_LEAF_SIZE: usize = 4;

/// Number of spatial bins per axis for binned SAH partitioning.
const SAH_BINS: usize = 12;

/// Maximum depth before falling back to balanced object-median splits so
/// adversarial distributions (e.g. exponential spacing) remain bounded in height.
const MAX_SAH_DEPTH: usize = 64;

/// Zero-overhead traversal statistics hook.
///
/// Production code monomorphizes against [`NoopCounter`], eliminating all counting
/// overhead from release and debug runtime paths.
pub(crate) trait TraversalCounter {
    fn on_self_node(&mut self);
    fn on_node_pair(&mut self);
    fn on_exact_pair_test(&mut self);
}

#[derive(Default)]
pub(crate) struct NoopCounter;

impl TraversalCounter for NoopCounter {
    #[inline(always)]
    fn on_self_node(&mut self) {}

    #[inline(always)]
    fn on_node_pair(&mut self) {}

    #[inline(always)]
    fn on_exact_pair_test(&mut self) {}
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OverlapTraversalStats {
    pub self_node_visits: usize,
    pub node_pair_tests: usize,
    pub exact_pair_tests: usize,
}

#[cfg(test)]
impl TraversalCounter for OverlapTraversalStats {
    #[inline]
    fn on_self_node(&mut self) {
        self.self_node_visits += 1;
    }

    #[inline]
    fn on_node_pair(&mut self) {
        self.node_pair_tests += 1;
    }

    #[inline]
    fn on_exact_pair_test(&mut self) {
        self.exact_pair_tests += 1;
    }
}

/// Zero-overhead traversal statistics hook for single-box BVH queries
/// (`Region` and `OverlapEntity`).
///
/// Production code monomorphizes against [`NoopCounter`], eliminating all counting
/// overhead from release and debug runtime paths.
pub(crate) trait BoxQueryCounter {
    fn on_node_visit(&mut self);
    fn on_node_pruned(&mut self);
    fn on_leaf_visit(&mut self);
    fn on_exact_entity_test(&mut self);
}

impl BoxQueryCounter for NoopCounter {
    #[inline(always)]
    fn on_node_visit(&mut self) {}

    #[inline(always)]
    fn on_node_pruned(&mut self) {}

    #[inline(always)]
    fn on_leaf_visit(&mut self) {}

    #[inline(always)]
    fn on_exact_entity_test(&mut self) {}
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct BoxQueryTraversalStats {
    pub node_visits: usize,
    pub nodes_pruned: usize,
    pub leaf_visits: usize,
    pub exact_entity_tests: usize,
}

#[cfg(test)]
impl BoxQueryCounter for BoxQueryTraversalStats {
    #[inline]
    fn on_node_visit(&mut self) {
        self.node_visits += 1;
    }

    #[inline]
    fn on_node_pruned(&mut self) {
        self.nodes_pruned += 1;
    }

    #[inline]
    fn on_leaf_visit(&mut self) {
        self.leaf_visits += 1;
    }

    #[inline]
    fn on_exact_entity_test(&mut self) {
        self.exact_entity_tests += 1;
    }
}

/// Zero-overhead traversal statistics hook for BVH raycast queries (`Raycast`).
///
/// Production code monomorphizes against [`NoopCounter`], eliminating all counting
/// overhead from release and debug runtime paths.
pub(crate) trait RayQueryCounter {
    fn on_node_visit(&mut self);
    fn on_node_pruned(&mut self);
    fn on_leaf_visit(&mut self);
    fn on_exact_entity_test(&mut self);
}

impl RayQueryCounter for NoopCounter {
    #[inline(always)]
    fn on_node_visit(&mut self) {}

    #[inline(always)]
    fn on_node_pruned(&mut self) {}

    #[inline(always)]
    fn on_leaf_visit(&mut self) {}

    #[inline(always)]
    fn on_exact_entity_test(&mut self) {}
}

#[cfg(test)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RayQueryTraversalStats {
    pub node_visits: usize,
    pub nodes_pruned: usize,
    pub leaf_visits: usize,
    pub exact_entity_tests: usize,
}

#[cfg(test)]
impl RayQueryCounter for RayQueryTraversalStats {
    #[inline]
    fn on_node_visit(&mut self) {
        self.node_visits += 1;
    }

    #[inline]
    fn on_node_pruned(&mut self) {
        self.nodes_pruned += 1;
    }

    #[inline]
    fn on_leaf_visit(&mut self) {
        self.leaf_visits += 1;
    }

    #[inline]
    fn on_exact_entity_test(&mut self) {
        self.exact_entity_tests += 1;
    }
}

/// Precomputed ray slab parameters matching [`Aabb64::intersect_ray`] arithmetic
/// and its `|d| < 1e-12` parallel-axis threshold bit-for-bit.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RaySlab {
    origin: DVec3,
    dir: DVec3,
    max_t: f64,
    inv_dir: [Option<f64>; 3],
}

impl RaySlab {
    #[inline]
    pub(crate) fn new(origin: DVec3, dir: DVec3, max_t: f64) -> Self {
        let inv_axis = |d: f64| {
            if d.abs() < 1e-12 {
                None
            } else {
                Some(1.0 / d)
            }
        };
        Self {
            origin,
            dir,
            max_t,
            inv_dir: [inv_axis(dir.x), inv_axis(dir.y), inv_axis(dir.z)],
        }
    }

    /// Conservative ray-vs-AABB slab test identical in operations and parallel-axis
    /// handling to [`Aabb64::intersect_ray`].
    #[inline]
    pub(crate) fn intersect_bounds(&self, bounds: &Aabb64) -> Option<f64> {
        let mut tmin = 0.0_f64;
        let mut tmax = self.max_t;

        let axes = [
            (self.origin.x, self.inv_dir[0], bounds.min.x, bounds.max.x),
            (self.origin.y, self.inv_dir[1], bounds.min.y, bounds.max.y),
            (self.origin.z, self.inv_dir[2], bounds.min.z, bounds.max.z),
        ];

        for (o, inv_d_opt, bmin, bmax) in axes {
            match inv_d_opt {
                None => {
                    if o < bmin || o > bmax {
                        return None;
                    }
                }
                Some(inv_d) => {
                    let mut t1 = (bmin - o) * inv_d;
                    let mut t2 = (bmax - o) * inv_d;
                    if t1 > t2 {
                        std::mem::swap(&mut t1, &mut t2);
                    }
                    tmin = tmin.max(t1);
                    tmax = tmax.min(t2);
                    if tmin > tmax {
                        return None;
                    }
                }
            }
        }
        Some(tmin)
    }
}

#[derive(Debug, Clone, Copy)]
enum BvhNodeKind {
    Leaf { first: usize, count: usize },
    Internal { left: usize, right: usize },
}

#[derive(Debug, Clone, Copy)]
struct BvhNode {
    bounds: Aabb64,
    kind: BvhNodeKind,
}

/// Static deterministic f64 BVH indexing into an entity slice sorted by persistent `EntityId`.
#[derive(Debug, Clone)]
pub(crate) struct Bvh64 {
    nodes: Vec<BvhNode>,
    /// Permutation of `0..entities.len()` partitioned contiguously by leaf ranges.
    entity_order: Vec<usize>,
}

#[derive(Clone, Copy)]
struct SahBin {
    bounds: Option<Aabb64>,
    count: usize,
}

impl SahBin {
    const EMPTY: Self = Self {
        bounds: None,
        count: 0,
    };

    #[inline]
    fn add(&mut self, aabb: Aabb64) {
        self.bounds = Some(match self.bounds {
            Some(existing) => union_aabb(existing, aabb),
            None => aabb,
        });
        self.count += 1;
    }
}

#[derive(Clone, Copy)]
struct SahSplit {
    axis: usize,
    split_bin: usize,
    c_min: f64,
    extent: f64,
}

enum TraversalTask {
    SelfNode(usize),
    Pair(usize, usize),
}

impl Bvh64 {
    pub(crate) fn debug_bounds(&self, max_depth: usize) -> Vec<(usize, Aabb64)> {
        let mut out = Vec::new();
        if self.nodes.is_empty() {
            return out;
        }
        let mut stack = vec![(0usize, 0usize)];
        while let Some((index, depth)) = stack.pop() {
            let node = self.nodes[index];
            out.push((depth, node.bounds));
            if depth < max_depth {
                if let BvhNodeKind::Internal { left, right } = node.kind {
                    stack.push((right, depth + 1));
                    stack.push((left, depth + 1));
                }
            }
        }
        out
    }
    /// Build a static deterministic BVH over `entities`.
    pub(crate) fn build(entities: &[SnapshotEntityRecord]) -> Self {
        let bounds: Vec<Aabb64> = entities.iter().map(|e| e.aabb).collect();
        Self::build_with_bounds(&bounds)
    }

    /// Build a static deterministic BVH over precomputed conservative world AABBs (one per entity).
    pub(crate) fn build_with_bounds(entity_bounds: &[Aabb64]) -> Self {
        if entity_bounds.is_empty() {
            return Self {
                nodes: Vec::new(),
                entity_order: Vec::new(),
            };
        }

        let centroids: Vec<DVec3> = entity_bounds.iter().map(safe_center).collect();
        let mut entity_order: Vec<usize> = (0..entity_bounds.len()).collect();
        let mut nodes = Vec::with_capacity(entity_bounds.len());

        build_node(
            entity_bounds,
            &centroids,
            &mut entity_order,
            0,
            entity_bounds.len(),
            0,
            &mut nodes,
        );

        Self {
            nodes,
            entity_order,
        }
    }

    /// Find all strictly overlapping unordered entity pairs `(lo, hi, overlap_extents)` with
    /// `lo < hi`, optionally requiring BOTH entities in each pair to strictly overlap `region`.
    ///
    /// Returns pairs deduplicated (each pair tested at most once) and sorted by `(lo, hi)`.
    pub(crate) fn overlap_all_pairs<C: TraversalCounter>(
        &self,
        entities: &[SnapshotEntityRecord],
        rotations: &[Quat],
        region: Option<&Aabb64>,
        counter: &mut C,
    ) -> Vec<(usize, usize, DVec3)> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        if !bounds_pass_region(&self.nodes[0].bounds, region) {
            return Vec::new();
        }

        let mut raw_pairs = Vec::new();
        let mut stack = Vec::with_capacity(64);
        stack.push(TraversalTask::SelfNode(0));

        while let Some(task) = stack.pop() {
            match task {
                TraversalTask::SelfNode(node_idx) => {
                    counter.on_self_node();
                    let node = &self.nodes[node_idx];
                    match node.kind {
                        BvhNodeKind::Leaf { first, count } => {
                            let slice = &self.entity_order[first..(first + count)];
                            emit_leaf_self_pairs(
                                slice,
                                entities,
                                rotations,
                                region,
                                counter,
                                &mut raw_pairs,
                            );
                        }
                        BvhNodeKind::Internal { left, right } => {
                            let left_ok = bounds_pass_region(&self.nodes[left].bounds, region);
                            let right_ok = bounds_pass_region(&self.nodes[right].bounds, region);
                            // Push Pair last so it drains immediately before pending SelfNode tasks,
                            // keeping stack size bounded by O(height).
                            if right_ok {
                                stack.push(TraversalTask::SelfNode(right));
                            }
                            if left_ok {
                                stack.push(TraversalTask::SelfNode(left));
                            }
                            if left_ok && right_ok {
                                stack.push(TraversalTask::Pair(left, right));
                            }
                        }
                    }
                }
                TraversalTask::Pair(a_idx, b_idx) => {
                    counter.on_node_pair();
                    let node_a = &self.nodes[a_idx];
                    let node_b = &self.nodes[b_idx];
                    if node_a.bounds.overlap_extents(&node_b.bounds).is_none() {
                        continue;
                    }
                    match (node_a.kind, node_b.kind) {
                        (
                            BvhNodeKind::Leaf {
                                first: fa,
                                count: ca,
                            },
                            BvhNodeKind::Leaf {
                                first: fb,
                                count: cb,
                            },
                        ) => {
                            let slice_a = &self.entity_order[fa..(fa + ca)];
                            let slice_b = &self.entity_order[fb..(fb + cb)];
                            emit_leaf_cross_pairs(
                                slice_a,
                                slice_b,
                                entities,
                                rotations,
                                region,
                                counter,
                                &mut raw_pairs,
                            );
                        }
                        (
                            BvhNodeKind::Leaf { .. },
                            BvhNodeKind::Internal {
                                left: bl,
                                right: br,
                            },
                        ) => {
                            if bounds_pass_region(&self.nodes[br].bounds, region) {
                                stack.push(TraversalTask::Pair(a_idx, br));
                            }
                            if bounds_pass_region(&self.nodes[bl].bounds, region) {
                                stack.push(TraversalTask::Pair(a_idx, bl));
                            }
                        }
                        (
                            BvhNodeKind::Internal {
                                left: al,
                                right: ar,
                            },
                            BvhNodeKind::Leaf { .. },
                        ) => {
                            if bounds_pass_region(&self.nodes[ar].bounds, region) {
                                stack.push(TraversalTask::Pair(ar, b_idx));
                            }
                            if bounds_pass_region(&self.nodes[al].bounds, region) {
                                stack.push(TraversalTask::Pair(al, b_idx));
                            }
                        }
                        (
                            BvhNodeKind::Internal {
                                left: al,
                                right: ar,
                            },
                            BvhNodeKind::Internal {
                                left: bl,
                                right: br,
                            },
                        ) => {
                            let area_a = half_surface_area(&node_a.bounds);
                            let area_b = half_surface_area(&node_b.bounds);
                            if area_a.total_cmp(&area_b) != Ordering::Less {
                                if bounds_pass_region(&self.nodes[ar].bounds, region) {
                                    stack.push(TraversalTask::Pair(ar, b_idx));
                                }
                                if bounds_pass_region(&self.nodes[al].bounds, region) {
                                    stack.push(TraversalTask::Pair(al, b_idx));
                                }
                            } else {
                                if bounds_pass_region(&self.nodes[br].bounds, region) {
                                    stack.push(TraversalTask::Pair(a_idx, br));
                                }
                                if bounds_pass_region(&self.nodes[bl].bounds, region) {
                                    stack.push(TraversalTask::Pair(a_idx, bl));
                                }
                            }
                        }
                    }
                }
            }
        }

        raw_pairs.sort_unstable_by_key(|&(lo, hi, _)| (lo, hi));
        debug_assert!(raw_pairs
            .windows(2)
            .all(|w| (w[0].0, w[0].1) < (w[1].0, w[1].1)));
        raw_pairs
    }

    /// Find all entities strictly overlapping `query_box`, optionally excluding a single
    /// entity index (`exclude_entity`, used by `OverlapEntity` to skip self and run exact
    /// OBB-OBB SAT when either target or candidate is rotated).
    ///
    /// Returns `(entity_idx, overlap_extents)` deduplicated and sorted strictly ascending
    /// by `entity_idx` (matching persistent `EntityId` ascending order).
    pub(crate) fn query_aabb_overlaps<C: BoxQueryCounter>(
        &self,
        entities: &[SnapshotEntityRecord],
        rotations: &[Quat],
        query_box: &Aabb64,
        exclude_entity: Option<usize>,
        counter: &mut C,
    ) -> Vec<(usize, DVec3)> {
        if self.nodes.is_empty() {
            return Vec::new();
        }

        counter.on_node_visit();
        if self.nodes[0].bounds.overlap_extents(query_box).is_none() {
            counter.on_node_pruned();
            return Vec::new();
        }

        let mut hits = Vec::new();
        if let BvhNodeKind::Leaf { first, count } = self.nodes[0].kind {
            counter.on_leaf_visit();
            let slice = &self.entity_order[first..(first + count)];
            emit_leaf_box_hits(
                slice,
                entities,
                rotations,
                query_box,
                exclude_entity,
                counter,
                &mut hits,
            );
            hits.sort_unstable_by_key(|&(idx, _)| idx);
            debug_assert!(hits.windows(2).all(|w| w[0].0 < w[1].0));
            return hits;
        }

        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(node_idx) = stack.pop() {
            match self.nodes[node_idx].kind {
                BvhNodeKind::Leaf { first, count } => {
                    counter.on_leaf_visit();
                    let slice = &self.entity_order[first..(first + count)];
                    emit_leaf_box_hits(
                        slice,
                        entities,
                        rotations,
                        query_box,
                        exclude_entity,
                        counter,
                        &mut hits,
                    );
                }
                BvhNodeKind::Internal { left, right } => {
                    counter.on_node_visit();
                    let left_ok = self.nodes[left].bounds.overlap_extents(query_box).is_some();
                    if !left_ok {
                        counter.on_node_pruned();
                    }

                    counter.on_node_visit();
                    let right_ok = self.nodes[right]
                        .bounds
                        .overlap_extents(query_box)
                        .is_some();
                    if !right_ok {
                        counter.on_node_pruned();
                    }

                    // Push right first so left is popped first (deterministic DFS).
                    if right_ok {
                        stack.push(right);
                    }
                    if left_ok {
                        stack.push(left);
                    }
                }
            }
        }

        hits.sort_unstable_by_key(|&(idx, _)| idx);
        debug_assert!(hits.windows(2).all(|w| w[0].0 < w[1].0));
        hits
    }

    /// Find all entities intersected by the ray `origin + t * dir` for `0.0 <= t <= max_distance`,
    /// where `dir` is already validated and normalized.
    ///
    /// Performs conservative BVH node traversal without shortening `max_distance` (preserving
    /// all-hits semantics) and evaluates axis-aligned entities with [`Aabb64::intersect_ray`] and
    /// rotated entities with exact [`Obb64::intersect_ray`].
    ///
    /// Returns `(entity_idx, ray_distance)` deduplicated and sorted ascending by `ray_distance`
    /// (`f64::total_cmp`), breaking ties ascending by `entity_idx` (persistent `EntityId` order).
    pub(crate) fn query_ray<C: RayQueryCounter>(
        &self,
        entities: &[SnapshotEntityRecord],
        rotations: &[Quat],
        origin: DVec3,
        dir: DVec3,
        max_distance: f64,
        counter: &mut C,
    ) -> Vec<(usize, f64)> {
        if self.nodes.is_empty() {
            return Vec::new();
        }

        let ray = RaySlab::new(origin, dir, max_distance);

        counter.on_node_visit();
        if ray.intersect_bounds(&self.nodes[0].bounds).is_none() {
            counter.on_node_pruned();
            return Vec::new();
        }

        let mut hits = Vec::new();
        if let BvhNodeKind::Leaf { first, count } = self.nodes[0].kind {
            counter.on_leaf_visit();
            let slice = &self.entity_order[first..(first + count)];
            emit_leaf_ray_hits(slice, entities, rotations, &ray, counter, &mut hits);
            sort_ray_hits(&mut hits);
            return hits;
        }

        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);

        while let Some(node_idx) = stack.pop() {
            match self.nodes[node_idx].kind {
                BvhNodeKind::Leaf { first, count } => {
                    counter.on_leaf_visit();
                    let slice = &self.entity_order[first..(first + count)];
                    emit_leaf_ray_hits(slice, entities, rotations, &ray, counter, &mut hits);
                }
                BvhNodeKind::Internal { left, right } => {
                    counter.on_node_visit();
                    let left_t = ray.intersect_bounds(&self.nodes[left].bounds);
                    if left_t.is_none() {
                        counter.on_node_pruned();
                    }

                    counter.on_node_visit();
                    let right_t = ray.intersect_bounds(&self.nodes[right].bounds);
                    if right_t.is_none() {
                        counter.on_node_pruned();
                    }

                    match (left_t, right_t) {
                        (Some(tl), Some(tr)) => {
                            // Push farther child first so nearer child is popped first;
                            // on ties push right first so left is popped first deterministically.
                            if tl.total_cmp(&tr) == Ordering::Greater {
                                stack.push(left);
                                stack.push(right);
                            } else {
                                stack.push(right);
                                stack.push(left);
                            }
                        }
                        (Some(_), None) => stack.push(left),
                        (None, Some(_)) => stack.push(right),
                        (None, None) => {}
                    }
                }
            }
        }

        sort_ray_hits(&mut hits);
        hits
    }

    /// Detailed raycast returning `(entity_idx, RayObbHit)` with exact world outward normals
    /// sorted ascending by `(t, entity_idx)`.
    pub(crate) fn query_ray_detailed(
        &self,
        entities: &[SnapshotEntityRecord],
        rotations: &[Quat],
        origin: DVec3,
        dir: DVec3,
        max_distance: f64,
    ) -> Vec<(usize, RayObbHit)> {
        if self.nodes.is_empty() {
            return Vec::new();
        }
        let ray = RaySlab::new(origin, dir, max_distance);
        if ray.intersect_bounds(&self.nodes[0].bounds).is_none() {
            return Vec::new();
        }
        let mut hits = Vec::new();
        let mut stack = Vec::with_capacity(64);
        stack.push(0usize);
        while let Some(node_idx) = stack.pop() {
            match self.nodes[node_idx].kind {
                BvhNodeKind::Leaf { first, count } => {
                    let slice = &self.entity_order[first..(first + count)];
                    for &idx in slice {
                        let obb = entity_obb(&entities[idx], rotations[idx]);
                        if let Some(hit) = obb.intersect_ray(ray.origin, ray.dir, ray.max_t) {
                            hits.push((idx, hit));
                        }
                    }
                }
                BvhNodeKind::Internal { left, right } => {
                    let left_t = ray.intersect_bounds(&self.nodes[left].bounds);
                    let right_t = ray.intersect_bounds(&self.nodes[right].bounds);
                    match (left_t, right_t) {
                        (Some(tl), Some(tr)) => {
                            if tl.total_cmp(&tr) == Ordering::Greater {
                                stack.push(left);
                                stack.push(right);
                            } else {
                                stack.push(right);
                                stack.push(left);
                            }
                        }
                        (Some(_), None) => stack.push(left),
                        (None, Some(_)) => stack.push(right),
                        (None, None) => {}
                    }
                }
            }
        }
        hits.sort_unstable_by(|&(idx_a, hit_a), &(idx_b, hit_b)| {
            hit_a.t.total_cmp(&hit_b.t).then_with(|| idx_a.cmp(&idx_b))
        });
        hits
    }

    #[cfg(test)]
    pub(crate) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[cfg(test)]
    pub(crate) fn max_depth(&self) -> usize {
        if self.nodes.is_empty() {
            return 0;
        }
        let mut max_d = 0usize;
        let mut stack = vec![(0usize, 1usize)];
        while let Some((idx, depth)) = stack.pop() {
            max_d = max_d.max(depth);
            if let BvhNodeKind::Internal { left, right } = self.nodes[idx].kind {
                stack.push((right, depth + 1));
                stack.push((left, depth + 1));
            }
        }
        max_d
    }
}

fn build_node(
    entity_bounds: &[Aabb64],
    centroids: &[DVec3],
    entity_order: &mut [usize],
    start: usize,
    end: usize,
    depth: usize,
    nodes: &mut Vec<BvhNode>,
) -> usize {
    let count = end - start;
    debug_assert!(count > 0);

    let first_idx = entity_order[start];
    let mut bounds = normalized_bounds(entity_bounds[first_idx]);
    let first_center = centroids[first_idx];
    let mut centroid_min = first_center;
    let mut centroid_max = first_center;

    for &idx in &entity_order[(start + 1)..end] {
        bounds = union_aabb(bounds, normalized_bounds(entity_bounds[idx]));
        let c = centroids[idx];
        centroid_min = min_vec3(centroid_min, c);
        centroid_max = max_vec3(centroid_max, c);
    }

    let node_idx = nodes.len();
    nodes.push(BvhNode {
        bounds,
        kind: BvhNodeKind::Leaf {
            first: start,
            count,
        },
    });

    if count <= MAX_LEAF_SIZE {
        return node_idx;
    }

    let mid_offset = partition_range(
        entity_bounds,
        centroids,
        &mut entity_order[start..end],
        &bounds,
        centroid_min,
        centroid_max,
        depth,
    );
    let mid = start + mid_offset;

    let left = build_node(
        entity_bounds,
        centroids,
        entity_order,
        start,
        mid,
        depth + 1,
        nodes,
    );
    let right = build_node(
        entity_bounds,
        centroids,
        entity_order,
        mid,
        end,
        depth + 1,
        nodes,
    );
    nodes[node_idx].kind = BvhNodeKind::Internal { left, right };
    node_idx
}

fn partition_range(
    entity_bounds: &[Aabb64],
    centroids: &[DVec3],
    slice: &mut [usize],
    bounds: &Aabb64,
    centroid_min: DVec3,
    centroid_max: DVec3,
    depth: usize,
) -> usize {
    let count = slice.len();
    if depth < MAX_SAH_DEPTH {
        if let Some(split) =
            find_sah_split(entity_bounds, centroids, slice, centroid_min, centroid_max)
        {
            let mut mid_offset = 0usize;
            for i in 0..count {
                let idx = slice[i];
                if bin_for_value(
                    axis_val(centroids[idx], split.axis),
                    split.c_min,
                    split.extent,
                ) < split.split_bin
                {
                    slice.swap(mid_offset, i);
                    mid_offset += 1;
                }
            }
            if mid_offset > 0 && mid_offset < count {
                return mid_offset;
            }
        }
    }

    // Deterministic balanced fallback (handles identical centers, NaNs, huge extents,
    // and adversarial exponential distributions).
    let axis = longest_axis(centroid_min, centroid_max, bounds);
    let mid = count / 2;
    slice.select_nth_unstable_by(mid, |&a, &b| {
        axis_val(centroids[a], axis)
            .total_cmp(&axis_val(centroids[b], axis))
            .then_with(|| {
                axis_val(entity_bounds[a].min, axis)
                    .total_cmp(&axis_val(entity_bounds[b].min, axis))
            })
            .then_with(|| {
                axis_val(entity_bounds[a].max, axis)
                    .total_cmp(&axis_val(entity_bounds[b].max, axis))
            })
            .then_with(|| a.cmp(&b))
    });
    mid
}

fn find_sah_split(
    entity_bounds: &[Aabb64],
    centroids: &[DVec3],
    slice: &[usize],
    centroid_min: DVec3,
    centroid_max: DVec3,
) -> Option<SahSplit> {
    let mut best_cost = f64::INFINITY;
    let mut best_imbalance = usize::MAX;
    let mut best_split: Option<SahSplit> = None;

    for axis in 0..3 {
        let c_min = axis_val(centroid_min, axis);
        let c_max = axis_val(centroid_max, axis);
        let extent = c_max - c_min;
        if !extent.is_finite() || extent <= 0.0 {
            continue;
        }

        let mut bins = [SahBin::EMPTY; SAH_BINS];
        for &idx in slice {
            let b = bin_for_value(axis_val(centroids[idx], axis), c_min, extent);
            bins[b].add(normalized_bounds(entity_bounds[idx]));
        }

        let mut left_area = [0.0_f64; SAH_BINS - 1];
        let mut left_count = [0_usize; SAH_BINS - 1];
        let mut acc_bounds: Option<Aabb64> = None;
        let mut acc_count = 0_usize;
        for s in 0..(SAH_BINS - 1) {
            if let Some(b) = bins[s].bounds {
                acc_bounds = Some(match acc_bounds {
                    Some(existing) => union_aabb(existing, b),
                    None => b,
                });
            }
            acc_count += bins[s].count;
            left_count[s] = acc_count;
            left_area[s] = acc_bounds.map_or(0.0, |b| half_surface_area(&b));
        }

        let mut right_bounds: Option<Aabb64> = None;
        let mut right_count = 0_usize;
        for s in (0..(SAH_BINS - 1)).rev() {
            if let Some(b) = bins[s + 1].bounds {
                right_bounds = Some(match right_bounds {
                    Some(existing) => union_aabb(existing, b),
                    None => b,
                });
            }
            right_count += bins[s + 1].count;

            let lc = left_count[s];
            let rc = right_count;
            if lc == 0 || rc == 0 {
                continue;
            }

            let right_area = right_bounds.map_or(0.0, |b| half_surface_area(&b));
            let cost = left_area[s] * (lc as f64) + right_area * (rc as f64);
            let imbalance = lc.abs_diff(rc);

            if cost.is_finite()
                && (cost < best_cost || (cost == best_cost && imbalance < best_imbalance))
            {
                best_cost = cost;
                best_imbalance = imbalance;
                best_split = Some(SahSplit {
                    axis,
                    split_bin: s + 1,
                    c_min,
                    extent,
                });
            }
        }
    }

    best_split
}

#[inline]
fn entity_obb(entity: &SnapshotEntityRecord, rot: Quat) -> Obb64 {
    if rot.is_identity() {
        Obb64::from_aabb(&entity.aabb)
    } else {
        Obb64::new(entity.position, entity.half_extents, rot)
    }
}

#[inline]
fn entity_overlaps_region(
    entity: &SnapshotEntityRecord,
    rot: Quat,
    region: &Aabb64,
) -> Option<DVec3> {
    if rot.is_identity() {
        entity.aabb.overlap_extents(region)
    } else {
        let obb = Obb64::new(entity.position, entity.half_extents, rot);
        let wb = obb.world_aabb();
        let ov = wb.overlap_extents(region)?;
        obb.overlaps_aabb(region).then_some(ov)
    }
}

#[inline]
fn entity_pair_overlap(
    a: &SnapshotEntityRecord,
    rot_a: Quat,
    b: &SnapshotEntityRecord,
    rot_b: Quat,
) -> Option<DVec3> {
    if rot_a.is_identity() && rot_b.is_identity() {
        a.aabb.overlap_extents(&b.aabb)
    } else {
        let obb_a = entity_obb(a, rot_a);
        let obb_b = entity_obb(b, rot_b);
        let ov = obb_a.world_aabb().overlap_extents(&obb_b.world_aabb())?;
        obb_a.overlaps_obb(&obb_b).then_some(ov)
    }
}

fn emit_leaf_self_pairs<C: TraversalCounter>(
    slice: &[usize],
    entities: &[SnapshotEntityRecord],
    rotations: &[Quat],
    region: Option<&Aabb64>,
    counter: &mut C,
    out: &mut Vec<(usize, usize, DVec3)>,
) {
    debug_assert!(slice.len() <= MAX_LEAF_SIZE);
    if let Some(r) = region {
        let mut active = [0usize; MAX_LEAF_SIZE];
        let mut active_len = 0usize;
        for &idx in slice {
            if entity_overlaps_region(&entities[idx], rotations[idx], r).is_some() {
                active[active_len] = idx;
                active_len += 1;
            }
        }
        for (i, &idx_a) in active[..active_len].iter().enumerate() {
            for &idx_b in &active[(i + 1)..active_len] {
                test_exact_pair(idx_a, idx_b, entities, rotations, counter, out);
            }
        }
    } else {
        for (i, &idx_a) in slice.iter().enumerate() {
            for &idx_b in &slice[(i + 1)..] {
                test_exact_pair(idx_a, idx_b, entities, rotations, counter, out);
            }
        }
    }
}

fn emit_leaf_cross_pairs<C: TraversalCounter>(
    slice_a: &[usize],
    slice_b: &[usize],
    entities: &[SnapshotEntityRecord],
    rotations: &[Quat],
    region: Option<&Aabb64>,
    counter: &mut C,
    out: &mut Vec<(usize, usize, DVec3)>,
) {
    debug_assert!(slice_a.len() <= MAX_LEAF_SIZE);
    debug_assert!(slice_b.len() <= MAX_LEAF_SIZE);
    if let Some(r) = region {
        let mut active_a = [0usize; MAX_LEAF_SIZE];
        let mut len_a = 0usize;
        for &idx in slice_a {
            if entity_overlaps_region(&entities[idx], rotations[idx], r).is_some() {
                active_a[len_a] = idx;
                len_a += 1;
            }
        }
        if len_a == 0 {
            return;
        }
        let mut active_b = [0usize; MAX_LEAF_SIZE];
        let mut len_b = 0usize;
        for &idx in slice_b {
            if entity_overlaps_region(&entities[idx], rotations[idx], r).is_some() {
                active_b[len_b] = idx;
                len_b += 1;
            }
        }
        for &idx_a in &active_a[..len_a] {
            for &idx_b in &active_b[..len_b] {
                test_exact_pair(idx_a, idx_b, entities, rotations, counter, out);
            }
        }
    } else {
        for &idx_a in slice_a {
            for &idx_b in slice_b {
                test_exact_pair(idx_a, idx_b, entities, rotations, counter, out);
            }
        }
    }
}

#[inline]
fn test_exact_pair<C: TraversalCounter>(
    idx_a: usize,
    idx_b: usize,
    entities: &[SnapshotEntityRecord],
    rotations: &[Quat],
    counter: &mut C,
    out: &mut Vec<(usize, usize, DVec3)>,
) {
    debug_assert_ne!(idx_a, idx_b);
    let (lo, hi) = if idx_a < idx_b {
        (idx_a, idx_b)
    } else {
        (idx_b, idx_a)
    };
    counter.on_exact_pair_test();
    if let Some(ov) =
        entity_pair_overlap(&entities[lo], rotations[lo], &entities[hi], rotations[hi])
    {
        out.push((lo, hi, ov));
    }
}

fn emit_leaf_box_hits<C: BoxQueryCounter>(
    slice: &[usize],
    entities: &[SnapshotEntityRecord],
    rotations: &[Quat],
    query_box: &Aabb64,
    exclude_entity: Option<usize>,
    counter: &mut C,
    out: &mut Vec<(usize, DVec3)>,
) {
    debug_assert!(slice.len() <= MAX_LEAF_SIZE);
    for &idx in slice {
        if exclude_entity == Some(idx) {
            continue;
        }
        counter.on_exact_entity_test();
        let ov = if let Some(target_idx) = exclude_entity {
            if rotations[target_idx].is_identity() && rotations[idx].is_identity() {
                query_box.overlap_extents(&entities[idx].aabb)
            } else {
                entity_pair_overlap(
                    &entities[target_idx],
                    rotations[target_idx],
                    &entities[idx],
                    rotations[idx],
                )
            }
        } else {
            entity_overlaps_region(&entities[idx], rotations[idx], query_box)
        };
        if let Some(ov) = ov {
            out.push((idx, ov));
        }
    }
}

fn emit_leaf_ray_hits<C: RayQueryCounter>(
    slice: &[usize],
    entities: &[SnapshotEntityRecord],
    rotations: &[Quat],
    ray: &RaySlab,
    counter: &mut C,
    out: &mut Vec<(usize, f64)>,
) {
    debug_assert!(slice.len() <= MAX_LEAF_SIZE);
    for &idx in slice {
        counter.on_exact_entity_test();
        let hit_t = if rotations[idx].is_identity() {
            entities[idx]
                .aabb
                .intersect_ray(ray.origin, ray.dir, ray.max_t)
        } else {
            Obb64::new(
                entities[idx].position,
                entities[idx].half_extents,
                rotations[idx],
            )
            .intersect_ray(ray.origin, ray.dir, ray.max_t)
            .map(|h| h.t)
        };
        if let Some(dist) = hit_t {
            out.push((idx, dist));
        }
    }
}

#[inline]
fn sort_ray_hits(hits: &mut [(usize, f64)]) {
    hits.sort_unstable_by(|&(idx_a, dist_a), &(idx_b, dist_b)| {
        dist_a.total_cmp(&dist_b).then_with(|| idx_a.cmp(&idx_b))
    });
    debug_assert!(hits.windows(2).all(|w| {
        w[0].1
            .total_cmp(&w[1].1)
            .then_with(|| w[0].0.cmp(&w[1].0))
            .is_lt()
    }));
}

#[inline]
fn normalized_bounds(aabb: Aabb64) -> Aabb64 {
    Aabb64 {
        min: min_vec3(aabb.min, aabb.max),
        max: max_vec3(aabb.min, aabb.max),
    }
}

#[inline]
fn bounds_pass_region(bounds: &Aabb64, region: Option<&Aabb64>) -> bool {
    match region {
        Some(r) => bounds.overlap_extents(r).is_some(),
        None => true,
    }
}

#[inline]
fn safe_center(aabb: &Aabb64) -> DVec3 {
    let c = aabb.center();
    if c.is_finite() {
        c
    } else {
        DVec3::new(
            0.5 * aabb.min.x + 0.5 * aabb.max.x,
            0.5 * aabb.min.y + 0.5 * aabb.max.y,
            0.5 * aabb.min.z + 0.5 * aabb.max.z,
        )
    }
}

#[inline]
fn union_aabb(a: Aabb64, b: Aabb64) -> Aabb64 {
    Aabb64 {
        min: min_vec3(a.min, b.min),
        max: max_vec3(a.max, b.max),
    }
}

#[inline]
fn min_vec3(a: DVec3, b: DVec3) -> DVec3 {
    DVec3::new(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z))
}

#[inline]
fn max_vec3(a: DVec3, b: DVec3) -> DVec3 {
    DVec3::new(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z))
}

#[inline]
fn axis_val(v: DVec3, axis: usize) -> f64 {
    match axis {
        0 => v.x,
        1 => v.y,
        _ => v.z,
    }
}

#[inline]
fn half_surface_area(aabb: &Aabb64) -> f64 {
    let dx = (aabb.max.x - aabb.min.x).max(0.0);
    let dy = (aabb.max.y - aabb.min.y).max(0.0);
    let dz = (aabb.max.z - aabb.min.z).max(0.0);
    dx * dy + dy * dz + dz * dx
}

#[inline]
fn bin_for_value(val: f64, min_val: f64, extent: f64) -> usize {
    let t = (val - min_val) / extent;
    if !t.is_finite() || t <= 0.0 {
        0
    } else if t >= 1.0 {
        SAH_BINS - 1
    } else {
        ((t * (SAH_BINS as f64)) as usize).min(SAH_BINS - 1)
    }
}

fn longest_axis(centroid_min: DVec3, centroid_max: DVec3, bounds: &Aabb64) -> usize {
    let c_extents = [
        (centroid_max.x - centroid_min.x).max(0.0),
        (centroid_max.y - centroid_min.y).max(0.0),
        (centroid_max.z - centroid_min.z).max(0.0),
    ];
    let mut best_axis = 0usize;
    let mut best_extent = c_extents[0];
    for (axis, &ext) in c_extents.iter().enumerate().skip(1) {
        if ext.is_finite() && (!best_extent.is_finite() || ext > best_extent) {
            best_axis = axis;
            best_extent = ext;
        }
    }
    if best_extent.is_finite() && best_extent > 0.0 {
        return best_axis;
    }

    let b_extents = [
        (bounds.max.x - bounds.min.x).max(0.0),
        (bounds.max.y - bounds.min.y).max(0.0),
        (bounds.max.z - bounds.min.z).max(0.0),
    ];
    let mut fallback_axis = 0usize;
    let mut fallback_extent = b_extents[0];
    for (axis, &ext) in b_extents.iter().enumerate().skip(1) {
        if ext.is_finite() && (!fallback_extent.is_finite() || ext > fallback_extent) {
            fallback_axis = axis;
            fallback_extent = ext;
        }
    }
    fallback_axis
}
