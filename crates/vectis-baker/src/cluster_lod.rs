//! Material-local, crack-resistant hierarchy of meshlet replacements.
//!
//! Each group of neighboring clusters is simplified together and repartitioned.
//! All meshlets produced by that reduction share the same transition predicate,
//! and are kept together in the next reduction. A GPU can therefore select a cut
//! with just a node and its parent's projected error, without walking the tree.
use crate::{meshlet, ErrorCode, GeometryAsset, GltfVertex, ProtocolError};
use meshopt::{SimplifyOptions, VertexDataAdapter};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LodNode {
    pub center: [f32; 3],
    pub radius: f32,
    /// Accumulated local-space simplification error. Leaves have zero error.
    pub error: f32,
    /// First meshlet of the group that replaces this node, or None at the root.
    pub parent: Option<u32>,
    /// First meshlet in this contiguous replacement group. Leaves are singletons.
    pub group: u32,
    pub level: u32,
}

#[derive(Debug, Default)]
pub struct Hierarchy {
    pub pages: Vec<Vec<u8>>,
    /// Entry n describes the meshlet in page n / 16, slot n % 16. Roots form a
    /// dense prefix. All children of a parent are contiguous, even across pages.
    pub nodes: Vec<LodNode>,
}

impl Hierarchy {
    fn order_for_streaming(&mut self) {
        // Emission already keeps each group together. A stable BFS from all
        // roots preserves that property and puts sibling groups side by side.
        // Use depth from a root, since different roots can have different LODs.
        let count = self.nodes.len();
        let mut children = vec![Vec::new(); count];
        let mut queue = Vec::with_capacity(count);
        for (id, node) in self.nodes.iter().enumerate() {
            match node.parent {
                Some(parent) => children[parent as usize].push(id),
                None => queue.push(id),
            }
        }
        let mut destination = vec![0; count];
        for new in 0..count {
            let old = queue[new];
            destination[old] = new;
            queue.extend_from_slice(&children[old]);
        }
        for node in &mut self.nodes {
            node.group = destination[node.group as usize] as u32;
            node.parent = node.parent.map(|p| destination[p as usize] as u32);
        }

        // Permute in place to avoid a second full allocation of the page data.
        let mut records: Vec<_> = self
            .pages
            .iter_mut()
            .flat_map(|page| page.as_chunks_mut::<{ meshlet::CLUSTER_BYTES }>().0)
            .collect();
        debug_assert_eq!(records.len(), count);
        for i in 0..count {
            while destination[i] != i {
                let j = destination[i];
                let [a, b] = records.get_disjoint_mut([i, j]).unwrap();
                std::mem::swap(*a, *b);
                self.nodes.swap(i, j);
                destination.swap(i, j);
            }
        }
    }
}

const GROUP_SIZE: usize = 4;
const MAX_LEVEL: u32 = 8;
// Packed clusters reference the source VB and are not subject to the VMS
// streaming format's 8-level limit. The cap guards against tiny reductions.
const INDEXED_MAX_LEVEL: u32 = 14;
const MIN_TRIS: usize = 8;
// Normal, both UV channels and linear vertex color. Preserve source vertices,
// including their tangent frames, rather than interpolating new ones at seams.
const WEIGHTS: [f32; 11] = [0.25, 0.25, 0.25, 0.1, 0.1, 0.05, 0.05, 0.2, 0.2, 0.2, 0.2];

fn invalid(message: &str) -> ProtocolError {
    ProtocolError::new(ErrorCode::BakeFailed, message.to_owned())
}

/// A unit that can participate in one reduction. Its meshlets must all switch
/// to their parent together. Failed reductions can be retried in a larger unit.
#[derive(Default)]
struct Group {
    indices: Vec<u32>,
    nodes: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq)]
enum Reduction {
    Exact,
    Paired,
    Interior,
    Contour,
}

fn partition(
    groups: Vec<Group>,
    vertices: &VertexDataAdapter<'_>,
    positions: &[u32],
    target: usize,
) -> Vec<Group> {
    let mut ids = vec![0; groups.len()];
    let count = if groups.len() <= target {
        1
    } else {
        let mut indices = Vec::new();
        let mut sizes = Vec::with_capacity(groups.len());
        for group in &groups {
            indices.extend(group.indices.iter().map(|&i| positions[i as usize]));
            sizes.push(group.indices.len() as u32);
        }
        meshopt::partition_clusters_with_positions(&mut ids, &indices, &sizes, vertices, target)
    };
    let mut result: Vec<_> = (0..count).map(|_| Group::default()).collect();
    for (id, group) in ids.into_iter().zip(groups) {
        let dst = &mut result[id as usize];
        dst.indices.extend(group.indices);
        dst.nodes.extend(group.nodes);
    }
    result
}

// A stricter source-index reference for tests of unchanged seams.
#[cfg(test)]
fn boundary(indices: &[u32]) -> Vec<(u32, u32, i32)> {
    let mut edges = Vec::with_capacity(indices.len());
    for &[a, b, c] in indices.as_chunks::<3>().0 {
        for (i, j) in [(a, b), (b, c), (c, a)] {
            if i != j {
                edges.push((i.min(j), i.max(j), if i < j { 1 } else { -1 }));
            }
        }
    }
    edges.sort_unstable();
    edges
        .chunk_by(|a, b| a.0 == b.0 && a.1 == b.1)
        .filter_map(|slice| {
            let net: i32 = slice.iter().map(|e| e.2).sum();
            (net != 0).then_some((slice[0].0, slice[0].1, net))
        })
        .collect()
}

// Match edges by exact position only for adjacency. Two opposing half-edges
// are internal, even if their endpoints have different normals or UVs. Keep
// the original directed vertex IDs on unpaired and non-manifold edges. This
// protects both the position and the attributes seen by any independent cut.
fn exterior(indices: &[u32], positions: &[u32], paired: bool) -> Vec<(u32, u32)> {
    let mut edges = Vec::with_capacity(indices.len());
    for &[a, b, c] in indices.as_chunks::<3>().0 {
        for (i, j) in [(a, b), (b, c), (c, a)] {
            let (p, q) = if paired {
                (positions[i as usize], positions[j as usize])
            } else {
                (i, j)
            };
            edges.push((p.min(q), p.max(q), p < q, i, j));
        }
    }
    edges.sort_unstable();
    let mut result = Vec::new();
    for pair in edges.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        if pair.len() != 2 || pair[0].2 == pair[1].2 {
            result.extend(pair.iter().map(|&(_, _, _, a, b)| (a, b)));
        }
    }
    result
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    (a[0] - b[0]).hypot(a[1] - b[1]).hypot(a[2] - b[2])
}

fn collinear(tri: &[u32; 3], g: &GeometryAsset) -> bool {
    let [a, b, c] = tri.map(|id| g.vertices[id as usize].position.map(f64::from));
    [(0, 1), (1, 2), (2, 0)]
        .into_iter()
        .all(|(i, j)| (b[i] - a[i]) * (c[j] - a[j]) == (b[j] - a[j]) * (c[i] - a[i]))
}

impl LodNode {
    // Enclose child *spheres*, not just parent geometry. Near-distance
    // projection using these spheres is monotonic all the way to the root.
    fn enclosing(
        group: usize,
        spheres: impl Iterator<Item = ([f32; 3], f32)> + Clone,
    ) -> Result<Self, ProtocolError> {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for (center, radius) in spheres.clone() {
            for axis in 0..3 {
                lo[axis] = lo[axis].min(center[axis] - radius);
                hi[axis] = hi[axis].max(center[axis] + radius);
            }
        }
        let center = std::array::from_fn(|i| lo[i] * 0.5 + hi[i] * 0.5);
        let radius = spheres
            .map(|(p, r)| distance(center, p) + r)
            .fold(0.0, f32::max)
            * (1.0 + 4.0 * f32::EPSILON);
        if !radius.is_finite() || !center.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite cluster bounds"));
        }
        Ok(Self {
            center,
            radius,
            error: 0.,
            parent: None,
            group: group as u32,
            level: 0,
        })
    }
}

struct Builder<'a> {
    g: &'a GeometryAsset,
    vertices: VertexDataAdapter<'a>,
    attributes: Vec<f32>,
    positions: Vec<u32>,
    // A source position can be shared through several UV/normal wedges.
    // A coarser cut must never move it independently across material slots.
    shared: Vec<bool>,
    locked: Vec<bool>,
    colored: bool,
    // Fully resident packs already have vertex attributes on the GPU. Keep
    // the original local indices instead of copying vertices into VMS pages.
    indexed: Option<&'a mut Vec<Vec<u32>>>,
    result: Hierarchy,
}

impl Builder<'_> {
    fn clusters(&self, indices: &[u32]) -> Vec<Vec<u32>> {
        let max = if self.colored {
            meshlet::COLORED_CLUSTER_MAX_VERTS
        } else {
            meshlet::CLUSTER_MAX_VERTS
        };
        let meshlets =
            meshopt::build_meshlets(indices, &self.vertices, max, meshlet::CLUSTER_MAX_TRIS, 0.0);
        meshlets
            .iter()
            .map(|m| {
                m.triangles
                    .iter()
                    .map(|&i| m.vertices[i as usize])
                    .collect()
            })
            .collect()
    }

    fn emit(&mut self, slot: u32, indices: &[u32], node: LodNode) -> Result<usize, ProtocolError> {
        let id = self.result.nodes.len();
        if id >= u32::MAX as usize {
            return Err(invalid("cluster hierarchy too large"));
        }
        if let Some(records) = &mut self.indexed {
            records.push(indices.to_vec());
        } else {
            meshlet::emit_lod_cluster(self.g, self.colored, slot, indices, &mut self.result.pages)?;
        }
        self.result.nodes.push(node);
        Ok(id)
    }

    fn simplify(&mut self, indices: &[u32], mode: Reduction) -> Option<(Vec<u32>, f32)> {
        let paired = mode != Reduction::Exact;
        let retry = matches!(mode, Reduction::Interior | Reduction::Contour);
        let triangles = indices.len() / 3;
        let min_tris = if retry { 4 } else { MIN_TRIS };
        if triangles <= min_tris {
            return None;
        }
        // Only the complete opaque primitive can relax its own outer contour.
        // Never relax a partition cut. Preserve shared and non-manifold edges.
        let contour = mode == Reduction::Contour;
        let constraints = |indices: &[u32]| {
            let mut edges = exterior(indices, &self.positions, paired);
            if contour {
                let pos = |id: u32| self.positions[id as usize] as usize;
                let key = |(a, b)| (pos(a).min(pos(b)), pos(a).max(pos(b)));
                edges = edges
                    .chunk_by(|a, b| key(*a) == key(*b))
                    .filter(|pair| {
                        let (a, b) = pair[0];
                        pair.len() > 1 || self.shared[pos(a)] || self.shared[pos(b)]
                    })
                    .flatten()
                    .copied()
                    .collect();
            }
            edges
        };
        let edges = constraints(indices);
        for &(a, b) in &edges {
            self.locked[a as usize] = true;
            self.locked[b as usize] = true;
        }
        let mut error = 0.;
        // Retry stalled packed groups across internal attribute wedges.
        // Constrained edges must still match by original vertex ID.
        let regularization = if retry {
            SimplifyOptions::Permissive | SimplifyOptions::RegularizeLight
        } else if paired {
            SimplifyOptions::RegularizeLight
        } else {
            SimplifyOptions::Regularize
        };
        let reduced = meshopt::simplify_with_attributes_and_locks(
            indices,
            &self.vertices,
            &self.attributes,
            &WEIGHTS,
            std::mem::size_of_val(&WEIGHTS),
            &self.locked,
            3 * (triangles / 2).max(min_tris),
            f32::MAX,
            (if contour {
                SimplifyOptions::Prune
            } else {
                SimplifyOptions::LockBorder
            }) | SimplifyOptions::Sparse
                | regularization
                | SimplifyOptions::ErrorAbsolute
                | SimplifyOptions::PreserveFolds,
            Some(&mut error),
        );
        for &(a, b) in &edges {
            self.locked[a as usize] = false;
            self.locked[b as usize] = false;
        }
        // A collapse onto a straight row of locked vertices can produce
        // zero-area faces. Reject those and any change to a shared boundary.
        // A failed group keeps its existing representation.
        // A resident-index record only stores references, not another full
        // page of attributes. Smaller reductions can unlock higher levels
        // for strips with many locked edges while still saving triangles.
        let min_saving = if self.indexed.is_some() {
            16
        } else if paired {
            8
        } else {
            4
        };
        if reduced.is_empty()
            || reduced.len() > indices.len() - indices.len().div_ceil(min_saving)
            || !error.is_finite()
            || reduced
                .as_chunks::<3>()
                .0
                .iter()
                .any(|tri| collinear(tri, self.g))
            || constraints(&reduced) != edges
        {
            return None;
        }
        Some((reduced, error))
    }

    // Dense, mostly connected grids already simplify well. Keep their
    // occasional texture cuts exactly. On heavily split primitives, group
    // coincident wedges for adjacency only. Count distinct referenced IDs
    // per slot so unused vertices and other materials cannot bias the choice.
    fn split_topology(&mut self, indices: &[u32]) -> bool {
        fn distinct(seen: &mut [bool], values: impl Iterator<Item = u32> + Clone) -> usize {
            let mut count = 0;
            for i in values.clone() {
                if !std::mem::replace(&mut seen[i as usize], true) {
                    count += 1;
                }
            }
            for i in values {
                seen[i as usize] = false;
            }
            count
        }

        let ids = distinct(&mut self.locked, indices.iter().copied());
        let positions = distinct(
            &mut self.locked,
            indices.iter().map(|&i| self.positions[i as usize]),
        );
        // Use synchronized seam collapse when at least 1/8 of referenced
        // vertices are extra attribute copies of the same positions.
        ids - positions >= ids.div_ceil(8)
    }

    fn primitive(
        &mut self,
        slot: u32,
        indices: &[u32],
        simplify: bool,
    ) -> Result<(), ProtocolError> {
        let paired = simplify && self.split_topology(indices);
        let mut groups = Vec::new();
        for indices in self.clusters(indices) {
            let node = LodNode::enclosing(
                self.result.nodes.len(),
                indices
                    .iter()
                    .map(|&i| (self.g.vertices[i as usize].position, 0.)),
            )?;
            let id = self.emit(slot, &indices, node)?;
            if !simplify {
                continue;
            }
            groups.push(Group {
                indices,
                nodes: vec![id],
            });
        }
        if groups.is_empty() {
            return Ok(());
        }
        let packed = self.indexed.is_some();
        let limit = if packed { INDEXED_MAX_LEVEL } else { MAX_LEVEL };
        for round in 0..limit {
            let previous_count = groups.len();
            let mut advanced = false;
            let mut next = Vec::new();
            // Repartition the entire frontier, including stalled groups. Keep
            // each replacement atomic so neighbouring branches can refine
            // independently without ever emitting half of a replacement.
            let target = match (packed, round) {
                (true, 0) => 8,
                (true, 1) => 6,
                _ => GROUP_SIZE,
            };
            let merged = partition(groups, &self.vertices, &self.positions, target);
            let whole = merged.len() == 1;
            for group in merged {
                // Prefer ordinary collapses. Only try simplifying a free
                // contour when a whole primitive still exceeds a meshlet.
                let modes = [
                    paired.then_some(Reduction::Paired),
                    Some(Reduction::Exact),
                    packed.then_some(Reduction::Interior),
                    (packed && whole && group.indices.len() / 3 > meshlet::CLUSTER_MAX_TRIS)
                        .then_some(Reduction::Contour),
                ];
                let reduced = modes
                    .into_iter()
                    .flatten()
                    .find_map(|mode| self.simplify(&group.indices, mode));
                let Some((indices, delta)) = reduced else {
                    next.push(group);
                    continue;
                };
                let clusters = self.clusters(&indices);
                // The larger self-contained VMS records must also save
                // workgroups for reductions below 25%. Neither path may
                // expand the number of meshlets at the next level.
                if clusters.is_empty()
                    || clusters.len() > group.nodes.len()
                    || (self.indexed.is_none()
                        && indices.len() * 4 > group.indices.len() * 3
                        && clusters.len() == group.nodes.len())
                {
                    next.push(group);
                    continue;
                }
                let children = group.nodes.iter().map(|&id| &self.result.nodes[id]);
                let mut parent = LodNode::enclosing(
                    self.result.nodes.len(),
                    children.clone().map(|n| (n.center, n.radius)),
                )?;
                for child in children {
                    parent.error = parent.error.max(child.error);
                    parent.level = parent.level.max(child.level + 1);
                }
                // Give zero-error planar reductions distinct switching points.
                let step = delta.max(parent.radius * 0.001).max(f32::EPSILON);
                parent.error = (parent.error + step).next_up();
                if !parent.error.is_finite() {
                    return Err(invalid("non-finite cluster error"));
                }
                let mut nodes = Vec::with_capacity(clusters.len());
                for cluster in clusters {
                    nodes.push(self.emit(slot, &cluster, parent.clone())?);
                }
                for id in group.nodes {
                    self.result.nodes[id].parent = Some(nodes[0] as u32);
                }
                next.push(Group { indices, nodes });
                advanced = true;
            }
            if !advanced && next.len() >= previous_count {
                break;
            }
            groups = next;
        }
        Ok(())
    }
}

/// Generate a material-local cluster hierarchy and dense VMS2/VMS3 pages.
pub fn build(g: &GeometryAsset) -> Result<Hierarchy, ProtocolError> {
    build_filtered(g, |_| true)
}

/// Retain all triangles of protected submeshes as independent leaf roots.
/// The predicate uses the original binding slot, including empty submeshes.
pub fn build_filtered(
    g: &GeometryAsset,
    can_simplify: impl Fn(usize) -> bool,
) -> Result<Hierarchy, ProtocolError> {
    build_inner(g, can_simplify, None)
}

/// Meshlets referencing an existing vertex buffer. Each triangle list is
/// paired with its selection node. Parents are local indices in emission
/// order, so no streaming-page permutation or vertex repacking is needed.
pub struct IndexedHierarchy {
    pub nodes: Vec<LodNode>,
    pub clusters: Vec<Vec<u32>>,
}

pub fn build_indexed(
    g: &GeometryAsset,
    can_simplify: impl Fn(usize) -> bool,
) -> Result<IndexedHierarchy, ProtocolError> {
    let mut clusters = Vec::new();
    let nodes = build_inner(g, can_simplify, Some(&mut clusters))?.nodes;
    Ok(IndexedHierarchy { nodes, clusters })
}

fn build_inner<'a>(
    g: &'a GeometryAsset,
    can_simplify: impl Fn(usize) -> bool,
    indexed: Option<&'a mut Vec<Vec<u32>>>,
) -> Result<Hierarchy, ProtocolError> {
    // Validate all ranges before passing slices to the native builder.
    if g.indices.is_empty()
        || g.indices.len() > u32::MAX as usize
        || g.vertices.len() > u32::MAX as usize
        || g.indices.iter().any(|&i| i as usize >= g.vertices.len())
    {
        return Err(invalid("invalid cluster LOD vertex/index range"));
    }
    let mut first = 0;
    for sub in &g.submeshes {
        let end = first + sub.index_count as usize;
        if first != sub.first_index as usize
            || end > g.indices.len()
            || !sub.index_count.is_multiple_of(3)
        {
            return Err(invalid("invalid cluster LOD submesh range"));
        }
        first = end;
    }
    if first != g.indices.len() {
        return Err(invalid("incomplete cluster LOD submesh ranges"));
    }
    let mut attributes = Vec::with_capacity(g.vertices.len() * WEIGHTS.len());
    for v in &g.vertices {
        attributes.extend(v.normal);
        attributes.extend(v.uv0);
        attributes.extend(v.uv1);
        attributes.extend(v.color.map(|c| c as f32 / 255.));
    }
    if !attributes.iter().all(|v| v.is_finite())
        || !g
            .vertices
            .iter()
            .all(|v| v.position.iter().chain(&v.tangent).all(|x| x.is_finite()))
    {
        return Err(invalid("non-finite cluster LOD attributes"));
    }
    let vertices = VertexDataAdapter::new(
        meshopt::typed_to_bytes(&g.vertices),
        std::mem::size_of::<GltfVertex>(),
        0,
    )
    .map_err(|_| invalid("invalid cluster LOD vertex layout"))?;
    let positions = meshopt::generate_position_remap(&vertices);
    let mut shared = Vec::new();
    if indexed.is_some() {
        shared.resize(positions.len(), false);
        let mut owners = vec![usize::MAX; positions.len()];
        for (slot, sub) in g.submeshes.iter().enumerate() {
            let first = sub.first_index as usize;
            for &i in &g.indices[first..first + sub.index_count as usize] {
                let p = positions[i as usize] as usize;
                shared[p] |= owners[p] != usize::MAX && owners[p] != slot;
                owners[p] = slot;
            }
        }
    }
    let mut builder = Builder {
        g,
        attributes,
        positions,
        shared,
        locked: vec![false; g.vertices.len()],
        vertices,
        colored: indexed.is_none() && g.vertices.iter().any(|v| v.color != [255; 4]),
        indexed,
        result: Hierarchy::default(),
    };
    for (slot, sub) in g.submeshes.iter().enumerate() {
        if sub.index_count != 0 {
            let first = sub.first_index as usize;
            builder.primitive(
                slot as u32,
                &g.indices[first..first + sub.index_count as usize],
                can_simplify(slot),
            )?;
        }
    }
    if builder.indexed.is_none() {
        builder.result.order_for_streaming();
    }
    Ok(builder.result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GeometrySubmesh;

    const SIDE: u32 = 24;
    const ROW: u32 = SIDE + 1;

    fn assert_streaming_order(h: &Hierarchy) {
        let nodes = &h.nodes;
        assert!(nodes.is_sorted_by_key(|node| node.parent));
        assert!(nodes.is_sorted_by_key(|node| node.group));
        let mut offset = 0;
        for group in nodes.chunk_by(|a, b| a.group == b.group) {
            let first = &group[0];
            assert_eq!(first.group as usize, offset);
            assert!(group.iter().all(|node| node == first));
            if first.level == 0 {
                assert_eq!(group.len(), 1);
            }
            if let Some(parent) = first.parent {
                assert!(parent < first.group);
                assert_eq!(nodes[parent as usize].group, parent);
            }
            offset += group.len();
        }
        assert_eq!(
            h.pages.iter().map(Vec::len).sum::<usize>(),
            nodes.len() * meshlet::CLUSTER_BYTES
        );
    }

    #[test]
    fn wide_replacement_and_independent_root_stay_dense_across_pages() {
        // Force a group wider than a page, independently of meshopt heuristics.
        // The records carry source IDs so that every byte can be checked.
        let leaves = meshlet::CLUSTERS_PER_PAGE + 5;
        let width = meshlet::CLUSTERS_PER_PAGE + 1;
        let count = leaves + width + 1;
        let mut h = Hierarchy::default();
        for id in 0..count {
            let replacement = (leaves..leaves + width).contains(&id);
            h.nodes.push(LodNode {
                center: [0.; 3],
                radius: 1.,
                error: if replacement { 1. } else { 0. },
                parent: (id < leaves).then_some(leaves as u32),
                group: if replacement { leaves } else { id } as u32,
                level: u32::from(replacement),
            });
            if id % meshlet::CLUSTERS_PER_PAGE == 0 {
                h.pages.push(Vec::new());
            }
            h.pages
                .last_mut()
                .unwrap()
                .extend([id as u8; meshlet::CLUSTER_BYTES]);
        }
        h.order_for_streaming();
        assert_streaming_order(&h);
        assert!(h.nodes[..width].iter().all(|n| n.group == 0));
        assert!(h.nodes[width].parent.is_none());
        assert!(h.nodes[width + 1..].iter().all(|n| n.parent == Some(0)));
        for (new, old) in (leaves..count).chain(0..leaves).enumerate() {
            let page = &h.pages[new / meshlet::CLUSTERS_PER_PAGE];
            let record =
                &page.as_chunks::<{ meshlet::CLUSTER_BYTES }>().0[new % meshlet::CLUSTERS_PER_PAGE];
            assert_eq!(*record, [old as u8; meshlet::CLUSTER_BYTES]);
        }
    }

    // Two tiled surfaces touch at x=SIDE. UV0 and the material slot change
    // across this seam; the shared positions must survive independent cuts.
    fn tiles(colored: bool) -> GeometryAsset {
        let mut g = GeometryAsset::unit_box(&Default::default());
        g.indices.clear();
        g.vertices.clear();
        g.submeshes.clear();
        for tile in 0..2 {
            let start = g.indices.len();
            let base = g.vertices.len() as u32;
            for y in 0..ROW {
                for x in 0..ROW {
                    let u = x as f32 / SIDE as f32;
                    let v = y as f32 / SIDE as f32;
                    g.vertices.push(GltfVertex {
                        position: [(x + tile * SIDE) as f32, y as f32, 0.],
                        normal: [0., 0., 1.],
                        tangent: [1., 0., 0., 1.],
                        uv0: [u, v],
                        uv1: [v, u],
                        color: if colored {
                            [x as u8, y as u8, 64, 255]
                        } else {
                            [255; 4]
                        },
                    });
                    if x < SIDE && y < SIDE {
                        let i = base + y * ROW + x;
                        g.indices
                            .extend([i, i + 1, i + ROW, i + ROW, i + 1, i + ROW + 1]);
                    }
                }
            }
            g.submeshes.push(GeometrySubmesh {
                first_index: start as u32,
                index_count: (g.indices.len() - start) as u32,
                local_bounds: g.local_bounds,
            });
        }
        g.vertex_count = g.vertices.len() as u32;
        g.index_count = g.indices.len() as u32;
        g
    }

    fn decode(g: &GeometryAsset, hierarchy: &Hierarchy, colored: bool) -> Vec<(usize, Vec<u32>)> {
        let mut clusters = vec![];
        for (i, page) in hierarchy.pages.iter().enumerate() {
            if i + 1 < hierarchy.pages.len() {
                assert_eq!(page.len(), meshlet::PAGE_BYTES);
            }
            for record in page.as_chunks::<4096>().0 {
                let word = |i| u32::from_le_bytes(record[i..i + 4].try_into().unwrap());
                let (stride, triangles) = if colored { (64, 3808) } else { (60, 3632) };
                assert_eq!(&record[4092..], if colored { b"VMS3" } else { b"VMS2" });
                let slot = word(32 + 56) as usize;
                let mut indices = Vec::new();
                for tri in 0..word(28) as usize {
                    let offset = triangles + tri * 4;
                    for &index in &record[offset..offset + 3] {
                        let p = 32 + stride * index as usize;
                        assert_eq!(word(p + 56) as usize, slot);
                        // UV0 disambiguates the two coincident vertices along
                        // the tile seam, even when both tiles use one material.
                        let world_x = f32::from_bits(word(p)) as u32;
                        let tile =
                            u32::from(world_x > SIDE || (world_x == SIDE && word(p + 40) == 0));
                        let x = world_x - tile * SIDE;
                        let y = f32::from_bits(word(p + 4)) as u32;
                        let id = tile * ROW * ROW + y * ROW + x;
                        let original = &g.vertices[id as usize];
                        assert_eq!(word(p + 40), original.uv0[0].to_bits());
                        assert_eq!(word(p + 44), original.uv0[1].to_bits());
                        if colored {
                            assert_eq!(&record[p + 60..p + 64], &original.color);
                        }
                        indices.push(id);
                    }
                }
                clusters.push((slot, indices));
            }
        }
        assert_eq!(clusters.len(), hierarchy.nodes.len());
        clusters
    }

    #[test]
    fn protected_material_keeps_exact_triangles_next_to_simplified_slot() {
        for colored in [false, true] {
            let g = tiles(colored);
            let baseline = build(&g).unwrap();
            let records = decode(&g, &baseline, colored);
            assert!(baseline.nodes.iter().any(|n| n.level >= 2));
            for protected in 0..2 {
                let h = build_filtered(&g, |slot| slot != protected).unwrap();
                assert_streaming_order(&h);
                let mut fixed = Vec::new();
                let mut opaque = Vec::new();
                for (node, (slot, indices)) in h.nodes.iter().zip(decode(&g, &h, colored)) {
                    if slot == protected {
                        assert_eq!((node.level, node.parent), (0, None));
                        fixed.extend(indices);
                    } else {
                        opaque.push((node.level, indices));
                    }
                }
                // Adjacent tiles can reach different depths. Every level of
                // the unprotected material must match its own baseline.
                let expected: Vec<_> = baseline
                    .nodes
                    .iter()
                    .zip(&records)
                    .filter(|(_, (slot, _))| *slot != protected)
                    .map(|(node, (_, indices))| (node.level, indices.clone()))
                    .collect();
                assert_eq!(opaque, expected);
                let sub = &g.submeshes[protected];
                let start = sub.first_index as usize;
                let sorted = |indices: &[u32]| {
                    let mut tris = indices.as_chunks::<3>().0.to_vec();
                    tris.sort_unstable();
                    tris
                };
                assert_eq!(
                    sorted(&fixed),
                    sorted(&g.indices[start..start + sub.index_count as usize])
                );
            }
        }
    }

    #[test]
    fn hierarchical_cuts_preserve_area_winding_materials_and_seams() {
        for colored in [false, true] {
            let g = tiles(colored);
            let h = build(&g).unwrap();
            let repeat = build(&g).unwrap();
            assert_streaming_order(&h);
            assert_eq!(h.nodes, repeat.nodes);
            assert_eq!(h.pages, repeat.pages);
            assert!(h.nodes.iter().any(|n| n.level >= 2));
            let clusters = decode(&g, &h, colored);
            for (i, node) in h.nodes.iter().enumerate() {
                if let Some(parent) = node.parent {
                    let p = &h.nodes[parent as usize];
                    assert!((parent as usize) < i && p.level > node.level && p.error > node.error);
                    assert!(distance(node.center, p.center) + node.radius <= p.radius);
                    assert_eq!(clusters[parent as usize].0, clusters[i].0);
                }
            }
            // Evaluate a perspective error cut from off-center. Check every
            // transition on either side of the exact switching threshold.
            let metric = |node: &LodNode| {
                node.error / (distance(node.center, [0., 12., 12.]) - node.radius).max(0.1)
            };
            let mut thresholds = vec![0.0, f32::MAX];
            thresholds.extend(h.nodes.iter().map(metric));
            thresholds.sort_by(f32::total_cmp);
            thresholds.dedup();
            let mut last = g.indices.len();
            for threshold in thresholds {
                let mut cuts = [Vec::new(), Vec::new()];
                for (node, (slot, triangles)) in h.nodes.iter().zip(&clusters) {
                    if metric(node) <= threshold
                        && node
                            .parent
                            .is_none_or(|p| metric(&h.nodes[p as usize]) > threshold)
                    {
                        cuts[*slot].extend_from_slice(triangles);
                    }
                }
                let n = cuts[0].len() + cuts[1].len();
                assert!(n <= last);
                if threshold == 0. {
                    assert_eq!(n, g.indices.len());
                }
                last = n;
                for (cut, sub) in cuts.iter().zip(&g.submeshes) {
                    let start = sub.first_index as usize;
                    assert_eq!(
                        boundary(cut),
                        boundary(&g.indices[start..start + sub.index_count as usize])
                    );
                    let mut area = 0.0;
                    for tri in cut.as_chunks::<3>().0 {
                        let [a, b, c] = tri.map(|id| g.vertices[id as usize].position);
                        let twice = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                        assert!(twice > 0., "winding {twice} {tri:?} at {threshold}");
                        area += twice;
                    }
                    assert_eq!(area, (2 * SIDE * SIDE) as f32);
                }
            }
            assert!(last <= g.indices.len() / 2);
        }
    }

    #[test]
    fn uv_seam_survives_inside_one_material() {
        let mut g = tiles(false);
        g.submeshes.truncate(1);
        g.submeshes[0].index_count = g.index_count;
        let h = build(&g).unwrap();
        assert_streaming_order(&h);
        let clusters = decode(&g, &h, false);
        let mut roots = Vec::new();
        for (node, (slot, indices)) in h.nodes.iter().zip(clusters) {
            assert_eq!(slot, 0);
            if node.parent.is_none() {
                roots.extend(indices);
            }
        }
        assert!(roots.len() < g.indices.len());
        assert_eq!(boundary(&roots), boundary(&g.indices));
    }

    #[test]
    fn paired_seams_collapse_together_without_losing_either_uv_island() {
        // Two one-cell strips. Every source vertex is on an index boundary.
        // Only the doubled vertical seam can simplify. All outside edges
        // must retain the original IDs, including UVs and vertex colors.
        for colored in [false, true] {
            let mut g = tiles(colored);
            g.indices.clear();
            for start in [SIDE - 1, ROW * ROW] {
                for y in 0..SIDE {
                    let i = start + y * ROW;
                    g.indices
                        .extend([i, i + 1, i + ROW, i + ROW, i + 1, i + ROW + 1]);
                }
            }
            g.index_count = g.indices.len() as u32;
            g.submeshes.truncate(1);
            g.submeshes[0].index_count = g.index_count;
            let h = build(&g).unwrap();
            assert_streaming_order(&h);
            let records = decode(&g, &h, colored);
            let positions: Vec<_> = (0..g.vertex_count)
                .map(|i| {
                    if i >= ROW * ROW && i % ROW == 0 {
                        i - ROW * ROW + SIDE
                    } else {
                        i
                    }
                })
                .collect();
            let mut cuts = vec![0.];
            cuts.extend(h.nodes.iter().map(|n| n.error));
            let mut smallest = g.indices.len();
            for threshold in cuts {
                let mut indices = vec![];
                for (n, (slot, triangles)) in h.nodes.iter().zip(&records) {
                    assert_eq!(*slot, 0);
                    if n.error <= threshold
                        && n.parent
                            .is_none_or(|p| h.nodes[p as usize].error > threshold)
                    {
                        indices.extend_from_slice(triangles);
                    }
                }
                smallest = smallest.min(indices.len());
                assert_eq!(
                    exterior(&indices, &positions, true),
                    exterior(&g.indices, &positions, true)
                );
                let mut area = [0.; 2];
                for tri in indices.as_chunks::<3>().0 {
                    let tile = tri[0] / (ROW * ROW);
                    assert!(tri.iter().all(|i| i / (ROW * ROW) == tile));
                    let [a, b, c] = tri.map(|i| g.vertices[i as usize].position);
                    let twice = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
                    assert!(twice > 0.);
                    area[tile as usize] += twice;
                }
                assert_eq!(area, [2. * SIDE as f32; 2]);
            }
            assert!(smallest < g.indices.len());
        }
    }

    #[test]
    fn only_opposite_unique_edge_pairs_can_join() {
        let pos = [0, 1, 2, 1, 0, 5, 0, 1, 8];
        let sides = [0, 1, 2, 3, 4, 5];
        assert_eq!(exterior(&sides, &pos, false).len(), 6);
        assert_eq!(exterior(&sides, &pos, true).len(), 4);
        // Same winding, a third incident face, and a distinct endpoint.
        assert_eq!(exterior(&[0, 1, 2, 4, 3, 5], &pos, true).len(), 6);
        assert_eq!(exterior(&[0, 1, 2, 3, 4, 5, 6, 7, 8], &pos, true).len(), 9);
        let mut split = pos;
        split[4] = 4;
        assert_eq!(exterior(&sides, &split, true).len(), 6);
    }

    #[test]
    fn invalid_geometry_fails_before_native_calls() {
        let mut g = tiles(false);
        g.indices[1] = u32::MAX;
        assert!(build(&g).is_err());
        g.indices[1] = 1;
        g.submeshes[1].first_index += 3;
        assert!(build(&g).is_err());
        g.submeshes[1].first_index -= 3;
        g.vertices[0].position[0] = f32::NAN;
        assert!(build(&g).is_err());
    }

    #[test]
    fn indexed_regrouping_keeps_shared_seam_and_protected_neighbour() {
        let g = tiles(true);
        let h = build_indexed(&g, |slot| slot == 0).unwrap();
        let second = build_indexed(&g, |slot| slot == 0).unwrap();
        assert_eq!(h.nodes, second.nodes);
        assert_eq!(h.clusters, second.clusters);
        let start = g.submeshes[1].first_index as usize;
        let mut roots = Vec::new();
        let mut children = vec![0; h.nodes.len()];
        let mut leaves = 0;
        for (id, (node, cluster)) in h.nodes.iter().zip(&h.clusters).enumerate() {
            if node.level == 0 {
                leaves += cluster.len();
            }
            if cluster[0] >= ROW * ROW {
                assert_eq!(node.level, 0);
                assert!(node.parent.is_none());
                continue;
            }
            assert!(cluster.iter().all(|&i| i < ROW * ROW));
            if let Some(p) = node.parent {
                let parent = &h.nodes[p as usize];
                assert!(p as usize > id && parent.level > node.level);
                assert!(parent.error > node.error);
                assert!(distance(parent.center, node.center) + node.radius <= parent.radius);
                children[p as usize] += 1;
            } else {
                roots.extend_from_slice(cluster);
            }
        }
        assert_eq!(leaves, g.indices.len());
        assert!(children.into_iter().any(|count| count > GROUP_SIZE));
        assert!(h.nodes.iter().any(|node| node.level >= 4));
        assert!(roots.len() < start / 4);
        let seam = |indices: &[u32]| {
            boundary(indices)
                .into_iter()
                .filter(|&(a, b, _)| a % ROW == SIDE && b % ROW == SIDE)
                .collect::<Vec<_>>()
        };
        assert_eq!(seam(&roots), seam(&g.indices[..start]));
    }

    #[test]
    fn hard_box_stays_a_leaf() {
        let g = GeometryAsset::unit_box(&Default::default());
        let h = build(&g).unwrap();
        assert_streaming_order(&h);
        assert!(!h.nodes.is_empty());
        assert!(h.nodes.iter().all(|n| n.error == 0. && n.parent.is_none()));
    }
}
