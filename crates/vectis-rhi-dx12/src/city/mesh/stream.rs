//! Per-instance top-down LOD selection. Only selected meshlets reach
//! amplification. Frustum and current-frame Hi-Z rejection still run on GPU.
use super::*;
use std::cmp::Reverse;
use std::ops::Range;
use vectis_math::Frustum;

type Address = (usize, usize);
const PER_PAGE: usize = PAGE_BYTES as usize / CLUSTER_BYTES;
const SPARSE: u32 = u32::MAX;

/// Track only decisions actually reached by the emitted cut. Comparing a
/// histogram alone would confuse objects entering/leaving view with LOD changes.
#[derive(Default)]
pub(super) struct LodHistory {
    revision: u64,
    previous: Vec<u64>,
    current: Vec<u64>,
}

impl LodHistory {
    fn record(&mut self, slot: usize, first: usize, finer: bool) {
        // Instance slots are u32, cluster IDs are at most 24 bits.
        self.current
            .push(((slot as u64) << 32) | ((first as u64) << 1) | u64::from(finer));
    }

    fn finish(&mut self, revision: u64) -> [u32; 2] {
        let mut changes = [0; 2];
        self.current.sort_unstable();
        if revision == self.revision {
            let mut old = self.previous.iter().copied().peekable();
            for &new in &self.current {
                while old.peek().is_some_and(|&v| (v >> 1) < (new >> 1)) {
                    old.next();
                }
                if old.peek() == Some(&(new ^ 1)) {
                    let direction = if new & 1 != 0 { 0 } else { 1 };
                    changes[direction] += 1;
                }
            }
        }
        self.revision = revision;
        std::mem::swap(&mut self.previous, &mut self.current);
        self.current.clear();
        changes
    }
}

#[derive(Default)]
pub(super) struct Index {
    trees: Vec<Tree>,
    offsets: Vec<usize>,
}
#[derive(Default)]
struct Tree {
    groups: Vec<Group>,
    roots: usize,
    // Consecutive independent leaves on the same page have no LOD choice.
    // CPU traversal can test their page once; GPU culling stays per cluster.
    root_runs: Vec<Range<usize>>,
}
impl Tree {
    fn root_pages(&self, total: usize) -> usize {
        if self.roots == 0 {
            total
        } else {
            self.groups[self.roots - 1].nodes.end.div_ceil(PER_PAGE)
        }
    }

    fn group_roots(&mut self, nodes: &[ClusterNode]) {
        let mut start = 0;
        while start < self.roots {
            let first = self.groups[start].nodes.start;
            let mut end = start + 1;
            if nodes[first].level == 0 {
                while end < self.roots {
                    let next = self.groups[end].nodes.start;
                    if next / PER_PAGE != first / PER_PAGE || nodes[next].level != 0 {
                        break;
                    }
                    end += 1;
                }
            }
            self.root_runs.push(start..end);
            start = end;
        }
    }
}
struct Group {
    nodes: Range<usize>,
    children: Range<usize>,
}

impl Index {
    fn build(lib: &Library) -> Result<Self> {
        let mut trees = Vec::with_capacity(lib.mesh_pages.len());
        let mut offsets = vec![0];
        for (k, pages) in lib.mesh_pages.iter().enumerate() {
            let bounds = &lib.cluster_pages[k];
            ensure!(
                !pages.is_empty() && bounds.len() == pages.len(),
                "missing cluster page bounds"
            );
            offsets.push(offsets[k] + pages.len());
            let nodes = &lib.cluster_lods[k];
            let mut tree = Tree::default();
            if !nodes.is_empty() {
                ensure!(
                    nodes.len()
                        == (pages.len() - 1) * PER_PAGE + bounds.last().unwrap().count as usize,
                    "invalid cluster stream length"
                );
                let mut by_node = vec![usize::MAX; nodes.len()];
                let mut first = 0;
                while first < nodes.len() {
                    let n = &nodes[first];
                    ensure!(
                        n.group as usize == first && n.level <= 8,
                        "invalid cluster group"
                    );
                    let mut end = first + 1;
                    while end < nodes.len() && nodes[end].group == n.group {
                        end += 1;
                    }
                    let index = tree.groups.len();
                    if let Some(parent) = n.parent {
                        ensure!((parent as usize) < first, "out-of-order cluster parent");
                        let p = by_node[parent as usize];
                        ensure!(
                            p < index && n.level < nodes[parent as usize].level,
                            "invalid cluster parent"
                        );
                        let children = &mut tree.groups[p].children;
                        if children.start == children.end {
                            *children = index..index;
                        }
                        ensure!(children.end == index, "non-contiguous child groups");
                        children.end += 1;
                    } else {
                        ensure!(tree.roots == index, "cluster roots must be contiguous");
                        tree.roots += 1;
                    }
                    by_node[first] = index;
                    tree.groups.push(Group {
                        nodes: first..end,
                        children: 0..0,
                    });
                    first = end;
                }
            }
            tree.group_roots(nodes);
            trees.push(tree);
        }
        Ok(Self { trees, offsets })
    }
}

// Transform bounds into the same camera-relative space as transformVertex.
// Computing the axes once per instance avoids rotating eight corners per page.
struct Placement {
    origin: [f32; 3],
    axes: [[f32; 3]; 3],
    scale: f32,
    margin: f32,
}
impl Placement {
    fn new(i: &Instance, origin: [f32; 4]) -> Self {
        let [x, y, z, w] = i.rotation;
        let mut axes = [
            [
                1. - 2. * (y * y + z * z),
                2. * (x * y - z * w),
                2. * (x * z + y * w),
            ],
            [
                2. * (x * y + z * w),
                1. - 2. * (x * x + z * z),
                2. * (y * z - x * w),
            ],
            [
                2. * (x * z - y * w),
                2. * (y * z + x * w),
                1. - 2. * (x * x + y * y),
            ],
        ];
        for row in &mut axes {
            for (a, scale) in row.iter_mut().zip(i.scale) {
                *a *= scale;
            }
        }
        Self {
            origin: std::array::from_fn(|k| origin[k] + i.position[k]),
            axes,
            scale: i.scale.into_iter().map(f32::abs).fold(0., f32::max),
            margin: 1e-5 * (1. + i.position.into_iter().map(f32::abs).sum::<f32>()),
        }
    }
    fn center(&self, local: [f32; 3]) -> [f32; 3] {
        std::array::from_fn(|k| {
            let [a, b, c] = self.axes[k];
            self.origin[k] + ((a * local[0] + b * local[1]) + c * local[2])
        })
    }
    fn padding(&self, local: [f32; 3]) -> f32 {
        self.margin + 1e-5 * self.scale * local.into_iter().map(f32::abs).sum::<f32>()
    }
    fn visible(&self, page: &ClusterPage, f: &Frustum) -> bool {
        let pad = self.padding(page.center);
        let extent = self.axes.map(|row| {
            let [a, b, c] = row.map(f32::abs);
            pad + 1.00002 * (a * page.extent[0] + b * page.extent[1] + c * page.extent[2])
        });
        f.classify(self.center(page.center), extent, false)
            .is_some()
    }
    fn pixels(&self, n: &ClusterNode, f: &Frustum) -> Option<f32> {
        let c = self.center(n.center);
        let r = self.scale * n.radius;
        f.classify(c, [r * 1.00002 + self.padding(n.center); 3], false)?;
        if n.level == 0 {
            return Some(0.);
        }
        let mut depth = 1.;
        if f.lod[3] == 1. {
            depth = vectis_math::camera::dot3(f.planes[4], c) - r;
            if depth <= f.lod[2] {
                return Some(f32::INFINITY);
            }
        }
        Some(0.5 * f.lod[0] * self.scale * n.error / depth)
    }
}

struct Visit {
    first: usize,
    end: usize,
    // Depth-first range, including the replacement and its child alternatives.
    next: usize,
    level: u32,
}
impl Visit {
    fn pages(&self) -> Range<usize> {
        self.first / PER_PAGE..self.end.div_ceil(PER_PAGE)
    }
}
struct Draw {
    key: usize,
    slot: usize,
    visits: Range<usize>,
}
#[derive(Default)]
struct Plan {
    // Includes instances behind the camera, restricted to loaded cells.
    active: Vec<bool>,
    active_pages: usize,
    draws: Vec<Draw>,
    visits: Vec<Visit>,
    // Sort smaller tree depths first, then the largest projected errors.
    refine: Vec<(u32, Reverse<u32>, usize, usize)>,
    slots: usize,
}
struct Walk<'a> {
    tree: &'a Tree,
    nodes: &'a [ClusterNode],
    transform: Placement,
    f: &'a Frustum,
    error: f32,
    key: usize,
}
impl Walk<'_> {
    fn visit(&self, id: usize, depth: u32, plan: &mut Plan, stats: &mut MeshStats) {
        let g = &self.tree.groups[id];
        let n = &self.nodes[g.nodes.start];
        stats.traversal_groups += 1;
        let Some(px) = self.transform.pixels(n, self.f) else {
            return;
        };
        let at = plan.visits.len();
        plan.visits.push(Visit {
            first: g.nodes.start,
            end: g.nodes.end,
            next: at + 1,
            // A leaf without a parent has no alternate representation, even
            // when other slots in this mesh have a hierarchy.
            level: if n.level == 0 && n.parent.is_none() {
                0
            } else {
                n.level + 1
            },
        });
        if !g.children.is_empty() && (self.error == 0. || px > self.error) {
            for child in g.children.clone() {
                self.visit(child, depth + 1, plan, stats);
            }
            if plan.visits.len() == at + 1 {
                // Every finer child is outside the frustum.
                plan.visits.pop();
            } else {
                plan.visits[at].next = plan.visits.len();
                plan.refine
                    .push((depth, Reverse(px.to_bits()), self.key, at));
            }
        }
    }
}

impl Plan {
    fn new(
        index: &Index,
        s: &Storage,
        v: &View,
        f: &Frustum,
        origins: &[[f32; 4]],
        stats: &mut MeshStats,
    ) -> Result<Self> {
        let mut plan = Self {
            active: vec![false; index.trees.len()],
            ..Default::default()
        };
        for &(slot, ref inst) in s.records.values() {
            plan.slots = plan.slots.max(slot as usize + 1);
            let key = inst.draws[0].reserved as usize;
            let tree = index
                .trees
                .get(key)
                .context("missing virtual geometry key")?;
            if !plan.active[key] {
                plan.active[key] = true;
                plan.active_pages += index.offsets[key + 1] - index.offsets[key];
            }
            if inst.reference(slot, origins, f).is_none() {
                continue;
            }
            let transform = Placement::new(inst, origins[inst.chunk as usize]);
            let start = plan.visits.len();
            if tree.groups.is_empty() {
                for (id, p) in s.library.cluster_pages[key].iter().enumerate() {
                    if transform.visible(p, f) {
                        let first = id * PER_PAGE;
                        plan.visits.push(Visit {
                            first,
                            end: first + p.count as usize,
                            next: plan.visits.len() + 1,
                            level: 0,
                        });
                    }
                }
            } else {
                stats.hierarchy_groups += tree.groups.len() as u32;
                let nodes = &s.library.cluster_lods[key];
                let walk = Walk {
                    tree,
                    nodes,
                    transform,
                    f,
                    error: v.cluster_lod_error,
                    key,
                };
                for run in &tree.root_runs {
                    if run.len() == 1 {
                        walk.visit(run.start, 0, &mut plan, stats);
                        continue;
                    }
                    stats.traversal_groups += 1;
                    let first = tree.groups[run.start].nodes.start;
                    let page = &s.library.cluster_pages[key][first / PER_PAGE];
                    if walk.transform.visible(page, f) {
                        plan.visits.push(Visit {
                            first,
                            end: tree.groups[run.end - 1].nodes.end,
                            next: plan.visits.len() + 1,
                            level: 0,
                        });
                    }
                }
                stats.lod_skipped = stats.lod_skipped.saturating_add(nodes.len() as u32);
            }
            plan.draws.push(Draw {
                key,
                slot: slot as usize,
                visits: start..plan.visits.len(),
            });
        }
        Ok(plan)
    }
}

#[derive(Default, Clone, Copy)]
struct Demand {
    requested: bool,
    wanted: bool,
    present: bool,
    descriptor: u32,
}

struct Selection {
    pages: Vec<Demand>,
    ordered: Vec<Address>,
}
impl Plan {
    fn choose(
        &mut self,
        index: &Index,
        capacity: usize,
        stats: &mut MeshStats,
    ) -> Result<Selection> {
        let mut pages = vec![Demand::default(); *index.offsets.last().unwrap()];
        let mut ordered = vec![];
        for d in &self.draws {
            let k = d.key;
            let mut i = d.visits.start;
            while i < d.visits.end {
                for page in self.visits[i].pages() {
                    let p = &mut pages[index.offsets[k] + page];
                    if !p.wanted {
                        p.requested = true;
                        p.wanted = true;
                        ordered.push((k, page));
                    }
                }
                i = self.visits[i].next;
            }
        }
        stats.required_pages = ordered.len() as u32;
        ensure!(ordered.len()<=capacity,
            "mesh page budget exhausted: {} bytes required for visible roots and unsimplified geometry, {} available",
            ordered.len() as u64*PAGE_BYTES,stats.budget);
        // Admit an entire refinement at once. A partial admission could
        // starve another sibling set without replacing even one parent.
        self.refine.sort_unstable();
        let mut bundle = vec![];
        for &(_, _, k, i) in &self.refine {
            let base = index.offsets[k];
            let parent = &self.visits[i];
            let reachable = parent.pages().all(|page| pages[base + page].wanted);
            bundle.clear();
            let mut j = i + 1;
            while j < parent.next {
                for page in self.visits[j].pages() {
                    let p = &mut pages[base + page];
                    p.requested = true;
                    if !p.wanted && bundle.last() != Some(&page) {
                        bundle.push(page);
                    }
                }
                j = self.visits[j].next;
            }
            if reachable && ordered.len() + bundle.len() <= capacity {
                for &page in &bundle {
                    pages[base + page].wanted = true;
                    ordered.push((k, page));
                }
            }
        }
        stats.requested_pages = pages.iter().filter(|p| p.requested).count() as u32;
        Ok(Selection { pages, ordered })
    }

    fn emit(
        &self,
        index: &Index,
        pages: &[Demand],
        stats: &mut MeshStats,
        mut history: Option<&mut LodHistory>,
    ) -> Result<Vec<u32>> {
        // One stream per active instance slot. Pairs store (stable cluster ID
        // with level+1 or zero for fixed clusters in its high byte, descriptor).
        let mut table = vec![0; 1 + 2 * self.slots];
        table[0] = SPARSE;
        for d in &self.draws {
            let base = index.offsets[d.key];
            let start = table.len();
            let mut i = d.visits.start;
            while i < d.visits.end {
                let v = &self.visits[i];
                if v.next > i + 1 {
                    let mut j = i + 1;
                    while j < v.next && self.visits[j].pages().all(|p| pages[base + p].present) {
                        j = self.visits[j].next;
                    }
                    if j == v.next {
                        // All direct child groups have a complete representation.
                        if let Some(h) = history.as_deref_mut() {
                            h.record(d.slot, v.first, true);
                        }
                        i += 1;
                        continue;
                    }
                    stats.fallback_groups += 1;
                }
                if v.level > 1 {
                    if let Some(h) = history.as_deref_mut() {
                        h.record(d.slot, v.first, false);
                    }
                }
                if !index.trees[d.key].groups.is_empty() {
                    stats.lod_skipped = stats.lod_skipped.saturating_sub((v.end - v.first) as u32);
                }
                for cluster in v.first..v.end {
                    let p = &pages[base + cluster / PER_PAGE];
                    ensure!(
                        p.present && cluster < 1 << 24,
                        "invalid sparse meshlet reference"
                    );
                    table.push((v.level << 24) | cluster as u32);
                    table.push(p.descriptor);
                }
                i = v.next;
            }
            let count = (table.len() - start) / 2;
            ensure!(
                count <= 65535 * 32,
                "cluster cut exceeds amplification limit"
            );
            table[1 + d.slot * 2] = u32::try_from(start)?;
            table[2 + d.slot * 2] = count as u32;
        }
        stats.page_table_bytes = table.len() as u64 * 4;
        Ok(table)
    }
}

#[derive(PartialEq)]
struct Stamp {
    live_cache: bool,
    camera: Camera,
    size: [u32; 2],
    error: f32,
    revision: u64,
    budget: u64,
}
pub(super) struct Stable {
    stamp: Stamp,
    table: Arc<Table>,
    pinned: Arc<[Arc<Page>]>,
    stats: MeshStats,
}

// A camera cut may temporarily need space still referenced by pending frames.
// Only retry this condition, never real capacity or I/O failures.
#[derive(Debug)]
pub(in crate::city) struct AwaitRetirement;
impl std::fmt::Display for AwaitRetirement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("mesh page budget occupied by in-flight geometry")
    }
}
impl std::error::Error for AwaitRetirement {}

impl Cache {
    pub(super) fn stream(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        v: &View,
        origins: &[[f32; 4]],
        mut source: Option<&mut (dyn MeshPageSource + 'static)>,
        completed: u64,
    ) -> Result<Flight> {
        let blocking = v.capture || v.wait_for_mesh_detail;
        let live_cache = !blocking && v.display.is_some() && source.is_none();
        let stamp = Stamp {
            live_cache,
            camera: v.camera,
            size: [v.width, v.height],
            error: v.cluster_lod_error,
            revision: s.active_revision,
            budget: v.mesh_budget,
        };
        let track = v.display == Some(DisplayMode::Lod);
        if !track {
            self.lod_history.borrow_mut().previous.clear();
        }
        if let Some(stable) = self.stable.borrow().as_ref().filter(|p| p.stamp == stamp) {
            let mut stats = stable.stats.clone();
            stats.uploads = 0;
            stats.evictions = 0;
            stats.read_bytes = 0;
            stats.reuploads = 0;
            stats.traversal_groups = 0;
            stats.lod_changes = [0; 2];
            return Ok(Flight {
                packed_cut: None,
                table: stable.table.clone(),
                pinned: stable.pinned.clone(),
                storage_fence: self.pending_storage_wait.borrow().clone(),
                fallback: BTreeSet::new(),
                stats,
            });
        }
        self.stable.borrow_mut().take();
        if self.index.get().is_none() {
            let _ = self.index.set(Index::build(&s.library)?);
        }
        let index = self.index.get().unwrap();
        let mut stats = MeshStats {
            streaming: true,
            budget: v.mesh_budget,
            ..Default::default()
        };
        let f = v.validate()?;
        let mut plan = Plan::new(index, s, v, &f, origins, &mut stats)?;
        let capacity = usize::try_from(v.mesh_budget / PAGE_BYTES)?;
        let mut choice = plan.choose(index, capacity, &mut stats)?;
        // Keep recently used details only when even the worst cut of the
        // loaded cells fits. A turn must not evict the street just behind us.
        let retain_active = live_cache && plan.active_pages <= capacity;
        if !retain_active {
            self.warm_revision.set(None);
        }
        // Finish any background allocations for the old working set before
        // reserving pages for a new revision or a blocking capture.
        let mut work = self.prefetch.borrow_mut();
        if work.as_ref().is_some_and(|w| {
            w.revision.is_some() && (!retain_active || w.revision != Some(s.active_revision))
        }) {
            work.take();
        }
        drop(work);
        let mut pages = self.pages.borrow_mut();
        let already_warm = self.warm_revision.get() == Some(s.active_revision);
        let mut retired = vec![];
        if !already_warm {
            pages.retain(|&(k, id), p| {
                if (retain_active && plan.active[k]) || choice.pages[index.offsets[k] + id].wanted {
                    return true;
                }
                if Arc::strong_count(p) > 1 {
                    stats.pending_bytes += p.aligned_bytes;
                    return true;
                }
                stats.evictions += 1;
                if let Some(lease) = p.lease_id {
                    retired.push((lease, p.last_graphics_fence.load(Ordering::Relaxed)));
                }
                false
            });
        }
        if let Some(src) = source.as_mut() {
            for (id, fence) in retired {
                src.retire_page(id, fence);
            }
            src.collect_retired(completed)?;
        }
        let mut missing = vec![];

        let warm = retain_active && stats.pending_bytes == 0 && !already_warm;
        let root_count =
            |k: usize| index.trees[k].root_pages(index.offsets[k + 1] - index.offsets[k]);
        let mut deferred = vec![];
        for (rank, &a) in choice.ordered.iter().enumerate() {
            if pages.contains_key(&a) {
                continue;
            }
            let required = rank < stats.required_pages as usize || (warm && a.1 < root_count(a.0));
            if pages.len() + missing.len() + deferred.len() >= capacity {
                if required {
                    return Err(AwaitRetirement.into());
                }
                break;
            }
            if required {
                missing.push((a, i32::MAX));
            } else if blocking || source.is_some() {
                if !blocking && missing.len() >= 4 {
                    break;
                }
                missing.push((a, i32::MAX - 1 - rank as i32));
            } else {
                deferred.push(a);
            }
        }
        // Cover unseen directions once per active set, never the whole world.
        // The root prefix includes every non-replaceable cluster. The last
        // root page may also contain some leaves. All other detail is streamed.
        if warm {
            for (k, &active) in plan.active.iter().enumerate() {
                if !active {
                    continue;
                }
                for id in 0..root_count(k) {
                    if !choice.pages[index.offsets[k] + id].wanted && !pages.contains_key(&(k, id))
                    {
                        missing.push(((k, id), i32::MAX));
                    }
                }
            }
            ensure!(
                pages.len() + missing.len() + deferred.len() <= capacity,
                "warm root set exceeded mesh budget"
            );
        }
        let base = s.view_base + lighting::LIGHT_VIEWS + store::VIEW_EXTRA_SRVS;
        let offsets: Vec<_> = index.offsets.iter().map(|&o| base + o as u32).collect();
        self.upload(d, s, source, missing, &offsets, &mut pages, &mut stats)?;
        if warm {
            self.warm_revision.set(Some(s.active_revision));
        }
        if !blocking {
            self.pump(d, s, &deferred, &offsets, &mut pages, &mut stats)?;
        }
        let mut pinned = Vec::with_capacity(choice.ordered.len());
        for &(k, id) in &choice.ordered {
            if let Some(p) = pages.get(&(k, id)) {
                ensure!(
                    p.clusters == s.library.cluster_pages[k][id].count,
                    "cluster page record count mismatch"
                );
                let status = &mut choice.pages[index.offsets[k] + id];
                status.present = true;
                status.descriptor = offsets[k] + id as u32;
                pinned.push(p.clone());
            }
        }
        stats.missing_pages = stats.requested_pages - pinned.len() as u32;
        let reserved = self
            .prefetch
            .borrow()
            .as_ref()
            .map_or(0, Prefetch::reserved_bytes);
        stats.resident_bytes = pages.values().map(|p| p.aligned_bytes).sum::<u64>() + reserved;
        ensure!(
            stats.resident_bytes <= v.mesh_budget,
            "mesh page allocation exceeded budget"
        );
        let mut history = self.lod_history.borrow_mut();
        history.current.clear();
        let data = plan.emit(
            index,
            &choice.pages,
            &mut stats,
            track.then_some(&mut *history),
        )?;
        let table = self.table(d, data)?;
        if track {
            stats.lod_changes = history.finish(s.active_revision);
        }
        let pinned: Arc<[_]> = pinned.into();
        if stats.pending_bytes == 0 && reserved == 0 && pinned.len() == choice.ordered.len() {
            *self.stable.borrow_mut() = Some(Stable {
                stamp,
                table: table.clone(),
                pinned: pinned.clone(),
                stats: stats.clone(),
            });
        }
        Ok(Flight {
            packed_cut: None,
            table,
            pinned,
            storage_fence: self.pending_storage_wait.borrow().clone(),
            fallback: BTreeSet::new(),
            stats,
        })
    }
}

// When all active pages fit, reserve space up front and prepare independent
// upload buffers off the submission thread. Only that thread owns descriptors.
// Tight budgets prefetch CPU bytes only, so canceled reads cannot evict a root.
enum Prepared {
    Bytes(Vec<u8>),
    Buffer(Page),
}
pub(super) struct Prefetch {
    request: Option<mpsc::Sender<Vec<(Address, String)>>>,
    ready: mpsc::Receiver<(Address, Result<Prepared>)>,
    worker: Option<thread::JoinHandle<()>>,
    revision: Option<u64>,
    pending: usize,
}
impl Prefetch {
    pub(super) fn reserved_bytes(&self) -> u64 {
        if self.revision.is_some() {
            self.pending as u64 * PAGE_BYTES
        } else {
            0
        }
    }
    fn new(root: PathBuf, device: &ID3D12Device, revision: Option<u64>) -> Result<Self> {
        let device = device.clone();
        let (send, recv) = mpsc::channel::<Vec<(Address, String)>>();
        let (done, ready) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("cluster-detail".into())
            .spawn(move || {
                while let Ok(batch) = recv.recv() {
                    for (a, hash) in batch {
                        let result = if revision.is_some() {
                            load(&device, &root, &hash).map(Prepared::Buffer)
                        } else {
                            read_page(&root, &hash).map(Prepared::Bytes)
                        };
                        if done.send((a, result)).is_err() {
                            return;
                        }
                    }
                }
            })?;
        Ok(Self {
            request: Some(send),
            ready,
            worker: Some(worker),
            revision,
            pending: 0,
        })
    }
}
impl Drop for Prefetch {
    fn drop(&mut self) {
        self.request.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl Cache {
    fn pump(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        detail: &[Address],
        offsets: &[u32],
        pages: &mut BTreeMap<Address, Arc<Page>>,
        stats: &mut MeshStats,
    ) -> Result<()> {
        let mut work = self.prefetch.borrow_mut();
        let revision = self.warm_revision.get();
        if work.as_ref().is_some_and(|w| w.revision != revision) {
            work.take();
        }
        if work.is_none() {
            if detail.is_empty() {
                return Ok(());
            }
            *work = Some(Prefetch::new(
                s.library.root.join("shared/meshlets"),
                d,
                revision,
            )?);
        }
        let work = work.as_mut().unwrap();
        // Keep a burst of completed disk reads from turning into a long
        // series of committed-resource allocations on one presentation frame.
        let start = std::time::Instant::now();
        while work.pending > 0 {
            let (a, result) = match work.ready.try_recv() {
                Ok(r) => r,
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    anyhow::bail!("cluster prefetch worker stopped")
                }
            };
            work.pending -= 1;
            if revision.is_none() && !detail.contains(&a) {
                continue;
            }
            let page = match result? {
                Prepared::Bytes(bytes) => page_from_bytes(d, &bytes)?,
                Prepared::Buffer(page) => page,
            };
            ensure!(!pages.contains_key(&a), "duplicate meshlet page upload");
            ensure!(
                page.clusters == s.library.cluster_pages[a.0][a.1].count,
                "prefetched meshlet count mismatch"
            );
            publish(d, s, &page, offsets[a.0] + a.1 as u32, stats);
            if !self.seen.borrow_mut().insert(a) {
                stats.reuploads += 1;
            }
            pages.insert(a, Arc::new(page));
            if revision.is_none() && start.elapsed() >= std::time::Duration::from_micros(800) {
                break;
            }
        }
        if work.pending == 0 {
            let batch: Vec<_> = detail
                .iter()
                .copied()
                .filter(|a| !pages.contains_key(a))
                .take(16)
                .map(|a| (a, s.library.mesh_pages[a.0][a.1].clone()))
                .collect();
            if !batch.is_empty() {
                work.pending = batch.len();
                work.request
                    .as_ref()
                    .unwrap()
                    .send(batch)
                    .context("queue cluster detail")?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_runs_stop_at_page_boundaries_and_replacements() {
        let mut tree = Tree {
            roots: 21,
            ..Default::default()
        };
        let mut nodes = Vec::new();
        for i in 0..tree.roots {
            nodes.push(ClusterNode {
                group: i as u32,
                center: [0.; 3],
                radius: 1.,
                level: u32::from(i == 18),
                parent: None,
                error: if i == 18 { 0.5 } else { 0. },
            });
            tree.groups.push(Group {
                nodes: i..i + 1,
                children: 0..0,
            });
        }
        tree.group_roots(&nodes);
        assert_eq!(tree.root_runs, [0..16, 16..18, 18..19, 19..21]);
        assert_eq!(tree.root_pages(6), 2);
        assert_eq!(Tree::default().root_pages(6), 6);
    }

    // A sibling and a replacement crossing the 16-record boundary. Two
    // instances share all three pages but have independent dispatch lists.
    #[test]
    fn sparse_cut_never_draws_a_partial_sibling_set() -> Result<()> {
        let index = Index {
            trees: vec![Tree {
                groups: vec![
                    Group {
                        nodes: 0..1,
                        children: 1..3,
                    },
                    Group {
                        nodes: 16..17,
                        children: 3..3,
                    },
                    Group {
                        nodes: 31..33,
                        children: 3..3,
                    },
                ],
                roots: 1,
                root_runs: Vec::new(),
            }],
            offsets: vec![0, 3],
        };
        let mut plan = Plan {
            slots: 4,
            ..Default::default()
        };
        for slot in [1, 3] {
            let start = plan.visits.len();
            let end = start + 3;
            plan.draws.push(Draw {
                key: 0,
                slot,
                visits: start..end,
            });
            plan.visits.extend([
                Visit {
                    first: 0,
                    end: 1,
                    next: end,
                    level: 3,
                },
                Visit {
                    first: 16,
                    end: 17,
                    next: start + 2,
                    level: 2,
                },
                Visit {
                    first: 31,
                    end: 33,
                    next: end,
                    level: 2,
                },
            ]);
            plan.refine.push((0, Reverse(1), 0, start));
        }
        let mut stats = MeshStats::default();
        let limited = plan.choose(&index, 2, &mut stats)?;
        assert_eq!(limited.ordered, [(0, 0)]);
        assert_eq!((stats.required_pages, stats.requested_pages), (1, 3));
        let mut full = plan.choose(&index, 3, &mut stats)?;
        assert_eq!(full.ordered, [(0, 0), (0, 1), (0, 2)]);
        for (i, p) in full.pages.iter_mut().enumerate() {
            p.present = i != 2;
            p.descriptor = 100 + i as u32;
        }
        let mut history = LodHistory::default();
        let coarse = plan.emit(&index, &full.pages, &mut stats, Some(&mut history))?;
        assert_eq!(history.finish(3), [0, 0]);
        assert_eq!(stats.fallback_groups, 2);
        assert_eq!((coarse[2], coarse[4], coarse[6], coarse[8]), (0, 1, 0, 1));
        assert_eq!(&coarse[9..], &[3 << 24, 100, 3 << 24, 100]);
        full.pages[2].present = true;
        stats.fallback_groups = 0;
        let fine = plan.emit(&index, &full.pages, &mut stats, Some(&mut history))?;
        assert_eq!(history.finish(3), [2, 0]);
        history.record(3, 0, false);
        history.record(2, 0, false); // first appearance, slot 1 left the frustum
        assert_eq!(history.finish(3), [0, 1]);
        history.record(3, 0, true);
        assert_eq!(history.finish(4), [0, 0]); // reused slot in a different scene revision
        assert_eq!(stats.fallback_groups, 0);
        assert_eq!((fine[4], fine[8]), (3, 3));
        assert_eq!(
            &fine[9..15],
            &[2 << 24 | 16, 101, 2 << 24 | 31, 101, 2 << 24 | 32, 102]
        );
        assert_eq!(&fine[9..15], &fine[15..]);
        Ok(())
    }
}
