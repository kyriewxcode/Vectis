//! Directional virtual shadow maps for the immutable, origin-zero packed city.
//! Physical pages stay in sun space across camera motion. Only receiver demand
//! depends on the frustum. The caster index must include off-camera geometry.
mod pages;

use super::*;
use std::sync::Arc;
use vectis_render::metrics::VsmStats;
use windows::Win32::Foundation::RECT;

const PAGE: u32 = 128;
// The two outer clipmaps (>= 50 cm per texel) use always-resident alpha mips.
const STREAMED_MASK_LEVELS: usize = 2;
// Cap interactive streaming VSM page updates per frame so camera flights never spike.
const INTERACTIVE_MAX_VSM_UPDATES: usize = 20;
pub(super) const SIDE: u32 = PAGE * 32;
pub(super) const OFFSET: usize = 688;
const TABLE: usize = OFFSET + 16 + 4 * 16;
const RECTS: usize = TABLE + 1024 * 4;
pub(super) const PACKED_AUX: usize = RECTS + 1024 * 16;
pub(super) const VIEW_BYTES: usize = (PACKED_AUX + 16).next_multiple_of(256);

#[derive(Clone, Copy)]
pub(super) struct Projection {
    east: [f32; 3],
    south: [f32; 3],
    sun: [f32; 3],
    cascades: [[f32; 4]; 4],
}

struct Demand {
    origins: [[i32; 2]; 4],
    constants: [[f32; 4]; 4],
    wanted: [bool; 1024],
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Projection {
    pub(super) fn new(l: &lighting::LightFrame, sun: [f32; 3]) -> Self {
        Self {
            east: [l.east[0], l.east[1], l.east[2]],
            south: [-l.north[0], -l.north[1], -l.north[2]],
            sun,
            cascades: l.cascades,
        }
    }

    fn demand(&self, eye: vectis_math::DVec3, planes: &[[f32; 4]; 6]) -> Demand {
        let project = |a: [f32; 3]| eye.x * a[0] as f64 + eye.y * a[1] as f64 + eye.z * a[2] as f64;
        let (ex, ey) = (project(self.east), project(self.south));
        let mut d = Demand {
            origins: [[0; 2]; 4],
            constants: [[0.; 4]; 4],
            wanted: [false; 1024],
        };
        // The sky pass also shades ground beyond the far plane. Intersect a
        // page-sized prism parallel to the sun with just the four side planes.
        let sides: [[f32; 4]; 4] = std::array::from_fn(|i| {
            let p = planes[i];
            let n = [p[0], p[1], p[2]];
            [
                dot(n, self.east),
                dot(n, self.south),
                dot(n, self.sun),
                p[3],
            ]
        });
        for (level, [cx, cy, inv_radius, texel]) in self.cascades.into_iter().enumerate() {
            let span = texel * PAGE as f32;
            let base = |v: f64| {
                ((v / span as f64).floor() as i32)
                    .saturating_sub(8)
                    .min(i32::MAX - 16)
            };
            let origin = [base(ex + cx as f64), base(ey - cy as f64)];
            d.origins[level] = origin;
            let ox = (origin[0] as f64 * span as f64 - ex) as f32;
            let oy = (origin[1] as f64 * span as f64 - ey) as f32;
            d.constants[level] = [ox, -oy, project(self.sun) as f32, 0.];
            // Cover the normal offset, rotated PCF footprint and rounding.
            let pad = span * 0.5 + 6. * texel;
            for j in 0..256 {
                let x = ox + ((j % 16) as f32 + 0.5) * span;
                let y = oy + ((j / 16) as f32 + 0.5) * span;
                if (x - cx).abs().max((y + cy).abs()) > inv_radius.recip() + pad {
                    continue;
                }
                let (mut enter, mut leave) = (f32::NEG_INFINITY, f32::INFINITY);
                for &[a, b, slope, w] in &sides {
                    let dist = x * a + y * b + w + pad * (a.abs() + b.abs());
                    if slope > 1e-5 {
                        enter = enter.max(-dist / slope);
                    } else if slope < -1e-5 {
                        leave = leave.min(-dist / slope);
                    } else if slope == 0. && dist < 0. {
                        leave = f32::NEG_INFINITY;
                        enter = f32::INFINITY;
                    }
                }
                d.wanted[level * 256 + j] = enter <= leave + 0.01;
            }
        }
        d
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Bounds(pub(super) [f32; 4]);

impl Bounds {
    fn overlaps(self, other: Self) -> bool {
        let [x, y, r, b] = self.0;
        let [u, v, s, t] = other.0;
        x <= s && y <= t && u <= r && v <= b
    }
}

fn project_instance_bounds(
    origin: vectis_math::DVec3,
    inst: &Instance,
    proj: &Projection,
) -> Bounds {
    let world_center = [
        origin.x + f64::from(inst.center[0]),
        origin.y + f64::from(inst.center[1]),
        origin.z + f64::from(inst.center[2]),
    ];
    let axis = |a: [f32; 3]| {
        let c = world_center[0] * f64::from(a[0])
            + world_center[1] * f64::from(a[1])
            + world_center[2] * f64::from(a[2]);
        let r = f64::from(dot(a.map(f32::abs), inst.extent)) + 0.01;
        ((c - r) as f32, (c + r) as f32)
    };
    let (x, r) = axis(proj.east);
    let (y, b) = axis(proj.south);
    Bounds([x, y, r, b])
}

pub(super) fn project_world_aabb(
    bounds_min: vectis_math::DVec3,
    bounds_max: vectis_math::DVec3,
    proj: &Projection,
) -> Bounds {
    let center = [
        0.5 * (bounds_min.x + bounds_max.x),
        0.5 * (bounds_min.y + bounds_max.y),
        0.5 * (bounds_min.z + bounds_max.z),
    ];
    let extent = [
        0.5 * (bounds_max.x - bounds_min.x).abs(),
        0.5 * (bounds_max.y - bounds_min.y).abs(),
        0.5 * (bounds_max.z - bounds_min.z).abs(),
    ];
    let axis = |a: [f32; 3]| {
        let c = center[0] * f64::from(a[0])
            + center[1] * f64::from(a[1])
            + center[2] * f64::from(a[2]);
        let r = extent[0] * f64::from(a[0].abs())
            + extent[1] * f64::from(a[1].abs())
            + extent[2] * f64::from(a[2].abs())
            + 0.05;
        ((c - r) as f32, (c + r) as f32)
    };
    let (x, r) = axis(proj.east);
    let (y, b) = axis(proj.south);
    Bounds([x, y, r, b])
}

fn invalidate_aabb_region(
    pages: &mut pages::Cache,
    proj: &Projection,
    bounds: Bounds,
    level_count: usize,
) -> u64 {
    let Bounds([x, y, r, b]) = bounds;
    let mut invalidated = 0u64;
    for (level, c) in proj
        .cascades
        .iter()
        .enumerate()
        .take(level_count.min(proj.cascades.len()))
    {
        let span = f64::from(c[3]) * f64::from(PAGE);
        let rect = [
            (f64::from(x) / span).floor() as i32,
            (f64::from(y) / span).floor() as i32,
            (f64::from(r) / span).floor() as i32,
            (f64::from(b) / span).floor() as i32,
        ];
        invalidated += u64::from(pages.invalidate_region(level, rect));
    }
    invalidated
}

struct Caster {
    bounds: Bounds,
    slot: u32,
    draws: [Draw; 2],
}

// A two-dimensional BVH built only when geometry or sun direction changes.
// The depth along a sun ray is deliberately unbounded for caster selection.
struct Node {
    bounds: Bounds,
    children: Option<Box<[Node; 2]>>,
    range: std::ops::Range<usize>,
}

impl Node {
    fn build(items: &mut [Caster], start: usize) -> Self {
        let mut b = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for c in items.iter() {
            let [x, y, r, t] = c.bounds.0;
            b = [b[0].min(x), b[1].min(y), b[2].max(r), b[3].max(t)];
        }
        let children = (items.len() > 16).then(|| {
            let axis = usize::from(b[3] - b[1] > b[2] - b[0]);
            let center = |c: &Caster| c.bounds.0[axis] + c.bounds.0[axis + 2];
            let mid = items.len() / 2;
            items.select_nth_unstable_by(mid, |a, b| center(a).total_cmp(&center(b)));
            let (left, right) = items.split_at_mut(mid);
            Box::new([Self::build(left, start), Self::build(right, start + mid)])
        });
        Self {
            bounds: Bounds(b),
            children,
            range: start..start + items.len(),
        }
    }

    fn query(&self, items: &[Caster], bounds: Bounds, emit: &mut impl FnMut(&Caster)) {
        if !self.bounds.overlaps(bounds) {
            return;
        }
        if let Some(children) = &self.children {
            for child in children.iter() {
                child.query(items, bounds, emit);
            }
        } else {
            for c in &items[self.range.clone()] {
                if c.bounds.overlaps(bounds) {
                    emit(c);
                }
            }
        }
    }
}

struct Index {
    sun: [f32; 3],
    casters: Vec<Caster>,
    root: Node,
    alpha: BTreeMap<u32, Vec<Bounds>>,
}

impl Index {
    fn build(s: &Storage, proj: &Projection) -> Self {
        let mut alpha = BTreeMap::<u32, Vec<Bounds>>::new();
        let mut casters = Vec::with_capacity(s.records.len());
        for &(slot, ref i) in s.records.values() {
            let axis = |a: [f32; 3]| {
                let c = dot(a, i.center);
                let r = dot(a.map(f32::abs), i.extent) + 0.005;
                (c - r, c + r)
            };
            let (x, r) = axis(proj.east);
            let (y, b) = axis(proj.south);
            let bounds = Bounds([x, y, r, b]);
            if let Some(textures) = s.packed_cutouts.get(&i.material_offset) {
                for &texture in textures {
                    alpha.entry(texture).or_default().push(bounds);
                }
            }
            casters.push(Caster {
                bounds,
                slot,
                draws: i.draws,
            });
        }
        Self {
            sun: proj.sun,
            root: Node::build(&mut casters, 0),
            casters,
            alpha,
        }
    }
}

struct CellCasters {
    bounds: Bounds,
    casters: Vec<Caster>,
    root: Option<Node>,
    alpha: BTreeMap<u32, Vec<Bounds>>,
}

impl CellCasters {
    fn build(
        cell: &streaming_world::MountedCell,
        cutouts: &BTreeMap<u32, Vec<u32>>,
        proj: &Projection,
    ) -> Self {
        let mut alpha = BTreeMap::<u32, Vec<Bounds>>::new();
        let mut casters = Vec::with_capacity(cell.instances.len());
        let mut cell_b = [
            f32::INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ];
        for (slot, inst) in cell.iter_slot_instances() {
            let bounds = project_instance_bounds(cell.origin, inst, proj);
            let [x, y, r, b] = bounds.0;
            cell_b = [
                cell_b[0].min(x),
                cell_b[1].min(y),
                cell_b[2].max(r),
                cell_b[3].max(b),
            ];
            if let Some(textures) = cutouts.get(&inst.material_offset) {
                for &texture in textures {
                    alpha.entry(texture).or_default().push(bounds);
                }
            }
            casters.push(Caster {
                bounds,
                slot,
                draws: inst.draws,
            });
        }
        let root = (!casters.is_empty()).then(|| Node::build(&mut casters, 0));
        Self {
            bounds: Bounds(cell_b),
            casters,
            root,
            alpha,
        }
    }
}

#[derive(Clone)]
struct StreamingCellSlot {
    tier: u32,
    aabb_bounds: Bounds,
    detail: Option<Arc<CellCasters>>,
}

#[derive(Clone)]
struct StreamingIndex {
    sun: [f32; 3],
    cells: BTreeMap<u32, StreamingCellSlot>,
}

impl StreamingIndex {
    fn build(state: &streaming_world::StreamingWorldState, proj: &Projection) -> Self {
        let mut cells = BTreeMap::new();
        for (&id, cell) in &state.cells {
            cells.insert(
                id,
                StreamingCellSlot {
                    tier: cell.tier,
                    aabb_bounds: project_world_aabb(cell.bounds_min, cell.bounds_max, proj),
                    detail: None,
                },
            );
        }
        Self {
            sun: proj.sun,
            cells,
        }
    }
}

#[derive(Default, Clone)]
pub(super) struct Cache {
    pages: pages::Cache,
    cold_started: bool,
    index: Option<Arc<Index>>,
    streaming_index: Option<Arc<StreamingIndex>>,
    last_proj: Option<Projection>,
    lod: f32,
    generations: Vec<u64>,
    streaming_generations: BTreeMap<u32, u64>,
}

pub(super) struct Flight {
    pub(super) next: Option<Cache>,
    pub(super) stats: VsmStats,
    clear: Vec<RECT>,
}

/// One staging buffer per in-flight slot. A slot is reused only after its fence.
#[derive(Default)]
pub(super) struct Upload {
    commands: Vec<Command>,
    buffer: Option<(ID3D12Resource, usize)>,
}

impl Upload {
    pub(super) fn stage(&mut self, d: &ID3D12Device) -> Result<()> {
        if self.commands.is_empty() {
            return Ok(());
        }
        let bytes = bytemuck::cast_slice(&self.commands);
        if self
            .buffer
            .as_ref()
            .is_none_or(|(_, cap)| *cap < bytes.len())
        {
            let cap = bytes.len().next_multiple_of(65536);
            let buf = allocate(
                d,
                &buffer_desc(cap as u64),
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                "virtual sun draws",
            )?;
            self.buffer = Some((buf, cap));
        }
        write(&self.buffer.as_ref().unwrap().0, 0, bytes)
    }
}

impl Cache {
    fn invalidate_alpha(pages: &mut pages::Cache, proj: &Projection, bounds: &[Bounds]) {
        for &Bounds([x, y, r, b]) in bounds {
            for (l, c) in proj.cascades[..STREAMED_MASK_LEVELS].iter().enumerate() {
                let span = f64::from(c[3]) * f64::from(PAGE);
                pages.invalidate_region(
                    l,
                    [x, y, r, b].map(|v| (f64::from(v) / span).floor() as i32),
                );
            }
        }
    }

    /// Incrementally update per-cell caster AABB slots (building 2D BVHs lazily
    /// only when a dirty VSM rect overlaps the cell) and invalidate ONLY the VSM
    /// pages whose sun-space rect overlaps the changed cell AABBs (skipping outer
    /// cascades L2–L3 for Tier 2 micro-props).
    pub(super) fn apply_streaming_updates(
        &mut self,
        state: &streaming_world::StreamingWorldState,
        mounted_ids: &[u32],
        unmounted_ids: &[u32],
        dirty_aabbs: &[(u32, vectis_math::DVec3, vectis_math::DVec3)],
    ) -> u64 {
        let Some(proj) = self.last_proj else {
            return 0;
        };
        if let Some(index_arc) = self.streaming_index.as_mut() {
            if !mounted_ids.is_empty() || !unmounted_ids.is_empty() {
                let index = Arc::make_mut(index_arc);
                for &id in unmounted_ids {
                    index.cells.remove(&id);
                }
                for &id in mounted_ids {
                    if let Some(cell) = state.cells.get(&id) {
                        index.cells.insert(
                            id,
                            StreamingCellSlot {
                                tier: cell.tier,
                                aabb_bounds: project_world_aabb(
                                    cell.bounds_min,
                                    cell.bounds_max,
                                    &proj,
                                ),
                                detail: None,
                            },
                        );
                    } else {
                        index.cells.remove(&id);
                    }
                }
            }
        }
        let mut invalidated = 0u64;
        for &(tier, bmin, bmax) in dirty_aabbs {
            let bounds = project_world_aabb(bmin, bmax, &proj);
            // Tier 2 micro-props (< 8 m) are sub-texel on outer cascades L2–L3.
            let level_count = if tier >= 2 { 2 } else { 4 };
            invalidated += invalidate_aabb_region(&mut self.pages, &proj, bounds, level_count);
        }
        invalidated
    }

    pub(super) fn prepare(
        &self,
        upload: &mut Upload,
        view: &ID3D12Resource,
        s: &Storage,
        v: &View,
        f: &vectis_math::Frustum,
        proj: Projection,
    ) -> Result<Flight> {
        let mut next = self.clone();
        let lod = v.cluster_lod_error.min(0.75);
        next.last_proj = Some(proj);
        if let Some(sw) = &s.streaming_world {
            if self
                .streaming_index
                .as_ref()
                .is_none_or(|i| i.sun != proj.sun)
            {
                next.pages.invalidate();
                next.streaming_generations.clear();
                next.streaming_index = Some(Arc::new(StreamingIndex::build(sw, &proj)));
            } else if self.lod != lod {
                next.pages.invalidate();
            }
            next.lod = lod;
            let streaming_index = next.streaming_index.as_ref().unwrap();
            if let Some(vt) = &s.vt {
                let mut updated_textures = BTreeMap::<u32, u64>::new();
                for slot in streaming_index.cells.values() {
                    let Some(cell) = &slot.detail else {
                        continue;
                    };
                    for (&texture, bounds) in &cell.alpha {
                        let current = *updated_textures
                            .entry(texture)
                            .or_insert_with(|| vt.generation(texture));
                        let prev = next
                            .streaming_generations
                            .get(&texture)
                            .copied()
                            .unwrap_or(0);
                        if prev != current {
                            Self::invalidate_alpha(&mut next.pages, &proj, bounds);
                        }
                    }
                }
                for (texture, gen) in updated_textures {
                    next.streaming_generations.insert(texture, gen);
                }
            }
        } else {
            if self.index.as_ref().is_none_or(|i| i.sun != proj.sun) {
                next.pages.invalidate();
                next.index = Some(Arc::new(Index::build(s, &proj)));
            } else if self.lod != lod {
                next.pages.invalidate();
            }
            next.lod = lod;
            let index = next.index.as_ref().unwrap();
            if let Some(vt) = &s.vt {
                // Normal, roughness and opaque texture streaming cannot affect sun depth.
                next.generations.resize(index.alpha.len(), 0);
                for (generation, (&texture, bounds)) in
                    next.generations.iter_mut().zip(&index.alpha)
                {
                    let updated = vt.generation(texture);
                    if *generation != updated {
                        Self::invalidate_alpha(&mut next.pages, &proj, bounds);
                        *generation = updated;
                    }
                }
            }
        }
        let demand = proj.demand(v.camera.position, &f.planes);
        let max_updates = if let Some(budget) = v.vsm_page_budget {
            budget as usize
        } else if !next.cold_started || v.capture || !s.is_streaming_world() {
            usize::MAX
        } else {
            INTERACTIVE_MAX_VSM_UPDATES
        };
        next.cold_started = true;
        let plan = next
            .pages
            .plan_budgeted(demand.origins, &demand.wanted, max_updates);
        let mut stats = VsmStats {
            requested: plan.requested,
            updated: plan.updated,
            evicted: plan.evicted,
            resident: plan.resident,
            rects: plan.rects.len() as u32,
            ..Default::default()
        };
        let mut clear = Vec::with_capacity(plan.rects.len());
        let mut rects = Vec::with_capacity(plan.rects.len());
        let commands = &mut upload.commands;
        commands.clear();
        let mut newly_built_alpha = Vec::<u32>::new();
        for (id, r) in plan.rects.iter().enumerate() {
            rects.push([
                r.level,
                r.x | (r.y << 16),
                r.px | (r.py << 16),
                r.w | (r.h << 16),
            ]);
            clear.push(RECT {
                left: (r.px * PAGE) as i32,
                top: (r.py * PAGE) as i32,
                right: ((r.px + r.w) * PAGE) as i32,
                bottom: ((r.py + r.h) * PAGE) as i32,
            });
            let level = r.level as usize;
            let step = proj.cascades[level][3];
            let span = f64::from(step) * f64::from(PAGE);
            let origin = demand.origins[level];
            let x0 = (f64::from(origin[0]) + f64::from(r.x)) * span;
            let y0 = (f64::from(origin[1]) + f64::from(r.y)) * span;
            let bounds = Bounds([
                x0 as f32,
                y0 as f32,
                (x0 + f64::from(r.w) * span) as f32,
                (y0 + f64::from(r.h) * span) as f32,
            ]);
            let mut emit = |c: &Caster| {
                let far = c.draws[1];
                let error = f32::from_bits(far.reserved);
                let proxy = level > 0 && far.count > 0 && error > 0. && error <= lod * step;
                let draw = c.draws[usize::from(proxy)];
                if draw.count == 0 {
                    return;
                }
                stats.triangles += u64::from(draw.count / 3);
                commands.push(Command {
                    slot: c.slot,
                    lod: ((id as u32) << 1) | u32::from(proxy),
                    count: draw.count,
                    instances: 1,
                    first: draw.first,
                    base: draw.base,
                    start: 0,
                });
            };
            if let (Some(sw), Some(index_arc)) =
                (s.streaming_world.as_ref(), next.streaming_index.as_mut())
            {
                let needs_build = index_arc.cells.iter().any(|(_, slot)| {
                    !(level >= 2 && slot.tier >= 2)
                        && slot.detail.is_none()
                        && slot.aabb_bounds.overlaps(bounds)
                });
                if needs_build {
                    let index = Arc::make_mut(index_arc);
                    for (&cell_id, slot) in &mut index.cells {
                        if (level >= 2 && slot.tier >= 2) || !slot.aabb_bounds.overlaps(bounds) {
                            continue;
                        }
                        if slot.detail.is_none() {
                            if let Some(cell) = sw.cells.get(&cell_id) {
                                let built =
                                    Arc::new(CellCasters::build(cell, &s.packed_cutouts, &proj));
                                newly_built_alpha.extend(built.alpha.keys().copied());
                                slot.detail = Some(built);
                            }
                        }
                        if let Some(detail) = &slot.detail {
                            if let Some(root) = &detail.root {
                                if detail.bounds.overlaps(bounds) {
                                    root.query(&detail.casters, bounds, &mut emit);
                                }
                            }
                        }
                    }
                } else {
                    for slot in index_arc.cells.values() {
                        if (level >= 2 && slot.tier >= 2) || !slot.aabb_bounds.overlaps(bounds) {
                            continue;
                        }
                        if let Some(detail) = &slot.detail {
                            if let Some(root) = &detail.root {
                                if detail.bounds.overlaps(bounds) {
                                    root.query(&detail.casters, bounds, &mut emit);
                                }
                            }
                        }
                    }
                }
            } else if let Some(index) = next.index.as_ref() {
                index.root.query(&index.casters, bounds, &mut emit);
            }
        }
        if let Some(vt) = &s.vt {
            for texture in newly_built_alpha {
                next.streaming_generations
                    .entry(texture)
                    .or_insert_with(|| vt.generation(texture));
            }
        }
        stats.draws = u32::try_from(commands.len())?;
        write(
            view,
            OFFSET,
            bytemuck::bytes_of(&[
                1,
                stats.rects,
                STREAMED_MASK_LEVELS as u32,
                s.instance_slot_capacity(),
            ]),
        )?;
        write(view, OFFSET + 16, bytemuck::bytes_of(&demand.constants))?;
        write(view, TABLE, bytemuck::cast_slice(&plan.table))?;
        if !commands.is_empty() {
            write(view, RECTS, bytemuck::cast_slice(&rects))?;
        }
        Ok(Flight {
            next: Some(next),
            stats,
            clear,
        })
    }
}

impl Flight {
    pub(super) fn draw(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        t: &Targets,
        upload: &Upload,
    ) -> Result<()> {
        // An empty D3D12 clear region would wipe every cached page.
        if self.clear.is_empty() {
            return Ok(());
        }
        unsafe {
            let ds = t.dsv.at(1);
            list.ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 0., 0, &self.clear);
            if self.stats.draws == 0 {
                return Ok(());
            }
            let (commands, _) = upload
                .buffer
                .as_ref()
                .context("missing virtual sun upload")?;
            list.RSSetViewports(&[D3D12_VIEWPORT {
                Width: SIDE as f32,
                Height: SIDE as f32,
                MaxDepth: 1.,
                ..Default::default()
            }]);
            list.RSSetScissorRects(&[RECT {
                right: SIDE as i32,
                bottom: SIDE as i32,
                ..Default::default()
            }]);
            list.OMSetRenderTargets(0, None, false, Some(&ds));
            list.SetPipelineState(p.sun_depth.as_ref().context("virtual sun pipeline")?);
            list.ExecuteIndirect(
                &p.signature,
                self.stats.draws,
                commands,
                0,
                None::<&ID3D12Resource>,
                0,
            );
            list.OMSetRenderTargets(0, None, false, None);
            t.viewport(list);
        }
        Ok(())
    }
}

#[cfg(test)]
mod streaming_tests {
    use super::*;
    use vectis_math::DVec3;

    #[test]
    fn streaming_vsm_projects_18km_origins_and_invalidates_only_overlapping_pages() {
        let eye = DVec3::new(16_384.0, 10.0, -12_288.0);
        let cam = Camera::look_at(eye, eye + DVec3::new(0.0, -0.2, 20.0), 60.0, 16.0 / 9.0);
        let view = View::new(1920, 1080, cam);
        let frustum = view.validate().unwrap();
        let sun = sun_direction_from_angles(123.0, 51.0);
        // Build sun-space basis & cascades identical to Lighting::constants.
        let [sx, sy, sz] = sun.map(f64::from);
        let h = sx.hypot(sz);
        let (c, s) = (sx / h, sz / h);
        let east = [(-s) as f32, 0.0, c as f32];
        let north = [(c * sy) as f32, (-h) as f32, (s * sy) as f32];
        let mut cascades = [[0.0f32; 4]; 4];
        for (dst, r) in cascades.iter_mut().zip([24.0_f64, 96.0, 384.0, 3072.0]) {
            let step = (2.0 * r / 1536.0) as f32;
            *dst = [0.0, 0.0, (1.0 / r) as f32, step];
        }
        let proj = Projection {
            east,
            south: [-north[0], -north[1], -north[2]],
            sun,
            cascades,
        };

        let mut pages = pages::Cache::default();
        let demand = proj.demand(eye, &frustum.planes);
        let cold = pages.plan(demand.origins, &demand.wanted);
        assert!(cold.resident > 0);
        assert_eq!(pages.plan(demand.origins, &demand.wanted).updated, 0);

        // A distant cell 14 km away must invalidate ZERO resident VSM pages around the camera.
        let distant_bounds = project_world_aabb(
            DVec3::new(2_000.0, 0.0, 2_000.0),
            DVec3::new(2_256.0, 40.0, 2_256.0),
            &proj,
        );
        assert_eq!(invalidate_aabb_region(&mut pages, &proj, distant_bounds, 4), 0);

        // A nearby cell directly in front of the 18 km camera must invalidate ONLY overlapping pages.
        let near_bounds = project_world_aabb(
            eye + DVec3::new(-10.0, -10.0, 5.0),
            eye + DVec3::new(10.0, 15.0, 25.0),
            &proj,
        );
        // Tier 2 (level_count = 2) invalidates only cascades L0-L1, strictly fewer than all 4 cascades.
        let mut pages_t2 = pages.clone();
        let inv_t2 = invalidate_aabb_region(&mut pages_t2, &proj, near_bounds, 2);
        let inv = invalidate_aabb_region(&mut pages, &proj, near_bounds, 4);
        assert!(inv_t2 > 0 && inv_t2 < inv);
        assert!(inv > 0 && inv < u64::from(cold.resident));

        // Budgeted warm plan caps updates to INTERACTIVE_MAX_VSM_UPDATES per frame.
        let big_bounds = project_world_aabb(
            eye + DVec3::new(-250.0, -10.0, -250.0),
            eye + DVec3::new(250.0, 50.0, 250.0),
            &proj,
        );
        let big_inv = invalidate_aabb_region(&mut pages, &proj, big_bounds, 4);
        assert!(big_inv > INTERACTIVE_MAX_VSM_UPDATES as u64);
        let budgeted = pages.plan_budgeted(
            demand.origins,
            &demand.wanted,
            INTERACTIVE_MAX_VSM_UPDATES,
        );
        assert_eq!(budgeted.updated as usize, INTERACTIVE_MAX_VSM_UPDATES);
        // Subsequent frames keep catching up without redundant evictions.
        let next_budgeted = pages.plan_budgeted(
            demand.origins,
            &demand.wanted,
            INTERACTIVE_MAX_VSM_UPDATES,
        );
        assert!(next_budgeted.updated > 0 && next_budgeted.updated as usize <= INTERACTIVE_MAX_VSM_UPDATES);

        // Instance projection at 18 km must land inside the nearby cell's projected AABB.
        let mut inst = Instance::default();
        inst.center = [0.0, 2.0, 15.0];
        inst.extent = [3.0, 3.0, 3.0];
        let ib = project_instance_bounds(eye, &inst, &proj);
        assert!(ib.overlaps(near_bounds));
        assert!(!ib.overlaps(distant_bounds));
    }
}
