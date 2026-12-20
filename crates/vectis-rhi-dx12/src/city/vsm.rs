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
pub(super) const SIDE: u32 = PAGE * 32;
pub(super) const OFFSET: usize = 688;
const TABLE: usize = OFFSET + 16 + 4 * 16;
const RECTS: usize = TABLE + 1024 * 4;
pub(super) const VIEW_BYTES: usize = (RECTS + 1024 * 16).next_multiple_of(256);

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

#[derive(Clone, Copy)]
struct Bounds([f32; 4]);

impl Bounds {
    fn overlaps(self, other: Self) -> bool {
        let [x, y, r, b] = self.0;
        let [u, v, s, t] = other.0;
        x <= s && y <= t && u <= r && v <= b
    }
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

#[derive(Default, Clone)]
pub(super) struct Cache {
    pages: pages::Cache,
    index: Option<Arc<Index>>,
    lod: f32,
    generations: Vec<u64>,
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
                let span = c[3] * PAGE as f32;
                pages.invalidate_region(l, [x, y, r, b].map(|v| (v / span).floor() as i32));
            }
        }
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
            for (generation, (&texture, bounds)) in next.generations.iter_mut().zip(&index.alpha) {
                let updated = vt.generation(texture);
                if *generation != updated {
                    Self::invalidate_alpha(&mut next.pages, &proj, bounds);
                    *generation = updated;
                }
            }
        }
        let demand = proj.demand(v.camera.position, &f.planes);
        let plan = next.pages.plan(demand.origins, &demand.wanted);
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
            let span = step * PAGE as f32;
            let origin = demand.origins[level];
            let x = (origin[0] + r.x as i32) as f32 * span;
            let y = (origin[1] + r.y as i32) as f32 * span;
            let bounds = Bounds([x, y, x + r.w as f32 * span, y + r.h as f32 * span]);
            index.root.query(&index.casters, bounds, &mut |c| {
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
            });
        }
        stats.draws = u32::try_from(commands.len())?;
        write(
            view,
            OFFSET,
            bytemuck::bytes_of(&[1, stats.rects, STREAMED_MASK_LEVELS as u32, 0]),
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
