//! Two-phase conservative Hi-Z. History is a prediction only. Objects may
//! disappear from the opaque stream only after testing against this frame's
//! early depth. Pyramids rotate at queue submission, not readback completion.
use super::*;
use vectis_render::graph::{
    Access::{self, *},
    Barrier, Graph, Name,
    State::*,
};

const LEVELS: u32 = 6;
const DEPTH_SLOT: u32 = 2;

#[repr(C, align(16))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct HistoryFrame {
    previous: [[f32; 4]; 4],
    pub delta: [f32; 4],
    pyramid: [u32; 4],
}

pub(super) struct Occlusion {
    previous: Option<Camera>,
    depth_srv: u32,
}

fn dimensions(w: u32, h: u32, level: u32) -> [u32; 2] {
    let step = 4 << level;
    [w.div_ceil(step), h.div_ceil(step)]
}

impl Occlusion {
    pub fn enabled(v: &View) -> bool {
        v.hi_z && !v.reference && v.needs_opaque()
    }
    pub fn allocate(
        d: &ID3D12Device,
        scene: &Storage,
        dsv: &Heap,
        view: &View,
        max_commands: u32,
        resources: &mut BTreeMap<Name, ID3D12Resource>,
    ) -> Result<Self> {
        let depth_srv = scene.view_base + lighting::LIGHT_VIEWS;
        let (w, h) = (view.width, view.height);
        let depth = lighting::depth_texture(
            d,
            [w, h],
            "occluder_depth",
            dsv.at(DEPTH_SLOT),
            scene.texture_heap.at(depth_srv),
        )?;
        resources.insert("occluder_depth", depth);
        let bytes = (0..LEVELS)
            .map(|i| {
                let [x, y] = dimensions(w, h, i);
                x as u64 * y as u64 * 4
            })
            .sum::<u64>();
        for name in ["hiz_old", "hiz_new"] {
            resources.insert(name, uav(d, bytes, name)?);
        }
        for name in ["early_draws", "deferred", "late_draws"] {
            resources.insert(
                name,
                uav(d, max_commands as u64 * size_of::<Command>() as u64, name)?,
            );
        }
        for name in ["early_count", "late_count"] {
            resources.insert(name, uav(d, 16, name)?);
        }
        Ok(Self {
            previous: None,
            depth_srv,
        })
    }
    pub fn constants(&self, v: &View) -> Result<HistoryFrame> {
        let previous = self.previous.unwrap_or(v.camera);
        let delta = v.camera.position - previous.position;
        let usable = self.previous.is_some()
            && previous.projection == v.camera.projection
            && previous.near == v.camera.near
            && previous.far == v.camera.far
            && previous
                .forward
                .normalize()
                .dot(v.camera.forward.normalize())
                > 0.85
            && previous.up.normalize().dot(v.camera.up.normalize()) > 0.85
            && delta.x * delta.x + delta.y * delta.y + delta.z * delta.z <= 64. * 64.;
        let old = previous
            .prepare(v.height, v.lod_pixels)
            .map_err(|m| anyhow!(m))?;
        Ok(HistoryFrame {
            previous: old.rows,
            delta: if usable {
                [delta.x as f32, delta.y as f32, delta.z as f32, 1.]
            } else {
                [0.; 4]
            },
            pyramid: [self.depth_srv, LEVELS, 0, 0],
        })
    }
    pub fn declare(
        graph: &mut Graph,
        outputs: &mut Vec<Access>,
        copy: &mut Vec<Access>,
        hierarchy: bool,
    ) {
        graph.import("hiz_old", Common);
        graph.pass(
            "hiz_reset",
            [Write("early_count", Uav), Write("late_count", Uav)],
        );
        graph.pass(
            "hiz_first",
            [
                Read("commands", Uav),
                Read("stats", Uav),
                Read("hiz_old", Uav),
                Update("early_count"),
                Write("early_draws", Uav),
                Write("deferred", Uav),
            ],
        );
        graph.pass(
            "hiz_depth",
            [
                Read("early_count", Indirect),
                if hierarchy {
                    Read("mesh_early", Shader)
                } else {
                    Read("early_draws", Indirect)
                },
                Write("occluder_depth", Depth),
            ],
        );
        graph.pass(
            "hiz_reduce",
            [Read("occluder_depth", Shader), Write("hiz_new", Uav)],
        );
        graph.pass(
            "hiz_retest",
            [
                Read("hiz_new", Uav),
                Read("deferred", Uav),
                Read("early_count", Uav),
                Update("late_count"),
                Write("late_draws", Uav),
            ],
        );
        outputs.extend([
            Read("early_count", Indirect),
            Read("early_draws", Indirect),
            Read("late_count", Indirect),
            Read("late_draws", Indirect),
        ]);
        copy.extend([Read("early_count", Source), Read("late_count", Source)]);
    }
}
impl Targets {
    pub fn advance_history(&mut self, camera: Camera) {
        if let Some(hiz) = &mut self.hiz {
            // The graph exports both resources in COMMON on a single direct queue.
            let new = self.resources["hiz_new"].clone();
            let old = self.resources.insert("hiz_old", new).unwrap();
            self.resources.insert("hiz_new", old);
            hiz.previous = Some(camera);
        }
    }
    pub fn draw_stream(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        draws: Name,
        count: Name,
    ) {
        unsafe {
            list.ExecuteIndirect(
                &p.signature,
                self.max_commands,
                &self.resources[draws],
                0,
                &self.resources[count],
                0,
            );
        }
    }
    pub fn occlusion_pass(
        &self,
        name: Name,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        vb: Option<&visibility::Buffer>,
    ) -> Result<()> {
        let ps = p.hiz.as_ref().context("Hi-Z pipeline")?;
        let groups = self.max_commands.div_ceil(64);
        unsafe {
            match name {
                "hiz_reset" => {
                    for (i, key) in [
                        "early_count",
                        "early_draws",
                        "deferred",
                        "hiz_old",
                        "late_count",
                        "late_draws",
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        list.SetComputeRootUnorderedAccessView(
                            11 + i as u32,
                            addr(&self.resources[key]),
                        );
                    }
                    list.SetPipelineState(&ps.reset);
                    list.Dispatch(1, 1, 1);
                }
                "hiz_first" => {
                    list.SetPipelineState(&ps.first);
                    list.Dispatch(groups, 1, 1);
                }
                "hiz_depth" => {
                    let dsv = self.dsv.at(DEPTH_SLOT);
                    list.ClearDepthStencilView(dsv, D3D12_CLEAR_FLAG_DEPTH, 0., 0, &[]);
                    list.OMSetRenderTargets(0, None, false, Some(&dsv));
                    if self.hierarchy {
                        self.mesh_depth(list, p, true)?;
                    } else {
                        list.SetPipelineState(&ps.depth);
                        self.draw_stream(list, p, "early_draws", "early_count");
                    }
                    list.OMSetRenderTargets(0, None, false, None);
                }
                "hiz_reduce" => {
                    let micro = vb.and_then(|b| b.micro.as_ref());
                    let reduce = if micro.is_some() {
                        p.visibility
                            .as_ref()
                            .and_then(|s| s.reduce.as_ref())
                            .context("missing hybrid Hi-Z pipeline")?
                    } else {
                        &ps.reduce
                    };
                    list.SetPipelineState(reduce);
                    list.SetComputeRootUnorderedAccessView(14, addr(&self.resources["hiz_new"]));
                    for level in 0..LEVELS {
                        if level != 0 {
                            barriers(list, &self.resources, &[Barrier::OrderUav("hiz_new")]);
                        }
                        let [w, h] = dimensions(self.width, self.height, level);
                        list.SetComputeRoot32BitConstant(0, level, 0);
                        list.Dispatch(w.div_ceil(8), h.div_ceil(8), 1);
                    }
                    if let Some(buf) = micro {
                        order_uav(list, buf);
                    }
                }
                "hiz_retest" => {
                    list.SetPipelineState(&ps.retest);
                    list.Dispatch(groups, 1, 1);
                }
                _ => anyhow::bail!("unknown Hi-Z pass {name}"),
            }
        }
        Ok(())
    }
}
