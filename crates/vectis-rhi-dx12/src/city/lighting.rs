//! Four nested sunlight projections snapped in double precision. The camera transform,
//! material buffers, chunk-local instance data and light-space positions all share one origin.
use super::*;
use vectis_render::graph::{
    Access::{self, *},
    Graph, Name,
    State::*,
};
use windows::Win32::Foundation::RECT;

pub(super) const LIGHT_VIEWS: u32 = 7;
// Each cell stores its four XZ corners for one Y slice. Stack the
// 32^3 and 16^3 periodic lattices in one texture (see CloudLattice).
const CLOUD_LATTICE: [u32; 2] = [32, 32 * 32 + 16 * 16];
const MISSING: u32 = u32::MAX;
const TILE: u32 = 1536;
const SKY: [u32; 2] = [192, 96];

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Lighting {
    pub shadow: bool,
    pub virtual_sun: bool,
    pub atmosphere: bool,
    pub clouds: bool,
}
#[repr(C, align(16))]
#[derive(Default, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct LightFrame {
    descriptors: [u32; 4],
    pub(super) east: [f32; 4],
    pub(super) north: [f32; 4],
    pub(super) cascades: [[f32; 4]; 4],
    clouds: [u32; 4],
}
pub(super) fn depth_texture(
    d: &ID3D12Device,
    resolution: [u32; 2],
    name: &str,
    dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    srv: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> Result<ID3D12Resource> {
    let [w, h] = resolution;
    let tex = allocate(
        d,
        &texture_desc(
            w,
            h,
            DXGI_FORMAT_R32_TYPELESS,
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ),
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_STATE_COMMON,
        name,
    )?;
    let ds = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D32_FLOAT,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    let sr = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_FLOAT,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    };
    unsafe {
        d.CreateDepthStencilView(&tex, Some(&ds), dsv);
        d.CreateShaderResourceView(&tex, Some(&sr), srv);
    }
    Ok(tex)
}

impl Lighting {
    pub fn from_view(v: &View) -> Self {
        let lit = v.needs_lighting() && v.shading_mode == ShadingMode::Pbr;
        Self {
            shadow: lit && v.shadows,
            virtual_sun: lit && v.shadows && v.virtual_shadows,
            atmosphere: lit && v.environment && v.physical_sky,
            clouds: lit && v.environment && v.weather.enabled,
        }
    }

    /// Compute LightFrame plus the 3rd-axis (sun depth Z) f64 snapped anchor (V0.5 M26).
    pub fn constants(self, v: &View, scene: &Storage, sun: [f32; 3]) -> (LightFrame, f32) {
        let base = scene.view_base;
        let mut data = LightFrame {
            descriptors: [MISSING, MISSING, MISSING, TILE],
            ..Default::default()
        };
        if self.atmosphere {
            data.descriptors[1] = base + 1;
            data.descriptors[2] = base + 2;
        }
        if self.clouds {
            data.clouds = [base + 3, base + 4, base + 5, base + 6];
        }
        if !self.shadow {
            return (data, 0.0);
        }
        data.descriptors[0] = base;
        let [x, y, z] = sun.map(f64::from);
        let h = x.hypot(z);
        let (c, s) = if h < 1e-8 { (1., 0.) } else { (x / h, z / h) };
        let east = [-s, 0., c];
        let north = [c * y, -h, s * y];
        data.east = [east[0] as f32, 0., east[2] as f32, 0.];
        data.north = [north[0] as f32, north[1] as f32, north[2] as f32, 0.];
        let p = v.camera.position;
        let f = v.camera.forward;
        for (cascade, r) in data.cascades.iter_mut().zip([24., 96., 384., 3072.]) {
            let step = 2. * r / f64::from(TILE);
            let ahead = if matches!(
                v.camera.projection,
                vectis_math::Projection::Perspective { .. }
            ) {
                0.38 * r
            } else {
                0.
            };
            let ground_bias = (16. - p.y).clamp(-0.25 * r, 0.25 * r);
            let anchor = |axis: [f64; 3]| {
                let eye = axis[0] * p.x + axis[1] * p.y + axis[2] * p.z;
                let shift = ahead * (axis[0] * f64::from(f.x) + axis[2] * f64::from(f.z))
                    + axis[1] * ground_bias;
                (((eye + shift) / step).round() * step - eye) as f32
            };
            *cascade = [anchor(east), anchor(north), (1. / r) as f32, step as f32];
        }
        // M26 3rd-axis sun depth anchor snapped in f64 (0.25 m step = exact 2^-17 in 32768 m range).
        const SUN_Z_STEP: f64 = 0.25;
        let sun_proj = x * p.x + y * p.y + z * p.z;
        let snapped_sun_z = ((sun_proj / SUN_Z_STEP).round() * SUN_Z_STEP - sun_proj) as f32;
        (data, snapped_sun_z)
    }

    pub fn allocate(
        self,
        device: &ID3D12Device,
        scene: &Storage,
        dsv: &Heap,
        resolution: [u32; 2],
        max_commands: u32,
        resources: &mut BTreeMap<Name, ID3D12Resource>,
    ) -> Result<()> {
        let base = scene.view_base;
        let at = |i| scene.texture_heap.at(base + i);
        if self.shadow {
            let side = if self.virtual_sun {
                vsm::SIDE
            } else {
                TILE * 2
            };
            resources.insert(
                "sun_atlas",
                depth_texture(device, [side; 2], "sun_atlas", dsv.at(1), at(0))?,
            );
        }
        if self.shadow && !self.virtual_sun {
            let count = u64::from(max_commands.max(1));
            resources.insert("sun_count", uav(device, 32, "sun_count")?);
            resources.insert(
                "sun_draws",
                uav(device, 4 * count * size_of::<Command>() as u64, "sun_draws")?,
            );
        }
        if self.atmosphere {
            let tex = allocate(
                device,
                &texture_desc(
                    SKY[0],
                    SKY[1],
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ),
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                "sky_radiance",
            )?;
            unsafe {
                device.CreateShaderResourceView(&tex, None, at(1));
                device.CreateUnorderedAccessView(&tex, None, None, at(2));
            }
            resources.insert("sky_radiance", tex);
        }
        if self.clouds {
            // Store the integrated medium at the native viewport resolution.
            let tex = allocate(
                device,
                &texture_desc(
                    resolution[0],
                    resolution[1],
                    DXGI_FORMAT_R16G16B16A16_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ),
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                "cloud_transfer",
            )?;
            unsafe {
                device.CreateShaderResourceView(&tex, None, at(3));
                device.CreateUnorderedAccessView(&tex, None, None, at(4));
            }
            resources.insert("cloud_transfer", tex);
            let lattice = allocate(
                device,
                &texture_desc(
                    CLOUD_LATTICE[0],
                    CLOUD_LATTICE[1],
                    DXGI_FORMAT_R32G32B32A32_FLOAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ),
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
                "cloud_lattice",
            )?;
            unsafe {
                device.CreateShaderResourceView(&lattice, None, at(5));
                device.CreateUnorderedAccessView(&lattice, None, None, at(6));
            }
            resources.insert("cloud_lattice", lattice);
        }
        Ok(())
    }
    pub fn declare(self, graph: &mut Graph, opaque: &mut Vec<Access>) {
        if self.virtual_sun {
            graph.pass("sun_depth", [Write("sun_atlas", Depth)]);
            opaque.push(Read("sun_atlas", Shader));
        } else if self.shadow {
            graph.pass("sun_reset", [Write("sun_count", Uav)]);
            graph.pass("sun_cull", [Update("sun_count"), Write("sun_draws", Uav)]);
            graph.pass(
                "sun_depth",
                [
                    Read("sun_draws", Indirect),
                    Read("sun_count", Indirect),
                    Write("sun_atlas", Depth),
                ],
            );
            opaque.push(Read("sun_atlas", Shader));
        }
        if self.atmosphere {
            graph.pass("atmosphere", [Write("sky_radiance", Uav)]);
            opaque.push(Read("sky_radiance", Shader));
        }
        if self.clouds {
            graph.pass("cloud_lattice", [Write("cloud_lattice", Uav)]);
            graph.pass(
                "cloud_integrate",
                [Read("cloud_lattice", Shader), Write("cloud_transfer", Uav)],
            );
            opaque.push(Read("cloud_lattice", Shader));
            opaque.push(Read("cloud_transfer", Shader));
        }
    }
}

impl super::targets::Targets {
    pub fn lighting_pass(
        &self,
        name: Name,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
    ) -> Result<()> {
        unsafe {
            match name {
                "sun_reset" => {
                    list.SetComputeRootUnorderedAccessView(8, addr(&self.resources["sun_count"]));
                    list.SetComputeRootUnorderedAccessView(9, addr(&self.resources["sun_draws"]));
                    list.SetPipelineState(&p.reset);
                    list.Dispatch(1, 1, 1);
                }
                "sun_cull" => {
                    list.SetComputeRootUnorderedAccessView(8, addr(&self.resources["sun_count"]));
                    list.SetComputeRootUnorderedAccessView(9, addr(&self.resources["sun_draws"]));
                    list.SetPipelineState(p.sun_cull.as_ref().context("sun cull pipeline")?);
                    list.Dispatch(self.max_commands.div_ceil(64), 1, 1);
                    list.SetComputeRootUnorderedAccessView(8, addr(&self.resources["stats"]));
                    list.SetComputeRootUnorderedAccessView(9, addr(&self.resources["commands"]));
                }
                "sun_depth" => {
                    let side = TILE * 2;
                    list.RSSetViewports(&[D3D12_VIEWPORT {
                        Width: side as f32,
                        Height: side as f32,
                        MaxDepth: 1.,
                        ..Default::default()
                    }]);
                    list.RSSetScissorRects(&[RECT {
                        right: side as i32,
                        bottom: side as i32,
                        ..Default::default()
                    }]);
                    let ds = self.dsv.at(1);
                    list.ClearDepthStencilView(ds, D3D12_CLEAR_FLAG_DEPTH, 0., 0, &[]);
                    list.OMSetRenderTargets(0, None, false, Some(&ds));
                    list.SetPipelineState(p.sun_depth.as_ref().context("sun depth pipeline")?);
                    list.ExecuteIndirect(
                        &p.signature,
                        4 * self.max_commands,
                        &self.resources["sun_draws"],
                        0,
                        &self.resources["sun_count"],
                        0,
                    );
                    list.OMSetRenderTargets(0, None, false, None);
                    self.viewport(list);
                    list.SetComputeRootUnorderedAccessView(8, addr(&self.resources["stats"]));
                    list.SetComputeRootUnorderedAccessView(9, addr(&self.resources["commands"]));
                }
                "atmosphere" => {
                    list.SetPipelineState(p.atmosphere.as_ref().context("atmosphere pipeline")?);
                    list.Dispatch(SKY[0].div_ceil(8), SKY[1].div_ceil(8), 1);
                }
                "cloud_lattice" => {
                    list.SetPipelineState(
                        p.cloud_lattice.as_ref().context("cloud lattice pipeline")?,
                    );
                    list.Dispatch(
                        CLOUD_LATTICE[0].div_ceil(8),
                        CLOUD_LATTICE[1].div_ceil(8),
                        1,
                    );
                }
                "cloud_integrate" => {
                    list.SetPipelineState(p.cloud_integrate.as_ref().context("cloud pipeline")?);
                    list.Dispatch(self.width.div_ceil(8), self.height.div_ceil(8), 1);
                }
                _ => anyhow::bail!("unknown lighting pass {name}"),
            }
        }
        Ok(())
    }
}
