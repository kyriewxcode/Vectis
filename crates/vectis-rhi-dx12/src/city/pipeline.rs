use super::*;
use vectis_dxc::HlslJob;

pub(super) const MASK_HDR: u64 = 1 << 0;
pub(super) const MASK_ID: u64 = 1 << 1;
pub(super) const MASK_ALBEDO: u64 = 1 << 2;
pub(super) const MASK_NORMALS: u64 = 1 << 3;
pub(super) const MASK_DIRECT: u64 = 1 << 4;
pub(super) const MASK_AMBIENT: u64 = 1 << 5;
pub(super) const MASK_REFLECTION: u64 = 1 << 6;
pub(super) const MASK_EMISSIVE: u64 = 1 << 7;
pub(super) const MASK_AO: u64 = 1 << 8;
pub(super) const MASK_AO_IN_AMBIENT: u64 = 1 << 9;
pub(super) const MASK_HDR_FP32: u64 = 1 << 10;
pub(super) const MASK_DXR: u64 = 1 << 11;
pub(super) const MASK_MESH: u64 = 1 << 12;
pub(super) const MASK_LOCAL_DIRECT: u64 = 1 << 13;
pub(super) const MASK_SHADOW_MASK: u64 = 1 << 14;
const MASK_CLUSTER_HIZ: u64 = 1 << 15;
const MASK_DISPLAY: u64 = 1 << 16;
pub(super) const MASK_VISIBILITY: u64 = 1 << 17;

fn signature(d: &ID3D12Device) -> Result<(ID3D12RootSignature, ID3D12CommandSignature)> {
    let mut params = vec![D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 1,
                RegisterSpace: 0,
                Num32BitValues: 2,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    for (ty, count) in [
        (D3D12_ROOT_PARAMETER_TYPE_CBV, 1),
        (D3D12_ROOT_PARAMETER_TYPE_SRV, 6),
        (D3D12_ROOT_PARAMETER_TYPE_UAV, 9),
    ] {
        for reg in 0..count {
            params.push(D3D12_ROOT_PARAMETER1 {
                ParameterType: ty,
                Anonymous: D3D12_ROOT_PARAMETER1_0 {
                    Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                        ShaderRegister: reg,
                        RegisterSpace: 0,
                        Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            });
        }
    }
    // t6/7 DXR, t8 meshlet page table, t9/10 visible stream, u9 mesh counters, u10 software visibility.
    // u11 compact hardware list, u12 indirect arguments, u13 tile bins, t11 jobs.
    for i in 6..=16 {
        params.push(D3D12_ROOT_PARAMETER1 {
            ParameterType: if (11..=15).contains(&i) {
                D3D12_ROOT_PARAMETER_TYPE_UAV
            } else {
                D3D12_ROOT_PARAMETER_TYPE_SRV
            },
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                    ShaderRegister: match i {
                        16 => 11,
                        11..=15 => i - 2,
                        _ => i,
                    },
                    RegisterSpace: 0,
                    Flags: D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        });
    }
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT,
                ..Default::default()
            },
        },
    };
    let indirect = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: 0,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: 2,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
            ..Default::default()
        },
    ];
    unsafe {
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)
            .context("serialize city root")?;
        let blob = blob.context("empty root signature")?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root: ID3D12RootSignature = d.CreateRootSignature(0, bytes)?;
        let mut command = None;
        d.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: size_of::<Command>() as u32,
                NumArgumentDescs: indirect.len() as u32,
                pArgumentDescs: indirect.as_ptr(),
                NodeMask: 0,
            },
            &root,
            &mut command,
        )
        .context("indexed command signature")?;
        let cmd = command.context("empty command signature")?;
        set_d3d_name(&root, "city.root");
        set_d3d_name(&cmd, "city.draw_indexed");
        Ok((root, cmd))
    }
}

pub(super) fn bytecode(code: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE {
        pShaderBytecode: code.as_ptr().cast(),
        BytecodeLength: code.len(),
    }
}

pub(super) fn compute(
    d: &ID3D12Device,
    root: &ID3D12RootSignature,
    code: &[u8],
    name: &str,
) -> Result<ID3D12PipelineState> {
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: bytecode(code),
        ..Default::default()
    };
    let result = unsafe { d.CreateComputePipelineState(&desc) };
    unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
    let pso = result.with_context(|| format!("create {name}"))?;
    set_d3d_name(&pso, name);
    Ok(pso)
}

pub(super) fn graphics(
    d: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
    formats: &[DXGI_FORMAT],
    depth: bool,
    name: &str,
) -> Result<ID3D12PipelineState> {
    let mode = if depth {
        IndexedMode::Write
    } else {
        IndexedMode::NoDepth
    };
    graphics_with_depth_state(d, root, vs, ps, formats, mode, name)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum IndexedMode {
    NoDepth,
    Write,
    ReadEqual,
    Blend,
}

fn graphics_with_depth_state(
    d: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
    formats: &[DXGI_FORMAT],
    mode: IndexedMode,
    name: &str,
) -> Result<ID3D12PipelineState> {
    let mut rtv = [DXGI_FORMAT_UNKNOWN; 8];
    rtv[..formats.len()].copy_from_slice(formats);
    let mut blend = D3D12_BLEND_DESC::default();
    for rt in &mut blend.RenderTarget {
        *rt = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: 15,
            ..Default::default()
        };
    }
    if mode == IndexedMode::Blend || name == "egui overlay" {
        let rt = &mut blend.RenderTarget[0];
        rt.BlendEnable = true.into();
        // glTF uses straight alpha. The overlay uses premultiplied alpha.
        if mode == IndexedMode::Blend {
            rt.SrcBlend = D3D12_BLEND_SRC_ALPHA;
        }
        rt.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        rt.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
    }
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        VS: bytecode(vs),
        PS: if ps.is_empty() {
            Default::default()
        } else {
            bytecode(ps)
        },
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            FrontCounterClockwise: true.into(),
            // Small positive Reversed-Z depth bias pulls coplanar BLEND decals slightly closer
            // to the camera (eliminating road/wall Z-fighting) without poking through solid geometry.
            DepthBias: if mode == IndexedMode::Blend { 16 } else { 0 },
            DepthBiasClamp: if mode == IndexedMode::Blend {
                0.0005
            } else {
                0.0
            },
            SlopeScaledDepthBias: if mode == IndexedMode::Blend {
                1.0
            } else {
                0.0
            },
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: (mode != IndexedMode::NoDepth).into(),
            DepthWriteMask: if mode == IndexedMode::Write {
                D3D12_DEPTH_WRITE_MASK_ALL
            } else {
                D3D12_DEPTH_WRITE_MASK_ZERO
            },
            DepthFunc: if mode == IndexedMode::ReadEqual {
                D3D12_COMPARISON_FUNC_EQUAL
            } else {
                D3D12_COMPARISON_FUNC_GREATER_EQUAL
            },
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: formats.len() as u32,
        RTVFormats: rtv,
        DSVFormat: if mode != IndexedMode::NoDepth {
            DXGI_FORMAT_D32_FLOAT
        } else {
            DXGI_FORMAT_UNKNOWN
        },
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let result = unsafe { d.CreateGraphicsPipelineState(&desc) };
    unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
    let pso = result.with_context(|| format!("create {name}"))?;
    set_d3d_name(&pso, name);
    Ok(pso)
}

pub(super) struct OcclusionPipelines {
    pub reset: ID3D12PipelineState,
    pub first: ID3D12PipelineState,
    pub depth: ID3D12PipelineState,
    pub reduce: ID3D12PipelineState,
    pub retest: ID3D12PipelineState,
}
pub(super) struct MeshPipelines {
    pub reset: ID3D12PipelineState,
    pub cull: ID3D12PipelineState,
    pub reset_jobs: ID3D12PipelineState,
    pub args: ID3D12PipelineState,
    pub begin: ID3D12PipelineState,
    pub classify: ID3D12PipelineState,
    pub classify_depth: ID3D12PipelineState,
    pub classify_hiz: ID3D12PipelineState,
    pub prepare_mesh: ID3D12PipelineState,
    pub compute_dispatch: ID3D12CommandSignature,
    pub dispatch: ID3D12CommandSignature,
}

pub(super) struct Pipelines {
    pub mesh_cull: Option<MeshPipelines>,
    pub visibility: Option<visibility::Shaders>,
    pub mesh_depth: Option<ID3D12PipelineState>,
    pub hiz: Option<OcclusionPipelines>,
    pub root: ID3D12RootSignature,
    pub signature: ID3D12CommandSignature,
    pub reset: ID3D12PipelineState,
    pub cull: ID3D12PipelineState,
    pub sky_fp16: ID3D12PipelineState,
    pub sky_fp32: ID3D12PipelineState,
    pub tonemap_direct: ID3D12PipelineState,
    pub tonemap_fxaa: Option<ID3D12PipelineState>,
    pub fxaa: Option<ID3D12PipelineState>,
    pub sun_depth: Option<ID3D12PipelineState>,
    pub sun_cull: Option<ID3D12PipelineState>,
    pub light_cull: Option<ID3D12PipelineState>,
    pub spot_shadow_cull: Option<ID3D12PipelineState>,
    pub spot_shadow_depth: Option<ID3D12PipelineState>,
    pub clear_diag: Option<ID3D12PipelineState>,
    pub diag_depth: Option<ID3D12PipelineState>,
    pub atmosphere: Option<ID3D12PipelineState>,
    pub cloud_integrate: Option<ID3D12PipelineState>,
    pub cloud_lattice: Option<ID3D12PipelineState>,
    pub shaders: PathBuf,
    pub clear_heat: Option<ID3D12PipelineState>,
    pub count: Option<ID3D12PipelineState>,
    pub mesh_count: BTreeMap<bool, ID3D12PipelineState>,
    pub wire: Option<(ID3D12PipelineState, ID3D12PipelineState)>,
    pub bounds: Option<ID3D12PipelineState>,
    pub heat_display: Option<ID3D12PipelineState>,
    pub opaque: BTreeMap<u64, ID3D12PipelineState>,
    pub blend: BTreeMap<(bool, bool), ID3D12PipelineState>, // (FP32 HDR, DXR)
    vs: Vec<u8>,
    sky_vs: Vec<u8>,
    mask_depth_ps: Vec<u8>,
}

pub(super) fn compile(
    dxc: &DxcToolInfo,
    path: &Path,
    entry: &str,
    profile: &str,
    defines: &[String],
) -> Result<Vec<u8>> {
    let options = ["-HV", "2021", "-WX", "-O3", "-Gis"].map(String::from);
    let mut options = [options.as_slice(), defines].concat();
    if vt::enabled() && profile.starts_with("ps_") {
        options.push("-DVECTIS_VT=1".into());
    }
    dxil_cache::compile(&HlslJob {
        dxc,
        source_path: path,
        entry_point: entry,
        target_profile: profile,
        include_dir: None,
        options: &options,
    })
}

impl Pipelines {
    pub fn new(d: &ID3D12Device, dxc: &DxcToolInfo, path: PathBuf) -> Result<Self> {
        let (root, signature) = signature(d)?;
        let shader = |entry, profile| compile(dxc, &path, entry, profile, &[]);
        let reset = compute(d, &root, &shader("Reset", "cs_6_6")?, "reset")?;
        let cull = compute(d, &root, &shader("Cull", "cs_6_6")?, "cull")?;
        let vs = shader("VS", "vs_6_6")?;
        let sky_vs = shader("SkyVS", "vs_6_6")?;
        let sky_ps = shader("SkyPS", "ps_6_6")?;
        let mask_depth_ps = shader("MaskDepthPS", "ps_6_6")?;
        let tonemap_ps = shader("TonemapPS", "ps_6_6")?;
        let sky_fp16 = graphics(
            d,
            &root,
            &sky_vs,
            &sky_ps,
            &[DXGI_FORMAT_R16G16B16A16_FLOAT],
            false,
            "background_hdr_fp16",
        )?;
        let sky_fp32 = graphics(
            d,
            &root,
            &sky_vs,
            &sky_ps,
            &[DXGI_FORMAT_R32G32B32A32_FLOAT],
            false,
            "background_hdr_fp32",
        )?;
        let tonemap_direct = graphics(
            d,
            &root,
            &sky_vs,
            &tonemap_ps,
            &[DXGI_FORMAT_R8G8B8A8_UNORM],
            false,
            "tonemap_direct",
        )?;
        Ok(Self {
            mesh_cull: None,
            visibility: None,
            mesh_depth: None,
            root,
            signature,
            reset,
            cull,
            sky_fp16,
            sky_fp32,
            tonemap_direct,
            tonemap_fxaa: None,
            fxaa: None,
            sun_cull: None,
            light_cull: None,
            spot_shadow_cull: None,
            spot_shadow_depth: None,
            clear_diag: None,
            diag_depth: None,
            hiz: None,
            sun_depth: None,
            atmosphere: None,
            cloud_integrate: None,
            cloud_lattice: None,
            vs,
            sky_vs,
            mask_depth_ps,
            shaders: path,
            clear_heat: None,
            count: None,
            mesh_count: BTreeMap::new(),
            wire: None,
            bounds: None,
            heat_display: None,
            opaque: BTreeMap::new(),
            blend: BTreeMap::new(),
        })
    }
    pub fn prepare_wire(&mut self, d: &ID3D12Device, dxc: &DxcToolInfo) -> Result<()> {
        if self.wire.is_none() {
            let defines = ["-DVECTIS_WIRE=1".to_owned()];
            let vs = compile(dxc, &self.shaders, "WireVS", "vs_6_6", &defines)?;
            let ps = compile(dxc, &self.shaders, "WirePS", "ps_6_6", &defines)?;
            let occluded = wire_pipeline(
                d,
                &self.root,
                &vs,
                &ps,
                D3D12_COMPARISON_FUNC_LESS,
                "wireframe_overlay_occluded",
            )?;
            let visible = wire_pipeline(
                d,
                &self.root,
                &vs,
                &ps,
                D3D12_COMPARISON_FUNC_GREATER_EQUAL,
                "wireframe_overlay_visible",
            )?;
            self.wire = Some((occluded, visible));
        }
        Ok(())
    }
    pub fn prepare_mesh_depth(&mut self, d: &ID3D12Device, dxc: &DxcToolInfo) -> Result<()> {
        if self.mesh_depth.is_none() {
            let defines = ["-DVECTIS_MESH=1".into(), "-DVECTIS_LOD_DEPTH=1".into()];
            let shader = |name, profile| compile(dxc, &self.shaders, name, profile, &defines);
            self.mesh_depth = Some(mesh_pipeline(
                d,
                &self.root,
                &shader("DrawClusters", "ms_6_6")?,
                &self.mask_depth_ps,
                &[],
                MeshDepth::Write,
            )?);
        }
        Ok(())
    }
    pub fn prepare_hiz(&mut self, d: &ID3D12Device, dxc: &DxcToolInfo) -> Result<()> {
        if self.hiz.is_none() {
            let make = |entry: &str| {
                compute(
                    d,
                    &self.root,
                    &compile(dxc, &self.shaders, entry, "cs_6_6", &[])?,
                    entry,
                )
            };
            self.hiz = Some(OcclusionPipelines {
                reset: make("HizReset")?,
                first: make("HizFirst")?,
                depth: graphics(
                    d,
                    &self.root,
                    &self.vs,
                    &self.mask_depth_ps,
                    &[],
                    true,
                    "hiz_depth",
                )?,
                reduce: make("HizReduce")?,
                retest: make("HizRetest")?,
            });
        }
        Ok(())
    }
    pub fn prepare_lighting(
        &mut self,
        d: &ID3D12Device,
        dxc: &DxcToolInfo,
        lights: Lighting,
    ) -> Result<()> {
        let shader = |entry, profile| compile(dxc, &self.shaders, entry, profile, &[]);
        if lights.shadow && self.sun_depth.is_none() {
            self.sun_cull = Some(compute(
                d,
                &self.root,
                &shader("SunCull", "cs_6_6")?,
                "sun_cull",
            )?);
            self.sun_depth = Some(graphics(
                d,
                &self.root,
                &shader("SunVS", "vs_6_6")?,
                &shader("SunPS", "ps_6_6")?,
                &[],
                true,
                "sun_depth",
            )?);
        }
        if lights.atmosphere && self.atmosphere.is_none() {
            self.atmosphere = Some(compute(
                d,
                &self.root,
                &shader("Atmosphere", "cs_6_6")?,
                "atmosphere",
            )?);
        }
        if lights.clouds && self.cloud_integrate.is_none() {
            self.cloud_lattice = Some(compute(
                d,
                &self.root,
                &shader("CloudLattice", "cs_6_6")?,
                "cloud_lattice",
            )?);
            self.cloud_integrate = Some(compute(
                d,
                &self.root,
                &shader("CloudIntegrate", "cs_6_6")?,
                "cloud_integrate",
            )?);
        }
        Ok(())
    }
    pub fn prepare_v05(&mut self, d: &ID3D12Device, dxc: &DxcToolInfo, v: &View) -> Result<()> {
        let shader = |entry, profile| compile(dxc, &self.shaders, entry, profile, &[]);
        if local_lights::has_active_local_lights(v) && self.light_cull.is_none() {
            self.light_cull = Some(compute(
                d,
                &self.root,
                &shader("LightCullCS", "cs_6_6")?,
                "light_cull",
            )?);
        }
        if local_lights::has_shadow_casting_spots(v) && self.spot_shadow_depth.is_none() {
            self.spot_shadow_cull = Some(compute(
                d,
                &self.root,
                &shader("SpotShadowCullCS", "cs_6_6")?,
                "spot_shadow_cull",
            )?);
            self.spot_shadow_depth = Some(graphics(
                d,
                &self.root,
                &shader("SpotShadowVS", "vs_6_6")?,
                &shader("SunPS", "ps_6_6")?,
                &[],
                true,
                "spot_shadow_depth",
            )?);
        }
        let wants_diag_uav = v.extra_channels.contains(&ExtraChannel::LocalDirect)
            || v.extra_channels.contains(&ExtraChannel::ShadowMask);
        if wants_diag_uav || vt::enabled() || self.visibility.is_some() {
            if self.clear_diag.is_none() {
                self.clear_diag = Some(compute(
                    d,
                    &self.root,
                    &shader("ClearDiagCS", "cs_6_6")?,
                    "clear_diag",
                )?);
            }
            if self.diag_depth.is_none() {
                self.diag_depth = Some(graphics(
                    d,
                    &self.root,
                    &self.vs,
                    &self.mask_depth_ps,
                    &[],
                    true,
                    "diag_depth",
                )?);
            }
        }
        Ok(())
    }
    pub fn prepare_blend(&mut self, d: &ID3D12Device, dxc: &DxcToolInfo, v: &View) -> Result<()> {
        let fp32 = v.extra_channels.contains(&ExtraChannel::Hdr);
        if let std::collections::btree_map::Entry::Vacant(e) = self.blend.entry((fp32, v.dxr)) {
            // A color-only PS never writes diagnostic UAVs or integer MRTs.
            let mut defines = vec!["-DHDR=SV_Target0".into(), "-DVECTIS_BLEND=1".into()];
            if v.dxr {
                defines.push("-DVECTIS_DXR=1".into());
            }
            let ps = compile(dxc, &self.shaders, "PS", "ps_6_6", &defines)?;
            let format = if fp32 {
                DXGI_FORMAT_R32G32B32A32_FLOAT
            } else {
                DXGI_FORMAT_R16G16B16A16_FLOAT
            };
            e.insert(graphics_with_depth_state(
                d,
                &self.root,
                &self.vs,
                &ps,
                &[format],
                IndexedMode::Blend,
                "transparent",
            )?);
        }
        Ok(())
    }

    pub fn prepare(
        &mut self,
        d: &ID3D12Device,
        dxc: &DxcToolInfo,
        v: &View,
        visibility: bool,
    ) -> Result<u64> {
        let channels = &v.channels;
        let extra = &v.extra_channels;
        let mut mask = if visibility { MASK_VISIBILITY } else { 0 };
        let mut defines = Vec::new();
        let mut formats = Vec::new();
        if v.display.is_some() {
            mask |= MASK_DISPLAY;
            defines.push("-DVECTIS_DISPLAY=1".into());
            if self.bounds.is_none() {
                let defines = ["-DVECTIS_WIRE=1".to_owned()];
                let vs = compile(dxc, &self.shaders, "BoundsVS", "vs_6_6", &defines)?;
                let ps = compile(dxc, &self.shaders, "WirePS", "ps_6_6", &defines)?;
                self.bounds = Some(wire_pipeline(
                    d,
                    &self.root,
                    &vs,
                    &ps,
                    D3D12_COMPARISON_FUNC_GREATER_EQUAL,
                    "display_bounds",
                )?);
            }
            if self.heat_display.is_none() {
                let ps = compile(dxc, &self.shaders, "HeatPS", "ps_6_6", &[])?;
                self.heat_display = Some(graphics(
                    d,
                    &self.root,
                    &self.sky_vs,
                    &ps,
                    &[DXGI_FORMAT_R8G8B8A8_UNORM],
                    false,
                    "display_heat",
                )?);
            }
        }
        if v.dxr {
            mask |= MASK_DXR;
            defines.push("-DVECTIS_DXR=1".to_owned());
        }
        if v.mesh_shaders {
            mask |= MASK_MESH;
            if Occlusion::enabled(v) {
                mask |= MASK_CLUSTER_HIZ;
            }
            if self.mesh_cull.is_none() {
                let make = |entry: &str| {
                    let code = compile(
                        dxc,
                        &self.shaders,
                        entry,
                        "cs_6_6",
                        &["-DVECTIS_MESH=1".into()],
                    )?;
                    compute(d, &self.root, &code, entry)
                };
                let variant = |flag: &str| {
                    let code = compile(
                        dxc,
                        &self.shaders,
                        "ClassifyClusters",
                        "cs_6_6",
                        &["-DVECTIS_MESH=1".into(), flag.into()],
                    )?;
                    compute(d, &self.root, &code, "ClassifyClusters")
                };
                self.mesh_cull = Some(MeshPipelines {
                    reset_jobs: make("ResetJobs")?,
                    begin: make("BeginClusters")?,
                    classify: make("ClassifyClusters")?,
                    classify_depth: variant("-DVECTIS_LOD_DEPTH=1")?,
                    classify_hiz: variant("-DVECTIS_CLUSTER_HIZ=1")?,
                    prepare_mesh: make("PrepareMesh")?,
                    compute_dispatch: mesh::compute_signature(d)?,
                    reset: make("Reset")?,
                    cull: make("Cull")?,
                    args: make("BuildClusterArgs")?,
                    dispatch: mesh::dispatch_signature(d, &self.root)?,
                });
            }
        }
        if v.fxaa && channels.contains(&Channel::Rgb) && self.fxaa.is_none() {
            let tm_luma = compile(
                dxc,
                &self.shaders,
                "TonemapPS",
                "ps_6_6",
                &["-DFXAA_LUMA=1".to_owned()],
            )?;
            self.tonemap_fxaa = Some(graphics(
                d,
                &self.root,
                &self.sky_vs,
                &tm_luma,
                &[DXGI_FORMAT_R8G8B8A8_UNORM],
                false,
                "tonemap_fxaa_luma",
            )?);
            let fxaa_ps = compile(dxc, &self.shaders, "FxaaPS", "ps_6_6", &[])?;
            self.fxaa = Some(graphics(
                d,
                &self.root,
                &self.sky_vs,
                &fxaa_ps,
                &[DXGI_FORMAT_R8G8B8A8_UNORM],
                false,
                "fxaa",
            )?);
        }

        let push_rt = |mask: &mut u64,
                       defines: &mut Vec<String>,
                       formats: &mut Vec<DXGI_FORMAT>,
                       bit: u64,
                       define: &str,
                       format: DXGI_FORMAT| {
            *mask |= bit;
            defines.push(format!("-D{define}=SV_Target{}", formats.len()));
            formats.push(format);
        };
        if v.needs_hdr() {
            let fp32 = extra.contains(&ExtraChannel::Hdr);
            if fp32 {
                mask |= MASK_HDR_FP32;
            }
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_HDR,
                "HDR",
                if fp32 {
                    DXGI_FORMAT_R32G32B32A32_FLOAT
                } else {
                    DXGI_FORMAT_R16G16B16A16_FLOAT
                },
            );
        }
        if channels.contains(&Channel::EntityId) {
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_ID,
                "ID",
                DXGI_FORMAT_R32_UINT,
            );
        }
        if channels.contains(&Channel::Albedo) {
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_ALBEDO,
                "ALBEDO",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            );
        }
        if channels.contains(&Channel::Normal) {
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_NORMALS,
                "NORMALS",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            );
        }
        if extra.contains(&ExtraChannel::Direct) {
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_DIRECT,
                "DIRECT",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            );
        }
        let want_amb = extra.contains(&ExtraChannel::Ambient);
        let want_ao = extra.contains(&ExtraChannel::Ao);
        if want_amb {
            if want_ao {
                mask |= MASK_AO_IN_AMBIENT;
                defines.push("-DAO_IN_AMBIENT=1".to_owned());
            }
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_AMBIENT,
                "AMBIENT",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            );
        }
        if extra.contains(&ExtraChannel::Reflection) {
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_REFLECTION,
                "REFLECTION",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            );
        }
        if extra.contains(&ExtraChannel::Emissive) {
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_EMISSIVE,
                "EMISSIVE",
                DXGI_FORMAT_R32G32B32A32_FLOAT,
            );
        }
        if want_ao && !want_amb {
            push_rt(
                &mut mask,
                &mut defines,
                &mut formats,
                MASK_AO,
                "AO",
                DXGI_FORMAT_R32_FLOAT,
            );
        }
        let want_local_direct = extra.contains(&ExtraChannel::LocalDirect);
        let want_shadow_mask = extra.contains(&ExtraChannel::ShadowMask);
        let wants_diag_uav = visibility
            || want_local_direct
            || want_shadow_mask
            || (vt::enabled() && !formats.is_empty());
        if want_local_direct {
            mask |= MASK_LOCAL_DIRECT;
            defines.push("-DVECTIS_LOCAL_DIRECT_UAV=1".to_owned());
        }
        if want_shadow_mask {
            mask |= MASK_SHADOW_MASK;
            defines.push("-DVECTIS_SHADOW_MASK_UAV=1".to_owned());
        }
        if wants_diag_uav {
            defines.push("-DVECTIS_DIAG_EARLY_Z=1".to_owned());
        }
        ensure!(
            formats.len() <= 8,
            "requested diagnostic targets ({}) exceed DX12 8-RTV limit",
            formats.len()
        );

        if let std::collections::btree_map::Entry::Vacant(e) = self.opaque.entry(mask) {
            let ps = if formats.is_empty() && !wants_diag_uav {
                self.mask_depth_ps.clone()
            } else {
                compile(dxc, &self.shaders, "PS", "ps_6_6", &defines)?
            };
            let state = if v.mesh_shaders {
                let mesh_defines = ["-DVECTIS_MESH=1".into()];
                let ms = |name, profile| compile(dxc, &self.shaders, name, profile, &mesh_defines);
                let clusters = ms("DrawClusters", "ms_6_6")?;
                // Live overdraw consumes exactly the same classified queue as colour.
                if v.display.is_some() {
                    let hiz = mask & MASK_CLUSTER_HIZ != 0;
                    if let std::collections::btree_map::Entry::Vacant(count) =
                        self.mesh_count.entry(hiz)
                    {
                        let count_ps = compile(dxc, &self.shaders, "CountPS", "ps_6_6", &[])?;
                        count.insert(mesh_pipeline(
                            d,
                            &self.root,
                            &clusters,
                            &count_ps,
                            &[],
                            MeshDepth::Disabled,
                        )?);
                    }
                }
                mesh_pipeline(
                    d,
                    &self.root,
                    &clusters,
                    &ps,
                    &formats,
                    if wants_diag_uav {
                        MeshDepth::ReadEqual
                    } else {
                        MeshDepth::Write
                    },
                )?
            } else {
                graphics_with_depth_state(
                    d,
                    &self.root,
                    &self.vs,
                    &ps,
                    &formats,
                    if wants_diag_uav {
                        IndexedMode::ReadEqual
                    } else {
                        IndexedMode::Write
                    },
                    "opaque",
                )?
            };
            e.insert(state);
        }
        let capture_heat = channels.contains(&Channel::OverdrawLod);
        if (v.display.is_some() || capture_heat) && self.clear_heat.is_none() {
            let clear = compile(dxc, &self.shaders, "ClearHeat", "cs_6_6", &[])?;
            self.clear_heat = Some(compute(d, &self.root, &clear, "clear_heat")?);
        }
        if (capture_heat || (v.display.is_some() && !v.mesh_shaders)) && self.count.is_none() {
            let ps = compile(dxc, &self.shaders, "CountPS", "ps_6_6", &[])?;
            self.count = Some(graphics(
                d,
                &self.root,
                &self.vs,
                &ps,
                &[],
                false,
                "overdraw",
            )?);
        }
        Ok(mask)
    }
}

// D3D12 parses a stream of pointer-aligned (tag, natural-alignment payload)
// records. A conventional graphics PSO descriptor has no mesh shader slot.
#[repr(C, align(8))]
struct Item<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

#[repr(C)]
struct MeshPipeline {
    root: Item<*mut std::ffi::c_void>,
    mesh: Item<D3D12_SHADER_BYTECODE>,
    pixel: Item<D3D12_SHADER_BYTECODE>,
    topology: Item<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    rasterizer: Item<D3D12_RASTERIZER_DESC>,
    depth: Item<D3D12_DEPTH_STENCIL_DESC>,
    depth_format: Item<DXGI_FORMAT>,
    targets: Item<D3D12_RT_FORMAT_ARRAY>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum MeshDepth {
    Disabled,
    Write,
    ReadEqual,
}

pub(super) fn mesh_pipeline(
    d: &ID3D12Device,
    root: &ID3D12RootSignature,
    mesh: &[u8],
    pixel: &[u8],
    formats: &[DXGI_FORMAT],
    depth: MeshDepth,
) -> Result<ID3D12PipelineState> {
    let mut rt = D3D12_RT_FORMAT_ARRAY {
        NumRenderTargets: formats.len() as u32,
        ..Default::default()
    };
    rt.RTFormats[..formats.len()].copy_from_slice(formats);
    let mut stream = MeshPipeline {
        root: Item(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE,
            root.as_raw(),
        ),
        mesh: Item(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, bytecode(mesh)),
        pixel: Item(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS,
            if pixel.is_empty() {
                Default::default()
            } else {
                bytecode(pixel)
            },
        ),
        topology: Item(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
            D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        ),
        rasterizer: Item(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER,
            D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                FrontCounterClockwise: true.into(),
                DepthClipEnable: true.into(),
                ..Default::default()
            },
        ),
        depth: Item(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
            D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: (depth != MeshDepth::Disabled).into(),
                DepthWriteMask: if depth == MeshDepth::Write {
                    D3D12_DEPTH_WRITE_MASK_ALL
                } else {
                    D3D12_DEPTH_WRITE_MASK_ZERO
                },
                DepthFunc: if depth == MeshDepth::ReadEqual {
                    D3D12_COMPARISON_FUNC_EQUAL
                } else {
                    D3D12_COMPARISON_FUNC_GREATER_EQUAL
                },
                ..Default::default()
            },
        ),
        depth_format: Item(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT,
            if depth == MeshDepth::Disabled {
                DXGI_FORMAT_UNKNOWN
            } else {
                DXGI_FORMAT_D32_FLOAT
            },
        ),
        targets: Item(
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS,
            rt,
        ),
    };
    let d2: ID3D12Device2 = d.cast()?;
    let pso = unsafe {
        d2.CreatePipelineState(&D3D12_PIPELINE_STATE_STREAM_DESC {
            SizeInBytes: size_of::<MeshPipeline>(),
            pPipelineStateSubobjectStream: std::ptr::from_mut(&mut stream).cast(),
        })
    }
    .context("create mesh pipeline")?;
    set_d3d_name(
        &pso,
        if depth == MeshDepth::Disabled {
            "city.meshlet_overdraw"
        } else {
            "city.meshlets"
        },
    );
    Ok(pso)
}

fn wire_pipeline(
    d: &ID3D12Device,
    root: &ID3D12RootSignature,
    vs: &[u8],
    ps: &[u8],
    depth_func: D3D12_COMPARISON_FUNC,
    name: &str,
) -> Result<ID3D12PipelineState> {
    let mut rtv = [DXGI_FORMAT_UNKNOWN; 8];
    rtv[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    let mut blend = D3D12_BLEND_DESC::default();
    for rt in &mut blend.RenderTarget {
        *rt = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: 15,
            ..Default::default()
        };
    }
    let rt0 = &mut blend.RenderTarget[0];
    rt0.BlendEnable = true.into();
    rt0.SrcBlend = D3D12_BLEND_SRC_ALPHA;
    rt0.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    rt0.SrcBlendAlpha = D3D12_BLEND_ONE;
    rt0.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
    let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        VS: bytecode(vs),
        PS: bytecode(ps),
        BlendState: blend,
        SampleMask: u32::MAX,
        RasterizerState: D3D12_RASTERIZER_DESC {
            FillMode: D3D12_FILL_MODE_SOLID,
            CullMode: D3D12_CULL_MODE_NONE,
            FrontCounterClockwise: true.into(),
            DepthClipEnable: true.into(),
            ..Default::default()
        },
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: true.into(),
            DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ZERO,
            DepthFunc: depth_func,
            ..Default::default()
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE,
        NumRenderTargets: 1,
        RTVFormats: rtv,
        DSVFormat: DXGI_FORMAT_D32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let result = unsafe { d.CreateGraphicsPipelineState(&desc) };
    unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
    let pso = result.with_context(|| format!("create {name}"))?;
    set_d3d_name(&pso, name);
    Ok(pso)
}
