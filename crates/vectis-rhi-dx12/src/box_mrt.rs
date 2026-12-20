//! M1 Headless DX12 Reversed-Z + MRT (`RT0 = R8G8B8A8_UNORM`, `RT1 = R32_UINT entity_id`)
//! opaque box renderer using SM 6.6 Bindless `ResourceDescriptorHeap`.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufWriter;
use std::mem::{size_of, ManuallyDrop};
use std::path::{Path, PathBuf};
use std::ptr;

use vectis_math::{ChunkCoord, OrthoCamera, Quat};
use vectis_protocol::{
    AdapterInfo, AdapterSelection, DxcToolInfo, ErrorCode, ProtocolError, SnapshotEntityRecord,
    IDENTITY_ROTATION_XYZW,
};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN,
    DXGI_SAMPLE_DESC,
};

use crate::adapter::{probe_adapter_capabilities, select_adapter};
use crate::device::{set_d3d_name, Dx12Context};
use crate::dxc::{compile_hlsl, discover_dxc};

const BG_RGBA_F32: [f32; 4] = [16.0 / 255.0, 24.0 / 255.0, 40.0 / 255.0, 1.0];

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameConstants {
    view_proj_rows: [[f32; 4]; 4],
    sun_dir_and_ambient: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BoxVertex {
    position: [f32; 3],
    normal: [f32; 3],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuChunkHeader {
    origin_rel: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GpuBoxInstance {
    local_position: [f32; 3],
    chunk_index: u32,
    half_extents: [f32; 3],
    short_id: u32,
    color_rgb: [f32; 3],
    pad: f32,
    rotation: [f32; 4],
}
const _: () = assert!(size_of::<GpuBoxInstance>() == 64);

/// Request to render one or more views of the same frozen M1 scene into offscreen RGB + lossless
/// `R32_UINT entity_id` buffers.
pub struct MrtRenderScene<'a> {
    pub adapter: &'a AdapterSelection,
    pub enable_debug_layer: bool,
    pub enable_gbv: bool,
    pub shader_dir: Option<&'a Path>,
    pub chunk_size: f64,
    pub sun_angle_deg: [f64; 2],
    pub entities: &'a [SnapshotEntityRecord],
}

/// Specification for a single offscreen view inside a batch.
pub struct MrtViewSpec {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub camera: OrthoCamera,
    pub rgb_png_out: Option<PathBuf>,
    pub entity_id_u32_out: Option<PathBuf>,
}

/// Rendered view outputs and lossless short-ID -> persistent `EntityId` table.
pub struct MrtViewOutput {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba8: Vec<u8>,
    pub entity_ids: Vec<u32>,
    pub short_id_to_entity: BTreeMap<u32, String>,
}

/// Complete output for an M1 offscreen MRT render batch.
pub struct MrtBatchOutput {
    pub adapter: AdapterInfo,
    pub dxc: DxcToolInfo,
    pub views: Vec<MrtViewOutput>,
    pub debug_layer_messages: Vec<String>,
}

fn unit_box_geometry() -> ([BoxVertex; 24], [u32; 36]) {
    #[rustfmt::skip]
    let raw: [[f32; 6]; 24] = [
        // +Y (top roof)
        [-1.0,  1.0, -1.0,  0.0,  1.0,  0.0],
        [ 1.0,  1.0, -1.0,  0.0,  1.0,  0.0],
        [ 1.0,  1.0,  1.0,  0.0,  1.0,  0.0],
        [-1.0,  1.0,  1.0,  0.0,  1.0,  0.0],
        // -Y
        [-1.0, -1.0,  1.0,  0.0, -1.0,  0.0],
        [ 1.0, -1.0,  1.0,  0.0, -1.0,  0.0],
        [ 1.0, -1.0, -1.0,  0.0, -1.0,  0.0],
        [-1.0, -1.0, -1.0,  0.0, -1.0,  0.0],
        // +X
        [ 1.0, -1.0, -1.0,  1.0,  0.0,  0.0],
        [ 1.0, -1.0,  1.0,  1.0,  0.0,  0.0],
        [ 1.0,  1.0,  1.0,  1.0,  0.0,  0.0],
        [ 1.0,  1.0, -1.0,  1.0,  0.0,  0.0],
        // -X
        [-1.0, -1.0,  1.0, -1.0,  0.0,  0.0],
        [-1.0, -1.0, -1.0, -1.0,  0.0,  0.0],
        [-1.0,  1.0, -1.0, -1.0,  0.0,  0.0],
        [-1.0,  1.0,  1.0, -1.0,  0.0,  0.0],
        // +Z
        [-1.0, -1.0,  1.0,  0.0,  0.0,  1.0],
        [ 1.0, -1.0,  1.0,  0.0,  0.0,  1.0],
        [ 1.0,  1.0,  1.0,  0.0,  0.0,  1.0],
        [-1.0,  1.0,  1.0,  0.0,  0.0,  1.0],
        // -Z
        [ 1.0, -1.0, -1.0,  0.0,  0.0, -1.0],
        [-1.0, -1.0, -1.0,  0.0,  0.0, -1.0],
        [-1.0,  1.0, -1.0,  0.0,  0.0, -1.0],
        [ 1.0,  1.0, -1.0,  0.0,  0.0, -1.0],
    ];
    let mut verts = [BoxVertex {
        position: [0.0; 3],
        normal: [0.0; 3],
    }; 24];
    for (i, r) in raw.iter().enumerate() {
        verts[i] = BoxVertex {
            position: [r[0], r[1], r[2]],
            normal: [r[3], r[4], r[5]],
        };
    }
    let mut indices = [0u32; 36];
    for face in 0..6usize {
        let base = (face * 4) as u32;
        let off = face * 6;
        indices[off] = base;
        indices[off + 1] = base + 1;
        indices[off + 2] = base + 2;
        indices[off + 3] = base;
        indices[off + 4] = base + 2;
        indices[off + 5] = base + 3;
    }
    (verts, indices)
}

fn resolve_m1_shader_dir(override_dir: Option<&Path>) -> Result<PathBuf, ProtocolError> {
    if let Some(dir) = override_dir {
        if dir.join("box_mrt.hlsl").is_file() {
            return Ok(dir.to_path_buf());
        }
        let nested = dir.join("m1");
        if nested.join("box_mrt.hlsl").is_file() {
            return Ok(nested);
        }
    }
    let mut roots = Vec::new();
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd);
    }
    if let Ok(exe) = std::env::current_exe() {
        for a in exe.ancestors().skip(1).take(5) {
            roots.push(a.to_path_buf());
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(ws) = manifest_dir.parent().and_then(|p| p.parent()) {
        roots.push(ws.to_path_buf());
    }
    for root in roots {
        let candidate = root.join("shaders").join("m1");
        if candidate.join("box_mrt.hlsl").is_file() {
            return Ok(candidate);
        }
    }
    Err(ProtocolError::new(
        ErrorCode::ShaderCompileFailed,
        "could not locate shaders/m1/box_mrt.hlsl",
    ))
}

pub(crate) fn heap_props(heap_type: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    }
}

pub(crate) fn record_transition(
    cmd_list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut barriers = [D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: ManuallyDrop::new(Some(resource.clone())),
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }];
    unsafe {
        cmd_list.ResourceBarrier(&barriers);
        let tr = &mut *barriers[0].Anonymous.Transition;
        ManuallyDrop::drop(&mut tr.pResource);
        ManuallyDrop::drop(&mut barriers[0].Anonymous.Transition);
    }
}

pub(crate) fn create_upload_buffer(
    device: &ID3D12Device,
    bytes: &[u8],
    name: &str,
) -> Result<ID3D12Resource, ProtocolError> {
    let aligned = (bytes.len().max(256) + 255) & !255;
    let mut res_opt: Option<ID3D12Resource> = None;
    unsafe {
        device
            .CreateCommittedResource(
                &heap_props(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(aligned as u64),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut res_opt,
            )
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create upload buffer '{name}' failed: {e}"),
                )
            })?;
    }
    let res = res_opt.unwrap();
    set_d3d_name(&res, name);
    unsafe {
        let mut dst = ptr::null_mut();
        res.Map(0, None, Some(&mut dst)).map_err(|e| {
            ProtocolError::new(ErrorCode::Dx12Error, format!("map '{name}' failed: {e}"))
        })?;
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
        res.Unmap(0, None);
    }
    Ok(res)
}

pub(crate) fn sun_direction_from_angles(azimuth_deg: f64, elevation_deg: f64) -> [f32; 3] {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    let x = (el.cos() * az.cos()) as f32;
    let y = el.sin() as f32;
    let z = (el.cos() * az.sin()) as f32;
    [x, y, z]
}

fn write_atomic_file(path: &Path, bytes: &[u8]) -> Result<(), ProtocolError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::IoError,
                    format!("create parent dir {} failed: {e}", parent.display()),
                )
            })?;
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("write temp {} failed: {e}", tmp.display()),
        )
    })?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        ProtocolError::new(
            ErrorCode::IoError,
            format!("rename {} -> {} failed: {e}", tmp.display(), path.display()),
        )
    })
}

fn write_rgba8_png_atomic(
    path: &Path,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> Result<(), ProtocolError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::IoError,
                    format!("create parent dir {} failed: {e}", parent.display()),
                )
            })?;
        }
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    {
        let f = File::create(&tmp).map_err(|e| {
            ProtocolError::new(ErrorCode::IoError, format!("create png temp failed: {e}"))
        })?;
        let mut enc = png::Encoder::new(BufWriter::new(f), width, height);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().map_err(|e| {
            ProtocolError::new(ErrorCode::IoError, format!("png write_header failed: {e}"))
        })?;
        w.write_image_data(rgba).map_err(|e| {
            ProtocolError::new(
                ErrorCode::IoError,
                format!("png write_image_data failed: {e}"),
            )
        })?;
    }
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        ProtocolError::new(
            ErrorCode::IoError,
            format!("publish png {} failed: {e}", path.display()),
        )
    })
}

/// Render all views in `views` against the frozen `scene` using DX12 SM 6.6 Bindless MRT
/// (Reversed-Z `D32_FLOAT` depth, `RT0 = R8G8B8A8_UNORM`, `RT1 = R32_UINT entity_id`).
pub fn render_m1_mrt_views(
    scene: &MrtRenderScene<'_>,
    views: &[MrtViewSpec],
) -> Result<MrtBatchOutput, ProtocolError> {
    render_m1_mrt_views_inner(scene, None, views)
}

/// Render all views in `views` with optional per-entity unit `[x, y, z, w]` quaternion rotations
/// (matching `SnapshotManifest::timings_ms.entity_rotations`).
pub fn render_m1_mrt_views_with_rotations(
    scene: &MrtRenderScene<'_>,
    rotations: &BTreeMap<String, [f64; 4]>,
    views: &[MrtViewSpec],
) -> Result<MrtBatchOutput, ProtocolError> {
    render_m1_mrt_views_inner(scene, Some(rotations), views)
}

fn render_m1_mrt_views_inner(
    scene: &MrtRenderScene<'_>,
    rotations: Option<&BTreeMap<String, [f64; 4]>>,
    views: &[MrtViewSpec],
) -> Result<MrtBatchOutput, ProtocolError> {
    vectis_protocol::validate_debug_flags(scene.enable_debug_layer, scene.enable_gbv)?;
    let dxc = discover_dxc()?;
    let shader_dir = resolve_m1_shader_dir(scene.shader_dir)?;
    let hlsl = shader_dir.join("box_mrt.hlsl");
    let vs = compile_hlsl(&dxc, &hlsl, "vs_main", "vs_6_6", Some(&shader_dir))?;
    let ps = compile_hlsl(&dxc, &hlsl, "ps_main", "ps_6_6", Some(&shader_dir))?;
    render_m1_mrt_views_with_dxil_inner(scene, rotations, views, dxc, &vs, &ps)
}

/// Render with the immutable shader pair recorded at bake time. No source files
/// or local DXC installation are needed when using a compiled world revision.
pub fn render_m1_mrt_views_with_dxil(
    scene: &MrtRenderScene<'_>,
    views: &[MrtViewSpec],
    dxc: DxcToolInfo,
    vs_dxil: &[u8],
    ps_dxil: &[u8],
) -> Result<MrtBatchOutput, ProtocolError> {
    render_m1_mrt_views_with_dxil_inner(scene, None, views, dxc, vs_dxil, ps_dxil)
}

/// Render with precompiled DXIL and per-entity `[x, y, z, w]` quaternion rotations.
pub fn render_m1_mrt_views_with_dxil_and_rotations(
    scene: &MrtRenderScene<'_>,
    rotations: &BTreeMap<String, [f64; 4]>,
    views: &[MrtViewSpec],
    dxc: DxcToolInfo,
    vs_dxil: &[u8],
    ps_dxil: &[u8],
) -> Result<MrtBatchOutput, ProtocolError> {
    render_m1_mrt_views_with_dxil_inner(scene, Some(rotations), views, dxc, vs_dxil, ps_dxil)
}

fn render_m1_mrt_views_with_dxil_inner(
    scene: &MrtRenderScene<'_>,
    rotations: Option<&BTreeMap<String, [f64; 4]>>,
    views: &[MrtViewSpec],
    dxc: DxcToolInfo,
    vs_dxil: &[u8],
    ps_dxil: &[u8],
) -> Result<MrtBatchOutput, ProtocolError> {
    vectis_protocol::validate_debug_flags(scene.enable_debug_layer, scene.enable_gbv)?;
    let (adapter, mut adapter_info) = select_adapter(scene.adapter, scene.enable_debug_layer)?;

    let caps = probe_adapter_capabilities(&adapter, &adapter_info, None, scene.enable_debug_layer);
    if !caps.device_created || !caps.supports_sm_6_6 || !caps.supports_binding_tier_3 {
        return Err(ProtocolError::new(
            ErrorCode::UnsupportedDevice,
            format!(
                "adapter '{}' (LUID {}) lacks SM 6.6 / Tier 3 support",
                adapter_info.name, adapter_info.luid
            ),
        ));
    }
    adapter_info.capabilities = Some(caps);

    let mut ctx = Dx12Context::new(
        &adapter,
        adapter_info.clone(),
        scene.enable_debug_layer,
        scene.enable_gbv,
    )?;

    // Root Signature: 4x 32-bit bindless descriptor indices + CBV/SRV/UAV directly indexed.
    let root_param = D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 4,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    };
    let rs_desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: &root_param,
                NumStaticSamplers: 0,
                pStaticSamplers: ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED,
            },
        },
    };
    let mut rs_blob = None;
    let root_sig: ID3D12RootSignature = unsafe {
        D3D12SerializeVersionedRootSignature(&rs_desc, &mut rs_blob, None).map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("serialize M1 MRT root signature failed: {e}"),
            )
        })?;
        let blob = rs_blob.unwrap();
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
        ctx.device.CreateRootSignature(0, bytes).map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("CreateRootSignature(M1 MRT) failed: {e}"),
            )
        })?
    };
    set_d3d_name(&root_sig, "Vectis::M1BoxMrtRS");

    // Graphics PSO: 2 Render Targets (RGBA8 + R32_UINT), D32_FLOAT Reversed-Z (GREATER_EQUAL).
    let mut blend_state = D3D12_BLEND_DESC::default();
    for rt in blend_state.RenderTarget.iter_mut().take(2) {
        *rt = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: false.into(),
            LogicOpEnable: false.into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
        };
    }

    let rasterizer = D3D12_RASTERIZER_DESC {
        FillMode: D3D12_FILL_MODE_SOLID,
        CullMode: D3D12_CULL_MODE_NONE,
        FrontCounterClockwise: false.into(),
        DepthBias: 0,
        DepthBiasClamp: 0.0,
        SlopeScaledDepthBias: 0.0,
        DepthClipEnable: true.into(),
        MultisampleEnable: false.into(),
        AntialiasedLineEnable: false.into(),
        ForcedSampleCount: 0,
        ConservativeRaster: D3D12_CONSERVATIVE_RASTERIZATION_MODE_OFF,
    };

    let depth_stencil = D3D12_DEPTH_STENCIL_DESC {
        DepthEnable: true.into(),
        DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
        DepthFunc: D3D12_COMPARISON_FUNC_GREATER_EQUAL, // Reversed-Z
        StencilEnable: false.into(),
        ..Default::default()
    };

    let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
    rtv_formats[1] = DXGI_FORMAT_R32_UINT;

    let mut pso_desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root_sig.clone())),
        VS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: vs_dxil.as_ptr() as *const _,
            BytecodeLength: vs_dxil.len(),
        },
        PS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: ps_dxil.as_ptr() as *const _,
            BytecodeLength: ps_dxil.len(),
        },
        BlendState: blend_state,
        SampleMask: u32::MAX,
        RasterizerState: rasterizer,
        DepthStencilState: depth_stencil,
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: ptr::null(),
            NumElements: 0,
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 2,
        RTVFormats: rtv_formats,
        DSVFormat: DXGI_FORMAT_D32_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        NodeMask: 0,
        Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
        ..Default::default()
    };

    let pso_res = unsafe { ctx.device.CreateGraphicsPipelineState(&pso_desc) };
    unsafe {
        ManuallyDrop::drop(&mut pso_desc.pRootSignature);
    }
    let pso: ID3D12PipelineState = pso_res.map_err(|e| {
        ProtocolError::new(
            ErrorCode::Dx12Error,
            format!("CreateGraphicsPipelineState(M1BoxMrt) failed: {e}"),
        )
    })?;
    set_d3d_name(&pso, "Vectis::M1BoxMrtPSO");

    // Upload shared unit-box vertex & index buffers once for all views.
    let (verts, indices) = unit_box_geometry();
    let vb_bytes = unsafe {
        std::slice::from_raw_parts(
            verts.as_ptr() as *const u8,
            size_of::<BoxVertex>() * verts.len(),
        )
    };
    let ib_bytes = unsafe {
        std::slice::from_raw_parts(
            indices.as_ptr() as *const u8,
            size_of::<u32>() * indices.len(),
        )
    };
    let vb_res = create_upload_buffer(&ctx.device, vb_bytes, "Vectis::M1UnitBoxVB")?;
    let ib_res = create_upload_buffer(&ctx.device, ib_bytes, "Vectis::M1UnitBoxIB")?;

    // Assign deterministic dense short IDs (1..=N) in sorted persistent EntityId order.
    let mut sorted_entities: Vec<&SnapshotEntityRecord> = scene.entities.iter().collect();
    sorted_entities.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));

    let mut chunk_index_map: BTreeMap<ChunkCoord, u32> = BTreeMap::new();
    let mut chunk_coords: Vec<ChunkCoord> = Vec::new();
    let mut short_id_to_entity: BTreeMap<u32, String> = BTreeMap::new();
    let mut gpu_instances: Vec<GpuBoxInstance> = Vec::with_capacity(sorted_entities.len());

    for (i, e) in sorted_entities.iter().enumerate() {
        let short_id = (i as u32) + 1; // 0 is strictly reserved for background
        short_id_to_entity.insert(short_id, e.entity_id.clone());

        let chunk_idx = *chunk_index_map.entry(e.home_chunk).or_insert_with(|| {
            let idx = chunk_coords.len() as u32;
            chunk_coords.push(e.home_chunk);
            idx
        });
        let chunk_origin = e.home_chunk.origin(scene.chunk_size);
        let local_pos = (e.position - chunk_origin).to_f32_array();
        let raw_rot = rotations
            .and_then(|m| m.get(&e.entity_id).copied())
            .unwrap_or(IDENTITY_ROTATION_XYZW);
        let q = Quat::from_xyzw(raw_rot).try_normalize().ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("entity '{}' has invalid rotation {raw_rot:?}", e.entity_id),
            )
        })?;
        let rotation = if q.is_identity() {
            [0.0, 0.0, 0.0, 1.0]
        } else {
            let c = q.canonicalize();
            [c.x as f32, c.y as f32, c.z as f32, c.w as f32]
        };

        gpu_instances.push(GpuBoxInstance {
            local_position: local_pos,
            chunk_index: chunk_idx,
            half_extents: e.half_extents.to_f32_array(),
            short_id,
            color_rgb: e.color,
            pad: 0.0,
            rotation,
        });
    }

    if chunk_coords.is_empty() {
        chunk_coords.push(ChunkCoord::new(0, 0));
    }

    let inst_bytes = if gpu_instances.is_empty() {
        vec![0u8; size_of::<GpuBoxInstance>()]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                gpu_instances.as_ptr() as *const u8,
                size_of::<GpuBoxInstance>() * gpu_instances.len(),
            )
            .to_vec()
        }
    };
    let inst_res = create_upload_buffer(&ctx.device, &inst_bytes, "Vectis::M1BoxInstances")?;

    let sun_dir = sun_direction_from_angles(scene.sun_angle_deg[0], scene.sun_angle_deg[1]);
    let mut outputs = Vec::with_capacity(views.len());

    for view in views {
        if view.width == 0 || view.height == 0 {
            return Err(ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!(
                    "view '{}' has invalid dimensions {}x{}",
                    view.name, view.width, view.height
                ),
            ));
        }

        // Per-view camera-relative chunk origins computed in f64 -> f32.
        let chunk_headers: Vec<GpuChunkHeader> = chunk_coords
            .iter()
            .map(|c| {
                let rel = c.relative_origin_f32(scene.chunk_size, view.camera.position);
                GpuChunkHeader {
                    origin_rel: [rel[0], rel[1], rel[2], 0.0],
                }
            })
            .collect();
        let chunk_bytes = unsafe {
            std::slice::from_raw_parts(
                chunk_headers.as_ptr() as *const u8,
                size_of::<GpuChunkHeader>() * chunk_headers.len(),
            )
        };
        let chunk_res = create_upload_buffer(&ctx.device, chunk_bytes, "Vectis::M1ChunkHeaders")?;

        let frame_consts = FrameConstants {
            view_proj_rows: view.camera.view_proj_relative_rows(),
            sun_dir_and_ambient: [sun_dir[0], sun_dir[1], sun_dir[2], 0.35],
        };
        let frame_bytes = unsafe {
            std::slice::from_raw_parts(
                &frame_consts as *const FrameConstants as *const u8,
                size_of::<FrameConstants>(),
            )
        };
        let frame_res = create_upload_buffer(&ctx.device, frame_bytes, "Vectis::M1FrameCB")?;

        // Descriptor heaps: 4 SRV/CBV slots, 2 RTV slots, 1 DSV slot.
        let srv_heap: ID3D12DescriptorHeap = unsafe {
            ctx.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 4,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("create SRV heap: {e}"))
                })?
        };
        let rtv_heap: ID3D12DescriptorHeap = unsafe {
            ctx.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: 2,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("create RTV heap: {e}"))
                })?
        };
        let dsv_heap: ID3D12DescriptorHeap = unsafe {
            ctx.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                    NumDescriptors: 1,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("create DSV heap: {e}"))
                })?
        };

        let srv_inc = unsafe {
            ctx.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                as usize
        };
        let srv_base = unsafe { srv_heap.GetCPUDescriptorHandleForHeapStart() };
        let rtv_inc = unsafe {
            ctx.device
                .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
                as usize
        };
        let rtv_base = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };
        let dsv_handle = unsafe { dsv_heap.GetCPUDescriptorHandleForHeapStart() };

        // Populate Bindless descriptors: [0]=VB, [1]=Chunks, [2]=Instances, [3]=FrameCBV.
        let make_sb_srv = |count: u32, stride: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_UNKNOWN,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: count.max(1),
                    StructureByteStride: stride,
                    Flags: D3D12_BUFFER_SRV_FLAG_NONE,
                },
            },
        };
        let vb_srv = make_sb_srv(verts.len() as u32, size_of::<BoxVertex>() as u32);
        let ch_srv = make_sb_srv(
            chunk_headers.len() as u32,
            size_of::<GpuChunkHeader>() as u32,
        );
        let inst_srv = make_sb_srv(
            gpu_instances.len().max(1) as u32,
            size_of::<GpuBoxInstance>() as u32,
        );
        let frame_cbv = D3D12_CONSTANT_BUFFER_VIEW_DESC {
            BufferLocation: unsafe { frame_res.GetGPUVirtualAddress() },
            SizeInBytes: ((size_of::<FrameConstants>() + 255) & !255) as u32,
        };

        unsafe {
            ctx.device
                .CreateShaderResourceView(&vb_res, Some(&vb_srv), srv_base);
            ctx.device.CreateShaderResourceView(
                &chunk_res,
                Some(&ch_srv),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_base.ptr + srv_inc,
                },
            );
            ctx.device.CreateShaderResourceView(
                &inst_res,
                Some(&inst_srv),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_base.ptr + 2 * srv_inc,
                },
            );
            ctx.device.CreateConstantBufferView(
                Some(&frame_cbv),
                D3D12_CPU_DESCRIPTOR_HANDLE {
                    ptr: srv_base.ptr + 3 * srv_inc,
                },
            );
        }

        // Create RT0 (RGB8), RT1 (R32_UINT entity_id), DSV (D32_FLOAT Reversed-Z clear 0.0).
        let rt0_desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: view.width as u64,
            Height: view.height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        };
        let rt1_desc = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ..rt0_desc
        };
        let dsv_desc = D3D12_RESOURCE_DESC {
            Format: DXGI_FORMAT_D32_FLOAT,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            ..rt0_desc
        };

        let rt0_clear = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: BG_RGBA_F32 },
        };
        let rt1_clear = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_R32_UINT,
            Anonymous: D3D12_CLEAR_VALUE_0 { Color: [0.0; 4] },
        };
        let dsv_clear = D3D12_CLEAR_VALUE {
            Format: DXGI_FORMAT_D32_FLOAT,
            Anonymous: D3D12_CLEAR_VALUE_0 {
                DepthStencil: D3D12_DEPTH_STENCIL_VALUE {
                    Depth: 0.0, // Reversed-Z far clear
                    Stencil: 0,
                },
            },
        };

        let mut rt0_opt: Option<ID3D12Resource> = None;
        let mut rt1_opt: Option<ID3D12Resource> = None;
        let mut dsv_opt: Option<ID3D12Resource> = None;
        unsafe {
            ctx.device
                .CreateCommittedResource(
                    &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    &rt0_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    Some(&rt0_clear),
                    &mut rt0_opt,
                )
                .map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("create RT0: {e}"))
                })?;
            ctx.device
                .CreateCommittedResource(
                    &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    &rt1_desc,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    Some(&rt1_clear),
                    &mut rt1_opt,
                )
                .map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("create RT1: {e}"))
                })?;
            ctx.device
                .CreateCommittedResource(
                    &heap_props(D3D12_HEAP_TYPE_DEFAULT),
                    D3D12_HEAP_FLAG_NONE,
                    &dsv_desc,
                    D3D12_RESOURCE_STATE_DEPTH_WRITE,
                    Some(&dsv_clear),
                    &mut dsv_opt,
                )
                .map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("create DSV: {e}"))
                })?;
        }
        let rt0 = rt0_opt.unwrap();
        let rt1 = rt1_opt.unwrap();
        let dsv = dsv_opt.unwrap();
        set_d3d_name(&rt0, "Vectis::M1RgbRT");
        set_d3d_name(&rt1, "Vectis::M1EntityIdRT");
        set_d3d_name(&dsv, "Vectis::M1ReversedZDepth");

        let rtv0 = rtv_base;
        let rtv1 = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: rtv_base.ptr + rtv_inc,
        };
        unsafe {
            ctx.device.CreateRenderTargetView(&rt0, None, rtv0);
            ctx.device.CreateRenderTargetView(&rt1, None, rtv1);
            ctx.device.CreateDepthStencilView(&dsv, None, dsv_handle);
        }

        // Allocate aligned readback buffers for both RT0 and RT1.
        let mut fp0 = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes0 = 0u64;
        let mut fp1 = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes1 = 0u64;
        unsafe {
            ctx.device.GetCopyableFootprints(
                &rt0_desc,
                0,
                1,
                0,
                Some(&mut fp0),
                None,
                None,
                Some(&mut bytes0),
            );
            ctx.device.GetCopyableFootprints(
                &rt1_desc,
                0,
                1,
                0,
                Some(&mut fp1),
                None,
                None,
                Some(&mut bytes1),
            );
        }

        let mut rb0_opt: Option<ID3D12Resource> = None;
        let mut rb1_opt: Option<ID3D12Resource> = None;
        unsafe {
            ctx.device
                .CreateCommittedResource(
                    &heap_props(D3D12_HEAP_TYPE_READBACK),
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(bytes0),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb0_opt,
                )
                .map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("create RB0: {e}"))
                })?;
            ctx.device
                .CreateCommittedResource(
                    &heap_props(D3D12_HEAP_TYPE_READBACK),
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(bytes1),
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut rb1_opt,
                )
                .map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("create RB1: {e}"))
                })?;
        }
        let rb0 = rb0_opt.unwrap();
        let rb1 = rb1_opt.unwrap();
        set_d3d_name(&rb0, "Vectis::M1RgbReadback");
        set_d3d_name(&rb1, "Vectis::M1EntityIdReadback");

        // Record draw commands + dual readback.
        let alloc: ID3D12CommandAllocator = unsafe {
            ctx.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .map_err(|e| ProtocolError::new(ErrorCode::Dx12Error, format!("cmd alloc: {e}")))?
        };
        let cmd: ID3D12GraphicsCommandList = unsafe {
            ctx.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, Some(&pso))
                .map_err(|e| ProtocolError::new(ErrorCode::Dx12Error, format!("cmd list: {e}")))?
        };
        set_d3d_name(&cmd, "Vectis::M1BoxMrtPass");

        let viewport = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: view.width as f32,
            Height: view.height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let scissor = RECT {
            left: 0,
            top: 0,
            right: view.width as i32,
            bottom: view.height as i32,
        };
        let ib_view = D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: unsafe { ib_res.GetGPUVirtualAddress() },
            SizeInBytes: (size_of::<u32>() * indices.len()) as u32,
            Format: DXGI_FORMAT_R32_UINT,
        };
        let bindless_consts = [0u32, 1u32, 2u32, 3u32];

        unsafe {
            cmd.ClearRenderTargetView(rtv0, &BG_RGBA_F32, None);
            cmd.ClearRenderTargetView(rtv1, &[0.0; 4], None);
            cmd.ClearDepthStencilView(dsv_handle, D3D12_CLEAR_FLAG_DEPTH, 0.0, 0, &[]);

            // Contiguous 2-RTV range starting at rtv0.
            cmd.OMSetRenderTargets(2, Some(&rtv0), true, Some(&dsv_handle));
            cmd.RSSetViewports(&[viewport]);
            cmd.RSSetScissorRects(&[scissor]);
            cmd.SetDescriptorHeaps(&[Some(srv_heap.clone())]);
            cmd.SetGraphicsRootSignature(&root_sig);
            cmd.SetGraphicsRoot32BitConstants(0, 4, bindless_consts.as_ptr() as *const _, 0);
            cmd.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            cmd.IASetIndexBuffer(Some(&ib_view));

            if !gpu_instances.is_empty() {
                cmd.DrawIndexedInstanced(indices.len() as u32, gpu_instances.len() as u32, 0, 0, 0);
            }
        }

        record_transition(
            &cmd,
            &rt0,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );
        record_transition(
            &cmd,
            &rt1,
            D3D12_RESOURCE_STATE_RENDER_TARGET,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        );

        unsafe {
            let copy_rt_to_rb =
                |rt: &ID3D12Resource,
                 rb: &ID3D12Resource,
                 fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
                    let mut src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: ManuallyDrop::new(Some(rt.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: 0,
                        },
                    };
                    let mut dst = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: ManuallyDrop::new(Some(rb.clone())),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: fp,
                        },
                    };
                    cmd.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                    ManuallyDrop::drop(&mut src.pResource);
                    ManuallyDrop::drop(&mut dst.pResource);
                };
            copy_rt_to_rb(&rt0, &rb0, fp0);
            copy_rt_to_rb(&rt1, &rb1, fp1);

            cmd.Close().map_err(|e| {
                ProtocolError::new(ErrorCode::Dx12Error, format!("cmd.Close(M1): {e}"))
            })?;
        }

        ctx.execute_and_wait(&cmd)?;

        // Read back RT0 (RGBA8) and RT1 (lossless R32_UINT).
        let tight_row_bytes = (view.width as usize) * 4;
        let mut rgba8 = vec![0u8; tight_row_bytes * (view.height as usize)];
        let mut id_bytes = vec![0u8; tight_row_bytes * (view.height as usize)];

        unsafe {
            let read_surface = |rb: &ID3D12Resource,
                                total: u64,
                                fp: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
                                out: &mut [u8]|
             -> Result<(), ProtocolError> {
                let mut ptr_map = ptr::null_mut();
                let range = D3D12_RANGE {
                    Begin: 0,
                    End: total as usize,
                };
                rb.Map(0, Some(&range), Some(&mut ptr_map)).map_err(|e| {
                    ProtocolError::new(ErrorCode::Dx12Error, format!("map readback: {e}"))
                })?;
                let src_base = (ptr_map as *const u8).add(fp.Offset as usize);
                let pitch = fp.Footprint.RowPitch as usize;
                for y in 0..view.height as usize {
                    ptr::copy_nonoverlapping(
                        src_base.add(y * pitch),
                        out.as_mut_ptr().add(y * tight_row_bytes),
                        tight_row_bytes,
                    );
                }
                let empty = D3D12_RANGE { Begin: 0, End: 0 };
                rb.Unmap(0, Some(&empty));
                Ok(())
            };
            read_surface(&rb0, bytes0, fp0, &mut rgba8)?;
            read_surface(&rb1, bytes1, fp1, &mut id_bytes)?;
        }

        let mut entity_ids = Vec::with_capacity((view.width as usize) * (view.height as usize));
        for chunk in id_bytes.as_chunks::<4>().0 {
            entity_ids.push(u32::from_le_bytes(*chunk));
        }

        if let Some(ref png_path) = view.rgb_png_out {
            write_rgba8_png_atomic(png_path, view.width, view.height, &rgba8)?;
        }
        if let Some(ref id_path) = view.entity_id_u32_out {
            write_atomic_file(id_path, &id_bytes)?;
        }

        outputs.push(MrtViewOutput {
            name: view.name.clone(),
            width: view.width,
            height: view.height,
            rgba8,
            entity_ids,
            short_id_to_entity: short_id_to_entity.clone(),
        });
    }

    let debug_layer_messages = ctx.drain_debug_messages();

    Ok(MrtBatchOutput {
        adapter: adapter_info,
        dxc,
        views: outputs,
        debug_layer_messages,
    })
}
