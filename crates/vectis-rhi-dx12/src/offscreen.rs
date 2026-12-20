//! Headless DX12 SM 6.6 Bindless compute probe and offscreen graphics triangle renderer.

use std::fs::{self, File};
use std::io::BufWriter;
use std::mem::{size_of, ManuallyDrop};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};

use vectis_protocol::{
    AdapterInfo, DxcToolInfo, ErrorCode, PixelProbeResult, ProtocolError, RenderTriangleReport,
    RenderTriangleRequest, Rgba8,
};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{
    DXGI_FORMAT_R32_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC,
};
use windows::Win32::Graphics::Dxgi::IDXGIAdapter1;

use crate::adapter::{probe_adapter_capabilities, select_adapter};
use crate::device::{set_d3d_name, Dx12Context};
use crate::dxc::{compile_hlsl, discover_dxc, resolve_m0_shader_dir};

pub const COMPUTE_PROBE_MAGIC: u32 = 0x5643_5453; // "VCTS"
pub const BACKGROUND_RGBA: Rgba8 = Rgba8::new(16, 24, 40, 255);
pub const FOREGROUND_RGBA: Rgba8 = Rgba8::new(232, 93, 42, 255);

#[repr(C)]
#[derive(Clone, Copy)]
struct TriangleVertex {
    position_ndc: [f32; 2],
    uv: [f32; 2],
}

fn default_heap_props(heap_type: D3D12_HEAP_TYPE) -> D3D12_HEAP_PROPERTIES {
    D3D12_HEAP_PROPERTIES {
        Type: heap_type,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
        MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    }
}

fn buffer_desc(size: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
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
        Flags: flags,
    }
}

fn record_transition(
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

fn record_uav_and_transition(
    cmd_list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    let mut barriers = [
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: ManuallyDrop::new(Some(resource.clone())),
                }),
            },
        },
        D3D12_RESOURCE_BARRIER {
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
        },
    ];
    unsafe {
        cmd_list.ResourceBarrier(&barriers);
        let uav = &mut *barriers[0].Anonymous.UAV;
        ManuallyDrop::drop(&mut uav.pResource);
        ManuallyDrop::drop(&mut barriers[0].Anonymous.UAV);
        let tr = &mut *barriers[1].Anonymous.Transition;
        ManuallyDrop::drop(&mut tr.pResource);
        ManuallyDrop::drop(&mut barriers[1].Anonymous.Transition);
    }
}

fn create_bindless_root_signature(
    device: &ID3D12Device,
    include_samplers: bool,
    name: &str,
) -> Result<ID3D12RootSignature, ProtocolError> {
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

    let mut flags = D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED;
    if include_samplers {
        flags |= D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED;
    }

    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: &root_param,
                NumStaticSamplers: 0,
                pStaticSamplers: ptr::null(),
                Flags: flags,
            },
        },
    };

    let mut blob = None;
    let mut err_blob = None;
    let rs: ID3D12RootSignature = unsafe {
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err_blob))
        {
            let detail = err_blob
                .map(|b| {
                    String::from_utf8_lossy(std::slice::from_raw_parts(
                        b.GetBufferPointer() as *const u8,
                        b.GetBufferSize(),
                    ))
                    .into_owned()
                })
                .unwrap_or_default();
            return Err(ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("serialize root signature '{name}' failed: {e}"),
            )
            .with_details(detail));
        }
        let blob = blob.ok_or_else(|| {
            ProtocolError::new(ErrorCode::Dx12Error, "root signature blob was null")
        })?;
        let slice =
            std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
        device.CreateRootSignature(0, slice).map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("CreateRootSignature('{name}') failed: {e}"),
            )
        })?
    };
    set_d3d_name(&rs, name);
    Ok(rs)
}

/// Run the SM 6.6 `ResourceDescriptorHeap[0]` compute write-and-readback probe on a standalone adapter.
pub fn run_bindless_compute_probe_on_adapter(
    adapter: &IDXGIAdapter1,
    adapter_info: AdapterInfo,
    dxc: &DxcToolInfo,
    shader_dir: Option<&Path>,
    enable_debug_layer: bool,
) -> Result<u32, ProtocolError> {
    let mut ctx = Dx12Context::new(adapter, adapter_info, enable_debug_layer, false)?;
    run_bindless_compute_probe(&mut ctx, dxc, shader_dir)
}

/// Execute `compute_probe.hlsl` (`cs_6_6`) on `ctx`, writing `0x56435453` via
/// `ResourceDescriptorHeap[0]`, waiting on Fence, and verifying readback.
pub fn run_bindless_compute_probe(
    ctx: &mut Dx12Context,
    dxc: &DxcToolInfo,
    shader_dir: Option<&Path>,
) -> Result<u32, ProtocolError> {
    let resolved_dir = resolve_m0_shader_dir(shader_dir)?;
    let cs_dxil = compile_hlsl(
        dxc,
        &resolved_dir.join("compute_probe.hlsl"),
        "cs_main",
        "cs_6_6",
        Some(&resolved_dir),
    )?;
    run_bindless_compute_probe_dxil(ctx, &cs_dxil)
}

/// The bytecode may come from a validated cache. The result always comes
/// from an actual dispatch, fence wait and readback on this device.
pub(crate) fn run_bindless_compute_probe_dxil(
    ctx: &mut Dx12Context,
    cs_dxil: &[u8],
) -> Result<u32, ProtocolError> {
    let root_sig = create_bindless_root_signature(&ctx.device, false, "Vectis::ComputeProbeRS")?;

    let mut pso_desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root_sig.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: cs_dxil.as_ptr() as *const _,
            BytecodeLength: cs_dxil.len(),
        },
        NodeMask: 0,
        CachedPSO: D3D12_CACHED_PIPELINE_STATE::default(),
        Flags: D3D12_PIPELINE_STATE_FLAG_NONE,
    };
    let pso_res = unsafe { ctx.device.CreateComputePipelineState(&pso_desc) };
    unsafe {
        ManuallyDrop::drop(&mut pso_desc.pRootSignature);
    }
    let pso: ID3D12PipelineState = pso_res.map_err(|e| {
        ProtocolError::new(
            ErrorCode::Dx12Error,
            format!("CreateComputePipelineState(compute_probe) failed: {e}"),
        )
    })?;
    set_d3d_name(&pso, "Vectis::ComputeProbePSO");

    let heap_desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 1,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    let heap: ID3D12DescriptorHeap = unsafe {
        ctx.device.CreateDescriptorHeap(&heap_desc).map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("CreateDescriptorHeap failed: {e}"),
            )
        })?
    };
    set_d3d_name(&heap, "Vectis::ComputeProbeHeap");

    let mut uav_buf_opt: Option<ID3D12Resource> = None;
    let mut readback_opt: Option<ID3D12Resource> = None;
    unsafe {
        ctx.device
            .CreateCommittedResource(
                &default_heap_props(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut uav_buf_opt,
            )
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create UAV buffer failed: {e}"),
                )
            })?;
        ctx.device
            .CreateCommittedResource(
                &default_heap_props(D3D12_HEAP_TYPE_READBACK),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(256, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut readback_opt,
            )
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create compute readback buffer failed: {e}"),
                )
            })?;
    }
    let uav_buf = uav_buf_opt.unwrap();
    let readback_buf = readback_opt.unwrap();
    set_d3d_name(&uav_buf, "Vectis::ComputeProbeUAV");
    set_d3d_name(&readback_buf, "Vectis::ComputeProbeReadback");

    let uav_desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_UAV {
                FirstElement: 0,
                NumElements: 64,
                StructureByteStride: 0,
                CounterOffsetInBytes: 0,
                Flags: D3D12_BUFFER_UAV_FLAG_RAW,
            },
        },
    };
    unsafe {
        let cpu_handle = heap.GetCPUDescriptorHandleForHeapStart();
        ctx.device
            .CreateUnorderedAccessView(&uav_buf, None, Some(&uav_desc), cpu_handle);
    }

    let allocator: ID3D12CommandAllocator = unsafe {
        ctx.device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("CreateCommandAllocator failed: {e}"),
                )
            })?
    };
    let cmd_list: ID3D12GraphicsCommandList = unsafe {
        ctx.device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, Some(&pso))
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("CreateCommandList failed: {e}"),
                )
            })?
    };
    set_d3d_name(&cmd_list, "Vectis::ComputeProbeCmdList");

    let constants = [0u32, COMPUTE_PROBE_MAGIC, 0u32, 0u32];
    record_transition(
        &cmd_list,
        &uav_buf,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    );
    unsafe {
        cmd_list.SetDescriptorHeaps(&[Some(heap.clone())]);
        cmd_list.SetComputeRootSignature(&root_sig);
        cmd_list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr() as *const _, 0);
        cmd_list.Dispatch(1, 1, 1);
    }
    record_uav_and_transition(
        &cmd_list,
        &uav_buf,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    unsafe {
        cmd_list.CopyBufferRegion(&readback_buf, 0, &uav_buf, 0, 4);
        cmd_list.Close().map_err(|e| {
            ProtocolError::new(ErrorCode::Dx12Error, format!("cmd_list.Close failed: {e}"))
        })?;
    }

    ctx.execute_and_wait(&cmd_list)?;

    let mut mapped_ptr = ptr::null_mut();
    let read_val = unsafe {
        let range = D3D12_RANGE { Begin: 0, End: 4 };
        readback_buf
            .Map(0, Some(&range), Some(&mut mapped_ptr))
            .map_err(|e| {
                ProtocolError::new(ErrorCode::Dx12Error, format!("Map readback failed: {e}"))
            })?;
        let val = *(mapped_ptr as *const u32);
        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        readback_buf.Unmap(0, Some(&empty));
        val
    };

    if read_val != COMPUTE_PROBE_MAGIC {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "bindless compute probe mismatch: expected 0x{COMPUTE_PROBE_MAGIC:08X}, got 0x{read_val:08X}"
            ),
        ));
    }

    Ok(read_val)
}

/// Render the M0 Bindless SM 6.6 offscreen triangle, read back foreground and background pixels,
/// verify zero DX12 Debug Layer issues, then optionally publish an atomic PNG file.
pub fn render_m0_triangle(
    run_id: &str,
    req: &RenderTriangleRequest,
) -> Result<RenderTriangleReport, ProtocolError> {
    vectis_protocol::validate_debug_flags(req.enable_debug_layer, req.enable_gbv)?;
    if req.width < 32 || req.height < 32 {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            format!(
                "offscreen dimensions must be at least 32x32, got {}x{}",
                req.width, req.height
            ),
        ));
    }

    let dxc = discover_dxc()?;
    let shader_dir = resolve_m0_shader_dir(req.shader_dir.as_deref())?;
    let (adapter, mut adapter_info) = select_adapter(&req.adapter, req.enable_debug_layer)?;

    let caps = probe_adapter_capabilities(&adapter, &adapter_info, None, req.enable_debug_layer);
    if !caps.device_created
        || !caps.supports_sm_6_6
        || !caps.supports_binding_tier_3
        || !caps.supports_bindless_root_signature
    {
        return Err(ProtocolError::new(
            ErrorCode::UnsupportedDevice,
            format!(
                "adapter '{}' (LUID {}) does not satisfy SM 6.6 + Tier 3 + Bindless requirements (SM={}, Tier={})",
                adapter_info.name,
                adapter_info.luid,
                caps.highest_shader_model,
                caps.resource_binding_tier
            ),
        ));
    }

    let mut ctx = Dx12Context::new(
        &adapter,
        adapter_info.clone(),
        req.enable_debug_layer,
        req.enable_gbv,
    )?;

    // 1. Validate SM 6.6 Bindless compute write + readback ("VCTS").
    let magic = run_bindless_compute_probe(&mut ctx, &dxc, Some(&shader_dir))?;

    let mut caps_final = caps;
    caps_final.supports_bindless_compute_probe = magic == COMPUTE_PROBE_MAGIC;
    adapter_info.capabilities = Some(caps_final);
    ctx.adapter_info = adapter_info.clone();

    // 2. Compile SM 6.6 graphics shaders (using ResourceDescriptorHeap + SamplerDescriptorHeap).
    let tri_hlsl = shader_dir.join("triangle.hlsl");
    let vs_dxil = compile_hlsl(&dxc, &tri_hlsl, "vs_main", "vs_6_6", Some(&shader_dir))?;
    let ps_dxil = compile_hlsl(&dxc, &tri_hlsl, "ps_main", "ps_6_6", Some(&shader_dir))?;

    let root_sig =
        create_bindless_root_signature(&ctx.device, true, "Vectis::M0TriangleBindlessRS")?;

    // Build Graphics PSO (single sample, opaque, no depth test needed for single triangle).
    let mut blend_state = D3D12_BLEND_DESC::default();
    blend_state.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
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

    let rasterizer_state = D3D12_RASTERIZER_DESC {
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

    let mut rtv_formats = [DXGI_FORMAT_UNKNOWN; 8];
    rtv_formats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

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
        RasterizerState: rasterizer_state,
        DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
            DepthEnable: false.into(),
            StencilEnable: false.into(),
            ..Default::default()
        },
        InputLayout: D3D12_INPUT_LAYOUT_DESC {
            pInputElementDescs: ptr::null(),
            NumElements: 0,
        },
        PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
        NumRenderTargets: 1,
        RTVFormats: rtv_formats,
        DSVFormat: DXGI_FORMAT_UNKNOWN,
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
            format!("CreateGraphicsPipelineState(M0Triangle) failed: {e}"),
        )
    })?;
    set_d3d_name(&pso, "Vectis::M0TrianglePSO");

    // 3. Create shader-visible CBV/SRV/UAV heap, Sampler heap, and RTV heap.
    let cbv_srv_uav_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 4,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(|e| {
                ProtocolError::new(ErrorCode::Dx12Error, format!("create SRV heap failed: {e}"))
            })?
    };
    set_d3d_name(&cbv_srv_uav_heap, "Vectis::M0SrvHeap");

    let sampler_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                NumDescriptors: 2,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create Sampler heap failed: {e}"),
                )
            })?
    };
    set_d3d_name(&sampler_heap, "Vectis::M0SamplerHeap");

    let rtv_heap: ID3D12DescriptorHeap = unsafe {
        ctx.device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                NodeMask: 0,
            })
            .map_err(|e| {
                ProtocolError::new(ErrorCode::Dx12Error, format!("create RTV heap failed: {e}"))
            })?
    };
    set_d3d_name(&rtv_heap, "Vectis::M0RtvHeap");

    // 4. Upload 3 triangle vertices to an Upload-heap StructuredBuffer (SRV slot 0).
    let vertices = [
        TriangleVertex {
            position_ndc: [0.0, 0.65],
            uv: [0.5, 0.0],
        },
        TriangleVertex {
            position_ndc: [0.65, -0.55],
            uv: [1.0, 1.0],
        },
        TriangleVertex {
            position_ndc: [-0.65, -0.55],
            uv: [0.0, 1.0],
        },
    ];
    let vb_size = (size_of::<TriangleVertex>() * vertices.len()) as u64;
    let mut vb_opt: Option<ID3D12Resource> = None;
    unsafe {
        ctx.device
            .CreateCommittedResource(
                &default_heap_props(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(vb_size.max(256), D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut vb_opt,
            )
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create vertex structured buffer failed: {e}"),
                )
            })?;
    }
    let vb_res = vb_opt.unwrap();
    set_d3d_name(&vb_res, "Vectis::M0TriangleVertices");
    unsafe {
        let mut dst = ptr::null_mut();
        vb_res.Map(0, None, Some(&mut dst)).map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("map vertex buffer failed: {e}"),
            )
        })?;
        ptr::copy_nonoverlapping(
            vertices.as_ptr() as *const u8,
            dst as *mut u8,
            vb_size as usize,
        );
        vb_res.Unmap(0, None);
    }

    // 5. Create 1x1 foreground albedo texture (Default Heap) + upload staging buffer (SRV slot 1).
    let tex_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 1,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut tex_footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut tex_upload_bytes = 0u64;
    unsafe {
        ctx.device.GetCopyableFootprints(
            &tex_desc,
            0,
            1,
            0,
            Some(&mut tex_footprint),
            None,
            None,
            Some(&mut tex_upload_bytes),
        );
    }

    let mut tex_opt: Option<ID3D12Resource> = None;
    let mut tex_upload_opt: Option<ID3D12Resource> = None;
    unsafe {
        ctx.device
            .CreateCommittedResource(
                &default_heap_props(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &tex_desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut tex_opt,
            )
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create 1x1 texture failed: {e}"),
                )
            })?;
        ctx.device
            .CreateCommittedResource(
                &default_heap_props(D3D12_HEAP_TYPE_UPLOAD),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(tex_upload_bytes.max(256), D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut tex_upload_opt,
            )
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create 1x1 texture upload buffer failed: {e}"),
                )
            })?;
    }
    let tex_res = tex_opt.unwrap();
    let tex_upload = tex_upload_opt.unwrap();
    set_d3d_name(&tex_res, "Vectis::M0Albedo1x1");
    set_d3d_name(&tex_upload, "Vectis::M0Albedo1x1Upload");
    unsafe {
        let mut dst = ptr::null_mut();
        tex_upload.Map(0, None, Some(&mut dst)).map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("map texture upload failed: {e}"),
            )
        })?;
        let px = [
            FOREGROUND_RGBA.r,
            FOREGROUND_RGBA.g,
            FOREGROUND_RGBA.b,
            FOREGROUND_RGBA.a,
        ];
        ptr::copy_nonoverlapping(
            px.as_ptr(),
            (dst as *mut u8).add(tex_footprint.Offset as usize),
            4,
        );
        tex_upload.Unmap(0, None);
    }

    // 6. Populate SRV descriptors (slots 0 and 1) and Sampler descriptor (slot 0).
    let srv_inc = unsafe {
        ctx.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    };
    let srv_start = unsafe { cbv_srv_uav_heap.GetCPUDescriptorHandleForHeapStart() };

    let vb_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_UNKNOWN,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: 0,
                NumElements: vertices.len() as u32,
                StructureByteStride: size_of::<TriangleVertex>() as u32,
                Flags: D3D12_BUFFER_SRV_FLAG_NONE,
            },
        },
    };
    let tex_srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: 1,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    };
    let sampler_desc = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MipLODBias: 0.0,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        BorderColor: [0.0; 4],
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
    };

    unsafe {
        ctx.device
            .CreateShaderResourceView(&vb_res, Some(&vb_srv_desc), srv_start);
        let tex_handle = D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: srv_start.ptr + srv_inc as usize,
        };
        ctx.device
            .CreateShaderResourceView(&tex_res, Some(&tex_srv_desc), tex_handle);

        let samp_start = sampler_heap.GetCPUDescriptorHandleForHeapStart();
        ctx.device.CreateSampler(&sampler_desc, samp_start);
    }

    // 7. Create offscreen Render Target + aligned Readback Buffer.
    let clear_rgba = [
        BACKGROUND_RGBA.r as f32 / 255.0,
        BACKGROUND_RGBA.g as f32 / 255.0,
        BACKGROUND_RGBA.b as f32 / 255.0,
        BACKGROUND_RGBA.a as f32 / 255.0,
    ];
    let clear_value = D3D12_CLEAR_VALUE {
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        Anonymous: D3D12_CLEAR_VALUE_0 { Color: clear_rgba },
    };
    let rt_desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: req.width as u64,
        Height: req.height,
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

    let mut rt_footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rt_readback_bytes = 0u64;
    unsafe {
        ctx.device.GetCopyableFootprints(
            &rt_desc,
            0,
            1,
            0,
            Some(&mut rt_footprint),
            None,
            None,
            Some(&mut rt_readback_bytes),
        );
    }

    let mut rt_opt: Option<ID3D12Resource> = None;
    let mut rt_readback_opt: Option<ID3D12Resource> = None;
    unsafe {
        ctx.device
            .CreateCommittedResource(
                &default_heap_props(D3D12_HEAP_TYPE_DEFAULT),
                D3D12_HEAP_FLAG_NONE,
                &rt_desc,
                D3D12_RESOURCE_STATE_RENDER_TARGET,
                Some(&clear_value),
                &mut rt_opt,
            )
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create offscreen render target failed: {e}"),
                )
            })?;
        ctx.device
            .CreateCommittedResource(
                &default_heap_props(D3D12_HEAP_TYPE_READBACK),
                D3D12_HEAP_FLAG_NONE,
                &buffer_desc(rt_readback_bytes, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut rt_readback_opt,
            )
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("create RT readback buffer failed: {e}"),
                )
            })?;
    }
    let rt_res = rt_opt.unwrap();
    let rt_readback = rt_readback_opt.unwrap();
    set_d3d_name(&rt_res, "Vectis::M0OffscreenRT");
    set_d3d_name(&rt_readback, "Vectis::M0OffscreenReadback");

    let rtv_handle = unsafe { rtv_heap.GetCPUDescriptorHandleForHeapStart() };
    unsafe {
        ctx.device.CreateRenderTargetView(&rt_res, None, rtv_handle);
    }

    // 8. Record commands: upload 1x1 texture -> clear & draw triangle -> copy to readback.
    let allocator: ID3D12CommandAllocator = unsafe {
        ctx.device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("CreateCommandAllocator(M0Triangle) failed: {e}"),
                )
            })?
    };
    let cmd_list: ID3D12GraphicsCommandList = unsafe {
        ctx.device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, Some(&pso))
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("CreateCommandList(M0Triangle) failed: {e}"),
                )
            })?
    };
    set_d3d_name(&cmd_list, "Vectis::M0TriangleCmdList");

    let viewport = D3D12_VIEWPORT {
        TopLeftX: 0.0,
        TopLeftY: 0.0,
        Width: req.width as f32,
        Height: req.height as f32,
        MinDepth: 0.0,
        MaxDepth: 1.0,
    };
    let scissor = RECT {
        left: 0,
        top: 0,
        right: req.width as i32,
        bottom: req.height as i32,
    };
    let draw_constants = [0u32, 1u32, 0u32, 0u32]; // [vertex_srv=0, tex_srv=1, sampler=0, reserved]

    unsafe {
        // Upload 1x1 texture.
        let mut dst_tex_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(tex_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let mut src_tex_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(tex_upload.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: tex_footprint,
            },
        };
        cmd_list.CopyTextureRegion(&dst_tex_loc, 0, 0, 0, &src_tex_loc, None);
        ManuallyDrop::drop(&mut dst_tex_loc.pResource);
        ManuallyDrop::drop(&mut src_tex_loc.pResource);
    }

    record_transition(
        &cmd_list,
        &tex_res,
        D3D12_RESOURCE_STATE_COPY_DEST,
        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
    );

    unsafe {
        // Clear and draw bindless triangle.
        cmd_list.ClearRenderTargetView(rtv_handle, &clear_rgba, None);
        cmd_list.OMSetRenderTargets(1, Some(&rtv_handle), false, None);
        cmd_list.RSSetViewports(&[viewport]);
        cmd_list.RSSetScissorRects(&[scissor]);
        cmd_list.SetDescriptorHeaps(&[Some(cbv_srv_uav_heap.clone()), Some(sampler_heap.clone())]);
        cmd_list.SetGraphicsRootSignature(&root_sig);
        cmd_list.SetGraphicsRoot32BitConstants(0, 4, draw_constants.as_ptr() as *const _, 0);
        cmd_list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        cmd_list.DrawInstanced(3, 1, 0, 0);
    }

    // Transition RT -> COPY_SOURCE and copy to readback buffer.
    record_transition(
        &cmd_list,
        &rt_res,
        D3D12_RESOURCE_STATE_RENDER_TARGET,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );

    unsafe {
        let mut src_rt_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(rt_res.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                SubresourceIndex: 0,
            },
        };
        let mut dst_rb_loc = D3D12_TEXTURE_COPY_LOCATION {
            pResource: ManuallyDrop::new(Some(rt_readback.clone())),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: rt_footprint,
            },
        };
        cmd_list.CopyTextureRegion(&dst_rb_loc, 0, 0, 0, &src_rt_loc, None);
        ManuallyDrop::drop(&mut src_rt_loc.pResource);
        ManuallyDrop::drop(&mut dst_rb_loc.pResource);

        cmd_list.Close().map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("cmd_list.Close(M0Triangle) failed: {e}"),
            )
        })?;
    }

    ctx.execute_and_wait(&cmd_list)?;

    // 9. Read back tightly-packed RGBA8 pixels.
    let row_pitch = rt_footprint.Footprint.RowPitch as usize;
    let tight_row_bytes = (req.width as usize) * 4;
    let mut pixels = vec![0u8; tight_row_bytes * (req.height as usize)];

    unsafe {
        let mut mapped = ptr::null_mut();
        let read_range = D3D12_RANGE {
            Begin: 0,
            End: rt_readback_bytes as usize,
        };
        rt_readback
            .Map(0, Some(&read_range), Some(&mut mapped))
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("Map RT readback buffer failed: {e}"),
                )
            })?;

        let src_base = (mapped as *const u8).add(rt_footprint.Offset as usize);
        for y in 0..req.height as usize {
            let src_row = src_base.add(y * row_pitch);
            let dst_row = pixels.as_mut_ptr().add(y * tight_row_bytes);
            ptr::copy_nonoverlapping(src_row, dst_row, tight_row_bytes);
        }

        let empty = D3D12_RANGE { Begin: 0, End: 0 };
        rt_readback.Unmap(0, Some(&empty));
    }

    // 10. Probe exact foreground and background pixels (top-left origin integer coordinates).
    let sample_rgba = |x: u32, y: u32| -> Rgba8 {
        let off = ((y as usize) * (req.width as usize) + (x as usize)) * 4;
        Rgba8::new(
            pixels[off],
            pixels[off + 1],
            pixels[off + 2],
            pixels[off + 3],
        )
    };

    // At x = 1/3 of the viewport the broad base covers the lower sample,
    // while the narrow tip misses its vertical reflection. Both points stay
    // clear of the edges even at 32 px and when a dimension is odd.
    let x = req.width / 3;
    let upper = req.height / 3;
    let lower = req.height - 1 - upper;
    let probe_specs = [
        (
            "foreground_center",
            req.width / 2,
            req.height / 2,
            FOREGROUND_RGBA,
        ),
        ("foreground_lower_left", x, lower, FOREGROUND_RGBA),
        ("background_upper_left", x, upper, BACKGROUND_RGBA),
        ("background_top_left", 4, 4, BACKGROUND_RGBA),
        ("background_top_right", req.width - 5, 4, BACKGROUND_RGBA),
        ("background_bottom_left", 4, req.height - 5, BACKGROUND_RGBA),
        (
            "background_bottom_right",
            req.width - 5,
            req.height - 5,
            BACKGROUND_RGBA,
        ),
    ];

    let pixel_probes: Vec<PixelProbeResult> = probe_specs
        .into_iter()
        .map(|(label, x, y, expected)| {
            let actual = sample_rgba(x, y);
            PixelProbeResult {
                label: label.to_string(),
                x,
                y,
                actual,
                expected,
                matched: actual == expected,
            }
        })
        .collect();

    let debug_layer_messages = ctx.drain_debug_messages();
    let all_checks_passed = magic == COMPUTE_PROBE_MAGIC
        && pixel_probes.iter().all(|p| p.matched)
        && debug_layer_messages.is_empty();
    if !all_checks_passed {
        let mismatches: Vec<_> = pixel_probes.iter().filter(|p| !p.matched).collect();
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "Offscreen verification failed for {}x{}",
                req.width, req.height
            ),
        )
        .with_details(format!(
            "compute=0x{magic:08X}, mismatches={mismatches:?}, debug={debug_layer_messages:?}"
        )));
    }

    // 11. A failed verification must leave the last good image untouched.
    if let Some(ref png_path) = req.output_png {
        write_rgba8_png_atomic(png_path, req.width, req.height, &pixels)?;
    }

    Ok(RenderTriangleReport {
        run_id: run_id.to_string(),
        adapter: adapter_info,
        dxc,
        width: req.width,
        height: req.height,
        output_png: req.output_png.clone(),
        bindless_compute_magic_hex: format!("0x{magic:08X}"),
        pixel_probes,
        debug_layer_messages,
        all_checks_passed,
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
                    format!("failed to create directory {}: {e}", parent.display()),
                )
            })?;
        }
    }

    static SEQ: AtomicU64 = AtomicU64::new(0);
    let pid = std::process::id();
    let seq = SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = path.with_file_name(format!(".vectis-{pid}-{seq}.png.tmp"));
    let file = File::create_new(&tmp_path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to create temp PNG {}: {e}", tmp_path.display()),
        )
    })?;
    let publish = || -> Result<(), png::EncodingError> {
        let mut encoder = png::Encoder::new(BufWriter::new(&file), width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        let mut png_writer = encoder.write_header()?;
        png_writer.write_image_data(rgba)?;
        png_writer.finish()?;
        file.sync_all()?;
        drop(file);
        // Same directory and volume. Never unlink the previous result first.
        fs::rename(&tmp_path, path)?;
        Ok(())
    };
    publish().map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        ProtocolError::new(
            ErrorCode::IoError,
            format!(
                "failed to atomically publish PNG {} -> {}: {e}",
                tmp_path.display(),
                path.display()
            ),
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vectis_protocol::AdapterSelection;

    #[test]
    fn offscreen_triangle_passes_on_warp() {
        let req = RenderTriangleRequest {
            adapter: AdapterSelection::Warp,
            width: 128,
            height: 128,
            output_png: None,
            shader_dir: None,
            enable_debug_layer: true,
            enable_gbv: false,
        };
        let report = render_m0_triangle("test-warp", &req)
            .expect("M0 offscreen triangle should succeed on WARP");
        assert_eq!(report.bindless_compute_magic_hex, "0x56435453");
        assert!(
            report.debug_layer_messages.is_empty(),
            "unexpected DX12 Debug Layer messages: {:?}",
            report.debug_layer_messages
        );
        assert!(
            report.pixel_probes.iter().all(|p| p.matched),
            "pixel mismatch on WARP: {:?}",
            report.pixel_probes
        );
        assert!(report.all_checks_passed);
    }

    #[test]
    fn offscreen_triangle_passes_on_high_performance_gpu_if_present() {
        let req = RenderTriangleRequest {
            adapter: AdapterSelection::HighPerformance,
            width: 256,
            height: 256,
            output_png: None,
            shader_dir: None,
            enable_debug_layer: true,
            enable_gbv: false,
        };
        match render_m0_triangle("test-hw", &req) {
            Ok(report) => {
                assert_eq!(report.bindless_compute_magic_hex, "0x56435453");
                assert!(
                    report.debug_layer_messages.is_empty(),
                    "unexpected DX12 Debug Layer messages on hardware: {:?}",
                    report.debug_layer_messages
                );
                assert!(
                    report.pixel_probes.iter().all(|p| p.matched),
                    "pixel mismatch on hardware: {:?}",
                    report.pixel_probes
                );
                assert!(report.all_checks_passed);
            }
            Err(err) if err.code == ErrorCode::AdapterNotFound => {
                // Allowed on headless CI VMs without a hardware GPU; WARP test covers baseline.
                eprintln!("SKIP hardware GPU test: {err}");
            }
            Err(err) => panic!("hardware GPU offscreen triangle failed: {err}"),
        }
    }
}
