//! DXGI 1.6 adapter enumeration, explicit LUID/WARP selection, and SM 6.6 / Tier 3 probing.

use std::ffi::c_void;
use std::mem::size_of;

use vectis_protocol::{
    AdapterInfo, AdapterLuid, AdapterSelection, DeviceCapabilities, DxcToolInfo, ErrorCode,
    ProtocolError,
};
use windows::core::Interface;
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::*;

use crate::device::configure_debug_and_dred;
use crate::offscreen::run_bindless_compute_probe_on_adapter;

fn create_dxgi_factory(enable_debug_layer: bool) -> Result<IDXGIFactory6, ProtocolError> {
    let flags = if enable_debug_layer {
        DXGI_CREATE_FACTORY_DEBUG
    } else {
        DXGI_CREATE_FACTORY_FLAGS(0)
    };
    unsafe {
        CreateDXGIFactory2::<IDXGIFactory6>(flags)
            .or_else(|_| CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)))
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::Dx12Error,
                    format!("CreateDXGIFactory2<IDXGIFactory6> failed: {e}"),
                )
            })
    }
}

fn decode_utf16_null(buf: &[u16]) -> String {
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..end]).trim().to_string()
}

fn query_driver_version(adapter: &IDXGIAdapter1) -> Option<String> {
    let ver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID).ok()? } as u64;
    let a = (ver >> 48) & 0xffff;
    let b = (ver >> 32) & 0xffff;
    let c = (ver >> 16) & 0xffff;
    let d = ver & 0xffff;
    Some(format!("{a}.{b}.{c}.{d}"))
}

fn describe_adapter(
    adapter: &IDXGIAdapter1,
    enumeration_index: u32,
    is_warp_entry: bool,
) -> Result<AdapterInfo, ProtocolError> {
    let desc = unsafe {
        adapter.GetDesc1().map_err(|e| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                format!("IDXGIAdapter1::GetDesc1 failed: {e}"),
            )
        })?
    };

    let is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0 || is_warp_entry;
    Ok(AdapterInfo {
        enumeration_index,
        name: decode_utf16_null(&desc.Description),
        vendor_id: desc.VendorId,
        device_id: desc.DeviceId,
        subsys_id: desc.SubSysId,
        revision: desc.Revision,
        luid: AdapterLuid::new(desc.AdapterLuid.HighPart, desc.AdapterLuid.LowPart),
        dedicated_video_memory: desc.DedicatedVideoMemory as u64,
        dedicated_system_memory: desc.DedicatedSystemMemory as u64,
        shared_system_memory: desc.SharedSystemMemory as u64,
        is_software,
        is_warp_entry,
        driver_version: query_driver_version(adapter),
        capabilities: None,
    })
}

fn format_shader_model(sm: D3D_SHADER_MODEL) -> String {
    let raw = sm.0 as u32;
    let major = (raw >> 4) & 0xf;
    let minor = raw & 0xf;
    format!("{major}.{minor}")
}

/// Probe SM 6.6, Resource Binding Tier 3, Bindless Root Signature 1.1 (CBV/SRV/UAV + Sampler),
/// and optionally the SM 6.6 Bindless Compute readback probe (`0x56435453`).
pub fn probe_adapter_capabilities(
    adapter: &IDXGIAdapter1,
    adapter_info: &AdapterInfo,
    dxc: Option<&DxcToolInfo>,
    enable_debug_layer: bool,
) -> DeviceCapabilities {
    configure_debug_and_dred(enable_debug_layer, false);

    let mut device_opt: Option<ID3D12Device> = None;
    let create_res = unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_12_0, &mut device_opt) };
    let device = match (create_res, device_opt) {
        (Ok(()), Some(dev)) => dev,
        (Err(e), _) => {
            return DeviceCapabilities {
                device_created: false,
                highest_shader_model: "none".to_string(),
                supports_sm_6_6: false,
                resource_binding_tier: 0,
                supports_binding_tier_3: false,
                supports_bindless_root_signature: false,
                supports_bindless_compute_probe: false,
                supports_mesh_shaders: false,
                supports_dxr_1_1: false,
                probe_error: Some(format!("D3D12CreateDevice failed: {e}")),
            };
        }
        (Ok(()), None) => {
            return DeviceCapabilities {
                device_created: false,
                highest_shader_model: "none".to_string(),
                supports_sm_6_6: false,
                resource_binding_tier: 0,
                supports_binding_tier_3: false,
                supports_bindless_root_signature: false,
                supports_bindless_compute_probe: false,
                supports_mesh_shaders: false,
                supports_dxr_1_1: false,
                probe_error: Some("D3D12CreateDevice returned null".to_string()),
            };
        }
    };

    let mut caps = query_device_capabilities(&device);
    // Standalone enumeration intentionally isolates the optional live probe.
    drop(device);
    if caps.supports_bindless_root_signature {
        if let Some(dxc_info) = dxc {
            match run_bindless_compute_probe_on_adapter(
                adapter,
                adapter_info.clone(),
                dxc_info,
                None,
                enable_debug_layer,
            ) {
                Ok(_) => caps.supports_bindless_compute_probe = true,
                Err(e) => caps.probe_error = Some(format!("bindless compute probe failed: {e}")),
            }
        }
    }
    caps
}

/// Query the actual device used by a renderer. The caller still needs to run
/// and verify the live bindless dispatch before reporting probe support.
pub(crate) fn query_device_capabilities(device: &ID3D12Device) -> DeviceCapabilities {
    let mut sm_data = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    let sm_ok = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                &mut sm_data as *mut _ as *mut c_void,
                size_of::<D3D12_FEATURE_DATA_SHADER_MODEL>() as u32,
            )
            .is_ok()
    };
    let supports_sm_6_6 = sm_ok && sm_data.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    let highest_shader_model = if sm_ok {
        format_shader_model(sm_data.HighestShaderModel)
    } else {
        "unknown".to_string()
    };

    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    let opt_ok = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS,
                &mut options as *mut _ as *mut c_void,
                size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
            )
            .is_ok()
    };
    let resource_binding_tier = if opt_ok {
        options.ResourceBindingTier.0 as u32
    } else {
        0
    };
    let supports_binding_tier_3 =
        opt_ok && options.ResourceBindingTier.0 >= D3D12_RESOURCE_BINDING_TIER_3.0;

    let (supports_bindless_root_signature, probe_error) =
        if supports_sm_6_6 && supports_binding_tier_3 {
            match verify_bindless_root_signature(device) {
                Ok(()) => (true, None),
                Err(e) => (false, Some(e.to_string())),
            }
        } else {
            (false, None)
        };

    // These optional features are independent. Older runtimes can reject either query.
    let mut mesh = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    let mut ray = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    let supports_mesh_shaders = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut mesh).cast(),
                size_of_val(&mesh) as u32,
            )
            .is_ok()
            && mesh.MeshShaderTier.0 >= D3D12_MESH_SHADER_TIER_1.0
    };
    let supports_dxr_1_1 = unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5,
                (&raw mut ray).cast(),
                size_of_val(&ray) as u32,
            )
            .is_ok()
            && ray.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0
    };

    DeviceCapabilities {
        device_created: true,
        highest_shader_model,
        supports_sm_6_6,
        resource_binding_tier,
        supports_binding_tier_3,
        supports_bindless_root_signature,
        supports_bindless_compute_probe: false,
        supports_mesh_shaders,
        supports_dxr_1_1,
        probe_error,
    }
}

/// Verify that the device accepts a Version 1.1 Root Signature with BOTH
/// `CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED` and `SAMPLER_HEAP_DIRECTLY_INDEXED`.
pub fn verify_bindless_root_signature(device: &ID3D12Device) -> Result<(), ProtocolError> {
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

    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: 1,
                pParameters: &root_param,
                NumStaticSamplers: 0,
                pStaticSamplers: std::ptr::null(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
            },
        },
    };

    let mut blob = None;
    let mut err_blob = None;
    unsafe {
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut err_blob))
        {
            let msg = err_blob
                .map(|b| {
                    let ptr = b.GetBufferPointer() as *const u8;
                    let len = b.GetBufferSize();
                    String::from_utf8_lossy(std::slice::from_raw_parts(ptr, len)).into_owned()
                })
                .unwrap_or_default();
            return Err(ProtocolError::new(
                ErrorCode::UnsupportedDevice,
                format!("D3D12SerializeVersionedRootSignature failed: {e}"),
            )
            .with_details(msg));
        }
        let blob = blob.ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::Dx12Error,
                "serialized root signature blob is null",
            )
        })?;
        let slice =
            std::slice::from_raw_parts(blob.GetBufferPointer() as *const u8, blob.GetBufferSize());
        let _rs: ID3D12RootSignature = device.CreateRootSignature(0, slice).map_err(|e| {
            ProtocolError::new(
                ErrorCode::UnsupportedDevice,
                format!("CreateRootSignature(SM 6.6 Bindless + Sampler) failed: {e}"),
            )
        })?;
    }

    Ok(())
}

/// Enumerate all DXGI adapters in High-Performance preference order plus explicit WARP entry.
pub fn enumerate_adapters(
    probe_capabilities: bool,
    dxc: Option<&DxcToolInfo>,
    enable_debug_layer: bool,
) -> Result<Vec<AdapterInfo>, ProtocolError> {
    let factory = create_dxgi_factory(enable_debug_layer)?;
    let warp_adapter = unsafe { factory.EnumWarpAdapter::<IDXGIAdapter1>().ok() };
    let warp_luid = warp_adapter.as_ref().and_then(|a| {
        unsafe { a.GetDesc1().ok() }
            .map(|d| AdapterLuid::new(d.AdapterLuid.HighPart, d.AdapterLuid.LowPart))
    });

    let mut result = Vec::new();
    let mut saw_warp = false;
    let mut idx: u32 = 0;

    loop {
        let adapter: IDXGIAdapter1 = match unsafe {
            factory.EnumAdapterByGpuPreference(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
        } {
            Ok(a) => a,
            Err(_) => break,
        };
        let mut info = describe_adapter(&adapter, idx, false)?;
        if Some(info.luid) == warp_luid {
            info.is_warp_entry = true;
            saw_warp = true;
        }
        if probe_capabilities {
            info.capabilities = Some(probe_adapter_capabilities(
                &adapter,
                &info,
                dxc,
                enable_debug_layer,
            ));
        }
        result.push(info);
        idx += 1;
    }

    if !saw_warp {
        if let Some(warp) = warp_adapter {
            let mut info = describe_adapter(&warp, idx, true)?;
            if probe_capabilities {
                info.capabilities = Some(probe_adapter_capabilities(
                    &warp,
                    &info,
                    dxc,
                    enable_debug_layer,
                ));
            }
            result.push(info);
        }
    }

    Ok(result)
}

/// Select the concrete `IDXGIAdapter1` matching `selection` and return both handle and metadata.
pub fn select_adapter(
    selection: &AdapterSelection,
    enable_debug_layer: bool,
) -> Result<(IDXGIAdapter1, AdapterInfo), ProtocolError> {
    let factory = create_dxgi_factory(enable_debug_layer)?;

    match selection {
        AdapterSelection::Warp => {
            let warp: IDXGIAdapter1 = unsafe {
                factory.EnumWarpAdapter().map_err(|e| {
                    ProtocolError::new(
                        ErrorCode::AdapterNotFound,
                        format!("EnumWarpAdapter failed: {e}"),
                    )
                })?
            };
            let info = describe_adapter(&warp, 0, true)?;
            Ok((warp, info))
        }
        AdapterSelection::Luid { luid } => {
            let mut idx: u32 = 0;
            loop {
                let adapter: IDXGIAdapter1 = match unsafe {
                    factory.EnumAdapterByGpuPreference(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
                } {
                    Ok(a) => a,
                    Err(_) => break,
                };
                let info = describe_adapter(&adapter, idx, false)?;
                if info.luid == *luid {
                    return Ok((adapter, info));
                }
                idx += 1;
            }
            if let Ok(warp) = unsafe { factory.EnumWarpAdapter::<IDXGIAdapter1>() } {
                let info = describe_adapter(&warp, idx, true)?;
                if info.luid == *luid {
                    return Ok((warp, info));
                }
            }
            Err(ProtocolError::new(
                ErrorCode::AdapterNotFound,
                format!(
                    "no DXGI adapter matched LUID {luid}; run `vectis --list-adapters` to re-enumerate"
                ),
            ))
        }
        AdapterSelection::HighPerformance => {
            let mut fallback_hw: Option<(IDXGIAdapter1, AdapterInfo)> = None;
            let mut idx: u32 = 0;
            loop {
                let adapter: IDXGIAdapter1 = match unsafe {
                    factory.EnumAdapterByGpuPreference(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
                } {
                    Ok(a) => a,
                    Err(_) => break,
                };
                let info = describe_adapter(&adapter, idx, false)?;
                if !info.is_software {
                    if info.dedicated_video_memory > 0 {
                        return Ok((adapter, info));
                    }
                    if fallback_hw.is_none() {
                        fallback_hw = Some((adapter, info));
                    }
                }
                idx += 1;
            }
            if let Some(hw) = fallback_hw {
                return Ok(hw);
            }
            Err(ProtocolError::new(
                ErrorCode::AdapterNotFound,
                "no hardware DXGI adapter found; use --adapter warp for software rasterization",
            ))
        }
    }
}
