//! GPU Split-Sum Image-Based Lighting (IBL) compute precomputation (V0.5 M27).
//!
//! Executes five SM 6.6 bindless compute passes (`shaders/ibl.hlsl`) synchronously
//! on HDRI load (0.00 ms steady-state per-frame cost):
//! 1. `EquirectToCubeCS`    -> `env_cube` mip 0 (`512x512x6` `R16G16B16A16_FLOAT`)
//! 2. `CubeMipDownsampleCS` -> `env_cube` mips `1..10` (solid-angle-weighted)
//! 3. `IblIrradianceCS`     -> `irradiance` (`64x64x6` `R16G16B16A16_FLOAT`, `1/PI` normalized)
//! 4. `IblPrefilterCS`      -> `prefiltered` (`256x256x6 x 6 mips`, `roughness = mip / 5.0`)
//! 5. `IblBrdfLutCS`        -> `brdf_lut` (`256x256` `R16G16_FLOAT`, computed once)
use anyhow::{bail, ensure, Context, Result};
use std::mem::{size_of, ManuallyDrop};
use std::path::{Path, PathBuf};
use vectis_dxc::HlslJob;
use vectis_protocol::DxcToolInfo;
use windows::Win32::Graphics::{Direct3D12::*, Dxgi::Common::*};

use super::hdri::LoadedHdri;
use super::memory::{allocate, readback, size as resource_size, texture_desc, Footprint, Heap};
use crate::box_mrt::{create_upload_buffer, record_transition};
use crate::device::{set_d3d_name, Dx12Context};

/// Face resolution of the precomputed environment cubemap (`512x512x6`).
pub const ENV_CUBE_SIZE: u32 = 512;
/// Full mip chain depth of `env_cube` (`512 -> 1`, 10 levels).
pub const ENV_CUBE_MIPS: u16 = 10;
/// Face resolution of the diffuse irradiance cubemap (`64x64x6`).
pub const IRRADIANCE_SIZE: u32 = 64;
/// Base face resolution of the specular prefiltered cubemap (`256x256x6`).
pub const PREFILTER_SIZE: u32 = 256;
/// Mip level count of `prefiltered` (`roughness = mip / 5.0`, 6 levels: `256..=8`).
pub const PREFILTER_MIPS: u16 = 6;
/// Maximum mip index of `prefiltered` (`5`).
pub const PREFILTER_MAX_MIP: u32 = (PREFILTER_MIPS - 1) as u32;
/// Resolution of the environment-independent 2D Split-Sum BRDF integration LUT (`256x256`).
pub const BRDF_LUT_SIZE: u32 = 256;

const IRRADIANCE_SAMPLES: u32 = 1024;
const PREFILTER_SAMPLES: u32 = 1024;
const BRDF_LUT_SAMPLES: u32 = 1024;

// Internal descriptor heap layout inside `IblGenerator` (32 CBV/SRV/UAV + 4 Samplers):
// Every pass within one command list reads/writes disjoint descriptor slots.
const SLOT_EQUIRECT_SRV: u32 = 0;
const SLOT_ENV_CUBE_SRV: u32 = 1;
const SLOT_ENV_MIP_SRV_BASE: u32 = 2; // 10 slots: 2..12
const SLOT_ENV_MIP_UAV_BASE: u32 = 12; // 10 slots: 12..22
const SLOT_IRRADIANCE_UAV: u32 = 22;
const SLOT_PREFILTER_UAV_BASE: u32 = 23; // 6 slots: 23..29
const SLOT_BRDF_LUT_UAV: u32 = 29;
const INTERNAL_SRV_UAV_CAPACITY: u32 = 32;

const SMP_EQUIRECT: u32 = 0;
const SMP_CUBE: u32 = 1;
const SMP_BRDF_LUT: u32 = 2;
const INTERNAL_SAMPLER_CAPACITY: u32 = 4;

const FINAL_SHADER_STATE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATES(
    D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0,
);

#[repr(C)]
#[derive(Clone, Copy)]
struct IblParams {
    src_srv: u32,
    dst_uav: u32,
    smp_idx: u32,
    dst_size: u32,
    src_size: u32,
    src_mip_count: u32,
    roughness: f32,
    sample_count: u32,
}
const _: () = assert!(size_of::<IblParams>() == 32);

/// CPU descriptor handles where `IblResources::write_srvs` installs the four
/// Split-Sum IBL SRVs (matching V0.5 Appendix A.3 `Storage` layout).
#[derive(Clone, Copy, Debug)]
pub struct IblSrvHandles {
    pub env_cube: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub irradiance: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub prefiltered: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub brdf_lut: D3D12_CPU_DESCRIPTOR_HANDLE,
}

/// GPU textures produced by Split-Sum IBL precomputation. All textures are left
/// in `PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE`.
#[derive(Clone)]
pub struct IblResources {
    /// `512x512x6` `R16G16B16A16_FLOAT` full mip chain (10 mips).
    pub env_cube: ID3D12Resource,
    /// `64x64x6` `R16G16B16A16_FLOAT` cosine-weighted diffuse irradiance (`1/PI` normalized).
    pub irradiance: ID3D12Resource,
    /// `256x256x6 x 6 mips` (`roughness = mip / 5.0`) `R16G16B16A16_FLOAT` GGX prefiltered specular.
    pub prefiltered: ID3D12Resource,
    /// `256x256` `R16G16_FLOAT` Karis 2013 Split-Sum `(scale, bias)` BRDF LUT.
    pub brdf_lut: ID3D12Resource,
    /// Mip level count of `env_cube` (`10`).
    pub env_cube_mips: u32,
    /// Maximum mip index of `prefiltered` (`5`, corresponding to 6 mips `0..=5`).
    pub prefiltered_max_mip: u32,
}

impl IblResources {
    /// Create the 4 SRVs (`TextureCube` x3 + `Texture2D` x1) into any caller-owned
    /// descriptor heap slots (e.g. `Storage::texture_heap` Appendix A.3 slots `+11..+14`).
    pub fn write_srvs(&self, device: &ID3D12Device, handles: IblSrvHandles) {
        let env_desc = texcube_srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, self.env_cube_mips);
        let irrad_desc = texcube_srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, 1);
        let prefilt_desc =
            texcube_srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, self.prefiltered_max_mip + 1);
        let brdf_desc = tex2d_srv_desc(DXGI_FORMAT_R16G16_FLOAT, 1);
        unsafe {
            device.CreateShaderResourceView(&self.env_cube, Some(&env_desc), handles.env_cube);
            device.CreateShaderResourceView(
                &self.irradiance,
                Some(&irrad_desc),
                handles.irradiance,
            );
            device.CreateShaderResourceView(
                &self.prefiltered,
                Some(&prefilt_desc),
                handles.prefiltered,
            );
            device.CreateShaderResourceView(&self.brdf_lut, Some(&brdf_desc), handles.brdf_lut);
        }
    }

    /// Total GPU allocation size (bytes) of all four Split-Sum IBL textures.
    pub fn gpu_bytes(&self, device: &ID3D12Device) -> u64 {
        resource_size(device, &self.env_cube)
            + resource_size(device, &self.irradiance)
            + resource_size(device, &self.prefiltered)
            + resource_size(device, &self.brdf_lut)
    }
}

/// Linear clamp sampler (`MaxLOD = 0`) for sampling `ibl_brdf_lut` (Appendix A.3 slot 2).
pub fn brdf_lut_sampler_desc() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxAnisotropy: 1,
        MinLOD: 0.0,
        MaxLOD: 0.0,
        ..Default::default()
    }
}

/// Trilinear clamp sampler (`MaxAnisotropy = 1`) for sampling `ibl_env_cube`,
/// `ibl_irradiance`, and `ibl_prefiltered` (Appendix A.3 slot 3).
pub fn cube_sampler_desc() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxAnisotropy: 1,
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
        ..Default::default()
    }
}

/// Trilinear equirectangular sampler (`AddressU = WRAP`, `AddressV = CLAMP`).
pub fn equirect_sampler_desc() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_WRAP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        MaxAnisotropy: 1,
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
        ..Default::default()
    }
}

/// Locate `shaders/ibl.hlsl` relative to the crate manifest, current working directory,
/// or executable ancestor directories.
pub fn resolve_ibl_shader_path() -> Result<PathBuf> {
    let manifest_candidate = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/ibl.hlsl");
    if manifest_candidate.is_file() {
        return Ok(manifest_candidate);
    }
    if let Ok(cwd) = std::env::current_dir() {
        let p = cwd.join("shaders/ibl.hlsl");
        if p.is_file() {
            return Ok(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            let p = ancestor.join("shaders/ibl.hlsl");
            if p.is_file() {
                return Ok(p);
            }
        }
    }
    bail!(
        "could not locate shaders/ibl.hlsl (checked manifest '{}')",
        manifest_candidate.display()
    );
}

/// Self-contained SM 6.6 GPU compute generator for Split-Sum IBL assets.
pub struct IblGenerator {
    root: ID3D12RootSignature,
    equirect_to_cube: ID3D12PipelineState,
    cube_mip_downsample: ID3D12PipelineState,
    irradiance: ID3D12PipelineState,
    prefilter: ID3D12PipelineState,
    brdf_lut: ID3D12PipelineState,
    srv_uav_heap: Heap,
    sampler_heap: Heap,
}

impl IblGenerator {
    /// Compile `shaders/ibl.hlsl` and create all five compute PSOs plus internal
    /// shader-visible descriptor heaps.
    pub fn new(device: &ID3D12Device, dxc: &DxcToolInfo) -> Result<Self> {
        let shader_path = resolve_ibl_shader_path()?;
        Self::with_shader(device, dxc, &shader_path)
    }

    /// Compile an explicit `ibl.hlsl` path and create all five compute PSOs.
    pub fn with_shader(
        device: &ID3D12Device,
        dxc: &DxcToolInfo,
        shader_path: &Path,
    ) -> Result<Self> {
        let root = create_root_signature(device)?;
        let make_pso = |entry: &str| -> Result<ID3D12PipelineState> {
            let dxil = compile_cs(dxc, shader_path, entry)?;
            create_compute_pso(device, &root, &dxil, &format!("ibl.{entry}"))
        };

        let equirect_to_cube = make_pso("EquirectToCubeCS")?;
        let cube_mip_downsample = make_pso("CubeMipDownsampleCS")?;
        let irradiance = make_pso("IblIrradianceCS")?;
        let prefilter = make_pso("IblPrefilterCS")?;
        let brdf_lut = make_pso("IblBrdfLutCS")?;

        let srv_uav_heap = Heap::new(
            device,
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            INTERNAL_SRV_UAV_CAPACITY,
            true,
            "ibl.srv_uav_heap",
        )?;
        let sampler_heap = Heap::new(
            device,
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
            INTERNAL_SAMPLER_CAPACITY,
            true,
            "ibl.sampler_heap",
        )?;
        unsafe {
            device.CreateSampler(&equirect_sampler_desc(), sampler_heap.at(SMP_EQUIRECT));
            device.CreateSampler(&cube_sampler_desc(), sampler_heap.at(SMP_CUBE));
            device.CreateSampler(&brdf_lut_sampler_desc(), sampler_heap.at(SMP_BRDF_LUT));
        }

        Ok(Self {
            root,
            equirect_to_cube,
            cube_mip_downsample,
            irradiance,
            prefilter,
            brdf_lut,
            srv_uav_heap,
            sampler_heap,
        })
    }

    /// Generate the environment-independent `256x256` `R16G16_FLOAT` Split-Sum
    /// BRDF integration LUT once, wait on the GPU fence, and transition it to
    /// `PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE`.
    pub fn generate_brdf_lut(&self, ctx: &mut Dx12Context) -> Result<ID3D12Resource> {
        let desc = texture_desc(
            BRDF_LUT_SIZE,
            BRDF_LUT_SIZE,
            DXGI_FORMAT_R16G16_FLOAT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        );
        let lut = allocate(
            &ctx.device,
            &desc,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ibl_brdf_lut",
        )?;

        let uav_desc = tex2d_uav_desc(DXGI_FORMAT_R16G16_FLOAT, 0);
        unsafe {
            ctx.device.CreateUnorderedAccessView(
                &lut,
                None,
                Some(&uav_desc),
                self.srv_uav_heap.at(SLOT_BRDF_LUT_UAV),
            );
        }

        let allocator: ID3D12CommandAllocator = unsafe {
            ctx.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }?;
        let list: ID3D12GraphicsCommandList = unsafe {
            ctx.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }?;
        set_d3d_name(&list, "ibl.brdf_lut_cmd");

        let params = IblParams {
            src_srv: 0,
            dst_uav: SLOT_BRDF_LUT_UAV,
            smp_idx: SMP_BRDF_LUT,
            dst_size: BRDF_LUT_SIZE,
            src_size: BRDF_LUT_SIZE,
            src_mip_count: 1,
            roughness: 0.0,
            sample_count: BRDF_LUT_SAMPLES,
        };
        unsafe {
            list.SetDescriptorHeaps(&[
                Some(self.srv_uav_heap.heap.clone()),
                Some(self.sampler_heap.heap.clone()),
            ]);
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.brdf_lut);
            list.SetComputeRoot32BitConstants(0, 8, std::ptr::from_ref(&params).cast(), 0);
            let groups = BRDF_LUT_SIZE.div_ceil(8);
            list.Dispatch(groups, groups, 1);
        }
        record_transition(
            &list,
            &lut,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            FINAL_SHADER_STATE,
        );
        unsafe { list.Close()? };
        ctx.execute_and_wait(&list)?;
        Ok(lut)
    }

    /// Precompute `env_cube`, `irradiance`, and `prefiltered` from a decoded
    /// equirectangular `LoadedHdri` and attach a previously generated `brdf_lut`.
    /// Waits on the GPU fence before returning; all 4 output textures are in
    /// `PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE`.
    pub fn precompute_from_hdri(
        &self,
        ctx: &mut Dx12Context,
        hdri: &LoadedHdri,
        brdf_lut: ID3D12Resource,
    ) -> Result<IblResources> {
        ensure!(
            !hdri.mips.is_empty() && hdri.width > 0 && hdri.height > 0,
            "cannot precompute IBL from empty LoadedHdri"
        );
        let lut_desc = unsafe { brdf_lut.GetDesc() };
        ensure!(
            lut_desc.Format == DXGI_FORMAT_R16G16_FLOAT,
            "expected DXGI_FORMAT_R16G16_FLOAT brdf_lut, got {:?}",
            lut_desc.Format
        );

        // 1. Allocate transient equirectangular source texture & upload staging buffer.
        let eq_mips = u16::try_from(hdri.mips.len()).context("equirect mip count overflow")?;
        let mut eq_desc = texture_desc(
            hdri.width,
            hdri.height,
            DXGI_FORMAT_R32G32B32A32_FLOAT,
            D3D12_RESOURCE_FLAG_NONE,
        );
        eq_desc.MipLevels = eq_mips;
        let equirect_tex = allocate(
            &ctx.device,
            &eq_desc,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COPY_DEST,
            "ibl_equirect_src",
        )?;

        let mut footprints = Vec::with_capacity(hdri.mips.len());
        let mut end = 0usize;
        for i in 0..hdri.mips.len() {
            let off = end.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize);
            let fp = Footprint::at(&ctx.device, &equirect_tex, i as u32, off as u64);
            end = off + fp.len();
            footprints.push(fp);
        }
        let mut staging_bytes = vec![0u8; end];
        for ((_, _, pixels), fp) in hdri.mips.iter().zip(&footprints) {
            let raw: &[u8] = bytemuck::cast_slice(pixels);
            let off = fp.layout.Offset as usize;
            let dst = &mut staging_bytes[off..off + fp.len()];
            if fp.row == fp.stride() {
                dst.copy_from_slice(raw);
            } else {
                for (src_row, dst_row) in raw
                    .chunks_exact(fp.row)
                    .zip(dst.chunks_exact_mut(fp.stride()))
                {
                    dst_row[..src_row.len()].copy_from_slice(src_row);
                }
            }
        }
        let upload_buf = create_upload_buffer(&ctx.device, &staging_bytes, "ibl_equirect_upload")?;

        // 2. Allocate output GPU cubemaps.
        let env_cube = allocate(
            &ctx.device,
            &cube_texture_desc(ENV_CUBE_SIZE, ENV_CUBE_MIPS, DXGI_FORMAT_R16G16B16A16_FLOAT),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ibl_env_cube",
        )?;
        let irradiance = allocate(
            &ctx.device,
            &cube_texture_desc(IRRADIANCE_SIZE, 1, DXGI_FORMAT_R16G16B16A16_FLOAT),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ibl_irradiance",
        )?;
        let prefiltered = allocate(
            &ctx.device,
            &cube_texture_desc(
                PREFILTER_SIZE,
                PREFILTER_MIPS,
                DXGI_FORMAT_R16G16B16A16_FLOAT,
            ),
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            "ibl_prefiltered",
        )?;

        // 3. Populate disjoint internal descriptors for every pass.
        unsafe {
            let eq_srv = tex2d_srv_desc(DXGI_FORMAT_R32G32B32A32_FLOAT, u32::from(eq_mips));
            ctx.device.CreateShaderResourceView(
                &equirect_tex,
                Some(&eq_srv),
                self.srv_uav_heap.at(SLOT_EQUIRECT_SRV),
            );

            let full_cube_srv =
                texcube_srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, u32::from(ENV_CUBE_MIPS));
            ctx.device.CreateShaderResourceView(
                &env_cube,
                Some(&full_cube_srv),
                self.srv_uav_heap.at(SLOT_ENV_CUBE_SRV),
            );

            for m in 0..u32::from(ENV_CUBE_MIPS) {
                let mip_srv = tex2d_array_mip_srv_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, m);
                ctx.device.CreateShaderResourceView(
                    &env_cube,
                    Some(&mip_srv),
                    self.srv_uav_heap.at(SLOT_ENV_MIP_SRV_BASE + m),
                );
                let mip_uav = tex2d_array_uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, m);
                ctx.device.CreateUnorderedAccessView(
                    &env_cube,
                    None,
                    Some(&mip_uav),
                    self.srv_uav_heap.at(SLOT_ENV_MIP_UAV_BASE + m),
                );
            }

            let irrad_uav = tex2d_array_uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, 0);
            ctx.device.CreateUnorderedAccessView(
                &irradiance,
                None,
                Some(&irrad_uav),
                self.srv_uav_heap.at(SLOT_IRRADIANCE_UAV),
            );

            for m in 0..u32::from(PREFILTER_MIPS) {
                let pf_uav = tex2d_array_uav_desc(DXGI_FORMAT_R16G16B16A16_FLOAT, m);
                ctx.device.CreateUnorderedAccessView(
                    &prefiltered,
                    None,
                    Some(&pf_uav),
                    self.srv_uav_heap.at(SLOT_PREFILTER_UAV_BASE + m),
                );
            }
        }

        // 4. Record all copies, compute dispatches, and transitions into one command list.
        let allocator: ID3D12CommandAllocator = unsafe {
            ctx.device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
        }?;
        let list: ID3D12GraphicsCommandList = unsafe {
            ctx.device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
        }?;
        set_d3d_name(&list, "ibl.precompute_cmd");

        for fp in &footprints {
            fp.copy(&list, &equirect_tex, &upload_buf, true);
        }
        record_transition(
            &list,
            &equirect_tex,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        );

        unsafe {
            list.SetDescriptorHeaps(&[
                Some(self.srv_uav_heap.heap.clone()),
                Some(self.sampler_heap.heap.clone()),
            ]);
            list.SetComputeRootSignature(&self.root);

            // Pass 1: Equirectangular -> env_cube mip 0 (512x512x6).
            list.SetPipelineState(&self.equirect_to_cube);
            let eq_params = IblParams {
                src_srv: SLOT_EQUIRECT_SRV,
                dst_uav: SLOT_ENV_MIP_UAV_BASE,
                smp_idx: SMP_EQUIRECT,
                dst_size: ENV_CUBE_SIZE,
                src_size: hdri.width,
                src_mip_count: u32::from(eq_mips),
                roughness: 0.0,
                sample_count: 1,
            };
            list.SetComputeRoot32BitConstants(0, 8, std::ptr::from_ref(&eq_params).cast(), 0);
            let g0 = ENV_CUBE_SIZE.div_ceil(8);
            list.Dispatch(g0, g0, 6);

            // Pass 2: Generate env_cube mip chain (mips 1..ENV_CUBE_MIPS) via solid-angle box filter.
            list.SetPipelineState(&self.cube_mip_downsample);
            let env_mips_u32 = u32::from(ENV_CUBE_MIPS);
            for m in 1..env_mips_u32 {
                record_cube_mip_transition(
                    &list,
                    &env_cube,
                    m - 1,
                    env_mips_u32,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                );
                let src_size = (ENV_CUBE_SIZE >> (m - 1)).max(1);
                let dst_size = (ENV_CUBE_SIZE >> m).max(1);
                let mip_params = IblParams {
                    src_srv: SLOT_ENV_MIP_SRV_BASE + (m - 1),
                    dst_uav: SLOT_ENV_MIP_UAV_BASE + m,
                    smp_idx: SMP_CUBE,
                    dst_size,
                    src_size,
                    src_mip_count: env_mips_u32,
                    roughness: 0.0,
                    sample_count: 1,
                };
                list.SetComputeRoot32BitConstants(0, 8, std::ptr::from_ref(&mip_params).cast(), 0);
                let gm = dst_size.div_ceil(8);
                list.Dispatch(gm, gm, 6);
            }
            // Transition final mip (1x1x6) so all subresources of env_cube are NON_PIXEL_SHADER_RESOURCE.
            record_cube_mip_transition(
                &list,
                &env_cube,
                env_mips_u32 - 1,
                env_mips_u32,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            );

            // Pass 3: Diffuse irradiance cubemap (64x64x6).
            list.SetPipelineState(&self.irradiance);
            let irrad_params = IblParams {
                src_srv: SLOT_ENV_CUBE_SRV,
                dst_uav: SLOT_IRRADIANCE_UAV,
                smp_idx: SMP_CUBE,
                dst_size: IRRADIANCE_SIZE,
                src_size: ENV_CUBE_SIZE,
                src_mip_count: env_mips_u32,
                roughness: 0.0,
                sample_count: IRRADIANCE_SAMPLES,
            };
            list.SetComputeRoot32BitConstants(0, 8, std::ptr::from_ref(&irrad_params).cast(), 0);
            let gi = IRRADIANCE_SIZE.div_ceil(8);
            list.Dispatch(gi, gi, 6);

            // Pass 4: Specular GGX prefiltered cubemap (256x256x6 x 6 mips, roughness = mip / 5.0).
            list.SetPipelineState(&self.prefilter);
            for m in 0..u32::from(PREFILTER_MIPS) {
                let dst_size = (PREFILTER_SIZE >> m).max(1);
                let roughness = (m as f32) / (PREFILTER_MAX_MIP as f32);
                let pf_params = IblParams {
                    src_srv: SLOT_ENV_CUBE_SRV,
                    dst_uav: SLOT_PREFILTER_UAV_BASE + m,
                    smp_idx: SMP_CUBE,
                    dst_size,
                    src_size: ENV_CUBE_SIZE,
                    src_mip_count: env_mips_u32,
                    roughness,
                    sample_count: PREFILTER_SAMPLES,
                };
                list.SetComputeRoot32BitConstants(0, 8, std::ptr::from_ref(&pf_params).cast(), 0);
                let gp = dst_size.div_ceil(8);
                list.Dispatch(gp, gp, 6);
            }
        }

        // Transition all output cubemaps to PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE.
        record_transition(
            &list,
            &env_cube,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
            FINAL_SHADER_STATE,
        );
        record_transition(
            &list,
            &irradiance,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            FINAL_SHADER_STATE,
        );
        record_transition(
            &list,
            &prefiltered,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            FINAL_SHADER_STATE,
        );

        unsafe { list.Close()? };
        ctx.execute_and_wait(&list)?;

        Ok(IblResources {
            env_cube,
            irradiance,
            prefiltered,
            brdf_lut,
            env_cube_mips: u32::from(ENV_CUBE_MIPS),
            prefiltered_max_mip: PREFILTER_MAX_MIP,
        })
    }

    /// Convenience helper that generates a fresh BRDF LUT and precomputes all
    /// Split-Sum IBL cubemaps for `hdri`.
    pub fn precompute_all(&self, ctx: &mut Dx12Context, hdri: &LoadedHdri) -> Result<IblResources> {
        let brdf_lut = self.generate_brdf_lut(ctx)?;
        self.precompute_from_hdri(ctx, hdri, brdf_lut)
    }
}

/// Decode an IEEE-754 binary16 half-precision float bit pattern into `f32`.
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * 2.0_f32.powi(-24);
            if sign != 0 {
                -val
            } else {
                val
            }
        }
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        let f32_exp = (exp + (127 - 15)) << 23;
        f32::from_bits(sign | f32_exp | (mant << 13))
    }
}

/// Read back the `R16G16_FLOAT` BRDF LUT from the GPU (restoring its state to
/// `PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE`).
pub fn readback_brdf_lut(
    ctx: &mut Dx12Context,
    brdf_lut: &ID3D12Resource,
) -> Result<(u32, u32, Vec<[f32; 2]>)> {
    let desc = unsafe { brdf_lut.GetDesc() };
    ensure!(
        desc.Format == DXGI_FORMAT_R16G16_FLOAT,
        "expected DXGI_FORMAT_R16G16_FLOAT BRDF LUT, got {:?}",
        desc.Format
    );
    let w = desc.Width as u32;
    let h = desc.Height;
    let fp = Footprint::at(&ctx.device, brdf_lut, 0, 0);
    let rb = readback(&ctx.device, fp.len() as u64, "ibl_brdf_lut_readback")?;

    let allocator: ID3D12CommandAllocator = unsafe {
        ctx.device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
    }?;
    let list: ID3D12GraphicsCommandList = unsafe {
        ctx.device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
    }?;
    record_transition(
        &list,
        brdf_lut,
        FINAL_SHADER_STATE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    fp.copy(&list, brdf_lut, &rb, false);
    record_transition(
        &list,
        brdf_lut,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        FINAL_SHADER_STATE,
    );
    unsafe { list.Close()? };
    ctx.execute_and_wait(&list)?;

    let raw = fp.unpack(&rb)?;
    let mut pixels = Vec::with_capacity((w * h) as usize);
    for chunk in raw.as_chunks::<4>().0 {
        let a = f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
        let b = f16_to_f32(u16::from_le_bytes([chunk[2], chunk[3]]));
        pixels.push([a, b]);
    }
    Ok((w, h, pixels))
}

/// Read back all 6 faces of one mip level of an `R16G16B16A16_FLOAT` cubemap
/// (restoring its state to `PIXEL_SHADER_RESOURCE | NON_PIXEL_SHADER_RESOURCE`).
pub fn readback_cubemap_mip(
    ctx: &mut Dx12Context,
    cube: &ID3D12Resource,
    mip: u32,
) -> Result<(u32, [Vec<[f32; 4]>; 6])> {
    let desc = unsafe { cube.GetDesc() };
    ensure!(
        desc.Format == DXGI_FORMAT_R16G16B16A16_FLOAT && desc.DepthOrArraySize == 6,
        "expected 6-slice R16G16B16A16_FLOAT cubemap, got format={:?} slices={}",
        desc.Format,
        desc.DepthOrArraySize
    );
    let mip_count = u32::from(desc.MipLevels);
    ensure!(
        mip < mip_count,
        "cubemap mip {mip} out of range (mip_count={mip_count})"
    );
    let face_size = ((desc.Width as u32) >> mip).max(1);

    let mut footprints = Vec::with_capacity(6);
    let mut end = 0usize;
    for face in 0..6u32 {
        let off = end.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize);
        let subresource = mip + face * mip_count;
        let fp = Footprint::at(&ctx.device, cube, subresource, off as u64);
        end = off + fp.len();
        footprints.push(fp);
    }
    let rb = readback(&ctx.device, end as u64, "ibl_cubemap_readback")?;

    let allocator: ID3D12CommandAllocator = unsafe {
        ctx.device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
    }?;
    let list: ID3D12GraphicsCommandList = unsafe {
        ctx.device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
    }?;
    record_cube_mip_transition(
        &list,
        cube,
        mip,
        mip_count,
        FINAL_SHADER_STATE,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
    );
    for fp in &footprints {
        fp.copy(&list, cube, &rb, false);
    }
    record_cube_mip_transition(
        &list,
        cube,
        mip,
        mip_count,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        FINAL_SHADER_STATE,
    );
    unsafe { list.Close()? };
    ctx.execute_and_wait(&list)?;

    let mut mapped_ptr = std::ptr::null_mut();
    let total_bytes = end;
    let raw_all = unsafe {
        rb.Map(
            0,
            Some(&D3D12_RANGE {
                Begin: 0,
                End: total_bytes,
            }),
            Some(&mut mapped_ptr),
        )?;
        let bytes = std::slice::from_raw_parts(mapped_ptr.cast::<u8>(), total_bytes).to_vec();
        rb.Unmap(0, Some(&D3D12_RANGE::default()));
        bytes
    };

    let faces: [Vec<[f32; 4]>; 6] = std::array::from_fn(|face| {
        let fp = &footprints[face];
        let base = fp.layout.Offset as usize;
        let slice = &raw_all[base..base + fp.len()];
        let mut pixels = Vec::with_capacity((face_size * face_size) as usize);
        for row in slice.chunks_exact(fp.stride()) {
            for px in row[..fp.row].as_chunks::<8>().0 {
                pixels.push([
                    f16_to_f32(u16::from_le_bytes([px[0], px[1]])),
                    f16_to_f32(u16::from_le_bytes([px[2], px[3]])),
                    f16_to_f32(u16::from_le_bytes([px[4], px[5]])),
                    f16_to_f32(u16::from_le_bytes([px[6], px[7]])),
                ]);
            }
        }
        pixels
    });

    Ok((face_size, faces))
}

fn cube_texture_desc(size: u32, mip_levels: u16, fmt: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size),
        Height: size,
        DepthOrArraySize: 6,
        MipLevels: mip_levels,
        Format: fmt,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn texcube_srv_desc(fmt: DXGI_FORMAT, mip_levels: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURECUBE,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            TextureCube: D3D12_TEXCUBE_SRV {
                MostDetailedMip: 0,
                MipLevels: mip_levels,
                ResourceMinLODClamp: 0.0,
            },
        },
    }
}

fn tex2d_srv_desc(fmt: DXGI_FORMAT, mip_levels: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MostDetailedMip: 0,
                MipLevels: mip_levels,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    }
}

fn tex2d_array_mip_srv_desc(fmt: DXGI_FORMAT, mip: u32) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                MostDetailedMip: mip,
                MipLevels: 1,
                FirstArraySlice: 0,
                ArraySize: 6,
                PlaneSlice: 0,
                ResourceMinLODClamp: 0.0,
            },
        },
    }
}

fn tex2d_array_uav_desc(fmt: DXGI_FORMAT, mip: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2DArray: D3D12_TEX2D_ARRAY_UAV {
                MipSlice: mip,
                FirstArraySlice: 0,
                ArraySize: 6,
                PlaneSlice: 0,
            },
        },
    }
}

fn tex2d_uav_desc(fmt: DXGI_FORMAT, mip: u32) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    D3D12_UNORDERED_ACCESS_VIEW_DESC {
        Format: fmt,
        ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_UAV {
                MipSlice: mip,
                PlaneSlice: 0,
            },
        },
    }
}

fn record_cube_mip_transition(
    list: &ID3D12GraphicsCommandList,
    resource: &ID3D12Resource,
    mip: u32,
    mip_count: u32,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) {
    if before == after {
        return;
    }
    let mut barriers: [D3D12_RESOURCE_BARRIER; 6] = std::array::from_fn(|face| {
        let subresource = mip + (face as u32) * mip_count;
        D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    pResource: ManuallyDrop::new(Some(resource.clone())),
                    Subresource: subresource,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
        }
    });
    unsafe {
        list.ResourceBarrier(&barriers);
        for b in &mut barriers {
            let trans = &mut *b.Anonymous.Transition;
            ManuallyDrop::drop(&mut trans.pResource);
        }
    }
}

fn create_root_signature(device: &ID3D12Device) -> Result<ID3D12RootSignature> {
    let params = [D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: 0,
                Num32BitValues: 8,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }];
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    unsafe {
        let mut blob = None;
        D3D12SerializeVersionedRootSignature(&desc, &mut blob, None)
            .context("serialize ibl root signature")?;
        let blob = blob.context("empty ibl root signature blob")?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        set_d3d_name(&root, "ibl.root");
        Ok(root)
    }
}

fn compile_cs(dxc: &DxcToolInfo, path: &Path, entry: &str) -> Result<Vec<u8>> {
    let options = ["-HV", "2021", "-WX", "-O3", "-Gis"].map(String::from);
    Ok(HlslJob {
        dxc,
        source_path: path,
        entry_point: entry,
        target_profile: "cs_6_6",
        include_dir: None,
        options: &options,
    }
    .compile()?)
}

fn create_compute_pso(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    dxil: &[u8],
    name: &str,
) -> Result<ID3D12PipelineState> {
    let mut desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
        pRootSignature: ManuallyDrop::new(Some(root.clone())),
        CS: D3D12_SHADER_BYTECODE {
            pShaderBytecode: dxil.as_ptr().cast(),
            BytecodeLength: dxil.len(),
        },
        ..Default::default()
    };
    let res = unsafe { device.CreateComputePipelineState(&desc) };
    unsafe { ManuallyDrop::drop(&mut desc.pRootSignature) };
    let pso = res.with_context(|| format!("create compute PSO {name}"))?;
    set_d3d_name(&pso, name);
    Ok(pso)
}
