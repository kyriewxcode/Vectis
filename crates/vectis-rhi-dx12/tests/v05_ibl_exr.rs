#![cfg(windows)]

use anyhow::{ensure, Result};
use std::path::{Path, PathBuf};
use std::time::Instant;
use vectis_protocol::AdapterSelection;
use vectis_rhi_dx12::city::hdri::{
    load_hdri, LoadedHdri, MAX_ENV_HEIGHT, MAX_ENV_WIDTH, MAX_RADIANCE,
};
use vectis_rhi_dx12::city::ibl::{
    f16_to_f32, readback_brdf_lut, readback_cubemap_mip, IblGenerator, IblSrvHandles,
    BRDF_LUT_SIZE, ENV_CUBE_MIPS, ENV_CUBE_SIZE, IRRADIANCE_SIZE, PREFILTER_MAX_MIP,
    PREFILTER_MIPS, PREFILTER_SIZE,
};
use vectis_rhi_dx12::device::Dx12Context;
use windows::Win32::Graphics::Direct3D12::*;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn create_dx12_context(selection: &AdapterSelection) -> Result<Dx12Context> {
    let (adapter, mut info) = vectis_rhi_dx12::select_adapter(selection, true)?;
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let caps = vectis_rhi_dx12::probe_adapter_capabilities(&adapter, &info, Some(&dxc), true);
    ensure!(
        caps.device_created
            && caps.supports_binding_tier_3
            && caps.supports_sm_6_6
            && caps.supports_bindless_root_signature,
        "adapter '{}' lacks SM 6.6 / bindless Tier 3: {caps:?}",
        info.name
    );
    info.capabilities = Some(caps);
    let ctx = Dx12Context::new(&adapter, info, true, false)?;
    ensure!(ctx.debug_active(), "DX12 Debug Layer must be active");
    Ok(ctx)
}

fn find_hardware_adapter() -> Result<Option<AdapterSelection>> {
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let adapters = vectis_rhi_dx12::enumerate_adapters(true, Some(&dxc), true)?;
    Ok(adapters
        .iter()
        .find(|a| {
            !a.is_software
                && a.capabilities.as_ref().is_some_and(|c| {
                    c.device_created
                        && c.supports_sm_6_6
                        && c.supports_binding_tier_3
                        && c.supports_bindless_root_signature
                })
        })
        .map(|a| AdapterSelection::Luid { luid: a.luid }))
}

fn test_adapters() -> Result<Vec<(&'static str, AdapterSelection)>> {
    let mut out = Vec::new();
    if let Some(hw) = find_hardware_adapter()? {
        out.push(("hardware", hw));
    }
    out.push(("warp", AdapterSelection::Warp));
    Ok(out)
}

fn radical_inverse_vdc(mut bits: u32) -> f64 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    f64::from(bits) * 2.328_306_436_538_696_3e-10
}

/// Independent f64 CPU Karis 2013 Split-Sum + height-correlated Smith GGX reference.
fn cpu_integrate_brdf_f64(ndotv: f64, roughness: f64, samples: u32) -> [f64; 2] {
    let vx = (1.0 - ndotv * ndotv).max(0.0).sqrt();
    let vz = ndotv;
    let a = roughness * roughness;
    let a2 = a * a;
    let mut scale = 0.0_f64;
    let mut bias = 0.0_f64;
    for i in 0..samples {
        let xi0 = f64::from(i) / f64::from(samples);
        let xi1 = radical_inverse_vdc(i);
        let phi = std::f64::consts::TAU * xi0;
        let cos_theta = ((1.0 - xi1) / (1.0 + (a2 - 1.0) * xi1).max(1e-15))
            .max(0.0)
            .sqrt();
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let hx = phi.cos() * sin_theta;
        let hz = cos_theta;
        let vdoth = (vx * hx + vz * hz).max(0.0);
        let lz = 2.0 * vdoth * hz - vz;
        let ndotl = lz.max(0.0);
        let ndoth = hz.max(0.0);
        if ndotl > 0.0 && ndoth > 1e-12 {
            let denom = ndotl * (ndotv * ndotv * (1.0 - a2) + a2).sqrt()
                + ndotv * (ndotl * ndotl * (1.0 - a2) + a2).sqrt();
            let vis = 0.5 / denom.max(1e-15);
            let g_vis = (4.0 * vis * ndotl * vdoth) / ndoth;
            let fc = (1.0 - vdoth).max(0.0).powi(5);
            scale += (1.0 - fc) * g_vis;
            bias += fc * g_vis;
        }
    }
    let inv = 1.0 / f64::from(samples);
    [(scale * inv).clamp(0.0, 1.0), (bias * inv).clamp(0.0, 1.0)]
}

fn sample_brdf_bilinear(lut: &[[f32; 2]], size: u32, ndotv: f32, roughness: f32) -> [f32; 2] {
    let s = size as f32;
    let fx = (ndotv.clamp(0.0, 1.0) * s - 0.5).clamp(0.0, s - 1.0);
    let fy = (roughness.clamp(0.0, 1.0) * s - 0.5).clamp(0.0, s - 1.0);
    let x0 = fx.floor() as u32;
    let y0 = fy.floor() as u32;
    let x1 = (x0 + 1).min(size - 1);
    let y1 = (y0 + 1).min(size - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let at = |x: u32, y: u32| lut[(y * size + x) as usize];
    let c00 = at(x0, y0);
    let c10 = at(x1, y0);
    let c01 = at(x0, y1);
    let c11 = at(x1, y1);
    let mut out = [0.0_f32; 2];
    for c in 0..2 {
        let top = c00[c] * (1.0 - tx) + c10[c] * tx;
        let bot = c01[c] * (1.0 - tx) + c11[c] * tx;
        out[c] = top * (1.0 - ty) + bot * ty;
    }
    out
}

fn cube_face_direction(face: usize, u: f32, v: f32) -> [f32; 3] {
    let d = match face {
        0 => [1.0, -v, -u],
        1 => [-1.0, -v, u],
        2 => [u, 1.0, v],
        3 => [u, -1.0, -v],
        4 => [u, -v, 1.0],
        _ => [-u, -v, -1.0],
    };
    let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    [d[0] / len, d[1] / len, d[2] / len]
}

fn verify_write_srvs_clean(
    ctx: &Dx12Context,
    ibl: &vectis_rhi_dx12::city::ibl::IblResources,
) -> Result<()> {
    let desc = D3D12_DESCRIPTOR_HEAP_DESC {
        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        NumDescriptors: 4,
        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
        NodeMask: 0,
    };
    let heap: ID3D12DescriptorHeap = unsafe { ctx.device.CreateDescriptorHeap(&desc)? };
    let stride = unsafe {
        ctx.device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
    };
    let at = |idx: u32| {
        let mut h = unsafe { heap.GetCPUDescriptorHandleForHeapStart() };
        h.ptr += (idx * stride) as usize;
        h
    };
    ibl.write_srvs(
        &ctx.device,
        IblSrvHandles {
            env_cube: at(0),
            irradiance: at(1),
            prefiltered: at(2),
            brdf_lut: at(3),
        },
    );
    Ok(())
}

#[test]
fn v05_m27_cpu_decode_all_offline_exr_and_hdr_assets() -> Result<()> {
    let root = repo_root();
    let assets = [
        (
            "artifacts/v04/assets/downloaded/hdri/urban_courtyard_02_4k.exr",
            1.0_f32,
        ),
        (
            "artifacts/v04/assets/downloaded/hdri/vignaioli_night_4k.exr",
            1.0_f32,
        ),
        (
            "artifacts/v04/assets/downloaded/hdri/wide_street_01_4k.exr",
            1.0_f32,
        ),
        (
            "artifacts/emerald_square/source/EmeraldSquare_v4_1/EmeraldSquare_v4_1/symmetrical_garden_4k.hdr",
            1.0_f32,
        ),
        // Physically dim starlight/night sky (raw RGBE max exponent 120, peak ~0.0032).
        (
            "artifacts/emerald_square/source/EmeraldSquare_v4_1/EmeraldSquare_v4_1/night_sky.hdr",
            0.001_f32,
        ),
        (
            "artifacts/bistro/source/Bistro_v5_2/san_giuseppe_bridge_4k.hdr",
            1.0_f32,
        ),
    ];

    for (rel, min_peak) in assets {
        let path = root.join(rel);
        ensure!(
            path.is_file(),
            "required offline HDRI missing: {}",
            path.display()
        );

        let t0 = Instant::now();
        let loaded = load_hdri(&path)?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        ensure!(
            loaded.width > 0
                && loaded.height > 0
                && loaded.width <= MAX_ENV_WIDTH
                && loaded.height <= MAX_ENV_HEIGHT,
            "invalid loaded dims {}x{} for {}",
            loaded.width,
            loaded.height,
            rel
        );
        let expected_mips = (loaded.width.max(loaded.height).ilog2() + 1) as usize;
        ensure!(
            loaded.mips.len() == expected_mips,
            "expected {expected_mips} mips for {rel}, got {}",
            loaded.mips.len()
        );
        let last = loaded.mips.last().unwrap();
        ensure!(
            last.0 == 1 && last.1 == 1,
            "mip chain did not end at 1x1 for {rel}"
        );

        let mut peak_rgb = [0.0_f32; 3];
        let mut mean_rgb = [0.0_f64; 3];
        for (mip_idx, (mw, mh, data)) in loaded.mips.iter().enumerate() {
            ensure!(
                data.len() == (*mw as usize) * (*mh as usize) * 4,
                "mip {mip_idx} length mismatch for {rel}"
            );
            for px in data.as_chunks::<4>().0 {
                for c in 0..3 {
                    let v = px[c];
                    ensure!(
                        v.is_finite() && (0.0..=MAX_RADIANCE).contains(&v),
                        "invalid radiance {v} in {rel} mip {mip_idx} ch {c}"
                    );
                    if mip_idx == 0 {
                        peak_rgb[c] = peak_rgb[c].max(v);
                        mean_rgb[c] += f64::from(v);
                    }
                }
                ensure!((px[3] - 1.0).abs() < 1e-6, "non-unit alpha in {rel}");
            }
        }
        let n_px = f64::from(loaded.width) * f64::from(loaded.height);
        for m in &mut mean_rgb {
            *m /= n_px;
        }
        let peak = peak_rgb[0].max(peak_rgb[1]).max(peak_rgb[2]);
        let mean_avg = (mean_rgb[0] + mean_rgb[1] + mean_rgb[2]) / 3.0;
        ensure!(
            peak > min_peak && mean_avg > 0.0,
            "expected HDR peak > {min_peak} and mean > 0 for {rel}, got peak={peak:?} mean={mean_avg}"
        );
        ensure!(
            f64::from(peak) / mean_avg > 10.0,
            "expected HDR dynamic range (peak/mean > 10) for {rel}, got peak={peak} mean={mean_avg}"
        );
        println!(
            "[EXR/HDR CPU] {} -> {}x{} ({} mips), peak=[{:.2}, {:.2}, {:.2}], mean=[{:.4}, {:.4}, {:.4}], {:.1} ms",
            path.file_name().unwrap().to_string_lossy(),
            loaded.width,
            loaded.height,
            loaded.mips.len(),
            peak_rgb[0],
            peak_rgb[1],
            peak_rgb[2],
            mean_rgb[0],
            mean_rgb[1],
            mean_rgb[2],
            elapsed_ms
        );
    }
    Ok(())
}

#[test]
fn v05_m27_cpu_sanitization_and_f16_decoding() -> Result<()> {
    let raw = vec![
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.25,
        -5.0,
        120_000.0,
        2.5,
        0.0,
        0.5,
        1.0,
        4.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
    ];
    let loaded = LoadedHdri::from_rgba32f(2, 2, raw)?;
    ensure!(loaded.width == 2 && loaded.height == 2 && loaded.mips.len() == 2);
    let m0 = &loaded.mips[0].2;
    assert_eq!(&m0[0..4], &[0.0, 0.0, 0.0, 1.0]);
    assert_eq!(&m0[4..8], &[0.0, MAX_RADIANCE, 2.5, 1.0]);
    assert_eq!(&m0[8..12], &[0.5, 1.0, 4.0, 1.0]);
    assert_eq!(&m0[12..16], &[0.0, 0.0, 0.0, 1.0]);

    ensure!(load_hdri(Path::new("nonexistent_hdri.exr")).is_err());
    ensure!(load_hdri(Path::new("unsupported_hdri.bmp")).is_err());

    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xBC00), -1.0);
    assert_eq!(f16_to_f32(0x3800), 0.5);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    assert!((f16_to_f32(0x0001) - 2.0_f32.powi(-24)).abs() < 1e-12);
    assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00).is_sign_positive());
    assert!(f16_to_f32(0x7E00).is_nan());
    Ok(())
}

#[test]
fn v05_m27_gpu_brdf_lut_and_white_furnace() -> Result<()> {
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let uniform_hdri = LoadedHdri::from_rgba32f(128, 64, vec![1.0_f32; 128 * 64 * 4])?;

    for (label, selection) in test_adapters()? {
        let mut ctx = create_dx12_context(&selection)?;
        let adapter_name = ctx.adapter_info.name.clone();
        let gen = IblGenerator::new(&ctx.device, &dxc)?;

        // 1. BRDF LUT readback vs analytical f64 Karis + SmithGGX reference.
        let brdf_tex = gen.generate_brdf_lut(&mut ctx)?;
        let (bw, bh, brdf_pixels) = readback_brdf_lut(&mut ctx, &brdf_tex)?;
        ensure!(bw == BRDF_LUT_SIZE && bh == BRDF_LUT_SIZE);
        for (idx, &[a, b]) in brdf_pixels.iter().enumerate() {
            ensure!(
                a.is_finite()
                    && b.is_finite()
                    && (0.0..=1.0).contains(&a)
                    && (0.0..=1.0).contains(&b),
                "[{label}] invalid BRDF LUT texel {idx}: ({a}, {b})"
            );
            ensure!(
                a + b <= 1.01,
                "[{label}] BRDF LUT single-scatter albedo exceeded 1.01 at {idx}: a={a} b={b}"
            );
        }

        let probe_coords = [
            0u32, 1, 8, 16, 32, 64, 96, 128, 160, 192, 224, 240, 254, 255,
        ];
        let mut max_brdf_err = 0.0_f64;
        for &y in &probe_coords {
            let r = (f64::from(y) + 0.5) / f64::from(BRDF_LUT_SIZE);
            for &x in &probe_coords {
                let nv = (f64::from(x) + 0.5) / f64::from(BRDF_LUT_SIZE);
                let ref_ab = cpu_integrate_brdf_f64(nv, r, 1024);
                let got = brdf_pixels[(y * BRDF_LUT_SIZE + x) as usize];
                let err_a = (f64::from(got[0]) - ref_ab[0]).abs();
                let err_b = (f64::from(got[1]) - ref_ab[1]).abs();
                max_brdf_err = max_brdf_err.max(err_a).max(err_b);
                ensure!(
                    err_a < 0.01 && err_b < 0.01,
                    "[{label}] BRDF LUT mismatch at ({x},{y}) nv={nv:.4} r={r:.4}: gpu={got:?} ref={ref_ab:?}"
                );
            }
        }

        // 2. White Furnace test: uniform (1,1,1) equirect -> env_cube, irradiance, prefiltered.
        let ibl = gen.precompute_from_hdri(&mut ctx, &uniform_hdri, brdf_tex)?;
        verify_write_srvs_clean(&ctx, &ibl)?;

        let mut max_env_err = 0.0_f32;
        for mip in [0u32, 5, u32::from(ENV_CUBE_MIPS) - 1] {
            let (sz, faces) = readback_cubemap_mip(&mut ctx, &ibl.env_cube, mip)?;
            ensure!(sz == (ENV_CUBE_SIZE >> mip).max(1));
            for (face, pixels) in faces.iter().enumerate() {
                for px in pixels {
                    for (c, &v) in px.iter().take(3).enumerate() {
                        ensure!(
                            v.is_finite(),
                            "[{label}] non-finite env_cube mip {mip} face {face}"
                        );
                        let err = (v - 1.0).abs();
                        max_env_err = max_env_err.max(err);
                        ensure!(
                            err <= 0.015,
                            "[{label}] White Furnace env_cube mip {mip} face {face} ch {c}: got {v} (err={err})"
                        );
                    }
                }
            }
        }

        let (irrad_sz, irrad_faces) = readback_cubemap_mip(&mut ctx, &ibl.irradiance, 0)?;
        ensure!(irrad_sz == IRRADIANCE_SIZE);
        let mut max_irrad_err = 0.0_f32;
        for (face, pixels) in irrad_faces.iter().enumerate() {
            for px in pixels {
                for (c, &v) in px.iter().take(3).enumerate() {
                    ensure!(v.is_finite(), "[{label}] non-finite irradiance face {face}");
                    let err = (v - 1.0).abs();
                    max_irrad_err = max_irrad_err.max(err);
                    ensure!(
                        err <= 0.015,
                        "[{label}] White Furnace irradiance face {face} ch {c}: got {v} (err={err})"
                    );
                }
            }
        }

        let mut prefiltered_mips = Vec::with_capacity(usize::from(PREFILTER_MIPS));
        let mut max_prefilt_err = 0.0_f32;
        for mip in 0..u32::from(PREFILTER_MIPS) {
            let (sz, faces) = readback_cubemap_mip(&mut ctx, &ibl.prefiltered, mip)?;
            ensure!(sz == (PREFILTER_SIZE >> mip).max(1));
            for (face, pixels) in faces.iter().enumerate() {
                for px in pixels {
                    for (c, &v) in px.iter().take(3).enumerate() {
                        ensure!(
                            v.is_finite(),
                            "[{label}] non-finite prefiltered mip {mip} face {face}"
                        );
                        let err = (v - 1.0).abs();
                        max_prefilt_err = max_prefilt_err.max(err);
                        ensure!(
                            err <= 0.015,
                            "[{label}] White Furnace prefiltered mip {mip} face {face} ch {c}: got {v} (err={err})"
                        );
                    }
                }
            }
            prefiltered_mips.push((sz, faces));
        }

        // 3. Fdez-Agüera / Turquin multiscatter Split-Sum energy conservation using GPU readbacks.
        let mut max_furnace_err = 0.0_f32;
        for &metallic in &[0.0_f32, 1.0_f32] {
            for &roughness in &[0.05_f32, 0.25, 0.5, 0.75, 1.0] {
                let mip_f = roughness * (PREFILTER_MAX_MIP as f32);
                let m0 = (mip_f.floor() as usize).min(PREFILTER_MAX_MIP as usize);
                let m1 = (m0 + 1).min(PREFILTER_MAX_MIP as usize);
                let t_mip = mip_f - (m0 as f32);

                for &ndotv in &[0.05_f32, 0.1, 0.25, 0.5, 0.75, 0.95] {
                    let brdf = sample_brdf_bilinear(&brdf_pixels, BRDF_LUT_SIZE, ndotv, roughness);
                    let ess = brdf[0] + brdf[1];
                    let ems = (1.0 - ess).max(0.0);

                    for face in 0..6 {
                        let irrad_center = {
                            let mid = (IRRADIANCE_SIZE / 2) as usize;
                            irrad_faces[face][mid * IRRADIANCE_SIZE as usize + mid]
                        };
                        let pf0_sz = prefiltered_mips[m0].0 as usize;
                        let pf1_sz = prefiltered_mips[m1].0 as usize;
                        let pf0 =
                            prefiltered_mips[m0].1[face][(pf0_sz / 2) * pf0_sz + (pf0_sz / 2)];
                        let pf1 =
                            prefiltered_mips[m1].1[face][(pf1_sz / 2) * pf1_sz + (pf1_sz / 2)];

                        for c in 0..3 {
                            let prefilt = pf0[c] * (1.0 - t_mip) + pf1[c] * t_mip;
                            let f0 = 0.04 * (1.0 - metallic) + 1.0 * metallic;
                            let fss_ess = f0 * brdf[0] + brdf[1];
                            let f_avg = f0 + (1.0 - f0) / 21.0;
                            let fms = fss_ess * f_avg / (1.0 - ems * f_avg).max(1e-5);
                            let fms_ems = fms * ems;
                            let ks_total = fss_ess + fms_ems;

                            let reflection = prefilt * ks_total;
                            let ambient =
                                irrad_center[c] * (1.0 - metallic) * (1.0 - ks_total).max(0.0);
                            let total = ambient + reflection;
                            let err = (total - 1.0).abs();
                            max_furnace_err = max_furnace_err.max(err);
                            ensure!(
                                err <= 0.02,
                                "[{label}] White Furnace energy conservation failed (m={metallic}, r={roughness}, nv={ndotv}, face={face}, ch={c}): total={total} (err={err})"
                            );
                        }
                    }
                }
            }
        }

        let msgs = ctx.drain_debug_messages();
        ensure!(msgs.is_empty(), "[{label}] DX12 debug messages: {msgs:?}");
        println!(
            "[White Furnace {label} ({adapter_name})] max_brdf_err={max_brdf_err:.5}, max_env_err={max_env_err:.5}, max_irrad_err={max_irrad_err:.5}, max_prefilt_err={max_prefilt_err:.5}, max_multiscatter_err={max_furnace_err:.5}"
        );
    }
    Ok(())
}

#[test]
fn v05_m27_gpu_directional_orientation_and_sh_irradiance() -> Result<()> {
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let adapter = find_hardware_adapter()?.unwrap_or(AdapterSelection::Warp);
    let mut ctx = create_dx12_context(&adapter)?;
    let gen = IblGenerator::new(&ctx.device, &dxc)?;

    // Synthetic equirectangular sky: L(w) = 0.5 + 0.5 * w.
    // Exact inverse of dirToEquirectUv(d):
    //   phi = (u - 0.5) * 2*PI, theta = v * PI
    //   w   = (sin(theta) * cos(phi), cos(theta), sin(theta) * sin(phi))
    let (w, h) = (512u32, 256u32);
    let mut rgba = vec![0.0_f32; (w * h * 4) as usize];
    for y in 0..h {
        let v = (y as f32 + 0.5) / h as f32;
        let theta = v * std::f32::consts::PI;
        let sin_t = theta.sin();
        let cos_t = theta.cos();
        for x in 0..w {
            let u = (x as f32 + 0.5) / w as f32;
            let phi = (u - 0.5) * std::f32::consts::TAU;
            let dir = [sin_t * phi.cos(), cos_t, sin_t * phi.sin()];
            let idx = ((y * w + x) * 4) as usize;
            rgba[idx] = 0.5 + 0.5 * dir[0];
            rgba[idx + 1] = 0.5 + 0.5 * dir[1];
            rgba[idx + 2] = 0.5 + 0.5 * dir[2];
            rgba[idx + 3] = 1.0;
        }
    }
    let dir_hdri = LoadedHdri::from_rgba32f(w, h, rgba)?;
    let ibl = gen.precompute_all(&mut ctx, &dir_hdri)?;

    // Check env_cube mip 0 across center & off-center quadrants on all 6 faces.
    let (env_sz, env_faces) = readback_cubemap_mip(&mut ctx, &ibl.env_cube, 0)?;
    let sample_points = [0.25_f32, 0.5, 0.75];
    let mut max_dir_err = 0.0_f32;
    for (face, pixels) in env_faces.iter().enumerate() {
        for &sy in &sample_points {
            for &sx in &sample_points {
                let px_x = (sx * env_sz as f32) as u32;
                let px_y = (sy * env_sz as f32) as u32;
                let u = ((px_x as f32 + 0.5) / env_sz as f32) * 2.0 - 1.0;
                let v = ((px_y as f32 + 0.5) / env_sz as f32) * 2.0 - 1.0;
                let d = cube_face_direction(face, u, v);
                let got = pixels[(px_y * env_sz + px_x) as usize];
                for c in 0..3 {
                    let expected = 0.5 + 0.5 * d[c];
                    let err = (got[c] - expected).abs();
                    max_dir_err = max_dir_err.max(err);
                    ensure!(
                        err < 0.015,
                        "env_cube orientation mismatch face {face} ({px_x},{px_y}) ch {c}: got {} expected {expected}",
                        got[c]
                    );
                }
            }
        }
    }

    // Exact closed-form Lambertian irradiance of L(w) = 0.5 + 0.5 * w is E(N) = 0.5 + (1/3) * N.
    let (irrad_sz, irrad_faces) = readback_cubemap_mip(&mut ctx, &ibl.irradiance, 0)?;
    let mut max_sh_err = 0.0_f32;
    for (face, pixels) in irrad_faces.iter().enumerate() {
        for &sy in &sample_points {
            for &sx in &sample_points {
                let px_x = (sx * irrad_sz as f32) as u32;
                let px_y = (sy * irrad_sz as f32) as u32;
                let u = ((px_x as f32 + 0.5) / irrad_sz as f32) * 2.0 - 1.0;
                let v = ((px_y as f32 + 0.5) / irrad_sz as f32) * 2.0 - 1.0;
                let n = cube_face_direction(face, u, v);
                let got = pixels[(px_y * irrad_sz + px_x) as usize];
                for c in 0..3 {
                    let expected = 0.5 + n[c] / 3.0;
                    let err = (got[c] - expected).abs();
                    max_sh_err = max_sh_err.max(err);
                    ensure!(
                        err < 0.015,
                        "irradiance SH analytical mismatch face {face} ({px_x},{px_y}) ch {c}: got {} expected {expected}",
                        got[c]
                    );
                }
            }
        }
    }

    let msgs = ctx.drain_debug_messages();
    ensure!(msgs.is_empty(), "DX12 debug messages: {msgs:?}");
    println!(
        "[Directional Orientation & SH] max_env_dir_err={max_dir_err:.5}, max_sh_irrad_err={max_sh_err:.5}"
    );
    Ok(())
}

#[test]
fn v05_m27_gpu_real_exr_and_hdr_prefilter_smoke() -> Result<()> {
    let root = repo_root();
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let adapter = find_hardware_adapter()?.unwrap_or(AdapterSelection::Warp);
    let mut ctx = create_dx12_context(&adapter)?;
    let gen = IblGenerator::new(&ctx.device, &dxc)?;
    let shared_brdf_lut = gen.generate_brdf_lut(&mut ctx)?;

    let cases = [
        (
            "urban_courtyard_02_4k.exr",
            "artifacts/v04/assets/downloaded/hdri/urban_courtyard_02_4k.exr",
            0.01_f64,
        ),
        (
            "vignaioli_night_4k.exr",
            "artifacts/v04/assets/downloaded/hdri/vignaioli_night_4k.exr",
            0.01_f64,
        ),
        (
            "wide_street_01_4k.exr",
            "artifacts/v04/assets/downloaded/hdri/wide_street_01_4k.exr",
            0.01_f64,
        ),
        (
            "symmetrical_garden_4k.hdr",
            "artifacts/emerald_square/source/EmeraldSquare_v4_1/EmeraldSquare_v4_1/symmetrical_garden_4k.hdr",
            0.01_f64,
        ),
        (
            "night_sky.hdr",
            "artifacts/emerald_square/source/EmeraldSquare_v4_1/EmeraldSquare_v4_1/night_sky.hdr",
            1e-6_f64,
        ),
        (
            "san_giuseppe_bridge_4k.hdr",
            "artifacts/bistro/source/Bistro_v5_2/san_giuseppe_bridge_4k.hdr",
            0.01_f64,
        ),
    ];

    let mut emerald_day_irrad = 0.0_f64;
    let mut emerald_dusk_irrad = 0.0_f64;

    for (name, rel, min_mean) in cases {
        let path = root.join(rel);
        ensure!(path.is_file(), "missing test HDRI: {}", path.display());
        let loaded = load_hdri(&path)?;

        let t0 = Instant::now();
        let ibl = gen.precompute_from_hdri(&mut ctx, &loaded, shared_brdf_lut.clone())?;
        let gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
        verify_write_srvs_clean(&ctx, &ibl)?;

        // Check irradiance cubemap: finite, non-negative, strictly positive mean.
        let (_, irrad_faces) = readback_cubemap_mip(&mut ctx, &ibl.irradiance, 0)?;
        let mut irrad_sum = 0.0_f64;
        let mut irrad_peak = 0.0_f32;
        let mut irrad_count = 0usize;
        for pixels in &irrad_faces {
            for px in pixels {
                for &v in px.iter().take(3) {
                    ensure!(
                        v.is_finite() && (0.0..=MAX_RADIANCE).contains(&v),
                        "{name}: invalid irradiance value {v}"
                    );
                    irrad_sum += f64::from(v);
                    irrad_peak = irrad_peak.max(v);
                    irrad_count += 1;
                }
            }
        }
        let irrad_mean = irrad_sum / irrad_count as f64;
        ensure!(
            irrad_mean > min_mean,
            "{name}: irradiance is unexpectedly dark ({irrad_mean} <= {min_mean})"
        );
        if name == "symmetrical_garden_4k.hdr" {
            emerald_day_irrad = irrad_mean;
        } else if name == "night_sky.hdr" {
            emerald_dusk_irrad = irrad_mean;
        }

        // Check all 6 mips of prefiltered specular cubemap.
        let mut mip_peaks = [0.0_f32; 6];
        let mut mip_means = [0.0_f64; 6];
        for mip in 0..u32::from(PREFILTER_MIPS) {
            let (_, faces) = readback_cubemap_mip(&mut ctx, &ibl.prefiltered, mip)?;
            let mut sum = 0.0_f64;
            let mut peak = 0.0_f32;
            let mut count = 0usize;
            for pixels in &faces {
                for px in pixels {
                    for &v in px.iter().take(3) {
                        ensure!(
                            v.is_finite() && (0.0..=MAX_RADIANCE).contains(&v),
                            "{name}: invalid prefiltered mip {mip} value {v}"
                        );
                        sum += f64::from(v);
                        peak = peak.max(v);
                        count += 1;
                    }
                }
            }
            mip_peaks[mip as usize] = peak;
            mip_means[mip as usize] = sum / count as f64;
            ensure!(
                mip_means[mip as usize] > min_mean,
                "{name}: prefiltered mip {mip} is unexpectedly dark ({} <= {min_mean})",
                mip_means[mip as usize]
            );
        }
        ensure!(
            mip_peaks[5] <= mip_peaks[0] * 1.05,
            "{name}: roughest prefiltered mip peak ({}) exceeded mirror mip peak ({})",
            mip_peaks[5],
            mip_peaks[0]
        );

        let msgs = ctx.drain_debug_messages();
        ensure!(msgs.is_empty(), "{name}: DX12 debug messages: {msgs:?}");
        println!(
            "[GPU IBL {name} ({})] precompute={gpu_ms:.1} ms, vram={:.2} MiB, irrad_mean={irrad_mean:.5}, irrad_peak={irrad_peak:.4}, prefilt_mip0_peak={:.4}, prefilt_mip5_peak={:.4}",
            ctx.adapter_info.name,
            ibl.gpu_bytes(&ctx.device) as f64 / (1024.0 * 1024.0),
            mip_peaks[0],
            mip_peaks[5]
        );
    }

    ensure!(
        emerald_day_irrad > emerald_dusk_irrad * 100.0,
        "expected Emerald Square Day irradiance ({emerald_day_irrad}) >> Dusk ({emerald_dusk_irrad})"
    );
    Ok(())
}
