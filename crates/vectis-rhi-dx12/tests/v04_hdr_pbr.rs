#![cfg(windows)]

use anyhow::{ensure, Result};
use std::fs;
use std::path::{Path, PathBuf};
use vectis_math::{Camera, DVec3};
use vectis_protocol::{
    AdapterSelection, DiagnosticChannel as Ch, SnapshotEntityRecord, WorldBuildRequest,
};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{ExtraChannel, Renderer, ShadingMode, View, ALL_EXTRA_CHANNELS};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("repo root")
}

fn find_hardware_adapter() -> Result<Option<AdapterSelection>> {
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let adapters = vectis_rhi_dx12::enumerate_adapters(true, Some(&dxc), true)?;
    Ok(adapters
        .iter()
        .find(|a| {
            !a.is_software
                && a.capabilities.as_ref().is_some_and(|c| {
                    c.supports_dxr_1_1
                        && c.supports_mesh_shaders
                        && c.supports_sm_6_6
                        && c.supports_binding_tier_3
                })
        })
        .map(|a| AdapterSelection::Luid { luid: a.luid }))
}

fn rel_kdl_path(from_dir: &Path, target: &Path) -> String {
    let from = from_dir
        .canonicalize()
        .unwrap_or_else(|_| from_dir.to_path_buf());
    let to = target
        .canonicalize()
        .unwrap_or_else(|_| target.to_path_buf());
    let from_c: Vec<_> = from.components().collect();
    let to_c: Vec<_> = to.components().collect();
    let mut common = 0usize;
    while common < from_c.len() && common < to_c.len() && from_c[common] == to_c[common] {
        common += 1;
    }
    let mut rel = PathBuf::new();
    for _ in common..from_c.len() {
        rel.push("..");
    }
    for comp in &to_c[common..] {
        rel.push(comp.as_os_str());
    }
    rel.to_string_lossy().replace('\\', "/")
}

fn stage_world(
    dir: &Path,
    entities: &[(&str, PathBuf, [f64; 3])],
    sun: [f64; 2],
) -> Result<(PathBuf, PathBuf)> {
    let layers = dir.join("layers");
    fs::create_dir_all(&layers)?;
    let world_file = dir.join("world.vworld");
    let layer_file = layers.join("base.vlayer");
    fs::write(
        &world_file,
        format!(
            "schema_version 1\nchunk_size 256.0\nunits \"meters\"\nlighting {{\n    sun_angle azimuth={:.3} elevation={:.3}\n}}\nlayers {{\n    layer \"base\" path=\"layers/base.vlayer\"\n}}\n",
            sun[0], sun[1]
        ),
    )?;
    let mut layer = String::from("schema_version 1\n");
    for (id, asset, pos) in entities {
        let asset_s = rel_kdl_path(dir, asset);
        layer.push_str(&format!(
            "entity \"{id}\" {{\n    asset \"{asset_s}\"\n    position x={:.6} y={:.6} z={:.6}\n    half_extents x=1.0 y=1.0 z=1.0\n    color r=1.0 g=1.0 b=1.0\n}}\n",
            pos[0], pos[1], pos[2]
        ));
    }
    fs::write(&layer_file, layer)?;
    let build_dir = dir.join("build");
    vectis_baker::build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })?;
    Ok((world_file, build_dir))
}

fn open_renderer(
    build_dir: &Path,
    adapter: &AdapterSelection,
) -> Result<(Renderer, Vec<SnapshotEntityRecord>)> {
    let world = vectis_world::load_world_manifest(build_dir, None)?;
    let lib = Library::open(build_dir, &world)?;
    let mut renderer = Renderer::new(lib, adapter, true, false, 512 << 20)?;
    let mut entities = Vec::new();
    for &c in &world.chunks {
        if let Some(chunk) = vectis_world::load_baked_chunk(build_dir, &world, c)? {
            entities.extend(chunk.instances.iter().map(|i| i.to_snapshot_record()));
        }
    }
    entities.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
    renderer.update(&entities, &world.chunks, &Sources::default())?;
    Ok((renderer, entities))
}

fn read_f32x4(bytes: &[u8]) -> Vec<[f32; 4]> {
    bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|c| {
            [
                f32::from_le_bytes(c[0..4].try_into().unwrap()),
                f32::from_le_bytes(c[4..8].try_into().unwrap()),
                f32::from_le_bytes(c[8..12].try_into().unwrap()),
                f32::from_le_bytes(c[12..16].try_into().unwrap()),
            ]
        })
        .collect()
}

fn read_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn narkowicz_aces(x: f64) -> f64 {
    let x = x.max(0.0);
    let num = x * (2.51 * x + 0.03);
    let den = x * (2.43 * x + 0.59) + 0.14;
    (num / den).clamp(0.0, 1.0)
}

fn linear_to_srgb_u8(c: f64) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let s = if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    (s.clamp(0.0, 1.0) * 255.0 + 0.5).floor() as u8
}

#[test]
fn v04_m20_hdr_exposure_invariance_channel_sum_and_tonemap_parity() -> Result<()> {
    let cal_gltf = repo_root().join("artifacts/v04/assets/calibration/calibration_board.gltf");
    if !cal_gltf.is_file() {
        eprintln!("Skipping v04_m20 test: {} missing", cal_gltf.display());
        return Ok(());
    }
    let adapter = find_hardware_adapter()?.unwrap_or(AdapterSelection::Warp);
    let tmp = tempfile::tempdir()?;
    let (_, build_dir) = stage_world(
        tmp.path(),
        &[("calibration_board", cal_gltf, [0.0, 0.0, 0.0])],
        [90.0, 30.0],
    )?;
    let (mut renderer, _) = open_renderer(&build_dir, &adapter)?;

    let w = 640u32;
    let h = 360u32;
    let cam = Camera::look_at(
        DVec3::new(0.0, 1.5, 4.8),
        DVec3::new(0.0, 1.5, 0.0),
        40.0,
        w as f32 / h as f32,
    );

    let mut hdr_ref: Option<Vec<[f32; 4]>> = None;
    let mut rgb_by_exp = Vec::new();
    for &exp in &[0.5f32, 1.0, 2.0] {
        let mut view = View::new(w, h, cam);
        view.channels = [Ch::Rgb, Ch::EntityId, Ch::Albedo, Ch::Normal, Ch::Depth].into();
        view.extra_channels = ALL_EXTRA_CHANNELS.into();
        view.exposure = exp;
        view.environment = false;
        view.sun = Some([90.0, 30.0]);

        let frame = renderer.capture(&view)?;
        frame.verify()?;
        let ids = frame.ids()?;
        let hdr = read_f32x4(&frame.extra_data[&ExtraChannel::Hdr]);
        let direct = read_f32x4(&frame.extra_data[&ExtraChannel::Direct]);
        let ambient = read_f32x4(&frame.extra_data[&ExtraChannel::Ambient]);
        let refl = read_f32x4(&frame.extra_data[&ExtraChannel::Reflection]);
        let emis = read_f32x4(&frame.extra_data[&ExtraChannel::Emissive]);
        let ao = read_f32(&frame.extra_data[&ExtraChannel::Ao]);
        let rgb = &frame.data[&Ch::Rgb];

        ensure!(ao.len() == (w * h) as usize, "AO buffer size mismatch");
        ensure!(
            hdr.iter().all(|p| p.iter().all(|c| c.is_finite())),
            "non-finite HDR value at exposure {exp}"
        );
        let peak_hdr = hdr
            .iter()
            .flat_map(|p| p[..3].iter().copied())
            .fold(0.0f32, f32::max);
        ensure!(
            peak_hdr > 10.0,
            "expected >10.0 HDR highlight on calibration board, got {peak_hdr}"
        );

        // Pre-exposure HDR invariance across exposures.
        if let Some(ref base) = hdr_ref {
            let max_diff = base
                .iter()
                .zip(&hdr)
                .flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs()))
                .fold(0.0f32, f32::max);
            ensure!(
                max_diff <= 1e-5,
                "pre-exposure HDR varied with exposure {exp}: max_diff={max_diff}"
            );
        } else {
            hdr_ref = Some(hdr.clone());
        }

        // Exact channel decomposition & CPU ACES + sRGB parity on every foreground pixel.
        let mut covered = 0usize;
        for idx in 0..(w * h) as usize {
            if ids[idx] == 0 {
                continue;
            }
            covered += 1;
            for c in 0..3 {
                let hv = hdr[idx][c] as f64;
                let sv = direct[idx][c] as f64
                    + ambient[idx][c] as f64
                    + refl[idx][c] as f64
                    + emis[idx][c] as f64;
                let err = (hv - sv).abs();
                let allowed = 0.0001f64.max(0.005 * hv.abs().max(sv.abs()));
                ensure!(
                    err <= allowed,
                    "channel sum mismatch at px {idx} ch {c}: hdr={hv} sum={sv} err={err} > {allowed}"
                );
                let exp_u8 = linear_to_srgb_u8(narkowicz_aces(hv * exp as f64));
                let got_u8 = rgb[idx * 4 + c];
                ensure!(
                    exp_u8.abs_diff(got_u8) <= 1,
                    "tonemap mismatch at px {idx} ch {c} exp={exp}: expected {exp_u8}, got {got_u8} (hdr={hv})"
                );
            }
        }
        ensure!(covered > 1000, "too few foreground pixels ({covered})");

        if (exp - 1.0).abs() < 1e-6 {
            let exp_dir = tmp.path().join("export_1x");
            let (_, extra_files) = frame.export_extended(&view, &exp_dir)?;
            for ch in ALL_EXTRA_CHANNELS {
                ensure!(
                    extra_files.contains_key(ch.as_str()),
                    "missing {}",
                    ch.as_str()
                );
                ensure!(exp_dir.join(ch.raw_filename()).is_file());
                ensure!(exp_dir.join(format!("{}.png", ch.as_str())).is_file());
            }
        }
        rgb_by_exp.push(rgb.clone());
    }

    ensure!(rgb_by_exp[0] != rgb_by_exp[1] && rgb_by_exp[1] != rgb_by_exp[2]);
    ensure!(
        renderer.messages().is_empty(),
        "DX12 messages: {:?}",
        renderer.messages()
    );
    Ok(())
}

#[test]
fn v04_m21_mask_five_path_emissive_pure_texture_fxaa_and_hdri() -> Result<()> {
    let mat_dir = repo_root().join("artifacts/v04/assets/materials");
    let fence = mat_dir.join("emissive_and_mask/cutout_fence.gltf");
    let backdrop = mat_dir.join("emissive_and_mask/cutout_backdrop.gltf");
    let emissive_sign = mat_dir.join("emissive_and_mask/emissive_sign_hdr.gltf");
    let hdri_path = repo_root().join("artifacts/bistro/san_giuseppe_bridge_4k.hdr");
    if !fence.is_file() || !backdrop.is_file() || !emissive_sign.is_file() {
        eprintln!("Skipping v04_m21 GPU test: material fixtures missing");
        return Ok(());
    }
    let Some(adapter) = find_hardware_adapter()? else {
        eprintln!("Skipping v04_m21 hardware test: no Mesh Shader + DXR 1.1 adapter");
        return Ok(());
    };

    // 1. Cutout fence 5-path parity (Indexed + CSM, Mesh Shaders + CSM, DXR 1.1, PureTexture, FXAA, HDRI).
    let tmp = tempfile::tempdir()?;
    let (_, build_dir) = stage_world(
        tmp.path().join("mask").as_path(),
        &[
            ("cutout_fence", fence, [0.0, 0.0, 0.0]),
            ("cutout_backdrop", backdrop, [0.0, 0.0, 0.0]),
        ],
        [90.0, 15.0],
    )?;
    let (mut renderer, _) = open_renderer(&build_dir, &adapter)?;

    let cam = Camera::look_at(
        DVec3::new(0.0, 1.0, 3.2),
        DVec3::new(0.0, 1.0, 0.0),
        42.0,
        1.0,
    );
    let mut base_view = View::new(512, 512, cam);
    base_view.channels = [Ch::Rgb, Ch::EntityId, Ch::Depth, Ch::OverdrawLod].into();
    base_view.extra_channels = [ExtraChannel::Hdr, ExtraChannel::Direct].into();
    base_view.shadows = true;
    base_view.environment = false;
    base_view.sun = Some([90.0, 15.0]);

    let indexed = renderer.capture(&base_view)?;
    indexed.verify()?;

    let mut ms_view = base_view.clone();
    ms_view.mesh_shaders = true;
    ensure!(renderer.render_path(&ms_view).mesh_shaders);
    let mesh = renderer.capture(&ms_view)?;
    mesh.verify()?;
    ensure!(
        indexed.data[&Ch::EntityId] == mesh.data[&Ch::EntityId],
        "Indexed vs Mesh Shader EntityId mismatch on alpha-MASK fence"
    );
    ensure!(
        indexed.data[&Ch::Depth] == mesh.data[&Ch::Depth],
        "Indexed vs Mesh Shader Depth mismatch on alpha-MASK fence"
    );

    let mut dxr_view = base_view.clone();
    dxr_view.dxr = true;
    ensure!(renderer.render_path(&dxr_view).dxr);
    let dxr = renderer.capture(&dxr_view)?;
    dxr.verify()?;
    ensure!(
        indexed.data[&Ch::EntityId] == dxr.data[&Ch::EntityId],
        "Indexed vs DXR EntityId mismatch on alpha-MASK fence"
    );

    // PureTexture mode must be bit-identical across wildly different sun angles.
    let mut pt_a = View::new(256, 256, cam);
    pt_a.channels = [Ch::Rgb, Ch::EntityId].into();
    pt_a.shading_mode = ShadingMode::PureTexture;
    pt_a.environment = false;
    pt_a.sun = Some([45.0, 45.0]);
    let mut pt_b = pt_a.clone();
    pt_b.sun = Some([225.0, 20.0]);
    let f_a = renderer.capture(&pt_a)?;
    let f_b = renderer.capture(&pt_b)?;
    ensure!(
        f_a.data[&Ch::Rgb] == f_b.data[&Ch::Rgb],
        "PureTexture mode varied with sun angle"
    );

    // FXAA on vs off produces visible edge AA difference with zero DX12 messages.
    let mut fx_off = View::new(256, 256, cam);
    fx_off.channels = [Ch::Rgb].into();
    fx_off.shadows = true;
    fx_off.environment = false;
    fx_off.fxaa = false;
    let mut fx_on = fx_off.clone();
    fx_on.fxaa = true;
    let fo = renderer.capture(&fx_off)?;
    let fn_ = renderer.capture(&fx_on)?;
    ensure!(
        fo.data[&Ch::Rgb] != fn_.data[&Ch::Rgb],
        "FXAA had no effect"
    );

    // HDRI .hdr IBL smoke test (when Bistro HDRI is present).
    if hdri_path.is_file() {
        let mut hdri_view = View::new(256, 256, cam);
        hdri_view.channels = [Ch::Rgb].into();
        hdri_view.extra_channels = [ExtraChannel::Hdr, ExtraChannel::Reflection].into();
        hdri_view.hdri_path = Some(hdri_path);
        let hf = renderer.capture(&hdri_view)?;
        hf.verify()?;
        let hdr_px = read_f32x4(&hf.extra_data[&ExtraChannel::Hdr]);
        ensure!(hdr_px.iter().all(|p| p.iter().all(|c| c.is_finite())));
    }
    ensure!(
        renderer.messages().is_empty(),
        "DX12 messages: {:?}",
        renderer.messages()
    );

    // 2. Emissive sign with sun below horizon -> zero direct sun, strong HDR emissive.
    let (_, em_build) = stage_world(
        tmp.path().join("emissive").as_path(),
        &[("emissive_sign", emissive_sign, [0.0, 0.0, 0.0])],
        [90.0, -45.0],
    )?;
    let (mut em_renderer, _) = open_renderer(&em_build, &adapter)?;
    let em_cam = Camera::look_at(
        DVec3::new(0.0, 0.45, 2.2),
        DVec3::new(0.0, 0.45, 0.04),
        35.0,
        2.0,
    );
    let mut em_view = View::new(512, 256, em_cam);
    em_view.channels = [Ch::Rgb, Ch::EntityId].into();
    em_view.extra_channels = [
        ExtraChannel::Hdr,
        ExtraChannel::Direct,
        ExtraChannel::Emissive,
    ]
    .into();
    em_view.environment = false;
    em_view.sun = Some([90.0, -45.0]);
    let ef = em_renderer.capture(&em_view)?;
    ef.verify()?;
    let em_dir = read_f32x4(&ef.extra_data[&ExtraChannel::Direct]);
    let em_emit = read_f32x4(&ef.extra_data[&ExtraChannel::Emissive]);
    let max_dir = em_dir
        .iter()
        .flat_map(|p| p[..3].iter().copied())
        .fold(0.0f32, f32::max);
    let max_emit = em_emit
        .iter()
        .flat_map(|p| p[..3].iter().copied())
        .fold(0.0f32, f32::max);
    ensure!(
        max_dir <= 1e-4,
        "sun below horizon leaked direct light: {max_dir}"
    );
    ensure!(
        max_emit > 2.5,
        "expected strong HDR emissive > 2.5, got {max_emit}"
    );
    ensure!(em_renderer.messages().is_empty());

    Ok(())
}
