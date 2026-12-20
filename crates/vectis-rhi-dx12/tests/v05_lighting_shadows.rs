#![cfg(windows)]

use anyhow::{ensure, Result};
use std::f64::consts::PI;
use std::fs;
use std::path::{Path, PathBuf};
use vectis_math::{Camera, ChunkCoord, DVec3, OrthoCamera, Vec3};
use vectis_protocol::{
    AdapterSelection, DiagnosticChannel as Ch, LightKind, LocalLightSpec, SnapshotEntityRecord,
    WorldBuildRequest,
};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{ExtraChannel, IblMode, Renderer, View, ALL_EXTRA_CHANNELS};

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

/// Write a minimal valid binary-embedded glTF 2.0 file with explicit positions,
/// normals, UVs, indices, and PBR metallic-roughness factor.
#[allow(clippy::too_many_arguments)]
fn write_pbr_gltf(
    dir: &Path,
    stem: &str,
    positions: &[[f32; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
) -> Result<PathBuf> {
    fs::create_dir_all(dir)?;
    let bin_name = format!("{stem}.bin");
    let gltf_path = dir.join(format!("{stem}.gltf"));
    let bin_path = dir.join(&bin_name);

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            min_p[k] = min_p[k].min(p[k]);
            max_p[k] = max_p[k].max(p[k]);
        }
    }

    let pos_bytes: &[u8] = bytemuck::cast_slice(positions);
    let nrm_bytes: &[u8] = bytemuck::cast_slice(normals);
    let idx_bytes: &[u8] = bytemuck::cast_slice(indices);

    let mut bin = Vec::with_capacity(pos_bytes.len() + nrm_bytes.len() + idx_bytes.len());
    let pos_off = 0usize;
    bin.extend_from_slice(pos_bytes);
    let nrm_off = bin.len();
    bin.extend_from_slice(nrm_bytes);
    let idx_off = bin.len();
    bin.extend_from_slice(idx_bytes);
    fs::write(&bin_path, &bin)?;

    let doc = serde_json::json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "materials": [{
            "name": stem,
            "pbrMetallicRoughness": {
                "baseColorFactor": base_color,
                "metallicFactor": metallic,
                "roughnessFactor": roughness
            }
        }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0, "NORMAL": 1 },
                "indices": 2,
                "material": 0
            }]
        }],
        "buffers": [{ "uri": bin_name, "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": pos_off, "byteLength": pos_bytes.len(), "target": 34962 },
            { "buffer": 0, "byteOffset": nrm_off, "byteLength": nrm_bytes.len(), "target": 34962 },
            { "buffer": 0, "byteOffset": idx_off, "byteLength": idx_bytes.len(), "target": 34963 }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": positions.len(),
                "type": "VEC3",
                "min": min_p,
                "max": max_p
            },
            {
                "bufferView": 1,
                "componentType": 5126,
                "count": normals.len(),
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "componentType": 5125,
                "count": indices.len(),
                "type": "SCALAR"
            }
        ]
    });
    fs::write(&gltf_path, serde_json::to_vec_pretty(&doc)?)?;
    Ok(gltf_path)
}

fn write_box_gltf(
    dir: &Path,
    stem: &str,
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
) -> Result<PathBuf> {
    // Unit cube [-1, 1]^3 with clean per-face outward normals.
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        (
            [0.0, 1.0, 0.0],
            [
                [-1.0, 1.0, 1.0],
                [1.0, 1.0, 1.0],
                [1.0, 1.0, -1.0],
                [-1.0, 1.0, -1.0],
            ],
        ),
        (
            [0.0, -1.0, 0.0],
            [
                [-1.0, -1.0, -1.0],
                [1.0, -1.0, -1.0],
                [1.0, -1.0, 1.0],
                [-1.0, -1.0, 1.0],
            ],
        ),
        (
            [1.0, 0.0, 0.0],
            [
                [1.0, -1.0, 1.0],
                [1.0, -1.0, -1.0],
                [1.0, 1.0, -1.0],
                [1.0, 1.0, 1.0],
            ],
        ),
        (
            [-1.0, 0.0, 0.0],
            [
                [-1.0, -1.0, -1.0],
                [-1.0, -1.0, 1.0],
                [-1.0, 1.0, 1.0],
                [-1.0, 1.0, -1.0],
            ],
        ),
        (
            [0.0, 0.0, 1.0],
            [
                [-1.0, -1.0, 1.0],
                [1.0, -1.0, 1.0],
                [1.0, 1.0, 1.0],
                [-1.0, 1.0, 1.0],
            ],
        ),
        (
            [0.0, 0.0, -1.0],
            [
                [1.0, -1.0, -1.0],
                [-1.0, -1.0, -1.0],
                [-1.0, 1.0, -1.0],
                [1.0, 1.0, -1.0],
            ],
        ),
    ];
    let mut positions = Vec::with_capacity(24);
    let mut normals = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, verts) in faces {
        let base = positions.len() as u32;
        for v in verts {
            positions.push(v);
            normals.push(n);
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    write_pbr_gltf(
        dir, stem, &positions, &normals, &indices, base_color, metallic, roughness,
    )
}

fn write_uv_sphere_gltf(
    dir: &Path,
    stem: &str,
    base_color: [f32; 4],
    metallic: f32,
    roughness: f32,
) -> Result<PathBuf> {
    let rings = 24u32;
    let sectors = 36u32;
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut indices = Vec::new();

    for r in 0..=rings {
        let phi = PI * (r as f64) / (rings as f64);
        let y = phi.cos();
        let sin_phi = phi.sin();
        for s in 0..=sectors {
            let theta = 2.0 * PI * (s as f64) / (sectors as f64);
            let x = sin_phi * theta.cos();
            let z = sin_phi * theta.sin();
            let p = [x as f32, y as f32, z as f32];
            positions.push(p);
            normals.push(p);
        }
    }
    let stride = sectors + 1;
    for r in 0..rings {
        for s in 0..sectors {
            let a = r * stride + s;
            let b = (r + 1) * stride + s;
            let c = (r + 1) * stride + (s + 1);
            let d = r * stride + (s + 1);
            // Increasing phi runs south. Cross the theta tangent with the
            // phi tangent so the front face agrees with the radial normal.
            indices.extend_from_slice(&[a, d, b, b, d, c]);
        }
    }
    write_pbr_gltf(
        dir, stem, &positions, &normals, &indices, base_color, metallic, roughness,
    )
}

fn write_uniform_white_hdr(path: &Path, width: u32, height: u32) -> Result<()> {
    // Radiance .hdr with exact uniform RGB = (1.0, 1.0, 1.0):
    // RGBE = (128, 128, 128, 129) -> (128.5) * 2^(129 - 136) = 128.5 / 128 = 1.0039,
    // or (255, 255, 255, 128) -> (255.5) * 2^(128 - 136) = 255.5 / 256 = 0.998046875 (~0.195% from 1.0).
    let mut out = Vec::new();
    out.extend_from_slice(b"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n");
    out.extend_from_slice(format!("-Y {height} +X {width}\n").as_bytes());
    let px = [255u8, 255u8, 255u8, 128u8];
    for _ in 0..(width as usize * height as usize) {
        out.extend_from_slice(&px);
    }
    fs::write(path, out)?;
    Ok(())
}

fn stage_world_scaled(
    dir: &Path,
    entities: &[(&str, PathBuf, [f64; 3], [f64; 3])],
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
    for (id, asset, pos, half_ext) in entities {
        let asset_s = rel_kdl_path(dir, asset);
        layer.push_str(&format!(
            "entity \"{id}\" {{\n    asset \"{asset_s}\"\n    position x={:.6} y={:.6} z={:.6}\n    half_extents x={:.6} y={:.6} z={:.6}\n    color r=1.0 g=1.0 b=1.0\n}}\n",
            pos[0], pos[1], pos[2], half_ext[0], half_ext[1], half_ext[2]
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

/// Independent float64 CPU reference for M25 Frostbite attenuation + spot cone + Cook-Torrance GGX.
fn cpu_eval_local_lights_f64(
    world_pos: DVec3,
    n: DVec3,
    v: DVec3,
    base: [f64; 3],
    metallic: f64,
    roughness: f64,
    lights: &[LocalLightSpec],
) -> [f64; 3] {
    let mut total = [0.0_f64; 3];
    let nv = n.dot(v).clamp(0.0, 1.0).max(0.001);
    let a = (roughness * roughness).max(0.0025);
    let a2 = (a * a).clamp(6.25e-6, 1.0);

    for lt in lights {
        if !lt.enabled || lt.intensity <= 0.0 || lt.range <= 0.0 {
            continue;
        }
        let to_l = lt.position - world_pos;
        let dist_sq = to_l.dot(to_l);
        let range = f64::from(lt.range);
        if dist_sq >= range * range || dist_sq < 1e-12 {
            continue;
        }
        let dist = dist_sq.sqrt();
        let l = to_l.scale(1.0 / dist);
        let nl = n.dot(l).clamp(0.0, 1.0);
        if nl <= 0.0 {
            continue;
        }
        let factor = dist_sq / (range * range);
        let falloff = (1.0 - factor * factor).clamp(0.0, 1.0);
        let sr = f64::from(lt.source_radius);
        let denom = dist_sq.max((sr * sr).max(0.01));
        let atten = (falloff * falloff) / denom;

        let mut spot = 1.0_f64;
        if lt.kind == LightKind::Spot {
            let rd = lt.direction.unwrap_or([0.0, -1.0, 0.0]);
            let sdir = DVec3::new(f64::from(rd[0]), f64::from(rd[1]), f64::from(rd[2])).normalize();
            let cos_in = f64::from(lt.inner_cone_deg.unwrap_or(25.0))
                .to_radians()
                .cos();
            let cos_out = f64::from(lt.outer_cone_deg.unwrap_or(45.0))
                .to_radians()
                .cos();
            let inv_delta = 1.0 / (cos_in - cos_out).max(1e-4);
            let cos_theta = (-l).dot(sdir);
            let t = ((cos_theta - cos_out) * inv_delta).clamp(0.0, 1.0);
            spot = t * t;
            if spot <= 0.0 {
                continue;
            }
        }

        let hv = l + v;
        let hv_len = hv.length();
        if hv_len < 1e-8 {
            continue;
        }
        let h = hv.scale(1.0 / hv_len);
        let nh = n.dot(h).clamp(0.0, 1.0);
        let vh = v.dot(h).clamp(0.0, 1.0);
        let d_denom = nh * nh * (a2 - 1.0) + 1.0;
        let d_term = a2 / (PI * (d_denom * d_denom).max(1e-11));
        let g_denom =
            nl * (nv * nv * (1.0 - a2) + a2).sqrt() + nv * (nl * nl * (1.0 - a2) + a2).sqrt();
        let g_vis = 0.5 / g_denom.max(0.0001);
        let pow5 = (1.0 - vh).powi(5);

        let scale = f64::from(lt.intensity) * atten * spot;
        for c in 0..3 {
            let f0 = 0.04 * (1.0 - metallic) + base[c] * metallic;
            let f_term = f0 + (1.0 - f0) * pow5;
            let diff = base[c] * (1.0 - metallic) * (1.0 - f_term) / PI;
            let spec = f_term * d_term * g_vis;
            total[c] += (diff + spec) * nl * f64::from(lt.color[c]) * scale;
        }
    }
    total
}

fn make_calibration_16_lights() -> Vec<LocalLightSpec> {
    let mut lights = Vec::with_capacity(16);
    for i in 0..16u32 {
        let ang = (i as f64) * (2.0 * PI / 16.0);
        let is_spot = (i % 2) == 1;
        let pos = DVec3::new(4.0 * ang.cos(), 3.2, 4.0 * ang.sin());
        let to_origin = (DVec3::ZERO - pos).normalize();
        lights.push(LocalLightSpec {
            light_id: format!("cal_light_{i:02}"),
            kind: if is_spot {
                LightKind::Spot
            } else {
                LightKind::Point
            },
            position: pos,
            home_chunk: ChunkCoord::new(0, 0),
            color: [1.0, 0.85 - 0.02 * (i as f32), 0.45 + 0.03 * (i as f32)],
            intensity: 90.0 + 14.0 * (i as f32),
            range: 14.0,
            direction: is_spot.then_some([
                to_origin.x as f32,
                to_origin.y as f32,
                to_origin.z as f32,
            ]),
            inner_cone_deg: is_spot.then_some(20.0),
            outer_cone_deg: is_spot.then_some(48.0),
            cast_shadows: false,
            shadow_bias: 0.002,
            source_radius: 0.10,
            enabled: true,
            fixture_entity: None,
        });
    }
    lights
}

#[test]
fn v05_m25_clustered_local_lights_parity_and_energy_conservation() -> Result<()> {
    let Some(adapter) = find_hardware_adapter()? else {
        eprintln!("Skipping v05_m25 hardware test: no SM 6.6 + DXR 1.1 adapter");
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    let base_rgb = [0.65_f32, 0.55, 0.45];
    let metallic = 0.15_f32;
    let roughness = 0.45_f32;
    let floor_gltf = write_box_gltf(
        tmp.path().join("assets").as_path(),
        "cal_floor",
        [base_rgb[0], base_rgb[1], base_rgb[2], 1.0],
        metallic,
        roughness,
    )?;
    // Top face of floor lies exactly at y = 0.0 (center y = -0.5, half_extent y = 0.5).
    let (_, build_dir) = stage_world_scaled(
        tmp.path(),
        &[("cal_floor", floor_gltf, [0.0, -0.5, 0.0], [10.0, 0.5, 10.0])],
        [45.0, 42.0],
    )?;
    let (mut renderer, _) = open_renderer(&build_dir, &adapter)?;

    let w = 512u32;
    let h = 384u32;
    let cam = Camera::look_at(
        DVec3::new(0.0, 7.5, 10.5),
        DVec3::new(0.0, 0.0, 0.0),
        45.0,
        w as f32 / h as f32,
    );
    let lights = make_calibration_16_lights();

    let mut view = View::new(w, h, cam);
    view.channels = [Ch::Rgb, Ch::EntityId, Ch::Albedo, Ch::Normal, Ch::Depth].into();
    view.extra_channels = ALL_EXTRA_CHANNELS.into();
    view.environment = false;
    view.shadows = false;
    view.sun = Some([45.0, 42.0]);
    view.local_lights_enabled = true;
    view.local_lights = lights.clone();

    let frame = renderer.capture(&view)?;
    frame.verify()?;
    ensure!(
        frame.telemetry.passes.contains_key("light_cull"),
        "expected light_cull pass when 16 local lights active"
    );

    let ids = frame.ids()?;
    let depth = read_f32(&frame.data[&Ch::Depth]);
    let hdr = read_f32x4(&frame.extra_data[&ExtraChannel::Hdr]);
    let direct = read_f32x4(&frame.extra_data[&ExtraChannel::Direct]);
    let ambient = read_f32x4(&frame.extra_data[&ExtraChannel::Ambient]);
    let refl = read_f32x4(&frame.extra_data[&ExtraChannel::Reflection]);
    let emis = read_f32x4(&frame.extra_data[&ExtraChannel::Emissive]);
    let local_dir = read_f32x4(&frame.extra_data[&ExtraChannel::LocalDirect]);
    let shadow_mask = read_f32x4(&frame.extra_data[&ExtraChannel::ShadowMask]);

    // Verify zero NaN/Inf across all buffers.
    for buf in [
        &hdr,
        &direct,
        &ambient,
        &refl,
        &emis,
        &local_dir,
        &shadow_mask,
    ] {
        ensure!(
            buf.iter().all(|p| p.iter().all(|c| c.is_finite())),
            "non-finite pixel in M25 output"
        );
    }

    // Reconstruct world position from pixel ray & exact linear depth, compare against CPU f64 reference.
    let frustum = cam
        .prepare(h, view.lod_pixels)
        .map_err(anyhow::Error::msg)?;
    let ray_vec = |row: [f32; 4]| {
        let l2 = row[0] * row[0] + row[1] * row[1] + row[2] * row[2];
        DVec3::new(
            f64::from(row[0] / l2),
            f64::from(row[1] / l2),
            f64::from(row[2] / l2),
        )
    };
    let right_ray = ray_vec(frustum.rows[0]);
    let up_ray = ray_vec(frustum.rows[1]);
    let fwd = DVec3::new(
        f64::from(frustum.planes[4][0]),
        f64::from(frustum.planes[4][1]),
        f64::from(frustum.planes[4][2]),
    );

    let mut checked_floor_px = 0usize;
    let mut max_rel_err = 0.0_f64;
    let mut max_sum_err = 0.0_f64;
    let mut max_local_luma = 0.0_f64;

    for y in (4..h - 4).step_by(2) {
        for x in (4..w - 4).step_by(2) {
            let idx = (y * w + x) as usize;
            if ids[idx] == 0 {
                continue;
            }
            // Check exact M20 + M25 energy decomposition on every covered pixel.
            for c in 0..3 {
                let hv = f64::from(hdr[idx][c]);
                let sv = f64::from(direct[idx][c])
                    + f64::from(ambient[idx][c])
                    + f64::from(refl[idx][c])
                    + f64::from(emis[idx][c]);
                let err = (hv - sv).abs();
                let tol = 1e-4_f64.max(0.005 * hv.abs().max(sv.abs()));
                max_sum_err = max_sum_err.max(err);
                ensure!(
                    err <= tol,
                    "M20/M25 sum mismatch at ({x},{y}) ch {c}: hdr={hv} sum={sv} err={err}"
                );
            }

            // Reconstruct ray intersection with top face y = 0.0 (avoiding side edges of slab).
            let ndc_x = 2.0 * (x as f64 + 0.5) / (w as f64) - 1.0;
            let ndc_y = 1.0 - 2.0 * (y as f64 + 0.5) / (h as f64);
            let dir_unnorm = fwd + right_ray.scale(ndc_x) + up_ray.scale(ndc_y);
            let lin_z = f64::from(frustum.linear_depth(depth[idx]));
            let world_p = cam.position + dir_unnorm.scale(lin_z);
            if world_p.y.abs() > 0.02 || world_p.x.abs() > 9.2 || world_p.z.abs() > 9.2 {
                continue;
            }

            let view_dir = (cam.position - world_p).normalize();
            let expected = cpu_eval_local_lights_f64(
                DVec3::new(world_p.x, 0.0, world_p.z),
                DVec3::UNIT_Y,
                view_dir,
                [
                    f64::from(base_rgb[0]),
                    f64::from(base_rgb[1]),
                    f64::from(base_rgb[2]),
                ],
                f64::from(metallic),
                f64::from(roughness),
                &lights,
            );
            let luma = 0.2126 * expected[0] + 0.7152 * expected[1] + 0.0722 * expected[2];
            max_local_luma = max_local_luma.max(luma);
            checked_floor_px += 1;

            for c in 0..3 {
                let got = f64::from(local_dir[idx][c]);
                let exp = expected[c];
                let abs_err = (got - exp).abs();
                let mag = got.abs().max(exp.abs());
                if mag > 0.01 {
                    let rel = abs_err / mag;
                    max_rel_err = max_rel_err.max(rel);
                    ensure!(
                        rel <= 0.005,
                        "M25 local_direct rel err {rel:.5} > 0.5% at ({x},{y}) ch {c}: got={got:.6} exp={exp:.6}"
                    );
                } else {
                    ensure!(
                        abs_err <= 1e-4,
                        "M25 near-black err {abs_err:.6} > 1e-4 at ({x},{y}) ch {c}: got={got:.6} exp={exp:.6}"
                    );
                }
            }
        }
    }
    ensure!(
        checked_floor_px > 2000 && max_local_luma > 0.5,
        "insufficient floor coverage ({checked_floor_px}) or dim lights ({max_local_luma})"
    );
    eprintln!(
        "M25 perspective 16-light parity: checked={checked_floor_px} px, max_rel_err={:.4}%, max_sum_err={max_sum_err:.2e}, light_cull={:.3} ms",
        max_rel_err * 100.0,
        frame.telemetry.passes["light_cull"]
    );

    // Confirm local_lights_enabled = false produces exact 0 local_direct and skips light_cull pass!
    let mut off_view = view.clone();
    off_view.local_lights_enabled = false;
    let off_frame = renderer.capture(&off_view)?;
    off_frame.verify()?;
    ensure!(
        !off_frame.telemetry.passes.contains_key("light_cull"),
        "light_cull pass must be skipped when local_lights_enabled=false"
    );
    let off_local = read_f32x4(&off_frame.extra_data[&ExtraChannel::LocalDirect]);
    let max_off_local = off_local
        .iter()
        .flat_map(|p| p[..3].iter().copied())
        .fold(0.0_f32, f32::max);
    ensure!(
        max_off_local == 0.0,
        "expected exact 0 local_direct when disabled, got {max_off_local}"
    );

    // Also verify Orthographic camera linear Z clustering matches CPU f64 reference <= 0.5%.
    let mut ortho_cam = OrthoCamera::top_down(0.0, 12.0, 0.0, 14.0, 14.0, 0.5, 30.0);
    ortho_cam.forward = Vec3::new(0.0, -1.0, 0.0);
    ortho_cam.up = Vec3::new(0.0, 0.0, -1.0);
    let mut ortho_view = View::new(256, 256, ortho_cam);
    ortho_view.channels = [Ch::Rgb, Ch::EntityId].into();
    ortho_view.extra_channels = [ExtraChannel::LocalDirect].into();
    ortho_view.environment = false;
    ortho_view.local_lights_enabled = true;
    ortho_view.local_lights = lights.clone();
    let ortho_frame = renderer.capture(&ortho_view)?;
    ortho_frame.verify()?;
    let ortho_local = read_f32x4(&ortho_frame.extra_data[&ExtraChannel::LocalDirect]);
    let center_idx = (128 * 256 + 128) as usize;
    let expected_center = cpu_eval_local_lights_f64(
        DVec3::ZERO,
        DVec3::UNIT_Y,
        DVec3::UNIT_Y,
        [
            f64::from(base_rgb[0]),
            f64::from(base_rgb[1]),
            f64::from(base_rgb[2]),
        ],
        f64::from(metallic),
        f64::from(roughness),
        &lights,
    );
    for c in 0..3 {
        let got = f64::from(ortho_local[center_idx][c]);
        let exp = expected_center[c];
        let rel = (got - exp).abs() / exp.max(1e-4);
        ensure!(
            rel <= 0.005,
            "M25 ortho local_direct mismatch ch {c}: got={got:.6} exp={exp:.6} rel={rel:.5}"
        );
    }

    ensure!(
        renderer.messages().is_empty(),
        "DX12 messages: {:?}",
        renderer.messages()
    );
    Ok(())
}

#[test]
fn v05_m26_csm_snap_soft_shadows_cutout_and_local_shadows() -> Result<()> {
    let Some(adapter) = find_hardware_adapter()? else {
        eprintln!("Skipping v05_m26 hardware test: no SM 6.6 + DXR 1.1 adapter");
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    let asset_dir = tmp.path().join("assets");
    let floor_gltf = write_box_gltf(&asset_dir, "floor", [0.7, 0.7, 0.7, 1.0], 0.0, 0.8)?;
    let occluder_gltf = write_box_gltf(&asset_dir, "occ", [0.4, 0.4, 0.4, 1.0], 0.0, 0.8)?;

    // Scene with ground floor (top at y=0), low ground-contact bar (y=0..0.35 at x=-3.5),
    // and high suspended bar (y=4.8..5.15 at x=+3.5). Sun at az=90 (from +Z), el=45 deg casts
    // shadows toward -Z onto the floor along x=-3.5 (contact) and x=+3.5 (high penumbra).
    let (_, build_dir) = stage_world_scaled(
        tmp.path().join("penumbra").as_path(),
        &[
            (
                "floor",
                floor_gltf.clone(),
                [0.0, -0.5, 0.0],
                [18.0, 0.5, 18.0],
            ),
            (
                "bar_low",
                occluder_gltf.clone(),
                [-3.5, 0.175, 1.0],
                [1.2, 0.175, 0.45],
            ),
            (
                "bar_high",
                occluder_gltf.clone(),
                [3.5, 5.0, 6.0],
                [1.2, 0.175, 0.45],
            ),
        ],
        [90.0, 45.0],
    )?;
    let (mut renderer, _) = open_renderer(&build_dir, &adapter)?;

    // 1. CSM 3-axis snap stability across sub-texel camera shifts (along X, Y, Z).
    let mut prev_mean_vis: Option<f64> = None;
    let mut max_vis_delta = 0.0_f64;
    for step_idx in 0..8 {
        let shift = (step_idx as f64) * 0.008; // sub-texel (step0 = 0.03125 m)
        let cam = Camera::look_at(
            DVec3::new(-3.5 + shift, 5.5 + shift * 0.5, -6.5 + shift),
            DVec3::new(-3.5 + shift, 0.0, 0.5 + shift),
            40.0,
            1.0,
        );
        let mut v = View::new(256, 256, cam);
        v.channels = [Ch::Rgb].into();
        v.extra_channels = [ExtraChannel::ShadowMask].into();
        v.shadows = true;
        v.soft_shadows = false;
        v.environment = false;
        v.sun = Some([90.0, 45.0]);
        let f = renderer.capture(&v)?;
        f.verify()?;
        let mask = read_f32x4(&f.extra_data[&ExtraChannel::ShadowMask]);
        let mean_vis = mask.iter().map(|p| f64::from(p[0])).sum::<f64>() / (mask.len() as f64);
        if let Some(prev) = prev_mean_vis {
            max_vis_delta = max_vis_delta.max((mean_vis - prev).abs());
        }
        prev_mean_vis = Some(mean_vis);
    }
    ensure!(
        max_vis_delta < 0.015,
        "CSM 3-axis sub-texel pan jitter too high: {max_vis_delta:.5}"
    );
    eprintln!("M26 CSM 3-axis snap stability: max frame-to-frame vis delta = {max_vis_delta:.5}");

    // 2. Contact hardening on BOTH Raster CSM+PCSS and Inline DXR 1.1 Soft Sun!
    // Top-down ortho view over the floor where both bars cast shadows around z = 1.0:
    //   bar_low  center (-3.5, 0.175, 1.0) -> shadow lands around (-3.5, 0, ~0.825)
    //   bar_high center (+3.5, 5.0,   6.0) -> shadow lands around (+3.5, 0, ~1.0)
    let mut ortho = OrthoCamera::top_down(0.0, 14.0, 1.0, 12.0, 12.0, 0.5, 25.0);
    ortho.forward = Vec3::new(0.0, -1.0, 0.0);
    ortho.up = Vec3::new(0.0, 0.0, -1.0);
    let w = 512u32;
    let h = 512u32;

    let measure_penumbra_rows = |mask: &[[f32; 4]], x_world: f64| -> (f64, usize) {
        // Map world X in [-6, 6] to pixel column in [0, 512).
        let cx = (((x_world + 6.0) / 12.0) * (w as f64)).round() as u32;
        let mut total_penumbra = 0usize;
        let mut cols = 0usize;
        for dx in -6i32..=6i32 {
            let x = (cx as i32 + dx).clamp(0, (w - 1) as i32) as u32;
            let mut pen_px = 0usize;
            for y in 0..h {
                let r = mask[(y * w + x) as usize][0];
                if r > 0.08 && r < 0.92 {
                    pen_px += 1;
                }
            }
            total_penumbra += pen_px;
            cols += 1;
        }
        (total_penumbra as f64 / cols as f64, total_penumbra)
    };

    for (label, use_dxr) in [("Raster PCSS", false), ("Inline DXR 1.1 Soft Sun", true)] {
        let mut v = View::new(w, h, ortho);
        v.channels = [Ch::Rgb, Ch::EntityId].into();
        v.extra_channels = [ExtraChannel::ShadowMask].into();
        v.environment = false;
        v.shadows = !use_dxr;
        v.dxr = use_dxr;
        v.soft_shadows = true;
        v.sun_angular_radius_deg = 1.5;
        v.sun = Some([90.0, 45.0]);

        let frame = renderer.capture(&v)?;
        frame.verify()?;
        let mask = read_f32x4(&frame.extra_data[&ExtraChannel::ShadowMask]);
        let (low_pen, _) = measure_penumbra_rows(&mask, -3.5);
        let (high_pen, _) = measure_penumbra_rows(&mask, 3.5);
        ensure!(
            low_pen > 0.0 && high_pen >= 2.0 * low_pen,
            "{label} failed contact hardening: high_pen={high_pen:.2} px vs low_pen={low_pen:.2} px (need >= 2x)"
        );
        eprintln!(
            "M26 {label} contact hardening: contact={low_pen:.2} px, elevated={high_pen:.2} px (ratio={:.2}x)",
            high_pen / low_pen
        );
    }
    ensure!(
        renderer.messages().is_empty(),
        "DX12 messages: {:?}",
        renderer.messages()
    );

    // 3. Cutout fence (alphaMode == MASK) transparency under soft sun & local shadow.
    let mat_dir = repo_root().join("artifacts/v04/assets/materials/emissive_and_mask");
    let fence = mat_dir.join("cutout_fence.gltf");
    let backdrop = mat_dir.join("cutout_backdrop.gltf");
    if fence.is_file() && backdrop.is_file() {
        let (_, mask_build) = stage_world_scaled(
            tmp.path().join("cutout").as_path(),
            &[
                ("cutout_fence", fence, [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
                (
                    "cutout_backdrop",
                    backdrop,
                    [0.0, 0.0, 0.0],
                    [1.0, 1.0, 1.0],
                ),
            ],
            [90.0, 15.0],
        )?;
        let (mut m_ren, _) = open_renderer(&mask_build, &adapter)?;
        let cam = Camera::look_at(
            DVec3::new(0.0, 1.0, 3.2),
            DVec3::new(0.0, 1.0, 0.0),
            42.0,
            1.0,
        );
        let spot_front = LocalLightSpec {
            light_id: "fence_spot".into(),
            kind: LightKind::Spot,
            position: DVec3::new(0.0, 1.3, 2.6),
            home_chunk: ChunkCoord::new(0, 0),
            color: [1.0, 0.95, 0.85],
            intensity: 120.0,
            range: 12.0,
            direction: Some([0.0, -0.1, -1.0]),
            inner_cone_deg: Some(25.0),
            outer_cone_deg: Some(50.0),
            cast_shadows: true,
            shadow_bias: 0.002,
            source_radius: 0.02,
            enabled: true,
            fixture_entity: None,
        };
        let mut mv = View::new(256, 256, cam);
        mv.channels = [Ch::Rgb, Ch::EntityId].into();
        mv.extra_channels = [ExtraChannel::ShadowMask, ExtraChannel::LocalDirect].into();
        mv.environment = false;
        mv.dxr = true;
        mv.soft_shadows = true;
        mv.local_shadows = true;
        mv.sun_angular_radius_deg = 0.5;
        mv.sun = Some([90.0, 15.0]);
        mv.local_lights = vec![spot_front];
        let mf = m_ren.capture(&mv)?;
        mf.verify()?;
        let ids = mf.ids()?;
        let mask = read_f32x4(&mf.extra_data[&ExtraChannel::ShadowMask]);
        let backdrop_id = mf
            .mapping
            .iter()
            .find(|(_, name)| name.as_str() == "cutout_backdrop")
            .map(|(&id, _)| id)
            .expect("backdrop short_id");
        let (mut sun_lit, mut sun_sh, mut loc_lit, mut loc_sh) = (0usize, 0usize, 0usize, 0usize);
        for (idx, &id) in ids.iter().enumerate() {
            if id != backdrop_id {
                continue;
            }
            if mask[idx][0] > 0.75 {
                sun_lit += 1;
            } else if mask[idx][0] < 0.25 {
                sun_sh += 1;
            }
            if mask[idx][2] >= 1.0 {
                if mask[idx][1] > 0.75 {
                    loc_lit += 1;
                } else if mask[idx][1] < 0.25 {
                    loc_sh += 1;
                }
            }
        }
        ensure!(
            sun_lit > 100 && sun_sh > 100,
            "cutout fence DXR soft sun shadow did not transmit/block properly: lit={sun_lit}, sh={sun_sh}"
        );
        ensure!(
            loc_lit > 100 && loc_sh > 100,
            "cutout fence DXR local shadow did not transmit/block properly: lit={loc_lit}, sh={loc_sh}"
        );
        ensure!(m_ren.messages().is_empty());
        eprintln!(
            "M26 cutout alpha-MASK DXR soft sun (lit={sun_lit}, sh={sun_sh}) & local shadow (lit={loc_lit}, sh={loc_sh}) PASS"
        );
    }

    // 4. Non-DXR 4x4 Spot Shadow Atlas + honest point-light fallback reporting.
    let (_, local_build) = stage_world_scaled(
        tmp.path().join("local_shadow").as_path(),
        &[
            ("floor", floor_gltf, [0.0, -0.5, 0.0], [12.0, 0.5, 12.0]),
            ("wall", occluder_gltf, [0.0, 1.5, 0.0], [0.25, 1.5, 3.0]),
        ],
        [45.0, -30.0],
    )?;
    let (mut l_ren, _) = open_renderer(&local_build, &adapter)?;

    let spot_left = LocalLightSpec {
        light_id: "spot_left".into(),
        kind: LightKind::Spot,
        position: DVec3::new(-4.0, 2.2, 0.0),
        home_chunk: ChunkCoord::new(0, 0),
        color: [1.0, 0.9, 0.7],
        intensity: 300.0,
        range: 16.0,
        direction: Some([0.92, -0.39, 0.0]),
        inner_cone_deg: Some(30.0),
        outer_cone_deg: Some(55.0),
        cast_shadows: true,
        shadow_bias: 0.004,
        source_radius: 0.08,
        enabled: true,
        fixture_entity: None,
    };
    let point_helper = LocalLightSpec {
        light_id: "point_shadow".into(),
        kind: LightKind::Point,
        position: DVec3::new(-4.0, 2.2, 1.0),
        home_chunk: ChunkCoord::new(0, 0),
        color: [0.3, 0.5, 1.0],
        intensity: 10.0,
        range: 12.0,
        direction: None,
        inner_cone_deg: None,
        outer_cone_deg: None,
        cast_shadows: true,
        shadow_bias: 0.004,
        source_radius: 0.08,
        enabled: true,
        fixture_entity: None,
    };

    let mut top_cam = OrthoCamera::top_down(0.0, 12.0, 0.0, 12.0, 12.0, 0.5, 25.0);
    top_cam.forward = Vec3::new(0.0, -1.0, 0.0);
    top_cam.up = Vec3::new(0.0, 0.0, -1.0);

    // Non-DXR mode with BOTH shadow spot + shadow point -> must report honest fallback!
    let mut non_dxr = View::new(256, 256, top_cam);
    non_dxr.channels = [Ch::Rgb, Ch::EntityId].into();
    non_dxr.extra_channels = [ExtraChannel::LocalDirect, ExtraChannel::ShadowMask].into();
    non_dxr.environment = false;
    non_dxr.dxr = false;
    non_dxr.local_shadows = true;
    non_dxr.local_lights = vec![spot_left.clone(), point_helper.clone()];

    let path_non_dxr = l_ren.render_path(&non_dxr);
    ensure!(
        path_non_dxr.fallback.contains(
            &"DXR 1.1 unavailable: point-light shadows skipped (spot lights use 4x4 2048x2048 shadow atlas)"
        ),
        "expected honest point-light fallback message, got {:?}",
        path_non_dxr.fallback
    );

    let spot_frame = l_ren.capture(&non_dxr)?;
    spot_frame.verify()?;
    ensure!(
        spot_frame
            .telemetry
            .passes
            .contains_key("local_shadow_reset")
            && spot_frame
                .telemetry
                .passes
                .contains_key("local_shadow_cull")
            && spot_frame
                .telemetry
                .passes
                .contains_key("local_shadow_depth"),
        "expected non-DXR spot shadow atlas passes, got {:?}",
        spot_frame.telemetry.passes.keys().collect::<Vec<_>>()
    );
    let sm = read_f32x4(&spot_frame.extra_data[&ExtraChannel::ShadowMask]);
    // Sample floor on lit side (x = -2.0 -> px 85, y = 128) vs occluded side behind wall (x = +2.0 -> px 170, y = 128).
    let lit_vis = sm[(128 * 256 + 85) as usize][1];
    let occ_vis = sm[(128 * 256 + 170) as usize][1];
    ensure!(
        lit_vis > 0.85 && occ_vis < 0.15,
        "non-DXR spot shadow atlas did not occlude behind wall: lit={lit_vis:.3}, occ={occ_vis:.3}"
    );
    eprintln!(
        "M26 non-DXR 4x4 spot shadow atlas: lit_vis={lit_vis:.3}, occ_vis={occ_vis:.3}, fallback={:?}",
        path_non_dxr.fallback
    );

    // DXR mode with both spot + point -> zero fallback, both occluded behind wall!
    let mut dxr_local = non_dxr.clone();
    dxr_local.dxr = true;
    let path_dxr = l_ren.render_path(&dxr_local);
    ensure!(
        path_dxr.dxr && path_dxr.fallback.is_empty(),
        "unexpected DXR fallback: {:?}",
        path_dxr.fallback
    );
    let dxr_frame = l_ren.capture(&dxr_local)?;
    dxr_frame.verify()?;
    let dxr_sm = read_f32x4(&dxr_frame.extra_data[&ExtraChannel::ShadowMask]);
    let dxr_lit = dxr_sm[(128 * 256 + 85) as usize][1];
    let dxr_occ = dxr_sm[(128 * 256 + 170) as usize][1];
    ensure!(
        dxr_lit > 0.85 && dxr_occ < 0.15,
        "DXR local shadow failed behind wall: lit={dxr_lit:.3}, occ={dxr_occ:.3}"
    );
    ensure!(
        l_ren.messages().is_empty(),
        "DX12 messages: {:?}",
        l_ren.messages()
    );
    Ok(())
}

#[test]
fn v05_m27_split_sum_ibl_white_furnace_and_live_exr() -> Result<()> {
    let Some(adapter) = find_hardware_adapter()? else {
        eprintln!("Skipping v05_m27 hardware test: no SM 6.6 + DXR 1.1 adapter");
        return Ok(());
    };
    let tmp = tempfile::tempdir()?;
    let asset_dir = tmp.path().join("spheres");
    let rough_grid = [0.05_f32, 0.25, 0.50, 0.75, 1.00];
    let metal_grid = [0.0_f32, 1.0];

    let mut entities: Vec<(String, PathBuf, [f64; 3], [f64; 3])> = Vec::new();
    for (row, &m) in metal_grid.iter().enumerate() {
        for (col, &r) in rough_grid.iter().enumerate() {
            let id = format!("sphere_m{}_r{}", row, col);
            let gltf = write_uv_sphere_gltf(&asset_dir, &id, [1.0, 1.0, 1.0, 1.0], m, r)?;
            let x = (col as f64 - 2.0) * 2.6;
            let y = if row == 0 { -1.4 } else { 1.4 };
            entities.push((id, gltf, [x, y, 0.0], [1.0, 1.0, 1.0]));
        }
    }
    let entity_refs: Vec<(&str, PathBuf, [f64; 3], [f64; 3])> = entities
        .iter()
        .map(|(id, p, pos, he)| (id.as_str(), p.clone(), *pos, *he))
        .collect();
    let (_, build_dir) = stage_world_scaled(tmp.path(), &entity_refs, [0.0, -45.0])?;
    let (mut renderer, _) = open_renderer(&build_dir, &adapter)?;

    let white_hdr = tmp.path().join("white_furnace.hdr");
    write_uniform_white_hdr(&white_hdr, 128, 64)?;

    let w = 640u32;
    let h = 320u32;
    let cam = Camera::look_at(
        DVec3::new(0.0, 0.0, 10.5),
        DVec3::new(0.0, 0.0, 0.0),
        38.0,
        w as f32 / h as f32,
    );

    let mut wf_view = View::new(w, h, cam);
    wf_view.channels = [Ch::Rgb, Ch::EntityId, Ch::Normal].into();
    wf_view.extra_channels = [
        ExtraChannel::Hdr,
        ExtraChannel::Direct,
        ExtraChannel::Ambient,
        ExtraChannel::Reflection,
        ExtraChannel::Emissive,
    ]
    .into();
    wf_view.hdri_path = Some(white_hdr.clone());
    wf_view.ibl_mode = IblMode::SplitSum;
    wf_view.environment = true;
    wf_view.sun = Some([0.0, -45.0]); // Sun strictly below horizon -> zero direct sun.

    let wf = renderer.capture(&wf_view)?;
    wf.verify()?;
    let ids = wf.ids()?;
    let normals = read_f32x4(&wf.data[&Ch::Normal]);
    let hdr = read_f32x4(&wf.extra_data[&ExtraChannel::Hdr]);
    let direct = read_f32x4(&wf.extra_data[&ExtraChannel::Direct]);
    let ambient = read_f32x4(&wf.extra_data[&ExtraChannel::Ambient]);
    let refl = read_f32x4(&wf.extra_data[&ExtraChannel::Reflection]);
    let emis = read_f32x4(&wf.extra_data[&ExtraChannel::Emissive]);

    let mut worst_furnace_err = 0.0_f64;
    for (id_name, _, _, _) in &entities {
        let short_id = wf
            .mapping
            .iter()
            .find(|(_, name)| *name == id_name)
            .map(|(&sid, _)| sid)
            .expect("sphere short_id");
        let mut count = 0usize;
        let mut sphere_max_err = 0.0_f64;
        for idx in 0..(w * h) as usize {
            if ids[idx] != short_id {
                continue;
            }
            // Skip extreme silhouette grazing pixels (NdotV < 0.25) where vertex interpolation bends normal.
            if normals[idx][2] < 0.25 {
                continue;
            }
            count += 1;
            for c in 0..3 {
                let amb = f64::from(ambient[idx][c]);
                let rf = f64::from(refl[idx][c]);
                let tot = amb + rf;
                let err = (tot - 1.0).abs();
                sphere_max_err = sphere_max_err.max(err);
                worst_furnace_err = worst_furnace_err.max(err);
                // Confirm energy sum hdr == direct + ambient + reflection + emissive
                let hv = f64::from(hdr[idx][c]);
                let sv = f64::from(direct[idx][c]) + amb + rf + f64::from(emis[idx][c]);
                ensure!(
                    (hv - sv).abs() <= 0.005,
                    "M27 energy sum mismatch on {id_name}: hdr={hv} sum={sv}"
                );
            }
        }
        ensure!(
            count > 100,
            "insufficient front-facing samples on {id_name}: {count}"
        );
        ensure!(
            sphere_max_err <= 0.02,
            "White Furnace failed on {id_name}: count={count}, max_err={sphere_max_err:.4} > 0.02"
        );
    }
    eprintln!(
        "M27 Rendered PBR Sphere White Furnace (10 spheres, m={{0,1}}, r={{0.05..1.0}}): worst_err={:.3}% (<= 2.0%)",
        worst_furnace_err * 100.0
    );

    // Verify IblMode::Legacy toggles cleanly vs SplitSum.
    let mut legacy_view = wf_view.clone();
    legacy_view.ibl_mode = IblMode::Legacy;
    let lf = renderer.capture(&legacy_view)?;
    lf.verify()?;
    ensure!(
        lf.data[&Ch::Rgb] != wf.data[&Ch::Rgb],
        "IblMode::Legacy produced identical RGB to SplitSum"
    );

    // Live rendering with real 4K PIZ OpenEXR environment map!
    let exr_path =
        repo_root().join("artifacts/v04/assets/downloaded/hdri/urban_courtyard_02_4k.exr");
    ensure!(
        exr_path.is_file(),
        "missing offline 4K EXR asset {}",
        exr_path.display()
    );
    let mut exr_view = wf_view.clone();
    exr_view.hdri_path = Some(exr_path);
    exr_view.ibl_mode = IblMode::SplitSum;
    exr_view.environment = true;
    let ef = renderer.capture(&exr_view)?;
    ef.verify()?;
    let ef_hdr = read_f32x4(&ef.extra_data[&ExtraChannel::Hdr]);
    let ef_amb = read_f32x4(&ef.extra_data[&ExtraChannel::Ambient]);
    let ef_refl = read_f32x4(&ef.extra_data[&ExtraChannel::Reflection]);
    let ef_ids = ef.ids()?;
    ensure!(
        ef_hdr.iter().all(|p| p.iter().all(|c| c.is_finite()))
            && ef_amb.iter().all(|p| p.iter().all(|c| c.is_finite()))
            && ef_refl.iter().all(|p| p.iter().all(|c| c.is_finite())),
        "non-finite values rendering urban_courtyard_02_4k.exr"
    );
    let sky_peak = ef_ids
        .iter()
        .enumerate()
        .filter(|(_, &id)| id == 0)
        .map(|(i, _)| ef_hdr[i][0].max(ef_hdr[i][1]).max(ef_hdr[i][2]))
        .fold(0.0_f32, f32::max);
    let refl_peak = ef_ids
        .iter()
        .enumerate()
        .filter(|(_, &id)| id != 0)
        .map(|(i, _)| ef_refl[i][0].max(ef_refl[i][1]).max(ef_refl[i][2]))
        .fold(0.0_f32, f32::max);
    ensure!(
        sky_peak > 0.1 && refl_peak > 1.0,
        "EXR render too dark: sky_peak={sky_peak}, refl_peak={refl_peak}"
    );
    eprintln!(
        "M27 Live 4K PIZ EXR (urban_courtyard_02_4k.exr) Split-Sum render: sky_peak={sky_peak:.2}, refl_peak={refl_peak:.2}"
    );

    ensure!(
        renderer.messages().is_empty(),
        "DX12 messages: {:?}",
        renderer.messages()
    );
    Ok(())
}
