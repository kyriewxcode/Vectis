#![cfg(windows)]

#[path = "support/live_heat.rs"]
mod live_heat;

use anyhow::Result;
use serde_json::json;
use std::{fs, path::Path, sync::Mutex};
use vectis_math::{OrthoCamera, Vec3};
use vectis_protocol::{AdapterSelection, DiagnosticChannel as Ch, WorldBuildRequest};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{ExtraChannel, Renderer, View};
use vectis_rhi_dx12::{discover_dxc, enumerate_adapters};

// Enabling GBV is process-wide. The WARP device must be dropped before
// changing the validation mode or probing hardware with the debug layer.
static DEVICE: Mutex<()> = Mutex::new(());

/// A single draw mixes an opaque face, a two-sided cutout, a discarded
/// cutout and a single-sided translucent face. A reflected glTF node
/// exercises the winding correction in the importer too.
fn make_world(dir: &Path) -> Result<()> {
    let mut bytes = Vec::new();
    let mut accessors = Vec::new();
    let mut primitives = Vec::new();
    for i in 0..4 {
        let x = i as f32 - 1.5;
        accessors.push(json!({
            "bufferView": 0, "byteOffset": bytes.len(), "componentType": 5126,
            "count": 3, "type": "VEC3",
            "min": [x - 0.45, -0.8, 0.0], "max": [x + 0.45, 0.8, 0.0]
        }));
        for p in [[x - 0.45, -0.8, 0.0], [x + 0.45, -0.8, 0.0], [x, 0.8, 0.0]] {
            bytes.extend(p.into_iter().flat_map(f32::to_le_bytes));
        }
        primitives.push(json!({"attributes":{"POSITION":i}, "material":i}));
    }
    fs::write(dir.join("faces.bin"), &bytes)?;
    fs::write(
        dir.join("faces.gltf"),
        serde_json::to_vec(&json!({
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}],
            "nodes":[{"mesh":0, "scale":[-1,1,1]}], "meshes":[{"primitives":primitives}],
            "buffers":[{"uri":"faces.bin","byteLength":bytes.len()}],
            "bufferViews":[{"buffer":0, "byteLength":bytes.len()}],
            "accessors":accessors,
            "materials":[
                {},
                {"doubleSided":true,"alphaMode":"MASK"},
                {"doubleSided":true,"alphaMode":"MASK","pbrMetallicRoughness":{"baseColorFactor":[1,1,1,0.2]}},
                {"alphaMode":"BLEND","emissiveFactor":[1,0,0],"pbrMetallicRoughness":{"baseColorFactor":[1,0,0,0.8]}}
            ]
        }))?,
    )?;
    fs::write(
        dir.join("faces.vlayer"),
        r#"schema_version 1
entity "faces" {
    asset "faces.gltf"
    position x=128.0 y=4.0 z=128.0
    half_extents x=1.0 y=1.0 z=1.0
    color r=1.0 g=1.0 b=1.0
}
"#,
    )?;
    let world_file = dir.join("world.vworld");
    fs::write(
        &world_file,
        r#"schema_version 1
chunk_size 256.0
units "meters"
lighting {
    sun_angle azimuth=90.0 elevation=30.0
}
layers {
    layer "base" path="faces.vlayer"
}
"#,
    )?;
    vectis_baker::build_world(&WorldBuildRequest {
        world_file,
        build_dir: dir.join("build"),
        full_rebake: false,
        compile_shaders: false,
    })?;
    Ok(())
}

#[test]
fn camera_culls_single_sided_materials_before_shading_depth_and_live_heat() -> Result<()> {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    check_faces(AdapterSelection::Warp, false)
}

#[test]
fn meshlets_cull_single_sided_materials_before_shading_depth_and_live_heat() -> Result<()> {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let dxc = discover_dxc()?;
    let device = enumerate_adapters(true, Some(&dxc), true)?
        .into_iter()
        .find(|a| {
            !a.is_software
                && a.capabilities
                    .as_ref()
                    .is_some_and(|c| c.supports_mesh_shaders && c.supports_bindless_compute_probe)
        });
    let Some(device) = device else {
        eprintln!("No hardware Mesh Shader adapter available");
        return Ok(());
    };
    eprintln!("Material face tests on {}", device.name);
    check_faces(AdapterSelection::Luid { luid: device.luid }, true)
}

fn check_faces(adapter: AdapterSelection, mesh: bool) -> Result<()> {
    let tmp = tempfile::tempdir()?;
    make_world(tmp.path())?;
    let dir = tmp.path().join("build");
    let world = vectis_world::load_world_manifest(&dir, None)?;
    let mut renderer = Renderer::new(Library::open(&dir, &world)?, &adapter, true, mesh, 64 << 20)?;
    let chunk = vectis_world::load_baked_chunk(&dir, &world, world.chunks[0])?.unwrap();
    let instance = chunk.instances[0].to_snapshot_record();
    renderer.update(&[instance], &world.chunks, &Sources::default())?;
    for front in [true, false] {
        let mut cam =
            OrthoCamera::top_down(128., 4., if front { 133. } else { 123. }, 4., 2., 0.1, 20.);
        cam.forward = Vec3::new(0., 0., if front { -1. } else { 1. });
        cam.up = Vec3::new(0., 1., 0.);
        let mut view = View::new(128, 64, cam);
        view.environment = false;
        view.hi_z = true;
        view.mesh_shaders = mesh;
        view.channels = [Ch::EntityId, Ch::Rgb, Ch::Depth, Ch::OverdrawLod].into();
        let sample = |i: usize| 32 * 128 + 16 + (if front { 3 - i } else { i }) * 32;
        let expected = [front, true, false, false];
        let frame = renderer.capture(&view)?;
        frame.verify()?;
        assert_eq!(frame.telemetry.mesh.is_some(), mesh);
        if let Some(stats) = &frame.telemetry.mesh {
            // Only the opaque and BLEND triangles are single-sided.
            assert_eq!(stats.backfaces, if front { 0 } else { 2 });
        }
        let ids = frame.ids()?;
        let raw = frame.data[&Ch::OverdrawLod].as_chunks::<4>().0;
        assert_eq!([0, 1, 2, 3].map(|i| ids[sample(i)] != 0), expected);
        assert_eq!(
            [0, 1, 2, 3].map(|i| u32::from_le_bytes(raw[sample(i)])),
            [1, 1, 0, 0]
        );
        // BLEND only writes color, with an emissive red front face.
        assert_eq!(frame.data[&Ch::Rgb][sample(3) * 4] > 100, front);
        let live = live_heat::counts(&mut renderer, &view);
        assert_eq!(
            [0, 1, 2, 3].map(|i| live[sample(i)]),
            expected.map(u32::from)
        );
        view.channels = [Ch::Depth].into();
        let depth = renderer.capture(&view)?;
        assert!(frame.data[&Ch::Depth] == depth.data[&Ch::Depth]);
        // UAV diagnostics use a separate mask-depth prepass and EQUAL shading.
        view.channels = [Ch::EntityId, Ch::Depth].into();
        view.extra_channels = [ExtraChannel::LocalDirect].into();
        let diag = renderer.capture(&view)?;
        assert!(diag.ids()? == ids);
        assert!(diag.data[&Ch::Depth] == depth.data[&Ch::Depth]);
    }
    assert!(renderer.messages().is_empty(), "{:?}", renderer.messages());
    Ok(())
}
