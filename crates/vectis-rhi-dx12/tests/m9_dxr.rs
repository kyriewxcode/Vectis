#![cfg(windows)]

use vectis_math::{Aabb64, DVec3, OrthoCamera, Vec3};
use vectis_protocol::{AdapterSelection, DiagnosticChannel as Ch, WorldBuildRequest};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{FrameResult, Renderer, View};

fn center(frame: &FrameResult) -> [u8; 3] {
    let offset = 4 * (64 * 128 + 64);
    frame.data[&Ch::Rgb][offset..offset + 3].try_into().unwrap()
}

#[test]
fn m9_offscreen_reflection_shadow_and_retirement() -> anyhow::Result<()> {
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let adapters = vectis_rhi_dx12::enumerate_adapters(true, Some(&dxc), true)?;
    let Some(adapter) = adapters.iter().find(|a| {
        !a.is_software
            && a.capabilities.as_ref().is_some_and(|c| {
                c.supports_dxr_1_1 && c.supports_sm_6_6 && c.supports_binding_tier_3
            })
    }) else {
        eprintln!("M9 hardware coverage unavailable: no DXR 1.1 adapter");
        return Ok(());
    };
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("world");
    let dir = root.join("cache");
    vectis_city::generate(&root, 256).map_err(anyhow::Error::msg)?;
    for file in ["landmark.gltf", "landmark_far.gltf"] {
        let path = root.join("assets").join(file);
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let pbr = &mut doc["materials"][0]["pbrMetallicRoughness"];
        pbr["roughnessFactor"] = 0.12.into();
        pbr["metallicFactor"] = 0.45.into();
        std::fs::write(path, serde_json::to_vec(&doc)?)?;
    }
    vectis_baker::build_world(&WorldBuildRequest {
        world_file: root.join("world.vworld"),
        build_dir: dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })?;
    let world = vectis_world::load_world_manifest(&dir, None)?;
    let lib = Library::open(&dir, &world)?;
    let mut renderer = Renderer::new(
        lib,
        &AdapterSelection::Luid { luid: adapter.luid },
        true,
        true,
        64 << 20,
    )?;
    let make = |id: &str, position: DVec3, half: DVec3| {
        let cell = world.entity_chunk_index[id];
        let chunk = vectis_world::load_baked_chunk(&dir, &world, cell)
            .unwrap()
            .unwrap();
        let mut e = chunk
            .instances
            .iter()
            .map(|i| i.to_snapshot_record())
            .find(|e| e.entity_id == id)
            .unwrap();
        e.position = position;
        e.half_extents = half;
        e.aabb = Aabb64::from_center_half_extents(position, half);
        e
    };
    let mirror = make("city_A", DVec3::new(252., 6., 128.), DVec3::new(6., 6., 1.));
    let mut behind = make("city_B", DVec3::new(252., 6., 93.), DVec3::new(5., 5., 1.));
    let cells = [mirror.home_chunk, behind.home_chunk];
    let mut cam = OrthoCamera::top_down(252., 6., 100., 16., 16., 0.1, 50.);
    cam.forward = Vec3::new(0., 0., 1.);
    cam.up = Vec3::new(0., 1., 0.);
    let mut view = View::new(128, 128, cam).all();
    view.sun = Some([0., 0.]);
    renderer.update(std::slice::from_ref(&mirror), &cells, &Sources::default())?;
    let raster = renderer.capture(&view)?;
    assert!(raster.telemetry.dxr.is_none());
    assert_eq!(renderer.dxr_bytes(), 0);
    view.dxr = true;
    assert!(renderer.render_path(&view).dxr);
    let first = renderer.capture(&view)?;
    first.verify()?;
    let stats = first.telemetry.dxr.expect("missing DXR build");
    assert!(stats.rebuilt && stats.scratch_bytes > 0 && stats.instance_bytes > 0);
    assert!(stats.record_ms >= 0. && stats.record_ms.is_finite());
    assert_eq!(renderer.dxr_bytes(), stats.acceleration_bytes);
    assert_eq!((stats.instances, stats.meshes), (1, 1));
    assert_eq!(first.mapping[&first.ids()?[64 * 128 + 64]], "city_A");
    for (ch, data) in &first.data {
        if *ch != Ch::Rgb {
            assert_eq!(data, &raster.data[ch], "{ch:?} affected by lighting");
        }
    }
    let mut repeat = view.clone();
    repeat.camera.position.z += 1.;
    let second = renderer.capture(&repeat)?;
    assert!(!second.telemetry.dxr.unwrap().rebuilt);

    // The secondary object is behind the camera. It cannot affect the
    // primary raster, and a horizontal sun cannot light either facing wall.
    let mut reflection = |tint| -> anyhow::Result<[u8; 3]> {
        behind.color = tint;
        renderer.update(
            &[mirror.clone(), behind.clone()],
            &cells,
            &Sources::default(),
        )?;
        let f = renderer.capture(&view)?;
        f.verify()?;
        assert_eq!(f.telemetry.visible, 1);
        assert_eq!(f.ids()?, first.ids()?);
        let d = f.telemetry.dxr.unwrap();
        assert!(d.rebuilt);
        assert_eq!((d.instances, d.meshes), (2, 1));
        Ok(center(&f))
    };
    let red = reflection([1., 0., 0.])?;
    let blue = reflection([0., 0., 1.])?;
    assert!(
        red[0] > blue[0] && red[2] < blue[2],
        "red={red:?} blue={blue:?}"
    );

    // Move the occluder outside the reflected center ray, but onto a ray
    // aimed at the sun. Compare with exactly the same view after eviction.
    let shade = make("city_B", DVec3::new(262., 6., 93.), DVec3::new(3., 5., 1.));
    view.sun = Some([286., 3.]);
    renderer.update(&[mirror.clone(), shade], &cells, &Sources::default())?;
    let shadow = renderer.capture(&view)?;
    renderer.update(std::slice::from_ref(&mirror), &cells, &Sources::default())?;
    let lit = renderer.capture(&view)?;
    assert_eq!(shadow.ids()?, lit.ids()?);
    let energy = |f: &FrameResult| center(f).into_iter().map(u32::from).sum::<u32>();
    assert!(
        energy(&lit) > energy(&shadow) + 8,
        "lit={:?} shadow={:?}",
        center(&lit),
        center(&shadow)
    );

    let hold = renderer.hold()?;
    let fence = renderer.submit(88, &view)?;
    let before = renderer.dxr_bytes();
    renderer.update(&[], &[], &Sources::default())?;
    assert!(renderer.completed() < fence && before > 0);
    assert_eq!(renderer.dxr_bytes(), before);
    hold.release()?;
    renderer.drain()?;
    assert_eq!(renderer.dxr_bytes(), 0);
    let empty = renderer.capture(&view)?;
    assert_eq!(empty.telemetry.dxr.unwrap().instances, 0);
    assert!(empty.ids()?.iter().all(|&id| id == 0));

    // All three queued frames need their own TLAS, scratch and instance data
    // until their fences signal, while sharing the immutable cached static BLAS
    // when geometry uploads do not change. The next batch reuses all pooled
    // allocations without increasing the live byte count.
    view.sun = Some([0., 0.]);
    let blas_before_batches = renderer.dxr_blas_rebuilds();
    let tlas_before_batches = renderer.dxr_tlas_rebuilds();
    let mut first_bytes = 0;
    let mut peak = 0;
    for batch in 0_u64..2 {
        let hold = renderer.hold()?;
        let mut last = 0;
        let mut prev_bytes = 0;
        for i in 0..3 {
            behind.color = if (i + batch).is_multiple_of(2) {
                [1., 0., 0.]
            } else {
                [0., 0., 1.]
            };
            renderer.update(
                &[mirror.clone(), behind.clone()],
                &cells,
                &Sources::default(),
            )?;
            last = renderer.submit(100 + 3 * batch + i, &view)?;
            assert!(renderer.completed() < last);
            let live = renderer.dxr_bytes();
            if batch == 0 {
                if i == 0 {
                    first_bytes = live;
                    assert!(first_bytes > 0);
                } else {
                    assert!(
                        live > prev_bytes,
                        "expected distinct in-flight TLAS/scratch/instance buffers: prev={prev_bytes} live={live}"
                    );
                }
                prev_bytes = live;
                if i == 2 {
                    peak = live;
                    assert!(
                        peak <= 3 * first_bytes,
                        "shared BLAS should not exceed 3x first frame: peak={peak} first={first_bytes}"
                    );
                }
            } else {
                assert_eq!(live, peak);
            }
        }
        hold.release()?;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while renderer.completed() < last {
            anyhow::ensure!(
                std::time::Instant::now() < deadline,
                "DXR batch fence timeout"
            );
            std::thread::yield_now();
        }
        let frames = renderer.take_ready()?;
        assert_eq!(frames.len(), 3);
        for (i, frame) in frames.iter().enumerate() {
            frame.verify()?;
            assert!(frame.telemetry.dxr.unwrap().rebuilt);
            assert_eq!(
                center(frame),
                if (i + batch as usize).is_multiple_of(2) {
                    red
                } else {
                    blue
                }
            );
            assert_eq!(frame.ids()?, first.ids()?);
        }
        assert_eq!(renderer.dxr_bytes(), peak);
    }
    assert_eq!(
        renderer.dxr_blas_rebuilds(),
        blas_before_batches + 1,
        "cached BLAS should build once and be reused across all 6 TLAS-only updates"
    );
    assert_eq!(renderer.dxr_tlas_rebuilds(), tlas_before_batches + 6);
    renderer.drain()?;
    assert!(renderer.dxr_bytes() > 0 && renderer.dxr_bytes() < peak);
    view.dxr = false;
    renderer.capture(&view)?;
    assert_eq!(renderer.dxr_bytes(), 0);
    if adapter.capabilities.as_ref().unwrap().supports_mesh_shaders {
        // Exercise both GPU work submission paths with the same dawn sky,
        // direct-light shadows and prefiltered textures under GBV.
        renderer.update(&[mirror, behind], &cells, &Sources::default())?;
        view.dxr = true;
        view.physical_sky = true;
        view.shadows = true;
        view.hi_z = true;
        view.weather = vectis_protocol::Weather {
            enabled: true,
            coverage: 0.55,
            ..Default::default()
        };
        let indexed = renderer.capture(&view)?;
        view.virtual_geometry = true;
        let combined = renderer.capture(&view)?;
        combined.verify()?;
        assert!(combined.telemetry.mesh.is_some());
        assert!(combined.telemetry.dxr.is_some());
        for (ch, data) in &combined.data {
            assert!(data == &indexed.data[ch], "DXR mesh mismatch for {ch:?}");
        }
        let repeated = renderer.capture(&view)?;
        assert!(!repeated.telemetry.dxr.unwrap().rebuilt);
        assert!(repeated.data == combined.data);
    }
    let debug = renderer.messages();
    assert!(debug.is_empty(), "{debug:#?}");
    eprintln!(
        "{} GBV: reflected red={red:?} blue={blue:?}, lit={:?} shadow={:?}, {stats:?}",
        adapter.name,
        center(&lit),
        center(&shadow)
    );
    Ok(())
}
