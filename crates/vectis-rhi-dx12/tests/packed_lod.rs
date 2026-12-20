#![cfg(windows)]

use anyhow::Result;
use std::fs::write;
use std::path::Path;
use vectis_math::{Camera, DVec3};
use vectis_protocol::DiagnosticChannel as Ch;
use vectis_render::scene::{Draw, Instance, Material, MAT_FLAG_DOUBLE_SIDED};
use vectis_rhi_dx12::city::{Renderer, View};

// A square split around its center (4 triangles) or along a diagonal (2).
// Use nonzero vertex base and binding offset to exercise both indirections.
fn fixture(dir: &Path, lod: &Path) -> Result<()> {
    write(
        dir.join("geometry.json"),
        br#"{"vertices":6,"triangles":4,"instances":1,"materials":1,"bindings":2,"textures":1}"#,
    )?;
    let material = Material {
        flags: MAT_FLAG_DOUBLE_SIDED,
        base_color_factor: [1.; 4],
        base_tex: u32::MAX,
        normal_tex: u32::MAX,
        occ_tex: u32::MAX,
        emissive_tex: u32::MAX,
        mr_tex: u32::MAX,
        ..Default::default()
    };
    write(dir.join("materials.bin"), bytemuck::bytes_of(&material))?;
    let instance = Instance {
        short_id: 23,
        material_offset: 1,
        scale: [1.; 3],
        extent: [1., 1., 0.],
        tint: [1.; 3],
        draws: [
            Draw {
                base: 1,
                count: 12,
                ..Default::default()
            },
            Draw::default(),
        ],
        ..Default::default()
    };
    write(dir.join("instances.bin"), bytemuck::bytes_of(&instance))?;
    let words = |name: &str, data: &[u32]| write(dir.join(name), bytemuck::cast_slice(data));
    words("bindings.bin", &[0, 0])?;
    let mut bc7 = [0; 16];
    bc7[..4].copy_from_slice(&[4, 4, 0, 48]);
    words("textures.bin", &bc7)?;
    let (lo, hi) = ((-1f32).to_bits(), 1f32.to_bits());
    let mut vertices = vec![0; 8];
    for (x, y) in [(lo, lo), (hi, lo), (hi, hi), (lo, hi), (0, 0)] {
        vertices.extend([x, y, 0, 0xfffff, 0x803ff, 0, 0, u32::MAX]);
    }
    words("vertices.bin", &vertices)?;
    let leaf = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4];
    words("indices.bin", &leaf)?;

    let mut table = vec![0, 0, 19, 2];
    let r = 1.5f32.to_bits();
    table.extend([0, 0, 0, r, 0, 1, 0]);
    table.extend([0, 0, 0, r, 0.1f32.to_bits(), u32::MAX, 1]);
    table.extend([4, 0, 0]); // node pointer, then absolute record offsets
    for (slot, nv, triangles) in [(19, 5, leaf.as_slice()), (20, 4, &[0, 1, 2, 2, 3, 0])] {
        table[slot] = table.len() as u32;
        table.extend([lo, lo, 0, nv, hi, hi, 0, (triangles.len() / 3) as u32]);
        table.extend(0..nv);
        for &[a, b, c] in triangles.as_chunks::<3>().0 {
            table.push(a | (b << 8) | (c << 16));
        }
    }
    write(lod, bytemuck::cast_slice(&table))?;
    Ok(())
}

#[test]
fn virtual_sun_caches_only_submitted_pages_and_resets_on_light_change() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    fixture(tmp.path(), &tmp.path().join("lod.bin"))?;
    let mut r = Renderer::open_packed_scene(tmp.path(), 256 << 20, true)?;
    let camera = |x| Camera::look_at(DVec3::new(x, 0., -4.), DVec3::new(x, 0., 0.), 60., 1.);
    let mut v = View::new(192, 192, camera(0.));
    v.shadows = true;
    v.cluster_lod_error = 2.;
    // Discarding a command list must not let a later frame sample unwritten pages.
    assert!(r
        .submit_with(0, &v, |_, _| anyhow::bail!("cancel submission"))
        .is_err());
    for frame in 1..=3 {
        r.submit(frame, &v)?;
    }
    let frames = r.drain()?;
    assert_eq!(frames.len(), 3);
    let first = frames[0].telemetry.vsm.unwrap();
    assert_eq!(first.requested, first.updated);
    assert!(first.requested > 0 && first.draws > 0 && first.triangles > 0);
    for frame in &frames[1..] {
        let s = frame.telemetry.vsm.unwrap();
        assert_eq!((s.updated, s.rects, s.draws, s.triangles), (0, 0, 0, 0));
        assert!(frame.data == frames[0].data);
    }
    v.camera = camera(8.);
    r.submit(4, &v)?;
    let shifted = r.drain()?[0].telemetry.vsm.unwrap();
    assert!(shifted.updated > 0 && shifted.updated < shifted.requested);
    // Rotate in place, then return past a physical wrap. A hot hit must agree
    // with fresh rendering, including the portion outside the previous view.
    v.camera = Camera::look_at(DVec3::new(8., 0., -4.), DVec3::new(8., 0., -8.), 60., 1.);
    r.submit(5, &v)?;
    let turned = r.drain()?[0].telemetry.vsm.unwrap();
    assert!(turned.updated > 0);
    v.camera = camera(260.);
    r.submit(6, &v)?;
    assert!(r.drain()?[0].telemetry.vsm.unwrap().evicted > 0);
    v.camera = camera(0.);
    r.submit(7, &v)?;
    let returned = r.drain()?;
    assert!(returned[0].data == frames[0].data);
    v.sun = Some([30., 35.]);
    r.submit(8, &v)?;
    let changed = r.drain()?[0].telemetry.vsm.unwrap();
    assert!(changed.updated > 0 && changed.updated == changed.requested);
    v.cluster_lod_error = 0.;
    r.submit(9, &v)?;
    let locked = r.drain()?[0].telemetry.vsm.unwrap();
    assert_eq!(locked.updated, locked.requested);
    v.virtual_shadows = false;
    let csm = r.capture(&v)?;
    assert!(csm.telemetry.vsm.is_none() && csm.telemetry.passes.contains_key("sun_cull"));
    v.virtual_shadows = true;
    v.soft_shadows = true;
    assert!(r.capture(&v)?.telemetry.vsm.is_none());
    v.soft_shadows = false;
    v.shadows = false;
    assert!(r.capture(&v)?.telemetry.vsm.is_none());
    assert_eq!(r.messages(), Vec::<String>::new());
    Ok(())
}

#[test]
fn packed_mesh_depth_and_color_follow_the_same_cut() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let lod = tmp.path().join("lod.bin");
    fixture(tmp.path(), &lod)?;
    let mut r = Renderer::open_packed_scene_with_lod(tmp.path(), 256 << 20, true, Some(&lod))?;
    let camera = |z| Camera::look_at(DVec3::new(0., 0., z), DVec3::new(0., 0., 0.), 60., 1.);
    let mut v = View::new(192, 192, camera(-4.));
    v.channels = [Ch::Depth, Ch::EntityId, Ch::Albedo].into();
    v.hi_z = true;
    let near = r.capture(&v)?;
    v.camera = camera(-12.);
    let far = r.capture(&v)?;
    assert!(near.ids()?.contains(&23) && far.ids()?.contains(&23));
    v.mesh_shaders = true;
    if !r.render_path(&v).mesh_shaders {
        eprintln!("No mesh shader adapter, exercised indexed fallback only");
        return Ok(());
    }
    for (z, error, level, triangles, baseline) in [
        (-4., 2., 0, 4, &near),
        (-12., 2., 1, 2, &far),
        (-4., 2., 0, 4, &near),
        (-12., 0., 0, 4, &far),
    ] {
        v.camera = camera(z);
        v.cluster_lod_error = error;
        let frame = r.capture(&v)?;
        frame.verify()?;
        assert!(frame.data == baseline.data);
        let stats = frame.telemetry.mesh.unwrap();
        assert_eq!(stats.lod_histogram[level], 1);
        assert_eq!((stats.triangles, stats.lod_skipped), (triangles, 1));
        assert_eq!(stats.subpixel, 0);
        assert!(!stats.streaming && stats.resident_bytes > 0);
    }
    // At z=-1024 the square spans ~0.325 pixels. Even dimensions put it
    // between samples, while an odd viewport places a sample on its center.
    // At -336 the edge is within 0.006 px of a sample: keep it for raster snap.
    let enabled = !matches!(
        std::env::var("VECTIS_PACKED_SUBPIXEL").as_deref(),
        Ok("0" | "off" | "false")
    );
    let mut clipped = Camera::look_at(
        DVec3::new(-1024., 0., -1024.),
        DVec3::new(0., 0., 0.),
        60.,
        1.,
    );
    // Keep the shared vertex behind the near plane and two corners in front.
    clipped.near = 1024. * std::f32::consts::SQRT_2 + 0.25;
    // The whole meshlet covers a sample but two of its triangles cannot.
    let offset = Camera::look_at(
        DVec3::new(0.5, 0.4, -1024.),
        DVec3::new(0.5, 0.4, 0.),
        60.,
        1.,
    );
    for (w, h, cam, tiny, expected, covered) in [
        (192, 192, camera(-1024.), true, 0, false),
        (193, 192, camera(-1024.), true, 0, false),
        (192, 193, camera(-1024.), true, 0, false),
        (193, 193, camera(-1024.), false, 0, true),
        (193, 193, offset, false, 2, true),
        (192, 192, camera(-336.), false, 0, false),
        (192, 192, clipped, false, 0, false),
    ] {
        let mut view = View::new(w, h, cam);
        view.channels = v.channels.clone();
        view.hi_z = true;
        let indexed = r.capture(&view)?;
        assert_eq!(indexed.ids()?.contains(&23), covered, "{w}x{h} {cam:?}");
        view.mesh_shaders = true;
        let mesh = r.capture(&view)?;
        mesh.verify()?;
        assert!(mesh.data == indexed.data, "{w}x{h} {cam:?}");
        let stats = mesh.telemetry.mesh.unwrap();
        assert_eq!(stats.subpixel_meshlets, u32::from(enabled && tiny));
        assert_eq!(stats.triangles, if enabled && tiny { 0 } else { 4 });
        assert_eq!(stats.backfaces, 0);
        assert_eq!(
            stats.subpixel,
            if enabled { expected } else { 0 },
            "{w}x{h} {cam:?}"
        );
    }
    assert_eq!(r.messages(), Vec::<String>::new());
    Ok(())
}
