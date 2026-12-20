#![cfg(windows)]

use std::collections::BTreeMap;
use vectis_math::{Aabb64, DVec3, OrthoCamera, Quat, Vec3};
use vectis_protocol::{
    AdapterSelection, DiagnosticChannel as Ch, SnapshotEntityRecord, WorldBuildRequest,
};
use vectis_render::diagnostics::{
    CollisionDebugData, DebugShape, CAPSULE, CONTACT_NORMAL, CONTACT_POINT, OBB_COLLIDER, WHEEL,
};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{FrameResult, Renderer, View};

fn rgb_pixel(frame: &FrameResult, width: u32, x: u32, y: u32) -> [u8; 3] {
    let offset = 4 * (y as usize * width as usize + x as usize);
    frame.data[&Ch::Rgb][offset..offset + 3].try_into().unwrap()
}

fn count_near_color(rgb: &[u8], target: [u8; 4], tol: i16) -> usize {
    rgb.as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            (px[0] as i16 - target[0] as i16).abs() <= tol
                && (px[1] as i16 - target[1] as i16).abs() <= tol
                && (px[2] as i16 - target[2] as i16).abs() <= tol
        })
        .count()
}

fn count_diff_pixels(a: &[u8], b: &[u8]) -> usize {
    a.as_chunks::<4>()
        .0
        .iter()
        .zip(b.as_chunks::<4>().0.iter())
        .filter(|(pa, pb)| pa != pb)
        .count()
}

fn make_dynamic(
    template: &SnapshotEntityRecord,
    id: &str,
    position: DVec3,
    half_extents: DVec3,
    rotation: [f64; 4],
    color: [f32; 3],
) -> SnapshotEntityRecord {
    let mut e = template.clone();
    e.entity_id = id.to_owned();
    e.position = position;
    e.half_extents = half_extents;
    let q = Quat::from_xyzw(rotation).normalize();
    let obb = vectis_math::Obb64::new(position, half_extents, q);
    e.aabb = obb.world_aabb();
    e.color = color;
    e
}

#[test]
fn m15_rgb_wireframe_overlay_parity_and_depth_lines_warp() -> anyhow::Result<()> {
    let temp = tempfile::tempdir()?;
    let root = temp.path().join("world");
    let dir = root.join("cache");
    vectis_city::generate(&root, 256).map_err(anyhow::Error::msg)?;
    vectis_baker::build_world(&WorldBuildRequest {
        world_file: root.join("world.vworld"),
        build_dir: dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })?;
    let world = vectis_world::load_world_manifest(&dir, None)?;
    let lib = Library::open(&dir, &world)?;
    let mut renderer = Renderer::new(lib, &AdapterSelection::Warp, true, false, 64 << 20)?;
    assert!(!renderer.debug_wireframe_overlay());

    let cell = world.entity_chunk_index["city_A"];
    let chunk = vectis_world::load_baked_chunk(&dir, &world, cell)?.unwrap();
    let mut box_ent = chunk
        .instances
        .iter()
        .map(|i| i.to_snapshot_record())
        .find(|e| e.entity_id == "city_A")
        .unwrap();
    box_ent.position = DVec3::new(252., 4., 128.);
    box_ent.half_extents = DVec3::new(2., 2., 2.);
    box_ent.aabb = Aabb64::from_center_half_extents(box_ent.position, box_ent.half_extents);
    box_ent.color = [0.25, 0.30, 0.35];

    let rot = Quat::from_euler_deg(15., 35., -10.).to_xyzw();
    let mut rots = BTreeMap::new();
    rots.insert(box_ent.entity_id.clone(), rot);
    renderer.update_with_rotations(
        std::slice::from_ref(&box_ent),
        &rots,
        &[box_ent.home_chunk],
        &Sources::default(),
    )?;

    let mut cam = OrthoCamera::top_down(252., 4., 108., 16., 16., 0.1, 60.);
    cam.forward = Vec3::new(0., 0., 1.);
    cam.up = Vec3::new(0., 1., 0.);
    let mut view = View::new(256, 256, cam).all();
    view.environment = false;
    view.sun = Some([35., 45.]);

    // Baseline: overlay disabled, no debug shapes.
    let baseline = renderer.capture(&view)?;
    baseline.verify()?;

    // Populate rich CollisionDebugData (OBB, capsule, wheel, contact) while overlay stays OFF.
    let mut dbg = CollisionDebugData::default();
    dbg.shapes.push(DebugShape::Obb {
        center: box_ent.position,
        half_extents: box_ent.half_extents,
        rotation: rot,
        is_static: false,
    });
    dbg.shapes.push(DebugShape::Capsule {
        center: DVec3::new(247.5, 4., 124.),
        half_height: 0.9,
        radius: 0.5,
        rotation: Quat::from_euler_deg(0., 0., 12.).to_xyzw(),
    });
    dbg.shapes.push(DebugShape::Wheel {
        hub_center: DVec3::new(256.5, 4., 124.),
        rotation: Quat::IDENTITY.to_xyzw(),
        radius: 0.8,
        half_width: 0.3,
        suspension_anchor: DVec3::new(256.5, 5.4, 124.),
        contact_point: Some(DVec3::new(256.5, 3.2, 124.)),
    });
    dbg.shapes.push(DebugShape::Contact {
        point: DVec3::new(252., 1.8, 124.),
        normal: DVec3::UNIT_Y,
        depth: 0.15,
    });
    renderer.set_collision_debug(dbg);

    let off_with_data = renderer.capture(&view)?;
    off_with_data.verify()?;
    for ch in [Ch::Rgb, Ch::EntityId, Ch::Depth, Ch::Normal, Ch::Albedo] {
        assert_eq!(
            off_with_data.data[&ch], baseline.data[&ch],
            "channel {ch:?} changed while debug_wireframe_overlay is false"
        );
    }

    // Enable interactive RGB collision wireframe overlay.
    renderer.set_debug_wireframe_overlay(true);
    assert!(renderer.debug_wireframe_overlay());
    let overlaid = renderer.capture(&view)?;
    overlaid.verify()?;

    // Non-RGB attachments must remain bit-exact untouched.
    for ch in [Ch::EntityId, Ch::Depth, Ch::Normal, Ch::Albedo] {
        assert_eq!(
            overlaid.data[&ch], baseline.data[&ch],
            "overlay modified non-RGB channel {ch:?}"
        );
    }

    // RGB must contain crisp lines for OBB, capsule, wheel, contact point, and contact normal.
    let rgb = &overlaid.data[&Ch::Rgb];
    let diff = count_diff_pixels(rgb, &baseline.data[&Ch::Rgb]);
    assert!(diff > 150, "expected visible wireframe lines, diff={diff}");
    assert!(
        count_near_color(rgb, OBB_COLLIDER, 3) > 20,
        "missing crisp OBB_COLLIDER lines on RGB"
    );
    assert!(
        count_near_color(rgb, CAPSULE, 3) > 20,
        "missing crisp CAPSULE lines on RGB"
    );
    assert!(
        count_near_color(rgb, WHEEL, 3) > 20,
        "missing crisp WHEEL lines on RGB"
    );
    assert!(
        count_near_color(rgb, CONTACT_POINT, 3) > 5,
        "missing crisp CONTACT_POINT lines on RGB"
    );
    assert!(
        count_near_color(rgb, CONTACT_NORMAL, 3) > 5,
        "missing crisp CONTACT_NORMAL lines on RGB"
    );

    // Toggling overlay back OFF restores bit-exact parity across all channels.
    renderer.set_debug_wireframe_overlay(false);
    let restored = renderer.capture(&view)?;
    restored.verify()?;
    for ch in [Ch::Rgb, Ch::EntityId, Ch::Depth, Ch::Normal, Ch::Albedo] {
        assert_eq!(
            restored.data[&ch], baseline.data[&ch],
            "channel {ch:?} failed to restore exact parity after disabling overlay"
        );
    }

    let msgs = renderer.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn m15_dynamic_ragdoll_sync_and_dxr_blas_reuse_hardware_gbv() -> anyhow::Result<()> {
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let adapters = vectis_rhi_dx12::enumerate_adapters(true, Some(&dxc), true)?;
    let Some(adapter) = adapters.iter().find(|a| {
        !a.is_software
            && a.capabilities.as_ref().is_some_and(|c| {
                c.supports_dxr_1_1 && c.supports_sm_6_6 && c.supports_binding_tier_3
            })
    }) else {
        eprintln!("M15 hardware DXR coverage unavailable: no DXR 1.1 adapter");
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
        pbr["roughnessFactor"] = 0.10.into();
        pbr["metallicFactor"] = 0.50.into();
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

    let load_template = |id: &str| -> anyhow::Result<SnapshotEntityRecord> {
        let cell = world.entity_chunk_index[id];
        let chunk = vectis_world::load_baked_chunk(&dir, &world, cell)?.unwrap();
        Ok(chunk
            .instances
            .iter()
            .map(|i| i.to_snapshot_record())
            .find(|e| e.entity_id == id)
            .unwrap())
    };
    let mut mirror = load_template("city_A")?;
    mirror.position = DVec3::new(252., 6., 128.);
    mirror.half_extents = DVec3::new(6., 6., 1.);
    mirror.aabb = Aabb64::from_center_half_extents(mirror.position, mirror.half_extents);
    let dyn_template = load_template("city_B")?;
    let cells = [mirror.home_chunk, dyn_template.home_chunk];

    let mut cam = OrthoCamera::top_down(252., 6., 104., 20., 20., 0.1, 60.);
    cam.forward = Vec3::new(0., 0., 1.);
    cam.up = Vec3::new(0., 1., 0.);
    let mut view = View::new(128, 128, cam).all();
    view.dxr = true;
    view.sun = Some([0., 0.]);

    // Load static mirror first, then spawn runtime dynamic `driver_01` (not in static manifest)
    // before the very first submit — verifies zero staging conflict and dynamic short_id allocation.
    renderer.update(std::slice::from_ref(&mirror), &cells, &Sources::default())?;
    let driver_rot = Quat::from_euler_deg(0., 20., 0.).to_xyzw();
    let driver_red = make_dynamic(
        &dyn_template,
        "driver_01",
        DVec3::new(252., 6., 93.),
        DVec3::new(5., 5., 1.),
        driver_rot,
        [1., 0., 0.],
    );
    let mut rots = BTreeMap::new();
    rots.insert("driver_01".to_owned(), driver_rot);
    assert!(renderer.sync_dynamic_instances(
        std::slice::from_ref(&driver_red),
        &[],
        Some(&rots),
        &Sources::default(),
    )?);

    let frame1 = renderer.capture(&view)?;
    frame1.verify()?;
    assert_eq!(renderer.dxr_blas_rebuilds(), 1);
    assert_eq!(renderer.dxr_tlas_rebuilds(), 1);
    let driver_short_id = *frame1
        .mapping
        .iter()
        .find_map(|(k, v)| (v == "driver_01").then_some(k))
        .expect("driver_01 missing from mapping");
    let red_reflect = rgb_pixel(&frame1, 128, 64, 64);

    // No-op dynamic update must return false and avoid any TLAS/BLAS rebuild.
    assert!(!renderer.update_dynamic_instances(std::slice::from_ref(&driver_red), Some(&rots))?);
    let noop = renderer.capture(&view)?;
    noop.verify()?;
    assert!(!noop.telemetry.dxr.unwrap().rebuilt);
    assert_eq!(renderer.dxr_blas_rebuilds(), 1);
    assert_eq!(renderer.dxr_tlas_rebuilds(), 1);

    // Move + rotate `driver_01` via update_dynamic_instances -> TLAS-only rebuild (0 BLAS rebuilds).
    let driver_rot2 = Quat::from_euler_deg(8., -15., 5.).to_xyzw();
    let driver_blue = make_dynamic(
        &dyn_template,
        "driver_01",
        DVec3::new(252., 6., 93.),
        DVec3::new(5., 5., 1.),
        driver_rot2,
        [0., 0., 1.],
    );
    rots.insert("driver_01".to_owned(), driver_rot2);
    assert!(renderer.update_dynamic_instances(std::slice::from_ref(&driver_blue), Some(&rots))?);
    let frame2 = renderer.capture(&view)?;
    frame2.verify()?;
    assert!(frame2.telemetry.dxr.unwrap().rebuilt);
    assert_eq!(renderer.dxr_blas_rebuilds(), 1, "BLAS must be reused");
    assert_eq!(renderer.dxr_tlas_rebuilds(), 2);
    let blue_reflect = rgb_pixel(&frame2, 128, 64, 64);
    assert!(
        red_reflect[0] > blue_reflect[0] && blue_reflect[2] > red_reflect[2],
        "DXR reflection did not track dynamic update: red={red_reflect:?} blue={blue_reflect:?}"
    );

    // M16 Ragdoll swap: remove `driver_01` and spawn 7 rotated ragdoll limbs in one call.
    // Place 5 visible limbs in front of the mirror and 2 large red limbs behind the camera
    // so both primary raster EntityId and secondary DXR reflections verify the swap.
    const LIMBS: [&str; 7] = [
        "driver_01_pelvis",
        "driver_01_torso",
        "driver_01_head",
        "driver_01_arm_l",
        "driver_01_arm_r",
        "driver_01_leg_l",
        "driver_01_leg_r",
    ];
    let build_ragdoll =
        |angle_deg: f64| -> (Vec<SnapshotEntityRecord>, BTreeMap<String, [f64; 4]>) {
            let mut recs = Vec::with_capacity(7);
            let mut rmap = BTreeMap::new();
            for (i, &name) in LIMBS.iter().enumerate() {
                let q =
                    Quat::from_euler_deg(angle_deg + i as f64 * 12., i as f64 * 17., -angle_deg)
                        .to_xyzw();
                let (pos, half, color) = if i < 2 {
                    // Behind camera, filling the mirror's center reflection ray with red.
                    (
                        DVec3::new(252. + (i as f64 - 0.5) * 2.0, 6., 93.),
                        DVec3::new(3.5, 5.0, 1.0),
                        [1., 0., 0.],
                    )
                } else {
                    // In front of mirror, clearly visible in primary view & EntityId.
                    let x = 245. + (i - 2) as f64 * 3.5;
                    (
                        DVec3::new(x, 6., 118.),
                        DVec3::new(0.8, 0.8, 0.8),
                        [0.9, 0.6, 0.2],
                    )
                };
                recs.push(make_dynamic(&dyn_template, name, pos, half, q, color));
                rmap.insert(name.to_owned(), q);
            }
            (recs, rmap)
        };

    let (limbs0, limb_rots0) = build_ragdoll(10.);
    assert!(renderer.sync_dynamic_instances(
        &limbs0,
        &["driver_01"],
        Some(&limb_rots0),
        &Sources::default(),
    )?);

    // Also enable RGB collision wireframe overlay alongside DXR + GBV!
    let mut dbg = CollisionDebugData::default();
    dbg.push_entity_obbs(&limbs0, Some(&limb_rots0), false);
    renderer.set_collision_debug(dbg);
    renderer.set_debug_wireframe_overlay(true);

    let ragdoll_frame = renderer.capture(&view)?;
    ragdoll_frame.verify()?;
    assert_eq!(ragdoll_frame.telemetry.instances, 8); // mirror + 7 ragdoll limbs
    assert_eq!(
        renderer.dxr_blas_rebuilds(),
        1,
        "1 -> 7 ragdoll swap must reuse cached static BLAS"
    );
    assert_eq!(renderer.dxr_tlas_rebuilds(), 3);
    assert!(
        !ragdoll_frame.mapping.values().any(|v| v == "driver_01"),
        "driver_01 should be removed"
    );
    for limb in LIMBS {
        assert!(
            ragdoll_frame.mapping.values().any(|v| v == limb),
            "missing ragdoll limb {limb} in mapping"
        );
    }
    let ragdoll_rgb = &ragdoll_frame.data[&Ch::Rgb];
    assert!(
        count_near_color(ragdoll_rgb, OBB_COLLIDER, 3) > 10,
        "expected ragdoll OBB wireframe overlay lines on RGB with DXR+GBV"
    );

    // Queue 3 in-flight frames while updating all 7 ragdoll limbs per frame under hold().
    renderer.set_debug_wireframe_overlay(false);
    let hold = renderer.hold()?;
    for step in 0..3 {
        let (limbs, limb_rots) = build_ragdoll(20. + step as f64 * 15.);
        assert!(renderer.update_dynamic_instances(&limbs, Some(&limb_rots))?);
        renderer.submit(200 + step, &view)?;
    }
    hold.release()?;
    let queued = renderer.drain()?;
    assert_eq!(queued.len(), 3);
    for frame in &queued {
        frame.verify()?;
        assert_eq!(frame.telemetry.instances, 8);
        assert!(frame.telemetry.dxr.unwrap().rebuilt);
    }
    assert_eq!(
        renderer.dxr_blas_rebuilds(),
        1,
        "queued 7-limb dynamic updates must never rebuild BLAS"
    );
    assert_eq!(renderer.dxr_tlas_rebuilds(), 6);

    // Recovery: remove 7 ragdoll limbs and re-add `driver_01` in a single call.
    let mut recover_rots = BTreeMap::new();
    recover_rots.insert("driver_01".to_owned(), driver_rot);
    assert!(renderer.sync_dynamic_instances(
        std::slice::from_ref(&driver_red),
        &LIMBS,
        Some(&recover_rots),
        &Sources::default(),
    )?);
    let recovered = renderer.capture(&view)?;
    recovered.verify()?;
    assert_eq!(recovered.telemetry.instances, 2);
    assert_eq!(renderer.dxr_blas_rebuilds(), 1);
    assert_eq!(renderer.dxr_tlas_rebuilds(), 7);
    assert_eq!(
        recovered.mapping.get(&driver_short_id).map(String::as_str),
        Some("driver_01"),
        "recovered driver_01 must retain its persistent short_id"
    );
    assert_eq!(rgb_pixel(&recovered, 128, 64, 64), red_reflect);

    let msgs = renderer.messages();
    assert!(msgs.is_empty(), "DX12 debug / GBV messages: {msgs:#?}");
    Ok(())
}
