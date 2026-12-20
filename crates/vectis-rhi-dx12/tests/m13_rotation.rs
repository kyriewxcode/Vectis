#![cfg(windows)]

use std::collections::BTreeMap;

use vectis_math::{Camera, ChunkCoord, DVec3, Obb64, OrthoCamera, Quat, Vec3};
use vectis_protocol::{
    AdapterSelection, DiagnosticChannel as Ch, ErrorCode, PhysicsContact, SnapshotEntityRecord,
    WorldBuildRequest,
};
use vectis_render::diagnostics::{
    CollisionDebugData, DebugShape, CAPSULE, CONTACT_NORMAL, CONTACT_POINT, ENTITY, OBB_COLLIDER,
    STATIC_COLLIDER, WHEEL,
};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{FrameResult, Renderer, View};
use vectis_rhi_dx12::{
    discover_dxc, enumerate_adapters, render_m1_mrt_views_with_rotations, MrtRenderScene,
    MrtViewSpec,
};
use vectis_world::{load_baked_chunk, load_world_manifest};

fn read_f32x4(buf: &[u8], pixel: usize) -> [f32; 4] {
    std::array::from_fn(|i| {
        let start = pixel * 16 + i * 4;
        f32::from_le_bytes(buf[start..start + 4].try_into().unwrap())
    })
}

fn read_f32(buf: &[u8], pixel: usize) -> f32 {
    f32::from_le_bytes(buf[pixel * 4..pixel * 4 + 4].try_into().unwrap())
}

fn pixel_rgb(frame: &FrameResult, w: u32, x: u32, y: u32) -> [u8; 3] {
    let offset = 4 * (y as usize * w as usize + x as usize);
    frame.data[&Ch::Rgb][offset..offset + 3].try_into().unwrap()
}

fn build_box_world(root: &std::path::Path, dir: &std::path::Path) {
    std::fs::create_dir_all(root.join("layers")).unwrap();
    std::fs::write(
        root.join("world.vworld"),
        r#"schema_version 1
chunk_size 256.0
units "meters"

lighting {
    sun_angle azimuth=35.0 elevation=55.0
}

layers {
    layer "base" path="layers/base.vlayer"
}
"#,
    )
    .unwrap();
    std::fs::write(
        root.join("layers/base.vlayer"),
        r#"schema_version 1

entity "rot_box" {
    asset "builtin:box"
    position x=32.0 y=4.0 z=32.0
    half_extents x=3.0 y=1.0 z=1.0
    color r=0.85 g=0.35 b=0.20
}

entity "ramp" {
    asset "builtin:box"
    position x=44.0 y=2.0 z=32.0
    half_extents x=4.0 y=0.5 z=2.0
    color r=0.45 g=0.55 b=0.65
}
"#,
    )
    .unwrap();
    vectis_baker::build_world(&WorldBuildRequest {
        world_file: root.join("world.vworld"),
        build_dir: dir.to_path_buf(),
        full_rebake: false,
        compile_shaders: false,
    })
    .unwrap();
}

#[test]
fn m13_rotated_box_parity_indexed_box_mrt_wireframe_and_obb_raycast() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("world");
    let dir = tmp.path().join("cache");
    build_box_world(&root, &dir);

    let manifest = load_world_manifest(&dir, None)?;
    let chunk = load_baked_chunk(&dir, &manifest, ChunkCoord::new(0, 0))?.unwrap();
    let mut entities: Vec<SnapshotEntityRecord> = chunk
        .instances
        .iter()
        .map(|i| i.to_snapshot_record())
        .collect();
    entities.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));

    let lib = Library::open(&dir, &manifest)?;
    let mut renderer = Renderer::new(lib, &AdapterSelection::Warp, true, false, 64 << 20)?;

    // 1. Identity parity check: update() vs update_with_rotations(identity).
    let identity_view = View::new(
        192,
        192,
        OrthoCamera::top_down(32., 30., 32., 12., 12., 0.1, 100.),
    )
    .all();
    renderer.update(&entities, &manifest.chunks, &Sources::default())?;
    let base_id = renderer.capture(&identity_view)?;
    base_id.verify()?;

    let mut id_rots = BTreeMap::new();
    for e in &entities {
        id_rots.insert(e.entity_id.clone(), [0.0, 0.0, 0.0, 1.0]);
    }
    renderer.update_with_rotations(&entities, &id_rots, &manifest.chunks, &Sources::default())?;
    let explicit_id = renderer.capture(&identity_view)?;
    explicit_id.verify()?;
    for (ch, data) in &base_id.data {
        assert_eq!(data, &explicit_id.data[ch], "identity mismatch on {ch:?}");
    }

    // 2. Rotate `rot_box` 45 deg around Y (non-equilateral [3, 1, 1]) and tilt `ramp` 25 deg around Z.
    let box_rot = Quat::from_euler_deg(0.0, 45.0, 0.0);
    let ramp_rot = Quat::from_euler_deg(0.0, 0.0, 25.0);
    let mut rots = BTreeMap::new();
    rots.insert("rot_box".to_string(), box_rot.to_xyzw());
    rots.insert("ramp".to_string(), ramp_rot.to_xyzw());

    let mut rot_box_obb = Obb64::new(DVec3::ZERO, DVec3::new(1.0, 1.0, 1.0), Quat::IDENTITY);
    let mut ramp_obb = rot_box_obb;
    for e in &mut entities {
        if e.entity_id == "rot_box" {
            rot_box_obb = Obb64::new(e.position, e.half_extents, box_rot);
            e.aabb = rot_box_obb.world_aabb();
        } else if e.entity_id == "ramp" {
            ramp_obb = Obb64::new(e.position, e.half_extents, ramp_rot);
            e.aabb = ramp_obb.world_aabb();
        }
    }
    renderer.update_with_rotations(&entities, &rots, &manifest.chunks, &Sources::default())?;

    // Top-down ortho camera over rot_box: verify center hits, outer-AABB corner misses,
    // and box_mrt EntityId matches city::Renderer pixel-for-pixel.
    let top_cam = OrthoCamera::top_down(32., 30., 32., 10., 10., 0.1, 100.);
    let top_view = View::new(200, 200, top_cam).all();
    let top_frame = renderer.capture(&top_view)?;
    top_frame.verify()?;
    let top_ids = top_frame.ids()?;
    let top_frustum = top_view.camera.prepare(top_view.height, 55.).unwrap();

    // Probe a pixel inside rot_box's enclosing world_aabb corner that misses the 45-deg OBB.
    // World AABB spans x,z in [32 - 2*sqrt(2), 32 + 2*sqrt(2)] ~= [29.17, 34.83].
    // Point (34.4, 30.0, 34.4) is inside world_aabb but strictly outside the rotated OBB!
    let corner_world = DVec3::new(34.4, 30.0, 34.4);
    let down = DVec3::new(0.0, -1.0, 0.0);
    assert!(rot_box_obb
        .world_aabb()
        .intersect_ray(corner_world, down, 100.0)
        .is_some());
    assert!(rot_box_obb
        .intersect_ray(corner_world, down, 100.0)
        .is_none());

    let rel_corner = (corner_world - top_cam.position).to_f32_array();
    let [cx, cy, _] = top_frustum.pixel(rel_corner, top_view.width, top_view.height);
    let corner_idx = cy as usize * top_view.width as usize + cx as usize;
    assert_eq!(
        top_ids[corner_idx], 0,
        "enclosing AABB corner pixel must be empty in EntityId"
    );
    assert_eq!(
        read_f32(&top_frame.data[&Ch::Depth], corner_idx),
        0.0,
        "enclosing AABB corner pixel must have clear depth 0"
    );

    // Center pixel hits rot_box at exact depth (30 - 5 = 25 m) and normal (0, 1, 0).
    let center_idx = 100 * 200 + 100;
    assert_eq!(top_frame.mapping[&top_ids[center_idx]], "rot_box");
    let center_hit = rot_box_obb
        .intersect_ray(top_cam.position, down, 100.0)
        .unwrap();
    let center_depth = top_frustum.linear_depth(read_f32(&top_frame.data[&Ch::Depth], center_idx));
    assert!((center_depth - center_hit.t as f32).abs() < 1e-2);
    assert_eq!(
        read_f32x4(&top_frame.data[&Ch::Normal], center_idx),
        [0.0, 1.0, 0.0, 1.0]
    );

    // Side ortho camera looking along +Z at the 45-deg rotated box AND 25-deg tilted ramp:
    // verify GPU Normal and Depth agree with exact Obb64::intersect_ray!
    let mut side_cam = OrthoCamera::top_down(32., 4., 20., 10., 6., 0.1, 100.);
    side_cam.forward = Vec3::new(0., 0., 1.);
    side_cam.up = Vec3::new(0., 1., 0.);
    let side_view = View::new(200, 120, side_cam).all();
    let side_frame = renderer.capture(&side_view)?;
    side_frame.verify()?;
    let side_frustum = side_view.camera.prepare(side_view.height, 55.).unwrap();
    let side_ids = side_frame.ids()?;

    // Probe a pixel hitting the rotated box's side face.
    // Ray along +Z at (32.5, 4.0, 20.0) hits the -local_z or +local_x face with rotated world normal.
    let probe_world = DVec3::new(32.5, 4.0, 20.0);
    let ray_z = DVec3::new(0.0, 0.0, 1.0);
    let obb_hit = rot_box_obb
        .intersect_ray(probe_world, ray_z, 100.0)
        .expect("probe ray hits rotated box");
    let [px, py, _] = side_frustum.pixel(
        (probe_world - side_cam.position).to_f32_array(),
        side_view.width,
        side_view.height,
    );
    let p_idx = py as usize * side_view.width as usize + px as usize;
    assert_eq!(side_frame.mapping[&side_ids[p_idx]], "rot_box");
    let gpu_n = read_f32x4(&side_frame.data[&Ch::Normal], p_idx);
    let gpu_d = side_frustum.linear_depth(read_f32(&side_frame.data[&Ch::Depth], p_idx));
    assert!(
        (gpu_d - obb_hit.t as f32).abs() < 0.05,
        "depth mismatch: gpu={gpu_d} obb={}",
        obb_hit.t
    );
    for (g, e) in
        gpu_n
            .into_iter()
            .take(3)
            .zip([obb_hit.normal.x, obb_hit.normal.y, obb_hit.normal.z])
    {
        assert!(
            (g - e as f32).abs() < 2e-3,
            "normal mismatch: gpu={gpu_n:?} expected={:?}",
            obb_hit.normal
        );
    }

    // 3. M1 box_mrt path parity with city::Renderer on the exact same rotated boxes!
    let mrt_scene = MrtRenderScene {
        adapter: &AdapterSelection::Warp,
        enable_debug_layer: true,
        enable_gbv: false,
        shader_dir: None,
        chunk_size: manifest.chunk_size,
        sun_angle_deg: manifest.sun_angle_deg,
        entities: &entities,
    };
    let mrt_views = [
        MrtViewSpec {
            name: "top".into(),
            width: top_view.width,
            height: top_view.height,
            camera: top_cam,
            rgb_png_out: None,
            entity_id_u32_out: None,
        },
        MrtViewSpec {
            name: "side".into(),
            width: side_view.width,
            height: side_view.height,
            camera: side_cam,
            rgb_png_out: None,
            entity_id_u32_out: None,
        },
    ];
    let mrt_out = render_m1_mrt_views_with_rotations(&mrt_scene, &rots, &mrt_views)?;
    assert!(
        mrt_out.debug_layer_messages.is_empty(),
        "{:?}",
        mrt_out.debug_layer_messages
    );
    // Compare resolved EntityId string at every pixel for both top and side views.
    for (mrt_v, city_f) in mrt_out.views.iter().zip([&top_frame, &side_frame]) {
        let city_ids = city_f.ids()?;
        assert_eq!(mrt_v.entity_ids.len(), city_ids.len());
        for (idx, (&m_sid, &c_sid)) in mrt_v.entity_ids.iter().zip(&city_ids).enumerate() {
            let m_name = (m_sid != 0).then(|| mrt_v.short_id_to_entity[&m_sid].as_str());
            let c_name = (c_sid != 0).then(|| city_f.mapping[&c_sid].as_str());
            assert_eq!(
                m_name, c_name,
                "box_mrt vs city EntityId mismatch in view '{}' at pixel {idx}",
                mrt_v.name
            );
        }
    }
    // Degenerate rotation rejected cleanly by box_mrt.
    let mut bad_rots = BTreeMap::new();
    bad_rots.insert("rot_box".to_string(), [0.0, 0.0, 0.0, 0.0]);
    let err = render_m1_mrt_views_with_rotations(&mrt_scene, &bad_rots, &mrt_views)
        .err()
        .unwrap();
    assert_eq!(err.code, ErrorCode::InvalidArgument);

    // 4. Shadow pass agrees with rotated box orientation (90-deg yaw swaps long axis X <-> Z).
    let mut shadow_ent = entities[1].clone(); // rot_box
    shadow_ent.position = DVec3::new(32.0, 4.0, 32.0);
    shadow_ent.half_extents = DVec3::new(0.5, 4.0, 4.0);
    let q90 = Quat::from_euler_deg(0.0, 90.0, 0.0);
    let obb90 = Obb64::new(shadow_ent.position, shadow_ent.half_extents, q90);
    shadow_ent.aabb = obb90.world_aabb(); // now spans X in [28,36], Z in [31.5,32.5]
    let mut r90 = BTreeMap::new();
    r90.insert(shadow_ent.entity_id.clone(), q90.to_xyzw());
    renderer.update_with_rotations(
        std::slice::from_ref(&shadow_ent),
        &r90,
        &manifest.chunks,
        &Sources::default(),
    )?;
    let mut shadow_view = View::new(
        160,
        160,
        OrthoCamera::top_down(32., 40., 32., 20., 20., 0.1, 100.),
    )
    .all();
    shadow_view.sun = Some([90., 45.]); // sun from +Z -> casts shadow toward -Z
    shadow_view.shadows = false;
    let unlit = renderer.capture(&shadow_view)?;
    shadow_view.shadows = true;
    let lit = renderer.capture(&shadow_view)?;
    lit.verify()?;
    // Because the box was rotated 90 deg around Y, its long 8 m span is along X, so ground at
    // (x=35, y=0, z=28) is shadowed (z=28 is 4 m toward -Z from the rotated slab!).
    let sf = shadow_view.camera.prepare(shadow_view.height, 55.).unwrap();
    let [sx, sy, _] = sf.pixel(
        (DVec3::new(35., 0., 28.) - shadow_view.camera.position).to_f32_array(),
        shadow_view.width,
        shadow_view.height,
    );
    let lit_px = pixel_rgb(&lit, shadow_view.width, sx as u32, sy as u32);
    let unlit_px = pixel_rgb(&unlit, shadow_view.width, sx as u32, sy as u32);
    assert!(
        lit_px[0] + 15 < unlit_px[0],
        "rotated shadow missing: lit={lit_px:?} unlit={unlit_px:?}"
    );
    assert_eq!(lit.data[&Ch::EntityId], unlit.data[&Ch::EntityId]);
    assert_eq!(lit.data[&Ch::Normal], unlit.data[&Ch::Normal]);

    // 5. Collision debug wireframes (OBB + ramp + capsule + wheel + contacts).
    renderer.update_with_rotations(&entities, &rots, &manifest.chunks, &Sources::default())?;
    let mut dbg = CollisionDebugData::default();
    dbg.push_obb(ramp_obb, true);
    dbg.shapes.push(DebugShape::Capsule {
        center: DVec3::new(29.0, 2.0, 32.0),
        half_height: 0.5,
        radius: 0.35,
        rotation: [0.0, 0.0, 0.0, 1.0],
    });
    dbg.shapes.push(DebugShape::Wheel {
        hub_center: DVec3::new(35.0, 1.0, 32.0),
        rotation: [0.0, 0.0, 0.0, 1.0],
        radius: 0.4,
        half_width: 0.15,
        suspension_anchor: DVec3::new(35.0, 1.6, 32.0),
        contact_point: Some(DVec3::new(35.0, 0.6, 32.0)),
    });
    dbg.push_contacts(&[PhysicsContact {
        entity_a: "rot_box".into(),
        entity_b: "ramp".into(),
        point: DVec3::new(32.0, 3.0, 32.0),
        normal: DVec3::new(0.0, 1.0, 0.0),
        penetration_depth: 0.01,
        normal_impulse: 5.0,
    }]);
    renderer.set_collision_debug(dbg);
    let wire_view = View::new(
        240,
        160,
        OrthoCamera::top_down(36., 30., 32., 24., 16., 0.1, 100.),
    )
    .all();
    let wire_frame = renderer.capture(&wire_view)?;
    wire_frame.verify()?;
    let wire_px = wire_frame.data[&Ch::WireframeBounds].as_chunks::<4>().0;
    for (name, color) in [
        ("ENTITY", ENTITY),
        ("OBB_COLLIDER", OBB_COLLIDER),
        ("STATIC_COLLIDER", STATIC_COLLIDER),
        ("CAPSULE", CAPSULE),
        ("WHEEL", WHEEL),
        ("CONTACT_POINT", CONTACT_POINT),
    ] {
        assert!(wire_px.contains(&color), "missing {name} wireframe color");
    }
    // Check contact normal is visible from side view (vertical normal along +Y).
    let side_wire = renderer.capture(&side_view)?;
    assert!(side_wire.data[&Ch::WireframeBounds]
        .as_chunks::<4>()
        .0
        .contains(&CONTACT_NORMAL));
    renderer.clear_collision_debug();

    // 6. Fast M15 dynamic instance update path (fenced while queue is held!).
    let mut dyn_box = entities
        .iter()
        .find(|e| e.entity_id == "rot_box")
        .unwrap()
        .clone();
    let hold = renderer.hold()?;
    renderer.submit(50, &top_view)?;
    let uploads_before = renderer.memory().instance_uploads;
    // Unchanged pose must be a no-op!
    assert!(!renderer.update_dynamic_instances(std::slice::from_ref(&dyn_box), Some(&rots))?);
    assert_eq!(renderer.memory().instance_uploads, uploads_before);

    // Now rotate to 0 deg and move slightly while frame 50 is still in flight.
    dyn_box.position.x += 1.5;
    dyn_box.aabb = Obb64::new(dyn_box.position, dyn_box.half_extents, Quat::IDENTITY).world_aabb();
    let mut new_rots = BTreeMap::new();
    new_rots.insert("rot_box".to_string(), [0.0, 0.0, 0.0, 1.0]);
    assert!(renderer.update_dynamic_instances(std::slice::from_ref(&dyn_box), Some(&new_rots))?);
    assert_eq!(renderer.memory().instance_uploads, uploads_before + 1);
    assert!(renderer.memory().pending > 0);
    hold.release()?;
    let held = renderer.drain()?;
    assert_eq!(held[0].ids()?[corner_idx], 0);
    let updated = renderer.capture(&top_view)?;
    updated.verify()?;
    assert_ne!(updated.ids()?, top_ids);

    let msgs = renderer.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn m13_rotated_mesh_shaders_and_dxr_parity_hardware() -> anyhow::Result<()> {
    let dxc = discover_dxc()?;
    let adapters = enumerate_adapters(true, Some(&dxc), true)?;
    let Some(adapter) = adapters.iter().find(|a| {
        !a.is_software
            && a.capabilities.as_ref().is_some_and(|c| {
                c.supports_mesh_shaders
                    && c.supports_dxr_1_1
                    && c.supports_sm_6_6
                    && c.supports_binding_tier_3
            })
    }) else {
        eprintln!("M13 hardware parity skipped: no Mesh Shader + DXR 1.1 hardware adapter");
        return Ok(());
    };
    eprintln!("M13 HW test on {}", adapter.name);

    let tmp = tempfile::tempdir()?;
    let root = tmp.path().join("arcade");
    let dir = tmp.path().join("cache");
    vectis_city::generate_arcade(&root, 2048).map_err(anyhow::Error::msg)?;
    // Make landmark glossy so DXR reflections are crisp and unmistakable.
    for file in ["landmark.gltf", "landmark_far.gltf"] {
        let path = root.join("assets").join(file);
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let pbr = &mut doc["materials"][0]["pbrMetallicRoughness"];
        pbr["roughnessFactor"] = 0.10.into();
        pbr["metallicFactor"] = 0.55.into();
        std::fs::write(path, serde_json::to_vec(&doc)?)?;
    }
    vectis_baker::build_world(&WorldBuildRequest {
        world_file: root.join("world.vworld"),
        build_dir: dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })?;
    let manifest = load_world_manifest(&dir, None)?;
    let lib = Library::open(&dir, &manifest)?;

    // Part A: Multi-meshlet rotated building — Indexed vs Mesh Shaders (with rotated OBB cluster culling).
    let mut detailed = manifest
        .chunks
        .iter()
        .find_map(|&c| {
            load_baked_chunk(&dir, &manifest, c)
                .unwrap()
                .unwrap()
                .instances
                .into_iter()
                .find(|i| {
                    ["forum", "belvedere", "terrace"]
                        .iter()
                        .any(|id| i.asset.contains(id))
                })
        })
        .expect("arcade has high-detail multi-meshlet building")
        .to_snapshot_record();
    let tilt = Quat::from_euler_deg(18.0, 42.0, -27.0);
    detailed.aabb = Obb64::new(detailed.position, detailed.half_extents, tilt).world_aabb();
    let mut rots = BTreeMap::new();
    rots.insert(detailed.entity_id.clone(), tilt.to_xyzw());

    let mut renderer = Renderer::new(
        lib,
        &AdapterSelection::Luid { luid: adapter.luid },
        true,
        true,
        256 << 20,
    )?;
    renderer.update_with_rotations(
        std::slice::from_ref(&detailed),
        &rots,
        &[detailed.home_chunk],
        &Sources::default(),
    )?;

    // Aim near the edge of the tilted tall building so many rotated clusters are frustum-culled
    // while others remain visible. If mesh.hlsli culled unrotated bounds, visible triangles would vanish!
    let mut v = View::new(
        319,
        211,
        Camera::look_at(
            detailed.position + DVec3::new(14.0, 6.0, -22.0),
            detailed.position + DVec3::new(4.0, 2.0, 0.0),
            44.0,
            319.0 / 211.0,
        ),
    )
    .all();
    v.lod_pixels = 25.0;
    v.mesh_shaders = false;
    let indexed = renderer.capture(&v)?;
    indexed.verify()?;
    assert_eq!(indexed.telemetry.near, 1);
    assert!(indexed.ids()?.iter().any(|&id| id != 0));

    v.mesh_shaders = true;
    v.virtual_geometry = true;
    v.hi_z = true;
    // Warm Hi-Z once, then capture steady state.
    let _ = renderer.capture(&v)?;
    let mesh = renderer.capture(&v)?;
    mesh.verify()?;
    let ms = mesh.telemetry.mesh.as_ref().unwrap();
    assert!(
        ms.meshlets > 16 && ms.culled > 0 && ms.triangles > 0,
        "expected partial cluster culling on rotated building: {ms:?}"
    );
    for ch in [Ch::EntityId, Ch::Depth, Ch::Normal, Ch::Albedo, Ch::Rgb] {
        assert_eq!(
            mesh.data[&ch], indexed.data[&ch],
            "rotated Mesh Shader vs Indexed mismatch on {ch:?}"
        );
    }

    // Part B: DXR 1.1 rotated TLAS mirror reflection + rotated secondary-hit normal + rotated shadow.
    let find_landmark = |id: &str, position: DVec3, half: DVec3, rot: Quat| {
        let cell = manifest.entity_chunk_index[id];
        let mut e = load_baked_chunk(&dir, &manifest, cell)
            .unwrap()
            .unwrap()
            .instances
            .into_iter()
            .map(|i| i.to_snapshot_record())
            .find(|e| e.entity_id == id)
            .unwrap();
        e.position = position;
        e.half_extents = half;
        e.aabb = Obb64::new(position, half, rot).world_aabb();
        e
    };

    // Place a mirror at (252, 6, 128) rotated +45 deg around Y:
    // Its local -Z normal (0,0,-1) rotates to (-sin45, 0, -cos45) = (-0.707, 0, -0.707).
    // A view ray going along +Z hits the mirror and reflects directly toward -X (direction (-1, 0, 0))!
    let mirror_rot = Quat::from_euler_deg(0.0, 45.0, 0.0);
    let mirror = find_landmark(
        "city_A",
        DVec3::new(252.0, 6.0, 128.0),
        DVec3::new(8.0, 8.0, 1.0),
        mirror_rot,
    );
    // Place target box along -X at (226, 6, 128) where ONLY the 45-deg rotated mirror reflects!
    // Rotate target box 45 deg around Y so its reflected face normal catches sun from azimuth 0 (+X).
    let target_rot = Quat::from_euler_deg(0.0, 35.0, 0.0);
    let mut target = find_landmark(
        "city_B",
        DVec3::new(226.0, 6.0, 128.0),
        DVec3::new(1.5, 8.0, 8.0),
        target_rot,
    );
    let cells = [mirror.home_chunk, target.home_chunk];
    let mut cam = OrthoCamera::top_down(252.0, 6.0, 100.0, 12.0, 12.0, 0.1, 60.0);
    cam.forward = Vec3::new(0.0, 0.0, 1.0);
    cam.up = Vec3::new(0.0, 1.0, 0.0);
    let mut dxr_view = View::new(128, 128, cam).all();
    dxr_view.dxr = true;
    dxr_view.sun = Some([15.0, 25.0]); // strong sun from +X/+Z hitting target's +X rotated face

    let mut dxr_rots = BTreeMap::new();
    dxr_rots.insert(mirror.entity_id.clone(), mirror_rot.to_xyzw());
    dxr_rots.insert(target.entity_id.clone(), target_rot.to_xyzw());

    let mut reflect_color = |sun: [f64; 2], tint: [f32; 3], rot: Quat| -> anyhow::Result<[u8; 3]> {
        let mut v = dxr_view.clone();
        v.sun = Some(sun);
        target.color = tint;
        target.aabb = Obb64::new(target.position, target.half_extents, rot).world_aabb();
        dxr_rots.insert(target.entity_id.clone(), rot.to_xyzw());
        renderer.update_with_rotations(
            &[mirror.clone(), target.clone()],
            &dxr_rots,
            &cells,
            &Sources::default(),
        )?;
        let f = renderer.capture(&v)?;
        f.verify()?;
        assert!(f.telemetry.dxr.unwrap().rebuilt);
        assert_eq!(f.mapping[&f.ids()?[64 * 128 + 64]], "city_A");
        Ok(pixel_rgb(&f, 128, 64, 64))
    };

    let red_hit = reflect_color([15.0, 25.0], [1.0, 0.0, 0.0], target_rot)?;
    let blue_hit = reflect_color([15.0, 25.0], [0.0, 0.0, 1.0], target_rot)?;
    assert!(
        red_hit[0] > blue_hit[0] && blue_hit[2] > red_hit[2] + 10,
        "45-deg rotated mirror did not reflect -X target: red={red_hit:?} blue={blue_hit:?}"
    );

    // Secondary-hit normal rotation check (raytracing.hlsli):
    // Target faces +X toward the mirror. With sun at azimuth 0 (+X), elevation 40 deg:
    // - Rotating target +30 deg around Z tilts its +X face upward (+Y) -> faces the sun (bright).
    // - Rotating target -60 deg around Z tilts its +X face downward (-Y) -> faces away from sun (dark).
    let facing_sun = reflect_color(
        [0.0, 40.0],
        [1.0, 1.0, 1.0],
        Quat::from_euler_deg(0.0, 0.0, 30.0),
    )?;
    let away_from_sun = reflect_color(
        [0.0, 40.0],
        [1.0, 1.0, 1.0],
        Quat::from_euler_deg(0.0, 0.0, -60.0),
    )?;
    let luma = |c: [u8; 3]| u32::from(c[0]) + u32::from(c[1]) + u32::from(c[2]);
    assert!(
        luma(facing_sun) > luma(away_from_sun) + 20,
        "DXR secondary-hit normal rotation did not affect lighting: facing={facing_sun:?} away={away_from_sun:?}"
    );

    // Verify DXR reflection matches indexed vs mesh-shader primary pass on the rotated mirror!
    dxr_view.mesh_shaders = false;
    let dxr_indexed = renderer.capture(&dxr_view)?;
    dxr_view.mesh_shaders = true;
    let dxr_mesh = renderer.capture(&dxr_view)?;
    dxr_mesh.verify()?;
    for ch in [Ch::EntityId, Ch::Depth, Ch::Normal, Ch::Rgb] {
        assert_eq!(
            dxr_mesh.data[&ch], dxr_indexed.data[&ch],
            "rotated DXR+MeshShader mismatch on {ch:?}"
        );
    }

    let msgs = renderer.messages();
    assert!(msgs.is_empty(), "HW GBV/Debug Layer messages: {msgs:#?}");
    Ok(())
}
