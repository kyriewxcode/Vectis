#![cfg(windows)]
#[path = "support/live_heat.rs"]
mod live_heat;

use vectis_math::{Camera, DVec3};
use vectis_protocol::{AdapterSelection, DiagnosticChannel as Ch, WorldBuildRequest};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::{
    city::{DisplayMode, Renderer, View},
    discover_dxc, enumerate_adapters,
};
use vectis_world::{load_baked_chunk, load_world_manifest};

// Two identical geometries, each with two primitive slots. Split the index
// stream without changing winding. The material table is different per asset.
fn split_primitives(world: &std::path::Path) {
    use serde_json::{json, Value};
    for district in 0..=1 {
        for level in ["", "_far"] {
            let path = world.join(format!("assets/district_{district}_0{level}.gltf"));
            let mut doc: Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            let count = doc["accessors"][3]["count"].as_u64().unwrap();
            let split = if level.is_empty() { 24 } else { 12 };
            let mut second = doc["accessors"][3].clone();
            second["count"] = json!(count - split);
            second["byteOffset"] = json!(split * 2);
            doc["accessors"][3]["count"] = json!(split);
            doc["accessors"].as_array_mut().unwrap().push(second);
            let primitive = &mut doc["meshes"][0]["primitives"];
            let mut other = primitive[0].clone();
            other["indices"] = json!(4);
            other["material"] = json!(1);
            primitive.as_array_mut().unwrap().push(other);
            let paint = if district == 0 {
                [1., 0., 0., 1.]
            } else {
                [0., 1., 0., 1.]
            };
            doc["materials"]
                .as_array_mut()
                .unwrap()
                .push(json!({"pbrMetallicRoughness":{"baseColorFactor":paint}}));
            std::fs::write(path, serde_json::to_vec(&doc).unwrap()).unwrap();
        }
    }
}

#[test]
fn m7_mesh_and_m8_pages() {
    let dxc = discover_dxc().unwrap();
    let device = enumerate_adapters(true, Some(&dxc), true)
        .unwrap()
        .into_iter()
        .find(|a| {
            !a.is_software
                && a.capabilities
                    .as_ref()
                    .is_some_and(|c| c.supports_mesh_shaders && c.supports_bindless_compute_probe)
        });
    let Some(device) = device else {
        eprintln!("M7/M8 hardware validation unavailable: no mesh shader adapter");
        return;
    };
    eprintln!("M7/M8 {}", device.name);
    let tmp = tempfile::tempdir().unwrap();
    let world = tmp.path().join("district");
    let dir = tmp.path().join("cache");
    vectis_city::generate_arcade(&world, 2048).unwrap();
    split_primitives(&world);
    vectis_baker::build_world(&WorldBuildRequest {
        world_file: world.join("world.vworld"),
        build_dir: dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .unwrap();
    let manifest = load_world_manifest(&dir, None).unwrap();
    let lib = Library::open(&dir, &manifest).unwrap();
    let e = manifest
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
        .expect("generated city has high density district")
        .to_snapshot_record();
    let binding = &lib.catalog.assets[&e.asset];
    let fine = lib.mesh_keys[&binding.geometry_hash] as usize;
    let coarse = lib.mesh_keys[&lib.far[&e.asset]] as usize;
    let pinned = lib.mesh_pages[coarse].len() as u64 * 65536;
    let detail_pages = lib.mesh_pages[fine].len();
    let first_page = dir
        .join("shared/meshlets")
        .join(format!("{}.vpage", lib.mesh_pages[fine][0]));
    assert!(detail_pages > 4);
    let districts = [0, 1].map(|x| {
        let asset = format!("assets/district_{x}_0.gltf");
        manifest
            .chunks
            .iter()
            .find_map(|&c| {
                load_baked_chunk(&dir, &manifest, c)
                    .unwrap()
                    .unwrap()
                    .instances
                    .into_iter()
                    .find(|i| i.asset == asset)
            })
            .unwrap()
            .to_snapshot_record()
    });
    let [left, right] = districts.each_ref().map(|e| &lib.catalog.assets[&e.asset]);
    assert_eq!(left.geometry_hash, right.geometry_hash);
    assert_eq!(left.submesh_materials.len(), 2);
    assert_ne!(left.submesh_materials, right.submesh_materials);
    let mut r = Renderer::new(
        lib,
        &AdapterSelection::Luid { luid: device.luid },
        true,
        true,
        256 << 20,
    )
    .unwrap();
    r.update(
        std::slice::from_ref(&e),
        &[e.home_chunk],
        &Sources::default(),
    )
    .unwrap();
    let position = e.position;
    let mut v = View::new(
        319,
        211,
        Camera::look_at(
            position + DVec3::new(6., 0., -15.),
            position,
            43.,
            319. / 211.,
        ),
    )
    .all();
    v.lod_pixels = 60.;
    let base = r.capture(&v).unwrap();
    base.verify().unwrap();
    assert_eq!(base.telemetry.near, 1);
    let ids = base.ids().unwrap();
    assert!(ids.iter().any(|&x| x != 0));
    v.mesh_shaders = true;
    let mesh = r
        .capture(&v)
        .unwrap_or_else(|err| panic!("{err:#} {:?}", r.messages()));
    mesh.verify().unwrap();
    let stats = mesh.telemetry.mesh.as_ref().unwrap();
    eprintln!("detailed {stats:?}");
    assert!(stats.meshlets > 16 && stats.culled > 0 && stats.triangles > 0);
    assert_eq!(stats.occluded_meshlets, 0);
    assert!(mesh.telemetry.passes.contains_key("mesh_args"));
    assert!(mesh.ids().unwrap() == ids);
    assert!(mesh.data[&Ch::Depth] == base.data[&Ch::Depth]);
    assert!(mesh.data[&Ch::Rgb] == base.data[&Ch::Rgb]);
    let warm = r.capture(&v).unwrap();
    let cached = warm.telemetry.mesh.unwrap();
    assert_eq!(cached.uploads, 0);
    assert_eq!(cached.resident_bytes, stats.resident_bytes);
    assert_eq!(cached.triangles, stats.triangles);
    // Swapping one resident for another must invalidate the cached page
    // table even though the number of instances hasn't changed.
    let replacement = &districts[0];
    r.update(
        std::slice::from_ref(replacement),
        &[replacement.home_chunk],
        &Sources::default(),
    )
    .unwrap();
    let changed = r.capture(&v).unwrap().telemetry.mesh.unwrap();
    assert!(changed.evictions > 0 && changed.uploads > 0);
    r.update(
        std::slice::from_ref(&e),
        &[e.home_chunk],
        &Sources::default(),
    )
    .unwrap();
    let restored = r.capture(&v).unwrap();
    assert!(restored.telemetry.mesh.as_ref().unwrap().reuploads > 0);
    assert_eq!(restored.ids().unwrap(), ids);
    let msgs = r.messages();
    assert!(msgs.is_empty(), "{msgs:#?}");
    v.virtual_geometry = true;
    v.hi_z = true;
    v.mesh_budget = pinned;
    let coarse = r.capture(&v).unwrap();
    coarse.verify().unwrap();
    let coarse_stats = coarse.telemetry.mesh.as_ref().unwrap();
    assert_eq!(coarse_stats.fallback_instances, 1);
    assert_eq!(coarse.telemetry.near, 0);
    assert_eq!(coarse_stats.resident_bytes, pinned);
    assert!(coarse.ids().unwrap().into_iter().any(|x| x != 0));
    let last = r.submitted();
    v.mesh_budget = pinned - 1;
    for _ in 0..4 {
        let error = r.capture(&v).unwrap_err();
        assert!(error.to_string().contains("mesh page budget exhausted"));
        assert_eq!(r.submitted(), last);
    }
    v.mesh_budget = 4 << 20;
    let bytes = std::fs::read(&first_page).unwrap();
    let mut corrupt = bytes.clone();
    corrupt[0] ^= 0x40;
    std::fs::write(&first_page, corrupt).unwrap();
    let error = r.capture(&v).unwrap_err();
    assert!(error.to_string().contains("invalid meshlet page"));
    assert_eq!(r.submitted(), last);
    std::fs::write(&first_page, bytes).unwrap();
    let a = r.capture(&v).unwrap();
    assert!(a.ids().unwrap() == ids);
    let filtered = a.telemetry.mesh.as_ref().unwrap();
    assert_eq!(filtered.meshlets, stats.meshlets);
    assert!(filtered.occluded_meshlets > 0, "{filtered:?}");
    assert_eq!(filtered.culled, stats.culled + filtered.occluded_meshlets);
    assert!(filtered.triangles < stats.triangles);
    assert_eq!(a.data[&Ch::Depth], base.data[&Ch::Depth]);
    assert_eq!(a.data[&Ch::Rgb], base.data[&Ch::Rgb]);
    let mut far = v.clone();
    far.camera = Camera::look_at(
        position + DVec3::new(0., 0., -3000.),
        position,
        43.,
        319. / 211.,
    );
    let b = r.capture(&far).unwrap();
    b.verify().unwrap();
    let eviction = b.telemetry.mesh.as_ref().unwrap();
    assert!(eviction.evictions > 0);
    assert_eq!(eviction.resident_bytes, pinned);
    let c = r.capture(&v).unwrap();
    c.verify().unwrap();
    let back = c.telemetry.mesh.as_ref().unwrap();
    assert_eq!(back.reuploads, eviction.evictions);
    assert!(back.read_bytes > 0);
    assert!(c.ids().unwrap() == ids);
    eprintln!("return {back:?}");
    // A cluster hidden in one view can become visible immediately. Keep
    // history alive while the camera moves, then compare every frame with
    // indexed rendering, including groups that straddle page boundaries.
    let mut moving = Vec::new();
    for offset in [4., 2., 0., -2., -4., -6.] {
        let mut step = v.clone();
        step.camera = Camera::look_at(
            position + DVec3::new(offset, 0., -15.),
            position,
            43.,
            319. / 211.,
        );
        let actual = r.capture(&step).unwrap();
        actual.verify().unwrap();
        assert!(actual.telemetry.occlusion.unwrap().history_valid);
        step.reference = true;
        moving.push((step, actual));
    }
    for (step, actual) in moving {
        let indexed = r.capture(&step).unwrap();
        for ch in [Ch::EntityId, Ch::Depth, Ch::Rgb] {
            assert!(
                actual.data[&ch] == indexed.data[&ch],
                "{ch:?} at {:?}",
                step.camera
            );
        }
    }
    // Switching every frame must preserve Hi-Z history and resident pages
    // without staging any diagnostic pixel buffers for CPU visualization.
    let mut live = v.clone();
    live.fxaa = true;
    live.set_display(DisplayMode::Rgb);
    for id in 0..3 {
        r.submit(200 + id, &live).unwrap();
    }
    r.drain().unwrap();
    let modes = [
        DisplayMode::EntityId,
        DisplayMode::Albedo,
        DisplayMode::Normal,
        DisplayMode::Depth,
        DisplayMode::Bounds,
        DisplayMode::Overdraw,
        DisplayMode::Meshlets,
        DisplayMode::Lod,
        DisplayMode::Rgb,
    ];
    for (i, mode) in modes.iter().enumerate() {
        live.set_display(*mode);
        r.submit(203 + i as u64, &live).unwrap();
    }
    let results = r.drain().unwrap();
    assert_eq!(results.len(), modes.len());
    for (mode, f) in modes.iter().zip(results) {
        assert!(f.data.is_empty(), "{mode:?} read back pixels");
        assert!(f.telemetry.occlusion.unwrap().history_valid, "{mode:?}");
        let mesh = f.telemetry.mesh.unwrap();
        assert_eq!(mesh.uploads, 0, "{mode:?} reloaded pages");
        assert_eq!(mesh.evictions, 0, "{mode:?} dropped pages");
    }
    // The single instance stays visible. Only cluster culling can reduce
    // coverage here. Repeated frames must clear the counter every time.
    let after = live_heat::counts(&mut r, &live);
    assert_eq!(after, live_heat::counts(&mut r, &live));
    live.hi_z = false;
    live.virtual_geometry = false;
    let before = live_heat::counts(&mut r, &live);
    assert!(after.iter().zip(&before).all(|(a, b)| a <= b));
    assert!(after.iter().zip(&before).any(|(a, b)| a < b));
    assert!(after.iter().any(|&a| a > 0));
    // Restore the detailed page chain for the streaming/fence checks below.
    r.capture(&v).unwrap();
    // Realtime mode uploads no more than four fine pages per step. A frame
    // using a complete chain must keep it alive even if the next view moves away.
    v.capture = false;
    far.capture = false;
    let gate = r.hold().unwrap();
    r.submit(100, &v).unwrap();
    r.submit(101, &v).unwrap();
    r.submit(102, &far).unwrap();
    gate.release().unwrap();
    let results = r.drain().unwrap();
    let samples: Vec<_> = results
        .iter()
        .map(|f| f.telemetry.mesh.as_ref().unwrap())
        .collect();
    assert_eq!(samples[0].fallback_instances, 1);
    assert_eq!(samples[0].uploads, 5);
    assert_eq!(samples[1].fallback_instances, 0);
    assert_eq!(samples[2].pending_bytes, detail_pages as u64 * 65536);
    assert_eq!(samples[2].evictions, 0);
    r.submit(103, &far).unwrap();
    let resolved = r.drain().unwrap();
    let stats = resolved[0].telemetry.mesh.as_ref().unwrap();
    assert_eq!(stats.pending_bytes, 0);
    assert_eq!(stats.evictions as usize, detail_pages);

    let homes = districts.each_ref().map(|e| e.home_chunk);
    r.update(&districts, &homes, &Sources::default()).unwrap();
    v.capture = true;
    v.hi_z = false;
    v.lod_pixels = 1.;
    for (index, e) in districts.iter().enumerate() {
        v.camera = Camera::look_at(
            e.position + DVec3::new(0., 20., -15.),
            e.position,
            60.,
            319. / 211.,
        );
        v.reference = true;
        let indexed = r.capture(&v).unwrap();
        v.reference = false;
        let actual = r.capture(&v).unwrap();
        actual.verify().unwrap();
        let pixel = 105 * 319 + 159;
        let ids = actual.ids().unwrap();
        assert_eq!(&actual.mapping[&ids[pixel]], &e.entity_id);
        assert!(ids == indexed.ids().unwrap());
        let colors = &actual.data[&Ch::Albedo];
        assert!(*colors == indexed.data[&Ch::Albedo]);
        let paint: Vec<_> = colors
            .as_chunks::<16>()
            .0
            .iter()
            .filter(|pixel| {
                let rgba: [f32; 4] = bytemuck::pod_read_unaligned(*pixel);
                rgba[index] > 0.1 && rgba[1 - index] == 0. && rgba[2] == 0.
            })
            .collect();
        assert!(!paint.is_empty());
    }
    v.capture = false;
    let gate = r.hold().unwrap();
    r.submit(104, &v).unwrap();
    let bytes = r.mesh_bytes();
    assert!(bytes > 0);
    r.update_streaming(&Default::default()).unwrap();
    assert_eq!(r.mesh_bytes(), bytes);
    gate.release().unwrap();
    r.drain().unwrap();
    assert_eq!(r.mesh_bytes(), 0);
    let msgs = r.messages();
    assert!(msgs.is_empty(), "{msgs:#?}");
}
