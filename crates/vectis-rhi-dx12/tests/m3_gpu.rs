#![cfg(windows)]
#[path = "support/live_heat.rs"]
mod live_heat;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use vectis_math::{Camera, DVec3, OrthoCamera};
use vectis_protocol::{
    AdapterSelection, DiagnosticChannel as Ch, SnapshotEntityRecord, WorldBuildRequest,
};
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{Renderer, View};
use vectis_world::{load_baked_chunk, load_world_manifest, WorldManifest};

static DEVICE: Mutex<()> = Mutex::new(());
struct Fixture {
    _workspace: tempfile::TempDir,
    dir: PathBuf,
    manifest: WorldManifest,
    entities: Vec<SnapshotEntityRecord>,
}
fn fixture() -> std::rc::Rc<Fixture> {
    thread_local! {
        static WORLD:std::rc::Rc<Fixture> = std::rc::Rc::new({
        let workspace=tempfile::tempdir().unwrap();
        let root=workspace.path().join("world");
        let dir=root.join("cache");
        vectis_city::generate(&root,257).unwrap();
        vectis_baker::build_world(&WorldBuildRequest{world_file:root.join("world.vworld"),build_dir:dir.clone(),
            full_rebake:false,compile_shaders:false}).unwrap();
        let manifest=load_world_manifest(&dir,None).unwrap();
        let mut entities=Vec::new();
        for &coord in &manifest.chunks {
            let chunk=load_baked_chunk(&dir,&manifest,coord).unwrap().unwrap();
            entities.extend(chunk.instances.iter().map(|i|i.to_snapshot_record()));
        }
        entities.sort_by_key(|e|e.entity_id.clone());
        Fixture{_workspace:workspace,dir,manifest,entities}
        });
    }
    WORLD.with(std::rc::Rc::clone)
}
fn empty() -> (MutexGuard<'static, ()>, Renderer) {
    let lock = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let f = fixture();
    let library = Library::open(&f.dir, &f.manifest).unwrap();
    let r = Renderer::new(library, &AdapterSelection::Warp, true, false, 64 << 20).unwrap();
    (lock, r)
}
fn start() -> (MutexGuard<'static, ()>, Renderer) {
    let (lock, mut r) = empty();
    let f = fixture();
    r.update(&f.entities, &f.manifest.chunks, &Sources::default())
        .unwrap();
    (lock, r)
}
fn city() -> View {
    View::new(
        259,
        161,
        OrthoCamera::top_down(256., 100., 128., 32., 20., 0.5, 500.),
    )
    .all()
}
fn overview() -> View {
    View::new(
        319,
        211,
        Camera::look_at(
            DVec3::new(1024., 2200., 1024.),
            DVec3::new(1024., 0., 1024.),
            60.,
            319. / 211.,
        ),
    )
    .all()
}
fn clean(r: &Renderer) {
    let messages = r.messages();
    assert!(messages.is_empty(), "{messages:#?}");
}
#[test]
fn m3_graph_readback() {
    let (_lock, mut r) = start();
    let shot = r.capture(&city()).unwrap();
    clean(&r);
    shot.verify().unwrap();
    assert_eq!(shot.data.len(), 7);
    let ids = shot.ids().unwrap();
    assert_eq!(ids.len(), 259 * 161);
    assert_eq!(ids[0], 0);
    assert_eq!(shot.mapping[&ids[80 * 259 + 97]], "city_A");
    assert_eq!(shot.mapping[&ids[80 * 259 + 174]], "city_B");
    assert_eq!(shot.data[&Ch::Rgb].len(), 259 * 161 * 4);
}

fn floats(buf: &[u8], pixel: usize) -> [f32; 4] {
    std::array::from_fn(|i| {
        let start = pixel * 16 + i * 4;
        f32::from_le_bytes(buf[start..start + 4].try_into().unwrap())
    })
}
fn front() -> View {
    let mut cam = OrthoCamera::top_down(252., 6., 100., 16., 16., 0.1, 50.);
    cam.forward = vectis_math::Vec3::new(0., 0., 1.);
    cam.up = vectis_math::Vec3::new(0., 1., 0.);
    View::new(128, 128, cam).all()
}

#[test]
fn m3_scene_shared_upload() {
    let (_lock, mut r) = start();
    let first = r.capture(&city()).unwrap();
    first.verify().unwrap();
    let m = r.memory();
    assert_eq!(
        (
            m.geometry_uploads,
            m.texture_uploads,
            m.material_uploads,
            m.instance_uploads
        ),
        (5, 65, 65, 257)
    );
    let second = r.capture(&overview()).unwrap();
    second.verify().unwrap();
    assert_eq!(r.memory().upload_bytes, m.upload_bytes);
    assert_eq!(first.mapping, second.mapping);
    assert_eq!(second.telemetry.visible, 257);
    assert!(first.commands.iter().all(|c| c.count == 60));
    assert!(second.commands.iter().all(|c| c.count <= 72));
    assert!(second.commands.iter().any(|c| c.count == 36));
    assert!(second.commands.iter().any(|c| c.base != 0 && c.first != 0));
    clean(&r);
}

fn placed(id: &str, at: DVec3, scale: DVec3) -> SnapshotEntityRecord {
    let mut e = fixture()
        .entities
        .iter()
        .find(|e| e.entity_id.starts_with(id))
        .unwrap()
        .clone();
    e.position = at;
    e.half_extents = scale;
    e.aabb = vectis_math::Aabb64::from_center_half_extents(at, scale);
    e
}
#[test]
fn m3_scene_silhouette() {
    let (_lock, mut r) = empty();
    let e = placed("house_", DVec3::new(252., 6., 128.), DVec3::new(5., 6., 2.));
    r.update(
        std::slice::from_ref(&e),
        &[e.home_chunk],
        &Sources::default(),
    )
    .unwrap();
    let mut v = front();
    v.lod_pixels = 20.;
    let shot = r.capture(&v).unwrap();
    let ids = shot.ids().unwrap();
    assert_ne!(ids[17 * 128 + 64], 0);
    assert_eq!(
        ids[17 * 128 + 26],
        0,
        "roof silhouette must leave the AABB corner empty"
    );
    assert_ne!(ids[42 * 128 + 26], 0);
    let pixels = &shot.data[&Ch::Albedo];
    let colors = (32..96)
        .map(|x| floats(pixels, 60 * 128 + x)[0].to_bits())
        .collect::<std::collections::BTreeSet<_>>();
    assert!(colors.len() >= 3, "UV variation missing");
    assert_eq!(shot.commands[0].count, 48);
    v.lod_pixels = 110.;
    let far = r.capture(&v).unwrap();
    assert_ne!(far.ids().unwrap()[17 * 128 + 26], 0);
    assert_eq!(far.commands[0].count, 36);
    clean(&r);
}

#[test]
fn m3_cull_gpu_parity() {
    let (_lock, mut r) = start();
    for v in [city(), front(), overview(), city()] {
        let s = r.capture(&v).unwrap();
        s.verify().unwrap();
        assert_eq!(s.cpu, s.gpu);
        assert!(s.gpu.iter().all(|(_, l)| *l <= 1));
    }
    let v = View::new(
        217,
        157,
        Camera::look_at(
            DVec3::new(236., 17., 104.),
            DVec3::new(252., 5., 128.),
            54.,
            217. / 157.,
        ),
    )
    .all();
    let s = r.capture(&v).unwrap();
    s.verify().unwrap();
    assert!(s.telemetry.near > 0 && s.telemetry.near < s.telemetry.visible);
    assert!(s.telemetry.visible < 257);
    clean(&r);
}

#[test]
fn m3_cull_tail_reset() {
    let (_lock, mut r) = start();
    for cap in [257u32, 1, 0, 113, 257] {
        let mut v = overview();
        v.capacity = Some(cap);
        let s = r.capture(&v).unwrap();
        assert_eq!(s.gpu.len() as u32, cap);
        assert_eq!(s.telemetry.dropped, 257 - cap);
        assert_eq!(s.verify().is_ok(), cap == 257);
    }
    clean(&r);
}

#[test]
fn m3_indirect_draw_parity() {
    let (_lock, mut r) = start();
    for mut v in [city(), overview(), front()] {
        let g = r.capture(&v).unwrap();
        v.reference = true;
        let cpu = r.capture(&v).unwrap();
        for ch in [Ch::Rgb, Ch::EntityId, Ch::Depth] {
            assert!(g.data[&ch] == cpu.data[&ch], "draw mismatch {ch:?}");
        }
        assert_eq!(g.telemetry.triangles, cpu.telemetry.triangles);
        assert_eq!(g.commands.len(), cpu.cpu.len());
    }
    clean(&r);
}

#[test]
fn m3_indirect_empty_frame() {
    let (_lock, mut r) = start();
    let mut v = city();
    r.capture(&v).unwrap();
    v.camera.position.y = -10.;
    let empty = r.capture(&v).unwrap();
    assert!(empty.gpu.is_empty() && empty.cpu.is_empty());
    assert!(empty.ids().unwrap().iter().all(|id| *id == 0));
    assert_eq!(empty.telemetry.triangles, 0);
    assert!(empty.data[&Ch::OverdrawLod].iter().all(|&x| x == 0));
    r.update(&[], &[], &Sources::default()).unwrap();
    let empty = r.capture(&city()).unwrap();
    assert_eq!(empty.telemetry.instances, 0);
    assert_eq!(empty.telemetry.visible, 0);
    clean(&r);
}

#[test]
fn m3_retire_delayed_release() {
    let (_lock, mut r) = start();
    let v = city();
    r.capture(&v).unwrap();
    let report = r.verify_retirement(&v).unwrap();
    assert!(report.held < report.submitted && report.completed >= report.submitted);
    assert!(report.reclaimed_bytes >= 65 * 65536);
    assert!(report
        .transfers
        .iter()
        .any(|t| t.op == "release" && t.completed >= Some(t.fence)));
    clean(&r);
}
#[test]
fn m3_retire_reload() {
    let (_lock, mut r) = start();
    let v = front();
    let original = r.capture(&v).unwrap();
    let initial = r.memory().bytes;
    for _ in 0..3 {
        let f = r.verify_retirement(&v).unwrap();
        assert_eq!(f.transfers.iter().filter(|t| t.op == "release").count(), 65);
        assert_eq!(r.memory().bytes, initial);
        let reloaded = r.capture(&v).unwrap();
        assert!(original.data[&Ch::EntityId] == reloaded.data[&Ch::EntityId]);
        assert!(original.data[&Ch::Rgb] == reloaded.data[&Ch::Rgb]);
    }
    clean(&r);
}
#[test]
fn m3_buffers_linear_depth() {
    let (_lock, mut r) = start();
    let v = city();
    let f = v.camera.prepare(v.height, 55.).unwrap();
    let s = r.capture(&v).unwrap();
    for (x, want) in [(97, 88.), (174, 92.)] {
        let k = 80 * 259 + x;
        let depth = f32::from_le_bytes(s.data[&Ch::Depth][4 * k..4 * k + 4].try_into().unwrap());
        assert!((f.linear_depth(depth) - want).abs() < 0.001);
        assert_eq!(
            floats(&s.data[&Ch::Normal], k),
            [0., 1., 0., 1.],
            "landmark has a flat roof"
        );
    }
    assert_eq!(s.data[&Ch::Depth][..4], [0; 4]);
    let depth = r
        .capture(&View {
            channels: [Ch::Depth].into(),
            ..v
        })
        .unwrap();
    assert_eq!(depth.data.len(), 1);
    assert!(depth.data[&Ch::Depth] == s.data[&Ch::Depth]);
    clean(&r);
}

#[test]
fn m3_buffers_material_channels() {
    let (_lock, mut r) = start();
    let mut v = front();
    let a = r.capture(&v).unwrap();
    v.sun = Some([270., 8.]);
    let b = r.capture(&v).unwrap();
    for ch in [Ch::Albedo, Ch::Normal, Ch::Depth, Ch::EntityId] {
        assert!(a.data[&ch] == b.data[&ch]);
    }
    assert_eq!(
        floats(&a.data[&Ch::Normal], 64 * 128 + 64),
        [0., 0., -1., 1.]
    );
    assert_eq!(floats(&a.data[&Ch::Normal], 0), [0.; 4]);
    for ch in [Ch::Albedo, Ch::Normal, Ch::EntityId, Ch::Rgb] {
        v.channels = [ch].into();
        let s = r.capture(&v).unwrap();
        assert_eq!(s.data.len(), 1);
        assert!(s.data[&ch] == b.data[&ch]);
    }
    clean(&r);
}
#[test]
fn m3_overlays_bounds() {
    let (_lock, mut r) = start();
    let mut v = city();
    let shot = r.capture(&v).unwrap();
    let image = &shot.data[&Ch::WireframeBounds];
    let at = |x: usize, y: usize| &image[(y * 259 + x) * 4..(y * 259 + x) * 4 + 4];
    use vectis_render::diagnostics::{CELL, ENTITY};
    assert_eq!(at(129, 0), CELL);
    assert_eq!(at(129, 160), CELL);
    assert_eq!(at(89, 80), ENTITY);
    v.channels = [Ch::Rgb, Ch::EntityId, Ch::Depth].into();
    let regular = r.capture(&v).unwrap();
    for (ch, data) in regular.data {
        assert_eq!(&data, &shot.data[&ch]);
    }
    clean(&r);
}
#[test]
fn m3_overlays_heatmap() {
    let (_lock, mut r) = empty();
    let e = |id, x, y| placed(id, DVec3::new(x, y, 128.), DVec3::new(2., 2., 2.));
    let pair = [e("city_A", 251., 7.), e("city_B", 254., 2.)];
    r.update(&pair, &fixture().manifest.chunks, &Sources::default())
        .unwrap();
    let mut v = city();
    let s = r.capture(&v).unwrap();
    let fragments = |x: usize| {
        let offset = (80 * 259 + x) * 4;
        u32::from_le_bytes(
            s.data[&Ch::OverdrawLod][offset..offset + 4]
                .try_into()
                .unwrap(),
        )
    };
    assert_eq!(fragments(12), 0);
    assert_eq!(fragments(89), 2);
    assert_eq!(fragments(101), 4);
    assert_eq!(s.mapping[&s.ids().unwrap()[80 * 259 + 101]], "city_A");
    v.camera.position.x += 90.;
    let blank = r.capture(&v).unwrap();
    assert!(blank.data[&Ch::OverdrawLod].iter().all(|&x| x == 0));
    clean(&r);
}
#[test]
fn m3_overlays_lod_colors() {
    let (_lock, mut r) = start();
    let mut v = city();
    v.lod_colors = true;
    let close = r.capture(&v).unwrap();
    assert!(close.gpu.iter().all(|p| p.1 == 0));
    v.camera.projection = vectis_math::Projection::Ortho {
        width: 512.,
        height: 320.,
    };
    let far = r.capture(&v).unwrap();
    assert!(far.gpu.iter().all(|p| p.1 == 1));
    let levels = far.mapping.keys().map(|k| (*k, 1)).collect();
    let rgba = vectis_render::diagnostics::lod_image(&far.data[&Ch::EntityId], &levels).unwrap();
    assert!(rgba.as_chunks::<4>().0.contains(&[55, 173, 255, 255]));
    clean(&r);
}
#[test]
fn m3_verify_multi_view() {
    let (_lock, mut r) = start();
    let mut ids = Vec::new();
    for (v, i) in [(city(), 80 * 259 + 97), (front(), 64 * 128 + 64)] {
        let s = r.capture(&v).unwrap();
        s.verify().unwrap();
        ids.push(s.mapping[&s.ids().unwrap()[i]].clone());
        assert_eq!(s.data.len(), 7);
    }
    assert_eq!(ids, ["city_A", "city_A"]);
    clean(&r);
}
#[test]
fn m3_verify_invalid_mapping() {
    let (_lock, mut r) = start();
    let mut shot = r.capture(&city()).unwrap();
    let short = shot.ids().unwrap()[80 * 259 + 97];
    assert_eq!(shot.mapping.remove(&short).as_deref(), Some("city_A"));
    assert!(shot.verify().unwrap_err().to_string().contains("mapping"));
    clean(&r);
}

#[test]
fn m4_pbr_sun() {
    let (_lock, mut r) = start();
    let mut v = front();
    v.environment = false;
    v.sun = Some([90., 15.]);
    let dark = r.capture(&v).unwrap();
    let uploaded = r.memory().upload_bytes;
    v.sun = Some([270., 15.]);
    let bright = r.capture(&v).unwrap();
    let k = (64 * 128 + 64) * 4;
    for c in 0..3 {
        assert!(bright.data[&Ch::Rgb][k + c] > dark.data[&Ch::Rgb][k + c] + 20);
    }
    assert_eq!(r.memory().upload_bytes, uploaded);
    for ch in [Ch::Normal, Ch::Albedo, Ch::EntityId] {
        assert!(dark.data[&ch] == bright.data[&ch]);
    }
    clean(&r);
}

#[test]
fn m4_pbr_roughness() {
    let _lock = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = fixture().dir.parent().unwrap().join("samples");
    vectis_city::generate(&scratch, fixture().entities.len()).unwrap();
    let src = scratch.join("assets/landmark.gltf");
    let doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&src).unwrap()).unwrap();
    let dir = scratch.join("build");
    let sample = |rough: f64, metal: f64| {
        let mut data = doc.clone();
        let p = &mut data["materials"][0]["pbrMetallicRoughness"];
        p["roughnessFactor"] = rough.into();
        p["metallicFactor"] = metal.into();
        std::fs::write(&src, serde_json::to_vec(&data).unwrap()).unwrap();
        let report = vectis_baker::build_world(&WorldBuildRequest {
            world_file: scratch.join("world.vworld"),
            build_dir: dir.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap();
        let w = load_world_manifest(&dir, Some(&report.world_revision)).unwrap();
        let mut renderer = Renderer::new(
            Library::open(&dir, &w).unwrap(),
            &AdapterSelection::Warp,
            true,
            false,
            64 << 20,
        )
        .unwrap();
        renderer
            .update(&fixture().entities, &w.chunks, &Sources::default())
            .unwrap();
        let mut v = front();
        v.environment = false;
        v.exposure = 0.35;
        v.sun = Some([270., 0.]);
        let s = renderer.capture(&v).unwrap();
        clean(&renderer);
        let k = 64 * 128 + 64;
        let rgb = &s.data[&Ch::Rgb][4 * k..4 * k + 3];
        (
            rgb.to_vec(),
            floats(&s.data[&Ch::Albedo], k),
            report.geometries_written,
        )
    };
    let sharp = sample(0.18, 0.1);
    let dull = sample(0.91, 0.1);
    let metal = sample(0.91, 1.);
    assert_eq!(sharp.1, dull.1);
    assert_eq!(metal.1, dull.1);
    assert!(sharp.0[0] > dull.0[0] + 45);
    assert_ne!(metal.0, dull.0);
    assert_eq!(dull.2, 0);
    assert_eq!(metal.2, 0);
}

#[test]
fn m4_metrics_timestamp_ring() {
    let (_lock, mut r) = start();
    let mut v = city();
    v.capture = false;
    v.channels = [Ch::Rgb].into();
    r.prepare(&v).unwrap();
    let gate = r.hold().unwrap();
    for i in 11..14 {
        r.submit(i, &v).unwrap();
    }
    assert_eq!(r.completed(), 0);
    assert!(r.take_ready().unwrap().is_empty());
    gate.release().unwrap();
    for i in 14..22 {
        r.submit(i, &v).unwrap();
    }
    let frames = r.drain().unwrap();
    assert_eq!(frames.len(), 11);
    for (i, f) in frames.iter().enumerate() {
        let t = &f.telemetry;
        assert_eq!(t.frame, 11 + i as u64);
        assert!(t.gpu_ms > 0. && t.frequency > 0 && t.passes["opaque"] > 0.);
        assert!(t.passes.contains_key("cull") && !t.passes.contains_key("overdraw"));
        assert!(f.data.is_empty() && f.cpu.is_empty() && f.commands.is_empty());
        assert_eq!(t.visible, 2);
    }
    clean(&r);
}
#[test]
fn m4_high_overview() {
    let (_lock, mut r) = start();
    let mut v = overview();
    let sampled = r.capture(&v).unwrap();
    assert_eq!(sampled.telemetry.visible, 257);
    assert!(sampled.telemetry.triangles >= 257 * 12);
    assert!(sampled.ids().unwrap().iter().any(|&id| id > 0));
    v.capture = false;
    v.channels = [Ch::Rgb].into();
    r.submit(10, &v).unwrap();
    let benchmark = r.drain().unwrap().pop().unwrap();
    assert_eq!(sampled.telemetry.visible, benchmark.telemetry.visible);
    assert_eq!(sampled.telemetry.triangles, benchmark.telemetry.triangles);
    assert!(benchmark.data.is_empty());
    clean(&r);
}
#[test]
fn m4_high_quality() {
    let (_lock, mut r) = start();
    let mut v = overview();
    let low = r.capture(&v).unwrap();
    v.lod_pixels = 0.25;
    let high = r.capture(&v).unwrap();
    assert_eq!(high.telemetry.visible, low.telemetry.visible);
    assert!(high.telemetry.triangles > low.telemetry.triangles);
    assert!(high.telemetry.near > low.telemetry.near);
    v.environment = false;
    let no_sky = r.capture(&v).unwrap();
    assert!(no_sky.data[&Ch::Rgb] != high.data[&Ch::Rgb]);
    assert!(no_sky.data[&Ch::EntityId] == high.data[&Ch::EntityId]);
    clean(&r);
}

/// Camera volume x,z=[120,136], y=[32,62]. Six tangent unit boxes must
/// survive. Six others, each another quarter metre outside, must be removed.
#[test]
fn m3_cull_all_planes_and_equal_lod() {
    let (_guard, mut r) = empty();
    let world = fixture();
    let mut buildings = world
        .entities
        .iter()
        .filter(|e| e.entity_id.starts_with("house_"))
        .cloned();
    let mut records = Vec::new();
    let mut expected = Vec::new();
    for delta in [0., 0.25] {
        for center in [
            [119. - delta, 50., 128.],
            [137. + delta, 50., 128.],
            [128., 50., 119. - delta],
            [128., 50., 137. + delta],
            [128., 63. + delta, 128.],
            [128., 31. - delta, 128.],
        ] {
            let mut instance = buildings.next().unwrap();
            instance.home_chunk = vectis_math::ChunkCoord::new(0, 0);
            instance.position = DVec3::new(center[0], center[1], center[2]);
            instance.half_extents = DVec3::new(1., 1., 1.);
            instance.aabb = vectis_math::Aabb64::from_center_half_extents(
                instance.position,
                instance.half_extents,
            );
            if delta == 0. {
                expected.push((instance.entity_id.clone(), 0));
            }
            records.push(instance);
        }
    }
    r.update(&records, &world.manifest.chunks, &Sources::default())
        .unwrap();
    let mut view = View::new(
        128,
        128,
        OrthoCamera::top_down(128., 64., 128., 16., 16., 2., 32.),
    );
    view.lod_pixels = 16.;
    expected.sort();
    for _ in 0..2 {
        let f = r.capture(&view).unwrap();
        f.verify().unwrap();
        assert_eq!(f.gpu, expected);
    }
    view.lod_pixels = 17.;
    let f = r.capture(&view).unwrap();
    f.verify().unwrap();
    assert_eq!(f.telemetry.visible, 6);
    assert_eq!(f.telemetry.near, 1, "the near-plane contact stays detailed");
    assert!(f.gpu.contains(&(records[4].entity_id.clone(), 0)));
    clean(&r);
}

#[test]
fn m3_buffers_sloped_roof_inverse_transpose() {
    let (_guard, mut r) = empty();
    let e = placed("house_", DVec3::new(252., 6., 128.), DVec3::new(5., 6., 2.));
    r.update(
        std::slice::from_ref(&e),
        &[e.home_chunk],
        &Sources::default(),
    )
    .unwrap();
    let mut v = View::new(
        193,
        127,
        OrthoCamera::top_down(252., 40., 128., 16., 8., 0.1, 100.),
    )
    .all();
    v.lod_pixels = 1.;
    let shot = r.capture(&v).unwrap();
    let slope = (1. - 0.625) * 6.0_f32 / 5.;
    let inv = (1. + slope * slope).sqrt().recip();
    for (col, sign) in [(68, -1.), (124, 1.)] {
        let i = 63 * 193 + col;
        let n = floats(&shot.data[&Ch::Normal], i);
        assert_ne!(shot.ids().unwrap()[i], 0);
        for (actual, want) in n.into_iter().zip([sign * slope * inv, inv, 0., 1.]) {
            assert!((actual - want).abs() < 2e-5, "normal {n:?} at column {col}");
        }
    }
    clean(&r);
}

#[test]
fn m3_scene_same_id_updated_without_stale_slots() {
    let (_guard, mut r) = empty();
    let mut e = placed("house_", DVec3::new(252., 6., 128.), DVec3::new(2., 6., 2.));
    let update = |r: &mut Renderer, e: &SnapshotEntityRecord| {
        r.update(
            std::slice::from_ref(e),
            &[e.home_chunk],
            &Sources::default(),
        )
        .unwrap();
    };
    update(&mut r, &e);
    let before = r.capture(&front()).unwrap();
    let k = 64 * 128 + 64;
    let id = before.ids().unwrap()[k];
    assert_ne!(id, 0);
    let bytes = r.memory().upload_bytes;
    update(&mut r, &e);
    assert_eq!(r.memory().upload_bytes, bytes);
    let hold = r.hold().unwrap();
    r.submit(42, &front()).unwrap();
    e.position.x += 5.;
    e.aabb = vectis_math::Aabb64::from_center_half_extents(e.position, e.half_extents);
    update(&mut r, &e);
    assert!(r.memory().pending > 0);
    hold.release().unwrap();
    let old = r.drain().unwrap();
    assert_eq!(old[0].ids().unwrap()[k], id);
    let after = r.capture(&front()).unwrap();
    let ids = after.ids().unwrap();
    assert_eq!(ids[k], 0);
    assert!(ids.contains(&id));
    assert_eq!(r.memory().instance_uploads, 2);
    clean(&r);
}

#[test]
fn m4_shadow_and_atmosphere_are_color_only() {
    let (_guard, mut r) = empty();
    let building = placed("city_A", DVec3::new(252., 6., 128.), DVec3::new(1., 6., 1.));
    r.update(
        std::slice::from_ref(&building),
        &[building.home_chunk],
        &Sources::default(),
    )
    .unwrap();
    let mut v = View::new(
        192,
        192,
        OrthoCamera::top_down(252., 80., 128., 32., 32., 0.1, 160.),
    )
    .all();
    v.sun = Some([0., 45.]);
    let base = r.capture(&v).unwrap();
    let unchanged = |f: &vectis_rhi_dx12::city::FrameResult| {
        f.verify().unwrap();
        for c in [
            Ch::Normal,
            Ch::Albedo,
            Ch::Depth,
            Ch::EntityId,
            Ch::OverdrawLod,
            Ch::WireframeBounds,
        ] {
            assert!(base.data[&c] == f.data[&c], "changed {c:?}");
        }
    };
    v.shadows = true;
    let shadow = r.capture(&v).unwrap();
    unchanged(&shadow);
    for k in ["sun_reset", "sun_cull", "sun_depth"] {
        assert!(shadow.telemetry.passes.contains_key(k));
        assert!(!base.telemetry.passes.contains_key(k));
    }
    let west = (96 * 192 + 60) * 4;
    let east = (96 * 192 + 132) * 4;
    // A 12 m tower under a 45-degree light from +X must shade the ground at -6 m.
    assert!(shadow.data[&Ch::Rgb][west] + 15 < base.data[&Ch::Rgb][west]);
    assert_eq!(shadow.data[&Ch::Rgb][east], base.data[&Ch::Rgb][east]);
    v.sun = Some([180., 45.]);
    let flipped = r.capture(&v).unwrap();
    unchanged(&flipped);
    assert!(flipped.data[&Ch::Rgb][east] + 15 < base.data[&Ch::Rgb][east]);
    assert_eq!(flipped.data[&Ch::Rgb][west], base.data[&Ch::Rgb][west]);
    v.sun = Some([0., 45.]);
    v.physical_sky = true;
    let combined = r.capture(&v).unwrap();
    unchanged(&combined);
    v.shadows = false;
    let atmosphere = r.capture(&v).unwrap();
    unchanged(&atmosphere);
    assert!(atmosphere.telemetry.passes.contains_key("atmosphere"));
    assert!(atmosphere.data[&Ch::Rgb] != base.data[&Ch::Rgb]);
    assert!(combined.data[&Ch::Rgb][west] + 10 < atmosphere.data[&Ch::Rgb][west]);
    v.channels = [Ch::Normal].into();
    v.shadows = true;
    let normals = r.capture(&v).unwrap();
    assert!(!normals.telemetry.passes.contains_key("sun_depth"));
    assert!(!normals.telemetry.passes.contains_key("atmosphere"));
    clean(&r);
}

#[test]
fn m4_sky_view_changes_with_sun() {
    let (_guard, mut r) = empty();
    let p = DVec3::new(0., 80., 0.);
    let mut v = View::new(
        137,
        97,
        Camera::look_at(p, p + DVec3::new(10., 8., 3.), 48., 137. / 97.),
    );
    v.physical_sky = true;
    v.sun = Some([35., 60.]);
    let noon = r.capture(&v).unwrap();
    v.sun = Some([35., 6.]);
    let evening = r.capture(&v).unwrap();
    assert!(noon.data[&Ch::Rgb] != evening.data[&Ch::Rgb]);
    for f in [&noon, &evening] {
        let image = f.data[&Ch::Rgb].as_chunks::<4>().0;
        assert!(image.iter().all(|p| p[3] == 255));
        assert!(image.iter().filter(|p| p[2] > 20 && p[0] < 250).count() > image.len() / 2);
        assert!(
            image.iter().map(|p| p[0]).max().unwrap() - image.iter().map(|p| p[0]).min().unwrap()
                > 10
        );
    }
    clean(&r);
}

fn occlusion_pair(r: &mut Renderer, x: f64) {
    let a = placed("city_A", DVec3::new(x, 6., 112.), DVec3::new(4.7, 6., 1.));
    let b = placed(
        "city_B",
        DVec3::new(252., 6., 128.),
        DVec3::new(0.9, 0.9, 0.9),
    );
    r.update(&[a, b], &fixture().manifest.chunks, &Sources::default())
        .unwrap();
}
fn assert_same_targets(
    a: &vectis_rhi_dx12::city::FrameResult,
    b: &vectis_rhi_dx12::city::FrameResult,
) {
    a.verify().unwrap();
    b.verify().unwrap();
    assert_eq!(a.gpu, b.gpu);
    for (ch, expected) in &a.data {
        let pixels = &b.data[ch];
        assert_eq!(pixels.len(), expected.len());
        let unexpected = expected.iter().zip(pixels).position(|(x, y)| x != y);
        assert_eq!(unexpected, None, "first differing byte for {ch:?}");
    }
}
#[test]
fn live_heat_tracks_hiz_rejection_and_late_recovery() {
    let (_guard, mut r) = empty();
    let mut v = front();
    v.hi_z = true;
    occlusion_pair(&mut r, 252.);
    let center = ((v.height / 2) * v.width + v.width / 2) as usize;
    // Two single-sided boxes contribute one front face each on the cold frame.
    assert_eq!(live_heat::counts(&mut r, &v)[center], 2);
    assert_eq!(live_heat::counts(&mut r, &v)[center], 1);
    // B is hidden in history but exposed on this frame. Its front face
    // must be counted via the late stream, without a frame of delay.
    occlusion_pair(&mut r, 245.);
    assert_eq!(live_heat::counts(&mut r, &v)[center], 1);
    occlusion_pair(&mut r, 252.);
    v.hi_z = false;
    assert_eq!(live_heat::counts(&mut r, &v)[center], 2);
    clean(&r);
}

#[test]
fn m4_hiz_clips_all_four_screen_edges_and_recovers() {
    let (_guard, mut r) = empty();
    let mut v = front();
    v.width = 137;
    v.height = 97;
    for (x, y) in [(7.7, 0.), (-7.7, 0.), (0., 7.7), (0., -7.7)] {
        let a = placed(
            "city_A",
            DVec3::new(252., 6., 112.),
            DVec3::new(11., 11., 1.),
        );
        let b = placed(
            "city_B",
            DVec3::new(252. + x, 6. + y, 128.),
            DVec3::new(1., 1., 1.),
        );
        r.update(
            &[a, b.clone()],
            &fixture().manifest.chunks,
            &Sources::default(),
        )
        .unwrap();
        v.hi_z = false;
        let reference = r.capture(&v).unwrap();
        v.hi_z = true;
        r.capture(&v).unwrap();
        let hidden = r.capture(&v).unwrap();
        assert_eq!(
            hidden.telemetry.occlusion.unwrap().culled,
            1,
            "edge {x} {y}"
        );
        assert_same_targets(&reference, &hidden);
        r.update(&[b], &fixture().manifest.chunks, &Sources::default())
            .unwrap();
        let exposed = r.capture(&v).unwrap();
        assert_eq!(exposed.telemetry.occlusion.unwrap().recovered, 1);
        v.hi_z = false;
        assert_same_targets(&r.capture(&v).unwrap(), &exposed);
    }
    clean(&r);
}

#[test]
fn m4_hiz_occluder_moves_retest() {
    let (_guard, mut r) = empty();
    let mut v = front();
    v.hi_z = true;
    v.width = 137;
    v.height = 97;
    occlusion_pair(&mut r, 252.);
    let first = r.capture(&v).unwrap();
    let populated = r.capture(&v).unwrap();
    let a = first.telemetry.occlusion.unwrap();
    let b = populated.telemetry.occlusion.unwrap();
    assert!(!a.history_valid && a.submitted == 2);
    assert!(b.history_valid && b.culled == 1 && b.submitted == 1);
    assert!(b.triangles < populated.telemetry.triangles);
    assert_same_targets(&first, &populated);
    // Move the near tower in the current frame. The old depth still covers B.
    occlusion_pair(&mut r, 245.);
    let moved = r.capture(&v).unwrap();
    let z = moved.telemetry.occlusion.unwrap();
    assert_eq!(
        (z.candidates, z.recovered, z.culled, z.submitted),
        (1, 1, 0, 2)
    );
    let k = (v.height / 2 * v.width + v.width / 2) as usize;
    assert_eq!(moved.mapping[&moved.ids().unwrap()[k]], "city_B");
    v.hi_z = false;
    let reference = r.capture(&v).unwrap();
    assert_same_targets(&reference, &moved);
    occlusion_pair(&mut r, 252.);
    assert_same_targets(&r.capture(&v).unwrap(), &populated);
    clean(&r);
}
#[test]
fn m4_hiz_camera_cut_teleport_ring() {
    let (_guard, mut r) = empty();
    occlusion_pair(&mut r, 252.);
    let mut v = front();
    v.camera = Camera::look_at(
        DVec3::new(252., 6., 100.),
        DVec3::new(252., 6., 128.),
        70.,
        1.,
    );
    v.hi_z = true;
    let mut side = v.clone();
    side.camera.position.x += 12.;
    let mut cut = side.clone();
    cut.camera = Camera::look_at(
        DVec3::new(264., 6., 112.),
        DVec3::new(252., 6., 112.),
        70.,
        1.,
    );
    let mut jump = cut.clone();
    jump.camera.position.x += 84.;
    let mut resized = jump.clone();
    resized.width += 3;
    let views = [&v, &v, &side, &cut, &jump, &resized];
    // Three submissions in flight. No readback can seed frame-to-frame history.
    let gate = r.hold().unwrap();
    for (i, view) in views[..3].iter().enumerate() {
        r.submit(i as u64, view).unwrap();
    }
    gate.release().unwrap();
    for (i, view) in views.iter().enumerate().skip(3) {
        r.submit(i as u64, view).unwrap();
    }
    let frames = r.drain().unwrap();
    assert_eq!(frames.len(), views.len());
    assert_eq!(frames[1].telemetry.occlusion.unwrap().culled, 1);
    assert_eq!(frames[2].telemetry.occlusion.unwrap().recovered, 1);
    for (i, (f, view)) in frames.iter().zip(views).enumerate() {
        assert_eq!(f.telemetry.frame, i as u64);
        assert_eq!(
            f.telemetry.occlusion.unwrap().history_valid,
            matches!(i, 1 | 2)
        );
        let reference = r
            .capture(&View {
                hi_z: false,
                ..view.clone()
            })
            .unwrap();
        assert_same_targets(&reference, f);
    }
    clean(&r);
}

#[test]
fn m4_skyline_generated_lods_and_texture_mips() {
    let _guard = DEVICE.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = tempfile::tempdir().unwrap();
    let root = scratch.path().join("skyline");
    let dir = scratch.path().join("cache");
    vectis_city::generate_with_skyline(&root, 1024, true).unwrap();
    let request = WorldBuildRequest {
        world_file: root.join("world.vworld"),
        build_dir: dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    };
    let baked = vectis_baker::build_world(&request).unwrap();
    assert_eq!((baked.total_entities, baked.total_chunks), (1024, 64));
    let world = load_world_manifest(&dir, Some(&baked.world_revision)).unwrap();
    let mut entities = Vec::new();
    for &coord in &world.chunks {
        let c = load_baked_chunk(&dir, &world, coord).unwrap().unwrap();
        entities.extend(c.instances.iter().map(|i| i.to_snapshot_record()));
    }
    assert_eq!(entities.len(), 1024);
    let library = Library::open(&dir, &world).unwrap();
    let catalog = &library.catalog;
    assert_eq!((catalog.geometries.len(), catalog.textures.len()), (8, 70));
    for kind in ["loft", "quartz", "glass", "crown", "tree"] {
        assert!(catalog.assets.contains_key(&format!("assets/{kind}.gltf")));
    }
    let image_bytes = catalog
        .textures
        .values()
        .map(|t| {
            let (mut w, mut h) = (t.width, t.height);
            let mut n = 0u64;
            loop {
                n += w as u64 * h as u64 * 4;
                if w == 1 && h == 1 {
                    break;
                }
                w = (w / 2).max(1);
                h = (h / 2).max(1);
            }
            n
        })
        .sum::<u64>();
    let mut r = Renderer::new(library, &AdapterSelection::Warp, true, false, 64 << 20).unwrap();
    r.update(&entities, &world.chunks, &Sources::default())
        .unwrap();
    let mut v = overview();
    v.lod_pixels = 6.;
    v.hi_z = true;
    let a = r.capture(&v).unwrap();
    let b = r.capture(&v).unwrap();
    assert_same_targets(&a, &b);
    assert_eq!(a.telemetry.visible, 1024);
    assert!(a.telemetry.near > 0 && a.telemetry.near < 1024);
    let uploads = r.transfers();
    assert_eq!(uploads.len(), 70);
    assert_eq!(uploads.iter().map(|u| u.bytes).sum::<u64>(), image_bytes);
    clean(&r);
}

#[test]
fn m10_weather_advects_without_touching_diagnostics() {
    let (_guard, mut r) = start();
    let eye = DVec3::new(1024., 72., 1024.);
    let mut view = View::new(
        141,
        85,
        Camera::look_at(eye, eye + DVec3::new(0., 0.28, 1.), 82., 141. / 85.),
    )
    .all();
    view.physical_sky = true;
    let clear = r.capture(&view).unwrap();
    let weather = vectis_protocol::Weather {
        enabled: true,
        coverage: 0.63,
        seed: 91,
        time_seconds: 23.5,
        transition: None,
    };
    view.weather = weather;
    let clouds = r.capture(&view).unwrap();
    let advance = |a: &[u8], b: &[u8]| {
        a.as_chunks::<4>()
            .0
            .iter()
            .zip(b.as_chunks::<4>().0)
            .filter(|(x, y)| x[..3].iter().zip(&y[..3]).any(|(i, j)| i.abs_diff(*j) > 2))
            .count()
    };
    let ids = clouds.ids().unwrap();
    assert!(ids.iter().any(|&id| id != 0));
    assert!(ids.contains(&0));
    let compare = |a: &vectis_rhi_dx12::city::FrameResult,
                   b: &vectis_rhi_dx12::city::FrameResult| {
        a.verify().unwrap();
        b.verify().unwrap();
        assert!(advance(&a.data[&Ch::Rgb], &b.data[&Ch::Rgb]) > ids.len() / 50);
        for &ch in a.data.keys().filter(|&&ch| ch != Ch::Rgb) {
            assert!(a.data[&ch] == b.data[&ch], "weather changed {ch:?}");
        }
    };
    compare(&clear, &clouds);
    view.weather = weather.at_tick(60 * 35);
    compare(&clouds, &r.capture(&view).unwrap());
    view.weather = vectis_protocol::Weather {
        seed: 92,
        ..weather
    };
    compare(&clouds, &r.capture(&view).unwrap());
    view.weather = vectis_protocol::Weather {
        coverage: 0.,
        ..weather
    };
    assert_same_targets(&clear, &r.capture(&view).unwrap());
    view.weather = weather;
    assert_same_targets(&clouds, &r.capture(&view).unwrap());
    clean(&r);
}

#[test]
fn m10_cloud_layer_inside_above_and_below() {
    let (_guard, mut r) = empty();
    let weather = vectis_protocol::Weather {
        enabled: true,
        coverage: 0.82,
        ..Default::default()
    };
    for (altitude, dy) in [(80., 1.), (1550., 0.), (3200., -1.)] {
        let eye = DVec3::new(-1024., altitude, -512.);
        let mut view = View::new(
            121,
            61,
            Camera::look_at(eye, eye + DVec3::new(0., dy, 1.), 75., 121. / 61.),
        );
        let base = r.capture(&view).unwrap();
        view.weather = weather;
        let cloudy = r.capture(&view).unwrap();
        for pass in ["cloud_lattice", "cloud_integrate"] {
            assert!(!base.telemetry.passes.contains_key(pass));
            assert!(cloudy.telemetry.passes.contains_key(pass));
        }
        let rgb = &cloudy.data[&Ch::Rgb];
        assert!(rgb != &base.data[&Ch::Rgb], "no cloud at {altitude} m");
        assert!(rgb.as_chunks::<4>().0.iter().all(|p| p[3] == 255));
        // Advecting both the field and the camera by the same distance
        // preserves all sky radiance for a view looking above the horizon.
        if altitude == 80. {
            view.weather = weather.at_tick(60);
            view.camera.position = eye + DVec3::new(12., 0., 4.);
            let shifted = r.capture(&view).unwrap();
            assert!(shifted.data[&Ch::Rgb] == *rgb);
        }
    }
    clean(&r);
}

#[test]
fn cloud_columns_are_rebuilt_after_camera_cuts() {
    let (_guard, mut r) = start();
    let eye = DVec3::new(1024., 1480., 1024.);
    let mut v = View::new(
        143,
        87,
        Camera::look_at(eye, eye - DVec3::new(0., 1., 0.), 60., 143. / 87.),
    )
    .all();
    v.physical_sky = true;
    v.weather.enabled = true;
    v.weather.coverage = 0.65;
    let first = r.capture(&v).unwrap();
    let mut other = v.clone();
    other.weather.seed = other.weather.seed.wrapping_add(1);
    let second = r.capture(&other).unwrap();
    assert!(first.data[&Ch::Rgb] != second.data[&Ch::Rgb]);
    for ch in first.data.keys().filter(|&&ch| ch != Ch::Rgb) {
        assert!(first.data[ch] == second.data[ch]);
    }
    other.camera.position.y = 24.;
    r.capture(&other).unwrap().verify().unwrap();
    assert_same_targets(&first, &r.capture(&v).unwrap());
    other.channels = [Ch::EntityId].into();
    let ids = r.capture(&other).unwrap();
    assert!(!ids.telemetry.passes.contains_key("cloud_integrate"));
    assert!(!ids.telemetry.passes.contains_key("cloud_lattice"));
    clean(&r);
}
