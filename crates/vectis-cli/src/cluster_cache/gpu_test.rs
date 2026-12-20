use super::*;
use serde_json::json;
use vectis_baker::meshlet::PAGE_BYTES;
use vectis_math::{Camera, DVec3};
use vectis_protocol::{AdapterSelection, DiagnosticChannel as Ch};
use vectis_render::{metrics::MeshStats, scene::Sources};
use vectis_rhi_dx12::{
    city::{DisplayMode, Renderer, View},
    discover_dxc, enumerate_adapters,
};

// A tessellated plane has an invariant silhouette and depth at every valid cut.
// Keep it indexed so the importer sees shared boundaries between meshlets.
fn plane(path: &Path) -> Result<()> {
    let mut data = Vec::new();
    const N: u32 = 32;
    for y in 0..=N {
        for x in 0..=N {
            let p = [x as f32 / 16. - 1., y as f32 / 16. - 1., 0.];
            data.extend(p.into_iter().flat_map(f32::to_le_bytes));
            data.extend([0., 0., 1.].into_iter().flat_map(f32::to_le_bytes));
        }
    }
    let offset = data.len();
    for y in 0..N {
        for x in 0..N {
            let i = y * (N + 1) + x;
            data.extend(
                [i, i + 1, i + N + 1, i + N + 1, i + 1, i + N + 2]
                    .into_iter()
                    .flat_map(u32::to_le_bytes),
            );
        }
    }
    fs::write(path.join("plane.bin"), &data)?;
    fs::write(
        path.join("plane.gltf"),
        serde_json::to_vec(&json!({
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0]}],
            "nodes":[{"mesh":0}], "meshes":[{"primitives":[{"attributes":{"POSITION":0,"NORMAL":2},"indices":1,"material":0}]}],
            "buffers":[{"uri":"plane.bin","byteLength":data.len()}],
            "bufferViews":[{"buffer":0,"byteLength":offset,"byteStride":24},{"buffer":0,"byteOffset":offset,"byteLength":data.len()-offset}],
            "accessors":[
                {"bufferView":0,"componentType":5126,"count":(N+1)*(N+1),"type":"VEC3","min":[-1,-1,0],"max":[1,1,0]},
                {"bufferView":1,"componentType":5125,"count":6*N*N,"type":"SCALAR"},
                {"bufferView":0,"byteOffset":12,"componentType":5126,"count":(N+1)*(N+1),"type":"VEC3"}
            ],"materials":[{}]
        }))?,
    )?;
    fs::write(
        path.join("test.vlayer"),
        r#"schema_version 1
entity "grid" {
    asset "plane.gltf"
    position x=128.0 y=4.0 z=128.0
    half_extents x=1.0 y=1.0 z=1.0
    color r=1.0 g=1.0 b=1.0
}
"#,
    )?;
    fs::write(
        path.join("test.vworld"),
        r#"schema_version 1
chunk_size 256.0
units "meters"
lighting {
    sun_angle azimuth=90.0 elevation=30.0
}
layers {
    layer "base" path="test.vlayer"
}
"#,
    )?;
    Ok(())
}

fn plane_view(at: DVec3, z: f64, error: f32, budget: Option<u64>) -> View {
    let mut v = View::new(
        259,
        233,
        Camera::look_at(at + DVec3::new(0., 0., z), at, 50., 259. / 233.),
    );
    v.channels = [Ch::Depth, Ch::EntityId, Ch::Rgb].into();
    v.environment = false;
    v.hi_z = true;
    if let Some(bytes) = budget {
        v.virtual_geometry = true;
        v.mesh_budget = bytes;
    }
    crate::gpu::ClusterOptions {
        cluster_lod: true,
        lod_error: Some(error),
    }
    .apply(&mut v);
    v
}

// Live views load only guaranteed coverage synchronously. Compare their first
// and converged cuts with the independently verified captures at both budgets.
fn check_live_prefetch(
    r: &mut Renderer,
    mut v: View,
    fallback: &MeshStats,
    full: &MeshStats,
) -> Result<()> {
    use std::time::{Duration, Instant};
    v.set_display(DisplayMode::Rgb);
    let mut next = || -> Result<MeshStats> {
        r.submit(r.submitted() + 1, &v)?;
        let mut frames = r.drain()?;
        assert_eq!(frames.len(), 1);
        let frame = frames.pop().unwrap();
        assert!(frame.data.is_empty());
        let stats = frame.telemetry.mesh.unwrap();
        assert!(stats.streaming && stats.triangles > 0);
        assert_eq!(stats.requested_pages, full.requested_pages);
        assert!(stats.resident_bytes <= v.mesh_budget);
        Ok(stats)
    };
    let mut stats = next()?;
    assert_eq!(stats.uploads, stats.required_pages);
    assert_eq!(stats.missing_pages, fallback.missing_pages);
    assert_eq!(stats.lod_histogram, fallback.lod_histogram);
    let start = Instant::now();
    let mut count = 1;
    while stats.missing_pages > 0 {
        ensure!(
            start.elapsed() < Duration::from_secs(10),
            "prefetch stalled: {stats:?}"
        );
        let previous = stats.missing_pages;
        stats = next()?;
        assert!(stats.missing_pages <= previous);
        count += 1;
    }
    eprintln!("live prefetch converged in {count} frames: {stats:?}");
    assert_eq!(stats.fallback_groups, 0);
    assert_eq!(stats.triangles, full.triangles);
    assert_eq!(stats.lod_histogram, full.lod_histogram);
    let cached = next()?;
    assert_eq!(
        (cached.traversal_groups, cached.uploads, cached.read_bytes),
        (0, 0, 0)
    );
    assert_eq!(cached.lod_histogram, full.lod_histogram);
    Ok(())
}

#[test]
fn automatic_lod_keeps_plane_covered_across_moving_cuts() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    plane(tmp.path())?;
    let dir = tmp.path().join("build");
    let world = crate::gpu::bake(&tmp.path().join("test.vworld"), &dir)?;
    let mut lib = Library::open(&dir, &world)?;
    prepare(&mut lib)?;
    let nodes = lib.cluster_lods.iter().find(|ns| !ns.is_empty()).unwrap();
    assert!(nodes.iter().any(|n| n.level >= 2));
    // One page must cover every root but cannot hold the full-resolution cut.
    assert!(nodes
        .iter()
        .take(CLUSTERS_PER_PAGE)
        .any(|n| n.parent.is_none()));
    assert!(nodes
        .iter()
        .skip(CLUSTERS_PER_PAGE)
        .all(|n| n.parent.is_some()));
    assert!(nodes.iter().filter(|n| n.level == 0).count() > CLUSTERS_PER_PAGE);
    let groups = nodes.chunk_by(|a, b| a.group == b.group).count() as u32;
    let mut cached = Library::open(&dir, &world)?;
    prepare(&mut cached)?;
    assert_eq!(lib.mesh_pages, cached.mesh_pages);
    let _guard = crate::gpu::TEST_DEVICE
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let dxc = discover_dxc()?;
    let Some(device) = enumerate_adapters(true, Some(&dxc), true)?
        .into_iter()
        .find(|a| {
            !a.is_software
                && a.capabilities
                    .as_ref()
                    .is_some_and(|c| c.supports_mesh_shaders && c.supports_bindless_compute_probe)
        })
    else {
        eprintln!("Skipping GPU cuts: no hardware mesh shaders");
        return Ok(());
    };
    eprintln!("Cluster LOD on {}", device.name);
    let mut r = Renderer::new(
        cached,
        &AdapterSelection::Luid { luid: device.luid },
        true,
        true,
        64 << 20,
    )?;
    let (records, _) = crate::gpu::records_with_rotations(&dir, &world)?;
    r.update(&records, &world.chunks, &Sources::default())?;
    let at = records[0].position;
    let mut frames = Vec::new();
    let mut capture = |z, error, budget: Option<u64>| -> Result<MeshStats> {
        let mut v = plane_view(at, z, error, budget);
        let frame = r.capture(&v)?;
        frame.verify()?;
        let stats = frame.telemetry.mesh.clone().unwrap();
        eprintln!("distance {z} error {error} budget {budget:?}: {stats:?}");
        assert_eq!(stats.streaming, budget.is_some());
        if let Some(bytes) = budget {
            assert_eq!(stats.required_pages, 1);
            assert!(stats.resident_bytes > 0 && stats.resident_bytes <= bytes);
            assert!(stats.page_table_bytes > 0);
            assert_eq!(stats.hierarchy_groups, groups);
            assert!((1..=groups).contains(&stats.traversal_groups));
        }
        assert!(frame.ids()?.iter().any(|&i| i != 0));
        v.reference = true;
        frames.push((v, frame));
        Ok(stats)
    };
    for (index, z) in [3., 4., 8., 16., 8., 4., 3.].into_iter().enumerate() {
        let error = if index == 0 || index == 6 { 0. } else { 2. };
        let stats = capture(z, error, None)?;
        assert!(stats.lod_skipped > 0);
        if error == 0. {
            assert_eq!(stats.triangles, 2048);
            assert!(stats.lod_histogram[1..].iter().all(|&n| n == 0));
        }
        if index == 3 {
            assert!(stats.triangles < 2048 && stats.lod_histogram[2..].iter().any(|&n| n > 0));
        }
    }
    let low = capture(3., 0., Some(PAGE_BYTES as u64))?;
    assert!(low.requested_pages > low.required_pages);
    assert_eq!(low.missing_pages, low.requested_pages - low.required_pages);
    assert!(low.fallback_groups > 0 && low.triangles < 2048);
    let full = Some(16 << 20);
    let restored = capture(3., 0., full)?;
    assert_eq!(restored.requested_pages, low.requested_pages);
    assert_eq!((restored.missing_pages, restored.fallback_groups), (0, 0));
    assert_eq!(restored.triangles, 2048);
    assert!(restored.lod_histogram[1..].iter().all(|&n| n == 0));
    // Hold the pixel tolerance and budget fixed. Camera motion alone must
    // prune the hierarchy, then restore the near cut with no missed detail.
    let near = capture(3., 0.25, full)?;
    let far = capture(32., 0.25, full)?;
    let back = capture(3., 0.25, full)?;
    assert!(far.traversal_groups < near.traversal_groups);
    assert!(far.requested_pages < near.requested_pages);
    assert!(far.triangles < near.triangles);
    assert_eq!(back.lod_histogram, near.lod_histogram);
    assert_eq!(back.missing_pages, 0);
    // Validate all cuts, including the one-page fallback, against indexed draws.
    for (v, frame) in frames {
        let reference = r.capture(&v)?;
        for ch in [Ch::EntityId, Ch::Depth] {
            assert!(
                reference.data[&ch] == frame.data[&ch],
                "{ch:?} at {:?}",
                v.camera
            );
        }
    }
    check_live_prefetch(&mut r, plane_view(at, 3., 0., full), &low, &restored)?;
    // Exercise the exact live LOD view and its stationary cut cache. Count
    // changes only on the same surface, never on first sight or repeated frames.
    let mut live = |distance| -> Result<MeshStats> {
        let mut v = plane_view(at, distance, 0.25, full);
        v.set_display(DisplayMode::Lod);
        // Keep normal streaming enabled. The preceding test loaded the full
        // near cut, and there is room to retain it throughout the round trip.
        r.submit(r.submitted() + 1, &v)?;
        let mut frames = r.drain()?;
        assert_eq!(frames.len(), 1);
        Ok(frames.pop().unwrap().telemetry.mesh.unwrap())
    };
    assert_eq!(live(3.)?.lod_changes, [0, 0]);
    let away = live(32.)?;
    assert_eq!(away.lod_histogram, far.lod_histogram);
    assert_eq!(away.lod_changes[0], 0);
    assert!(away.lod_changes[1] > 0);
    assert_eq!(live(32.)?.lod_changes, [0, 0]);
    let close = live(3.)?;
    assert_eq!(close.lod_histogram, near.lod_histogram);
    assert_eq!(close.lod_changes, [away.lod_changes[1], 0]);
    assert_eq!(away.evictions, 0);
    assert_eq!(
        (close.uploads, close.missing_pages, close.fallback_groups),
        (0, 0, 0)
    );
    assert_eq!(away.resident_bytes, close.resident_bytes);
    assert!(close.resident_bytes <= close.budget);
    assert!(r.messages().is_empty(), "{:?}", r.messages());
    Ok(())
}
