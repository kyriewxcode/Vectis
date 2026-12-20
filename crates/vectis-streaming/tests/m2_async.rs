//! Real baked worlds, real worker threads and phase barriers. No sleeps are
//! needed to force a particular relative ordering.
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use vectis_baker::build_world;
use vectis_math::ChunkCoord;
use vectis_protocol::WorldBuildRequest;
use vectis_streaming::io::{IoPhase, Resource, ResourceKey, StreamingIo};
use vectis_world::{chunk_key, load_asset_catalog, load_world_manifest, WorldManifest};

const A: ChunkCoord = ChunkCoord::new(0, 0);
const B: ChunkCoord = ChunkCoord::new(1, 0);
const C: ChunkCoord = ChunkCoord::new(2, 0);
const WAIT: Duration = Duration::from_secs(10);

struct Project {
    root: PathBuf,
    build: PathBuf,
}

impl Project {
    fn new(tag: &str) -> Self {
        let root = std::env::temp_dir().join(format!(
            "vectis-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        Self {
            build: root.join("cache"),
            root,
        }
    }

    fn bake(&self, model: &str, x: u32) -> WorldManifest {
        let world_file = self.root.join("world.vworld");
        fs::write(
            &world_file,
            r#"schema_version 1
chunk_size 256.0
units "meters"
lighting {
    sun_angle azimuth=35.0 elevation=55.0
}
layers {
    layer "base" path="base.vlayer"
}
"#,
        )
        .unwrap();
        let mut layer = String::from("schema_version 1\n");
        for (name, position) in [("a", x), ("span", 255), ("b", 300), ("c", 600)] {
            layer.push_str(&format!(
                r#"entity "{name}" {{
    asset "{model}"
    position x={position}.0 y=4.0 z=128.0
    half_extents x=3.0 y=4.0 z=2.0
    color r=0.8 g=0.6 b=0.4
}}
"#
            ));
        }
        fs::write(self.root.join("base.vlayer"), layer).unwrap();
        let report = build_world(&WorldBuildRequest {
            world_file,
            build_dir: self.build.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap();
        load_world_manifest(&self.build, Some(&report.world_revision)).unwrap()
    }
}

impl Drop for Project {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[test]
fn m2_async_generation() {
    let project = Project::new("generation");
    let first = project.bake("builtin:box", 120);
    let mut io = StreamingIo::new(&project.build, &first, 2, 2).unwrap();
    let slow = io.request_paused(A, 8, IoPhase::Reading).unwrap();
    assert!(io.wait_for_phase(&slow, IoPhase::Reading, WAIT));
    let fast = io.request(B, 1).unwrap();
    assert!(io.wait_for_phase(&fast, IoPhase::Ready, WAIT));
    assert!(
        io.request(C, 0).is_err(),
        "unconsumed completion still occupies capacity"
    );
    assert_eq!(io.request(B, 1).unwrap(), fast);
    let completion = io.try_recv().unwrap();
    assert_eq!(completion.id, fast);
    let data = completion.result.unwrap();
    assert_eq!(
        data.entities
            .iter()
            .map(|e| e.entity_id.as_str())
            .collect::<Vec<_>>(),
        ["b", "span"]
    );
    assert_eq!(data.entities[1].home_chunk, A);
    assert!(io.try_recv().is_none());
    assert!(io.resume(&slow));
    assert_eq!(io.recv_timeout(WAIT).unwrap().id, slow);

    // Cancel after decoding. Neither the worker's completion nor a repeated
    // cancellation with the stale ticket may affect its replacement.
    let old = io.request_paused(A, 2, IoPhase::PendingUpload).unwrap();
    assert!(io.wait_for_phase(&old, IoPhase::PendingUpload, WAIT));
    assert!(io.recv_timeout(Duration::ZERO).is_none());
    assert!(io.cancel(&old));
    let new = io.request(A, 5).unwrap();
    assert!(new.generation > old.generation);
    assert!(!io.cancel(&old));
    let received = io.recv_timeout(WAIT).unwrap();
    assert_eq!(received.id, new);
    assert_eq!(received.result.unwrap().entities[0].position.x, 120.);

    let stale = io.request_paused(A, 0, IoPhase::PendingUpload).unwrap();
    assert!(io.wait_for_phase(&stale, IoPhase::PendingUpload, WAIT));
    let second = project.bake("builtin:box", 170);
    assert_ne!(first.world_revision, second.world_revision);
    io.switch_world(&project.build, &second).unwrap();
    assert_eq!(io.phase(&stale), None);
    let current = io.request(A, 3).unwrap();
    assert_eq!(current.revision, second.world_revision);
    let received = io.recv_timeout(WAIT).unwrap();
    assert_eq!(received.id, current);
    assert_eq!(received.result.unwrap().entities[0].position.x, 170.);
    assert!(io.try_recv().is_none());
    let reads = io.drain_reads();
    assert!(reads.iter().any(|r| r.id == stale && r.bytes > 0));
    assert!(reads.iter().any(|r| r.id == current && r.bytes > 0));
}

#[test]
fn m2_async_shared_io() {
    let project = Project::new("concurrent");
    vectis_city::generate(&project.root.join("fixture"), 256).unwrap();
    let world = project.bake("fixture/assets/district_0_0.gltf", 120);
    let catalog = load_asset_catalog(&project.build, &world.world_revision).unwrap();
    let mut io = StreamingIo::new(&project.build, &world, 2, 2).unwrap();
    let a = io.request_paused(A, 10, IoPhase::Decoding).unwrap();
    let b = io.request_paused(B, 10, IoPhase::Decoding).unwrap();
    assert!(io.wait_for_phase(&a, IoPhase::Decoding, WAIT));
    assert!(io.wait_for_phase(&b, IoPhase::Decoding, WAIT));
    assert!(io.resume(&b));
    assert!(io.resume(&a));
    let mut loaded = BTreeMap::new();
    for _ in 0..2 {
        let done = io.recv_timeout(WAIT).unwrap();
        loaded.insert(done.id.chunk, done.result.unwrap());
    }
    let first = loaded.remove(&A).unwrap();
    let other = loaded.remove(&B).unwrap();
    let reads = io.drain_reads();
    assert_eq!(first.resources.len(), 3);
    for (key, resource) in &first.resources {
        assert!(Arc::ptr_eq(resource, &other.resources[key]));
        let (disk, cpu) = match key {
            ResourceKey::Geometry(h) => (
                catalog.geometries[h].disk_bytes,
                catalog.geometries[h].decoded_bytes,
            ),
            ResourceKey::Material(h) => (
                catalog.materials[h].disk_bytes,
                catalog.materials[h].decoded_bytes,
            ),
            ResourceKey::Texture(h) => (
                catalog.textures[h].artifact_disk_bytes,
                catalog.textures[h].decoded_bytes,
            ),
        };
        let bytes: Vec<_> = reads
            .iter()
            .filter(|r| r.resource.as_ref() == Some(key))
            .map(|r| r.bytes)
            .collect();
        assert_eq!(bytes, [disk]);
        assert_eq!(resource.cpu_bytes(), cpu);
    }
    let weak: Vec<_> = first.resources.values().map(Arc::downgrade).collect();
    drop(first);
    assert!(weak.iter().all(|w| w.upgrade().is_some()));
    assert!(other
        .resources
        .values()
        .any(|v| matches!(&**v, Resource::Texture(t) if !t.rgba8_pixels.is_empty())));
    drop(other);
    assert!(weak.iter().all(|w| w.upgrade().is_none()));

    // A failed second file read still charges the metadata bytes. Restoring
    // that file must allow a fresh physical load without restarting workers.
    let (texture, info) = catalog.textures.first_key_value().unwrap();
    let key = ResourceKey::Texture(texture.clone());
    let file = project.build.join(&info.pixels_path);
    let pixels = fs::read(&file).unwrap();
    fs::remove_file(&file).unwrap();
    let failed = io.request(C, 1).unwrap();
    assert!(io.wait_for_phase(&failed, IoPhase::Failed, WAIT));
    let err = io.try_recv().unwrap().result.unwrap_err();
    assert!(err.contains(".rgba8"), "{err}");
    let meta_bytes = fs::metadata(project.build.join(&info.metadata_path))
        .unwrap()
        .len();
    assert!(io
        .drain_reads()
        .iter()
        .any(|r| r.id == failed && r.resource.as_ref() == Some(&key) && r.bytes == meta_bytes));
    fs::write(&file, &pixels).unwrap();
    let retry = io.request(C, 1).unwrap();
    assert!(retry.generation > failed.generation);
    let chunk = io.recv_timeout(WAIT).unwrap().result.unwrap();
    let Resource::Texture(data) = &*chunk.resources[&key] else {
        panic!("missing decoded texture")
    };
    assert_eq!(data.rgba8_pixels, pixels);
    assert!(io.drain_reads().iter().any(|r| r.id == retry
        && r.resource.as_ref() == Some(&key)
        && r.bytes == info.artifact_disk_bytes));
}

#[test]
fn external_textures_keep_bindings_without_rgba8_reservations() {
    use vectis_protocol::{RunMode, StreamConfig};
    use vectis_streaming::scheduler::Scheduler;

    let project = Project::new("external-textures");
    vectis_city::generate(&project.root.join("fixture"), 256).unwrap();
    let world = project.bake("fixture/assets/district_0_0.gltf", 120);
    let mut config = StreamConfig {
        mode: RunMode::Bench,
        seed: 42,
        radius: 1,
        max_chunks: 1,
        cpu_budget: 256 << 20,
        gpu_budget: 256 << 20,
        timeout_ms: 10000,
        track: Vec::new(),
    };
    let mut full = Scheduler::new(&project.build, &world, &config, 1).unwrap();
    full.request(A, 1).unwrap();
    full.wait_for(&[A], WAIT).unwrap();
    full.commit(&[A]).unwrap();
    let chunk = &full.visible()[&A];
    let digest = chunk.binding_digest;
    let pixels: u64 = chunk
        .resources
        .iter()
        .filter(|(k, _)| matches!(k, ResourceKey::Texture(_)))
        .map(|(_, r)| r.cpu_bytes())
        .sum();
    assert!(pixels > 0);
    config.cpu_budget = full.usage().cpu_bytes - pixels;
    drop(full);

    let catalog = load_asset_catalog(&project.build, &world.world_revision).unwrap();
    for entry in catalog.textures.values() {
        fs::remove_file(project.build.join(&entry.pixels_path)).unwrap();
    }
    let mut external = Scheduler::with_asset_source(
        &project.build,
        &world,
        &config,
        1,
        vectis_streaming::io::AssetSource::ExternalTextures,
    )
    .unwrap();
    external.request(A, 1).unwrap();
    external.wait_for(&[A], WAIT).unwrap();
    external.commit(&[A]).unwrap();
    let chunk = &external.visible()[&A];
    assert_eq!(chunk.binding_digest, digest);
    assert!(chunk
        .resources
        .keys()
        .all(|k| !matches!(k, ResourceKey::Texture(_))));
    assert_eq!(external.usage().cpu_bytes, config.cpu_budget);
    let mut packed = Scheduler::with_asset_source(
        &project.build,
        &world,
        &config,
        1,
        vectis_streaming::io::AssetSource::RenderPack,
    )
    .unwrap();
    packed.request(A, 1).unwrap();
    packed.wait_for(&[A], WAIT).unwrap();
    packed.commit(&[A]).unwrap();
    let records = &packed.visible()[&A];
    assert_eq!(records.binding_digest, digest);
    assert_eq!(records.entities, chunk.entities);
    assert!(records.resources.is_empty());
    assert_eq!(packed.usage().cpu_bytes, records.instance_bytes);
}

#[test]
fn m2_async_shutdown() {
    let project = Project::new("shutdown");
    let manifest = project.bake("builtin:box", 120);
    assert!(StreamingIo::new(&project.build, &manifest, 0, 1).is_err());
    assert!(StreamingIo::new(&project.build, &manifest, 1, 0).is_err());
    let mut io = StreamingIo::new(&project.build, &manifest, 3, 1).unwrap();
    let first = io.request_paused(A, 0, IoPhase::Reading).unwrap();
    assert!(io.wait_for_phase(&first, IoPhase::Reading, WAIT));
    let low = io.request(B, -5).unwrap();
    let queued = io.request(C, 5).unwrap();
    assert_eq!(io.phase(&queued), Some(IoPhase::Requested));
    assert!(io.cancel(&queued));
    let high = io.request(C, 10).unwrap();
    assert!(io.resume(&first));
    for id in [first, high, low] {
        let done = io.recv_timeout(WAIT).unwrap();
        assert_eq!(done.id, id);
        done.result.unwrap();
    }
    assert!(io.drain_reads().iter().all(|r| r.id != queued));

    let path = project.build.join(&manifest.chunk_files[&chunk_key(A)]);
    let original = fs::read(&path).unwrap();
    fs::remove_file(&path).unwrap();
    io.request(A, 1).unwrap();
    assert!(io
        .recv_timeout(WAIT)
        .unwrap()
        .result
        .unwrap_err()
        .contains(".vchunk"));
    fs::write(path, original).unwrap();
    io.request(A, 1).unwrap();
    io.recv_timeout(WAIT).unwrap().result.unwrap();

    let ready = io.request(B, 0).unwrap();
    assert!(io.wait_for_phase(&ready, IoPhase::Ready, WAIT));
    let held = io.request_paused(A, 0, IoPhase::Decoding).unwrap();
    assert!(io.wait_for_phase(&held, IoPhase::Decoding, WAIT));
    io.request(C, 0).unwrap();
    // A queued job, an uncollected completion and a blocked worker must all
    // be releasable without a receiver draining a channel.
    io.shutdown();
    io.shutdown();
    assert!(io.try_recv().is_none());
    assert!(io.request(A, 0).is_err());
    assert_eq!(io.phase(&held), None);
}
