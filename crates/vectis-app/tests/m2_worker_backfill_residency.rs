use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use vectis_baker::build_world;
use vectis_math::ChunkCoord;
use vectis_protocol::{
    AdapterSelection, ErrorCode, RunMode, SessionRunRequest, WorkerPayload, WorkerRequest,
    WorldBuildRequest,
};
use vectis_supervisor::{RunOptions, Supervisor};
use vectis_world::{
    chunk_key, compute_shared_mesh_hash, load_baked_chunk, load_world_manifest, shared_mesh_path,
    DependencyEntry, SharedMeshAsset, WorldManifest,
};

fn test_supervisor() -> Supervisor {
    let worker_bin = PathBuf::from(env!("CARGO_BIN_EXE_vectis-worker"));
    Supervisor::new(worker_bin).expect("create supervisor with compiled vectis-worker")
}

fn temp_integration_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "vectis_worker_backfill_it_{}_{}",
        std::process::id(),
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn make_custom_mesh(asset_id: &str, scale: f32, four_verts: bool) -> SharedMeshAsset {
    let mut vertices = vec![
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [scale, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, scale, 0.0, 1.0, 0.0],
    ];
    let mut indices = vec![0, 1, 2];
    if four_verts {
        vertices.push([0.0, scale, 0.0, 0.0, 0.0, 1.0]);
        indices.extend_from_slice(&[0, 1, 3]);
    }
    let mesh_hash = compute_shared_mesh_hash(&vertices, &indices);
    SharedMeshAsset {
        mesh_hash,
        asset_id: asset_id.to_string(),
        vertex_count: vertices.len() as u32,
        index_count: indices.len() as u32,
        vertices,
        indices,
    }
}

fn write_mesh_file(build_dir: &Path, file_hash: &str, mesh: &SharedMeshAsset) {
    let path = shared_mesh_path(build_dir, file_hash);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    fs::write(path, serde_json::to_vec_pretty(mesh).unwrap()).unwrap();
}

fn update_manifest_asset_hash(manifest: &mut WorldManifest, asset_id: &str, mesh_hash: &str) {
    manifest
        .shared_meshes
        .insert(asset_id.to_string(), mesh_hash.to_string());
    manifest
        .dependencies
        .retain(|d| !(d.kind == "shared_mesh" && d.name == asset_id));
    manifest.dependencies.push(DependencyEntry {
        kind: "shared_mesh".to_string(),
        name: asset_id.to_string(),
        path: PathBuf::from("shared")
            .join("meshes")
            .join(format!("{mesh_hash}.vmesh")),
        sha256: mesh_hash.to_string(),
    });
}

fn session_run_req(
    build_dir: &Path,
    world_revision: &str,
    snapshot_root: &Path,
    load_chunks: Vec<ChunkCoord>,
    allow_backfill: bool,
) -> SessionRunRequest {
    SessionRunRequest {
        build_dir: build_dir.to_path_buf(),
        world_revision: Some(world_revision.to_string()),
        snapshot_root: snapshot_root.to_path_buf(),
        mode: RunMode::Replay,
        seed: 7,
        target_tick: 10,
        weather: Default::default(),
        rendering: Default::default(),
        physics: Default::default(),
        load_chunks: Some(load_chunks),
        allow_backfill,
        adapter: AdapterSelection::Warp,
        enable_debug_layer: false,
        enable_gbv: false,
        shader_dir: None,
        views: Vec::new(),
        spatial_query: None,
        hold_before_publish_ready_file: None,
        hold_before_publish_ms: 0,
    }
}

#[test]
fn worker_backfill_multi_entity_and_unrelated_missing_mesh_isolation() {
    let root = temp_integration_dir("isolation");
    let src_dir = root.join("src");
    let build_dir = root.join("build");
    let snapshot_root = root.join("snapshots");
    fs::create_dir_all(src_dir.join("layers")).unwrap();
    fs::create_dir_all(&snapshot_root).unwrap();

    let world_file = src_dir.join("world.vworld");
    let base_layer = src_dir.join("layers").join("base.vlayer");
    fs::write(
        &world_file,
        r#"
schema_version 1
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

    let mut layer_kdl = String::from("schema_version 1\n");
    for idx in 0..6 {
        let z = 24.0 + (idx as f64) * 24.0;
        layer_kdl.push_str(&format!(
            r#"
entity "cross_{idx}" {{
    asset "asset:crossing"
    position x=255.0 y=4.0 z={z:.1}
    half_extents x=3.0 y=4.0 z=1.0
}}
"#
        ));
    }
    layer_kdl.push_str(
        r#"
entity "local_y" {
    asset "asset:local_only"
    position x=48.0 y=4.0 z=48.0
    half_extents x=1.0 y=4.0 z=1.0
}
entity "native_b" {
    asset "builtin:box"
    position x=300.0 y=4.0 z=128.0
    half_extents x=1.0 y=4.0 z=1.0
}
"#,
    );
    fs::write(&base_layer, layer_kdl).unwrap();

    let build_report = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("bake multi-entity cross-chunk project");
    let mut manifest = load_world_manifest(&build_dir, Some(&build_report.world_revision))
        .expect("load baked manifest");

    let c_a = ChunkCoord::new(0, 0);
    let c_b = ChunkCoord::new(1, 0);
    let box_hash = manifest
        .shared_meshes
        .get("builtin:box")
        .expect("builtin:box hash")
        .clone();
    let crossing_mesh = make_custom_mesh("asset:crossing", 2.0, true);
    let local_only_mesh = make_custom_mesh("asset:local_only", 3.0, false);

    let mut baked_a = load_baked_chunk(&build_dir, &manifest, c_a)
        .unwrap()
        .expect("chunk A exists");
    for inst in &mut baked_a.instances {
        match inst.asset.as_str() {
            "asset:crossing" => inst.mesh_hash = crossing_mesh.mesh_hash.clone(),
            "asset:local_only" => inst.mesh_hash = local_only_mesh.mesh_hash.clone(),
            _ => {}
        }
    }
    let chunk_a_rel = manifest
        .chunk_files
        .get(&chunk_key(c_a))
        .expect("chunk A file entry")
        .clone();
    fs::write(
        build_dir.join(chunk_a_rel),
        serde_json::to_vec_pretty(&baked_a).unwrap(),
    )
    .unwrap();

    update_manifest_asset_hash(&mut manifest, "asset:crossing", &crossing_mesh.mesh_hash);
    update_manifest_asset_hash(
        &mut manifest,
        "asset:local_only",
        &local_only_mesh.mesh_hash,
    );
    let manifest_path = build_dir
        .join("revisions")
        .join(&manifest.world_revision)
        .join("manifest.json");
    fs::write(manifest_path, serde_json::to_vec_pretty(&manifest).unwrap()).unwrap();

    // Write valid crossing mesh, but keep local_only_mesh missing on disk.
    write_mesh_file(&build_dir, &crossing_mesh.mesh_hash, &crossing_mesh);
    assert!(!shared_mesh_path(&build_dir, &local_only_mesh.mesh_hash).exists());

    let supervisor = test_supervisor();
    let opts = RunOptions {
        timeout: Duration::from_secs(60),
    };

    // 1. Worker partial session loading chunk B with backfill must succeed despite missing local_y mesh.
    let ok_run_id = supervisor.next_run_id("m2-backfill-ok");
    let ok_payload = supervisor
        .execute(
            &WorkerRequest::SessionRun {
                run_id: ok_run_id.clone(),
                request: Box::new(session_run_req(
                    &build_dir,
                    &manifest.world_revision,
                    &snapshot_root,
                    vec![c_b],
                    true,
                )),
            },
            &opts,
        )
        .expect("worker partial session must ignore unrelated missing mesh in primary chunk A");

    match ok_payload {
        WorkerPayload::SessionRun { report } => {
            assert_eq!(report.snapshot.resident_chunks, vec![c_b]);
            let mut ids: Vec<&str> = report
                .snapshot
                .entities
                .iter()
                .map(|e| e.entity_id.as_str())
                .collect();
            ids.sort();
            assert_eq!(
                ids,
                vec!["cross_0", "cross_1", "cross_2", "cross_3", "cross_4", "cross_5", "native_b"]
            );
        }
        other => panic!("unexpected worker payload: {other:?}"),
    }
    let ok_snap_dir = snapshot_root.join(format!("snap-{ok_run_id}-t10"));
    assert!(ok_snap_dir.join("snapshot.json").is_file());

    // 2. Corrupting the required backfilled mesh must fail the worker run atomically.
    let mut corrupt_crossing = crossing_mesh.clone();
    corrupt_crossing.vertices[0][0] += 0.25;
    write_mesh_file(&build_dir, &crossing_mesh.mesh_hash, &corrupt_crossing);

    let corrupt_run_id = supervisor.next_run_id("m2-backfill-corrupt");
    let err_corrupt = supervisor
        .execute(
            &WorkerRequest::SessionRun {
                run_id: corrupt_run_id.clone(),
                request: Box::new(session_run_req(
                    &build_dir,
                    &manifest.world_revision,
                    &snapshot_root,
                    vec![c_b],
                    true,
                )),
            },
            &opts,
        )
        .unwrap_err();
    assert_eq!(err_corrupt.code, ErrorCode::VerificationFailed);
    assert!(!snapshot_root
        .join(format!("snap-{corrupt_run_id}-t10"))
        .exists());

    // 3. Deleting the required backfilled mesh must fail with IoError and publish no snapshot.
    fs::remove_file(shared_mesh_path(&build_dir, &crossing_mesh.mesh_hash)).unwrap();
    let missing_backfill_run_id = supervisor.next_run_id("m2-backfill-missing");
    let err_missing_backfill = supervisor
        .execute(
            &WorkerRequest::SessionRun {
                run_id: missing_backfill_run_id.clone(),
                request: Box::new(session_run_req(
                    &build_dir,
                    &manifest.world_revision,
                    &snapshot_root,
                    vec![c_b],
                    true,
                )),
            },
            &opts,
        )
        .unwrap_err();
    assert_eq!(err_missing_backfill.code, ErrorCode::IoError);
    assert!(!snapshot_root
        .join(format!("snap-{missing_backfill_run_id}-t10"))
        .exists());

    // 4. Restoring crossing mesh and deleting resident chunk B's own mesh must fail with IoError.
    write_mesh_file(&build_dir, &crossing_mesh.mesh_hash, &crossing_mesh);
    fs::remove_file(shared_mesh_path(&build_dir, &box_hash)).unwrap();
    let missing_resident_run_id = supervisor.next_run_id("m2-resident-missing");
    let err_missing_resident = supervisor
        .execute(
            &WorkerRequest::SessionRun {
                run_id: missing_resident_run_id.clone(),
                request: Box::new(session_run_req(
                    &build_dir,
                    &manifest.world_revision,
                    &snapshot_root,
                    vec![c_b],
                    true,
                )),
            },
            &opts,
        )
        .unwrap_err();
    assert_eq!(err_missing_resident.code, ErrorCode::IoError);
    assert!(!snapshot_root
        .join(format!("snap-{missing_resident_run_id}-t10"))
        .exists());

    let _ = fs::remove_dir_all(&root);
}
