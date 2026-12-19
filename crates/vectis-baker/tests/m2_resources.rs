//! Real-baker integration tests for M2 shared-mesh CPU residency, byte accounting,
//! and transactional batch rollback (`m2_resources_shared_mesh`, `m2_resources_rollback`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use vectis_baker::build_world;
use vectis_math::ChunkCoord;
use vectis_protocol::{ErrorCode, WorldBuildRequest};
use vectis_world::{
    chunk_key, compute_shared_mesh_hash, load_baked_chunk, load_world_manifest, shared_mesh_path,
    BakedChunk, ChunkResidencyKey, DependencyEntry, SharedMeshAsset, SharedMeshResidency,
    WorldManifest, SHARED_MESH_INDEX_STRIDE_BYTES, SHARED_MESH_VERTEX_STRIDE_BYTES,
};

fn temp_test_root(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vectis_m2_res_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

/// Write a real two-chunk `.vworld` + `.vlayer` project whose adjacent chunks `(0, 0)` and
/// `(1, 0)` share `"builtin:box"` (with two instances inside `(0, 0)` and one inside `(1, 0)`),
/// then bake it with `vectis_baker::build_world`.
fn bake_adjacent_shared_box_project(root: &Path) -> (PathBuf, WorldManifest) {
    let src_dir = root.join("src");
    let build_dir = root.join("build");
    fs::create_dir_all(src_dir.join("layers")).unwrap();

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

    fs::write(
        &base_layer,
        r#"
schema_version 1
entity "box_left_primary" {
    asset "builtin:box"
    position x=244.0 y=4.0 z=128.0
    half_extents x=1.0 y=4.0 z=1.0
    color r=0.85 g=0.35 b=0.20
}
entity "box_left_secondary" {
    asset "builtin:box"
    position x=252.0 y=6.0 z=128.0
    half_extents x=1.0 y=6.0 z=1.0
    color r=0.90 g=0.45 b=0.25
}
entity "box_right_neighbor" {
    asset "builtin:box"
    position x=262.0 y=5.0 z=128.0
    half_extents x=1.0 y=5.0 z=1.0
    color r=0.20 g=0.60 b=0.85
}
"#,
    )
    .unwrap();

    let report = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("real baker must bake adjacent shared-box project");
    assert_eq!(report.total_chunks, 2);
    assert_eq!(report.total_entities, 3);
    assert_eq!(report.shared_meshes_written, 1);

    let manifest =
        load_world_manifest(&build_dir, Some(&report.world_revision)).expect("load baked manifest");
    (build_dir, manifest)
}

fn make_custom_mesh(asset_id: &str, scale: f32) -> SharedMeshAsset {
    let vertices = vec![
        [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        [scale, 0.0, 0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, scale, 0.0, 1.0, 0.0],
        [0.0, scale, 0.0, 0.0, 0.0, 1.0],
    ];
    let indices = vec![0, 1, 2, 0, 1, 3];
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

fn write_shared_mesh_file(build_dir: &Path, file_hash: &str, mesh: &SharedMeshAsset) {
    let path = shared_mesh_path(build_dir, file_hash);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let bytes = serde_json::to_vec_pretty(mesh).unwrap();
    fs::write(path, bytes).unwrap();
}

fn write_baked_chunk_file(build_dir: &Path, rel_path: &Path, chunk: &BakedChunk) {
    let full = build_dir.join(rel_path);
    if let Some(parent) = full.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let bytes = serde_json::to_vec_pretty(chunk).unwrap();
    fs::write(full, bytes).unwrap();
}

fn retarget_chunk_to_mesh(
    template: &BakedChunk,
    new_coord: ChunkCoord,
    asset_id: &str,
    mesh_hash: &str,
) -> BakedChunk {
    let mut cloned = template.clone();
    cloned.chunk = new_coord;
    for inst in &mut cloned.instances {
        inst.home_chunk = new_coord;
        inst.intersected_chunks = vec![new_coord];
        inst.asset = asset_id.to_string();
        inst.mesh_hash = mesh_hash.to_string();
    }
    cloned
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

#[test]
fn m2_resources_shared_mesh() {
    let root = temp_test_root("shared_mesh");
    let (build_dir, manifest) = bake_adjacent_shared_box_project(&root);

    let c0 = ChunkCoord::new(0, 0);
    let c1 = ChunkCoord::new(1, 0);
    let key0 = ChunkResidencyKey::new(manifest.world_revision.as_str(), c0);
    let key1 = ChunkResidencyKey::new(manifest.world_revision.as_str(), c1);

    let box_hash = manifest
        .shared_meshes
        .get("builtin:box")
        .expect("baked manifest declares builtin:box")
        .clone();
    assert!(shared_mesh_path(&build_dir, &box_hash).is_file());

    let baked_c0 = load_baked_chunk(&build_dir, &manifest, c0)
        .unwrap()
        .expect("chunk (0, 0) exists");
    let baked_c1 = load_baked_chunk(&build_dir, &manifest, c1)
        .unwrap()
        .expect("chunk (1, 0) exists");
    assert_eq!(baked_c0.instances.len(), 2);
    assert_eq!(baked_c1.instances.len(), 1);
    assert!(baked_c0.instances.iter().all(|i| i.mesh_hash == box_hash));
    assert_eq!(baked_c1.instances[0].mesh_hash, box_hash);

    // Exact geometry payload byte accounting for the baked unit box (24 vertices, 36 indices).
    let expected_vertex_bytes = 24u64 * (SHARED_MESH_VERTEX_STRIDE_BYTES as u64);
    let expected_index_bytes = 36u64 * (SHARED_MESH_INDEX_STRIDE_BYTES as u64);
    let expected_total_bytes = expected_vertex_bytes + expected_index_bytes;
    assert_eq!(expected_vertex_bytes, 576);
    assert_eq!(expected_index_bytes, 144);
    assert_eq!(expected_total_bytes, 720);

    let mut residency = SharedMeshResidency::new();
    assert!(residency.is_empty());
    assert_eq!(residency.stats().resident_total_bytes, 0);

    // 1. Acquire first chunk (0, 0) with two instances sharing builtin:box -> single load, 1 holder.
    let acq0 = residency
        .acquire_chunk(&build_dir, &manifest, c0)
        .expect("acquire chunk (0, 0)");
    assert_eq!(acq0.newly_registered_chunks, vec![key0.clone()]);
    assert!(acq0.already_resident_chunks.is_empty());
    assert_eq!(acq0.newly_loaded_meshes, vec![box_hash.clone()]);
    assert_eq!(acq0.reused_mesh_bindings, 0);
    assert_eq!(acq0.added_vertex_bytes, expected_vertex_bytes);
    assert_eq!(acq0.added_index_bytes, expected_index_bytes);
    assert_eq!(acq0.added_total_bytes(), expected_total_bytes);

    let stats0 = residency.stats();
    assert_eq!(stats0.resident_mesh_count, 1);
    assert_eq!(stats0.resident_chunk_count, 1);
    assert_eq!(stats0.total_holder_count, 1);
    assert_eq!(stats0.disk_load_count, 1);
    assert_eq!(stats0.cache_reuse_count, 0);
    assert_eq!(stats0.resident_vertex_bytes, expected_vertex_bytes);
    assert_eq!(stats0.resident_index_bytes, expected_index_bytes);
    assert_eq!(stats0.resident_total_bytes, expected_total_bytes);
    assert_eq!(residency.mesh_holder_count(&box_hash), 1);

    let first_arc = residency
        .get_mesh_arc(&box_hash)
        .expect("shared box mesh resident after chunk (0, 0)");
    let expected_mesh = first_arc.as_ref().clone();
    assert_eq!(expected_mesh.mesh_hash, box_hash);
    assert_eq!(expected_mesh.vertex_count, 24);
    assert_eq!(expected_mesh.index_count, 36);
    assert_eq!(expected_mesh.vertices.len(), 24);
    assert_eq!(expected_mesh.indices.len(), 36);

    // 2. Reloading the same chunk (0, 0) is idempotent: no extra holder, no disk read, same bytes.
    let reload0 = residency
        .acquire_baked_chunk(&build_dir, &manifest, &baked_c0)
        .expect("idempotent reload of chunk (0, 0)");
    assert!(reload0.newly_registered_chunks.is_empty());
    assert_eq!(reload0.already_resident_chunks, vec![key0.clone()]);
    assert!(reload0.newly_loaded_meshes.is_empty());
    assert_eq!(reload0.added_total_bytes(), 0);
    assert_eq!(residency.stats(), stats0);

    // 3. Acquire adjacent chunk (1, 0) sharing the same box mesh -> read from disk ONLY ONCE.
    let acq1 = residency
        .acquire_chunk(&build_dir, &manifest, c1)
        .expect("acquire chunk (1, 0)");
    assert_eq!(acq1.newly_registered_chunks, vec![key1.clone()]);
    assert!(acq1.newly_loaded_meshes.is_empty());
    assert_eq!(acq1.reused_mesh_bindings, 1);
    assert_eq!(acq1.added_total_bytes(), 0);

    let stats1 = residency.stats();
    assert_eq!(stats1.disk_load_count, 1, "shared .vmesh must be read once");
    assert_eq!(stats1.cache_reuse_count, 1);
    assert_eq!(stats1.resident_mesh_count, 1);
    assert_eq!(stats1.resident_chunk_count, 2);
    assert_eq!(stats1.total_holder_count, 2);
    assert_eq!(stats1.resident_vertex_bytes, expected_vertex_bytes);
    assert_eq!(stats1.resident_index_bytes, expected_index_bytes);
    assert_eq!(stats1.resident_total_bytes, expected_total_bytes);

    let second_arc = residency
        .get_mesh_arc(&box_hash)
        .expect("shared box mesh resident after chunk (1, 0)");
    assert!(
        Arc::ptr_eq(&first_arc, &second_arc),
        "adjacent chunks must share a single in-memory mesh allocation"
    );
    let info = residency
        .mesh_info(&box_hash)
        .expect("mesh info available while resident");
    assert_eq!(info.holder_count(), 2);
    assert_eq!(info.holders, vec![key0.clone(), key1.clone()]);
    assert_eq!(info.vertex_bytes, expected_vertex_bytes);
    assert_eq!(info.index_bytes, expected_index_bytes);
    assert_eq!(info.total_bytes, expected_total_bytes);

    // 4. Release first chunk (0, 0) -> shared mesh remains readable and billed for chunk (1, 0).
    let rel0 = residency.release_chunk(&manifest.world_revision, c0);
    assert!(rel0.released);
    assert_eq!(rel0.released_chunks, vec![key0.clone()]);
    assert!(rel0.evicted_meshes.is_empty());
    assert_eq!(rel0.freed_total_bytes(), 0);
    assert!(!residency.contains_chunk(&manifest.world_revision, c0));
    assert!(residency.contains_chunk(&manifest.world_revision, c1));
    assert_eq!(
        residency.get_mesh(&box_hash),
        Some(&expected_mesh),
        "mesh must remain readable after unloading the first chunk"
    );

    let stats_after_rel0 = residency.stats();
    assert_eq!(stats_after_rel0.resident_mesh_count, 1);
    assert_eq!(stats_after_rel0.resident_chunk_count, 1);
    assert_eq!(stats_after_rel0.total_holder_count, 1);
    assert_eq!(
        stats_after_rel0.resident_vertex_bytes,
        expected_vertex_bytes
    );
    assert_eq!(stats_after_rel0.resident_index_bytes, expected_index_bytes);
    assert_eq!(stats_after_rel0.resident_total_bytes, expected_total_bytes);
    assert_eq!(stats_after_rel0.eviction_count, 0);

    // Releasing an already-released chunk is a no-op.
    let rel0_again = residency.release_chunk(&manifest.world_revision, c0);
    assert!(!rel0_again.released);
    assert_eq!(residency.stats(), stats_after_rel0);

    // 5. Release the last chunk (1, 0) -> mesh evicted and all live accounting returns to zero.
    let rel1 = residency.release_chunk(&manifest.world_revision, c1);
    assert!(rel1.released);
    assert_eq!(rel1.released_chunks, vec![key1.clone()]);
    assert_eq!(rel1.evicted_meshes, vec![box_hash.clone()]);
    assert_eq!(rel1.freed_vertex_bytes, expected_vertex_bytes);
    assert_eq!(rel1.freed_index_bytes, expected_index_bytes);
    assert_eq!(rel1.freed_total_bytes(), expected_total_bytes);
    assert!(residency.get_mesh(&box_hash).is_none());
    assert!(residency.is_empty());

    let stats_zero = residency.stats();
    assert_eq!(stats_zero.resident_mesh_count, 0);
    assert_eq!(stats_zero.resident_chunk_count, 0);
    assert_eq!(stats_zero.total_holder_count, 0);
    assert_eq!(stats_zero.resident_vertex_bytes, 0);
    assert_eq!(stats_zero.resident_index_bytes, 0);
    assert_eq!(stats_zero.resident_total_bytes, 0);
    assert_eq!(stats_zero.disk_load_count, 1);
    assert_eq!(stats_zero.cache_reuse_count, 1);
    assert_eq!(stats_zero.eviction_count, 1);

    // 6. Physical disk-read proof: load chunk (0, 0), delete `.vmesh` on disk, then load (1, 0).
    //    Because (1, 0) reuses the resident entry without disk I/O, it still succeeds.
    residency
        .acquire_chunk(&build_dir, &manifest, c0)
        .expect("reload chunk (0, 0)");
    assert_eq!(residency.stats().disk_load_count, 2);
    fs::remove_file(shared_mesh_path(&build_dir, &box_hash)).unwrap();
    residency
        .acquire_chunk(&build_dir, &manifest, c1)
        .expect("chunk (1, 0) must hit resident cache without reading disk");
    assert_eq!(residency.stats().disk_load_count, 2);
    assert_eq!(residency.stats().total_holder_count, 2);

    residency.release_revision(&manifest.world_revision);
    assert!(residency.is_empty());
    assert_eq!(residency.stats().resident_total_bytes, 0);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn m2_resources_rollback() {
    let root = temp_test_root("rollback");
    let primary_root = root.join("primary");
    let secondary_root = root.join("secondary");
    let (build_dir, manifest) = bake_adjacent_shared_box_project(&primary_root);
    let (second_build_dir, second_base_manifest) =
        bake_adjacent_shared_box_project(&secondary_root);

    let c0 = ChunkCoord::new(0, 0);
    let c1 = ChunkCoord::new(1, 0);
    let box_hash = manifest
        .shared_meshes
        .get("builtin:box")
        .expect("builtin:box hash")
        .clone();

    let mut residency = SharedMeshResidency::new();
    residency
        .acquire_chunk(&build_dir, &manifest, c0)
        .expect("load baseline chunk (0, 0)");

    let baseline_stats = residency.stats();
    let baseline_mesh = residency
        .get_mesh(&box_hash)
        .expect("baseline mesh resident")
        .clone();
    let baseline_chunks = residency.resident_chunks();
    let baseline_meshes = residency.resident_meshes();

    let assert_baseline_intact = |table: &SharedMeshResidency, context: &str| {
        assert_eq!(table.stats(), baseline_stats, "stats drifted on {context}");
        assert_eq!(
            table.get_mesh(&box_hash),
            Some(&baseline_mesh),
            "baseline mesh altered on {context}"
        );
        assert_eq!(
            table.resident_chunks(),
            baseline_chunks,
            "resident chunks drifted on {context}"
        );
        assert_eq!(
            table.resident_meshes(),
            baseline_meshes,
            "resident mesh info drifted on {context}"
        );
    };

    let second_c1_template = load_baked_chunk(&second_build_dir, &second_base_manifest, c1)
        .unwrap()
        .expect("second project chunk (1, 0)");
    let second_c1_rel = second_base_manifest
        .chunk_files
        .get(&chunk_key(c1))
        .expect("second chunk (1, 0) path")
        .clone();

    let alt_mesh = make_custom_mesh("asset:alt_pyramid", 2.0);
    let alt_hash = alt_mesh.mesh_hash.clone();

    let mut second_manifest = second_base_manifest.clone();
    second_manifest.world_revision = "rev-second-corrupt".to_string();
    update_manifest_asset_hash(&mut second_manifest, "asset:alt_pyramid", &alt_hash);
    let second_c1 = retarget_chunk_to_mesh(&second_c1_template, c1, "asset:alt_pyramid", &alt_hash);
    write_baked_chunk_file(&second_build_dir, &second_c1_rel, &second_c1);

    // 1. Missing `.vmesh` file -> IoError + full rollback, existing data untouched.
    let err_missing_vmesh = residency
        .acquire_chunk(&second_build_dir, &second_manifest, c1)
        .unwrap_err();
    assert_eq!(err_missing_vmesh.code, ErrorCode::IoError);
    assert_baseline_intact(&residency, "missing .vmesh");

    // 2. Missing `.vchunk` file -> IoError + full rollback.
    let mut missing_chunk_manifest = second_manifest.clone();
    missing_chunk_manifest.world_revision = "rev-second-missing-vchunk".to_string();
    missing_chunk_manifest.chunk_files.insert(
        chunk_key(c1),
        PathBuf::from("chunks").join("does_not_exist.vchunk"),
    );
    let err_missing_vchunk = residency
        .acquire_chunk(&second_build_dir, &missing_chunk_manifest, c1)
        .unwrap_err();
    assert_eq!(err_missing_vchunk.code, ErrorCode::IoError);
    assert_baseline_intact(&residency, "missing .vchunk");

    // 3. Declared `mesh_hash` mismatch inside `.vmesh` -> VerificationFailed + rollback.
    let mut bad_declared_hash = alt_mesh.clone();
    bad_declared_hash.mesh_hash =
        "000000000000000000000000000000000000000000000000000000000000dead".to_string();
    write_shared_mesh_file(&second_build_dir, &alt_hash, &bad_declared_hash);
    let err_decl_hash = residency
        .acquire_chunk(&second_build_dir, &second_manifest, c1)
        .unwrap_err();
    assert_eq!(err_decl_hash.code, ErrorCode::VerificationFailed);
    assert_baseline_intact(&residency, "declared mesh_hash mismatch");

    // 4. Payload content tampered while declared `mesh_hash` and counts stay unchanged -> rollback.
    let mut bad_payload = alt_mesh.clone();
    bad_payload.vertices[0][0] += 0.25;
    write_shared_mesh_file(&second_build_dir, &alt_hash, &bad_payload);
    let err_content_hash = residency
        .acquire_chunk(&second_build_dir, &second_manifest, c1)
        .unwrap_err();
    assert_eq!(err_content_hash.code, ErrorCode::VerificationFailed);
    assert_baseline_intact(&residency, "tampered vertex content SHA-256 mismatch");

    // 5. `.vchunk` instance `mesh_hash` disagrees with `WorldManifest.shared_meshes` -> rollback.
    let mut tampered_primary_c1 = load_baked_chunk(&build_dir, &manifest, c1)
        .unwrap()
        .expect("primary chunk (1, 0)");
    tampered_primary_c1.instances[0].mesh_hash = alt_hash.clone();
    let err_manifest_mismatch = residency
        .acquire_baked_chunk(&build_dir, &manifest, &tampered_primary_c1)
        .unwrap_err();
    assert_eq!(err_manifest_mismatch.code, ErrorCode::VerificationFailed);
    assert_baseline_intact(&residency, "chunk vs manifest mesh_hash mismatch");

    // 6. `vertex_count` mismatch (`vertex_count != vertices.len()`) -> VerificationFailed + rollback.
    let mut bad_vertex_count = alt_mesh.clone();
    bad_vertex_count.vertex_count += 1;
    write_shared_mesh_file(&second_build_dir, &alt_hash, &bad_vertex_count);
    let err_vcount = residency
        .acquire_chunk(&second_build_dir, &second_manifest, c1)
        .unwrap_err();
    assert_eq!(err_vcount.code, ErrorCode::VerificationFailed);
    assert_baseline_intact(&residency, "vertex_count mismatch");

    // 7. `index_count` mismatch (`index_count != indices.len()`) -> VerificationFailed + rollback.
    let mut bad_index_count = alt_mesh.clone();
    bad_index_count.index_count -= 1;
    write_shared_mesh_file(&second_build_dir, &alt_hash, &bad_index_count);
    let err_icount = residency
        .acquire_chunk(&second_build_dir, &second_manifest, c1)
        .unwrap_err();
    assert_eq!(err_icount.code, ErrorCode::VerificationFailed);
    assert_baseline_intact(&residency, "index_count mismatch");

    // 8. Full batch rollback: batch contains chunk (2, 0) with a valid brand-new `.vmesh` AND
    //    chunk (3, 0) with a broken `.vmesh` (index_count mismatch). Neither chunk nor the valid
    //    new mesh may remain resident after failure.
    let c2 = ChunkCoord::new(2, 0);
    let c3 = ChunkCoord::new(3, 0);
    let valid_new_mesh = make_custom_mesh("asset:valid_new_wedge", 3.0);
    let valid_new_hash = valid_new_mesh.mesh_hash.clone();
    write_shared_mesh_file(&second_build_dir, &valid_new_hash, &valid_new_mesh);

    let c2_rel = PathBuf::from("chunks").join(BakedChunk::file_name(c2));
    let c3_rel = PathBuf::from("chunks").join(BakedChunk::file_name(c3));
    let baked_c2 = retarget_chunk_to_mesh(
        &second_c1_template,
        c2,
        "asset:valid_new_wedge",
        &valid_new_hash,
    );
    let baked_c3 = retarget_chunk_to_mesh(&second_c1_template, c3, "asset:alt_pyramid", &alt_hash);
    write_baked_chunk_file(&second_build_dir, &c2_rel, &baked_c2);
    write_baked_chunk_file(&second_build_dir, &c3_rel, &baked_c3);

    let mut batch_manifest = second_manifest.clone();
    batch_manifest.world_revision = "rev-second-batch".to_string();
    batch_manifest.chunks.push(c2);
    batch_manifest.chunks.push(c3);
    batch_manifest.chunk_files.insert(chunk_key(c2), c2_rel);
    batch_manifest.chunk_files.insert(chunk_key(c3), c3_rel);
    update_manifest_asset_hash(
        &mut batch_manifest,
        "asset:valid_new_wedge",
        &valid_new_hash,
    );

    let err_batch = residency
        .acquire_chunks(&second_build_dir, &batch_manifest, [c2, c3])
        .unwrap_err();
    assert_eq!(err_batch.code, ErrorCode::VerificationFailed);
    assert!(
        residency.get_mesh(&valid_new_hash).is_none(),
        "valid mesh from earlier chunk in failed batch must be rolled back"
    );
    assert!(!residency.contains_chunk(&batch_manifest.world_revision, c2));
    assert!(!residency.contains_chunk(&batch_manifest.world_revision, c3));
    assert_baseline_intact(&residency, "multi-chunk batch rollback");

    // 9. Single chunk referencing both valid_new_mesh and broken alt_mesh also rolls back atomically.
    let mut mixed_chunk = baked_c2.clone();
    let mut bad_inst = baked_c3.instances[0].clone();
    bad_inst.entity_id = "mixed_broken_instance".to_string();
    bad_inst.home_chunk = c2;
    bad_inst.intersected_chunks = vec![c2];
    mixed_chunk.instances.push(bad_inst);

    let err_mixed = residency
        .acquire_baked_chunk(&second_build_dir, &batch_manifest, &mixed_chunk)
        .unwrap_err();
    assert_eq!(err_mixed.code, ErrorCode::VerificationFailed);
    assert!(residency.get_mesh(&valid_new_hash).is_none());
    assert_baseline_intact(&residency, "single-chunk mixed valid+broken rollback");

    // 10. Existing residency table remains healthy: valid chunk (1, 0) from primary build still
    //     acquires cleanly, reuses box_hash without another disk read, and releases to zero.
    let acq_valid = residency
        .acquire_chunk(&build_dir, &manifest, c1)
        .expect("primary valid chunk (1, 0) must still succeed after rollbacks");
    assert!(acq_valid.newly_loaded_meshes.is_empty());
    assert_eq!(acq_valid.reused_mesh_bindings, 1);
    assert_eq!(residency.stats().disk_load_count, 1);
    assert_eq!(residency.stats().total_holder_count, 2);
    assert_eq!(residency.stats().resident_total_bytes, 720);

    residency.release_chunk(&manifest.world_revision, c0);
    residency.release_chunk(&manifest.world_revision, c1);
    assert!(residency.is_empty());
    assert_eq!(residency.stats().resident_total_bytes, 0);

    let _ = fs::remove_dir_all(&root);
}
