//! V0.4 Baker v2 integration tests: binary `.vgeom`/`.vmesh`, `VMS2` meshlets,
//! exact `ArtifactRefEntry.{vertex_count,index_count}`, non-hashed `submesh_material_sources`,
//! 5-slot PBR texture caching, and M23 incremental fault -> fix -> undo with zero geometry rewrites.

use std::fs;
use std::path::{Path, PathBuf};

use vectis_baker::{
    build_world, load_and_validate_geometry_asset, load_and_validate_material_asset,
    load_asset_catalog, meshlet, shared_geometry_path, AlphaMode, SharedAssetCache,
    ASSET_CATALOG_FORMAT_VERSION, GEOMETRY_ARTIFACT_VERSION, GEOMETRY_BINARY_MAGIC,
    GLTF_IMPORTER_VERSION, MATERIAL_ARTIFACT_VERSION, SHARED_MESH_BINARY_MAGIC,
};
use vectis_protocol::WorldBuildRequest;
use vectis_world::{load_world_manifest, shared_mesh_path};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

#[test]
fn v04_m23_rig_world_bake_binary_vms2_incremental_fix_and_undo() {
    let props_dir = repo_root().join("artifacts/v04/assets/street_props");
    let rig_src = props_dir.join("rig_world");

    let tmp = std::env::temp_dir().join(format!("vectis_v04_bake_m23_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let build_dir = tmp.join("build");
    let world_dir = tmp.join("rig_world_copy");
    let layers_dir = world_dir.join("layers");
    fs::create_dir_all(&layers_dir).unwrap();

    // Rewrite relative `../prop_*.gltf` paths so our temp world references the real props_dir cleanly
    // without touching anything under artifacts/. Actually, vectis classify_world_asset requires relative
    // paths under world_dir, so copy the prop glTF/bin/png files or place world_dir inside tmp/street_props/rig_world!
    let stage_props = tmp.join("street_props");
    let stage_rig = stage_props.join("rig_world");
    let stage_layers = stage_rig.join("layers");
    fs::create_dir_all(&stage_layers).unwrap();
    for entry in fs::read_dir(&props_dir).unwrap() {
        let entry = entry.unwrap();
        let path = entry.path();
        if path.is_file() {
            let ext = path
                .extension()
                .and_then(|e| e.to_str())
                .unwrap_or_default()
                .to_ascii_lowercase();
            if matches!(ext.as_str(), "gltf" | "bin" | "png") {
                fs::copy(&path, stage_props.join(entry.file_name())).unwrap();
            }
        }
    }
    fs::copy(
        rig_src.join("world_m23_fault.vworld"),
        stage_rig.join("world_m23_fault.vworld"),
    )
    .unwrap();
    fs::copy(
        rig_src.join("layers/base_rig.vlayer"),
        stage_layers.join("base_rig.vlayer"),
    )
    .unwrap();
    let fault_layer_path = stage_layers.join("m23_fault_override.vlayer");
    let fault_layer_original =
        fs::read_to_string(rig_src.join("layers/m23_fault_override.vlayer")).unwrap();
    fs::write(&fault_layer_path, &fault_layer_original).unwrap();

    let world_file = stage_rig.join("world_m23_fault.vworld");

    // 1. Initial bake with pre-seeded M23 faulty roughness override active
    let r_fault = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("bake M23 faulty rig world");

    let cat_fault = load_asset_catalog(&build_dir, &r_fault.world_revision).unwrap();
    assert_eq!(cat_fault.format_version, ASSET_CATALOG_FORMAT_VERSION);
    assert_eq!(ASSET_CATALOG_FORMAT_VERSION, 2);
    assert_eq!(GEOMETRY_ARTIFACT_VERSION, 3);
    assert_eq!(MATERIAL_ARTIFACT_VERSION, 2);
    assert_eq!(GLTF_IMPORTER_VERSION, 2);

    let panel_fault_asset = "../prop_m23_matte_panel_faulty_roughness.gltf";
    let bind_fault = cat_fault
        .assets
        .get(panel_fault_asset)
        .expect("faulty panel binding in catalog");
    let geom_hash = bind_fault.geometry_hash.clone();
    let mesh_hash = bind_fault.shared_mesh_hash.clone();

    // Verify exact vertex_count & index_count on ArtifactRefEntry
    let geom_ref = cat_fault.geometries.get(&geom_hash).unwrap();
    let loaded_geom = load_and_validate_geometry_asset(&build_dir, &geom_hash).unwrap();
    assert_eq!(geom_ref.vertex_count, loaded_geom.asset.vertex_count);
    assert_eq!(geom_ref.index_count, loaded_geom.asset.index_count);
    assert!(geom_ref.vertex_count > 0 && geom_ref.index_count > 0);

    // Verify on-disk formats: VGEO binary, VMSH binary, and VMS2 meshlet pages!
    let vgeo_bytes = fs::read(shared_geometry_path(&build_dir, &geom_hash)).unwrap();
    assert_eq!(&vgeo_bytes[0..4], GEOMETRY_BINARY_MAGIC);
    assert_eq!(&vgeo_bytes[4..8], &2u32.to_le_bytes());
    let vmsh_bytes = fs::read(shared_mesh_path(&build_dir, &mesh_hash)).unwrap();
    assert_eq!(&vmsh_bytes[0..4], SHARED_MESH_BINARY_MAGIC);

    let manifest_fault = load_world_manifest(&build_dir, Some(&r_fault.world_revision)).unwrap();
    let meshlet_pages: Vec<_> = manifest_fault
        .dependencies
        .iter()
        .filter(|d| d.kind == "meshlet_page")
        .collect();
    assert!(!meshlet_pages.is_empty());
    for page_dep in meshlet_pages {
        let page_bytes = fs::read(build_dir.join(&page_dep.path)).unwrap();
        assert_eq!(page_bytes.len() % meshlet::CLUSTER_BYTES, 0);
        for cluster in page_bytes.as_chunks::<{ meshlet::CLUSTER_BYTES }>().0 {
            assert_eq!(
                &cluster[meshlet::CLUSTER_BYTES - 4..],
                meshlet::CLUSTER_MAGIC
            );
        }
    }

    // Verify non-hashed source metadata records faulty ORM texture filename & channel roles
    assert_eq!(bind_fault.submesh_material_sources.len(), 2);
    let panel_src = &bind_fault.submesh_material_sources[1];
    assert_eq!(
        panel_src.material_name.as_deref(),
        Some("mat_m23_matte_panel_faulty_roughness")
    );
    let mr_slot = panel_src
        .texture_slots
        .iter()
        .find(|s| s.slot == "metallicRoughnessTexture")
        .expect("MR slot metadata");
    assert_eq!(mr_slot.source_uri, "prop_m23_panel_orm_faulty_linear.png");
    assert_eq!(
        mr_slot.channel_roles,
        "R=occlusion, G=roughness, B=metallic"
    );

    // Verify SharedAssetCache loads all PBR texture slots (albedo + normal + ORM)
    let mut cache = SharedAssetCache::new();
    let loaded_asset = cache
        .load_from_catalog(&build_dir, &cat_fault, panel_fault_asset)
        .unwrap();
    let panel_mat = &loaded_asset.submesh_materials[1];
    assert_eq!(panel_mat.alpha_mode, AlphaMode::Opaque);
    assert!(panel_mat.base_color_texture.is_some());
    assert!(panel_mat.normal_texture.is_some());
    assert!(panel_mat.metallic_roughness_texture.is_some());
    assert!(panel_mat.occlusion_texture.is_some());
    assert!(loaded_asset
        .textures
        .contains_key(&panel_mat.normal_texture.as_ref().unwrap().texture_hash));
    assert!(loaded_asset.textures.contains_key(
        &panel_mat
            .metallic_roughness_texture
            .as_ref()
            .unwrap()
            .texture_hash
    ));

    // 2. Fix M23 fault by clearing override layer -> points back to clean `../prop_m23_matte_panel.gltf`
    fs::write(&fault_layer_path, "schema_version 1\n").unwrap();
    let r_fixed = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after fixing M23 fault");

    assert!(r_fixed.incremental);
    assert_ne!(r_fixed.world_revision, r_fault.world_revision);
    assert_eq!(
        r_fixed.geometries_written, 0,
        "fixing roughness texture must NEVER rewrite unchanged geometry!"
    );
    assert_eq!(r_fixed.shared_meshes_written, 0);
    assert_eq!(r_fixed.geometries_reused, cat_fault.geometries.len());
    assert!(r_fixed.geometries_reused >= 4);
    assert_eq!(r_fixed.materials_written, 1);
    assert_eq!(r_fixed.textures_written, 1);

    let cat_fixed = load_asset_catalog(&build_dir, &r_fixed.world_revision).unwrap();
    let bind_fixed = cat_fixed
        .assets
        .get("../prop_m23_matte_panel.gltf")
        .unwrap();
    assert_eq!(bind_fixed.geometry_hash, geom_hash);
    assert_eq!(bind_fixed.shared_mesh_hash, mesh_hash);
    assert_ne!(
        bind_fixed.submesh_materials[1],
        bind_fault.submesh_materials[1]
    );
    let fixed_mr_slot = bind_fixed.submesh_material_sources[1]
        .texture_slots
        .iter()
        .find(|s| s.slot == "metallicRoughnessTexture")
        .unwrap();
    assert_eq!(fixed_mr_slot.source_uri, "prop_m23_panel_orm_linear.png");
    assert_eq!(
        fs::read(shared_geometry_path(&build_dir, &geom_hash)).unwrap(),
        vgeo_bytes,
        "binary .vgeom on disk must remain byte-for-byte untouched"
    );

    // 3. Undo fix -> restores exact original revision & old revisions remain valid
    fs::write(&fault_layer_path, &fault_layer_original).unwrap();
    let r_undone = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after undo");
    assert_eq!(r_undone.world_revision, r_fault.world_revision);
    assert_eq!(r_undone.geometries_written, 0);
    assert_eq!(r_undone.materials_written, 0);
    assert_eq!(r_undone.textures_written, 0);

    // Historical fixed revision catalog & material remain readable!
    let (mat_fixed_hist, _) =
        load_and_validate_material_asset(&build_dir, &bind_fixed.submesh_materials[1]).unwrap();
    assert_eq!(
        mat_fixed_hist.material_hash,
        bind_fixed.submesh_materials[1]
    );

    let _ = fs::remove_dir_all(&tmp);
}
