//! Incremental baking, dependency tracking, and atomic publication integration tests
//! (`m2_bake_dependencies`, `m2_bake_atomic_publish`, `m2_bake_incremental`).

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};

use serde_json::json;
use vectis_baker::{
    build_world, build_world_with_options, load_and_validate_geometry_asset,
    load_and_validate_material_asset, load_and_validate_texture_asset, load_asset_catalog,
    shared_geometry_path, validate_world, BakeFailStage, GltfImportSettings, WorldBuildOptions,
};
use vectis_math::ChunkCoord;
use vectis_protocol::{ErrorCode, WorldBuildRequest};
use vectis_world::{
    load_and_validate_shared_mesh, load_baked_chunk, load_provenance_index, load_world_manifest,
    sha256_hex,
};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vectis_m2_bake_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_solid_rgba_png(path: &Path, width: u32, height: u32, rgba: [u8; 4]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 4);
    for _ in 0..((width as usize) * (height as usize)) {
        pixels.extend_from_slice(&rgba);
    }
    let file = File::create(path).unwrap();
    let mut enc = png::Encoder::new(BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&pixels).unwrap();
}

/// Write a non-cube triangular prism spanning `x in [min_x, max_x]`, `y in [0, height_y]`,
/// `z in [-1, 1]` with `POSITION`, `NORMAL`, `TEXCOORD_0`, and `u16` indices into `bin_path`,
/// plus a `.gltf` referencing `bin_uri` and `png_uri`.
fn write_prism_gltf(
    gltf_path: &Path,
    bin_path: &Path,
    bin_uri: &str,
    png_uri: &str,
    min_x: f32,
    max_x: f32,
    height_y: f32,
) {
    if let Some(parent) = gltf_path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    if let Some(parent) = bin_path.parent() {
        fs::create_dir_all(parent).unwrap();
    }

    let verts: [([f32; 3], [f32; 3], [f32; 2]); 6] = [
        // Bottom triangle (y = 0)
        ([min_x, 0.0, -1.0], [0.0, -1.0, 0.0], [0.0, 0.0]),
        ([max_x, 0.0, -1.0], [0.0, -1.0, 0.0], [1.0, 0.0]),
        ([min_x, 0.0, 1.0], [0.0, -1.0, 0.0], [0.0, 1.0]),
        // Vertical fin triangle rising to y = height_y
        ([min_x, 0.0, -1.0], [0.0, 0.0, -1.0], [0.0, 0.0]),
        ([min_x, height_y, -1.0], [0.0, 0.0, -1.0], [0.0, 1.0]),
        ([max_x, 0.0, 1.0], [0.0, 0.0, -1.0], [1.0, 0.0]),
    ];
    let mut bin = Vec::new();
    for (p, n, uv) in verts {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
        for c in n {
            bin.extend_from_slice(&c.to_le_bytes());
        }
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for idx in 0..6u16 {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    fs::write(bin_path, &bin).unwrap();

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "mode": 4,
                "attributes": {
                    "POSITION": 0,
                    "NORMAL": 1,
                    "TEXCOORD_0": 2
                },
                "indices": 3,
                "material": 0
            }]
        }],
        "materials": [{
            "alphaMode": "OPAQUE",
            "pbrMetallicRoughness": {
                "baseColorFactor": [0.9, 0.85, 0.8, 1.0],
                "metallicFactor": 0.1,
                "roughnessFactor": 0.6,
                "baseColorTexture": { "index": 0, "texCoord": 0 }
            }
        }],
        "textures": [{ "source": 0 }],
        "images": [{ "uri": png_uri, "mimeType": "image/png" }],
        "buffers": [{ "uri": bin_uri, "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 192, "byteStride": 32, "target": 34962 },
            { "buffer": 0, "byteOffset": 192, "byteLength": 12, "target": 34963 }
        ],
        "accessors": [
            { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 6, "type": "VEC3" },
            { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 6, "type": "VEC3" },
            { "bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": 6, "type": "VEC2" },
            { "bufferView": 1, "byteOffset": 0, "componentType": 5123, "count": 6, "type": "SCALAR" }
        ]
    });
    fs::write(gltf_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
}

fn assert_builds_equivalent(inc_dir: &Path, full_dir: &Path, rev: &str) {
    let m_inc = load_world_manifest(inc_dir, Some(rev)).unwrap();
    let m_full = load_world_manifest(full_dir, Some(rev)).unwrap();
    assert_eq!(m_inc.world_revision, m_full.world_revision);
    assert_eq!(m_inc.chunks, m_full.chunks);
    assert_eq!(m_inc.chunk_files, m_full.chunk_files);
    assert_eq!(m_inc.entity_chunk_index, m_full.entity_chunk_index);
    assert_eq!(m_inc.shared_meshes, m_full.shared_meshes);
    assert_eq!(m_inc.dependencies, m_full.dependencies);

    let c_inc = load_asset_catalog(inc_dir, rev).unwrap();
    let c_full = load_asset_catalog(full_dir, rev).unwrap();
    assert_eq!(c_inc, c_full);

    for &coord in &m_full.chunks {
        let b_inc = load_baked_chunk(inc_dir, &m_inc, coord).unwrap();
        let b_full = load_baked_chunk(full_dir, &m_full, coord).unwrap();
        assert_eq!(b_inc, b_full, "chunk {coord} diverged from full rebake");
    }
}

#[test]
fn m2_bake_dependencies() {
    let root = temp_test_dir("dependencies");
    let src_dir = root.join("src");
    let build_dir = root.join("build");
    fs::create_dir_all(src_dir.join("layers")).unwrap();

    let tower_gltf = src_dir.join("assets/tower.gltf");
    let tower_bin = src_dir.join("assets/buffers/tower.bin");
    let wall_png = src_dir.join("assets/textures/wall.png");
    write_solid_rgba_png(&wall_png, 2, 2, [180, 120, 70, 255]);
    // Off-center local bounds: x in [2, 8], y in [0, 10], z in [-1, 1].
    write_prism_gltf(
        &tower_gltf,
        &tower_bin,
        "buffers/tower.bin",
        "textures/wall.png",
        2.0,
        8.0,
        10.0,
    );

    let alt_gltf = src_dir.join("assets/tower_alt.gltf");
    let alt_bin = src_dir.join("assets/buffers/tower_alt.bin");
    write_prism_gltf(
        &alt_gltf,
        &alt_bin,
        "buffers/tower_alt.bin",
        "textures/wall.png",
        0.0,
        4.0,
        6.0,
    );

    let world_file = src_dir.join("world.vworld");
    let base_layer = src_dir.join("layers/base.vlayer");
    let ov_layer = src_dir.join("layers/override.vlayer");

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
    layer "override" path="layers/override.vlayer"
}
"#,
    )
    .unwrap();
    fs::write(
        &base_layer,
        r#"
schema_version 1
entity "tower_e" {
    asset "assets/tower.gltf"
    position x=250.0 y=0.0 z=128.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "box_e" {
    asset "builtin:box"
    position x=270.0 y=2.0 z=128.0
    half_extents x=1.0 y=2.0 z=1.0
}
"#,
    )
    .unwrap();
    fs::write(&ov_layer, "schema_version 1\n").unwrap();

    // 1. validate_world validates real glTF + external `.bin` + `.png` and computes geometry chunks.
    let val = validate_world(&world_file);
    assert!(
        val.valid,
        "valid glTF world failed validation: {:?}",
        val.issues
    );
    assert_eq!(val.entity_count, 2);
    assert_eq!(val.chunk_count, 2);

    // 2. build_world computes world AABB, home_chunk, and cross-chunk refs from effective geometry.
    let report = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("bake glTF + builtin:box world");

    let manifest = load_world_manifest(&build_dir, Some(&report.world_revision)).unwrap();
    let c0 = load_baked_chunk(&build_dir, &manifest, ChunkCoord::new(0, 0))
        .unwrap()
        .expect("chunk (0,0)");
    let c1 = load_baked_chunk(&build_dir, &manifest, ChunkCoord::new(1, 0))
        .unwrap()
        .expect("chunk (1,0)");

    // tower_e effective world AABB: [250+2, 0+0, 128-1] .. [250+8, 0+10, 128+1] = [252..258]
    // -> home_chunk (0,0), straddles x=256 into chunk (1,0)!
    let tower_inst = c0
        .instances
        .iter()
        .find(|i| i.entity_id == "tower_e")
        .expect("tower_e in chunk (0,0)");
    assert!((tower_inst.aabb.min.x - 252.0).abs() < 1e-6);
    assert!((tower_inst.aabb.max.x - 258.0).abs() < 1e-6);
    assert!((tower_inst.aabb.max.y - 10.0).abs() < 1e-6);
    assert_eq!(tower_inst.home_chunk, ChunkCoord::new(0, 0));
    assert_eq!(
        tower_inst.intersected_chunks,
        vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]
    );
    assert!(
        c1.external_refs
            .iter()
            .any(|xr| xr.entity_id == "tower_e" && xr.primary_chunk == ChunkCoord::new(0, 0)),
        "chunk (1,0) must carry cross-chunk external_ref for straddling glTF geometry"
    );

    // Chunks reference shared assets only (never inline geometry or texture pixel payloads).
    let raw_c0 =
        fs::read_to_string(build_dir.join(manifest.chunk_files.get("0,0").unwrap())).unwrap();
    assert!(!raw_c0.contains("\"vertices\""));
    assert!(!raw_c0.contains("\"indices\""));
    assert!(!raw_c0.contains("rgba8"));

    // Provenance index locates the exact `asset` field in base layer and after layer override.
    let prov = load_provenance_index(&build_dir, &report.world_revision).unwrap();
    let asset_loc = prov
        .lookup("tower_e", "asset")
        .expect("provenance must locate asset field");
    assert_eq!(asset_loc.layer, "base");
    assert_eq!(asset_loc.field_path, "asset");
    assert!(asset_loc.file.ends_with("base.vlayer"));

    // Manifest dependencies cover external `.bin` buffer, `.png` image, import config, and format versions.
    let expected_bin_sha = sha256_hex(&fs::read(&tower_bin).unwrap());
    let expected_png_sha = sha256_hex(&fs::read(&wall_png).unwrap());
    assert!(manifest
        .dependencies
        .iter()
        .any(|d| d.kind == "gltf" && d.name == "assets/tower.gltf"));
    assert!(manifest
        .dependencies
        .iter()
        .any(|d| d.kind == "gltf_buffer" && d.sha256 == expected_bin_sha));
    assert!(manifest
        .dependencies
        .iter()
        .any(|d| d.kind == "gltf_image" && d.sha256 == expected_png_sha));
    let import_dep_0 = manifest
        .dependencies
        .iter()
        .find(|d| d.kind == "import_config")
        .expect("import_config dependency present")
        .clone();
    assert!(manifest
        .dependencies
        .iter()
        .any(|d| d.kind == "format_version"));

    // Changing import settings updates the `import_config` dependency and world_revision.
    let alt_opts = WorldBuildOptions {
        import_settings: GltfImportSettings {
            generate_flat_normals: false,
            ..GltfImportSettings::default()
        },
        fail_at: None,
    };
    let report_alt_cfg = build_world_with_options(
        &WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_dir.clone(),
            full_rebake: false,
            compile_shaders: false,
        },
        &alt_opts,
    )
    .expect("bake with custom import settings");
    assert_ne!(report_alt_cfg.world_revision, report.world_revision);
    let manifest_alt_cfg =
        load_world_manifest(&build_dir, Some(&report_alt_cfg.world_revision)).unwrap();
    let import_dep_1 = manifest_alt_cfg
        .dependencies
        .iter()
        .find(|d| d.kind == "import_config")
        .unwrap();
    assert_ne!(import_dep_1.sha256, import_dep_0.sha256);

    // Override `asset` in higher layer -> provenance updates to `override`.
    fs::write(
        &ov_layer,
        r#"
schema_version 1
override "tower_e" {
    asset "assets/tower_alt.gltf"
}
"#,
    )
    .unwrap();
    let report_ov = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("bake with overridden asset");
    let prov_ov = load_provenance_index(&build_dir, &report_ov.world_revision).unwrap();
    let asset_loc_ov = prov_ov.lookup("tower_e", "asset").unwrap();
    assert_eq!(asset_loc_ov.layer, "override");
    assert!(asset_loc_ov.file.ends_with("override.vlayer"));

    // Unknown / missing / unsupported assets must NEVER silently fall back to builtin:box.
    for bad_asset in [
        "builtin:sphere",
        "assets/missing.gltf",
        "assets/model.obj",
        "unknown_prop",
        "custom:mesh",
    ] {
        fs::write(
            &ov_layer,
            format!("schema_version 1\noverride \"tower_e\" {{\n    asset \"{bad_asset}\"\n}}\n"),
        )
        .unwrap();
        let bad_val = validate_world(&world_file);
        assert!(
            !bad_val.valid,
            "unknown asset '{bad_asset}' must fail validate_world"
        );
        assert!(
            bad_val.issues.iter().any(|i| {
                i.location
                    .as_ref()
                    .is_some_and(|loc| loc.field_path == "asset" && loc.layer == "override")
            }),
            "issue for '{bad_asset}' must point to `asset` field in override layer: {:?}",
            bad_val.issues
        );
        let bad_build = build_world(&WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_dir.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap_err();
        assert_eq!(bad_build.code, ErrorCode::WorldValidationFailed);
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn m2_bake_atomic_publish() {
    let root = temp_test_dir("atomic_publish");
    let src_dir = root.join("src");
    let build_dir = root.join("build");
    fs::create_dir_all(src_dir.join("layers")).unwrap();

    let gltf_path = src_dir.join("assets/house.gltf");
    let bin_path = src_dir.join("assets/house.bin");
    let png_path = src_dir.join("assets/house.png");
    write_solid_rgba_png(&png_path, 2, 2, [50, 130, 210, 255]);
    write_prism_gltf(
        &gltf_path,
        &bin_path,
        "house.bin",
        "house.png",
        0.0,
        2.0,
        4.0,
    );

    let world_file = src_dir.join("world.vworld");
    let base_layer = src_dir.join("layers/base.vlayer");
    fs::write(
        &world_file,
        r#"
schema_version 1
chunk_size 256.0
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
entity "house_a" {
    asset "assets/house.gltf"
    position x=20.0 y=0.0 z=20.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
    )
    .unwrap();

    // Baseline valid revision (rev1).
    let req = WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    };
    let r1 = build_world(&req).expect("baseline bake rev1");
    let rev1 = r1.world_revision.clone();
    let m1 = load_world_manifest(&build_dir, None).unwrap();
    let cat1 = load_asset_catalog(&build_dir, &rev1).unwrap();
    assert_eq!(m1.world_revision, rev1);

    // Mutate PNG, geometry vertices, and entity position so rev2 writes across every stage.
    write_solid_rgba_png(&png_path, 2, 2, [220, 70, 40, 255]);
    write_prism_gltf(
        &gltf_path,
        &bin_path,
        "house.bin",
        "house.png",
        0.0,
        5.0,
        6.0,
    );
    fs::write(
        &base_layer,
        r#"
schema_version 1
entity "house_a" {
    asset "assets/house.gltf"
    position x=40.0 y=0.0 z=20.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
    )
    .unwrap();

    // Inject mid-bake I/O failures in pipeline order across every single stage before publish.
    let fail_stages = [
        BakeFailStage::WriteSharedTexture,
        BakeFailStage::WriteSharedMaterial,
        BakeFailStage::WriteSharedGeometry,
        BakeFailStage::WriteChunk,
        BakeFailStage::WriteProvenance,
        BakeFailStage::WriteAssetCatalog,
        BakeFailStage::WriteManifest,
        BakeFailStage::VerifyArtifacts,
        BakeFailStage::PublishLatestPointer,
    ];

    for stage in fail_stages {
        let opts = WorldBuildOptions {
            import_settings: GltfImportSettings::default(),
            fail_at: Some(stage),
        };
        let err = build_world_with_options(&req, &opts).unwrap_err();
        assert_eq!(
            err.code,
            ErrorCode::IoError,
            "stage {stage:?} should return IoError"
        );

        // Previous published revision `rev1` MUST remain live, intact, and fully verifiable.
        let latest = load_world_manifest(&build_dir, None)
            .expect("latest_revision.json must remain readable after mid-bake failure");
        assert_eq!(
            latest, m1,
            "latest manifest drifted after simulated failure at {stage:?}"
        );
        let rev1_cat = load_asset_catalog(&build_dir, &rev1).unwrap();
        assert_eq!(rev1_cat, cat1);
        let _ = load_provenance_index(&build_dir, &rev1).unwrap();
        let bind1 = rev1_cat.assets.get("assets/house.gltf").unwrap();
        let _ = load_and_validate_shared_mesh(&build_dir, &bind1.shared_mesh_hash).unwrap();
        let _ = load_and_validate_geometry_asset(&build_dir, &bind1.geometry_hash).unwrap();
        let _ = load_and_validate_material_asset(&build_dir, &bind1.submesh_materials[0]).unwrap();
        let _ = load_and_validate_texture_asset(&build_dir, &bind1.texture_hashes[0]).unwrap();
        let chunk_c0 = load_baked_chunk(&build_dir, &latest, ChunkCoord::new(0, 0))
            .unwrap()
            .expect("rev1 chunk (0,0) still readable");
        assert_eq!(chunk_c0.instances[0].world_position.x, 20.0);
    }

    // Real pre-publish verification rejection: tamper with the newly staged rev2 geometry file
    // on disk (while rev1's geometry file remains untouched) and verify build fails BEFORE
    // switching `latest_revision.json`, keeping rev1 live and readable.
    let bind1_geom_hash = cat1
        .assets
        .get("assets/house.gltf")
        .unwrap()
        .geometry_hash
        .clone();
    let rev2_geom_path = fs::read_dir(build_dir.join("shared").join("geometries"))
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .find(|p| {
            p.file_stem()
                .and_then(|s| s.to_str())
                .is_some_and(|stem| stem != bind1_geom_hash)
        })
        .expect("rev2 staged geometry exists from earlier stage");
    fs::write(&rev2_geom_path, b"{corrupt_geometry_json").unwrap();
    let corrupt_err = build_world(&req).unwrap_err();
    assert_eq!(corrupt_err.code, ErrorCode::InternalError);
    assert_eq!(
        load_world_manifest(&build_dir, None).unwrap(),
        m1,
        "failed pre-publish verification must keep rev1 live"
    );
    fs::remove_file(&rev2_geom_path).unwrap();

    // Normal bake without failure atomically publishes rev2 while preserving historical rev1.
    let r2 = build_world(&req).expect("clean publish rev2");
    assert_ne!(r2.world_revision, rev1);
    let m2 = load_world_manifest(&build_dir, None).unwrap();
    assert_eq!(m2.world_revision, r2.world_revision);
    let m1_hist = load_world_manifest(&build_dir, Some(&rev1)).unwrap();
    assert_eq!(m1_hist, m1);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn m2_bake_incremental() {
    let root = temp_test_dir("incremental");
    let src_dir = root.join("src");
    let build_inc = root.join("build_inc");
    let build_full = root.join("build_full");
    fs::create_dir_all(src_dir.join("layers")).unwrap();

    let prop_gltf = src_dir.join("assets/prop.gltf");
    let prop_bin = src_dir.join("assets/prop.bin");
    let prop_png = src_dir.join("assets/prop.png");
    write_solid_rgba_png(&prop_png, 2, 2, [40, 180, 90, 255]);
    // Local x in [0, 2]; at position x=250 -> world_aabb.x = [250, 252] (chunk (0,0) only).
    write_prism_gltf(&prop_gltf, &prop_bin, "prop.bin", "prop.png", 0.0, 2.0, 4.0);

    let world_file = src_dir.join("world.vworld");
    let base_layer = src_dir.join("layers/base.vlayer");
    let ov_layer = src_dir.join("layers/override.vlayer");

    let write_world = |az: f64, el: f64| {
        fs::write(
            &world_file,
            format!(
                r#"
schema_version 1
chunk_size 256.0
units "meters"
lighting {{
    sun_angle azimuth={az:.1} elevation={el:.1}
}}
layers {{
    layer "base" path="layers/base.vlayer"
    layer "override" path="layers/override.vlayer"
}}
"#
            ),
        )
        .unwrap();
    };
    write_world(35.0, 55.0);

    fs::write(
        &base_layer,
        r#"
schema_version 1
entity "prop_e" {
    asset "assets/prop.gltf"
    position x=250.0 y=0.0 z=128.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "anchor_box" {
    asset "builtin:box"
    position x=270.0 y=2.0 z=128.0
    half_extents x=1.0 y=2.0 z=1.0
}
"#,
    )
    .unwrap();
    fs::write(&ov_layer, "schema_version 1\n").unwrap();

    // Baseline bake.
    let r0 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("baseline bake");
    assert_eq!(r0.geometries_written, 2);
    assert_eq!(r0.shared_meshes_written, 2);
    assert_eq!(r0.materials_written, 2);
    assert_eq!(r0.textures_written, 1);

    let cat0 = load_asset_catalog(&build_inc, &r0.world_revision).unwrap();
    let prop_geom_0 = cat0
        .assets
        .get("assets/prop.gltf")
        .unwrap()
        .geometry_hash
        .clone();
    let prop_geom_bytes_0 = fs::read(shared_geometry_path(&build_inc, &prop_geom_0)).unwrap();

    // Step 1: Change ONLY sun angle -> ZERO geometry/mesh/material/texture/chunk writes!
    write_world(120.0, 40.0);
    let r1 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after sun_angle edit");
    assert!(r1.incremental);
    assert_ne!(r1.world_revision, r0.world_revision);
    assert_eq!(r1.geometries_written, 0);
    assert_eq!(r1.geometries_reused, 2);
    assert_eq!(r1.shared_meshes_written, 0);
    assert_eq!(r1.shared_meshes_reused, 2);
    assert_eq!(r1.materials_written, 0);
    assert_eq!(r1.materials_reused, 2);
    assert_eq!(r1.textures_written, 0);
    assert_eq!(r1.textures_reused, 1);
    assert!(r1.updated_chunks.is_empty());

    // Step 2: Change ONLY external PNG -> ZERO geometry/mesh writes, only texture & material updated!
    write_solid_rgba_png(&prop_png, 2, 2, [210, 150, 30, 255]);
    let r2 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after PNG swap");
    assert!(r2.incremental);
    assert_ne!(r2.world_revision, r1.world_revision);
    assert_eq!(r2.geometries_written, 0);
    assert_eq!(r2.geometries_reused, 2);
    assert_eq!(r2.shared_meshes_written, 0);
    assert_eq!(r2.shared_meshes_reused, 2);
    assert_eq!(r2.textures_written, 1);
    assert_eq!(r2.materials_written, 1);
    assert_eq!(r2.materials_reused, 1);
    assert!(r2.updated_chunks.is_empty());
    assert_eq!(
        fs::read(shared_geometry_path(&build_inc, &prop_geom_0)).unwrap(),
        prop_geom_bytes_0
    );

    // Step 3: Modify vertices in `.bin` extending local X to [0, 8] -> crosses x=256 into chunk (1,0)!
    write_prism_gltf(&prop_gltf, &prop_bin, "prop.bin", "prop.png", 0.0, 8.0, 4.0);
    let r3 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after vertex modification");
    assert!(r3.incremental);
    assert_ne!(r3.world_revision, r2.world_revision);
    assert_eq!(r3.geometries_written, 1);
    assert_eq!(r3.geometries_reused, 1);
    assert_eq!(r3.shared_meshes_written, 1);
    assert_eq!(r3.shared_meshes_reused, 1);
    assert_eq!(r3.textures_written, 0);
    assert_eq!(r3.textures_reused, 1);
    assert_eq!(r3.materials_written, 0);
    assert_eq!(r3.materials_reused, 2);
    assert_eq!(
        r3.updated_chunks,
        vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]
    );

    let m3 = load_world_manifest(&build_inc, Some(&r3.world_revision)).unwrap();
    let cat3 = load_asset_catalog(&build_inc, &r3.world_revision).unwrap();
    let prop_geom_3 = cat3
        .assets
        .get("assets/prop.gltf")
        .unwrap()
        .geometry_hash
        .clone();
    assert_ne!(prop_geom_3, prop_geom_0);
    let c0_3 = load_baked_chunk(&build_inc, &m3, ChunkCoord::new(0, 0))
        .unwrap()
        .unwrap();
    let c1_3 = load_baked_chunk(&build_inc, &m3, ChunkCoord::new(1, 0))
        .unwrap()
        .unwrap();
    assert!((c0_3.instances[0].aabb.max.x - 258.0).abs() < 1e-6);
    assert_eq!(
        c0_3.instances[0].intersected_chunks,
        vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]
    );
    assert!(c1_3.external_refs.iter().any(|xr| xr.entity_id == "prop_e"));

    // Step 4: Cross-chunk move via override layer -> matches clean full rebake.
    fs::write(
        &ov_layer,
        "schema_version 1\noverride \"prop_e\" {\n    position x=260.0\n}\n",
    )
    .unwrap();
    let r4 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after cross-chunk move");
    assert_eq!(r4.geometries_written, 0);
    assert_eq!(r4.materials_written, 0);
    assert_eq!(r4.textures_written, 0);
    assert_eq!(
        r4.updated_chunks,
        vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]
    );

    let _ = fs::remove_dir_all(&build_full);
    let r4_full = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_full.clone(),
        full_rebake: true,
        compile_shaders: false,
    })
    .expect("full rebake after cross-chunk move");
    assert_eq!(r4.world_revision, r4_full.world_revision);
    assert_builds_equivalent(&build_inc, &build_full, &r4.world_revision);

    // Step 5: Delete entity via `remove` -> matches clean full rebake.
    fs::write(&ov_layer, "schema_version 1\nremove \"prop_e\"\n").unwrap();
    let r5 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after entity delete");
    let _ = fs::remove_dir_all(&build_full);
    let r5_full = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_full.clone(),
        full_rebake: true,
        compile_shaders: false,
    })
    .expect("full rebake after entity delete");
    assert_eq!(r5.world_revision, r5_full.world_revision);
    assert_builds_equivalent(&build_inc, &build_full, &r5.world_revision);

    // Step 6: Undo override layer -> matches r3 and clean full rebake.
    fs::write(&ov_layer, "schema_version 1\n").unwrap();
    let r6 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after undo");
    assert_eq!(r6.world_revision, r3.world_revision);
    assert_eq!(r6.geometries_written, 0);
    assert_eq!(r6.materials_written, 0);
    assert_eq!(r6.textures_written, 0);

    let _ = fs::remove_dir_all(&build_full);
    let r6_full = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build_full.clone(),
        full_rebake: true,
        compile_shaders: false,
    })
    .expect("full rebake after undo");
    assert_eq!(r6.world_revision, r6_full.world_revision);
    assert_builds_equivalent(&build_inc, &build_full, &r6.world_revision);

    let prov6 = load_provenance_index(&build_inc, &r6.world_revision).unwrap();
    assert_eq!(prov6.lookup("prop_e", "asset").unwrap().layer, "base");
    assert_eq!(prov6.lookup("prop_e", "position.x").unwrap().layer, "base");

    let _ = fs::remove_dir_all(&root);
}
