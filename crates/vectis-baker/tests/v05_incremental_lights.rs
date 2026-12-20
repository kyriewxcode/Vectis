//! V0.5 M24/M25 incremental baker integration tests:
//! - Instanced `#mesh=<idx>` multi-mesh glTF baking & deduplication
//! - Zero geometry/mesh/material/texture/chunk rewrites on light override & undo
//! - Meshlet page reuse from `prev_manifest` without re-encoding
//! - Strict source-change detection when a referenced `.png` or `.bin` changes on disk
//! - V0.1–V0.4 backwards-compatible manifest JSON when zero lights are authored

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use vectis_baker::{build_world, compute_logic_hash_v3, load_asset_catalog, shared_geometry_path};
use vectis_math::ChunkCoord;
use vectis_protocol::{LightKind, PhysicsConfig, WorldBuildRequest};
use vectis_world::{load_baked_chunk, load_provenance_index, load_world_manifest};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "vectis_v05_baker_{}_{}_{seq}",
        std::process::id(),
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("src/layers")).unwrap();
    dir
}

fn write_solid_png(path: &Path, rgba: [u8; 4]) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let pixels: Vec<u8> = std::iter::repeat_n(rgba, 4).flatten().collect();
    let file = File::create(path).unwrap();
    let mut enc = png::Encoder::new(BufWriter::new(file), 2, 2);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&pixels).unwrap();
}

fn write_multi_mesh_fixture(
    assets_dir: &Path,
    m0_height: f32,
    tex0_rgba: [u8; 4],
    tex1_rgba: [u8; 4],
) {
    fs::create_dir_all(assets_dir).unwrap();
    write_solid_png(&assets_dir.join("tex0.png"), tex0_rgba);
    write_solid_png(&assets_dir.join("tex1.png"), tex1_rgba);

    let m0_verts: [([f32; 3], [f32; 3], [f32; 2]); 3] = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        ([2.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
        ([0.0, m0_height, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
    ];
    let m1_verts: [([f32; 3], [f32; 3], [f32; 2]); 3] = [
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
        ([0.0, 4.0, 0.0], [0.0, 0.0, 1.0], [0.5, 1.0]),
    ];

    let mut bin = Vec::new();
    for (p, n, uv) in m0_verts.iter().chain(m1_verts.iter()) {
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
    let idx_offset = bin.len();
    for idx in [0u16, 1, 2] {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    fs::write(assets_dir.join("multi.bin"), &bin).unwrap();

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "mesh": 0, "translation": [500.0, 0.0, 0.0] },
            { "mesh": 1 }
        ],
        "meshes": [
            {
                "primitives": [{
                    "mode": 4,
                    "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                    "indices": 6,
                    "material": 0
                }]
            },
            {
                "primitives": [{
                    "mode": 4,
                    "attributes": { "POSITION": 3, "NORMAL": 4, "TEXCOORD_0": 5 },
                    "indices": 6,
                    "material": 1
                }]
            }
        ],
        "materials": [
            {
                "name": "mat0",
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.8,
                    "baseColorTexture": { "index": 0, "texCoord": 0 }
                }
            },
            {
                "name": "mat1",
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.5,
                    "baseColorTexture": { "index": 1, "texCoord": 0 }
                }
            }
        ],
        "textures": [{ "source": 0 }, { "source": 1 }],
        "images": [
            { "uri": "tex0.png", "mimeType": "image/png" },
            { "uri": "tex1.png", "mimeType": "image/png" }
        ],
        "buffers": [{ "uri": "multi.bin", "byteLength": bin.len() }],
        "bufferViews": [
            { "buffer": 0, "byteOffset": 0, "byteLength": 96, "byteStride": 32, "target": 34962 },
            { "buffer": 0, "byteOffset": 96, "byteLength": 96, "byteStride": 32, "target": 34962 },
            { "buffer": 0, "byteOffset": idx_offset, "byteLength": 6, "target": 34963 }
        ],
        "accessors": [
            { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 1, "byteOffset": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "byteOffset": 12, "componentType": 5126, "count": 3, "type": "VEC3" },
            { "bufferView": 1, "byteOffset": 24, "componentType": 5126, "count": 3, "type": "VEC2" },
            { "bufferView": 2, "byteOffset": 0, "componentType": 5123, "count": 3, "type": "SCALAR" }
        ]
    });
    fs::write(
        assets_dir.join("multi.gltf"),
        serde_json::to_vec_pretty(&doc).unwrap(),
    )
    .unwrap();
}

#[test]
fn v05_incremental_light_edit_zero_rewrites_undo_and_source_invalidation() {
    let root = temp_dir("inc_lights");
    let src = root.join("src");
    let build_inc = root.join("build_inc");
    let build_full = root.join("build_full");
    let assets_dir = src.join("assets");

    write_multi_mesh_fixture(&assets_dir, 3.0, [220, 100, 50, 255], [40, 120, 220, 255]);

    let world_file = src.join("world.vworld");
    let base_layer = src.join("layers/base.vlayer");
    let lights_layer = src.join("layers/lights.vlayer");
    let ov_layer = src.join("layers/lights_override.vlayer");

    fs::write(
        &world_file,
        r#"
schema_version 1
chunk_size 256.0
lighting {
    sun_angle azimuth=35.0 elevation=55.0
    sun_angular_radius_deg 0.4
}
layers {
    layer "base" path="layers/base.vlayer"
    layer "lights" path="layers/lights.vlayer"
    layer "lights_override" path="layers/lights_override.vlayer"
}
"#,
    )
    .unwrap();

    fs::write(
        &base_layer,
        r#"
schema_version 1
entity "prop_m0_a" {
    asset "assets/multi.gltf#mesh=0"
    position x=10.0 y=0.0 z=10.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "prop_m0_b" {
    asset "assets/multi.gltf#mesh=0"
    position x=30.0 y=0.0 z=10.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "prop_m1" {
    asset "assets/multi.gltf#mesh=1"
    position x=20.0 y=0.0 z=20.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
    )
    .unwrap();

    fs::write(
        &lights_layer,
        r#"
schema_version 1
light "plaza_spot_01" {
    kind "spot"
    position x=12.0 y=5.0 z=12.0
    color r=1.0 g=0.8 b=0.5
    intensity 420.0
    range 22.0
    direction x=0.0 y=-1.0 z=0.0
    inner_cone_deg 20.0
    outer_cone_deg 50.0
    cast_shadows #true
    fixture_entity "prop_m0_a"
}
light "wall_sconce_01" {
    kind "point"
    position x=22.0 y=3.0 z=18.0
    intensity 120.0
    range 12.0
}
"#,
    )
    .unwrap();

    let baseline_ov = "schema_version 1\n";
    fs::write(&ov_layer, baseline_ov).unwrap();

    // 1. Cold baseline bake
    let r0 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("cold baseline bake");
    assert_eq!(r0.geometries_written, 2);
    assert_eq!(r0.shared_meshes_written, 2);
    assert_eq!(r0.materials_written, 2);
    assert_eq!(r0.textures_written, 2);
    assert_eq!(r0.total_entities, 3);

    let m0 = load_world_manifest(&build_inc, Some(&r0.world_revision)).unwrap();
    assert_eq!(m0.sun_angular_radius_deg, Some(0.4));
    assert_eq!(m0.lights.len(), 2);
    assert_eq!(m0.lights[0].light_id, "plaza_spot_01");
    assert_eq!(m0.lights[1].light_id, "wall_sconce_01");
    assert_eq!(m0.lights[0].kind, LightKind::Spot);
    assert_eq!(m0.lights[0].intensity, 420.0);

    let cat0 = load_asset_catalog(&build_inc, &r0.world_revision).unwrap();
    let m0_geom_hash = cat0.assets["assets/multi.gltf#mesh=0"]
        .geometry_hash
        .clone();
    let m1_geom_hash = cat0.assets["assets/multi.gltf#mesh=1"]
        .geometry_hash
        .clone();
    assert_ne!(m0_geom_hash, m1_geom_hash);
    let m0_geom_bytes = fs::read(shared_geometry_path(&build_inc, &m0_geom_hash)).unwrap();

    let c0_entities: Vec<_> = load_baked_chunk(&build_inc, &m0, ChunkCoord::new(0, 0))
        .unwrap()
        .unwrap()
        .instances
        .iter()
        .map(|i| i.to_snapshot_record())
        .collect();
    let hash0 = compute_logic_hash_v3(
        0,
        42,
        m0.chunk_size,
        m0.sun_angle_deg,
        &m0.chunks,
        &c0_entities,
        &BTreeMap::new(),
        &PhysicsConfig::default(),
        &BTreeMap::new(),
        &[],
        &m0.lights,
    );

    // 2. Edit light override layer (M28 fault simulation: overexposed green lamp)
    fs::write(
        &ov_layer,
        r#"
schema_version 1
override "plaza_spot_01" {
    intensity 2500.0
    color r=0.10 g=1.00 b=0.15
}
"#,
    )
    .unwrap();

    let r1 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental light edit bake");

    assert!(r1.incremental);
    assert!(!r1.rust_rebuilt);
    assert_ne!(r1.world_revision, r0.world_revision);
    assert_eq!(r1.geometries_written, 0);
    assert_eq!(r1.geometries_reused, 2);
    assert_eq!(r1.shared_meshes_written, 0);
    assert_eq!(r1.shared_meshes_reused, 2);
    assert_eq!(r1.materials_written, 0);
    assert_eq!(r1.materials_reused, 2);
    assert_eq!(r1.textures_written, 0);
    assert_eq!(r1.textures_reused, 2);
    assert!(
        r1.updated_chunks.is_empty(),
        "light-only edit must rewrite ZERO chunks, got {:?}",
        r1.updated_chunks
    );

    let m1 = load_world_manifest(&build_inc, Some(&r1.world_revision)).unwrap();
    assert_eq!(m1.lights[0].intensity, 2500.0);
    assert_eq!(m1.lights[0].color, [0.10, 1.00, 0.15]);
    assert_eq!(
        m1.dependencies
            .iter()
            .filter(|d| d.kind == "meshlet_page")
            .collect::<Vec<_>>(),
        m0.dependencies
            .iter()
            .filter(|d| d.kind == "meshlet_page")
            .collect::<Vec<_>>(),
        "meshlet pages must be reused identically from prev_manifest"
    );

    let prov1 = load_provenance_index(&build_inc, &r1.world_revision).unwrap();
    assert_eq!(
        prov1.lookup("plaza_spot_01", "intensity").unwrap().layer,
        "lights_override"
    );
    assert_eq!(
        prov1.lookup("plaza_spot_01", "color.g").unwrap().layer,
        "lights_override"
    );
    assert_eq!(
        prov1.lookup("plaza_spot_01", "position.x").unwrap().layer,
        "lights"
    );

    let hash1 = compute_logic_hash_v3(
        0,
        42,
        m1.chunk_size,
        m1.sun_angle_deg,
        &m1.chunks,
        &c0_entities,
        &BTreeMap::new(),
        &PhysicsConfig::default(),
        &BTreeMap::new(),
        &[],
        &m1.lights,
    );
    assert_ne!(hash1, hash0);

    // Incremental fast-path output MUST match clean full rebake byte-for-byte!
    let r1_full = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_full.clone(),
        full_rebake: true,
        compile_shaders: false,
    })
    .expect("clean full rebake");
    assert_eq!(r1.world_revision, r1_full.world_revision);
    let m1_full = load_world_manifest(&build_full, Some(&r1_full.world_revision)).unwrap();
    assert_eq!(m1.dependencies, m1_full.dependencies);
    assert_eq!(m1.lights, m1_full.lights);
    assert_eq!(
        load_asset_catalog(&build_inc, &r1.world_revision).unwrap(),
        load_asset_catalog(&build_full, &r1_full.world_revision).unwrap()
    );

    // 3. Undo light override -> restores exact original revision & logic hash with zero rewrites!
    fs::write(&ov_layer, baseline_ov).unwrap();
    let r2 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental undo bake");
    assert_eq!(r2.world_revision, r0.world_revision);
    assert_eq!(r2.geometries_written, 0);
    assert_eq!(r2.shared_meshes_written, 0);
    assert_eq!(r2.materials_written, 0);
    assert_eq!(r2.textures_written, 0);
    assert!(r2.updated_chunks.is_empty());

    let m2 = load_world_manifest(&build_inc, Some(&r2.world_revision)).unwrap();
    let hash2 = compute_logic_hash_v3(
        0,
        42,
        m2.chunk_size,
        m2.sun_angle_deg,
        &m2.chunks,
        &c0_entities,
        &BTreeMap::new(),
        &PhysicsConfig::default(),
        &BTreeMap::new(),
        &[],
        &m2.lights,
    );
    assert_eq!(hash2, hash0);
    // Historical fault revision remains readable
    let m1_hist = load_world_manifest(&build_inc, Some(&r1.world_revision)).unwrap();
    assert_eq!(m1_hist.lights[0].intensity, 2500.0);

    // 4. Strict fast-path invalidation: modifying ONLY `tex1.png` (used by #mesh=1) MUST be detected!
    write_solid_png(&assets_dir.join("tex1.png"), [10, 250, 90, 255]);
    let r3 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after tex1.png change");
    assert_ne!(r3.world_revision, r2.world_revision);
    assert_eq!(r3.geometries_written, 0);
    assert_eq!(r3.shared_meshes_written, 0);
    assert_eq!(r3.textures_written, 1);
    assert_eq!(r3.textures_reused, 1);
    assert_eq!(r3.materials_written, 1);
    assert_eq!(r3.materials_reused, 1);
    assert!(r3.updated_chunks.is_empty());
    assert_eq!(
        fs::read(shared_geometry_path(&build_inc, &m0_geom_hash)).unwrap(),
        m0_geom_bytes
    );

    // 5. Modifying vertex height in `multi.bin` for #mesh=0 MUST invalidate #mesh=0 geometry!
    write_multi_mesh_fixture(&assets_dir, 9.0, [220, 100, 50, 255], [10, 250, 90, 255]);
    let r4 = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build_inc.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after multi.bin change");
    assert_ne!(r4.world_revision, r3.world_revision);
    assert_eq!(r4.geometries_written, 1);
    assert_eq!(r4.geometries_reused, 1);
    assert_eq!(r4.textures_written, 0);
    assert_eq!(r4.materials_written, 0);
    assert_eq!(r4.updated_chunks, vec![ChunkCoord::new(0, 0)]);

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn v05_zero_light_world_manifest_omits_v05_fields_for_v04_compat() {
    let root = temp_dir("zero_light_compat");
    let src = root.join("src");
    let build_dir = root.join("build");

    let world_file = src.join("world.vworld");
    let base_layer = src.join("layers/base.vlayer");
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
entity "box_a" {
    asset "builtin:box"
    position x=10.0 y=1.0 z=10.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
    )
    .unwrap();

    let rep = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .unwrap();
    let manifest_raw = fs::read_to_string(
        build_dir
            .join("revisions")
            .join(&rep.world_revision)
            .join("manifest.json"),
    )
    .unwrap();
    assert!(
        !manifest_raw.contains("\"lights\""),
        "zero-light WorldManifest must omit `lights` field for V0.1–V0.4 compat"
    );
    assert!(
        !manifest_raw.contains("\"sun_angular_radius_deg\""),
        "default WorldManifest must omit `sun_angular_radius_deg` when absent"
    );

    let _ = fs::remove_dir_all(&root);
}
