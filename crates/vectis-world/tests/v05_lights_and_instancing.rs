//! V0.5 M24/M25 integration tests for `vectis-world`:
//! - `#mesh=<idx>` asset classification & invalid fragment rejection with exact `SourceLocation`
//! - `ParsedGltfFile` single-parse JSON/`.bin`/PNG sharing & mesh-local (`Mat4d::IDENTITY`) import
//! - Real `EmeraldSquare_Day.gltf#mesh=0` smoke test (when asset is present)
//! - KDL `light` / unified `override` / `remove` / `lighting.sun_angular_radius_deg`
//! - All M25 validation error codes & disjoint entity/light ID namespace (`ID_NAMESPACE_COLLISION`)
//! - All 22 light provenance field keys
//! - `compute_logic_hash_v3` determinism & zero-light V2/V1 bit-exact compatibility

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::json;
use vectis_math::{Aabb64, ChunkCoord, DVec3};
use vectis_protocol::{
    LightKind, LocalLightSpec, PhysicsConfig, SnapshotEntityRecord, LIGHT_PROVENANCE_FIELDS,
};
use vectis_world::{
    classify_world_asset, compute_logic_hash, compute_logic_hash_v2, compute_logic_hash_v3,
    import_gltf_mesh_local, import_gltf_static_with_settings, load_and_merge_world,
    load_and_merge_world_with_assets, validate_world, GltfImportSettings, ParsedGltfFile,
    WorldAssetKind, WORLD_GLOBAL_KEY,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "vectis_v05_world_{}_{}_{seq}",
        std::process::id(),
        tag
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("layers")).unwrap();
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

/// Write a 2-mesh glTF with non-identity node transforms:
/// - `meshes[0]`: local triangle in `x in [0, 2], y in [0, 3], z = 0` using `mat 0` -> `shared.png`
/// - `meshes[1]`: local triangle in `x in [-1, 1], y in [0, 5], z = 0` using `mat 1` -> `shared.png` + `only_m1.png`
/// - `nodes[0]` translates `meshes[0]` by `[100, 200, 300]` and scales by `[10, 10, 10]`
/// - `nodes[1]` translates `meshes[1]` by `[-50, 0, 0]`
fn write_multi_mesh_gltf(dir: &Path) -> PathBuf {
    let assets_dir = dir.join("assets");
    fs::create_dir_all(&assets_dir).unwrap();
    write_solid_png(&assets_dir.join("shared.png"), [200, 120, 60, 255]);
    write_solid_png(&assets_dir.join("only_m1.png"), [128, 128, 255, 255]);

    let m0_verts: [([f32; 3], [f32; 3], [f32; 2]); 3] = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        ([2.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
        ([0.0, 3.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),
    ];
    let m1_verts: [([f32; 3], [f32; 3], [f32; 2]); 3] = [
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),
        ([0.0, 5.0, 0.0], [0.0, 0.0, 1.0], [0.5, 1.0]),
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
    let idx_offset = bin.len(); // 6 * 32 = 192
    for idx in [0u16, 1, 2] {
        bin.extend_from_slice(&idx.to_le_bytes());
    }
    let bin_path = assets_dir.join("multi.bin");
    fs::write(&bin_path, &bin).unwrap();

    let doc = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0, 1] }],
        "nodes": [
            { "mesh": 0, "translation": [100.0, 200.0, 300.0], "scale": [10.0, 10.0, 10.0] },
            { "mesh": 1, "translation": [-50.0, 0.0, 0.0] }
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
                "name": "mat_mesh0",
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 0.9, 0.8, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.7,
                    "baseColorTexture": { "index": 0, "texCoord": 0 }
                }
            },
            {
                "name": "mat_mesh1",
                "alphaMode": "OPAQUE",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.9, 1.0, 1.0],
                    "metallicFactor": 0.2,
                    "roughnessFactor": 0.4,
                    "baseColorTexture": { "index": 0, "texCoord": 0 }
                },
                "normalTexture": { "index": 1, "texCoord": 0 }
            }
        ],
        "textures": [
            { "source": 0 },
            { "source": 1 }
        ],
        "images": [
            { "uri": "shared.png", "mimeType": "image/png" },
            { "uri": "only_m1.png", "mimeType": "image/png" }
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
    let gltf_path = assets_dir.join("multi.gltf");
    fs::write(&gltf_path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
    gltf_path
}

#[test]
fn m24_classify_world_asset_fragments_and_invalid_syntax() {
    let root = Path::new("world_root");

    assert_eq!(
        classify_world_asset(root, "assets/scene.gltf").unwrap(),
        WorldAssetKind::Gltf {
            path: root.join("assets/scene.gltf"),
            mesh_index: None,
        }
    );
    assert_eq!(
        classify_world_asset(root, "assets/scene.gltf#mesh=0").unwrap(),
        WorldAssetKind::Gltf {
            path: root.join("assets/scene.gltf"),
            mesh_index: Some(0),
        }
    );
    assert_eq!(
        classify_world_asset(
            root,
            "../../artifacts/emerald_square/gltf/EmeraldSquare_Day.gltf#mesh=158"
        )
        .unwrap(),
        WorldAssetKind::Gltf {
            path: root.join("../../artifacts/emerald_square/gltf/EmeraldSquare_Day.gltf"),
            mesh_index: Some(158),
        }
    );

    for bad in [
        "assets/scene.gltf#",
        "assets/scene.gltf#mesh=",
        "assets/scene.gltf#mesh=-1",
        "assets/scene.gltf#mesh=+0",
        "assets/scene.gltf#mesh=abc",
        "assets/scene.gltf#node=0",
        "assets/scene.gltf#mesh=0#extra",
        "assets/scene.gltf#mesh=4294967296",
        "#mesh=0",
        "assets/model.obj#mesh=0",
        "builtin:box#mesh=0",
    ] {
        assert!(
            classify_world_asset(root, bad).is_err(),
            "invalid asset fragment '{bad}' must be rejected"
        );
    }
}

#[test]
fn m24_parsed_gltf_single_parse_mesh_local_and_world_instancing() {
    let dir = temp_dir("m24_multi_mesh");
    let gltf_path = write_multi_mesh_gltf(&dir);
    let settings = GltfImportSettings::default();

    // 1. Single-parse ParsedGltfFile sharing across mesh 0 and mesh 1
    let mut parsed = ParsedGltfFile::open(&gltf_path).expect("open multi.gltf");
    assert_eq!(parsed.mesh_count(), 2);

    let m0 = import_gltf_mesh_local(&mut parsed, 0, &settings).expect("import mesh 0 local");
    // Local bounds MUST ignore nodes[0] translation=[100,200,300], scale=[10,10,10]!
    assert!((m0.local_bounds.min.x - 0.0).abs() < 1e-6);
    assert!((m0.local_bounds.max.x - 2.0).abs() < 1e-6);
    assert!((m0.local_bounds.max.y - 3.0).abs() < 1e-6);
    assert_eq!(m0.materials.len(), 1);
    assert_eq!(m0.materials[0].name.as_deref(), Some("mat_mesh0"));
    assert_eq!(m0.textures.len(), 1);
    assert_eq!(m0.textures[0].uri, "shared.png");
    assert_eq!(parsed.cached_buffer_count(), 1);
    assert_eq!(parsed.png_decode_calls(), 1);

    let m1 = import_gltf_mesh_local(&mut parsed, 1, &settings).expect("import mesh 1 local");
    // Local bounds MUST ignore nodes[1] translation=[-50,0,0]!
    assert!((m1.local_bounds.min.x - (-1.0)).abs() < 1e-6);
    assert!((m1.local_bounds.max.x - 1.0).abs() < 1e-6);
    assert!((m1.local_bounds.max.y - 5.0).abs() < 1e-6);
    assert_eq!(m1.materials.len(), 1);
    assert_eq!(m1.materials[0].name.as_deref(), Some("mat_mesh1"));
    assert_eq!(m1.textures.len(), 2);
    // Shared buffer loaded once; `shared.png` reused from cache, only `only_m1.png` decoded!
    assert_eq!(parsed.cached_buffer_count(), 1);
    assert_eq!(parsed.cached_png_count(), 2);
    assert_eq!(
        parsed.png_decode_calls(),
        2,
        "shared.png must NOT be decoded twice across #mesh=0 and #mesh=1"
    );

    // Out-of-range mesh index fails cleanly.
    assert!(import_gltf_mesh_local(&mut parsed, 2, &settings).is_err());

    // No-fragment V0.4 default scene import still bakes node transforms!
    let flattened =
        import_gltf_static_with_settings(&gltf_path, &settings).expect("v04 flattened scene");
    assert!(
        flattened.local_bounds.max.x >= 119.9 && flattened.local_bounds.min.x <= -50.9,
        "no-fragment import must preserve V0.4 node transform baking, got {:?}",
        flattened.local_bounds
    );

    // 2. KDL world instancing with `#mesh=0` and `#mesh=1` + invalid fragment source location
    let world_file = dir.join("world.vworld");
    let base_layer = dir.join("layers/base.vlayer");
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
entity "inst_m0_a" {
    asset "assets/multi.gltf#mesh=0"
    position x=10.0 y=0.0 z=10.0
    half_extents x=2.0 y=1.0 z=1.0
}
entity "inst_m0_b" {
    asset "assets/multi.gltf#mesh=0"
    position x=260.0 y=0.0 z=10.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "inst_m1" {
    asset "assets/multi.gltf#mesh=1"
    position x=30.0 y=2.0 z=20.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
    )
    .unwrap();

    let report = validate_world(&world_file);
    assert!(report.valid, "issues: {:?}", report.issues);
    assert_eq!(report.entity_count, 3);
    assert_eq!(report.chunk_count, 2);

    let (merged, resolved) =
        load_and_merge_world_with_assets(&world_file, &settings).expect("merge instanced world");
    assert_eq!(resolved.len(), 2);
    let a = &merged.entities["inst_m0_a"];
    assert!((a.aabb.min.x - 10.0).abs() < 1e-6);
    assert!((a.aabb.max.x - 14.0).abs() < 1e-6); // 10 + 2.0 * 2.0
    assert!((a.aabb.max.y - 3.0).abs() < 1e-6);
    assert_eq!(a.home_chunk, ChunkCoord::new(0, 0));
    let b = &merged.entities["inst_m0_b"];
    assert_eq!(b.home_chunk, ChunkCoord::new(1, 0));

    // Invalid fragment in KDL reports exact SourceLocation on `asset`
    fs::write(
        &base_layer,
        r#"
schema_version 1
entity "bad_frag" {
    asset "assets/multi.gltf#node=0"
    position x=0.0 y=0.0 z=0.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "oob_mesh" {
    asset "assets/multi.gltf#mesh=99"
    position x=0.0 y=0.0 z=0.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
    )
    .unwrap();
    let bad_report = validate_world(&world_file);
    assert!(!bad_report.valid);
    assert!(bad_report.issues.iter().any(|i| {
        i.code == "UNKNOWN_ASSET"
            && i.location
                .as_ref()
                .is_some_and(|l| l.field_path == "asset" && l.start_line == 4)
    }));
    assert!(bad_report.issues.iter().any(|i| {
        i.code == "GLTF_IMPORT_ERROR"
            && i.location
                .as_ref()
                .is_some_and(|l| l.field_path == "asset" && l.start_line == 9)
    }));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m24_emerald_square_day_mesh0_smoke_test_if_present() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let emerald_gltf =
        manifest_dir.join("../../artifacts/emerald_square/gltf/EmeraldSquare_Day.gltf");
    if !emerald_gltf.is_file() {
        eprintln!(
            "skipping EmeraldSquare_Day.gltf#mesh=0 smoke test ({} not present)",
            emerald_gltf.display()
        );
        return;
    }

    let settings = GltfImportSettings::default();
    let mut parsed = ParsedGltfFile::open(&emerald_gltf).expect("open EmeraldSquare_Day.gltf");
    assert_eq!(parsed.mesh_count(), 159);

    let mesh0 = import_gltf_mesh_local(&mut parsed, 0, &settings)
        .expect("import EmeraldSquare_Day.gltf#mesh=0");
    assert!(mesh0.geometry.vertex_count() > 0);
    assert!(mesh0.geometry.index_count() > 0);
    assert!(!mesh0.materials.is_empty());
    assert!(mesh0.local_bounds.min.x.is_finite() && mesh0.local_bounds.max.x.is_finite());
    assert_eq!(parsed.cached_buffer_count(), 1);

    // Import a second mesh from the same ParsedGltfFile to prove zero-reparse sharing.
    let mesh1 = import_gltf_mesh_local(&mut parsed, 1, &settings)
        .expect("import EmeraldSquare_Day.gltf#mesh=1");
    assert!(mesh1.geometry.vertex_count() > 0);
    assert_eq!(parsed.cached_buffer_count(), 1);
}

#[test]
fn m25_kdl_lights_override_remove_sun_radius_and_all_provenance_keys() {
    let dir = temp_dir("m25_lights_prov");
    let world_file = dir.join("world.vworld");
    let base_layer = dir.join("layers/base.vlayer");
    let lights_layer = dir.join("layers/lights.vlayer");
    let ov_layer = dir.join("layers/override.vlayer");

    fs::write(
        &world_file,
        r#"
schema_version 1
chunk_size 256.0
lighting {
    sun_angle azimuth=40.0 elevation=25.0
    sun_angular_radius_deg 0.35
}
layers {
    layer "base" path="layers/base.vlayer"
    layer "lights" path="layers/lights.vlayer"
    layer "override" path="layers/override.vlayer"
}
"#,
    )
    .unwrap();

    fs::write(
        &base_layer,
        r#"
schema_version 1
entity "lamp_post_01" {
    asset "builtin:box"
    position x=-12.4 y=2.5 z=18.2
    half_extents x=0.2 y=2.5 z=0.2
}
"#,
    )
    .unwrap();

    fs::write(
        &lights_layer,
        r#"
schema_version 1
light "es_lamp_plaza_01" {
    kind "spot"
    position x=-12.40 y=4.65 z=18.20
    color r=1.0 g=0.78 b=0.46
    intensity 420.0
    range 22.0
    direction x=0.0 y=-2.0 z=0.0
    inner_cone_deg 22.0
    outer_cone_deg 52.0
    cast_shadows #true
    shadow_bias 0.004
    source_radius 0.12
    enabled #true
    fixture_entity "lamp_post_01"
}
light "es_sconce_01" {
    kind "point"
    position x=5.0 y=3.0 z=6.0
    intensity 80.0
    range 10.0
}
light "es_tube_unused" {
    kind "point"
    position x=1.0 y=2.0 z=3.0
    intensity 50.0
    range 8.0
}
"#,
    )
    .unwrap();

    fs::write(
        &ov_layer,
        r#"
schema_version 1
lighting {
    sun_angular_radius_deg 0.55
}
override "es_lamp_plaza_01" {
    intensity 2500.0
    color r=0.10 g=1.00 b=0.15
    position y=5.10
    direction x=1.0
}
remove "es_tube_unused"
"#,
    )
    .unwrap();

    let report = validate_world(&world_file);
    assert!(report.valid, "issues: {:?}", report.issues);
    assert_eq!(report.entity_count, 1);
    assert_eq!(report.light_count, 2);

    let merged = load_and_merge_world(&world_file).expect("merge lights world");
    assert_eq!(merged.globals.sun_angular_radius_deg, Some(0.55));
    let sun_r_prov = merged
        .provenance
        .get(&(
            WORLD_GLOBAL_KEY.to_string(),
            "lighting.sun_angular_radius_deg".to_string(),
        ))
        .expect("sun_angular_radius_deg provenance");
    assert_eq!(sun_r_prov.layer, "override");

    assert!(!merged.lights.contains_key("es_tube_unused"));
    assert!(!merged
        .provenance
        .keys()
        .any(|(id, _)| id == "es_tube_unused"));

    // Verify default values on point light
    let sconce = &merged.lights["es_sconce_01"];
    assert_eq!(sconce.kind, LightKind::Point);
    assert_eq!(sconce.color, [1.0, 1.0, 1.0]);
    assert!(!sconce.cast_shadows);
    assert!(sconce.enabled);
    assert_eq!(sconce.direction, None);
    assert_eq!(sconce.inner_cone_deg, None);
    assert_eq!(sconce.outer_cone_deg, None);

    // Verify overridden spot light values & unit direction normalization
    let lamp = &merged.lights["es_lamp_plaza_01"];
    assert_eq!(lamp.kind, LightKind::Spot);
    assert!((lamp.position.x - (-12.40)).abs() < 1e-9);
    assert!((lamp.position.y - 5.10).abs() < 1e-9);
    assert!((lamp.position.z - 18.20).abs() < 1e-9);
    assert_eq!(lamp.home_chunk, ChunkCoord::new(-1, 0));
    assert_eq!(lamp.intensity, 2500.0);
    assert_eq!(lamp.color, [0.10, 1.00, 0.15]);
    let light_dir = lamp.direction.expect("spot direction");
    // Merged [1.0, -1.0, 0.0] -> normalized [1/sqrt(2), -1/sqrt(2), 0]
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    assert!((light_dir[0] - inv_sqrt2).abs() < 1e-5);
    assert!((light_dir[1] - (-inv_sqrt2)).abs() < 1e-5);
    assert!(light_dir[2].abs() < 1e-6);

    // Verify ALL canonical light provenance keys exist and point to the right layer!
    let overridden_keys = [
        "intensity",
        "color",
        "color.r",
        "color.g",
        "color.b",
        "position",
        "position.y",
        "direction",
        "direction.x",
    ];
    for &field in LIGHT_PROVENANCE_FIELDS {
        let loc = merged
            .provenance
            .get(&("es_lamp_plaza_01".to_string(), field.to_string()))
            .unwrap_or_else(|| panic!("missing provenance for es_lamp_plaza_01.{field}"));
        let expected_layer = if overridden_keys.contains(&field) {
            "override"
        } else {
            "lights"
        };
        assert_eq!(
            loc.layer, expected_layer,
            "field '{field}' provenance layer mismatch"
        );
        assert!(loc.start_line > 0 && loc.start_col > 0);
        assert!(lamp.field_value_json(field).is_some());
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m25_kdl_light_validation_catches_all_error_codes_with_source_locations() {
    let dir = temp_dir("m25_light_errors");
    let world_file = dir.join("world.vworld");
    let base_layer = dir.join("layers/base.vlayer");
    let ov_layer = dir.join("layers/override.vlayer");

    fs::write(
        &world_file,
        r#"
schema_version 1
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
entity "shared_id" {
    asset "builtin:box"
    position x=0.0 y=0.0 z=0.0
    half_extents x=1.0 y=1.0 z=1.0
}
light {
    kind "point"
    position x=0.0 y=1.0 z=0.0
    intensity 10.0
    range 5.0
}
light "shared_id" {
    kind "point"
    position x=0.0 y=1.0 z=0.0
    intensity 10.0
    range 5.0
}
light "dup_light" {
    kind "point"
    position x=0.0 y=1.0 z=0.0
    intensity 10.0
    range 5.0
}
light "dup_light" {
    kind "point"
    position x=1.0 y=1.0 z=0.0
    intensity 10.0
    range 5.0
}
entity "dup_light" {
    asset "builtin:box"
    position x=2.0 y=0.0 z=0.0
    half_extents x=1.0 y=1.0 z=1.0
}
light "bad_kind" {
    kind "directional"
    position x=0.0 y=1.0 z=0.0
    intensity 10.0
    range 5.0
}
light "point_with_dir" {
    kind "point"
    position x=0.0 y=1.0 z=0.0
    intensity 10.0
    range 5.0
    direction x=0.0 y=-1.0 z=0.0
}
light "spot_zero_dir" {
    kind "spot"
    position x=0.0 y=1.0 z=0.0
    intensity 10.0
    range 5.0
    direction x=0.0 y=0.0 z=0.0
}
light "spot_bad_cone" {
    kind "spot"
    position x=0.0 y=1.0 z=0.0
    intensity 10.0
    range 5.0
    direction x=0.0 y=-1.0 z=0.0
    inner_cone_deg 60.0
    outer_cone_deg 40.0
}
light "missing_fields" {
    kind "spot"
    position x=0.0 y=1.0 z=0.0
}
light "bad_types" {
    kind "point"
    position x=0.0 y=1.0 z=0.0
    intensity -5.0
    range 0.0
    cast_shadows "yes"
}
"#,
    )
    .unwrap();

    fs::write(
        &ov_layer,
        r#"
schema_version 1
remove "dup_light"
override "dup_light" {
    intensity 99.0
}
"#,
    )
    .unwrap();

    let report = validate_world(&world_file);
    assert!(!report.valid);
    let codes: Vec<&str> = report.issues.iter().map(|i| i.code.as_str()).collect();
    for expected in [
        "MISSING_LIGHT_ID",
        "ID_NAMESPACE_COLLISION",
        "DUPLICATE_LIGHT_ID",
        "INVALID_LIGHT_KIND",
        "INVALID_LIGHT_DIRECTION",
        "INVALID_SPOT_CONE",
        "MISSING_REQUIRED_FIELD",
        "FIELD_TYPE_ERROR",
        "OVERRIDE_REMOVED_LIGHT",
    ] {
        assert!(
            codes.contains(&expected),
            "expected error code '{expected}', got: {codes:?}"
        );
    }
    assert!(
        report.issues.iter().all(|i| i.location.is_some()),
        "every light validation issue must include exact SourceLocation: {:?}",
        report.issues
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m25_compute_logic_hash_v3_empty_compat_and_determinism() {
    let pos = DVec3::new(10.0, 2.0, 10.0);
    let ext = DVec3::new(1.0, 1.0, 1.0);
    let entity = SnapshotEntityRecord {
        entity_id: "box_a".to_string(),
        home_chunk: ChunkCoord::new(0, 0),
        intersected_chunks: vec![ChunkCoord::new(0, 0)],
        asset: "builtin:box".to_string(),
        mesh_hash: "box_hash".to_string(),
        position: pos,
        half_extents: ext,
        color: [0.8, 0.8, 0.8],
        aabb: Aabb64::from_center_half_extents(pos, ext),
    };
    let chunks = [ChunkCoord::new(0, 0)];
    let empty_rots = BTreeMap::new();
    let phys_cfg = PhysicsConfig::default();
    let empty_phys = BTreeMap::new();

    let v1 = compute_logic_hash(
        10,
        77,
        256.0,
        [35.0, 55.0],
        &chunks,
        std::slice::from_ref(&entity),
    );
    let v2 = compute_logic_hash_v2(
        10,
        77,
        256.0,
        [35.0, 55.0],
        &chunks,
        std::slice::from_ref(&entity),
        &empty_rots,
        &phys_cfg,
        &empty_phys,
        &[],
    );
    let v3_empty = compute_logic_hash_v3(
        10,
        77,
        256.0,
        [35.0, 55.0],
        &chunks,
        std::slice::from_ref(&entity),
        &empty_rots,
        &phys_cfg,
        &empty_phys,
        &[],
        &[],
    );
    assert_eq!(v3_empty, v2);
    assert_eq!(v3_empty, v1);

    let light_a = LocalLightSpec {
        light_id: "lamp_a".to_string(),
        kind: LightKind::Spot,
        position: DVec3::new(-0.0, 4.5, 10.0),
        home_chunk: ChunkCoord::new(0, 0),
        color: [1.0, 0.8, 0.5],
        intensity: 420.0,
        range: 20.0,
        direction: Some([0.0, -1.0, -0.0]),
        inner_cone_deg: Some(20.0),
        outer_cone_deg: Some(45.0),
        cast_shadows: true,
        shadow_bias: 0.002,
        source_radius: 0.1,
        enabled: true,
        fixture_entity: Some("box_a".to_string()),
    };
    let light_b = LocalLightSpec {
        light_id: "lamp_b".to_string(),
        kind: LightKind::Point,
        position: DVec3::new(5.0, 3.0, 0.0),
        home_chunk: ChunkCoord::new(0, 0),
        color: [0.8, 0.9, 1.0],
        intensity: 120.0,
        range: 12.0,
        direction: None,
        inner_cone_deg: None,
        outer_cone_deg: None,
        cast_shadows: false,
        shadow_bias: 0.002,
        source_radius: 0.05,
        enabled: true,
        fixture_entity: None,
    };

    let h_ab = compute_logic_hash_v3(
        10,
        77,
        256.0,
        [35.0, 55.0],
        &chunks,
        std::slice::from_ref(&entity),
        &empty_rots,
        &phys_cfg,
        &empty_phys,
        &[],
        &[light_a.clone(), light_b.clone()],
    );
    let h_ba = compute_logic_hash_v3(
        10,
        77,
        256.0,
        [35.0, 55.0],
        &chunks,
        std::slice::from_ref(&entity),
        &empty_rots,
        &phys_cfg,
        &empty_phys,
        &[],
        &[light_b.clone(), light_a.clone()],
    );
    assert_ne!(h_ab, v2);
    assert_eq!(h_ab, h_ba, "V3 hash must be order-independent");

    // Canonical -0.0 == +0.0
    let mut light_a_pos_zero = light_a.clone();
    light_a_pos_zero.position.x = 0.0;
    light_a_pos_zero.direction = Some([0.0, -1.0, 0.0]);
    let h_zero = compute_logic_hash_v3(
        10,
        77,
        256.0,
        [35.0, 55.0],
        &chunks,
        std::slice::from_ref(&entity),
        &empty_rots,
        &phys_cfg,
        &empty_phys,
        &[],
        &[light_a_pos_zero, light_b.clone()],
    );
    assert_eq!(h_ab, h_zero, "-0.0 and +0.0 must hash identically");

    // Mutating intensity changes hash
    let mut light_a_bright = light_a;
    light_a_bright.intensity = 2500.0;
    let h_bright = compute_logic_hash_v3(
        10,
        77,
        256.0,
        [35.0, 55.0],
        &chunks,
        std::slice::from_ref(&entity),
        &empty_rots,
        &phys_cfg,
        &empty_phys,
        &[],
        &[light_a_bright, light_b],
    );
    assert_ne!(h_ab, h_bright);
}
