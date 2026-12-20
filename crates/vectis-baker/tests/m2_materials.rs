//! Separated material, texture, and geometry artifact integration tests
//! (`m2_materials_dedup`, `m2_materials_texture_swap`).

use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::json;
use vectis_baker::{
    bake_gltf_artifacts, build_world, import_gltf_static, load_and_validate_geometry_asset,
    load_and_validate_material_asset, load_and_validate_texture_asset, load_asset_catalog,
    shared_geometry_path, AlphaMode, ColorSpace, GltfImportSettings, SharedAssetCache,
    TextureMagFilter, TextureMinFilter, TexturePixelFormat, TextureWrap,
};
use vectis_math::ChunkCoord;
use vectis_protocol::{ErrorCode, WorldBuildRequest};
use vectis_world::{load_world_manifest, shared_mesh_path, SharedMeshResidency};

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vectis_m2_mat_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_solid_rgba_png(path: &Path, width: u32, height: u32, rgba: [u8; 4]) -> Vec<u8> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let pixel_count = (width as usize) * (height as usize);
    let mut pixels = Vec::with_capacity(pixel_count * 4);
    for _ in 0..pixel_count {
        pixels.extend_from_slice(&rgba);
    }
    let file = File::create(path).unwrap();
    let mut enc = png::Encoder::new(BufWriter::new(file), width, height);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    writer.write_image_data(&pixels).unwrap();
    pixels
}

fn write_wedge_bin(path: &Path) -> usize {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    // Non-cube triangular prism roof wedge (2 triangles = 6 vertices, 6 indices).
    let verts: [([f32; 3], [f32; 3], [f32; 2]); 6] = [
        ([0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0]),
        ([2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0]),
        ([0.0, 0.0, 2.0], [0.0, 1.0, 0.0], [0.0, 1.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0]),
        ([0.0, 1.5, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0]),
        ([2.0, 0.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0]),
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
    fs::write(path, &bin).unwrap();
    bin.len()
}

struct TestMaterialSpec<'a> {
    png_uri: &'a str,
    base_color_factor: [f64; 4],
    metallic: f64,
    roughness: f64,
    sampler: serde_json::Value,
}

fn write_textured_wedge_gltf(
    gltf_path: &Path,
    bin_uri: &str,
    bin_len: usize,
    mat: &TestMaterialSpec<'_>,
) {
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
            "name": format!("mat_{}", mat.png_uri),
            "alphaMode": "OPAQUE",
            "pbrMetallicRoughness": {
                "baseColorFactor": mat.base_color_factor,
                "metallicFactor": mat.metallic,
                "roughnessFactor": mat.roughness,
                "baseColorTexture": { "index": 0, "texCoord": 0 }
            }
        }],
        "textures": [{ "sampler": 0, "source": 0 }],
        "images": [{ "uri": mat.png_uri, "mimeType": "image/png" }],
        "samplers": [mat.sampler],
        "buffers": [{ "uri": bin_uri, "byteLength": bin_len }],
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

#[test]
fn colored_geometry_and_blend_are_cached_independently() {
    let root = temp_test_dir("vertex_colors");
    let path = root.join("wedge.gltf");
    let bin = root.join("wedge.bin");
    let offset = write_wedge_bin(&bin);
    let mut bytes = fs::read(&bin).unwrap();
    bytes.extend([255; 6 * 4]);
    fs::write(&bin, &bytes).unwrap();
    let doc = json!({
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "COLOR_0": 2}, "material": 0}]}],
        "materials": [{"alphaMode": "BLEND"}],
        "buffers": [{"uri": "wedge.bin", "byteLength": bytes.len()}],
        "bufferViews": [
            {"buffer": 0, "byteLength": 192, "byteStride": 32},
            {"buffer": 0, "byteOffset": offset, "byteLength": 24}
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3"},
            {"bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 6, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5121, "count": 6, "type": "VEC4", "normalized": true}
        ]
    });
    fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
    let build = root.join("build");
    let bake = || bake_gltf_artifacts(&path, &build, &Default::default()).unwrap();
    let white = bake();
    let original = load_and_validate_geometry_asset(&build, &white.geometry_hash).unwrap();
    assert_eq!(original.asset.format_version, 2);
    let (mat, _) = load_and_validate_material_asset(&build, &white.submesh_materials[0]).unwrap();
    assert_eq!(mat.alpha_mode, AlphaMode::Blend);

    bytes[offset..offset + 4].copy_from_slice(&[9, 29, 59, 128]);
    fs::write(&bin, &bytes).unwrap();
    let colored = bake();
    assert_ne!(white.geometry_hash, colored.geometry_hash);
    assert_eq!(white.shared_mesh_hash, colored.shared_mesh_hash);
    assert_eq!(white.submesh_materials, colored.submesh_materials);
    assert_eq!(colored.geometries_written, 1);
    assert_eq!(bake().geometries_reused, 1);
    let loaded = load_and_validate_geometry_asset(&build, &colored.geometry_hash).unwrap();
    assert_eq!(loaded.asset.format_version, 3);
    assert_eq!(loaded.asset.vertices[0].color, [9, 29, 59, 128]);
    assert_eq!(loaded.asset.vertices[1].color, [255; 4]);
    assert_eq!(loaded.decoded_bytes, original.decoded_bytes);

    bytes[offset + 3] += 1;
    fs::write(&bin, &bytes).unwrap();
    assert_ne!(bake().geometry_hash, colored.geometry_hash);
    let cache = shared_geometry_path(&build, &colored.geometry_hash);
    let mut raw = fs::read(&cache).unwrap();
    let header_len = u32::from_le_bytes(raw[8..12].try_into().unwrap()) as usize;
    raw[12 + header_len + 56] ^= 1;
    fs::write(&cache, &raw).unwrap();
    assert!(load_and_validate_geometry_asset(&build, &colored.geometry_hash).is_err());
    raw[4..8].copy_from_slice(&2u32.to_le_bytes());
    assert!(vectis_world::decode_geometry_bytes(&raw, "mismatched.vgeom").is_err());
    fs::remove_dir_all(&root).unwrap();
}

#[test]
fn m2_materials_dedup() {
    let root = temp_test_dir("dedup");
    let src_dir = root.join("src");
    let assets_dir = src_dir.join("assets");
    let build_dir = root.join("build");
    fs::create_dir_all(src_dir.join("layers")).unwrap();
    fs::create_dir_all(&assets_dir).unwrap();

    let bin_len = write_wedge_bin(&assets_dir.join("wedge.bin"));
    let red_pixels = write_solid_rgba_png(&assets_dir.join("red.png"), 2, 2, [220, 40, 30, 255]);
    let blue_pixels = write_solid_rgba_png(&assets_dir.join("blue.png"), 2, 2, [25, 90, 230, 255]);
    // Identical pixel content stored under a different filename to verify content deduplication.
    let _ = write_solid_rgba_png(&assets_dir.join("red_copy.png"), 2, 2, [220, 40, 30, 255]);

    let custom_sampler = json!({
        "magFilter": 9728,
        "minFilter": 9729,
        "wrapS": 33071,
        "wrapT": 33648
    });

    write_textured_wedge_gltf(
        &assets_dir.join("wedge_red.gltf"),
        "wedge.bin",
        bin_len,
        &TestMaterialSpec {
            png_uri: "red.png",
            base_color_factor: [1.0, 0.9, 0.8, 1.0],
            metallic: 0.1,
            roughness: 0.7,
            sampler: custom_sampler.clone(),
        },
    );
    write_textured_wedge_gltf(
        &assets_dir.join("wedge_blue.gltf"),
        "wedge.bin",
        bin_len,
        &TestMaterialSpec {
            png_uri: "blue.png",
            base_color_factor: [0.2, 0.4, 1.0, 1.0],
            metallic: 0.5,
            roughness: 0.3,
            sampler: json!({}),
        },
    );
    write_textured_wedge_gltf(
        &assets_dir.join("wedge_red_alias.gltf"),
        "wedge.bin",
        bin_len,
        &TestMaterialSpec {
            png_uri: "red_copy.png",
            base_color_factor: [1.0, 0.9, 0.8, 1.0],
            metallic: 0.1,
            roughness: 0.7,
            sampler: custom_sampler,
        },
    );

    let world_file = src_dir.join("world.vworld");
    fs::write(
        &world_file,
        r#"
schema_version 1
chunk_size 256.0
units "meters"
layers {
    layer "base" path="layers/base.vlayer"
}
"#,
    )
    .unwrap();
    fs::write(
        src_dir.join("layers/base.vlayer"),
        r#"
schema_version 1
entity "e_red" {
    asset "assets/wedge_red.gltf"
    position x=10.0 y=0.0 z=10.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "e_blue" {
    asset "assets/wedge_blue.gltf"
    position x=30.0 y=0.0 z=10.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "e_red_alias" {
    asset "assets/wedge_red_alias.gltf"
    position x=50.0 y=0.0 z=10.0
    half_extents x=1.0 y=1.0 z=1.0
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
    .expect("bake world with shared geometry and distinct/duplicate textures");

    // Same vertex geometry across 3 glTFs -> strictly 1 geometry & 1 shared mesh written!
    assert_eq!(report.geometries_written, 1);
    assert_eq!(report.shared_meshes_written, 1);
    // red.png & red_copy.png deduplicate -> 2 unique textures & 2 unique materials!
    assert_eq!(report.textures_written, 2);
    assert_eq!(report.materials_written, 2);

    let manifest = load_world_manifest(&build_dir, Some(&report.world_revision)).unwrap();
    let catalog = load_asset_catalog(&build_dir, &report.world_revision).unwrap();

    let b_red = catalog.assets.get("assets/wedge_red.gltf").unwrap();
    let b_blue = catalog.assets.get("assets/wedge_blue.gltf").unwrap();
    let b_alias = catalog.assets.get("assets/wedge_red_alias.gltf").unwrap();

    // Geometry identity does NOT include texture filenames, material values, or entity IDs.
    assert_eq!(b_red.geometry_hash, b_blue.geometry_hash);
    assert_eq!(b_red.geometry_hash, b_alias.geometry_hash);
    assert_eq!(b_red.shared_mesh_hash, b_blue.shared_mesh_hash);
    assert_eq!(catalog.geometries.len(), 1);
    assert_eq!(catalog.textures.len(), 2);
    assert_eq!(catalog.materials.len(), 2);
    assert_ne!(b_red.submesh_materials, b_blue.submesh_materials);
    assert_eq!(b_red.submesh_materials, b_alias.submesh_materials);
    assert_ne!(b_red.texture_hashes, b_blue.texture_hashes);
    assert_eq!(b_red.texture_hashes, b_alias.texture_hashes);

    // Physical file counts on disk confirm a single geometry artifact and single shared mesh.
    let geom_files: Vec<_> = fs::read_dir(build_dir.join("shared").join("geometries"))
        .unwrap()
        .collect();
    assert_eq!(geom_files.len(), 1);
    let mesh_files: Vec<_> = fs::read_dir(build_dir.join("shared").join("meshes"))
        .unwrap()
        .collect();
    assert_eq!(mesh_files.len(), 1);

    // Independent texture read verifies decoded RGBA8 pixels, sRGB color space, and disk vs decoded bytes.
    let red_tex = load_and_validate_texture_asset(&build_dir, &b_red.texture_hashes[0]).unwrap();
    assert_eq!(red_tex.metadata.width, 2);
    assert_eq!(red_tex.metadata.height, 2);
    assert_eq!(red_tex.metadata.color_space, ColorSpace::Srgb);
    assert_eq!(
        red_tex.metadata.pixel_format,
        TexturePixelFormat::Rgba8UnormSrgb
    );
    assert_eq!(red_tex.decoded_bytes, 16);
    assert_eq!(red_tex.rgba8_pixels, red_pixels);
    assert_ne!(
        red_tex.source_png_disk_bytes, red_tex.decoded_bytes,
        "compressed PNG disk bytes must be tracked separately from decoded RGBA8 bytes"
    );
    assert!(red_tex.artifact_disk_bytes() > red_tex.decoded_bytes);

    let blue_tex = load_and_validate_texture_asset(&build_dir, &b_blue.texture_hashes[0]).unwrap();
    assert_eq!(blue_tex.rgba8_pixels, blue_pixels);

    // Material records linear factor color space vs sRGB baseColorTexture + sampler metadata.
    let (red_mat, _) =
        load_and_validate_material_asset(&build_dir, &b_red.submesh_materials[0]).unwrap();
    assert_eq!(red_mat.alpha_mode, AlphaMode::Opaque);
    assert_eq!(red_mat.base_color_factor_color_space, ColorSpace::Linear);
    let red_binding = red_mat.base_color_texture.as_ref().unwrap();
    assert_eq!(red_binding.color_space, ColorSpace::Srgb);
    assert_eq!(red_binding.uv_set, 0);
    assert_eq!(red_binding.sampler.mag_filter, TextureMagFilter::Nearest);
    assert_eq!(red_binding.sampler.min_filter, TextureMinFilter::Linear);
    assert_eq!(red_binding.sampler.wrap_s, TextureWrap::ClampToEdge);
    assert_eq!(red_binding.sampler.wrap_t, TextureWrap::MirroredRepeat);

    // Deduplicated CPU cache allocates shared geometry & repeated textures only ONCE.
    let mut cache = SharedAssetCache::new();
    let loaded_red = cache
        .load_from_catalog(&build_dir, &catalog, "assets/wedge_red.gltf")
        .unwrap();
    let loaded_blue = cache
        .load_from_catalog(&build_dir, &catalog, "assets/wedge_blue.gltf")
        .unwrap();
    let loaded_alias = cache
        .load_from_catalog(&build_dir, &catalog, "assets/wedge_red_alias.gltf")
        .unwrap();

    assert!(Arc::ptr_eq(&loaded_red.geometry, &loaded_blue.geometry));
    assert!(Arc::ptr_eq(&loaded_red.geometry, &loaded_alias.geometry));
    assert!(Arc::ptr_eq(
        loaded_red.textures.get(&b_red.texture_hashes[0]).unwrap(),
        loaded_alias
            .textures
            .get(&b_alias.texture_hashes[0])
            .unwrap()
    ));
    let stats = cache.stats();
    assert_eq!(stats.resident_geometry_count, 1);
    assert_eq!(stats.geometry_disk_loads, 1);
    assert_eq!(stats.geometry_cache_reuses, 2);
    assert_eq!(stats.resident_texture_count, 2);
    assert_eq!(stats.texture_disk_loads, 2);
    assert_eq!(stats.texture_cache_reuses, 1);
    assert_eq!(stats.texture_decoded_bytes, 32);

    // Existing SharedMeshResidency path reads the glTF-baked `.vmesh` & `.vchunk` cleanly.
    let mut mesh_res = SharedMeshResidency::new();
    mesh_res
        .acquire_chunk(&build_dir, &manifest, ChunkCoord::new(0, 0))
        .expect("legacy SharedMeshResidency must load glTF-backed chunks");
    assert_eq!(mesh_res.stats().resident_mesh_count, 1);
    assert_eq!(mesh_res.stats().disk_load_count, 1);

    // Explicitly unsupported material/texture features must fail with clear errors.
    let unsupported_cases = [
        (
            "invalid_alpha.gltf",
            json!({
                "asset": { "version": "2.0" },
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0 }],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }] }],
                "materials": [{ "alphaMode": "ADDITIVE" }],
                "buffers": [{ "uri": "wedge.bin", "byteLength": bin_len }],
                "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 192, "byteStride": 32 }],
                "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3" }]
            }),
        ),
        (
            "normal_map.gltf",
            json!({
                "asset": { "version": "2.0" },
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0 }],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }] }],
                "materials": [{ "normalTexture": { "index": 0 } }],
                "textures": [{ "source": 0 }],
                "images": [{ "uri": "red.png" }],
                "buffers": [{ "uri": "wedge.bin", "byteLength": bin_len }],
                "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 192, "byteStride": 32 }],
                "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3" }]
            }),
        ),
        (
            "jpeg_image.gltf",
            json!({
                "asset": { "version": "2.0" },
                "scene": 0,
                "scenes": [{ "nodes": [0] }],
                "nodes": [{ "mesh": 0 }],
                "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 0 }] }],
                "materials": [{
                    "pbrMetallicRoughness": {
                        "baseColorTexture": { "index": 0 }
                    }
                }],
                "textures": [{ "source": 0 }],
                "images": [{ "uri": "albedo.jpg", "mimeType": "image/jpeg" }],
                "buffers": [{ "uri": "wedge.bin", "byteLength": bin_len }],
                "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 192, "byteStride": 32 }],
                "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 6, "type": "VEC3" }]
            }),
        ),
    ];
    for (fname, doc) in unsupported_cases {
        let p = assets_dir.join(fname);
        fs::write(&p, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
        assert!(
            import_gltf_static(&p).is_err(),
            "unsupported material/image feature in '{fname}' must be rejected"
        );
    }

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn m2_materials_texture_swap() {
    let root = temp_test_dir("texture_swap");
    let src_dir = root.join("src");
    let assets_dir = src_dir.join("assets");
    let build_dir = root.join("build");
    fs::create_dir_all(src_dir.join("layers")).unwrap();
    fs::create_dir_all(&assets_dir).unwrap();

    let bin_len = write_wedge_bin(&assets_dir.join("wedge.bin"));
    let png_path = assets_dir.join("albedo.png");
    let green_pixels = write_solid_rgba_png(&png_path, 4, 4, [32, 200, 64, 255]);
    let gltf_path = assets_dir.join("prop.gltf");
    write_textured_wedge_gltf(
        &gltf_path,
        "wedge.bin",
        bin_len,
        &TestMaterialSpec {
            png_uri: "albedo.png",
            base_color_factor: [1.0, 1.0, 1.0, 1.0],
            metallic: 0.0,
            roughness: 0.8,
            sampler: json!({}),
        },
    );

    let world_file = src_dir.join("world.vworld");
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
        src_dir.join("layers/base.vlayer"),
        r#"
schema_version 1
entity "prop_01" {
    asset "assets/prop.gltf"
    position x=20.0 y=0.0 z=20.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
    )
    .unwrap();

    // Baseline bake with green PNG.
    let r0 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("baseline bake");
    let cat0 = load_asset_catalog(&build_dir, &r0.world_revision).unwrap();
    let bind0 = cat0.assets.get("assets/prop.gltf").unwrap();
    let geom_hash_0 = bind0.geometry_hash.clone();
    let mesh_hash_0 = bind0.shared_mesh_hash.clone();
    let mat_hash_0 = bind0.submesh_materials[0].clone();
    let tex_hash_0 = bind0.texture_hashes[0].clone();

    let geom_disk_bytes_0 = fs::read(shared_geometry_path(&build_dir, &geom_hash_0)).unwrap();
    let mesh_disk_bytes_0 = fs::read(shared_mesh_path(&build_dir, &mesh_hash_0)).unwrap();
    let loaded_geom_0 = load_and_validate_geometry_asset(&build_dir, &geom_hash_0).unwrap();
    assert_eq!(loaded_geom_0.disk_bytes, geom_disk_bytes_0.len() as u64);
    assert_ne!(loaded_geom_0.disk_bytes, loaded_geom_0.decoded_bytes);

    let tex0 = load_and_validate_texture_asset(&build_dir, &tex_hash_0).unwrap();
    assert_eq!(tex0.decoded_bytes, 64);
    assert_eq!(tex0.rgba8_pixels, green_pixels);

    // Swap ONLY the external PNG bytes (no changes to `.gltf` or `.bin`).
    let magenta_pixels = write_solid_rgba_png(&png_path, 4, 4, [215, 30, 195, 255]);
    let r1 = build_world(&WorldBuildRequest {
        world_file: world_file.clone(),
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .expect("incremental bake after PNG swap");

    assert!(r1.incremental);
    assert_ne!(r1.world_revision, r0.world_revision);
    assert_eq!(r1.geometries_written, 0);
    assert_eq!(r1.geometries_reused, 1);
    assert_eq!(r1.shared_meshes_written, 0);
    assert_eq!(r1.shared_meshes_reused, 1);
    assert_eq!(r1.textures_written, 1);
    assert_eq!(r1.materials_written, 1);

    let cat1 = load_asset_catalog(&build_dir, &r1.world_revision).unwrap();
    let bind1 = cat1.assets.get("assets/prop.gltf").unwrap();
    assert_eq!(bind1.geometry_hash, geom_hash_0);
    assert_eq!(bind1.shared_mesh_hash, mesh_hash_0);
    assert_ne!(bind1.texture_hashes[0], tex_hash_0);
    assert_ne!(bind1.submesh_materials[0], mat_hash_0);

    // Geometry bytes on disk are strictly unchanged.
    assert_eq!(
        fs::read(shared_geometry_path(&build_dir, &geom_hash_0)).unwrap(),
        geom_disk_bytes_0
    );
    assert_eq!(
        fs::read(shared_mesh_path(&build_dir, &mesh_hash_0)).unwrap(),
        mesh_disk_bytes_0
    );
    let tex1 = load_and_validate_texture_asset(&build_dir, &bind1.texture_hashes[0]).unwrap();
    assert_eq!(tex1.rgba8_pixels, magenta_pixels);

    // Corrupt PNG must fail and produce ZERO publishable artifacts in a fresh build directory,
    // while leaving the previously published revision intact in `build_dir`.
    fs::write(&png_path, b"\x89PNG\r\n\x1a\nCORRUPT_TRUNCATED_BYTES").unwrap();

    let fresh_build = root.join("fresh_corrupt_build");
    let err_standalone =
        bake_gltf_artifacts(&gltf_path, &fresh_build, &GltfImportSettings::default()).unwrap_err();
    assert_eq!(err_standalone.code, ErrorCode::BakeFailed);
    assert!(
        !fresh_build.exists(),
        "corrupt PNG must not create any publishable artifact directory"
    );

    let err_world = build_world(&WorldBuildRequest {
        world_file,
        build_dir: build_dir.clone(),
        full_rebake: false,
        compile_shaders: false,
    })
    .unwrap_err();
    assert_eq!(err_world.code, ErrorCode::WorldValidationFailed);
    let latest_after_corrupt = load_world_manifest(&build_dir, None).unwrap();
    assert_eq!(
        latest_after_corrupt.world_revision, r1.world_revision,
        "corrupt PNG must leave previous published revision intact"
    );

    let _ = fs::remove_dir_all(&root);
}
