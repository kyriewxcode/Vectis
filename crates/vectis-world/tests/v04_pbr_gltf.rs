//! V0.4 glTF 2.0 PBR importer, tangent generation, mirror-seam splitting,
//! Khronos conformance fixtures, incremental geometry hash reuse, binary `.vgeom`/`.vmesh`
//! roundtrip, and Bistro 2.83M-triangle scale tests.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::json;
use vectis_world::{
    decode_geometry_bytes, decode_shared_mesh_bytes, encode_geometry_binary,
    encode_shared_mesh_binary, import_gltf_static, load_and_validate_geometry_asset,
    load_and_validate_material_asset, load_and_validate_shared_mesh, load_asset_catalog,
    shared_geometry_path, shared_mesh_path, AlphaMode, ColorSpace, GeometryAsset,
    GltfImportSettings, MaterialAsset, SharedAssetCache, TextureAsset, TextureMagFilter,
    TextureMinFilter, TextureWrap, GEOMETRY_BINARY_MAGIC, GLTF_VERTEX_STRIDE_BYTES,
    SHARED_MESH_BINARY_MAGIC,
};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("canonicalize repo root")
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn len3(v: [f32; 3]) -> f32 {
    dot3(v, v).sqrt()
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[test]
fn v04_invalid_fixtures_report_exact_file_and_json_fields() {
    let invalid_dir = repo_root().join("artifacts/v04/assets/materials/invalid");

    // 1. Unknown material extension
    let p_ext = invalid_dir.join("unknown_material_extension.gltf");
    let err_ext = import_gltf_static(&p_ext).unwrap_err();
    assert!(
        err_ext.message.contains("unknown_material_extension.gltf"),
        "must cite file path: {}",
        err_ext.message
    );
    assert!(
        err_ext.message.contains("VECTIS_unsupported_pbr_ext"),
        "must cite extension name: {}",
        err_ext.message
    );
    assert!(
        err_ext.message.contains("extensionsUsed")
            && err_ext
                .message
                .contains("materials[0].extensions.VECTIS_unsupported_pbr_ext"),
        "must cite JSON fields: {}",
        err_ext.message
    );

    // 2. Missing TEXCOORD_1 referenced by metallicRoughnessTexture
    let p_uv1 = invalid_dir.join("missing_uv1.gltf");
    let err_uv1 = import_gltf_static(&p_uv1).unwrap_err();
    assert!(
        err_uv1.message.contains("missing_uv1.gltf"),
        "must cite file path: {}",
        err_uv1.message
    );
    assert!(
        err_uv1
            .message
            .contains("meshes[0].primitives[0].attributes")
            && err_uv1.message.contains("TEXCOORD_1")
            && err_uv1
                .message
                .contains("materials[0].pbrMetallicRoughness.metallicRoughnessTexture.texCoord"),
        "must cite attribute and material texCoord field: {}",
        err_uv1.message
    );

    // 3. Missing TEXCOORD_0 referenced by baseColorTexture
    let p_uv0 = invalid_dir.join("missing_uv0.gltf");
    let err_uv0 = import_gltf_static(&p_uv0).unwrap_err();
    assert!(
        err_uv0.message.contains("missing_uv0.gltf"),
        "must cite file path: {}",
        err_uv0.message
    );
    assert!(
        err_uv0
            .message
            .contains("meshes[0].primitives[0].attributes")
            && err_uv0.message.contains("TEXCOORD_0")
            && err_uv0
                .message
                .contains("materials[0].pbrMetallicRoughness.baseColorTexture.texCoord"),
        "must cite attribute and material texCoord field: {}",
        err_uv0.message
    );

    // 4. Unsupported alphaMode: BLEND
    let p_blend = invalid_dir.join("unsupported_alpha_blend.gltf");
    let err_blend = import_gltf_static(&p_blend).unwrap_err();
    assert!(
        err_blend.message.contains("unsupported_alpha_blend.gltf"),
        "must cite file path: {}",
        err_blend.message
    );
    assert!(
        err_blend.message.contains("materials[0].alphaMode") && err_blend.message.contains("BLEND"),
        "must cite alphaMode and BLEND: {}",
        err_blend.message
    );

    // 5. texCoord >= 2 rejected with explicit field path
    let tmp = std::env::temp_dir().join(format!("vectis_v04_uv2_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let mut bin = Vec::new();
    for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in p {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    for uv in [[0.0_f32, 0.0], [1.0, 0.0], [0.0, 1.0]] {
        for c in uv {
            bin.extend_from_slice(&c.to_le_bytes());
        }
    }
    fs::write(tmp.join("tri.bin"), &bin).unwrap();
    // Write minimal 1x1 PNG
    let mut png_bytes = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_bytes, 1, 1);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[255, 255, 255, 255]).unwrap();
        w.finish().unwrap();
    }
    fs::write(tmp.join("white.png"), &png_bytes).unwrap();
    let bad_uv2_gltf = tmp.join("bad_texcoord2.gltf");
    fs::write(
        &bad_uv2_gltf,
        serde_json::to_vec_pretty(&json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "TEXCOORD_0": 1 },
                    "material": 0
                }]
            }],
            "materials": [{
                "pbrMetallicRoughness": {
                    "baseColorTexture": { "index": 0, "texCoord": 2 }
                }
            }],
            "textures": [{ "source": 0 }],
            "images": [{ "uri": "white.png" }],
            "buffers": [{ "uri": "tri.bin", "byteLength": bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 24 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2" }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let err_uv2 = import_gltf_static(&bad_uv2_gltf).unwrap_err();
    assert!(
        err_uv2.message.contains("bad_texcoord2.gltf")
            && err_uv2
                .message
                .contains("materials[0].pbrMetallicRoughness.baseColorTexture.texCoord=2"),
        "unexpected error: {}",
        err_uv2.message
    );
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn v04_brick_wall_tangents_mirror_seam_and_edge_cases() {
    let dir = repo_root().join("artifacts/v04/assets/materials/brick_wall");

    // 1. Explicit tangent mirrored brick wall
    let explicit = import_gltf_static(&dir.join("brick_wall_mirrored_tangent.gltf"))
        .expect("import brick_wall_mirrored_tangent");
    assert_eq!(GLTF_VERTEX_STRIDE_BYTES, 56);
    assert!(explicit.geometry.primitives[0].had_tangents);
    assert_eq!(explicit.geometry.vertices.len(), 8);
    for (i, v) in explicit.geometry.vertices.iter().enumerate() {
        if i < 4 {
            assert_eq!(v.tangent, [1.0, 0.0, 0.0, 1.0]);
        } else {
            assert_eq!(v.tangent, [-1.0, 0.0, 0.0, -1.0]);
        }
    }

    // 2. Missing TANGENT mirrored brick wall -> generated tangents match opposing handedness across x=0!
    let generated = import_gltf_static(&dir.join("brick_wall_mirrored_no_tangent.gltf"))
        .expect("import brick_wall_mirrored_no_tangent");
    assert!(!generated.geometry.primitives[0].had_tangents);
    assert_eq!(generated.geometry.vertices.len(), 8);
    for (i, v) in generated.geometry.vertices.iter().enumerate() {
        let exp = if i < 4 {
            [1.0_f32, 0.0, 0.0, 1.0]
        } else {
            [-1.0_f32, 0.0, 0.0, -1.0]
        };
        for k in 0..4 {
            assert!(
                (v.tangent[k] - exp[k]).abs() < 1e-5,
                "vertex {i} generated tangent {:?} != expected {:?}",
                v.tangent,
                exp
            );
        }
    }

    // 3. Synthetic UNSPLIT shared-vertex mirrored UV seam (6 vertices sharing 2 seam verts at x=0)
    //    MUST split the 2 seam vertices into 8 vertices with opposing w (+1 left, -1 right).
    let tmp = std::env::temp_dir().join(format!("vectis_v04_seam_split_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let shared_verts: [([f32; 3], [f32; 3], [f32; 2]); 6] = [
        ([-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]), // 0: left-bottom
        ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 1.0]),  // 1: seam-bottom (SHARED!)
        ([0.0, 2.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0]),  // 2: seam-top (SHARED!)
        ([-1.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]), // 3: left-top
        ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0]),  // 4: right-bottom
        ([1.0, 2.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0]),  // 5: right-top
    ];
    let shared_idx: [u32; 12] = [
        0, 1, 2, 0, 2, 3, // left half (+1 handedness)
        1, 4, 5, 1, 5, 2, // right half (-1 handedness, sharing vertices 1 and 2!)
    ];
    let mut sbin = Vec::new();
    for (p, n, uv) in shared_verts {
        for c in p.into_iter().chain(n).chain(uv) {
            sbin.extend_from_slice(&c.to_le_bytes());
        }
    }
    let idx_off = sbin.len();
    for i in shared_idx {
        sbin.extend_from_slice(&i.to_le_bytes());
    }
    fs::write(tmp.join("seam.bin"), &sbin).unwrap();
    let seam_gltf = tmp.join("shared_seam.gltf");
    fs::write(
        &seam_gltf,
        serde_json::to_vec_pretty(&json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{
                "primitives": [{
                    "attributes": { "POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2 },
                    "indices": 3
                }]
            }],
            "buffers": [{ "uri": "seam.bin", "byteLength": sbin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": idx_off, "byteStride": 32 },
                { "buffer": 0, "byteOffset": idx_off, "byteLength": 48 }
            ],
            "accessors": [
                { "bufferView": 0, "byteOffset": 0, "componentType": 5126, "count": 6, "type": "VEC3" },
                { "bufferView": 0, "byteOffset": 12, "componentType": 5126, "count": 6, "type": "VEC3" },
                { "bufferView": 0, "byteOffset": 24, "componentType": 5126, "count": 6, "type": "VEC2" },
                { "bufferView": 1, "byteOffset": 0, "componentType": 5125, "count": 12, "type": "SCALAR" }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let split = import_gltf_static(&seam_gltf).expect("import shared seam mesh");
    assert_eq!(
        split.geometry.vertices.len(),
        8,
        "2 shared mirrored-seam vertices must be split to preserve opposing handedness"
    );
    // Left half triangles (indices 0..6) must all have w = +1.0; right half (6..12) must all have w = -1.0.
    for &idx in &split.geometry.indices[0..6] {
        let t = split.geometry.vertices[idx as usize].tangent;
        assert_eq!(t[3], 1.0, "left half vertex {idx} must have w=+1.0: {t:?}");
        assert!((t[0] - 1.0).abs() < 1e-5);
    }
    for &idx in &split.geometry.indices[6..12] {
        let t = split.geometry.vertices[idx as usize].tangent;
        assert_eq!(
            t[3], -1.0,
            "right half vertex {idx} must have w=-1.0: {t:?}"
        );
        assert!((t[0] - (-1.0)).abs() < 1e-5);
    }
    let _ = fs::remove_dir_all(&tmp);

    // 4. Flat normal brick wall shares geometry hash with mirrored tangent wall
    let flat = import_gltf_static(&dir.join("brick_wall_flat_normal.gltf"))
        .expect("import brick_wall_flat_normal");
    let settings = GltfImportSettings::default();
    let g_exp = GeometryAsset::from_imported_geometry(&explicit.geometry, &settings);
    let g_flat = GeometryAsset::from_imported_geometry(&flat.geometry, &settings);
    assert_eq!(g_exp.geometry_hash, g_flat.geometry_hash);
    assert_eq!(g_exp.shared_mesh_hash, g_flat.shared_mesh_hash);

    // 5. Edge cases: degenerate UV, non-uniform scale [2,0.5,1], negative scale [-1,1,1]
    let edge = import_gltf_static(&dir.join("brick_wall_edge_cases.gltf"))
        .expect("import brick_wall_edge_cases");
    assert_eq!(edge.geometry.primitives.len(), 3);
    assert!(!edge.geometry.primitives[0].had_tangents);
    assert!(edge.geometry.primitives[1].had_tangents);
    assert!(!edge.geometry.primitives[1].reflected_winding);
    assert!(edge.geometry.primitives[2].had_tangents);
    assert!(edge.geometry.primitives[2].reflected_winding);

    for (vi, v) in edge.geometry.vertices.iter().enumerate() {
        assert!(
            v.tangent.iter().all(|c| c.is_finite()),
            "vertex {vi} non-finite tangent"
        );
        let t3 = [v.tangent[0], v.tangent[1], v.tangent[2]];
        assert!(
            (len3(t3) - 1.0).abs() < 1e-4,
            "vertex {vi} tangent not unit length: {:?}",
            v.tangent
        );
        assert!(
            dot3(v.normal, t3).abs() < 1e-4,
            "vertex {vi} tangent not orthogonal to normal: N={:?} T={:?}",
            v.normal,
            v.tangent
        );
        assert!(v.tangent[3] == 1.0 || v.tangent[3] == -1.0);
    }
    // Primitive 1 (positive scale) keeps w=+1.0; primitive 2 (negative scale [-1,1,1]) flips w=-1.0!
    let p1 = &edge.geometry.primitives[1];
    for &idx in
        &edge.geometry.indices[p1.first_index as usize..(p1.first_index + p1.index_count) as usize]
    {
        assert_eq!(edge.geometry.vertices[idx as usize].tangent[3], 1.0);
    }
    let p2 = &edge.geometry.primitives[2];
    for &idx in
        &edge.geometry.indices[p2.first_index as usize..(p2.first_index + p2.index_count) as usize]
    {
        assert_eq!(
            edge.geometry.vertices[idx as usize].tangent[3], -1.0,
            "negative determinant transform must flip explicit tangent w sign"
        );
    }
    // Every triangle's geometric winding normal agrees with vertex normals (even after det < 0).
    for tri in edge.geometry.indices.as_chunks::<3>().0 {
        let v0 = edge.geometry.vertices[tri[0] as usize];
        let v1 = edge.geometry.vertices[tri[1] as usize];
        let v2 = edge.geometry.vertices[tri[2] as usize];
        let gn = cross3(
            sub3(v1.position, v0.position),
            sub3(v2.position, v0.position),
        );
        assert!(
            dot3(gn, v0.normal) > 0.0,
            "winding must match outward normal"
        );
    }
}

#[test]
fn v04_channel_spheres_uv_samplers_emissive_and_mask() {
    let mat_dir = repo_root().join("artifacts/v04/assets/materials");

    // ORM channels sphere (scalar baseColorFactor + non-1.0 ORM factors & packed linear ORM texture)
    let orm = import_gltf_static(&mat_dir.join("channel_spheres/orm_channels_sphere.gltf"))
        .expect("import orm_channels_sphere");
    let m = &orm.materials[0];
    assert_eq!(m.alpha_mode, AlphaMode::Opaque);
    assert_eq!(m.base_color_factor, [0.75, 0.75, 0.75, 1.0]);
    assert!((m.metallic_factor - 0.9).abs() < 1e-6);
    assert!((m.roughness_factor - 0.85).abs() < 1e-6);
    assert!((m.occlusion_strength - 0.75).abs() < 1e-6);
    assert_eq!(
        m.metallic_roughness_texture.as_ref().unwrap().color_space,
        ColorSpace::Linear
    );
    assert_eq!(
        m.occlusion_texture.as_ref().unwrap().color_space,
        ColorSpace::Linear
    );

    // Separate channels sphere
    let sep = import_gltf_static(&mat_dir.join("channel_spheres/separate_channels_sphere.gltf"))
        .expect("import separate_channels_sphere");
    assert!(sep.materials[0].occlusion_texture.is_some());
    assert!(sep.materials[0].metallic_roughness_texture.is_some());

    // Multi-UV + independent samplers matrix
    let uv_mat = import_gltf_static(&mat_dir.join("channel_spheres/uv_sampler_matrix.gltf"))
        .expect("import uv_sampler_matrix");
    assert_eq!(uv_mat.geometry.primitives.len(), 5);
    assert!(uv_mat
        .geometry
        .primitives
        .iter()
        .all(|p| p.had_texcoord0 && p.had_texcoord1));
    assert!(
        uv_mat
            .materials
            .iter()
            .any(|m| m.base_color_texture.as_ref().is_some_and(|t| t.uv_set == 1)),
        "uv_sampler_matrix must exercise UV set 1"
    );
    let samplers: Vec<_> = uv_mat
        .materials
        .iter()
        .filter_map(|m| m.base_color_texture.as_ref().map(|t| t.sampler))
        .collect();
    assert!(
        samplers
            .iter()
            .any(|s| s.wrap_s == TextureWrap::ClampToEdge
                && s.mag_filter == TextureMagFilter::Nearest)
    );
    assert!(samplers.iter().any(
        |s| s.wrap_s == TextureWrap::MirroredRepeat && s.mag_filter == TextureMagFilter::Linear
    ));
    assert!(samplers
        .iter()
        .any(|s| s.min_filter == TextureMinFilter::LinearMipmapLinear));

    // Emissive sign HDR (KHR_materials_emissive_strength)
    let em_hdr = import_gltf_static(&mat_dir.join("emissive_and_mask/emissive_sign_hdr.gltf"))
        .expect("import emissive_sign_hdr");
    assert!(
        em_hdr
            .materials
            .iter()
            .any(|m| (m.emissive_strength - 3.0).abs() < 1e-5
                && m.emissive_texture.as_ref().is_some_and(|t| t.color_space == ColorSpace::Srgb)),
        "emissive_sign_hdr must import KHR_materials_emissive_strength=3.0 and sRGB emissiveTexture"
    );

    // Cutout fence (MASK, alphaCutoff=0.5 & 0.6)
    let fence = import_gltf_static(&mat_dir.join("emissive_and_mask/cutout_fence.gltf"))
        .expect("import cutout_fence");
    assert_eq!(fence.materials.len(), 2);
    assert_eq!(fence.materials[0].alpha_mode, AlphaMode::Mask);
    assert!((fence.materials[0].alpha_cutoff - 0.5).abs() < 1e-6);
    assert_eq!(fence.materials[1].alpha_mode, AlphaMode::Mask);
    assert!((fence.materials[1].alpha_cutoff - 0.6).abs() < 1e-6);
}

#[test]
fn v04_khronos_official_pbr_conformance_samples() {
    let khronos_dir = repo_root().join("artifacts/v04/assets/downloaded/khronos");
    let valid_samples = [
        "NormalTangentMirrorTest/NormalTangentMirrorTest.gltf",
        "NormalTangentTest/NormalTangentTest.gltf",
        "MultiUVTest/MultiUVTest.gltf",
        "TextureSettingsTest/TextureSettingsTest.gltf",
        "MetalRoughSpheres/MetalRoughSpheres.gltf",
        "EmissiveStrengthTest/EmissiveStrengthTest.gltf",
        "CompareNormal/CompareNormal.vectis_png.gltf",
        "CompareEmissiveStrength/CompareEmissiveStrength.vectis_png.gltf",
        "CompareMetallic/CompareMetallic.vectis_png.gltf",
        "CompareRoughness/CompareRoughness.vectis_png.gltf",
        "CompareAmbientOcclusion/CompareAmbientOcclusion.vectis_png.gltf",
    ];
    for rel in valid_samples {
        let path = khronos_dir.join(rel);
        let imported = import_gltf_static(&path)
            .unwrap_or_else(|e| panic!("Khronos sample '{rel}' failed to import: {e}"));
        assert!(imported.geometry.triangle_count() > 0, "{rel} empty");
        for v in &imported.geometry.vertices {
            assert!(
                v.tangent.iter().all(|c| c.is_finite()),
                "{rel} non-finite tangent"
            );
            assert!(
                v.tangent[3] == 1.0 || v.tangent[3] == -1.0,
                "{rel} invalid tangent.w"
            );
        }
    }

    // CompareAlphaCoverage contains BLEND materials -> strictly rejected with file + alphaMode!
    let blend_sample =
        khronos_dir.join("CompareAlphaCoverage/CompareAlphaCoverage.vectis_png.gltf");
    let err = import_gltf_static(&blend_sample).unwrap_err();
    assert!(
        err.message.contains("alphaMode") && err.message.contains("BLEND"),
        "expected BLEND rejection on CompareAlphaCoverage, got: {}",
        err.message
    );
}

#[test]
fn v04_incremental_geometry_hash_reuse_and_binary_vgeo_vmsh_roundtrip() {
    let root = repo_root();
    let settings = GltfImportSettings::default();

    // Pair 1: brick_wall_mirrored_tangent vs brick_wall_retextured
    let bw_base = import_gltf_static(
        &root.join("artifacts/v04/assets/materials/brick_wall/brick_wall_mirrored_tangent.gltf"),
    )
    .unwrap();
    let bw_retex = import_gltf_static(
        &root.join("artifacts/v04/assets/materials/brick_wall/brick_wall_retextured.gltf"),
    )
    .unwrap();
    let g_bw_base = GeometryAsset::from_imported_geometry(&bw_base.geometry, &settings);
    let g_bw_retex = GeometryAsset::from_imported_geometry(&bw_retex.geometry, &settings);
    assert_eq!(g_bw_base.geometry_hash, g_bw_retex.geometry_hash);
    assert_eq!(g_bw_base.shared_mesh_hash, g_bw_retex.shared_mesh_hash);

    let th_base: Vec<String> = bw_base
        .textures
        .iter()
        .map(|t| TextureAsset::from_imported(t).texture_hash)
        .collect();
    let th_retex: Vec<String> = bw_retex
        .textures
        .iter()
        .map(|t| TextureAsset::from_imported(t).texture_hash)
        .collect();
    let m_bw_base = MaterialAsset::from_imported(&bw_base.materials[0], &th_base);
    let m_bw_retex = MaterialAsset::from_imported(&bw_retex.materials[0], &th_retex);
    assert_ne!(m_bw_base.material_hash, m_bw_retex.material_hash);

    // Pair 2: M23 prop_m23_matte_panel vs prop_m23_matte_panel_faulty_roughness
    let p_clean = import_gltf_static(
        &root.join("artifacts/v04/assets/street_props/prop_m23_matte_panel.gltf"),
    )
    .unwrap();
    let p_faulty = import_gltf_static(
        &root.join("artifacts/v04/assets/street_props/prop_m23_matte_panel_faulty_roughness.gltf"),
    )
    .unwrap();
    let g_clean = GeometryAsset::from_imported_geometry(&p_clean.geometry, &settings);
    let g_faulty = GeometryAsset::from_imported_geometry(&p_faulty.geometry, &settings);
    assert_eq!(g_clean.geometry_hash, g_faulty.geometry_hash);
    assert_eq!(g_clean.shared_mesh_hash, g_faulty.shared_mesh_hash);

    let th_clean: Vec<String> = p_clean
        .textures
        .iter()
        .map(|t| TextureAsset::from_imported(t).texture_hash)
        .collect();
    let th_faulty: Vec<String> = p_faulty
        .textures
        .iter()
        .map(|t| TextureAsset::from_imported(t).texture_hash)
        .collect();
    // Plinth (material 0) unchanged; panel (material 1) changed!
    assert_eq!(
        MaterialAsset::from_imported(&p_clean.materials[0], &th_clean).material_hash,
        MaterialAsset::from_imported(&p_faulty.materials[0], &th_faulty).material_hash
    );
    assert_ne!(
        MaterialAsset::from_imported(&p_clean.materials[1], &th_clean).material_hash,
        MaterialAsset::from_imported(&p_faulty.materials[1], &th_faulty).material_hash
    );

    // Binary VGEO & JSON fallback roundtrip
    let vgeo_bin = encode_geometry_binary(&g_clean).unwrap();
    assert_eq!(&vgeo_bin[0..4], GEOMETRY_BINARY_MAGIC);
    let decoded_bin = decode_geometry_bytes(&vgeo_bin, "test.vgeom").unwrap();
    assert_eq!(decoded_bin, g_clean);

    let vgeo_json = serde_json::to_vec(&g_clean).unwrap();
    assert_eq!(vgeo_json[0], b'{');
    let decoded_json = decode_geometry_bytes(&vgeo_json, "legacy.vgeom").unwrap();
    assert_eq!(decoded_json, g_clean);

    // Binary VMSH & JSON fallback roundtrip via disk loader
    let shared_mesh = g_clean.to_shared_mesh_asset("prop_m23_matte_panel");
    let vmsh_bin = encode_shared_mesh_binary(&shared_mesh).unwrap();
    assert_eq!(&vmsh_bin[0..4], SHARED_MESH_BINARY_MAGIC);
    assert_eq!(
        decode_shared_mesh_bytes(&vmsh_bin, "test.vmesh").unwrap(),
        shared_mesh
    );

    let tmp = std::env::temp_dir().join(format!("vectis_v04_bin_io_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("shared/geometries")).unwrap();
    fs::create_dir_all(tmp.join("shared/meshes")).unwrap();
    fs::write(
        shared_geometry_path(&tmp, &g_clean.geometry_hash),
        &vgeo_bin,
    )
    .unwrap();
    fs::write(shared_mesh_path(&tmp, &shared_mesh.mesh_hash), &vmsh_bin).unwrap();
    let reloaded_g = load_and_validate_geometry_asset(&tmp, &g_clean.geometry_hash).unwrap();
    assert_eq!(reloaded_g.asset, g_clean);
    let reloaded_m = load_and_validate_shared_mesh(&tmp, &shared_mesh.mesh_hash).unwrap();
    assert_eq!(reloaded_m, shared_mesh);
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn v04_bistro_exterior_2_83m_tris_import_and_binary_vgeom() {
    let bistro_path = repo_root().join("artifacts/bistro/gltf/BistroExterior_no_blend.gltf");
    assert!(
        bistro_path.is_file(),
        "expected Bistro fixture at {}",
        bistro_path.display()
    );

    let t0 = Instant::now();
    let imported = import_gltf_static(&bistro_path).expect("import BistroExterior_no_blend.gltf");
    let import_ms = t0.elapsed().as_millis();

    assert!(
        imported.geometry.triangle_count() >= 2_800_000,
        "expected >= 2.8M tris in Bistro, got {}",
        imported.geometry.triangle_count()
    );
    assert!(imported.geometry.primitives.len() >= 1_200);
    assert!(imported.textures.len() >= 400);
    assert!(imported
        .materials
        .iter()
        .any(|m| m.alpha_mode == AlphaMode::Opaque));
    assert!(imported
        .materials
        .iter()
        .any(|m| m.alpha_mode == AlphaMode::Mask));

    let t1 = Instant::now();
    let geom =
        GeometryAsset::from_imported_geometry(&imported.geometry, &GltfImportSettings::default());
    let build_hash_ms = t1.elapsed().as_millis();

    let t2 = Instant::now();
    let bin = encode_geometry_binary(&geom).expect("encode Bistro binary VGEO");
    let tmp = std::env::temp_dir().join(format!("vectis_v04_bistro_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(tmp.join("shared/geometries")).unwrap();
    let out_path = shared_geometry_path(&tmp, &geom.geometry_hash);
    fs::write(&out_path, &bin).unwrap();
    let write_ms = t2.elapsed().as_millis();

    let t3 = Instant::now();
    let loaded = load_and_validate_geometry_asset(&tmp, &geom.geometry_hash)
        .expect("reload & validate Bistro binary VGEO");
    let reload_ms = t3.elapsed().as_millis();

    assert_eq!(loaded.asset.vertex_count, geom.vertex_count);
    assert_eq!(loaded.asset.index_count, geom.index_count);
    assert_eq!(loaded.asset.submeshes.len(), geom.submeshes.len());
    assert_eq!(loaded.disk_bytes, bin.len() as u64);

    eprintln!(
        "[Bistro 2.83M-tri] verts={} tris={} submeshes={} mats={} texs={} | import={}ms geom_hash={}ms vgeo_write={}ms ({:.1} MiB) reload_validate={}ms",
        geom.vertex_count,
        geom.index_count / 3,
        geom.submeshes.len(),
        imported.materials.len(),
        imported.textures.len(),
        import_ms,
        build_hash_ms,
        write_ms,
        (bin.len() as f64) / (1024.0 * 1024.0),
        reload_ms,
    );

    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn v04_legacy_v1_catalog_geometry_and_material_readonly_compat() {
    let build_dir = repo_root().join("artifacts/v02/120fps/bench/arcade-base-high-1080-cold/build");
    if !build_dir.is_dir() {
        eprintln!(
            "Skipping v1 archived build compat test: {} not present",
            build_dir.display()
        );
        return;
    }

    let latest_raw = fs::read_to_string(build_dir.join("latest_revision.json")).unwrap();
    let latest: serde_json::Value = serde_json::from_str(&latest_raw).unwrap();
    let rev = latest["world_revision"].as_str().unwrap();

    let catalog = load_asset_catalog(&build_dir, rev).expect("load legacy v1 assets.json");
    assert_eq!(catalog.format_version, 1);
    assert!(!catalog.geometries.is_empty());
    assert!(!catalog.materials.is_empty());

    // Every geometry ref should have its exact vertex_count & index_count filled.
    for (hash, entry) in &catalog.geometries {
        assert!(entry.vertex_count > 0, "missing vertex_count for {hash}");
        assert!(entry.index_count > 0, "missing index_count for {hash}");
        let loaded = load_and_validate_geometry_asset(&build_dir, hash)
            .unwrap_or_else(|e| panic!("validate v1 geom {hash}: {e:?}"));
        assert_eq!(loaded.asset.format_version, 1);
        assert_eq!(loaded.asset.vertex_count, entry.vertex_count);
        assert_eq!(loaded.asset.index_count, entry.index_count);
        // Legacy v1 vertices match shaders/mesh.hlsli VMS1 fallback defaults.
        for v in &loaded.asset.vertices {
            assert_eq!(v.tangent, [1.0, 0.0, 0.0, 1.0]);
            assert_eq!(v.uv1, v.uv0);
        }
    }

    for hash in catalog.materials.keys() {
        let (mat, _) = load_and_validate_material_asset(&build_dir, hash)
            .unwrap_or_else(|e| panic!("validate v1 mat {hash}: {e:?}"));
        assert_eq!(mat.format_version, 1);
        assert_eq!(mat.alpha_cutoff, 0.5);
        assert_eq!(mat.normal_scale, 1.0);
        assert_eq!(mat.occlusion_strength, 1.0);
        assert_eq!(mat.emissive_factor, [0.0, 0.0, 0.0]);
        assert_eq!(mat.emissive_strength, 1.0);
    }

    let mut cache = SharedAssetCache::new();
    let first_asset = catalog.assets.keys().next().unwrap();
    let loaded = cache
        .load_from_catalog(&build_dir, &catalog, first_asset)
        .expect("SharedAssetCache loads legacy v1 asset");
    assert!(!loaded.submesh_materials.is_empty());
}
