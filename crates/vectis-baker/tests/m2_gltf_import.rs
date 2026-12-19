//! Static glTF 2.0 geometry importer integration tests (`m2_gltf_transforms`, `m2_gltf_bad_input`).

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::json;
use vectis_baker::{build_unit_box_mesh, import_gltf_static, GltfImportSettings};
use vectis_protocol::ErrorCode;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vectis_m2_gltf_{}_{}", std::process::id(), tag));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn push_f32_le(buf: &mut Vec<u8>, v: f32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u16_le(buf: &mut Vec<u8>, v: u16) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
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

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = dot3(v, v).sqrt();
    [v[0] / len, v[1] / len, v[2] / len]
}

/// Write an asymmetric right tetrahedron (NOT a cube) into an interleaved external `.bin`
/// (`byteStride = 32`: POSITION + NORMAL + TEXCOORD_0) with u16 indices, referenced by a
/// parent node with TRS translation + non-uniform scale and two child nodes (one positive
/// TRS child, one reflected `matrix` child with negative determinant).
fn write_transformed_tetrahedron_gltf(dir: &Path) -> (PathBuf, PathBuf) {
    let a = [0.0_f32, 0.0, 0.0];
    let b = [2.0_f32, 0.0, 0.0];
    let c = [0.0_f32, 0.0, 1.0];
    let d = [0.0_f32, 2.0, 0.0];

    let inv_sqrt6 = 1.0_f32 / 6.0_f32.sqrt();
    let n_slope = [inv_sqrt6, inv_sqrt6, 2.0 * inv_sqrt6];

    // 4 faces * 3 vertices = 12 vertices, 4 triangles = 12 indices.
    let face_verts: [([f32; 3], [f32; 3], [f32; 2]); 12] = [
        // Bottom (y=0), outward normal -Y
        (a, [0.0, -1.0, 0.0], [0.0, 0.0]),
        (b, [0.0, -1.0, 0.0], [1.0, 0.0]),
        (c, [0.0, -1.0, 0.0], [0.0, 1.0]),
        // Back (z=0), outward normal -Z
        (a, [0.0, 0.0, -1.0], [0.0, 0.0]),
        (d, [0.0, 0.0, -1.0], [0.0, 1.0]),
        (b, [0.0, 0.0, -1.0], [1.0, 0.0]),
        // Left (x=0), outward normal -X
        (a, [-1.0, 0.0, 0.0], [0.0, 0.0]),
        (c, [-1.0, 0.0, 0.0], [1.0, 0.0]),
        (d, [-1.0, 0.0, 0.0], [0.0, 1.0]),
        // Sloped hypotenuse (B, D, C), outward normal (1, 1, 2) / sqrt(6)
        (b, n_slope, [1.0, 0.0]),
        (d, n_slope, [0.0, 1.0]),
        (c, n_slope, [0.5, 0.5]),
    ];

    let mut bin = Vec::new();
    for &(pos, norm, uv) in &face_verts {
        for v in pos {
            push_f32_le(&mut bin, v);
        }
        for v in norm {
            push_f32_le(&mut bin, v);
        }
        for v in uv {
            push_f32_le(&mut bin, v);
        }
    }
    let vertex_bytes_len = bin.len(); // 12 * 32 = 384 bytes
    assert_eq!(vertex_bytes_len, 384);

    let index_offset = bin.len();
    for idx in 0..12u16 {
        push_u16_le(&mut bin, idx);
    }
    let index_bytes_len = bin.len() - index_offset; // 24 bytes

    let bin_path = dir.join("tetra.bin");
    fs::write(&bin_path, &bin).unwrap();

    // Parent node 0: scale [2, 0.5, 3], translation [10, 2, -4]
    // Child node 1: TRS translation [1, 4, 0], scale [1, 2, 1] -> combined (2x+12, y+4, 3z-4)
    // Child node 2: column-major matrix scale [-1, 1, 1] + translate [-2, 0, 0] (det < 0!)
    //               -> combined (-2x+6, 0.5y+2, 3z-4)
    let gltf = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [
            {
                "name": "parent",
                "translation": [10.0, 2.0, -4.0],
                "scale": [2.0, 0.5, 3.0],
                "children": [1, 2]
            },
            {
                "name": "child_trs",
                "translation": [1.0, 4.0, 0.0],
                "scale": [1.0, 2.0, 1.0],
                "mesh": 0
            },
            {
                "name": "child_reflected_matrix",
                "matrix": [
                    -1.0, 0.0, 0.0, 0.0,
                     0.0, 1.0, 0.0, 0.0,
                     0.0, 0.0, 1.0, 0.0,
                    -2.0, 0.0, 0.0, 1.0
                ],
                "mesh": 0
            }
        ],
        "meshes": [
            {
                "primitives": [
                    {
                        "mode": 4,
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2
                        },
                        "indices": 3
                    }
                ]
            }
        ],
        "buffers": [
            { "uri": "tetra.bin", "byteLength": bin.len() }
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": vertex_bytes_len,
                "byteStride": 32,
                "target": 34962
            },
            {
                "buffer": 0,
                "byteOffset": index_offset,
                "byteLength": index_bytes_len,
                "target": 34963
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5126,
                "count": 12,
                "type": "VEC3"
            },
            {
                "bufferView": 0,
                "byteOffset": 12,
                "componentType": 5126,
                "count": 12,
                "type": "VEC3"
            },
            {
                "bufferView": 0,
                "byteOffset": 24,
                "componentType": 5126,
                "count": 12,
                "type": "VEC2"
            },
            {
                "bufferView": 1,
                "byteOffset": 0,
                "componentType": 5123,
                "count": 12,
                "type": "SCALAR"
            }
        ]
    });

    let gltf_path = dir.join("tetra_hierarchy.gltf");
    fs::write(&gltf_path, serde_json::to_vec_pretty(&gltf).unwrap()).unwrap();
    (gltf_path, bin_path)
}

#[test]
fn m2_gltf_transforms() {
    let dir = temp_test_dir("transforms");
    let (gltf_path, bin_path) = write_transformed_tetrahedron_gltf(&dir);

    let imported = import_gltf_static(&gltf_path).expect("import valid glTF hierarchy");
    assert_eq!(imported.import_settings, GltfImportSettings::default());
    assert_eq!(imported.geometry.vertex_count(), 24);
    assert_eq!(imported.geometry.index_count(), 24);
    assert_eq!(imported.geometry.triangle_count(), 8);
    assert_eq!(imported.geometry.primitives.len(), 2);

    // Child 1 bounds: [12, 4, -4] .. [16, 6, -1]
    let p1 = &imported.geometry.primitives[0];
    assert!(!p1.reflected_winding);
    assert!(p1.had_normals);
    assert!(p1.had_texcoord0);
    assert!((p1.local_bounds.min.x - 12.0).abs() < 1e-6);
    assert!((p1.local_bounds.min.y - 4.0).abs() < 1e-6);
    assert!((p1.local_bounds.min.z - (-4.0)).abs() < 1e-6);
    assert!((p1.local_bounds.max.x - 16.0).abs() < 1e-6);
    assert!((p1.local_bounds.max.y - 6.0).abs() < 1e-6);
    assert!((p1.local_bounds.max.z - (-1.0)).abs() < 1e-6);

    // Child 2 reflected bounds: [2, 2, -4] .. [6, 3, -1]
    let p2 = &imported.geometry.primitives[1];
    assert!(
        p2.reflected_winding,
        "negative determinant matrix must trigger winding reflection"
    );
    assert!((p2.local_bounds.min.x - 2.0).abs() < 1e-6);
    assert!((p2.local_bounds.min.y - 2.0).abs() < 1e-6);
    assert!((p2.local_bounds.min.z - (-4.0)).abs() < 1e-6);
    assert!((p2.local_bounds.max.x - 6.0).abs() < 1e-6);
    assert!((p2.local_bounds.max.y - 3.0).abs() < 1e-6);
    assert!((p2.local_bounds.max.z - (-1.0)).abs() < 1e-6);

    // Combined scene bounds: [2, 2, -4] .. [16, 6, -1]
    assert!((imported.local_bounds.min.x - 2.0).abs() < 1e-6);
    assert!((imported.local_bounds.min.y - 2.0).abs() < 1e-6);
    assert!((imported.local_bounds.min.z - (-4.0)).abs() < 1e-6);
    assert!((imported.local_bounds.max.x - 16.0).abs() < 1e-6);
    assert!((imported.local_bounds.max.y - 6.0).abs() < 1e-6);
    assert!((imported.local_bounds.max.z - (-1.0)).abs() < 1e-6);

    // Verify exact inverse-transpose sloped normals on both children:
    // Child 1 slope normal = (3, 6, 4) / sqrt(61)
    let inv_sqrt61 = 1.0_f32 / 61.0_f32.sqrt();
    let expected_c1_slope = [3.0 * inv_sqrt61, 6.0 * inv_sqrt61, 4.0 * inv_sqrt61];
    let actual_c1_slope = imported.geometry.vertices[9].normal;
    for axis in 0..3 {
        assert!(
            (actual_c1_slope[axis] - expected_c1_slope[axis]).abs() < 1e-5,
            "child 1 sloped normal mismatch on axis {axis}: actual={actual_c1_slope:?}, expected={expected_c1_slope:?}"
        );
    }

    // Child 2 reflected slope normal = (-3/13, 12/13, 4/13)
    let expected_c2_slope = [-3.0 / 13.0, 12.0 / 13.0, 4.0 / 13.0];
    let actual_c2_slope = imported.geometry.vertices[12 + 9].normal;
    for axis in 0..3 {
        assert!(
            (actual_c2_slope[axis] - expected_c2_slope[axis]).abs() < 1e-5,
            "child 2 reflected sloped normal mismatch on axis {axis}: actual={actual_c2_slope:?}, expected={expected_c2_slope:?}"
        );
    }

    // For EVERY triangle (including reflected Child 2), geometric winding normal MUST agree
    // with the transformed outward vertex normal (preserving front-facing surface orientation).
    for (tri_idx, tri) in imported
        .geometry
        .indices
        .as_chunks::<3>()
        .0
        .iter()
        .enumerate()
    {
        let v0 = imported.geometry.vertices[tri[0] as usize];
        let v1 = imported.geometry.vertices[tri[1] as usize];
        let v2 = imported.geometry.vertices[tri[2] as usize];
        let geom_n = normalize3(cross3(
            sub3(v1.position, v0.position),
            sub3(v2.position, v0.position),
        ));
        let alignment = dot3(geom_n, v0.normal);
        assert!(
            alignment > 0.999,
            "triangle {tri_idx} winding disagrees with transformed normal: geom_n={geom_n:?}, v_n={:?}, dot={alignment}",
            v0.normal
        );
    }

    // Dependencies record both `.gltf` and external `.bin`.
    assert_eq!(imported.dependencies.len(), 2);
    assert!(imported
        .dependencies
        .iter()
        .any(|d| d.kind == "gltf" && d.path == gltf_path));
    assert!(imported
        .dependencies
        .iter()
        .any(|d| d.kind == "gltf_buffer" && d.path == bin_path && d.disk_bytes == 408));

    // Default attribute handling: omitted NORMAL, omitted TEXCOORD_0, omitted indices,
    // plus reflection transform (generates outward flat normals and default [0, 0] UVs).
    let mut tri_bin = Vec::new();
    for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in p {
            push_f32_le(&mut tri_bin, c);
        }
    }
    fs::write(dir.join("defaults.bin"), &tri_bin).unwrap();
    let defaults_gltf = json!({
        "asset": { "version": "2.0" },
        "scene": 0,
        "scenes": [{ "nodes": [0] }],
        "nodes": [{ "scale": [-2.0, 1.0, 1.0], "mesh": 0 }],
        "meshes": [{
            "primitives": [{
                "attributes": { "POSITION": 0 }
            }]
        }],
        "buffers": [{ "uri": "defaults.bin", "byteLength": tri_bin.len() }],
        "bufferViews": [{ "buffer": 0, "byteLength": tri_bin.len() }],
        "accessors": [{
            "bufferView": 0,
            "componentType": 5126,
            "count": 3,
            "type": "VEC3"
        }]
    });
    let defaults_path = dir.join("defaults.gltf");
    fs::write(
        &defaults_path,
        serde_json::to_vec_pretty(&defaults_gltf).unwrap(),
    )
    .unwrap();

    let def_imported = import_gltf_static(&defaults_path).expect("import defaults glTF");
    assert_eq!(def_imported.geometry.vertex_count(), 3);
    assert_eq!(def_imported.geometry.triangle_count(), 1);
    assert!(!def_imported.geometry.primitives[0].had_normals);
    assert!(!def_imported.geometry.primitives[0].had_texcoord0);
    assert!(def_imported.geometry.primitives[0].reflected_winding);
    for v in &def_imported.geometry.vertices {
        assert_eq!(v.uv0, [0.0, 0.0]);
        // Original triangle in XY had normal +Z; reflecting X keeps face normal +Z after winding flip!
        assert!(
            (v.normal[2] - 1.0).abs() < 1e-6,
            "got normal {:?}",
            v.normal
        );
    }
    assert!((def_imported.local_bounds.min.x - (-2.0)).abs() < 1e-6);
    assert!((def_imported.local_bounds.max.x - 0.0).abs() < 1e-6);

    // Existing builtin:box remains intact and usable.
    let unit_box = build_unit_box_mesh("builtin:box");
    assert_eq!(unit_box.vertex_count, 24);
    assert_eq!(unit_box.index_count, 36);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m2_gltf_bad_input() {
    let dir = temp_test_dir("bad_input");

    let mut valid_bin = Vec::new();
    for p in [[0.0_f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] {
        for c in p {
            push_f32_le(&mut valid_bin, c);
        }
    }
    for idx in [0u16, 1, 2] {
        push_u16_le(&mut valid_bin, idx);
    }
    fs::write(dir.join("valid.bin"), &valid_bin).unwrap();

    let assert_fails_with_source = |name: &str, doc: serde_json::Value, expect_substr: &str| {
        let path = dir.join(name);
        fs::write(&path, serde_json::to_vec_pretty(&doc).unwrap()).unwrap();
        let err = import_gltf_static(&path).unwrap_err();
        assert!(
            err.message.contains(name),
            "error for '{name}' must cite source file, got: {}",
            err.message
        );
        assert!(
            err.message
                .to_ascii_lowercase()
                .contains(&expect_substr.to_ascii_lowercase()),
            "error for '{name}' expected '{expect_substr}', got: {}",
            err.message
        );
        err
    };

    // 1. Truncated external `.bin` buffer.
    fs::write(dir.join("trunc.bin"), &valid_bin[..16]).unwrap();
    assert_fails_with_source(
        "truncated_buffer.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
            "buffers": [{ "uri": "trunc.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        }),
        "truncated buffer",
    );

    // 2. Out-of-range index value (`index = 7` for 3 vertices).
    let mut bad_idx_bin = valid_bin[..36].to_vec();
    for idx in [0u16, 1, 7] {
        push_u16_le(&mut bad_idx_bin, idx);
    }
    fs::write(dir.join("bad_idx.bin"), &bad_idx_bin).unwrap();
    assert_fails_with_source(
        "bad_index.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
            "buffers": [{ "uri": "bad_idx.bin", "byteLength": bad_idx_bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        }),
        "out of bounds",
    );

    // 3. Invalid accessor & material references.
    assert_fails_with_source(
        "bad_accessor_ref.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 99 } }] }],
            "buffers": [{ "uri": "valid.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": []
        }),
        "accessor[99]",
    );

    assert_fails_with_source(
        "bad_material_ref.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "material": 5 }] }],
            "buffers": [{ "uri": "valid.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }]
        }),
        "materials[5]",
    );

    // 4. Invalid byteStride (non-multiple of 4) and byteStride on index bufferView.
    assert_fails_with_source(
        "bad_stride.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "buffers": [{ "uri": "valid.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36, "byteStride": 14 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }]
        }),
        "bytestride",
    );

    assert_fails_with_source(
        "bad_index_stride.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 }, "indices": 1 }] }],
            "buffers": [{ "uri": "valid.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [
                { "buffer": 0, "byteOffset": 0, "byteLength": 36 },
                { "buffer": 0, "byteOffset": 36, "byteLength": 6, "byteStride": 4 }
            ],
            "accessors": [
                { "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" },
                { "bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR" }
            ]
        }),
        "bytestride",
    );

    // 5. Unsupported primitive mode (LINES = 1) & unsupported extension (KHR_draco_mesh_compression).
    assert_fails_with_source(
        "unsupported_mode.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "mode": 1, "attributes": { "POSITION": 0 } }] }],
            "buffers": [{ "uri": "valid.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }]
        }),
        "triangles",
    );

    assert_fails_with_source(
        "unsupported_extension.gltf",
        json!({
            "asset": { "version": "2.0" },
            "extensionsRequired": ["KHR_draco_mesh_compression"],
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "buffers": [{ "uri": "valid.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }]
        }),
        "khr_draco_mesh_compression",
    );

    // 6. Node hierarchy cycle, matrix+TRS conflict, singular zero scale, missing external `.bin`.
    assert_fails_with_source(
        "node_cycle.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [
                { "children": [1] },
                { "children": [0] }
            ]
        }),
        "cycle",
    );

    assert_fails_with_source(
        "matrix_and_trs.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{
                "matrix": [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1],
                "translation": [1.0, 0.0, 0.0],
                "mesh": 0
            }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "buffers": [{ "uri": "valid.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }]
        }),
        "both `matrix` and trs",
    );

    assert_fails_with_source(
        "singular_scale.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "scale": [1.0, 0.0, 1.0], "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "buffers": [{ "uri": "valid.bin", "byteLength": valid_bin.len() }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }]
        }),
        "singular",
    );

    let missing_err = assert_fails_with_source(
        "missing_bin.gltf",
        json!({
            "asset": { "version": "2.0" },
            "scene": 0,
            "scenes": [{ "nodes": [0] }],
            "nodes": [{ "mesh": 0 }],
            "meshes": [{ "primitives": [{ "attributes": { "POSITION": 0 } }] }],
            "buffers": [{ "uri": "does_not_exist.bin", "byteLength": 36 }],
            "bufferViews": [{ "buffer": 0, "byteOffset": 0, "byteLength": 36 }],
            "accessors": [{ "bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3" }]
        }),
        "does_not_exist.bin",
    );
    assert_eq!(missing_err.code, ErrorCode::IoError);

    let _ = fs::remove_dir_all(&dir);
}
