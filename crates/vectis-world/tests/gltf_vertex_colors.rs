use serde_json::json;
use std::{fs, path::Path};
use vectis_world::{
    assets::load_geometry_with_reader, decode_geometry_bytes, encode_geometry_binary,
    import_gltf_static, sha256_hex, AlphaMode, GeometryAsset, MaterialAsset,
};

#[test]
fn white_vertices_keep_archived_vgeo_bytes_and_hash() {
    let g = GeometryAsset::unit_box(&Default::default());
    let bytes = encode_geometry_binary(&g).unwrap();
    // Recorded from a v2 bake of builtin:box, before the in-memory color field existed.
    assert_eq!(
        g.geometry_hash,
        "c104760573063a535cf62468bb1394d7078241a55be981809dbf0af609713b64"
    );
    assert_eq!(
        sha256_hex(&bytes),
        "b5cd27f4614b6ff07d49423f02bc8d91ef31681b898943a0bf6c6a9c15bc9ddc"
    );
    let loaded =
        load_geometry_with_reader(Path::new("."), &g.geometry_hash, |_| Ok(bytes.clone())).unwrap();
    assert_eq!(loaded.asset, g);
    assert_eq!(loaded.decoded_bytes, 24 * 60 + 36 * 4);
    assert!(loaded.asset.vertices.iter().all(|v| v.color == [255; 4]));
    let mut old_json = serde_json::to_value(&g).unwrap();
    old_json["decoded_vertex_bytes"] = json!(24 * 56);
    old_json["decoded_bytes"] = json!(24 * 56 + 36 * 4);
    for v in old_json["vertices"].as_array_mut().unwrap() {
        v.as_object_mut().unwrap().remove("color");
    }
    assert_eq!(
        decode_geometry_bytes(&serde_json::to_vec(&old_json).unwrap(), "old.vgeom").unwrap(),
        g
    );
}

#[test]
fn interleaved_colors_use_linear_rgba_and_validate_components() {
    let dir = std::env::temp_dir().join(format!("vectis_colors_{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tri.gltf");
    let mut bytes = Vec::new();
    for (i, position) in [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        .into_iter()
        .enumerate()
    {
        bytes.extend(position.into_iter().flat_map(f32::to_le_bytes));
        bytes.extend([255, 128, 0, i as u8]);
        bytes.extend(
            [65535u16, 32768, 0, 0]
                .into_iter()
                .flat_map(u16::to_le_bytes),
        );
        bytes.extend(
            [1.0f32, 0.5, 0.0, 0.25]
                .into_iter()
                .flat_map(f32::to_le_bytes),
        );
    }
    let bin = dir.join("tri.bin");
    fs::write(&bin, &bytes).unwrap();
    let import = |offset: u32, component: u32, ty: &str, normalized: bool, count: u32| {
        let doc = json!({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}, "material": 0}]}],
            "materials": [{"alphaMode": "BLEND", "alphaCutoff": 0.8}],
            "buffers": [{"uri": "tri.bin", "byteLength": bytes.len()}],
            "bufferViews": [{"buffer": 0, "byteLength": bytes.len(), "byteStride": 40}],
            "accessors": [
                {"bufferView": 0, "count": 3, "type": "VEC3", "componentType": 5126},
                {"bufferView": 0, "byteOffset": offset, "count": count, "type": ty,
                 "componentType": component, "normalized": normalized}
            ]
        });
        fs::write(&path, serde_json::to_vec(&doc).unwrap()).unwrap();
        import_gltf_static(&path)
    };
    let mut imported = import(12, 5121, "VEC4", true, 3).unwrap();
    for (i, v) in imported.geometry.vertices.iter().enumerate() {
        assert_eq!(v.color, [255, 128, 0, i as u8]);
    }
    let m = &mut imported.materials[0];
    assert_eq!(m.alpha_mode, AlphaMode::Blend);
    assert_eq!(m.alpha_cutoff, 0.5);
    let blend = MaterialAsset::from_imported(m, &[]);
    for mode in [AlphaMode::Opaque, AlphaMode::Mask] {
        m.alpha_mode = mode;
        assert_ne!(
            blend.material_hash,
            MaterialAsset::from_imported(m, &[]).material_hash
        );
    }
    let rgb = import(16, 5123, "VEC3", true, 3).unwrap();
    assert!(rgb
        .geometry
        .vertices
        .iter()
        .all(|v| v.color == [255, 128, 0, 255]));
    let float = import(24, 5126, "VEC4", false, 3).unwrap();
    assert!(float
        .geometry
        .vertices
        .iter()
        .all(|v| v.color == [255, 128, 0, 64]));
    assert!(import(12, 5121, "VEC4", false, 3).is_err());
    assert!(import(12, 5121, "VEC4", true, 2).is_err());
    assert!(import(12, 5121, "VEC2", true, 3).is_err());
    assert!(import(24, 5126, "VEC4", true, 3).is_err());
    let mut bad_bytes = bytes.clone();
    bad_bytes[24..28].copy_from_slice(&f32::NAN.to_le_bytes());
    fs::write(&bin, bad_bytes).unwrap();
    assert!(import(24, 5126, "VEC4", false, 3).is_err());
    fs::remove_dir_all(&dir).unwrap();
}
