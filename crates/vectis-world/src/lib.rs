//! Layered KDL world parsing, validation, field provenance indexing,
//! `.vchunk` static instance tables, and deterministic logic hashing.

pub mod assets;
pub mod format;
pub mod gltf_import;
pub mod kdl_parse;
pub mod residency;
pub mod stream_index;

pub use assets::{
    asset_catalog_path, classify_world_asset, compute_bake_format_versions_hash,
    compute_geometry_hash, compute_import_config_hash, compute_material_hash, compute_texture_hash,
    home_chunk_for_aabb, load_and_validate_geometry_asset, load_and_validate_material_asset,
    load_and_validate_texture_asset, load_asset_catalog, shared_geometry_path,
    shared_material_path, shared_texture_meta_path, shared_texture_pixels_path,
    transform_local_bounds_to_world, ArtifactRefEntry, AssetBindingRecord, AssetCatalogManifest,
    GeometryAsset, GeometrySubmesh, LoadedCatalogAsset, LoadedGeometryAsset, LoadedTextureAsset,
    MaterialAsset, MaterialTextureBinding, SharedAssetCache, SharedAssetCacheStats,
    TextureArtifactRefEntry, TextureAsset, WorldAssetKind, ASSET_CATALOG_FORMAT_VERSION,
    GEOMETRY_ARTIFACT_VERSION, MATERIAL_ARTIFACT_VERSION, TEXTURE_ARTIFACT_VERSION,
    UNIT_BOX_LOCAL_BOUNDS,
};
pub use format::{
    chunk_key, compute_logic_hash, load_baked_chunk, load_provenance_index, load_world_manifest,
    BakedChunk, ChunkStaticInstance, CrossChunkRef, DependencyEntry, DeterministicRng,
    LatestRevisionPointer, ProvenanceIndex, SharedMeshAsset, WorldManifest, CHUNK_FORMAT_VERSION,
};
pub use gltf_import::{
    decode_png_bytes_rgba8, decode_png_rgba8, import_gltf_static, import_gltf_static_with_settings,
    AlphaMode, ColorSpace, DecodedPng, GltfImportSettings, GltfVertex, ImportedGltfAsset,
    ImportedGltfDependency, ImportedGltfGeometry, ImportedGltfMaterial, ImportedGltfTexture,
    ImportedMaterialTextureRef, ImportedPrimitive, TextureMagFilter, TextureMinFilter,
    TexturePixelFormat, TextureSamplerDesc, TextureWrap, GLTF_IMPORTER_VERSION,
    GLTF_VERTEX_STRIDE_BYTES,
};
pub use kdl_parse::{
    load_and_merge_world, load_and_merge_world_with_assets, sha256_hex, validate_world,
    validate_world_with_settings, validation_report_to_error, LineIndex, MergedEntity, MergedWorld,
    MergedWorldGlobals, ResolvedWorldAsset, SourceFileDigest, WORLD_GLOBAL_KEY,
    WORLD_SCHEMA_VERSION,
};
pub use residency::{
    compute_shared_mesh_bytes, compute_shared_mesh_hash, load_and_validate_shared_mesh,
    shared_mesh_path, validate_baked_chunk_header, ChunkAcquireReport, ChunkReleaseReport,
    ChunkResidencyKey, MeshByteUsage, MeshResidencyStats, ResidentMeshInfo, SharedMeshResidency,
    SHARED_MESH_HASH_DOMAIN, SHARED_MESH_INDEX_STRIDE_BYTES, SHARED_MESH_VERTEX_STRIDE_BYTES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use vectis_math::ChunkCoord;

    fn temp_world_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("vectis_world_test_{}_{}", std::process::id(), tag));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("layers")).unwrap();
        dir
    }

    #[test]
    fn layer_override_preserves_untouched_field_provenance_and_undo_restores() {
        let dir = temp_world_dir("override_undo");
        let world_file = dir.join("world.vworld");
        let base_file = dir.join("layers/base_city.vlayer");
        let ov_file = dir.join("layers/props_override.vlayer");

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
    layer "base_city" path="layers/base_city.vlayer"
    layer "props_override" path="layers/props_override.vlayer"
}
"#,
        )
        .unwrap();

        fs::write(
            &base_file,
            r#"
schema_version 1
entity "building_a" {
    asset "builtin:box"
    position x=252.0 y=6.0 z=128.0
    half_extents x=1.0 y=6.0 z=1.0
    color r=0.91 g=0.36 b=0.16
}
"#,
        )
        .unwrap();

        fs::write(
            &ov_file,
            r#"
schema_version 1
override "building_a" {
    position x=260.0
}
"#,
        )
        .unwrap();

        let merged = load_and_merge_world(&world_file).expect("valid world with override");
        let a = merged.entities.get("building_a").unwrap();
        assert_eq!(a.position.x, 260.0);
        assert_eq!(a.position.z, 128.0);
        assert_eq!(a.home_chunk, ChunkCoord::new(1, 0));

        let px_loc = merged
            .provenance
            .get(&("building_a".to_string(), "position.x".to_string()))
            .unwrap();
        let pz_loc = merged
            .provenance
            .get(&("building_a".to_string(), "position.z".to_string()))
            .unwrap();
        assert_eq!(px_loc.layer, "props_override");
        assert_eq!(pz_loc.layer, "base_city");
        assert!(px_loc.start_line >= 3);

        // Undo override -> restores base position & provenance
        fs::write(&ov_file, "schema_version 1\n").unwrap();
        let restored = load_and_merge_world(&world_file).expect("valid restored world");
        let a2 = restored.entities.get("building_a").unwrap();
        assert_eq!(a2.position.x, 252.0);
        assert_eq!(a2.home_chunk, ChunkCoord::new(0, 0));
        let px_loc2 = restored
            .provenance
            .get(&("building_a".to_string(), "position.x".to_string()))
            .unwrap();
        assert_eq!(px_loc2.layer, "base_city");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_catches_duplicate_unknown_type_error_and_override_after_remove() {
        let dir = temp_world_dir("validation_errors");
        let world_file = dir.join("world.vworld");
        let base_file = dir.join("layers/base.vlayer");
        let ov_file = dir.join("layers/override.vlayer");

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
            &base_file,
            r#"
schema_version 1
entity "a" {
    asset "builtin:box"
    position x=1.0 y=1.0 z=1.0
    half_extents x=1.0 y=1.0 z=1.0
}
entity "a" {
    asset "builtin:box"
    position x=2.0 y=1.0 z=1.0
    half_extents x=1.0 y=1.0 z=1.0
}
"#,
        )
        .unwrap();

        fs::write(
            &ov_file,
            r#"
schema_version 1
override "ghost" {
    position x="bad"
}
remove "a"
override "a" {
    position x=5.0
}
"#,
        )
        .unwrap();

        let report = validate_world(&world_file);
        assert!(!report.valid);
        let codes: Vec<&str> = report.issues.iter().map(|i| i.code.as_str()).collect();
        assert!(codes.contains(&"DUPLICATE_ENTITY_ID"), "got: {codes:?}");
        assert!(codes.contains(&"UNKNOWN_ENTITY_ID"), "got: {codes:?}");
        assert!(codes.contains(&"OVERRIDE_REMOVED_ENTITY"), "got: {codes:?}");
        assert!(report.issues.iter().all(|i| i.location.is_some()));

        let _ = fs::remove_dir_all(&dir);
    }
}
