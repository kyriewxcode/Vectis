//! Layered KDL world parsing, validation, field provenance indexing,
//! `.vchunk` static instance tables, and deterministic logic hashing.

pub mod assets;
pub mod format;
pub mod gltf_import;
mod kdl_lights;
pub mod kdl_parse;
mod kdl_physics;
pub mod residency;
pub mod stream_index;

pub use assets::{
    asset_catalog_path, build_submesh_material_sources, classify_world_asset,
    compute_bake_format_versions_hash, compute_geometry_hash, compute_import_config_hash,
    compute_material_hash, compute_texture_hash, decode_geometry_bytes, encode_geometry_binary,
    home_chunk_for_aabb, load_and_validate_geometry_asset, load_and_validate_material_asset,
    load_and_validate_texture_asset, load_asset_catalog, shared_geometry_path,
    shared_material_path, shared_texture_meta_path, shared_texture_pixels_path,
    texture_slot_channel_roles, transform_local_bounds_to_world,
    transform_local_bounds_to_world_rotated, ArtifactRefEntry, AssetBindingRecord,
    AssetCatalogManifest, GeometryAsset, GeometrySubmesh, LoadedCatalogAsset, LoadedGeometryAsset,
    LoadedTextureAsset, MaterialAsset, MaterialHashParams, MaterialTextureBinding,
    SharedAssetCache, SharedAssetCacheStats, SubmeshMaterialSourceInfo, TextureArtifactRefEntry,
    TextureAsset, TextureSlotSourceInfo, WorldAssetKind, ASSET_CATALOG_FORMAT_VERSION,
    GEOMETRY_ARTIFACT_VERSION, GEOMETRY_BINARY_MAGIC, MATERIAL_ARTIFACT_VERSION,
    TEXTURE_ARTIFACT_VERSION, UNIT_BOX_LOCAL_BOUNDS,
};
pub use format::{
    chunk_key, compute_logic_hash, compute_logic_hash_v2, compute_logic_hash_v3, load_baked_chunk,
    load_provenance_index, load_world_manifest, BakedChunk, ChunkStaticInstance, CrossChunkRef,
    DependencyEntry, DeterministicRng, LatestRevisionPointer, ProvenanceIndex, SharedMeshAsset,
    WorldManifest, CHUNK_FORMAT_VERSION,
};
pub use gltf_import::{
    decode_png_bytes_rgba8, decode_png_rgba8, import_gltf_mesh_local, import_gltf_static,
    import_gltf_static_with_settings, AlphaMode, ColorSpace, DecodedPng, GltfImportSettings,
    GltfVertex, ImportedGltfAsset, ImportedGltfDependency, ImportedGltfGeometry,
    ImportedGltfMaterial, ImportedGltfTexture, ImportedMaterialTextureRef, ImportedPrimitive,
    ParsedGltfFile, TextureMagFilter, TextureMinFilter, TexturePixelFormat, TextureSamplerDesc,
    TextureWrap, GLTF_IMPORTER_VERSION, GLTF_VERTEX_STRIDE_BYTES,
};
pub use kdl_parse::{
    load_and_merge_world, load_and_merge_world_with_assets, parse_and_merge_kdl_world, sha256_hex,
    validate_world, validate_world_with_settings, validation_report_to_error, LineIndex,
    MergedEntity, MergedWorld, MergedWorldGlobals, ResolvedWorldAsset, SourceFileDigest,
    WORLD_GLOBAL_KEY, WORLD_SCHEMA_VERSION,
};
pub use residency::{
    compute_shared_mesh_bytes, compute_shared_mesh_hash, decode_shared_mesh_bytes,
    encode_shared_mesh_binary, load_and_validate_shared_mesh, shared_mesh_path,
    validate_baked_chunk_header, ChunkAcquireReport, ChunkReleaseReport, ChunkResidencyKey,
    MeshByteUsage, MeshResidencyStats, ResidentMeshInfo, SharedMeshResidency,
    SHARED_MESH_BINARY_MAGIC, SHARED_MESH_BINARY_VERSION, SHARED_MESH_HASH_DOMAIN,
    SHARED_MESH_INDEX_STRIDE_BYTES, SHARED_MESH_VERTEX_STRIDE_BYTES,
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

    #[test]
    fn m12_physics_box_sample_validates_with_exact_geometry_and_provenance() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let world_file = manifest_dir.join("../../examples/physics_box/world.vworld");
        let report = validate_world(&world_file);
        assert!(
            report.valid,
            "examples/physics_box/world.vworld must validate cleanly: {:?}",
            report.issues
        );
        assert_eq!(report.entity_count, 2);
        assert_eq!(report.chunk_count, 1);

        let merged = load_and_merge_world(&world_file).expect("load physics_box world");
        let world_phys = merged
            .globals
            .physics
            .as_ref()
            .expect("world physics defaults");
        assert!(!world_phys.enabled, "physics must be OFF by default");
        assert_eq!(world_phys.fixed_dt_hz, 60);
        assert_eq!(world_phys.gravity, [0.0, -9.81, 0.0]);

        let floor = merged.entities.get("static_floor").expect("static_floor");
        assert_eq!(floor.home_chunk, ChunkCoord::new(0, 0));
        assert_eq!(floor.intersected_chunks, vec![ChunkCoord::new(0, 0)]);
        assert!(
            (floor.aabb.max.y - 0.0).abs() < 1e-12,
            "floor top must be y=0.0"
        );
        assert!((floor.aabb.min.y - (-1.0)).abs() < 1e-12);
        let floor_phys = floor.physics.as_ref().expect("floor physics");
        assert_eq!(
            floor_phys.body_kind,
            vectis_protocol::PhysicsBodyKind::Static
        );
        assert_eq!(floor_phys.restitution, 0.0);

        let box_e = merged.entities.get("falling_box").expect("falling_box");
        assert_eq!(box_e.home_chunk, ChunkCoord::new(0, 0));
        assert_eq!(box_e.intersected_chunks, vec![ChunkCoord::new(0, 0)]);
        assert!(
            (box_e.aabb.min.y - 2.0).abs() < 1e-12,
            "box bottom must start 2.0 m above floor"
        );
        assert!((box_e.aabb.max.y - 3.0).abs() < 1e-12);
        let box_phys = box_e.physics.as_ref().expect("box physics");
        assert_eq!(
            box_phys.body_kind,
            vectis_protocol::PhysicsBodyKind::Dynamic
        );
        assert_eq!(box_phys.mass, Some(10.0));
        assert_eq!(box_phys.restitution, 0.0);
        assert!(box_phys.lock_rotation);

        // Initial authored params and source provenance are independently preserved.
        let init = box_e.to_initial_params();
        assert_eq!(init.position, vectis_math::DVec3::new(32.0, 2.5, 32.0));
        assert_eq!(init.physics.as_ref().unwrap().mass, Some(10.0));
        for field in [
            "position.y",
            "physics.body",
            "physics.mass",
            "physics.restitution",
            "physics.lock_rotation",
            "physics.collider",
        ] {
            let loc = merged
                .provenance
                .get(&("falling_box".to_string(), field.to_string()))
                .unwrap_or_else(|| panic!("missing provenance for falling_box.{field}"));
            assert_eq!(loc.layer, "base_physics");
            assert!(loc.start_line > 0);
        }
    }

    #[test]
    fn rotation_physics_and_suspension_override_preserve_untouched_provenance() {
        let dir = temp_world_dir("rot_phys_override");
        let world_file = dir.join("world.vworld");
        let base_file = dir.join("layers/base.vlayer");
        let ov_file = dir.join("layers/override.vlayer");

        fs::write(
            &world_file,
            r#"
schema_version 1
chunk_size 256.0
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
entity "car_chassis" {
    asset "builtin:box"
    position x=20.0 y=1.0 z=20.0
    half_extents x=1.0 y=0.5 z=2.0
    rotation pitch=0.0 yaw=45.0 roll=0.0
    physics {
        body "dynamic"
        collider "box" x=1.0 y=0.5 z=2.0
        mass 1200.0
        restitution 0.05
        friction 0.8
        lock_rotation #false
        suspension {
            rest_length 0.35
            stiffness 28000.0
            damping 3500.0
        }
    }
}
"#,
        )
        .unwrap();

        fs::write(
            &ov_file,
            r#"
schema_version 1
override "car_chassis" {
    rotation yaw=90.0
    physics {
        suspension {
            stiffness 18000.0
        }
    }
}
"#,
        )
        .unwrap();

        let merged = load_and_merge_world(&world_file).expect("valid rotated physics world");
        let car = merged.entities.get("car_chassis").unwrap();
        // 90 deg yaw swaps X (1.0) and Z (2.0) world AABB half-extents!
        assert!((car.aabb.half_extents().x - 2.0).abs() < 1e-12);
        assert!((car.aabb.half_extents().y - 0.5).abs() < 1e-12);
        assert!((car.aabb.half_extents().z - 1.0).abs() < 1e-12);
        assert_eq!(car.rotation_euler_deg, Some([0.0, 90.0, 0.0]));

        let susp = car.physics.as_ref().unwrap().suspension.as_ref().unwrap();
        assert_eq!(susp.stiffness, 18_000.0);
        assert_eq!(susp.damping, 3_500.0);
        assert_eq!(car.physics.as_ref().unwrap().mass, Some(1200.0));

        // Overridden fields point to override layer; untouched fields still point to base layer.
        assert_eq!(
            merged.provenance[&("car_chassis".into(), "rotation.yaw".into())].layer,
            "override"
        );
        assert_eq!(
            merged.provenance[&("car_chassis".into(), "rotation.pitch".into())].layer,
            "base"
        );
        assert_eq!(
            merged.provenance[&("car_chassis".into(), "physics.suspension.stiffness".into())].layer,
            "override"
        );
        assert_eq!(
            merged.provenance[&("car_chassis".into(), "physics.suspension.damping".into())].layer,
            "base"
        );
        assert_eq!(
            merged.provenance[&("car_chassis".into(), "physics.mass".into())].layer,
            "base"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn validation_catches_invalid_rotation_and_physics_params() {
        let dir = temp_world_dir("invalid_rot_phys");
        let world_file = dir.join("world.vworld");
        let base_file = dir.join("layers/base.vlayer");

        fs::write(
            &world_file,
            r#"
schema_version 1
layers {
    layer "base" path="layers/base.vlayer"
}
"#,
        )
        .unwrap();

        fs::write(
            &base_file,
            r#"
schema_version 1
entity "bad_mix" {
    asset "builtin:box"
    position x=0.0 y=1.0 z=0.0
    half_extents x=1.0 y=1.0 z=1.0
    rotation yaw=45.0 qw=1.0
    physics {
        body "dynamic"
        mass -5.0
        restitution 1.5
    }
}
entity "zero_quat" {
    asset "builtin:box"
    position x=5.0 y=1.0 z=0.0
    half_extents x=1.0 y=1.0 z=1.0
    rotation qx=0.0 qy=0.0 qz=0.0 qw=0.0
}
"#,
        )
        .unwrap();

        let report = validate_world(&world_file);
        assert!(!report.valid);
        let codes: Vec<&str> = report.issues.iter().map(|i| i.code.as_str()).collect();
        assert!(codes.contains(&"INVALID_ROTATION"), "got: {codes:?}");
        assert!(codes.contains(&"FIELD_TYPE_ERROR"), "got: {codes:?}");
        assert!(report.issues.iter().all(|i| i.location.is_some()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn compute_logic_hash_v2_preserves_v1_when_disabled_and_identity() {
        use std::collections::BTreeMap;
        use vectis_math::{Aabb64, DVec3, Quat};
        use vectis_protocol::{
            PhysicsBackendKind, PhysicsBodyKind, PhysicsBodyState, PhysicsConfig,
            SnapshotEntityRecord,
        };

        let pos = DVec3::new(32.0, 2.5, 32.0);
        let ext = DVec3::new(0.5, 0.5, 0.5);
        let entity = SnapshotEntityRecord {
            entity_id: "falling_box".to_string(),
            home_chunk: ChunkCoord::new(0, 0),
            intersected_chunks: vec![ChunkCoord::new(0, 0)],
            asset: "builtin:box".to_string(),
            mesh_hash: "box".to_string(),
            position: pos,
            half_extents: ext,
            color: [0.9, 0.4, 0.2],
            aabb: Aabb64::from_center_half_extents(pos, ext),
        };
        let chunks = [ChunkCoord::new(0, 0)];
        let v1 = compute_logic_hash(
            0,
            123,
            256.0,
            [35.0, 55.0],
            &chunks,
            std::slice::from_ref(&entity),
        );

        // Physics off + empty rotations -> bit-for-bit identical to V1.
        let v2_compat = compute_logic_hash_v2(
            0,
            123,
            256.0,
            [35.0, 55.0],
            &chunks,
            std::slice::from_ref(&entity),
            &BTreeMap::new(),
            &PhysicsConfig::default(),
            &BTreeMap::new(),
            &[],
        );
        assert_eq!(v2_compat, v1);

        // Non-identity rotation switches to V2 and canonicalizes q vs -q identically.
        let q = Quat::from_euler_deg(0.0, 45.0, 0.0);
        let mut rots_pos = BTreeMap::new();
        rots_pos.insert("falling_box".to_string(), q.to_xyzw());
        let mut rots_neg = BTreeMap::new();
        rots_neg.insert("falling_box".to_string(), [-q.x, -q.y, -q.z, -q.w]);

        let h_pos = compute_logic_hash_v2(
            0,
            123,
            256.0,
            [35.0, 55.0],
            &chunks,
            std::slice::from_ref(&entity),
            &rots_pos,
            &PhysicsConfig::default(),
            &BTreeMap::new(),
            &[],
        );
        let h_neg = compute_logic_hash_v2(
            0,
            123,
            256.0,
            [35.0, 55.0],
            &chunks,
            std::slice::from_ref(&entity),
            &rots_neg,
            &PhysicsConfig::default(),
            &BTreeMap::new(),
            &[],
        );
        assert_ne!(h_pos, v1);
        assert_eq!(h_pos, h_neg, "q and -q must hash identically");

        // Enabling physics / changing velocity changes V2 hash.
        let phys_cfg = PhysicsConfig {
            enabled: true,
            backend: PhysicsBackendKind::Jolt,
            ..Default::default()
        };
        let mut states_a = BTreeMap::new();
        states_a.insert(
            "falling_box".to_string(),
            PhysicsBodyState {
                body_kind: PhysicsBodyKind::Dynamic,
                linear_velocity: DVec3::new(0.0, -1.0, 0.0),
                ..Default::default()
            },
        );
        let mut states_b = states_a.clone();
        states_b.get_mut("falling_box").unwrap().linear_velocity.y = -2.0;

        let ha = compute_logic_hash_v2(
            1,
            123,
            256.0,
            [35.0, 55.0],
            &chunks,
            std::slice::from_ref(&entity),
            &BTreeMap::new(),
            &phys_cfg,
            &states_a,
            &[],
        );
        let hb = compute_logic_hash_v2(
            1,
            123,
            256.0,
            [35.0, 55.0],
            &chunks,
            std::slice::from_ref(&entity),
            &BTreeMap::new(),
            &phys_cfg,
            &states_b,
            &[],
        );
        assert_ne!(ha, hb);
    }
}
