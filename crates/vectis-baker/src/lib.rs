//! Incremental and full world baker producing content-addressed shared meshes,
//! immutable `.vchunk` static instance tables, provenance indices, and atomically
//! published `WorldManifest` revisions.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use sha2::{Digest, Sha256};
use vectis_math::ChunkCoord;
use vectis_protocol::{ErrorCode, ProtocolError, WorldBuildReport, WorldBuildRequest};
use vectis_world::{
    chunk_key, load_and_merge_world, load_world_manifest, sha256_hex, validation_report_to_error,
    BakedChunk, ChunkStaticInstance, CrossChunkRef, DependencyEntry, LatestRevisionPointer,
    MergedWorld, ProvenanceIndex, SharedMeshAsset, WorldManifest, CHUNK_FORMAT_VERSION,
};

/// Build the canonical unit box mesh `[-1, 1]^3` (scaled per instance by `half_extents`)
/// with outward face normals for simple directional shading.
pub fn build_unit_box_mesh(asset_id: &str) -> SharedMeshAsset {
    #[rustfmt::skip]
    let vertices: Vec<[f32; 6]> = vec![
        // +Y (top roof)
        [-1.0,  1.0, -1.0,  0.0,  1.0,  0.0],
        [ 1.0,  1.0, -1.0,  0.0,  1.0,  0.0],
        [ 1.0,  1.0,  1.0,  0.0,  1.0,  0.0],
        [-1.0,  1.0,  1.0,  0.0,  1.0,  0.0],
        // -Y (bottom)
        [-1.0, -1.0,  1.0,  0.0, -1.0,  0.0],
        [ 1.0, -1.0,  1.0,  0.0, -1.0,  0.0],
        [ 1.0, -1.0, -1.0,  0.0, -1.0,  0.0],
        [-1.0, -1.0, -1.0,  0.0, -1.0,  0.0],
        // +X
        [ 1.0, -1.0, -1.0,  1.0,  0.0,  0.0],
        [ 1.0, -1.0,  1.0,  1.0,  0.0,  0.0],
        [ 1.0,  1.0,  1.0,  1.0,  0.0,  0.0],
        [ 1.0,  1.0, -1.0,  1.0,  0.0,  0.0],
        // -X
        [-1.0, -1.0,  1.0, -1.0,  0.0,  0.0],
        [-1.0, -1.0, -1.0, -1.0,  0.0,  0.0],
        [-1.0,  1.0, -1.0, -1.0,  0.0,  0.0],
        [-1.0,  1.0,  1.0, -1.0,  0.0,  0.0],
        // +Z
        [-1.0, -1.0,  1.0,  0.0,  0.0,  1.0],
        [ 1.0, -1.0,  1.0,  0.0,  0.0,  1.0],
        [ 1.0,  1.0,  1.0,  0.0,  0.0,  1.0],
        [-1.0,  1.0,  1.0,  0.0,  0.0,  1.0],
        // -Z
        [ 1.0, -1.0, -1.0,  0.0,  0.0, -1.0],
        [-1.0, -1.0, -1.0,  0.0,  0.0, -1.0],
        [-1.0,  1.0, -1.0,  0.0,  0.0, -1.0],
        [ 1.0,  1.0, -1.0,  0.0,  0.0, -1.0],
    ];

    let mut indices = Vec::with_capacity(36);
    for face in 0..6u32 {
        let base = face * 4;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_UNIT_BOX_MESH_V1");
    for v in &vertices {
        for c in v {
            hasher.update(c.to_bits().to_le_bytes());
        }
    }
    for i in &indices {
        hasher.update(i.to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut mesh_hash = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut mesh_hash, "{b:02x}");
    }

    SharedMeshAsset {
        mesh_hash,
        asset_id: asset_id.to_string(),
        vertex_count: vertices.len() as u32,
        index_count: indices.len() as u32,
        vertices,
        indices,
    }
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), ProtocolError> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            ProtocolError::new(
                ErrorCode::IoError,
                format!("create dir {} failed: {e}", parent.display()),
            )
        })?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("write temp file {} failed: {e}", tmp.display()),
        )
    })?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        ProtocolError::new(
            ErrorCode::IoError,
            format!("atomic publish {} failed: {e}", path.display()),
        )
    })
}

fn compute_world_revision(
    merged: &MergedWorld,
    dependencies: &[DependencyEntry],
    chunk_hashes: &BTreeMap<String, String>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_WORLD_REVISION_V1");
    hasher.update(CHUNK_FORMAT_VERSION.to_le_bytes());
    hasher.update(merged.globals.chunk_size.to_bits().to_le_bytes());
    hasher.update(merged.globals.sun_angle_deg[0].to_bits().to_le_bytes());
    hasher.update(merged.globals.sun_angle_deg[1].to_bits().to_le_bytes());
    for dep in dependencies {
        hasher.update(dep.kind.as_bytes());
        hasher.update(dep.name.as_bytes());
        hasher.update(dep.sha256.as_bytes());
    }
    for (ck, ch) in chunk_hashes {
        hasher.update(ck.as_bytes());
        hasher.update(ch.as_bytes());
    }
    let digest = hasher.finalize();
    let mut short_hex = String::with_capacity(20);
    short_hex.push_str("rev-");
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut short_hex, "{b:02x}");
    }
    short_hex
}

/// Incrementally or fully bake a KDL `.vworld` + `.vlayer` project into content-addressed
/// shared meshes, immutable `.vchunk` files, provenance index, and atomically published
/// `WorldManifest`.
///
/// Editing only `.vworld`/`.vlayer` never triggers Rust compilation (`rust_rebuilt = false`).
/// On validation or I/O failure, the previously published `latest_revision.json` remains intact.
pub fn build_world(req: &WorldBuildRequest) -> Result<WorldBuildReport, ProtocolError> {
    let start = Instant::now();

    // 1. Validate & merge KDL world strictly before touching any published outputs.
    let merged = load_and_merge_world(&req.world_file)
        .map_err(|report| validation_report_to_error(&report))?;

    // 2. Load previous published manifest (if present) to compute incremental chunk diffs.
    let prev_manifest = load_world_manifest(&req.build_dir, None).ok();
    let previous_revision = prev_manifest.as_ref().map(|m| m.world_revision.clone());
    let incremental = !req.full_rebake && prev_manifest.is_some();

    // 3. Build / reuse content-addressed shared mesh assets.
    let shared_mesh_dir = req.build_dir.join("shared").join("meshes");
    fs::create_dir_all(&shared_mesh_dir).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("create shared mesh dir failed: {e}"),
        )
    })?;

    let mut shared_meshes = BTreeMap::new();
    let mut shared_meshes_reused = 0usize;
    let mut shared_meshes_written = 0usize;

    let unique_assets: BTreeSet<String> =
        merged.entities.values().map(|e| e.asset.clone()).collect();

    for asset_id in unique_assets {
        // M1 uses builtin box geometry (or asset-backed box proxy); M2 adds full glTF 2.0 mesh parsing.
        let mesh = build_unit_box_mesh(&asset_id);
        let mesh_path = shared_mesh_dir.join(format!("{}.vmesh", mesh.mesh_hash));
        if mesh_path.is_file() && !req.full_rebake {
            shared_meshes_reused += 1;
        } else {
            let bytes = serde_json::to_vec_pretty(&mesh).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!("serialize shared mesh failed: {e}"),
                )
            })?;
            write_atomic_bytes(&mesh_path, &bytes)?;
            shared_meshes_written += 1;
        }
        shared_meshes.insert(asset_id, mesh.mesh_hash);
    }

    // 4. Partition merged entities into per-chunk static instance tables + cross-chunk refs.
    let mut chunk_map: BTreeMap<ChunkCoord, BakedChunk> = BTreeMap::new();
    let mut entity_chunk_index: BTreeMap<String, ChunkCoord> = BTreeMap::new();

    for entity in merged.entities.values() {
        let mesh_hash = shared_meshes.get(&entity.asset).cloned().ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::BakeFailed,
                format!("missing baked mesh hash for asset '{}'", entity.asset),
            )
        })?;

        let chunk_origin = entity.home_chunk.origin(merged.globals.chunk_size);
        let local_pos = (entity.position - chunk_origin).to_f32_array();

        let inst = ChunkStaticInstance {
            entity_id: entity.entity_id.clone(),
            home_chunk: entity.home_chunk,
            intersected_chunks: entity.intersected_chunks.clone(),
            asset: entity.asset.clone(),
            mesh_hash,
            local_position: local_pos,
            world_position: entity.position,
            half_extents: entity.half_extents,
            color: entity.color,
            aabb: entity.aabb,
        };

        entity_chunk_index.insert(entity.entity_id.clone(), entity.home_chunk);

        chunk_map
            .entry(entity.home_chunk)
            .or_insert_with(|| BakedChunk {
                format_version: CHUNK_FORMAT_VERSION,
                chunk: entity.home_chunk,
                chunk_size: merged.globals.chunk_size,
                instances: Vec::new(),
                external_refs: Vec::new(),
            })
            .instances
            .push(inst);

        for &ic in &entity.intersected_chunks {
            if ic != entity.home_chunk {
                chunk_map
                    .entry(ic)
                    .or_insert_with(|| BakedChunk {
                        format_version: CHUNK_FORMAT_VERSION,
                        chunk: ic,
                        chunk_size: merged.globals.chunk_size,
                        instances: Vec::new(),
                        external_refs: Vec::new(),
                    })
                    .external_refs
                    .push(CrossChunkRef {
                        entity_id: entity.entity_id.clone(),
                        primary_chunk: entity.home_chunk,
                    });
            }
        }
    }

    // Sort instances & external_refs deterministically inside every chunk.
    for baked in chunk_map.values_mut() {
        baked
            .instances
            .sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
        baked
            .external_refs
            .sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
    }

    // 5. Write content-addressed immutable `.vchunk` files and compute affected chunk union.
    let chunks_dir = req.build_dir.join("chunks");
    fs::create_dir_all(&chunks_dir).map_err(|e| {
        ProtocolError::new(ErrorCode::IoError, format!("create chunks dir failed: {e}"))
    })?;

    let mut chunk_files: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut chunk_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut updated_chunks_set: BTreeSet<ChunkCoord> = BTreeSet::new();

    for (&coord, baked) in &chunk_map {
        let bytes = serde_json::to_vec_pretty(baked).map_err(|e| {
            ProtocolError::new(
                ErrorCode::BakeFailed,
                format!("serialize chunk {coord} failed: {e}"),
            )
        })?;
        let hash = sha256_hex(&bytes);
        let short_hash = &hash[..16];
        let rel_path = PathBuf::from("chunks")
            .join(format!("chunk_{}_{}_{short_hash}.vchunk", coord.x, coord.z));
        let full_path = req.build_dir.join(&rel_path);

        let key = chunk_key(coord);
        let unchanged_from_prev = prev_manifest
            .as_ref()
            .and_then(|pm| pm.chunk_files.get(&key))
            .is_some_and(|prev_rel| prev_rel == &rel_path && full_path.is_file());

        if req.full_rebake || !unchanged_from_prev {
            write_atomic_bytes(&full_path, &bytes)?;
            updated_chunks_set.insert(coord);
        }

        chunk_files.insert(key.clone(), rel_path);
        chunk_hashes.insert(key, hash);
    }

    // Any chunk that existed in previous revision but is now empty/removed is part of
    // the affected chunk union so callers can see both old and new chunks were updated.
    if let Some(ref pm) = prev_manifest {
        for &old_chunk in &pm.chunks {
            if !chunk_map.contains_key(&old_chunk) {
                updated_chunks_set.insert(old_chunk);
            }
        }
    }

    // 6. Assemble dependency manifest, provenance index, and versioned WorldManifest.
    let mut dependencies: Vec<DependencyEntry> = merged
        .source_files
        .iter()
        .map(|sf| DependencyEntry {
            kind: if sf.layer_name == "world" {
                "world".to_string()
            } else {
                "layer".to_string()
            },
            name: sf.layer_name.clone(),
            path: sf.path.clone(),
            sha256: sf.sha256.clone(),
        })
        .collect();
    for (asset_id, mhash) in &shared_meshes {
        dependencies.push(DependencyEntry {
            kind: "shared_mesh".to_string(),
            name: asset_id.clone(),
            path: PathBuf::from("shared")
                .join("meshes")
                .join(format!("{mhash}.vmesh")),
            sha256: mhash.clone(),
        });
    }
    dependencies.sort_by(|a, b| (&a.kind, &a.name).cmp(&(&b.kind, &b.name)));

    let world_revision = compute_world_revision(&merged, &dependencies, &chunk_hashes);
    let rev_dir = req.build_dir.join("revisions").join(&world_revision);
    let prov_rel = PathBuf::from("revisions")
        .join(&world_revision)
        .join("provenance.json");
    let manifest_path = rev_dir.join("manifest.json");
    let prov_path = rev_dir.join("provenance.json");

    let mut prov_entries: BTreeMap<String, BTreeMap<String, vectis_protocol::SourceLocation>> =
        BTreeMap::new();
    for ((entity_or_global, field_path), loc) in &merged.provenance {
        prov_entries
            .entry(entity_or_global.clone())
            .or_default()
            .insert(field_path.clone(), loc.clone());
    }
    let prov_index = ProvenanceIndex {
        world_revision: world_revision.clone(),
        entries: prov_entries,
    };

    let chunks_sorted: Vec<ChunkCoord> = chunk_map.keys().copied().collect();
    let manifest = WorldManifest {
        format_version: CHUNK_FORMAT_VERSION,
        world_revision: world_revision.clone(),
        world_file: req.world_file.clone(),
        chunk_size: merged.globals.chunk_size,
        units: merged.globals.units.clone(),
        sun_angle_deg: merged.globals.sun_angle_deg,
        layer_order: merged.layer_order.clone(),
        chunks: chunks_sorted.clone(),
        chunk_files,
        entity_chunk_index,
        shared_meshes,
        dependencies,
        provenance_file: prov_rel,
    };

    // 7. Write provenance + manifest, then atomically flip `latest_revision.json`.
    let prov_bytes = serde_json::to_vec_pretty(&prov_index).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize provenance index failed: {e}"),
        )
    })?;
    write_atomic_bytes(&prov_path, &prov_bytes)?;

    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize world manifest failed: {e}"),
        )
    })?;
    write_atomic_bytes(&manifest_path, &manifest_bytes)?;

    let latest_ptr = LatestRevisionPointer {
        world_revision: world_revision.clone(),
    };
    let latest_bytes = serde_json::to_vec_pretty(&latest_ptr).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize latest_revision pointer failed: {e}"),
        )
    })?;
    write_atomic_bytes(&req.build_dir.join("latest_revision.json"), &latest_bytes)?;

    Ok(WorldBuildReport {
        world_revision,
        previous_revision,
        build_dir: req.build_dir.clone(),
        incremental,
        rust_rebuilt: false,
        shaders_recompiled: req.compile_shaders,
        updated_chunks: updated_chunks_set.into_iter().collect(),
        total_chunks: chunks_sorted.len(),
        total_entities: merged.entities.len(),
        shared_meshes_reused,
        shared_meshes_written,
        bake_ms: start.elapsed().as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vectis_world::load_baked_chunk;

    #[test]
    fn incremental_cross_chunk_move_matches_full_rebake_and_preserves_prev_on_error() {
        let base = std::env::temp_dir().join(format!("vectis_baker_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src");
        let build_inc = base.join("build_inc");
        let build_full = base.join("build_full");
        fs::create_dir_all(src.join("layers")).unwrap();

        let world_file = src.join("world.vworld");
        let base_layer = src.join("layers/base_city.vlayer");
        let ov_layer = src.join("layers/props_override.vlayer");

        fs::write(
            &world_file,
            r#"
schema_version 1
chunk_size 256.0
units "meters"
layers {
    layer "base_city" path="layers/base_city.vlayer"
    layer "props_override" path="layers/props_override.vlayer"
}
"#,
        )
        .unwrap();
        fs::write(
            &base_layer,
            r#"
schema_version 1
entity "building_a" {
    asset "builtin:box"
    position x=252.0 y=6.0 z=128.0
    half_extents x=1.0 y=6.0 z=1.0
}
entity "building_b" {
    asset "builtin:box"
    position x=261.5 y=4.0 z=128.0
    half_extents x=1.0 y=4.0 z=1.0
}
"#,
        )
        .unwrap();
        fs::write(&ov_layer, "schema_version 1\n").unwrap();

        // Baseline bake
        let r0 = build_world(&WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_inc.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .expect("baseline bake");
        assert_eq!(r0.total_chunks, 2);
        assert_eq!(r0.shared_meshes_written, 1);
        assert!(!r0.rust_rebuilt);

        // Move building_a across boundary x=256 into chunk (1,0)
        fs::write(
            &ov_layer,
            r#"
schema_version 1
override "building_a" {
    position x=260.0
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
        .expect("incremental bake after cross-chunk move");
        assert!(r1.incremental);
        assert!(!r1.rust_rebuilt);
        assert_eq!(r1.shared_meshes_reused, 1);
        assert_eq!(r1.shared_meshes_written, 0);
        // Both old chunk (0,0) and new chunk (1,0) are reported in updated_chunks!
        assert_eq!(
            r1.updated_chunks,
            vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]
        );

        // Full rebake into separate dir must yield identical normalized manifest & chunk contents
        let r_full = build_world(&WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_full.clone(),
            full_rebake: true,
            compile_shaders: false,
        })
        .expect("full rebake");

        let m_inc = load_world_manifest(&build_inc, None).unwrap();
        let m_full = load_world_manifest(&build_full, None).unwrap();
        assert_eq!(m_inc.world_revision, m_full.world_revision);
        assert_eq!(m_inc.chunks, m_full.chunks);
        assert_eq!(m_inc.entity_chunk_index, m_full.entity_chunk_index);
        assert_eq!(m_inc.shared_meshes, m_full.shared_meshes);
        assert_eq!(r_full.world_revision, r1.world_revision);

        let c0 = load_baked_chunk(&build_inc, &m_inc, ChunkCoord::new(0, 0)).unwrap();
        assert!(c0.is_none(), "old chunk (0,0) must have no building_a");
        let c1 = load_baked_chunk(&build_inc, &m_inc, ChunkCoord::new(1, 0))
            .unwrap()
            .expect("chunk (1,0) exists");
        assert_eq!(c1.instances.len(), 2);

        // Broken override must fail validation and keep previous latest_revision intact!
        fs::write(
            &ov_layer,
            "schema_version 1\noverride \"missing\" { position x=1.0 }\n",
        )
        .unwrap();
        let err = build_world(&WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_inc.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::WorldValidationFailed);
        let m_after_err = load_world_manifest(&build_inc, None).unwrap();
        assert_eq!(m_after_err.world_revision, r1.world_revision);

        let _ = fs::remove_dir_all(&base);
    }
}
