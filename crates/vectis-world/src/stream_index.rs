//! Small bake-time summary for reserving a working set without reading every chunk.
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;
use vectis_math::ChunkCoord;
use vectis_protocol::{ErrorCode, ProtocolError, SnapshotEntityRecord, SpatialDependency};

use crate::{BakedChunk, WorldManifest};

#[derive(Debug, Serialize, Deserialize)]
pub struct StreamIndex {
    pub revision: String,
    pub chunks: Vec<ChunkFootprint>,
    pub crossing: Vec<SpatialDependency>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ChunkFootprint {
    pub chunk: ChunkCoord,
    pub assets: BTreeSet<String>,
    pub instance_bytes: u64,
}

/// Decoded logical payload, including variable-length fields, excluding allocator overhead.
pub fn instance_bytes(record: &SnapshotEntityRecord) -> u64 {
    (size_of::<SnapshotEntityRecord>()
        + record.entity_id.len()
        + record.asset.len()
        + record.mesh_hash.len()
        + std::mem::size_of_val(record.intersected_chunks.as_slice())) as u64
}

pub fn build_index(
    manifest: &WorldManifest,
    chunks: &BTreeMap<ChunkCoord, BakedChunk>,
) -> Result<StreamIndex, ProtocolError> {
    let mut index = StreamIndex {
        revision: manifest.world_revision.clone(),
        chunks: Vec::with_capacity(chunks.len()),
        crossing: Vec::new(),
    };
    for (&chunk, data) in chunks {
        let mut info = ChunkFootprint {
            chunk,
            assets: BTreeSet::new(),
            instance_bytes: 0,
        };
        let mut instances: Vec<_> = data.instances.iter().collect();
        for reference in &data.external_refs {
            let owner = chunks
                .get(&reference.primary_chunk)
                .and_then(|owner| {
                    owner
                        .instances
                        .binary_search_by(|i| i.entity_id.cmp(&reference.entity_id))
                        .ok()
                        .map(|i| &owner.instances[i])
                })
                .ok_or_else(|| {
                    ProtocolError::new(
                        ErrorCode::BakeFailed,
                        format!(
                            "chunk {chunk} references missing instance {}",
                            reference.entity_id
                        ),
                    )
                })?;
            instances.push(owner);
        }
        for instance in instances {
            if instance.home_chunk == chunk && instance.intersected_chunks.len() > 1 {
                index.crossing.push(SpatialDependency {
                    entity_id: instance.entity_id.clone(),
                    home_chunk: chunk,
                    aabb: instance.aabb,
                });
            }
            info.assets.insert(instance.asset.clone());
            info.instance_bytes += instance_bytes(&instance.to_snapshot_record());
        }
        index.chunks.push(info);
    }
    Ok(index)
}

pub fn load_index(
    dir: &std::path::Path,
    world: &WorldManifest,
) -> Result<StreamIndex, ProtocolError> {
    let path = dir
        .join("revisions")
        .join(&world.world_revision)
        .join("streaming.json");
    let raw = std::fs::read(&path)
        .map_err(|e| ProtocolError::new(ErrorCode::IoError, format!("{}: {e}", path.display())))?;
    let index: StreamIndex = serde_json::from_slice(&raw).map_err(|e| {
        ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!("{}: {e}", path.display()),
        )
    })?;
    if index.revision != world.world_revision || index.chunks.len() != world.chunks.len() {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            "streaming index does not match world revision",
        ));
    }
    Ok(index)
}

/// Freeze only unresolved crossing records. A full snapshot never has to read
/// another chunk. Older builds lack the index, so recover from that exact revision.
pub fn missing_dependencies(
    dir: &std::path::Path,
    world: &WorldManifest,
    resident: &[ChunkCoord],
    visible: &[SnapshotEntityRecord],
) -> Result<Vec<SpatialDependency>, ProtocolError> {
    let loaded: BTreeSet<_> = resident.iter().copied().collect();
    if world.chunks.iter().all(|c| loaded.contains(c)) {
        return Ok(Vec::new());
    }
    let path = dir
        .join("revisions")
        .join(&world.world_revision)
        .join("streaming.json");
    let mut crossing = if path
        .try_exists()
        .map_err(|e| ProtocolError::new(ErrorCode::IoError, e.to_string()))?
    {
        load_index(dir, world)?.crossing
    } else {
        let mut chunks = BTreeMap::new();
        for &c in &world.chunks {
            let data = crate::load_baked_chunk(dir, world, c)?.ok_or_else(|| {
                ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!("missing chunk {c} in legacy world"),
                )
            })?;
            crate::validate_baked_chunk_header(world, &data)?;
            chunks.insert(c, data);
        }
        build_index(world, &chunks)?.crossing
    };
    let ids: BTreeSet<_> = visible.iter().map(|i| i.entity_id.as_str()).collect();
    crossing.retain(|d| !loaded.contains(&d.home_chunk) && !ids.contains(d.entity_id.as_str()));
    Ok(crossing)
}
