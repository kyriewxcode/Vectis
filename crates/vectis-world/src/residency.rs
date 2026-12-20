//! CPU shared-mesh residency table and deterministic geometry byte accounting.
//!
//! Reads content-addressed `shared/meshes/<hash>.vmesh` files referenced by [`WorldManifest`]
//! and [`BakedChunk`], storing at most one [`SharedMeshAsset`] payload per content hash across
//! chunks and world revisions.
//!
//! # Reuse & Accounting Conventions
//!
//! - **Content-hash deduplication**: Resident entries are keyed strictly by
//!   [`SharedMeshAsset::mesh_hash`]. Multiple instances, chunks, or world revisions referencing
//!   the same content hash share a single resident CPU payload and are billed once.
//! - **Holder identity**: Holders are tracked by `(world_revision, chunk)`
//!   ([`ChunkResidencyKey`]).
//!   - Repeated references to the same `mesh_hash` within one [`BakedChunk`] are deduplicated
//!     and count as a single holder for that chunk.
//!   - Reloading an already-registered `(world_revision, chunk)` with the same required mesh set
//!     is idempotent: it performs no disk read, adds no extra holder, and leaves byte totals
//!     unchanged.
//! - **Byte accounting**:
//!   - `vertex_bytes = vertices.len() * size_of::<[f32; 6]>()` (`24` bytes per vertex).
//!   - `index_bytes = indices.len() * size_of::<u32>()` (`4` bytes per index).
//!   - `total_bytes = vertex_bytes + index_bytes`.
//!   - On-disk JSON text framing, `Vec` spare capacity, strings, and table metadata are excluded
//!     so accounting strictly reflects the loaded vertex and index buffers.
//! - **Transactional rollback**:
//!   - Every single-chunk or batch acquire validates manifest/chunk metadata, file presence,
//!     declared and recomputed SHA-256 content hashes, vertex/index counts, index bounds, and
//!     finite vertex floats in a staging pass before mutating the table.
//!   - If any chunk or mesh fails validation or I/O, the entire batch rolls back with zero side
//!     effects on previously resident meshes, holders, or statistics.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vectis_math::ChunkCoord;
use vectis_protocol::{ErrorCode, ProtocolError};

use crate::format::{
    chunk_key, load_baked_chunk, BakedChunk, SharedMeshAsset, WorldManifest, CHUNK_FORMAT_VERSION,
};

/// Domain separator for canonical `SharedMeshAsset` SHA-256 content hashing.
pub const SHARED_MESH_HASH_DOMAIN: &[u8] = b"VECTIS_UNIT_BOX_MESH_V1";

/// Binary magic header for framed `.vmesh` shared-mesh artifacts.
pub const SHARED_MESH_BINARY_MAGIC: &[u8; 4] = b"VMSH";

/// Binary format version for framed `.vmesh` shared-mesh artifacts.
pub const SHARED_MESH_BINARY_VERSION: u32 = 1;

/// Byte stride of one `[px, py, pz, nx, ny, nz]` vertex in [`SharedMeshAsset::vertices`].
pub const SHARED_MESH_VERTEX_STRIDE_BYTES: usize = std::mem::size_of::<[f32; 6]>();

/// Byte stride of one `u32` index in [`SharedMeshAsset::indices`].
pub const SHARED_MESH_INDEX_STRIDE_BYTES: usize = std::mem::size_of::<u32>();

/// Composite chunk holder key scoped by published `world_revision` and spatial [`ChunkCoord`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ChunkResidencyKey {
    pub world_revision: String,
    pub chunk: ChunkCoord,
}

impl ChunkResidencyKey {
    pub fn new(world_revision: impl Into<String>, chunk: ChunkCoord) -> Self {
        Self {
            world_revision: world_revision.into(),
            chunk,
        }
    }
}

/// Deterministic CPU geometry byte usage for a single [`SharedMeshAsset`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MeshByteUsage {
    pub vertex_bytes: u64,
    pub index_bytes: u64,
    pub total_bytes: u64,
}

/// Read-only snapshot of CPU shared-mesh residency and geometry byte accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct MeshResidencyStats {
    /// Number of unique content-addressed meshes currently resident in CPU memory.
    pub resident_mesh_count: usize,
    /// Number of `(world_revision, chunk)` holders currently registered in the table.
    pub resident_chunk_count: usize,
    /// Total distinct chunk-to-mesh holder bindings across currently resident meshes.
    pub total_holder_count: usize,
    /// Total billed vertex payload bytes across currently resident unique meshes.
    pub resident_vertex_bytes: u64,
    /// Total billed index payload bytes across currently resident unique meshes.
    pub resident_index_bytes: u64,
    /// Total billed geometry payload bytes (`resident_vertex_bytes + resident_index_bytes`).
    pub resident_total_bytes: u64,
    /// Cumulative number of `.vmesh` files actually read from disk and committed.
    pub disk_load_count: u64,
    /// Cumulative number of new chunk-to-mesh bindings that reused an already-resident mesh.
    pub cache_reuse_count: u64,
    /// Cumulative number of unique meshes evicted after their last chunk holder was released.
    pub eviction_count: u64,
}

/// Read-only metadata and byte accounting for one currently resident shared mesh.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentMeshInfo {
    pub mesh_hash: String,
    pub asset_id: String,
    pub vertex_count: u32,
    pub index_count: u32,
    pub vertex_bytes: u64,
    pub index_bytes: u64,
    pub total_bytes: u64,
    pub holders: Vec<ChunkResidencyKey>,
}

impl ResidentMeshInfo {
    pub fn holder_count(&self) -> usize {
        self.holders.len()
    }
}

/// Summary returned after an atomic chunk or batch acquire commits.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ChunkAcquireReport {
    /// Newly registered `(world_revision, chunk)` keys committed by this call.
    pub newly_registered_chunks: Vec<ChunkResidencyKey>,
    /// Already-registered `(world_revision, chunk)` keys encountered (idempotent no-ops).
    pub already_resident_chunks: Vec<ChunkResidencyKey>,
    /// Content hashes newly loaded from disk during this call.
    pub newly_loaded_meshes: Vec<String>,
    /// Number of new chunk-to-mesh bindings that reused an already-resident mesh.
    pub reused_mesh_bindings: usize,
    /// Additional vertex payload bytes added to residency totals by this call.
    pub added_vertex_bytes: u64,
    /// Additional index payload bytes added to residency totals by this call.
    pub added_index_bytes: u64,
}

impl ChunkAcquireReport {
    pub fn added_total_bytes(&self) -> u64 {
        self.added_vertex_bytes + self.added_index_bytes
    }
}

/// Summary returned after releasing one chunk or an entire world revision.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct ChunkReleaseReport {
    /// True if at least one registered chunk holder was removed.
    pub released: bool,
    /// Removed `(world_revision, chunk)` keys.
    pub released_chunks: Vec<ChunkResidencyKey>,
    /// Content hashes evicted because their remaining holder count reached zero.
    pub evicted_meshes: Vec<String>,
    /// Vertex payload bytes freed by evicted meshes.
    pub freed_vertex_bytes: u64,
    /// Index payload bytes freed by evicted meshes.
    pub freed_index_bytes: u64,
}

impl ChunkReleaseReport {
    pub fn freed_total_bytes(&self) -> u64 {
        self.freed_vertex_bytes + self.freed_index_bytes
    }
}

/// Resolve the content-addressed `shared/meshes/<hash>.vmesh` path inside `build_dir`.
pub fn shared_mesh_path(build_dir: &Path, mesh_hash: &str) -> PathBuf {
    build_dir
        .join("shared")
        .join("meshes")
        .join(format!("{mesh_hash}.vmesh"))
}

/// Compute the canonical SHA-256 content hash for a [`SharedMeshAsset`]'s vertex and index
/// buffers, matching `vectis-baker`'s `.vmesh` content hash.
pub fn compute_shared_mesh_hash(vertices: &[[f32; 6]], indices: &[u32]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(SHARED_MESH_HASH_DOMAIN);
    let mut scratch = Vec::with_capacity(64 * 1024);
    for v in vertices {
        if scratch.len() + SHARED_MESH_VERTEX_STRIDE_BYTES > scratch.capacity() {
            hasher.update(&scratch);
            scratch.clear();
        }
        for c in v {
            scratch.extend_from_slice(&c.to_bits().to_le_bytes());
        }
    }
    if !scratch.is_empty() {
        hasher.update(&scratch);
        scratch.clear();
    }
    for i in indices {
        if scratch.len() + 4 > scratch.capacity() {
            hasher.update(&scratch);
            scratch.clear();
        }
        scratch.extend_from_slice(&i.to_le_bytes());
    }
    if !scratch.is_empty() {
        hasher.update(&scratch);
    }
    let digest = hasher.finalize();
    let mut mesh_hash = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut mesh_hash, "{b:02x}");
    }
    mesh_hash
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SharedMeshBinaryHeader {
    mesh_hash: String,
    asset_id: String,
    vertex_count: u32,
    index_count: u32,
}

/// Serialize a [`SharedMeshAsset`] into framed binary `.vmesh` format:
/// `b"VMSH"` + `u32 LE version(1)` + `u32 LE header_json_len` + compact JSON header
/// + raw LE `[f32; 6]` vertex payload (24 B/vert) + raw LE `u32` index payload.
pub fn encode_shared_mesh_binary(asset: &SharedMeshAsset) -> Result<Vec<u8>, ProtocolError> {
    let header = SharedMeshBinaryHeader {
        mesh_hash: asset.mesh_hash.clone(),
        asset_id: asset.asset_id.clone(),
        vertex_count: asset.vertex_count,
        index_count: asset.index_count,
    };
    let header_json = serde_json::to_vec(&header).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize binary shared mesh header failed: {e}"),
        )
    })?;
    let header_len = u32::try_from(header_json.len()).map_err(|_| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            "binary shared mesh header length exceeded u32::MAX",
        )
    })?;
    let vertex_bytes = asset.vertices.len() * SHARED_MESH_VERTEX_STRIDE_BYTES;
    let index_bytes = asset.indices.len() * SHARED_MESH_INDEX_STRIDE_BYTES;
    let total = 12usize
        .checked_add(header_json.len())
        .and_then(|n| n.checked_add(vertex_bytes))
        .and_then(|n| n.checked_add(index_bytes))
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::BakeFailed,
                "binary shared mesh payload byte size overflow",
            )
        })?;

    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(SHARED_MESH_BINARY_MAGIC);
    out.extend_from_slice(&SHARED_MESH_BINARY_VERSION.to_le_bytes());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&header_json);
    for v in &asset.vertices {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for &idx in &asset.indices {
        out.extend_from_slice(&idx.to_le_bytes());
    }
    Ok(out)
}

/// Decode a `.vmesh` payload from framed binary (`b"VMSH"`) or legacy JSON (`'{'`).
pub fn decode_shared_mesh_bytes(
    raw: &[u8],
    path_label: &str,
) -> Result<SharedMeshAsset, ProtocolError> {
    let first_non_ws = raw.iter().copied().find(|b| !b.is_ascii_whitespace());
    if first_non_ws == Some(b'{') {
        return serde_json::from_slice(raw).map_err(|e| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!("invalid shared mesh {path_label}: {e}"),
            )
        });
    }
    if raw.len() < 12 || &raw[0..4] != SHARED_MESH_BINARY_MAGIC {
        return Err(ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid shared mesh {path_label}: unrecognized header magic"),
        ));
    }
    let version = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
    if version != SHARED_MESH_BINARY_VERSION {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "shared mesh {path_label} binary header has unsupported version {version}, expected {SHARED_MESH_BINARY_VERSION}"
            ),
        ));
    }
    let header_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
    let header_end = 12usize.checked_add(header_len).ok_or_else(|| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("shared mesh {path_label} header length overflow"),
        )
    })?;
    if raw.len() < header_end {
        return Err(ProtocolError::new(
            ErrorCode::InternalError,
            format!("truncated binary shared mesh header in {path_label}"),
        ));
    }
    let header: SharedMeshBinaryHeader =
        serde_json::from_slice(&raw[12..header_end]).map_err(|e| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!("invalid binary shared mesh JSON header in {path_label}: {e}"),
            )
        })?;
    let vcount = header.vertex_count as usize;
    let icount = header.index_count as usize;
    let vertex_bytes = vcount
        .checked_mul(SHARED_MESH_VERTEX_STRIDE_BYTES)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("shared mesh {path_label} vertex byte size overflow"),
            )
        })?;
    let index_bytes = icount
        .checked_mul(SHARED_MESH_INDEX_STRIDE_BYTES)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("shared mesh {path_label} index byte size overflow"),
            )
        })?;
    let expected_total = header_end
        .checked_add(vertex_bytes)
        .and_then(|n| n.checked_add(index_bytes))
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("shared mesh {path_label} total payload overflow"),
            )
        })?;
    if raw.len() != expected_total {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "shared mesh {path_label} binary payload length mismatch: actual={}, expected={expected_total}",
                raw.len()
            ),
        ));
    }
    let v_slice = &raw[header_end..header_end + vertex_bytes];
    let i_slice = &raw[header_end + vertex_bytes..expected_total];
    let read_f32 = |buf: &[u8], off: usize| -> f32 {
        f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    };
    let mut vertices = Vec::with_capacity(vcount);
    for chunk in v_slice.as_chunks::<SHARED_MESH_VERTEX_STRIDE_BYTES>().0 {
        vertices.push([
            read_f32(chunk, 0),
            read_f32(chunk, 4),
            read_f32(chunk, 8),
            read_f32(chunk, 12),
            read_f32(chunk, 16),
            read_f32(chunk, 20),
        ]);
    }
    let mut indices = Vec::with_capacity(icount);
    for &chunk in i_slice.as_chunks::<4>().0 {
        indices.push(u32::from_le_bytes(chunk));
    }
    Ok(SharedMeshAsset {
        mesh_hash: header.mesh_hash,
        asset_id: header.asset_id,
        vertex_count: header.vertex_count,
        index_count: header.index_count,
        vertices,
        indices,
    })
}

/// Compute exact billed CPU vertex and index payload bytes for `asset`.
pub fn compute_shared_mesh_bytes(asset: &SharedMeshAsset) -> Result<MeshByteUsage, ProtocolError> {
    let vertex_bytes = (asset.vertices.len() as u64)
        .checked_mul(SHARED_MESH_VERTEX_STRIDE_BYTES as u64)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!("vertex byte size overflow for mesh '{}'", asset.mesh_hash),
            )
        })?;
    let index_bytes = (asset.indices.len() as u64)
        .checked_mul(SHARED_MESH_INDEX_STRIDE_BYTES as u64)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!("index byte size overflow for mesh '{}'", asset.mesh_hash),
            )
        })?;
    let total_bytes = vertex_bytes.checked_add(index_bytes).ok_or_else(|| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("total byte size overflow for mesh '{}'", asset.mesh_hash),
        )
    })?;

    Ok(MeshByteUsage {
        vertex_bytes,
        index_bytes,
        total_bytes,
    })
}

fn validate_mesh_hash_token(mesh_hash: &str) -> Result<(), ProtocolError> {
    if mesh_hash.is_empty()
        || !mesh_hash
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!("invalid shared mesh hash token '{mesh_hash}'"),
        ));
    }
    Ok(())
}

/// Load and strictly validate `shared/meshes/<expected_hash>.vmesh` from `build_dir`.
///
/// Rejects missing files, malformed JSON, declared or recomputed content hash mismatches,
/// vertex/index count mismatches, non-finite vertex attributes, and out-of-bounds indices.
pub fn load_and_validate_shared_mesh(
    build_dir: &Path,
    expected_hash: &str,
) -> Result<SharedMeshAsset, ProtocolError> {
    validate_mesh_hash_token(expected_hash)?;
    let path = shared_mesh_path(build_dir, expected_hash);
    let raw = fs::read(&path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read shared mesh {}: {e}", path.display()),
        )
    })?;
    let mut asset = decode_shared_mesh_bytes(&raw, &path.display().to_string())?;

    if asset.mesh_hash != expected_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "shared mesh {} declared mesh_hash '{}', expected '{expected_hash}'",
                path.display(),
                asset.mesh_hash
            ),
        ));
    }
    if asset.vertices.len() != asset.vertex_count as usize {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "shared mesh {} vertex_count mismatch: header={}, actual={}",
                path.display(),
                asset.vertex_count,
                asset.vertices.len()
            ),
        ));
    }
    if asset.indices.len() != asset.index_count as usize {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "shared mesh {} index_count mismatch: header={}, actual={}",
                path.display(),
                asset.index_count,
                asset.indices.len()
            ),
        ));
    }
    for (v_idx, vertex) in asset.vertices.iter().enumerate() {
        if !vertex.iter().all(|c| c.is_finite()) {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "shared mesh {} vertex {v_idx} contains non-finite float",
                    path.display()
                ),
            ));
        }
    }
    for (i_pos, &index) in asset.indices.iter().enumerate() {
        if (index as usize) >= asset.vertices.len() {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "shared mesh {} index[{i_pos}]={index} out of bounds for vertex_count={}",
                    path.display(),
                    asset.vertex_count
                ),
            ));
        }
    }

    let computed_hash = compute_shared_mesh_hash(&asset.vertices, &asset.indices);
    if computed_hash != expected_hash {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "shared mesh {} content SHA-256 mismatch: computed '{computed_hash}', expected '{expected_hash}'",
                path.display()
            ),
        ));
    }

    asset.vertices.shrink_to_fit();
    asset.indices.shrink_to_fit();
    Ok(asset)
}

fn validate_manifest(manifest: &WorldManifest) -> Result<(), ProtocolError> {
    if manifest.world_revision.trim().is_empty() {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "world manifest has empty world_revision",
        ));
    }
    if manifest.format_version != CHUNK_FORMAT_VERSION {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "unsupported world manifest format_version {}, expected {CHUNK_FORMAT_VERSION}",
                manifest.format_version
            ),
        ));
    }
    Ok(())
}

/// Validate a [`BakedChunk`]'s format version, `chunk_size`, and manifest declaration.
pub fn validate_baked_chunk_header(
    manifest: &WorldManifest,
    baked_chunk: &BakedChunk,
) -> Result<(), ProtocolError> {
    if baked_chunk.format_version != CHUNK_FORMAT_VERSION {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "chunk {} has unsupported format_version {}, expected {CHUNK_FORMAT_VERSION}",
                baked_chunk.chunk, baked_chunk.format_version
            ),
        ));
    }
    if !baked_chunk.chunk_size.is_finite()
        || !manifest.chunk_size.is_finite()
        || baked_chunk.chunk_size <= 0.0
        || (baked_chunk.chunk_size - manifest.chunk_size).abs() > 1e-9
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "chunk {} chunk_size {} does not match manifest chunk_size {}",
                baked_chunk.chunk, baked_chunk.chunk_size, manifest.chunk_size
            ),
        ));
    }
    let key_str = chunk_key(baked_chunk.chunk);
    if !manifest.chunks.contains(&baked_chunk.chunk) && !manifest.chunk_files.contains_key(&key_str)
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "chunk {} is not declared in world manifest '{}'",
                baked_chunk.chunk, manifest.world_revision
            ),
        ));
    }
    Ok(())
}

/// Validate an instance against the same mesh binding used by CPU residency.
pub fn validate_instance_mesh_binding(
    manifest: &WorldManifest,
    expected_chunk: ChunkCoord,
    inst: &crate::format::ChunkStaticInstance,
) -> Result<(), ProtocolError> {
    if inst.home_chunk != expected_chunk {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "instance '{}' in chunk {} declares mismatched home_chunk {}",
                inst.entity_id, expected_chunk, inst.home_chunk
            ),
        ));
    }
    validate_mesh_hash_token(&inst.mesh_hash)?;

    let Some(manifest_hash) = manifest.shared_meshes.get(&inst.asset) else {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "instance '{}' in chunk {} references undeclared asset '{}'",
                inst.entity_id, expected_chunk, inst.asset
            ),
        ));
    };
    if manifest_hash.as_str() != inst.mesh_hash.as_str() {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "mesh hash mismatch for asset '{}' in chunk {}: chunk has '{}', manifest has '{manifest_hash}'",
                inst.asset, expected_chunk, inst.mesh_hash
            ),
        ));
    }

    for dep in &manifest.dependencies {
        if dep.kind == "shared_mesh" && dep.name == inst.asset && dep.sha256 != inst.mesh_hash {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "shared_mesh dependency hash mismatch for asset '{}': dep has '{}', chunk has '{}'",
                    inst.asset, dep.sha256, inst.mesh_hash
                ),
            ));
        }
    }

    Ok(())
}

fn collect_chunk_required_meshes<'b>(
    manifest: &WorldManifest,
    baked_chunk: &BakedChunk,
    backfilled_instances: impl IntoIterator<Item = &'b crate::format::ChunkStaticInstance>,
) -> Result<BTreeSet<String>, ProtocolError> {
    validate_baked_chunk_header(manifest, baked_chunk)?;

    let mut required = BTreeSet::new();
    for inst in &baked_chunk.instances {
        validate_instance_mesh_binding(manifest, baked_chunk.chunk, inst)?;
        required.insert(inst.mesh_hash.clone());
    }
    for inst in backfilled_instances {
        let primary_key = chunk_key(inst.home_chunk);
        if !manifest.chunks.contains(&inst.home_chunk)
            && !manifest.chunk_files.contains_key(&primary_key)
        {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "backfilled instance '{}' home_chunk {} is not declared in world manifest '{}'",
                    inst.entity_id, inst.home_chunk, manifest.world_revision
                ),
            ));
        }
        validate_instance_mesh_binding(manifest, inst.home_chunk, inst)?;
        required.insert(inst.mesh_hash.clone());
    }
    Ok(required)
}

#[derive(Debug, Clone)]
struct ResidentMeshEntry {
    asset: Arc<SharedMeshAsset>,
    bytes: MeshByteUsage,
    holders: BTreeSet<ChunkResidencyKey>,
}

#[derive(Debug, Clone)]
struct StagedMesh {
    asset: Arc<SharedMeshAsset>,
    bytes: MeshByteUsage,
}

/// Reusable CPU residency table for content-addressed [`SharedMeshAsset`] payloads.
#[derive(Debug, Default)]
pub struct SharedMeshResidency {
    meshes: BTreeMap<String, ResidentMeshEntry>,
    chunks: BTreeMap<ChunkResidencyKey, BTreeSet<String>>,
    total_holder_count: usize,
    resident_vertex_bytes: u64,
    resident_index_bytes: u64,
    disk_load_count: u64,
    cache_reuse_count: u64,
    eviction_count: u64,
}

impl SharedMeshResidency {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load a single chunk `.vchunk` from `build_dir` via `manifest` and atomically acquire all
    /// shared meshes required by its instances.
    pub fn acquire_chunk(
        &mut self,
        build_dir: &Path,
        manifest: &WorldManifest,
        chunk: ChunkCoord,
    ) -> Result<ChunkAcquireReport, ProtocolError> {
        self.acquire_chunks(build_dir, manifest, [chunk])
    }

    /// Load a batch of chunks from `build_dir` via `manifest` and atomically acquire all required
    /// shared meshes. If any `.vchunk` or `.vmesh` fails I/O or validation, the entire batch rolls
    /// back without affecting previously resident data.
    pub fn acquire_chunks(
        &mut self,
        build_dir: &Path,
        manifest: &WorldManifest,
        chunks: impl IntoIterator<Item = ChunkCoord>,
    ) -> Result<ChunkAcquireReport, ProtocolError> {
        validate_manifest(manifest)?;

        let mut seen_coords = BTreeSet::new();
        let mut ordered_coords = Vec::new();
        for coord in chunks {
            if seen_coords.insert(coord) {
                ordered_coords.push(coord);
            }
        }

        let mut loaded_chunks = Vec::with_capacity(ordered_coords.len());
        for coord in ordered_coords {
            let Some(baked) = load_baked_chunk(build_dir, manifest, coord)? else {
                return Err(ProtocolError::new(
                    ErrorCode::IoError,
                    format!(
                        "chunk {coord} is not present in world manifest '{}' chunk_files",
                        manifest.world_revision
                    ),
                ));
            };
            if baked.chunk != coord {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!(
                        "baked chunk file for {coord} actually declares chunk {}",
                        baked.chunk
                    ),
                ));
            }
            loaded_chunks.push(baked);
        }

        self.acquire_baked_chunks(build_dir, manifest, &loaded_chunks)
    }

    /// Atomically acquire all shared meshes required by an already-loaded [`BakedChunk`].
    pub fn acquire_baked_chunk(
        &mut self,
        build_dir: &Path,
        manifest: &WorldManifest,
        baked_chunk: &BakedChunk,
    ) -> Result<ChunkAcquireReport, ProtocolError> {
        self.acquire_baked_chunks(build_dir, manifest, [baked_chunk])
    }

    /// Atomically acquire all shared meshes required by a batch of already-loaded [`BakedChunk`]s.
    ///
    /// - Deduplicates repeated mesh hashes within a chunk, across chunks in the same batch, and
    ///   across previously resident chunks or world revisions.
    /// - Reloading an already-registered `(world_revision, chunk)` is idempotent and does not add
    ///   extra holders or trigger disk reads.
    /// - Rolls back the entire batch on any missing file, hash mismatch, or count mismatch.
    pub fn acquire_baked_chunks<'a>(
        &mut self,
        build_dir: &Path,
        manifest: &WorldManifest,
        baked_chunks: impl IntoIterator<Item = &'a BakedChunk>,
    ) -> Result<ChunkAcquireReport, ProtocolError> {
        self.acquire_baked_chunks_with_backfill(
            build_dir,
            manifest,
            baked_chunks.into_iter().map(|chunk| {
                (
                    chunk,
                    std::iter::empty::<&'a crate::format::ChunkStaticInstance>(),
                )
            }),
        )
    }

    /// Atomically acquire all shared meshes required by a batch of resident [`BakedChunk`]s
    /// paired with only the cross-chunk backfilled instances actually pulled in for each chunk.
    ///
    /// - Registers only the resident `(world_revision, chunk)` keys (never registering non-resident
    ///   primary chunks as full resident holders).
    /// - Ignores non-backfilled instances from primary chunks so unrelated corrupt/missing meshes
    ///   do not fail partial chunk loads, while preserving full-batch rollback if any required
    ///   resident or backfilled mesh fails validation or I/O.
    pub fn acquire_baked_chunks_with_backfill<'a, 'b, I, B>(
        &mut self,
        build_dir: &Path,
        manifest: &WorldManifest,
        baked_chunks: I,
    ) -> Result<ChunkAcquireReport, ProtocolError>
    where
        I: IntoIterator<Item = (&'a BakedChunk, B)>,
        B: IntoIterator<Item = &'b crate::format::ChunkStaticInstance>,
    {
        validate_manifest(manifest)?;

        // Phase 1: validate inputs and stage all disk reads without mutating `self`.
        let mut staged_chunks: BTreeMap<ChunkResidencyKey, BTreeSet<String>> = BTreeMap::new();
        let mut already_resident_keys: BTreeSet<ChunkResidencyKey> = BTreeSet::new();
        let mut staged_meshes: BTreeMap<String, StagedMesh> = BTreeMap::new();
        let mut staged_vertex_bytes: u64 = 0;
        let mut staged_index_bytes: u64 = 0;

        for (baked_chunk, backfilled_instances) in baked_chunks {
            let required_hashes =
                collect_chunk_required_meshes(manifest, baked_chunk, backfilled_instances)?;
            let key = ChunkResidencyKey::new(manifest.world_revision.clone(), baked_chunk.chunk);

            if let Some(existing_hashes) = self.chunks.get(&key) {
                if *existing_hashes != required_hashes {
                    return Err(ProtocolError::new(
                        ErrorCode::VerificationFailed,
                        format!(
                            "chunk {} in revision '{}' is already resident with a different mesh set",
                            key.chunk, key.world_revision
                        ),
                    ));
                }
                already_resident_keys.insert(key);
                continue;
            }

            if let Some(staged_hashes) = staged_chunks.get(&key) {
                if *staged_hashes != required_hashes {
                    return Err(ProtocolError::new(
                        ErrorCode::VerificationFailed,
                        format!(
                            "conflicting duplicate definitions for chunk {} in revision '{}' within batch",
                            key.chunk, key.world_revision
                        ),
                    ));
                }
                continue;
            }

            for mesh_hash in &required_hashes {
                if self.meshes.contains_key(mesh_hash) || staged_meshes.contains_key(mesh_hash) {
                    continue;
                }
                let asset = load_and_validate_shared_mesh(build_dir, mesh_hash)?;
                let bytes = compute_shared_mesh_bytes(&asset)?;
                staged_vertex_bytes = staged_vertex_bytes
                    .checked_add(bytes.vertex_bytes)
                    .ok_or_else(|| {
                        ProtocolError::new(
                            ErrorCode::InternalError,
                            "staged vertex byte counter overflow",
                        )
                    })?;
                staged_index_bytes = staged_index_bytes
                    .checked_add(bytes.index_bytes)
                    .ok_or_else(|| {
                        ProtocolError::new(
                            ErrorCode::InternalError,
                            "staged index byte counter overflow",
                        )
                    })?;
                staged_meshes.insert(
                    mesh_hash.clone(),
                    StagedMesh {
                        asset: Arc::new(asset),
                        bytes,
                    },
                );
            }

            staged_chunks.insert(key, required_hashes);
        }

        let new_vertex_bytes = self
            .resident_vertex_bytes
            .checked_add(staged_vertex_bytes)
            .ok_or_else(|| {
                ProtocolError::new(
                    ErrorCode::InternalError,
                    "resident vertex byte counter overflow",
                )
            })?;
        let new_index_bytes = self
            .resident_index_bytes
            .checked_add(staged_index_bytes)
            .ok_or_else(|| {
                ProtocolError::new(
                    ErrorCode::InternalError,
                    "resident index byte counter overflow",
                )
            })?;
        let _ = new_vertex_bytes
            .checked_add(new_index_bytes)
            .ok_or_else(|| {
                ProtocolError::new(
                    ErrorCode::InternalError,
                    "resident total byte counter overflow",
                )
            })?;

        // Phase 2: infallible atomic commit.
        let mut newly_loaded_meshes = Vec::with_capacity(staged_meshes.len());
        for (mesh_hash, staged) in staged_meshes {
            newly_loaded_meshes.push(mesh_hash.clone());
            self.meshes.insert(
                mesh_hash,
                ResidentMeshEntry {
                    asset: staged.asset,
                    bytes: staged.bytes,
                    holders: BTreeSet::new(),
                },
            );
            self.disk_load_count += 1;
        }
        self.resident_vertex_bytes = new_vertex_bytes;
        self.resident_index_bytes = new_index_bytes;

        let mut newly_registered_chunks = Vec::with_capacity(staged_chunks.len());
        let mut reused_mesh_bindings = 0usize;
        for (key, required_hashes) in staged_chunks {
            for mesh_hash in &required_hashes {
                let entry = self
                    .meshes
                    .get_mut(mesh_hash)
                    .expect("staged or already resident mesh must exist");
                if !entry.holders.is_empty() {
                    reused_mesh_bindings += 1;
                    self.cache_reuse_count += 1;
                }
                let inserted = entry.holders.insert(key.clone());
                debug_assert!(inserted, "new chunk key must not already be a holder");
                self.total_holder_count += 1;
            }
            newly_registered_chunks.push(key.clone());
            self.chunks.insert(key, required_hashes);
        }

        Ok(ChunkAcquireReport {
            newly_registered_chunks,
            already_resident_chunks: already_resident_keys.into_iter().collect(),
            newly_loaded_meshes,
            reused_mesh_bindings,
            added_vertex_bytes: staged_vertex_bytes,
            added_index_bytes: staged_index_bytes,
        })
    }

    /// Release a single `(world_revision, chunk)` holder and evict any meshes whose holder count
    /// drops to zero. Releasing an unregistered chunk is a safe no-op.
    pub fn release_chunk(&mut self, world_revision: &str, chunk: ChunkCoord) -> ChunkReleaseReport {
        let key = ChunkResidencyKey::new(world_revision, chunk);
        let Some(mesh_hashes) = self.chunks.remove(&key) else {
            return ChunkReleaseReport::default();
        };

        let mut evicted_meshes = Vec::new();
        let mut freed_vertex_bytes = 0u64;
        let mut freed_index_bytes = 0u64;

        for mesh_hash in mesh_hashes {
            let should_evict = if let Some(entry) = self.meshes.get_mut(&mesh_hash) {
                if entry.holders.remove(&key) {
                    self.total_holder_count = self.total_holder_count.saturating_sub(1);
                }
                entry.holders.is_empty()
            } else {
                false
            };

            if should_evict {
                let entry = self
                    .meshes
                    .remove(&mesh_hash)
                    .expect("mesh slated for eviction must exist");
                self.resident_vertex_bytes = self
                    .resident_vertex_bytes
                    .saturating_sub(entry.bytes.vertex_bytes);
                self.resident_index_bytes = self
                    .resident_index_bytes
                    .saturating_sub(entry.bytes.index_bytes);
                freed_vertex_bytes += entry.bytes.vertex_bytes;
                freed_index_bytes += entry.bytes.index_bytes;
                self.eviction_count += 1;
                evicted_meshes.push(mesh_hash);
            }
        }

        ChunkReleaseReport {
            released: true,
            released_chunks: vec![key],
            evicted_meshes,
            freed_vertex_bytes,
            freed_index_bytes,
        }
    }

    /// Release a single chunk identified by [`ChunkResidencyKey`].
    pub fn release_chunk_key(&mut self, key: &ChunkResidencyKey) -> ChunkReleaseReport {
        self.release_chunk(&key.world_revision, key.chunk)
    }

    /// Release all chunks currently registered under `world_revision`.
    pub fn release_revision(&mut self, world_revision: &str) -> ChunkReleaseReport {
        let keys: Vec<ChunkResidencyKey> = self
            .chunks
            .keys()
            .filter(|k| k.world_revision == world_revision)
            .cloned()
            .collect();

        let mut combined = ChunkReleaseReport::default();
        for key in keys {
            let part = self.release_chunk(&key.world_revision, key.chunk);
            if part.released {
                combined.released = true;
                combined.released_chunks.extend(part.released_chunks);
                combined.evicted_meshes.extend(part.evicted_meshes);
                combined.freed_vertex_bytes += part.freed_vertex_bytes;
                combined.freed_index_bytes += part.freed_index_bytes;
            }
        }
        combined.evicted_meshes.sort();
        combined
    }

    /// Return a read-only snapshot of residency counts, byte accounting, and load/reuse totals.
    pub fn stats(&self) -> MeshResidencyStats {
        MeshResidencyStats {
            resident_mesh_count: self.meshes.len(),
            resident_chunk_count: self.chunks.len(),
            total_holder_count: self.total_holder_count,
            resident_vertex_bytes: self.resident_vertex_bytes,
            resident_index_bytes: self.resident_index_bytes,
            resident_total_bytes: self.resident_vertex_bytes + self.resident_index_bytes,
            disk_load_count: self.disk_load_count,
            cache_reuse_count: self.cache_reuse_count,
            eviction_count: self.eviction_count,
        }
    }

    /// Borrow a resident [`SharedMeshAsset`] by content hash.
    pub fn get_mesh(&self, mesh_hash: &str) -> Option<&SharedMeshAsset> {
        self.meshes.get(mesh_hash).map(|e| e.asset.as_ref())
    }

    /// Clone an immutable shared [`Arc`] handle to a resident [`SharedMeshAsset`].
    pub fn get_mesh_arc(&self, mesh_hash: &str) -> Option<Arc<SharedMeshAsset>> {
        self.meshes.get(mesh_hash).map(|e| Arc::clone(&e.asset))
    }

    /// Check whether `mesh_hash` is currently resident in CPU memory.
    pub fn contains_mesh(&self, mesh_hash: &str) -> bool {
        self.meshes.contains_key(mesh_hash)
    }

    /// Return the number of distinct `(world_revision, chunk)` holders keeping `mesh_hash` alive.
    pub fn mesh_holder_count(&self, mesh_hash: &str) -> usize {
        self.meshes.get(mesh_hash).map_or(0, |e| e.holders.len())
    }

    /// Return read-only metadata and byte accounting for a single resident mesh.
    pub fn mesh_info(&self, mesh_hash: &str) -> Option<ResidentMeshInfo> {
        self.meshes.get(mesh_hash).map(|e| ResidentMeshInfo {
            mesh_hash: e.asset.mesh_hash.clone(),
            asset_id: e.asset.asset_id.clone(),
            vertex_count: e.asset.vertex_count,
            index_count: e.asset.index_count,
            vertex_bytes: e.bytes.vertex_bytes,
            index_bytes: e.bytes.index_bytes,
            total_bytes: e.bytes.total_bytes,
            holders: e.holders.iter().cloned().collect(),
        })
    }

    /// Return read-only metadata for all currently resident meshes in ascending hash order.
    pub fn resident_meshes(&self) -> Vec<ResidentMeshInfo> {
        self.meshes
            .keys()
            .filter_map(|h| self.mesh_info(h))
            .collect()
    }

    /// Check whether `(world_revision, chunk)` is currently registered.
    pub fn contains_chunk(&self, world_revision: &str, chunk: ChunkCoord) -> bool {
        let key = ChunkResidencyKey::new(world_revision, chunk);
        self.chunks.contains_key(&key)
    }

    /// Return the deduplicated set of content hashes held by `(world_revision, chunk)`.
    pub fn chunk_mesh_hashes(
        &self,
        world_revision: &str,
        chunk: ChunkCoord,
    ) -> Option<&BTreeSet<String>> {
        let key = ChunkResidencyKey::new(world_revision, chunk);
        self.chunks.get(&key)
    }

    /// Return all currently registered `(world_revision, chunk)` keys in deterministic order.
    pub fn resident_chunks(&self) -> Vec<ChunkResidencyKey> {
        self.chunks.keys().cloned().collect()
    }

    /// Return true when neither chunks nor meshes remain resident.
    pub fn is_empty(&self) -> bool {
        self.meshes.is_empty() && self.chunks.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{ChunkStaticInstance, DependencyEntry};
    use vectis_math::{Aabb64, DVec3};

    fn temp_build_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "vectis_world_residency_unit_{}_{}",
            std::process::id(),
            tag
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("shared").join("meshes")).unwrap();
        fs::create_dir_all(dir.join("chunks")).unwrap();
        dir
    }

    fn make_triangle_mesh(asset_id: &str, z_offset: f32) -> SharedMeshAsset {
        let vertices = vec![
            [0.0, 0.0, z_offset, 0.0, 0.0, 1.0],
            [1.0, 0.0, z_offset, 0.0, 0.0, 1.0],
            [0.0, 1.0, z_offset, 0.0, 0.0, 1.0],
        ];
        let indices = vec![0, 1, 2];
        let mesh_hash = compute_shared_mesh_hash(&vertices, &indices);
        SharedMeshAsset {
            mesh_hash,
            asset_id: asset_id.to_string(),
            vertex_count: 3,
            index_count: 3,
            vertices,
            indices,
        }
    }

    fn write_mesh_file(build_dir: &Path, mesh: &SharedMeshAsset, file_hash: &str) {
        let path = shared_mesh_path(build_dir, file_hash);
        let bytes = serde_json::to_vec_pretty(mesh).unwrap();
        fs::write(path, bytes).unwrap();
    }

    fn make_instance(
        entity_id: &str,
        chunk: ChunkCoord,
        asset: &str,
        mesh_hash: &str,
    ) -> ChunkStaticInstance {
        let pos = chunk.origin(256.0) + DVec3::new(10.0, 2.0, 10.0);
        let half = DVec3::new(1.0, 1.0, 1.0);
        ChunkStaticInstance {
            entity_id: entity_id.to_string(),
            home_chunk: chunk,
            intersected_chunks: vec![chunk],
            asset: asset.to_string(),
            mesh_hash: mesh_hash.to_string(),
            local_position: [10.0, 2.0, 10.0],
            world_position: pos,
            half_extents: half,
            color: [0.5, 0.5, 0.5],
            aabb: Aabb64::from_center_half_extents(pos, half),
            rotation: vectis_protocol::IDENTITY_ROTATION_XYZW,
            physics: None,
        }
    }

    fn make_manifest(
        world_revision: &str,
        chunks: Vec<ChunkCoord>,
        shared_meshes: BTreeMap<String, String>,
    ) -> WorldManifest {
        let chunk_files = chunks
            .iter()
            .map(|&c| {
                (
                    chunk_key(c),
                    PathBuf::from("chunks").join(BakedChunk::file_name(c)),
                )
            })
            .collect();
        let dependencies = shared_meshes
            .iter()
            .map(|(asset, hash)| DependencyEntry {
                kind: "shared_mesh".to_string(),
                name: asset.clone(),
                path: PathBuf::from("shared")
                    .join("meshes")
                    .join(format!("{hash}.vmesh")),
                sha256: hash.clone(),
            })
            .collect();

        WorldManifest {
            format_version: CHUNK_FORMAT_VERSION,
            world_revision: world_revision.to_string(),
            world_file: PathBuf::from("world.vworld"),
            chunk_size: 256.0,
            units: "meters".to_string(),
            sun_angle_deg: [35.0, 55.0],
            layer_order: vec!["base".to_string()],
            chunks,
            chunk_files,
            entity_chunk_index: BTreeMap::new(),
            shared_meshes,
            dependencies,
            provenance_file: PathBuf::from("revisions")
                .join(world_revision)
                .join("provenance.json"),
            physics: None,
            lights: Vec::new(),
            sun_angular_radius_deg: None,
        }
    }

    #[test]
    fn cross_revision_deduplication_and_revision_release() {
        let dir = temp_build_dir("cross_rev");
        let tri = make_triangle_mesh("asset:tri", 0.0);
        write_mesh_file(&dir, &tri, &tri.mesh_hash);

        let mut shared_meshes = BTreeMap::new();
        shared_meshes.insert("asset:tri".to_string(), tri.mesh_hash.clone());
        shared_meshes.insert("asset:tri_alias".to_string(), tri.mesh_hash.clone());

        let c0 = ChunkCoord::new(0, 0);
        let m1 = make_manifest("rev-1", vec![c0], shared_meshes.clone());
        let m2 = make_manifest("rev-2", vec![c0], shared_meshes);

        // Same chunk has two instances with different asset IDs mapping to the same content hash.
        let baked_v1 = BakedChunk {
            format_version: CHUNK_FORMAT_VERSION,
            chunk: c0,
            chunk_size: 256.0,
            instances: vec![
                make_instance("e1", c0, "asset:tri", &tri.mesh_hash),
                make_instance("e2", c0, "asset:tri_alias", &tri.mesh_hash),
            ],
            external_refs: Vec::new(),
        };
        let baked_v2 = BakedChunk {
            format_version: CHUNK_FORMAT_VERSION,
            chunk: c0,
            chunk_size: 256.0,
            instances: vec![make_instance("e1", c0, "asset:tri", &tri.mesh_hash)],
            external_refs: Vec::new(),
        };

        let mut table = SharedMeshResidency::new();
        table.acquire_baked_chunk(&dir, &m1, &baked_v1).unwrap();
        assert_eq!(table.stats().disk_load_count, 1);
        assert_eq!(table.stats().total_holder_count, 1);
        assert_eq!(table.stats().resident_vertex_bytes, 3 * 24);
        assert_eq!(table.stats().resident_index_bytes, 3 * 4);
        assert_eq!(table.stats().resident_total_bytes, 84);

        let arc_v1 = table.get_mesh_arc(&tri.mesh_hash).unwrap();
        table.acquire_baked_chunk(&dir, &m2, &baked_v2).unwrap();
        let arc_v2 = table.get_mesh_arc(&tri.mesh_hash).unwrap();
        assert!(Arc::ptr_eq(&arc_v1, &arc_v2));
        assert_eq!(table.stats().disk_load_count, 1);
        assert_eq!(table.stats().cache_reuse_count, 1);
        assert_eq!(table.stats().resident_mesh_count, 1);
        assert_eq!(table.stats().resident_chunk_count, 2);
        assert_eq!(table.stats().total_holder_count, 2);
        assert_eq!(table.stats().resident_total_bytes, 84);

        let rel1 = table.release_revision("rev-1");
        assert!(rel1.released);
        assert!(rel1.evicted_meshes.is_empty());
        assert_eq!(table.mesh_holder_count(&tri.mesh_hash), 1);
        assert!(table.get_mesh(&tri.mesh_hash).is_some());

        let rel2 = table.release_revision("rev-2");
        assert!(rel2.released);
        assert_eq!(rel2.evicted_meshes, vec![tri.mesh_hash.clone()]);
        assert_eq!(rel2.freed_total_bytes(), 84);
        assert!(table.is_empty());
        assert_eq!(table.stats().resident_total_bytes, 0);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn batch_acquire_dedups_and_rejects_malformed_or_oob_mesh() {
        let dir = temp_build_dir("oob_malformed");
        let valid = make_triangle_mesh("asset:ok", 0.0);
        write_mesh_file(&dir, &valid, &valid.mesh_hash);

        let c0 = ChunkCoord::new(0, 0);
        let c1 = ChunkCoord::new(1, 0);
        let mut shared = BTreeMap::new();
        shared.insert("asset:ok".to_string(), valid.mesh_hash.clone());
        let manifest = make_manifest("rev-batch", vec![c0, c1], shared);

        let b0 = BakedChunk {
            format_version: CHUNK_FORMAT_VERSION,
            chunk: c0,
            chunk_size: 256.0,
            instances: vec![make_instance("a", c0, "asset:ok", &valid.mesh_hash)],
            external_refs: Vec::new(),
        };
        let b1 = BakedChunk {
            format_version: CHUNK_FORMAT_VERSION,
            chunk: c1,
            chunk_size: 256.0,
            instances: vec![make_instance("b", c1, "asset:ok", &valid.mesh_hash)],
            external_refs: Vec::new(),
        };

        let mut table = SharedMeshResidency::new();
        let rep = table
            .acquire_baked_chunks(&dir, &manifest, [&b0, &b1])
            .unwrap();
        assert_eq!(rep.newly_loaded_meshes, vec![valid.mesh_hash.clone()]);
        assert_eq!(rep.reused_mesh_bindings, 1);
        assert_eq!(table.stats().disk_load_count, 1);
        assert_eq!(table.stats().total_holder_count, 2);

        // Corrupt mesh with out-of-bounds index (matching hash) must be rejected.
        let oob_vertices = vec![[0.0, 0.0, 0.0, 0.0, 1.0, 0.0]];
        let oob_indices = vec![0, 5, 0];
        let oob_hash = compute_shared_mesh_hash(&oob_vertices, &oob_indices);
        let oob_mesh = SharedMeshAsset {
            mesh_hash: oob_hash.clone(),
            asset_id: "asset:oob".to_string(),
            vertex_count: 1,
            index_count: 3,
            vertices: oob_vertices,
            indices: oob_indices,
        };
        write_mesh_file(&dir, &oob_mesh, &oob_hash);

        let err = load_and_validate_shared_mesh(&dir, &oob_hash).unwrap_err();
        assert_eq!(err.code, ErrorCode::VerificationFailed);

        // Malformed JSON `.vmesh` must be rejected with InternalError.
        let malformed_hash = "malformed_mesh_01";
        fs::write(shared_mesh_path(&dir, malformed_hash), "{ not valid json").unwrap();
        let err_json = load_and_validate_shared_mesh(&dir, malformed_hash).unwrap_err();
        assert_eq!(err_json.code, ErrorCode::InternalError);

        // Path traversal token must be rejected before filesystem lookup.
        let err_path = load_and_validate_shared_mesh(&dir, "../escape").unwrap_err();
        assert_eq!(err_path.code, ErrorCode::VerificationFailed);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn backfill_acquire_releases_cleanly_and_allows_later_full_primary_chunk_load() {
        let dir = temp_build_dir("backfill_partial_then_full");
        let mesh_b = make_triangle_mesh("asset:chunk_b", 0.0);
        let mesh_x = make_triangle_mesh("asset:crossing_x", 1.0);
        let mesh_y = make_triangle_mesh("asset:local_y", 2.0);
        write_mesh_file(&dir, &mesh_b, &mesh_b.mesh_hash);
        write_mesh_file(&dir, &mesh_x, &mesh_x.mesh_hash);
        // Intentionally do NOT write `mesh_y` yet to prove unrelated missing mesh does not block B.

        let c_a = ChunkCoord::new(0, 0);
        let c_b = ChunkCoord::new(1, 0);
        let mut shared = BTreeMap::new();
        shared.insert("asset:chunk_b".to_string(), mesh_b.mesh_hash.clone());
        shared.insert("asset:crossing_x".to_string(), mesh_x.mesh_hash.clone());
        shared.insert("asset:local_y".to_string(), mesh_y.mesh_hash.clone());
        let manifest = make_manifest("rev-backfill", vec![c_a, c_b], shared);

        let mut inst_x = make_instance("entity_x", c_a, "asset:crossing_x", &mesh_x.mesh_hash);
        inst_x.intersected_chunks = vec![c_a, c_b];
        let inst_y = make_instance("entity_y", c_a, "asset:local_y", &mesh_y.mesh_hash);

        let baked_a = BakedChunk {
            format_version: CHUNK_FORMAT_VERSION,
            chunk: c_a,
            chunk_size: 256.0,
            instances: vec![inst_x.clone(), inst_y],
            external_refs: Vec::new(),
        };
        let baked_b = BakedChunk {
            format_version: CHUNK_FORMAT_VERSION,
            chunk: c_b,
            chunk_size: 256.0,
            instances: vec![make_instance(
                "entity_b",
                c_b,
                "asset:chunk_b",
                &mesh_b.mesh_hash,
            )],
            external_refs: Vec::new(),
        };

        let mut table = SharedMeshResidency::new();
        let rep = table
            .acquire_baked_chunks_with_backfill(&dir, &manifest, [(&baked_b, [&inst_x])])
            .expect("partial chunk B with backfilled X must ignore missing unrelated mesh_y");
        assert_eq!(
            rep.newly_registered_chunks,
            vec![ChunkResidencyKey::new("rev-backfill", c_b)]
        );
        assert!(table.contains_chunk("rev-backfill", c_b));
        assert!(!table.contains_chunk("rev-backfill", c_a));
        assert!(table.contains_mesh(&mesh_b.mesh_hash));
        assert!(table.contains_mesh(&mesh_x.mesh_hash));
        assert!(!table.contains_mesh(&mesh_y.mesh_hash));
        assert_eq!(table.stats().resident_mesh_count, 2);
        assert_eq!(table.stats().resident_chunk_count, 1);
        assert_eq!(table.stats().disk_load_count, 2);
        assert_eq!(table.stats().resident_total_bytes, 2 * 84);

        // Acquiring full chunk A while mesh_y is still missing fails atomically without altering B.
        let stats_before_fail = table.stats();
        let err_a = table
            .acquire_baked_chunk(&dir, &manifest, &baked_a)
            .unwrap_err();
        assert_eq!(err_a.code, ErrorCode::IoError);
        assert_eq!(table.stats(), stats_before_fail);
        assert!(!table.contains_chunk("rev-backfill", c_a));

        // Once mesh_y is written, full chunk A acquires cleanly and reuses already-resident mesh_x.
        write_mesh_file(&dir, &mesh_y, &mesh_y.mesh_hash);
        let rep_a = table
            .acquire_baked_chunk(&dir, &manifest, &baked_a)
            .expect("full chunk A must succeed after mesh_y is available");
        assert_eq!(rep_a.newly_loaded_meshes, vec![mesh_y.mesh_hash.clone()]);
        assert_eq!(rep_a.reused_mesh_bindings, 1);
        assert_eq!(table.stats().resident_mesh_count, 3);
        assert_eq!(table.stats().resident_chunk_count, 2);
        assert_eq!(table.stats().disk_load_count, 3);
        assert_eq!(table.mesh_holder_count(&mesh_x.mesh_hash), 2);

        // Releasing B evicts mesh_b only; mesh_x remains held by A.
        let rel_b = table.release_chunk("rev-backfill", c_b);
        assert_eq!(rel_b.evicted_meshes, vec![mesh_b.mesh_hash.clone()]);
        assert!(table.contains_mesh(&mesh_x.mesh_hash));
        assert_eq!(table.mesh_holder_count(&mesh_x.mesh_hash), 1);

        // Releasing A evicts both mesh_x and mesh_y, returning totals to zero.
        let rel_a = table.release_chunk("rev-backfill", c_a);
        assert_eq!(rel_a.evicted_meshes.len(), 2);
        assert!(table.is_empty());
        assert_eq!(table.stats().resident_total_bytes, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
