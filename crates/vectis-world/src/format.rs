//! Baked `.vchunk` static instance table format, versioned `WorldManifest`,
//! provenance index persistence, and deterministic SHA-256 logic hashing.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vectis_math::{Aabb64, ChunkCoord, DVec3, Quat};
use vectis_protocol::{
    identity_rotation_xyzw, is_identity_rotation, EntityInitialParams, EntityPhysicsSpec,
    ErrorCode, LightKind, LocalLightSpec, PhysicsBackendKind, PhysicsBodyKind, PhysicsBodyState,
    PhysicsConfig, PhysicsContact, PhysicsWorldSpaceMode, ProtocolError, SnapshotEntityRecord,
    SourceLocation,
};

pub const CHUNK_FORMAT_VERSION: u32 = 1;

/// Static instance entry stored inside its primary `.vchunk` file.
/// Stores chunk-local f32 transform alongside canonical 64-bit world AABB/position
/// so rendering uploads `(chunk_origin - camera_origin)` in f64->f32 per frame without
/// rewriting static instances.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkStaticInstance {
    pub entity_id: String,
    pub home_chunk: ChunkCoord,
    pub intersected_chunks: Vec<ChunkCoord>,
    pub asset: String,
    pub mesh_hash: String,
    /// Position relative to `home_chunk.origin(chunk_size)` in meters.
    pub local_position: [f32; 3],
    pub world_position: DVec3,
    pub half_extents: DVec3,
    pub color: [f32; 3],
    pub aabb: Aabb64,
    /// Unit orientation quaternion `[x, y, z, w]` (omitted from JSON when identity for V0.2 compat).
    #[serde(
        default = "identity_rotation_xyzw",
        skip_serializing_if = "is_identity_rotation"
    )]
    pub rotation: [f64; 4],
    /// Optional authored physics specification preserved separately from runtime physics state.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics: Option<EntityPhysicsSpec>,
}

impl ChunkStaticInstance {
    pub fn to_snapshot_record(&self) -> SnapshotEntityRecord {
        SnapshotEntityRecord {
            entity_id: self.entity_id.clone(),
            home_chunk: self.home_chunk,
            intersected_chunks: self.intersected_chunks.clone(),
            asset: self.asset.clone(),
            mesh_hash: self.mesh_hash.clone(),
            position: self.world_position,
            half_extents: self.half_extents,
            color: self.color,
            aabb: self.aabb,
        }
    }

    /// Extract immutable authored initial parameters preserved independently of runtime physics.
    pub fn to_initial_params(&self) -> EntityInitialParams {
        EntityInitialParams {
            position: self.world_position,
            rotation: self.rotation,
            half_extents: self.half_extents,
            physics: self.physics.clone(),
        }
    }
}

/// Cross-chunk reference for large objects whose AABB straddles into a neighboring chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CrossChunkRef {
    pub entity_id: String,
    pub primary_chunk: ChunkCoord,
}

/// Baked `.vchunk` file representing one spatial cell's static instance table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BakedChunk {
    pub format_version: u32,
    pub chunk: ChunkCoord,
    pub chunk_size: f64,
    /// Primary instances owned by this chunk (sorted by `entity_id`).
    pub instances: Vec<ChunkStaticInstance>,
    /// References to large entities owned by neighboring chunks that overlap this cell.
    pub external_refs: Vec<CrossChunkRef>,
}

impl BakedChunk {
    pub fn file_name(chunk: ChunkCoord) -> String {
        format!("chunk_{}_{}.vchunk", chunk.x, chunk.z)
    }
}

/// Shared mesh descriptor stored independently from `.vchunk` so moving entities reuse geometry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SharedMeshAsset {
    pub mesh_hash: String,
    pub asset_id: String,
    pub vertex_count: u32,
    pub index_count: u32,
    /// Unit-box or asset-local vertex positions + normals.
    pub vertices: Vec<[f32; 6]>, // [px, py, pz, nx, ny, nz]
    pub indices: Vec<u32>,
}

/// Dependency record for incremental bake invalidation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyEntry {
    pub kind: String,
    pub name: String,
    pub path: PathBuf,
    pub sha256: String,
}

/// Published immutable version manifest (`revisions/<world_revision>/manifest.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldManifest {
    pub format_version: u32,
    pub world_revision: String,
    pub world_file: PathBuf,
    pub chunk_size: f64,
    pub units: String,
    pub sun_angle_deg: [f64; 2],
    pub layer_order: Vec<String>,
    /// Sorted list of all chunks containing at least one primary instance or external reference.
    pub chunks: Vec<ChunkCoord>,
    /// Map `"cx,cz"` -> relative `.vchunk` path inside `build_dir`.
    pub chunk_files: BTreeMap<String, PathBuf>,
    /// Map `entity_id` -> `home_chunk` for normalized equivalence verification.
    pub entity_chunk_index: BTreeMap<String, ChunkCoord>,
    /// Shared asset ID -> content-addressed mesh hash.
    pub shared_meshes: BTreeMap<String, String>,
    pub dependencies: Vec<DependencyEntry>,
    pub provenance_file: PathBuf,
    /// Optional world-level physics defaults authored in `.vworld` (omitted when absent for V0.2 compat).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics: Option<PhysicsConfig>,
    /// Effective local lights sorted ascending by `light_id` (omitted when empty for V0.1–V0.4 compat).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub lights: Vec<LocalLightSpec>,
    /// Optional authored sun angular half-radius in degrees for soft solar shadows (omitted when absent).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sun_angular_radius_deg: Option<f64>,
}

/// Persisted field provenance index (`revisions/<world_revision>/provenance.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceIndex {
    pub world_revision: String,
    /// Keyed by `entity_id` (or `"__world__"`) -> `field_path` -> `SourceLocation`.
    pub entries: BTreeMap<String, BTreeMap<String, SourceLocation>>,
}

impl ProvenanceIndex {
    pub fn lookup(&self, key: &str, field_path: &str) -> Option<&SourceLocation> {
        self.entries.get(key)?.get(field_path)
    }
}

/// Pointer file (`latest_revision.json`) flipped atomically after a revision is validated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatestRevisionPointer {
    pub world_revision: String,
}

pub fn chunk_key(chunk: ChunkCoord) -> String {
    format!("{},{}", chunk.x, chunk.z)
}

/// Load the latest published `WorldManifest` (or a specific `world_revision`) from `build_dir`.
pub fn load_world_manifest(
    build_dir: &Path,
    revision: Option<&str>,
) -> Result<WorldManifest, ProtocolError> {
    let rev = match revision {
        Some(r) => r.to_string(),
        None => {
            let ptr_path = build_dir.join("latest_revision.json");
            let raw = fs::read_to_string(&ptr_path).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::IoError,
                    format!("failed to read {}: {e}", ptr_path.display()),
                )
            })?;
            let ptr: LatestRevisionPointer = serde_json::from_str(&raw).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::InternalError,
                    format!("invalid latest_revision.json: {e}"),
                )
            })?;
            ptr.world_revision
        }
    };

    let manifest_path = build_dir.join("revisions").join(&rev).join("manifest.json");
    let raw = fs::read_to_string(&manifest_path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!(
                "failed to read world manifest {}: {e}",
                manifest_path.display()
            ),
        )
    })?;
    serde_json::from_str(&raw).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid world manifest {}: {e}", manifest_path.display()),
        )
    })
}

/// Load the provenance index for a specific published revision.
pub fn load_provenance_index(
    build_dir: &Path,
    world_revision: &str,
) -> Result<ProvenanceIndex, ProtocolError> {
    let path = build_dir
        .join("revisions")
        .join(world_revision)
        .join("provenance.json");
    let raw = fs::read_to_string(&path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read provenance index {}: {e}", path.display()),
        )
    })?;
    serde_json::from_str(&raw).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid provenance index {}: {e}", path.display()),
        )
    })
}

/// Load a baked `.vchunk` file referenced by `manifest`.
pub fn load_baked_chunk(
    build_dir: &Path,
    manifest: &WorldManifest,
    chunk: ChunkCoord,
) -> Result<Option<BakedChunk>, ProtocolError> {
    let key = chunk_key(chunk);
    let Some(rel_path) = manifest.chunk_files.get(&key) else {
        return Ok(None);
    };
    let full = build_dir.join(rel_path);
    let raw = fs::read_to_string(&full).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read baked chunk {}: {e}", full.display()),
        )
    })?;
    let parsed: BakedChunk = serde_json::from_str(&raw).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid baked chunk {}: {e}", full.display()),
        )
    })?;
    Ok(Some(parsed))
}

/// Deterministic SplitMix64 PRNG stepped strictly at fixed 60 Hz ticks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn from_seed(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn state(&self) -> u64 {
        self.state
    }
}

fn canonical_f64_bits(v: f64) -> [u8; 8] {
    let norm = if v == 0.0 { 0.0 } else { v };
    norm.to_bits().to_le_bytes()
}

fn canonical_f32_bits(v: f32) -> [u8; 4] {
    let norm = if v == 0.0 { 0.0 } else { v };
    norm.to_bits().to_le_bytes()
}

/// Compute the deterministic logic state hash covering ONLY canonical logical state:
/// - `tick`, `rng_state`
/// - effective global settings (`chunk_size`, `sun_angle_deg`)
/// - sorted logical resident chunk IDs
/// - sorted effective entities (persistent ID, chunk ownership, mesh hash, position, half_extents, color)
///
/// Explicitly EXCLUDES timings, runtime handles, memory addresses, `run_id`, and source file locations.
pub fn compute_logic_hash(
    tick: u64,
    rng_state: u64,
    chunk_size: f64,
    sun_angle_deg: [f64; 2],
    resident_chunks: &[ChunkCoord],
    entities: &[SnapshotEntityRecord],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_LOGIC_HASH_V1");
    hasher.update(tick.to_le_bytes());
    hasher.update(rng_state.to_le_bytes());
    hasher.update(canonical_f64_bits(chunk_size));
    hasher.update(canonical_f64_bits(sun_angle_deg[0]));
    hasher.update(canonical_f64_bits(sun_angle_deg[1]));

    let mut sorted_chunks = resident_chunks.to_vec();
    sorted_chunks.sort();
    sorted_chunks.dedup();
    hasher.update((sorted_chunks.len() as u64).to_le_bytes());
    for c in &sorted_chunks {
        hasher.update(c.x.to_le_bytes());
        hasher.update(c.z.to_le_bytes());
    }

    let mut sorted_entities: Vec<&SnapshotEntityRecord> = entities.iter().collect();
    sorted_entities.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
    hasher.update((sorted_entities.len() as u64).to_le_bytes());
    for e in sorted_entities {
        hasher.update((e.entity_id.len() as u64).to_le_bytes());
        hasher.update(e.entity_id.as_bytes());
        hasher.update(e.home_chunk.x.to_le_bytes());
        hasher.update(e.home_chunk.z.to_le_bytes());
        let mut ic = e.intersected_chunks.clone();
        ic.sort();
        hasher.update((ic.len() as u64).to_le_bytes());
        for c in &ic {
            hasher.update(c.x.to_le_bytes());
            hasher.update(c.z.to_le_bytes());
        }
        hasher.update((e.asset.len() as u64).to_le_bytes());
        hasher.update(e.asset.as_bytes());
        hasher.update((e.mesh_hash.len() as u64).to_le_bytes());
        hasher.update(e.mesh_hash.as_bytes());
        hasher.update(canonical_f64_bits(e.position.x));
        hasher.update(canonical_f64_bits(e.position.y));
        hasher.update(canonical_f64_bits(e.position.z));
        hasher.update(canonical_f64_bits(e.half_extents.x));
        hasher.update(canonical_f64_bits(e.half_extents.y));
        hasher.update(canonical_f64_bits(e.half_extents.z));
        hasher.update(canonical_f32_bits(e.color[0]));
        hasher.update(canonical_f32_bits(e.color[1]));
        hasher.update(canonical_f32_bits(e.color[2]));
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

fn backend_kind_tag(kind: PhysicsBackendKind) -> u8 {
    match kind {
        PhysicsBackendKind::Disabled => 0,
        PhysicsBackendKind::Jolt => 1,
    }
}

fn world_space_mode_tag(mode: PhysicsWorldSpaceMode) -> u8 {
    match mode {
        PhysicsWorldSpaceMode::Auto => 0,
        PhysicsWorldSpaceMode::WorldF64 => 1,
        PhysicsWorldSpaceMode::LocalOrigin => 2,
    }
}

fn body_kind_tag(kind: PhysicsBodyKind) -> u8 {
    match kind {
        PhysicsBodyKind::Static => 0,
        PhysicsBodyKind::Dynamic => 1,
        PhysicsBodyKind::Kinematic => 2,
    }
}

fn light_kind_tag(kind: LightKind) -> u8 {
    match kind {
        LightKind::Point => 0,
        LightKind::Spot => 1,
    }
}

#[allow(clippy::too_many_arguments)]
fn hash_v2_state_payload(
    hasher: &mut Sha256,
    tick: u64,
    rng_state: u64,
    chunk_size: f64,
    sun_angle_deg: [f64; 2],
    resident_chunks: &[ChunkCoord],
    entities: &[SnapshotEntityRecord],
    entity_rotations: &BTreeMap<String, [f64; 4]>,
    physics_config: &PhysicsConfig,
    entity_physics: &BTreeMap<String, PhysicsBodyState>,
    physics_contacts: &[PhysicsContact],
) {
    hasher.update(tick.to_le_bytes());
    hasher.update(rng_state.to_le_bytes());
    hasher.update(canonical_f64_bits(chunk_size));
    hasher.update(canonical_f64_bits(sun_angle_deg[0]));
    hasher.update(canonical_f64_bits(sun_angle_deg[1]));

    // Physics configuration.
    hasher.update([
        u8::from(physics_config.enabled),
        backend_kind_tag(physics_config.backend),
        world_space_mode_tag(physics_config.large_world_mode),
    ]);
    hasher.update(physics_config.fixed_dt_hz.to_le_bytes());
    hasher.update(physics_config.substeps.to_le_bytes());
    for g in physics_config.gravity {
        hasher.update(canonical_f64_bits(g));
    }

    let mut sorted_chunks = resident_chunks.to_vec();
    sorted_chunks.sort();
    sorted_chunks.dedup();
    hasher.update((sorted_chunks.len() as u64).to_le_bytes());
    for c in &sorted_chunks {
        hasher.update(c.x.to_le_bytes());
        hasher.update(c.z.to_le_bytes());
    }

    let mut sorted_entities: Vec<&SnapshotEntityRecord> = entities.iter().collect();
    sorted_entities.sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
    hasher.update((sorted_entities.len() as u64).to_le_bytes());
    for e in sorted_entities {
        hasher.update((e.entity_id.len() as u64).to_le_bytes());
        hasher.update(e.entity_id.as_bytes());
        hasher.update(e.home_chunk.x.to_le_bytes());
        hasher.update(e.home_chunk.z.to_le_bytes());
        let mut ic = e.intersected_chunks.clone();
        ic.sort();
        hasher.update((ic.len() as u64).to_le_bytes());
        for c in &ic {
            hasher.update(c.x.to_le_bytes());
            hasher.update(c.z.to_le_bytes());
        }
        hasher.update((e.asset.len() as u64).to_le_bytes());
        hasher.update(e.asset.as_bytes());
        hasher.update((e.mesh_hash.len() as u64).to_le_bytes());
        hasher.update(e.mesh_hash.as_bytes());
        hasher.update(canonical_f64_bits(e.position.x));
        hasher.update(canonical_f64_bits(e.position.y));
        hasher.update(canonical_f64_bits(e.position.z));
        hasher.update(canonical_f64_bits(e.half_extents.x));
        hasher.update(canonical_f64_bits(e.half_extents.y));
        hasher.update(canonical_f64_bits(e.half_extents.z));
        hasher.update(canonical_f32_bits(e.color[0]));
        hasher.update(canonical_f32_bits(e.color[1]));
        hasher.update(canonical_f32_bits(e.color[2]));

        let rot = entity_rotations
            .get(&e.entity_id)
            .copied()
            .unwrap_or_else(identity_rotation_xyzw);
        let q = Quat::from_xyzw(rot).canonicalize();
        hasher.update(canonical_f64_bits(q.x));
        hasher.update(canonical_f64_bits(q.y));
        hasher.update(canonical_f64_bits(q.z));
        hasher.update(canonical_f64_bits(q.w));

        match entity_physics.get(&e.entity_id) {
            None => hasher.update([0u8]),
            Some(st) => {
                hasher.update([
                    1u8,
                    body_kind_tag(st.body_kind),
                    u8::from(st.sleeping),
                    u8::from(st.grounded),
                ]);
                hasher.update(canonical_f64_bits(st.linear_velocity.x));
                hasher.update(canonical_f64_bits(st.linear_velocity.y));
                hasher.update(canonical_f64_bits(st.linear_velocity.z));
                hasher.update(canonical_f64_bits(st.angular_velocity.x));
                hasher.update(canonical_f64_bits(st.angular_velocity.y));
                hasher.update(canonical_f64_bits(st.angular_velocity.z));
                let mut contacts = st.contacts.clone();
                contacts.sort();
                contacts.dedup();
                hasher.update((contacts.len() as u64).to_le_bytes());
                for cid in &contacts {
                    hasher.update((cid.len() as u64).to_le_bytes());
                    hasher.update(cid.as_bytes());
                }
            }
        }
    }

    // Canonicalize and sort contacts deterministically.
    let mut sorted_contacts: Vec<PhysicsContact> = physics_contacts
        .iter()
        .map(|c| {
            if c.entity_a <= c.entity_b {
                c.clone()
            } else {
                PhysicsContact {
                    entity_a: c.entity_b.clone(),
                    entity_b: c.entity_a.clone(),
                    point: c.point,
                    normal: -c.normal,
                    penetration_depth: c.penetration_depth,
                    normal_impulse: c.normal_impulse,
                }
            }
        })
        .collect();
    sorted_contacts.sort_by(|a, b| {
        a.entity_a
            .cmp(&b.entity_a)
            .then_with(|| a.entity_b.cmp(&b.entity_b))
            .then_with(|| a.point.x.total_cmp(&b.point.x))
            .then_with(|| a.point.y.total_cmp(&b.point.y))
            .then_with(|| a.point.z.total_cmp(&b.point.z))
    });
    hasher.update((sorted_contacts.len() as u64).to_le_bytes());
    for c in &sorted_contacts {
        hasher.update((c.entity_a.len() as u64).to_le_bytes());
        hasher.update(c.entity_a.as_bytes());
        hasher.update((c.entity_b.len() as u64).to_le_bytes());
        hasher.update(c.entity_b.as_bytes());
        hasher.update(canonical_f64_bits(c.point.x));
        hasher.update(canonical_f64_bits(c.point.y));
        hasher.update(canonical_f64_bits(c.point.z));
        hasher.update(canonical_f64_bits(c.normal.x));
        hasher.update(canonical_f64_bits(c.normal.y));
        hasher.update(canonical_f64_bits(c.normal.z));
        hasher.update(canonical_f64_bits(c.penetration_depth));
        hasher.update(canonical_f64_bits(c.normal_impulse));
    }
}

/// Versioned deterministic logic hash (V0.3):
///
/// - When physics is disabled, all entity rotations are identity, and no runtime physics state or
///   contacts exist, delegates directly to [`compute_logic_hash`] (`VECTIS_LOGIC_HASH_V1`) so all
///   V0.1 and V0.2 worlds preserve bit-for-bit identical logic hashes.
/// - Otherwise hashes under `VECTIS_LOGIC_HASH_V2`, incorporating canonicalized entity rotations,
///   physics configuration, runtime rigid-body velocities/flags/contacts, and sorted contact pairs.
#[allow(clippy::too_many_arguments)]
pub fn compute_logic_hash_v2(
    tick: u64,
    rng_state: u64,
    chunk_size: f64,
    sun_angle_deg: [f64; 2],
    resident_chunks: &[ChunkCoord],
    entities: &[SnapshotEntityRecord],
    entity_rotations: &BTreeMap<String, [f64; 4]>,
    physics_config: &PhysicsConfig,
    entity_physics: &BTreeMap<String, PhysicsBodyState>,
    physics_contacts: &[PhysicsContact],
) -> String {
    let all_rotations_identity = entity_rotations.values().all(is_identity_rotation);
    if !physics_config.enabled
        && all_rotations_identity
        && entity_physics.is_empty()
        && physics_contacts.is_empty()
    {
        return compute_logic_hash(
            tick,
            rng_state,
            chunk_size,
            sun_angle_deg,
            resident_chunks,
            entities,
        );
    }

    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_LOGIC_HASH_V2");
    hash_v2_state_payload(
        &mut hasher,
        tick,
        rng_state,
        chunk_size,
        sun_angle_deg,
        resident_chunks,
        entities,
        entity_rotations,
        physics_config,
        entity_physics,
        physics_contacts,
    );

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Versioned deterministic logic hash (V0.5 / M25):
///
/// - When `lights.is_empty()`, delegates directly to [`compute_logic_hash_v2`] so all V0.1–V0.4
///   worlds without local lights preserve bit-for-bit identical logic hashes.
/// - When local lights are present, domain-separates under `VECTIS_LOGIC_HASH_V3` and hashes
///   all V2 canonical state plus every `LocalLightSpec` field sorted deterministically by `light_id`.
#[allow(clippy::too_many_arguments)]
pub fn compute_logic_hash_v3(
    tick: u64,
    rng_state: u64,
    chunk_size: f64,
    sun_angle_deg: [f64; 2],
    resident_chunks: &[ChunkCoord],
    entities: &[SnapshotEntityRecord],
    entity_rotations: &BTreeMap<String, [f64; 4]>,
    physics_config: &PhysicsConfig,
    entity_physics: &BTreeMap<String, PhysicsBodyState>,
    physics_contacts: &[PhysicsContact],
    lights: &[LocalLightSpec],
) -> String {
    if lights.is_empty() {
        return compute_logic_hash_v2(
            tick,
            rng_state,
            chunk_size,
            sun_angle_deg,
            resident_chunks,
            entities,
            entity_rotations,
            physics_config,
            entity_physics,
            physics_contacts,
        );
    }

    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_LOGIC_HASH_V3");
    hash_v2_state_payload(
        &mut hasher,
        tick,
        rng_state,
        chunk_size,
        sun_angle_deg,
        resident_chunks,
        entities,
        entity_rotations,
        physics_config,
        entity_physics,
        physics_contacts,
    );

    let mut sorted_lights: Vec<&LocalLightSpec> = lights.iter().collect();
    sorted_lights.sort_by(|a, b| a.light_id.cmp(&b.light_id));
    hasher.update((sorted_lights.len() as u64).to_le_bytes());
    for light in sorted_lights {
        hasher.update((light.light_id.len() as u64).to_le_bytes());
        hasher.update(light.light_id.as_bytes());
        hasher.update([light_kind_tag(light.kind)]);
        hasher.update(canonical_f64_bits(light.position.x));
        hasher.update(canonical_f64_bits(light.position.y));
        hasher.update(canonical_f64_bits(light.position.z));
        hasher.update(light.home_chunk.x.to_le_bytes());
        hasher.update(light.home_chunk.z.to_le_bytes());
        hasher.update(canonical_f32_bits(light.color[0]));
        hasher.update(canonical_f32_bits(light.color[1]));
        hasher.update(canonical_f32_bits(light.color[2]));
        hasher.update(canonical_f32_bits(light.intensity));
        hasher.update(canonical_f32_bits(light.range));
        match light.direction {
            None => hasher.update([0u8]),
            Some(dir) => {
                hasher.update([1u8]);
                hasher.update(canonical_f32_bits(dir[0]));
                hasher.update(canonical_f32_bits(dir[1]));
                hasher.update(canonical_f32_bits(dir[2]));
            }
        }
        match light.inner_cone_deg {
            None => hasher.update([0u8]),
            Some(v) => {
                hasher.update([1u8]);
                hasher.update(canonical_f32_bits(v));
            }
        }
        match light.outer_cone_deg {
            None => hasher.update([0u8]),
            Some(v) => {
                hasher.update([1u8]);
                hasher.update(canonical_f32_bits(v));
            }
        }
        hasher.update([u8::from(light.cast_shadows), u8::from(light.enabled)]);
        hasher.update(canonical_f32_bits(light.shadow_bias));
        hasher.update(canonical_f32_bits(light.source_radius));
        match light.fixture_entity.as_deref() {
            None => hasher.update([0u8]),
            Some(eid) => {
                hasher.update([1u8]);
                hasher.update((eid.len() as u64).to_le_bytes());
                hasher.update(eid.as_bytes());
            }
        }
    }

    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}
