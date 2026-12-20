//! Vectis meshlet page formats, integrity verification, realistic fixture
//! generation, and explicit CPU-readable collision sidecar separation.
//!
//! Matches `crates/vectis-baker/src/meshlet.rs` and
//! `crates/vectis-rhi-dx12/src/city/mesh.rs` byte-for-byte:
//! - Page max size: 65,536 bytes (64 KiB)
//! - Cluster record stride: 4,096 bytes (4 KiB), 1..=16 records per page
//! - Record layout:
//!   - [0..12]: local AABB min (3 x f32)
//!   - [12..16]: vertex count `n` (u32, 1..=64)
//!   - [16..28]: local AABB max (3 x f32)
//!   - [28..32]: triangle count `t` (u32, 1..=64)
//!   - Vertex area starting at 32: 64 × 36 B (VMS1), 60 × 60 B (VMS2) or 59 × 64 B (VMS3)
//!   - Up to 64 local triangles ([u8; 3] + pad 0), followed by zero padding
//!   - [4092..4096]: VMS1, VMS2 or VMS3 magic footer

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;

pub const PAGE_BYTES: usize = 65_536;
pub const CLUSTER_BYTES: usize = 4_096;
pub const MAX_CLUSTERS_PER_PAGE: usize = 16;
pub const CLUSTER_MAGIC: &[u8; 4] = b"VMS1";
pub const CLUSTER_MAGIC_V2: &[u8; 4] = b"VMS2";
pub const CLUSTER_MAGIC_V3: &[u8; 4] = b"VMS3";

/// Compute lowercase hex SHA-256 matching `vectis_world::sha256_hex`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Level-of-detail role of a meshlet page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PageLod {
    Coarse,
    Fine,
}

/// A validated meshlet page summary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedPage {
    pub sha256: String,
    pub byte_len: usize,
    pub clusters: u32,
    pub total_vertices: u32,
    pub total_triangles: u32,
}

/// Validate a raw meshlet page buffer against the exact cluster invariants enforced
/// in `crates/vectis-rhi-dx12/src/city/mesh.rs`.
pub fn validate_meshlet_page(expected_sha256: Option<&str>, data: &[u8]) -> Result<ValidatedPage> {
    ensure!(
        !data.is_empty() && data.len() <= PAGE_BYTES && data.len().is_multiple_of(CLUSTER_BYTES),
        "invalid meshlet page size {} (must be non-empty multiple of {} <= {})",
        data.len(),
        CLUSTER_BYTES,
        PAGE_BYTES
    );

    let actual_sha = sha256_hex(data);
    if let Some(expected) = expected_sha256 {
        ensure!(
            actual_sha == expected,
            "meshlet page SHA-256 mismatch: expected {expected}, got {actual_sha}"
        );
    }

    let mut total_vertices = 0u32;
    let mut total_triangles = 0u32;
    let clusters = (data.len() / CLUSTER_BYTES) as u32;

    for (cluster_idx, record) in data.as_chunks::<CLUSTER_BYTES>().0.iter().enumerate() {
        let footer = &record[4092..4096];
        let (max_verts, tri_base) = if footer == CLUSTER_MAGIC_V3 {
            (59u32, 32 + 64 * 59)
        } else if footer == CLUSTER_MAGIC_V2 {
            (60u32, 32 + 60 * 60)
        } else if footer == CLUSTER_MAGIC {
            (64u32, 32 + 36 * 64)
        } else {
            bail!("bad VMS1/VMS2/VMS3 footer in cluster {cluster_idx}");
        };
        let word = |off: usize| u32::from_le_bytes(record[off..off + 4].try_into().unwrap());
        let n = word(12);
        let t = word(28);
        ensure!(
            (1..=max_verts).contains(&n) && (1..=64).contains(&t),
            "bad cluster counts in cluster {cluster_idx}: verts={n}, tris={t}"
        );
        for tri in 0..t as usize {
            let p = tri_base + 4 * tri;
            for &v in &record[p..p + 3] {
                ensure!(
                    u32::from(v) < n,
                    "bad local triangle vertex {v} >= {n} in cluster {cluster_idx} tri {tri}"
                );
            }
        }
        total_vertices += n;
        total_triangles += t;
    }

    Ok(ValidatedPage {
        sha256: actual_sha,
        byte_len: data.len(),
        clusters,
        total_vertices,
        total_triangles,
    })
}

#[test]
fn meshlet_page_layout_limits_follow_each_footer() {
    for (magic, limit, tri_base) in [
        (b"VMS1", 64u8, 2336),
        (b"VMS2", 60, 3632),
        (b"VMS3", 59, 3808),
    ] {
        let mut data = [0; CLUSTER_BYTES];
        data[4092..].copy_from_slice(magic);
        data[12] = limit;
        data[28] = 64;
        let last_index = tri_base + 4 * 63 + 2;
        data[last_index] = limit - 1;
        let valid = validate_meshlet_page(None, &data).unwrap();
        assert_eq!(valid.total_vertices, u32::from(limit));
        data[last_index] = limit;
        assert!(validate_meshlet_page(None, &data).is_err());
        data[12] += 1;
        assert!(validate_meshlet_page(None, &data).is_err());
    }
}

/// Immutable meshlet page fixture with spatial/chunk metadata for M17 evaluation.
#[derive(Clone, Debug)]
pub struct MeshletPageFixture {
    pub page_id: String,
    pub sha256: String,
    pub chunk: [i32; 2],
    pub archetype: String,
    pub page_index: u32,
    pub lod: PageLod,
    pub clusters: u32,
    pub bytes: Arc<[u8]>,
}

/// Deterministic PRNG (SplitMix64) for reproducible meshlet page synthesis.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x5645_4354_4953_4d31)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Generate a valid, realistic VMS1 meshlet page with structured architectural
/// geometry (grid-snapped facade quads, balconies, mullions) so compression
/// ratios mirror real Vectis baked `.vpage` assets.
pub fn generate_synthetic_meshlet_page(
    seed: u64,
    chunk: [i32; 2],
    archetype: impl Into<String>,
    page_index: u32,
    lod: PageLod,
    cluster_count: usize,
) -> Result<MeshletPageFixture> {
    ensure!(
        (1..=MAX_CLUSTERS_PER_PAGE).contains(&cluster_count),
        "cluster_count must be 1..={MAX_CLUSTERS_PER_PAGE}, got {cluster_count}"
    );
    let archetype = archetype.into();
    let mut rng = SplitMix64::new(seed);
    let mut page = Vec::with_capacity(cluster_count * CLUSTER_BYTES);

    for c in 0..cluster_count {
        let mut record = vec![0u8; CLUSTER_BYTES];
        // Structured grid of vertices resembling real architectural facades:
        // 40..64 vertices and 36..64 triangles per cluster.
        let vert_count: usize = if lod == PageLod::Coarse {
            16 + (rng.next_u64() as usize % 24)
        } else {
            48 + (rng.next_u64() as usize % 17)
        };
        let tri_count: usize = if lod == PageLod::Coarse {
            12 + (rng.next_u64() as usize % 24)
        } else {
            44 + (rng.next_u64() as usize % 21)
        };

        let base_x = (chunk[0] as f32) * 0.25 + (c as f32) * 0.5;
        let base_y = (page_index as f32) * 2.0 + (c as f32) * 0.125;
        let base_z = (chunk[1] as f32) * 0.25;

        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        let primitive = (c % 4) as u32;

        // Quantized normals for architectural planes (+/-X, +/-Y, +/-Z).
        const NORMALS: [[f32; 3]; 6] = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let normal = NORMALS[(c + seed as usize) % NORMALS.len()];

        for v in 0..vert_count {
            let col = (v % 8) as f32;
            let row = (v / 8) as f32;
            // Slight deterministic architectural variation per archetype/seed.
            let jitter = (rng.next_f32() - 0.5) * 0.02;
            let pos = [
                base_x + col * 0.25 + jitter,
                base_y + row * 0.35 + jitter * 0.5,
                base_z + ((v & 1) as f32) * 0.08 + jitter,
            ];
            let uv = [col * 0.125, row * 0.125];
            for axis in 0..3 {
                lo[axis] = lo[axis].min(pos[axis]);
                hi[axis] = hi[axis].max(pos[axis]);
            }
            let off = 32 + v * 36;
            for (k, val) in pos.into_iter().chain(normal).chain(uv).enumerate() {
                record[off + k * 4..off + k * 4 + 4].copy_from_slice(&val.to_le_bytes());
            }
            record[off + 32..off + 36].copy_from_slice(&primitive.to_le_bytes());
        }

        // Write header AABB + counts.
        for axis in 0..3 {
            record[axis * 4..axis * 4 + 4].copy_from_slice(&lo[axis].to_le_bytes());
            record[16 + axis * 4..20 + axis * 4].copy_from_slice(&hi[axis].to_le_bytes());
        }
        record[12..16].copy_from_slice(&(vert_count as u32).to_le_bytes());
        record[28..32].copy_from_slice(&(tri_count as u32).to_le_bytes());

        // Write local triangles referencing valid vertices [0..vert_count).
        for t in 0..tri_count {
            let a = (t % vert_count) as u8;
            let b = ((t + 1) % vert_count) as u8;
            let c_idx = ((t + 2) % vert_count) as u8;
            let off = 32 + 36 * 64 + t * 4;
            record[off] = a;
            record[off + 1] = b;
            record[off + 2] = c_idx;
            record[off + 3] = 0;
        }

        record[4092..4096].copy_from_slice(CLUSTER_MAGIC);
        page.extend_from_slice(&record);
    }

    let valid = validate_meshlet_page(None, &page)?;
    let page_id = format!("{archetype}.{page_index}");
    Ok(MeshletPageFixture {
        page_id,
        sha256: valid.sha256,
        chunk,
        archetype,
        page_index,
        lod,
        clusters: valid.clusters,
        bytes: Arc::from(page),
    })
}

/// Load real baked `.vpage` files from a Vectis `shared/meshlets` directory and
/// validate every single one against its filename SHA-256 and cluster invariants.
pub fn load_vpage_directory(dir: &Path) -> Result<Vec<MeshletPageFixture>> {
    ensure!(
        dir.is_dir(),
        "meshlet directory not found: {}",
        dir.display()
    );
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("read_dir {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("vpage") {
            paths.push(path);
        }
    }
    paths.sort();
    if paths.is_empty() {
        bail!("no .vpage files found in {}", dir.display());
    }

    let mut pages = Vec::with_capacity(paths.len());
    for (idx, path) in paths.into_iter().enumerate() {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .context("invalid .vpage filename")?
            .to_owned();
        let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        let valid = validate_meshlet_page(Some(&stem), &bytes)
            .with_context(|| format!("validating {}", path.display()))?;
        let lod = if valid.clusters <= 2 {
            PageLod::Coarse
        } else {
            PageLod::Fine
        };
        pages.push(MeshletPageFixture {
            page_id: stem.clone(),
            sha256: valid.sha256,
            chunk: [(idx % 8) as i32, ((idx / 8) % 8) as i32],
            archetype: format!("v02_baked_{idx:03}"),
            page_index: idx as u32,
            lod,
            clusters: valid.clusters,
            bytes: Arc::from(bytes),
        });
    }
    Ok(pages)
}

/// CPU-readable collision geometry sidecar.
///
/// Per M17 design: geometry/meshlet pages move through the 5-way GPU streaming
/// evaluation while collision geometry ALWAYS retains a CPU-readable copy so
/// physics (M12-M16) never stalls on GPU readback or GPU page eviction.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CollisionShapeRecord {
    pub entity_id: String,
    pub chunk: [i32; 2],
    pub center: [f64; 3],
    pub half_extents: [f32; 3],
}

#[derive(Clone, Debug, Default)]
pub struct CpuCollisionStore {
    chunks: BTreeMap<[i32; 2], Arc<Vec<CollisionShapeRecord>>>,
}

impl CpuCollisionStore {
    pub fn insert_chunk(&mut self, chunk: [i32; 2], shapes: Vec<CollisionShapeRecord>) {
        self.chunks.insert(chunk, Arc::new(shapes));
    }

    pub fn chunk_shapes(&self, chunk: [i32; 2]) -> Option<Arc<Vec<CollisionShapeRecord>>> {
        self.chunks.get(&chunk).cloned()
    }

    /// Perform an immediate CPU AABB overlap query without touching any GPU
    /// resource or DirectStorage queue.
    pub fn query_aabb(&self, min: [f64; 3], max: [f64; 3]) -> Vec<String> {
        let mut hits = Vec::new();
        for shapes in self.chunks.values() {
            for s in shapes.iter() {
                let s_min = [
                    s.center[0] - f64::from(s.half_extents[0]),
                    s.center[1] - f64::from(s.half_extents[1]),
                    s.center[2] - f64::from(s.half_extents[2]),
                ];
                let s_max = [
                    s.center[0] + f64::from(s.half_extents[0]),
                    s.center[1] + f64::from(s.half_extents[1]),
                    s.center[2] + f64::from(s.half_extents[2]),
                ];
                let overlaps = (0..3).all(|i| s_min[i] <= max[i] && s_max[i] >= min[i]);
                if overlaps {
                    hits.push(s.entity_id.clone());
                }
            }
        }
        hits.sort();
        hits
    }

    pub fn total_shapes(&self) -> usize {
        self.chunks.values().map(|v| v.len()).sum()
    }
}
