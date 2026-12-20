//! Derived cluster hierarchies for an opt-in renderer. The baked world and
//! its original meshlet chains remain the source of truth for all other views.
#[cfg(test)]
mod gpu_test;

use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};
use vectis_baker::{
    cluster_lod,
    meshlet::{
        CLUSTERS_PER_PAGE, CLUSTER_BYTES, CLUSTER_MAGIC, CLUSTER_MAX_TRIS, CLUSTER_MAX_VERTS,
        COLORED_CLUSTER_MAGIC, COLORED_CLUSTER_MAX_VERTS,
    },
};
use vectis_render::scene::{ClusterNode, ClusterPage, Library};
use vectis_world::{
    load_and_validate_geometry_asset, load_and_validate_material_asset, sha256_hex, AlphaMode,
};

// Bump on changes to simplification, node semantics or cluster packing.
const VERSION: u32 = 4;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    // Fingerprint of the geometry, ordered *original* page chain and alpha policy.
    source: String,
    pages: Vec<String>,
    bounds: Vec<ClusterPage>,
    // Empty for flat meshes, including fully alpha-tested meshes.
    nodes: Vec<ClusterNode>,
}

fn digest(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

fn page_bounds(bytes: &[u8]) -> Result<ClusterPage> {
    let (records, tail) = bytes.as_chunks::<CLUSTER_BYTES>();
    ensure!(
        tail.is_empty() && (1..=CLUSTERS_PER_PAGE).contains(&records.len()),
        "invalid meshlet page size"
    );
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for record in records {
        // VMS1, VMS2 and VMS3 share their first 32 bytes.
        let word = |i: usize| u32::from_le_bytes(record[i..i + 4].try_into().unwrap());
        let limit = if record.ends_with(CLUSTER_MAGIC) {
            CLUSTER_MAX_VERTS
        } else if record.ends_with(COLORED_CLUSTER_MAGIC) {
            COLORED_CLUSTER_MAX_VERTS
        } else {
            ensure!(record.ends_with(b"VMS1"), "bad meshlet magic");
            64
        };
        ensure!(
            (1..=limit as u32).contains(&word(12))
                && (1..=CLUSTER_MAX_TRIS as u32).contains(&word(28)),
            "bad meshlet counts"
        );
        for axis in 0..3 {
            let min = f32::from_bits(word(4 * axis));
            let max = f32::from_bits(word(16 + 4 * axis));
            ensure!(
                min.is_finite() && max.is_finite() && min <= max,
                "bad meshlet bounds"
            );
            lo[axis] = lo[axis].min(min);
            hi[axis] = hi[axis].max(max);
        }
    }
    let center = std::array::from_fn(|i| lo[i].midpoint(hi[i]));
    // Keep both endpoints enclosed after rounding the midpoint to f32.
    let extent = std::array::from_fn(|i| {
        let r = (center[i] - lo[i]).max(hi[i] - center[i]);
        if center[i] - r > lo[i] || center[i] + r < hi[i] {
            r.next_up()
        } else {
            r
        }
    });
    Ok(ClusterPage {
        center,
        extent,
        count: records.len() as u32,
    })
}

impl Entry {
    fn validate(&self, source: &str, original: &[String], alpha: bool) -> Result<()> {
        ensure!(self.source == source, "stale LOD metadata");
        ensure!(
            !self.pages.is_empty()
                && self.pages.len() == self.bounds.len()
                && self.pages.iter().all(|s| digest(s)),
            "invalid LOD page chain"
        );
        for (index, page) in self.bounds.iter().enumerate() {
            ensure!(
                page.center.iter().all(|v| v.is_finite())
                    && page.extent.iter().all(|v| v.is_finite() && *v >= 0.)
                    && (1..=CLUSTERS_PER_PAGE as u32).contains(&page.count)
                    && (index + 1 == self.bounds.len() || page.count as usize == CLUSTERS_PER_PAGE),
                "invalid LOD page bounds or count"
            );
        }
        if self.nodes.is_empty() {
            ensure!(self.pages == original, "changed flat meshlet chain");
            return Ok(());
        }
        ensure!(
            !alpha
                && self.nodes.len() <= 65535 * 32
                && self.nodes.len() == self.bounds.iter().map(|p| p.count as usize).sum::<usize>()
                && self.nodes.iter().any(|n| n.level > 0),
            "invalid LOD node count or material"
        );

        // Groups can span pages. Their representatives are in breadth-first
        // order, with all roots first and the children of each parent adjacent.
        let mut offset = 0;
        let mut previous_parent = None;
        for group in self.nodes.chunk_by(|a, b| a.group == b.group) {
            let node = &group[0];
            ensure!(
                node.group as usize == offset
                    && node.parent >= previous_parent
                    && (node.level != 0 || group.len() == 1)
                    && group.iter().all(|n| n.center == node.center
                        && n.radius == node.radius
                        && n.error == node.error
                        && n.level == node.level
                        && n.parent == node.parent),
                "invalid LOD group"
            );
            offset += group.len();
            previous_parent = node.parent;
            ensure!(
                node.center.iter().all(|x| x.is_finite())
                    && node.radius.is_finite()
                    && node.radius >= 0.
                    && node.error.is_finite()
                    && node.error >= 0.
                    && (node.level as usize) < self.nodes.len()
                    && (node.level == 0) == (node.error == 0.),
                "invalid LOD bound or error"
            );
            if let Some(id) = node.parent {
                // Every edge must point to an earlier representative, ruling out cycles.
                ensure!(id < node.group, "bad LOD parent index");
                let parent = &self.nodes[id as usize];
                ensure!(
                    parent.group == id && parent.level > node.level && parent.error > node.error,
                    "non-monotone LOD parent"
                );
                let distance = node
                    .center
                    .iter()
                    .zip(parent.center)
                    .map(|(x, y)| (x - y).powi(2))
                    .sum::<f32>()
                    .sqrt();
                ensure!(
                    distance + node.radius <= parent.radius + 1e-5 * parent.radius.max(1.),
                    "LOD parent does not cover child"
                );
            }
        }
        Ok(())
    }

    fn load(index: &Path, source: &str, original: &[String], alpha: bool) -> Result<Self> {
        // The checksum covers the ordered output hashes and page bounds.
        // The renderer verifies page payloads only when selected for upload.
        let entry: Self = read_index(index)?;
        entry.validate(source, original, alpha)?;
        Ok(entry)
    }
}

fn save_index(path: &Path, value: &impl Serialize) -> Result<()> {
    let data = serde_json::to_vec(value)?;
    let mut bytes = sha256_hex(&data).into_bytes();
    bytes.extend(data);
    publish(path, &bytes)
}

fn read_index<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
    let bytes = fs::read(path)?;
    let (checksum, data) = bytes.split_at_checked(64).context("short LOD metadata")?;
    ensure!(
        checksum == sha256_hex(data).as_bytes(),
        "LOD metadata checksum mismatch"
    );
    Ok(serde_json::from_slice(data)?)
}

// A sibling rename is atomic even when a second viewer opens the same cache.
fn publish(path: &Path, data: &[u8]) -> Result<()> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let (temp, mut file) = loop {
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_file_name(format!(".lod-{}-{id}.tmp", std::process::id()));
        match fs::File::create_new(&temp) {
            Ok(file) => break (temp, file),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.into()),
        }
    };
    let result = (|| -> std::io::Result<()> {
        file.write_all(data)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result.with_context(|| format!("publish {}", path.display()))
}

fn generate(
    root: &Path,
    directory: &Path,
    geometry: &str,
    source: &str,
    original: &[String],
    protected: &[bool],
) -> Result<Entry> {
    let alpha = fully_protected(protected);
    let mut entry = Entry {
        source: source.to_owned(),
        pages: Vec::new(),
        bounds: Vec::new(),
        nodes: Vec::new(),
    };
    let mut tree = cluster_lod::Hierarchy::default();
    if !alpha {
        let asset = load_and_validate_geometry_asset(root, geometry)?.asset;
        if !asset.indices.is_empty() {
            tree = cluster_lod::build_filtered(&asset, |slot| {
                protected.is_empty() || protected.get(slot) == Some(&false)
            })?;
        }
    }
    if !tree.nodes.iter().any(|n| n.level > 0) {
        entry.pages = original.to_vec();
        for hash in original {
            let path = directory.join(format!("{hash}.vpage"));
            let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            ensure!(sha256_hex(&bytes) == *hash, "corrupt meshlet page {hash}");
            entry.bounds.push(page_bounds(&bytes)?);
        }
        entry.validate(source, original, alpha)?;
        return Ok(entry);
    }
    entry.nodes = tree
        .nodes
        .into_iter()
        .map(|n| ClusterNode {
            group: n.group,
            center: n.center,
            radius: n.radius,
            error: n.error,
            parent: n.parent,
            level: n.level,
        })
        .collect();
    for bytes in &tree.pages {
        entry.pages.push(sha256_hex(bytes));
        entry.bounds.push(page_bounds(bytes)?);
    }
    entry.validate(source, original, alpha)?;
    for (hash, bytes) in entry.pages.iter().zip(&tree.pages) {
        let path = directory.join(format!("{hash}.vpage"));
        if !fs::read(&path).is_ok_and(|cached| cached == *bytes) {
            publish(&path, bytes)?;
        }
    }
    Ok(entry)
}

fn fully_protected(slots: &[bool]) -> bool {
    !slots.is_empty() && slots.iter().all(|&v| v)
}

// Bindings for the same geometry can assign different materials. Preserve a
// slot for every instance if any binding requires exact coverage there.
fn merge_coverage(slots: &mut Vec<bool>, materials: &[String], alpha: &BTreeSet<String>) {
    slots.resize(slots.len().max(materials.len()), false);
    for (slot, hash) in slots.iter_mut().zip(materials) {
        *slot |= alpha.contains(hash);
    }
}

fn alpha_slots(lib: &Library, cache: &Path) -> Result<BTreeMap<String, Vec<bool>>> {
    // Materials are immutable by hash. Avoid reopening every small .vmat on a warm run.
    let materials = &lib.catalog.materials;
    let key = sha256_hex(&serde_json::to_vec(&materials.keys().collect::<Vec<_>>())?);
    let index = cache.join(format!("alpha-{key}.index"));
    let alpha = match read_index::<BTreeSet<String>>(&index) {
        Ok(set) if set.iter().all(|hash| materials.contains_key(hash)) => set,
        _ => {
            let mut set = BTreeSet::new();
            for hash in materials.keys() {
                let (material, _) = load_and_validate_material_asset(&lib.root, hash)?;
                if material.alpha_mode != AlphaMode::Opaque {
                    set.insert(hash.clone());
                }
            }
            save_index(&index, &set)?;
            set
        }
    };
    let mut slots = BTreeMap::new();
    for (asset, binding) in &lib.catalog.assets {
        for hash in std::iter::once(&binding.geometry_hash).chain(lib.far.get(asset)) {
            merge_coverage(
                slots.entry(hash.clone()).or_default(),
                &binding.submesh_materials,
                &alpha,
            );
        }
    }
    Ok(slots)
}

// The warm path opens hundreds of small, independent records. Read and
// validate them in bounded batches, keeping publication and repairs ordered.
fn read_batch(
    batch: &[(&String, &u32)],
    pages: &[Vec<String>],
    coverage: &BTreeMap<String, Vec<bool>>,
    cache: &Path,
) -> Result<Vec<(String, Option<Entry>)>> {
    let read = |&(geometry, &key): &(&String, &u32)| -> Result<_> {
        let original = &pages[key as usize];
        ensure!(
            digest(geometry) && original.iter().all(|hash| digest(hash)),
            "invalid LOD source hash"
        );
        let protected = coverage.get(geometry).map_or(&[][..], Vec::as_slice);
        let source = sha256_hex(&serde_json::to_vec(&(geometry, original, protected))?);
        let index = cache.join(format!("{source}.lod"));
        let entry = Entry::load(&index, &source, original, fully_protected(protected)).ok();
        Ok((source, entry))
    };
    if batch.len() < 32 {
        return batch.iter().map(read).collect();
    }
    let workers = std::thread::available_parallelism()
        .map_or(4, usize::from)
        .min(8);
    std::thread::scope(|scope| {
        let workers = batch
            .chunks(batch.len().div_ceil(workers))
            .map(|part| scope.spawn(move || part.iter().map(read).collect::<Result<Vec<_>>>()))
            .collect::<Vec<_>>();
        let mut entries = Vec::with_capacity(batch.len());
        for worker in workers {
            entries.extend(
                worker
                    .join()
                    .map_err(|_| anyhow::anyhow!("LOD cache reader panicked"))??,
            );
        }
        Ok(entries)
    })
}

pub fn prepare(library: &mut Library) -> Result<()> {
    // A generator change also invalidates cached decisions for unmodified
    // geometry, including meshes that could not previously be simplified.
    let generator = sha256_hex(include_bytes!("../../vectis-baker/src/cluster_lod.rs"));
    let cache = library.root.join(format!(
        "shared/cluster_lod/v{VERSION}-{}",
        &generator[..16]
    ));
    let directory = library.root.join("shared/meshlets");
    fs::create_dir_all(&cache)?;
    fs::create_dir_all(&directory)?;
    let coverage = alpha_slots(library, &cache)?;
    let mut skipped = 0;
    let mut mixed = 0;
    let mut hits = 0;
    let mut built = 0usize;
    let mut reduced = 0;
    let mut levels = 0;
    let mut clusters = 0;
    let mut leaves = 0usize;
    let mut adaptive = 0usize;
    let keys: Vec<_> = library.mesh_keys.iter().collect();
    for batch in keys.chunks(256) {
        let entries = read_batch(batch, &library.mesh_pages, &coverage, &cache)?;
        for (&(geometry, &key), (source, cached)) in batch.iter().zip(entries) {
            let key = key as usize;
            let protected = coverage.get(geometry).map_or(&[][..], Vec::as_slice);
            skipped += usize::from(fully_protected(protected));
            let entry = match cached {
                Some(entry) => {
                    hits += 1;
                    entry
                }
                None => {
                    if built.is_multiple_of(128) && std::env::var_os("VECTIS_STARTUP_LOG").is_some()
                    {
                        eprintln!(
                            "  Rebuilding cluster LOD ({} of {} checked, {built} rebuilt)",
                            hits + built,
                            keys.len()
                        );
                    }
                    let index = cache.join(format!("{source}.lod"));
                    let entry = generate(
                        &library.root,
                        &directory,
                        geometry,
                        &source,
                        &library.mesh_pages[key],
                        protected,
                    )
                    .with_context(|| format!("build cluster LOD for {geometry}"))?;
                    // Publish metadata last. Interrupted writes leave the old entry
                    // readable, or a cache miss repaired by the next run.
                    save_index(&index, &entry)?;
                    built += 1;
                    entry
                }
            };
            library.cluster_pages[key] = entry.bounds;
            if entry.nodes.is_empty() {
                leaves += library.cluster_pages[key]
                    .iter()
                    .map(|p| p.count as usize)
                    .sum::<usize>();
            } else {
                for n in &entry.nodes {
                    if n.level == 0 {
                        leaves += 1;
                        adaptive += usize::from(n.parent.is_some());
                    }
                }
            }
            if let Some(level) = entry.nodes.iter().map(|n| n.level).max() {
                levels = levels.max(level + 1);
                clusters += entry.nodes.len();
                reduced += 1;
                mixed += usize::from(protected.contains(&true));
                library.mesh_pages[key] = entry.pages;
            }
            library.cluster_lods[key] = entry.nodes;
        }
    }
    eprintln!(
        "Cluster LOD: {reduced}/{} geometries, {clusters} meshlets, {levels} levels max, {built} built, {hits} cached, {mixed} mixed reduced, {skipped} fully alpha skipped, {adaptive}/{leaves} leaves with LOD",
        library.mesh_keys.len()
    );
    Ok(())
}

#[cfg(test)]
fn sample_page(count: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; count * CLUSTER_BYTES];
    for (i, record) in bytes
        .as_chunks_mut::<CLUSTER_BYTES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let min = -(i as f32);
        record[..4].copy_from_slice(&min.to_le_bytes());
        record[12..16].copy_from_slice(&3u32.to_le_bytes());
        record[16..20].copy_from_slice(&2f32.to_le_bytes());
        record[28..32].copy_from_slice(&1u32.to_le_bytes());
        let magic = [b"VMS1", CLUSTER_MAGIC, COLORED_CLUSTER_MAGIC][i % 3];
        record[CLUSTER_BYTES - 4..].copy_from_slice(magic);
    }
    bytes
}

#[test]
fn cluster_cache_parallel_reads_preserve_order_and_isolate_misses() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let keys: BTreeMap<_, _> = (0..41u32).map(|i| (sha256_hex(&[i as u8]), i)).collect();
    let batch: Vec<_> = keys.iter().collect();
    let pages: Vec<_> = (0..41u8).map(|i| vec![sha256_hex(&[1, i])]).collect();
    let coverage = BTreeMap::new();
    let mut sources = Vec::new();
    for (i, &(geometry, &key)) in batch.iter().enumerate() {
        let original = &pages[key as usize];
        let source = sha256_hex(&serde_json::to_vec(&(geometry, original, [false; 0]))?);
        let path = tmp.path().join(format!("{source}.lod"));
        sources.push(source.clone());
        match i {
            2 => continue,
            34 => fs::write(path, b"truncated")?,
            _ => save_index(
                &path,
                &Entry {
                    source,
                    pages: original.clone(),
                    bounds: vec![page_bounds(&sample_page(1))?],
                    nodes: vec![],
                },
            )?,
        }
    }
    let loaded = read_batch(&batch, &pages, &coverage, tmp.path())?;
    assert_eq!(loaded.len(), batch.len());
    for (i, (source, entry)) in loaded.into_iter().enumerate() {
        assert_eq!(sources[i], source);
        assert_eq!(entry.is_none(), matches!(i, 2 | 34));
    }
    Ok(())
}

#[test]
fn cluster_cache_unions_only_alpha_slots_of_shared_bindings() {
    let alpha = BTreeSet::from(["glass".into(), "mask".into()]);
    let mut protected = vec![];
    for binding in [["wall", "glass", "wall"], ["mask", "wall", "wall"]] {
        merge_coverage(&mut protected, &binding.map(str::to_owned), &alpha);
    }
    assert_eq!(protected, [true, true, false]);
    assert!(!fully_protected(&protected));
    assert!(fully_protected(&[true, true]));
    assert!(!fully_protected(&[]));
}

#[test]
fn cluster_cache_uses_original_alpha_pages_without_warm_payload_reads() -> Result<()> {
    let tmp = tempfile::tempdir()?;
    let dir = tmp.path();
    let index = dir.join("test.lod");
    let mut originals = Vec::new();
    for n in [CLUSTERS_PER_PAGE, 3] {
        let bytes = sample_page(n);
        let hash = sha256_hex(&bytes);
        publish(&dir.join(format!("{hash}.vpage")), &bytes)?;
        originals.push(hash);
    }
    // No geometry asset exists: coverage alpha must never enter simplification.
    let entry = generate(dir, dir, "geometry", "key", &originals, &[true])?;
    assert!(entry.nodes.is_empty());
    assert_eq!(entry.pages, originals);
    assert_eq!(entry.bounds[0].count, CLUSTERS_PER_PAGE as u32);
    assert_eq!(entry.bounds[1].count, 3);
    assert_eq!(entry.bounds[1].center, [0.; 3]);
    assert_eq!(entry.bounds[1].extent, [2., 0., 0.]);
    save_index(&index, &entry)?;
    let path = dir.join(format!("{}.vpage", originals[1]));
    publish(&path, b"corrupt")?;
    assert!(generate(dir, dir, "geometry", "key", &originals, &[true]).is_err());
    fs::remove_file(path)?;
    assert_eq!(
        Entry::load(&index, "key", &originals, true)?.pages,
        originals
    );
    assert!(Entry::load(&index, "other", &originals, true).is_err());
    originals.reverse();
    assert!(Entry::load(&index, "key", &originals, true).is_err());
    originals.reverse();
    let mut bytes = fs::read(&index)?;
    bytes[0] ^= 1;
    publish(&index, &bytes)?;
    assert!(Entry::load(&index, "key", &originals, true).is_err());
    Ok(())
}

#[test]
fn cluster_cache_validates_groups_across_pages() -> Result<()> {
    let root = ClusterNode {
        group: 0,
        center: [0.; 3],
        radius: 2.,
        error: 0.5,
        level: 1,
        parent: None,
    };
    let mut nodes = vec![root; CLUSTERS_PER_PAGE + 1];
    for _ in 0..2 {
        nodes.push(ClusterNode {
            group: nodes.len() as u32,
            center: [0.; 3],
            radius: 1.,
            error: 0.,
            level: 0,
            parent: Some(0),
        });
    }
    let mut entry = Entry {
        source: "key".to_owned(),
        pages: vec![sha256_hex(b"page1"), sha256_hex(b"page2")],
        bounds: vec![
            page_bounds(&sample_page(CLUSTERS_PER_PAGE))?,
            page_bounds(&sample_page(3))?,
        ],
        nodes,
    };
    entry.validate("key", &[], false)?;
    assert!(entry.validate("key", &[], true).is_err());
    let rejects = |change: fn(&mut [ClusterNode])| {
        let mut copy = entry.clone();
        change(&mut copy.nodes);
        assert!(copy.validate("key", &[], false).is_err());
    };
    rejects(|nodes| nodes[1].level = 2);
    rejects(|nodes| nodes[1].center[0] = 1.);
    rejects(|nodes| nodes[1].parent = Some(0));
    rejects(|nodes| nodes[1].radius = 1.);
    rejects(|nodes| nodes[1].error = 1.);
    rejects(|nodes| nodes[1].group = 1);
    rejects(|nodes| nodes[CLUSTERS_PER_PAGE + 2].parent = Some(1));
    rejects(|nodes| nodes[CLUSTERS_PER_PAGE + 2].parent = Some(CLUSTERS_PER_PAGE as u32 + 2));
    rejects(|nodes| nodes[CLUSTERS_PER_PAGE + 1].radius = 3.);
    entry.bounds[1].count = 2;
    assert!(entry.validate("key", &[], false).is_err());
    entry.bounds[1].count = 3;
    entry.pages[1].pop();
    assert!(entry.validate("key", &[], false).is_err());
    Ok(())
}

#[test]
fn cluster_cache_rejects_invalid_records() {
    assert!(page_bounds(&[]).is_err());
    assert!(page_bounds(&sample_page(CLUSTERS_PER_PAGE + 1)).is_err());
    let mut bytes = sample_page(1);
    bytes[..4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(page_bounds(&bytes).is_err());
    bytes[..4].copy_from_slice(&3f32.to_le_bytes());
    assert!(page_bounds(&bytes).is_err());
    bytes[..4].fill(0);
    bytes[12..16].fill(0);
    assert!(page_bounds(&bytes).is_err());
    bytes[12] = 3;
    bytes[CLUSTER_BYTES - 1] = 0;
    assert!(page_bounds(&bytes).is_err());
}
