//! Build a dense GPU cluster table from a packed city's existing vertex/index
//! buffers. One entry per unique material binding range, shared by all instances.
//! Only a bounded batch of meshes is unpacked at any time.
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut, Pod};
use half::f16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    time::{Instant, UNIX_EPOCH},
};
use vectis_baker::cluster_lod::{build_indexed, IndexedHierarchy};
use vectis_render::scene::{Draw, Instance, Material, MAT_FLAG_ALPHA_BLEND, MAT_FLAG_ALPHA_MASK};
use vectis_world::{GeometryAsset, GeometrySubmesh, GltfVertex};

#[cfg(test)]
#[path = "lod_tests.rs"]
mod tests;

#[derive(Clone, Copy)]
struct Mesh {
    key: usize,
    draw: Draw,
    copies: u64,
}

fn read_at<T: Pod>(f: &mut File, first: u64, count: usize) -> Result<Vec<T>> {
    let size = size_of::<T>() as u64;
    ensure!(
        first + count as u64 <= f.metadata()?.len() / size,
        "invalid packed record range"
    );
    f.seek(SeekFrom::Start(first * size))?;
    let mut out = vec![T::zeroed(); count];
    f.read_exact(cast_slice_mut(&mut out))?;
    Ok(out)
}

fn rows<T: Pod>(dir: &Path, name: &str) -> Result<Vec<T>> {
    let mut f = File::open(dir.join(name))?;
    let bytes = f.metadata()?.len() as usize;
    ensure!(
        bytes > 0 && bytes.is_multiple_of(size_of::<T>()),
        "bad {name}"
    );
    read_at(&mut f, 0, bytes / size_of::<T>())
}

fn meshes(dir: &Path, slots: usize) -> Result<Vec<Mesh>> {
    let mut unique = BTreeMap::new();
    for inst in rows::<Instance>(dir, "instances.bin")? {
        let key = inst.material_offset as usize;
        let draw = inst.draws[0];
        ensure!(
            key < slots
                && draw.base >= 0
                && draw.count > 0
                && draw.count.is_multiple_of(3)
                && inst.has_far == 0,
            "invalid packed mesh at binding {key}"
        );
        let mesh = unique.entry(key).or_insert(Mesh {
            key,
            draw,
            copies: 0,
        });
        ensure!(
            mesh.draw == draw,
            "binding {key} aliases different packed meshes"
        );
        mesh.copies += 1;
    }
    Ok(unique.into_values().collect())
}

// Same unpacking as shaders/packed_vertex.hlsli. The shader still reads the
// original bits, including the tangent frame and exact primitive number.
fn oct10(bits: u32) -> [f32; 3] {
    let x = (bits & 1023) as f32 / 511.5 - 1.;
    let y = ((bits >> 10) & 1023) as f32 / 511.5 - 1.;
    let z = 1. - x.abs() - y.abs();
    let n = if z < 0. {
        [(1. - y.abs()).copysign(x), (1. - x.abs()).copysign(y), z]
    } else {
        [x, y, z]
    };
    let length = n.iter().map(|x| x * x).sum::<f32>().sqrt();
    n.map(|x| x / length)
}

fn vertex(v: &[u32; 8]) -> GltfVertex {
    let uv = |bits: u32| [bits as u16, (bits >> 16) as u16].map(|x| f16::from_bits(x).to_f32());
    let [x, y, z] = oct10(v[4]);
    GltfVertex {
        position: [v[0], v[1], v[2]].map(f32::from_bits),
        normal: oct10(v[3]),
        tangent: [x, y, z, if v[3] & (1 << 20) != 0 { -1. } else { 1. }],
        uv0: uv(v[5]),
        uv1: uv(v[6]),
        color: v[7].to_le_bytes(),
    }
}

fn geometry(dir: &Path, draw: Draw, slots: usize) -> Result<(GeometryAsset, Vec<u16>)> {
    let indices = read_at::<u32>(
        &mut File::open(dir.join("indices.bin"))?,
        draw.first.into(),
        draw.count as usize,
    )?;
    let count = *indices.iter().max().context("empty draw")? as usize + 1;
    let packed = read_at::<[u32; 8]>(
        &mut File::open(dir.join("vertices.bin"))?,
        draw.base as u64,
        count,
    )?;
    let slot = |i: u32| (packed[i as usize][4] >> 20) as usize;
    let mut g = GeometryAsset::unit_box(&Default::default());
    g.submeshes.clear();
    for (id, &[a, b, c]) in indices.as_chunks::<3>().0.iter().enumerate() {
        let s = slot(a);
        ensure!(
            s < slots && s == slot(b) && s == slot(c) && s + 1 >= g.submeshes.len(),
            "invalid packed primitive sequence"
        );
        while g.submeshes.len() <= s {
            g.submeshes.push(GeometrySubmesh {
                first_index: (id * 3) as u32,
                index_count: 0,
                local_bounds: g.local_bounds,
            });
        }
        g.submeshes[s].index_count += 3;
    }
    g.vertices = packed.iter().map(vertex).collect();
    g.indices = indices;
    g.vertex_count = count as u32;
    g.index_count = draw.count;
    Ok((g, packed.iter().map(|v| (v[4] >> 20) as u16).collect()))
}

#[derive(Default, Serialize, Deserialize)]
struct Stats {
    meshes: u64,
    adaptive_meshes: u64,
    instances: u64,
    adaptive_instances: u64,
    leaves: u64,
    protected_leaves: u64,
    adaptive_leaves: u64,
    instanced_leaves: u64,
    instanced_adaptive: u64,
    triangles: u64,
    root_triangles: u64,
    nodes: u64,
    max_level: u32,
}

struct Encoded {
    data: Vec<u32>,
    stats: Stats,
}

impl Encoded {
    // Table offsets are absolute u32 indices. Resolve them at write time so
    // workers can finish in any order and the file stays byte deterministic.
    fn relocate(&mut self, base: u32) -> [u32; 2] {
        let count = self.stats.nodes as usize;
        if self.data[0] != 0 {
            self.data[0] += base;
        }
        for offset in &mut self.data[1..=count] {
            *offset += base;
        }
        [base + 1, count as u32]
    }
}

fn encode(g: &GeometryAsset, h: IndexedHierarchy, protected: u64) -> Result<Encoded> {
    let n = h.nodes.len();
    ensure!(
        (1..=32 * 65535).contains(&n),
        "invalid mesh dispatch size {n}"
    );
    let mut data = vec![0; 1 + n];
    let tree = h.nodes.iter().any(|node| node.parent.is_some());
    let mut stats = Stats {
        nodes: n as u64,
        protected_leaves: protected,
        ..Default::default()
    };
    if tree {
        data[0] = data.len() as u32;
        for node in &h.nodes {
            data.extend(node.center.map(f32::to_bits));
            data.extend([
                node.radius.to_bits(),
                node.error.to_bits(),
                node.parent.unwrap_or(u32::MAX),
                node.level,
            ]);
        }
    }
    let mut remap = vec![u8::MAX; g.vertices.len()];
    for (id, (node, indices)) in h.nodes.iter().zip(h.clusters).enumerate() {
        let nt = indices.len() / 3;
        if node.level == 0 {
            stats.leaves += 1;
            stats.adaptive_leaves += u64::from(node.parent.is_some());
            stats.triangles += nt as u64;
        }
        if node.parent.is_none() {
            stats.root_triangles += nt as u64;
        }
        stats.max_level = stats.max_level.max(node.level);
        let start = data.len();
        data[1 + id] = start as u32;
        data.resize(start + 8, 0);
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for &i in &indices {
            let dst = &mut remap[i as usize];
            if *dst == u8::MAX {
                *dst = (data.len() - start - 8) as u8;
                data.push(i);
                let p = g.vertices[i as usize].position;
                for k in 0..3 {
                    lo[k] = lo[k].min(p[k]);
                    hi[k] = hi[k].max(p[k]);
                }
            }
        }
        let nv = data.len() - start - 8;
        ensure!(nv <= 64 && nt <= 64, "meshlet exceeds shader capacity");
        data[start..start + 3].copy_from_slice(&lo.map(f32::to_bits));
        data[start + 3] = nv as u32;
        data[start + 4..start + 7].copy_from_slice(&hi.map(f32::to_bits));
        data[start + 7] = nt as u32;
        for &[a, b, c] in indices.as_chunks::<3>().0 {
            data.push(u32::from_le_bytes([
                remap[a as usize],
                remap[b as usize],
                remap[c as usize],
                0,
            ]));
        }
        for &i in &data[start + 8..start + 8 + nv] {
            remap[i as usize] = u8::MAX;
        }
    }
    ensure!(
        stats.triangles * 3 == g.indices.len() as u64,
        "LOD leaves do not cover draw"
    );
    Ok(Encoded { data, stats })
}
fn bake(dir: &Path, mesh: Mesh, simplify: &[bool]) -> Result<Encoded> {
    let (g, slots) = geometry(dir, mesh.draw, simplify.len())?;
    let h = build_indexed(&g, |s| simplify[s]).map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let protected = h
        .nodes
        .iter()
        .zip(&h.clusters)
        .filter(|(node, c)| node.level == 0 && !simplify[slots[c[0] as usize] as usize])
        .count();
    encode(&g, h, protected as u64)
}

impl Stats {
    fn add(&mut self, other: &Self, copies: u64) {
        let adaptive = u64::from(other.adaptive_leaves > 0);
        self.meshes += 1;
        self.adaptive_meshes += adaptive;
        self.instances += copies;
        self.adaptive_instances += copies * adaptive;
        self.leaves += other.leaves;
        self.protected_leaves += other.protected_leaves;
        self.adaptive_leaves += other.adaptive_leaves;
        self.instanced_leaves += other.leaves * copies;
        self.instanced_adaptive += other.adaptive_leaves * copies;
        self.nodes += other.nodes;
        self.triangles += other.triangles;
        self.root_triangles += other.root_triangles;
        self.max_level = self.max_level.max(other.max_level);
    }
}

fn generate(dir: &Path, out: &mut File) -> Result<Stats> {
    let materials = rows::<Material>(dir, "materials.bin")?;
    let simplify = rows::<u32>(dir, "bindings.bin")?
        .into_iter()
        .map(|id| {
            let m = materials
                .get(id as usize)
                .context("bad packed material binding")?;
            Ok(m.flags & (MAT_FLAG_ALPHA_BLEND | MAT_FLAG_ALPHA_MASK) == 0)
        })
        .collect::<Result<Vec<_>>>()?;
    let meshes = meshes(dir, simplify.len())?;
    let mut table = vec![0u32; 2 * simplify.len()];
    let mut base = table.len();
    out.write_all(cast_slice(&table))?;
    let mut stats = Stats::default();
    let threads = std::thread::available_parallelism()
        .map_or(1, |v| v.get())
        .min(6);
    let mut first = 0;
    let start = Instant::now();
    while first < meshes.len() {
        // Bound staging even when large sets of road meshes occur together.
        let mut end = first + 1;
        let mut indices = meshes[first].draw.count as u64;
        while end < meshes.len() && end - first < threads * 16 {
            indices += meshes[end].draw.count as u64;
            if indices > 4_800_000 {
                break;
            }
            end += 1;
        }
        let mut order = (first..end).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&i| meshes[i].draw.count);
        let pending = std::sync::Mutex::new(order);
        std::thread::scope(|s| -> Result<()> {
            // Queue larger surfaces first. The slowest mesh no longer stalls
            // the next five, and output is always in original binding order.
            let mut jobs = Vec::new();
            let simplify = &simplify;
            let meshes = &meshes;
            for _ in 0..threads.min(end - first) {
                let pending = &pending;
                jobs.push(s.spawn(move || -> Result<Vec<(Mesh, Encoded)>> {
                    let mut records = Vec::new();
                    loop {
                        let Some(i) = pending.lock().unwrap().pop() else {
                            break;
                        };
                        let m = meshes[i];
                        let limit = meshes.get(i + 1).map_or(simplify.len(), |m| m.key);
                        let record = bake(dir, m, &simplify[m.key..limit])
                            .with_context(|| format!("packing mesh at binding {}", m.key))?;
                        records.push((m, record));
                    }
                    Ok(records)
                }));
            }
            let mut records = Vec::with_capacity(end - first);
            for job in jobs {
                records.extend(
                    job.join()
                        .map_err(|_| anyhow::anyhow!("mesh builder panicked"))??,
                );
            }
            records.sort_unstable_by_key(|(m, _)| m.key);
            for (mesh, mut record) in records {
                ensure!(
                    base + record.data.len() <= u32::MAX as usize / 4,
                    "LOD exceeds 4 GiB"
                );
                table[2 * mesh.key..2 * mesh.key + 2]
                    .copy_from_slice(&record.relocate(base as u32));
                out.write_all(cast_slice(&record.data))?;
                base += record.data.len();
                stats.add(&record.stats, mesh.copies);
            }
            Ok(())
        })?;
        if first / 500 != end / 500 || end == meshes.len() {
            eprintln!(
                "[core LOD] {end}/{} meshes, {} MiB in {:.1}s",
                meshes.len(),
                base >> 18,
                start.elapsed().as_secs_f32()
            );
        }
        first = end;
    }
    out.rewind()?;
    out.write_all(cast_slice(&table))?;
    out.flush()?;
    Ok(stats)
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    source: String,
    bytes: u64,
    checksum: String,
    stats: Stats,
}

fn fingerprint(dir: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(include_bytes!("lod.rs"));
    hash.update(include_bytes!("../../../vectis-baker/src/cluster_lod.rs"));
    hash.update(include_bytes!("../../../../Cargo.lock"));
    for name in [
        "geometry.json",
        "instances.bin",
        "materials.bin",
        "bindings.bin",
        "vertices.bin",
        "indices.bin",
    ] {
        let info = dir.join(name).metadata()?;
        hash.update(info.len().to_le_bytes());
        hash.update(
            info.modified()?
                .duration_since(UNIX_EPOCH)?
                .as_nanos()
                .to_le_bytes(),
        );
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn checksum(file: &mut File) -> Result<String> {
    file.rewind()?;
    let mut hash = Sha256::new();
    std::io::copy(file, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

fn cached(path: &Path, meta: &Path, source: &str) -> Result<bool> {
    let m: Manifest = serde_json::from_slice(&fs::read(meta)?)?;
    let mut file = File::open(path)?;
    Ok(source == m.source
        && file.metadata()?.len() == m.bytes
        && checksum(&mut file)? == m.checksum)
}

pub(super) fn prepare(dir: &Path) -> Result<PathBuf> {
    let path = dir.join("cluster-lod.bin");
    let meta = path.with_extension("json");
    // A second viewport may open while the first one is still baking.
    let lock = File::options()
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("cluster-lod.lock"))?;
    lock.lock()?;
    let source = fingerprint(dir)?;
    if cached(&path, &meta, &source).unwrap_or(false) {
        eprintln!("[core LOD] verified {}", path.display());
        return Ok(path);
    }
    eprintln!("[core LOD] building shared indexed clusters (first run)");
    let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
    let stats = generate(dir, tmp.as_file_mut())?;
    ensure!(
        source == fingerprint(dir)?,
        "city pack changed during cluster build"
    );
    let m = Manifest {
        source,
        bytes: tmp.as_file().metadata()?.len(),
        checksum: checksum(tmp.as_file_mut())?,
        stats,
    };
    eprintln!("[core LOD] {}", serde_json::to_string(&m.stats)?);
    let mut sidecar = tempfile::NamedTempFile::new_in(dir)?;
    serde_json::to_writer_pretty(&mut sidecar, &m)?;
    tmp.persist(&path)?;
    sidecar.persist(meta)?;
    Ok(path)
}
