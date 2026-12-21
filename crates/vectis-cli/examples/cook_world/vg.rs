//! Multi-threaded Virtual Geometry / Cluster LOD baking directly from unified
//! `world.json`, `meshes.bin`, `mesh_packs/*.bin`, `bindings.bin`, and `materials.bin`.
//!
//! Writes `cluster_lod/cluster-lod.{bin,json,vg-bin,vg-pages,vg-json}`,
//! byte-for-byte compatible with `core_city/lod.rs`, `core_city/pages.rs`, and `vectis-rhi-dx12`.

use crate::format::{WorldJson, WorldMesh};
use crate::geometry::unpack_oct10;
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut, Pod};
use half::f16;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Reverse;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, Write};
use std::os::windows::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, UNIX_EPOCH};
use tempfile::NamedTempFile;
use vectis_baker::cluster_lod::{build_indexed, IndexedHierarchy};
use vectis_render::scene::{Material, MAT_FLAG_ALPHA_BLEND, MAT_FLAG_ALPHA_MASK};
use vectis_world::{GeometryAsset, GeometrySubmesh, GltfVertex};

const VG_VERSION: u32 = 1;
const PAGE_WORDS: usize = 65536 / 4;
const DETAIL: u32 = 1 << 31;
const ROOT: u32 = u32::MAX;
const NODE_WORDS: usize = 7;
const MAX_RECORD_WORDS: usize = 8 + 64 + 64;

fn read_bytes_at<T: Pod>(file: &File, byte_offset: u64, count: usize) -> Result<Vec<T>> {
    let mut out = vec![T::zeroed(); count];
    let bytes = cast_slice_mut(&mut out);
    let mut done = 0usize;
    while done < bytes.len() {
        let n = file.seek_read(&mut bytes[done..], byte_offset + done as u64)?;
        ensure!(n > 0, "truncated mesh pack at byte offset {byte_offset}");
        done += n;
    }
    Ok(out)
}

fn read_all_rows<T: Pod>(dir: &Path, name: &str) -> Result<Vec<T>> {
    let path = dir.join(name);
    let mut f = File::open(&path).with_context(|| format!("opening {}", path.display()))?;
    let bytes = f.metadata()?.len() as usize;
    ensure!(
        bytes > 0 && bytes.is_multiple_of(std::mem::size_of::<T>()),
        "bad {name} byte size {bytes}"
    );
    let mut out = vec![T::zeroed(); bytes / std::mem::size_of::<T>()];
    f.read_exact(cast_slice_mut(&mut out))?;
    Ok(out)
}

fn unpack_vertex(v: &[u32; 8]) -> GltfVertex {
    let uv = |bits: u32| [bits as u16, (bits >> 16) as u16].map(|x| f16::from_bits(x).to_f32());
    let [x, y, z] = unpack_oct10(v[4]);
    GltfVertex {
        position: [v[0], v[1], v[2]].map(f32::from_bits),
        normal: unpack_oct10(v[3]),
        tangent: [x, y, z, if v[3] & (1 << 20) != 0 { -1.0 } else { 1.0 }],
        uv0: uv(v[5]),
        uv1: uv(v[6]),
        color: v[7].to_le_bytes(),
    }
}

fn load_mesh_geometry(
    pack_files: &[File],
    mesh: &WorldMesh,
) -> Result<(GeometryAsset, Vec<u16>)> {
    let pack = pack_files
        .get(mesh.pack_id as usize)
        .with_context(|| format!("invalid pack_id {}", mesh.pack_id))?;
    let indices = read_bytes_at::<u32>(pack, mesh.index_byte_offset, mesh.index_count as usize)?;
    let max_idx = *indices.iter().max().context("empty mesh indices")? as usize;
    ensure!(
        max_idx < mesh.vertex_count as usize,
        "mesh index {max_idx} >= vertex_count {}",
        mesh.vertex_count
    );
    let count = max_idx + 1;
    let packed = read_bytes_at::<[u32; 8]>(pack, mesh.vertex_byte_offset, count)?;
    let slots = mesh.binding_count as usize;
    let slot = |i: u32| (packed[i as usize][4] >> 20) as usize;
    let mut g = GeometryAsset::unit_box(&Default::default());
    g.submeshes.clear();
    for (id, chunk) in indices.chunks_exact(3).enumerate() {
        let [a, b, c] = [chunk[0], chunk[1], chunk[2]];
        let s = slot(a);
        ensure!(
            s < slots && s == slot(b) && s == slot(c) && s + 1 >= g.submeshes.len(),
            "invalid packed primitive sequence (slot={s}, slots={slots}, submeshes={})",
            g.submeshes.len()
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
    g.vertices = packed.iter().map(unpack_vertex).collect();
    g.indices = indices;
    g.vertex_count = count as u32;
    g.index_count = mesh.index_count;
    let vertex_slots = packed.iter().map(|v| (v[4] >> 20) as u16).collect();
    Ok((g, vertex_slots))
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct LodStats {
    pub meshes: u64,
    pub adaptive_meshes: u64,
    pub instances: u64,
    pub adaptive_instances: u64,
    pub leaves: u64,
    pub protected_leaves: u64,
    pub adaptive_leaves: u64,
    pub instanced_leaves: u64,
    pub instanced_adaptive: u64,
    pub triangles: u64,
    pub root_triangles: u64,
    pub nodes: u64,
    pub max_level: u32,
}

impl LodStats {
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

struct Encoded {
    data: Vec<u32>,
    stats: LodStats,
}

impl Encoded {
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

fn encode_hierarchy(g: &GeometryAsset, h: IndexedHierarchy, protected: u64) -> Result<Encoded> {
    let n = h.nodes.len();
    ensure!(
        (1..=32 * 65535).contains(&n),
        "invalid mesh dispatch size {n}"
    );
    let mut data = vec![0u32; 1 + n];
    let tree = h.nodes.iter().any(|node| node.parent.is_some());
    let mut stats = LodStats {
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
        for chunk in indices.chunks_exact(3) {
            data.push(u32::from_le_bytes([
                remap[chunk[0] as usize],
                remap[chunk[1] as usize],
                remap[chunk[2] as usize],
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

#[derive(Serialize, Deserialize)]
struct DenseManifest {
    source: String,
    bytes: u64,
    checksum: String,
    stats: LodStats,
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Stamp {
    bytes: u64,
    modified_ns: u128,
}

fn stamp(path: &Path) -> Result<Stamp> {
    let meta = path.metadata()?;
    Ok(Stamp {
        bytes: meta.len(),
        modified_ns: meta.modified()?.duration_since(UNIX_EPOCH)?.as_nanos(),
    })
}

#[derive(Serialize, Deserialize)]
struct VgDirectory {
    version: u32,
    source: String,
    bindings: usize,
    resident: Stamp,
    detail: Stamp,
    index_checksum: String,
    meshes: Vec<VgMesh>,
}

#[derive(Serialize, Deserialize)]
struct VgMesh {
    key: u32,
    roots: u32,
    first_page: u32,
    sphere_radius: f32,
    pages: Vec<VgPage>,
}

#[derive(Serialize, Deserialize)]
struct VgPage {
    error: f32,
    end: u32,
}

fn index_checksum(meshes: &[VgMesh]) -> Result<String> {
    let mut hash = Sha256::new();
    serde_json::to_writer(&mut hash, meshes)?;
    Ok(format!("{:x}", hash.finalize()))
}

fn dense_fingerprint(dir: &Path, pack_paths: &[String]) -> Result<String> {
    let mut hash = Sha256::new();
    hash.update(b"cook_world_vg_unified_v1");
    for name in ["meshes.bin", "materials.bin", "bindings.bin"] {
        let info = dir.join(name).metadata()?;
        hash.update(info.len().to_le_bytes());
        hash.update(
            info.modified()?
                .duration_since(UNIX_EPOCH)?
                .as_nanos()
                .to_le_bytes(),
        );
    }
    for rel in pack_paths {
        let info = dir.join(rel).metadata()?;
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

fn sha256_file(file: &mut File) -> Result<String> {
    file.rewind()?;
    let mut hash = Sha256::new();
    std::io::copy(file, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

struct Pages<W> {
    out: W,
    count: u32,
    buffer: Vec<u32>,
}

impl<W: Write> Pages<W> {
    fn finish_page(&mut self) -> Result<()> {
        if !self.buffer.is_empty() {
            self.buffer.resize(PAGE_WORDS, 0);
            self.out.write_all(cast_slice(&self.buffer))?;
            self.count += 1;
            self.buffer.clear();
        }
        Ok(())
    }

    fn push(&mut self, mesh: &mut VgMesh, record: &[u32], error: f32, end: u32) -> Result<u32> {
        if self.buffer.len() + record.len() > PAGE_WORDS {
            self.finish_page()?;
        }
        ensure!(
            self.count < DETAIL / PAGE_WORDS as u32,
            "VG page address overflow"
        );
        if self.buffer.is_empty() {
            mesh.pages.push(VgPage { error, end });
        } else {
            mesh.pages.last_mut().unwrap().end = end;
        }
        let offset = self.count * PAGE_WORDS as u32 + self.buffer.len() as u32;
        self.buffer.extend_from_slice(record);
        Ok(DETAIL | offset)
    }
}

fn permutation(nodes: &[[u32; NODE_WORDS]], count: usize) -> Result<Vec<(u32, u32)>> {
    let mut order = Vec::with_capacity(count);
    for id in 0..count {
        let mut priority = ROOT;
        if let Some(node) = nodes.get(id) {
            let error = f32::from_bits(node[4]);
            ensure!(error.is_finite() && error >= 0.0, "invalid cluster error");
            if node[5] != ROOT {
                let parent = nodes
                    .get(node[5] as usize)
                    .context("invalid cluster parent")?;
                priority = parent[4];
                ensure!(
                    f32::from_bits(priority) > error,
                    "non-monotone cluster errors"
                );
            }
        }
        order.push((priority, id as u32));
    }
    if !nodes.is_empty() {
        order.sort_unstable_by_key(|&(priority, id)| (Reverse(priority), id));
    }
    Ok(order)
}

fn pack_vg_mesh(
    key: usize,
    old_base: usize,
    count: usize,
    data: &[u32],
    base: usize,
    resident: &mut Vec<u32>,
    pages: &mut Pages<impl Write>,
) -> Result<VgMesh> {
    let tree = data[0] != 0;
    let node_start = 1 + count;
    let header = node_start + if tree { count * NODE_WORDS } else { 0 };
    ensure!(
        data.len() >= header && (!tree || data[0] as usize == old_base + node_start),
        "invalid node table"
    );
    let nodes: &[[u32; NODE_WORDS]] = bytemuck::cast_slice(&data[node_start..header]);
    let offsets = &data[1..node_start];
    let order = permutation(nodes, count)?;
    let roots = order.partition_point(|&(priority, _)| priority == ROOT);
    ensure!(roots > 0, "no resident roots");
    let mut mesh = VgMesh {
        key: key as u32,
        roots: roots as u32,
        first_page: pages.count,
        sphere_radius: 0.0,
        pages: Vec::new(),
    };
    resident.clear();
    resident.resize(header, 0);
    let mut remap = vec![0u32; count];
    if tree {
        resident[0] = (base + node_start) as u32;
        for (id, &(_, old)) in order.iter().enumerate() {
            remap[old as usize] = id as u32;
        }
    }
    for (id, (priority, old)) in order.into_iter().enumerate() {
        let old = old as usize;
        if tree {
            let mut node = nodes[old];
            if node[5] != ROOT {
                let parent = nodes[node[5] as usize];
                let [x, y, z, r, ..] = parent.map(f32::from_bits);
                let dist = (x * x + y * y + z * z).sqrt() + r;
                ensure!(r >= 0.0 && dist.is_finite(), "invalid parent sphere");
                mesh.sphere_radius = mesh.sphere_radius.max(dist);
                node[5] = remap[node[5] as usize];
                ensure!((node[5] as usize) < id, "parent follows child");
            }
            let start = node_start + id * NODE_WORDS;
            resident[start..start + NODE_WORDS].copy_from_slice(&node);
        }
        let offset = offsets[old] as usize;
        let next = offsets
            .get(old + 1)
            .map_or(old_base + data.len(), |&x| x as usize);
        ensure!(
            offset >= old_base + header && next >= offset + 8 && next <= old_base + data.len(),
            "invalid dense cluster range"
        );
        let record = &data[offset - old_base..next - old_base];
        let (nv, nt) = (record[3] as usize, record[7] as usize);
        ensure!(
            (1..=64).contains(&nv) && (1..=64).contains(&nt) && record.len() == 8 + nv + nt,
            "invalid dense cluster record"
        );
        resident[1 + id] = if priority == ROOT {
            let address = (base + resident.len()) as u32;
            resident.extend_from_slice(record);
            address
        } else {
            pages.push(&mut mesh, record, f32::from_bits(priority), id as u32 + 1)?
        };
    }
    pages.finish_page()?;
    Ok(mesh)
}

pub struct VgBakeReport {
    pub stats: LodStats,
    pub dense_bytes: u64,
    pub resident_bytes: u64,
    pub detail_pages: u64,
    pub vg_meshes: usize,
    pub elapsed_s: f64,
}

/// Build `cluster_lod/cluster-lod.{bin,json,vg-bin,vg-pages,vg-json}` from cooked
/// `world.json`, `meshes.bin`, `mesh_packs/`, `bindings.bin`, and `materials.bin`.
pub fn bake_virtual_geometry(world_dir: &Path, threads: usize) -> Result<VgBakeReport> {
    let total_start = Instant::now();
    let world_json: WorldJson =
        serde_json::from_slice(&fs::read(world_dir.join("world.json"))?)
            .context("reading world.json for VG baking")?;
    let materials = read_all_rows::<Material>(world_dir, "materials.bin")?;
    let bindings = read_all_rows::<u32>(world_dir, "bindings.bin")?;
    let mut world_meshes = read_all_rows::<WorldMesh>(world_dir, "meshes.bin")?;
    world_meshes.sort_unstable_by_key(|m| m.binding_first);

    let simplify: Vec<bool> = bindings
        .iter()
        .map(|&id| {
            let m = materials
                .get(id as usize)
                .context("bad packed material binding")?;
            Ok((m.flags & (MAT_FLAG_ALPHA_BLEND | MAT_FLAG_ALPHA_MASK)) == 0)
        })
        .collect::<Result<_>>()?;

    let lod_dir = world_dir.join("cluster_lod");
    fs::create_dir_all(&lod_dir)?;
    let dense_path = lod_dir.join("cluster-lod.bin");
    let dense_meta_path = dense_path.with_extension("json");
    let source_fp = dense_fingerprint(world_dir, &world_json.mesh_packs)?;

    let dense_manifest = if let Ok(meta_bytes) = fs::read(&dense_meta_path) {
        if let Ok(m) = serde_json::from_slice::<DenseManifest>(&meta_bytes) {
            if m.source == source_fp
                && dense_path.metadata().map(|x| x.len()).ok() == Some(m.bytes)
            {
                eprintln!(
                    "[VG] reusing verified dense cluster-lod.bin ({:.1} MiB)",
                    m.bytes as f64 / (1024.0 * 1024.0)
                );
                Some(m)
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    let dense_manifest = match dense_manifest {
        Some(m) => m,
        None => {
            let bake_start = Instant::now();
            let pack_files: Vec<File> = world_json
                .mesh_packs
                .iter()
                .map(|rel| {
                    let p = world_dir.join(rel);
                    File::open(&p).with_context(|| format!("opening {}", p.display()))
                })
                .collect::<Result<_>>()?;

            let num_meshes = world_meshes.len();
            let workers = threads.min(num_meshes).max(1);
            eprintln!(
                "[VG] baking cluster LOD for {num_meshes} meshes across {workers} threads..."
            );

            // Schedule largest meshes FIRST globally so no single huge mesh stalls the tail!
            let mut order: Vec<usize> = (0..num_meshes).collect();
            order.sort_unstable_by_key(|&i| world_meshes[i].index_count);
            let pending = Mutex::new(order);
            let done_count = AtomicUsize::new(0);

            let mut results: Vec<Option<Encoded>> = (0..num_meshes).map(|_| None).collect();
            let baked: Vec<(usize, Encoded)> = std::thread::scope(|s| -> Result<_> {
                let mut jobs = Vec::with_capacity(workers);
                let world_meshes = &world_meshes;
                let simplify = &simplify;
                let pack_files = &pack_files;
                let pending = &pending;
                let done_count = &done_count;
                for _ in 0..workers {
                    jobs.push(s.spawn(move || -> Result<Vec<(usize, Encoded)>> {
                        let mut local = Vec::new();
                        loop {
                            let Some(i) = pending.lock().unwrap().pop() else {
                                break;
                            };
                            let wm = &world_meshes[i];
                            let key = wm.binding_first as usize;
                            let limit = key + wm.binding_count as usize;
                            let (g, vslots) = load_mesh_geometry(pack_files, wm)
                                .with_context(|| {
                                    format!("loading VG geometry for mesh {i} (key={key})")
                                })?;
                            let simp_slice = &simplify[key..limit];
                            let h = build_indexed(&g, |s| simp_slice[s]).map_err(|e| {
                                anyhow::anyhow!("cluster_lod failed on mesh {i}: {e:?}")
                            })?;
                            let protected = h
                                .nodes
                                .iter()
                                .zip(&h.clusters)
                                .filter(|(node, c)| {
                                    node.level == 0
                                        && !simp_slice[vslots[c[0] as usize] as usize]
                                })
                                .count();
                            let enc = encode_hierarchy(&g, h, protected as u64)
                                .with_context(|| format!("encoding mesh {i} (key={key})"))?;
                            local.push((i, enc));
                            let c = done_count.fetch_add(1, Ordering::Relaxed) + 1;
                            if c % 2500 == 0 || c == num_meshes {
                                eprintln!(
                                    "[VG] baked {c}/{num_meshes} meshes in {:.1}s",
                                    bake_start.elapsed().as_secs_f32()
                                );
                            }
                        }
                        Ok(local)
                    }));
                }
                let mut all = Vec::with_capacity(num_meshes);
                for job in jobs {
                    all.extend(
                        job.join()
                            .map_err(|_| anyhow::anyhow!("VG builder thread panicked"))??,
                    );
                }
                Ok(all)
            })?;

            for (i, enc) in baked {
                results[i] = Some(enc);
            }

            let mut tmp = NamedTempFile::new_in(&lod_dir)?;
            let mut table = vec![0u32; 2 * bindings.len()];
            let mut base = table.len();
            let mut stats = LodStats::default();
            {
                let mut w = BufWriter::with_capacity(8 << 20, tmp.as_file_mut());
                w.write_all(cast_slice(&table))?;
                for (i, rec_opt) in results.into_iter().enumerate() {
                    let mut record = rec_opt.unwrap();
                    let key = world_meshes[i].binding_first as usize;
                    ensure!(
                        base + record.data.len() <= u32::MAX as usize / 4,
                        "cluster-lod.bin exceeds 4 GiB limit"
                    );
                    table[2 * key..2 * key + 2].copy_from_slice(&record.relocate(base as u32));
                    w.write_all(cast_slice(&record.data))?;
                    base += record.data.len();
                    stats.add(&record.stats, 1);
                }
                w.flush()?;
            }
            tmp.as_file_mut().rewind()?;
            tmp.as_file_mut().write_all(cast_slice(&table))?;
            tmp.as_file_mut().flush()?;

            let dense_bytes = tmp.as_file().metadata()?.len();
            let checksum = sha256_file(tmp.as_file_mut())?;
            let manifest = DenseManifest {
                source: source_fp,
                bytes: dense_bytes,
                checksum,
                stats,
            };
            let mut sidecar = NamedTempFile::new_in(&lod_dir)?;
            serde_json::to_writer_pretty(&mut sidecar, &manifest)?;
            tmp.persist(&dense_path)?;
            sidecar.persist(&dense_meta_path)?;
            eprintln!(
                "[VG] wrote cluster_lod/cluster-lod.bin ({:.1} MiB, {} nodes, {} adaptive meshes, max_level={}) in {:.1}s",
                dense_bytes as f64 / (1024.0 * 1024.0),
                manifest.stats.nodes,
                manifest.stats.adaptive_meshes,
                manifest.stats.max_level,
                bake_start.elapsed().as_secs_f32()
            );
            manifest
        }
    };

    // Phase 2: Split dense cluster-lod.bin into resident roots/hierarchy (.vg-bin) + 64 KiB pages (.vg-pages) + .vg-json.
    let page_start = Instant::now();
    let vg_bin_path = dense_path.with_extension("vg-bin");
    let vg_pages_path = dense_path.with_extension("vg-pages");
    let vg_json_path = dense_path.with_extension("vg-json");

    let words = (dense_manifest.bytes / 4) as usize;
    let bindings_len = bindings.len();

    let mut table_tmp = NamedTempFile::new_in(&lod_dir)?;
    let mut pages_tmp = NamedTempFile::new_in(&lod_dir)?;

    let vg_meshes = {
        let mut input = BufReader::with_capacity(8 << 20, File::open(&dense_path)?);
        let mut output = BufWriter::with_capacity(8 << 20, table_tmp.as_file_mut());
        let mut pages = Pages {
            out: BufWriter::with_capacity(8 << 20, pages_tmp.as_file_mut()),
            count: 0,
            buffer: Vec::with_capacity(PAGE_WORDS),
        };
        let mut directory = vec![[0u32; 2]; bindings_len];
        input.read_exact(cast_slice_mut(&mut directory))?;
        output.write_all(cast_slice(&directory))?;

        let mut meshes = Vec::with_capacity(world_meshes.len());
        let mut data = Vec::new();
        let mut packed = Vec::new();
        let mut base = 2 * bindings_len;
        let mut old_base = base;

        for key in 0..bindings_len {
            let [first, count] = directory[key];
            if [first, count] == [0, 0] {
                continue;
            }
            let end = directory[key + 1..]
                .iter()
                .find(|d| d[0] != 0)
                .map_or(words, |d| d[0] as usize - 1);
            let n = count as usize;
            ensure!(
                first as usize == old_base + 1
                    && (1..=32 * 65535).contains(&n)
                    && end <= words
                    && end > old_base + n
                    && end <= old_base + 1 + n * (1 + NODE_WORDS + MAX_RECORD_WORDS),
                "invalid dense mesh at binding {key}"
            );
            data.resize(end - old_base, 0);
            input.read_exact(cast_slice_mut(&mut data))?;
            meshes.push(
                pack_vg_mesh(key, old_base, n, &data, base, &mut packed, &mut pages)
                    .with_context(|| format!("packing VG mesh at binding {key}"))?,
            );
            directory[key] = [(base + 1) as u32, count];
            output.write_all(cast_slice(&packed))?;
            base += packed.len();
            old_base = end;
        }
        ensure!(
            old_base == words && !meshes.is_empty(),
            "incomplete dense directory"
        );
        pages.out.flush()?;
        output.rewind()?;
        output.write_all(cast_slice(&directory))?;
        output.flush()?;
        meshes
    };

    table_tmp.persist(&vg_bin_path)?;
    pages_tmp.persist(&vg_pages_path)?;
    let _ = fs::remove_file(dense_path.with_extension("vg-cones"));
    let _ = fs::remove_file(dense_path.with_extension("lod-cones"));
    let resident_stamp = stamp(&vg_bin_path)?;
    let detail_stamp = stamp(&vg_pages_path)?;
    let vg_index = VgDirectory {
        version: VG_VERSION,
        source: dense_manifest.checksum,
        bindings: bindings_len,
        resident: resident_stamp,
        detail: detail_stamp,
        index_checksum: index_checksum(&vg_meshes)?,
        meshes: vg_meshes,
    };
    let mut sidecar = NamedTempFile::new_in(&lod_dir)?;
    {
        let mut w = BufWriter::with_capacity(4 << 20, sidecar.as_file_mut());
        serde_json::to_writer(&mut w, &vg_index)?;
        w.flush()?;
    }
    sidecar.persist(&vg_json_path)?;

    let detail_pages = vg_index.detail.bytes / 65536;
    eprintln!(
        "[VG] paged {} meshes -> {:.1} MiB resident (.vg-bin), {} detail pages ({:.1} MiB .vg-pages) in {:.1}s",
        vg_index.meshes.len(),
        vg_index.resident.bytes as f64 / (1024.0 * 1024.0),
        detail_pages,
        vg_index.detail.bytes as f64 / (1024.0 * 1024.0),
        page_start.elapsed().as_secs_f32()
    );

    Ok(VgBakeReport {
        stats: dense_manifest.stats,
        dense_bytes: dense_manifest.bytes,
        resident_bytes: vg_index.resident.bytes,
        detail_pages,
        vg_meshes: vg_index.meshes.len(),
        elapsed_s: total_start.elapsed().as_secs_f64(),
    })
}
