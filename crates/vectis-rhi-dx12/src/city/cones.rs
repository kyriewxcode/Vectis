//! Optional packed meshlet metadata. Certify each mesh, LOD selection group
//! and connected shell separately. No parent inherits its children's proof.
use super::*;
use std::{
    collections::HashMap,
    fs::{self, File},
    io::{Read, Write},
    os::windows::fs::FileExt,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Instant, UNIX_EPOCH},
};
use vectis_math::DVec3;

const BLEND: u32 = 1;
const RESTORE: u32 = 1 << 31;
const DETAIL: u32 = 1 << 31;
const MASK: u32 = MAT_FLAG_ALPHA_BLEND | MAT_FLAG_ALPHA_MASK;
type VertexWords = [u32; 8];

fn position(v: &VertexWords) -> DVec3 {
    DVec3::from_array([v[0], v[1], v[2]].map(|x| f32::from_bits(x) as f64))
}

fn normal(tri: [DVec3; 3]) -> DVec3 {
    (tri[1] - tri[0]).cross(tri[2] - tri[0])
}

// Store signed 8-bit XYZ. Bound the angle against the *decoded* axis,
// rounding the sine upward with one extra bin for floating-point error.
fn cone(normals: &[DVec3]) -> u32 {
    let sum = normals.iter().fold(DVec3::ZERO, |a, &n| a + n);
    let Some(axis) = sum.try_normalize() else {
        return 0;
    };
    let [x, y, z] = axis.to_array().map(|c| (127. * c).round() as i8);
    let decoded = DVec3::new(x as f64, y as f64, z as f64).normalize();
    let cosine = normals.iter().map(|n| n.dot(decoded)).fold(1., f64::min);
    if cosine <= 0. {
        return 0;
    }
    let cutoff = (127. * (1. - cosine * cosine).sqrt()).ceil() as u32 + 1;
    if cutoff >= 127 {
        return 0;
    }
    u32::from_le_bytes([x as u8, y as u8, z as u8, cutoff as u8])
}

struct Face {
    points: [u32; 3],
    cluster: usize,
}

fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

// Require a star-shaped solid with a single cover of the sphere. Positive
// signed volume alone would also admit some self-intersecting shells.
fn outward(component: &[(usize, usize)], faces: &[Face], points: &[DVec3]) -> bool {
    if component.len() < 4 {
        return false;
    }
    let mut indices = Vec::with_capacity(component.len() * 3);
    for &(_, i) in component {
        indices.extend(faces[i].points);
    }
    indices.sort_unstable();
    indices.dedup();
    // V-E+F=2 for a spherical boundary, with E=3F/2.
    if indices.len() * 2 != component.len() + 4 {
        return false;
    }
    let origin = indices
        .iter()
        .fold(DVec3::ZERO, |sum, &i| sum + points[i as usize])
        .scale(1. / indices.len() as f64);
    let mut radius = 0f64;
    for &i in &indices {
        radius = radius.max((points[i as usize] - origin).length());
    }
    let mut volume6 = 0.;
    let mut half_solid_angle = 0.;
    for &(_, f) in component {
        let [a, b, c] = faces[f].points.map(|k| points[k as usize] - origin);
        let n = normal([a, b, c]);
        let area2 = n.length();
        let det = n.dot(a);
        if area2 <= 1e-12 * radius * radius || det <= 1e-8 * area2 * radius {
            return false;
        }
        volume6 += det;
        let [la, lb, lc] = [a, b, c].map(DVec3::length);
        let denom = la * lb * lc + a.dot(b) * lc + b.dot(c) * la + c.dot(a) * lb;
        half_solid_angle += det.atan2(denom);
    }
    // Exclude doubled cards, nearly coplanar decals and thin billboard shells.
    volume6 > 0.02 * radius.powi(3) && (half_solid_angle - std::f64::consts::TAU).abs() < 1e-6
}

fn certify(vertices: &[VertexWords], faces: &mut [Face], records: &mut [u32]) {
    // Weld exact positions only (including signed zero) across UV/normal
    // seams. No proximity welds, material names or cross-instance matching.
    let mut welded = HashMap::new();
    let mut points = Vec::new();
    let mut edges = Vec::with_capacity(faces.len() * 3);
    for (i, f) in faces.iter_mut().enumerate() {
        for id in &mut f.points {
            let v = &vertices[*id as usize];
            let key = [v[0], v[1], v[2]].map(|x| if x << 1 == 0 { 0 } else { x });
            *id = *welded.entry(key).or_insert_with(|| {
                points.push(position(v));
                points.len() as u32 - 1
            });
        }
        let [a, b, c] = f.points;
        for (x, y) in [(a, b), (b, c), (c, a)] {
            edges.push((x.min(y), x.max(y), x < y, i));
        }
    }
    edges.sort_unstable();
    let mut parent: Vec<_> = (0..faces.len()).collect();
    let mut bad = vec![false; faces.len()];
    for span in edges.chunk_by(|a, b| a.0 == b.0 && a.1 == b.1) {
        if span.len() != 2 || span[0].2 == span[1].2 {
            for &(_, _, _, f) in span {
                bad[f] = true;
            }
        } else {
            let a = root(&mut parent, span[0].3);
            let b = root(&mut parent, span[1].3);
            parent[a] = b;
        }
    }
    let mut order: Vec<_> = (0..faces.len())
        .map(|i| (root(&mut parent, i), i))
        .collect();
    order.sort_unstable();
    for group in order.chunk_by(|a, b| a.0 == b.0) {
        if group.iter().any(|&(_, i)| bad[i]) || !outward(group, faces, &points) {
            // A single unproven face disqualifies the entire meshlet.
            for &(_, i) in group {
                records[faces[i].cluster] = 0;
            }
        }
    }
}

// selectedCluster() compares a node's projected error and its parent's.
// Zero-error leaves always pass their own test. All others must have equal
// sphere and error bits, as well as the identical parent. The VG residency
// floor prevents partially loaded siblings from replacing their parent.
fn selection(node: Option<&[u32; 7]>) -> [u32; 6] {
    let mut key = [0, 0, 0, 0, 0, u32::MAX];
    if let Some(n) = node {
        key[5] = n[5];
        if n[4] != 0 {
            key[..5].copy_from_slice(&n[..5]);
        }
    }
    key
}

// File positions and addresses in the packed directory are in u32 words.
fn read_at<T: bytemuck::Pod>(file: &File, offset: u64, len: usize) -> Result<Vec<T>> {
    let mut result = vec![T::zeroed(); len];
    let mut buf = bytemuck::cast_slice_mut(&mut result);
    let mut pos = offset;
    while !buf.is_empty() {
        let n = file.seek_read(buf, pos)?;
        ensure!(n > 0, "truncated cone input");
        pos += n as u64;
        buf = &mut buf[n..];
    }
    Ok(result)
}

struct Source<'a> {
    vertices: Vec<File>,
    table: File,
    detail: Option<File>,
    flags: &'a [u32],
}

struct Mesh {
    key: usize,
    draw: Draw,
    first: u32,
    count: usize,
    pack_id: usize,
    vertex_byte_offset: u64,
}

impl Source<'_> {
    fn mesh(&self, m: &Mesh) -> Result<Vec<u32>> {
        // Bound scratch space per worker. Very large assets remain unchanged.
        if m.count > 32_768 {
            return Ok(Vec::new());
        }
        let header = read_at::<u32>(&self.table, u64::from(m.first - 1) * 4, 1 + m.count)?;
        let offsets = &header[1..];
        let tree = if header[0] == 0 {
            Vec::new()
        } else {
            read_at::<[u32; 7]>(&self.table, u64::from(header[0]) * 4, m.count)?
        };
        // Each mesh owns a dense range in the table and (optionally) a
        // contiguous run of 64 KiB virtual pages. Group reads, not mesh draws.
        let block = |tag: u32, file: Option<&File>| -> Result<(u32, Vec<u32>)> {
            let mut first = u32::MAX;
            let mut last = 0;
            for &addr in offsets {
                if addr & DETAIL == tag {
                    first = first.min(addr);
                    last = last.max(addr);
                }
            }
            if first == u32::MAX {
                return Ok((0, Vec::new()));
            }
            let file = file.context("missing packed refinement data")?;
            let start = u64::from(first & !DETAIL);
            let end = (u64::from(last & !DETAIL) + 136).min(file.metadata()?.len() / 4);
            ensure!(
                start < end && end - start <= 8 << 20,
                "invalid cluster span"
            );
            Ok((first, read_at(file, start * 4, (end - start) as usize)?))
        };
        let blocks = [
            block(0, Some(&self.table))?,
            block(DETAIL, self.detail.as_ref())?,
        ];
        let mut clusters = Vec::with_capacity(m.count);
        let mut count = 0;
        for &addr in offsets {
            let (first, words) = &blocks[(addr >> 31) as usize];
            let w = words
                .get((addr - first) as usize..)
                .context("bad cluster offset")?;
            ensure!(w.len() >= 8, "missing cluster header");
            let (nv, nt) = (w[3] as usize, w[7] as usize);
            ensure!(
                (3..=64).contains(&nv) && (1..=64).contains(&nt) && w.len() >= 8 + nv + nt,
                "bad packed cluster length"
            );
            let (ids, tris) = w[8..8 + nv + nt].split_at(nv);
            count = count.max(*ids.iter().max().unwrap() as usize + 1);
            clusters.push((ids, tris));
        }
        if count > 1_000_000 {
            return Ok(Vec::new());
        }
        let verts = read_at::<VertexWords>(
            &self.vertices[m.pack_id],
            m.vertex_byte_offset,
            count,
        )?;
        let mut result = vec![0; m.count];
        let mut sets = HashMap::<[u32; 6], Vec<Face>>::new();
        for (i, (ids, tris)) in clusters.into_iter().enumerate() {
            let flags = |id: u32| {
                self.flags
                    .get(m.key + (verts[id as usize][4] >> 20) as usize)
                    .copied()
            };
            let f = flags(ids[0]).context("missing packed material binding")?;
            if f & MAT_FLAG_ALPHA_BLEND != 0 {
                if ids
                    .iter()
                    .all(|&id| flags(id).is_some_and(|m| m & MAT_FLAG_ALPHA_BLEND != 0))
                {
                    result[i] = BLEND;
                }
                continue;
            }
            if ids.iter().any(|&id| flags(id) != Some(f)) {
                continue;
            }
            let infer = f & MAT_FLAG_DOUBLE_SIDED != 0;
            if infer && (f & MASK != 0 || ids.iter().any(|&id| verts[id as usize][7] >> 24 != 255))
            {
                continue;
            }
            let mut group = infer.then(|| sets.entry(selection(tree.get(i))).or_default());
            let mut normals = [DVec3::ZERO; 64];
            for (&tri, dst) in tris.iter().zip(&mut normals) {
                let [a, b, c, _] = tri.to_le_bytes();
                ensure!(
                    (a.max(b).max(c) as usize) < ids.len(),
                    "invalid local index"
                );
                let points = [a, b, c].map(|local| ids[local as usize]);
                let p = points.map(|k| position(&verts[k as usize]));
                *dst = normal(p).normalize();
                if let Some(faces) = &mut group {
                    faces.push(Face { points, cluster: i });
                }
            }
            result[i] = cone(&normals[..tris.len()]) | if infer { RESTORE } else { 0 };
        }
        for faces in sets.values_mut() {
            certify(&verts, faces, &mut result);
        }
        Ok(result)
    }

    fn build(&self, meshes: &[Mesh]) -> Result<Vec<u32>> {
        let next = AtomicUsize::new(0);
        let workers = std::thread::available_parallelism()
            .map_or(1, usize::from)
            .min(6);
        let mut rows = std::thread::scope(|scope| -> Result<Vec<_>> {
            let mut jobs = Vec::new();
            for _ in 0..workers {
                jobs.push(scope.spawn(|| -> Result<Vec<_>> {
                    let mut rows = Vec::new();
                    while let Some(mesh) = meshes.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let records = self.mesh(mesh)?;
                        if records.iter().any(|&r| r != 0) {
                            rows.push((mesh.key, records));
                        }
                    }
                    Ok(rows)
                }));
            }
            let mut rows = Vec::new();
            for job in jobs {
                rows.extend(job.join().map_err(|_| anyhow!("cone worker stopped"))??);
            }
            Ok(rows)
        })?;
        rows.sort_unstable_by_key(|&(key, _)| key);
        let mut data = vec![0; self.flags.len()];
        for (key, records) in rows {
            data[key] = u32::try_from(data.len())?;
            data.extend(records);
        }
        Ok(data)
    }

    fn stamp(&self, meshes: &[Mesh]) -> Result<String> {
        // As with the VG page cache, immutable packed inputs are identified by
        // file size and write time. Hash the actual material policy and layout.
        let mut bytes = include_bytes!("cones.rs").to_vec();
        for file in self
            .vertices
            .iter()
            .chain(std::iter::once(&self.table))
            .chain(self.detail.iter())
        {
            let md = file.metadata()?;
            bytes.extend(md.len().to_le_bytes());
            bytes.extend(
                md.modified()?
                    .duration_since(UNIX_EPOCH)?
                    .as_nanos()
                    .to_le_bytes(),
            );
        }
        bytes.extend_from_slice(bytemuck::cast_slice(self.flags));
        for m in meshes {
            bytes.extend(m.key.to_le_bytes());
            bytes.extend(m.first.to_le_bytes());
            bytes.extend(m.count.to_le_bytes());
            bytes.extend_from_slice(bytemuck::bytes_of(&m.draw));
        }
        Ok(vectis_world::sha256_hex(&bytes))
    }
}

fn cached(path: &Path, stamp: &str, max_words: usize) -> Result<Vec<u32>> {
    let mut f = File::open(path)?;
    let mut key = [0u8; 64];
    f.read_exact(&mut key)?;
    ensure!(key == stamp.as_bytes(), "stale cone cache");
    let mut digest = [0u8; 64];
    f.read_exact(&mut digest)?;
    let len = (f.metadata()?.len() as usize)
        .checked_sub(128)
        .context("short cone cache")?;
    ensure!(
        len.is_multiple_of(4) && len / 4 <= max_words,
        "bad cone cache size"
    );
    let mut data = vec![0u32; len / 4];
    let buf = bytemuck::cast_slice_mut(&mut data);
    f.read_exact(buf)?;
    ensure!(
        digest == vectis_world::sha256_hex(buf).as_bytes(),
        "bad cone checksum"
    );
    Ok(data)
}

fn publish(path: &Path, stamp: &str, data: &[u32]) -> Result<()> {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let id = SERIAL.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("cones-{}-{id}.tmp", std::process::id()));
    let bytes = bytemuck::cast_slice(data);
    let mut f = File::create_new(&tmp)?;
    let result = (|| -> Result<()> {
        f.write_all(stamp.as_bytes())?;
        f.write_all(vectis_world::sha256_hex(bytes).as_bytes())?;
        f.write_all(bytes)?;
        drop(f);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn prepare(dir: &Path, path: &Path, instances: &[Instance], flags: &[u32]) -> Result<Vec<u32>> {
    let is_vg = path.extension().is_some_and(|e| e == "vg-bin");
    let source = Source {
        vertices: vec![File::open(dir.join("vertices.bin"))?],
        table: File::open(path)?,
        detail: is_vg
            .then(|| File::open(path.with_extension("vg-pages")))
            .transpose()?,
        flags,
    };
    let directory = read_at::<[u32; 2]>(&source.table, 0, flags.len())?;
    let mut draws = BTreeMap::new();
    for inst in instances {
        let draw = inst.draws[0];
        let old = draws.insert(inst.material_offset as usize, draw);
        ensure!(
            draw.base >= 0 && old.is_none_or(|a| a == draw),
            "aliased packed mesh"
        );
    }
    let mut meshes = Vec::with_capacity(draws.len());
    let mut words = flags.len();
    for (key, draw) in draws {
        let &[first, n] = directory.get(key).context("missing cone mesh")?;
        ensure!(first > 0 && n > 0, "invalid cone directory");
        words += n as usize;
        meshes.push(Mesh {
            key,
            draw,
            first,
            count: n as usize,
            pack_id: 0,
            vertex_byte_offset: draw.base as u64 * 32,
        });
    }
    ensure!(words <= 64 << 20, "cone metadata too large");
    let stamp = source.stamp(&meshes)?;
    let cache = path.with_extension(if is_vg { "vg-cones" } else { "lod-cones" });
    if let Ok(data) = cached(&cache, &stamp, words) {
        return Ok(data);
    }
    let data = source.build(&meshes)?;
    // A read-only pack remains usable. No source asset is modified.
    if let Err(e) = publish(&cache, &stamp, &data) {
        eprintln!("[core] Optional cone cache unavailable: {e:#}");
    }
    Ok(data)
}

pub(super) struct PackMeshSpec {
    pub(super) key: usize,
    pub(super) draw: Draw,
    pub(super) pack_id: usize,
    pub(super) vertex_byte_offset: u64,
}

fn prepare_from_packs(
    pack_paths: &[PathBuf],
    path: &Path,
    specs: &[PackMeshSpec],
    flags: &[u32],
) -> Result<Vec<u32>> {
    let is_vg = path.extension().is_some_and(|e| e == "vg-bin");
    let vertices = pack_paths
        .iter()
        .map(|p| File::open(p).with_context(|| format!("opening {}", p.display())))
        .collect::<Result<Vec<_>>>()?;
    let source = Source {
        vertices,
        table: File::open(path)?,
        detail: is_vg
            .then(|| File::open(path.with_extension("vg-pages")))
            .transpose()?,
        flags,
    };
    let directory = read_at::<[u32; 2]>(&source.table, 0, flags.len())?;
    let mut meshes = Vec::with_capacity(specs.len());
    let mut words = flags.len();
    for spec in specs {
        let &[first, n] = directory.get(spec.key).context("missing cone mesh")?;
        ensure!(first > 0 && n > 0, "invalid cone directory");
        ensure!(spec.pack_id < source.vertices.len(), "bad cone pack_id");
        words += n as usize;
        meshes.push(Mesh {
            key: spec.key,
            draw: spec.draw,
            first,
            count: n as usize,
            pack_id: spec.pack_id,
            vertex_byte_offset: spec.vertex_byte_offset,
        });
    }
    meshes.sort_unstable_by_key(|m| m.key);
    ensure!(words <= 64 << 20, "cone metadata too large");
    let stamp = source.stamp(&meshes)?;
    let cache = path.with_extension(if is_vg { "vg-cones" } else { "lod-cones" });
    if let Ok(data) = cached(&cache, &stamp, words) {
        return Ok(data);
    }
    let data = source.build(&meshes)?;
    if let Err(e) = publish(&cache, &stamp, &data) {
        eprintln!("[core] Optional cone cache unavailable: {e:#}");
    }
    Ok(data)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load_from_packs(
    ctx: &mut Dx12Context,
    pack_paths: &[PathBuf],
    path: &Path,
    specs: &[PackMeshSpec],
    mats: &[Material],
    ids: &[u32],
    srv: D3D12_CPU_DESCRIPTOR_HANDLE,
    budget: u64,
) -> Result<Option<PackedTable>> {
    if budget < 65536
        || matches!(
            std::env::var("VECTIS_PACKED_CONES").as_deref(),
            Ok("0" | "off" | "false")
        )
    {
        return Ok(None);
    }
    let start = Instant::now();
    let flags = ids
        .iter()
        .map(|&id| -> Result<_> {
            let material = mats.get(id as usize).context("invalid cone material")?;
            let alpha = if material.base_color_factor[3] == 1. {
                0
            } else {
                MAT_FLAG_ALPHA_MASK
            };
            Ok(material.flags | alpha)
        })
        .collect::<Result<Vec<_>>>()?;
    let words = prepare_from_packs(pack_paths, path, specs, &flags)?;
    if words.len() <= flags.len() {
        return Ok(None);
    }
    let records = &words[flags.len()..];
    let Some(table) = PackedTable::upload(ctx, &words, srv, budget, "packed cluster cones")? else {
        return Ok(None);
    };
    eprintln!(
        "[core] {} proven single-sided, {} normal cones, {} pure BLEND clusters, {} KiB in {:.3}s",
        records.iter().filter(|&&v| v & RESTORE != 0).count(),
        records.iter().filter(|&&v| v & !RESTORE > BLEND).count(),
        records.iter().filter(|&&v| v == BLEND).count(),
        table.bytes >> 10,
        start.elapsed().as_secs_f64()
    );
    Ok(Some(table))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load(
    ctx: &mut Dx12Context,
    dir: &Path,
    path: &Path,
    instances: &[Instance],
    mats: &[Material],
    ids: &[u32],
    srv: D3D12_CPU_DESCRIPTOR_HANDLE,
    budget: u64,
) -> Result<Option<PackedTable>> {
    if budget < 65536
        || matches!(
            std::env::var("VECTIS_PACKED_CONES").as_deref(),
            Ok("0" | "off" | "false")
        )
    {
        return Ok(None);
    }
    let start = Instant::now();
    let flags = ids
        .iter()
        .map(|&id| -> Result<_> {
            let material = mats.get(id as usize).context("invalid cone material")?;
            let alpha = if material.base_color_factor[3] == 1. {
                0
            } else {
                MAT_FLAG_ALPHA_MASK
            };
            Ok(material.flags | alpha)
        })
        .collect::<Result<Vec<_>>>()?;
    let words = prepare(dir, path, instances, &flags)?;
    if words.len() <= flags.len() {
        return Ok(None);
    }
    let records = &words[flags.len()..];
    let Some(table) = PackedTable::upload(ctx, &words, srv, budget, "packed cluster cones")? else {
        return Ok(None);
    };
    eprintln!(
        "[core] {} proven single-sided, {} normal cones, {} pure BLEND clusters, {} KiB in {:.3}s",
        records.iter().filter(|&&v| v & RESTORE != 0).count(),
        records.iter().filter(|&&v| v & !RESTORE > BLEND).count(),
        records.iter().filter(|&&v| v == BLEND).count(),
        table.bytes >> 10,
        start.elapsed().as_secs_f64()
    );
    Ok(Some(table))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TETRA: [[u32; 3]; 4] = [[0, 2, 1], [4, 1, 3], [0, 3, 2], [1, 2, 3]];

    fn vertices() -> [VertexWords; 5] {
        // The second face has a UV seam at the origin, including signed zero.
        let mut v = [[0; 8]; 5];
        for (i, vertex) in v.iter_mut().enumerate().skip(1).take(3) {
            vertex[i - 1] = 1f32.to_bits();
        }
        v[4][0] = (-0f32).to_bits();
        for vertex in &mut v {
            vertex[7] = u32::MAX;
        }
        v
    }

    #[test]
    fn only_closed_outward_shells_can_restore_single_sidedness() {
        let classify = |tris: &[[u32; 3]]| {
            let mut faces: Vec<_> = tris
                .iter()
                .enumerate()
                .map(|(cluster, &points)| Face { points, cluster })
                .collect();
            let mut records = vec![RESTORE; tris.len()];
            certify(&vertices(), &mut faces, &mut records);
            records
        };
        assert_eq!(classify(&TETRA), [RESTORE; 4]);
        assert_eq!(classify(&TETRA[..3]), [0; 3]);
        assert_eq!(classify(&TETRA.map(|[a, b, c]| [a, c, b])), [0; 4]);
        let mut flipped = TETRA;
        flipped[0].swap(0, 1);
        assert_eq!(classify(&flipped), [0; 4]);
        let mut nonmanifold = TETRA.to_vec();
        nonmanifold.push(TETRA[0]);
        assert_eq!(classify(&nonmanifold), [0; 5]);
        assert_eq!(classify(&[[0, 1, 2], [2, 1, 0]]), [0; 2]);
    }

    #[test]
    fn quantized_cone_covers_every_face() {
        assert_eq!(cone(&[DVec3::UNIT_Z, -DVec3::UNIT_Z]), 0);
        let ns = [DVec3::UNIT_Z, DVec3::new(-0.75, 0.1, 1.).normalize()];
        let [x, y, z, cut] = cone(&ns).to_le_bytes();
        let axis = DVec3::from_array([x, y, z].map(|i| i as i8 as f64)).normalize();
        assert!(cut > 0 && cut < 127);
        for n in ns {
            assert!(axis.dot(n) > 0. && axis.cross(n).length() <= cut as f64 / 127.);
        }
    }

    #[test]
    fn dense_and_paged_metadata_obey_alpha_and_lod_policy() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        fs::write(dir.join("vertices.bin"), bytemuck::cast_slice(&vertices()))?;
        let lod = dir.join("sample.bin");
        let mut table = vec![3u32, 4, 0, 0, 0, 0, 0];
        for (i, tri) in TETRA.iter().enumerate() {
            table[3 + i] = table.len() as u32;
            table.extend([0, 0, 0, 3, 0, 0, 0, 1]);
            table.extend(tri);
            table.push(0x020100);
        }
        let scene = [Instance::default()];
        let both = MAT_FLAG_DOUBLE_SIDED;
        fs::write(&lod, bytemuck::cast_slice(&table))?;
        let dense = prepare(dir, &lod, &scene, &[both])?;
        assert_eq!(dense.len(), 5);
        assert!(dense[1..]
            .iter()
            .all(|&v| v & RESTORE != 0 && v & !RESTORE > BLEND));
        assert_eq!(prepare(dir, &lod, &scene, &[both])?, dense);
        assert_eq!(
            prepare(dir, &lod, &scene, &[both | MAT_FLAG_ALPHA_MASK])?,
            [0]
        );
        let single = prepare(dir, &lod, &scene, &[0])?;
        assert!(single[1..].iter().all(|&v| v > BLEND && v & RESTORE == 0));
        let vg = lod.with_extension("vg-bin");
        let payload = table.split_off(table[6] as usize);
        table[6] = DETAIL;
        table[2] = table.len() as u32;
        for level in [0, 0, 0, 1] {
            table.extend([0, 0, 0, 0, (level as f32).to_bits(), u32::MAX, level]);
        }
        fs::write(&vg, bytemuck::cast_slice(&table))?;
        fs::write(
            vg.with_extension("vg-pages"),
            bytemuck::cast_slice(&payload),
        )?;
        // One face can change at a coarser LOD. Its static neighbors now
        // form an open shell and must keep their original double-sided flags.
        assert_eq!(prepare(dir, &vg, &scene, &[both])?, [0]);
        assert_eq!(
            prepare(dir, &vg, &scene, &[both | MAT_FLAG_ALPHA_BLEND])?,
            [1, 1, 1, 1, 1]
        );
        Ok(())
    }
}
