//! Split the verified indexed LOD table into a resident cut and 64 KiB
//! refinement pages. All addresses are u32 word offsets, never byte offsets.
use anyhow::{ensure, Context, Result};
use bytemuck::{cast_slice, cast_slice_mut};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    cmp::Reverse,
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, Write},
    path::{Path, PathBuf},
    time::UNIX_EPOCH,
};
use tempfile::NamedTempFile;

const VERSION: u32 = 1;
const PAGE_WORDS: usize = 65536 / 4;
const DETAIL: u32 = 1 << 31;
const ROOT: u32 = u32::MAX;
const NODE_WORDS: usize = 7;
const MAX_RECORD_WORDS: usize = 8 + 64 + 64;

#[derive(Deserialize)]
struct Dense {
    bytes: u64,
    checksum: String,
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
struct Directory {
    version: u32,
    source: String,
    bindings: usize,
    resident: Stamp,
    detail: Stamp,
    index_checksum: String,
    meshes: Vec<Mesh>,
}

#[derive(Serialize, Deserialize)]
struct Mesh {
    key: u32,
    roots: u32,
    first_page: u32,
    sphere_radius: f32,
    pages: Vec<Page>,
}

#[derive(Serialize, Deserialize)]
struct Page {
    // Highest parent error still missing if this page is not resident.
    error: f32,
    // Exclusive end in the mesh-local cluster array, including roots.
    end: u32,
}

fn index_checksum(meshes: &[Mesh]) -> Result<String> {
    let mut hash = Sha256::new();
    serde_json::to_writer(&mut hash, meshes)?;
    Ok(format!("{:x}", hash.finalize()))
}

fn cached(path: &Path, source: &str, bindings: usize) -> Result<bool> {
    // Do not defeat streaming by reading every detail page at startup.
    let index: Directory = serde_json::from_slice(&fs::read(path.with_extension("vg-json"))?)?;
    Ok(index.version == VERSION
        && index.source == source
        && index.bindings == bindings
        && index.resident == stamp(path)?
        && index.detail == stamp(&path.with_extension("vg-pages"))?
        && index.index_checksum == index_checksum(&index.meshes)?)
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

    fn push(&mut self, mesh: &mut Mesh, record: &[u32], error: f32, end: u32) -> Result<u32> {
        if self.buffer.len() + record.len() > PAGE_WORDS {
            self.finish_page()?;
        }
        ensure!(
            self.count < DETAIL / PAGE_WORDS as u32,
            "VG page address overflow"
        );
        if self.buffer.is_empty() {
            mesh.pages.push(Page { error, end });
        } else {
            mesh.pages.last_mut().unwrap().end = end;
        }
        let offset = self.count * PAGE_WORDS as u32 + self.buffer.len() as u32;
        self.buffer.extend_from_slice(record);
        Ok(DETAIL | offset)
    }
}

// A non-negative float's bits sort in numeric order. ROOT sorts before every
// finite error. Equal errors preserve dense order, even across page boundaries.
fn permutation(nodes: &[[u32; NODE_WORDS]], count: usize) -> Result<Vec<(u32, u32)>> {
    let mut order = Vec::with_capacity(count);
    for id in 0..count {
        let mut priority = ROOT;
        if let Some(node) = nodes.get(id) {
            let error = f32::from_bits(node[4]);
            ensure!(error.is_finite() && error >= 0., "invalid cluster error");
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

fn pack_mesh(
    key: usize,
    old_base: usize,
    count: usize,
    data: &[u32],
    base: usize,
    resident: &mut Vec<u32>,
    pages: &mut Pages<impl Write>,
) -> Result<Mesh> {
    let tree = data[0] != 0;
    let node_start = 1 + count;
    let header = node_start + if tree { count * NODE_WORDS } else { 0 };
    ensure!(
        data.len() >= header && (!tree || data[0] as usize == old_base + node_start),
        "invalid node table"
    );
    let nodes = data[node_start..header].as_chunks::<NODE_WORDS>().0;
    let offsets = &data[1..node_start];
    let order = permutation(nodes, count)?;
    let roots = order.partition_point(|&(priority, _)| priority == ROOT);
    ensure!(roots > 0, "no resident roots");
    let mut mesh = Mesh {
        key: key as u32,
        roots: roots as u32,
        first_page: pages.count,
        sphere_radius: 0.,
        pages: Vec::new(),
    };
    resident.clear();
    resident.resize(header, 0);
    let mut remap = vec![0; count];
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
                // Cover each switchable parent's sphere around the local origin.
                // Flat roots never trigger demand and must not inflate this bound.
                let parent = nodes[node[5] as usize];
                let [x, y, z, r, ..] = parent.map(f32::from_bits);
                let distance = (x * x + y * y + z * z).sqrt() + r;
                ensure!(r >= 0. && distance.is_finite(), "invalid parent sphere");
                mesh.sphere_radius = mesh.sphere_radius.max(distance);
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
    // A mesh owns complete pages. Even a partially occupied tail cannot be
    // shared with the next mesh, whose residency is decided independently.
    pages.finish_page()?;
    Ok(mesh)
}

fn generate(
    dense: &Path,
    words: usize,
    bindings: usize,
    resident: &mut File,
    detail: &mut File,
) -> Result<Vec<Mesh>> {
    let mut input = BufReader::new(File::open(dense)?);
    let mut output = BufWriter::new(resident);
    let mut pages = Pages {
        out: BufWriter::new(detail),
        count: 0,
        buffer: Vec::with_capacity(PAGE_WORDS),
    };
    let mut directory = vec![[0u32; 2]; bindings];
    input.read_exact(cast_slice_mut(&mut directory))?;
    output.write_all(cast_slice(&directory))?;
    let mut meshes = Vec::new();
    let mut data = Vec::new();
    let mut packed = Vec::new();
    let mut base = 2 * bindings;
    let mut old_base = base;
    for key in 0..bindings {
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
            pack_mesh(key, old_base, n, &data, base, &mut packed, &mut pages)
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
    Ok(meshes)
}

pub(super) fn prepare(dense: &Path) -> Result<PathBuf> {
    let dir = dense.parent().context("missing packed city directory")?;
    let meta = dense.with_extension("json");
    let source: Dense = serde_json::from_slice(&fs::read(&meta)?)?;
    let binding_bytes = dir.join("bindings.bin").metadata()?.len();
    ensure!(
        source.checksum.len() == 64
            && source.checksum.bytes().all(|b| b.is_ascii_hexdigit())
            && source.bytes == dense.metadata()?.len()
            && source.bytes <= u32::MAX as u64
            && source.bytes.is_multiple_of(4)
            && binding_bytes.is_multiple_of(4)
            && binding_bytes > 0
            && binding_bytes <= source.bytes / 2,
        "invalid dense LOD inputs"
    );
    let bindings = binding_bytes as usize / 4;
    let path = dense.with_extension("vg-bin");
    if cached(&path, &source.checksum, bindings).unwrap_or(false) {
        eprintln!("[core VG] cached {}", path.display());
        return Ok(path);
    }
    let detail = path.with_extension("vg-pages");
    let mut table = NamedTempFile::new_in(dir)?;
    let mut pages = NamedTempFile::new_in(dir)?;
    let meshes = generate(
        dense,
        source.bytes as usize / 4,
        bindings,
        table.as_file_mut(),
        pages.as_file_mut(),
    )?;
    let current: Dense = serde_json::from_slice(&fs::read(meta)?)?;
    ensure!(
        current.checksum == source.checksum,
        "dense LOD changed while paging"
    );
    // Replace each complete payload atomically. Commit the directory last so
    // a partial publication fails the file stamps and is rebuilt next time.
    table.persist(&path)?;
    pages.persist(&detail)?;
    let index = Directory {
        version: VERSION,
        source: source.checksum,
        bindings,
        resident: stamp(&path)?,
        detail: stamp(&detail)?,
        index_checksum: index_checksum(&meshes)?,
        meshes,
    };
    let mut sidecar = NamedTempFile::new_in(dir)?;
    {
        let mut output = BufWriter::new(sidecar.as_file_mut());
        serde_json::to_writer(&mut output, &index)?;
        output.flush()?;
    }
    sidecar.persist(path.with_extension("vg-json"))?;
    eprintln!(
        "[core VG] {} meshes, {} resident bytes, {} detail pages",
        index.meshes.len(),
        index.resident.bytes,
        index.detail.bytes / 65536
    );
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Dense emission order has children before parents. The first mesh mixes
    // a protected leaf root with a tree spanning three detail pages.
    fn fixture(dir: &Path) -> Result<PathBuf> {
        let dense = dir.join("cluster-lod.bin");
        fs::write(dir.join("bindings.bin"), [0u8; 5 * 4])?;
        let mut data = vec![0u32; 10];
        for (key, count) in [(1, 244), (3, 4), (4, 2)] {
            let first = data.len() + 1;
            data[2 * key] = first as u32;
            data[2 * key + 1] = count as u32;
            data.resize(first + count, 0);
            if key != 4 {
                data[first - 1] = data.len() as u32;
                for id in 0..count {
                    let (parent, error, level) = match id {
                        1 => (2, 3f32, 1),
                        2 => (ROOT, 9., 2),
                        3 => (ROOT, 0., 0),
                        0 | 125.. => (1, 0., 0),
                        _ => (2, 0., 0),
                    };
                    let radius = if id == 3 { 100f32 } else { level as f32 };
                    data.extend([
                        3f32.to_bits(),
                        4f32.to_bits(),
                        0,
                        radius.to_bits(),
                        error.to_bits(),
                        parent,
                        level,
                    ]);
                }
            }
            for id in 0..count {
                data[first + id] = data.len() as u32;
                data.extend([0, 0, 0, 64, 0, 0, 0, 64]);
                data.extend((0..64).map(|v| id as u32 * 64 + v));
                data.extend([0x00020100; 64]);
            }
        }
        let bytes = cast_slice::<_, u8>(&data);
        fs::write(&dense, bytes)?;
        let source = serde_json::json!({
            "bytes": bytes.len(),
            "checksum": format!("{:x}", Sha256::digest(bytes)),
        });
        fs::write(dense.with_extension("json"), source.to_string())?;
        Ok(dense)
    }

    fn words(path: &Path) -> Result<Vec<u32>> {
        Ok(fs::read(path)?
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect())
    }

    #[test]
    fn roots_remap_and_equal_error_pages_round_trip() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dense = fixture(tmp.path())?;
        let path = prepare(&dense)?;
        let index: Directory = serde_json::from_slice(&fs::read(path.with_extension("vg-json"))?)?;
        let old = words(&dense)?;
        let table = words(&path)?;
        let detail = words(&path.with_extension("vg-pages"))?;
        assert_eq!(detail.len(), 4 * PAGE_WORDS);
        assert_eq!(&table[..2], &[0, 0]);
        assert_eq!(&table[4..6], &[0, 0]);
        let layout: Vec<_> = index
            .meshes
            .iter()
            .map(|m| (m.key, m.roots, m.first_page, m.sphere_radius))
            .collect();
        assert_eq!(layout, [(1, 2, 0, 7.), (3, 2, 3, 7.), (4, 2, 4, 0.)]);
        let cuts: Vec<_> = index.meshes[0]
            .pages
            .iter()
            .map(|p| (p.error, p.end))
            .collect();
        assert_eq!(cuts, [(9., 122), (9., 242), (3., 244)]);
        assert!(index.meshes[2].pages.is_empty());
        let first = table[2] as usize;
        let nodes = table[first - 1] as usize;
        assert_eq!(table[first + 2], DETAIL);
        assert_eq!(table[nodes + 2 * NODE_WORDS + 5], 0);
        assert_eq!(table[nodes + 124 * NODE_WORDS + 5], 2);
        assert_eq!(
            table[table[6] as usize + 2],
            DETAIL | (3 * PAGE_WORDS) as u32
        );
        assert_eq!(table[table[8] as usize - 1], 0);
        assert!(detail[120 * MAX_RECORD_WORDS..PAGE_WORDS]
            .iter()
            .all(|&x| x == 0));
        assert!(detail[3 * PAGE_WORDS + 2 * MAX_RECORD_WORDS..]
            .iter()
            .all(|&x| x == 0));
        for mesh in &index.meshes {
            let key = mesh.key as usize * 2;
            assert_eq!(table[key + 1], old[key + 1]);
            let mut ids = Vec::new();
            for id in 0..table[key + 1] {
                let word = table[(table[key] + id) as usize];
                assert_eq!(word & DETAIL == 0, id < mesh.roots);
                let payload = if id < mesh.roots { &table } else { &detail };
                let start = (word & !DETAIL) as usize;
                let record = &payload[start..start + MAX_RECORD_WORDS];
                let original = record[8] / 64;
                let pos = old[(old[key] + original) as usize] as usize;
                assert_eq!(record, &old[pos..pos + MAX_RECORD_WORDS]);
                ids.push(original);
            }
            ids.sort_unstable();
            assert!(ids.into_iter().eq(0..table[key + 1]));
        }
        Ok(())
    }

    #[test]
    fn stale_cache_and_corrupt_directory_rebuild() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let dense = fixture(tmp.path())?;
        let path = prepare(&dense)?;
        let meta = path.with_extension("vg-json");
        let detail = path.with_extension("vg-pages");
        let original = fs::read(&detail)?;
        let mut index: Directory = serde_json::from_slice(&fs::read(&meta)?)?;
        assert!(cached(&path, &index.source, 5)?);
        assert!(!cached(&path, "changed", 5)?);
        index.meshes[0].pages[0].end -= 1;
        fs::write(&meta, serde_json::to_vec(&index)?)?;
        assert!(!cached(&path, &index.source, 5)?);
        prepare(&dense)?;
        assert!(cached(&path, &index.source, 5)?);
        fs::write(&detail, [0; 4])?;
        prepare(&dense)?;
        assert_eq!(fs::read(&detail)?, original);
        Ok(())
    }
}
