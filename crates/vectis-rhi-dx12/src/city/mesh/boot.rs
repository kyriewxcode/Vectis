//! Optional first-view cache. There is one replaceable pack per cache root.
//! The manifest's ordered hashes are still checked against the page bytes.
use super::*;
use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    sync::{Mutex, Weak},
    time::Instant,
};

const GROUP: usize = 128;
const STRIDE: usize = PAGE_BYTES as usize;
const HEADER: u64 = 8 + 64;
const MAGIC: &[u8; 8] = b"VMSBOOT1";

pub(super) fn path(stats: &MeshStats, count: usize, first: bool) -> Option<PathBuf> {
    if !first || !stats.streaming || count < GROUP {
        return None;
    }
    cache_path()
}

fn cache_path() -> Option<PathBuf> {
    let cache = std::env::var_os("VECTIS_CITY_CACHE").filter(|p| !p.is_empty() && p != "0")?;
    Some(PathBuf::from(cache).join("mesh-boot.pack"))
}

// Speculation never reads loose files or changes what stream::Plan chooses.
// Only an existing pack of all library roots can be launched before the
// active cells are known. Recheck the actual sorted demand before publication.
type Ready = (Vec<String>, Vec<Page>, Blocks);

#[derive(Default)]
pub(in super::super) struct Prefetch(Mutex<Option<thread::JoinHandle<Result<Ready>>>>);

fn root_pages(nodes: &[ClusterNode], pages: usize) -> usize {
    // Root records form a contiguous prefix. A mesh with no LOD tree
    // keeps all its pages in the root set.
    if nodes.is_empty() {
        pages
    } else {
        nodes
            .partition_point(|n| n.parent.is_none())
            .div_ceil(STRIDE / CLUSTER_BYTES)
    }
}

impl Prefetch {
    pub(in super::super) fn start(device: &ID3D12Device, lib: &Library, budget: u64) -> Self {
        let Some(path) = cache_path() else {
            return Self::default();
        };
        if !lib.far.is_empty() || lib.mesh_pages.len() != lib.cluster_lods.len() || !path.is_file()
        {
            return Self::default();
        }
        let total = lib.mesh_pages.iter().map(Vec::len).sum();
        let mut roots = Vec::new();
        for (pages, nodes) in lib.mesh_pages.iter().zip(&lib.cluster_lods) {
            let count = root_pages(nodes, pages.len());
            let Some(prefix) = pages.get(..count) else {
                return Self::default();
            };
            roots.extend_from_slice(prefix);
        }
        if roots.len() < GROUP || !can_share(total, roots.len(), budget) {
            return Self::default();
        }
        let expected: Vec<_> = roots.iter().map(String::as_str).collect();
        let Ok(file) = open(&path, &expected) else {
            return Self::default();
        };
        let device = device.clone();
        let root = lib.root.join("shared/meshlets");
        let worker = thread::Builder::new()
            .name("mesh-boot".into())
            .spawn(move || {
                let start = Instant::now();
                let hashes: Vec<_> = roots.iter().map(String::as_str).collect();
                let (pages, blocks, _) = fetch(&device, &root, &hashes, true, Pack::Hit(file))?;
                if std::env::var_os("VECTIS_STARTUP_LOG").is_some() {
                    eprintln!(
                        "  Mesh boot prefetched {} pages in {:.1} ms",
                        roots.len(),
                        start.elapsed().as_secs_f64() * 1e3
                    );
                }
                Ok((roots, pages, blocks))
            })
            .ok();
        Self(Mutex::new(worker))
    }

    pub(super) fn take(&self) -> Option<Ready> {
        let worker = self.0.lock().unwrap().take()?;
        let start = Instant::now();
        let ready = worker.join().ok()?.ok()?;
        if std::env::var_os("VECTIS_STARTUP_LOG").is_some() {
            eprintln!(
                "  Mesh boot wait {:.1} ms",
                start.elapsed().as_secs_f64() * 1e3
            );
        }
        Some(ready)
    }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        drop(self.take());
    }
}

// Under pressure, keep the usual individually reclaimable resources. Only
// group pages if the budget covers even the entire directory plus every
// bootstrap byte retained by a partially evicted block.
pub(super) fn can_share(total: usize, initial: usize, budget: u64) -> bool {
    total.saturating_add(initial) as u64 <= budget / PAGE_BYTES
}

#[derive(Default)]
pub(super) struct Blocks(Vec<(Weak<()>, usize)>);
impl Blocks {
    pub(super) fn unused_bytes(&self) -> u64 {
        // One token per distinct Page, independent of in-flight Arc<Page>s.
        self.0
            .iter()
            .map(|(token, count)| match token.strong_count() {
                0 => 0,
                live => (count - live) as u64 * PAGE_BYTES,
            })
            .sum()
    }
}

fn header(hashes: &[&str]) -> [u8; HEADER as usize] {
    let mut data = [0; HEADER as usize];
    data[..8].copy_from_slice(MAGIC);
    data[8..].copy_from_slice(vectis_world::sha256_hex(hashes.concat().as_bytes()).as_bytes());
    data
}

// Each group starts with one cluster count per page, followed by fixed
// 64-KiB slots. Padding at the end of a short page is outside its SRV.
fn decode(group: &[u8], hashes: &[&str]) -> Result<()> {
    ensure!(
        group.len() == hashes.len() * (STRIDE + 1),
        "short boot group"
    );
    let (counts, bytes) = group.split_at(hashes.len());
    for ((&n, hash), slot) in counts.iter().zip(hashes).zip(bytes.as_chunks::<STRIDE>().0) {
        ensure!((1..=16).contains(&n), "invalid boot page size");
        validate_page(hash, &slot[..n as usize * CLUSTER_BYTES])?;
    }
    Ok(())
}

fn encode(root: &Path, group: &mut [u8], hashes: &[&str]) -> Result<()> {
    let (counts, bytes) = group.split_at_mut(hashes.len());
    for ((n, hash), slot) in counts
        .iter_mut()
        .zip(hashes)
        .zip(bytes.as_chunks_mut::<STRIDE>().0)
    {
        let data = read_page(root, hash)?;
        *n = (data.len() / CLUSTER_BYTES) as u8;
        slot[..data.len()].copy_from_slice(&data);
        slot[data.len()..].fill(0);
    }
    Ok(())
}

fn upload(device: &ID3D12Device, group: &[u8], count: usize, share: bool) -> Result<Vec<Page>> {
    let (counts, bytes) = group.split_at(count);
    if !share || count == 1 {
        return counts
            .iter()
            .zip(bytes.as_chunks::<STRIDE>().0)
            .map(|(&n, slot)| page_from_bytes(device, &slot[..n as usize * CLUSTER_BYTES]))
            .collect();
    }
    let resource = create_upload_buffer(device, bytes, "meshlet boot pages")?;
    ensure!(
        size(device, &resource) == bytes.len() as u64,
        "unexpected boot allocation alignment"
    );
    let token = Arc::new(());
    Ok(counts
        .iter()
        .enumerate()
        .map(|(i, &n)| Page {
            resource: resource.clone(),
            first_word: i as u64 * (PAGE_BYTES / 4),
            _block: Some(token.clone()),
            clusters: n.into(),
            aligned_bytes: PAGE_BYTES,
            lease_id: None,
            last_graphics_fence: AtomicU64::new(0),
        })
        .collect())
}

fn open(path: &Path, hashes: &[&str]) -> Result<File> {
    let mut file = File::open(path)?;
    let mut bytes = [0; HEADER as usize];
    file.read_exact(&mut bytes)?;
    ensure!(
        bytes == header(hashes)
            && file.metadata()?.len() == HEADER + hashes.len() as u64 * (PAGE_BYTES + 1),
        "stale meshlet pack"
    );
    Ok(file)
}

fn writer(path: &Path, hashes: &[&str]) -> Result<File> {
    fs::create_dir_all(path.parent().unwrap())?;
    let mut file = File::options()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)?;
    file.try_lock()?;
    file.set_len(0)?;
    file.write_all(&header(hashes))?;
    Ok(file)
}

enum Pack {
    Hit(File),
    Build(Option<File>),
}

fn fetch(
    device: &ID3D12Device,
    root: &Path,
    hashes: &[&str],
    share: bool,
    pack: Pack,
) -> Result<(Vec<Page>, Blocks, Pack)> {
    // Read the hot file in order while other threads verify and upload earlier
    // groups. Scratch is bounded by one 8-MiB group per participating reader.
    let state = Mutex::new((0usize, pack));
    let workers = thread::available_parallelism()
        .map_or(4, usize::from)
        .min(12)
        .min(hashes.len().div_ceil(GROUP));
    let mut groups = thread::scope(|scope| -> Result<Vec<_>> {
        let run = || -> Result<Vec<_>> {
            let mut completed = Vec::new();
            let mut scratch = vec![0u8; GROUP * (STRIDE + 1)];
            loop {
                let (start, group, wanted, hit) = {
                    let mut guard = state.lock().unwrap();
                    let start = guard.0;
                    if start >= hashes.len() {
                        break;
                    }
                    let wanted = &hashes[start..(start + GROUP).min(hashes.len())];
                    let group = &mut scratch[..wanted.len() * (STRIDE + 1)];
                    guard.0 += GROUP;
                    let hit = if let Pack::Hit(file) = &mut guard.1 {
                        file.read_exact(group)?;
                        true
                    } else {
                        false
                    };
                    (start, group, wanted, hit)
                };
                if hit {
                    decode(group, wanted)?;
                } else {
                    encode(root, group, wanted)?;
                    if let Pack::Build(writer) = &mut state.lock().unwrap().1 {
                        if let Some(file) = writer {
                            let offset = HEADER + start as u64 * (PAGE_BYTES + 1);
                            if file
                                .seek(SeekFrom::Start(offset))
                                .and_then(|_| file.write_all(group))
                                .is_err()
                            {
                                *writer = None;
                            }
                        }
                    }
                }
                completed.push((start, upload(device, group, wanted.len(), share)?));
            }
            Ok(completed)
        };
        let threads: Vec<_> = (1..workers).map(|_| scope.spawn(run)).collect();
        let mut groups = run()?;
        for t in threads {
            groups.extend(
                t.join()
                    .map_err(|_| anyhow!("meshlet boot reader stopped"))??,
            );
        }
        Ok(groups)
    })?;
    groups.sort_unstable_by_key(|(start, _)| *start);
    let mut pages = Vec::with_capacity(hashes.len());
    let mut blocks = Blocks::default();
    for (_, group) in groups {
        if let Some(token) = &group[0]._block {
            blocks.0.push((Arc::downgrade(token), group.len()));
        }
        pages.extend(group);
    }
    Ok((pages, blocks, state.into_inner().unwrap().1))
}

pub(super) fn load(
    device: &ID3D12Device,
    root: &Path,
    path: &Path,
    hashes: &[&str],
    share: bool,
) -> Result<(Vec<Page>, Blocks)> {
    let start = Instant::now();
    let cached =
        open(path, hashes).and_then(|file| fetch(device, root, hashes, share, Pack::Hit(file)));
    let hit = cached.is_ok();
    let (pages, blocks, _) = match cached {
        Ok(data) => data,
        Err(_) => {
            let tmp = path.with_extension("tmp");
            let writer = writer(&tmp, hashes).ok();
            let result = fetch(device, root, hashes, share, Pack::Build(writer))?;
            if let Pack::Build(Some(_)) = &result.2 {
                // The writer holds the exclusive temporary file lock through
                // publication. Unwritable caches do not prevent loose reads.
                let _ = fs::rename(tmp, path);
            }
            result
        }
    };
    if std::env::var_os("VECTIS_STARTUP_LOG").is_some() {
        eprintln!(
            "  Mesh boot {}: {} pages, {} grouped buffers, {:.1} ms",
            if hit { "hit" } else { "miss" },
            pages.len(),
            blocks.0.len(),
            start.elapsed().as_secs_f64() * 1e3
        );
    }
    Ok((pages, blocks))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(magic: &[u8; 4]) -> [u8; CLUSTER_BYTES] {
        let mut page = [0; CLUSTER_BYTES];
        page[12] = 3;
        page[28] = 1;
        page[4092..].copy_from_slice(magic);
        page
    }

    #[test]
    fn grouped_bytes_validate_order_length_and_content() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let a = record(b"VMS2").repeat(16);
        let b = record(b"VMS3");
        let ha = vectis_world::sha256_hex(&a);
        let hb = vectis_world::sha256_hex(&b);
        let hashes = [ha.as_str(), hb.as_str()];
        fs::write(root.join(format!("{ha}.vpage")), &a)?;
        fs::write(root.join(format!("{hb}.vpage")), b)?;
        let mut group = vec![0xff; 2 * (STRIDE + 1)];
        encode(root, &mut group, &hashes)?;
        assert_eq!(&group[..2], &[16, 1]);
        assert!(group[2 + STRIDE + CLUSTER_BYTES..].iter().all(|&b| b == 0));
        decode(&group, &hashes)?;
        let path = root.join("mesh-boot.pack");
        let tmp = path.with_extension("tmp");
        let mut f = writer(&tmp, &hashes)?;
        f.write_all(&group)?;
        fs::rename(&tmp, &path)?;
        drop(f);
        let mut restored = Vec::new();
        open(&path, &hashes)?.read_to_end(&mut restored)?;
        assert_eq!(restored, group);
        assert!(open(&path, &[&hb, &ha]).is_err());
        group[1] = 17;
        assert!(decode(&group, &hashes).is_err());
        group[1] = 1;
        group[2 + STRIDE] ^= 1;
        assert!(decode(&group, &hashes).is_err());
        assert!(decode(&group[1..], &hashes).is_err());
        File::options()
            .write(true)
            .open(&path)?
            .set_len(HEADER + 100)?;
        assert!(open(&path, &hashes).is_err());
        Ok(())
    }

    #[test]
    fn matching_digest_does_not_bypass_record_checks() {
        let mut group = vec![0; STRIDE + 1];
        group[0] = 1;
        for (magic, verts) in [(b"VMS1", 36 * 64), (b"VMS2", 60 * 60), (b"VMS3", 64 * 59)] {
            group[1..1 + CLUSTER_BYTES].copy_from_slice(&record(magic));
            group[1 + 32 + verts] = 3;
            let hash = vectis_world::sha256_hex(&group[1..1 + CLUSTER_BYTES]);
            assert!(decode(&group, &[&hash]).is_err());
        }
    }

    #[test]
    fn grouped_allocations_respect_budget_and_retire_as_a_unit() {
        assert!(!can_share(512, 128, 640 * PAGE_BYTES - 1));
        assert!(can_share(512, 128, 640 * PAGE_BYTES));
        let mut owners: Vec<_> = std::iter::repeat_n(Arc::new(()), GROUP).collect();
        let blocks = Blocks(vec![(Arc::downgrade(&owners[0]), owners.len())]);
        assert_eq!(blocks.unused_bytes(), 0);
        owners.truncate(1);
        assert_eq!(
            blocks.unused_bytes() + PAGE_BYTES,
            GROUP as u64 * PAGE_BYTES
        );
        owners.clear();
        assert_eq!(blocks.unused_bytes(), 0);
    }

    #[test]
    fn speculation_includes_only_root_pages_and_all_flat_pages() {
        let mut nodes = vec![
            ClusterNode {
                group: 0,
                center: [0.; 3],
                radius: 1.,
                error: 1.,
                parent: None,
                level: 1,
            };
            48
        ];
        assert_eq!(root_pages(&[], 3), 3);
        assert_eq!(root_pages(&nodes, 3), 3);
        for node in &mut nodes[17..] {
            node.parent = Some(0);
        }
        assert_eq!(root_pages(&nodes, 3), 2);
        nodes[16].parent = Some(0);
        assert_eq!(root_pages(&nodes, 3), 1);
        assert!(Prefetch::default().take().is_none());
    }
}
