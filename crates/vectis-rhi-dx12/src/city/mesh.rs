//! Immutable bindless meshlet pages. A slot holds every referenced page until
//! its direct queue fence completes, including pages evicted in later frames.
use super::*;
pub(super) mod boot;
pub(super) mod packed;
mod queues;
mod stream;
pub(super) use queues::{compute_signature, Capacity, Queues};
use std::cell::{Cell, RefCell};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc, Arc,
};
use std::thread;
pub(super) use stream::AwaitRetirement;

const PAGE_BYTES: u64 = 65536;
const CLUSTER_BYTES: usize = 4096;

pub use vectis_render::metrics::MeshStats;

/// One meshlet page fetch request issued by the city renderer for a pluggable [`MeshPageSource`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshPageRequest {
    pub page_hash: String,
    pub path: PathBuf,
    pub generation: u64,
    pub priority: i32,
}

/// One GPU-readable meshlet page returned by a [`MeshPageSource`].
pub struct MeshPageLoaded {
    pub resource: ID3D12Resource,
    pub clusters: u32,
    pub aligned_bytes: u64,
    /// Optional opaque lease identifier returned to [`MeshPageSource::retire_page`]
    /// when this page is evicted or dropped.
    pub lease_id: Option<u64>,
}

/// Result batch returned by [`MeshPageSource::fetch_pages`] in exact request order.
pub struct MeshPageBatch {
    pub pages: Vec<MeshPageLoaded>,
    /// If present, the graphics queue executes `Wait(&fence, value)` before executing
    /// any command list consuming pages from this batch.
    pub storage_fence: Option<(ID3D12Fence, u64)>,
}

/// Pluggable meshlet page storage source (M17: loose files, VMPK packs, DirectStorage,
/// CPU/GPU decompression, and pooled placed heaps).
pub trait MeshPageSource {
    /// Fetch all `requests` into GPU-readable buffers in exact request order.
    fn fetch_pages(
        &mut self,
        device: &ID3D12Device,
        requests: &[MeshPageRequest],
    ) -> Result<MeshPageBatch>;

    /// Enqueue an evicted page's `lease_id` for deferred retirement after `graphics_fence`.
    fn retire_page(&mut self, lease_id: u64, graphics_fence: u64) {
        let _ = (lease_id, graphics_fence);
    }

    /// Reclaim retired page leases whose graphics fence (`<= completed_graphics_fence`)
    /// and internal storage fence have both completed. Returns reclaimed bytes.
    fn collect_retired(&mut self, completed_graphics_fence: u64) -> Result<u64> {
        let _ = completed_graphics_fence;
        Ok(0)
    }
}

struct Page {
    resource: ID3D12Resource,
    first_word: u64,
    _block: Option<Arc<()>>,
    clusters: u32,
    aligned_bytes: u64,
    lease_id: Option<u64>,
    last_graphics_fence: AtomicU64,
}

fn load(d: &ID3D12Device, root: &Path, hash: &str) -> Result<Page> {
    page_from_bytes(d, &read_page(root, hash)?)
}

fn read_page(root: &Path, hash: &str) -> Result<Vec<u8>> {
    let path = root.join(format!("{hash}.vpage"));
    let data = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    validate_page(hash, &data)?;
    Ok(data)
}

fn validate_page(hash: &str, data: &[u8]) -> Result<()> {
    ensure!(
        data.len() <= PAGE_BYTES as usize
            && !data.is_empty()
            && data.len().is_multiple_of(CLUSTER_BYTES)
            && vectis_world::sha256_hex(data) == hash,
        "invalid meshlet page {hash}"
    );
    // Never issue an out-of-bounds mesh shader write from a malformed asset.
    for record in data.as_chunks::<CLUSTER_BYTES>().0 {
        let word = |i: usize| u32::from_le_bytes(record[i..i + 4].try_into().unwrap());
        let n = word(12);
        let t = word(28);
        let (max_verts, tri_base) = match &record[4092..] {
            b"VMS3" => (59u32, 32usize + 59 * 64),
            b"VMS2" => (60u32, 32usize + 60 * 60),
            b"VMS1" => (64u32, 32usize + 36 * 64),
            _ => anyhow::bail!("bad cluster magic in {hash}"),
        };
        ensure!(
            (1..=max_verts).contains(&n) && (1..=64).contains(&t),
            "bad cluster counts in {hash}"
        );
        for i in 0..t as usize {
            let p = tri_base + 4 * i;
            ensure!(
                record[p..p + 3].iter().all(|&v| u32::from(v) < n),
                "bad local triangle in {hash}"
            );
        }
    }
    Ok(())
}
fn page_from_bytes(d: &ID3D12Device, data: &[u8]) -> Result<Page> {
    let resource = create_upload_buffer(d, data, "meshlet page")?;
    ensure!(
        size(d, &resource) == PAGE_BYTES,
        "meshlet page alignment is not 64KiB"
    );
    Ok(Page {
        resource,
        first_word: 0,
        _block: None,
        clusters: (data.len() / CLUSTER_BYTES) as u32,
        aligned_bytes: PAGE_BYTES,
        lease_id: None,
        last_graphics_fence: AtomicU64::new(0),
    })
}

fn publish(d: &ID3D12Device, s: &Storage, page: &Page, descriptor: u32, stats: &mut MeshStats) {
    let bytes = page.clusters as usize * CLUSTER_BYTES;
    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: DXGI_FORMAT_R32_TYPELESS,
        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Buffer: D3D12_BUFFER_SRV {
                FirstElement: page.first_word,
                Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                NumElements: (bytes / 4) as u32,
                ..Default::default()
            },
        },
    };
    unsafe {
        d.CreateShaderResourceView(&page.resource, Some(&desc), s.texture_heap.at(descriptor))
    };
    stats.uploads += 1;
    stats.read_bytes += bytes as u64;
}

// Up to four readers share a batch with the recording thread. Reads, integrity
// checks and independent committed resources run concurrently. Only the render
// thread touches descriptor slots; no batch survives a failed frame or retry.
struct Reader {
    request: Option<mpsc::SyncSender<String>>,
    reply: mpsc::Receiver<Result<Page>>,
    handle: Option<thread::JoinHandle<()>>,
}
impl Reader {
    fn new(device: ID3D12Device, root: PathBuf) -> Result<Self> {
        let (send, recv) = mpsc::sync_channel::<String>(1);
        let (done, reply) = mpsc::sync_channel(1);
        let handle = thread::Builder::new()
            .name("meshlet-pages".into())
            .spawn(move || {
                while let Ok(hash) = recv.recv() {
                    if done.send(load(&device, &root, &hash)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            request: Some(send),
            reply,
            handle: Some(handle),
        })
    }
}
impl Drop for Reader {
    fn drop(&mut self) {
        self.request.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

struct Table {
    data: Vec<u32>,
    resource: ID3D12Resource,
}

// Only for view-independent page sets. Keep one reference to the immutable
// selection instead of walking the scene and every page on each submission.
struct ResidentSet {
    revision: u64,
    table: Arc<Table>,
    pinned: Arc<[Arc<Page>]>,
    bytes: u64,
}

#[derive(Default)]
pub(super) struct Cache {
    packed_state: RefCell<packed::State>,
    boot_live: Cell<bool>,
    boot_blocks: RefCell<boot::Blocks>,
    index: std::cell::OnceCell<stream::Index>,
    stable: RefCell<Option<stream::Stable>>,
    lod_history: RefCell<stream::LodHistory>,
    warm_revision: Cell<Option<u64>>,
    prefetch: RefCell<Option<stream::Prefetch>>,
    pages: RefCell<BTreeMap<(usize, usize), Arc<Page>>>,
    seen: RefCell<BTreeSet<(usize, usize)>>,
    readers: RefCell<Vec<Reader>>,
    tables: RefCell<Vec<Arc<Table>>>,
    resident: RefCell<Option<ResidentSet>>,
    generation: Cell<u64>,
    pending_storage_wait: RefCell<Option<(ID3D12Fence, u64)>>,
}

impl Renderer {
    /// Aligned meshlet-page allocations including reservations for background
    /// uploads and pages retained by GPU work.
    /// Does not include the indexed scene or the per-frame indirection table.
    pub fn mesh_bytes(&self) -> u64 {
        self.targets
            .as_ref()
            .and_then(|t| t.mesh.as_ref())
            .map_or(0, |cache| {
                cache
                    .pages
                    .borrow()
                    .values()
                    .map(|p| p.aligned_bytes)
                    .sum::<u64>()
                    + cache.boot_blocks.borrow().unused_bytes()
                    + cache
                        .prefetch
                        .borrow()
                        .as_ref()
                        .map_or(0, stream::Prefetch::reserved_bytes)
            })
    }

    /// Install a pluggable M17 meshlet page source (e.g. VMPK / DirectStorage / placed heap).
    /// Flushes and retires any cached pages from the previous source first.
    pub fn set_mesh_page_source(&mut self, source: Box<dyn MeshPageSource>) -> Result<()> {
        self.flush()?;
        self.evict_all_mesh_pages()?;
        self.mesh_source = Some(source);
        Ok(())
    }

    /// Revert to the default V0.2 loose `.vpage` file reader, retiring any cached custom leases.
    pub fn clear_mesh_page_source(&mut self) -> Result<()> {
        self.flush()?;
        self.evict_all_mesh_pages()?;
        self.mesh_source = None;
        Ok(())
    }

    pub(super) fn evict_all_mesh_pages(&mut self) -> Result<()> {
        let completed = self.completed();
        if let Some(cache) = self.targets.as_mut().and_then(|t| t.mesh.as_mut()) {
            cache.evict_all(self.mesh_source.as_deref_mut(), completed)?;
        } else if let Some(source) = self.mesh_source.as_deref_mut() {
            let _ = source.collect_retired(completed)?;
        }
        Ok(())
    }

    pub(super) fn collect_mesh(&mut self) {
        let completed = self.completed();
        if !self.storage.is_streaming_world() && self.storage.records.is_empty() {
            if let Some(cache) = self.targets.as_mut().and_then(|t| t.mesh.as_mut()) {
                cache.resident.get_mut().take();
                cache.stable.get_mut().take();
                cache.warm_revision.set(None);
                cache.prefetch.get_mut().take();
                cache.tables.get_mut().clear();
                // A pending slot keeps its descriptor and backing allocation until
                // resolve_oldest has observed the corresponding queue fence.
                let mut retired = Vec::new();
                cache.pages.get_mut().retain(|_, p| {
                    if Arc::strong_count(p) > 1 {
                        true
                    } else {
                        if let Some(id) = p.lease_id {
                            retired.push((id, p.last_graphics_fence.load(Ordering::Relaxed)));
                        }
                        false
                    }
                });
                if let Some(source) = self.mesh_source.as_deref_mut() {
                    for (id, fence) in retired {
                        source.retire_page(id, fence);
                    }
                }
            }
        }
        if let Some(source) = self.mesh_source.as_deref_mut() {
            let _ = source.collect_retired(completed);
        }
    }
}

#[derive(Clone)]
pub(super) struct Flight {
    packed_cut: Option<Arc<Table>>,
    table: Arc<Table>,
    pinned: Arc<[Arc<Page>]>,
    pub storage_fence: Option<(ID3D12Fence, u64)>,
    pub fallback: BTreeSet<u32>,
    pub stats: MeshStats,
}

impl Flight {
    /// The table itself contains every cluster and references the scene's existing
    /// vertex buffer. These bytes are included in Storage::stats, not mesh_bytes().
    pub(super) fn packed(resource: ID3D12Resource, allocation_bytes: u64) -> Self {
        Self {
            packed_cut: None,
            table: Arc::new(Table {
                resource,
                data: Vec::new(),
            }),
            pinned: Arc::from([]),
            storage_fence: None,
            fallback: BTreeSet::new(),
            stats: MeshStats {
                resident_bytes: allocation_bytes,
                budget: allocation_bytes,
                ..Default::default()
            },
        }
    }

    pub fn mark_submitted(&self, graphics_fence: u64) {
        for page in self.pinned.iter() {
            page.last_graphics_fence
                .fetch_max(graphics_fence, Ordering::Relaxed);
        }
    }
}

impl Cache {
    fn fetch(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        missing: &[(usize, usize)],
    ) -> Result<Vec<Page>> {
        let mut output = Vec::with_capacity(missing.len());
        if missing.is_empty() {
            return Ok(output);
        }
        let root = s.library.root.join("shared/meshlets");
        let hash = |&(key, id): &(usize, usize)| &s.library.mesh_pages[key][id];
        let mut workers = self.readers.borrow_mut();
        for batch in missing.chunks(5) {
            let (local, parallel) = batch.split_last().unwrap();
            while workers.len() < parallel.len() {
                workers.push(Reader::new(d.clone(), root.clone())?);
            }
            let active = &workers[..parallel.len()];
            for (worker, key) in active.iter().zip(parallel) {
                worker
                    .request
                    .as_ref()
                    .unwrap()
                    .send(hash(key).clone())
                    .context("start meshlet page read")?;
            }
            let own = load(d, &root, hash(local));
            // Join every issued read even on a corrupted page. Accumulate in
            // request order rather than in the order the threads finished.
            let others: Vec<_> = active.iter().map(|w| w.reply.recv()).collect();
            for reply in others {
                output.push(reply.context("meshlet reader stopped")??);
            }
            output.push(own?);
        }
        Ok(output)
    }

    fn table(&self, d: &ID3D12Device, data: Vec<u32>) -> Result<Arc<Table>> {
        let mut tables = self.tables.borrow_mut();
        if let Some(t) = tables.iter().find(|t| t.data == data) {
            return Ok(t.clone());
        }
        // An identical table can be shared by any number of submissions. A
        // different one can overwrite a retired slot only after its fence.
        let bytes = bytemuck::cast_slice(&data);
        if let Some(t) = tables.iter_mut().find(|t| Arc::strong_count(t) == 1) {
            let free = Arc::get_mut(t).unwrap();
            if unsafe { free.resource.GetDesc().Width } < bytes.len() as u64 {
                free.resource = create_upload_buffer(d, bytes, "meshlet page table")?;
            } else {
                write(&free.resource, 0, bytes)?;
            }
            free.data = data;
            return Ok(t.clone());
        }
        let table = Arc::new(Table {
            resource: create_upload_buffer(d, bytes, "meshlet page table")?,
            data,
        });
        tables.push(table.clone());
        Ok(table)
    }

    pub fn clear_storage_wait(&self) {
        *self.pending_storage_wait.borrow_mut() = None;
    }

    pub fn evict_all(
        &mut self,
        source: Option<&mut (dyn MeshPageSource + 'static)>,
        completed_graphics_fence: u64,
    ) -> Result<()> {
        self.resident.get_mut().take();
        self.stable.get_mut().take();
        *self.packed_state.get_mut() = packed::State::default();
        self.warm_revision.set(None);
        self.prefetch.get_mut().take();
        self.tables.get_mut().clear();
        *self.pending_storage_wait.get_mut() = None;
        let drained = std::mem::take(self.pages.get_mut());
        if let Some(src) = source {
            for (_, page) in drained {
                if let Some(id) = page.lease_id {
                    src.retire_page(id, page.last_graphics_fence.load(Ordering::Relaxed));
                }
            }
            let _ = src.collect_retired(completed_graphics_fence)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn upload(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        source: Option<&mut (dyn MeshPageSource + 'static)>,
        mut missing: Vec<((usize, usize), i32)>,
        offsets: &[u32],
        pages: &mut BTreeMap<(usize, usize), Arc<Page>>,
        stats: &mut MeshStats,
    ) -> Result<()> {
        let directory = &s.library.mesh_pages;
        let boot_path = boot::path(
            stats,
            missing.len(),
            self.boot_live.get()
                && source.is_none()
                && pages.is_empty()
                && self.seen.borrow().is_empty(),
        );
        // Discard unusable speculation before making any replacement allocations.
        let prepared = s.mesh_boot.take().filter(|_| boot_path.is_some());
        if !missing.is_empty() {
            let (loaded, storage_fence) = if let Some(src) = source {
                let gen = self.generation.get().wrapping_add(1);
                self.generation.set(gen);
                let root = s.library.root.join("shared/meshlets");
                let reqs: Vec<MeshPageRequest> = missing
                    .iter()
                    .map(|&((key, id), priority)| {
                        let page_hash = s.library.mesh_pages[key][id].clone();
                        let path = root.join(format!("{page_hash}.vpage"));
                        MeshPageRequest {
                            page_hash,
                            path,
                            generation: gen,
                            priority,
                        }
                    })
                    .collect();
                let batch = src.fetch_pages(d, &reqs)?;
                ensure!(
                    batch.pages.len() == reqs.len(),
                    "MeshPageSource returned {} pages for {} requests",
                    batch.pages.len(),
                    reqs.len()
                );
                let mut out = Vec::with_capacity(batch.pages.len());
                for p in batch.pages {
                    ensure!(
                        (1..=16).contains(&p.clusters) && p.aligned_bytes > 0,
                        "invalid meshlet page metadata from MeshPageSource"
                    );
                    out.push(Page {
                        resource: p.resource,
                        first_word: 0,
                        _block: None,
                        clusters: p.clusters,
                        aligned_bytes: p.aligned_bytes,
                        lease_id: p.lease_id,
                        last_graphics_fence: AtomicU64::new(0),
                    });
                }
                (out, batch.storage_fence)
            } else if let Some(path) = boot_path {
                // The warm prefix may arrive in camera-dependent order. All
                // publication, table and SRV indices are by (mesh, page).
                missing.sort_unstable_by_key(|&(addr, _)| addr);
                let hashes: Vec<_> = missing
                    .iter()
                    .map(|&((k, i), _)| directory[k][i].as_str())
                    .collect();
                let root = s.library.root.join("shared/meshlets");
                let total = directory.iter().map(Vec::len).sum::<usize>();
                let share = boot::can_share(total, hashes.len(), stats.budget);
                let (loaded, blocks) = if let Some((_, pages, blocks)) =
                    prepared.filter(|(keys, _, _)| {
                        share && keys.iter().map(String::as_str).eq(hashes.iter().copied())
                    }) {
                    (pages, blocks)
                } else {
                    boot::load(d, &root, &path, &hashes, share)?
                };
                *self.boot_blocks.borrow_mut() = blocks;
                (loaded, None)
            } else {
                let addrs: Vec<_> = missing.iter().map(|&(addr, _)| addr).collect();
                (self.fetch(d, s, &addrs)?, None)
            };
            if let Some(wait) = storage_fence {
                *self.pending_storage_wait.borrow_mut() = Some(wait);
            }
            let mut seen = self.seen.borrow_mut();
            for (((key, id), _), page) in missing.into_iter().zip(loaded) {
                ensure!(
                    id + 1 == directory[key].len() || page.clusters == 16,
                    "short intermediate meshlet page"
                );
                publish(d, s, &page, offsets[key] + id as u32, stats);
                if !seen.insert((key, id)) {
                    stats.reuploads += 1;
                }
                pages.insert((key, id), Arc::new(page));
            }
        }
        Ok(())
    }
    pub fn prepare(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        v: &View,
        origins: &[[f32; 4]],
        mut source: Option<&mut (dyn MeshPageSource + 'static)>,
        completed_graphics_fence: u64,
    ) -> Result<Flight> {
        if let Some(resident) = &s.packed_lod {
            if let Some(index) = &s.packed_pages {
                return self.packed_stream(d, s, v, origins, index, resident);
            }
            return Ok(resident.clone());
        }
        // Authored instance LODs retain their independent fine/coarse chains.
        // An automatically generated hierarchy has a single chain per key.
        if v.virtual_geometry
            && s.library.far.is_empty()
            && s.library
                .cluster_pages
                .first()
                .is_some_and(|p| !p.is_empty())
        {
            // Capture and debug sweeps can request a camera-dependent set of
            // fine pages. Keep those out of the reusable live root pack.
            self.boot_live
                .set(!v.capture && !v.wait_for_mesh_detail && v.display.is_some());
            let mut flight = self.stream(d, s, v, origins, source, completed_graphics_fence)?;
            flight.stats.resident_bytes += self.boot_blocks.borrow().unused_bytes();
            return Ok(flight);
        }
        let f = v.validate()?;
        let directory = &s.library.mesh_pages;
        let capacity = usize::try_from(v.mesh_budget / PAGE_BYTES)?;
        let mut stats = MeshStats {
            budget: v.mesh_budget,
            ..Default::default()
        };
        // Targets::matches recreates the cache if budget or paging mode changes.
        // Authored LODs in virtual mode still require a fresh per-camera ranking.
        let static_demand = !v.virtual_geometry || s.library.far.is_empty();
        if let Some(set) = self.resident.borrow().as_ref() {
            if static_demand && set.revision == s.active_revision {
                stats.resident_bytes = set.bytes;
                return Ok(Flight {
                    packed_cut: None,
                    table: set.table.clone(),
                    pinned: set.pinned.clone(),
                    storage_fence: self.pending_storage_wait.borrow().clone(),
                    fallback: BTreeSet::new(),
                    stats,
                });
            }
        }
        // Drop the cache reference before inspecting in-flight page owners.
        self.resident.borrow_mut().take();
        // Geometry keys are dense. Accumulate demand in key order without a
        // pair of tree lookups (or an entire draw command) per instance.
        let mut required = vec![false; directory.len()];
        let mut near = vec![(u32::MAX, 0u32); directory.len()];
        for (_, instance) in s.records.values() {
            let [fine, coarse] = instance.draws.map(|m| m.reserved as usize);
            ensure!(
                fine < directory.len() && coarse < directory.len(),
                "meshlet page manifest missing, rebuild world"
            );
            required[coarse] = true;
            if !v.virtual_geometry {
                required[fine] = true;
            } else if instance.has_far != 0 {
                let origin = origins[instance.chunk as usize];
                let center = std::array::from_fn(|i| origin[i] + instance.center[i]);
                if f.classify(center, instance.extent, true) != Some(0) {
                    continue;
                }
                // Prefer nearer projected detail. Score by squared distance
                // normalized by squared extent. Use a stable key for ties.
                let dist = center.into_iter().map(|x| x * x).sum::<f32>();
                let radius = instance
                    .extent
                    .iter()
                    .map(|e| e * e)
                    .sum::<f32>()
                    .max(1e-10);
                let score = (dist / radius).to_bits();
                let entry = &mut near[fine];
                entry.0 = entry.0.min(score);
                entry.1 += 1;
            }
        }
        let mut selected: Vec<_> = (0..directory.len()).filter(|&key| required[key]).collect();
        let pinned = selected.iter().map(|&k| directory[k].len()).sum::<usize>();
        ensure!(
            pinned <= capacity,
            "mesh page budget exhausted: {} bytes required for pinned geometry, {} available",
            pinned as u64 * PAGE_BYTES,
            v.mesh_budget
        );
        let mut available = capacity - pinned;
        let mut wanted = required.clone();
        let mut priority: Vec<_> = near
            .iter()
            .enumerate()
            .filter_map(|(k, &(score, count))| (count != 0).then_some((score, k)))
            .collect();
        priority.sort_unstable();
        for &(_, key) in &priority {
            if !wanted[key] && directory[key].len() <= available {
                wanted[key] = true;
                selected.push(key);
                available -= directory[key].len();
            }
        }
        let mut pages = self.pages.borrow_mut();
        let mut evicted_leases = Vec::new();
        pages.retain(|&(key, _), page| {
            if wanted[key] {
                return true;
            }
            if Arc::strong_count(page) > 1 {
                stats.pending_bytes += page.aligned_bytes;
                true
            } else {
                stats.evictions += 1;
                if let Some(id) = page.lease_id {
                    evicted_leases.push((id, page.last_graphics_fence.load(Ordering::Relaxed)));
                }
                false
            }
        });
        if let Some(src) = source.as_mut() {
            for (id, fence) in evicted_leases {
                src.retire_page(id, fence);
            }
            let _ = src.collect_retired(completed_graphics_fence)?;
        }
        // Reserve all in-flight bytes before issuing any concurrent reads.
        let mut missing = Vec::new();
        let mut quota = if v.capture { usize::MAX } else { 4 };
        for (rank, key) in selected.into_iter().enumerate() {
            for id in 0..directory[key].len() {
                let address = (key, id);
                if pages.contains_key(&address) {
                    continue;
                }
                if pages.len() + missing.len() >= capacity || (!required[key] && quota == 0) {
                    ensure!(
                        !required[key],
                        "mesh page budget occupied by in-flight geometry"
                    );
                    break;
                }
                let prio = if required[key] {
                    i32::MAX
                } else {
                    (i32::MAX - 1).saturating_sub(rank as i32)
                };
                missing.push((address, prio));
                if !required[key] {
                    quota -= 1;
                }
            }
        }
        let mut base = s.view_base + lighting::LIGHT_VIEWS + store::VIEW_EXTRA_SRVS;
        let offsets: Vec<_> = directory
            .iter()
            .map(|chain| {
                let start = base;
                base += chain.len() as u32;
                start
            })
            .collect();
        self.upload(d, s, source, missing, &offsets, &mut pages, &mut stats)?;
        // Emit a canonical table regardless of camera-dependent load order.
        // Only complete chains may replace their coarse fallback.
        let mut table = Vec::with_capacity(2 * directory.len() + pages.len());
        table.resize((2 * directory.len()).max(1), 0u32);
        let mut references = Vec::with_capacity(pages.len());
        for (key, chain) in directory.iter().enumerate() {
            if !wanted[key] {
                continue;
            }
            let start = references.len();
            let mut clusters = 0;
            for id in 0..chain.len() {
                let Some(p) = pages.get(&(key, id)) else {
                    break;
                };
                clusters += p.clusters;
                references.push(p.clone());
            }
            if references.len() - start != chain.len() {
                ensure!(!required[key], "pinned meshlet chain incomplete");
                references.truncate(start);
                continue;
            }
            ensure!(
                clusters <= 65535 * 32,
                "LOD exceeds 65535 batches of 32 meshlets"
            );
            // One word immediately before the descriptor list points at the
            // optional parallel array of seven-word cluster nodes.
            let nodes = &s.library.cluster_lods[key];
            let node_base = if nodes.is_empty() {
                0
            } else {
                ensure!(
                    nodes.len() == clusters as usize,
                    "cluster hierarchy/page count mismatch"
                );
                let base = u32::try_from(table.len())?;
                for node in nodes {
                    ensure!(
                        node.parent.is_none_or(|id| (id as usize) < nodes.len()),
                        "cluster parent outside geometry"
                    );
                    table.extend(node.center.map(f32::to_bits));
                    table.extend([
                        node.radius.to_bits(),
                        node.error.to_bits(),
                        node.parent.unwrap_or(u32::MAX),
                        node.level,
                    ]);
                }
                base
            };
            table.push(node_base);
            table[key * 2] = u32::try_from(table.len())?;
            table[key * 2 + 1] = clusters;
            table.extend(offsets[key]..offsets[key] + chain.len() as u32);
        }
        let mut fallback = BTreeSet::new();
        for (key, (_, count)) in near.into_iter().enumerate() {
            if count != 0 && table[key * 2 + 1] == 0 {
                stats.fallback_instances += count;
                fallback.insert(key as u32);
            }
        }
        stats.resident_bytes = pages.values().map(|p| p.aligned_bytes).sum::<u64>();
        let table = self.table(d, table)?;
        let pinned: Arc<[_]> = references.into();
        if static_demand && stats.pending_bytes == 0 {
            *self.resident.borrow_mut() = Some(ResidentSet {
                revision: s.active_revision,
                table: table.clone(),
                pinned: pinned.clone(),
                bytes: stats.resident_bytes,
            });
        }
        Ok(Flight {
            packed_cut: None,
            table,
            pinned,
            storage_fence: self.pending_storage_wait.borrow().clone(),
            fallback,
            stats,
        })
    }
}

impl Flight {
    pub fn bind(&self, list: &ID3D12GraphicsCommandList, t: &Targets) {
        unsafe {
            list.SetComputeRootShaderResourceView(19, addr(&self.table.resource));
            list.SetGraphicsRootShaderResourceView(19, addr(&self.table.resource));
            list.SetComputeRootUnorderedAccessView(22, addr(&t.resources["mesh_stats"]));
            list.SetGraphicsRootUnorderedAccessView(22, addr(&t.resources["mesh_stats"]));
        }
    }
}

// Two root constants followed by D3D12_DISPATCH_MESH_ARGUMENTS.
pub(super) const ARG_STRIDE: u32 = 5 * 4;
type Stream = (&'static str, &'static str, &'static str);

pub(super) fn streams(hiz: bool) -> &'static [Stream] {
    if hiz {
        &[
            ("early_draws", "early_count", "mesh_early"),
            ("late_draws", "late_count", "mesh_late"),
        ]
    } else {
        &[("commands", "stats", "mesh_main")]
    }
}

pub(super) fn dispatch_signature(
    d: &ID3D12Device,
    root: &ID3D12RootSignature,
) -> Result<ID3D12CommandSignature> {
    let args = [
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: 0,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: 2,
                },
            },
        },
        D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH,
            ..Default::default()
        },
    ];
    let mut signature = None;
    unsafe {
        d.CreateCommandSignature(
            &D3D12_COMMAND_SIGNATURE_DESC {
                ByteStride: ARG_STRIDE,
                NumArgumentDescs: args.len() as u32,
                pArgumentDescs: args.as_ptr(),
                NodeMask: 0,
            },
            root,
            &mut signature,
        )
        .context("mesh dispatch command signature")?;
    }
    signature.context("missing mesh dispatch signature")
}

impl Targets {
    pub fn build_mesh_args(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        early: bool,
    ) -> Result<()> {
        let mesh = p.mesh_cull.as_ref().context("missing mesh pipelines")?;
        unsafe {
            for &(draws, count, args) in streams(self.hiz.is_some()) {
                if early != (self.hierarchy && args == "mesh_early") {
                    continue;
                }
                list.SetComputeRootShaderResourceView(20, addr(&self.resources[draws]));
                list.SetComputeRootShaderResourceView(21, addr(&self.resources[count]));
                list.SetComputeRootUnorderedAccessView(10, addr(&self.resources[args]));
                list.SetPipelineState(&mesh.reset_jobs);
                list.Dispatch(1, 1, 1);
                order_uav(list, &self.resources[args]);
                list.SetPipelineState(&mesh.args);
                list.Dispatch(self.max_commands.div_ceil(64), 1, 1);
            }
        }
        Ok(())
    }

    pub fn mesh_depth(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        early_only: bool,
    ) -> Result<()> {
        let draw = p
            .mesh_depth
            .as_ref()
            .context("missing mesh depth pipeline")?;
        self.dispatch_streams(
            list,
            p,
            self.hiz.is_some().then_some(early_only),
            draw,
            None,
        )
    }

    pub(super) fn dispatch_streams(
        &self,
        list: &ID3D12GraphicsCommandList,
        p: &Pipelines,
        early: Option<bool>,
        draw: &ID3D12PipelineState,
        vb: Option<&visibility::Shaders>,
    ) -> Result<()> {
        let mesh = p.mesh_cull.as_ref().context("missing mesh pipelines")?;
        let queues = self.queues.as_ref().context("missing cluster queues")?;
        let hybrid = vb.and_then(|s| s.tiles.as_ref());
        let classify = if let Some(h) = hybrid {
            &h.classify
        } else if vb.is_some() {
            &mesh.classify
        } else if p.mesh_depth.as_ref() == Some(draw) {
            &mesh.classify_depth
        } else if self.hiz.is_some() {
            unsafe {
                list.SetComputeRootUnorderedAccessView(14, addr(&self.resources["hiz_new"]));
            }
            &mesh.classify_hiz
        } else {
            &mesh.classify
        };
        for &(_, _, args) in streams(self.hiz.is_some()) {
            if early.is_some_and(|want| want != (args == "mesh_early")) {
                continue;
            }
            unsafe {
                list.SetComputeRootShaderResourceView(27, addr(&self.resources[args]));
            }
            queues.run(list, mesh, classify, draw, hybrid, self)?;
        }
        Ok(())
    }
}
