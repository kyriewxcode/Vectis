//! Immutable bindless meshlet pages. A slot holds every referenced page until
//! its direct queue fence completes, including pages evicted in later frames.
use super::*;
use std::cell::{Cell, RefCell};
use std::sync::{
    atomic::{AtomicU64, Ordering},
    mpsc, Arc,
};
use std::thread;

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
    clusters: u32,
    aligned_bytes: u64,
    lease_id: Option<u64>,
    last_graphics_fence: AtomicU64,
}

fn load(d: &ID3D12Device, root: &Path, hash: &str) -> Result<Page> {
    let path = root.join(format!("{hash}.vpage"));
    let data = std::fs::read(&path).with_context(|| format!("read {}", path.display()))?;
    ensure!(
        data.len() <= PAGE_BYTES as usize
            && !data.is_empty()
            && data.len().is_multiple_of(CLUSTER_BYTES)
            && vectis_world::sha256_hex(&data) == hash,
        "invalid meshlet page {hash}"
    );
    // Never issue an out-of-bounds mesh shader write from a malformed asset.
    for record in data.as_chunks::<CLUSTER_BYTES>().0 {
        let word = |i: usize| u32::from_le_bytes(record[i..i + 4].try_into().unwrap());
        let n = word(12);
        let t = word(28);
        let (max_verts, tri_base) = match &record[4092..] {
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
    let resource = create_upload_buffer(d, &data, "meshlet page")?;
    ensure!(
        size(d, &resource) == PAGE_BYTES,
        "meshlet page alignment is not 64KiB"
    );
    Ok(Page {
        resource,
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

#[derive(Default)]
pub(super) struct Cache {
    pages: RefCell<BTreeMap<(usize, usize), Arc<Page>>>,
    seen: RefCell<BTreeSet<(usize, usize)>>,
    readers: RefCell<Vec<Reader>>,
    tables: RefCell<Vec<Arc<Table>>>,
    generation: Cell<u64>,
    pending_storage_wait: RefCell<Option<(ID3D12Fence, u64)>>,
}

impl Renderer {
    /// Aligned meshlet-page allocations including pages retained by GPU work.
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
        if self.storage.records.is_empty() {
            if let Some(cache) = self.targets.as_mut().and_then(|t| t.mesh.as_mut()) {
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

pub(super) struct Flight {
    table: Arc<Table>,
    pinned: Vec<Arc<Page>>,
    pub storage_fence: Option<(ID3D12Fence, u64)>,
    pub fallback: BTreeSet<u32>,
    pub stats: MeshStats,
}

impl Flight {
    pub fn mark_submitted(&self, graphics_fence: u64) {
        for page in &self.pinned {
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

    pub fn prepare(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        v: &View,
        origins: &[[f32; 4]],
        mut source: Option<&mut (dyn MeshPageSource + 'static)>,
        completed_graphics_fence: u64,
    ) -> Result<Flight> {
        let f = v.validate()?;
        let directory = &s.library.mesh_pages;
        let capacity = usize::try_from(v.mesh_budget / PAGE_BYTES)?;
        let mut stats = MeshStats {
            budget: v.mesh_budget,
            ..Default::default()
        };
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
                        clusters: p.clusters,
                        aligned_bytes: p.aligned_bytes,
                        lease_id: p.lease_id,
                        last_graphics_fence: AtomicU64::new(0),
                    });
                }
                (out, batch.storage_fence)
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
                publish(d, s, &page, offsets[key] + id as u32, &mut stats);
                if !seen.insert((key, id)) {
                    stats.reuploads += 1;
                }
                pages.insert((key, id), Arc::new(page));
            }
        }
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
                clusters <= 65535,
                "LOD exceeds the 65535 meshlet amplification limit"
            );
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
        let storage_fence = self.pending_storage_wait.borrow().clone();
        Ok(Flight {
            table: self.table(d, table)?,
            pinned: references,
            storage_fence,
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

impl Targets {
    pub fn dispatch_mesh(&self, list: &ID3D12GraphicsCommandList) -> Result<()> {
        let ms: ID3D12GraphicsCommandList6 = list.cast()?;
        let draw = |commands: &str, count: &str| unsafe {
            ms.SetGraphicsRootShaderResourceView(20, addr(&self.resources[commands]));
            ms.SetGraphicsRootShaderResourceView(21, addr(&self.resources[count]));
            ms.DispatchMesh(
                self.max_commands.min(65535),
                self.max_commands.div_ceil(65535),
                1,
            );
        };
        if self.hiz.is_some() {
            draw("early_draws", "early_count");
            draw("late_draws", "late_count");
        } else {
            draw("commands", "stats");
        }
        Ok(())
    }
}
