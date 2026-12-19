//! Immutable bindless meshlet pages. A slot holds every referenced page until
//! its direct queue fence completes, including pages evicted in later frames.
use super::*;
use std::cell::RefCell;
use std::sync::{mpsc, Arc};
use std::thread;

const PAGE_BYTES: u64 = 65536;
const CLUSTER_BYTES: usize = 4096;

pub use vectis_render::metrics::MeshStats;

struct Page {
    resource: ID3D12Resource,
    clusters: u32,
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
        ensure!(
            &record[4092..] == b"VMS1" && (1..=64).contains(&n) && (1..=64).contains(&t),
            "bad cluster counts in {hash}"
        );
        for i in 0..t as usize {
            let p = 32 + 36 * 64 + 4 * i;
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
}

impl Renderer {
    /// Aligned meshlet-page allocations including pages retained by GPU work.
    /// Does not include the indexed scene or the per-frame indirection table.
    pub fn mesh_bytes(&self) -> u64 {
        self.targets
            .as_ref()
            .and_then(|t| t.mesh.as_ref())
            .map_or(0, |cache| cache.pages.borrow().len() as u64 * PAGE_BYTES)
    }

    pub(super) fn collect_mesh(&mut self) {
        if !self.storage.records.is_empty() {
            return;
        }
        if let Some(cache) = self.targets.as_mut().and_then(|t| t.mesh.as_mut()) {
            cache.tables.get_mut().clear();
            // A pending slot keeps its descriptor and backing allocation until
            // resolve_oldest has observed the corresponding queue fence.
            cache
                .pages
                .get_mut()
                .retain(|_, p| Arc::strong_count(p) > 1);
        }
    }
}

pub(super) struct Flight {
    table: Arc<Table>,
    _pinned: Vec<Arc<Page>>,
    pub fallback: BTreeSet<u32>,
    pub stats: MeshStats,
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

    pub fn prepare(
        &self,
        d: &ID3D12Device,
        s: &Storage,
        v: &View,
        origins: &[[f32; 4]],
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
        pages.retain(|&(key, _), page| {
            if wanted[key] {
                return true;
            }
            if Arc::strong_count(page) > 1 {
                stats.pending_bytes += PAGE_BYTES;
                true
            } else {
                stats.evictions += 1;
                false
            }
        });
        // Reserve all in-flight bytes before issuing any concurrent reads.
        let mut missing = Vec::new();
        let mut quota = if v.capture { usize::MAX } else { 4 };
        for key in selected {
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
                missing.push(address);
                if !required[key] {
                    quota -= 1;
                }
            }
        }
        let mut base = s.view_base + lighting::LIGHT_VIEWS + 1;
        let offsets: Vec<_> = directory
            .iter()
            .map(|chain| {
                let start = base;
                base += chain.len() as u32;
                start
            })
            .collect();
        if !missing.is_empty() {
            let loaded = self.fetch(d, s, &missing)?;
            let mut seen = self.seen.borrow_mut();
            for ((key, id), page) in missing.into_iter().zip(loaded) {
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
        stats.resident_bytes = pages.len() as u64 * PAGE_BYTES;
        Ok(Flight {
            table: self.table(d, table)?,
            _pinned: references,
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
