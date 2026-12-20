//! CPU residency and bounded read-ahead for BC7 virtual pages. A worker only
//! reads immutable sources. Atlas slots are assigned on the submission thread,
//! after the latest GPU feedback has ruled out obsolete completions.
use super::vt_source::{Source, TileReader};
use anyhow::{ensure, Context, Result};
use std::{
    cmp::Reverse,
    collections::{HashMap, HashSet},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
};

const PAGE: u32 = 128;
const TILE_BYTES: usize = 136 * 136; // BC7, including one block on each side
const MAX_PENDING: usize = 256; // < 5 MiB in completed asynchronous tiles

type SourceKey = (PathBuf, u32, u32, u64, bool);
type Upload = (u32, Vec<u8>);
type Reply = (u32, Option<Result<Vec<u8>>>);

#[derive(Clone, Debug, Default, serde::Serialize)]
pub(super) struct CacheStats {
    pub requested: usize,
    pub missing: usize,
    pub resident: usize,
    pub pending: usize,
    pub evictions: u64,
    pub uploads: u64,
}

#[derive(Clone, Copy)]
struct Page {
    source: u32,
    mip: u8,
    x: u8,
    y: u8,
    last_used: u64,
}

impl Page {
    fn read(self, reader: &mut TileReader, source: &Source) -> Result<Vec<u8>> {
        let bytes = reader.tile(source, self.mip.into(), self.x.into(), self.y.into())?;
        ensure!(bytes.len() == TILE_BYTES, "invalid BC7 page size");
        Ok(bytes)
    }
}

struct Job {
    id: u32,
    page: Page,
    source: Arc<Source>,
    wanted: Arc<AtomicBool>,
}

struct Worker {
    requests: Option<mpsc::SyncSender<Job>>,
    replies: Option<mpsc::Receiver<Reply>>,
    handle: Option<thread::JoinHandle<()>>,
}

impl Worker {
    fn new() -> Result<Self> {
        let (requests, input) = mpsc::sync_channel::<Job>(MAX_PENDING);
        let (output, replies) = mpsc::sync_channel(MAX_PENDING);
        let handle = thread::Builder::new()
            .name("vt-bc7-pages".into())
            .spawn(move || {
                let mut reader = TileReader::default();
                while let Ok(job) = input.recv() {
                    // A camera cut can make the whole queue obsolete. Send a
                    // cancellation receipt without waiting on these files.
                    let bytes = job
                        .wanted
                        .load(Ordering::Relaxed)
                        .then(|| job.page.read(&mut reader, &job.source));
                    if output.send((job.id, bytes)).is_err() {
                        break;
                    }
                }
            })?;
        Ok(Self {
            requests: Some(requests),
            replies: Some(replies),
            handle: Some(handle),
        })
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        // Cancel the backlog, even if the worker was inside a file read.
        self.replies.take();
        self.requests.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

pub(super) struct Cache {
    capacity: usize,
    entries: HashMap<SourceKey, [u32; 4]>,
    sources: Vec<Arc<Source>>,
    // Per-source residency changes, including evictions and rolled-back uploads.
    generations: Vec<u64>,
    pages: Vec<Page>,
    table: Vec<u32>,
    owners: Vec<u32>,
    epoch: u64,
    demand: Vec<u32>,
    pending: HashMap<u32, Arc<AtomicBool>>,
    worker: Worker,
    stats: CacheStats,
}

impl Cache {
    pub(super) fn new(slots: usize) -> Result<Self> {
        ensure!(
            (1..=u32::MAX as usize).contains(&slots),
            "invalid VT slot count"
        );
        Ok(Self {
            capacity: slots,
            entries: HashMap::new(),
            sources: Vec::new(),
            generations: Vec::new(),
            pages: Vec::new(),
            table: Vec::new(),
            owners: Vec::new(),
            epoch: 0,
            demand: Vec::new(),
            pending: HashMap::new(),
            worker: Worker::new()?,
            stats: CacheStats::default(),
        })
    }

    /// Descriptor indices can be recycled by streaming. Page IDs never are.
    pub(super) fn register(&mut self, source: Source) -> Result<[u32; 4]> {
        let Source {
            width,
            height,
            srgb,
            offset,
            ..
        } = source;
        let key = (source.path.clone(), width, height, offset, srgb);
        if let Some(&entry) = self.entries.get(&key) {
            return Ok(entry);
        }
        ensure!(
            [width, height]
                .into_iter()
                .all(|n| n.is_power_of_two() && (4..=16384).contains(&n)),
            "invalid VT dimensions"
        );
        let tail = source.tail_mip();
        let mut count = 0;
        for mip in 0..tail {
            count += ((width >> mip).div_ceil(PAGE) * (height >> mip).div_ceil(PAGE)) as usize;
        }
        ensure!(
            self.pages.len() + count <= (u32::MAX / 4) as usize,
            "VT table exceeds byte address range"
        );
        let first = self.pages.len() as u32 + 1;
        let index = u32::try_from(self.sources.len())?;
        for mip in 0..tail {
            for y in 0..(height >> mip).div_ceil(PAGE) {
                for x in 0..(width >> mip).div_ceil(PAGE) {
                    self.pages.push(Page {
                        source: index,
                        mip: mip as u8,
                        x: x as u8,
                        y: y as u8,
                        last_used: 0,
                    });
                }
            }
        }
        self.table.resize(self.pages.len(), 0);
        self.sources.push(Arc::new(source));
        self.generations.push(0);
        let entry = [width, height, tail | (u32::from(srgb) << 16), first];
        self.entries.insert(key, entry);
        Ok(entry)
    }

    pub(super) fn generation(&self, first: u32) -> u64 {
        if first == 0 {
            return 0;
        }
        self.generations[self.pages[(first - 1) as usize].source as usize]
    }

    pub(super) fn table(&self) -> &[u32] {
        &self.table
    }

    pub(super) fn stats(&self) -> CacheStats {
        CacheStats {
            pending: self.pending.len(),
            resident: self.owners.len(),
            ..self.stats
        }
    }

    /// Recording failed after update. Forget the speculative slot assignments,
    /// but keep source IDs and feedback valid for the next submission.
    pub(super) fn invalidate(&mut self) {
        for &id in &self.owners {
            self.generations[self.pages[id as usize].source as usize] += 1;
        }
        self.owners.clear();
        self.table.fill(0);
        self.stats.missing = self.demand.len();
    }

    fn feedback(&mut self, bits: &[u32]) {
        self.epoch += 1;
        self.demand.clear();
        let mut hits = 0;
        for (i, &word) in bits.iter().take(self.pages.len().div_ceil(32)).enumerate() {
            let mut word = word;
            while word != 0 {
                let id = i * 32 + word.trailing_zeros() as usize;
                word &= word - 1;
                if let Some(page) = self.pages.get_mut(id) {
                    page.last_used = self.epoch;
                    self.demand.push(id as u32);
                    hits += usize::from(self.table[id] != 0);
                }
            }
        }
        // This signal only saves I/O. Completions are checked again on the
        // submission thread, so racing a worker's load cannot publish stale data.
        for (&id, wanted) in &self.pending {
            wanted.store(
                self.pages[id as usize].last_used == self.epoch,
                Ordering::Relaxed,
            );
        }
        // Keep hits pinned even in overload. Fill any remaining space with
        // coarser requested mips first, then in physical file order.
        if self.demand.len() > self.capacity && hits < self.capacity {
            self.demand
                .sort_unstable_by_key(|&id| (Reverse(self.pages[id as usize].mip), id));
        }
        self.stats.requested = self.demand.len();
        self.stats.missing = self.demand.len() - hits;
    }

    /// Empty bits means no completed readback. A nonempty all-zero buffer
    /// means that this view no longer needs any streamed pages.
    pub(super) fn update(
        &mut self,
        bits: &[u32],
        limit: usize,
        blocking: bool,
    ) -> Result<Vec<Upload>> {
        if !bits.is_empty() {
            self.feedback(bits);
        }
        let hits = self.stats.requested - self.stats.missing;
        let available = self.capacity.min(self.demand.len()) - hits;
        let goal = limit.min(available);
        let mut batch = Vec::new();
        let mut staged = HashSet::new();
        let rx = self.worker.replies.as_ref().unwrap();
        // Drain outstanding requests before switching to deterministic reads.
        while !self.pending.is_empty() && (blocking || batch.len() < goal || available == 0) {
            let (id, data) = if blocking {
                rx.recv().context("VT page worker stopped")?
            } else {
                match rx.try_recv() {
                    Ok(reply) => reply,
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(e) => return Err(e.into()),
                }
            };
            self.pending.remove(&id);
            let Some(data) = data else { continue };
            if batch.len() < goal && self.pages[id as usize].last_used == self.epoch {
                batch.push((id, data?));
                staged.insert(id);
            }
        }
        let next = if blocking {
            goal - batch.len()
        } else {
            // The cap covers queued, in-progress and completed reads together.
            limit
                .saturating_mul(2)
                .min(MAX_PENDING)
                .min(available - batch.len())
                .saturating_sub(self.pending.len())
        };
        if next != 0 {
            let mut reader = TileReader::default();
            let mut remaining = next;
            for &id in &self.demand {
                if self.table[id as usize] != 0
                    || self.pending.contains_key(&id)
                    || staged.contains(&id)
                {
                    continue;
                }
                let page = self.pages[id as usize];
                let source = &self.sources[page.source as usize];
                if blocking {
                    batch.push((id, page.read(&mut reader, source)?));
                } else {
                    let wanted = Arc::new(AtomicBool::new(true));
                    self.worker
                        .requests
                        .as_ref()
                        .unwrap()
                        .try_send(Job {
                            id,
                            page,
                            source: Arc::clone(source),
                            wanted: Arc::clone(&wanted),
                        })
                        .map_err(|_| anyhow::anyhow!("VT page worker unavailable"))?;
                    self.pending.insert(id, wanted);
                }
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
        }
        // No slot or table changes until every read in this batch succeeded.
        self.publish(&mut batch);
        Ok(batch)
    }

    fn publish(&mut self, batch: &mut [Upload]) {
        let evict = batch
            .len()
            .saturating_sub(self.capacity - self.owners.len());
        let mut victims = Vec::new();
        if evict != 0 {
            for (slot, &id) in self.owners.iter().enumerate() {
                let age = self.pages[id as usize].last_used;
                if age != self.epoch {
                    victims.push((age, slot));
                }
            }
            victims.select_nth_unstable(evict - 1);
            victims.truncate(evict);
        }
        self.stats.evictions += evict as u64;
        self.stats.uploads += batch.len() as u64;
        self.stats.missing -= batch.len();
        for (id, _) in batch {
            let slot = if self.owners.len() < self.capacity {
                self.owners.push(*id);
                self.owners.len() - 1
            } else {
                let (_, slot) = victims.pop().unwrap();
                let old = self.owners[slot] as usize;
                self.generations[self.pages[old].source as usize] += 1;
                self.table[old] = 0;
                self.owners[slot] = *id;
                slot
            };
            self.table[*id as usize] = slot as u32 + 1;
            self.generations[self.pages[*id as usize].source as usize] += 1;
            *id = slot as u32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(dir: &tempfile::TempDir) -> Result<Source> {
        let path = dir.path().join("three.bc7");
        // One 256x128 image. Logical pages 0, 1 occupy the top mip, then
        // page 2 spans 128x64. Each page has its own sentinel BC7 bytes.
        let mut bytes = Vec::new();
        for _ in 0..32 {
            bytes.extend_from_slice(&[11; 512]);
            bytes.extend_from_slice(&[22; 512]);
        }
        bytes.extend_from_slice(&[33; 128 * 64]);
        for mip in 2usize..=8 {
            let blocks = |n: usize| (n >> (mip + 2)).max(1);
            bytes.extend(vec![44; blocks(256) * blocks(128) * 16]);
        }
        std::fs::write(&path, bytes)?;
        Ok(Source {
            path,
            width: 256,
            height: 128,
            srgb: true,
            offset: 0,
        })
    }

    #[test]
    fn feedback_layout_lru_and_recovery() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let image = source(&tmp)?;
        let mut cache = Cache::new(2)?;
        assert_eq!(cache.register(image.clone())?, [256, 128, 65538, 1]);
        assert_eq!(cache.register(image.clone())?[3], 1);
        let linear = Source {
            srgb: false,
            ..image
        };
        assert_eq!(cache.register(linear)?, [256, 128, 2, 4]);
        assert_eq!(cache.table(), &[0; 6]);
        let batch = cache.update(&[3], 1, true)?;
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].1[34 * 16 + 16], 11);
        assert_eq!(cache.stats().missing, 1);
        let next = cache.update(&[], 1, true)?;
        assert_eq!(next[0].1[34 * 16 + 16], 22);
        assert_eq!(cache.table(), &[1, 2, 0, 0, 0, 0]);
        assert_eq!((cache.generation(1), cache.generation(4)), (2, 0));
        // Refresh only page 0. Page 1 must be evicted before page 0.
        assert!(cache.update(&[1], 1, true)?.is_empty());
        let coarser = cache.update(&[4], 2, true)?;
        assert_eq!(coarser[0].0, 1);
        assert_eq!(coarser[0].1[0], 33);
        assert_eq!(cache.table(), &[1, 0, 2, 0, 0, 0]);
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!((cache.generation(1), cache.generation(4)), (4, 0));
        cache.invalidate();
        assert_eq!((cache.generation(1), cache.generation(4)), (6, 0));
        assert_eq!(cache.table(), &[0; 6]);
        assert_eq!(cache.stats().missing, 1);
        assert_eq!(cache.update(&[], 2, true)?.len(), 1);
        Ok(())
    }

    #[test]
    fn overload_pins_hits_and_ignores_padding() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut cache = Cache::new(2)?;
        cache.register(source(&tmp)?)?;
        let batch = cache.update(&[u32::MAX], 32, true)?;
        assert_eq!(batch.len(), 2);
        assert_ne!(batch[0].0, batch[1].0);
        assert_ne!(cache.table()[2], 0);
        assert_eq!(cache.stats().requested, 3);
        assert_eq!(cache.stats().missing, 1);
        for _ in 0..10 {
            assert!(cache.update(&[7], 32, false)?.is_empty());
            assert!(cache.update(&[7], 32, true)?.is_empty());
        }
        assert_eq!(cache.stats().pending, 0);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.stats().uploads, 2);
        Ok(())
    }

    #[test]
    fn short_feedback_and_cross_word_pages() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let image = source(&tmp)?;
        let mut cache = Cache::new(2)?;
        for i in 0..11 {
            let path = tmp.path().join(format!("image-{i}.bc7"));
            std::fs::copy(&image.path, &path)?;
            assert_eq!(
                cache.register(Source {
                    path,
                    ..image.clone()
                })?[3],
                3 * i + 1
            );
        }
        assert_eq!(cache.table().len(), 33);
        let batch = cache.update(&[1 << 31, 1], 2, true)?;
        assert_eq!(batch.len(), 2);
        assert_eq!(cache.table()[31..], [1, 2]);
        // An old readback has only one word. A zero word clears current
        // demand but does not evict anything without cache pressure.
        assert!(cache.update(&[0], 2, true)?.is_empty());
        assert_eq!(cache.stats().requested, 0);
        assert_eq!(cache.stats().resident, 2);
        assert_eq!(cache.table()[31..], [1, 2]);
        Ok(())
    }

    #[test]
    fn async_completion_does_not_replace_newer_demand() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut cache = Cache::new(2)?;
        cache.register(source(&tmp)?)?;
        assert!(cache.update(&[3], 1, false)?.is_empty());
        assert_eq!(cache.stats().pending, 2);
        assert_eq!(cache.table(), &[0; 3]);
        assert_eq!(cache.update(&[4], 2, true)?.len(), 1);
        assert_eq!(cache.table(), &[0, 0, 1]);
        assert!(cache.update(&[5], 1, false)?.is_empty());
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while cache.update(&[], 1, false)?.is_empty() {
            ensure!(std::time::Instant::now() < deadline, "VT worker timed out");
            thread::sleep(std::time::Duration::from_millis(1));
        }
        assert_eq!(cache.table(), &[2, 0, 1]);
        assert_eq!(cache.stats().pending, 0);
        assert_eq!(cache.stats().missing, 0);
        Ok(())
    }

    #[test]
    fn failed_read_does_not_publish_partial_batch() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let mut cache = Cache::new(3)?;
        let image = source(&tmp)?;
        cache.register(image.clone())?;
        cache.register(Source {
            path: tmp.path().join("missing.bc7"),
            ..image
        })?;
        assert!(cache.update(&[0b1001], 3, true).is_err());
        assert_eq!(cache.table(), &[0; 6]);
        assert_eq!(cache.stats().uploads, 0);
        assert_eq!(cache.update(&[1], 1, true)?.len(), 1);
        Ok(())
    }
}
