//! Background reads for one immutable world revision. A completion only transfers
//! ownership of decoded data. The scheduler decides when to make it visible.
mod source;

use std::cmp::Reverse;
use std::collections::{BTreeMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use vectis_math::ChunkCoord;
use vectis_protocol::{EntityInitialParams, EntityPhysicsSpec, SnapshotEntityRecord};
use vectis_world::{LoadedGeometryAsset, LoadedTextureAsset, MaterialAsset, WorldManifest};

use source::Source;

/// Render-only clients may already own the decoded assets. Chunks always
/// provide validated entity records, transforms and asset identities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssetSource {
    Baked,
    ExternalTextures,
    RenderPack,
}

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd, Serialize, Deserialize)]
pub enum ResourceKey {
    Geometry(String),
    Material(String),
    Texture(String),
}

#[derive(Debug)]
pub enum Resource {
    Geometry(LoadedGeometryAsset),
    Material(MaterialAsset),
    Texture(LoadedTextureAsset),
}

impl Resource {
    /// Decoded payload bytes, in the same units as the asset catalog.
    pub fn cpu_bytes(&self) -> u64 {
        match self {
            Self::Geometry(data) => data.decoded_bytes,
            Self::Material(_) => std::mem::size_of::<MaterialAsset>() as u64,
            Self::Texture(data) => data.decoded_bytes,
        }
    }
}

#[derive(Debug)]
pub struct LoadedChunk {
    pub chunk: ChunkCoord,
    /// Includes the primary record of each object crossing into this chunk.
    pub entities: Vec<SnapshotEntityRecord>,
    /// Per-entity non-identity orientation quaternions `[x, y, z, w]` loaded from `.vchunk`.
    pub rotations: BTreeMap<String, [f64; 4]>,
    /// Per-entity authored physics specs (CPU-readable collision & rigid-body metadata).
    pub physics_specs: BTreeMap<String, EntityPhysicsSpec>,
    /// Per-entity initial authored parameters preserved separately from runtime physics state.
    pub initial_params: BTreeMap<String, EntityInitialParams>,
    pub instance_bytes: u64,
    /// Per-asset association and submesh order, computed once during decoding.
    pub binding_digest: [u8; 32],
    /// Last release drops the payload, including shared decoded texture pixels.
    pub resources: BTreeMap<ResourceKey, Arc<Resource>>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct RequestId {
    pub revision: String,
    pub chunk: ChunkCoord,
    pub generation: u64,
    pub priority: i32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IoPhase {
    Requested,
    Reading,
    Decoding,
    /// Valid CPU data is available. M2 has no GPU upload, so this advances directly to Ready.
    PendingUpload,
    Ready,
    Failed,
}

#[derive(Debug)]
pub struct IoCompletion {
    pub id: RequestId,
    pub result: Result<LoadedChunk, String>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub struct DiskRead {
    pub id: RequestId,
    /// The actual .vchunk coordinate, or the requesting chunk for shared resources.
    pub chunk: ChunkCoord,
    /// None for .vchunk reads. Texture metadata and pixels form one resource read.
    pub resource: Option<ResourceKey>,
    pub bytes: u64,
}

struct Pending {
    id: RequestId,
    phase: IoPhase,
    pause_at: Option<IoPhase>,
}

#[derive(Default)]
struct Queue {
    closed: bool,
    active: BTreeMap<ChunkCoord, Pending>,
    jobs: Vec<(RequestId, Arc<Source>)>,
    completed: VecDeque<IoCompletion>,
    reads: Vec<DiskRead>,
}

impl Queue {
    fn clear(&mut self) {
        self.active.clear();
        self.jobs.clear();
        self.completed.clear();
    }

    fn current(&self, id: &RequestId) -> Option<&Pending> {
        self.active.get(&id.chunk).filter(|p| &p.id == id)
    }

    fn receive(&mut self) -> Option<IoCompletion> {
        let completion = self.completed.pop_front()?;
        self.active.remove(&completion.id.chunk);
        Some(completion)
    }
}

#[derive(Default)]
struct Shared {
    queue: Mutex<Queue>,
    changed: Condvar,
}

impl Shared {
    fn record(&self, read: DiskRead) {
        self.queue.lock().unwrap().reads.push(read);
    }

    fn current(&self, id: &RequestId) -> bool {
        self.queue.lock().unwrap().current(id).is_some()
    }

    /// A gate is tied to a specific ticket. Cancellation, switching revisions and
    /// shutdown all invalidate that ticket and wake every worker waiting on it.
    fn enter(&self, id: &RequestId, phase: IoPhase) -> bool {
        let mut queue = self.queue.lock().unwrap();
        let Some(entry) = queue.active.get_mut(&id.chunk).filter(|p| &p.id == id) else {
            return false;
        };
        entry.phase = phase;
        self.changed.notify_all();
        while let Some(pending) = queue.current(id) {
            if pending.pause_at != Some(phase) {
                return true;
            }
            queue = self.changed.wait(queue).unwrap();
        }
        false
    }

    fn next_job(&self) -> Option<(RequestId, Arc<Source>)> {
        let mut queue = self.queue.lock().unwrap();
        while !queue.closed && queue.jobs.is_empty() {
            queue = self.changed.wait(queue).unwrap();
        }
        // Higher priority first, FIFO for ties. The queue is capacity bounded.
        let (index, _) = queue
            .jobs
            .iter()
            .enumerate()
            .max_by_key(|(_, (id, _))| (id.priority, Reverse(id.generation)))?;
        Some(queue.jobs.swap_remove(index))
    }

    fn run(&self) {
        while let Some((id, source)) = self.next_job() {
            if !self.enter(&id, IoPhase::Reading) {
                continue;
            }
            let result = source.load(self, &id);
            if result.is_ok() && !self.enter(&id, IoPhase::PendingUpload) {
                continue;
            }
            // Compare and publish under one lock, including the error path.
            let mut queue = self.queue.lock().unwrap();
            if let Some(pending) = queue.active.get_mut(&id.chunk).filter(|p| p.id == id) {
                pending.phase = if result.is_ok() {
                    IoPhase::Ready
                } else {
                    IoPhase::Failed
                };
                queue.completed.push_back(IoCompletion { id, result });
                self.changed.notify_all();
            }
        }
    }
}

/// Bounded priority queue with a fixed pool of workers. Queued, running and
/// uncollected completions all consume capacity. No worker blocks on delivery.
pub struct StreamingIo {
    source: Arc<Source>,
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    capacity: usize,
    generation: u64,
}

impl StreamingIo {
    pub fn new(
        build_dir: &Path,
        manifest: &WorldManifest,
        capacity: usize,
        workers: usize,
    ) -> Result<Self, String> {
        Self::with_asset_source(build_dir, manifest, capacity, workers, AssetSource::Baked)
    }

    pub(crate) fn with_asset_source(
        build_dir: &Path,
        manifest: &WorldManifest,
        capacity: usize,
        workers: usize,
        assets: AssetSource,
    ) -> Result<Self, String> {
        if capacity == 0 || workers == 0 {
            return Err("streaming requires positive queue capacity and worker count".into());
        }
        let mut io = Self {
            source: Arc::new(Source::open(build_dir, manifest, assets)?),
            shared: Arc::default(),
            workers: Vec::new(),
            capacity,
            generation: 0,
        };
        for index in 0..workers {
            let shared = Arc::clone(&io.shared);
            let worker = thread::Builder::new()
                .name(format!("vectis-stream-{index}"))
                .spawn(move || shared.run())
                .map_err(|e| format!("starting streaming worker: {e}"))?;
            io.workers.push(worker);
        }
        Ok(io)
    }

    pub(crate) fn catalog(&self) -> &vectis_world::AssetCatalogManifest {
        &self.source.catalog
    }

    /// Invalidates every ticket, even if the new revision has the same coordinates.
    /// An invalid catalog leaves the previous world and its active requests intact.
    pub fn switch_world(
        &mut self,
        build_dir: &Path,
        manifest: &WorldManifest,
    ) -> Result<(), String> {
        let source = Source::open(build_dir, manifest, self.source.assets)?;
        let mut queue = self.shared.queue.lock().unwrap();
        if queue.closed {
            return Err("streaming queue closed".into());
        }
        queue.clear();
        self.source = Arc::new(source);
        self.shared.changed.notify_all();
        Ok(())
    }

    pub fn request(&mut self, chunk: ChunkCoord, priority: i32) -> Result<RequestId, String> {
        self.submit(chunk, priority, None)
    }

    /// Controlled scheduling for replay experiments. The worker stops at the
    /// requested stage until resume(), cancellation or shutdown, without sleeping.
    pub fn request_paused(
        &mut self,
        chunk: ChunkCoord,
        priority: i32,
        phase: IoPhase,
    ) -> Result<RequestId, String> {
        if !matches!(
            phase,
            IoPhase::Reading | IoPhase::Decoding | IoPhase::PendingUpload
        ) {
            return Err("only reading, decoding and pending upload can be paused".into());
        }
        self.submit(chunk, priority, Some(phase))
    }

    fn submit(
        &mut self,
        chunk: ChunkCoord,
        priority: i32,
        pause_at: Option<IoPhase>,
    ) -> Result<RequestId, String> {
        let mut queue = self.shared.queue.lock().unwrap();
        if queue.closed {
            return Err("streaming queue closed".into());
        }
        if let Some(existing) = queue.active.get(&chunk) {
            return Ok(existing.id.clone());
        }
        if queue.active.len() == self.capacity {
            return Err("streaming queue full".into());
        }
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or("streaming generation overflow")?;
        let id = RequestId {
            revision: self.source.manifest.world_revision.clone(),
            chunk,
            generation: self.generation,
            priority,
        };
        queue.active.insert(
            chunk,
            Pending {
                id: id.clone(),
                phase: IoPhase::Requested,
                pause_at,
            },
        );
        queue.jobs.push((id.clone(), Arc::clone(&self.source)));
        self.shared.changed.notify_all();
        Ok(id)
    }

    pub fn cancel(&mut self, id: &RequestId) -> bool {
        let mut queue = self.shared.queue.lock().unwrap();
        if queue.current(id).is_none() {
            return false;
        }
        queue.active.remove(&id.chunk);
        queue.jobs.retain(|(queued, _)| queued != id);
        queue.completed.retain(|completion| &completion.id != id);
        self.shared.changed.notify_all();
        true
    }

    pub fn phase(&self, id: &RequestId) -> Option<IoPhase> {
        self.shared
            .queue
            .lock()
            .unwrap()
            .current(id)
            .map(|p| p.phase)
    }

    pub fn wait_for_phase(&self, id: &RequestId, phase: IoPhase, timeout: Duration) -> bool {
        let (queue, _) = self
            .shared
            .changed
            .wait_timeout_while(self.shared.queue.lock().unwrap(), timeout, |q| {
                q.current(id).is_some_and(|p| {
                    p.phase != phase && !matches!(p.phase, IoPhase::Failed | IoPhase::Ready)
                })
            })
            .unwrap();
        queue.current(id).is_some_and(|p| p.phase == phase)
    }

    pub fn resume(&mut self, id: &RequestId) -> bool {
        let mut queue = self.shared.queue.lock().unwrap();
        let Some(pending) = queue.active.get_mut(&id.chunk).filter(|p| &p.id == id) else {
            return false;
        };
        let resumed = pending.pause_at.take().is_some();
        self.shared.changed.notify_all();
        resumed
    }

    pub fn try_recv(&mut self) -> Option<IoCompletion> {
        self.shared.queue.lock().unwrap().receive()
    }

    pub fn recv_timeout(&mut self, timeout: Duration) -> Option<IoCompletion> {
        let (mut queue, _) = self
            .shared
            .changed
            .wait_timeout_while(self.shared.queue.lock().unwrap(), timeout, |q| {
                !q.active.is_empty() && q.completed.is_empty()
            })
            .unwrap();
        queue.receive()
    }

    /// Includes bytes read by cancelled jobs, tagged with their original ticket.
    pub fn drain_reads(&mut self) -> Vec<DiskRead> {
        std::mem::take(&mut self.shared.queue.lock().unwrap().reads)
    }

    pub fn shutdown(&mut self) {
        {
            let mut queue = self.shared.queue.lock().unwrap();
            queue.closed = true;
            queue.clear();
            self.shared.changed.notify_all();
        }
        for worker in self.workers.drain(..) {
            worker.join().expect("streaming worker panicked");
        }
    }
}

impl Drop for StreamingIo {
    fn drop(&mut self) {
        self.shutdown();
    }
}
