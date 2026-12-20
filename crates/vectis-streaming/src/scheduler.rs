//! A request reserves its whole decoded footprint before entering the I/O queue.
//! Visibility changes only through commit/evict. GPU allocations use one monotonic
//! completion timeline supplied by the renderer, never a guessed frame delay.
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::Serialize;
use vectis_math::{ChunkCoord, DVec3};
use vectis_protocol::{EntityInitialParams, EntityPhysicsSpec, SnapshotEntityRecord, StreamConfig};
use vectis_world::{stream_index::load_index, WorldManifest};

use crate::io::{
    AssetSource, IoCompletion, LoadedChunk, RequestId, Resource, ResourceKey, StreamingIo,
};

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Usage {
    pub resident_chunks: usize,
    pub pending_chunks: usize,
    /// Includes reservations, uploads and CPU payloads still pinned by a transfer.
    pub cpu_bytes: u64,
    pub gpu_bytes: u64,
    pub uploading_bytes: u64,
    pub retiring_bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Event {
    pub tick: u64,
    pub chunk: [i32; 2],
    pub op: &'static str,
    pub asset: Option<String>,
    pub bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn hash(key: &ResourceKey) -> &str {
    match key {
        ResourceKey::Geometry(s) | ResourceKey::Material(s) | ResourceKey::Texture(s) => s,
    }
}

#[derive(Default)]
struct Footprint {
    instances: u64,
    assets: BTreeMap<ResourceKey, u64>,
}

struct Pending {
    id: RequestId,
    ready: Option<LoadedChunk>,
}

struct Allocation {
    bytes: u64,
    uploaded: u64,
    last_use: u64,
    staging: Option<Arc<Resource>>,
    retiring: bool,
}

pub struct Scheduler {
    io: StreamingIo,
    chunk_size: f64,
    max_chunks: usize,
    cpu_budget: u64,
    gpu_budget: u64,
    footprints: BTreeMap<ChunkCoord, Footprint>,
    pending: BTreeMap<ChunkCoord, Pending>,
    visible: BTreeMap<ChunkCoord, LoadedChunk>,
    gpu: BTreeMap<ResourceKey, Allocation>,
    completed: u64,
    pub cpu_peak: u64,
    tick: u64,
    pub events: Vec<Event>,
    pub read_order: Vec<[i32; 2]>,
}

impl Scheduler {
    pub fn new(
        dir: &Path,
        world: &WorldManifest,
        config: &StreamConfig,
        workers: usize,
    ) -> Result<Self, String> {
        Self::with_asset_source(dir, world, config, workers, AssetSource::Baked)
    }

    /// Reserve only the payloads owned by the streaming scheduler.
    pub fn with_asset_source(
        dir: &Path,
        world: &WorldManifest,
        config: &StreamConfig,
        workers: usize,
        assets: AssetSource,
    ) -> Result<Self, String> {
        if config.max_chunks == 0
            || config.cpu_budget == 0
            || world.chunk_size <= 0.0
            || !world.chunk_size.is_finite()
        {
            return Err("invalid chunk size or empty streaming budget".into());
        }
        let max_chunks = config.max_chunks.min(world.chunks.len().max(1));
        let io = StreamingIo::with_asset_source(dir, world, max_chunks, workers, assets)?;
        let catalog = io.catalog();
        let index = load_index(dir, world).map_err(|e| format!("{e}, rebuild the world"))?;
        let mut footprints = BTreeMap::new();
        for entry in index.chunks {
            let mut fp = Footprint {
                instances: entry.instance_bytes,
                ..Default::default()
            };
            for name in entry.assets {
                let asset = catalog
                    .assets
                    .get(&name)
                    .ok_or_else(|| format!("missing catalog binding {name}"))?;
                let g = &asset.geometry_hash;
                if assets == AssetSource::RenderPack {
                    continue;
                }
                fp.assets.insert(
                    ResourceKey::Geometry(g.clone()),
                    catalog
                        .geometries
                        .get(g)
                        .ok_or_else(|| format!("unknown geometry {g}"))?
                        .decoded_bytes,
                );
                for m in &asset.submesh_materials {
                    fp.assets.insert(
                        ResourceKey::Material(m.clone()),
                        catalog
                            .materials
                            .get(m)
                            .ok_or_else(|| format!("unknown material {m}"))?
                            .decoded_bytes,
                    );
                }
                for t in &asset.texture_hashes {
                    let texture = catalog
                        .textures
                        .get(t)
                        .ok_or_else(|| format!("unknown texture {t}"))?;
                    if assets == AssetSource::Baked {
                        fp.assets
                            .insert(ResourceKey::Texture(t.clone()), texture.decoded_bytes);
                    }
                }
            }
            footprints.insert(entry.chunk, fp);
        }
        if footprints.len() != world.chunks.len()
            || world.chunks.iter().any(|c| !footprints.contains_key(c))
        {
            return Err("streaming index lists wrong chunks".into());
        }
        Ok(Self {
            io,
            max_chunks,
            chunk_size: world.chunk_size,
            cpu_budget: config.cpu_budget,
            gpu_budget: config.gpu_budget,
            footprints,
            visible: BTreeMap::new(),
            pending: BTreeMap::new(),
            gpu: BTreeMap::new(),
            cpu_peak: 0,
            completed: 0,
            tick: 0,
            events: Vec::new(),
            read_order: Vec::new(),
        })
    }

    pub fn begin_tick(&mut self, tick: u64) {
        self.tick = tick;
    }

    fn record(&mut self, chunk: ChunkCoord, op: &'static str, asset: Option<String>, bytes: u64) {
        self.events.push(Event {
            tick: self.tick,
            chunk: [chunk.x, chunk.z],
            op,
            asset,
            bytes,
            error: None,
        });
    }

    pub fn record_error(&mut self, chunk: ChunkCoord, message: String) {
        self.events.push(Event {
            tick: self.tick,
            chunk: [chunk.x, chunk.z],
            op: "error",
            asset: None,
            bytes: 0,
            error: Some(message),
        });
    }

    fn collect_reads(&mut self) {
        for read in self.io.drain_reads() {
            self.record(
                read.chunk,
                "read",
                read.resource.as_ref().map(|k| hash(k).to_owned()),
                read.bytes,
            );
        }
    }

    fn cost(&self, coords: impl IntoIterator<Item = ChunkCoord>) -> u64 {
        let mut assets = BTreeMap::new();
        for (k, allocation) in &self.gpu {
            if let Some(staging) = &allocation.staging {
                assets.insert(k, staging.cpu_bytes());
            }
        }
        let mut bytes = 0u64;
        for c in coords {
            let fp = &self.footprints[&c];
            bytes = bytes.saturating_add(fp.instances);
            assets.extend(fp.assets.iter().map(|(k, &v)| (k, v)));
        }
        assets
            .values()
            .fold(bytes, |total, &n| total.saturating_add(n))
    }

    pub fn usage(&self) -> Usage {
        let mut usage = Usage {
            resident_chunks: self.visible.len(),
            pending_chunks: self.pending.len(),
            cpu_bytes: self.cost(self.visible.keys().chain(self.pending.keys()).copied()),
            ..Default::default()
        };
        for allocation in self.gpu.values() {
            usage.gpu_bytes += allocation.bytes;
            if allocation.uploaded > self.completed {
                usage.uploading_bytes += allocation.bytes;
            }
            if allocation.retiring {
                usage.retiring_bytes += allocation.bytes;
            }
        }
        usage
    }

    /// Floor coordinates include negative cells. Within a Chebyshev prefetch radius,
    /// sort by squared distance, user priority (higher first), then stable coordinates.
    pub fn select(
        &self,
        position: [f64; 3],
        radius: u32,
        priorities: &BTreeMap<ChunkCoord, i32>,
    ) -> Result<Vec<ChunkCoord>, String> {
        self.select_with_pinned(position, radius, priorities, &[])
    }

    /// Select desired chunks with an ordered list of `pinned` chunks (e.g., active
    /// physics collision & velocity-prefetch chunks) taking precedence over camera-only
    /// chunks so large worlds (`> max_chunks`) never starve or evict live physics bodies.
    /// Both `self.max_chunks` and `self.cpu_budget` remain strictly enforced.
    pub fn select_with_pinned(
        &self,
        position: [f64; 3],
        radius: u32,
        priorities: &BTreeMap<ChunkCoord, i32>,
        pinned: &[ChunkCoord],
    ) -> Result<Vec<ChunkCoord>, String> {
        if !position.iter().all(|x| x.is_finite()) {
            return Err("non-finite camera sample".into());
        }
        let center = ChunkCoord::from_world_pos(
            DVec3::new(position[0], position[1], position[2]),
            self.chunk_size,
        );

        let mut chosen = Vec::new();
        let mut chosen_set = BTreeSet::new();

        // 1. Reserve slots for known pinned chunks first (preserving caller precedence:
        // required collision chunks before velocity prefetch chunks).
        for &c in pinned {
            if chosen.len() == self.max_chunks {
                break;
            }
            if !self.footprints.contains_key(&c) || chosen_set.contains(&c) {
                continue;
            }
            let bytes = self.cost(chosen.iter().copied().chain([c]));
            if bytes > self.cpu_budget {
                if chosen.is_empty() {
                    return Err(format!(
                        "chunk {c} requires {bytes} CPU bytes including pinned resources, budget {}",
                        self.cpu_budget
                    ));
                }
                continue;
            }
            chosen.push(c);
            chosen_set.insert(c);
        }

        // 2. Fill remaining capacity with camera-sorted candidates within `radius`.
        let mut candidates = Vec::new();
        for &c in self.footprints.keys() {
            if chosen_set.contains(&c) {
                continue;
            }
            let dx = c.x.abs_diff(center.x);
            let dz = c.z.abs_diff(center.z);
            if dx.max(dz) <= radius {
                let distance = u128::from(dx).pow(2) + u128::from(dz).pow(2);
                candidates.push((
                    distance,
                    Reverse(priorities.get(&c).copied().unwrap_or(0)),
                    c,
                ));
            }
        }
        candidates.sort_unstable();
        for (_, _, c) in candidates {
            if chosen.len() == self.max_chunks {
                break;
            }
            let bytes = self.cost(chosen.iter().copied().chain([c]));
            if bytes > self.cpu_budget {
                if chosen.is_empty() {
                    return Err(format!(
                        "chunk {c} requires {bytes} CPU bytes including pinned resources, budget {}",
                        self.cpu_budget
                    ));
                }
                continue;
            }
            chosen.push(c);
            chosen_set.insert(c);
        }
        Ok(chosen)
    }

    pub fn visible(&self) -> &BTreeMap<ChunkCoord, LoadedChunk> {
        &self.visible
    }
    pub fn chunk_size(&self) -> f64 {
        self.chunk_size
    }
    pub fn known_chunks(&self) -> BTreeSet<ChunkCoord> {
        self.footprints.keys().copied().collect()
    }
    pub fn is_chunk_known(&self, c: ChunkCoord) -> bool {
        self.footprints.contains_key(&c)
    }
    pub fn pending(&self) -> Vec<ChunkCoord> {
        self.pending.keys().copied().collect()
    }
    pub fn ready(&self) -> Vec<ChunkCoord> {
        self.pending
            .iter()
            .filter_map(|(&c, p)| p.ready.is_some().then_some(c))
            .collect()
    }

    pub fn entities(&self) -> Vec<SnapshotEntityRecord> {
        self.visible
            .values()
            .flat_map(|v| v.entities.iter())
            .map(|e| (e.entity_id.as_str(), e))
            .collect::<BTreeMap<_, _>>()
            .into_values()
            .cloned()
            .collect()
    }

    pub fn entity_rotations(&self) -> BTreeMap<String, [f64; 4]> {
        let mut out = BTreeMap::new();
        for chunk in self.visible.values() {
            for (id, &rot) in &chunk.rotations {
                out.entry(id.clone()).or_insert(rot);
            }
        }
        out
    }

    pub fn entity_physics_specs(&self) -> BTreeMap<String, EntityPhysicsSpec> {
        let mut out = BTreeMap::new();
        for chunk in self.visible.values() {
            for (id, spec) in &chunk.physics_specs {
                out.entry(id.clone()).or_insert_with(|| spec.clone());
            }
        }
        out
    }

    pub fn initial_entity_params(&self) -> BTreeMap<String, EntityInitialParams> {
        let mut out = BTreeMap::new();
        for chunk in self.visible.values() {
            for (id, params) in &chunk.initial_params {
                out.entry(id.clone()).or_insert_with(|| params.clone());
            }
        }
        out
    }

    pub fn request(&mut self, c: ChunkCoord, priority: i32) -> Result<(), String> {
        if self.pending.contains_key(&c) || self.visible.contains_key(&c) {
            return Ok(());
        }
        if !self.footprints.contains_key(&c) {
            return Err(format!("unknown chunk {c}"));
        }
        let required = self.cost(
            self.visible
                .keys()
                .chain(self.pending.keys())
                .copied()
                .chain([c]),
        );
        if self.visible.len() + self.pending.len() >= self.max_chunks || required > self.cpu_budget
        {
            return Err(format!(
                "cannot admit {c}: chunk limit {} or CPU budget {} (need {required})",
                self.max_chunks, self.cpu_budget
            ));
        }
        let id = self.io.request(c, priority)?;
        self.pending.insert(c, Pending { id, ready: None });
        self.cpu_peak = self.cpu_peak.max(required);
        self.record(c, "request", None, 0);
        Ok(())
    }

    fn accept(&mut self, completion: IoCompletion) -> Result<(), String> {
        self.collect_reads();
        let c = completion.id.chunk;
        let Some(p) = self.pending.get(&c) else {
            return Ok(());
        };
        if p.id != completion.id {
            return Ok(());
        }
        self.read_order.push([c.x, c.z]);
        let fp = &self.footprints[&c];
        let result = completion.result.and_then(|chunk| {
            if chunk.chunk != c
                || fp.instances != chunk.instance_bytes
                || fp.assets.len() != chunk.resources.len()
                || chunk
                    .resources
                    .iter()
                    .any(|(k, v)| fp.assets.get(k) != Some(&v.cpu_bytes()))
            {
                return Err(format!(
                    "decoded footprint differs from reservation for {c}"
                ));
            }
            Ok(chunk)
        });
        match result {
            Ok(data) => {
                self.pending.get_mut(&c).unwrap().ready = Some(data);
                self.record(c, "ready", None, 0);
                Ok(())
            }
            Err(e) => {
                self.pending.remove(&c);
                self.record_error(c, e.clone());
                Err(e)
            }
        }
    }

    pub fn poll(&mut self) -> Result<(), String> {
        while let Some(done) = self.io.try_recv() {
            self.accept(done)?;
        }
        self.collect_reads();
        Ok(())
    }

    pub fn wait_for(&mut self, coords: &[ChunkCoord], timeout: Duration) -> Result<(), String> {
        let start = Instant::now();
        for &c in coords {
            while self
                .pending
                .get(&c)
                .ok_or_else(|| format!("chunk {c} was not requested"))?
                .ready
                .is_none()
            {
                let left = timeout.saturating_sub(start.elapsed());
                if let Some(done) = (!left.is_zero())
                    .then(|| self.io.recv_timeout(left))
                    .flatten()
                {
                    self.accept(done)?;
                } else {
                    self.collect_reads();
                    let error = format!("timeout at tick {} waiting for chunk {c}", self.tick);
                    self.record_error(c, error.clone());
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Bench gives workers the remainder of this step, without requiring any completion.
    pub fn poll_until(&mut self, deadline: Instant) -> Result<(), String> {
        while self.pending.values().any(|p| p.ready.is_none()) {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                break;
            }
            let Some(done) = self.io.recv_timeout(remaining) else {
                break;
            };
            self.accept(done)?;
        }
        self.poll()
    }

    pub fn commit(&mut self, coords: &[ChunkCoord]) -> Result<(), String> {
        if coords.windows(2).any(|w| w[0] >= w[1])
            || coords
                .iter()
                .any(|c| !self.pending.get(c).is_some_and(|p| p.ready.is_some()))
        {
            return Err(format!(
                "invalid or unready commit at tick {}: {coords:?}",
                self.tick
            ));
        }
        for &c in coords {
            let data = self.pending.remove(&c).unwrap().ready.unwrap();
            for key in data.resources.keys() {
                if let Some(slot) = self.gpu.get_mut(key) {
                    slot.retiring = false;
                }
            }
            self.visible.insert(c, data);
            self.record(c, "commit", None, 0);
        }
        Ok(())
    }

    pub fn evict(&mut self, c: ChunkCoord) -> Result<(), String> {
        let data = self
            .visible
            .remove(&c)
            .ok_or_else(|| format!("cannot evict inactive {c}"))?;
        self.record(c, "evict", None, 0);
        for (key, resource) in data.resources {
            if !self
                .visible
                .values()
                .any(|v| v.resources.contains_key(&key))
            {
                if let Some(slot) = self.gpu.get_mut(&key) {
                    slot.retiring = true;
                }
            }
            if Arc::strong_count(&resource) == 1 {
                self.record(
                    c,
                    "release",
                    Some(hash(&key).to_owned()),
                    resource.cpu_bytes(),
                );
            }
        }
        self.reclaim();
        Ok(())
    }

    /// Drain obsolete in-flight jobs before reusing their reservations. A discarded
    /// prefetch never appears in the visible set, even for a single tick.
    pub fn discard(&mut self, coords: &[ChunkCoord], timeout: Duration) -> Result<(), String> {
        self.wait_for(coords, timeout)?;
        for &c in coords {
            self.pending.remove(&c);
            self.record(c, "discard", None, 0);
        }
        Ok(())
    }

    /// Register one actual allocation on a single externally signalled GPU timeline.
    /// The upload source is pinned until its copy signal completes.
    pub fn begin_upload(
        &mut self,
        key: &ResourceKey,
        bytes: u64,
        signal: u64,
    ) -> Result<(), String> {
        if bytes == 0 || signal <= self.completed || self.gpu.contains_key(key) {
            return Err("invalid or duplicate GPU allocation".into());
        }
        if bytes > self.gpu_budget - self.usage().gpu_bytes {
            return Err("GPU budget exhausted".into());
        }
        let resource = self
            .visible
            .values()
            .find_map(|chunk| chunk.resources.get(key))
            .ok_or_else(|| format!("cannot upload non-resident {}", hash(key)))?;
        self.gpu.insert(
            key.clone(),
            Allocation {
                bytes,
                uploaded: signal,
                last_use: signal,
                staging: Some(resource.clone()),
                retiring: false,
            },
        );
        Ok(())
    }

    pub fn mark_used(&mut self, key: &ResourceKey, signal: u64) -> Result<(), String> {
        let allocation = self.gpu.get_mut(key).ok_or("unknown GPU resource")?;
        if allocation.retiring || signal < allocation.uploaded || signal <= self.completed {
            return Err("invalid GPU use signal".into());
        }
        allocation.last_use = allocation.last_use.max(signal);
        Ok(())
    }

    pub fn complete(&mut self, signal: u64) -> Result<(), String> {
        if signal < self.completed {
            return Err("completion timeline moved backwards".into());
        }
        self.completed = signal;
        self.reclaim();
        Ok(())
    }

    fn reclaim(&mut self) {
        self.gpu.retain(|_, allocation| {
            if self.completed >= allocation.uploaded {
                allocation.staging = None;
            }
            !allocation.retiring || self.completed < allocation.last_use
        });
    }
}
