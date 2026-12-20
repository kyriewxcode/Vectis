//! Request lifecycle tracking, stale-result discard, dual-queue fence
//! retirement (storage queue + graphics queue), and deterministic fault injection.
//!
//! Per M17 specification:
//! "给每次请求记录版本、区块、代次及优先级，丢弃过期结果，等存储队列和绘制队列都完成后再回收资源。"

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

/// Full identity of a meshlet page streaming request.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PageRequestId {
    pub world_revision: String,
    pub chunk: [i32; 2],
    pub page_id: String,
    pub generation: u64,
    pub priority: i32,
}

impl PageRequestId {
    /// Encode a 64-bit cancellation tag suitable for DirectStorage's
    /// `IDStorageQueue::CancelRequestsWithTag(mask, value)`.
    ///
    /// Upper 24 bits: revision epoch; Lower 40 bits: generation.
    pub fn cancellation_tag(revision_epoch: u32, generation: u64) -> u64 {
        (u64::from(revision_epoch & 0x00ff_ffff) << 40) | (generation & 0x00ff_ffff_ffff)
    }

    pub const REVISION_TAG_MASK: u64 = 0xffff_ff00_0000_0000;
    pub const EXACT_TAG_MASK: u64 = u64::MAX;
}

/// Dual-queue fence vector tracking BOTH the storage/copy queue (DirectStorage
/// or async upload fence) AND the direct/graphics rendering queue fence.
///
/// A GPU resource or staging allocation may ONLY be recycled once BOTH queues
/// have passed their respective last-use fence values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualFence {
    pub storage: u64,
    pub graphics: u64,
}

impl DualFence {
    pub const fn new(storage: u64, graphics: u64) -> Self {
        Self { storage, graphics }
    }

    pub const fn storage_only(storage: u64) -> Self {
        Self {
            storage,
            graphics: 0,
        }
    }

    pub const fn graphics_only(graphics: u64) -> Self {
        Self {
            storage: 0,
            graphics,
        }
    }

    pub fn reached(self, completed: Self) -> bool {
        self.storage <= completed.storage && self.graphics <= completed.graphics
    }

    pub fn merge(&mut self, other: Self) {
        self.storage = self.storage.max(other.storage);
        self.graphics = self.graphics.max(other.graphics);
    }
}

/// Deferred retirement queue requiring BOTH storage and graphics fences to complete.
#[derive(Debug)]
pub struct DualFenceRetirement<T> {
    pending: Vec<(DualFence, u64, T)>,
    pending_bytes: u64,
    reclaimed_bytes: u64,
    peak_pending_bytes: u64,
}

impl<T> Default for DualFenceRetirement<T> {
    fn default() -> Self {
        Self {
            pending: Vec::new(),
            pending_bytes: 0,
            reclaimed_bytes: 0,
            peak_pending_bytes: 0,
        }
    }
}

impl<T> DualFenceRetirement<T> {
    pub fn enqueue(&mut self, fences: DualFence, bytes: u64, item: T) {
        self.pending.push((fences, bytes, item));
        self.pending_bytes += bytes;
        self.peak_pending_bytes = self.peak_pending_bytes.max(self.pending_bytes);
    }

    pub fn collect(&mut self, completed: DualFence) -> Vec<T> {
        let mut freed = Vec::new();
        let mut i = 0;
        while i < self.pending.len() {
            if self.pending[i].0.reached(completed) {
                let (_, bytes, item) = self.pending.swap_remove(i);
                self.pending_bytes -= bytes;
                self.reclaimed_bytes += bytes;
                freed.push(item);
            } else {
                i += 1;
            }
        }
        freed
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }

    pub fn pending_bytes(&self) -> u64 {
        self.pending_bytes
    }

    pub fn reclaimed_bytes(&self) -> u64 {
        self.reclaimed_bytes
    }

    pub fn peak_pending_bytes(&self) -> u64 {
        self.peak_pending_bytes
    }
}

/// Outcome of delivering an asynchronous completion to the request tracker.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AcceptOutcome {
    Accepted,
    DiscardedStaleRevision,
    DiscardedStaleGeneration,
    DiscardedCancelled,
    DiscardedUnknown,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct TrackerCounters {
    pub submitted: u64,
    pub accepted: u64,
    pub discarded_stale_revision: u64,
    pub discarded_stale_generation: u64,
    pub discarded_cancelled: u64,
    pub cancelled_requests: u64,
    pub failed_requests: u64,
}

/// Tracks active world revision, per-page latest generation, cancellations,
/// and retired resources waiting on dual-queue fences.
pub struct RequestTracker<R> {
    active_revision: String,
    revision_epoch: u32,
    next_generation: u64,
    /// Latest valid generation issued per page in the current revision.
    latest_generation: BTreeMap<String, u64>,
    /// Active in-flight requests keyed by generation.
    in_flight: BTreeMap<u64, PageRequestId>,
    /// Explicitly cancelled generations (still tracked so late completions are discarded).
    cancelled: BTreeSet<u64>,
    /// Accepted resident payloads keyed by `page_id` -> `(generation, payload, bytes)`.
    resident: BTreeMap<String, (u64, R, u64)>,
    pub retired: DualFenceRetirement<R>,
    pub counters: TrackerCounters,
}

impl<R> RequestTracker<R> {
    pub fn new(world_revision: impl Into<String>) -> Self {
        Self {
            active_revision: world_revision.into(),
            revision_epoch: 1,
            next_generation: 0,
            latest_generation: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            cancelled: BTreeSet::new(),
            resident: BTreeMap::new(),
            retired: DualFenceRetirement::default(),
            counters: TrackerCounters::default(),
        }
    }

    pub fn active_revision(&self) -> &str {
        &self.active_revision
    }

    pub fn revision_epoch(&self) -> u32 {
        self.revision_epoch
    }

    /// Issue a new tracked request for `(chunk, page_id, priority)`.
    /// Supersedes any older generation of the same `page_id`.
    pub fn submit(
        &mut self,
        chunk: [i32; 2],
        page_id: impl Into<String>,
        priority: i32,
    ) -> (PageRequestId, u64) {
        self.next_generation += 1;
        let page_id = page_id.into();
        let req = PageRequestId {
            world_revision: self.active_revision.clone(),
            chunk,
            page_id: page_id.clone(),
            generation: self.next_generation,
            priority,
        };
        let tag = PageRequestId::cancellation_tag(self.revision_epoch, req.generation);
        self.latest_generation.insert(page_id, req.generation);
        self.in_flight.insert(req.generation, req.clone());
        self.counters.submitted += 1;
        (req, tag)
    }

    /// Cancel one specific request generation. Returns its DirectStorage tag if found.
    pub fn cancel(&mut self, generation: u64) -> Option<u64> {
        let req = self.in_flight.remove(&generation)?;
        self.cancelled.insert(generation);
        if self.latest_generation.get(&req.page_id).copied() == Some(generation) {
            self.latest_generation.remove(&req.page_id);
        }
        self.counters.cancelled_requests += 1;
        Some(PageRequestId::cancellation_tag(
            self.revision_epoch,
            generation,
        ))
    }

    /// Switch to a new world revision: invalidates every in-flight request from
    /// the previous revision and retires all currently resident resources under
    /// `last_used_fences`. Returns `(mask, value)` for DirectStorage batch cancel.
    pub fn switch_revision(
        &mut self,
        new_revision: impl Into<String>,
        last_used_fences: DualFence,
    ) -> (u64, u64) {
        let old_epoch = self.revision_epoch;
        self.active_revision = new_revision.into();
        self.revision_epoch = self.revision_epoch.wrapping_add(1).max(1);
        self.latest_generation.clear();
        self.in_flight.clear();
        self.cancelled.clear();

        let drained: Vec<_> = std::mem::take(&mut self.resident).into_values().collect();
        for (_, res, bytes) in drained {
            self.retired.enqueue(last_used_fences, bytes, res);
        }

        let cancel_value = PageRequestId::cancellation_tag(old_epoch, 0);
        (PageRequestId::REVISION_TAG_MASK, cancel_value)
    }

    /// Deliver a completed resource from any storage backend (including
    /// out-of-order completions). Stale or cancelled payloads are NEVER published
    /// into `resident`; instead they are immediately retired behind `fences` so
    /// neither the storage queue nor the graphics queue sees use-after-free.
    pub fn deliver(
        &mut self,
        req: &PageRequestId,
        resource: R,
        bytes: u64,
        fences: DualFence,
    ) -> AcceptOutcome {
        self.in_flight.remove(&req.generation);

        if req.world_revision != self.active_revision {
            self.counters.discarded_stale_revision += 1;
            self.retired.enqueue(fences, bytes, resource);
            return AcceptOutcome::DiscardedStaleRevision;
        }
        if self.cancelled.remove(&req.generation) {
            self.counters.discarded_cancelled += 1;
            self.retired.enqueue(fences, bytes, resource);
            return AcceptOutcome::DiscardedCancelled;
        }
        match self.latest_generation.get(&req.page_id).copied() {
            Some(latest) if latest == req.generation => {
                if let Some((_, old_res, old_bytes)) = self
                    .resident
                    .insert(req.page_id.clone(), (req.generation, resource, bytes))
                {
                    self.retired.enqueue(fences, old_bytes, old_res);
                }
                self.counters.accepted += 1;
                AcceptOutcome::Accepted
            }
            Some(_) => {
                self.counters.discarded_stale_generation += 1;
                self.retired.enqueue(fences, bytes, resource);
                AcceptOutcome::DiscardedStaleGeneration
            }
            None => {
                self.counters.discarded_stale_generation += 1;
                self.retired.enqueue(fences, bytes, resource);
                AcceptOutcome::DiscardedUnknown
            }
        }
    }

    /// Record a request aborted by the storage backend itself (e.g. DirectStorage
    /// `CancelRequestsWithTag` returning `ERROR_OPERATION_ABORTED` 0x800703e3).
    /// The pre-allocated destination resource is still retired safely behind dual fences.
    pub fn record_backend_cancelled(
        &mut self,
        req: &PageRequestId,
        resource: R,
        bytes: u64,
        fences: DualFence,
    ) {
        self.in_flight.remove(&req.generation);
        self.cancelled.remove(&req.generation);
        self.counters.discarded_cancelled += 1;
        self.retired.enqueue(fences, bytes, resource);
    }

    /// Record a failed request (e.g., corrupted page payload or IO error).
    pub fn record_failure(&mut self, req: &PageRequestId) {
        self.in_flight.remove(&req.generation);
        self.cancelled.remove(&req.generation);
        self.counters.failed_requests += 1;
    }

    /// Evict a resident page and place its backing resource into dual-fence retirement.
    pub fn evict(&mut self, page_id: &str, last_used_fences: DualFence) -> bool {
        if let Some((_, res, bytes)) = self.resident.remove(page_id) {
            self.retired.enqueue(last_used_fences, bytes, res);
            true
        } else {
            false
        }
    }

    pub fn resident_get(&self, page_id: &str) -> Option<(u64, &R)> {
        self.resident.get(page_id).map(|(g, r, _)| (*g, r))
    }

    pub fn resident_len(&self) -> usize {
        self.resident.len()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident.values().map(|(_, _, b)| *b).sum()
    }

    pub fn collect_retired(&mut self, completed: DualFence) -> Vec<R> {
        self.retired.collect(completed)
    }
}

/// Deterministic fault injection policy for M17 robustness verification.
#[derive(Clone, Debug, Default)]
pub struct FaultInjection {
    /// Page IDs whose completion should be cancelled before publication.
    pub cancel_pages: BTreeSet<String>,
    /// Force completions to be delivered in reverse order (tests out-of-order safety).
    pub reverse_completion_order: bool,
    /// Artificial delay injected into the storage queue per batch/request.
    pub storage_queue_delay: Duration,
    /// Artificial hold injected on the graphics queue fence before retirement.
    pub graphics_queue_delay: Duration,
    /// Per-page additional storage delay (to induce deterministic out-of-order timing).
    pub per_page_delay: BTreeMap<String, Duration>,
}

/// Percentile timing distribution matching `vectis_render::metrics::distribution`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyDistribution {
    pub count: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
    pub mean_ms: f64,
}

impl LatencyDistribution {
    pub fn from_ms(mut samples: Vec<f64>) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        samples.sort_by(f64::total_cmp);
        let n = samples.len();
        let pct = |p: usize| samples[(n * p).div_ceil(100) - 1];
        let mean = samples.iter().sum::<f64>() / n as f64;
        Self {
            count: n,
            p50_ms: pct(50),
            p95_ms: pct(95),
            p99_ms: pct(99),
            max_ms: samples[n - 1],
            mean_ms: mean,
        }
    }
}
