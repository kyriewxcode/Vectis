//! Unified async 4-thread `.cell` + `mesh_packs` + BC7 VT mip-tail I/O pool and 3-tier
//! World Partition scheduler.
//!
//! One single scheduler handles every open world without mode splits:
//! - Reads `cells/*.cell` (`VWCL`), missing `mesh_id` vertex/index ranges from `mesh_packs/`
//!   (sequentially sorted by `(pack_id, vertex_byte_offset)`), and missing BC7 VT mip tails
//!   off the main render thread so GPU mounts never stall on disk I/O.
//! - Camera-proximate priority: cells within `300 m` of camera (ALL tiers T0/T1/T2) always
//!   prioritize ahead of distant Tier 0 cells (`> 300 m`), preventing foreground street/ground
//!   starvation on >50 GiB worlds.
//! - Incremental mesh upload pacing (`<= 20 MiB/frame` interactive via `preupload_meshes`, fitting
//!   inside the DX12 24 MiB persistent ring staging buffer with zero per-frame resource creation)
//!   and `<= 48` BC7 VT tails/frame so giant multi-hundred-MiB cells drip-feed smoothly without
//!   frame hitches.
//! - Off-thread `DecodedCell` deallocation (`vectis-drop`) so discarding oversized or stale CPU
//!   mesh payloads never stalls the render thread on OS memory release.
//! - Zero-drop `Ready` cell retention: when pools are tight or `mount_cell` returns `Ok(false)`,
//!   already-read payloads stay in memory while victims evict and GPU fences retire (eliminating
//!   disk re-read thrash).
use super::format::{
    load_cell_and_missing_assets, CellMeta, DecodedCell, DecodedMesh, DecodedVtTail, PackReader,
    WorldAssetTables, WorldManifest, TIER_COUNT,
};
use anyhow::Result;
use std::collections::{HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};
use vectis_math::DVec3;

pub const DEFAULT_SHARED_POOL_RADII_M: [f64; 3] = [16_000.0, 1_400.0, 280.0];
pub const DEFAULT_MULTI_PACK_RADII_M: [f64; 3] = [1_600.0, 650.0, 260.0];
pub const DEFAULT_MACRO_UNLOAD_OFFSET_M: f64 = 2_000.0;
pub const DEFAULT_MID_UNLOAD_OFFSET_M: f64 = 200.0;
pub const DEFAULT_NEAR_UNLOAD_OFFSET_M: f64 = 120.0;

/// Radius within which ALL tiers (T0/T1/T2) receive top foreground priority.
pub const CAMERA_PROXIMATE_RADIUS_M: f64 = 300.0;
/// Interactive per-frame mesh upload cap (20 MiB/frame -> fits in 24 MiB zero-alloc DX12 ring).
pub const DEFAULT_PREUPLOAD_BYTES_PER_FRAME: u64 = 20 << 20;
/// Cap total CPU RAM parked in `Ready` cells to prevent ballooning on multi-pack worlds.
const MAX_READY_CPU_BYTES: u64 = 1_536 << 20;

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub load_radius: [f64; TIER_COUNT],
    pub unload_radius: [f64; TIER_COUNT],
    pub lookahead_secs: f64,
    pub max_lookahead_m: f64,
    pub io_threads: usize,
    pub max_mounts_per_frame: usize,
    pub max_mount_instances_per_frame: u32,
    pub max_preupload_bytes_per_frame: u64,
    pub max_vt_tails_per_frame: usize,
    pub max_active_instances: u32,
    pub max_resident_cells: u32,
    pub max_inflight_io: usize,
    pub max_ready_queue: usize,
    /// Hysteresis distance margin (meters) preventing boundary oscillation under tight budgets.
    pub budget_hysteresis_m: f64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            load_radius: DEFAULT_SHARED_POOL_RADII_M,
            unload_radius: [
                DEFAULT_SHARED_POOL_RADII_M[0] + DEFAULT_MACRO_UNLOAD_OFFSET_M,
                DEFAULT_SHARED_POOL_RADII_M[1] + DEFAULT_MID_UNLOAD_OFFSET_M,
                DEFAULT_SHARED_POOL_RADII_M[2] + DEFAULT_NEAR_UNLOAD_OFFSET_M,
            ],
            lookahead_secs: 1.5,
            max_lookahead_m: 450.0,
            io_threads: 4,
            max_mounts_per_frame: 4,
            max_mount_instances_per_frame: 60_000,
            max_preupload_bytes_per_frame: DEFAULT_PREUPLOAD_BYTES_PER_FRAME,
            max_vt_tails_per_frame: 48,
            max_active_instances: 524_288,
            max_resident_cells: 512,
            max_inflight_io: 16,
            max_ready_queue: 24,
            budget_hysteresis_m: 25.0,
        }
    }
}

impl SchedulerConfig {
    pub fn with_radii(mut self, macro_radius: f64, mid_radius: f64, near_radius: f64) -> Self {
        let r0 = macro_radius.max(0.0);
        let r1 = mid_radius.max(0.0);
        let r2 = near_radius.max(0.0);
        self.load_radius = [r0, r1, r2];
        self.unload_radius = [
            if r0 > 0.0 {
                r0 + DEFAULT_MACRO_UNLOAD_OFFSET_M
            } else {
                0.0
            },
            if r1 > 0.0 {
                r1 + DEFAULT_MID_UNLOAD_OFFSET_M
            } else {
                0.0
            },
            if r2 > 0.0 {
                r2 + DEFAULT_NEAR_UNLOAD_OFFSET_M
            } else {
                0.0
            },
        ];
        self
    }
}

/// Per-tick mount & incremental mesh pre-upload budget.
#[derive(Clone, Copy, Debug)]
pub struct MountBudget {
    pub max_cells: usize,
    pub max_instances: u32,
    pub max_preupload_bytes: u64,
    pub max_vt_tails: usize,
}

impl MountBudget {
    pub fn unlimited() -> Self {
        Self {
            max_cells: usize::MAX,
            max_instances: u32::MAX,
            max_preupload_bytes: 256 << 20,
            max_vt_tails: 512,
        }
    }
}

/// Live GPU pool usage reported by the streaming backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct PoolUsage {
    pub resident_cells: u32,
    pub active_instances: u32,
    #[allow(dead_code)]
    pub active_vertices: u32,
    pub max_vertices: u32,
    #[allow(dead_code)]
    pub active_indices: u32,
    pub max_indices: u32,
    #[allow(dead_code)]
    pub cached_unreferenced_meshes: u32,
}

/// Abstract GPU cell, mesh, and VT-tail residency backend so scheduler logic is unit-testable without DX12.
pub trait StreamingBackend {
    fn is_mesh_resident(&self, mesh_id: u32) -> bool;
    fn is_vt_tail_resident(&self, tex_id: u32) -> bool;
    /// Drip-feed a bounded batch of meshes + VT tails into the LRU cache (`refcount = 0`, fresh tick).
    /// Returns how many meshes from `meshes` were uploaded before hitting pool limits.
    fn preupload_meshes(
        &mut self,
        meshes: Vec<DecodedMesh>,
        vt_tails: Vec<DecodedVtTail>,
    ) -> Result<usize>;
    fn mount_cell(&mut self, cell: DecodedCell) -> Result<bool>;
    fn unmount_cell(&mut self, cell_id: u32) -> Result<bool>;
    fn flush_updates(&mut self) -> Result<()>;
    fn pool_usage(&self) -> PoolUsage;
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SchedulerStats {
    pub max_resident_cells: u32,
    pub pending_io: usize,
    pub budget_evictions: u64,
    pub mount_retries: u64,
    pub io_mb_per_sec: f64,
    pub total_io_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TickReport {
    pub mounted: usize,
    pub unmounted: usize,
    pub preuploaded_meshes: usize,
    pub budget_evictions: u64,
    pub mount_retries: u64,
    pub flushed: bool,
    pub pending_work: bool,
    pub mount_blocked_by_capacity: bool,
}

enum CellState {
    Unloaded,
    InFlight,
    Ready(DecodedCell),
    Resident,
}

struct IoJob {
    cell_idx: usize,
}

struct JobQueue {
    /// Stored lowest-priority first so `pop()` yields the highest-priority cell in O(1).
    jobs: Vec<IoJob>,
    shutdown: bool,
}

struct IoDone {
    cell_idx: usize,
    result: Result<DecodedCell>,
}

pub struct WorldScheduler {
    config: SchedulerConfig,
    cells: Arc<Vec<CellMeta>>,
    assets: Arc<WorldAssetTables>,
    mesh_resident_hint: Arc<Vec<AtomicBool>>,
    vt_tail_resident_hint: Arc<Vec<AtomicBool>>,
    states: Vec<CellState>,
    resident_cell_meshes: Vec<Vec<u32>>,
    cell_mesh_ids_cache: Vec<Option<Vec<u32>>>,
    mesh_refcounts: Vec<u32>,
    referenced_vertices: u64,
    referenced_indices: u64,
    last_max_vertices: u32,
    last_max_indices: u32,
    desired: Vec<bool>,
    eff_dist: Vec<f64>,
    score_dist: Vec<f64>,
    priority_band: Vec<u8>,
    retry_after_tick: Vec<u64>,
    pool_capped: Vec<bool>,
    empty_evict_strikes: Vec<u8>,
    last_cap_clear_pos: DVec3,
    tick_counter: u64,
    inflight_count: usize,
    ready_count: usize,
    budget_evictions: u64,
    mount_retries: u64,
    total_io_bytes: u64,
    io_window: VecDeque<(Instant, u64)>,
    queue: Arc<(Mutex<JobQueue>, Condvar)>,
    rx: Receiver<IoDone>,
    workers: Vec<JoinHandle<()>>,
    drop_tx: Option<Sender<DecodedCell>>,
    drop_thread: Option<JoinHandle<()>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GeometryFit {
    Fits,
    NeedsEviction,
    ExceedsPool,
}

impl WorldScheduler {
    pub fn new(
        world_dir: PathBuf,
        manifest: &WorldManifest,
        assets: Arc<WorldAssetTables>,
        config: SchedulerConfig,
    ) -> Self {
        let cells = Arc::new(manifest.cells.clone());
        let cell_count = cells.len();
        let mesh_resident_hint: Arc<Vec<AtomicBool>> = Arc::new(
            (0..assets.meshes.len())
                .map(|_| AtomicBool::new(false))
                .collect(),
        );
        let vt_tail_resident_hint: Arc<Vec<AtomicBool>> = Arc::new(
            (0..assets.textures.len())
                .map(|_| AtomicBool::new(false))
                .collect(),
        );
        let pack_paths = Arc::new(manifest.mesh_packs.clone());

        let queue = Arc::new((
            Mutex::new(JobQueue {
                jobs: Vec::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let (tx, rx) = mpsc::channel::<IoDone>();
        let thread_count = config.io_threads.max(1);
        let mut workers = Vec::with_capacity(thread_count);
        for worker_idx in 0..thread_count {
            let q = Arc::clone(&queue);
            let cells = Arc::clone(&cells);
            let assets = Arc::clone(&assets);
            let mesh_hints = Arc::clone(&mesh_resident_hint);
            let vt_hints = Arc::clone(&vt_tail_resident_hint);
            let packs = Arc::clone(&pack_paths);
            let dir = world_dir.clone();
            let tx = tx.clone();
            let handle = thread::Builder::new()
                .name(format!("vectis-io-{worker_idx}"))
                .spawn(move || {
                    let mut reader = PackReader::new(dir.clone(), (*packs).clone());
                    loop {
                        let job = {
                            let (lock, cvar) = &*q;
                            let mut guard = lock.lock().unwrap();
                            while guard.jobs.is_empty() && !guard.shutdown {
                                guard = cvar.wait(guard).unwrap();
                            }
                            if guard.shutdown {
                                break;
                            }
                            guard.jobs.pop()
                        };
                        if let Some(job) = job {
                            let result = load_cell_and_missing_assets(
                                &dir,
                                &cells[job.cell_idx],
                                &assets,
                                &mut reader,
                                |mesh_id| {
                                    mesh_hints
                                        .get(mesh_id as usize)
                                        .is_some_and(|a| a.load(Ordering::Relaxed))
                                },
                                |tex_id| {
                                    vt_hints
                                        .get(tex_id as usize)
                                        .is_some_and(|a| a.load(Ordering::Relaxed))
                                },
                            );
                            if tx
                                .send(IoDone {
                                    cell_idx: job.cell_idx,
                                    result,
                                })
                                .is_err()
                            {
                                break;
                            }
                        }
                    }
                })
                .expect("failed to spawn open-world I/O worker thread");
            workers.push(handle);
        }

        let (drop_tx, drop_rx) = mpsc::channel::<DecodedCell>();
        let drop_thread = thread::Builder::new()
            .name("vectis-drop".to_owned())
            .spawn(move || {
                while let Ok(cell) = drop_rx.recv() {
                    drop(cell);
                }
            })
            .expect("failed to spawn open-world drop worker thread");

        let mesh_count = assets.meshes.len();
        Self {
            config,
            cells,
            assets,
            mesh_resident_hint,
            vt_tail_resident_hint,
            states: (0..cell_count).map(|_| CellState::Unloaded).collect(),
            resident_cell_meshes: vec![Vec::new(); cell_count],
            cell_mesh_ids_cache: vec![None; cell_count],
            mesh_refcounts: vec![0; mesh_count],
            referenced_vertices: 0,
            referenced_indices: 0,
            last_max_vertices: 0,
            last_max_indices: 0,
            desired: vec![false; cell_count],
            eff_dist: vec![f64::INFINITY; cell_count],
            score_dist: vec![f64::INFINITY; cell_count],
            priority_band: vec![4; cell_count],
            retry_after_tick: vec![0; cell_count],
            pool_capped: vec![false; cell_count],
            empty_evict_strikes: vec![0; cell_count],
            last_cap_clear_pos: DVec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            tick_counter: 0,
            inflight_count: 0,
            ready_count: 0,
            budget_evictions: 0,
            mount_retries: 0,
            total_io_bytes: 0,
            io_window: VecDeque::new(),
            queue,
            rx,
            workers,
            drop_tx: Some(drop_tx),
            drop_thread: Some(drop_thread),
        }
    }

    pub fn interactive_budget(&self) -> MountBudget {
        MountBudget {
            max_cells: self.config.max_mounts_per_frame,
            max_instances: self.config.max_mount_instances_per_frame,
            max_preupload_bytes: self.config.max_preupload_bytes_per_frame,
            max_vt_tails: self.config.max_vt_tails_per_frame,
        }
    }

    /// Synchronize worker mesh residency hints with GPU residency after startup preload.
    pub fn sync_mesh_residency_hints(&self, is_resident: impl Fn(u32) -> bool) {
        for (mesh_id, slot) in self.mesh_resident_hint.iter().enumerate() {
            slot.store(is_resident(mesh_id as u32), Ordering::Relaxed);
        }
    }

    /// Synchronize worker VT-tail residency hints with GPU residency.
    pub fn sync_vt_tail_hints(&self, is_resident: impl Fn(u32) -> bool) {
        for (tex_id, slot) in self.vt_tail_resident_hint.iter().enumerate() {
            slot.store(is_resident(tex_id as u32), Ordering::Relaxed);
        }
    }

    /// Kick off background `.cell` + `mesh_packs` + VT tail reads for the spawn pose.
    pub fn prefetch(&mut self, cam_pos: DVec3, cam_forward: DVec3) {
        self.recompute_desired(cam_pos, cam_forward, DVec3::ZERO);
        self.schedule_io();
    }

    pub fn has_inflight_io(&self) -> bool {
        self.inflight_count > 0
    }

    /// Run one non-blocking streaming tick.
    pub fn tick<B: StreamingBackend>(
        &mut self,
        cam_pos: DVec3,
        cam_forward: DVec3,
        cam_velocity: DVec3,
        mount_budget: MountBudget,
        backend: &mut B,
    ) -> Result<TickReport> {
        self.tick_counter += 1;
        let now = Instant::now();
        self.drain_io(now)?;
        let initial_usage = backend.pool_usage();
        self.last_max_vertices = initial_usage.max_vertices;
        self.last_max_indices = initial_usage.max_indices;

        if !self.last_cap_clear_pos.is_finite()
            || (cam_pos - self.last_cap_clear_pos).length() > 128.0
        {
            self.pool_capped.fill(false);
            self.empty_evict_strikes.fill(0);
            self.last_cap_clear_pos = cam_pos;
        }
        self.recompute_desired(cam_pos, cam_forward, cam_velocity);

        let mut report = TickReport::default();

        // Phase 1: Unmount resident cells outside desired set and drop stale ready payloads.
        for idx in 0..self.cells.len() {
            if self.desired[idx] {
                continue;
            }
            match &self.states[idx] {
                CellState::Resident => {
                    let meta = &self.cells[idx];
                    if backend.unmount_cell(meta.id)? {
                        self.states[idx] = CellState::Unloaded;
                        self.record_cell_unmounted(idx);
                        self.pool_capped.fill(false);
                        self.empty_evict_strikes.fill(0);
                        report.unmounted += 1;
                    }
                }
                CellState::Ready(_) => {
                    self.replace_cell_state(idx, CellState::Unloaded);
                    self.ready_count = self.ready_count.saturating_sub(1);
                }
                CellState::Unloaded | CellState::InFlight => {}
            }
        }

        // Phase 2: Drip-feed meshes/VT tails and mount highest-priority ready cells within budget.
        let mut ready_candidates: Vec<usize> = (0..self.cells.len())
            .filter(|&i| {
                self.desired[i]
                    && !self.pool_capped[i]
                    && self.tick_counter >= self.retry_after_tick[i]
                    && matches!(self.states[i], CellState::Ready(_))
            })
            .collect();
        ready_candidates.sort_unstable_by(|&a, &b| self.compare_priority(a, b));

        let mut mounted_instances: u32 = 0;
        let mut preuploaded_bytes: u64 = 0;
        let mut preuploaded_tails: usize = 0;

        for idx in ready_candidates {
            if report.mounted >= mount_budget.max_cells {
                break;
            }
            let inst_count = self.cells[idx].instance_count;
            if report.mounted > 0
                && mounted_instances.saturating_add(inst_count) > mount_budget.max_instances
            {
                break;
            }

            // Strip already-resident meshes/VT tails IN PLACE without moving `cell` out of `Ready`.
            let (needs_refetch, pending_mesh_count) = {
                let CellState::Ready(cell) = &mut self.states[idx] else {
                    continue;
                };
                cell.meshes.retain(|m| {
                    let res = backend.is_mesh_resident(m.mesh_id);
                    if res {
                        if let Some(slot) = self.mesh_resident_hint.get(m.mesh_id as usize) {
                            slot.store(true, Ordering::Relaxed);
                        }
                    }
                    !res
                });
                cell.vt_tails.retain(|t| {
                    let res = backend.is_vt_tail_resident(t.tex_id);
                    if res {
                        if let Some(slot) = self.vt_tail_resident_hint.get(t.tex_id as usize) {
                            slot.store(true, Ordering::Relaxed);
                        }
                    }
                    !res
                });
                let loaded_ids: HashSet<u32> = cell.meshes.iter().map(|m| m.mesh_id).collect();
                let mut missing = false;
                for mesh_id in cell_needed_mesh_ids(cell) {
                    if !loaded_ids.contains(&mesh_id) && !backend.is_mesh_resident(mesh_id) {
                        if let Some(slot) = self.mesh_resident_hint.get(mesh_id as usize) {
                            slot.store(false, Ordering::Relaxed);
                        }
                        missing = true;
                    }
                }
                (missing, cell.meshes.len())
            };

            if needs_refetch {
                // Rare LRU-eviction-while-in-flight race: worker will fetch only the missing IDs
                // (all already-resident meshes keep hint=true and are skipped).
                self.replace_cell_state(idx, CellState::Unloaded);
                self.ready_count = self.ready_count.saturating_sub(1);
                self.retry_after_tick[idx] = self.tick_counter + 1;
                continue;
            }

            // Step 2a: Drip-feed uncached meshes & their paired BC7 VT tails via `preupload_meshes`.
            if pending_mesh_count > 0 {
                if preuploaded_bytes >= mount_budget.max_preupload_bytes {
                    break;
                }

                // Exact whole-cell VB/IB capacity gate BEFORE uploading a single vertex:
                // prevents self-eviction & disk re-read storms when a giant cell won't fit.
                let usage = backend.pool_usage();
                let fit = {
                    let CellState::Ready(cell) = &self.states[idx] else {
                        unreachable!()
                    };
                    let needed = cell_needed_mesh_ids(cell);
                    self.check_geometry_fit(&needed, usage.max_vertices, usage.max_indices)
                };
                match fit {
                    GeometryFit::ExceedsPool => {
                        self.replace_cell_state(idx, CellState::Unloaded);
                        self.ready_count = self.ready_count.saturating_sub(1);
                        self.pool_capped[idx] = true;
                        continue;
                    }
                    GeometryFit::NeedsEviction => {
                        report.mount_blocked_by_capacity = true;
                        let evicted = self.evict_for_capacity(idx, true, backend, &mut report)?;
                        if evicted > 0 {
                            // Retain `Ready(cell)` in RAM while evicted cells retire their GPU fences.
                            self.empty_evict_strikes[idx] = 0;
                            self.retry_after_tick[idx] = self.tick_counter + 2;
                            break;
                        } else {
                            // Strictly higher-priority cells already saturate the pool: cap immediately
                            // with ZERO wasted uploads and ZERO disk re-reads.
                            self.replace_cell_state(idx, CellState::Unloaded);
                            self.ready_count = self.ready_count.saturating_sub(1);
                            self.pool_capped[idx] = true;
                            continue;
                        }
                    }
                    GeometryFit::Fits => {}
                }

                let rem_bytes = mount_budget
                    .max_preupload_bytes
                    .saturating_sub(preuploaded_bytes);
                let rem_tails = mount_budget
                    .max_vt_tails
                    .saturating_sub(preuploaded_tails);
                if rem_bytes == 0 || (rem_tails == 0 && preuploaded_tails > 0) {
                    break;
                }

                let (batch_meshes, batch_tails, batch_bytes, batch_mesh_ids, batch_tail_ids) = {
                    let CellState::Ready(cell) = &mut self.states[idx] else {
                        unreachable!()
                    };
                    let mut take_m = 0usize;
                    let mut acc_bytes = 0u64;
                    let mut batch_tex_set = HashSet::new();
                    for m in &cell.meshes {
                        let mb = mesh_bytes(m);
                        let new_tex = self
                            .assets
                            .mesh_textures
                            .get(m.mesh_id as usize)
                            .map_or(0, |tids| {
                                tids.iter()
                                    .filter(|&&tid| {
                                        !batch_tex_set.contains(&tid)
                                            && !self
                                                .vt_tail_resident_hint
                                                .get(tid as usize)
                                                .is_some_and(|a| a.load(Ordering::Relaxed))
                                    })
                                    .count()
                            });
                        if take_m > 0
                            && (acc_bytes.saturating_add(mb) > rem_bytes
                                || batch_tex_set.len().saturating_add(new_tex) > rem_tails)
                        {
                            break;
                        }
                        take_m += 1;
                        acc_bytes = acc_bytes.saturating_add(mb);
                        if let Some(tids) = self.assets.mesh_textures.get(m.mesh_id as usize) {
                            batch_tex_set.extend(tids.iter().copied());
                        }
                        if acc_bytes >= rem_bytes || batch_tex_set.len() >= rem_tails {
                            break;
                        }
                    }
                    let meshes: Vec<DecodedMesh> = cell.meshes.drain(..take_m).collect();
                    let mids: Vec<u32> = meshes.iter().map(|m| m.mesh_id).collect();

                    // Pair ONLY the VT tails referenced by `batch_meshes` so subsequent batches
                    // keep their off-thread tails intact (zero main-thread fallback disk reads).
                    let mut tails = Vec::new();
                    if !cell.vt_tails.is_empty() && !batch_tex_set.is_empty() {
                        let mut remaining = Vec::with_capacity(cell.vt_tails.len());
                        for t in cell.vt_tails.drain(..) {
                            if batch_tex_set.contains(&t.tex_id) {
                                tails.push(t);
                            } else {
                                remaining.push(t);
                            }
                        }
                        cell.vt_tails = remaining;
                    }
                    let tids: Vec<u32> = tails.iter().map(|t| t.tex_id).collect();
                    (meshes, tails, acc_bytes, mids, tids)
                };

                let requested_m = batch_meshes.len();
                let uploaded_m = backend.preupload_meshes(batch_meshes, batch_tails)?;
                for &mid in batch_mesh_ids.iter().take(uploaded_m) {
                    self.set_mesh_hint(mid, true);
                }
                for &tid in &batch_tail_ids {
                    if backend.is_vt_tail_resident(tid) {
                        self.set_vt_tail_hint(tid, true);
                    }
                }
                report.preuploaded_meshes += uploaded_m;
                preuploaded_bytes = preuploaded_bytes.saturating_add(batch_bytes);
                preuploaded_tails = preuploaded_tails.saturating_add(batch_tail_ids.len());

                if uploaded_m < requested_m {
                    // Rare FreeList fragmentation or retiring-fence wait: mark un-uploaded tail
                    // non-resident, evict if possible, and back off until GPU fences complete.
                    for &mid in batch_mesh_ids.iter().skip(uploaded_m) {
                        self.set_mesh_hint(mid, false);
                    }
                    self.mount_retries += 1;
                    report.mount_retries += 1;
                    report.mount_blocked_by_capacity = true;
                    let evicted = self.evict_for_capacity(idx, true, backend, &mut report)?;
                    self.replace_cell_state(idx, CellState::Unloaded);
                    self.ready_count = self.ready_count.saturating_sub(1);
                    if evicted > 0 {
                        self.empty_evict_strikes[idx] = 0;
                        self.retry_after_tick[idx] = self.tick_counter + 2;
                    } else {
                        self.record_empty_evict_strike(idx);
                    }
                    break;
                }

                // Focus per-frame pre-upload bandwidth on finishing this highest-priority cell
                // before starting a second cell (prevents interleaved `refcount=0` self-eviction).
                let still_has_meshes = match &self.states[idx] {
                    CellState::Ready(c) => !c.meshes.is_empty(),
                    _ => false,
                };
                if still_has_meshes {
                    break;
                }
            }

            // Step 2b: All meshes for this cell are now resident in VRAM!
            // Check instance/cell soft-budget before mounting.
            loop {
                let usage = backend.pool_usage();
                if usage.active_instances.saturating_add(inst_count)
                    <= self.config.max_active_instances
                    && usage.resident_cells < self.config.max_resident_cells
                {
                    break;
                }
                let Some(victim) = self.pick_eviction_victim(idx, false) else {
                    break;
                };
                if backend.unmount_cell(self.cells[victim].id)? {
                    self.states[victim] = CellState::Unloaded;
                    self.record_cell_unmounted(victim);
                    self.pool_capped[victim] = true;
                    self.retry_after_tick[victim] = self.tick_counter + 30;
                    self.budget_evictions += 1;
                    report.budget_evictions += 1;
                    report.unmounted += 1;
                } else {
                    break;
                }
            }

            let usage = backend.pool_usage();
            if usage.active_instances.saturating_add(inst_count) > self.config.max_active_instances
                || usage.resident_cells >= self.config.max_resident_cells
            {
                report.mount_blocked_by_capacity = true;
                continue;
            }

            // Build lightweight mount payload (0 mesh bytes since pre-uploaded, plus any leftover
            // pre-read VT tails!) while RETAINING `CellState::Ready(cell)` until `mount_cell` succeeds.
            let (lightweight, cell_mesh_ids, tail_ids) = {
                let CellState::Ready(cell) = &self.states[idx] else {
                    unreachable!()
                };
                let mids = cell_needed_mesh_ids(cell);
                let tids: Vec<u32> = cell.vt_tails.iter().map(|t| t.tex_id).collect();
                let payload = DecodedCell {
                    cell_id: cell.cell_id,
                    tier: cell.tier,
                    cx: cell.cx,
                    cz: cell.cz,
                    origin: cell.origin,
                    bounds_min: cell.bounds_min,
                    bounds_max: cell.bounds_max,
                    instances: cell.instances.clone(),
                    mesh_refs: cell.mesh_refs.clone(),
                    meshes: Vec::new(),
                    vt_tails: cell.vt_tails.clone(),
                    byte_size: cell.byte_size,
                };
                (payload, mids, tids)
            };

            if backend.mount_cell(lightweight)? {
                for &tid in &tail_ids {
                    if backend.is_vt_tail_resident(tid) {
                        self.set_vt_tail_hint(tid, true);
                    }
                }
                self.replace_cell_state(idx, CellState::Resident);
                self.record_cell_mounted(idx, cell_mesh_ids);
                self.ready_count = self.ready_count.saturating_sub(1);
                self.empty_evict_strikes[idx] = 0;
                report.mounted += 1;
                mounted_instances = mounted_instances.saturating_add(inst_count);
            } else {
                // Retain `CellState::Ready(cell)` intact in memory! Evict lower-priority victims
                // and retry after GPU fence retirement with ZERO disk re-reads.
                self.mount_retries += 1;
                report.mount_retries += 1;
                report.mount_blocked_by_capacity = true;
                let evicted = self.evict_for_capacity(idx, true, backend, &mut report)?;
                if evicted > 0 {
                    self.empty_evict_strikes[idx] = 0;
                    self.retry_after_tick[idx] = self.tick_counter + 2;
                } else {
                    self.record_empty_evict_strike(idx);
                }
            }
        }

        // Phase 3: Commit batched GPU updates once per frame.
        if report.mounted > 0 || report.unmounted > 0 || report.preuploaded_meshes > 0 {
            backend.flush_updates()?;
            report.flushed = true;
        }

        // Phase 4: Refresh prioritized background I/O queue (bounded by ready CPU RAM).
        self.schedule_io();
        report.pending_work = self.has_pending_work();
        Ok(report)
    }

    fn record_cell_mounted(&mut self, idx: usize, mesh_ids: Vec<u32>) {
        for &mid in &mesh_ids {
            if let Some(rc) = self.mesh_refcounts.get_mut(mid as usize) {
                if *rc == 0 {
                    if let Some(m) = self.assets.meshes.get(mid as usize) {
                        self.referenced_vertices =
                            self.referenced_vertices.saturating_add(u64::from(m.vertex_count));
                        self.referenced_indices =
                            self.referenced_indices.saturating_add(u64::from(m.index_count));
                    }
                }
                *rc += 1;
            }
        }
        self.resident_cell_meshes[idx] = mesh_ids;
    }

    fn record_cell_unmounted(&mut self, idx: usize) {
        let mesh_ids = std::mem::take(&mut self.resident_cell_meshes[idx]);
        for mid in mesh_ids {
            if let Some(rc) = self.mesh_refcounts.get_mut(mid as usize) {
                *rc = rc.saturating_sub(1);
                if *rc == 0 {
                    if let Some(m) = self.assets.meshes.get(mid as usize) {
                        self.referenced_vertices =
                            self.referenced_vertices.saturating_sub(u64::from(m.vertex_count));
                        self.referenced_indices =
                            self.referenced_indices.saturating_sub(u64::from(m.index_count));
                    }
                }
            }
        }
    }

    fn check_geometry_fit(&self, mesh_ids: &[u32], max_v: u32, max_i: u32) -> GeometryFit {
        if max_v == 0 && max_i == 0 {
            return GeometryFit::Fits;
        }
        let mut extra_v = 0u64;
        let mut extra_i = 0u64;
        for &mid in mesh_ids {
            if self.mesh_refcounts.get(mid as usize).copied().unwrap_or(0) == 0 {
                if let Some(m) = self.assets.meshes.get(mid as usize) {
                    extra_v = extra_v.saturating_add(u64::from(m.vertex_count));
                    extra_i = extra_i.saturating_add(u64::from(m.index_count));
                }
            }
        }
        let eff_v = dynamic_pool_limit(max_v);
        let eff_i = dynamic_pool_limit(max_i);
        if (max_v > 0 && extra_v > eff_v) || (max_i > 0 && extra_i > eff_i) {
            return GeometryFit::ExceedsPool;
        }
        if (max_v > 0 && self.referenced_vertices.saturating_add(extra_v) > eff_v)
            || (max_i > 0 && self.referenced_indices.saturating_add(extra_i) > eff_i)
        {
            return GeometryFit::NeedsEviction;
        }
        GeometryFit::Fits
    }

    fn evict_for_capacity<B: StreamingBackend>(
        &mut self,
        incoming: usize,
        allow_distant_macro: bool,
        backend: &mut B,
        report: &mut TickReport,
    ) -> Result<usize> {
        let mut evicted = 0usize;
        for _ in 0..8 {
            let Some(victim) = self.pick_eviction_victim(incoming, allow_distant_macro) else {
                break;
            };
            if backend.unmount_cell(self.cells[victim].id)? {
                self.states[victim] = CellState::Unloaded;
                self.record_cell_unmounted(victim);
                self.pool_capped[victim] = true;
                self.retry_after_tick[victim] = self.tick_counter + 30;
                self.budget_evictions += 1;
                report.budget_evictions += 1;
                report.unmounted += 1;
                evicted += 1;
                if evicted >= 4 {
                    break;
                }
            } else {
                break;
            }
        }
        Ok(evicted)
    }

    fn replace_cell_state(&mut self, idx: usize, new_state: CellState) {
        if let CellState::Ready(old_cell) = std::mem::replace(&mut self.states[idx], new_state) {
            if let Some(tx) = self.drop_tx.as_ref() {
                let _ = tx.send(old_cell);
            }
        }
    }

    fn record_empty_evict_strike(&mut self, idx: usize) {
        self.empty_evict_strikes[idx] = self.empty_evict_strikes[idx].saturating_add(1);
        if self.empty_evict_strikes[idx] >= 2 {
            // Pool genuinely saturated with strictly higher-priority cells even after fence drains.
            self.pool_capped[idx] = true;
            self.retry_after_tick[idx] = self.tick_counter + 60;
            if matches!(self.states[idx], CellState::Ready(_)) {
                self.replace_cell_state(idx, CellState::Unloaded);
                self.ready_count = self.ready_count.saturating_sub(1);
            }
        } else {
            self.retry_after_tick[idx] = self.tick_counter + 2;
        }
    }

    /// Block briefly waiting for at least one background I/O job to finish (used during warmup).
    pub fn wait_for_io(&mut self, timeout: Duration) -> Result<bool> {
        let now = Instant::now();
        match self.rx.recv_timeout(timeout) {
            Ok(done) => {
                self.apply_io_done(done, now)?;
                self.drain_io(now)?;
                Ok(true)
            }
            Err(mpsc::RecvTimeoutError::Timeout) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                Ok(false)
            }
        }
    }

    /// True if there are desired non-pool-capped cells not yet mounted (unloaded, in-flight, or ready).
    pub fn has_pending_work(&self) -> bool {
        (0..self.cells.len()).any(|i| {
            self.desired[i] && !self.pool_capped[i] && !matches!(self.states[i], CellState::Resident)
        })
    }

    /// True when all desired non-pool-capped cells within `near_m` (ALL tiers) are resident.
    /// Allows fast startup presentation without blocking on multi-kilometer outer skyline cells.
    pub fn immediate_area_ready(&self, cam_pos: DVec3, near_m: f64) -> bool {
        for (i, meta) in self.cells.iter().enumerate() {
            if !self.desired[i]
                || self.pool_capped[i]
                || matches!(self.states[i], CellState::Resident)
            {
                continue;
            }
            if meta.aabb_distance(cam_pos) <= near_m {
                return false;
            }
        }
        true
    }

    pub fn stats(&self) -> SchedulerStats {
        let now = Instant::now();
        let window_secs = 1.0_f64;
        let recent_bytes: u64 = self
            .io_window
            .iter()
            .filter(|(t, _)| now.saturating_duration_since(*t).as_secs_f64() <= window_secs)
            .map(|(_, b)| *b)
            .sum();
        SchedulerStats {
            max_resident_cells: self.config.max_resident_cells,
            pending_io: self.inflight_count + self.ready_count,
            budget_evictions: self.budget_evictions,
            mount_retries: self.mount_retries,
            io_mb_per_sec: (recent_bytes as f64 / (1024.0 * 1024.0)) / window_secs,
            total_io_bytes: self.total_io_bytes,
        }
    }

    fn set_mesh_hint(&self, mesh_id: u32, resident: bool) {
        if let Some(slot) = self.mesh_resident_hint.get(mesh_id as usize) {
            slot.store(resident, Ordering::Relaxed);
        }
    }

    fn set_vt_tail_hint(&self, tex_id: u32, resident: bool) {
        if let Some(slot) = self.vt_tail_resident_hint.get(tex_id as usize) {
            slot.store(resident, Ordering::Relaxed);
        }
    }

    fn ready_cpu_bytes(&self) -> u64 {
        self.states
            .iter()
            .filter_map(|s| match s {
                CellState::Ready(c) => Some(cell_mesh_payload_bytes(c)),
                _ => None,
            })
            .sum()
    }

    fn drain_io(&mut self, now: Instant) -> Result<()> {
        while let Ok(done) = self.rx.try_recv() {
            self.apply_io_done(done, now)?;
        }
        while let Some(&(t, _)) = self.io_window.front() {
            if now.saturating_duration_since(t) > Duration::from_millis(1500) {
                self.io_window.pop_front();
            } else {
                break;
            }
        }
        Ok(())
    }

    fn apply_io_done(&mut self, done: IoDone, now: Instant) -> Result<()> {
        self.inflight_count = self.inflight_count.saturating_sub(1);
        let decoded = match done.result {
            Ok(cell) => cell,
            Err(err) => {
                self.states[done.cell_idx] = CellState::Unloaded;
                return Err(err);
            }
        };
        let bytes = decoded.byte_size;
        self.total_io_bytes = self.total_io_bytes.saturating_add(bytes);
        self.io_window.push_back((now, bytes));
        if self.cell_mesh_ids_cache[done.cell_idx].is_none() {
            self.cell_mesh_ids_cache[done.cell_idx] = Some(cell_needed_mesh_ids(&decoded));
        }
        self.states[done.cell_idx] = CellState::Ready(decoded);
        self.ready_count += 1;
        Ok(())
    }

    fn recompute_desired(&mut self, cam_pos: DVec3, cam_forward: DVec3, cam_velocity: DVec3) {
        let forward = cam_forward.try_normalize().unwrap_or(DVec3::UNIT_Z);
        let mut pred_offset = cam_velocity.scale(self.config.lookahead_secs.max(0.0));
        let pred_len = pred_offset.length();
        if pred_len > self.config.max_lookahead_m && pred_len > 1e-6 {
            pred_offset = pred_offset.scale(self.config.max_lookahead_m / pred_len);
        }
        let mid_pos = cam_pos + pred_offset.scale(0.5);
        let pred_pos = cam_pos + pred_offset;

        let mut candidates: Vec<(usize, u8, f64)> = Vec::new();
        for (i, meta) in self.cells.iter().enumerate() {
            self.desired[i] = false;
            let tier = meta.tier as usize;
            let dist_now = meta.aabb_distance(cam_pos);
            let dist_mid = meta.aabb_distance(mid_pos);
            let dist_pred = meta.aabb_distance(pred_pos);
            let eff = dist_now.min(dist_mid).min(dist_pred);
            self.eff_dist[i] = eff;

            let keep_hysteresis = !matches!(self.states[i], CellState::Unloaded);
            let limit = if keep_hysteresis {
                self.config.unload_radius[tier]
            } else {
                self.config.load_radius[tier]
            };

            let to_cell = meta.center() - cam_pos;
            let to_len = to_cell.length();
            let forward_dot = if to_len > 1e-3 {
                (to_cell.dot(forward) / to_len).clamp(-1.0, 1.0)
            } else {
                1.0
            };
            let forward_factor = if forward_dot > 0.0 {
                1.0 - 0.35 * forward_dot
            } else {
                1.0
            };
            let score = eff * forward_factor;
            self.score_dist[i] = score;

            // Camera-proximate priority bands:
            // 0: Immediate foreground (<= 300 m, ALL tiers T0/T1/T2) -> never starved by distant Tier 0!
            // 1: Near skyline (Tier 0, 300..1000 m)
            // 2: Midground buildings (Tier 1, 300..1000 m)
            // 3: Distant skyline (Tier 0, > 1000 m)
            // 4: Outer mid/near (> 1000 m Tier 1 or > 300 m Tier 2)
            let band = compute_priority_band(meta.tier, eff);
            self.priority_band[i] = band;

            if eff <= limit {
                let budget_score = if matches!(self.states[i], CellState::Resident) {
                    (score - self.config.budget_hysteresis_m).max(0.0)
                } else {
                    score
                };
                candidates.push((i, band, budget_score));
            }
        }

        candidates.sort_unstable_by(|&(ia, ba, sa), &(ib, bb, sb)| {
            ba.cmp(&bb)
                .then_with(|| self.cells[ia].tier.cmp(&self.cells[ib].tier))
                .then_with(|| sa.total_cmp(&sb))
                .then_with(|| self.cells[ia].id.cmp(&self.cells[ib].id))
        });

        let mut projected_cells: u32 = 0;
        let mut projected_instances: u32 = 0;
        for (idx, _, _) in candidates {
            let insts = self.cells[idx].instance_count;
            if projected_cells >= self.config.max_resident_cells {
                break;
            }
            if projected_instances.saturating_add(insts) > self.config.max_active_instances {
                continue;
            }
            self.desired[idx] = true;
            projected_cells += 1;
            projected_instances = projected_instances.saturating_add(insts);
        }
    }

    fn compare_priority(&self, a: usize, b: usize) -> std::cmp::Ordering {
        self.priority_band[a]
            .cmp(&self.priority_band[b])
            .then_with(|| self.cells[a].tier.cmp(&self.cells[b].tier))
            .then_with(|| self.score_dist[a].total_cmp(&self.score_dist[b]))
            .then_with(|| self.cells[a].id.cmp(&self.cells[b].id))
    }

    /// Strictly antisymmetric eviction victim picker using `(priority_band, tier, score_dist)`:
    /// evicts non-desired cells first, then highest band (e.g. distant Tier 0 > 600 m before
    /// camera-adjacent foreground Band 0), then highest tier, then farthest distance.
    fn pick_eviction_victim(&self, incoming: usize, allow_distant_macro: bool) -> Option<usize> {
        let in_band = self.priority_band[incoming];
        let in_tier = self.cells[incoming].tier;
        let in_score = self.score_dist[incoming];
        let mut best: Option<usize> = None;
        for idx in 0..self.cells.len() {
            if !matches!(self.states[idx], CellState::Resident) {
                continue;
            }
            let v_band = self.priority_band[idx];
            let v_tier = self.cells[idx].tier;
            let v_score = self.score_dist[idx];
            let v_eff = self.eff_dist[idx];

            let eligible = if !self.desired[idx] {
                true
            } else if v_band > in_band {
                // Distant Tier 0 (> 600 m) yields to camera-adjacent Band 0 cells;
                // equal/higher tier in a lower-priority band always yields.
                v_tier >= in_tier || (allow_distant_macro && v_eff > 600.0)
            } else if v_band == in_band {
                v_tier > in_tier
                    || (v_tier == in_tier && v_score > in_score + self.config.budget_hysteresis_m)
            } else {
                false
            };
            if !eligible {
                continue;
            }
            best = match best {
                None => Some(idx),
                Some(prev) => {
                    let key = |i: usize| {
                        (
                            self.desired[i],
                            self.priority_band[i],
                            self.cells[i].tier,
                            self.score_dist[i],
                        )
                    };
                    let (d_new, b_new, t_new, s_new) = key(idx);
                    let (d_old, b_old, t_old, s_old) = key(prev);
                    let better = (!d_new && d_old)
                        || (d_new == d_old
                            && (b_new > b_old
                                || (b_new == b_old
                                    && (t_new > t_old
                                        || (t_new == t_old && s_new.total_cmp(&s_old).is_gt())))));
                    if better {
                        Some(idx)
                    } else {
                        Some(prev)
                    }
                }
            };
        }
        best
    }

    fn schedule_io(&mut self) {
        let (lock, cvar) = &*self.queue;
        let mut guard = lock.lock().unwrap();

        for job in guard.jobs.drain(..) {
            if matches!(self.states[job.cell_idx], CellState::InFlight) {
                self.states[job.cell_idx] = CellState::Unloaded;
                self.inflight_count = self.inflight_count.saturating_sub(1);
            }
        }

        if self.ready_count >= self.config.max_ready_queue
            || (self.ready_count >= 2 && self.ready_cpu_bytes() >= MAX_READY_CPU_BYTES)
        {
            return;
        }
        let max_new = self
            .config
            .max_inflight_io
            .saturating_sub(self.inflight_count)
            .min(self.config.max_ready_queue.saturating_sub(self.ready_count));
        if max_new == 0 {
            return;
        }

        // Pre-filter cached cells that provably cannot fit in VB/IB pool and have no
        // lower-priority eviction victim -> ZERO wasted disk re-reads during flythroughs!
        let mut to_load: Vec<usize> = Vec::new();
        for i in 0..self.cells.len() {
            if !self.desired[i]
                || self.pool_capped[i]
                || !matches!(self.states[i], CellState::Unloaded)
                || self.tick_counter < self.retry_after_tick[i]
            {
                continue;
            }
            if self.last_max_vertices > 0 || self.last_max_indices > 0 {
                if let Some(ref mids) = self.cell_mesh_ids_cache[i] {
                    let has_uncached = mids.iter().any(|&mid| {
                        !self
                            .mesh_resident_hint
                            .get(mid as usize)
                            .is_some_and(|a| a.load(Ordering::Relaxed))
                    });
                    if has_uncached {
                        match self.check_geometry_fit(
                            mids,
                            self.last_max_vertices,
                            self.last_max_indices,
                        ) {
                            GeometryFit::ExceedsPool => {
                                self.pool_capped[i] = true;
                                continue;
                            }
                            GeometryFit::NeedsEviction
                                if self.pick_eviction_victim(i, true).is_none() =>
                            {
                                self.pool_capped[i] = true;
                                continue;
                            }
                            GeometryFit::Fits | GeometryFit::NeedsEviction => {}
                        }
                    }
                }
            }
            to_load.push(i);
        }
        if to_load.is_empty() {
            return;
        }
        to_load.sort_unstable_by(|&a, &b| self.compare_priority(a, b));
        to_load.truncate(max_new);

        for &idx in to_load.iter().rev() {
            self.states[idx] = CellState::InFlight;
            self.inflight_count += 1;
            guard.jobs.push(IoJob { cell_idx: idx });
        }
        cvar.notify_all();
    }
}

#[inline]
fn dynamic_pool_limit(max_cap: u32) -> u64 {
    let cap = u64::from(max_cap);
    if cap >= 65_536 {
        // Reserve 2% FreeList defragmentation headroom on real multi-GiB GPU pools.
        cap.saturating_sub(cap / 50)
    } else {
        cap
    }
}

#[inline]
fn compute_priority_band(tier: u32, eff_dist: f64) -> u8 {
    if eff_dist <= CAMERA_PROXIMATE_RADIUS_M {
        0
    } else if tier == 0 && eff_dist <= 1_000.0 {
        1
    } else if tier == 1 && eff_dist <= 1_000.0 {
        2
    } else if tier == 0 {
        3
    } else {
        4
    }
}

#[inline]
fn mesh_bytes(m: &DecodedMesh) -> u64 {
    (m.vertices.len() as u64) * 32 + (m.indices.len() as u64) * 4
}

fn cell_mesh_payload_bytes(cell: &DecodedCell) -> u64 {
    cell.meshes.iter().map(mesh_bytes).sum()
}

fn cell_needed_mesh_ids(cell: &DecodedCell) -> Vec<u32> {
    if !cell.mesh_refs.is_empty() {
        cell.mesh_refs.iter().map(|r| r.mesh_id).collect()
    } else {
        let mut ids: Vec<u32> = cell.instances.iter().map(|i| i.mesh_id).collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

impl Drop for WorldScheduler {
    fn drop(&mut self) {
        {
            let (lock, cvar) = &*self.queue;
            let mut guard = lock.lock().unwrap();
            guard.shutdown = true;
            guard.jobs.clear();
            cvar.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        drop(self.drop_tx.take());
        if let Some(handle) = self.drop_thread.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        encode_cell, CellInstance, CellMeshRef, Landmark, WorldCellHeader, WorldMesh, CELL_MAGIC,
        CELL_VERSION,
    };
    use bytemuck::cast_slice;
    use std::collections::{BTreeMap, HashMap};
    use std::fs;
    use tempfile::TempDir;

    struct MockBackend {
        max_instances: u32,
        max_cells: u32,
        max_vertices: u32,
        resident_cells: BTreeMap<u32, (u32, Vec<u32>)>,
        mesh_refcounts: HashMap<u32, (u32, u32, u64)>,
        lru_clock: u64,
        resident_vt_tails: HashSet<u32>,
        fail_next_mount: bool,
        mesh_uploads: u64,
        preupload_calls: u64,
    }

    impl MockBackend {
        fn new(max_instances: u32, max_cells: u32, max_vertices: u32) -> Self {
            Self {
                max_instances,
                max_cells,
                max_vertices,
                resident_cells: BTreeMap::new(),
                mesh_refcounts: HashMap::new(),
                lru_clock: 0,
                resident_vt_tails: HashSet::new(),
                fail_next_mount: false,
                mesh_uploads: 0,
                preupload_calls: 0,
            }
        }

        fn next_tick(&mut self) -> u64 {
            self.lru_clock += 1;
            self.lru_clock
        }

        fn active_vertices(&self) -> u32 {
            self.mesh_refcounts.values().map(|&(_, v, _)| v).sum()
        }

        fn evict_lru_meshes(&mut self, needed_verts: u32, before_tick: u64) {
            while self.active_vertices() + needed_verts > self.max_vertices {
                let candidate = self
                    .mesh_refcounts
                    .iter()
                    .filter(|(_, &(rc, _, tick))| rc == 0 && tick < before_tick)
                    .min_by_key(|(_, &(_, _, tick))| tick)
                    .map(|(&id, _)| id);
                let Some(id) = candidate else { break };
                self.mesh_refcounts.remove(&id);
            }
        }
    }

    impl StreamingBackend for MockBackend {
        fn is_mesh_resident(&self, mesh_id: u32) -> bool {
            self.mesh_refcounts.contains_key(&mesh_id)
        }

        fn is_vt_tail_resident(&self, tex_id: u32) -> bool {
            self.resident_vt_tails.contains(&tex_id)
        }

        fn preupload_meshes(
            &mut self,
            meshes: Vec<DecodedMesh>,
            vt_tails: Vec<DecodedVtTail>,
        ) -> Result<usize> {
            self.preupload_calls += 1;
            let batch_start = self.next_tick();
            for t in vt_tails {
                self.resident_vt_tails.insert(t.tex_id);
            }
            let mut uploaded = 0usize;
            for m in meshes {
                let tick = self.next_tick();
                if let Some(entry) = self.mesh_refcounts.get_mut(&m.mesh_id) {
                    entry.2 = tick;
                    uploaded += 1;
                    continue;
                }
                let verts = m.vertices.len() as u32;
                self.evict_lru_meshes(verts, batch_start);
                if self.active_vertices() + verts > self.max_vertices {
                    break;
                }
                self.mesh_refcounts.insert(m.mesh_id, (0, verts, tick));
                self.mesh_uploads += 1;
                uploaded += 1;
            }
            Ok(uploaded)
        }

        fn mount_cell(&mut self, cell: DecodedCell) -> Result<bool> {
            if self.fail_next_mount {
                self.fail_next_mount = false;
                return Ok(false);
            }
            let inst_count = cell.instances.len() as u32;
            let active_insts: u32 = self.resident_cells.values().map(|(n, _)| *n).sum();
            if self.resident_cells.len() as u32 >= self.max_cells
                || active_insts + inst_count > self.max_instances
            {
                return Ok(false);
            }
            for m in cell.meshes {
                let tick = self.next_tick();
                if !self.mesh_refcounts.contains_key(&m.mesh_id) {
                    let verts = m.vertices.len() as u32;
                    self.evict_lru_meshes(verts, u64::MAX);
                    if self.active_vertices() + verts > self.max_vertices {
                        return Ok(false);
                    }
                    self.mesh_refcounts.insert(m.mesh_id, (0, verts, tick));
                    self.mesh_uploads += 1;
                }
            }
            for t in cell.vt_tails {
                self.resident_vt_tails.insert(t.tex_id);
            }
            let mut needed = Vec::new();
            for r in &cell.mesh_refs {
                if !self.mesh_refcounts.contains_key(&r.mesh_id) {
                    return Ok(false);
                }
                self.mesh_refcounts.get_mut(&r.mesh_id).unwrap().0 += 1;
                needed.push(r.mesh_id);
            }
            self.resident_cells.insert(cell.cell_id, (inst_count, needed));
            Ok(true)
        }

        fn unmount_cell(&mut self, cell_id: u32) -> Result<bool> {
            if let Some((_, meshes)) = self.resident_cells.remove(&cell_id) {
                for mid in meshes {
                    let tick = self.next_tick();
                    if let Some(entry) = self.mesh_refcounts.get_mut(&mid) {
                        entry.0 = entry.0.saturating_sub(1);
                        entry.2 = tick;
                    }
                }
                Ok(true)
            } else {
                Ok(false)
            }
        }

        fn flush_updates(&mut self) -> Result<()> {
            Ok(())
        }

        fn pool_usage(&self) -> PoolUsage {
            let unref = self
                .mesh_refcounts
                .values()
                .filter(|&&(rc, _, _)| rc == 0)
                .count() as u32;
            PoolUsage {
                resident_cells: self.resident_cells.len() as u32,
                active_instances: self.resident_cells.values().map(|(n, _)| *n).sum(),
                active_vertices: self.active_vertices(),
                max_vertices: self.max_vertices,
                active_indices: 0,
                max_indices: 0,
                cached_unreferenced_meshes: unref,
            }
        }
    }

    struct CellSpec {
        id: u32,
        tier: u32,
        cx: i32,
        cz: i32,
        x: f64,
        z: f64,
        instances: u32,
        mesh_ids: Vec<u32>,
    }

    fn make_world(
        mesh_verts: &[u32],
        specs: &[CellSpec],
    ) -> (TempDir, WorldManifest, Arc<WorldAssetTables>) {
        let dir = tempfile::tempdir().unwrap();
        fs::create_dir_all(dir.path().join("cells")).unwrap();
        fs::create_dir_all(dir.path().join("mesh_packs")).unwrap();

        let mut pack_bytes = Vec::new();
        let mut meshes = Vec::new();
        for &vc in mesh_verts {
            let v_off = pack_bytes.len() as u64;
            let verts = vec![[1u32; 8]; vc as usize];
            pack_bytes.extend_from_slice(cast_slice(&verts));
            let i_off = pack_bytes.len() as u64;
            let inds = [0u32, 1, 2];
            pack_bytes.extend_from_slice(cast_slice(&inds));
            meshes.push(WorldMesh {
                pack_id: 0,
                vertex_count: vc,
                index_count: 3,
                binding_first: 0,
                binding_count: 1,
                flags: 0,
                vertex_byte_offset: v_off,
                index_byte_offset: i_off,
                local_min: [-1.0; 3],
                local_max: [1.0; 3],
            });
        }
        fs::write(dir.path().join("mesh_packs/pack_0000.bin"), &pack_bytes).unwrap();
        fs::write(dir.path().join("meshes.bin"), cast_slice(&meshes)).unwrap();

        let mut cells = Vec::new();
        let mut next_short_id = 1u32;
        for spec in specs {
            let size = if spec.tier == 0 { 1024.0 } else { 256.0 };
            let file = format!("cells/t{}_{}_{}.cell", spec.tier, spec.cx, spec.cz);
            let origin = [spec.x, 0.0, spec.z];
            let header = WorldCellHeader {
                magic: CELL_MAGIC,
                version: CELL_VERSION,
                tier: spec.tier,
                cx: spec.cx,
                cz: spec.cz,
                instance_count: spec.instances,
                unique_mesh_count: spec.mesh_ids.len() as u32,
                blend_instance_count: 0,
                origin_x: origin[0],
                origin_y: origin[1],
                origin_z: origin[2],
                _pad: [0; 2],
            };
            let insts: Vec<CellInstance> = (0..spec.instances)
                .map(|k| {
                    let sid = next_short_id;
                    next_short_id += 1;
                    let mid = spec.mesh_ids[(k as usize) % spec.mesh_ids.len()];
                    CellInstance {
                        mesh_id: mid,
                        short_id: sid,
                        position: [10.0, 1.0, 10.0],
                        scale: [1.0, 1.0, 1.0],
                        rotation: [0.0, 0.0, 0.0, 1.0],
                        center: [10.0, 1.0, 10.0],
                        extent: [1.0, 1.0, 1.0],
                    }
                })
                .collect();
            let refs: Vec<CellMeshRef> = spec
                .mesh_ids
                .iter()
                .map(|&mid| CellMeshRef {
                    mesh_id: mid,
                    max_scale: 1.0,
                    max_extent: 2.0,
                    instance_count: 1,
                })
                .collect();
            let bytes = encode_cell(&header, &insts, &refs);
            fs::write(dir.path().join(&file), &bytes).unwrap();
            cells.push(CellMeta {
                id: spec.id,
                tier: spec.tier,
                cx: spec.cx,
                cz: spec.cz,
                file,
                origin,
                bounds_min: [spec.x, 0.0, spec.z],
                bounds_max: [spec.x + size, 40.0, spec.z + size],
                instance_count: spec.instances,
                unique_mesh_count: refs.len() as u32,
                triangle_count: u64::from(spec.instances),
                byte_size: bytes.len() as u64,
            });
        }
        let manifest = WorldManifest {
            format: "vectis-open-world".into(),
            version: 1,
            source: "test".into(),
            cell_size_m: 256.0,
            macro_cell_size_m: 1024.0,
            recommended_radii: None,
            mesh_count: meshes.len() as u32,
            material_count: 1,
            binding_count: 1,
            texture_count: 16,
            total_vertices: mesh_verts.iter().map(|&v| u64::from(v)).sum(),
            total_indices: meshes.len() as u64 * 3,
            total_instances: cells.iter().map(|c| u64::from(c.instance_count)).sum(),
            total_triangles: 0,
            tier_counts: [0; 3],
            world_min: [-5000.0, -10.0, -5000.0],
            world_max: [5000.0, 500.0, 5000.0],
            mesh_packs: vec!["mesh_packs/pack_0000.bin".into()],
            default_spawn: Landmark {
                name: "Start".into(),
                eye: [0.0, 10.0, 0.0],
                target: [0.0, 10.0, 100.0],
                fov: 60.0,
            },
            landmarks: vec![],
            cells,
        };
        let assets = Arc::new(WorldAssetTables {
            mesh_textures: vec![Vec::new(); meshes.len()],
            meshes,
            textures: Vec::new(),
        });
        (dir, manifest, assets)
    }

    fn settle(
        sched: &mut WorldScheduler,
        pos: DVec3,
        fwd: DVec3,
        vel: DVec3,
        budget: MountBudget,
        backend: &mut MockBackend,
    ) {
        for _ in 0..96 {
            let r = sched.tick(pos, fwd, vel, budget, backend).unwrap();
            if !r.pending_work {
                break;
            }
            let _ = sched.wait_for_io(Duration::from_millis(50)).unwrap();
        }
        let _ = sched.tick(pos, fwd, vel, budget, backend).unwrap();
    }

    #[test]
    fn three_tier_priority_hysteresis_and_velocity_prediction() {
        let (dir, manifest, assets) = make_world(
            &[10, 10, 10, 10],
            &[
                CellSpec { id: 0, tier: 0, cx: 0, cz: 2, x: 0.0, z: 2000.0, instances: 20, mesh_ids: vec![0] },
                CellSpec { id: 1, tier: 1, cx: 0, cz: 2, x: 0.0, z: 600.0, instances: 30, mesh_ids: vec![1] },
                CellSpec { id: 2, tier: 2, cx: 0, cz: 0, x: 0.0, z: 100.0, instances: 40, mesh_ids: vec![2] },
                CellSpec { id: 3, tier: 2, cx: 0, cz: 3, x: 0.0, z: 600.0, instances: 50, mesh_ids: vec![3] },
            ],
        );
        let config = SchedulerConfig {
            io_threads: 2,
            ..SchedulerConfig::default()
        }
        .with_radii(16_000.0, 900.0, 380.0);
        let mut sched = WorldScheduler::new(dir.path().to_path_buf(), &manifest, assets, config);
        let mut backend = MockBackend::new(1000, 32, 100_000);

        settle(&mut sched, DVec3::ZERO, DVec3::UNIT_Z, DVec3::ZERO, MountBudget::unlimited(), &mut backend);
        assert!(backend.resident_cells.contains_key(&0));
        assert!(
            backend.resident_cells.contains_key(&1),
            "resident={:?} capped={:?} desired={:?} ref_v={} retry={:?} tick={}",
            backend.resident_cells.keys().collect::<Vec<_>>(),
            sched.pool_capped,
            sched.desired,
            sched.referenced_vertices,
            sched.retry_after_tick,
            sched.tick_counter
        );
        assert!(backend.resident_cells.contains_key(&2));
        assert!(!backend.resident_cells.contains_key(&3));

        // Hysteresis retains cell 2 at dist 440 m (between 380 and 500).
        settle(
            &mut sched,
            DVec3::new(0.0, 0.0, -340.0),
            DVec3::UNIT_Z,
            DVec3::ZERO,
            MountBudget::unlimited(),
            &mut backend,
        );
        assert!(backend.resident_cells.contains_key(&2));

        // Beyond 500 m unload radius evicts cell 2.
        settle(
            &mut sched,
            DVec3::new(0.0, 0.0, -450.0),
            DVec3::UNIT_Z,
            DVec3::ZERO,
            MountBudget::unlimited(),
            &mut backend,
        );
        assert!(!backend.resident_cells.contains_key(&2));

        // 200 m/s along +Z -> 1.5s lookahead = +300 m -> cell 3 (z=600) is 300 m <= 380 m.
        settle(
            &mut sched,
            DVec3::ZERO,
            DVec3::UNIT_Z,
            DVec3::new(0.0, 0.0, 200.0),
            MountBudget::unlimited(),
            &mut backend,
        );
        assert!(backend.resident_cells.contains_key(&3));
    }

    #[test]
    fn retain_ready_cell_on_mount_false_avoids_disk_reread_and_prioritizes_foreground() {
        // Cell 0 (far Tier 0 at 1500 m, 500 verts) vs Cell 1 (camera-adjacent Tier 2 at 10 m, 500 verts).
        // VB pool = 700 verts -> only one can fit! Foreground Band 0 (Cell 1) MUST win over distant Tier 0!
        let (dir, manifest, assets) = make_world(
            &[500, 500],
            &[
                CellSpec { id: 0, tier: 0, cx: 0, cz: 2, x: 0.0, z: 1500.0, instances: 10, mesh_ids: vec![0] },
                CellSpec { id: 1, tier: 2, cx: 0, cz: 0, x: 0.0, z: 10.0, instances: 10, mesh_ids: vec![1] },
            ],
        );
        let config = SchedulerConfig {
            io_threads: 1,
            ..SchedulerConfig::default()
        };
        let mut sched = WorldScheduler::new(dir.path().to_path_buf(), &manifest, assets, config);
        let mut backend = MockBackend::new(1000, 16, 700);

        // Start near Cell 0 so Cell 0 mounts first.
        settle(
            &mut sched,
            DVec3::new(0.0, 10.0, 1600.0),
            DVec3::UNIT_Z,
            DVec3::ZERO,
            MountBudget::unlimited(),
            &mut backend,
        );
        assert!(backend.resident_cells.contains_key(&0));

        // Jump right onto Cell 1 (z=20) AND force one transient Ok(false) on mount_cell:
        // Cell 0 (distant Tier 0 at 1480 m) must be evicted, Cell 1 must mount, AND total_io_bytes
        // must NOT re-read Cell 1 from disk after the Ok(false)!
        let io_before_cell1 = sched.stats().total_io_bytes;
        backend.fail_next_mount = true;
        settle(
            &mut sched,
            DVec3::new(0.0, 10.0, 20.0),
            DVec3::UNIT_Z,
            DVec3::ZERO,
            MountBudget::unlimited(),
            &mut backend,
        );
        assert!(backend.resident_cells.contains_key(&1), "camera-adjacent Tier 2 must win over distant Tier 0");
        assert!(!backend.resident_cells.contains_key(&0), "distant Tier 0 must evict for foreground cell");
        assert!(sched.stats().mount_retries >= 1);
        // Cell 1 was read from disk AT MOST ONCE (16 KiB mesh + ~800 B cell < 20 KiB, NOT doubled!).
        let cell1_io = sched.stats().total_io_bytes - io_before_cell1;
        assert!(
            cell1_io < 20_000,
            "Ready cell must be retained on Ok(false) without disk re-read, read {cell1_io} bytes"
        );
    }

    #[test]
    fn incremental_preupload_paces_large_cell_across_multiple_frames() {
        // 4 meshes of 1000 verts each (32 KiB each = 128 KiB total) in one cell,
        // paced with a 40 KiB/frame preupload budget -> must take >= 4 preupload calls!
        let (dir, manifest, assets) = make_world(
            &[1000, 1000, 1000, 1000],
            &[CellSpec {
                id: 0,
                tier: 0,
                cx: 0,
                cz: 0,
                x: 0.0,
                z: 0.0,
                instances: 4,
                mesh_ids: vec![0, 1, 2, 3],
            }],
        );
        let config = SchedulerConfig {
            io_threads: 1,
            ..SchedulerConfig::default()
        };
        let mut sched = WorldScheduler::new(dir.path().to_path_buf(), &manifest, assets, config);
        let mut backend = MockBackend::new(1000, 16, 100_000);
        let paced = MountBudget {
            max_cells: 4,
            max_instances: 60_000,
            max_preupload_bytes: 40_000, // ~1 mesh per frame
            max_vt_tails: 64,
        };
        settle(&mut sched, DVec3::ZERO, DVec3::UNIT_Z, DVec3::ZERO, paced, &mut backend);
        assert!(backend.resident_cells.contains_key(&0));
        assert!(
            backend.preupload_calls >= 4,
            "expected >=4 paced preupload ticks, got {}",
            backend.preupload_calls
        );
    }

    #[test]
    fn frustum_forward_bonus_prioritizes_ahead_over_behind() {
        let (dir, manifest, assets) = make_world(
            &[10],
            &[
                CellSpec { id: 10, tier: 2, cx: 0, cz: 1, x: 0.0, z: 250.0, instances: 60, mesh_ids: vec![0] },
                CellSpec { id: 11, tier: 2, cx: 0, cz: -2, x: 0.0, z: -506.0, instances: 60, mesh_ids: vec![0] },
            ],
        );
        let config = SchedulerConfig {
            io_threads: 1,
            max_active_instances: 60,
            ..SchedulerConfig::default()
        }
        .with_radii(16_000.0, 900.0, 380.0);
        let mut sched = WorldScheduler::new(dir.path().to_path_buf(), &manifest, assets, config);
        let mut backend = MockBackend::new(60, 8, 10_000);

        settle(&mut sched, DVec3::ZERO, DVec3::UNIT_Z, DVec3::ZERO, MountBudget::unlimited(), &mut backend);
        assert!(backend.resident_cells.contains_key(&10));
        assert!(!backend.resident_cells.contains_key(&11));
    }

    #[test]
    fn oversized_low_priority_cell_caps_without_partial_upload_or_reread_storm() {
        // Reproduces GTA6 Downtown Street where a distant giant cell exceeds remaining VB pool:
        // Cell 0 (near, 600 verts) fills 60% of a 1000-vert pool; Cell 1 (far, 600 verts across 3 meshes)
        // must NOT partially upload meshes, must NOT re-read from disk after lateral movement,
        // and MUST load & evict Cell 0 once the camera flies directly to Cell 1!
        let (dir, manifest, assets) = make_world(
            &[600, 200, 200, 200],
            &[
                CellSpec { id: 0, tier: 0, cx: 0, cz: 0, x: 0.0, z: 0.0, instances: 10, mesh_ids: vec![0] },
                CellSpec { id: 1, tier: 0, cx: 0, cz: 1, x: 0.0, z: 1200.0, instances: 10, mesh_ids: vec![1, 2, 3] },
            ],
        );
        let config = SchedulerConfig {
            io_threads: 1,
            ..SchedulerConfig::default()
        }
        .with_radii(2_000.0, 650.0, 260.0);
        let mut sched = WorldScheduler::new(dir.path().to_path_buf(), &manifest, assets, config);
        let mut backend = MockBackend::new(1000, 16, 1000);

        settle(
            &mut sched,
            DVec3::new(0.0, 10.0, 20.0),
            DVec3::UNIT_Z,
            DVec3::ZERO,
            MountBudget::unlimited(),
            &mut backend,
        );
        assert!(backend.resident_cells.contains_key(&0));
        assert!(!backend.resident_cells.contains_key(&1));
        assert_eq!(backend.mesh_uploads, 1, "Cell 1 must NOT partially upload any meshes");
        assert_eq!(sched.stats().mount_retries, 0, "whole-cell gate must catch overflow cleanly");

        // Move 150 m laterally (clears pool_capped > 128 m), but Cell 1 is still farther than Cell 0:
        // cached mesh_ids pre-filter in schedule_io must prevent ANY disk re-read of Cell 1!
        let io_before_move = sched.stats().total_io_bytes;
        settle(
            &mut sched,
            DVec3::new(150.0, 10.0, 20.0),
            DVec3::UNIT_Z,
            DVec3::ZERO,
            MountBudget::unlimited(),
            &mut backend,
        );
        assert_eq!(
            sched.stats().total_io_bytes,
            io_before_move,
            "cached geometry check must skip disk I/O for Cell 1 while it still cannot fit"
        );

        // Now fly directly to Cell 1 (z = 1250): Cell 1 becomes Band 0, evicts Cell 0, and mounts!
        settle(
            &mut sched,
            DVec3::new(0.0, 10.0, 1250.0),
            DVec3::UNIT_Z,
            DVec3::ZERO,
            MountBudget::unlimited(),
            &mut backend,
        );
        assert!(
            backend.resident_cells.contains_key(&1),
            "resident={:?} capped={:?} desired={:?} ref_v={} retry={:?} tick={}",
            backend.resident_cells.keys().collect::<Vec<_>>(),
            sched.pool_capped,
            sched.desired,
            sched.referenced_vertices,
            sched.retry_after_tick,
            sched.tick_counter
        );
        assert!(!backend.resident_cells.contains_key(&0));
    }
}
