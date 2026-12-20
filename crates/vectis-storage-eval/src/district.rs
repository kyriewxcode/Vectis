//! V0.2 low-altitude route replay + M17 High-Working-Set District design.
//!
//! Per M17 plan (`artifacts/v03/V0.3开发计划.md`):
//! 1. Reuse the exact V0.2 low-altitude route (`LOW_TRACK`), 2 MiB meshlet page
//!    budget (32 x 64 KiB pages), and 4 new detail pages/frame limit.
//! 2. Add a high-working-set district whose unique detail pages significantly
//!    exceed the 2 MiB budget (8.5 MiB total = 4.25x budget; 36-48 pages visible
//!    per sub-district) so samples cannot 100% cache-hit.
//! 3. Keep collision data 100% CPU-readable throughout GPU geometry streaming
//!    and eviction.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use crate::backends::{
    release_retired_slots, BatchRunOptions, GpuMeshletPage, StorageDataset, StoragePathKind,
    StorageRuntime,
};
use crate::dx12::EvalDx12;
use crate::page::{
    generate_synthetic_meshlet_page, CollisionShapeRecord, CpuCollisionStore, MeshletPageFixture,
    PageLod, PAGE_BYTES,
};
use crate::pool::{AllocationMode, DualPlacedPagePools, PoolHeapKind};
use crate::tracker::{AcceptOutcome, DualFence, LatencyDistribution, RequestTracker};

/// Exact V0.2 low-altitude diagonal route from `crates/vectis-city/src/lib.rs`.
pub const V02_LOW_TRACK: [[f64; 3]; 5] = [
    [128.0, 24.0, 128.0],
    [1920.0, 24.0, 1920.0],
    [128.0, 24.0, 128.0],
    [1920.0, 24.0, 1920.0],
    [128.0, 24.0, 128.0],
];

/// V0.2 low-altitude meshlet page budget: 2 MiB (32 aligned 64 KiB pages).
pub const V02_MESH_BUDGET_BYTES: u64 = 2 << 20;

/// V0.2 real-time per-frame new detail page quota.
pub const V02_DETAIL_PAGES_PER_FRAME: usize = 4;

/// Sample the exact V0.2 low-altitude track for 1-based `tick` out of `ticks`.
pub fn v02_low_camera(tick: u64, ticks: u64) -> [f64; 3] {
    let steps = ticks.saturating_sub(1).max(1);
    let t =
        tick.saturating_sub(1).min(steps) as f64 / steps as f64 * (V02_LOW_TRACK.len() - 1) as f64;
    let i = (t as usize).min(V02_LOW_TRACK.len() - 2);
    let alpha = t - i as f64;
    std::array::from_fn(|k| {
        V02_LOW_TRACK[i][k] + (V02_LOW_TRACK[i + 1][k] - V02_LOW_TRACK[i][k]) * alpha
    })
}

/// One architectural archetype chain (coarse pinned page + multi-page fine chain).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ArchetypeChain {
    pub name: String,
    pub district_index: usize,
    pub coarse_page_id: String,
    pub fine_page_ids: Vec<String>,
}

/// Placed building instance referencing an archetype chain.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DistrictInstance {
    pub entity_id: String,
    pub chunk: [i32; 2],
    pub center: [f64; 3],
    pub half_extents: [f32; 3],
    pub archetype_index: usize,
}

/// M17 High-Working-Set District:
/// - 8 sub-districts straddling the V0.2 diagonal route from (128,128) to (1920,1920)
/// - 24 unique fine-detail architectural archetypes (each 4..6 detail pages = 256..384 KiB)
/// - 8 shared coarse archetypes (1 page each = 512 KiB total pinned coarse budget)
/// - Total unique meshlet pages: 128 detail + 8 coarse = 136 pages (8.5 MiB aligned = 4.25x 2 MiB!)
/// - Visible working set in each sub-district exceeds 2 MiB, guaranteeing steady eviction,
///   re-upload on return legs, and realistic coarse-LOD fallback frames.
pub struct HighWorkingSetDistrict {
    pub world_revision: String,
    pub pages: Vec<MeshletPageFixture>,
    pub archetypes: Vec<ArchetypeChain>,
    pub instances: Vec<DistrictInstance>,
    pub collision_store: CpuCollisionStore,
    pub total_aligned_bytes: u64,
    pub coarse_pinned_bytes: u64,
}

impl HighWorkingSetDistrict {
    pub fn generate() -> Result<Self> {
        let mut pages = Vec::new();
        let mut archetypes = Vec::new();
        let mut instances = Vec::new();
        let mut collision_store = CpuCollisionStore::default();

        // 8 district coarse pages (1 per sub-district, 8 x 64 KiB = 512 KiB pinned).
        let mut coarse_ids = Vec::with_capacity(8);
        for d in 0..8usize {
            let chunk = [d as i32, d as i32];
            let coarse_name = format!("m17_district_{d}_coarse");
            let fixture = generate_synthetic_meshlet_page(
                1000 + d as u64,
                chunk,
                coarse_name.clone(),
                0,
                PageLod::Coarse,
                4, // 16 KiB payload, 64 KiB aligned GPU allocation
            )?;
            coarse_ids.push(fixture.page_id.clone());
            pages.push(fixture);
        }

        // 24 distinct high-detail archetypes (3 per sub-district) along the diagonal.
        // Page counts per archetype cycle [5, 6, 5] => 16 detail pages per sub-district
        // => 128 detail pages total across 8 sub-districts (8.0 MiB detail + 0.5 MiB coarse = 8.5 MiB!).
        let pages_per_slot = [5usize, 6, 5];
        for (d, coarse_id) in coarse_ids.iter().enumerate() {
            let chunk = [d as i32, d as i32];
            let mut chunk_collisions = Vec::new();

            for (slot, &page_count) in pages_per_slot.iter().enumerate() {
                let arch_idx = archetypes.len();
                let arch_name = format!("m17_d{d}_tower_{slot}");
                let mut fine_page_ids = Vec::with_capacity(page_count);
                for p in 0..page_count {
                    // Intermediate pages always carry 16 clusters (64 KiB), matching mesh.rs!
                    // Final page carries 10..15 clusters (40..60 KiB).
                    let clusters = if p + 1 < page_count {
                        16
                    } else {
                        10 + ((d + slot) % 6)
                    };
                    let seed = 10_000 + (arch_idx as u64) * 32 + p as u64;
                    let fixture = generate_synthetic_meshlet_page(
                        seed,
                        chunk,
                        arch_name.clone(),
                        p as u32,
                        PageLod::Fine,
                        clusters,
                    )?;
                    fine_page_ids.push(fixture.page_id.clone());
                    pages.push(fixture);
                }

                archetypes.push(ArchetypeChain {
                    name: arch_name,
                    district_index: d,
                    coarse_page_id: coarse_id.clone(),
                    fine_page_ids,
                });

                // Place 8 instances of each archetype flanking the diagonal avenue in sub-district `d`.
                let base_x = (d as f64) * 256.0 + 32.0 + (slot as f64) * 64.0;
                let base_z = (d as f64) * 256.0 + 32.0 + (slot as f64) * 64.0;
                for rep in 0..8usize {
                    let side = if rep % 2 == 0 { 1.0 } else { -1.0 };
                    let offset = 28.0 + (rep as f64) * 18.0;
                    let cx = (base_x + side * offset).clamp(16.0, 2032.0);
                    let cz = (base_z - side * offset * 0.6).clamp(16.0, 2032.0);
                    let h = 18.0 + ((d * 3 + slot + rep) % 14) as f32;
                    let half = [8.0f32, h, 8.0f32];
                    let entity_id = format!("m17_bldg_d{d}_s{slot}_i{rep}");
                    let center = [cx, f64::from(h), cz];

                    instances.push(DistrictInstance {
                        entity_id: entity_id.clone(),
                        chunk,
                        center,
                        half_extents: half,
                        archetype_index: arch_idx,
                    });
                    chunk_collisions.push(CollisionShapeRecord {
                        entity_id,
                        chunk,
                        center,
                        half_extents: half,
                    });
                }
            }

            collision_store.insert_chunk(chunk, chunk_collisions);
        }

        let total_aligned_bytes = (pages.len() as u64) * (PAGE_BYTES as u64);
        let coarse_pinned_bytes = (coarse_ids.len() as u64) * (PAGE_BYTES as u64);
        ensure!(
            total_aligned_bytes > V02_MESH_BUDGET_BYTES * 4,
            "high working set must significantly exceed 2 MiB budget"
        );

        Ok(Self {
            world_revision: "v03-m17-high-working-set-r1".into(),
            pages,
            archetypes,
            instances,
            collision_store,
            total_aligned_bytes,
            coarse_pinned_bytes,
        })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RouteEvalReport {
    pub path: StoragePathKind,
    pub allocation_mode: AllocationMode,
    pub covered: bool,
    pub gpu_decompression_used: bool,
    pub actual_backend: String,
    pub fallback_reason: Option<String>,
    pub frames: usize,
    pub mesh_budget_bytes: u64,
    pub detail_pages_per_frame_limit: usize,
    pub total_district_working_set_bytes: u64,
    pub page_requests_total: u64,
    pub page_cache_hits: u64,
    pub cache_hit_rate: f64,
    pub page_uploads: u64,
    pub page_evictions: u64,
    pub page_reuploads: u64,
    pub fallback_frames: usize,
    pub fallback_instance_frames: u64,
    pub disk_read_bytes: u64,
    pub uncompressed_bytes: u64,
    pub peak_resident_bytes: u64,
    pub peak_pending_retire_bytes: u64,
    pub final_resident_bytes: u64,
    pub final_pending_retire_bytes: u64,
    pub pool_acquisitions: u64,
    pub pool_reuses: u64,
    pub request_to_drawable_ms: LatencyDistribution,
    pub frame_storage_ms: LatencyDistribution,
    pub collision_queries_verified: usize,
}

/// Replay the exact V0.2 low-altitude route using V0.2's committed-per-page mode.
pub fn evaluate_low_altitude_route(
    dx12: &mut EvalDx12,
    runtime: &mut StorageRuntime,
    dataset: &StorageDataset,
    district: &HighWorkingSetDistrict,
    path: StoragePathKind,
    frames: usize,
    verify_sample_bytes: bool,
) -> Result<RouteEvalReport> {
    evaluate_low_altitude_route_with_mode(
        dx12,
        runtime,
        dataset,
        district,
        path,
        frames,
        verify_sample_bytes,
        AllocationMode::CommittedPerPage,
    )
}

/// Replay the exact V0.2 low-altitude route across `district` under the exact
/// `crates/vectis-rhi-dx12/src/city/mesh.rs` residency rules:
/// - 2 MiB total page budget (32 aligned 64 KiB pages)
/// - 4 new detail pages per frame limit
/// - Pinned coarse pages always resident
/// - Distance-normalized priority selection for fine detail chains
/// - Complete-chain-only swap (incomplete chains fall back to coarse LOD)
/// - Evicted pages held in dual-fence retirement until both storage & graphics fences pass
#[allow(clippy::too_many_arguments)]
pub fn evaluate_low_altitude_route_with_mode(
    dx12: &mut EvalDx12,
    runtime: &mut StorageRuntime,
    dataset: &StorageDataset,
    district: &HighWorkingSetDistrict,
    path: StoragePathKind,
    frames: usize,
    verify_sample_bytes: bool,
    allocation_mode: AllocationMode,
) -> Result<RouteEvalReport> {
    let (covered, actual_backend, fallback_reason) = runtime.is_path_covered(path, dataset);
    let gpu_decompression_used = path == StoragePathKind::CompressedPackGpu
        && covered
        && runtime.probe.gpu_decompression_active;

    if !covered {
        return Ok(RouteEvalReport {
            path,
            allocation_mode,
            covered: false,
            gpu_decompression_used: false,
            actual_backend,
            fallback_reason,
            frames,
            mesh_budget_bytes: V02_MESH_BUDGET_BYTES,
            detail_pages_per_frame_limit: V02_DETAIL_PAGES_PER_FRAME,
            total_district_working_set_bytes: district.total_aligned_bytes,
            page_requests_total: 0,
            page_cache_hits: 0,
            cache_hit_rate: 0.0,
            page_uploads: 0,
            page_evictions: 0,
            page_reuploads: 0,
            fallback_frames: 0,
            fallback_instance_frames: 0,
            disk_read_bytes: 0,
            uncompressed_bytes: 0,
            peak_resident_bytes: 0,
            peak_pending_retire_bytes: 0,
            final_resident_bytes: 0,
            final_pending_retire_bytes: 0,
            pool_acquisitions: 0,
            pool_reuses: 0,
            request_to_drawable_ms: LatencyDistribution::default(),
            frame_storage_ms: LatencyDistribution::default(),
            collision_queries_verified: 0,
        });
    }

    let capacity_pages = (V02_MESH_BUDGET_BYTES / PAGE_BYTES as u64) as usize; // 32 pages
    let heap_kind = match path {
        StoragePathKind::DirectStorageUncompressed | StoragePathKind::CompressedPackGpu => {
            PoolHeapKind::Default
        }
        _ => PoolHeapKind::Upload,
    };
    let mut pools = match allocation_mode {
        AllocationMode::CommittedPerPage => None,
        AllocationMode::PooledPlacedHeap { capacity_slots } => {
            ensure!(
                capacity_slots >= capacity_pages,
                "placed pool capacity ({capacity_slots}) must be >= route budget ({capacity_pages} pages)"
            );
            let mut p = DualPlacedPagePools::new(capacity_slots);
            // Pre-allocate heap + placed resources outside the measured route loop.
            match heap_kind {
                PoolHeapKind::Upload => {
                    let _ = p.upload_pool(&dx12.device)?;
                }
                PoolHeapKind::Default => {
                    let _ = p.default_pool(&dx12.device)?;
                }
            }
            Some(p)
        }
    };

    let mut tracker: RequestTracker<GpuMeshletPage> =
        RequestTracker::new(district.world_revision.clone());
    let mut seen_ever: BTreeSet<String> = BTreeSet::new();
    let mut active_page_ids: BTreeSet<String> = BTreeSet::new();
    let mut page_last_fences: BTreeMap<String, DualFence> = BTreeMap::new();

    let mut page_requests_total = 0u64;
    let mut page_cache_hits = 0u64;
    let mut page_uploads = 0u64;
    let mut page_evictions = 0u64;
    let mut page_reuploads = 0u64;
    let mut fallback_frames = 0usize;
    let mut fallback_instance_frames = 0u64;
    let mut disk_read_bytes = 0u64;
    let mut uncompressed_bytes = 0u64;
    let mut peak_resident_bytes = 0u64;
    let mut request_latencies_ms = Vec::new();
    let mut frame_storage_ms = Vec::with_capacity(frames);
    let mut collision_queries_verified = 0usize;

    let fetch_opts = BatchRunOptions {
        batch_size: V02_DETAIL_PAGES_PER_FRAME,
        cpu_workers: 4,
        allocation_mode,
        verify_bytes_byte_for_byte: false,
        preverify_compressed_before_gpu: false,
        faults: Default::default(),
    };

    // Unique coarse page IDs pinned throughout the route (8 pages = 512 KiB).
    let coarse_pinned: BTreeSet<String> = district
        .archetypes
        .iter()
        .map(|a| a.coarse_page_id.clone())
        .collect();
    ensure!(
        coarse_pinned.len() < capacity_pages,
        "coarse pinned pages exceed 2 MiB budget"
    );

    for frame_idx in 0..frames {
        let frame_start = Instant::now();
        let cam = v02_low_camera((frame_idx + 1) as u64, frames as u64);

        // Verify CPU collision readability independent of GPU page streaming!
        let query_min = [cam[0] - 256.0, 0.0, cam[2] - 256.0];
        let query_max = [cam[0] + 256.0, 80.0, cam[2] + 256.0];
        let nearby_colliders = district.collision_store.query_aabb(query_min, query_max);
        ensure!(
            !nearby_colliders.is_empty(),
            "CPU collision store lost readability at frame {frame_idx}"
        );
        collision_queries_verified += 1;

        // Collect retired resources whose BOTH storage & graphics fences completed.
        release_retired_slots(
            pools.as_mut(),
            tracker.collect_retired(dx12.completed_fences()),
        )?;

        // Score nearby archetypes (matching `mesh.rs`: dist^2 / radius^2 within 450 m view radius).
        let mut near_score: Vec<(u32, u32)> = vec![(u32::MAX, 0); district.archetypes.len()];
        for inst in &district.instances {
            let dx = (inst.center[0] - cam[0]) as f32;
            let dy = (inst.center[1] - cam[1]) as f32;
            let dz = (inst.center[2] - cam[2]) as f32;
            let dist_sq = dx * dx + dy * dy + dz * dz;
            if dist_sq > 450.0 * 450.0 {
                continue;
            }
            let r_sq = (inst.half_extents[0] * inst.half_extents[0]
                + inst.half_extents[1] * inst.half_extents[1]
                + inst.half_extents[2] * inst.half_extents[2])
                .max(1e-6);
            let score = (dist_sq / r_sq).to_bits();
            let entry = &mut near_score[inst.archetype_index];
            entry.0 = entry.0.min(score);
            entry.1 += 1;
        }

        // Build wanted page set within the 2 MiB (32-page) budget:
        // pinned coarse first, then nearest complete fine chains.
        let mut wanted: BTreeSet<String> = coarse_pinned.clone();
        let mut available = capacity_pages - wanted.len();

        let mut ranked: Vec<(u32, usize)> = near_score
            .iter()
            .enumerate()
            .filter_map(|(k, &(score, count))| (count > 0).then_some((score, k)))
            .collect();
        ranked.sort_unstable();

        let mut selected_chains = Vec::new();
        for &(_, arch_idx) in &ranked {
            let chain_len = district.archetypes[arch_idx].fine_page_ids.len();
            if chain_len <= available {
                for pid in &district.archetypes[arch_idx].fine_page_ids {
                    wanted.insert(pid.clone());
                }
                selected_chains.push(arch_idx);
                available -= chain_len;
            }
        }

        // Evict pages no longer wanted; move them into dual-fence retirement.
        let to_evict: Vec<String> = active_page_ids
            .iter()
            .filter(|pid| !wanted.contains(*pid))
            .cloned()
            .collect();
        for pid in to_evict {
            active_page_ids.remove(&pid);
            let fences = page_last_fences
                .remove(&pid)
                .unwrap_or_else(|| dx12.current_submitted());
            if tracker.evict(&pid, fences) {
                page_evictions += 1;
            }
        }
        // Immediately recycle evicted slots whose last-use fences already completed,
        // mirroring `crates/vectis-rhi-dx12/src/city/store.rs:683`.
        release_retired_slots(
            pools.as_mut(),
            tracker.collect_retired(dx12.completed_fences()),
        )?;

        // Determine missing pages to fetch this frame (respecting 4 new detail pages/frame limit
        // and total budget including pending retired bytes).
        let pending_pages = (tracker.retired.pending_bytes() / PAGE_BYTES as u64) as usize;
        let mut missing_reqs = Vec::new();
        let mut detail_quota = V02_DETAIL_PAGES_PER_FRAME;

        // Pinned coarse pages first (unlimited quota on cold start, same as `mesh.rs`).
        for pid in &coarse_pinned {
            page_requests_total += 1;
            if active_page_ids.contains(pid) {
                page_cache_hits += 1;
                continue;
            }
            let fixture = dataset.page(pid)?;
            missing_reqs.push(tracker.submit(fixture.chunk, pid.clone(), 100));
        }

        // Detail pages ordered by proximity priority, capped at 4/frame & 2 MiB budget.
        'detail_fill: for &arch_idx in &selected_chains {
            for pid in &district.archetypes[arch_idx].fine_page_ids {
                page_requests_total += 1;
                if active_page_ids.contains(pid) {
                    page_cache_hits += 1;
                    continue;
                }
                if active_page_ids.len() + pending_pages + missing_reqs.len() >= capacity_pages
                    || detail_quota == 0
                {
                    break 'detail_fill;
                }
                let fixture = dataset.page(pid)?;
                let prio = (100 - arch_idx as i32).max(1);
                missing_reqs.push(tracker.submit(fixture.chunk, pid.clone(), prio));
                detail_quota -= 1;
            }
        }

        if !missing_reqs.is_empty() {
            let req_start = Instant::now();
            let fetched = runtime.fetch_batch_with_pool(
                dx12,
                dataset,
                path,
                &missing_reqs,
                &fetch_opts,
                pools.as_mut(),
            )?;
            dx12.wait_graphics(fetched.fences.graphics, 30_000)?;
            let req_ms = req_start.elapsed().as_secs_f64() * 1000.0;

            disk_read_bytes += fetched.disk_read_bytes;
            uncompressed_bytes += fetched.uncompressed_bytes;

            for (req, res) in fetched.items {
                let page = res.into_ready()?;
                // Optionally spot-check GPU buffer byte-for-byte on first load of each page.
                if verify_sample_bytes && !seen_ever.contains(&req.page_id) {
                    let expected = dataset.page(&req.page_id)?;
                    let readback = dx12.readback_buffer(
                        &page.resource,
                        page.byte_len,
                        Some(page.storage_fence),
                    )?;
                    ensure!(
                        readback.as_slice() == expected.bytes.as_ref(),
                        "route byte mismatch for {} via {:?}",
                        req.page_id,
                        path
                    );
                }

                let aligned = page.aligned_bytes;
                let outcome = tracker.deliver(&req, page, aligned, fetched.fences);
                ensure!(
                    outcome == AcceptOutcome::Accepted,
                    "unexpected discard on route"
                );
                active_page_ids.insert(req.page_id.clone());
                page_last_fences.insert(req.page_id.clone(), fetched.fences);
                page_uploads += 1;
                if !seen_ever.insert(req.page_id.clone()) {
                    page_reuploads += 1;
                }
                request_latencies_ms.push(req_ms);
            }
        } else {
            // Advance graphics queue fence cleanly for the rendered frame.
            let gfx = dx12.graphics_wait_storage_and_signal(0)?;
            for pid in &active_page_ids {
                page_last_fences
                    .entry(pid.clone())
                    .and_modify(|f| f.merge(DualFence::graphics_only(gfx)))
                    .or_insert(DualFence::graphics_only(gfx));
            }
        }

        // Count coarse fallback instances (near archetypes whose fine chain is incomplete).
        let mut frame_fallback_instances = 0u64;
        for (arch_idx, &(_, count)) in near_score.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let complete = district.archetypes[arch_idx]
                .fine_page_ids
                .iter()
                .all(|pid| active_page_ids.contains(pid));
            if !complete {
                frame_fallback_instances += u64::from(count);
            }
        }
        if frame_fallback_instances > 0 {
            fallback_frames += 1;
            fallback_instance_frames += frame_fallback_instances;
        }

        let resident_now = tracker.resident_bytes();
        ensure!(
            resident_now <= V02_MESH_BUDGET_BYTES,
            "meshlet page budget exceeded: {resident_now} > {V02_MESH_BUDGET_BYTES}"
        );
        peak_resident_bytes = peak_resident_bytes.max(resident_now);
        frame_storage_ms.push(frame_start.elapsed().as_secs_f64() * 1000.0);
    }

    // Drain & verify clean zero-leak shutdown via dual fences.
    let end_fences = dx12.current_submitted();
    let _ = tracker.switch_revision("route_shutdown", end_fences);
    dx12.flush_all()?;
    release_retired_slots(
        pools.as_mut(),
        tracker.collect_retired(dx12.completed_fences()),
    )?;

    let (pool_acquisitions, pool_reuses) = pools
        .as_ref()
        .and_then(|p| p.stats(heap_kind))
        .map_or((0, 0), |s| (s.total_acquisitions, s.total_reuses));

    let cache_hit_rate = if page_requests_total > 0 {
        page_cache_hits as f64 / page_requests_total as f64
    } else {
        0.0
    };

    Ok(RouteEvalReport {
        path,
        allocation_mode,
        covered: true,
        gpu_decompression_used,
        actual_backend,
        fallback_reason: None,
        frames,
        mesh_budget_bytes: V02_MESH_BUDGET_BYTES,
        detail_pages_per_frame_limit: V02_DETAIL_PAGES_PER_FRAME,
        total_district_working_set_bytes: district.total_aligned_bytes,
        page_requests_total,
        page_cache_hits,
        cache_hit_rate,
        page_uploads,
        page_evictions,
        page_reuploads,
        fallback_frames,
        fallback_instance_frames,
        disk_read_bytes,
        uncompressed_bytes,
        peak_resident_bytes,
        peak_pending_retire_bytes: tracker.retired.peak_pending_bytes(),
        final_resident_bytes: tracker.resident_bytes(),
        final_pending_retire_bytes: tracker.retired.pending_bytes(),
        pool_acquisitions,
        pool_reuses,
        request_to_drawable_ms: LatencyDistribution::from_ms(request_latencies_ms),
        frame_storage_ms: LatencyDistribution::from_ms(frame_storage_ms),
        collision_queries_verified,
    })
}
