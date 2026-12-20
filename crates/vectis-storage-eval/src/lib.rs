//! Vectis V0.3 M17 — Hardware Streaming & DirectStorage 1.4.0 Evaluation Crate.
//!
//! Evaluates five geometry/meshlet page IO backends over one identical page set:
//! 1. Loose `.vpage` scatter files (V0.2 baseline)
//! 2. Plain uncompressed `VMPK` packed archive (CPU positioned read + upload)
//! 3. DirectStorage hardware read of the uncompressed `VMPK` archive
//! 4. Compressed `VMPK` archive (GDeflate) with CPU decompression
//! 5. Same compressed `VMPK` archive (GDeflate) with DirectStorage GPU decompression
//!
//! While prioritizing meshlet geometry pages for GPU streaming evaluation,
//! collision data remains CPU-readable (`page::CpuCollisionStore`).

pub mod backends;
pub mod district;
pub mod dstorage;
pub mod dx12;
pub mod pack;
pub mod page;
pub mod pool;
pub mod provider;
pub mod renderer_bridge;
pub mod tracker;

pub use backends::{
    release_retired_slots, BatchRunOptions, FetchItem, GpuMeshletPage, PathBenchmarkReport,
    StorageDataset, StoragePathKind, StorageRuntime,
};
pub use district::{
    evaluate_low_altitude_route, evaluate_low_altitude_route_with_mode, v02_low_camera,
    HighWorkingSetDistrict, RouteEvalReport, V02_DETAIL_PAGES_PER_FRAME, V02_LOW_TRACK,
    V02_MESH_BUDGET_BYTES,
};
pub use dstorage::{
    lock_dstorage_runtime, probe_directstorage, DirectStorageProbeReport, GDeflateCodec,
    ProbeConfig,
};
pub use dx12::{AdapterPreference, AdapterSummary, EvalDx12, GpuQueueGate};
pub use pack::{MeshletPack, PackCompression, PackPageEntry, PackToc};
pub use page::{
    generate_synthetic_meshlet_page, load_vpage_directory, sha256_hex, validate_meshlet_page,
    CollisionShapeRecord, CpuCollisionStore, MeshletPageFixture, PageLod, ValidatedPage,
    CLUSTER_BYTES, PAGE_BYTES,
};
pub use pool::{
    AllocationMode, DualPlacedPagePools, PlacedPagePool, PlacedSlotLease, PoolHeapKind, PoolStats,
};
pub use provider::{
    LoadedMeshPage, MeshPageBatch, MeshPageProvider, MeshPageRequest, ProviderCapability,
    ProviderConfig, VectisMeshPageProvider, VmpkBuildSummary, VmpkPackBuilder,
};
pub use renderer_bridge::{
    default_v02_arcade_build_dir, run_live_renderer_five_way_evaluation, BridgeStats,
    ChannelParityMetrics, FullRendererParitySuite, ProviderMeshPageSource,
    RendererPathParityReport, RendererRoutePathReport,
};
pub use tracker::{
    AcceptOutcome, DualFence, DualFenceRetirement, FaultInjection, LatencyDistribution,
    PageRequestId, RequestTracker, TrackerCounters,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::corrupt_file_byte;
    use std::path::Path;
    use std::time::{Duration, Instant};
    use tempfile::tempdir;

    fn sample_pages(count: usize) -> Vec<MeshletPageFixture> {
        (0..count)
            .map(|i| {
                let clusters = if i % 4 == 0 { 12 } else { 16 };
                generate_synthetic_meshlet_page(
                    42 + i as u64,
                    [(i % 8) as i32, (i / 8) as i32],
                    format!("eval_arch_{:02}", i / 2),
                    (i % 2) as u32,
                    if i < 2 {
                        PageLod::Coarse
                    } else {
                        PageLod::Fine
                    },
                    clusters,
                )
                .unwrap()
            })
            .collect()
    }

    #[test]
    fn vms1_page_validation_and_cpu_collision_separation() {
        let fixture =
            generate_synthetic_meshlet_page(777, [2, 3], "facade_test", 0, PageLod::Fine, 8)
                .unwrap();
        let valid = validate_meshlet_page(Some(&fixture.sha256), &fixture.bytes).unwrap();
        assert_eq!(valid.clusters, 8);
        assert_eq!(valid.byte_len, 8 * CLUSTER_BYTES);

        // Corrupt a byte inside vertex data -> SHA-256 mismatch caught.
        let mut bad_sha = fixture.bytes.to_vec();
        bad_sha[64] ^= 0x55;
        assert!(validate_meshlet_page(Some(&fixture.sha256), &bad_sha).is_err());

        // Corrupt VMS1 magic -> caught even without expected SHA-256.
        let mut bad_magic = fixture.bytes.to_vec();
        bad_magic[4095] = b'X';
        assert!(validate_meshlet_page(None, &bad_magic).is_err());

        // Corrupt triangle local vertex index out of bounds -> caught.
        let mut bad_tri = fixture.bytes.to_vec();
        bad_tri[32 + 36 * 64] = 250;
        assert!(validate_meshlet_page(None, &bad_tri).is_err());

        // Collision sidecar stays CPU-readable completely independent of GPU geometry pages.
        let mut collision = CpuCollisionStore::default();
        collision.insert_chunk(
            [2, 3],
            vec![CollisionShapeRecord {
                entity_id: "bldg_2_3_a".into(),
                chunk: [2, 3],
                center: [550.0, 12.0, 810.0],
                half_extents: [8.0, 12.0, 8.0],
            }],
        );
        let hits = collision.query_aabb([540.0, 0.0, 800.0], [560.0, 30.0, 820.0]);
        assert_eq!(hits, vec!["bldg_2_3_a"]);
    }

    #[test]
    fn tracker_stale_revision_stale_generation_cancel_and_dual_fence() {
        let mut tracker: RequestTracker<&'static str> = RequestTracker::new("rev-1");

        // Submit gen 1 and gen 2 for the same page (simulating reload/reprioritization).
        let (r1, _t1) = tracker.submit([0, 0], "p0", 1);
        let (r2, _t2) = tracker.submit([0, 0], "p0", 10);
        let (r3, _t3) = tracker.submit([0, 1], "p1", 5);
        assert!(tracker.cancel(r3.generation).is_some());

        // Out-of-order delivery: newer gen 2 arrives BEFORE older gen 1.
        assert_eq!(
            tracker.deliver(&r2, "p0_v2", 65536, DualFence::new(2, 4)),
            AcceptOutcome::Accepted
        );
        assert_eq!(
            tracker.deliver(&r1, "p0_v1_stale", 65536, DualFence::new(1, 3)),
            AcceptOutcome::DiscardedStaleGeneration
        );
        // Cancelled r3 completes late -> discarded & retired safely.
        assert_eq!(
            tracker.deliver(&r3, "p1_cancelled", 65536, DualFence::new(3, 5)),
            AcceptOutcome::DiscardedCancelled
        );
        assert_eq!(tracker.resident_get("p0"), Some((r2.generation, &"p0_v2")));
        assert!(tracker.resident_get("p1").is_none());

        // Switch revision: rev-1 resident resource retires, any in-flight rev-1 result is stale.
        let (r4_old_rev, _) = tracker.submit([1, 0], "p2", 2);
        let (mask, _val) = tracker.switch_revision("rev-2", DualFence::new(10, 20));
        assert_eq!(mask, PageRequestId::REVISION_TAG_MASK);
        assert_eq!(
            tracker.deliver(&r4_old_rev, "p2_old_rev", 65536, DualFence::new(11, 21)),
            AcceptOutcome::DiscardedStaleRevision
        );
        assert_eq!(tracker.resident_len(), 0);
        assert_eq!(tracker.retired.pending_count(), 4);

        // Dual-fence check: storage complete alone must NOT free resources waiting on graphics!
        assert!(tracker.collect_retired(DualFence::new(100, 2)).is_empty());
        // Graphics complete alone must NOT free resources waiting on storage!
        assert!(tracker.collect_retired(DualFence::new(0, 100)).is_empty());
        // Partial progress frees only items whose BOTH fences are reached.
        let partial = tracker.collect_retired(DualFence::new(3, 5));
        assert_eq!(partial.len(), 2);
        assert!(partial.contains(&"p0_v1_stale"));
        assert!(partial.contains(&"p1_cancelled"));
        assert_eq!(tracker.retired.pending_count(), 2);

        // Full completion frees the remaining retired resources.
        let rest = tracker.collect_retired(DualFence::new(11, 21));
        assert_eq!(rest.len(), 2);
        assert_eq!(tracker.retired.pending_bytes(), 0);
        assert_eq!(tracker.retired.reclaimed_bytes(), 4 * 65536);
        assert_eq!(tracker.counters.discarded_stale_generation, 1);
        assert_eq!(tracker.counters.discarded_cancelled, 1);
        assert_eq!(tracker.counters.discarded_stale_revision, 1);
    }

    #[test]
    fn probe_hardware_warp_and_honest_missing_dll_fallback() {
        let _guard = lock_dstorage_runtime();

        // 1. Hardware adapter probe (e.g. RTX 5080).
        let dx12_hw = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let hw_probe = probe_directstorage(&dx12_hw, &ProbeConfig::default());
        assert!(!hw_probe.is_software_adapter);
        if hw_probe.dll_loaded {
            assert!(hw_probe.factory_ready && hw_probe.file_queue_ready);
            // If GPU decompression isn't active, fallback_reason MUST explain why.
            if !hw_probe.gpu_decompression_active {
                assert!(hw_probe.fallback_reason.is_some());
            } else {
                assert!(hw_probe.gdeflate_gpu_optimized || hw_probe.gdeflate_gpu_fallback_shader);
                assert!(!hw_probe.gdeflate_cpu_fallback);
            }
        } else {
            assert!(!hw_probe.gpu_decompression_active);
            assert!(hw_probe.fallback_reason.is_some());
        }

        // 2. Honest missing-DLL probe: MUST report uncovered with explicit fallback reason.
        let missing_cfg = ProbeConfig {
            extra_search_dirs: vec![],
            disable_default_search: true,
            force_disable_reason: None,
        };
        let missing_probe = probe_directstorage(&dx12_hw, &missing_cfg);
        assert!(!missing_probe.dll_loaded);
        assert!(!missing_probe.gpu_decompression_active);
        assert!(missing_probe
            .fallback_reason
            .as_deref()
            .is_some_and(|r| r.contains("dstorage.dll")));

        // Verify CompressedPackGpu never fakes GPU decompression when DirectStorage is disabled.
        let tmp = tempdir().unwrap();
        let pages = sample_pages(4);
        let dataset =
            StorageDataset::build(tmp.path(), "rev-fallback", pages, &missing_cfg).unwrap();
        assert_eq!(dataset.compression_kind, PackCompression::DeflateFallback);
        let mut dx12_hw = dx12_hw;
        let mut rt = StorageRuntime::open(&dx12_hw, &dataset, missing_cfg).unwrap();
        let ids: Vec<String> = dataset.pages.iter().map(|p| p.page_id.clone()).collect();
        let gpu_report = rt
            .run_fixed_order_benchmark(
                &mut dx12_hw,
                &dataset,
                StoragePathKind::CompressedPackGpu,
                &ids,
                &BatchRunOptions::default(),
            )
            .unwrap();
        assert!(!gpu_report.covered);
        assert!(!gpu_report.gpu_decompression_used);
        assert!(gpu_report.fallback_reason.is_some());

        // 3. WARP software adapter probe: MUST NOT claim hardware GPU decompression.
        let dx12_warp = EvalDx12::new(&AdapterPreference::Warp).unwrap();
        let warp_probe = probe_directstorage(&dx12_warp, &ProbeConfig::default());
        assert!(warp_probe.is_software_adapter);
        assert!(!warp_probe.gpu_decompression_active);
        assert!(warp_probe.fallback_reason.is_some());
    }

    #[test]
    fn five_way_fixed_order_byte_verification_and_throughput() {
        let _guard = lock_dstorage_runtime();
        let tmp = tempdir().unwrap();
        let pages = sample_pages(16);
        let probe_cfg = ProbeConfig::default();
        let dataset = StorageDataset::build(tmp.path(), "rev-5way", pages, &probe_cfg).unwrap();
        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let mut rt = StorageRuntime::open(&dx12, &dataset, probe_cfg).unwrap();
        let ordered_ids: Vec<String> = dataset.pages.iter().map(|p| p.page_id.clone()).collect();

        let opts = BatchRunOptions {
            batch_size: 4,
            cpu_workers: 4,
            allocation_mode: AllocationMode::CommittedPerPage,
            verify_bytes_byte_for_byte: true,
            preverify_compressed_before_gpu: false,
            faults: FaultInjection::default(),
        };

        let mut reports = Vec::new();
        for path in StoragePathKind::ALL {
            let report = rt
                .run_fixed_order_benchmark(&mut dx12, &dataset, path, &ordered_ids, &opts)
                .unwrap();
            assert!(
                report.errors.is_empty(),
                "errors on {:?}: {:?}",
                path,
                report.errors
            );
            if report.covered {
                assert_eq!(report.requests_accepted, ordered_ids.len());
                assert_eq!(report.bytes_verified_count, ordered_ids.len());
                assert_eq!(report.final_resident_bytes, 0);
                assert_eq!(report.final_pending_retire_bytes, 0);
                assert!(report.throughput_mib_s > 0.0);
                assert!(report.request_to_drawable_ms.p99_ms > 0.0);
            } else {
                assert!(report.fallback_reason.is_some());
            }
            reports.push(report);
        }

        // Paths 1, 2, 4 must ALWAYS be covered.
        assert!(reports[0].covered && reports[1].covered && reports[3].covered);
        // When DirectStorage is installed on this RTX 5080, Paths 3 & 5 must also be covered
        // with genuine GDeflate GPU decompression and smaller disk reads than uncompressed!
        if rt.probe.dll_loaded {
            assert!(
                reports[2].covered,
                "DirectStorageUncompressed should be covered"
            );
            if rt.probe.gpu_decompression_active {
                assert!(reports[4].covered && reports[4].gpu_decompression_used);
                assert_eq!(reports[3].disk_read_bytes, reports[4].disk_read_bytes);
                assert!(
                    reports[4].disk_read_bytes < reports[2].disk_read_bytes,
                    "GDeflate pack should read fewer bytes than uncompressed pack"
                );
            }
        }
    }

    #[test]
    fn real_v02_arcade_vpages_five_way_byte_roundtrip() {
        let _guard = lock_dstorage_runtime();
        let v02_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../artifacts/v02/120fps/bench/arcade-base-high-1080-cold/build/shared/meshlets",
        );
        let pages = if v02_dir.is_dir() {
            load_vpage_directory(&v02_dir).unwrap()
        } else {
            sample_pages(12)
        };
        assert!(!pages.is_empty());

        let tmp = tempdir().unwrap();
        let probe_cfg = ProbeConfig::default();
        let dataset =
            StorageDataset::build(tmp.path(), "v02-arcade-real", pages, &probe_cfg).unwrap();
        assert!(
            dataset.compression_ratio() > 1.5,
            "expected meaningful compression ratio on VMS1 meshlets, got {:.2}x",
            dataset.compression_ratio()
        );

        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let mut rt = StorageRuntime::open(&dx12, &dataset, probe_cfg).unwrap();
        let ids: Vec<String> = dataset.pages.iter().map(|p| p.page_id.clone()).collect();
        let opts = BatchRunOptions {
            batch_size: 8,
            cpu_workers: 4,
            allocation_mode: AllocationMode::CommittedPerPage,
            verify_bytes_byte_for_byte: true,
            preverify_compressed_before_gpu: false,
            faults: FaultInjection::default(),
        };

        for path in StoragePathKind::ALL {
            let report = rt
                .run_fixed_order_benchmark(&mut dx12, &dataset, path, &ids, &opts)
                .unwrap();
            assert!(
                report.errors.is_empty(),
                "{path:?} errors: {:?}",
                report.errors
            );
            if report.covered {
                assert_eq!(report.bytes_verified_count, ids.len());
                assert_eq!(report.final_resident_bytes, 0);
            }
        }
    }

    #[test]
    fn hardware_dual_fence_retirement_under_held_graphics_queue() {
        let _guard = lock_dstorage_runtime();
        let tmp = tempdir().unwrap();
        let pages = sample_pages(4);
        let probe_cfg = ProbeConfig::default();
        let dataset = StorageDataset::build(tmp.path(), "rev-hold", pages, &probe_cfg).unwrap();
        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let mut rt = StorageRuntime::open(&dx12, &dataset, probe_cfg).unwrap();

        let path = if rt.probe.file_queue_ready {
            StoragePathKind::DirectStorageUncompressed
        } else {
            StoragePathKind::PlainPackCpu
        };

        let mut tracker: RequestTracker<GpuMeshletPage> = RequestTracker::new("rev-hold");
        let reqs: Vec<_> = dataset
            .pages
            .iter()
            .map(|p| tracker.submit(p.chunk, p.page_id.clone(), 1))
            .collect();

        // Hold the graphics queue BEFORE submitting the batch so storage fence
        // finishes while graphics fence remains blocked!
        let gate = dx12.hold_graphics_queue().unwrap();
        let fetched = rt
            .fetch_batch(
                &mut dx12,
                &dataset,
                path,
                &reqs,
                &BatchRunOptions::default(),
            )
            .unwrap();

        // Storage fence has already completed, but graphics fence MUST NOT have completed yet.
        let mid = dx12.completed_fences();
        assert!(mid.storage >= fetched.fences.storage);
        assert!(
            mid.graphics < fetched.fences.graphics,
            "graphics fence completed while queue gate was still held!"
        );

        let mut total_bytes = 0u64;
        for (req, res) in fetched.items {
            let page = res.into_ready().unwrap();
            total_bytes += page.aligned_bytes;
            assert_eq!(
                tracker.deliver(&req, page, PAGE_BYTES as u64, fetched.fences),
                AcceptOutcome::Accepted
            );
        }

        // Evict every page while the graphics queue is STILL held.
        for p in &dataset.pages {
            assert!(tracker.evict(&p.page_id, fetched.fences));
        }
        assert!(
            tracker.collect_retired(dx12.completed_fences()).is_empty(),
            "retired GPU pages were prematurely freed while graphics fence was held!"
        );
        assert_eq!(tracker.retired.pending_bytes(), total_bytes);

        // Release graphics queue gate -> wait -> all bytes reclaimed cleanly.
        gate.release().unwrap();
        dx12.flush_all().unwrap();
        let freed = tracker.collect_retired(dx12.completed_fences());
        assert_eq!(freed.len(), dataset.pages.len());
        assert_eq!(tracker.retired.pending_bytes(), 0);
        assert_eq!(tracker.retired.reclaimed_bytes(), total_bytes);
    }

    #[test]
    fn fault_injection_corrupted_page_payload_rejected_across_all_paths() {
        let _guard = lock_dstorage_runtime();
        let tmp = tempdir().unwrap();
        let pages = sample_pages(4);
        let probe_cfg = ProbeConfig::default();
        let dataset = StorageDataset::build(tmp.path(), "rev-corrupt", pages, &probe_cfg).unwrap();
        let victim_id = dataset.pages[1].page_id.clone();

        // Corrupt the EXACT same victim page in all 3 on-disk representations:
        // (1) loose file, (2) uncompressed VMPK pack, (3) compressed VMPK pack.
        let loose_victim = &dataset.loose_paths[&victim_id];
        corrupt_file_byte(loose_victim, 128, 0xFF).unwrap();
        let raw_entry = dataset.uncompressed_pack.entry(&victim_id).unwrap();
        corrupt_file_byte(
            &dataset.uncompressed_pack.path,
            raw_entry.offset + 128,
            0xFF,
        )
        .unwrap();
        let comp_entry = dataset.compressed_pack.entry(&victim_id).unwrap();
        let corrupt_comp_off = comp_entry.offset + u64::from(comp_entry.stored_size / 2);
        corrupt_file_byte(&dataset.compressed_pack.path, corrupt_comp_off, 0xFF).unwrap();

        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let mut rt = StorageRuntime::open(&dx12, &dataset, probe_cfg).unwrap();
        let ids: Vec<String> = dataset.pages.iter().map(|p| p.page_id.clone()).collect();

        // Enable preverify_compressed_before_gpu + byte verification so corruption is caught
        // deterministically on ALL 5 paths with ZERO risk of GPU TDR!
        let opts = BatchRunOptions {
            batch_size: 4,
            cpu_workers: 2,
            allocation_mode: AllocationMode::CommittedPerPage,
            verify_bytes_byte_for_byte: true,
            preverify_compressed_before_gpu: true,
            faults: FaultInjection::default(),
        };

        for path in StoragePathKind::ALL {
            let report = rt
                .run_fixed_order_benchmark(&mut dx12, &dataset, path, &ids, &opts)
                .unwrap();
            if !report.covered {
                continue;
            }
            assert_eq!(
                report.requests_failed, 1,
                "expected exactly 1 corrupted page rejected on {path:?}, got {} (errors={:?})",
                report.requests_failed, report.errors
            );
            assert_eq!(
                report.requests_accepted,
                ids.len() - 1,
                "healthy sibling pages should still succeed on {path:?}"
            );
            assert_eq!(report.final_resident_bytes, 0);
            assert_eq!(report.final_pending_retire_bytes, 0);
        }
    }

    #[test]
    fn fault_injection_cancellation_out_of_order_and_queue_delay() {
        let _guard = lock_dstorage_runtime();
        let tmp = tempdir().unwrap();
        let pages = sample_pages(8);
        let probe_cfg = ProbeConfig::default();
        let dataset = StorageDataset::build(tmp.path(), "rev-faults", pages, &probe_cfg).unwrap();
        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let mut rt = StorageRuntime::open(&dx12, &dataset, probe_cfg).unwrap();
        let ids: Vec<String> = dataset.pages.iter().map(|p| p.page_id.clone()).collect();

        let mut faults = FaultInjection {
            reverse_completion_order: true,
            storage_queue_delay: Duration::from_millis(8),
            ..Default::default()
        };
        faults.cancel_pages.insert(ids[2].clone());
        faults.cancel_pages.insert(ids[5].clone());
        faults
            .per_page_delay
            .insert(ids[0].clone(), Duration::from_millis(5));

        let opts = BatchRunOptions {
            batch_size: 4,
            cpu_workers: 4,
            allocation_mode: AllocationMode::CommittedPerPage,
            verify_bytes_byte_for_byte: false,
            preverify_compressed_before_gpu: false,
            faults,
        };

        for path in StoragePathKind::ALL {
            let t0 = Instant::now();
            let report = rt
                .run_fixed_order_benchmark(&mut dx12, &dataset, path, &ids, &opts)
                .unwrap();
            if !report.covered {
                continue;
            }
            // Two batches * 8 ms injected storage delay >= 15 ms wall time.
            assert!(
                t0.elapsed() >= Duration::from_millis(14),
                "injected storage queue delay did not apply on {path:?}"
            );
            assert_eq!(
                report.tracker_counters.cancelled_requests, 2,
                "{path:?} counters={:?} errors={:?}",
                report.tracker_counters, report.errors
            );
            assert_eq!(
                report.tracker_counters.discarded_cancelled, 2,
                "{path:?} counters={:?} errors={:?}",
                report.tracker_counters, report.errors
            );
            assert_eq!(report.requests_accepted, ids.len() - 2);
            assert_eq!(report.final_resident_bytes, 0);
            assert_eq!(report.final_pending_retire_bytes, 0);
        }
    }

    #[test]
    fn high_working_set_district_low_altitude_route_exceeds_budget() {
        let _guard = lock_dstorage_runtime();
        let district = HighWorkingSetDistrict::generate().unwrap();
        assert!(district.total_aligned_bytes >= 8 << 20);
        assert!(district.collision_store.total_shapes() >= 192);

        let tmp = tempdir().unwrap();
        let probe_cfg = ProbeConfig::default();
        let dataset = StorageDataset::build(
            tmp.path(),
            district.world_revision.clone(),
            district.pages.clone(),
            &probe_cfg,
        )
        .unwrap();

        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let mut rt = StorageRuntime::open(&dx12, &dataset, probe_cfg).unwrap();

        let frames = 65usize;
        for path in StoragePathKind::ALL {
            let report = evaluate_low_altitude_route(
                &mut dx12,
                &mut rt,
                &dataset,
                &district,
                path,
                frames,
                // Byte-verify on DirectStorage GPU path to confirm real GPU decompressed pages along the route!
                path == StoragePathKind::CompressedPackGpu,
            )
            .unwrap();
            if !report.covered {
                assert!(report.fallback_reason.is_some());
                continue;
            }
            assert!(
                report.peak_resident_bytes <= V02_MESH_BUDGET_BYTES,
                "budget exceeded on {path:?}"
            );
            assert!(
                report.cache_hit_rate < 0.99,
                "working set must not 100% cache hit on {path:?}, got {:.4}",
                report.cache_hit_rate
            );
            assert!(report.page_evictions > 0, "expected evictions on {path:?}");
            assert!(report.page_reuploads > 0, "expected reuploads on {path:?}");
            assert!(
                report.fallback_frames > 0,
                "expected coarse fallback frames under 4-pages/frame quota on {path:?}"
            );
            assert_eq!(report.collision_queries_verified, frames);
            assert_eq!(report.final_resident_bytes, 0);
            assert_eq!(report.final_pending_retire_bytes, 0);
        }
    }

    #[test]
    fn hardware_placed_pool_dual_fence_no_early_slot_reuse() {
        let _guard = lock_dstorage_runtime();
        let tmp = tempdir().unwrap();
        let pages = sample_pages(8);
        let probe_cfg = ProbeConfig::default();
        let dataset =
            StorageDataset::build(tmp.path(), "rev-pool-hold", pages, &probe_cfg).unwrap();
        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let mut rt = StorageRuntime::open(&dx12, &dataset, probe_cfg).unwrap();

        let (path, heap_kind) = if rt.probe.file_queue_ready {
            (
                StoragePathKind::DirectStorageUncompressed,
                PoolHeapKind::Default,
            )
        } else {
            (StoragePathKind::PlainPackCpu, PoolHeapKind::Upload)
        };

        // 4-slot placed heap (256 KiB): completely filled by the first 4 pages.
        let mut pools = DualPlacedPagePools::new(4);
        let mut tracker: RequestTracker<GpuMeshletPage> = RequestTracker::new("rev-pool-hold");
        let first_batch: Vec<_> = dataset.pages[0..4]
            .iter()
            .map(|p| tracker.submit(p.chunk, p.page_id.clone(), 1))
            .collect();

        // Hold graphics queue so storage completes while graphics remains blocked!
        let gate = dx12.hold_graphics_queue().unwrap();
        let fetched = rt
            .fetch_batch_with_pool(
                &mut dx12,
                &dataset,
                path,
                &first_batch,
                &BatchRunOptions {
                    allocation_mode: AllocationMode::PooledPlacedHeap { capacity_slots: 4 },
                    ..Default::default()
                },
                Some(&mut pools),
            )
            .unwrap();

        assert_eq!(pools.free_slots(heap_kind), 0);
        for (req, item) in fetched.items {
            let page = item.into_ready().unwrap();
            assert!(page.slot.is_some());
            assert_eq!(
                tracker.deliver(&req, page, PAGE_BYTES as u64, fetched.fences),
                AcceptOutcome::Accepted
            );
        }

        // Evict all 4 pages while graphics fence is STILL held -> slots MUST NOT be reusable!
        for p in &dataset.pages[0..4] {
            assert!(tracker.evict(&p.page_id, fetched.fences));
        }
        let freed_early = tracker.collect_retired(dx12.completed_fences());
        assert!(
            freed_early.is_empty(),
            "placed slots freed prematurely while graphics fence was held!"
        );
        assert_eq!(pools.free_slots(heap_kind), 0);
        assert_eq!(tracker.retired.pending_bytes(), 4 * PAGE_BYTES as u64);

        // Attempting to acquire a 5th slot right now MUST fail (zero premature reuse).
        let second_batch: Vec<_> = dataset.pages[4..8]
            .iter()
            .map(|p| tracker.submit(p.chunk, p.page_id.clone(), 2))
            .collect();
        assert!(
            rt.fetch_batch_with_pool(
                &mut dx12,
                &dataset,
                path,
                &second_batch,
                &BatchRunOptions {
                    allocation_mode: AllocationMode::PooledPlacedHeap { capacity_slots: 4 },
                    ..Default::default()
                },
                Some(&mut pools),
            )
            .is_err(),
            "pool allowed acquiring a slot still pinned by an in-flight graphics fence!"
        );

        // Release graphics fence -> drain -> all 4 slots recycle -> second batch succeeds & matches byte-for-byte!
        gate.release().unwrap();
        dx12.flush_all().unwrap();
        release_retired_slots(
            Some(&mut pools),
            tracker.collect_retired(dx12.completed_fences()),
        )
        .unwrap();
        assert_eq!(pools.free_slots(heap_kind), 4);
        assert_eq!(tracker.retired.pending_bytes(), 0);

        let fetched2 = rt
            .fetch_batch_with_pool(
                &mut dx12,
                &dataset,
                path,
                &second_batch,
                &BatchRunOptions {
                    allocation_mode: AllocationMode::PooledPlacedHeap { capacity_slots: 4 },
                    ..Default::default()
                },
                Some(&mut pools),
            )
            .unwrap();
        dx12.wait_graphics(fetched2.fences.graphics, 30_000)
            .unwrap();
        for (req, item) in fetched2.items {
            let page = item.into_ready().unwrap();
            let readback = dx12
                .readback_buffer(&page.resource, page.byte_len, Some(page.storage_fence))
                .unwrap();
            assert_eq!(
                readback.as_slice(),
                dataset.page(&req.page_id).unwrap().bytes.as_ref()
            );
            tracker
                .retired
                .enqueue(fetched2.fences, page.aligned_bytes, page);
        }
        dx12.flush_all().unwrap();
        release_retired_slots(
            Some(&mut pools),
            tracker.collect_retired(dx12.completed_fences()),
        )
        .unwrap();
        let stats = pools.stats(heap_kind).unwrap();
        assert_eq!(stats.in_use_slots, 0);
        assert_eq!(stats.total_acquisitions, 8);
        assert_eq!(stats.total_reuses, 4);
    }

    #[test]
    fn five_way_pooled_2mib_placed_heap_byte_verification() {
        let _guard = lock_dstorage_runtime();
        let tmp = tempdir().unwrap();
        // 48 pages (3.0 MiB) > 2 MiB (32-slot) placed heap => exercises real slot wrap-around!
        let pages = sample_pages(48);
        let probe_cfg = ProbeConfig::default();
        let dataset =
            StorageDataset::build(tmp.path(), "rev-pooled-5way", pages, &probe_cfg).unwrap();
        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();
        let mut rt = StorageRuntime::open(&dx12, &dataset, probe_cfg).unwrap();
        let ordered_ids: Vec<String> = dataset.pages.iter().map(|p| p.page_id.clone()).collect();

        let opts = BatchRunOptions {
            batch_size: 8,
            cpu_workers: 4,
            allocation_mode: AllocationMode::POOLED_2MIB,
            verify_bytes_byte_for_byte: true,
            preverify_compressed_before_gpu: false,
            faults: FaultInjection::default(),
        };

        for path in StoragePathKind::ALL {
            let report = rt
                .run_fixed_order_benchmark(&mut dx12, &dataset, path, &ordered_ids, &opts)
                .unwrap();
            assert!(
                report.errors.is_empty(),
                "{path:?} errors: {:?}",
                report.errors
            );
            if !report.covered {
                continue;
            }
            assert_eq!(report.allocation_mode, AllocationMode::POOLED_2MIB);
            assert_eq!(report.bytes_verified_count, ordered_ids.len());
            assert_eq!(report.pool_acquisitions, ordered_ids.len() as u64);
            assert!(
                report.pool_reuses >= 16,
                "expected at least 16 slot reuses wrapping 48 pages through 32-slot 2 MiB heap on {path:?}, got {}",
                report.pool_reuses
            );
            assert_eq!(report.final_resident_bytes, 0);
            assert_eq!(report.final_pending_retire_bytes, 0);
        }
    }

    #[test]
    fn mesh_page_provider_and_vmpk_builder_v02_parity() {
        let _guard = lock_dstorage_runtime();
        let tmp = tempdir().unwrap();
        let v02_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../artifacts/v02/120fps/bench/arcade-base-high-1080-cold/build/shared/meshlets",
        );
        let loose_dir = if v02_dir.is_dir() {
            v02_dir
        } else {
            let synth = tmp.path().join("synth_meshlets");
            crate::pack::write_loose_pages(&synth, &sample_pages(8)).unwrap();
            synth
        };

        let packs_dir = tmp.path().join("packs");
        let summary =
            VmpkPackBuilder::from_meshlets_dir(&loose_dir, &packs_dir, "v02-provider-test")
                .build()
                .unwrap();
        assert!(summary.page_count >= 8);
        assert!(summary.compression_ratio > 1.5);

        let expected_pages = load_vpage_directory(&loose_dir).unwrap();
        let sample_slice = &expected_pages[..expected_pages.len().min(12)];
        let requests: Vec<MeshPageRequest> = sample_slice
            .iter()
            .enumerate()
            .map(|(i, p)| {
                MeshPageRequest::new(
                    "v02-provider-test",
                    p.chunk,
                    p.sha256.clone(),
                    (i + 1) as u64,
                    10,
                    1,
                )
            })
            .collect();

        let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware).unwrap();

        for path in StoragePathKind::ALL {
            let mut provider = VectisMeshPageProvider::open(
                &dx12.device,
                ProviderConfig {
                    path,
                    allocation_mode: AllocationMode::POOLED_2MIB,
                    loose_meshlets_dir: loose_dir.clone(),
                    uncompressed_pack_path: Some(summary.uncompressed_pack_path.clone()),
                    compressed_pack_path: Some(summary.compressed_pack_path.clone()),
                    cpu_workers: 4,
                    probe_config: ProbeConfig::default(),
                    is_software_adapter: dx12.adapter.is_software,
                    preverify_compressed_before_gpu: false,
                },
            )
            .unwrap();

            let cap = provider.capability();
            if !cap.covered {
                assert!(cap.fallback_reason.is_some());
                continue;
            }

            let batch = provider.fetch_pages(&dx12.device, &requests).unwrap();
            assert_eq!(batch.pages.len(), sample_slice.len());

            // Simulate Renderer::submit_inner waiting on provider's storage fence before readback/draw!
            let wait_ref = batch.storage_fence.as_ref().map(|(f, v)| (f, *v));
            let storage_val = batch.storage_fence.as_ref().map_or(0, |(_, v)| *v);
            for (loaded, expected) in batch.pages.iter().zip(sample_slice) {
                assert_eq!(loaded.page_hash, expected.sha256);
                assert_eq!(loaded.byte_len, expected.bytes.len());
                assert_eq!(loaded.clusters, expected.clusters);
                let readback = dx12
                    .readback_buffer_with_fence(&loaded.resource, loaded.byte_len, wait_ref)
                    .unwrap();
                assert_eq!(
                    readback.as_slice(),
                    expected.bytes.as_ref(),
                    "MeshPageProvider byte mismatch on {path:?} page {}",
                    loaded.page_hash
                );
            }

            // Retire every placed slot behind a held graphics fence and verify zero premature reclaim.
            let gate = dx12.hold_graphics_queue().unwrap();
            let held_gfx = dx12.graphics_wait_storage_and_signal(0).unwrap();
            for loaded in batch.pages {
                if let Some(slot) = loaded.slot {
                    provider.retire_slot(slot, DualFence::new(storage_val, held_gfx));
                }
            }
            let reclaimed_while_held = provider
                .collect_retired(dx12.completed_fences().graphics)
                .unwrap();
            assert_eq!(reclaimed_while_held, 0);
            assert!(provider.pending_retire_bytes() > 0);

            gate.release().unwrap();
            dx12.flush_all().unwrap();
            let reclaimed = provider
                .collect_retired(dx12.completed_fences().graphics)
                .unwrap();
            assert_eq!(reclaimed, (sample_slice.len() as u64) * (PAGE_BYTES as u64));
            assert_eq!(provider.pending_retire_bytes(), 0);
            assert_eq!(provider.pool_stats().unwrap().in_use_slots, 0);
        }
    }

    #[test]
    fn live_rtx5080_renderer_five_way_pixel_parity_and_retirement() {
        let _guard = lock_dstorage_runtime();
        let build_dir = default_v02_arcade_build_dir();
        if !build_dir.is_dir() {
            eprintln!(
                "Skipping live renderer 5-way parity test: {} not present",
                build_dir.display()
            );
            return;
        }
        let tmp = tempdir().unwrap();
        let packs_dir = tmp.path().join("packs");
        let suite = run_live_renderer_five_way_evaluation(
            &build_dir,
            &packs_dir,
            None,
            640,
            360,
            24,
            true,
            AllocationMode::POOLED_2MIB,
        )
        .unwrap();

        assert!(suite.baseline_meshlets > 16 && suite.baseline_triangles > 0);
        assert_eq!(suite.fixed_camera_paths.len(), 5);
        for report in &suite.fixed_camera_paths {
            if !report.covered {
                assert!(report.fallback_reason.is_some());
                continue;
            }
            assert!(
                report.debug_messages.is_empty(),
                "DX12 debug layer messages on {:?}: {:?}",
                report.path,
                report.debug_messages
            );
            assert_eq!(
                report.fallback_instances, 0,
                "{:?} had fallback",
                report.path
            );
            assert!(
                report.parity.entity_id_exact,
                "EntityId mismatch on {:?}: {} diff pixels",
                report.path, report.parity.entity_id_diff_pixels
            );
            assert!(
                report.parity.depth_exact,
                "Depth mismatch on {:?}: {} diff pixels",
                report.path, report.parity.depth_diff_pixels
            );
            assert!(
                report.parity.normal_exact,
                "Normal mismatch on {:?}: {} diff pixels",
                report.path, report.parity.normal_diff_pixels
            );
            assert!(
                report.parity.rgb_max_abs_error <= 1,
                "RGB error {} > 1 on {:?}",
                report.parity.rgb_max_abs_error,
                report.path
            );
            assert_eq!(report.final_mesh_bytes, 0);
            assert_eq!(report.final_active_leases, 0);
            assert_eq!(report.final_pending_retire_bytes, 0);
        }

        assert_eq!(suite.realtime_route_paths.len(), 5);
        for route in &suite.realtime_route_paths {
            if !route.covered {
                continue;
            }
            assert!(
                route.debug_messages.is_empty(),
                "DX12 debug layer messages on route {:?}: {:?}",
                route.path,
                route.debug_messages
            );
            assert!(route.peak_mesh_bytes <= V02_MESH_BUDGET_BYTES);
            assert!(route.page_uploads > 0);
            assert_eq!(route.final_mesh_bytes, 0);
            assert_eq!(route.final_active_leases, 0);
            assert_eq!(route.final_pending_retire_bytes, 0);
        }
    }
}
