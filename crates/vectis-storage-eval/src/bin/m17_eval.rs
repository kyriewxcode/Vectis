//! Standalone M17 benchmark runner executing the 5-way storage comparison on
//! this machine's hardware GPU (DirectStorage 1.4.0 + GDeflate CPU/GPU) across
//! BOTH `CommittedPerPage` (V0.2 baseline) and `PooledPlacedHeap` (2 MiB
//! `ID3D12Heap`, 32 x 64 KiB placed slots) allocation modes:
//! 1. Real V0.2 arcade baked `.vpage` assets (fixed-order batch=4)
//! 2. M17 8.5 MiB High-Working-Set District:
//!    - Fixed-order batch=4 (V0.2 per-frame quota)
//!    - Fixed-order burst batch=32 (peak IO throughput)
//!    - End-to-end V0.2 `LOW_TRACK` route (241 frames, 2 MiB budget, 4 pages/frame)

use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};
use vectis_storage_eval::{
    default_v02_arcade_build_dir, evaluate_low_altitude_route_with_mode, load_vpage_directory,
    probe_directstorage, run_live_renderer_five_way_evaluation, AdapterPreference, AllocationMode,
    BatchRunOptions, DirectStorageProbeReport, EvalDx12, FullRendererParitySuite,
    HighWorkingSetDistrict, PathBenchmarkReport, ProbeConfig, RouteEvalReport, StorageDataset,
    StoragePathKind, StorageRuntime,
};

#[derive(Serialize)]
struct ModeBenchSuite {
    allocation_mode: AllocationMode,
    v02_arcade_fixed_order_batch4: Vec<PathBenchmarkReport>,
    high_working_set_fixed_order_batch4: Vec<PathBenchmarkReport>,
    high_working_set_fixed_order_burst32: Vec<PathBenchmarkReport>,
    high_working_set_low_route: Vec<RouteEvalReport>,
}

#[derive(Serialize)]
struct FullM17Report {
    probe_hardware: DirectStorageProbeReport,
    probe_warp: DirectStorageProbeReport,
    dataset_high_working_set_pages: usize,
    dataset_high_working_set_uncompressed_bytes: u64,
    dataset_high_working_set_compressed_bytes: u64,
    dataset_high_working_set_compression_ratio: f64,
    v02_arcade_pages: Option<usize>,
    v02_arcade_compression_ratio: Option<f64>,
    suites: Vec<ModeBenchSuite>,
    #[serde(skip_serializing_if = "Option::is_none")]
    live_renderer_parity: Option<FullRendererParitySuite>,
}

#[allow(clippy::too_many_arguments)]
fn run_suite(
    dx12: &mut EvalDx12,
    v02_ctx: Option<(&StorageDataset, &mut StorageRuntime, &[String])>,
    hws_ds: &StorageDataset,
    hws_rt: &mut StorageRuntime,
    district: &HighWorkingSetDistrict,
    all_ids: &[String],
    frames: usize,
    allocation_mode: AllocationMode,
) -> Result<ModeBenchSuite> {
    println!(
        "\n==================== ALLOCATION MODE: {} ====================",
        allocation_mode.label()
    );

    let mut v02_arcade_fixed_order_batch4 = Vec::new();
    if let Some((v02_ds, v02_rt, v02_ids)) = v02_ctx {
        let opts = BatchRunOptions {
            batch_size: 4,
            cpu_workers: 4,
            allocation_mode,
            verify_bytes_byte_for_byte: false,
            preverify_compressed_before_gpu: false,
            faults: Default::default(),
        };
        println!("\n--- V0.2 Real Arcade .vpage Fixed-Order Batch=4 ---");
        for path in StoragePathKind::ALL {
            let r = v02_rt.run_fixed_order_benchmark(dx12, v02_ds, path, v02_ids, &opts)?;
            println!(
                "  {:<29} wall={:7.2} ms  eff={:7.1} MiB/s  p95={:6.3} ms  p99={:6.3} ms  reuses={:<4} disk={} B",
                path.label(),
                r.total_wall_ms,
                r.effective_uncompressed_mib_s,
                r.request_to_drawable_ms.p95_ms,
                r.request_to_drawable_ms.p99_ms,
                r.pool_reuses,
                r.disk_read_bytes
            );
            v02_arcade_fixed_order_batch4.push(r);
        }
    }

    println!("\n--- High-Working-Set Fixed-Order Batch=4 (V0.2 per-frame quota) ---");
    let mut high_working_set_fixed_order_batch4 = Vec::new();
    let opts4 = BatchRunOptions {
        batch_size: 4,
        cpu_workers: 4,
        allocation_mode,
        verify_bytes_byte_for_byte: false,
        preverify_compressed_before_gpu: false,
        faults: Default::default(),
    };
    for path in StoragePathKind::ALL {
        let r = hws_rt.run_fixed_order_benchmark(dx12, hws_ds, path, all_ids, &opts4)?;
        println!(
            "  {:<29} wall={:7.2} ms  eff={:7.1} MiB/s  p95={:6.3} ms  p99={:6.3} ms  reuses={:<4} disk={} B",
            path.label(),
            r.total_wall_ms,
            r.effective_uncompressed_mib_s,
            r.request_to_drawable_ms.p95_ms,
            r.request_to_drawable_ms.p99_ms,
            r.pool_reuses,
            r.disk_read_bytes
        );
        high_working_set_fixed_order_batch4.push(r);
    }

    println!("\n--- High-Working-Set Fixed-Order Burst Batch=32 (Peak IO Throughput) ---");
    let mut high_working_set_fixed_order_burst32 = Vec::new();
    let opts32 = BatchRunOptions {
        batch_size: 32,
        cpu_workers: 4,
        allocation_mode,
        verify_bytes_byte_for_byte: false,
        preverify_compressed_before_gpu: false,
        faults: Default::default(),
    };
    for path in StoragePathKind::ALL {
        let r = hws_rt.run_fixed_order_benchmark(dx12, hws_ds, path, all_ids, &opts32)?;
        println!(
            "  {:<29} wall={:7.2} ms  eff={:7.1} MiB/s  p95={:6.3} ms  p99={:6.3} ms  reuses={:<4} disk={} B",
            path.label(),
            r.total_wall_ms,
            r.effective_uncompressed_mib_s,
            r.request_to_drawable_ms.p95_ms,
            r.request_to_drawable_ms.p99_ms,
            r.pool_reuses,
            r.disk_read_bytes
        );
        high_working_set_fixed_order_burst32.push(r);
    }

    println!(
        "\n--- End-to-End V0.2 Low-Altitude Route ({frames} frames, 2 MiB budget, 4 pages/frame) ---"
    );
    let mut high_working_set_low_route = Vec::new();
    for path in StoragePathKind::ALL {
        let r = evaluate_low_altitude_route_with_mode(
            dx12,
            hws_rt,
            hws_ds,
            district,
            path,
            frames,
            false,
            allocation_mode,
        )?;
        println!(
            "  {:<29} hit={:5.1}%  up={} evict={} reup={} reuses={:<4} req_p95={:6.3}ms  req_p99={:6.3}ms  frame_p99={:6.3}ms  disk={}B",
            path.label(),
            r.cache_hit_rate * 100.0,
            r.page_uploads,
            r.page_evictions,
            r.page_reuploads,
            r.pool_reuses,
            r.request_to_drawable_ms.p95_ms,
            r.request_to_drawable_ms.p99_ms,
            r.frame_storage_ms.p99_ms,
            r.disk_read_bytes
        );
        high_working_set_low_route.push(r);
    }

    Ok(ModeBenchSuite {
        allocation_mode,
        v02_arcade_fixed_order_batch4,
        high_working_set_fixed_order_batch4,
        high_working_set_fixed_order_burst32,
        high_working_set_low_route,
    })
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let json_out: Option<PathBuf> = args
        .windows(2)
        .find(|w| w[0] == "--json-out")
        .map(|w| PathBuf::from(&w[1]));
    let renderer_out: Option<PathBuf> = args
        .windows(2)
        .find(|w| w[0] == "--renderer-out")
        .map(|w| PathBuf::from(&w[1]));
    let frames: usize = args
        .windows(2)
        .find(|w| w[0] == "--frames")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(241);

    let probe_cfg = ProbeConfig::default();
    let mut dx12 = EvalDx12::new(&AdapterPreference::Hardware)?;
    let probe_hardware = probe_directstorage(&dx12, &probe_cfg);
    let dx12_warp = EvalDx12::new(&AdapterPreference::Warp)?;
    let probe_warp = probe_directstorage(&dx12_warp, &probe_cfg);
    drop(dx12_warp);

    println!("=== Vectis V0.3 M17 Hardware & DirectStorage Probe ===");
    println!(
        "Hardware GPU: {} (LUID {}, VRAM {:.1} MiB)",
        probe_hardware.adapter_name,
        probe_hardware.adapter_luid,
        dx12.adapter.dedicated_video_memory_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "DirectStorage DLL: loaded={} path={:?}",
        probe_hardware.dll_loaded, probe_hardware.dll_path
    );
    println!(
        "GDeflate Support: bits=0x{:x} {:?} | gpu_decompression_active={} | fallback={:?}",
        probe_hardware.compression_support_bits,
        probe_hardware.compression_support_labels,
        probe_hardware.gpu_decompression_active,
        probe_hardware.fallback_reason
    );

    let temp_root = std::env::temp_dir().join(format!("vectis-m17-eval-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&temp_root);
    std::fs::create_dir_all(&temp_root)?;

    let v02_dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/v02/120fps/bench/arcade-base-high-1080-cold/build/shared/meshlets");
    let mut v02_arcade_pages = None;
    let mut v02_arcade_compression_ratio = None;
    let mut v02_bundle = None;
    if v02_dir.is_dir() {
        let pages = load_vpage_directory(&v02_dir)?;
        let ds = StorageDataset::build(
            &temp_root.join("v02_arcade"),
            "v02-arcade",
            pages,
            &probe_cfg,
        )?;
        v02_arcade_pages = Some(ds.pages.len());
        v02_arcade_compression_ratio = Some(ds.compression_ratio());
        let rt = StorageRuntime::open(&dx12, &ds, probe_cfg.clone())?;
        let ids: Vec<String> = ds.pages.iter().map(|p| p.page_id.clone()).collect();
        v02_bundle = Some((ds, rt, ids));
    }

    let district = HighWorkingSetDistrict::generate()?;
    let hws_ds = StorageDataset::build(
        &temp_root.join("high_ws"),
        district.world_revision.clone(),
        district.pages.clone(),
        &probe_cfg,
    )?;
    let mut hws_rt = StorageRuntime::open(&dx12, &hws_ds, probe_cfg)?;
    let all_ids: Vec<String> = hws_ds.pages.iter().map(|p| p.page_id.clone()).collect();

    println!(
        "\nDataset High-Working-Set: pages={}, aligned={:.2} MiB, uncomp={} B, comp={} B, ratio={:.2}x",
        hws_ds.pages.len(),
        district.total_aligned_bytes as f64 / (1024.0 * 1024.0),
        hws_ds.total_uncompressed_bytes(),
        hws_ds.compressed_pack.total_stored_payload_bytes(),
        hws_ds.compression_ratio()
    );

    let mut suites = Vec::new();
    for mode in [
        AllocationMode::CommittedPerPage,
        AllocationMode::POOLED_2MIB,
    ] {
        let v02_ref = v02_bundle
            .as_mut()
            .map(|(ds, rt, ids)| (&*ds, rt, ids.as_slice()));
        suites.push(run_suite(
            &mut dx12,
            v02_ref,
            &hws_ds,
            &mut hws_rt,
            &district,
            &all_ids,
            frames,
            mode,
        )?);
    }

    let live_renderer_parity = if let Some(ref out_dir) = renderer_out {
        let build_dir = default_v02_arcade_build_dir();
        if build_dir.is_dir() {
            println!("\n==================== LIVE DX12 RENDERER 5-WAY PARITY (1920x1080) ====================");
            let packs_dir = out_dir.join("packs");
            let suite = run_live_renderer_five_way_evaluation(
                &build_dir,
                &packs_dir,
                Some(out_dir),
                1920,
                1080,
                frames,
                false,
                AllocationMode::POOLED_2MIB,
            )?;
            println!(
                "Baseline V0.2 Arcade street: meshlets={} triangles={} rgb_sha256={}",
                suite.baseline_meshlets,
                suite.baseline_triangles,
                &suite.baseline_rgb_sha256[..16]
            );
            for r in &suite.fixed_camera_paths {
                println!(
                    "  {:<29} covered={:<5} gpu_decomp={:<5} id_eq={:<5} depth_eq={:<5} norm_eq={:<5} rgb_err={} disk={}B gpu={:.3}ms",
                    r.path.label(),
                    r.covered,
                    r.gpu_decompression_used,
                    r.parity.entity_id_exact,
                    r.parity.depth_exact,
                    r.parity.normal_exact,
                    r.parity.rgb_max_abs_error,
                    r.disk_read_bytes,
                    r.gpu_ms
                );
            }
            println!("\n--- Live DX12 Renderer Real-Time Route ({frames} frames, 2 MiB budget, POOLED_2MIB) ---");
            for r in &suite.realtime_route_paths {
                println!(
                    "  {:<29} covered={:<5} up={} evict={} reup={} fb={} gpu_p99={:.3}ms frame_p99={:.3}ms fetch_p99={:.3}ms disk={}B",
                    r.path.label(),
                    r.covered,
                    r.page_uploads,
                    r.page_evictions,
                    r.page_reuploads,
                    r.fallback_frames,
                    r.gpu_ms.p99_ms,
                    r.frame_wall_ms.p99_ms,
                    r.fetch_batch_ms.p99_ms,
                    r.disk_read_bytes
                );
            }
            std::fs::create_dir_all(out_dir)?;
            std::fs::write(
                out_dir.join("renderer_parity.json"),
                serde_json::to_vec_pretty(&suite)?,
            )?;
            Some(suite)
        } else {
            None
        }
    } else {
        None
    };

    let full = FullM17Report {
        probe_hardware,
        probe_warp,
        dataset_high_working_set_pages: hws_ds.pages.len(),
        dataset_high_working_set_uncompressed_bytes: hws_ds.total_uncompressed_bytes(),
        dataset_high_working_set_compressed_bytes: hws_ds
            .compressed_pack
            .total_stored_payload_bytes(),
        dataset_high_working_set_compression_ratio: hws_ds.compression_ratio(),
        v02_arcade_pages,
        v02_arcade_compression_ratio,
        suites,
        live_renderer_parity,
    };

    if let Some(out_path) = json_out {
        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, serde_json::to_vec_pretty(&full)?)?;
        println!("\nWrote JSON report to {}", out_path.display());
    }

    let _ = std::fs::remove_dir_all(&temp_root);
    Ok(())
}
