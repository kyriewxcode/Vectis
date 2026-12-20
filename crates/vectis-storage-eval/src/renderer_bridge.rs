//! Wave 3B bridge connecting `VectisMeshPageProvider` (all 5 M17 backends +
//! committed / 2 MiB placed-heap modes) to `vectis_rhi_dx12::city::MeshPageSource`,
//! plus live RTX 5080 fixed-camera 5-way image parity & end-to-end route evaluation.

use anyhow::{anyhow, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{
    MeshPageBatch as RhiMeshPageBatch, MeshPageLoaded as RhiMeshPageLoaded,
    MeshPageRequest as RhiMeshPageRequest, MeshPageSource, Renderer, View, ALL as ALL_CHANNELS,
};
use vectis_rhi_dx12::enumerate_adapters;
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

use crate::backends::StoragePathKind;
use crate::dstorage::ProbeConfig;
use crate::page::sha256_hex;
use crate::pool::{AllocationMode, PlacedSlotLease, PoolStats};
use crate::provider::{
    MeshPageProvider, MeshPageRequest, ProviderCapability, ProviderConfig, VectisMeshPageProvider,
    VmpkBuildSummary, VmpkPackBuilder,
};
use crate::tracker::{DualFence, LatencyDistribution};

/// Runtime statistics observed inside `ProviderMeshPageSource` while attached to
/// `vectis_rhi_dx12::city::Renderer`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BridgeStats {
    pub capability: ProviderCapability,
    pub batches_fetched: u64,
    pub pages_fetched: u64,
    pub disk_read_bytes: u64,
    pub uncompressed_bytes: u64,
    pub storage_fence_signals: u64,
    pub leases_issued: u64,
    pub leases_retired: u64,
    pub reclaimed_bytes: u64,
    pub active_leases_count: usize,
    pub pending_retire_bytes: u64,
    pub pool_stats: Option<PoolStats>,
    pub fetch_latencies_ms: Vec<f64>,
}

/// Adapter implementing `vectis_rhi_dx12::city::MeshPageSource` on top of
/// `VectisMeshPageProvider` (all 5 M17 backends + committed/pooled placed heap).
pub struct ProviderMeshPageSource {
    provider: VectisMeshPageProvider,
    world_revision: String,
    revision_epoch: u32,
    next_lease_id: u64,
    last_completed_graphics_fence: u64,
    active_leases: BTreeMap<u64, (PlacedSlotLease, u64)>,
    stats: Arc<Mutex<BridgeStats>>,
}

impl ProviderMeshPageSource {
    pub fn open(
        device: &ID3D12Device,
        config: ProviderConfig,
        world_revision: impl Into<String>,
    ) -> Result<(Self, Arc<Mutex<BridgeStats>>)> {
        let provider = VectisMeshPageProvider::open(device, config)?;
        let cap = provider.capability();
        let stats = Arc::new(Mutex::new(BridgeStats {
            capability: cap,
            batches_fetched: 0,
            pages_fetched: 0,
            disk_read_bytes: 0,
            uncompressed_bytes: 0,
            storage_fence_signals: 0,
            leases_issued: 0,
            leases_retired: 0,
            reclaimed_bytes: 0,
            active_leases_count: 0,
            pending_retire_bytes: 0,
            pool_stats: provider.pool_stats(),
            fetch_latencies_ms: Vec::new(),
        }));
        Ok((
            Self {
                provider,
                world_revision: world_revision.into(),
                revision_epoch: 1,
                next_lease_id: 1,
                last_completed_graphics_fence: 0,
                active_leases: BTreeMap::new(),
                stats: Arc::clone(&stats),
            },
            stats,
        ))
    }

    pub fn capability(&self) -> ProviderCapability {
        self.provider.capability()
    }
}

impl MeshPageSource for ProviderMeshPageSource {
    fn fetch_pages(
        &mut self,
        device: &ID3D12Device,
        requests: &[RhiMeshPageRequest],
    ) -> Result<RhiMeshPageBatch> {
        // If a pooled placed heap has pending retired slots still waiting strictly on
        // an in-flight async DirectStorage fence, settle storage and re-collect before acquiring.
        if let Some(pool) = self.provider.pool_stats() {
            if pool.free_slots < requests.len() && self.provider.pending_retire_bytes() > 0 {
                let target = self.provider.current_storage_fence();
                self.provider.wait_storage_fence(target, 30_000)?;
                let _ = self.collect_retired(self.last_completed_graphics_fence)?;
            }
        }
        let start = Instant::now();
        let mapped: Vec<MeshPageRequest> = requests
            .iter()
            .map(|r| {
                MeshPageRequest::new(
                    self.world_revision.clone(),
                    [0, 0],
                    r.page_hash.clone(),
                    r.generation,
                    r.priority,
                    self.revision_epoch,
                )
            })
            .collect();

        let batch = self.provider.fetch_pages(device, &mapped)?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        let storage_val = batch.storage_fence.as_ref().map_or(0, |(_, v)| *v);

        let mut pages = Vec::with_capacity(batch.pages.len());
        let mut issued_now = 0u64;
        for loaded in batch.pages {
            let lease_id = if let Some(slot) = loaded.slot {
                let id = self.next_lease_id;
                self.next_lease_id += 1;
                self.active_leases.insert(id, (slot, storage_val));
                issued_now += 1;
                Some(id)
            } else {
                None
            };
            pages.push(RhiMeshPageLoaded {
                resource: loaded.resource,
                clusters: loaded.clusters,
                aligned_bytes: loaded.aligned_bytes,
                lease_id,
            });
        }

        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.batches_fetched += 1;
        st.pages_fetched += pages.len() as u64;
        st.disk_read_bytes += batch.disk_read_bytes;
        st.uncompressed_bytes += batch.uncompressed_bytes;
        if batch.storage_fence.is_some() {
            st.storage_fence_signals += 1;
        }
        st.leases_issued += issued_now;
        st.active_leases_count = self.active_leases.len();
        st.pending_retire_bytes = self.provider.pending_retire_bytes();
        st.pool_stats = self.provider.pool_stats();
        st.fetch_latencies_ms.push(elapsed_ms);

        Ok(RhiMeshPageBatch {
            pages,
            storage_fence: batch.storage_fence,
        })
    }

    fn retire_page(&mut self, lease_id: u64, graphics_fence: u64) {
        if let Some((slot, storage_fence)) = self.active_leases.remove(&lease_id) {
            self.provider
                .retire_slot(slot, DualFence::new(storage_fence, graphics_fence));
            let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
            st.leases_retired += 1;
            st.active_leases_count = self.active_leases.len();
            st.pending_retire_bytes = self.provider.pending_retire_bytes();
        }
    }

    fn collect_retired(&mut self, completed_graphics_fence: u64) -> Result<u64> {
        self.last_completed_graphics_fence = self
            .last_completed_graphics_fence
            .max(completed_graphics_fence);
        let reclaimed = self.provider.collect_retired(completed_graphics_fence)?;
        let mut st = self.stats.lock().unwrap_or_else(|e| e.into_inner());
        st.reclaimed_bytes += reclaimed;
        st.active_leases_count = self.active_leases.len();
        st.pending_retire_bytes = self.provider.pending_retire_bytes();
        st.pool_stats = self.provider.pool_stats();
        Ok(reclaimed)
    }
}

// ---------------------------------------------------------------------------
// Real V0.2 Arcade Fixed-Camera 5-Way Parity & End-to-End Renderer Evaluation
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelParityMetrics {
    pub entity_id_exact: bool,
    pub entity_id_diff_pixels: usize,
    pub depth_exact: bool,
    pub depth_diff_pixels: usize,
    pub normal_exact: bool,
    pub normal_diff_pixels: usize,
    pub rgb_exact: bool,
    pub rgb_max_abs_error: u8,
    pub rgb_diff_channels: usize,
    pub albedo_exact: bool,
    pub albedo_max_abs_error: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RendererPathParityReport {
    pub path: StoragePathKind,
    pub allocation_mode: AllocationMode,
    pub covered: bool,
    pub gpu_decompression_used: bool,
    pub actual_backend: String,
    pub fallback_reason: Option<String>,
    pub width: u32,
    pub height: u32,
    pub meshlets: u32,
    pub culled_meshlets: u32,
    pub triangles: u32,
    pub fallback_instances: u32,
    pub uploads: u32,
    pub disk_read_bytes: u64,
    pub uncompressed_bytes: u64,
    pub gpu_ms: f64,
    pub capture_wall_ms: f64,
    pub rgb_sha256: String,
    pub entity_id_sha256: String,
    pub parity: ChannelParityMetrics,
    pub final_mesh_bytes: u64,
    pub final_active_leases: usize,
    pub final_pending_retire_bytes: u64,
    pub debug_messages: Vec<String>,
    pub exported_rgb_png: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RendererRoutePathReport {
    pub path: StoragePathKind,
    pub allocation_mode: AllocationMode,
    pub covered: bool,
    pub gpu_decompression_used: bool,
    pub actual_backend: String,
    pub fallback_reason: Option<String>,
    pub frames: usize,
    pub mesh_budget_bytes: u64,
    pub page_uploads: u64,
    pub page_evictions: u64,
    pub page_reuploads: u64,
    pub fallback_frames: usize,
    pub disk_read_bytes: u64,
    pub uncompressed_bytes: u64,
    pub peak_mesh_bytes: u64,
    pub final_mesh_bytes: u64,
    pub final_active_leases: usize,
    pub final_pending_retire_bytes: u64,
    pub fetch_batch_ms: LatencyDistribution,
    pub gpu_ms: LatencyDistribution,
    pub frame_wall_ms: LatencyDistribution,
    pub debug_messages: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FullRendererParitySuite {
    pub adapter_name: String,
    pub adapter_luid: String,
    pub world_revision: String,
    pub build_dir: String,
    pub pack_summary: VmpkBuildSummary,
    pub width: u32,
    pub height: u32,
    pub baseline_rgb_sha256: String,
    pub baseline_entity_id_sha256: String,
    pub baseline_meshlets: u32,
    pub baseline_triangles: u32,
    pub fixed_camera_paths: Vec<RendererPathParityReport>,
    pub realtime_route_paths: Vec<RendererRoutePathReport>,
}

fn view_from_camera_json(width: u32, height: u32, cam_val: Value) -> Result<View> {
    let aspect = width as f32 / height as f32;
    let mut view = View::new(
        width,
        height,
        vectis_render::controls::Pose::default().camera(aspect),
    );
    view.camera = serde_json::from_value(cam_val)?;
    Ok(view)
}

/// Default location of the pre-baked V0.2 10,000-instance Arcade city build.
pub fn default_v02_arcade_build_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../artifacts/v02/120fps/bench/arcade-base-high-1080-cold/build")
}

/// Build a perspective `Camera` JSON matching `vectis_math::Camera::look_at`.
fn make_camera_json(eye: [f64; 3], target: [f64; 3], fov_deg: f32, aspect: f32) -> Value {
    let dx = target[0] - eye[0];
    let dy = target[1] - eye[1];
    let dz = target[2] - eye[2];
    let len = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12);
    let fx = (dx / len) as f32;
    let fy = (dy / len) as f32;
    let fz = (dz / len) as f32;
    let up = if fy.abs() > 0.9999 {
        [0.0f32, 0.0, -1.0]
    } else {
        [0.0f32, 1.0, 0.0]
    };
    json!({
        "position": { "x": eye[0], "y": eye[1], "z": eye[2] },
        "forward": { "x": fx, "y": fy, "z": fz },
        "up": { "x": up[0], "y": up[1], "z": up[2] },
        "near": 0.25f32,
        "far": 8192.0f32,
        "projection": {
            "perspective": {
                "vertical_fov_deg": fov_deg,
                "aspect": aspect
            }
        }
    })
}

/// Load a baked world manifest & chunk entities directly from JSON without
/// needing `vectis-world` / `vectis-protocol` direct Cargo dependencies.
fn load_baked_arcade_subset(
    build_dir: &Path,
    chunk_coords: &[[i32; 2]],
) -> Result<(String, Library, Value, Value)> {
    let latest_bytes = fs::read(build_dir.join("latest_revision.json"))
        .with_context(|| format!("read {}/latest_revision.json", build_dir.display()))?;
    let latest: Value = serde_json::from_slice(&latest_bytes)?;
    let revision = latest["world_revision"]
        .as_str()
        .context("missing world_revision in latest_revision.json")?
        .to_owned();

    let manifest_path = build_dir
        .join("revisions")
        .join(&revision)
        .join("manifest.json");
    let manifest_bytes =
        fs::read(&manifest_path).with_context(|| format!("read {}", manifest_path.display()))?;
    let manifest_json: Value = serde_json::from_slice(&manifest_bytes)?;
    let library = Library::open(build_dir, &serde_json::from_slice(&manifest_bytes)?)?;

    let chunk_files = manifest_json["chunk_files"]
        .as_object()
        .context("missing chunk_files map in manifest.json")?;

    let mut seen_ids = BTreeSet::new();
    let mut entities_json = Vec::new();
    let mut chunks_json = Vec::new();

    for &[cx, cz] in chunk_coords {
        let key = format!("{cx},{cz}");
        let Some(rel_val) = chunk_files.get(&key) else {
            continue;
        };
        let rel = rel_val
            .as_str()
            .with_context(|| format!("invalid chunk_files path for {key}"))?;
        let chunk_bytes =
            fs::read(build_dir.join(rel)).with_context(|| format!("read baked chunk {rel}"))?;
        let chunk_doc: Value = serde_json::from_slice(&chunk_bytes)?;
        chunks_json.push(json!({ "x": cx, "z": cz }));

        if let Some(instances) = chunk_doc["instances"].as_array() {
            for inst in instances {
                let id = inst["entity_id"]
                    .as_str()
                    .context("missing entity_id in baked chunk")?;
                if !seen_ids.insert(id.to_owned()) {
                    continue;
                }
                // `SnapshotEntityRecord` matches `ChunkStaticInstance` with `world_position` -> `position`.
                entities_json.push(json!({
                    "entity_id": inst["entity_id"],
                    "home_chunk": inst["home_chunk"],
                    "intersected_chunks": inst["intersected_chunks"],
                    "asset": inst["asset"],
                    "mesh_hash": inst["mesh_hash"],
                    "position": inst["world_position"],
                    "half_extents": inst["half_extents"],
                    "color": inst["color"],
                    "aabb": inst["aabb"],
                }));
            }
        }
    }

    ensure!(
        !entities_json.is_empty(),
        "no entities loaded from baked chunks {chunk_coords:?}"
    );
    Ok((
        revision,
        library,
        Value::Array(entities_json),
        Value::Array(chunks_json),
    ))
}

fn compare_channels(
    baseline: &vectis_rhi_dx12::city::FrameResult,
    candidate: &vectis_rhi_dx12::city::FrameResult,
) -> Result<ChannelParityMetrics> {
    let ch_rgb = ALL_CHANNELS[0];
    let ch_id = ALL_CHANNELS[1];
    let ch_albedo = ALL_CHANNELS[2];
    let ch_normal = ALL_CHANNELS[3];
    let ch_depth = ALL_CHANNELS[4];

    let base_id = &baseline.data[&ch_id];
    let cand_id = &candidate.data[&ch_id];
    ensure!(
        base_id.len() == cand_id.len(),
        "EntityId buffer size mismatch"
    );
    let entity_id_diff_pixels = base_id
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cand_id.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();

    let base_depth = &baseline.data[&ch_depth];
    let cand_depth = &candidate.data[&ch_depth];
    ensure!(
        base_depth.len() == cand_depth.len(),
        "Depth buffer size mismatch"
    );
    let depth_diff_pixels = base_depth
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cand_depth.as_chunks::<4>().0)
        .filter(|(a, b)| a != b)
        .count();

    let base_norm = &baseline.data[&ch_normal];
    let cand_norm = &candidate.data[&ch_normal];
    ensure!(
        base_norm.len() == cand_norm.len(),
        "Normal buffer size mismatch"
    );
    let normal_diff_pixels = base_norm
        .as_chunks::<16>()
        .0
        .iter()
        .zip(cand_norm.as_chunks::<16>().0)
        .filter(|(a, b)| a != b)
        .count();

    let base_rgb = &baseline.data[&ch_rgb];
    let cand_rgb = &candidate.data[&ch_rgb];
    ensure!(base_rgb.len() == cand_rgb.len(), "RGB buffer size mismatch");
    let mut rgb_max_abs_error = 0u8;
    let mut rgb_diff_channels = 0usize;
    for (&a, &b) in base_rgb.iter().zip(cand_rgb) {
        let diff = a.abs_diff(b);
        if diff > 0 {
            rgb_diff_channels += 1;
            rgb_max_abs_error = rgb_max_abs_error.max(diff);
        }
    }

    let base_alb = &baseline.data[&ch_albedo];
    let cand_alb = &candidate.data[&ch_albedo];
    ensure!(
        base_alb.len() == cand_alb.len(),
        "Albedo buffer size mismatch"
    );
    let mut albedo_max_abs_error = 0.0f32;
    for (a, b) in base_alb
        .as_chunks::<4>()
        .0
        .iter()
        .zip(cand_alb.as_chunks::<4>().0)
    {
        let fa = f32::from_le_bytes(*a);
        let fb = f32::from_le_bytes(*b);
        let diff = (fa - fb).abs();
        if diff > albedo_max_abs_error {
            albedo_max_abs_error = diff;
        }
    }

    Ok(ChannelParityMetrics {
        entity_id_exact: entity_id_diff_pixels == 0,
        entity_id_diff_pixels,
        depth_exact: depth_diff_pixels == 0,
        depth_diff_pixels,
        normal_exact: normal_diff_pixels == 0,
        normal_diff_pixels,
        rgb_exact: rgb_max_abs_error == 0,
        rgb_max_abs_error,
        rgb_diff_channels,
        albedo_exact: albedo_max_abs_error == 0.0,
        albedo_max_abs_error,
    })
}

/// Run live RTX 5080 fixed-camera 5-way pixel parity + real-time multi-frame
/// route evaluation through `vectis_rhi_dx12::city::Renderer` using
/// `ProviderMeshPageSource`.
#[allow(clippy::too_many_arguments)]
pub fn run_live_renderer_five_way_evaluation(
    build_dir: &Path,
    packs_dir: &Path,
    export_dir: Option<&Path>,
    width: u32,
    height: u32,
    route_frames: usize,
    enable_debug_layer: bool,
    allocation_mode: AllocationMode,
) -> Result<FullRendererParitySuite> {
    // 1. Discover hardware adapter supporting Mesh Shaders + SM 6.6 + Tier 3.
    let dxc = vectis_rhi_dx12::discover_dxc()?;
    let adapters = enumerate_adapters(true, Some(&dxc), enable_debug_layer)?;
    let adapter = adapters
        .iter()
        .find(|a| {
            !a.is_software
                && a.capabilities
                    .as_ref()
                    .is_some_and(|c| c.supports_mesh_shaders && c.supports_bindless_compute_probe)
        })
        .ok_or_else(|| anyhow!("no hardware Mesh Shader DX12 adapter found"))?;
    let adapter_luid_str = format!("{:08x}:{:08x}", adapter.luid.high as u32, adapter.luid.low);
    let adapter_selection_json = json!({
        "mode": "luid",
        "luid": { "high": adapter.luid.high, "low": adapter.luid.low }
    });

    // 2. Load the 4 central Arcade chunks around the V0.2 street landmark camera
    //    `(1027, 5, 950) -> (1019, 14, 995)` plus diagonal corridor chunks for the route.
    let resident_chunks: Vec<[i32; 2]> = [
        [2, 2],
        [2, 3],
        [3, 2],
        [3, 3],
        [3, 4],
        [4, 3],
        [4, 4],
        [4, 5],
        [5, 4],
        [5, 5],
    ]
    .to_vec();
    let (world_revision, library, entities_val, chunks_val) =
        load_baked_arcade_subset(build_dir, &resident_chunks)?;
    let total_library_pages: usize = library.mesh_pages.iter().map(Vec::len).sum();

    // 3. Pack all real `.vpage` files in `shared/meshlets` into VMPK (raw + GDeflate).
    let loose_dir = build_dir.join("shared/meshlets");
    let pack_summary =
        VmpkPackBuilder::from_meshlets_dir(&loose_dir, packs_dir, &world_revision).build()?;

    // 4. Create the real `vectis_rhi_dx12::city::Renderer` on RTX 5080.
    let adapter_sel = serde_json::from_value(adapter_selection_json)?;
    let mut renderer = Renderer::new(library, &adapter_sel, enable_debug_layer, false, 256 << 20)?;
    let entities = serde_json::from_value::<Vec<_>>(entities_val)?;
    let chunks = serde_json::from_value::<Vec<_>>(chunks_val)?;
    renderer.update(&entities, &chunks, &Sources::default())?;

    // 5. Fixed-camera view matching V0.2 Arcade `"street"` view (`arcade.rs:9`).
    let aspect = width as f32 / height as f32;
    let cam_val = make_camera_json([1027.0, 5.0, 950.0], [1019.0, 14.0, 995.0], 55.0, aspect);
    let mut fixed_view = view_from_camera_json(width, height, cam_val)?;
    fixed_view.channels = [
        ALL_CHANNELS[0], // Rgb
        ALL_CHANNELS[1], // EntityId
        ALL_CHANNELS[2], // Albedo
        ALL_CHANNELS[3], // Normal
        ALL_CHANNELS[4], // Depth
    ]
    .into_iter()
    .collect();
    fixed_view.lod_pixels = 20.0;
    fixed_view.shadows = true;
    fixed_view.physical_sky = true;
    fixed_view.sun = Some([130.0, 28.0]);
    fixed_view.mesh_shaders = true;
    fixed_view.virtual_geometry = true;
    // Capture mode loads all visible chains with 0 fallbacks; ensure budget >= total library pages.
    let capture_slots = total_library_pages.max(32);
    fixed_view.mesh_budget = (capture_slots as u64) * 65_536;
    fixed_view.capture = true;

    let render_path = renderer.render_path(&fixed_view);
    ensure!(
        render_path.mesh_shaders && render_path.virtual_geometry && render_path.fallback.is_empty(),
        "expected hardware mesh shaders + virtual geometry, got {render_path:?}"
    );

    // 6. Baseline capture via default V0.2 `LooseFiles` reader (no custom MeshPageSource).
    renderer.clear_mesh_page_source()?;
    let baseline = renderer.capture(&fixed_view)?;
    baseline.verify()?;
    let base_mesh = baseline
        .telemetry
        .mesh
        .as_ref()
        .context("baseline capture missing mesh shader telemetry")?;
    ensure!(
        base_mesh.meshlets > 0 && base_mesh.triangles > 0 && base_mesh.fallback_instances == 0,
        "invalid baseline mesh telemetry: {base_mesh:?}"
    );
    let baseline_rgb_sha256 = sha256_hex(&baseline.data[&ALL_CHANNELS[0]]);
    let baseline_entity_id_sha256 = sha256_hex(&baseline.data[&ALL_CHANNELS[1]]);
    if let Some(dir) = export_dir {
        let base_dir = dir.join("captures/0_v02_default_baseline");
        let _ = fs::remove_dir_all(&base_dir);
        baseline.export(&fixed_view, &base_dir)?;
    }
    let _ = renderer.messages(); // drain any pre-loop messages

    // 7. Fixed-camera 5-way comparison through `ProviderMeshPageSource`.
    let capture_alloc_mode = match allocation_mode {
        AllocationMode::CommittedPerPage => AllocationMode::CommittedPerPage,
        AllocationMode::PooledPlacedHeap { capacity_slots } => AllocationMode::PooledPlacedHeap {
            capacity_slots: capacity_slots.max(capture_slots),
        },
    };
    let mut fixed_camera_paths = Vec::with_capacity(5);

    for path in StoragePathKind::ALL {
        let cfg = ProviderConfig {
            path,
            allocation_mode: capture_alloc_mode,
            loose_meshlets_dir: loose_dir.clone(),
            uncompressed_pack_path: Some(pack_summary.uncompressed_pack_path.clone()),
            compressed_pack_path: Some(pack_summary.compressed_pack_path.clone()),
            cpu_workers: 4,
            probe_config: ProbeConfig::default(),
            is_software_adapter: adapter.is_software,
            preverify_compressed_before_gpu: false,
        };
        let (source, stats_handle) =
            ProviderMeshPageSource::open(renderer.device(), cfg, &world_revision)?;
        let cap = source.capability();

        if !cap.covered {
            fixed_camera_paths.push(RendererPathParityReport {
                path,
                allocation_mode: capture_alloc_mode,
                covered: false,
                gpu_decompression_used: false,
                actual_backend: cap.actual_backend,
                fallback_reason: cap.fallback_reason,
                width,
                height,
                meshlets: 0,
                culled_meshlets: 0,
                triangles: 0,
                fallback_instances: 0,
                uploads: 0,
                disk_read_bytes: 0,
                uncompressed_bytes: 0,
                gpu_ms: 0.0,
                capture_wall_ms: 0.0,
                rgb_sha256: String::new(),
                entity_id_sha256: String::new(),
                parity: ChannelParityMetrics {
                    entity_id_exact: false,
                    entity_id_diff_pixels: 0,
                    depth_exact: false,
                    depth_diff_pixels: 0,
                    normal_exact: false,
                    normal_diff_pixels: 0,
                    rgb_exact: false,
                    rgb_max_abs_error: 0,
                    rgb_diff_channels: 0,
                    albedo_exact: false,
                    albedo_max_abs_error: 0.0,
                },
                final_mesh_bytes: 0,
                final_active_leases: 0,
                final_pending_retire_bytes: 0,
                debug_messages: Vec::new(),
                exported_rgb_png: None,
            });
            continue;
        }

        renderer.set_mesh_page_source(Box::new(source))?;
        let t0 = Instant::now();
        let frame = renderer.capture(&fixed_view)?;
        let capture_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
        frame.verify()?;

        let parity = compare_channels(&baseline, &frame)?;
        let mesh = frame
            .telemetry
            .mesh
            .as_ref()
            .context("missing mesh telemetry on custom provider")?;
        let rgb_sha256 = sha256_hex(&frame.data[&ALL_CHANNELS[0]]);
        let entity_id_sha256 = sha256_hex(&frame.data[&ALL_CHANNELS[1]]);

        let exported_rgb_png = if let Some(dir) = export_dir {
            let path_dir = dir.join("captures").join(path.label());
            let _ = fs::remove_dir_all(&path_dir);
            frame.export(&fixed_view, &path_dir)?;
            Some(path_dir.join("rgb.png").display().to_string())
        } else {
            None
        };

        // Tear down source and confirm 100% dual-fence lease retirement.
        renderer.clear_mesh_page_source()?;
        let final_mesh_bytes = renderer.mesh_bytes();
        let debug_messages = renderer.messages();
        let st = stats_handle.lock().unwrap().clone();

        fixed_camera_paths.push(RendererPathParityReport {
            path,
            allocation_mode: capture_alloc_mode,
            covered: true,
            gpu_decompression_used: cap.gpu_decompression_used,
            actual_backend: cap.actual_backend,
            fallback_reason: None,
            width,
            height,
            meshlets: mesh.meshlets,
            culled_meshlets: mesh.culled,
            triangles: mesh.triangles,
            fallback_instances: mesh.fallback_instances,
            uploads: mesh.uploads,
            disk_read_bytes: st.disk_read_bytes,
            uncompressed_bytes: st.uncompressed_bytes,
            gpu_ms: frame.telemetry.gpu_ms,
            capture_wall_ms,
            rgb_sha256,
            entity_id_sha256,
            parity,
            final_mesh_bytes,
            final_active_leases: st.active_leases_count,
            final_pending_retire_bytes: st.pending_retire_bytes,
            debug_messages,
            exported_rgb_png,
        });
    }

    // 8. Live multi-frame real-time route (`capture = false`, 2 MiB budget, 4 pages/frame cap)
    //    sweeping across the loaded Arcade diagonal corridor (chunks (2,2)..(5,5)) so pages
    //    genuinely load, evict, and re-upload inside `vectis_rhi_dx12::city::Renderer`!
    let mut realtime_route_paths = Vec::with_capacity(5);
    if route_frames > 0 {
        let route_budget = 2 << 20; // exact V0.2 2 MiB budget = 32 pages
        let route_alloc = match allocation_mode {
            AllocationMode::CommittedPerPage => AllocationMode::CommittedPerPage,
            AllocationMode::PooledPlacedHeap { .. } => AllocationMode::POOLED_2MIB,
        };

        for path in StoragePathKind::ALL {
            let cfg = ProviderConfig {
                path,
                allocation_mode: route_alloc,
                loose_meshlets_dir: loose_dir.clone(),
                uncompressed_pack_path: Some(pack_summary.uncompressed_pack_path.clone()),
                compressed_pack_path: Some(pack_summary.compressed_pack_path.clone()),
                cpu_workers: 4,
                probe_config: ProbeConfig::default(),
                is_software_adapter: adapter.is_software,
                preverify_compressed_before_gpu: false,
            };
            let (source, stats_handle) =
                ProviderMeshPageSource::open(renderer.device(), cfg, &world_revision)?;
            let cap = source.capability();
            if !cap.covered {
                realtime_route_paths.push(RendererRoutePathReport {
                    path,
                    allocation_mode: route_alloc,
                    covered: false,
                    gpu_decompression_used: false,
                    actual_backend: cap.actual_backend,
                    fallback_reason: cap.fallback_reason,
                    frames: route_frames,
                    mesh_budget_bytes: route_budget,
                    page_uploads: 0,
                    page_evictions: 0,
                    page_reuploads: 0,
                    fallback_frames: 0,
                    disk_read_bytes: 0,
                    uncompressed_bytes: 0,
                    peak_mesh_bytes: 0,
                    final_mesh_bytes: 0,
                    final_active_leases: 0,
                    final_pending_retire_bytes: 0,
                    fetch_batch_ms: LatencyDistribution::default(),
                    gpu_ms: LatencyDistribution::default(),
                    frame_wall_ms: LatencyDistribution::default(),
                    debug_messages: Vec::new(),
                });
                continue;
            }

            renderer.set_mesh_page_source(Box::new(source))?;
            let mut frame_wall_samples = Vec::with_capacity(route_frames);
            let mut gpu_ms_samples = Vec::with_capacity(route_frames);
            let mut page_uploads = 0u64;
            let mut page_evictions = 0u64;
            let mut page_reuploads = 0u64;
            let mut fallback_frames = 0usize;
            let mut peak_mesh_bytes = 0u64;

            // Sweep back-and-forth along the Arcade avenue (600, 24, 600) <-> (1440, 24, 1440)
            // matching V0.2's diagonal `LOW_TRACK` velocity and look vector!
            for i in 0..route_frames {
                let phase = (i as f64 / route_frames.saturating_sub(1).max(1) as f64) * 2.0;
                let (alpha, dir) = if phase <= 1.0 {
                    (phase, 24.0)
                } else {
                    (2.0 - phase, -24.0)
                };
                let pos = 600.0 + alpha * 840.0;
                let eye = [pos, 24.0, pos];
                let target = [pos + dir, 16.0, pos + dir];
                let mut v = view_from_camera_json(
                    width,
                    height,
                    make_camera_json(eye, target, 60.0, aspect),
                )?;
                v.capture = false;
                v.lod_pixels = 32.0;
                v.shadows = true;
                v.physical_sky = true;
                v.mesh_shaders = true;
                v.virtual_geometry = true;
                v.mesh_budget = route_budget;

                let frame_start = Instant::now();
                let frame_id = renderer.submitted() + 1;
                renderer.submit(frame_id, &v)?;
                let ready = renderer.take_ready()?;
                frame_wall_samples.push(frame_start.elapsed().as_secs_f64() * 1000.0);
                peak_mesh_bytes = peak_mesh_bytes.max(renderer.mesh_bytes());

                for res in ready {
                    gpu_ms_samples.push(res.telemetry.gpu_ms);
                    if let Some(m) = res.telemetry.mesh {
                        page_uploads += u64::from(m.uploads);
                        page_evictions += u64::from(m.evictions);
                        page_reuploads += u64::from(m.reuploads);
                        if m.fallback_instances > 0 {
                            fallback_frames += 1;
                        }
                        peak_mesh_bytes = peak_mesh_bytes.max(m.resident_bytes);
                    }
                }
            }

            for res in renderer.drain()? {
                gpu_ms_samples.push(res.telemetry.gpu_ms);
                if let Some(m) = res.telemetry.mesh {
                    page_uploads += u64::from(m.uploads);
                    page_evictions += u64::from(m.evictions);
                    page_reuploads += u64::from(m.reuploads);
                    if m.fallback_instances > 0 {
                        fallback_frames += 1;
                    }
                    peak_mesh_bytes = peak_mesh_bytes.max(m.resident_bytes);
                }
            }

            renderer.clear_mesh_page_source()?;
            let final_mesh_bytes = renderer.mesh_bytes();
            let debug_messages = renderer.messages();
            let st = stats_handle.lock().unwrap().clone();

            realtime_route_paths.push(RendererRoutePathReport {
                path,
                allocation_mode: route_alloc,
                covered: true,
                gpu_decompression_used: cap.gpu_decompression_used,
                actual_backend: cap.actual_backend,
                fallback_reason: None,
                frames: route_frames,
                mesh_budget_bytes: route_budget,
                page_uploads,
                page_evictions,
                page_reuploads,
                fallback_frames,
                disk_read_bytes: st.disk_read_bytes,
                uncompressed_bytes: st.uncompressed_bytes,
                peak_mesh_bytes,
                final_mesh_bytes,
                final_active_leases: st.active_leases_count,
                final_pending_retire_bytes: st.pending_retire_bytes,
                fetch_batch_ms: LatencyDistribution::from_ms(st.fetch_latencies_ms),
                gpu_ms: LatencyDistribution::from_ms(gpu_ms_samples),
                frame_wall_ms: LatencyDistribution::from_ms(frame_wall_samples),
                debug_messages,
            });
        }
    }

    Ok(FullRendererParitySuite {
        adapter_name: adapter.name.clone(),
        adapter_luid: adapter_luid_str,
        world_revision,
        build_dir: build_dir.display().to_string(),
        pack_summary,
        width,
        height,
        baseline_rgb_sha256,
        baseline_entity_id_sha256,
        baseline_meshlets: base_mesh.meshlets,
        baseline_triangles: base_mesh.triangles,
        fixed_camera_paths,
        realtime_route_paths,
    })
}
