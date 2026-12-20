//! Wave 2 Renderer Integration Contract: `MeshPageProvider` trait,
//! `VmpkPackBuilder` helper, and `VectisMeshPageProvider` implementation.
//!
//! Designed so `crates/vectis-rhi-dx12/src/city/mesh.rs` can swap cleanly
//! between all 5 M17 storage backends (and both committed vs 2 MiB placed-heap
//! allocation modes) for end-to-end route benchmarking and fixed-camera
//! RGB / EntityId / Depth / Normal image parity checks without duplicating
//! DirectStorage, GDeflate, or dual-fence slot retirement code.

use anyhow::{anyhow, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;

use windows::core::PCWSTR;
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::{
    ID3D12Device, ID3D12Fence, ID3D12Resource, D3D12_FENCE_FLAG_NONE, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_TYPE_UPLOAD, D3D12_RANGE, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_GENERIC_READ,
};
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

use crate::backends::StoragePathKind;
use crate::dstorage::{
    decode_compression_support, DStorageFactory, DStorageFile, DStorageQueue, DStorageStatusArray,
    FileToBufferRequest, GDeflateCodec, ProbeConfig, DSTORAGE_COMPRESSION_DEFAULT,
    DSTORAGE_COMPRESSION_FORMAT_GDEFLATE, DSTORAGE_COMPRESSION_FORMAT_NONE,
    DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK, DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK,
    DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED, DSTORAGE_MAX_QUEUE_CAPACITY,
    DSTORAGE_PRIORITY_NORMAL,
};
use crate::dx12::{buffer_desc, heap_props, set_d3d_name};
use crate::pack::{
    write_pack, BlockCompressor, DeflateFallbackCodec, MeshletPack, PackCompression, PackPageEntry,
};
use crate::page::{load_vpage_directory, validate_meshlet_page, CLUSTER_BYTES, PAGE_BYTES};
use crate::pool::{AllocationMode, DualPlacedPagePools, PlacedSlotLease, PoolHeapKind, PoolStats};
use crate::tracker::{DualFence, DualFenceRetirement, PageRequestId};

// ---------------------------------------------------------------------------
// Wave 2 VMPK Pack Builder Helper (for `vectis-baker` / `vectis-cli`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VmpkBuildSummary {
    pub world_revision: String,
    pub page_count: usize,
    pub uncompressed_pack_path: PathBuf,
    pub compressed_pack_path: PathBuf,
    pub compression_kind: PackCompression,
    pub total_uncompressed_bytes: u64,
    pub total_compressed_payload_bytes: u64,
    pub compression_ratio: f64,
}

/// Builds `VMPK` archives directly from an existing Vectis `shared/meshlets`
/// directory (`<sha256>.vpage`), keying every TOC entry by the exact SHA-256
/// page hash stored in `vectis_render::scene::Library::mesh_pages`.
pub struct VmpkPackBuilder {
    meshlets_dir: PathBuf,
    out_dir: PathBuf,
    world_revision: String,
    probe_config: ProbeConfig,
}

impl VmpkPackBuilder {
    pub fn from_meshlets_dir(
        meshlets_dir: impl Into<PathBuf>,
        out_dir: impl Into<PathBuf>,
        world_revision: impl Into<String>,
    ) -> Self {
        Self {
            meshlets_dir: meshlets_dir.into(),
            out_dir: out_dir.into(),
            world_revision: world_revision.into(),
            probe_config: ProbeConfig::default(),
        }
    }

    pub fn with_probe_config(mut self, config: ProbeConfig) -> Self {
        self.probe_config = config;
        self
    }

    pub fn build(self) -> Result<VmpkBuildSummary> {
        let pages = load_vpage_directory(&self.meshlets_dir)?;
        fs::create_dir_all(&self.out_dir)?;

        let raw_path = self.out_dir.join("meshlets_uncompressed.vmpk");
        let raw_pack = write_pack(&raw_path, &self.world_revision, &pages, None)?;

        let comp_path = self.out_dir.join("meshlets_compressed.vmpk");
        let (comp_pack, compression_kind) =
            match GDeflateCodec::new(&self.probe_config, 0, DSTORAGE_COMPRESSION_DEFAULT) {
                Ok(gdeflate) => (
                    write_pack(&comp_path, &self.world_revision, &pages, Some(&gdeflate))?,
                    PackCompression::GDeflate,
                ),
                Err(_) => {
                    let fallback = DeflateFallbackCodec;
                    (
                        write_pack(&comp_path, &self.world_revision, &pages, Some(&fallback))?,
                        PackCompression::DeflateFallback,
                    )
                }
            };

        let uncomp_bytes = raw_pack.total_uncompressed_bytes();
        let comp_bytes = comp_pack.total_stored_payload_bytes();
        let ratio = if comp_bytes > 0 {
            uncomp_bytes as f64 / comp_bytes as f64
        } else {
            1.0
        };

        Ok(VmpkBuildSummary {
            world_revision: self.world_revision,
            page_count: pages.len(),
            uncompressed_pack_path: raw_path,
            compressed_pack_path: comp_path,
            compression_kind,
            total_uncompressed_bytes: uncomp_bytes,
            total_compressed_payload_bytes: comp_bytes,
            compression_ratio: ratio,
        })
    }
}

// ---------------------------------------------------------------------------
// Wave 2 Minimal `MeshPageProvider` Trait (for `vectis-rhi-dx12/src/city/mesh.rs`)
// ---------------------------------------------------------------------------

/// One meshlet page fetch request matching `vectis-rhi-dx12/src/city/mesh.rs`
/// extended with M17 request-tracking fields.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MeshPageRequest {
    pub world_revision: String,
    pub chunk: [i32; 2],
    /// Exact `<sha256>` hash from `Library::mesh_pages[key][id]`.
    pub page_hash: String,
    pub generation: u64,
    pub priority: i32,
    /// Optional 64-bit tag for DirectStorage `CancelRequestsWithTag`.
    pub cancellation_tag: u64,
}

impl MeshPageRequest {
    pub fn new(
        world_revision: impl Into<String>,
        chunk: [i32; 2],
        page_hash: impl Into<String>,
        generation: u64,
        priority: i32,
        revision_epoch: u32,
    ) -> Self {
        Self {
            world_revision: world_revision.into(),
            chunk,
            page_hash: page_hash.into(),
            generation,
            priority,
            cancellation_tag: PageRequestId::cancellation_tag(revision_epoch, generation),
        }
    }
}

/// GPU-ready meshlet page returned to `vectis-rhi-dx12/src/city/mesh.rs`.
/// Ready for `CreateShaderResourceView` (`DXGI_FORMAT_R32_TYPELESS`, `RAW`).
pub struct LoadedMeshPage {
    pub page_hash: String,
    pub resource: ID3D12Resource,
    pub byte_len: usize,
    pub clusters: u32,
    pub aligned_bytes: u64,
    /// Present when backed by `AllocationMode::PooledPlacedHeap`. Caller must
    /// pass this lease to `MeshPageProvider::retire_slot` on eviction/drop.
    pub slot: Option<PlacedSlotLease>,
}

/// Result of one batch fetch from a `MeshPageProvider`.
pub struct MeshPageBatch {
    pub pages: Vec<LoadedMeshPage>,
    /// If `Some((fence, value))`, the renderer's direct/graphics command queue
    /// MUST execute `graphics_queue.Wait(&fence, value)` before drawing any page
    /// in this batch, and record `storage = value` in its `DualFence` retirement.
    pub storage_fence: Option<(ID3D12Fence, u64)>,
    pub disk_read_bytes: u64,
    pub uncompressed_bytes: u64,
    pub actual_backend: String,
    pub gpu_decompression_used: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProviderCapability {
    pub path: StoragePathKind,
    pub covered: bool,
    pub gpu_decompression_used: bool,
    pub actual_backend: String,
    pub fallback_reason: Option<String>,
    pub allocation_mode: AllocationMode,
}

/// Minimal integration interface for `crates/vectis-rhi-dx12/src/city/mesh.rs`.
pub trait MeshPageProvider {
    fn kind(&self) -> StoragePathKind;
    fn capability(&self) -> ProviderCapability;

    /// Fetch a batch of meshlet pages into GPU-readable `ID3D12Resource`s.
    /// Pages are returned in exact request order (`mesh.rs` canonical order).
    fn fetch_pages(
        &mut self,
        device: &ID3D12Device,
        requests: &[MeshPageRequest],
    ) -> Result<MeshPageBatch>;

    /// Cancel in-flight storage requests matching `(tag & mask) == value`.
    fn cancel_requests(&mut self, mask: u64, value: u64);

    /// Enqueue a placed-heap slot for deferred retirement until BOTH storage
    /// and graphics fences pass `fences`.
    fn retire_slot(&mut self, slot: PlacedSlotLease, fences: DualFence);

    /// Reclaim all retired placed-heap slots whose `storage` fence (polled
    /// internally) AND `graphics` fence (`completed_graphics_fence`) completed.
    /// Returns the number of reclaimed bytes.
    fn collect_retired(&mut self, completed_graphics_fence: u64) -> Result<u64>;

    fn pending_retire_bytes(&self) -> u64;
    fn pool_stats(&self) -> Option<PoolStats>;
}

// ---------------------------------------------------------------------------
// Concrete Implementation Covering All 5 Paths & Both Allocation Modes
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ProviderConfig {
    pub path: StoragePathKind,
    pub allocation_mode: AllocationMode,
    pub loose_meshlets_dir: PathBuf,
    pub uncompressed_pack_path: Option<PathBuf>,
    pub compressed_pack_path: Option<PathBuf>,
    pub cpu_workers: usize,
    pub probe_config: ProbeConfig,
    /// When true, mark the GPU device as software so GPU decompression stays uncovered.
    pub is_software_adapter: bool,
    /// Pre-check compressed payload SHA-256 before GPU GDeflate enqueue (for fault tests).
    pub preverify_compressed_before_gpu: bool,
}

pub struct VectisMeshPageProvider {
    config: ProviderConfig,
    capability: ProviderCapability,
    storage_fence: ID3D12Fence,
    storage_fence_value: u64,
    storage_event: HANDLE,
    pools: Option<DualPlacedPagePools>,
    retired_slots: DualFenceRetirement<PlacedSlotLease>,
    uncompressed_pack: Option<(MeshletPack, Arc<File>)>,
    compressed_pack: Option<(MeshletPack, Arc<File>)>,
    _ds_factory: Option<DStorageFactory>,
    ds_queue: Option<DStorageQueue>,
    ds_status: Option<DStorageStatusArray>,
    ds_status_cursor: u32,
    ds_file: Option<DStorageFile>,
}

impl VectisMeshPageProvider {
    pub fn open(device: &ID3D12Device, config: ProviderConfig) -> Result<Self> {
        let storage_fence: ID3D12Fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .context("CreateFence(MeshPageProvider::storage_fence)")?;
        set_d3d_name(&storage_fence, "VectisM17::ProviderStorageFence");
        let storage_event = unsafe { CreateEventW(None, false, false, PCWSTR::null()) }
            .context("CreateEventW(MeshPageProvider::storage_event)")?;

        let pools = match config.allocation_mode {
            AllocationMode::CommittedPerPage => None,
            AllocationMode::PooledPlacedHeap { capacity_slots } => {
                Some(DualPlacedPagePools::new(capacity_slots))
            }
        };

        let uncompressed_pack = if let Some(ref p) = config.uncompressed_pack_path {
            if p.is_file() {
                let pack = MeshletPack::open(p)?;
                let file = Arc::new(File::open(p)?);
                Some((pack, file))
            } else {
                None
            }
        } else {
            None
        };

        let compressed_pack = if let Some(ref p) = config.compressed_pack_path {
            if p.is_file() {
                let pack = MeshletPack::open(p)?;
                let file = Arc::new(File::open(p)?);
                Some((pack, file))
            } else {
                None
            }
        } else {
            None
        };

        let mut ds_factory = None;
        let mut ds_queue = None;
        let mut ds_status = None;
        let mut ds_file = None;

        let capability = match config.path {
            StoragePathKind::LooseFiles => ProviderCapability {
                path: config.path,
                covered: true,
                gpu_decompression_used: false,
                actual_backend: "win32_loose_vpage_cpu_upload".into(),
                fallback_reason: None,
                allocation_mode: config.allocation_mode,
            },
            StoragePathKind::PlainPackCpu => {
                ensure!(
                    uncompressed_pack.is_some(),
                    "PlainPackCpu requires uncompressed_pack_path"
                );
                ProviderCapability {
                    path: config.path,
                    covered: true,
                    gpu_decompression_used: false,
                    actual_backend: "vmpk_uncompressed_seek_read_cpu_upload".into(),
                    fallback_reason: None,
                    allocation_mode: config.allocation_mode,
                }
            }
            StoragePathKind::CompressedPackCpu => {
                let (pack, _) = compressed_pack
                    .as_ref()
                    .context("CompressedPackCpu requires compressed_pack_path")?;
                let backend = match pack.toc.pack_compression {
                    PackCompression::GDeflate => "vmpk_gdeflate_cpu_codec_upload",
                    PackCompression::DeflateFallback => "vmpk_deflate_fallback_cpu_upload",
                    PackCompression::None => "vmpk_uncompressed_cpu_upload",
                };
                ProviderCapability {
                    path: config.path,
                    covered: true,
                    gpu_decompression_used: false,
                    actual_backend: backend.into(),
                    fallback_reason: None,
                    allocation_mode: config.allocation_mode,
                }
            }
            StoragePathKind::DirectStorageUncompressed => {
                let Some((pack, _)) = uncompressed_pack.as_ref() else {
                    return Err(anyhow!(
                        "DirectStorageUncompressed requires uncompressed_pack_path"
                    ));
                };
                match open_dstorage_for_file(device, &config.probe_config, &pack.path) {
                    Ok((factory, queue, status, file)) => {
                        ds_factory = Some(factory);
                        ds_queue = Some(queue);
                        ds_status = Some(status);
                        ds_file = Some(file);
                        ProviderCapability {
                            path: config.path,
                            covered: true,
                            gpu_decompression_used: false,
                            actual_backend: "directstorage_1_4_file_to_default_buffer".into(),
                            fallback_reason: None,
                            allocation_mode: config.allocation_mode,
                        }
                    }
                    Err(reason) => ProviderCapability {
                        path: config.path,
                        covered: false,
                        gpu_decompression_used: false,
                        actual_backend: "uncovered_directstorage_unavailable".into(),
                        fallback_reason: Some(reason.to_string()),
                        allocation_mode: config.allocation_mode,
                    },
                }
            }
            StoragePathKind::CompressedPackGpu => {
                let Some((pack, _)) = compressed_pack.as_ref() else {
                    return Err(anyhow!("CompressedPackGpu requires compressed_pack_path"));
                };
                if pack.toc.pack_compression != PackCompression::GDeflate {
                    ProviderCapability {
                        path: config.path,
                        covered: false,
                        gpu_decompression_used: false,
                        actual_backend: "uncovered_non_gdeflate_pack".into(),
                        fallback_reason: Some(format!(
                            "pack compression is {:?}, not GDeflate",
                            pack.toc.pack_compression
                        )),
                        allocation_mode: config.allocation_mode,
                    }
                } else if config.is_software_adapter {
                    ProviderCapability {
                        path: config.path,
                        covered: false,
                        gpu_decompression_used: false,
                        actual_backend: "uncovered_software_adapter".into(),
                        fallback_reason: Some(
                            "software adapter does not qualify as hardware GPU decompression"
                                .into(),
                        ),
                        allocation_mode: config.allocation_mode,
                    }
                } else {
                    match open_dstorage_for_file(device, &config.probe_config, &pack.path) {
                        Ok((factory, queue, status, file)) => {
                            let bits =
                                queue.get_compression_support(DSTORAGE_COMPRESSION_FORMAT_GDEFLATE);
                            let has_gpu = (bits
                                & (DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED
                                    | DSTORAGE_COMPRESSION_SUPPORT_GPU_FALLBACK))
                                != 0;
                            let cpu_fb = (bits & DSTORAGE_COMPRESSION_SUPPORT_CPU_FALLBACK) != 0;
                            if has_gpu && !cpu_fb {
                                let backend =
                                    if bits & DSTORAGE_COMPRESSION_SUPPORT_GPU_OPTIMIZED != 0 {
                                        "directstorage_1_4_gdeflate_gpu_optimized"
                                    } else {
                                        "directstorage_1_4_gdeflate_gpu_fallback_shader"
                                    };
                                ds_factory = Some(factory);
                                ds_queue = Some(queue);
                                ds_status = Some(status);
                                ds_file = Some(file);
                                ProviderCapability {
                                    path: config.path,
                                    covered: true,
                                    gpu_decompression_used: true,
                                    actual_backend: backend.into(),
                                    fallback_reason: None,
                                    allocation_mode: config.allocation_mode,
                                }
                            } else {
                                ProviderCapability {
                                    path: config.path,
                                    covered: false,
                                    gpu_decompression_used: false,
                                    actual_backend: "uncovered_gpu_decompression_cpu_fallback".into(),
                                    fallback_reason: Some(format!(
                                        "DirectStorage GetCompressionSupport(GDEFLATE)=0x{bits:x} {:?}",
                                        decode_compression_support(bits)
                                    )),
                                    allocation_mode: config.allocation_mode,
                                }
                            }
                        }
                        Err(reason) => ProviderCapability {
                            path: config.path,
                            covered: false,
                            gpu_decompression_used: false,
                            actual_backend: "uncovered_directstorage_unavailable".into(),
                            fallback_reason: Some(reason.to_string()),
                            allocation_mode: config.allocation_mode,
                        },
                    }
                }
            }
        };

        Ok(Self {
            config,
            capability,
            storage_fence,
            storage_fence_value: 0,
            storage_event,
            pools,
            retired_slots: DualFenceRetirement::default(),
            uncompressed_pack,
            compressed_pack,
            _ds_factory: ds_factory,
            ds_queue,
            ds_status,
            ds_status_cursor: 0,
            ds_file,
        })
    }

    pub fn completed_storage_fence(&self) -> u64 {
        unsafe { self.storage_fence.GetCompletedValue() }
    }

    pub fn current_storage_fence(&self) -> u64 {
        self.storage_fence_value
    }

    /// Wait for the provider's internal storage fence to reach `target`.
    pub fn wait_storage_fence(&self, target: u64, timeout_ms: u32) -> Result<()> {
        if target == 0 {
            return Ok(());
        }
        unsafe {
            if self.storage_fence.GetCompletedValue() < target {
                self.storage_fence
                    .SetEventOnCompletion(target, self.storage_event)
                    .context("SetEventOnCompletion(ProviderStorageFence)")?;
                let status = WaitForSingleObject(self.storage_event, timeout_ms);
                ensure!(
                    status == WAIT_OBJECT_0 && self.storage_fence.GetCompletedValue() >= target,
                    "timeout waiting for provider storage fence {target}"
                );
            }
        }
        Ok(())
    }

    fn alloc_upload(
        &mut self,
        device: &ID3D12Device,
        data: &[u8],
        name: &str,
    ) -> Result<(ID3D12Resource, u64, Option<PlacedSlotLease>)> {
        if let Some(ref mut pools) = self.pools {
            let pool = pools.upload_pool(device)?;
            let (lease, resource) = pool.try_acquire().context(
                "placed upload pool exhausted (all 64 KiB slots active or pending dual-fence retirement)",
            )?;
            pool.write_upload_slot(lease, data)?;
            Ok((resource, PAGE_BYTES as u64, Some(lease)))
        } else {
            let resource = create_committed_upload(device, data, name)?;
            let desc = unsafe { resource.GetDesc() };
            let aligned = unsafe { device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes };
            Ok((resource, aligned, None))
        }
    }

    fn alloc_default(
        &mut self,
        device: &ID3D12Device,
        byte_len: u64,
        name: &str,
    ) -> Result<(ID3D12Resource, u64, Option<PlacedSlotLease>)> {
        if let Some(ref mut pools) = self.pools {
            let pool = pools.default_pool(device)?;
            let (lease, resource) = pool.try_acquire().context(
                "placed default pool exhausted (all 64 KiB slots active or pending dual-fence retirement)",
            )?;
            Ok((resource, PAGE_BYTES as u64, Some(lease)))
        } else {
            let resource = create_committed_default(device, byte_len, name)?;
            let desc = unsafe { resource.GetDesc() };
            let aligned = unsafe { device.GetResourceAllocationInfo(0, &[desc]).SizeInBytes };
            Ok((resource, aligned, None))
        }
    }
}

impl MeshPageProvider for VectisMeshPageProvider {
    fn kind(&self) -> StoragePathKind {
        self.config.path
    }

    fn capability(&self) -> ProviderCapability {
        self.capability.clone()
    }

    fn fetch_pages(
        &mut self,
        device: &ID3D12Device,
        requests: &[MeshPageRequest],
    ) -> Result<MeshPageBatch> {
        ensure!(
            self.capability.covered,
            "MeshPageProvider {:?} is uncovered: {}",
            self.config.path,
            self.capability
                .fallback_reason
                .as_deref()
                .unwrap_or("unavailable")
        );
        if requests.is_empty() {
            return Ok(MeshPageBatch {
                pages: Vec::new(),
                storage_fence: None,
                disk_read_bytes: 0,
                uncompressed_bytes: 0,
                actual_backend: self.capability.actual_backend.clone(),
                gpu_decompression_used: self.capability.gpu_decompression_used,
            });
        }

        match self.config.path {
            StoragePathKind::LooseFiles
            | StoragePathKind::PlainPackCpu
            | StoragePathKind::CompressedPackCpu => {
                let workers = self.config.cpu_workers.clamp(1, 8);
                let chunk_size = requests.len().div_ceil(workers).max(1);
                let path = self.config.path;
                let loose_dir = &self.config.loose_meshlets_dir;
                let raw_pack = self.uncompressed_pack.as_ref();
                let comp_pack = self.compressed_pack.as_ref();
                let probe_cfg = &self.config.probe_config;

                type DecodedPage = Result<(String, Vec<u8>, u64, u32)>;
                let mut decoded: Vec<DecodedPage> = Vec::with_capacity(requests.len());

                thread::scope(|scope| {
                    let mut handles = Vec::new();
                    for slice in requests.chunks(chunk_size) {
                        handles.push(scope.spawn(move || {
                            let mut codec = if path == StoragePathKind::CompressedPackCpu
                                && comp_pack.is_some_and(|(p, _)| {
                                    p.toc.pack_compression == PackCompression::GDeflate
                                }) {
                                GDeflateCodec::new(probe_cfg, 1, DSTORAGE_COMPRESSION_DEFAULT).ok()
                            } else {
                                None
                            };
                            let mut out = Vec::with_capacity(slice.len());
                            for req in slice {
                                out.push(decode_provider_cpu_page(
                                    path,
                                    loose_dir,
                                    raw_pack,
                                    comp_pack,
                                    codec.as_mut(),
                                    &req.page_hash,
                                ));
                            }
                            out
                        }));
                    }
                    for h in handles {
                        decoded.extend(h.join().expect("provider cpu worker panicked"));
                    }
                });

                let mut pages = Vec::with_capacity(requests.len());
                let mut disk_read_bytes = 0u64;
                let mut uncompressed_bytes = 0u64;
                for item in decoded {
                    let (hash, bytes, disk_bytes, clusters) = item?;
                    let byte_len = bytes.len();
                    let (resource, aligned_bytes, slot) =
                        self.alloc_upload(device, &bytes, &hash)?;
                    disk_read_bytes += disk_bytes;
                    uncompressed_bytes += byte_len as u64;
                    pages.push(LoadedMeshPage {
                        page_hash: hash,
                        resource,
                        byte_len,
                        clusters,
                        aligned_bytes,
                        slot,
                    });
                }

                self.storage_fence_value += 1;
                let fence_val = self.storage_fence_value;
                unsafe { self.storage_fence.Signal(fence_val) }?;

                Ok(MeshPageBatch {
                    pages,
                    storage_fence: Some((self.storage_fence.clone(), fence_val)),
                    disk_read_bytes,
                    uncompressed_bytes,
                    actual_backend: self.capability.actual_backend.clone(),
                    gpu_decompression_used: false,
                })
            }
            StoragePathKind::DirectStorageUncompressed | StoragePathKind::CompressedPackGpu => {
                let compressed = self.config.path == StoragePathKind::CompressedPackGpu;
                let pack_entries: Vec<PackPageEntry> = {
                    let (pack, comp_file) = if compressed {
                        self.compressed_pack
                            .as_ref()
                            .context("compressed pack missing")?
                    } else {
                        self.uncompressed_pack
                            .as_ref()
                            .context("uncompressed pack missing")?
                    };
                    let mut list = Vec::with_capacity(requests.len());
                    for req in requests {
                        let entry = pack.entry(&req.page_hash)?.clone();
                        if compressed && self.config.preverify_compressed_before_gpu {
                            let raw = MeshletPack::read_stored_bytes(comp_file, &entry)?;
                            MeshletPack::verify_stored_slice(&entry, &raw)?;
                        }
                        list.push(entry);
                    }
                    list
                };

                let mut pages = Vec::with_capacity(requests.len());
                let mut disk_read_bytes = 0u64;
                let mut uncompressed_bytes = 0u64;

                for (req, entry) in requests.iter().zip(pack_entries) {
                    let (resource, aligned_bytes, slot) = self.alloc_default(
                        device,
                        u64::from(entry.uncompressed_size),
                        &req.page_hash,
                    )?;
                    let comp_fmt = match (compressed, entry.entry_compression) {
                        (true, PackCompression::GDeflate) => DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
                        _ => DSTORAGE_COMPRESSION_FORMAT_NONE,
                    };
                    let status_slot = self.ds_status_cursor;
                    self.ds_status_cursor = (self.ds_status_cursor + 1) % 2048;

                    let queue = self
                        .ds_queue
                        .as_ref()
                        .context("DirectStorage queue missing")?;
                    let ds_file = self
                        .ds_file
                        .as_ref()
                        .context("DirectStorage file missing")?;
                    let status = self
                        .ds_status
                        .as_ref()
                        .context("DirectStorage status missing")?;

                    queue.enqueue_file_to_buffer(&FileToBufferRequest {
                        file: ds_file,
                        file_offset: entry.offset,
                        source_size: entry.stored_size,
                        dest_buffer: &resource,
                        dest_offset: 0,
                        uncompressed_size: entry.uncompressed_size,
                        compression_format: comp_fmt,
                        cancellation_tag: req.cancellation_tag,
                    });
                    queue.enqueue_status(status, status_slot);

                    disk_read_bytes += u64::from(entry.stored_size);
                    uncompressed_bytes += u64::from(entry.uncompressed_size);
                    pages.push(LoadedMeshPage {
                        page_hash: req.page_hash.clone(),
                        resource,
                        byte_len: entry.uncompressed_size as usize,
                        clusters: (entry.uncompressed_size as usize / CLUSTER_BYTES) as u32,
                        aligned_bytes,
                        slot,
                    });
                }

                self.storage_fence_value += 1;
                let fence_val = self.storage_fence_value;
                let queue = self.ds_queue.as_ref().unwrap();
                queue.enqueue_signal(&self.storage_fence, fence_val);
                queue.submit();

                Ok(MeshPageBatch {
                    pages,
                    storage_fence: Some((self.storage_fence.clone(), fence_val)),
                    disk_read_bytes,
                    uncompressed_bytes,
                    actual_backend: self.capability.actual_backend.clone(),
                    gpu_decompression_used: self.capability.gpu_decompression_used,
                })
            }
        }
    }

    fn cancel_requests(&mut self, mask: u64, value: u64) {
        if let Some(ref queue) = self.ds_queue {
            queue.cancel_requests_with_tag(mask, value);
        }
    }

    fn retire_slot(&mut self, slot: PlacedSlotLease, fences: DualFence) {
        self.retired_slots.enqueue(fences, slot.byte_size, slot);
    }

    fn collect_retired(&mut self, completed_graphics_fence: u64) -> Result<u64> {
        let completed = DualFence::new(self.completed_storage_fence(), completed_graphics_fence);
        let freed = self.retired_slots.collect(completed);
        let mut reclaimed = 0u64;
        for lease in freed {
            reclaimed += lease.byte_size;
            if let Some(ref mut pools) = self.pools {
                pools.release(lease)?;
            }
        }
        Ok(reclaimed)
    }

    fn pending_retire_bytes(&self) -> u64 {
        self.retired_slots.pending_bytes()
    }

    fn pool_stats(&self) -> Option<PoolStats> {
        let kind = match self.config.path {
            StoragePathKind::DirectStorageUncompressed | StoragePathKind::CompressedPackGpu => {
                PoolHeapKind::Default
            }
            _ => PoolHeapKind::Upload,
        };
        self.pools.as_ref().and_then(|p| p.stats(kind))
    }
}

impl Drop for VectisMeshPageProvider {
    fn drop(&mut self) {
        let _ = self.wait_storage_fence(self.storage_fence_value, 30_000);
        unsafe {
            if !self.storage_event.is_invalid() && !self.storage_event.0.is_null() {
                let _ = CloseHandle(self.storage_event);
            }
        }
    }
}

fn open_dstorage_for_file(
    device: &ID3D12Device,
    probe_config: &ProbeConfig,
    pack_path: &Path,
) -> Result<(
    DStorageFactory,
    DStorageQueue,
    DStorageStatusArray,
    DStorageFile,
)> {
    let (factory, _, _) = DStorageFactory::open(probe_config)?;
    let _ = factory.set_staging_buffer_size(32 * 1024 * 1024);
    let queue = factory.create_file_queue(
        device,
        DSTORAGE_MAX_QUEUE_CAPACITY,
        DSTORAGE_PRIORITY_NORMAL,
        "VectisM17::ProviderQueue",
    )?;
    let status = factory.create_status_array(2048, "VectisM17::ProviderStatus")?;
    let file = factory.open_file(pack_path)?;
    Ok((factory, queue, status, file))
}

fn decode_provider_cpu_page(
    path: StoragePathKind,
    loose_dir: &Path,
    raw_pack: Option<&(MeshletPack, Arc<File>)>,
    comp_pack: Option<&(MeshletPack, Arc<File>)>,
    codec: Option<&mut GDeflateCodec>,
    page_hash: &str,
) -> Result<(String, Vec<u8>, u64, u32)> {
    match path {
        StoragePathKind::LooseFiles => {
            let file_path = loose_dir.join(format!("{page_hash}.vpage"));
            let data = fs::read(&file_path)
                .with_context(|| format!("read loose page {}", file_path.display()))?;
            let disk_bytes = data.len() as u64;
            let valid = validate_meshlet_page(Some(page_hash), &data)?;
            Ok((valid.sha256, data, disk_bytes, valid.clusters))
        }
        StoragePathKind::PlainPackCpu => {
            let (pack, file) = raw_pack.context("uncompressed pack not opened")?;
            let entry = pack.entry(page_hash)?;
            let data = MeshletPack::read_stored_bytes(file, entry)?;
            let disk_bytes = data.len() as u64;
            let valid = validate_meshlet_page(Some(page_hash), &data)?;
            Ok((valid.sha256, data, disk_bytes, valid.clusters))
        }
        StoragePathKind::CompressedPackCpu => {
            let (pack, file) = comp_pack.context("compressed pack not opened")?;
            let entry = pack.entry(page_hash)?;
            let stored = MeshletPack::read_stored_bytes(file, entry)?;
            let disk_bytes = stored.len() as u64;
            MeshletPack::verify_stored_slice(entry, &stored)?;
            let decoded = match entry.entry_compression {
                PackCompression::None => stored,
                PackCompression::GDeflate => {
                    let c = codec.context("GDeflate CPU codec unavailable")?;
                    c.decompress(&stored, entry.uncompressed_size as usize)?
                }
                PackCompression::DeflateFallback => {
                    DeflateFallbackCodec.decompress(&stored, entry.uncompressed_size as usize)?
                }
            };
            let valid = validate_meshlet_page(Some(page_hash), &decoded)?;
            Ok((valid.sha256, decoded, disk_bytes, valid.clusters))
        }
        StoragePathKind::DirectStorageUncompressed | StoragePathKind::CompressedPackGpu => {
            unreachable!()
        }
    }
}

fn create_committed_upload(
    device: &ID3D12Device,
    data: &[u8],
    name: &str,
) -> Result<ID3D12Resource> {
    let desc = buffer_desc(data.len() as u64);
    let props = heap_props(D3D12_HEAP_TYPE_UPLOAD);
    let mut res: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            None,
            &mut res,
        )
    }
    .with_context(|| format!("CreateCommittedResource(UPLOAD, {name})"))?;
    let res = res.context("null committed upload buffer")?;
    set_d3d_name(&res, name);

    let mut mapped = std::ptr::null_mut();
    let range = D3D12_RANGE { Begin: 0, End: 0 };
    unsafe {
        res.Map(0, Some(&range), Some(&mut mapped))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast::<u8>(), data.len());
        res.Unmap(0, None);
    }
    Ok(res)
}

fn create_committed_default(
    device: &ID3D12Device,
    byte_len: u64,
    name: &str,
) -> Result<ID3D12Resource> {
    let desc = buffer_desc(byte_len);
    let props = heap_props(D3D12_HEAP_TYPE_DEFAULT);
    let mut res: Option<ID3D12Resource> = None;
    unsafe {
        device.CreateCommittedResource(
            &props,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut res,
        )
    }
    .with_context(|| format!("CreateCommittedResource(DEFAULT, {name})"))?;
    let res = res.context("null committed default buffer")?;
    set_d3d_name(&res, name);
    Ok(res)
}
