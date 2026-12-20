//! Five-way meshlet page storage evaluation over one identical page batch:
//! 1. LooseFiles                — scatter `.vpage` reads (V0.2 baseline)
//! 2. PlainPackCpu              — uncompressed `VMPK` archive, CPU seek_read + upload
//! 3. DirectStorageUncompressed — uncompressed `VMPK` archive via DirectStorage -> GPU
//! 4. CompressedPackCpu         — compressed `VMPK` archive, CPU GDeflate (or fallback) + upload
//! 5. CompressedPackGpu         — SAME compressed `VMPK` archive via DirectStorage GPU GDeflate

use anyhow::{anyhow, ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::dstorage::{
    probe_directstorage, DStorageFactory, DStorageFile, DStorageQueue, DStorageStatusArray,
    DirectStorageProbeReport, FileToBufferRequest, GDeflateCodec, ProbeConfig,
    DSTORAGE_COMPRESSION_DEFAULT, DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
    DSTORAGE_COMPRESSION_FORMAT_NONE, DSTORAGE_MAX_QUEUE_CAPACITY, DSTORAGE_PRIORITY_NORMAL,
};
use crate::dx12::EvalDx12;
use crate::pack::{
    write_loose_pages, write_pack, BlockCompressor, DeflateFallbackCodec, MeshletPack,
    PackCompression, PackPageEntry,
};
use crate::page::{validate_meshlet_page, MeshletPageFixture, PAGE_BYTES};
use crate::pool::{AllocationMode, DualPlacedPagePools, PlacedSlotLease, PoolHeapKind};
use crate::tracker::{
    AcceptOutcome, DualFence, FaultInjection, LatencyDistribution, PageRequestId, RequestTracker,
    TrackerCounters,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StoragePathKind {
    LooseFiles,
    PlainPackCpu,
    DirectStorageUncompressed,
    CompressedPackCpu,
    CompressedPackGpu,
}

impl StoragePathKind {
    pub const ALL: [Self; 5] = [
        Self::LooseFiles,
        Self::PlainPackCpu,
        Self::DirectStorageUncompressed,
        Self::CompressedPackCpu,
        Self::CompressedPackGpu,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Self::LooseFiles => "1_loose_files",
            Self::PlainPackCpu => "2_plain_pack_cpu",
            Self::DirectStorageUncompressed => "3_directstorage_uncompressed",
            Self::CompressedPackCpu => "4_compressed_pack_cpu",
            Self::CompressedPackGpu => "5_compressed_pack_gpu",
        }
    }
}

/// On-disk materialization of ONE identical batch of meshlet pages across
/// loose files, uncompressed pack, and compressed pack.
pub struct StorageDataset {
    pub root: PathBuf,
    pub world_revision: String,
    pub pages: Vec<MeshletPageFixture>,
    pub page_index: BTreeMap<String, usize>,
    pub loose_paths: BTreeMap<String, PathBuf>,
    pub uncompressed_pack: MeshletPack,
    pub compressed_pack: MeshletPack,
    pub compression_kind: PackCompression,
}

impl StorageDataset {
    pub fn build(
        root: &Path,
        world_revision: impl Into<String>,
        pages: Vec<MeshletPageFixture>,
        probe_config: &ProbeConfig,
    ) -> Result<Self> {
        ensure!(
            !pages.is_empty(),
            "StorageDataset requires at least one page"
        );
        let world_revision = world_revision.into();
        fs::create_dir_all(root)?;

        let loose_dir = root.join("loose_meshlets");
        let loose_paths = write_loose_pages(&loose_dir, &pages)?;

        let raw_pack_path = root.join("meshlets_uncompressed.vmpk");
        let uncompressed_pack = write_pack(&raw_pack_path, &world_revision, &pages, None)?;

        // Prefer real DirectStorage GDeflate codec so Path 4 (CPU) and Path 5 (GPU)
        // decompress the EXACT same GDeflate pack on disk. Fall back to RFC 1951
        // deflate ONLY when DirectStorage DLL is absent.
        let comp_pack_path = root.join("meshlets_compressed.vmpk");
        let (compressed_pack, compression_kind) =
            match GDeflateCodec::new(probe_config, 0, DSTORAGE_COMPRESSION_DEFAULT) {
                Ok(gdeflate) => {
                    let pack =
                        write_pack(&comp_pack_path, &world_revision, &pages, Some(&gdeflate))?;
                    (pack, PackCompression::GDeflate)
                }
                Err(_) => {
                    let fallback = DeflateFallbackCodec;
                    let pack =
                        write_pack(&comp_pack_path, &world_revision, &pages, Some(&fallback))?;
                    (pack, PackCompression::DeflateFallback)
                }
            };

        let mut page_index = BTreeMap::new();
        for (i, p) in pages.iter().enumerate() {
            page_index.insert(p.page_id.clone(), i);
        }

        Ok(Self {
            root: root.to_path_buf(),
            world_revision,
            pages,
            page_index,
            loose_paths,
            uncompressed_pack,
            compressed_pack,
            compression_kind,
        })
    }

    pub fn page(&self, page_id: &str) -> Result<&MeshletPageFixture> {
        let &idx = self
            .page_index
            .get(page_id)
            .with_context(|| format!("unknown page_id {page_id}"))?;
        Ok(&self.pages[idx])
    }

    pub fn total_uncompressed_bytes(&self) -> u64 {
        self.pages.iter().map(|p| p.bytes.len() as u64).sum()
    }

    pub fn compression_ratio(&self) -> f64 {
        let comp = self.compressed_pack.total_stored_payload_bytes();
        if comp == 0 {
            1.0
        } else {
            self.total_uncompressed_bytes() as f64 / comp as f64
        }
    }
}

/// GPU-resident meshlet page allocation delivered by any of the 5 storage paths.
pub struct GpuMeshletPage {
    pub page_id: String,
    pub sha256: String,
    pub byte_len: usize,
    pub aligned_bytes: u64,
    pub resource: ID3D12Resource,
    pub storage_fence: u64,
    /// Present when backed by `AllocationMode::PooledPlacedHeap`; must be returned
    /// to the pool ONLY after dual-fence retirement completes.
    pub slot: Option<PlacedSlotLease>,
}

#[derive(Clone, Debug)]
pub struct BatchRunOptions {
    /// Number of pages issued per batch (e.g. 4 for V0.2 real-time budget or 32+ for burst).
    pub batch_size: usize,
    /// Worker thread count for CPU-driven paths (default 4, matching V0.2 `mesh.rs`).
    pub cpu_workers: usize,
    /// Resource allocation strategy: V0.2 committed-per-page vs pooled 2 MiB placed heap.
    pub allocation_mode: AllocationMode,
    /// Read back every GPU buffer and verify byte-for-byte equality against original page bytes.
    pub verify_bytes_byte_for_byte: bool,
    /// Pre-check compressed payload SHA-256 before GPU GDeflate enqueue (prevents GPU TDR
    /// when fault-injecting bitflips; disable during clean pure-throughput runs).
    pub preverify_compressed_before_gpu: bool,
    /// Fault injection hooks (cancellation, out-of-order, queue delays).
    pub faults: FaultInjection,
}

impl Default for BatchRunOptions {
    fn default() -> Self {
        Self {
            batch_size: 4,
            cpu_workers: 4,
            allocation_mode: AllocationMode::CommittedPerPage,
            verify_bytes_byte_for_byte: true,
            preverify_compressed_before_gpu: false,
            faults: FaultInjection::default(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PathBenchmarkReport {
    pub path: StoragePathKind,
    pub allocation_mode: AllocationMode,
    pub covered: bool,
    pub gpu_decompression_used: bool,
    pub actual_backend: String,
    pub fallback_reason: Option<String>,
    pub compression_kind: PackCompression,
    pub requests_issued: usize,
    pub requests_accepted: usize,
    pub requests_failed: usize,
    pub bytes_verified_count: usize,
    pub disk_read_bytes: u64,
    pub uncompressed_bytes: u64,
    pub total_wall_ms: f64,
    pub throughput_mib_s: f64,
    pub effective_uncompressed_mib_s: f64,
    pub request_to_drawable_ms: LatencyDistribution,
    pub peak_resident_bytes: u64,
    pub peak_pending_retire_bytes: u64,
    pub final_resident_bytes: u64,
    pub final_pending_retire_bytes: u64,
    pub pool_acquisitions: u64,
    pub pool_reuses: u64,
    pub tracker_counters: TrackerCounters,
    pub errors: Vec<String>,
}

/// Persistent backend execution state (reuses opened file handles and DirectStorage queue).
pub struct StorageRuntime {
    pub probe: DirectStorageProbeReport,
    pub probe_config: ProbeConfig,
    ds_factory: Option<DStorageFactory>,
    ds_queue: Option<DStorageQueue>,
    ds_status: Option<DStorageStatusArray>,
    ds_raw_file: Option<DStorageFile>,
    ds_comp_file: Option<DStorageFile>,
    raw_file_cpu: Arc<File>,
    comp_file_cpu: Arc<File>,
}

impl StorageRuntime {
    pub fn open(
        dx12: &EvalDx12,
        dataset: &StorageDataset,
        probe_config: ProbeConfig,
    ) -> Result<Self> {
        let probe = probe_directstorage(dx12, &probe_config);
        let raw_file_cpu = Arc::new(
            File::open(&dataset.uncompressed_pack.path)
                .with_context(|| format!("open {}", dataset.uncompressed_pack.path.display()))?,
        );
        let comp_file_cpu = Arc::new(
            File::open(&dataset.compressed_pack.path)
                .with_context(|| format!("open {}", dataset.compressed_pack.path.display()))?,
        );

        let (ds_factory, ds_queue, ds_status, ds_raw_file, ds_comp_file) = if probe.file_queue_ready
        {
            let (factory, _, _) = DStorageFactory::open(&probe_config)?;
            let _ = factory.set_staging_buffer_size(32 * 1024 * 1024);
            let queue = factory.create_file_queue(
                &dx12.device,
                DSTORAGE_MAX_QUEUE_CAPACITY,
                DSTORAGE_PRIORITY_NORMAL,
                "VectisM17::EvalQueue",
            )?;
            let status = factory.create_status_array(2048, "VectisM17::Status")?;
            let raw_f = factory.open_file(&dataset.uncompressed_pack.path)?;
            let comp_f = factory.open_file(&dataset.compressed_pack.path)?;
            (
                Some(factory),
                Some(queue),
                Some(status),
                Some(raw_f),
                Some(comp_f),
            )
        } else {
            (None, None, None, None, None)
        };

        Ok(Self {
            probe,
            probe_config,
            ds_factory,
            ds_queue,
            ds_status,
            ds_raw_file,
            ds_comp_file,
            raw_file_cpu,
            comp_file_cpu,
        })
    }

    pub fn is_path_covered(
        &self,
        path: StoragePathKind,
        dataset: &StorageDataset,
    ) -> (bool, String, Option<String>) {
        match path {
            StoragePathKind::LooseFiles => (true, "win32_loose_vpage_cpu_upload".into(), None),
            StoragePathKind::PlainPackCpu => {
                (true, "vmpk_uncompressed_seek_read_cpu_upload".into(), None)
            }
            StoragePathKind::DirectStorageUncompressed => {
                if self.ds_queue.is_some() && self.ds_raw_file.is_some() {
                    (
                        true,
                        "directstorage_1_4_file_to_default_buffer".into(),
                        None,
                    )
                } else {
                    (
                        false,
                        "uncovered_directstorage_unavailable".into(),
                        Some(
                            self.probe
                                .fallback_reason
                                .clone()
                                .unwrap_or_else(|| "DirectStorage queue unavailable".into()),
                        ),
                    )
                }
            }
            StoragePathKind::CompressedPackCpu => {
                let backend = match dataset.compression_kind {
                    PackCompression::GDeflate => "vmpk_gdeflate_cpu_codec_upload",
                    PackCompression::DeflateFallback => "vmpk_deflate_fallback_cpu_upload",
                    PackCompression::None => "vmpk_uncompressed_cpu_upload",
                };
                (true, backend.into(), None)
            }
            StoragePathKind::CompressedPackGpu => {
                if dataset.compression_kind != PackCompression::GDeflate {
                    return (
                        false,
                        "uncovered_non_gdeflate_pack".into(),
                        Some(format!(
                            "compressed pack uses {:?} instead of GDeflate; DirectStorage GPU decompression requires GDeflate",
                            dataset.compression_kind
                        )),
                    );
                }
                if self.probe.gpu_decompression_active
                    && self.ds_queue.is_some()
                    && self.ds_comp_file.is_some()
                {
                    let mode = if self.probe.gdeflate_gpu_optimized {
                        "directstorage_1_4_gdeflate_gpu_optimized"
                    } else {
                        "directstorage_1_4_gdeflate_gpu_fallback_shader"
                    };
                    (true, mode.into(), None)
                } else {
                    (
                        false,
                        "uncovered_gpu_decompression_unavailable".into(),
                        Some(self.probe.fallback_reason.clone().unwrap_or_else(|| {
                            "GPU decompression not active on this adapter".into()
                        })),
                    )
                }
            }
        }
    }

    /// Execute one batch of pages using committed per-page resources (V0.2 baseline).
    pub fn fetch_batch(
        &mut self,
        dx12: &mut EvalDx12,
        dataset: &StorageDataset,
        path: StoragePathKind,
        requests: &[(PageRequestId, u64)],
        opts: &BatchRunOptions,
    ) -> Result<BatchFetchOutput> {
        self.fetch_batch_with_pool(dx12, dataset, path, requests, opts, None)
    }

    /// Execute one batch of pages through a specific storage path, landing them
    /// in real DX12 GPU resources (either committed or pooled placed heap slots)
    /// synchronized to the graphics queue.
    pub fn fetch_batch_with_pool(
        &mut self,
        dx12: &mut EvalDx12,
        dataset: &StorageDataset,
        path: StoragePathKind,
        requests: &[(PageRequestId, u64)],
        opts: &BatchRunOptions,
        pools: Option<&mut DualPlacedPagePools>,
    ) -> Result<BatchFetchOutput> {
        let mut out = BatchFetchOutput::default();
        if requests.is_empty() {
            return Ok(out);
        }

        if !opts.faults.storage_queue_delay.is_zero() {
            thread::sleep(opts.faults.storage_queue_delay);
        }

        match path {
            StoragePathKind::LooseFiles
            | StoragePathKind::PlainPackCpu
            | StoragePathKind::CompressedPackCpu => {
                self.fetch_cpu_parallel(dx12, dataset, path, requests, opts, pools, &mut out)?;
            }
            StoragePathKind::DirectStorageUncompressed => {
                self.fetch_directstorage(dx12, dataset, false, requests, opts, pools, &mut out)?;
            }
            StoragePathKind::CompressedPackGpu => {
                self.fetch_directstorage(dx12, dataset, true, requests, opts, pools, &mut out)?;
            }
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_cpu_parallel(
        &self,
        dx12: &mut EvalDx12,
        dataset: &StorageDataset,
        path: StoragePathKind,
        requests: &[(PageRequestId, u64)],
        opts: &BatchRunOptions,
        mut pools: Option<&mut DualPlacedPagePools>,
        out: &mut BatchFetchOutput,
    ) -> Result<()> {
        let workers = opts.cpu_workers.clamp(1, 8);
        let raw_file = Arc::clone(&self.raw_file_cpu);
        let comp_file = Arc::clone(&self.comp_file_cpu);
        let probe_config = self.probe_config.clone();

        // Execute parallel CPU read + decompress + validate + UPLOAD buffer allocation,
        // matching the exact concurrency structure of `crates/vectis-rhi-dx12/src/city/mesh.rs`.
        type CpuDecodeEntry = (PageRequestId, Result<(Vec<u8>, u64, String)>);
        let mut raw_results: Vec<CpuDecodeEntry> = Vec::with_capacity(requests.len());

        let chunk_size = requests.len().div_ceil(workers).max(1);
        thread::scope(|scope| {
            let mut handles = Vec::new();
            for slice in requests.chunks(chunk_size) {
                let raw_file = Arc::clone(&raw_file);
                let comp_file = Arc::clone(&comp_file);
                let probe_config = probe_config.clone();
                handles.push(scope.spawn(move || {
                    // Thread-local GDeflate codec (dstorage.h: codecs are NOT thread-safe!).
                    let mut gdeflate_codec = if path == StoragePathKind::CompressedPackCpu
                        && dataset.compression_kind == PackCompression::GDeflate
                    {
                        GDeflateCodec::new(&probe_config, 1, DSTORAGE_COMPRESSION_DEFAULT).ok()
                    } else {
                        None
                    };
                    let mut local = Vec::with_capacity(slice.len());
                    for (req, _tag) in slice {
                        if let Some(delay) = opts.faults.per_page_delay.get(&req.page_id) {
                            thread::sleep(*delay);
                        }
                        let res = read_and_decode_cpu(
                            dataset,
                            path,
                            &req.page_id,
                            &raw_file,
                            &comp_file,
                            gdeflate_codec.as_mut(),
                        );
                        local.push((req.clone(), res));
                    }
                    local
                }));
            }
            for h in handles {
                raw_results.extend(h.join().expect("cpu storage worker panicked"));
            }
        });

        let storage_fence = dx12.signal_storage_cpu()?;
        let mut allocated = Vec::with_capacity(raw_results.len());
        for (req, res) in raw_results {
            match res {
                Ok((bytes, disk_bytes, sha256)) => {
                    let (resource, aligned_bytes, slot) = if let Some(ref mut p) = pools {
                        let pool = p.upload_pool(&dx12.device)?;
                        let (lease, resource) = pool.try_acquire().context(
                            "placed upload pool exhausted (slots still pinned by active/retiring fences)",
                        )?;
                        pool.write_upload_slot(lease, &bytes)?;
                        (resource, PAGE_BYTES as u64, Some(lease))
                    } else {
                        let resource = dx12.create_upload_buffer(&bytes, &req.page_id)?;
                        let aligned = dx12.allocation_size(&resource);
                        (resource, aligned, None)
                    };
                    out.disk_read_bytes += disk_bytes;
                    out.uncompressed_bytes += bytes.len() as u64;
                    allocated.push((
                        req,
                        Ok(GpuMeshletPage {
                            page_id: sha256.clone(),
                            sha256,
                            byte_len: bytes.len(),
                            aligned_bytes,
                            resource,
                            storage_fence,
                            slot,
                        }),
                    ));
                }
                Err(err) => {
                    allocated.push((req, Err(err)));
                }
            }
        }

        let graphics_fence = dx12.graphics_wait_storage_and_signal(storage_fence)?;
        out.fences = DualFence::new(storage_fence, graphics_fence);
        for (req, res) in allocated {
            let item = match res {
                Ok(mut page) => {
                    page.page_id = req.page_id.clone();
                    FetchItem::Ready(page)
                }
                Err(err) => FetchItem::Failed(err),
            };
            out.items.push((req, item));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fetch_directstorage(
        &mut self,
        dx12: &mut EvalDx12,
        dataset: &StorageDataset,
        compressed: bool,
        requests: &[(PageRequestId, u64)],
        opts: &BatchRunOptions,
        mut pools: Option<&mut DualPlacedPagePools>,
        out: &mut BatchFetchOutput,
    ) -> Result<()> {
        let queue = self
            .ds_queue
            .as_ref()
            .context("DirectStorage queue not initialized")?;
        let status = self
            .ds_status
            .as_ref()
            .context("DirectStorage status array not initialized")?;
        let ds_file = if compressed {
            self.ds_comp_file
                .as_ref()
                .context("DirectStorage compressed file not open")?
        } else {
            self.ds_raw_file
                .as_ref()
                .context("DirectStorage uncompressed file not open")?
        };
        let pack = if compressed {
            &dataset.compressed_pack
        } else {
            &dataset.uncompressed_pack
        };

        type EnqueuedEntry = (
            PageRequestId,
            u64,
            u32,
            PackPageEntry,
            ID3D12Resource,
            u64,
            Option<PlacedSlotLease>,
        );
        let mut enqueued: Vec<EnqueuedEntry> = Vec::with_capacity(requests.len());
        let mut pre_errors: Vec<(PageRequestId, anyhow::Error)> = Vec::new();

        for (slot_idx, (req, tag)) in requests.iter().enumerate() {
            let entry = match pack.entry(&req.page_id) {
                Ok(e) => e.clone(),
                Err(e) => {
                    pre_errors.push((req.clone(), e));
                    continue;
                }
            };

            if compressed && opts.preverify_compressed_before_gpu {
                match MeshletPack::read_stored_bytes(&self.comp_file_cpu, &entry)
                    .and_then(|raw| MeshletPack::verify_stored_slice(&entry, &raw))
                {
                    Ok(()) => {}
                    Err(e) => {
                        pre_errors.push((req.clone(), e));
                        continue;
                    }
                }
            }

            let (buffer, aligned_bytes, slot) = if let Some(ref mut p) = pools {
                let pool = p.default_pool(&dx12.device)?;
                let (lease, resource) = pool.try_acquire().context(
                    "placed default pool exhausted (slots still pinned by active/retiring fences)",
                )?;
                (resource, PAGE_BYTES as u64, Some(lease))
            } else {
                let buffer =
                    dx12.create_default_buffer(u64::from(entry.uncompressed_size), &req.page_id)?;
                let aligned = dx12.allocation_size(&buffer);
                (buffer, aligned, None)
            };
            let comp_fmt = match (compressed, entry.entry_compression) {
                (true, PackCompression::GDeflate) => DSTORAGE_COMPRESSION_FORMAT_GDEFLATE,
                _ => DSTORAGE_COMPRESSION_FORMAT_NONE,
            };

            let status_slot = u32::try_from(slot_idx)?;
            queue.enqueue_file_to_buffer(&FileToBufferRequest {
                file: ds_file,
                file_offset: entry.offset,
                source_size: entry.stored_size,
                dest_buffer: &buffer,
                dest_offset: 0,
                uncompressed_size: entry.uncompressed_size,
                compression_format: comp_fmt,
                cancellation_tag: *tag,
            });
            queue.enqueue_status(status, status_slot);
            out.disk_read_bytes += u64::from(entry.stored_size);
            out.uncompressed_bytes += u64::from(entry.uncompressed_size);
            enqueued.push((
                req.clone(),
                *tag,
                status_slot,
                entry,
                buffer,
                aligned_bytes,
                slot,
            ));
        }

        // Fault injection: exercise real DirectStorage `CancelRequestsWithTag` before submit.
        for (req, tag, _, _, _, _, _) in &enqueued {
            if opts.faults.cancel_pages.contains(&req.page_id) {
                queue.cancel_requests_with_tag(PageRequestId::EXACT_TAG_MASK, *tag);
            }
        }

        let storage_fence = dx12.next_storage_fence();
        if !enqueued.is_empty() {
            queue.enqueue_signal(&dx12.storage_fence, storage_fence);
            queue.submit();
            dx12.wait_storage(storage_fence, 30_000)?;
        } else {
            unsafe { dx12.storage_fence.Signal(storage_fence) }?;
        }

        let graphics_fence = dx12.graphics_wait_storage_and_signal(storage_fence)?;
        out.fences = DualFence::new(storage_fence, graphics_fence);

        for (req, err) in pre_errors {
            out.items.push((req, FetchItem::Failed(err)));
        }

        let mut saw_error = false;
        const HR_ERROR_OPERATION_ABORTED: u32 = 0x8007_03E3;
        for (req, _, status_slot, entry, resource, aligned_bytes, slot) in enqueued {
            let hr = status.hresult(status_slot);
            if hr.is_ok() {
                out.items.push((
                    req.clone(),
                    FetchItem::Ready(GpuMeshletPage {
                        page_id: req.page_id,
                        sha256: entry.sha256,
                        byte_len: entry.uncompressed_size as usize,
                        aligned_bytes,
                        resource,
                        storage_fence,
                        slot,
                    }),
                ));
            } else {
                saw_error = true;
                let code = hr.0 as u32;
                if code == HR_ERROR_OPERATION_ABORTED
                    && opts.faults.cancel_pages.contains(&req.page_id)
                {
                    out.items.push((
                        req.clone(),
                        FetchItem::CancelledByBackend(GpuMeshletPage {
                            page_id: req.page_id,
                            sha256: entry.sha256,
                            byte_len: entry.uncompressed_size as usize,
                            aligned_bytes,
                            resource,
                            storage_fence,
                            slot,
                        }),
                    ));
                } else {
                    if let (Some(lease), Some(ref mut p)) = (slot, pools.as_mut()) {
                        let _ = p.release(lease);
                    }
                    out.items.push((
                        req,
                        FetchItem::Failed(anyhow!(
                            "DirectStorage request failed: hr=0x{code:08x} ({})",
                            hr.message()
                        )),
                    ));
                }
            }
        }
        if saw_error {
            // Drain queue error record so future batches start with a clean record.
            let _ = queue.retrieve_error_record();
        }

        Ok(())
    }

    /// Run a complete fixed-order throughput + byte-verification + tracking benchmark
    /// over `ordered_page_ids` for one of the 5 storage paths.
    pub fn run_fixed_order_benchmark(
        &mut self,
        dx12: &mut EvalDx12,
        dataset: &StorageDataset,
        path: StoragePathKind,
        ordered_page_ids: &[String],
        opts: &BatchRunOptions,
    ) -> Result<PathBenchmarkReport> {
        let (covered, actual_backend, fallback_reason) = self.is_path_covered(path, dataset);
        let gpu_decompression_used = path == StoragePathKind::CompressedPackGpu
            && covered
            && self.probe.gpu_decompression_active;

        if !covered {
            return Ok(PathBenchmarkReport {
                path,
                allocation_mode: opts.allocation_mode,
                covered: false,
                gpu_decompression_used: false,
                actual_backend,
                fallback_reason,
                compression_kind: dataset.compression_kind,
                requests_issued: ordered_page_ids.len(),
                requests_accepted: 0,
                requests_failed: 0,
                bytes_verified_count: 0,
                disk_read_bytes: 0,
                uncompressed_bytes: 0,
                total_wall_ms: 0.0,
                throughput_mib_s: 0.0,
                effective_uncompressed_mib_s: 0.0,
                request_to_drawable_ms: LatencyDistribution::default(),
                peak_resident_bytes: 0,
                peak_pending_retire_bytes: 0,
                final_resident_bytes: 0,
                final_pending_retire_bytes: 0,
                pool_acquisitions: 0,
                pool_reuses: 0,
                tracker_counters: TrackerCounters::default(),
                errors: Vec::new(),
            });
        }

        let batch_size = opts.batch_size.max(1);
        let heap_kind = match path {
            StoragePathKind::DirectStorageUncompressed | StoragePathKind::CompressedPackGpu => {
                PoolHeapKind::Default
            }
            _ => PoolHeapKind::Upload,
        };
        let mut pools = match opts.allocation_mode {
            AllocationMode::CommittedPerPage => None,
            AllocationMode::PooledPlacedHeap { capacity_slots } => {
                ensure!(
                    capacity_slots >= batch_size,
                    "pooled placed heap capacity ({capacity_slots} slots) must be >= batch_size ({batch_size})"
                );
                let mut p = DualPlacedPagePools::new(capacity_slots);
                // Pre-create the ID3D12Heap and placed resources OUTSIDE the measured loop!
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
            RequestTracker::new(dataset.world_revision.clone());
        let mut resident_fifo: VecDeque<(String, DualFence)> = VecDeque::new();
        let mut latencies_ms = Vec::with_capacity(ordered_page_ids.len());
        let mut disk_read_bytes = 0u64;
        let mut uncompressed_bytes = 0u64;
        let mut bytes_verified_count = 0usize;
        let mut peak_resident_bytes = 0u64;
        let mut errors = Vec::new();

        let wall_start = Instant::now();

        for batch_ids in ordered_page_ids.chunks(batch_size) {
            // If using a fixed-size placed-heap ring (e.g. 2 MiB = 32 slots), recycle
            // completed slots from oldest resident pages before acquiring the next batch.
            if let Some(ref mut p) = pools {
                release_retired_slots(Some(p), tracker.collect_retired(dx12.completed_fences()))?;
                while p.free_slots(heap_kind) < batch_ids.len() {
                    let Some((old_id, old_fences)) = resident_fifo.pop_front() else {
                        dx12.flush_all()?;
                        release_retired_slots(
                            Some(p),
                            tracker.collect_retired(dx12.completed_fences()),
                        )?;
                        break;
                    };
                    let _ = tracker.evict(&old_id, old_fences);
                    release_retired_slots(
                        Some(p),
                        tracker.collect_retired(dx12.completed_fences()),
                    )?;
                }
            }

            let batch_start = Instant::now();
            let mut batch_reqs = Vec::with_capacity(batch_ids.len());
            for (idx, page_id) in batch_ids.iter().enumerate() {
                let fixture = dataset.page(page_id)?;
                let priority = (batch_ids.len() - idx) as i32;
                let (req, tag) = tracker.submit(fixture.chunk, page_id.clone(), priority);
                if opts.faults.cancel_pages.contains(page_id) {
                    tracker.cancel(req.generation);
                }
                batch_reqs.push((req, tag));
            }

            let mut fetched =
                self.fetch_batch_with_pool(dx12, dataset, path, &batch_reqs, opts, pools.as_mut())?;
            // Wait for graphics fence so the timestamp represents true request-to-drawable readiness.
            dx12.wait_graphics(fetched.fences.graphics, 30_000)?;
            let batch_drawable_ms = batch_start.elapsed().as_secs_f64() * 1000.0;

            disk_read_bytes += fetched.disk_read_bytes;
            uncompressed_bytes += fetched.uncompressed_bytes;

            if opts.faults.reverse_completion_order {
                fetched.items.reverse();
            }

            for (req, item_res) in fetched.items {
                match item_res {
                    FetchItem::Ready(gpu_page) => {
                        let expected_fixture = dataset.page(&req.page_id)?;
                        if opts.verify_bytes_byte_for_byte {
                            let readback = dx12.readback_buffer(
                                &gpu_page.resource,
                                gpu_page.byte_len,
                                Some(gpu_page.storage_fence),
                            )?;
                            if readback.as_slice() != expected_fixture.bytes.as_ref() {
                                let err_msg = format!(
                                    "byte-for-byte mismatch on {} via {:?}",
                                    req.page_id, path
                                );
                                errors.push(err_msg);
                                tracker.record_failure(&req);
                                tracker.retired.enqueue(
                                    fetched.fences,
                                    gpu_page.aligned_bytes,
                                    gpu_page,
                                );
                                continue;
                            }
                            if let Err(e) =
                                validate_meshlet_page(Some(&expected_fixture.sha256), &readback)
                            {
                                errors.push(format!(
                                    "VMS1 validation failed on {}: {e}",
                                    req.page_id
                                ));
                                tracker.record_failure(&req);
                                tracker.retired.enqueue(
                                    fetched.fences,
                                    gpu_page.aligned_bytes,
                                    gpu_page,
                                );
                                continue;
                            }
                            bytes_verified_count += 1;
                        }

                        let bytes = gpu_page.aligned_bytes;
                        let outcome = tracker.deliver(&req, gpu_page, bytes, fetched.fences);
                        if outcome == AcceptOutcome::Accepted {
                            resident_fifo.push_back((req.page_id.clone(), fetched.fences));
                            latencies_ms.push(batch_drawable_ms);
                        }
                    }
                    FetchItem::CancelledByBackend(gpu_page) => {
                        let bytes = gpu_page.aligned_bytes;
                        tracker.record_backend_cancelled(&req, gpu_page, bytes, fetched.fences);
                    }
                    FetchItem::Failed(err) => {
                        errors.push(format!("{}: {err:#}", req.page_id));
                        tracker.record_failure(&req);
                    }
                }
            }

            peak_resident_bytes = peak_resident_bytes.max(tracker.resident_bytes());
            let completed = dx12.completed_fences();
            release_retired_slots(pools.as_mut(), tracker.collect_retired(completed))?;
        }

        let total_wall_secs = wall_start.elapsed().as_secs_f64();
        let total_wall_ms = total_wall_secs * 1000.0;

        // Clean shutdown: retire every resident page and verify dual-fence reclamation reaches zero.
        let last_fences = dx12.current_submitted();
        let _ = tracker.switch_revision("shutdown", last_fences);
        dx12.flush_all()?;
        release_retired_slots(
            pools.as_mut(),
            tracker.collect_retired(dx12.completed_fences()),
        )?;

        let (pool_acquisitions, pool_reuses) = pools
            .as_ref()
            .and_then(|p| p.stats(heap_kind))
            .map_or((0, 0), |s| (s.total_acquisitions, s.total_reuses));

        let mib = 1024.0 * 1024.0;
        let throughput_mib_s = if total_wall_secs > 0.0 {
            (disk_read_bytes as f64 / mib) / total_wall_secs
        } else {
            0.0
        };
        let effective_uncompressed_mib_s = if total_wall_secs > 0.0 {
            (uncompressed_bytes as f64 / mib) / total_wall_secs
        } else {
            0.0
        };

        Ok(PathBenchmarkReport {
            path,
            allocation_mode: opts.allocation_mode,
            covered: true,
            gpu_decompression_used,
            actual_backend,
            fallback_reason: None,
            compression_kind: dataset.compression_kind,
            requests_issued: ordered_page_ids.len(),
            requests_accepted: tracker.counters.accepted as usize,
            requests_failed: tracker.counters.failed_requests as usize,
            bytes_verified_count,
            disk_read_bytes,
            uncompressed_bytes,
            total_wall_ms,
            throughput_mib_s,
            effective_uncompressed_mib_s,
            request_to_drawable_ms: LatencyDistribution::from_ms(latencies_ms),
            peak_resident_bytes,
            peak_pending_retire_bytes: tracker.retired.peak_pending_bytes(),
            final_resident_bytes: tracker.resident_bytes(),
            final_pending_retire_bytes: tracker.retired.pending_bytes(),
            pool_acquisitions,
            pool_reuses,
            tracker_counters: tracker.counters,
            errors,
        })
    }

    pub fn ds_queue(&self) -> Option<&DStorageQueue> {
        self.ds_queue.as_ref()
    }

    pub fn ds_factory(&self) -> Option<&DStorageFactory> {
        self.ds_factory.as_ref()
    }
}

/// Return retired placed-heap leases to `pools` after dual-fence collection.
pub fn release_retired_slots(
    pools: Option<&mut DualPlacedPagePools>,
    freed: Vec<GpuMeshletPage>,
) -> Result<()> {
    if let Some(p) = pools {
        for page in freed {
            if let Some(lease) = page.slot {
                p.release(lease)?;
            }
        }
    }
    Ok(())
}

pub enum FetchItem {
    Ready(GpuMeshletPage),
    CancelledByBackend(GpuMeshletPage),
    Failed(anyhow::Error),
}

impl FetchItem {
    pub fn into_ready(self) -> Result<GpuMeshletPage> {
        match self {
            Self::Ready(page) => Ok(page),
            Self::CancelledByBackend(page) => Err(anyhow!(
                "request cancelled by storage backend ({})",
                page.page_id
            )),
            Self::Failed(err) => Err(err),
        }
    }
}

#[derive(Default)]
pub struct BatchFetchOutput {
    pub items: Vec<(PageRequestId, FetchItem)>,
    pub fences: DualFence,
    pub disk_read_bytes: u64,
    pub uncompressed_bytes: u64,
}

fn read_and_decode_cpu(
    dataset: &StorageDataset,
    path: StoragePathKind,
    page_id: &str,
    raw_file: &File,
    comp_file: &File,
    gdeflate_codec: Option<&mut GDeflateCodec>,
) -> Result<(Vec<u8>, u64, String)> {
    let fixture = dataset.page(page_id)?;
    match path {
        StoragePathKind::LooseFiles => {
            let loose_path = dataset
                .loose_paths
                .get(page_id)
                .with_context(|| format!("missing loose file for {page_id}"))?;
            let data = fs::read(loose_path)
                .with_context(|| format!("read loose {}", loose_path.display()))?;
            let disk_bytes = data.len() as u64;
            let valid = validate_meshlet_page(Some(&fixture.sha256), &data)?;
            ensure!(data.len() <= PAGE_BYTES, "page exceeds 64 KiB");
            Ok((data, disk_bytes, valid.sha256))
        }
        StoragePathKind::PlainPackCpu => {
            let entry = dataset.uncompressed_pack.entry(page_id)?;
            let data = MeshletPack::read_stored_bytes(raw_file, entry)?;
            let disk_bytes = data.len() as u64;
            let valid = validate_meshlet_page(Some(&entry.sha256), &data)?;
            Ok((data, disk_bytes, valid.sha256))
        }
        StoragePathKind::CompressedPackCpu => {
            let entry = dataset.compressed_pack.entry(page_id)?;
            let stored = MeshletPack::read_stored_bytes(comp_file, entry)?;
            let disk_bytes = stored.len() as u64;
            MeshletPack::verify_stored_slice(entry, &stored)?;
            let decoded = match entry.entry_compression {
                PackCompression::None => stored,
                PackCompression::GDeflate => {
                    let codec = gdeflate_codec.context("GDeflate CPU codec unavailable")?;
                    codec.decompress(&stored, entry.uncompressed_size as usize)?
                }
                PackCompression::DeflateFallback => {
                    DeflateFallbackCodec.decompress(&stored, entry.uncompressed_size as usize)?
                }
            };
            let valid = validate_meshlet_page(Some(&entry.sha256), &decoded)?;
            Ok((decoded, disk_bytes, valid.sha256))
        }
        StoragePathKind::DirectStorageUncompressed | StoragePathKind::CompressedPackGpu => {
            unreachable!("DirectStorage paths do not run through read_and_decode_cpu")
        }
    }
}
