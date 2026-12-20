# `vectis-storage-eval` · V0.3 M17 Hardware Streaming & DirectStorage Evaluation

Standalone evaluation crate for **Vectis V0.3 Milestone M17 (Storage Evaluation)** comparing five meshlet-page IO paths across **both** V0.2 `CommittedPerPage` allocations and a pooled **2 MiB `ID3D12Heap` placed-resource slot ring (`32 × 64 KiB` `CreatePlacedResource`)**, bridged directly into `vectis_rhi_dx12::city::Renderer` via `ProviderMeshPageSource` (`src/renderer_bridge.rs`), while keeping collision geometry CPU-readable (`CpuCollisionStore`).

Full Wave 3B evaluation report, 1920×1080 5-way DX12 pixel parity results, and engineering decision: [docs/M17存储评估.md](../../docs/M17存储评估.md).

## Five Evaluated Storage Paths

| # | Path | On-Disk Layout | Execution Backend |
| --- | --- | --- | --- |
| 1 | `LooseFiles` | `loose_meshlets/<sha256>.vpage` | Multi-threaded Win32 `fs::read` + SHA-256/`VMS1` validate + `UPLOAD` buffer (V0.2 baseline) |
| 2 | `PlainPackCpu` | `meshlets_uncompressed.vmpk` | Shared handle `seek_read` (4 KiB sector-aligned TOC) + SHA-256/`VMS1` + `UPLOAD` buffer |
| 3 | `DirectStorageUncompressed` | `meshlets_uncompressed.vmpk` | DirectStorage 1.4.0 `IDStorageQueue2` file -> `DEFAULT`/`COMMON` VRAM buffer + storage fence |
| 4 | `CompressedPackCpu` | `meshlets_compressed.vmpk` | Shared handle `seek_read` + `IDStorageCompressionCodec(GDEFLATE)` CPU decompress + `UPLOAD` buffer (falls back to RFC 1951 deflate only if DLL absent) |
| 5 | `CompressedPackGpu` | `meshlets_compressed.vmpk` (exact same file as #4) | DirectStorage 1.4.0 `DSTORAGE_COMPRESSION_FORMAT_GDEFLATE` GPU decompression -> `DEFAULT`/`COMMON` VRAM buffer (explicitly marked `covered = false` with `fallback_reason` whenever GPU decompression is not genuinely active) |

## DirectStorage 1.4.0 Probe (RTX 5080 + Windows 11 + NVMe)
- **OS**: Windows 11 `10.0.26300.0` | **NVMe**: `ZHITAI TiPro9000 2TB`
- **Hardware GPU**: `NVIDIA GeForce RTX 5080` (LUID `00000000:02b8c556`, 15,977 MiB VRAM, Driver `32.0.16.2147`)
- **DirectStorage Runtime**: Official Microsoft NuGet `Microsoft.Direct3D.DirectStorage 1.4.0` (`dstorage.dll` & `dstoragecore.dll` FileVersion `1.4.2611.2305`), dynamically loaded (`LoadLibraryExW`) from `%USERPROFILE%\.nuget\packages\microsoft.direct3d.directstorage\1.4.0\native\bin\x64` (or `VECTIS_DSTORAGE_DIR` / exe dir).
- **RTX 5080 `GetCompressionSupport(GDEFLATE)`**: `0x19` (`GPU_OPTIMIZED | USES_COMPUTE_QUEUE | USES_COPY_QUEUE`) -> `gpu_decompression_active = true`, `fallback_reason = None`.
- **WARP `GetCompressionSupport(GDEFLATE)`**: `0x04` (`CPU_FALLBACK`) -> `gpu_decompression_active = false` (honest fallback reason recorded).

## Measured Results (3× Repeated Release Runs on RTX 5080)

Dataset: **M17 High-Working-Set District** (`136` unique pages, `8.50 MiB` aligned = `4.25×` V0.2 2 MiB budget, `8,151,040 B` raw -> `1,633,924 B` GDeflate = **4.99×**; real V0.2 arcade `37` `.vpage` files compress `1,298,432 B` -> `103,400 B` = **12.56×**).

### Committed Per Page (`CreateCommittedResource`, V0.2 Baseline) — 3-Run Min..Max

| Path | Batch=4 Eff (MiB/s) | Burst=32 Eff (MiB/s) | Route Req P95 (ms) | Route Req P99 (ms) | Route Frame P99 (ms) | Route Disk Read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_loose_files` | `127.6..132.3` | `160.5..189.7` | `2.121..2.495` | `3.621..4.786` | `3.189..3.675` | `27.99 MB` |
| `2_plain_pack_cpu` | `133.5..140.4` | `167.0..202.9` | `2.031..2.181` | `3.673..4.031` | `2.931..3.383` | `27.99 MB` |
| `3_directstorage_uncompressed` | `194.3..205.0` | `209.9..258.1` | `1.388..1.488` | `2.516..3.292` | `2.256..2.386` | `27.99 MB` |
| `4_compressed_pack_cpu` | `103.3..108.2` | `157.1..173.4` | `2.606..2.747` | `4.880..5.475` | `3.537..3.871` | `5.63 MB` |
| `5_compressed_pack_gpu` | `73.0..95.4` | `162.0..200.4` | `3.461..3.760` | `4.115..4.984` | `4.429..4.704` | `5.63 MB` |

### Pooled 2 MiB `ID3D12Heap` Placed Ring (`32 × 64 KiB` `CreatePlacedResource`) — 3-Run Min..Max

| Path | Batch=4 Eff (MiB/s) | Burst=32 Eff (MiB/s) | Route Req P95 (ms) | Route Req P99 (ms) | Route Frame P99 (ms) | Route Disk Read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1_loose_files` | `426.2..467.8` | `1,095.2..1,171.2` | `0.714..0.835` | `0.812..0.880` | `0.793..0.905` | `27.99 MB` |
| `2_plain_pack_cpu` | `555.5..592.8` | `1,357.7..1,498.6` | `0.541..0.590` | `0.570..0.611` | `0.589..0.643` | `27.99 MB` |
| `3_directstorage_uncompressed` | `903.6..966.1` | `2,698.3..3,480.1` | `0.302..0.388` | `0.428..0.665` | `0.342..0.421` | `27.99 MB` |
| `4_compressed_pack_cpu` | `234.4..263.9` | `792.8..834.4` | `1.218..1.244` | `1.274..1.476` | `1.272..1.302` | `5.63 MB` |
| `5_compressed_pack_gpu` | `135.8..148.6` | `607.1..723.9` | `2.374..2.457` | `2.797..3.308` | `2.739..3.066` | `5.63 MB` |

All 241-frame route runs executed `452` page uploads, `423` evictions, `316` re-uploads (`92.3%` cache hit, `420` pooled slot reuses), `241` fallback frames, `241/241` CPU collision queries verified, `peak_resident <= 2 MiB`, and `0` final resident/pending bytes.

## M17 Decision Summary
1. **Biggest win (4×–12×)**: Replacing per-page `CreateCommittedResource` with a pooled 2 MiB `ID3D12Heap` (`32 × 64 KiB` placed slots) governed by dual-fence (`storage` + `graphics`) slot retirement eliminates WDDM allocation latency across every backend.
2. **Fastest overall path on RTX 5080 + NVMe**: `DirectStorageUncompressed` + 2 MiB placed heap (`0.342–0.421 ms` route `frame_p99`, `2.70–3.48 GB/s` burst, direct `DEFAULT` VRAM residency).
3. **Best zero-DLL fallback**: `PlainPackCpu` (`VMPK`) + 2 MiB placed heap (`0.589–0.643 ms` route `frame_p99`, `1.36–1.50 GB/s` burst, 25–30% faster than `LooseFiles`).
4. **GDeflate compression (CPU / GPU)**: Cuts disk reads `4.99×–12.56×`, but on Gen5 NVMe with 64 KiB pages (`<= 256 KiB/frame`), compute-queue launch and decompression overhead exceed the `< 0.1 ms` NVMe transfer saved — keep compression optional / for bandwidth-limited media rather than default on NVMe.

## Wave 2 Integration API (`src/provider.rs` & `src/pool.rs`)
- **`VmpkPackBuilder::from_meshlets_dir(meshlets_dir, out_dir, world_revision).build()`**: Packs any `shared/meshlets/*.vpage` directory into `meshlets_uncompressed.vmpk` and `meshlets_compressed.vmpk` keyed by exact `<sha256>` hash.
- **`MeshPageProvider` trait** (`VectisMeshPageProvider::open(&device, ProviderConfig)`):
  - `fetch_pages(&device, &[MeshPageRequest]) -> Result<MeshPageBatch>` (returns `LoadedMeshPage { resource, byte_len, clusters, slot }` + `storage_fence: Option<(ID3D12Fence, u64)>` for `graphics_queue.Wait(&fence, val)`).
  - `cancel_requests(mask, value)`, `retire_slot(lease, DualFence)`, `collect_retired(completed_graphics_fence)`, `capability()`.

## Verification Commands

```powershell
cargo fmt --manifest-path crates/vectis-storage-eval/Cargo.toml -- --check
cargo clippy --manifest-path crates/vectis-storage-eval/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path crates/vectis-storage-eval/Cargo.toml
cargo run --release --manifest-path crates/vectis-storage-eval/Cargo.toml --bin m17_eval -- --frames 241
```
