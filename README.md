# Vectis

Vectis is an open-source, **Agent-First 3D game engine** built in native **Rust** and **DirectX 12 Ultimate**, designed for developers and AI Coding Agents to build, inspect, verify, and scale large open worlds from source.

## License

Dual-licensed under either of:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.

## Implemented Milestones

### M0 — Minimal Runnable Foundation
- Rust Cargo Workspace (`MIT OR Apache-2.0`), `rustfmt`, `clippy`, GitHub Actions CI
- Windows SDK `dxc.exe` auto-discovery & HLSL SM 6.6 -> DXIL compilation
- DXGI adapter enumeration (`--list-adapters`, `--adapter-luid`, `--adapter warp`) with SM 6.6 / Resource Binding Tier 3 / Bindless + Sampler & Compute (`0x56435453`) probing
- Headless DX12 offscreen Bindless triangle rendering with exact pixel readback and zero Debug Layer errors
- Isolated `vectis-worker` supervised by `vectis-supervisor` with forced-kill recovery (`WORKER_EXITED`)

### M1 — Agent Cross-Chunk Edit, Pixel-to-Source Picking & Undo
- **64-bit World Math** (`vectis-math`): `DVec3 (f64)`, half-open 256 m chunk partitioning, camera-relative `f64 -> f32` transforms, floating-point Reversed-Z orthographic projection
- **Layered KDL World & Provenance** (`vectis-world`): `.vworld` / `.vlayer` KDL v2 schema (`schema_version 1`), non-destructive `entity` / `override` / `remove` / `lighting` merge, exact file/line/column/span provenance index, deterministic SHA-256 `logic_hash`
- **Incremental Baker** (`vectis-baker`): content-addressed shared meshes, immutable `.vchunk` static instance tables, dirty chunk union across cross-chunk moves, atomic `world_revision` publishing without Rust recompilation
- **DX12 Reversed-Z MRT Offscreen Pass** (`vectis-rhi-dx12`): simultaneous `RT0 = R8G8B8A8_UNORM` + lossless `RT1 = R32_UINT entity_id` + `D32_FLOAT` Reversed-Z depth buffer
- **Immutable Snapshots, CLI & Live stdio MCP Server** (`vectis-supervisor`, `vectis-app`, `vectis-cli`, `vectis-mcp`): `vectis_world_validate`, `vectis_build`, `vectis_session_run`, `vectis_pick`, `vectis_spatial_query` (`complete` / `missing_chunks`), `vectis_ecs_inspect`
- **End-to-End Acceptance** (`examples/cross_chunk_edit` + `crates/vectis-mcp/tests/m1_cross_chunk_edit.rs`): full 5-step edit/overlap/full-rebake/undo flow + missing-chunk and kill-before-publish recovery verified over live stdio JSON-RPC 2.0 MCP

### M2 — glTF, spatial BVH and deterministic CPU streaming
- Static [glTF geometry, materials and PNGs](docs/m2_gltf_assets_and_incremental_bake.md) with content-addressed incremental builds and an optional [DXIL cache](docs/m2_shader_cache.md).
- A shared f64 BVH for box overlaps, region, entity and ray queries. New snapshots freeze unresolved cross-cell dependencies.
- A reproducible [8×8 city](crates/vectis-city/README.md), bounded background reads and a 60 Hz [streaming and replay workflow](docs/m2_streaming.md). See [the streaming city guide](examples/streaming_city/README.md) for the full application.

### M3 — GPU-driven rendering and inspection
- A Direct3D 12 render graph, camera-relative coordinates, Reversed-Z, mesh and texture residency, compute frustum culling, LOD selection and indexed `ExecuteIndirect` draws.
- Seven aligned outputs, CPU reference draws, GPU diagnostics and fence-based resource retirement. See [rendering and capture formats](docs/rendering_and_snapshots.md).

### M4 — Native viewport and frame measurements
- A winit/DXGI viewport with an egui HUD, camera recording and playback. GGX lighting, mipmapped textures, optional cascaded shadows, atmospheric scattering and conservative two-stage Hi-Z.
- [Measured high and low flights](docs/V0.1验收.md) over 10,000 instances, including cold and warm runs at 1080p and 1440p. Benchmarks use the standard city. The [offline visual showcase](docs/roadmap/showcase.html) also includes the detailed skyline variant.

### M5 — Reproducible agent editing
- Seven shared CLI and stdio MCP tools, frozen snapshot dependencies, extra views at a fixed tick, replay, field-level provenance, batch queries, cancellation and restart.
- [Editing walkthrough](examples/streaming_city/AGENTS.md) · [V0.1 progress board](docs/roadmap/index.html) · [Verification report](docs/V0.1验收.md). Open the HTML files locally to use the interactive views.

### M6–M11 — V0.2 geometry, ray tracing and weather
- On Windows, launch the 10,000-instance street with [view_v02.cmd](examples/streaming_city/view_v02.cmd). The first run builds the release binaries and creates a local world.
- [Meshlets and virtual geometry](docs/v02_meshlets.md) with per-cluster frustum tests, a byte-limited page cache, coarse fallback and fence-based release. Devices without mesh shaders keep indexed drawing.
- [Inline DXR](docs/v02_dxr.md) for sun visibility and single-bounce reflections. Primary depth and entity IDs keep identifying the visible surface.
- Volumetric clouds, moving cloud shadows and timed changes in coverage. The viewport, CLI and MCP sample the same 60 Hz clock. Snapshots retain rendering options, the weather sample and immutable page data.
- [V0.2 verification and reproduction](docs/V0.2验收.md) covers the detailed street, full-scene comparisons, camera playback, streaming, frame measurements and agent edits.
- [120 FPS regression check](docs/V0.2性能复验.md) uses the full frame P99 for all eight warmed routes. Run `python -B tools/verify_v02.py --part target --frames 1001 --out out/check-120` on an idle GPU. The command fails if any route exceeds 8.33 ms.

### M12–M18 — V0.3 physics, vehicles, characters and storage evaluation
- On Windows, launch the interactive 4-chunk drivable street viewport with [view_v03.cmd](examples/driving_city/view_v03.cmd) (`--replay` for 60 Hz recorded playback, `--smoke` for hidden swapchain verification). See the [driving city guide](examples/driving_city/README.md).
- **Double-Precision Jolt Physics (M12–M14)**: Vendored JoltPhysics `v5.7.0` (`vectis-physics-jolt`) with opt-in `--physics` (disabled by default to preserve static V0.2 parity), 64-bit `Quat`/`Obb64` transforms across baking, rendering, picking, and dynamic DXR TLAS updates, plus chunk-streamed colliders with missing-chunk stall protection (`examples/physics_box`, `examples/physics_ramp`).
- **Vehicles, Characters & Ragdoll (M15–M16)**: 4-wheel suspension sedan (`sedan_01`), capsule character with 0.15 m curb & 0.30 m stair climb (`driver_01`), mutually exclusive enter/exit handoff, 7-limb/6-joint constrained ragdoll with recovery, and a fixed 60 Hz simulation clock decoupled from 120 FPS display interpolation.
- **Storage & DirectStorage Evaluation (M17)**: Five-way geometry page streaming evaluation (`vectis-storage-eval`) comparing loose `.vpage` files, uncompressed/GDeflate `VMPK` packs, DirectStorage 1.4.0 VRAM direct transfers, GDeflate GPU decompression, and a 2 MiB `ID3D12Heap` placed-slot ring with dual-queue fence retirement. See [M17 storage evaluation](docs/M17存储评估.md).
- **Provenance & Verification (M18)**: Pixel-pick-to-KDL provenance for physics overrides (e.g., `physics.suspension.stiffness`) with deterministic replay/undo, headless `demo-v03` (3× bit-exact determinism + milestone captures), `bench-drive` (physics OFF vs ON), and `tools/verify_v03.py`.

### M19–M23 — V0.4 real-world Bistro, glTF 2.0 PBR, linear HDR and material provenance
- On Windows, launch the 2.83M-triangle Amazon Lumberyard Bistro street viewport with [view_v04.cmd](examples/bistro_lookdev/view_v04.cmd) (`--smoke` for hidden 10-frame swapchain check). See the [Bistro + LookDev guide](examples/bistro_lookdev/README.md).
- **Real-World Asset Audit & Staging (M19)**: Offline-verified Bistro v5.2 (`2,829,226` triangles, 132 materials, 405 textures), Khronos `glTF-Sample-Assets` fixtures, and deterministic staging of four fixed cameras, an 8-waypoint collision-free descent track, and four calibrated street LookDev props.
- **Linear HDR & Exposure Pipeline (M20)**: Pre-exposure linear HDR (`R16G16B16A16_FLOAT` fast path / `R32G32B32A32_FLOAT` readback), `TonemapPS` (exposure -> Narkowicz ACES -> IEC 61966-2-1 sRGB), and six opt-in extended diagnostic channels (`hdr`, `direct`, `ambient`, `reflection`, `emissive`, `ao`) keeping 7-channel default compatibility.
- **glTF 2.0 PBR & Five-Path Alpha-`MASK` (M21)**: Upgraded binary `VGEO`/`VMSH`/`VMS2` formats (with `VMS1` backward read), strict negative validation, texture-only incremental rebakes with zero geometry rewrites, mirrored tangent/normal/ORM isolation, `TEXCOORD_1` & sampler matrix support, emissive HDR, and exact `alphaCutoff` parity across Indexed, Mesh Shaders, CSM, inline DXR 1.1, and WARP.
- **LookDev & Interactive Viewport (M22)**: Added `--eye`, `--target`, `--fov`, `--sun`, `--move-scale`, `--gpu-budget`, `--cpu-budget`, `--exposure`, `--shading-mode pure_texture`, `--fxaa`, and `--hdri` (Radiance `.hdr` / `.png` IBL) across viewport and capture paths.
- **MCP Material Provenance & Baselines (M23)**: Live stdio `vectis-mcp` pixel-pick tracing to submesh, material hash, texture URI, UV, and ORM channel role -> override repair with `0` geometry rewrites -> visual/numeric verification -> bit-exact undo; RTX 5080 Bistro 1080p/1440p warm baselines (`2.37 ms` / `3.47 ms` P99) with V0.2 8/8 120 FPS regression preserved. See the [V0.4 verification report](docs/V0.4验收.md).

## Profiling a city benchmark

Every `city bench` run writes `profile.json` beside `frames.jsonl`. Use a release build for performance comparisons. For example, after generating a 10,000-instance city and selecting an adapter with `--list-adapters`, run

```powershell
& $v --no-debug-layer --adapter-luid $luid city bench --world out/skyline/world.vworld --out out/profile --scenario low --cache warm --frames 241
```

Start with `slowest_frames` for the ten largest frame intervals. Each group in the profile ranks stages by descending P99 in milliseconds and gives the sample count and peak frame ID. Match `peak_frame` to `frame` in the measured JSONL. Optional GPU passes count only frames where they ran. Warmup and drain are excluded from these distributions.

CPU stages measure main-thread wall time. Streaming and submission exclude the explicit streaming and GPU queue waits listed in `waits_ms`. Bookkeeping includes processing the preceding sample. GPU execution overlaps CPU work, so inspect the two timelines separately. A queue stall can reflect earlier submissions.

## Roadmap

See the [Vectis architecture plan](docs/roadmap/vectis_architecture_plan.md) and [progress board](docs/roadmap/index.html) for architectural context and upcoming milestones (multi-light local lighting, shadow upgrades, Split-Sum IBL, and 10M+ triangle real-world scenes).

## Quick Start (Windows)

```powershell
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo build --workspace --bins
cargo test --workspace

# M0 commands
.\target\debug\vectis.exe --list-adapters --probe
.\target\debug\vectis.exe render-triangle --output out\m0_triangle.png
.\target\debug\vectis.exe verify-recovery

# M1 commands (examples/cross_chunk_edit)
.\target\debug\vectis.exe validate --world examples\cross_chunk_edit\world.vworld
.\target\debug\vectis.exe build --world examples\cross_chunk_edit\world.vworld --build-dir out\m1_build
.\target\debug\vectis.exe run --build-dir out\m1_build --snapshot-root out\m1_snaps --load-chunks "0,0;1,0"

# M2 commands. Use fresh city and report directories. Reuse the build directory.
.\target\debug\vectis.exe city generate --out out\city --instances 1024
.\target\debug\vectis.exe city stream --world out\city\world.vworld --build-dir out\city_build --out out\first --ticks 1000
.\target\debug\vectis.exe run --build-dir out\city_build --snapshot-root out\snaps --stream-config out\first\stream-config.json --replay-log out\first\bench-log.json --no-capture
```

For a native skyline view, run the following from the repository root with MSVC Rust, the Windows SDK with DXC and the DirectX Graphics Tools debug layer installed. Use a fresh output directory for each generated city.

```powershell
cargo build --release --locked --workspace --bins
$v = './target/release/vectis.exe'
& $v city generate --out out/skyline --instances 10000 --skyline
& $v city view --world out/skyline/world.vworld --shadows --physical-sky --hi-z
```

For the V0.2 street scene with a ten-second transition from scattered clouds to overcast, use a fresh directory. Check `path` in the capture report for active features and hardware fallback reasons.

```powershell
& $v --list-adapters --probe
& $v city generate --arcade --instances 10000 --out out/arcade
$quality = @('--virtual-geometry','--dxr','--shadows','--physical-sky','--hi-z','--clouds','--cloud-coverage','0.2','--cloud-target','0.8','--cloud-ticks','600')
& $v city view --world out/arcade/world.vworld @quality
& $v city capture --world out/arcade/world.vworld --out out/arcade-street --channels all --eye 1027,5,950 --target 1019,14,995 --fov 55 --weather-tick 300 @quality
```

To export the showcase cameras without opening a window, run `python -B tools/render_gallery.py --out out/gallery-run` with the release binaries. The script creates its own skyline city, compares the diagnostic buffers against reference draws and saves the full-size PNGs under `out/gallery-run/gallery/`.

For the V0.3 drivable street scene (Jolt physics, 4-wheel sedan, capsule character, and ragdoll), launch the interactive viewport or run the headless acceptance demo and M17 storage evaluation:

```powershell
# Interactive V0.3 viewport (add --replay or --smoke)
.\examples\driving_city\view_v03.cmd

# Headless V0.3 acceptance demo (3x determinism, pixel picking, milestone captures)
& $v demo-v03 --world examples\driving_city\world.vworld --out out\v03-demo-run

# V0.3 driving benchmark (Physics OFF vs ON) & M17 storage evaluation
& $v --no-debug-layer bench-drive --world examples\driving_city\world.vworld --out out\bench-drive-1080p-on --width 1920 --height 1080 --frames 1001 --physics on --physical-sky --shadows --hi-z
cargo test --locked -p vectis-storage-eval
```

For the V0.4 real-world Bistro + LookDev scene (after staging offline assets per [examples/bistro_lookdev/README.md](examples/bistro_lookdev/README.md)), launch the interactive street viewport or run offline verification:

```powershell
# Interactive V0.4 Bistro viewport (add --smoke for hidden 10-frame swapchain check)
.\examples\bistro_lookdev\view_v04.cmd

# Offline CPU reference math self-test (no GPU required) and full V0.4 verification
python -W error -B tools/verify_v04.py --self-test
python -B -u tools/verify_v04.py --out out\v04-verification\repro --part all
```
