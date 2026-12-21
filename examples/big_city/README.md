# Vectis Unified Open-World Streaming Viewport

One-click launchers and unified DX12 streaming viewport (`open_world.exe`) for massive open worlds cooked in the unified `vectis-open-world` format (`world.json` + `meshes.bin` + `mesh_packs/` + `materials.bin` + `bindings.bin` + `textures.json` + `cells/*.cell`):

- **UE5 `CitySample_BigCity_glTF`** (`out/big_city_world`): 18 km × 23 km, 8.07M instances, 17,702 unique meshes (~1.27 GiB total VB+IB), 8,255 compacted BC7 VT textures — fits inside the fixed VRAM pool so meshes stay resident while 8.07M instances stream across 3 spatial tiers with optional Cluster LOD / Virtual Geometry 64 KiB pages + VisBuffer + VSM + BC7 VT.
- **GTA6 250-tile `gta6_fullmap_gltf`** (`out/gta6_world`): 23 km × 20 km, 250 × 1 km tiles, 1.55M instances, 121,452 unique meshes (55.8 GiB VB + 23.6 GiB IB), 71,400+ BC7 VT textures — runs on the **exact same `open_world.exe` binary**, naturally streaming and LRU-evicting meshes, materials, bindings, instances, and lazy BC7 VT mip tails within the fixed GPU budget.

## Quick Start

Double-click either launcher or run from the repository root:

```powershell
# Launch UE5 Big City (out\big_city_world)
.\examples\big_city\view_big_city.cmd

# Launch GTA6 250-tile Fullmap (out\gta6_world)
.\examples\gta6_fullmap\view_gta6.cmd

# Or launch any cooked open-world directory directly
.\target\release\examples\open_world.exe --world out\big_city_world
```

Both launchers set `VECTIS_CITY_DXIL_CACHE` and `VECTIS_VT_MIB=512`, build `target\release\examples\open_world.exe` if missing, and forward all extra CLI arguments (`%*`).

## Interactive Controls

| Input | Action |
| --- | --- |
| `W / A / S / D` | Move forward / left / back / right |
| `Q / E` | Descend / ascend |
| Left Mouse Drag | Look around (yaw / pitch) |
| **Mouse Wheel** | Smoothly adjust base flight speed (`2 m/s` street walk → `400 m/s` jet flyover) |
| `Shift` / `Ctrl` | Fast boost (`5×`) / precision slow (`0.2×`) |
| `1` – `8` | Jump to landmarks loaded from `world.json` |
| `F1` – `F10` | Debug display channels: RGB, EntityId, Albedo, Normal, Depth, Bounds, Overdraw, Meshlets, LOD, TexelDensity |
| `[` / `]` / `0` | Halve / double / toggle-lock cluster LOD pixel error (when `cluster_lod/` is active) |
| `G` | Toggle detailed telemetry panels vs compact frame-time graph |
| `H` | Toggle HUD visibility |
| `Esc` | Exit |

## Streaming Architecture

The viewport runs a 4-thread background I/O pool reading `cells/*.cell` (`VWCL`), missing `mesh_id` slices from `mesh_packs/pack_NNNN.bin` (sorted sequentially by `(pack_id, vertex_byte_offset)`), and missing BC7 VT mip tails off the main render thread:

- **Camera-proximate priority**: All cells within `300 m` of the camera (T0, T1, T2) always mount first so foreground streets and buildings never starve on multi-pack worlds.
- **Incremental mesh pacing**: Large multi-hundred-MiB cells drip-feed into VRAM at `<= 20 MiB/frame` (and `<= 48` BC7 VT tails/frame) via `preupload_streaming_meshes` inside a zero-allocation 24 MiB DX12 staging ring, retain ready payloads in memory if eviction/fence retirement is needed, and discard unused cell buffers off-thread.
- **Per-world radii**: Defaults come from `world.json`'s `recommended_radii` (Big City `[16000, 850, 220] m`, GTA6 `[1600, 650, 260] m`), overridable via `--macro-radius`, `--mid-radius`, and `--near-radius`.
- **Smart multi-pack pools**: Worlds exceeding 4 GiB total VB (such as 73.9 GiB GTA6) automatically default to `3840 MiB` VB pool, `1920 MiB` IB pool, and `12288 MiB` scene budget (overridable via CLI).

Lookahead predicts camera position 1.5 s along flight velocity, applies a frustum forward bonus, bounds per-frame GPU mounts/uploads for smooth framing, and automatically evicts farthest lower-priority cells whenever any GPU pool (instances, cells, VB, IB, materials, bindings) reaches capacity.

## Automated Testing & Benchmarking Modes

### Smoke Test (`--smoke`)

Opens a hidden window, warms up spawn and every landmark, verifies zero DX12 debug errors, and prints startup + steady-state JSON metrics:

```powershell
.\examples\big_city\view_big_city.cmd --smoke --width 1920 --height 1080
.\examples\gta6_fullmap\view_gta6.cmd --smoke --width 1920 --height 1080
```

### Landmark Screenshot Capture (`--capture <dir>`)

Exports 1920×1080 PNG screenshots and per-view JSON telemetry (plus `summary.json`) for all landmarks or a single `--preset N`:

```powershell
.\examples\big_city\view_big_city.cmd --capture out\big_city_world\captures_01
.\examples\big_city\view_big_city.cmd --preset 1 --capture out\big_city_world\capture_downtown
```

### Multi-Kilometer Streaming Flythrough (`--flythrough <dir>`)

Flies smoothly through the world's landmarks and back to the start (default 720 frames at 1920×1080) along a rooftop-clearing aerial spline, exercising live cell & mesh streaming and LRU eviction, saving 8 keyframe PNGs (`keyframe_00.png`..`keyframe_07.png`) and writing `flythrough.json` with P50/P95/P99/max GPU & frame timings, hitch counts (`>33.33 ms`, `>16.67 ms`, `>8.33 ms`), `top_slow_frames` root-cause breakdown, cell/mesh mount & evict totals, peak pool usage, VG/VT/VSM stats, and before/mid/end VRAM leak tracking:

```powershell
.\examples\big_city\view_big_city.cmd --flythrough out\big_city_world\flythrough_01
.\examples\gta6_fullmap\view_gta6.cmd --flythrough out\gta6_world\flythrough_01
```

## CLI Flags

- `--world <dir>`: Alternate flag form for the cooked world directory
- `--preset <1..8>`, `--eye X,Y,Z`, `--target X,Y,Z`, `--fov <deg>`: Custom starting camera
- `--macro-radius <m>`, `--mid-radius <m>`, `--near-radius <m>`: Tune 3-tier load radii
- `--width <px>`, `--height <px>`: Override viewport dimensions
- `--budget-mib <MiB>` (default `11264`, or `12288` for >4 GiB worlds), `--mesh-budget-mib <MiB>` (default `1024`)
- `--max-instances <N>` (default `524288`), `--max-cells <N>` (default `512`)
- `--vb-pool-mib <MiB>` (default `3072`, or `3840` for >4 GiB worlds; max `3968`), `--ib-pool-mib <MiB>` (default `1228`, or `1920` for >4 GiB worlds; max `2048`), `--max-materials <N>` (default `131072`), `--max-bindings <N>` (default `524288`)
- `--lod-error <px>` (default `2.0`), `--resident-lod`, `--indexed`
- `--debug`, `--debug-view <1..10>`, `--no-hud`, `--show-hud` (render HUD inside `--capture`/`--flythrough` screenshots)
