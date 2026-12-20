# `examples/driving_city` — Vectis V0.3 Drivable Street-Scene Sample

Four-chunk (`2 x 2`, `512 m x 512 m`) downtown street-canyon world built to exact `shaders/city.hlsl` (`streetSurface`) coordinates so procedural road markings align at **0.0 mm** with Jolt Physics (`v5.7.0`, double-precision) static collision geometry.

## Quick Launch

### 1. Interactive Driving, Character & Ragdoll Viewport

```cmd
examples\driving_city\view_v03.cmd
```

Options:
- `examples\driving_city\view_v03.cmd --replay` — launch directly into deterministic 60 Hz replay of `tracks/v03_drive_track.json`
- `examples\driving_city\view_v03.cmd --smoke` — hidden 60-frame swapchain verification check

Direct CLI launch (with optional `--adapter-luid` or `--on-foot`):

```powershell
target\release\vectis.exe --no-debug-layer drive `
  --world examples\driving_city\world.vworld `
  --width 1600 --height 900 --physical-sky --shadows --hi-z
```

### Interactive Controls

| Key | Action |
| --- | --- |
| `W` / `A` / `S` / `D` | Drive (`Seated`) / Walk (`Walking`) / Move (`Free Camera`) |
| `Space` | Handbrake (`Seated`) / Jump (`Walking`) |
| `E` | Enter / Exit `sedan_01` (mutually exclusive control handoff) |
| `R` | Trigger 7-limb constrained ragdoll (`Walking`) / Recover control (`Ragdoll`) |
| `F1` | Toggle collision debug wireframe (`WireframeBounds`: OBBs, 4 wheels, suspension rays, capsule/ragdoll limbs, contacts) |
| `F2` | Toggle Follow Camera / Free Camera (left-drag mouse + `WASD` + `QE`) |
| `F3` | Start / Stop deterministic replay of `tracks/v03_drive_track.json` |
| `1` – `7` | Switch diagnostic channels (`Rgb`, `EntityId`, `Albedo`, `Normal`, `Depth`, `WireframeBounds`, `OverdrawLod`) |
| `P` / `H` / `Esc` | Pause / Toggle HUD / Exit |

The HUD displays FPS, frame ms, GPU ms, physics step ms, speed (`m/s` & `km/h`), RPM/gear, all 4 wheels' grounded status and suspension compression, catch-up substeps, active mode (`SEATED` / `WALKING` / `RAGDOLL`), current chunk coord, and missing-chunk stalls.

## Headless End-to-End Demo & Benchmarks

### 2. Clean-Launch V0.3 Acceptance Demo (`demo-v03`)

Runs the complete M15 + M16 + M18 + M13 chain (`walk -> enter sedan_01 -> speed bump -> 8 deg ramp -> (256,256) 90 deg cross-chunk turn -> emergency stop -> exit onto asphalt -> climb 0.15 m curb & 0.30 m plaza stair -> impact_prop_01 collision -> 7-limb/6-joint ragdoll -> recover -> walk again`), proves **3x bit-exact determinism**, verifies pixel-picking on `sedan_01`, and exports RTX screenshots (`Rgb` + `WireframeBounds` + `EntityId`) for every milestone plus M13 ramp tumble:

```powershell
target\release\vectis.exe --adapter-luid 00000000:02b8c556 demo-v03 `
  --world examples\driving_city\world.vworld `
  --out out\v03-demo-run
```

### 3. Driving Performance Benchmark (`bench-drive`: Physics OFF vs ON)

Measures 1,001 warm frames along the exact same driving trajectory at 1080p and 1440p, outputting raw `frames.csv`, `frames.jsonl`, `summary.json`, and visual diagnostic parity checks:

```powershell
# 1080p Physics OFF vs ON
target\release\vectis.exe --no-debug-layer --adapter-luid 00000000:02b8c556 bench-drive `
  --world examples\driving_city\world.vworld --out out\bench-drive-1080p-off `
  --width 1920 --height 1080 --frames 1001 --physics off --physical-sky --shadows --hi-z
target\release\vectis.exe --no-debug-layer --adapter-luid 00000000:02b8c556 bench-drive `
  --world examples\driving_city\world.vworld --out out\bench-drive-1080p-on `
  --width 1920 --height 1080 --frames 1001 --physics on --physical-sky --shadows --hi-z

# 1440p Physics OFF vs ON
target\release\vectis.exe --no-debug-layer --adapter-luid 00000000:02b8c556 bench-drive `
  --world examples\driving_city\world.vworld --out out\bench-drive-1440p-off `
  --width 2560 --height 1440 --frames 1001 --physics off --physical-sky --shadows --hi-z
target\release\vectis.exe --no-debug-layer --adapter-luid 00000000:02b8c556 bench-drive `
  --world examples\driving_city\world.vworld --out out\bench-drive-1440p-on `
  --width 2560 --height 1440 --frames 1001 --physics on --physical-sky --shadows --hi-z
```

### 4. One-Shot V0.3 Verification Script (`tools/verify_v03.py`)

```powershell
python -B tools/verify_v03.py --out out/v03-verification --adapter-luid 00000000:02b8c556 --frames 1001
```

## Chunk & Avenue Layout (`chunk_size = 256.0 m`)

- **Chunks**: `(0, 0)`, `(1, 0)`, `(0, 1)`, `(1, 1)` covering `X in [0, 512)`, `Z in [0, 512)`.
- **Avenue Centerlines**:
  - West / East Avenue: `Z = 256.0 m` (`|z - 256| <= 6.10 m` carriageway, physical curbs at `Z = 249.66 m` and `Z = 262.34 m`, height `0.15 m`).
  - South / North Avenue: `X = 256.0 m` (`|x - 256| <= 6.10 m` carriageway, physical curbs at `X = 249.66 m` and `X = 262.34 m`, height `0.15 m`).
  - Central Intersection: `(256.0, 0.0, 256.0)` — unobstructed across all crosswalk setbacks (`>= 8.8 m`), exercising `X = 256 m` and `Z = 256 m` chunk-boundary crossings.

## Key Entities & Coordinates

| Entity ID | Layer | World Position (`m`) | Role |
| --- | --- | --- | --- |
| `ground_chunk_{0,1}_{0,1}` | `roads_and_obstacles` | `(128/384, -0.5, 128/384)` | Per-chunk static road ground (`top y = 0.0 m`) |
| `speed_bump_{entry,crown,exit}` | `roads_and_obstacles` | `X = 82.0, Z = 256.0` | Beveled `0.11 m` high, `1.0 m` chord speed bump |
| `ramp_{up,deck,down}_01` | `roads_and_obstacles` | `X = 134..162, Z = 256.0` | Seamless 8° entry/exit ramp + `y = 1.392 m` deck |
| `curb_{west,east,south,north}_*` | `roads_and_obstacles` | `\|d\| = 6.34 m, y in [0, 0.15]` | Physical curbs matching painted `SkyPS` curb band |
| `sidewalk_plaza_step1` / `plaza_stair_step2` | `roads_and_obstacles` | `X = 262.5..269.0, Z = 216.0` | M16 `0.15 m` curb + `0.30 m` 2-step stair |
| `bldg_*` / `lamp_*` | `buildings` | `\|d\| >= 11.5 m` / `7.4 m` | High-density 4-chunk street-canyon facades & lamps |
| `sedan_01` | `vehicles` | `(48.0, 0.85, 256.0)` `yaw=90°` | 4-wheel sedan (`mass=1400 kg`, `suspension.stiffness=2.2 Hz`) |
| `driver_01` | `vehicles` | `(45.0, 0.88, 252.5)` `yaw=90°` | Capsule character (`r=0.30 m, half_h=0.58 m, mass=75 kg`) |
| `impact_prop_01` | `vehicles` | `(260.8, 0.55, 206.0)` | Dynamic `600 kg` block near M16 stopping plaza |

## Physics Default & M18 Agent Verification Loop

- `world.vworld` keeps `physics.enabled #false` by default so physics-off vs physics-on benchmarks run on the identical world.
- Recorded trajectories live in `tracks/v03_drive_track.json` (M15 60 Hz driving inputs) and `tracks/v03_demo_scenario.json` (full M15 + M16 chain).
- **M18 Provenance Loop**: Pixel-pick `sedan_01` -> trace `physics.suspension.stiffness` (`2.2`) to `layers/vehicles.vlayer` -> override `stiffness 4.5` in `layers/vehicle_override.vlayer` -> replay `tracks/v03_drive_track.json` -> confirm chassis/suspension delta -> undo override -> replay and confirm bit-exact baseline match.
