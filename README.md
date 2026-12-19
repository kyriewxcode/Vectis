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
```
