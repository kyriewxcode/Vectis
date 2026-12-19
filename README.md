# Vectis

Vectis is an open-source, **Agent-First 3D game engine** built in native **Rust** and **DirectX 12 Ultimate**, designed for developers and AI Coding Agents to build, inspect, verify, and scale large open worlds from source.

## License

Dual-licensed under either of:

- MIT License ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option.

## Current Milestone: M0 (Minimal Runnable Foundation)

- Rust Cargo Workspace (`MIT OR Apache-2.0`)
- Windows SDK `dxc.exe` auto-discovery & HLSL SM 6.6 -> DXIL compilation
- DXGI adapter enumeration (`--list-adapters`, `--adapter-luid`, `--adapter warp`) with SM 6.6 / Resource Binding Tier 3 / sampler heap & graphics pipeline capability probing
- Headless DX12 offscreen triangle rendering via SM 6.6 Bindless `ResourceDescriptorHeap` with PNG output and exact foreground/background pixel readback
- Isolated `vectis-worker` process supervised by `vectis-supervisor` with forced-kill recovery (`WORKER_EXITED`)

## Quick Start (Windows)

```powershell
cargo check --workspace
cargo test --workspace
cargo run -p vectis-cli -- --version
cargo run -p vectis-cli -- --list-adapters
cargo run -p vectis-cli -- render-triangle --output out/m0_triangle.png
```
