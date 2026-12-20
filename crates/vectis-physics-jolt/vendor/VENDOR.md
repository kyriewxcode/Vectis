# Vendored JoltPhysics Source

- **Upstream Repository**: https://github.com/jrouwe/JoltPhysics
- **Pinned Release Tag**: `v5.7.0`
- **Pinned Git Commit**: `cf16769bb0ede9c45d57d06068ff0689e9702f5c`
- **License**: MIT (`vendor/JoltPhysics/LICENSE`)
- **Included Paths**: `Jolt/**`, `Build/CMakeLists.txt`, `LICENSE` (trimmed of `Samples/`, `UnitTests/`, `Assets/`, `Docs/`, `JoltViewer/`, `PerformanceTest/` to keep the repository lean and offline-hermetic).

## Integration Evaluation (Why Official C++ + Thin C ABI)

We evaluated existing Rust Jolt wrapper crates (`jolt-physics-rs`, `joltc-rs`) against building official JoltPhysics C++ (`v5.7.0`) directly with a thin, safe `extern "C"` bridge (`cpp/vectis_jolt_bridge.cpp`):

1. **Full V0.3 Feature Parity (M12–M16)**: Official JoltPhysics `v5.7.0` natively provides `JPH_DOUBLE_PRECISION` (true f64 world coordinates for M14), `JPH_CROSS_PLATFORM_DETERMINISTIC` (M12 3x bit-exact determinism), `AllowedDOFs` (M12 locked rotation / M13 6-DOF), `Box`/`Sphere`/`Capsule`/`ConvexHull`/`MeshShape`/`StaticCompoundShape`, `NarrowPhaseQuery::CastRay` (exact rotated-OBB/mesh raycasts for M13), `VehicleConstraint` + `WheeledVehicleController` (M15), `CharacterVirtual`, `Ragdoll`, `SwingTwistConstraint`/`HingeConstraint`, and `GroupFilterTable` (M16). Existing Rust wrappers lag behind Jolt 5.x or omit double precision, vehicles, character controllers, or ragdolls.
2. **Exact ABI & Macro Consistency**: Compiling `vectis_jolt_bridge` and `Jolt` in the same CMake project via `target_link_libraries(vectis_jolt_bridge PRIVATE Jolt::Jolt)` guarantees every Jolt ABI macro (`JPH_DOUBLE_PRECISION`, `JPH_CROSS_PLATFORM_DETERMINISTIC`, SIMD flags, C++17, CRT linkage) matches 100% identically.
3. **Offline Reproducible Builds & Zero-C++ Fallback**: Vendoring the minimal 4.6 MB C++ source enables deterministic offline builds on Windows x64 MSVC via CMake without network downloads in `build.rs`, while `--no-default-features` skips CMake/C++ completely for a pure-Rust fallback path.

## CMake Build Configuration

- `DOUBLE_PRECISION`: `ON` when Cargo feature `double-precision` is enabled (default), `OFF` otherwise
- `CROSS_PLATFORM_DETERMINISTIC=ON` (`/fp:precise` on MSVC, FMADD contraction disabled)
- `USE_STATIC_MSVC_RUNTIME_LIBRARY`: matches Rust CRT linkage (`OFF` / `/MD` by default; `ON` / `/MT` if `+crt-static`)
- `INTERPROCEDURAL_OPTIMIZATION=OFF` (portable static `.lib` linkage with Rust linker)
- `FLOATING_POINT_EXCEPTIONS_ENABLED=OFF`
- `GENERATE_DEBUG_SYMBOLS=OFF`
- `JPH_USE_DX12=OFF`, `JPH_USE_VK=OFF`, `JPH_USE_MTL=OFF`, `JPH_USE_CPU_COMPUTE=OFF` (pure CPU physics, no shader/SDK dependencies)
- `DEBUG_RENDERER_IN_DEBUG_AND_RELEASE=OFF`, `PROFILER_IN_DEBUG_AND_RELEASE=OFF`, `ENABLE_OBJECT_STREAM=OFF`, `ENABLE_INSTALL=OFF`
