//! DirectX 12 Ultimate RHI, Windows SDK DXC discovery, adapter enumeration,
//! capability probing, DRED diagnostics, and M0 headless offscreen rendering.

#[cfg(windows)]
pub mod adapter;
#[cfg(windows)]
pub mod box_mrt;
#[cfg(windows)]
pub mod city;
#[cfg(windows)]
pub mod device;
#[cfg(windows)]
pub use vectis_dxc as dxc;
#[cfg(windows)]
pub mod offscreen;

#[cfg(windows)]
pub use adapter::{enumerate_adapters, probe_adapter_capabilities, select_adapter};
#[cfg(windows)]
pub use box_mrt::{
    render_m1_mrt_views, render_m1_mrt_views_with_dxil,
    render_m1_mrt_views_with_dxil_and_rotations, render_m1_mrt_views_with_rotations,
    MrtBatchOutput, MrtRenderScene, MrtViewOutput, MrtViewSpec,
};
#[cfg(windows)]
pub use dxc::{compile_hlsl, discover_dxc, resolve_m0_shader_dir};
#[cfg(windows)]
pub use offscreen::{
    render_m0_triangle, run_bindless_compute_probe, BACKGROUND_RGBA, COMPUTE_PROBE_MAGIC,
    FOREGROUND_RGBA,
};
