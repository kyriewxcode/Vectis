//! Exercise the real RHI entry points, bypassing CLI and worker validation.
#![cfg(windows)]

use std::fs;
use std::os::windows::fs::OpenOptionsExt;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use vectis_protocol::{AdapterSelection, ErrorCode, RenderTriangleRequest};
use vectis_rhi_dx12::{
    discover_dxc, render_m0_triangle, render_m1_mrt_views, render_m1_mrt_views_with_dxil,
    MrtRenderScene,
};

#[test]
fn m5_diagnostics_png() {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let root = std::env::temp_dir().join(format!("vectis-png-{}-{stamp}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let path = root.join("triangle.png");
    let mut request = RenderTriangleRequest {
        adapter: AdapterSelection::Warp,
        width: 127,
        height: 73,
        output_png: Some(path.clone()),
        ..Default::default()
    };
    let report = render_m0_triangle("m5-odd", &request).unwrap();
    assert!(report.all_checks_passed);
    let good = fs::read(&path).unwrap();
    let mut reader = png::Decoder::new(good.as_slice()).read_info().unwrap();
    let mut pixels = vec![0; reader.output_buffer_size()];
    let info = reader.next_frame(&mut pixels).unwrap();
    assert_eq!((info.width, info.height), (127, 73));
    // Independently check a pair of vertical reflections in the encoded image.
    let rgba = |x: usize, y: usize| &pixels[4 * (y * 127 + x)..][..4];
    assert_eq!(rgba(40, 24), [16, 24, 40, 255]);
    assert_eq!(rgba(40, 48), [232, 93, 42, 255]);
    assert!(report
        .pixel_probes
        .iter()
        .any(|p| { p.x < request.width / 2 && p.y > request.height / 2 && p.expected.r == 232 }));

    // A Windows reader which denies delete sharing forces the actual rename to fail.
    let exclusive = fs::OpenOptions::new()
        .read(true)
        .share_mode(0)
        .open(&path)
        .unwrap();
    request.width = 33;
    request.height = 35;
    let err = render_m0_triangle("m5-locked", &request).unwrap_err();
    assert_eq!(err.code, ErrorCode::IoError);
    drop(exclusive);
    assert_eq!(fs::read(&path).unwrap(), good);
    assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
    render_m0_triangle("m5-replace", &request).unwrap();
    assert_ne!(fs::read(&path).unwrap(), good);
    fs::remove_file(path).unwrap();
    fs::remove_dir(root).unwrap();
}

#[test]
fn m5_diagnostics_flags() {
    let request = RenderTriangleRequest {
        enable_debug_layer: false,
        enable_gbv: true,
        shader_dir: Some(Path::new("missing-shaders").into()),
        ..Default::default()
    };
    let err = render_m0_triangle("m5-flags", &request).unwrap_err();
    assert_eq!(err.code, ErrorCode::InvalidArgument);
    let scene = MrtRenderScene {
        adapter: &request.adapter,
        enable_debug_layer: false,
        enable_gbv: true,
        shader_dir: request.shader_dir.as_deref(),
        chunk_size: 256.0,
        sun_angle_deg: [35.0, 55.0],
        entities: &[],
    };
    let err = render_m1_mrt_views(&scene, &[]).err().unwrap();
    assert_eq!(err.code, ErrorCode::InvalidArgument);
    let err = render_m1_mrt_views_with_dxil(&scene, &[], discover_dxc().unwrap(), &[], &[])
        .err()
        .unwrap();
    assert_eq!(err.code, ErrorCode::InvalidArgument);
}
