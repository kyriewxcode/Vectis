use vectis_math::{Camera, ChunkCoord, DVec3, OrthoCamera, Projection, Vec3};

fn camera() -> Camera {
    Camera {
        position: DVec3::ZERO,
        forward: Vec3::new(0., 0., -1.),
        up: Vec3::new(0., 1., 0.),
        near: 1.,
        far: 100.,
        projection: Projection::Perspective {
            vertical_fov_deg: 90.,
            aspect: 1.,
        },
    }
}

#[test]
fn m3_camera_precision() {
    let sample = |offset: f64| {
        let mut cam = camera();
        cam.position = DVec3::new(offset - 0.125, 8., offset + 17.);
        let pos = DVec3::new(offset + 0.25, 5., offset - 1.);
        let chunk = ChunkCoord::from_world_pos(pos, 256.);
        let rel = chunk.relative_origin_f32(256., cam.position);
        let local = (pos - chunk.origin(256.)).to_f32_array();
        cam.prepare(1024, 32.).unwrap().pixel(
            std::array::from_fn(|i| rel[i] + local[i]),
            1024,
            1024,
        )
    };
    assert_eq!(sample(0.), sample(256_000_000_000.));
    assert_eq!(sample(0.), sample(-256_000_000_000.));
    let cam = camera().prepare(1024, 32.).unwrap();
    for d in [1., 2., 59., 100.] {
        let depth = cam.pixel([0., 0., -d], 1024, 1024)[2];
        assert!((cam.linear_depth(depth) - d).abs() < 0.0001);
    }
}

#[test]
fn m3_camera_planes() {
    let f = camera().prepare(256, 10.).unwrap();
    // Independent test of eight corners in view space, including closed boundaries.
    for x in [-12., -11., -1., 0., 11., 12.] {
        for y in [-12., -11., 0., 11., 12.] {
            for z in [-102., -101., -10., -1., 0., 2.] {
                let mut hit = [false; 6];
                for i in 0..8 {
                    let s = |b| if i & (1 << b) == 0 { -1. } else { 1. };
                    let (u, v, d) = (x + s(0), y + s(1), -z + s(2));
                    for (a, b) in
                        hit.iter_mut()
                            .zip([u >= -d, u <= d, v >= -d, v <= d, d >= 1., d <= 100.])
                    {
                        *a |= b
                    }
                }
                assert_eq!(
                    f.classify([x, y, z], [1.; 3], true).is_some(),
                    hit.iter().all(|v| *v)
                );
            }
        }
    }
    for v in [0., -1., 180., f32::NAN, f32::INFINITY] {
        assert!(Camera {
            projection: Projection::Perspective {
                vertical_fov_deg: v,
                aspect: 1.
            },
            ..camera()
        }
        .prepare(10, 3.)
        .is_err());
    }
    assert!(Camera {
        near: 100.,
        ..camera()
    }
    .prepare(10, 3.)
    .is_err());
    assert!(Camera {
        up: camera().forward,
        ..camera()
    }
    .prepare(10, 3.)
    .is_err());
}

#[test]
fn m3_camera_lod() {
    let f = camera().prepare(512, 32.).unwrap();
    for (d, want) in [(1., 0), (17., 0), (17.1, 1), (99., 1)] {
        assert_eq!(f.classify([0., 0., -d], [1.; 3], true), Some(want));
        assert_eq!(f.classify([0., 0., -d], [1.; 3], false), Some(0));
    }
    let ortho = OrthoCamera::top_down(-256., 100., -256., 32., 16., 0.5, 300.);
    let f = Camera::from(ortho).prepare(80, 10.).unwrap();
    assert_eq!(f.rows, ortho.view_proj_relative_rows());
    for d in [2., 10., 150.] {
        assert_eq!(f.classify([0., -d, 0.], [1.; 3], true), Some(0));
        assert_eq!(f.classify([0., -d, 0.], [0.9; 3], true), Some(1));
    }
}
