//! Exercise the packed index builder and queue directly, without a DX12 device.
#![cfg(windows)]

#[path = "../src/city/store/packed_blend.rs"]
mod packed_blend;

use bytemuck::cast_slice;
use packed_blend::{commands, prepare};
use std::fs;
use vectis_math::{Camera, DVec3, Projection, Quat32, Vec3};
use vectis_render::scene::{Draw, Instance, Material, MAT_FLAG_ALPHA_BLEND, MAT_FLAG_ALPHA_MASK};

fn materials() -> [Material; 3] {
    [0, MAT_FLAG_ALPHA_MASK, MAT_FLAG_ALPHA_BLEND].map(|flags| Material {
        flags,
        ..Default::default()
    })
}

// A prefix mesh gives nonzero source offsets. Each of the four following
// primitives has distinct vertex IDs. BLEND is at x=8, opaque/cutout at x=-8.
fn fixture() -> (tempfile::TempDir, Instance) {
    let dir = tempfile::tempdir().unwrap();
    let mut vb = vec![[0u32; 8]; 3];
    let mut ib = vec![0u32, 1, 2];
    for s in 0..4u32 {
        let x = if s % 2 == 1 { 8f32 } else { -8. };
        for (dx, y) in [(0., 0f32), (1., 0.), (0., 1.)] {
            vb.push([(x + dx).to_bits(), y.to_bits(), 0, 0, s << 20, 0, 0, 0]);
        }
        let i = 3 * s;
        ib.extend([i + 2, i, i + 1]);
    }
    fs::write(dir.path().join("vertices.bin"), cast_slice(&vb)).unwrap();
    fs::write(dir.path().join("indices.bin"), cast_slice(&ib)).unwrap();
    let instance = Instance {
        position: [-8., 0., 10.],
        center: [0., 0., 10.],
        extent: [20., 2., 20.],
        scale: [1.; 3],
        draws: [
            Draw {
                base: 3,
                first: 3,
                count: 12,
                reserved: 1,
            },
            Draw::default(),
        ],
        material_offset: 1,
        ..Default::default()
    };
    (dir, instance)
}

fn camera() -> Camera {
    Camera::look_at(DVec3::ZERO, DVec3::UNIT_Z, 90., 1.)
}

#[test]
fn compact_disjoint_runs_keep_local_indices_and_instance_order() {
    let (dir, a) = fixture();
    let b = Instance {
        position: [-8., 0., 4.],
        center: [0., 0., 12.],
        ..a
    };
    let hidden = Instance {
        position: [0., 0., 4.],
        ..a
    };
    let plan = prepare(dir.path(), &[a, b, hidden], &[0, 0, 2, 1, 2], &materials()).unwrap();
    // One shared copy excludes opaque and MASK. No rebasing or winding change.
    assert_eq!(plan.indices, [5, 3, 4, 11, 9, 10]);
    let items = [(7, a), (9, b), (2, b), (4, hidden)];
    let mut cam = camera();
    for projection in [
        cam.projection,
        Projection::Ortho {
            width: 10.,
            height: 10.,
        },
    ] {
        cam.projection = projection;
        let f = cam.prepare(512, 55.).unwrap();
        assert!(hidden.reference(4, &[[0.; 4]], &f).is_some());
        for first in [15, 1203] {
            // Without and with the optional shadow tail.
            let queue = plan.queue(&items, first).unwrap();
            let draws = commands(&queue, &[[0.; 4]], &f);
            // Sort on the original centers. Equal depths preserve input ID order.
            assert_eq!(draws.iter().map(|d| d.slot).collect::<Vec<_>>(), [9, 2, 7]);
            for d in draws {
                assert_eq!((d.lod, d.first, d.count, d.base), (0, first, 6, 3));
            }
        }
    }
}

#[test]
fn contiguous_range_reuses_original_ib_and_transforms_tight_bounds() {
    let (dir, a) = fixture();
    let plan = prepare(dir.path(), &[a], &[0, 0, 2, 0, 0], &materials()).unwrap();
    assert!(plan.indices.is_empty());
    let q = Quat32::from_axis_angle(Vec3::new(0., 1., 0.), std::f32::consts::FRAC_PI_2);
    let front = Instance {
        rotation: [q.x, q.y, q.z, q.w],
        position: [0.; 3],
        scale: [-2., 1., 0.5],
        ..a
    };
    let back = Instance {
        scale: [2., 1., 0.5],
        ..front
    };
    let queue = plan.queue(&[(5, front), (4, back)], 200).unwrap();
    let f = camera().prepare(512, 55.).unwrap();
    let draws = commands(&queue, &[[0.; 4]], &f);
    assert_eq!(draws.len(), 1);
    assert_eq!((draws[0].slot, draws[0].first, draws[0].count), (5, 6, 3));
    assert!(commands(&queue, &[[0., 0., -30., 0.]], &f).is_empty());
}

#[test]
fn cache_reuses_shared_ranges_and_rebuilds_on_damage_or_alpha_change() {
    let (dir, a) = fixture();
    let path = dir.path().join("blend-indices.bin");
    let initial = [0, 0, 2, 1, 2];
    let create = |ids: &[u32]| prepare(dir.path(), &[a], ids, &materials()).unwrap();
    let p = create(&initial);
    let original = fs::read(&path).unwrap();
    assert_eq!(p.indices, create(&initial).indices);
    let mut damaged = original.clone();
    *damaged.last_mut().unwrap() ^= 1;
    fs::write(&path, damaged).unwrap();
    assert_eq!(p.indices, create(&initial).indices);
    assert_eq!(fs::read(&path).unwrap(), original);
    let all = create(&[0, 2, 2, 2, 2]);
    assert!(all.indices.is_empty());
    let f = camera().prepare(512, 55.).unwrap();
    assert_eq!(
        commands(&all.queue(&[(5, a)], 200).unwrap(), &[[0.; 4]], &f),
        [a.command(5, 0)]
    );
    let none = create(&[0, 0, 1, 0, 0]);
    assert!(none.queue(&[], 200).unwrap().is_empty());
}

#[test]
fn separate_meshes_never_share_vertex_bases_or_tail_ranges() {
    use std::io::Write;
    let (dir, a) = fixture();
    for (file, prefix) in [("vertices.bin", 3 * 32), ("indices.bin", 3 * 4)] {
        let path = dir.path().join(file);
        let data = fs::read(&path).unwrap();
        fs::OpenOptions::new()
            .append(true)
            .open(path)
            .unwrap()
            .write_all(&data[prefix..])
            .unwrap();
    }
    let mut b = a;
    b.material_offset = 5;
    b.draws[0].base += 12;
    b.draws[0].first += 12;
    let plan = prepare(
        dir.path(),
        &[b, a],
        &[0, 0, 2, 1, 2, 2, 0, 2, 0],
        &materials(),
    )
    .unwrap();
    assert_eq!(plan.indices, [5, 3, 4, 11, 9, 10, 2, 0, 1, 8, 6, 7]);
    // Make the second mesh's x=-8 triangles visible.
    b.position[0] = 8.;
    let f = camera().prepare(512, 55.).unwrap();
    let draws = commands(&plan.queue(&[(1, b), (6, a)], 900).unwrap(), &[[0.; 4]], &f);
    let ranges = draws
        .iter()
        .map(|d| (d.slot, d.base, d.first, d.count))
        .collect::<Vec<_>>();
    assert_eq!(ranges, [(1, 15, 906, 6), (6, 3, 900, 6)]);
}

#[test]
fn malformed_packed_references_are_not_drawn() {
    let (dir, a) = fixture();
    let path = dir.path().join("indices.bin");
    for bad in [0, u32::MAX] {
        let mut indices = fs::read(&path).unwrap();
        indices[24..28].copy_from_slice(&bad.to_le_bytes());
        fs::write(&path, indices).unwrap();
        assert!(prepare(dir.path(), &[a], &[0, 0, 2, 1, 2], &materials()).is_err());
    }
}
