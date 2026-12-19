#![cfg(windows)]
use vectis_math::{Aabb64, ChunkCoord, DVec3, OrthoCamera};
use vectis_protocol::{AdapterSelection, SnapshotEntityRecord};
use vectis_rhi_dx12::{render_m1_mrt_views, MrtRenderScene, MrtViewSpec};

fn building(id: &str, x: f64, h: f64, color: [f32; 3]) -> SnapshotEntityRecord {
    let position = DVec3::new(x, h, 128.0);
    let half_extents = DVec3::new(1.0, h, 1.0);
    let aabb = Aabb64::from_center_half_extents(position, half_extents);
    SnapshotEntityRecord {
        entity_id: id.into(),
        home_chunk: ChunkCoord::from_world_pos(position, 256.0),
        intersected_chunks: aabb.intersected_chunks(256.0),
        asset: "builtin:box".into(),
        mesh_hash: "box".into(),
        position,
        half_extents,
        color,
        aabb,
    }
}

#[test]
fn review_mrt_cross_chunk_and_depth() {
    for moved in [false, true] {
        let entities = [
            building("A", if moved { 260.0 } else { 252.0 }, 6.0, [1.0, 0.0, 0.0]),
            building("B", 261.5, 4.0, [0.0, 1.0, 0.0]),
        ];
        let scene = MrtRenderScene {
            adapter: &AdapterSelection::Warp,
            enable_debug_layer: true,
            enable_gbv: false,
            shader_dir: None,
            chunk_size: 256.0,
            sun_angle_deg: [35.0, 55.0],
            entities: &entities,
        };
        let views = [MrtViewSpec {
            name: "top".into(),
            width: 513,
            height: 511,
            camera: OrthoCamera::top_down(256.0, 50.0, 128.0, 24.0, 24.0, 1.0, 100.0),
            rgb_png_out: None,
            entity_id_u32_out: None,
        }];
        let batch = render_m1_mrt_views(&scene, &views).expect("WARP render");
        assert!(
            batch.debug_layer_messages.is_empty(),
            "{:?}",
            batch.debug_layer_messages
        );
        let view = &batch.views[0];
        // Hard-coded pixels from the orthographic projection, independent of the engine helper.
        for (x, expected) in [
            (171, if moved { "" } else { "A" }),
            (342, if moved { "A" } else { "" }),
            (358, if moved { "A" } else { "B" }),
            (374, "B"),
        ] {
            let i = 255 * 513 + x;
            let short_id = view.entity_ids[i];
            let hit = if short_id == 0 {
                ""
            } else {
                &view.short_id_to_entity[&short_id]
            };
            assert_eq!(hit, expected, "moved={moved} x={x}");
            let color = &view.rgba8[i * 4..i * 4 + 3];
            match expected {
                "A" => assert!(color[0] > color[1]),
                "B" => assert!(color[1] > color[0]),
                _ => assert_eq!(color, [16, 24, 40]),
            }
        }
    }
}
