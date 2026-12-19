//! Detailed infill on four sections of the diagonal streaming route.
use super::{skyline::Finish::*, Mesh};
use serde_json::{json, Value};

pub(super) const NAMES: [&str; 4] = ["forum", "belvedere", "prism", "terrace"];

pub(crate) fn views() -> Value {
    json!({
        "street":{"eye":[1027,5,950],"target":[1019,14,995],"fov":55},
        "facade":{"eye":[1022,22,968],"target":[1040,20,992],"fov":51},
        "district":{"eye":[1210,119,840],"target":[1014,36,1030],"fov":47}
    })
}

pub(crate) fn plot([x, z]: [usize; 2], style: u64) -> Option<(&'static str, [usize; 3], [f32; 3])> {
    let avenue = [256, 768, 1024, 1792]
        .iter()
        .position(|&axis| x.abs_diff(axis) <= 32 && z.abs_diff(axis) <= 160)?;
    let model = if avenue == 2 && x < 1024 { 1 } else { avenue };
    let height = [16, 22, 29, 14][model] + style as usize % 7;
    let tint = [
        [1., 0.98, 0.91],
        [0.90, 0.93, 0.98],
        [0.77, 0.89, 0.96],
        [1., 0.86, 0.72],
    ];
    Some((
        NAMES[model],
        [7, height, 7],
        tint[(style >> 14) as usize % tint.len()],
    ))
}

/// Keep both levels within the same shell. Narrow floor slabs, balcony rails,
/// recessed storefronts, corner fins and roof equipment are actual geometry.
pub(super) fn mesh(kind: usize, detail: bool) -> Mesh {
    let mut m = Mesh::default();
    let levels = [8, 10, 14, 7][kind];
    let half = [0.88, 0.86, 0.93, 0.81][kind];
    m.tier(0.83, 0.83, -1., -0.78, Windows(1));
    m.tier(1., 1., -0.78, -0.75, Stone);
    for y in [-0.75, 0.025] {
        m.tier(half, half, y, y + 0.775, Windows(levels / 2));
    }
    m.tier(0.97, 0.97, 0.80, 0.83, Stone);
    m.tier(0.61, 0.57, 0.83, 0.94, Windows(1));
    m.block([-0.35, 0.94, -0.2], [0.18, 1., 0.31], Cap);
    if !detail {
        return m;
    }
    let step = 1.55 / levels as f32;
    for level in 0..levels {
        let y = -0.75 + level as f32 * step;
        let edge = if (level + kind).is_multiple_of(3) {
            0.995
        } else {
            half + 0.024
        };
        m.tier(edge, edge, y, y + 0.009, Stone);
        if kind != 2 {
            for side in [-1., 1.] {
                let z = side * 0.946;
                let x = if level.is_multiple_of(2) { -0.4 } else { 0.4 };
                m.block(
                    [x - 0.37, y + 0.01, z - 0.054],
                    [x + 0.37, y + 0.018, z + 0.054],
                    Cap,
                );
                m.block(
                    [x - 0.36, y + 0.05, z - 0.008],
                    [x + 0.36, y + 0.055, z + 0.008],
                    Dark,
                );
                for p in [-0.34, 0., 0.34] {
                    m.block(
                        [x + p - 0.007, y + 0.018, z - 0.006],
                        [x + p + 0.007, y + 0.05, z + 0.006],
                        Dark,
                    );
                }
            }
        }
    }
    for side in [-1., 1.] {
        for bay in -4..=4 {
            let a = bay as f32 * half * 0.24;
            let b = side * (half + 0.016);
            let w = if kind == 2 { 0.012 } else { 0.019 };
            m.block([b - 0.026, -0.741, a - w], [b + 0.026, 0.799, a + w], Stone);
            m.block([a - w, -0.741, b - 0.024], [a + w, 0.799, b + 0.024], Stone);
        }
        for x in [-0.89, -0.45, 0., 0.45, 0.89] {
            let z = side * 0.91;
            m.block(
                [x - 0.036, -1., z - 0.034],
                [x + 0.036, -0.78, z + 0.034],
                Stone,
            );
            m.block(
                [z - 0.036, -1., x - 0.034],
                [z + 0.036, -0.78, x + 0.034],
                Stone,
            );
        }
        for i in 0..5 {
            let x = i as f32 * 0.30 - 0.67;
            let z = side * 0.744;
            m.block([x, 0.83, z - 0.09], [x + 0.18, 0.87, z + 0.09], Dark);
            m.block(
                [x + 0.02, 0.87, z - 0.07],
                [x + 0.16, 0.879, z + 0.07],
                Stone,
            );
        }
    }
    m
}
