//! An opt-in, deterministic set of original architectural models. All the
//! detailing lives in portable glTF geometry or atlases, not in the renderer.
use super::{io, save, Mesh, Path, Point};

pub(super) const KINDS: [&str; 5] = ["loft", "quartz", "crown", "glass", "tree"];

/// Downtown clusters and a few smaller centers. Keep a district-specific house
/// in every cell even for the sparsest valid city.
pub(crate) fn design(
    [x, z]: [usize; 2],
    seed: u64,
    first: bool,
    district: &str,
) -> (&str, [usize; 3], [f32; 3]) {
    let centrality = [
        (1088, 1008, 360),
        (528, 576, 208),
        (1312, 1568, 250),
        (1736, 580, 176),
        (464, 1600, 160),
    ]
    .into_iter()
    .map(|(cx, cz, r)| {
        let d = (x.abs_diff(cx).pow(2) + z.abs_diff(cz).pow(2)).isqrt();
        100 - (100 * d / r).min(100)
    })
    .max()
    .unwrap();
    let mix = |bits: u32, n: usize| ((seed >> bits) as usize) % n;
    let w = 5 + mix(7, 3);
    let d = 5 + mix(11, 3);
    let tint = [
        [1., 0.96, 0.86],
        [0.78, 0.83, 0.87],
        [0.78, 0.68, 0.61],
        [0.68, 0.79, 0.83],
        [0.96, 0.94, 0.93],
        [0.54, 0.6, 0.64],
        [0.88, 0.79, 0.67],
        [0.82, 0.85, 0.87],
    ][mix(21, 8)];
    if first {
        return (district, [w, 5 + mix(14, 4), d], tint);
    }
    let roll = mix(0, 100);
    let boulevard =
        (x % 256 == 16 || x % 256 == 240 || z % 256 == 16 || z % 256 == 240) && mix(19, 2) == 0;
    if (roll < 15 && centrality < 52) || (roll < 6 || boulevard) {
        let leaf = [
            [0.51, 0.68, 0.35],
            [0.77, 0.83, 0.62],
            [0.98, 0.91, 0.56],
            [0.4, 0.58, 0.44],
        ][mix(21, 4)];
        return (
            "tree",
            [4 + mix(8, 3), 4 + mix(15, 4), 4 + mix(10, 3)],
            leaf,
        );
    }
    if roll < 72usize.saturating_sub(centrality) {
        return ("loft", [w, 5 + mix(16, 7), d], tint);
    }
    let height = 12 + mix(14, 12) + centrality * (12 + mix(33, 59)) / 100;
    let shape = if centrality > 15 && mix(29, 7) == 0 {
        "crown"
    } else if mix(26, 5) < 2 {
        "glass"
    } else {
        "quartz"
    };
    (shape, [w, height, d], tint)
}

// Four UV bands in a 128² atlas. Their borders stay inside the texels to avoid
// neighboring colors leaking through bilinear filtering.
pub(super) enum Finish {
    Windows(usize),
    Stone,
    Cap,
    Dark,
}
impl Mesh {
    pub(super) fn block(&mut self, lo: Point, hi: Point, finish: Finish) {
        let start = self.vertices.len();
        self.cuboid(lo, hi);
        for (i, v) in self.vertices[start..].iter_mut().enumerate() {
            let x = if i % 4 == 0 || i % 4 == 3 { 0.5 } else { 127.5 };
            let (top, bottom) = match finish {
                Finish::Windows(_) if i >= 16 => (0.5, 10.5),
                Finish::Windows(floors) => (32.5, 31.5 + 12. * floors.min(8) as f32),
                Finish::Stone => (12.5, 21.5),
                Finish::Cap => (0.5, 10.5),
                Finish::Dark => (24.5, 29.5),
            };
            v[6] = x / 128.;
            v[7] = if i % 4 < 2 { bottom } else { top } / 128.;
        }
    }
    pub(super) fn tier(&mut self, width: f32, depth: f32, y: f32, top: f32, finish: Finish) {
        self.block([-width, y, -depth], [width, top, depth], finish)
    }
    fn canopy(&mut self, [cx, cy, cz]: Point, [rx, ry, rz]: Point) {
        let compass = [
            [1., 0.],
            [0.71, 0.71],
            [0., 1.],
            [-0.71, 0.71],
            [-1., 0.],
            [-0.71, -0.71],
            [0., -1.],
            [0.71, -0.71],
        ];
        let ring = |i: usize, y: f32, k: f32| {
            let [a, b] = compass[i % 8];
            [cx + rx * a * k, cy + ry * y, cz + rz * b * k]
        };
        for i in 0..8 {
            let a = ring(i, 0., 1.);
            let b = ring(i + 1, 0., 1.);
            let c = ring(i, 0.68, 0.73);
            let d = ring(i + 1, 0.68, 0.73);
            let e = ring(i, -0.64, 0.72);
            let f = ring(i + 1, -0.64, 0.72);
            let first = self.vertices.len();
            self.face(&[a, c, d, b], false);
            self.face(&[c, [cx, cy + ry, cz], d], false);
            self.face(&[e, a, b, f], false);
            self.face(&[e, f, [cx, cy - ry, cz]], false);
            for p in &mut self.vertices[first..] {
                p[7] = 0.26 + 0.71 * p[7];
            }
        }
    }
    fn ribs(&mut self, half: f32, y: f32, h: f32) {
        for s in [-1., 1.] {
            for x in [-0.81, -0.33, 0.33, 0.81] {
                let a = x * half;
                let b = half * s;
                self.block(
                    [a - 0.028, y, b - 0.03],
                    [a + 0.028, h, b + 0.03],
                    Finish::Stone,
                );
                self.block(
                    [b - 0.03, y, a - 0.028],
                    [b + 0.03, h, a + 0.028],
                    Finish::Stone,
                );
            }
        }
    }
}

pub(super) fn mesh(kind: &str, detail: bool) -> Mesh {
    use Finish::*;
    let mut m = Mesh::default();
    match kind {
        "loft" => {
            m.tier(0.96, 0.96, -1., 0.77, Windows(4));
            m.tier(1., 1., 0.77, 0.83, Stone);
            m.block([-0.44, 0.83, -0.44], [0.25, 1., 0.08], Cap);
            if detail {
                m.tier(0.985, 0.985, -0.62, -0.56, Stone);
                m.tier(0.985, 0.985, 0.72, 0.756, Dark);
                for s in [-0.5, 0., 0.5] {
                    m.block([0.52, 0.83, s - 0.13], [0.77, 0.91, s + 0.13], Dark);
                    m.block([0.55, 0.91, s - 0.1], [0.74, 0.923, s + 0.1], Stone);
                }
            }
        }
        "quartz" => {
            m.tier(1., 1., -1., -0.8, Windows(1));
            m.tier(0.93, 0.93, -0.8, 0.7, Windows(8));
            m.tier(0.8, 0.8, 0.7, 0.91, Windows(1));
            m.tier(0.5, 0.38, 0.91, 1., Cap);
            if detail {
                for y in [-0.81, -0.055, 0.69, 0.9] {
                    m.tier(0.986, 0.986, y, y + 0.022, Stone);
                }
                m.ribs(0.93, -0.78, 0.68);
            }
        }
        "crown" => {
            m.tier(1., 1., -1., -0.76, Windows(3));
            m.tier(0.92, 0.92, -0.76, 0.03, Windows(8));
            m.tier(0.78, 0.78, 0.03, 0.53, Windows(6));
            m.tier(0.65, 0.65, 0.53, 0.67, Windows(2));
            m.tier(0.52, 0.52, 0.67, 0.76, Stone);
            m.tier(0.32, 0.32, 0.76, 0.83, Cap);
            m.tier(0.085, 0.085, 0.83, 1., Stone);
            if detail {
                m.ribs(0.92, -0.79, 0.05);
                m.ribs(0.78, 0., 0.55);
                m.ribs(0.65, 0.515, 0.70);
                m.tier(0.20, 0.20, 0.83, 0.888, Stone);
                for (w, y) in [(0.96, 0.02), (0.815, 0.52), (0.69, 0.655)] {
                    m.tier(w, w, y, y + 0.014, Stone);
                }
            }
        }
        "glass" => {
            m.tier(1., 1., -1., -0.86, Dark);
            m.tier(0.92, 0.96, -0.86, -0.02, Windows(7));
            m.tier(0.92, 0.96, -0.02, 0.82, Windows(7));
            m.block([-0.9, 0.82, -0.61], [0.47, 1., 0.9], Windows(2));
            if detail {
                for y in [-0.86, -0.035, 0.805] {
                    m.tier(0.962, 0.986, y, y + 0.024, Stone);
                }
                m.block([0.53, 0.82, -0.74], [0.8, 0.9, 0.63], Dark);
                for x in [-0.91, 0.91] {
                    for z in [-0.94, 0.94] {
                        m.block(
                            [x - 0.035, -0.86, z - 0.035],
                            [x + 0.035, 0.86, z + 0.035],
                            Dark,
                        );
                    }
                }
            }
        }
        "tree" => {
            m.tier(0.054, 0.054, -1., 0.28, Dark);
            if detail {
                // Five offset masses break up the silhouette at street level.
                m.tier(0.25, 0.25, -0.998, -0.979, Cap);
                m.tier(0.21, 0.21, -0.978, -0.97, Dark);
                for (p, r) in [
                    ([0.03, 0.55, -0.07], [0.72, 0.45, 0.75]),
                    ([0.44, 0.21, 0.15], [0.56, 0.47, 0.65]),
                    ([-0.38, 0.35, -0.24], [0.62, 0.47, 0.60]),
                    ([0.15, 0.10, -0.39], [0.72, 0.42, 0.61]),
                    ([-0.10, 0.18, 0.43], [0.77, 0.53, 0.57]),
                ] {
                    m.canopy(p, r);
                }
            } else {
                m.canopy([0., 0.33, 0.], [1., 0.67, 1.]);
            }
        }
        _ => unreachable!(),
    }
    m
}
type Color = [u8; 3];
fn swatch(rgb: Color, delta: i16) -> Color {
    rgb.map(|x| (x as i16 + delta).clamp(0, 255) as u8)
}
fn facade(kind: &str, x: u32, y: u32) -> Color {
    let (stone, glass, trim) = match kind {
        "glass" => ([73, 94, 107], [73, 122, 139], [176, 191, 189]),
        "crown" => ([232, 210, 167], [59, 78, 85], [249, 226, 180]),
        "loft" => ([194, 132, 94], [55, 75, 81], [236, 217, 185]),
        _ => ([219, 220, 212], [71, 101, 121], [244, 239, 227]),
    };
    if y < 12 {
        return swatch([146, 149, 142], ((x / 7 + y / 4) % 5) as i16 - 3);
    }
    if y < 24 {
        return swatch(trim, if y > 19 { -22 } else { 0 });
    }
    if y < 32 {
        return if kind == "tree" {
            [105, 74, 55]
        } else {
            [57, 63, 67]
        };
    }
    if kind == "tree" {
        let speck = crate::rank((x / 6 + 32 * (y / 6)) as u64);
        return swatch([103, 142, 78], (speck % 27) as i16 - 16);
    }
    let floor = (y - 32) / 12;
    let bay = x / 16;
    let detail = crate::rank((floor * 8 + bay) as u64);
    let icy = kind == "glass";
    let brick = kind == "loft";
    let (a, b) = (x % 16, (y - 32) % 12);
    let margin = if icy {
        1
    } else if brick {
        4
    } else {
        3
    };
    let sill = if icy { 1 } else { 2 };
    if a < margin || a >= 16 - margin || b < sill || b >= 11 {
        if brick {
            return swatch(
                stone,
                if b % 3 == 0 || (a + 4 * ((b / 3) % 2)) % 8 == 0 {
                    -15
                } else {
                    6
                },
            );
        }
        return swatch(stone, if b == 0 { -20 } else { 0 });
    }
    if b == sill || a == margin {
        return [42, 54, 63];
    }
    if a == 8 && detail & 3 != 0 {
        return swatch(stone, -32);
    }
    if b == 5 && brick {
        return [81, 76, 71];
    }
    if detail.is_multiple_of(9) {
        return [237, 184, 105];
    }
    if detail.is_multiple_of(5) && b < 7 {
        return [152, 155, 148];
    }
    swatch(glass, (detail % 36) as i16 + 22 - (floor * 5 + b) as i16)
}
pub(super) fn atlas(path: &Path, kind: &str) -> io::Result<()> {
    let mut pixels = Vec::with_capacity(128 * 128 * 4);
    for y in 0..128 {
        for x in 0..128 {
            pixels.extend_from_slice(&facade(kind, x, y));
            pixels.push(255);
        }
    }
    let mut data = Vec::new();
    {
        let mut png = png::Encoder::new(&mut data, 128, 128);
        png.set_color(png::ColorType::Rgba);
        png.set_depth(png::BitDepth::Eight);
        let mut writer = png.write_header().map_err(io::Error::other)?;
        writer.write_image_data(&pixels).map_err(io::Error::other)?;
        writer.finish().map_err(io::Error::other)?;
    }
    save(path, data)
}
