//! Deterministic, source-only Streaming City fixture. No runtime engine dependency.

mod assets;

use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::{self, Write as _};
use std::path::Path;

use serde::Serialize;
use serde_json::json;

const SIDE: usize = 8;
const CHUNKS: usize = SIDE * SIDE;
const SEED: u64 = 0x5645_4354_4953;
const WORLD: &str = r#"schema_version 1
chunk_size 256.0
units "meters"

lighting {
    sun_angle azimuth=35.0 elevation=55.0
}

layers {
    layer "base_city" path="layers/base_city.vlayer"
    layer "props_override" path="layers/props_override.vlayer"
}
"#;

#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct CityReport {
    pub instances: usize,
    pub chunks: usize,
    pub texture: String,
}

const LOW_TRACK: [[f64; 3]; 5] = [
    [128., 24., 128.],
    [1920., 24., 1920.],
    [128., 24., 128.],
    [1920., 24., 1920.],
    [128., 24., 128.],
];
const HIGH_TRACK: [[f64; 3]; 5] = [
    [1024., 2200., 1024.],
    [480., 1600., 1536.],
    [1536., 1200., 1536.],
    [1536., 1600., 480.],
    [1024., 2200., 1024.],
];

/// Position in meters for the 1-based tick, clamped to the recorded diagonal track.
/// A single tick samples the start. The return legs run backwards along the street.
pub fn low_camera(tick: u64, ticks: u64) -> [f64; 3] {
    sample(&LOW_TRACK, tick, ticks)
}

/// Interpolate the same four segments written to tracks/high.json.
pub fn high_camera(tick: u64, ticks: u64) -> [f64; 3] {
    sample(&HIGH_TRACK, tick, ticks)
}

fn sample(track: &[[f64; 3]], tick: u64, ticks: u64) -> [f64; 3] {
    let steps = ticks.saturating_sub(1).max(1);
    let t = tick.saturating_sub(1).min(steps) as f64 / steps as f64 * (track.len() - 1) as f64;
    let i = (t as usize).min(track.len() - 2);
    let alpha = t - i as f64;
    std::array::from_fn(|k| track[i][k] + (track[i + 1][k] - track[i][k]) * alpha)
}

fn save(path: &Path, data: impl AsRef<[u8]>) -> io::Result<()> {
    OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut f| f.write_all(data.as_ref()))
        .map_err(|e| io::Error::new(e.kind(), format!("{}: {e}", path.display())))
}

fn save_json(path: &Path, data: &impl Serialize) -> io::Result<()> {
    save(path, serde_json::to_vec_pretty(data)?)
}

// SplitMix64 finalizer ranks plots independently of the requested city size.
fn rank(key: u64) -> u64 {
    let mut x = key ^ SEED;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

fn entity(
    layer: &mut String,
    id: &str,
    model: &str,
    x: f64,
    z: f64,
    [w, h, d]: [usize; 3],
    tint: Option<[f32; 3]>,
) {
    writeln!(
        layer,
        r#"
entity "{id}" {{
    asset "assets/{model}.gltf"
    position x={x:.1} y={h}.0 z={z:.1}
    half_extents x={w}.0 y={h}.0 z={d}.0"#
    )
    .expect("writing a String cannot fail");
    if let Some([r, g, b]) = tint {
        writeln!(layer, "    color r={r:.3} g={g:.3} b={b:.3}").unwrap();
    }
    layer.push_str("}\n");
}

#[derive(Clone, Copy, PartialEq)]
enum Layout {
    Standard,
    Skyline,
    Arcade,
}

fn write_block(layer: &mut String, cx: usize, cz: usize, count: usize, layout: Layout) {
    let mut lots = count - 1;
    if cz == 0 && cx <= 1 {
        let (id, x, height) = if cx == 0 {
            ("city_A", 252., 6)
        } else {
            ("city_B", 261.5, 4)
        };
        entity(layer, id, "landmark", x, 128., [1, height, 1], None);
        lots -= 1;
    }

    let x0 = 256 * cx;
    let z0 = 256 * cz;
    // Only these shared shelters cross an internal east boundary. Keep the
    // rightmost column inside the city and clear of all 16 m building plots.
    let shelter_x = x0 + if cx + 1 == SIDE { 252 } else { 255 };
    entity(
        layer,
        &format!("shelter_{cx}_{cz}"),
        "shelter",
        shelter_x as f64,
        (z0 + 72) as f64,
        [3, 2, 1],
        None,
    );

    let mut plots = Vec::new();
    for j in 1..=15 {
        for i in 1..=15 {
            // Reserve the entire z=128 avenue and a clear diagonal flight path.
            if (cz == 0 && (7..=9).contains(&j)) || (cx == cz && i == j) {
                continue;
            }
            let key = ((cz * SIDE + cx) * 256 + j * 16 + i) as u64;
            plots.push((rank(key), i, j));
        }
    }
    plots.sort_unstable();
    let model = format!("district_{cx}_{cz}");
    for (lot, &(style, i, j)) in plots[..lots].iter().enumerate() {
        if layout != Layout::Standard {
            let id = format!("house_{cx}_{cz}_{i}_{j}");
            let pos = [x0 + i * 16, z0 + j * 16];
            // Leave the first plot of every block bound to its unique atlas.
            // The four districts use different detailed models so crossing the
            // city exercises page eviction even when a facade is instanced.
            if layout == Layout::Arcade && lot != 0 {
                if let Some((name, size, tint)) = assets::arcade::plot(pos, style) {
                    entity(
                        layer,
                        &id,
                        name,
                        pos[0] as f64,
                        pos[1] as f64,
                        size,
                        Some(tint),
                    );
                    continue;
                }
            }
            let (kind, size, tint) = assets::skyline::design(pos, style, lot == 0, &model);
            entity(
                layer,
                &id,
                kind,
                pos[0] as f64,
                pos[1] as f64,
                size,
                Some(tint),
            );
            continue;
        }
        let w = 3 + (style % 4) as usize;
        let d = 3 + ((style >> 8) % 4) as usize;
        let h = 4 + ((style >> 16) % 27) as usize;
        entity(
            layer,
            &format!("house_{cx}_{cz}_{i}_{j}"),
            &model,
            (x0 + i * 16) as f64,
            (z0 + j * 16) as f64,
            [w, h, d],
            None,
        );
    }
}

fn generate_files(out: &Path, instances: usize, layout: Layout) -> io::Result<CityReport> {
    // Even when a file appears after the directory check, create_new protects it.
    fs::create_dir_all(out)?;
    if fs::read_dir(out)?.next().transpose()?.is_some() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            "output must be empty",
        ));
    }
    for subdir in ["layers", "assets", "tracks"] {
        fs::create_dir(out.join(subdir))?;
    }
    let mut base = String::from("schema_version 1\n");
    for block in 0..CHUNKS {
        let count = instances / CHUNKS + usize::from(block < instances % CHUNKS);
        write_block(&mut base, block % SIDE, block / SIDE, count, layout);
    }
    assets::write_assets(out, layout != Layout::Standard, layout == Layout::Arcade)?;
    if layout == Layout::Arcade {
        save_json(&out.join("tracks/arcade.json"), &assets::arcade::views())?;
    }
    save(&out.join("layers/base_city.vlayer"), base)?;
    save(
        &out.join("layers/props_override.vlayer"),
        "schema_version 1\n",
    )?;
    save(&out.join("world.vworld"), WORLD)?;

    for (name, positions, look_offset) in [
        ("low", LOW_TRACK, [24., -8., 24.]),
        ("high", HIGH_TRACK, [0., -1., 0.]),
    ] {
        save_json(
            &out.join(format!("tracks/{name}.json")),
            &json!({
                "tick_hz": 60, "interpolation": "linear",
                "positions": positions, "look_offset": look_offset,
                "up": if name == "low" { [0, 1, 0] } else { [0, 0, -1] },
            }),
        )?;
    }
    save(
        &out.join("README.md"),
        include_str!("../README.md").replace("\r\n", "\n"),
    )?;
    let report = CityReport {
        instances,
        chunks: CHUNKS,
        texture: "assets/district_0_0.png".to_string(),
    };
    save_json(&out.join("report.json"), &report)?;
    Ok(report)
}

/// Write a portable world into a new or empty directory, publishing report.json last.
pub fn generate(out: &Path, instances: usize) -> Result<CityReport, String> {
    generate_with_skyline(out, instances, false)
}

/// Also support an architectural showcase with the same persistent plot IDs,
/// roads, test landmarks, schedules and 64 independent district atlases.
pub fn generate_with_skyline(
    out: &Path,
    instances: usize,
    skyline: bool,
) -> Result<CityReport, String> {
    generate_layout(
        out,
        instances,
        if skyline {
            Layout::Skyline
        } else {
            Layout::Standard
        },
    )
}

/// Detailed storefronts and glazed towers with reproducible near/far cameras.
pub fn generate_arcade(out: &Path, instances: usize) -> Result<CityReport, String> {
    generate_layout(out, instances, Layout::Arcade)
}

fn generate_layout(out: &Path, instances: usize, layout: Layout) -> Result<CityReport, String> {
    // The densest restricted block has 15 × 12 plots less 12 diagonal plots.
    // Every block needs a shelter, at least one house, and space for A or B.
    let min = 3 * CHUNKS;
    let max = (15 * 12 - 12 + 1) * CHUNKS;
    if !(min..=max).contains(&instances) {
        return Err(format!(
            "city requires {min}..={max} instances, got {instances}"
        ));
    }
    generate_files(out, instances, layout)
        .map_err(|e| format!("generate city in {}: {e}", out.display()))
}
