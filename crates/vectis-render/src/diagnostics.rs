//! Lossless raw attachments, and explicit display transforms for diagnostic PNGs.
use anyhow::{ensure, Result};
use vectis_math::{Aabb64, Camera, ChunkCoord, DVec3, Frustum};
use vectis_protocol::SnapshotEntityRecord;

pub const CELL: [u8; 4] = [41, 196, 255, 255];
pub const ENTITY: [u8; 4] = [255, 207, 69, 255];
pub const NODE: [u8; 4] = [196, 98, 255, 255];

pub fn bounds(
    entities: &[SnapshotEntityRecord],
    cells: &[ChunkCoord],
    side: f64,
    camera: Camera,
    width: u32,
    height: u32,
    tree_depth: Option<usize>,
) -> Result<Vec<u8>> {
    ensure!(
        width > 0 && height > 0 && (width as u64 * height as u64) <= 33_554_432,
        "invalid diagnostic resolution"
    );
    let frustum = camera.prepare(height, 1.).map_err(anyhow::Error::msg)?;
    let mut pixels = [11, 17, 29, 255].repeat((width * height) as usize);
    let mut draw = |a: Aabb64, color: [u8; 4]| {
        let v: [[f32; 3]; 8] = std::array::from_fn(|i| {
            let p = DVec3::new(
                if i & 1 == 0 { a.min.x } else { a.max.x },
                if i & 2 == 0 { a.min.y } else { a.max.y },
                if i & 4 == 0 { a.min.z } else { a.max.z },
            );
            (p - camera.position).to_f32_array()
        });
        for i in 0..8 {
            for mask in [1, 2, 4] {
                if i & mask == 0 {
                    line(
                        &mut pixels,
                        [width, height],
                        &frustum,
                        v[i],
                        v[i | mask],
                        color,
                    );
                }
            }
        }
    };
    if let Some(limit) = tree_depth {
        for (_, a) in vectis_spatial::diagnostic_tree(entities, limit) {
            draw(a, NODE);
        }
    }
    for &cell in cells {
        let min = cell.origin(side);
        draw(
            Aabb64 {
                min,
                max: min + DVec3::new(side, 0., side),
            },
            CELL,
        );
    }
    for e in entities {
        draw(e.aabb, ENTITY);
    }
    Ok(pixels)
}

fn line(
    pixels: &mut [u8],
    [w, h]: [u32; 2],
    f: &Frustum,
    mut a: [f32; 3],
    mut b: [f32; 3],
    color: [u8; 4],
) {
    for plane in f.planes {
        let d = |v| vectis_math::camera::dot3(plane, v) + plane[3];
        let (u, v) = (d(a), d(b));
        if u < 0. && v < 0. {
            return;
        }
        if (u < 0.) != (v < 0.) {
            let q = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * (u / (u - v)));
            if u < 0. {
                a = q
            } else {
                b = q
            }
        }
    }
    let [x, y, _] = f.pixel(a, w, h);
    let [x1, y1, _] = f.pixel(b, w, h);
    if ![x, y, x1, y1].iter().all(|n| n.is_finite()) {
        return;
    }
    let steps = (x1 - x)
        .abs()
        .max((y1 - y).abs())
        .ceil()
        .clamp(1., (w + h) as f32) as u32;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let px = ((x + (x1 - x) * t) as u32).min(w - 1);
        let py = ((y + (y1 - y) * t) as u32).min(h - 1);
        let offset = ((py * w + px) * 4) as usize;
        pixels[offset..offset + 4].copy_from_slice(&color);
    }
}

use anyhow::Context;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use vectis_protocol::DiagnosticChannel as Channel;

fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    ensure!(
        rgba.len() == w as usize * h as usize * 4,
        "invalid RGBA size {}",
        path.display()
    );
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(File::create_new(path)?), w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgba)?;
    writer.finish()?;
    Ok(())
}

fn unorm(c: f32) -> u8 {
    (c.clamp(0., 1.) * 255.).round() as u8
}
fn srgb(c: f32) -> u8 {
    unorm(if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1. / 2.4) - 0.055
    })
}
fn float(b: &[u8]) -> f32 {
    f32::from_le_bytes(b[..4].try_into().unwrap())
}

pub fn heat(n: u32) -> [u8; 4] {
    match n {
        0 => [9, 14, 24, 255],
        1 => [21, 96, 151, 255],
        2 => [33, 192, 182, 255],
        3 => [255, 210, 54, 255],
        4..=6 => [255, 113, 31, 255],
        _ => [240, 33, 65, 255],
    }
}
pub fn visualize(channel: Channel, raw: &[u8], f: &Frustum) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    match channel {
        Channel::Albedo | Channel::Normal => {
            for pixel in raw.as_chunks::<16>().0 {
                let rgb = [float(pixel), float(&pixel[4..]), float(&pixel[8..])];
                ensure!(
                    rgb.into_iter().all(f32::is_finite),
                    "invalid {channel:?} value"
                );
                let bytes = if float(&pixel[12..]) == 0. {
                    [0; 3]
                } else if channel == Channel::Albedo {
                    rgb.map(srgb)
                } else {
                    rgb.map(|v| unorm(v * 0.5 + 0.5))
                };
                out.extend_from_slice(&bytes);
                out.push(255);
            }
        }
        Channel::Depth => {
            for z in raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
            {
                ensure!(z.is_finite() && (0.0..=1.0).contains(&z), "invalid depth");
                let gray = if z == 0. {
                    0
                } else {
                    unorm(1. - f.linear_depth(z).ln_1p() / f.planes[5][3].ln_1p()).max(1)
                };
                out.extend_from_slice(&[gray, gray, gray, 255]);
            }
        }
        Channel::OverdrawLod => {
            for p in raw.as_chunks::<4>().0 {
                out.extend_from_slice(&heat(u32::from_le_bytes(*p)));
            }
        }
        _ => out.extend_from_slice(raw),
    }
    Ok(out)
}

pub fn lod_image(ids: &[u8], levels: &BTreeMap<u32, u32>) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(ids.len());
    for b in ids.as_chunks::<4>().0 {
        let id = u32::from_le_bytes(*b);
        let color = if id == 0 {
            [9, 14, 24, 255]
        } else if *levels.get(&id).context("ID missing from LOD commands")? == 0 {
            [255, 147, 42, 255]
        } else {
            [55, 173, 255, 255]
        };
        bytes.extend_from_slice(&color);
    }
    Ok(bytes)
}

/// Save only caller-selected channels. Returned paths are relative to the view directory.
pub struct Export<'a> {
    pub width: u32,
    pub height: u32,
    pub camera: Camera,
    pub channels: &'a BTreeSet<Channel>,
    pub raw: &'a BTreeMap<Channel, Vec<u8>>,
    pub lods: Option<&'a BTreeMap<u32, u32>>,
}
impl Export<'_> {
    pub fn save(&self, path: &Path) -> Result<BTreeMap<Channel, PathBuf>> {
        let mut files = BTreeMap::new();
        let mut numeric = BTreeMap::new();
        fs::create_dir_all(path)?;
        let f = self
            .camera
            .prepare(self.height, 1.)
            .map_err(anyhow::Error::msg)?;
        for &ch in self.channels {
            let name = serde_json::to_value(ch)?.as_str().unwrap().to_owned();
            let raw = self
                .raw
                .get(&ch)
                .with_context(|| format!("missing {name}"))?;
            let count = self.width as usize * self.height as usize;
            let stride = if matches!(ch, Channel::Albedo | Channel::Normal) {
                16
            } else {
                4
            };
            ensure!(raw.len() == count * stride, "invalid {name} length");
            let file = if ch == Channel::EntityId {
                let file = PathBuf::from("entity_id.u32");
                fs::write(path.join(&file), raw)?;
                file
            } else {
                let file = PathBuf::from(format!("{name}.png"));
                let bytes = if let (Channel::OverdrawLod, Some(levels)) = (ch, self.lods) {
                    lod_image(
                        self.raw
                            .get(&Channel::EntityId)
                            .context("missing ID for LOD map")?,
                        levels,
                    )?
                } else {
                    visualize(ch, raw, &f)?
                };
                write_png(&path.join(&file), self.width, self.height, &bytes)?;
                file
            };
            let extra = match ch {
                Channel::Albedo | Channel::Normal => Some((format!("{name}.f32x4"), raw.clone())),
                Channel::Depth => {
                    let mut depth = Vec::with_capacity(raw.len());
                    for z in raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                    {
                        let distance = if z > 0. { f.linear_depth(z) } else { 0. };
                        depth.extend_from_slice(&distance.to_le_bytes());
                    }
                    Some(("depth_m.f32".to_string(), depth))
                }
                Channel::OverdrawLod => Some(("fragments.u32".to_string(), raw.clone())),
                _ => None,
            };
            if let Some((file, data)) = extra {
                fs::write(path.join(&file), data)?;
                numeric.insert(name, file);
            }
            files.insert(ch, file);
        }
        fs::write(
            path.join("channels.json"),
            serde_json::to_vec_pretty(&json!({
                "width":self.width,"height":self.height,"camera":self.camera,"channels":files,
                "raw":numeric,"origin":"top-left, tightly packed, little endian",
                "rgb":"sRGB, filmic tone curve","albedo":"linear RGB and coverage in A, preview sRGB",
                "normal":"unit world XYZ with Y up, coverage in A, preview 0.5*N+0.5",
                "depth":"forward meters reconstructed from reversed Z, clear Z 0 invalid, log preview nearer brighter",
                "wireframe_bounds":{"cell":CELL,"entity":ENTITY,"bvh":NODE},
                "overdraw_lod":{"mode":if self.lods.is_some(){"lod"}else{"overdraw"},
                    "rule":"fragments before depth test, both faces, no background or UI",
                    "legend":{"0":heat(0),"1":heat(1),"2":heat(2),"3":heat(3),"4-6":heat(4),"7+":heat(7)},
                    "lod0":"orange","lod1":"blue"}
            }))?,
        )?;
        Ok(files)
    }
}
