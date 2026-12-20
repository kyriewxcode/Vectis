//! Pure-Rust equirectangular HDRI loader (OpenEXR `.exr`, Radiance `.hdr` RGBE,
//! and `.png` fallback) with energy-preserving 2x box-filter downsampling and
//! full linear RGBA32F mip chain generation.
use anyhow::{bail, ensure, Context, Result};
use std::path::Path;

/// Maximum horizontal resolution retained in memory after energy-preserving box
/// downsampling. Matches 1:1 equatorial texel density for a `512x512x6` cubemap.
pub const MAX_ENV_WIDTH: u32 = 2048;
/// Maximum vertical resolution retained in memory (`MAX_ENV_WIDTH / 2`).
pub const MAX_ENV_HEIGHT: u32 = 1024;
/// Upper radiance clamp kept strictly below IEEE-754 binary16 max finite (`65504.0`)
/// so GPU `R16G16B16A16_FLOAT` cubemaps never overflow to `+Inf`.
pub const MAX_RADIANCE: f32 = 65_000.0;

pub struct LoadedHdri {
    pub width: u32,
    pub height: u32,
    /// Full mip chain from level 0 (`width x height`) down to `1 x 1`, RGBA32F tightly packed.
    pub mips: Vec<(u32, u32, Vec<f32>)>,
}

impl LoadedHdri {
    /// Construct a `LoadedHdri` from tightly packed linear RGBA32F pixel data,
    /// sanitizing non-finite/negative values, clamping radiance to `MAX_RADIANCE`,
    /// downsampling to `MAX_ENV_WIDTH x MAX_ENV_HEIGHT` if needed, and building
    /// the complete RGBA32F mip chain down to `1 x 1`.
    pub fn from_rgba32f(width: u32, height: u32, mut rgba: Vec<f32>) -> Result<Self> {
        ensure!(
            width > 0 && height > 0 && width <= 16384 && height <= 16384,
            "invalid HDRI dimensions {width}x{height}"
        );
        let expected_len = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .context("HDRI pixel buffer size overflow")?;
        ensure!(
            rgba.len() == expected_len,
            "HDRI RGBA32F buffer length mismatch: got {}, expected {expected_len}",
            rgba.len()
        );

        for px in rgba.as_chunks_mut::<4>().0 {
            px[0] = sanitize_radiance(px[0]);
            px[1] = sanitize_radiance(px[1]);
            px[2] = sanitize_radiance(px[2]);
            px[3] = 1.0;
        }

        let (mut w, mut h) = (width, height);
        // Energy-preserving 2x box downsample until within MAX_ENV_WIDTH x MAX_ENV_HEIGHT.
        while w > MAX_ENV_WIDTH || h > MAX_ENV_HEIGHT {
            let (nw, nh, next) = downsample_rgba32f(&rgba, w, h);
            w = nw;
            h = nh;
            rgba = next;
        }

        let mut mips = Vec::new();
        let (mut mw, mut mh) = (w, h);
        let mut cur = rgba;
        loop {
            mips.push((mw, mh, cur));
            if mw == 1 && mh == 1 {
                break;
            }
            let prev = &mips.last().unwrap().2;
            let (nw, nh, next) = downsample_rgba32f(prev, mw, mh);
            mw = nw;
            mh = nh;
            cur = next;
        }

        Ok(Self {
            width: w,
            height: h,
            mips,
        })
    }
}

#[inline]
fn sanitize_radiance(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, MAX_RADIANCE)
    } else {
        0.0
    }
}

pub fn load_hdri(path: &Path) -> Result<LoadedHdri> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let (w, h, rgba) = match ext.as_str() {
        "exr" => decode_openexr(path)?,
        "hdr" | "pic" => decode_radiance_hdr(path)?,
        "png" => decode_png_linear(path)?,
        other => bail!(
            "unsupported HDRI format '.{other}' for '{}'",
            path.display()
        ),
    };
    LoadedHdri::from_rgba32f(w, h, rgba)
}

/// Pure-Rust OpenEXR decoder supporting NONE, RLE, ZIPS, ZIP, PIZ, PXR24, and B44
/// compressions and F16/F32/U32 channels via the `exr` crate.
pub fn decode_openexr(path: &Path) -> Result<(u32, u32, Vec<f32>)> {
    use exr::prelude::*;

    // Fast path: standard RGB/RGBA first layer (fills missing alpha with 1.0).
    let rgba_result = read_first_rgba_layer_from_file(
        path,
        |resolution, _| {
            let w = resolution.x();
            let h = resolution.y();
            (w, h, vec![0.0_f32; w * h * 4])
        },
        |buf, pos, (r, g, b, _a): (f32, f32, f32, f32)| {
            let idx = (pos.y() * buf.0 + pos.x()) * 4;
            buf.2[idx] = sanitize_radiance(r);
            buf.2[idx + 1] = sanitize_radiance(g);
            buf.2[idx + 2] = sanitize_radiance(b);
            buf.2[idx + 3] = 1.0;
        },
    );

    if let Ok(image) = rgba_result {
        let (w, h, pixels) = image.layer_data.channel_data.pixels;
        ensure!(
            w > 0 && h > 0 && w <= 16384 && h <= 16384,
            "invalid OpenEXR dimensions {w}x{h} in '{}'",
            path.display()
        );
        return Ok((w as u32, h as u32, pixels));
    }

    // Fallback for single-channel luminance (`Y`) or non-standard channel naming.
    let image = read_first_flat_layer_from_file(path)
        .with_context(|| format!("decode OpenEXR '{}'", path.display()))?;
    let size = image.layer_data.size;
    let (w, h) = (size.x(), size.y());
    ensure!(
        w > 0 && h > 0 && w <= 16384 && h <= 16384,
        "invalid OpenEXR dimensions {w}x{h} in '{}'",
        path.display()
    );

    let channels = &image.layer_data.channel_data.list;
    let find_channel = |targets: &[&str]| {
        channels.iter().find(|ch| {
            let name = ch.name.to_string();
            let leaf = name.rsplit('.').next().unwrap_or(&name);
            targets.iter().any(|t| leaf.eq_ignore_ascii_case(t))
        })
    };

    let sample_at = |ch: &AnyChannel<FlatSamples>, idx: usize| -> f32 {
        let v = match &ch.sample_data {
            FlatSamples::F16(vals) => vals[idx].to_f32(),
            FlatSamples::F32(vals) => vals[idx],
            FlatSamples::U32(vals) => vals[idx] as f32,
        };
        sanitize_radiance(v)
    };

    let mut out = vec![0.0_f32; w * h * 4];
    if let (Some(rc), Some(gc), Some(bc)) = (
        find_channel(&["R", "Red"]),
        find_channel(&["G", "Green"]),
        find_channel(&["B", "Blue"]),
    ) {
        for i in 0..(w * h) {
            out[i * 4] = sample_at(rc, i);
            out[i * 4 + 1] = sample_at(gc, i);
            out[i * 4 + 2] = sample_at(bc, i);
            out[i * 4 + 3] = 1.0;
        }
        return Ok((w as u32, h as u32, out));
    }

    if let Some(yc) = find_channel(&["Y", "L", "Luminance"]) {
        for i in 0..(w * h) {
            let y = sample_at(yc, i);
            out[i * 4] = y;
            out[i * 4 + 1] = y;
            out[i * 4 + 2] = y;
            out[i * 4 + 3] = 1.0;
        }
        return Ok((w as u32, h as u32, out));
    }

    let names: Vec<String> = channels.iter().map(|c| c.name.to_string()).collect();
    bail!(
        "OpenEXR '{}' has no supported RGB or Y channels (found: {:?})",
        path.display(),
        names
    );
}

fn rgbe_to_rgb(r: u8, g: u8, b: u8, e: u8) -> [f32; 3] {
    if e == 0 {
        return [0.0, 0.0, 0.0];
    }
    let scale = (2.0_f32).powi(i32::from(e) - (128 + 8));
    let clamp_v = |u: u8| sanitize_radiance((f32::from(u) + 0.5) * scale);
    [clamp_v(r), clamp_v(g), clamp_v(b)]
}

fn decode_radiance_hdr(path: &Path) -> Result<(u32, u32, Vec<f32>)> {
    let data = std::fs::read(path).with_context(|| format!("read HDRI '{}'", path.display()))?;
    ensure!(
        data.starts_with(b"#?RADIANCE") || data.starts_with(b"#?RGBE"),
        "invalid Radiance .hdr signature in '{}'",
        path.display()
    );

    // Parse header lines until empty line.
    let mut pos = 0usize;
    let mut saw_empty = false;
    while pos < data.len() {
        let line_end = data[pos..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|p| pos + p)
            .unwrap_or(data.len());
        let line = std::str::from_utf8(&data[pos..line_end])
            .unwrap_or("")
            .trim_end_matches('\r');
        pos = (line_end + 1).min(data.len());
        if line.is_empty() {
            saw_empty = true;
            break;
        }
    }
    ensure!(saw_empty && pos < data.len(), "truncated Radiance header");

    // Parse resolution line, e.g. `-Y 2048 +X 4096`.
    let res_end = data[pos..]
        .iter()
        .position(|&b| b == b'\n')
        .map(|p| pos + p)
        .context("missing Radiance resolution line")?;
    let res_line = std::str::from_utf8(&data[pos..res_end])
        .context("invalid UTF-8 resolution line")?
        .trim();
    pos = res_end + 1;

    let parts: Vec<&str> = res_line.split_whitespace().collect();
    ensure!(
        parts.len() == 4,
        "unexpected Radiance resolution '{res_line}'"
    );
    let (flip_y, h, flip_x, w): (bool, usize, bool, usize) = match (parts[0], parts[2]) {
        ("-Y", "+X") => (false, parts[1].parse()?, false, parts[3].parse()?),
        ("+Y", "+X") => (true, parts[1].parse()?, false, parts[3].parse()?),
        ("-Y", "-X") => (false, parts[1].parse()?, true, parts[3].parse()?),
        ("+Y", "-X") => (true, parts[1].parse()?, true, parts[3].parse()?),
        _ => bail!("unsupported Radiance orientation '{res_line}'"),
    };
    ensure!(
        w > 0 && h > 0 && w <= 16384 && h <= 16384,
        "invalid HDRI dims {w}x{h}"
    );

    let mut out = vec![0.0_f32; w * h * 4];
    let mut scanline = vec![0u8; w * 4];

    for row in 0..h {
        let dst_y = if flip_y { h - 1 - row } else { row };
        if pos + 4 <= data.len()
            && data[pos] == 2
            && data[pos + 1] == 2
            && (data[pos + 2] & 0x80) == 0
            && (8..=32767).contains(&w)
        {
            let sw = ((data[pos + 2] as usize) << 8) | (data[pos + 3] as usize);
            ensure!(
                sw == w,
                "Radiance RLE scanline width mismatch ({sw} != {w})"
            );
            pos += 4;
            for ch in 0..4 {
                let mut x = 0usize;
                while x < w {
                    ensure!(pos < data.len(), "truncated Radiance RLE scanline");
                    let code = data[pos];
                    pos += 1;
                    if code > 128 {
                        let run = (code - 128) as usize;
                        ensure!(
                            x + run <= w && pos < data.len(),
                            "invalid Radiance RLE run length"
                        );
                        let val = data[pos];
                        pos += 1;
                        for k in 0..run {
                            scanline[(x + k) * 4 + ch] = val;
                        }
                        x += run;
                    } else {
                        let count = code as usize;
                        ensure!(
                            count > 0 && x + count <= w && pos + count <= data.len(),
                            "invalid Radiance RLE literal run"
                        );
                        for k in 0..count {
                            scanline[(x + k) * 4 + ch] = data[pos + k];
                        }
                        pos += count;
                        x += count;
                    }
                }
            }
        } else {
            // Uncompressed or legacy RLE RGBE scanline.
            let mut x = 0usize;
            let mut rshift = 0u32;
            while x < w {
                ensure!(pos + 4 <= data.len(), "truncated Radiance scanline");
                let rgbe = [data[pos], data[pos + 1], data[pos + 2], data[pos + 3]];
                pos += 4;
                if rgbe[0] == 1 && rgbe[1] == 1 && rgbe[2] == 1 && x > 0 {
                    let count = (rgbe[3] as usize) << rshift;
                    ensure!(x + count <= w, "legacy Radiance RLE overflow");
                    let prev = [
                        scanline[(x - 1) * 4],
                        scanline[(x - 1) * 4 + 1],
                        scanline[(x - 1) * 4 + 2],
                        scanline[(x - 1) * 4 + 3],
                    ];
                    for k in 0..count {
                        scanline[(x + k) * 4..(x + k) * 4 + 4].copy_from_slice(&prev);
                    }
                    x += count;
                    rshift += 8;
                } else {
                    scanline[x * 4..x * 4 + 4].copy_from_slice(&rgbe);
                    x += 1;
                    rshift = 0;
                }
            }
        }

        for x in 0..w {
            let dst_x = if flip_x { w - 1 - x } else { x };
            let s = x * 4;
            let rgb = rgbe_to_rgb(
                scanline[s],
                scanline[s + 1],
                scanline[s + 2],
                scanline[s + 3],
            );
            let d = (dst_y * w + dst_x) * 4;
            out[d] = rgb[0];
            out[d + 1] = rgb[1];
            out[d + 2] = rgb[2];
            out[d + 3] = 1.0;
        }
    }

    Ok((w as u32, h as u32, out))
}

fn srgb_u8_to_linear(u: u8) -> f32 {
    let c = f32::from(u) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn decode_png_linear(path: &Path) -> Result<(u32, u32, Vec<f32>)> {
    let file = std::fs::File::open(path).with_context(|| format!("open '{}'", path.display()))?;
    let mut decoder = png::Decoder::new(std::io::BufReader::new(file));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info()?;
    let mut buf = vec![0u8; reader.output_buffer_size()];
    let info = reader.next_frame(&mut buf)?;
    let (w, h) = (info.width, info.height);
    let count = w as usize * h as usize;
    let mut out = vec![0.0_f32; count * 4];
    match info.color_type {
        png::ColorType::Rgba => {
            for i in 0..count {
                out[i * 4] = srgb_u8_to_linear(buf[i * 4]);
                out[i * 4 + 1] = srgb_u8_to_linear(buf[i * 4 + 1]);
                out[i * 4 + 2] = srgb_u8_to_linear(buf[i * 4 + 2]);
                out[i * 4 + 3] = 1.0;
            }
        }
        png::ColorType::Rgb => {
            for i in 0..count {
                out[i * 4] = srgb_u8_to_linear(buf[i * 3]);
                out[i * 4 + 1] = srgb_u8_to_linear(buf[i * 3 + 1]);
                out[i * 4 + 2] = srgb_u8_to_linear(buf[i * 3 + 2]);
                out[i * 4 + 3] = 1.0;
            }
        }
        png::ColorType::Grayscale => {
            for i in 0..count {
                let g = srgb_u8_to_linear(buf[i]);
                out[i * 4..i * 4 + 4].copy_from_slice(&[g, g, g, 1.0]);
            }
        }
        png::ColorType::GrayscaleAlpha => {
            for i in 0..count {
                let g = srgb_u8_to_linear(buf[i * 2]);
                out[i * 4..i * 4 + 4].copy_from_slice(&[g, g, g, 1.0]);
            }
        }
        other => bail!("unsupported PNG HDRI color type {other:?}"),
    }
    Ok((w, h, out))
}

fn downsample_rgba32f(src: &[f32], w: u32, h: u32) -> (u32, u32, Vec<f32>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0.0_f32; nw as usize * nh as usize * 4];
    for y in 0..nh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (y * 2 + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (x * 2 + 1).min(w - 1);
            let idx = |px: u32, py: u32| (py as usize * w as usize + px as usize) * 4;
            let a = idx(sx0, sy0);
            let b = idx(sx1, sy0);
            let c = idx(sx0, sy1);
            let d = idx(sx1, sy1);
            let o = (y as usize * nw as usize + x as usize) * 4;
            for k in 0..3 {
                out[o + k] = 0.25 * (src[a + k] + src[b + k] + src[c + k] + src[d + k]);
            }
            out[o + 3] = 1.0;
        }
    }
    (nw, nh, out)
}
