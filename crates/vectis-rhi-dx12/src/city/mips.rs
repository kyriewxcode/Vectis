//! Upload all mip levels once per content hash. Samplers that request no
//! mipmapping clamp to level zero even when another material shares the image.
use super::*;

fn decode(x: u8, srgb: bool) -> f32 {
    let v = x as f32 / 255.;
    if !srgb {
        v
    } else if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}
fn encode(x: f32, srgb: bool) -> u8 {
    let v = if !srgb {
        x
    } else if x <= 0.0031308 {
        12.92 * x
    } else {
        1.055 * x.powf(1. / 2.4) - 0.055
    };
    (255. * v).round() as u8
}

static DECODE: std::sync::LazyLock<[f32; 256]> =
    std::sync::LazyLock::new(|| std::array::from_fn(|i| decode(i as u8, true)));

/// An even extent always has exactly four equal contributors. Keep the same
/// arithmetic order as the area filter, including linear-light RGB and linear
/// alpha. Flat channels round-trip exactly, with no need to evaluate powf.
fn downsample(src: &[u8], width: usize, height: usize, srgb: bool) -> Vec<u8> {
    if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
        return area_filter(src, width, height, srgb);
    }
    let weight = (width / 2 * (height / 2)) as f32;
    let area = (width * height) as f32;
    let row = width * 4;
    let mut out = Vec::with_capacity(width * height);
    let table = &*DECODE;
    for pair in src.chunks_exact(row * 2) {
        let (top, bottom) = pair.split_at(row);
        for (a, b) in top.as_chunks::<8>().0.iter().zip(bottom.as_chunks::<8>().0) {
            if a == b && a[..4] == a[4..] {
                out.extend_from_slice(&a[..4]);
                continue;
            }
            for c in 0..4 {
                let x = a[c];
                if x == a[c + 4] && x == b[c] && x == b[c + 4] {
                    out.push(x);
                    continue;
                }
                let color = srgb && c < 3;
                let sample = |u: u8| {
                    let v = if color {
                        table[usize::from(u)]
                    } else {
                        decode(u, false)
                    };
                    v * weight
                };
                let sum = sample(x) + sample(a[c + 4]) + sample(b[c]) + sample(b[c + 4]);
                out.push(encode(sum / area, color));
            }
        }
    }
    out
}

/// Area-weighted box filter. A 3×1 tail must retain all three texels, and
/// a 5×3 source must split the center column between both 2×1 destinations.
fn area_filter(src: &[u8], width: usize, height: usize, srgb: bool) -> Vec<u8> {
    let w = (width / 2).max(1);
    let h = (height / 2).max(1);
    let mut out = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        for x in 0..w {
            let mut sum = [0.; 4];
            let (x0, x1) = (x * width, (x + 1) * width);
            let (y0, y1) = (y * height, (y + 1) * height);
            for sy in (y0 / h)..y1.div_ceil(h) {
                let dy = y1.min((sy + 1) * h) - y0.max(sy * h);
                for sx in (x0 / w)..x1.div_ceil(w) {
                    let dx = x1.min((sx + 1) * w) - x0.max(sx * w);
                    let weight = (dx * dy) as f32;
                    let base = (sy * width + sx) * 4;
                    for c in 0..4 {
                        let u = src[base + c];
                        let linear = if srgb && c < 3 {
                            DECODE[u as usize]
                        } else {
                            decode(u, false)
                        };
                        sum[c] += linear * weight;
                    }
                }
            }
            for (c, value) in sum.into_iter().enumerate() {
                out.push(encode(value / (width * height) as f32, srgb && c < 3));
            }
        }
    }
    out
}

pub(super) struct UploadData {
    pub levels: Vec<Footprint>,
    pub payload: u64,
}
/// Append one complete mip chain to the same aligned staging buffer as
/// the other textures committed by this update. Payload excludes padding.
pub(super) fn prepare(
    d: &ID3D12Device,
    texture: &ID3D12Resource,
    base: &[u8],
    srgb: bool,
    bytes: &mut Vec<u8>,
) -> Result<UploadData> {
    let count = unsafe { texture.GetDesc() }.MipLevels;
    let mut levels = Vec::with_capacity(usize::from(count));
    let mut end = bytes.len();
    for index in 0..count {
        let offset = end.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize);
        let layout = Footprint::at(d, texture, index as u32, offset as u64);
        end = offset + layout.len();
        levels.push(layout);
    }
    bytes.resize(end, 0);
    let mut payload = 0;
    let mut data = std::borrow::Cow::Borrowed(base);
    for (index, layout) in levels.iter().enumerate() {
        let offset = layout.layout.Offset as usize;
        ensure!(
            layout.row * layout.height == data.len(),
            "mip level {index} size mismatch"
        );
        let dest = &mut bytes[offset..offset + layout.len()];
        if layout.row == layout.stride() {
            dest.copy_from_slice(&data);
        } else {
            for (src, dst) in data
                .chunks_exact(layout.row)
                .zip(dest.chunks_exact_mut(layout.stride()))
            {
                dst[..src.len()].copy_from_slice(src);
            }
        }
        payload += data.len() as u64;
        if index + 1 < levels.len() {
            data = std::borrow::Cow::Owned(downsample(&data, layout.row / 4, layout.height, srgb));
        }
    }
    Ok(UploadData { levels, payload })
}

#[test]
fn even_mips_match_area_filter_byte_for_byte() {
    let mut state = 0x114a_52b3u32;
    for (width, height) in [
        (64, 64),
        (128, 128),
        (40, 22),
        (42, 6),
        (6, 2),
        (1, 32),
        (5, 4),
    ] {
        for srgb in [false, true] {
            let mut src: Vec<_> = (0..width * height * 4)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as u8
                })
                .collect();
            let (mut w, mut h) = (width, height);
            while w > 1 || h > 1 {
                let next = downsample(&src, w, h, srgb);
                assert_eq!(next, area_filter(&src, w, h, srgb), "{w}×{h}, sRGB {srgb}");
                src = next;
                w = (w / 2).max(1);
                h = (h / 2).max(1);
            }
        }
    }
    for n in 0..=255 {
        for srgb in [false, true] {
            let mut flat = [n; 16];
            assert_eq!(
                downsample(&flat, 2, 2, srgb),
                area_filter(&flat, 2, 2, srgb)
            );
            flat[5] = 255 - n;
            assert_eq!(
                downsample(&flat, 2, 2, srgb),
                area_filter(&flat, 2, 2, srgb)
            );
        }
    }
}

#[test]
fn m4_linear_srgb_mips_and_odd_tails() {
    let bw = [0, 0, 0, 0, 255, 255, 255, 255];
    assert_eq!(downsample(&bw, 2, 1, true), [188, 188, 188, 128]);
    assert_eq!(downsample(&bw, 1, 2, false), [128; 4]);
    let mut odd = vec![0; 5 * 3 * 4];
    for row in odd.as_chunks_mut::<20>().0 {
        row[8..12].fill(255);
    }
    assert_eq!(downsample(&odd, 5, 3, false), [51; 8]);
    let tail = [0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255];
    assert_eq!(downsample(&tail, 3, 1, false), [85; 4]);
}
