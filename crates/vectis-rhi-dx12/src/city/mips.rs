//! Upload all mip levels once per content hash. Samplers that request no
//! mipmapping clamp to level zero even when another material shares the image.
use super::*;
use std::io::Read;
mod tails;

/// A renderer keeps one immutable mapping so that a texture hash always
/// denotes the same resource, including after eviction and reloading.
pub(super) struct HdManifest {
    files: BTreeMap<String, PathBuf>,
    tails: Option<tails::Cache>,
}

impl HdManifest {
    pub fn from_env() -> Result<Option<Self>> {
        let Some(path) = std::env::var_os("VECTIS_HD_MANIFEST").filter(|v| !v.is_empty()) else {
            return Ok(None);
        };
        let root = std::env::var_os("VECTIS_HD_ROOT")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from);
        let path = Path::new(&path);
        let hd =
            Self::load(path, root).with_context(|| format!("HD manifest {}", path.display()))?;
        eprintln!("HD BC7: {} mapped images", hd.files.len());
        Ok(Some(hd))
    }

    fn load(path: &Path, root: Option<PathBuf>) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        let root = root.unwrap_or_else(|| path.with_file_name("../hd_bc"));
        let cache_dir = std::env::var_os("VECTIS_CITY_CACHE")
            .filter(|dir| !dir.is_empty() && dir != "0" && super::vt::enabled())
            .map(PathBuf::from);
        let mut files = BTreeMap::new();
        for (i, line) in text.trim_start_matches('\u{feff}').lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let n = i + 1;
            let (hash, name) = line
                .split_once(char::is_whitespace)
                .with_context(|| format!("line {n}: expected a texture hash and DDS path"))?;
            ensure!(
                hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()),
                "line {n}: invalid texture hash"
            );
            let name = Path::new(name.trim_start());
            ensure!(
                name.components()
                    .all(|c| matches!(c, std::path::Component::Normal(_))),
                "line {n}: expected a relative DDS path within {}",
                root.display()
            );
            let file = root.join(name);
            if cache_dir.is_none() {
                ensure!(file.is_file(), "line {n}: missing DDS {}", file.display());
            }
            ensure!(
                files.insert(hash.to_ascii_lowercase(), file).is_none(),
                "line {n}: duplicate texture hash {hash}"
            );
        }
        ensure!(!files.is_empty(), "empty HD manifest");
        let tails = cache_dir
            .map(|dir| tails::Cache::index(dir, &root, &text, &files))
            .transpose()?;
        Ok(Self { files, tails })
    }

    pub fn preload_tails(
        &mut self,
        catalog: &vectis_world::AssetCatalogManifest,
        excluded: &BTreeSet<String>,
    ) -> Result<()> {
        if let Some(cache) = &mut self.tails {
            cache.preload(&self.files, catalog, excluded)?;
        }
        Ok(())
    }

    pub fn read_tail(&self, hash: &str, srgb: bool) -> Result<(super::vt_source::Source, Vec<u8>)> {
        if let Some(record) = self.tails.as_ref().and_then(|cache| cache.data.get(hash)) {
            ensure!(
                record.0.srgb == srgb,
                "cached DDS color space mismatch for {hash}"
            );
            return Ok(record.clone());
        }
        let path = self
            .files
            .get(hash)
            .with_context(|| format!("unmapped HD texture {hash}"))?;
        super::vt_source::Source::dds_tail(path, srgb)
    }

    pub fn read(&self, hash: &str, srgb: bool) -> Result<(D3D12_RESOURCE_DESC, Vec<u8>)> {
        let path = self
            .files
            .get(hash)
            .with_context(|| format!("unmapped HD texture {hash}"))?;
        read_bc7(path, srgb).with_context(|| format!("HD texture {hash} at {}", path.display()))
    }
}

// DDS magic + DDS_HEADER + DDS_HEADER_DXT10. Validate the complete length
// before allocating host memory or creating a resource on the device.
pub(super) const DDS_HEADER_BYTES: usize = 4 + 124 + 20;

fn read_bc7(path: &Path, srgb: bool) -> Result<(D3D12_RESOURCE_DESC, Vec<u8>)> {
    let mut file = std::fs::File::open(path)?;
    let mut header = [0; DDS_HEADER_BYTES];
    file.read_exact(&mut header)
        .context("truncated DDS header")?;
    let (desc, len) = bc7_header(&header, srgb)?;
    ensure!(
        file.metadata()?.len() == (DDS_HEADER_BYTES + len) as u64,
        "expected {len} bytes of BC7 mip data"
    );
    let mut data = vec![0; len];
    file.read_exact(&mut data)?;
    Ok((desc, data))
}

pub(super) fn bc7_header(
    header: &[u8; DDS_HEADER_BYTES],
    srgb: bool,
) -> Result<(D3D12_RESOURCE_DESC, usize)> {
    let word = |offset: usize| u32::from_le_bytes(header[offset..offset + 4].try_into().unwrap());
    ensure!(
        &header[..4] == b"DDS "
            && word(4) == 124
            && word(76) == 32
            && word(80) & 4 != 0
            && &header[84..88] == b"DX10",
        "invalid DDS DX10 header"
    );
    // Exclude volume, cube and array textures in both legacy and DX10 headers.
    ensure!(
        word(24) <= 1
            && word(112) & (0x200 | 0x200000) == 0
            && word(132) == 3
            && word(136) & 4 == 0
            && word(140) == 1,
        "expected one 2D DDS texture"
    );
    let format = if srgb {
        DXGI_FORMAT_BC7_UNORM_SRGB
    } else {
        DXGI_FORMAT_BC7_UNORM
    };
    ensure!(
        word(128) == format.0 as u32,
        "expected BC7 DXGI format {}, got {}",
        format.0,
        word(128)
    );
    let (w, h, count) = (word(16), word(12), word(28));
    ensure!(
        w.min(h) > 0 && w.max(h) <= D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION,
        "invalid DDS dimensions {w}x{h}"
    );
    ensure!(count == w.max(h).ilog2() + 1, "incomplete BC7 mip chain");
    let mut desc = texture_desc(w, h, format, D3D12_RESOURCE_FLAG_NONE);
    desc.MipLevels = count as u16;
    // Each 4x4 block occupies 16 bytes, even for a 2x1 or 1x1 tail.
    let len = (0..count)
        .map(|mip| {
            let blocks = |extent: u32| (extent >> mip).max(1).div_ceil(4) as usize;
            blocks(w) * blocks(h) * 16
        })
        .sum();
    Ok((desc, len))
}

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

fn layouts(
    d: &ID3D12Device,
    texture: &ID3D12Resource,
    count: u16,
    mut end: usize,
) -> (Vec<Footprint>, usize) {
    let mut levels = Vec::with_capacity(usize::from(count));
    for index in 0..count {
        let offset = end.next_multiple_of(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT as usize);
        let layout = Footprint::at(d, texture, index as u32, offset as u64);
        end = offset + layout.len();
        levels.push(layout);
    }
    (levels, end)
}

fn copy_rows(data: &[u8], dest: &mut [u8], row: usize, stride: usize) {
    if row == stride {
        dest.copy_from_slice(data);
    } else {
        for (src, dst) in data.chunks_exact(row).zip(dest.chunks_exact_mut(stride)) {
            dst[..row].copy_from_slice(src);
        }
    }
}

/// Append a tightly packed BC7 mip chain without a container header. For
/// compressed resources GetCopyableFootprints reports rows of blocks.
pub(super) fn bc7(
    d: &ID3D12Device,
    texture: &ID3D12Resource,
    data: &[u8],
    bytes: &mut Vec<u8>,
) -> Result<UploadData> {
    let desc = unsafe { texture.GetDesc() };
    ensure!(
        matches!(
            desc.Format,
            DXGI_FORMAT_BC7_UNORM | DXGI_FORMAT_BC7_UNORM_SRGB
        ) && desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && desc.DepthOrArraySize == 1
            && u32::from(desc.MipLevels) == desc.Width.max(desc.Height.into()).ilog2() + 1,
        "expected a 2D BC7 resource with a full mip chain"
    );
    let (levels, end) = layouts(d, texture, desc.MipLevels, bytes.len());
    let len: usize = levels.iter().map(|l| l.row * l.height).sum();
    ensure!(
        data.len() == len,
        "expected {len} bytes of BC7 mip data, got {}",
        data.len()
    );
    bytes.resize(end, 0);
    let mut src = data;
    for level in &levels {
        let (mip, rest) = src.split_at(level.row * level.height);
        let offset = level.layout.Offset as usize;
        copy_rows(
            mip,
            &mut bytes[offset..offset + level.len()],
            level.row,
            level.stride(),
        );
        src = rest;
    }
    Ok(UploadData {
        levels,
        payload: len as u64,
    })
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
    let (levels, end) = layouts(d, texture, count, bytes.len());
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
        copy_rows(&data, dest, layout.row, layout.stride());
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

#[cfg(test)]
mod hd_tests {
    use super::*;
    use std::fs;

    pub(super) fn header() -> [u8; DDS_HEADER_BYTES] {
        let mut bytes = [0; DDS_HEADER_BYTES];
        bytes[..4].copy_from_slice(b"DDS ");
        bytes[84..88].copy_from_slice(b"DX10");
        for (offset, value) in [
            (4, 124u32),
            (8, 0xa1007),
            (12, 8),
            (16, 12),
            (20, 96),
            (24, 1),
            (28, 4),
            (76, 32),
            (80, 4),
            (108, 0x401008),
            (128, 99),
            (132, 3),
            (140, 1),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn bc7_block_sizes_and_color_space() -> Result<()> {
        let mut bytes = header();
        let (desc, len) = bc7_header(&bytes, true)?;
        assert_eq!((desc.Width, desc.Height, desc.MipLevels), (12, 8, 4));
        // 12x8, 6x4, 3x2 and 1x1.
        assert_eq!(len, (6 + 2 + 1 + 1) * 16);
        assert_eq!(desc.Format, DXGI_FORMAT_BC7_UNORM_SRGB);
        assert!(bc7_header(&bytes, false).is_err());
        bytes[128] = 98;
        assert_eq!(bc7_header(&bytes, false)?.0.Format, DXGI_FORMAT_BC7_UNORM);
        assert!(bc7_header(&bytes, true).is_err());
        Ok(())
    }

    #[test]
    fn reject_invalid_dds_fields() {
        for (offset, value) in [
            (0, 0u32),
            (4, 123),
            (12, 0),
            (16, 16385),
            (24, 2),
            (28, 0),
            (28, 3),
            (28, 5),
            (76, 0),
            (80, 0),
            (84, 0),
            (112, 0x200),
            (112, 0x200000),
            (128, 97),
            (132, 4),
            (136, 4),
            (140, 0),
            (140, 2),
        ] {
            let mut bytes = header();
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            assert!(
                bc7_header(&bytes, true).is_err(),
                "offset {offset}: {value}"
            );
        }
    }

    #[test]
    fn legacy_manifest_reads_only_complete_mip_chains() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let scene = tmp.path().join("scene");
        let cache = tmp.path().join("hd_bc/srgb");
        fs::create_dir(&scene)?;
        fs::create_dir_all(&cache)?;
        let hash = "ab".repeat(32);
        let map = scene.join("hd_map.txt");
        fs::write(
            &map,
            format!("\u{feff}# test\r\n\r\n{hash} srgb/a b.dds\r\n"),
        )?;
        let file = cache.join("a b.dds");
        let mut dds = header().to_vec();
        dds.extend(0..160u8);
        fs::write(&file, &dds)?;
        let hd = HdManifest::load(&map, None)?;
        assert_eq!(hd.read(&hash, true)?.1, &dds[DDS_HEADER_BYTES..]);
        assert!(hd.read(&hash, false).is_err());
        assert!(hd.read(&"00".repeat(32), true).is_err());
        dds.push(0);
        for len in [DDS_HEADER_BYTES - 1, dds.len() - 2, dds.len()] {
            fs::write(&file, &dds[..len])?;
            assert!(hd.read(&hash, true).is_err(), "length {len}");
        }
        Ok(())
    }

    #[test]
    fn custom_root_and_invalid_mappings() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let cache = tmp.path().join("custom");
        fs::create_dir(&cache)?;
        fs::write(cache.join("a.dds"), [])?;
        fs::write(tmp.path().join("outside.dds"), [])?;
        let map = tmp.path().join("hd_map.txt");
        let hash = "12".repeat(32);
        let valid = format!("{hash}\ta.dds");
        fs::write(&map, &valid)?;
        HdManifest::load(&map, Some(cache.clone()))?;
        for invalid in [
            String::new(),
            hash.clone(),
            "abc a.dds".to_owned(),
            format!("{valid}\n{valid}"),
            format!("{hash} missing.dds"),
            format!("{hash} ../outside.dds"),
            format!("{hash} {}", cache.join("a.dds").display()),
        ] {
            fs::write(&map, &invalid)?;
            assert!(
                HdManifest::load(&map, Some(cache.clone())).is_err(),
                "{invalid}"
            );
        }
        Ok(())
    }

    #[test]
    fn copy_block_rows_preserves_padding() {
        let data: Vec<_> = (0..96u8).collect();
        let mut dest = [0xff; 512];
        copy_rows(&data, &mut dest, 48, 256);
        assert_eq!(&dest[..48], &data[..48]);
        assert_eq!(&dest[256..304], &data[48..]);
        assert_eq!(&dest[48..256], &[0xff; 208]);
        assert_eq!(&dest[304..], &[0xff; 208]);
    }
}
