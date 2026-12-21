//! Random access to tightly packed, full-chain BC7 sources for the city VT cache.
//! Pages have a one-block repeat-wrapped apron; blocks are never recompressed.
use super::mips::{bc7_header, DDS_HEADER_BYTES};
use anyhow::{ensure, Context, Result};
use std::{
    collections::HashMap,
    ffi::OsString,
    fs::File,
    io::{Read, Seek, SeekFrom},
    os::windows::fs::MetadataExt,
    path::{Component, Path, PathBuf},
};

const BLOCK_BYTES: usize = 16;
const PAGE_BLOCKS: usize = 128 / 4;
const STORED_BLOCKS: usize = PAGE_BLOCKS + 2;
const ROW_BYTES: usize = STORED_BLOCKS * BLOCK_BYTES;
const DDS_OFFSET: u64 = DDS_HEADER_BYTES as u64;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Source {
    pub(super) path: PathBuf,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) srgb: bool,
    pub(super) offset: u64,
}

fn dimensions(w: u32, h: u32) -> Result<()> {
    // A repeat seam must coincide with a BC7 block boundary at every tiled mip.
    ensure!(
        w.is_power_of_two() && h.is_power_of_two() && w.min(h) >= 4 && w.max(h) <= 16384,
        "unsupported virtual texture dimensions {w}x{h}"
    );
    Ok(())
}

fn dds_info(file: &mut File, srgb: bool) -> Result<(u32, u32)> {
    let mut header = [0; DDS_HEADER_BYTES];
    file.read_exact(&mut header)?;
    let (desc, length) = bc7_header(&header, srgb)?;
    ensure!(
        file.metadata()?.len() == DDS_OFFSET + length as u64,
        "inconsistent DDS file size"
    );
    Ok((desc.Width as u32, desc.Height))
}

impl Source {
    /// Reconstitute a previously validated source without opening the DDS.
    pub(super) fn cached_dds(
        path: &Path,
        width: u32,
        height: u32,
        srgb: bool,
        size: u64,
    ) -> Result<(Self, usize)> {
        dimensions(width, height)?;
        let source = Self {
            path: path.to_owned(),
            width,
            height,
            srgb,
            offset: DDS_OFFSET,
        };
        let total = source.bytes();
        ensure!(
            size == DDS_OFFSET + total,
            "inconsistent cached DDS dimensions"
        );
        let bytes = total - source.bytes_before(source.tail_mip());
        Ok((source, bytes as usize))
    }

    pub(super) fn dds_tail(path: &Path, srgb: bool) -> Result<(Self, Vec<u8>)> {
        let mut file = File::open(path).with_context(|| path.display().to_string())?;
        let (width, height) =
            dds_info(&mut file, srgb).with_context(|| path.display().to_string())?;
        dimensions(width, height)?;
        let source = Self {
            path: path.to_owned(),
            width,
            height,
            srgb,
            offset: DDS_OFFSET,
        };
        let tail = source.read_tail(&mut file)?;
        Ok((source, tail))
    }

    /// The last small dimension must still span at least one physical BC7 block.
    pub(super) fn tail_mip(&self) -> u32 {
        let mut w = self.width;
        let mut h = self.height;
        let mut mip = 0;
        while w.max(h) > 64 && w.min(h) >= 8 {
            w >>= 1;
            h >>= 1;
            mip += 1;
        }
        mip
    }

    // Count full blocks even in the final 2x1 and 1x1 levels.
    fn bytes_before(&self, mip: u32) -> u64 {
        (0..mip)
            .map(|i| {
                let blocks = |n: u32| u64::from((n >> (i + 2)).max(1));
                blocks(self.width) * blocks(self.height) * BLOCK_BYTES as u64
            })
            .sum()
    }

    fn bytes(&self) -> u64 {
        self.bytes_before(self.width.max(self.height).ilog2() + 1)
    }

    pub(super) fn expected_tail_bytes(&self) -> usize {
        (self.bytes() - self.bytes_before(self.tail_mip())) as usize
    }

    /// Check the file against the index before reading its resident tail. This
    /// also works for a raw .bc7 where there is no header to identify the size.
    pub(super) fn tail(&self) -> Result<Vec<u8>> {
        dimensions(self.width, self.height)?;
        let mut file = File::open(&self.path).with_context(|| self.path.display().to_string())?;
        if self.offset == DDS_OFFSET {
            let wh =
                dds_info(&mut file, self.srgb).with_context(|| self.path.display().to_string())?;
            ensure!(
                wh == (self.width, self.height),
                "DDS dimensions disagree with index"
            );
        } else {
            ensure!(
                self.offset == 0 && file.metadata()?.len() == self.bytes(),
                "invalid raw BC7 length"
            );
        }
        self.read_tail(&mut file)
    }

    fn read_tail(&self, file: &mut File) -> Result<Vec<u8>> {
        let start = self.bytes_before(self.tail_mip());
        let mut tail = vec![0; (self.bytes() - start) as usize];
        file.seek(SeekFrom::Start(self.offset + start))?;
        file.read_exact(&mut tail)?;
        Ok(tail)
    }

    pub(super) fn tile(&self, mip: u32, x: u32, y: u32) -> Result<Vec<u8>> {
        self.check_page(mip, x, y)?;
        Ok(Strip::read(self, mip, y, None)?.extract(x))
    }

    fn check_page(&self, mip: u32, x: u32, y: u32) -> Result<()> {
        dimensions(self.width, self.height)?;
        ensure!(
            matches!(self.offset, 0 | DDS_OFFSET),
            "invalid BC7 payload offset"
        );
        ensure!(
            mip < self.tail_mip()
                && x < (self.width >> mip).div_ceil(128)
                && y < (self.height >> mip).div_ceil(128),
            "page {mip}:{x},{y} outside virtual texture"
        );
        Ok(())
    }
}

// Cache only the current page row per worker (at most 34 * 4096 * 16 bytes).
// Sequential x requests share one or two contiguous reads. Keep the file open
// across adjacent rows and mip changes, as the loader walks pages in ID order.
struct Strip {
    source: Source,
    file: File,
    mip: u32,
    y: u32,
    row: usize,
    data: Vec<u8>,
}

impl Strip {
    fn read(source: &Source, mip: u32, y: u32, previous: Option<Self>) -> Result<Self> {
        let row = ((source.width >> (mip + 2)) as usize) * BLOCK_BYTES;
        let height = (source.height >> (mip + 2)) as usize;
        let rows = height.min(STORED_BLOCKS);
        let first = (y as usize * PAGE_BLOCKS + height - 1) % height;
        let run = rows.min(height - first);
        let (mut file, mut data) = match previous {
            Some(old) if &old.source == source => (old.file, old.data),
            _ => (
                File::open(&source.path).with_context(|| source.path.display().to_string())?,
                Vec::new(),
            ),
        };
        data.resize(rows * row, 0);
        let base = source.offset + source.bytes_before(mip);
        file.seek(SeekFrom::Start(base + (first * row) as u64))?;
        file.read_exact(&mut data[..run * row])?;
        if run < rows {
            file.seek(SeekFrom::Start(base))?;
            file.read_exact(&mut data[run * row..])?;
        }
        Ok(Self {
            source: source.clone(),
            file,
            mip,
            y,
            row,
            data,
        })
    }

    fn extract(&self, x: u32) -> Vec<u8> {
        let start = (x as usize * PAGE_BLOCKS * BLOCK_BYTES + self.row - BLOCK_BYTES) % self.row;
        let mut data = vec![0; STORED_BLOCKS * ROW_BYTES];
        for (i, dest) in data.as_chunks_mut::<ROW_BYTES>().0.iter_mut().enumerate() {
            let y = (i * self.row) % self.data.len();
            let src = &self.data[y..y + self.row];
            let mut left = &mut dest[..];
            let mut pos = start;
            while !left.is_empty() {
                let count = (self.row - pos).min(left.len());
                left[..count].copy_from_slice(&src[pos..pos + count]);
                left = &mut left[count..];
                pos = 0;
            }
        }
        data
    }
}

#[derive(Default)]
pub(super) struct TileReader(Option<Strip>);

impl TileReader {
    pub(super) fn tile(&mut self, source: &Source, mip: u32, x: u32, y: u32) -> Result<Vec<u8>> {
        source.check_page(mip, x, y)?;
        if source.width.max(source.height) <= 128 {
            return source.tile(mip, x, y);
        }
        if let Some(strip) = &self.0 {
            if strip.mip == mip && strip.y == y && &strip.source == source {
                return Ok(strip.extract(x));
            }
        }
        let strip = Strip::read(source, mip, y, self.0.take())?;
        let result = strip.extract(x);
        self.0 = Some(strip);
        Ok(result)
    }
}

// Resolve each directory only once. Win32's directory enumeration already
// returns lengths and attributes, so we need not open 20,000 individual
// texture files just to check paths and sizes. Reject redirected files.
fn inventory(dir: &Path, root: &Path, hd: &Path) -> Result<HashMap<OsString, u64>> {
    let dir = dir.canonicalize()?;
    ensure!(
        dir.starts_with(root) || dir.starts_with(hd),
        "texture directory escapes pack"
    );
    let mut sizes = HashMap::new();
    for item in std::fs::read_dir(dir)? {
        let entry = item?;
        let meta = entry.metadata()?;
        const REPARSE_POINT: u32 = 0x400;
        if meta.is_file() && meta.file_attributes() & REPARSE_POINT == 0 {
            sizes.insert(entry.file_name(), meta.len());
        }
    }
    Ok(sizes)
}

/// The packed index describes original assets, not the mip-reduced textures.bin.
/// Accept the pack directory and its sibling hd_bc (used by the local DDS pack).
/// Validate file contents on tail upload so opening the index does not read the
/// entire source library twice.
pub(super) fn load_packed(index_path: &Path, count: u32) -> Result<Vec<Source>> {
    ensure!(
        (1..=200_000).contains(&count),
        "invalid packed texture count"
    );
    let index = std::path::absolute(index_path)?;
    let dir = index.parent().context("missing packed texture directory")?;
    let root = dir.canonicalize()?;
    let hd = root.with_file_name("hd_bc");
    let file = File::open(&index).with_context(|| index.display().to_string())?;
    ensure!(
        file.metadata()?.len() <= 64 << 20,
        "oversize virtual texture index"
    );
    type Row = (u32, PathBuf, u32, u32, u64, u64, u8);
    let rows: Vec<Row> = serde_json::from_reader(std::io::BufReader::new(file))?;
    ensure!(rows.len() == count as usize, "texture index count mismatch");
    let mut directories = HashMap::new();
    let mut sources = Vec::with_capacity(rows.len());
    for (i, (id, name, width, height, offset, length, srgb)) in rows.into_iter().enumerate() {
        ensure!(
            id as usize == i && srgb <= 1,
            "invalid virtual texture record {i}"
        );
        dimensions(width, height)?;
        let ext = name.extension().and_then(|e| e.to_str()).unwrap_or("");
        ensure!(
            (offset == 0 && ext.eq_ignore_ascii_case("bc7"))
                || (offset == DDS_OFFSET && ext.eq_ignore_ascii_case("dds")),
            "invalid BC7 source format for {i}"
        );
        ensure!(
            !name.components().any(|c| match c {
                Component::ParentDir => true,
                Component::Normal(part) => part.to_string_lossy().contains(':'),
                _ => false,
            }),
            "invalid texture source path at {i}"
        );
        let path = dir.join(name);
        ensure!(
            path.starts_with(dir)
                || (offset == DDS_OFFSET && path.starts_with(dir.with_file_name("hd_bc"))),
            "external texture source {i}"
        );
        let parent = path.parent().context("missing texture directory")?;
        let name = path.file_name().context("missing texture filename")?;
        let files = match directories.entry(parent.to_owned()) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(inventory(parent, &root, &hd)?)
            }
        };
        let size = files
            .get(name)
            .with_context(|| format!("missing or redirected texture {}", path.display()))?;
        ensure!(
            size.checked_sub(offset) == Some(length),
            "invalid BC7 source length at {i}"
        );
        let source = Source {
            path,
            width,
            height,
            offset,
            srgb: srgb != 0,
        };
        ensure!(
            source.bytes() == length,
            "invalid virtual texture byte count for {i}"
        );
        sources.push(source);
    }
    Ok(sources)
}

/// The packed viewer has thousands of independent files. Read just the tails
/// in parallel, keeping every result at the index used by material descriptors.
pub(super) fn read_tails(sources: &[Source]) -> Result<Vec<Vec<u8>>> {
    parallel_read(sources, Source::tail)
}

pub(super) fn parallel_read<T: Sync, R: Send + Default>(
    sources: &[T],
    read: impl Fn(&T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let mut tails: Vec<R> = (0..sources.len()).map(|_| R::default()).collect();
    if sources.len() < 32 {
        for (dst, source) in tails.iter_mut().zip(sources) {
            *dst = read(source)?;
        }
        return Ok(tails);
    }
    let read = &read;
    let batch = sources.len().div_ceil(8);
    std::thread::scope(|scope| -> Result<()> {
        let mut workers = Vec::new();
        for (group, out) in sources.chunks(batch).zip(tails.chunks_mut(batch)) {
            workers.push(std::thread::Builder::new().spawn_scoped(
                scope,
                move || -> Result<()> {
                    for (source, dst) in group.iter().zip(out) {
                        *dst = read(source)?;
                    }
                    Ok(())
                },
            )?);
        }
        for worker in workers {
            worker
                .join()
                .map_err(|_| anyhow::anyhow!("VT tail reader panicked"))??;
        }
        Ok(())
    })?;
    Ok(tails)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    // Every BC7 block carries its own (mip, x, y) marker. No decoding is
    // necessary to check that copy ranges preserve every byte, including seams.
    fn fixture(path: &Path, width: u32, height: u32, dds: bool) -> Result<Source> {
        let mut bytes = vec![];
        if dds {
            bytes.resize(DDS_HEADER_BYTES, 0);
            bytes[..4].copy_from_slice(b"DDS ");
            bytes[84..88].copy_from_slice(b"DX10");
            for (off, val) in [
                (4, 124),
                (12, height),
                (16, width),
                (28, width.max(height).ilog2() + 1),
                (76, 32),
                (80, 4),
                (128, 99),
                (132, 3),
                (140, 1),
            ] {
                bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
        }
        let offset = bytes.len() as u64;
        for mip in 0..=width.max(height).ilog2() {
            for y in 0..(height >> mip).max(1).div_ceil(4) {
                for x in 0..(width >> mip).max(1).div_ceil(4) {
                    bytes.extend([mip, x, y, 0xc0ffee].into_iter().flat_map(u32::to_le_bytes));
                }
            }
        }
        fs::write(path, bytes)?;
        Ok(Source {
            path: path.to_owned(),
            width,
            height,
            offset,
            srgb: dds,
        })
    }

    #[test]
    fn pages_repeat_full_blocks_and_preserve_mip_boundaries() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut reader = TileReader::default();
        for (w, h, tail) in [
            (512, 256, 3),
            (32, 512, 3),
            (1024, 32, 3),
            (4, 256, 0),
            (4, 4, 0),
            (128, 8, 1),
        ] {
            let src = fixture(&dir.path().join(format!("{w}-{h}.bc7")), w, h, false)?;
            assert_eq!(src.tail_mip(), tail);
            let data = src.tail()?;
            assert_eq!(data[..4], tail.to_le_bytes());
            assert_eq!(
                data[data.len() - 16..data.len() - 12],
                w.max(h).ilog2().to_le_bytes()
            );
            for m in 0..tail {
                let nx = (w >> m).div_ceil(128);
                let ny = (h >> m).div_ceil(128);
                let (bw, bh) = ((w >> m) / 4, (h >> m) / 4);
                for y in 0..ny {
                    for x in 0..nx {
                        let tile = reader.tile(&src, m, x, y)?;
                        assert_eq!(tile.len(), 136 * 136);
                        for (i, block) in tile.as_chunks::<16>().0.iter().enumerate() {
                            let col = (x * 32 + i as u32 % 34 + bw - 1) % bw;
                            let row = (y * 32 + i as u32 / 34 + bh - 1) % bh;
                            let expected = [m, col, row, 0xc0ffee];
                            assert_eq!(block.as_slice(), bytemuck::bytes_of(&expected));
                        }
                    }
                }
                assert!(reader.tile(&src, m, nx, 0).is_err());
                assert!(reader.tile(&src, m, 0, ny).is_err());
            }
            assert!(src.tile(tail, 0, 0).is_err());
            assert!(src.tile(u32::MAX, 0, 0).is_err());
        }
        Ok(())
    }

    #[test]
    fn parallel_tail_reads_keep_source_order() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut sources = Vec::new();
        assert!(read_tails(&sources)?.is_empty());
        for i in 0..39 {
            let path = dir.path().join(format!("{i}.bc7"));
            let source = fixture(&path, 4, 4, false)?;
            fs::write(path, [i; 48])?;
            sources.push(source);
        }
        for (i, tail) in read_tails(&sources)?.into_iter().enumerate() {
            assert_eq!(tail, [i as u8; 48]);
        }
        fs::write(&sources[10].path, [])?;
        assert!(read_tails(&sources).is_err());
        Ok(())
    }

    #[test]
    fn validate_header_index_and_paths() -> Result<()> {
        use serde_json::json;
        let dir = tempfile::tempdir()?;
        let pack = dir.path().join("pack");
        let cache = dir.path().join("hd_bc");
        fs::create_dir(&pack)?;
        fs::create_dir(&cache)?;
        let index = pack.join("textures.json");
        let raw = fixture(&pack.join("base.bc7"), 256, 128, false)?;
        let dds = fixture(&cache.join("base.dds"), 256, 128, true)?;
        let (source, tail) = Source::dds_tail(&dds.path, true)?;
        assert_eq!(source, dds);
        assert_eq!(tail, dds.tail()?);
        assert!(Source::dds_tail(&dds.path, false).is_err());
        let mut rows = json!([
            [0, "base.bc7", 256, 128, 0, raw.bytes(), 0],
            [1, dds.path, 256, 128, 148, dds.bytes(), 1]
        ]);
        fs::write(&index, serde_json::to_vec(&rows)?)?;
        assert!(load_packed(&index, 1).is_err());
        let sources = load_packed(&index, 2)?;
        assert_eq!(sources[0].tail()?, sources[1].tail()?);
        assert_eq!(sources[0].tile(0, 1, 0)?, sources[1].tile(0, 1, 0)?);
        for (field, value) in [
            (0, json!(1)),
            (1, json!("../pack/base.bc7")),
            (1, json!(dir.path().join("other.bc7"))),
            (2, json!(255)),
            (3, json!(0)),
            (4, json!(1)),
            (5, json!(4)),
            (6, json!(2)),
        ] {
            let old = rows[0][field].take();
            rows[0][field] = value;
            fs::write(&index, serde_json::to_vec(&rows)?)?;
            assert!(load_packed(&index, 2).is_err());
            rows[0][field] = old;
        }
        fs::write(&raw.path, [0u8; 16])?;
        fs::write(&dds.path, [0u8; 16])?;
        assert!(sources[0].tail().is_err());
        assert!(sources[1].tail().is_err());
        assert!(sources[1].tile(0, 0, 0).is_err());
        Ok(())
    }
}
