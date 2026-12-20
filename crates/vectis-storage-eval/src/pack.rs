//! Unified meshlet page storage layouts for the M17 5-way comparison:
//! - Loose `.vpage` scatter files (`shared/meshlets/<sha256>.vpage`)
//! - `VMPK` packed archive (sector-aligned TOC + payloads), written in both:
//!   1. Uncompressed mode (shared by Path 2 PlainPackCpu & Path 3 DirectStorageUncompressed)
//!   2. Compressed mode (shared by Path 4 CompressedPackCpu & Path 5 CompressedPackGpu)

use anyhow::{bail, ensure, Context, Result};
use flate2::read::DeflateDecoder;
use flate2::write::DeflateEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::page::{sha256_hex, MeshletPageFixture, PageLod};

pub const PACK_MAGIC: &[u8; 8] = b"VMPK0001";
pub const PACK_VERSION: u32 = 1;
pub const PACK_HEADER_BYTES: usize = 64;
/// 4 KiB alignment matches NVMe sectors and Windows DirectStorage / BypassIO.
pub const PACK_ALIGNMENT: u64 = 4_096;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
#[serde(rename_all = "snake_case")]
pub enum PackCompression {
    None = 0,
    GDeflate = 1,
    DeflateFallback = 2,
}

impl PackCompression {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::None),
            1 => Ok(Self::GDeflate),
            2 => Ok(Self::DeflateFallback),
            other => bail!("unknown VMPK compression tag {other}"),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackPageEntry {
    pub page_id: String,
    pub sha256: String,
    /// SHA-256 of the bytes actually stored on disk in this pack (compressed or raw).
    /// Checked before GPU GDeflate enqueue so injected bitflips are caught safely
    /// without triggering a GPU driver TDR.
    pub stored_sha256: String,
    pub offset: u64,
    pub stored_size: u32,
    pub uncompressed_size: u32,
    pub entry_compression: PackCompression,
    pub cluster_count: u32,
    pub chunk: [i32; 2],
    pub lod: PageLod,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PackToc {
    pub world_revision: String,
    pub pack_compression: PackCompression,
    pub alignment: u64,
    pub entries: Vec<PackPageEntry>,
}

/// Parsed pack metadata and lookup index.
#[derive(Clone, Debug)]
pub struct MeshletPack {
    pub path: PathBuf,
    pub toc: PackToc,
    pub by_page_id: BTreeMap<String, usize>,
    pub file_bytes: u64,
}

/// Compression callback trait so `pack.rs` stays decoupled from DirectStorage COM
/// details while supporting real GDeflate (`IDStorageCompressionCodec`) when
/// available and deterministic Deflate fallback when DirectStorage DLL is absent.
pub trait BlockCompressor {
    fn kind(&self) -> PackCompression;
    fn compress(&self, input: &[u8]) -> Result<Vec<u8>>;
    fn decompress(&self, input: &[u8], expected_uncompressed_len: usize) -> Result<Vec<u8>>;
}

/// Pure-CPU RFC 1951 deflate fallback used ONLY when DirectStorage's GDeflate
/// codec DLL is unavailable on the host machine.
pub struct DeflateFallbackCodec;

impl BlockCompressor for DeflateFallbackCodec {
    fn kind(&self) -> PackCompression {
        PackCompression::DeflateFallback
    }

    fn compress(&self, input: &[u8]) -> Result<Vec<u8>> {
        let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
        enc.write_all(input)?;
        Ok(enc.finish()?)
    }

    fn decompress(&self, input: &[u8], expected_uncompressed_len: usize) -> Result<Vec<u8>> {
        let mut dec = DeflateDecoder::new(input);
        let mut out = Vec::with_capacity(expected_uncompressed_len);
        dec.read_to_end(&mut out)
            .context("deflate fallback decompression failed")?;
        ensure!(
            out.len() == expected_uncompressed_len,
            "deflate output length mismatch: expected {expected_uncompressed_len}, got {}",
            out.len()
        );
        Ok(out)
    }
}

/// Materialize loose `.vpage` scatter files (`<sha256>.vpage`) for Path 1.
pub fn write_loose_pages(
    root: &Path,
    pages: &[MeshletPageFixture],
) -> Result<BTreeMap<String, PathBuf>> {
    fs::create_dir_all(root).with_context(|| format!("create_dir_all {}", root.display()))?;
    let mut map = BTreeMap::new();
    for page in pages {
        let path = root.join(format!("{}.vpage", page.sha256));
        if !path.exists() {
            fs::write(&path, &page.bytes)
                .with_context(|| format!("write loose page {}", path.display()))?;
        }
        map.insert(page.page_id.clone(), path);
    }
    Ok(map)
}

fn align_up(value: u64, align: u64) -> u64 {
    if align <= 1 {
        return value;
    }
    let rem = value % align;
    if rem == 0 {
        value
    } else {
        value + (align - rem)
    }
}

/// Write a sector-aligned `VMPK` archive containing all pages.
///
/// When `compressor` is `None`, writes an uncompressed pack (`PackCompression::None`).
/// When `compressor` is `Some(c)`, compresses each page using `c`; if a page is
/// incompressible (`compressed.len() >= raw.len()`), that individual entry is
/// stored uncompressed so DirectStorage's strict `DestinationSize > SourceSize`
/// invariant for compressed requests is always upheld.
pub fn write_pack(
    path: &Path,
    world_revision: &str,
    pages: &[MeshletPageFixture],
    compressor: Option<&dyn BlockCompressor>,
) -> Result<MeshletPack> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let pack_compression = compressor
        .map(BlockCompressor::kind)
        .unwrap_or(PackCompression::None);

    let mut payloads: Vec<Vec<u8>> = Vec::with_capacity(pages.len());
    let mut entry_compressions = Vec::with_capacity(pages.len());

    for page in pages {
        if let Some(codec) = compressor {
            let compressed = codec
                .compress(&page.bytes)
                .with_context(|| format!("compressing page {}", page.page_id))?;
            if compressed.len() < page.bytes.len() && !compressed.is_empty() {
                payloads.push(compressed);
                entry_compressions.push(codec.kind());
            } else {
                payloads.push(page.bytes.to_vec());
                entry_compressions.push(PackCompression::None);
            }
        } else {
            payloads.push(page.bytes.to_vec());
            entry_compressions.push(PackCompression::None);
        }
    }

    // Data starts right after the 64-byte header, aligned to 4 KiB.
    let data_offset = align_up(PACK_HEADER_BYTES as u64, PACK_ALIGNMENT);
    let mut cursor = data_offset;
    let mut entries = Vec::with_capacity(pages.len());
    let mut payload_total_bytes = 0u64;

    for ((page, payload), entry_comp) in pages.iter().zip(&payloads).zip(entry_compressions) {
        let offset = align_up(cursor, PACK_ALIGNMENT);
        let stored_size = u32::try_from(payload.len())?;
        let uncompressed_size = u32::try_from(page.bytes.len())?;
        let stored_sha256 = sha256_hex(payload);
        entries.push(PackPageEntry {
            page_id: page.page_id.clone(),
            sha256: page.sha256.clone(),
            stored_sha256,
            offset,
            stored_size,
            uncompressed_size,
            entry_compression: entry_comp,
            cluster_count: page.clusters,
            chunk: page.chunk,
            lod: page.lod,
        });
        payload_total_bytes += payload.len() as u64;
        cursor = offset + payload.len() as u64;
    }

    let toc = PackToc {
        world_revision: world_revision.to_owned(),
        pack_compression,
        alignment: PACK_ALIGNMENT,
        entries,
    };
    let toc_bytes = serde_json::to_vec(&toc)?;
    let toc_offset = align_up(cursor, PACK_ALIGNMENT);

    // Write file: header + aligned payloads + TOC + final sector pad so even
    // unbuffered / BypassIO tail reads are clean.
    let mut file = File::create(path).with_context(|| format!("create pack {}", path.display()))?;

    let mut header = [0u8; PACK_HEADER_BYTES];
    header[0..8].copy_from_slice(PACK_MAGIC);
    header[8..12].copy_from_slice(&PACK_VERSION.to_le_bytes());
    header[12] = pack_compression as u8;
    header[16..20].copy_from_slice(&(pages.len() as u32).to_le_bytes());
    header[20..28].copy_from_slice(&toc_offset.to_le_bytes());
    header[28..36].copy_from_slice(&(toc_bytes.len() as u64).to_le_bytes());
    header[36..44].copy_from_slice(&data_offset.to_le_bytes());
    header[44..52].copy_from_slice(&payload_total_bytes.to_le_bytes());
    let rev_hash = sha256_hex(world_revision.as_bytes());
    header[52..64].copy_from_slice(&rev_hash.as_bytes()[..12]);

    file.write_all(&header)?;
    for (entry, payload) in toc.entries.iter().zip(&payloads) {
        file.seek(SeekFrom::Start(entry.offset))?;
        file.write_all(payload)?;
    }
    file.seek(SeekFrom::Start(toc_offset))?;
    file.write_all(&toc_bytes)?;
    let end_pos = align_up(toc_offset + toc_bytes.len() as u64, PACK_ALIGNMENT);
    file.set_len(end_pos)?;
    file.flush()?;

    MeshletPack::open(path)
}

impl MeshletPack {
    pub fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("open pack {}", path.display()))?;
        let file_bytes = file.metadata()?.len();
        ensure!(
            file_bytes >= PACK_HEADER_BYTES as u64,
            "pack {} truncated ({file_bytes} bytes)",
            path.display()
        );

        let mut header = [0u8; PACK_HEADER_BYTES];
        file.read_exact(&mut header)?;
        ensure!(&header[0..8] == PACK_MAGIC, "invalid VMPK magic");
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
        ensure!(
            version == PACK_VERSION,
            "unsupported VMPK version {version}"
        );
        let header_compression = PackCompression::from_u8(header[12])?;
        let page_count = u32::from_le_bytes(header[16..20].try_into().unwrap()) as usize;
        let toc_offset = u64::from_le_bytes(header[20..28].try_into().unwrap());
        let toc_len = u64::from_le_bytes(header[28..36].try_into().unwrap());
        ensure!(
            toc_offset
                .checked_add(toc_len)
                .is_some_and(|end| end <= file_bytes),
            "VMPK TOC out of bounds"
        );

        file.seek(SeekFrom::Start(toc_offset))?;
        let mut toc_buf = vec![0u8; usize::try_from(toc_len)?];
        file.read_exact(&mut toc_buf)?;
        let toc: PackToc = serde_json::from_slice(&toc_buf).context("parse VMPK TOC")?;
        ensure!(
            toc.entries.len() == page_count && toc.pack_compression == header_compression,
            "VMPK header/TOC mismatch"
        );

        let mut by_page_id = BTreeMap::new();
        for (idx, entry) in toc.entries.iter().enumerate() {
            ensure!(
                entry
                    .offset
                    .checked_add(u64::from(entry.stored_size))
                    .is_some_and(|end| end <= toc_offset),
                "VMPK entry {} payload out of bounds",
                entry.page_id
            );
            by_page_id.insert(entry.page_id.clone(), idx);
        }

        Ok(Self {
            path: path.to_path_buf(),
            toc,
            by_page_id,
            file_bytes,
        })
    }

    pub fn entry(&self, page_id: &str) -> Result<&PackPageEntry> {
        let &idx = self
            .by_page_id
            .get(page_id)
            .with_context(|| format!("page {page_id} not in pack {}", self.path.display()))?;
        Ok(&self.toc.entries[idx])
    }

    /// Read the raw stored payload bytes for one entry using positioned IO
    /// (safe for concurrent worker threads sharing one OS handle on Windows).
    pub fn read_stored_bytes(file: &File, entry: &PackPageEntry) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; entry.stored_size as usize];
        read_exact_at(file, entry.offset, &mut buf)?;
        Ok(buf)
    }

    /// Verify a stored payload against the TOC's `stored_sha256` before handing
    /// compressed bytes to a GPU decompression shader (prevents GPU TDR on corruption).
    pub fn verify_stored_slice(entry: &PackPageEntry, stored: &[u8]) -> Result<()> {
        ensure!(
            stored.len() == entry.stored_size as usize,
            "stored length mismatch for {}: expected {}, got {}",
            entry.page_id,
            entry.stored_size,
            stored.len()
        );
        let actual = sha256_hex(stored);
        ensure!(
            actual == entry.stored_sha256,
            "stored payload corruption detected for {} (expected {}, got {})",
            entry.page_id,
            entry.stored_sha256,
            actual
        );
        Ok(())
    }

    /// Total uncompressed bytes across all pages in the pack.
    pub fn total_uncompressed_bytes(&self) -> u64 {
        self.toc
            .entries
            .iter()
            .map(|e| u64::from(e.uncompressed_size))
            .sum()
    }

    /// Total stored payload bytes (excluding padding/TOC).
    pub fn total_stored_payload_bytes(&self) -> u64 {
        self.toc
            .entries
            .iter()
            .map(|e| u64::from(e.stored_size))
            .sum()
    }
}

/// Fault-injection helper: flip bits inside a page payload on disk (loose file
/// or inside a VMPK pack at a specific byte offset).
pub fn corrupt_file_byte(path: &Path, offset: u64, xor_mask: u8) -> Result<()> {
    let mut f = OpenOptions::new().read(true).write(true).open(path)?;
    f.seek(SeekFrom::Start(offset))?;
    let mut b = [0u8; 1];
    f.read_exact(&mut b)?;
    b[0] ^= xor_mask;
    f.seek(SeekFrom::Start(offset))?;
    f.write_all(&b)?;
    f.flush()?;
    Ok(())
}

#[cfg(windows)]
pub fn read_exact_at(file: &File, mut offset: u64, mut buf: &mut [u8]) -> Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        ensure!(n > 0, "unexpected EOF reading at offset {offset}");
        buf = &mut buf[n..];
        offset += n as u64;
    }
    Ok(())
}

#[cfg(not(windows))]
pub fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    file.read_exact_at(buf, offset)?;
    Ok(())
}
