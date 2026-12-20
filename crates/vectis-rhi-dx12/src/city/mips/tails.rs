//! Immutable BC7 mip tails for one version of a .vworld HD manifest.
//! Only small resident levels are saved. Finer pages still come from the DDS.
use crate::city::vt_source::{parallel_read, Source};
use anyhow::{ensure, Context, Result};
use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs,
    io::Write,
    os::windows::fs::MetadataExt,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};
use vectis_world::{sha256_hex, AssetCatalogManifest, ColorSpace};

type Data = HashMap<String, (Source, Vec<u8>)>;

pub(super) struct Cache {
    dir: PathBuf,
    signature: String,
    sizes: HashMap<String, u64>,
    pub(super) data: Data,
}

struct Entry<'a> {
    hash: &'a str,
    path: &'a Path,
    srgb: bool,
    size: u64,
}

impl Cache {
    pub(super) fn index(
        dir: PathBuf,
        root: &Path,
        manifest: &str,
        files: &BTreeMap<String, PathBuf>,
    ) -> Result<Self> {
        // FindFirstFile already returns size, modification time and attributes.
        // Do not issue a separate stat or open for each of the thousands of DDS.
        let root = root.canonicalize()?;
        let mut stamp = sha256_hex(manifest.as_bytes()).into_bytes();
        stamp.extend(root.as_os_str().as_encoded_bytes());
        let mut directories = HashMap::new();
        let mut sizes = HashMap::with_capacity(files.len());
        for (hash, path) in files {
            let parent = path.parent().context("missing HD directory")?;
            if let std::collections::hash_map::Entry::Vacant(slot) = directories.entry(parent) {
                let canonical = parent.canonicalize()?;
                ensure!(
                    canonical.starts_with(&root),
                    "redirected HD texture directory"
                );
                let mut entries = HashMap::new();
                for entry in fs::read_dir(canonical)? {
                    let entry = entry?;
                    let meta = entry.metadata()?;
                    const REPARSE_POINT: u32 = 0x400;
                    if meta.is_file() && meta.file_attributes() & REPARSE_POINT == 0 {
                        entries.insert(
                            entry.file_name(),
                            (meta.file_size(), meta.last_write_time()),
                        );
                    }
                }
                slot.insert(entries);
            }
            let name = path.file_name().context("invalid HD file name")?;
            let &(size, modified) = directories[parent]
                .get(name)
                .with_context(|| format!("missing DDS {}", path.display()))?;
            sizes.insert(hash.clone(), size);
            stamp.extend(size.to_le_bytes());
            stamp.extend(modified.to_le_bytes());
        }
        Ok(Self {
            dir,
            signature: sha256_hex(&stamp),
            sizes,
            data: HashMap::new(),
        })
    }

    pub(super) fn preload(
        &mut self,
        files: &BTreeMap<String, PathBuf>,
        catalog: &AssetCatalogManifest,
        excluded: &BTreeSet<String>,
    ) -> Result<()> {
        let start = std::time::Instant::now();
        let mut entries = Vec::with_capacity(catalog.textures.len());
        let mut key = self.signature.as_bytes().to_vec();
        key.extend(sha256_hex(catalog.world_revision.as_bytes()).as_bytes());
        for (hash, meta) in &catalog.textures {
            if excluded.contains(hash) {
                continue;
            }
            let path = files
                .get(hash)
                .with_context(|| format!("unmapped HD texture {hash}"))?;
            let srgb = meta.color_space == ColorSpace::Srgb;
            key.extend(hash.as_bytes());
            key.push(u8::from(srgb));
            entries.push(Entry {
                hash,
                path,
                srgb,
                size: self.sizes[hash],
            });
        }
        let key = sha256_hex(&key);
        let path = self.dir.join(format!("vt-tails-v1-{key}.bin"));
        let status = if let Ok(data) = load(&path, &key, &entries) {
            self.data = data;
            "hit"
        } else {
            let loaded = parallel_read(&entries, |e| Source::dds_tail(e.path, e.srgb).map(Some))?;
            self.data = entries
                .iter()
                .zip(loaded)
                .map(|(entry, item)| (entry.hash.to_owned(), item.unwrap()))
                .collect();
            if let Err(e) = save(&path, &key, &entries, &self.data) {
                eprintln!("VT tail cache write skipped: {e}");
            }
            "rebuilt"
        };
        if std::env::var_os("VECTIS_STARTUP_LOG").is_some() {
            eprintln!(
                "VT tail cache {status}: {} images in {:.1} ms",
                self.data.len(),
                start.elapsed().as_secs_f64() * 1000.
            );
        }
        Ok(())
    }
}

// [64-byte key][w,h,tail] in catalog hash order, then a SHA-256 checksum over
// the key and all records. No paths, offsets or read lengths come from disk.
fn load(path: &Path, key: &str, entries: &[Entry<'_>]) -> Result<Data> {
    // At most a full 16384x4 chain, including two final 16-byte BC blocks.
    ensure!(
        fs::metadata(path)?.len() <= 128 + entries.len() as u64 * (8 + (128 << 10) + 16),
        "oversize VT tails"
    );
    let bytes = fs::read(path)?;
    ensure!(
        bytes.len() >= 128 && bytes.starts_with(key.as_bytes()),
        "VT tail key mismatch"
    );
    let (payload, checksum) = bytes.split_at(bytes.len() - 64);
    ensure!(
        sha256_hex(payload).as_bytes() == checksum,
        "corrupt VT tails"
    );
    let mut rest = &payload[64..];
    let mut data = HashMap::with_capacity(entries.len());
    for e in entries {
        let (wh, body) = rest.split_at_checked(8).context("short VT tail record")?;
        let width = u32::from_le_bytes(wh[..4].try_into()?);
        let height = u32::from_le_bytes(wh[4..].try_into()?);
        let (source, len) = Source::cached_dds(e.path, width, height, e.srgb, e.size)?;
        let (tail, next) = body.split_at_checked(len).context("short BC7 mip tail")?;
        data.insert(e.hash.to_owned(), (source, tail.to_vec()));
        rest = next;
    }
    ensure!(rest.is_empty(), "trailing VT tail bytes");
    Ok(data)
}

fn save(path: &Path, key: &str, entries: &[Entry<'_>], data: &Data) -> std::io::Result<()> {
    static ID: AtomicU64 = AtomicU64::new(0);
    let mut bytes = key.as_bytes().to_vec();
    for entry in entries {
        let (src, tail) = &data[entry.hash];
        bytes.extend(src.width.to_le_bytes());
        bytes.extend(src.height.to_le_bytes());
        bytes.extend(tail);
    }
    bytes.extend(sha256_hex(&bytes).as_bytes());
    fs::create_dir_all(path.parent().unwrap())?;
    let tmp = path.with_extension(format!(
        "{}-{}.tmp",
        std::process::id(),
        ID.fetch_add(1, Ordering::Relaxed)
    ));
    let mut output = fs::File::create_new(&tmp)?;
    let result = (|| {
        output.write_all(&bytes)?;
        drop(output);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn archive_roundtrip_and_stale_sources() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let root = tmp.path();
        let dds = root.join("a.dds");
        let path = root.join("tails.bin");
        let hash = "ab".repeat(32);
        let files = BTreeMap::from([(hash.clone(), dds.clone())]);
        let index = |text| Cache::index(root.into(), root, text, &files);
        assert!(index("a").is_err());
        let mut bytes = super::super::hd_tests::header().to_vec();
        bytes[16..20].copy_from_slice(&8u32.to_le_bytes());
        bytes.extend(0..112u8); // 8x8, 4x4, 2x2, 1x1
        fs::write(&dds, &bytes)?;
        let stamp = index("a")?.signature;
        assert_ne!(index("b")?.signature, stamp);
        let entries = [Entry {
            hash: &hash,
            path: &dds,
            srgb: true,
            size: bytes.len() as u64,
        }];
        let expected = Data::from([(hash.clone(), Source::dds_tail(&dds, true)?)]);
        save(&path, &stamp, &entries, &expected)?;
        assert_eq!(load(&path, &stamp, &entries)?, expected);
        let mut damaged = fs::read(&path)?;
        damaged[72] ^= 1;
        fs::write(&path, &damaged)?;
        assert!(load(&path, &stamp, &entries).is_err());
        save(&path, &stamp, &entries, &expected)?;
        let modified = fs::metadata(&dds)?.modified()?;
        fs::File::options()
            .write(true)
            .open(&dds)?
            .set_modified(modified + Duration::from_secs(10))?;
        let changed = index("a")?.signature;
        assert_ne!(changed, stamp);
        assert!(load(&path, &changed, &entries).is_err());
        fs::write(&dds, &bytes[..bytes.len() - 1])?;
        assert!(Source::dds_tail(&dds, true).is_err());
        Ok(())
    }
}
