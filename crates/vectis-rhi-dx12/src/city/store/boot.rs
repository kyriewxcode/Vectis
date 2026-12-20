//! Derived, read-only startup data for a baked city. Keep ordinary geometry
//! allocation, eviction and texture bindings; only change their backing store.
use super::*;
use std::{
    fs::{self, File},
    io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    os::windows::{fs::OpenOptionsExt, io::AsRawHandle},
    path::PathBuf,
};
use vectis_world::{sha256_hex, MaterialAsset};
use windows::Win32::{
    Foundation::{CloseHandle, HANDLE},
    System::Memory::{
        CreateFileMappingW, MapViewOfFile, UnmapViewOfFile, FILE_MAP_READ,
        MEMORY_MAPPED_VIEW_ADDRESS, PAGE_READONLY,
    },
};

// Indexed draws, culling and shadow passes share the same 64-byte vertex.
const VERT_WORDS: usize = size_of::<Vertex>() / 4;

#[derive(Serialize, serde::Deserialize)]
struct Span {
    offset: u64,
    vertices: u32,
    indices: u32,
    primitives: usize,
    shared_mesh: String,
    digest: String,
}

#[derive(Serialize, serde::Deserialize)]
struct Index {
    id: String,
    materials: BTreeMap<String, MaterialAsset>,
    meshes: BTreeMap<String, Span>,
}

pub(in super::super) struct Pack {
    reader: BufReader<File>,
    meshes: BTreeMap<String, Span>,
    pub(super) materials: BTreeMap<String, MaterialAsset>,
    scratch: Vec<u32>,
    preload: Option<std::thread::JoinHandle<Option<Mapping>>>,
    prepared: Option<Mapping>,
    path: PathBuf,
}

// Keep the temporary upload source file-backed. A second private copy of the
// entire vertex/index payload can trigger paging during a concurrent export.
struct Mapping {
    _file: File,
    view: MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
}

// SAFETY: the read-only mapping is process-wide and its owning handle and
// view are transferred together, from the prefetch worker to the renderer.
unsafe impl Send for Mapping {}

impl Mapping {
    fn open(path: &Path, size: usize) -> Option<Self> {
        // FILE_SHARE_READ | FILE_SHARE_DELETE allows atomic replacement but
        // denies writes to this generation for the lifetime of the view.
        let file = File::options()
            .read(true)
            .share_mode(1 | 4)
            .open(path)
            .ok()?;
        if size == 0 || !size.is_multiple_of(4) || file.metadata().ok()?.len() < size as u64 {
            return None;
        }
        // SAFETY: file is held open, and size is bounded by the file length.
        // The view keeps the section alive after the mapping handle is closed.
        let view = unsafe {
            let handle = CreateFileMappingW(
                HANDLE(file.as_raw_handle()),
                None,
                PAGE_READONLY,
                0,
                0,
                None,
            )
            .ok()?;
            let view = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, size);
            let _ = CloseHandle(handle);
            view
        };
        if view.Value.is_null() {
            return None;
        }
        Some(Self {
            _file: file,
            view,
            len: size / 4,
        })
    }

    fn words(&self) -> &[u32] {
        // SAFETY: the page-aligned view covers len initialized u32s, cannot
        // be modified through the file and is unmapped only when self drops.
        unsafe { std::slice::from_raw_parts(self.view.Value.cast::<u32>(), self.len) }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner of a successfully mapped view.
        unsafe {
            let _ = UnmapViewOfFile(self.view);
        }
    }
}

// Validate immutable spans in parallel with device initialization. Large
// scenes keep bounded demand-driven reads. Unmap after the initial upload.
fn preload(
    path: &Path,
    index: &Index,
    size: u64,
) -> Option<std::thread::JoinHandle<Option<Mapping>>> {
    if size == 0 || size > 512 << 20 {
        return None;
    }
    let path = path.to_path_buf();
    let spans = index
        .meshes
        .values()
        .map(|s| {
            (
                s.offset as usize,
                VERT_WORDS * 4 * s.vertices as usize + 4 * s.indices as usize,
                s.digest.clone(),
            )
        })
        .collect::<Vec<_>>();
    std::thread::Builder::new()
        .name("city-geometry-pack".into())
        .spawn(move || {
            let data = Mapping::open(&path, size as usize)?;
            let bytes = bytemuck::cast_slice::<u32, u8>(data.words());
            let valid = std::thread::scope(|scope| {
                let jobs = spans
                    .chunks(spans.len().div_ceil(4).max(1))
                    .map(|group| {
                        scope.spawn(move || {
                            group.iter().all(|(offset, len, digest)| {
                                sha256_hex(&bytes[*offset..offset + len]) == *digest
                            })
                        })
                    })
                    .collect::<Vec<_>>();
                jobs.into_iter().all(|t| t.join().unwrap_or(false))
            });
            valid.then_some(data)
        })
        .ok()
}

fn check(index: &Index, library: &Library, end: u64) -> Result<()> {
    let catalog = &library.catalog;
    ensure!(
        index.materials.len() == catalog.materials.len(),
        "material count"
    );
    for (hash, m) in &index.materials {
        ensure!(
            m.material_hash == *hash && catalog.materials.contains_key(hash),
            "material identity"
        );
    }
    let mut pos = 0_u64;
    for (key, s) in &index.meshes {
        ensure!(
            s.offset == pos
                && s.vertices > 0
                && s.indices > 0
                && s.indices.is_multiple_of(3)
                && s.primitives > 0
                && catalog.geometries.contains_key(key),
            "invalid mesh span"
        );
        pos = pos
            .checked_add(s.vertices as u64 * size_of::<Vertex>() as u64 + s.indices as u64 * 4)
            .context("mesh offset overflow")?;
    }
    ensure!(pos == end, "geometry pack length");
    for binding in catalog.assets.values() {
        let mesh = index
            .meshes
            .get(&binding.geometry_hash)
            .context("geometry missing")?;
        ensure!(
            mesh.shared_mesh == binding.shared_mesh_hash
                && mesh.primitives == binding.submesh_materials.len(),
            "invalid geometry binding"
        );
        for hash in &binding.submesh_materials {
            let m = index.materials.get(hash).context("material missing")?;
            for (_, tex) in m.all_texture_bindings() {
                ensure!(
                    binding.texture_hashes.contains(&tex.texture_hash)
                        && catalog.textures.contains_key(&tex.texture_hash),
                    "invalid texture binding"
                );
            }
        }
    }
    Ok(())
}

// Publish the table and payload in one rename. The original world stays
// authoritative; on a cache miss the same strict loaders also validate it.
fn build(library: &Library, path: &Path, id: &str) -> Result<()> {
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let mut writer = BufWriter::with_capacity(2 << 20, File::create_new(&tmp)?);
    let result = (|| -> Result<()> {
        let mut index = Index {
            id: id.into(),
            materials: BTreeMap::new(),
            meshes: BTreeMap::new(),
        };
        let mut offset = 0u64;
        for hash in library.catalog.materials.keys() {
            let (m, _) = world::load_and_validate_material_asset(&library.root, hash)?;
            index.materials.insert(hash.clone(), m);
        }
        let trace = std::env::var_os("VECTIS_STARTUP_LOG").is_some();
        for (n, hash) in library.catalog.geometries.keys().enumerate() {
            if trace && n.is_multiple_of(256) {
                eprintln!(
                    "  Packing indexed geometry {n}/{}",
                    library.catalog.geometries.len()
                );
            }
            let g = world::load_and_validate_geometry_asset(&library.root, hash)?.asset;
            let (v, i) = mesh_data(&g)?;
            let mut data = Vec::with_capacity(std::mem::size_of_val(v.as_slice()) + i.len() * 4);
            data.extend_from_slice(bytemuck::cast_slice(&v));
            data.extend_from_slice(bytemuck::cast_slice(&i));
            writer.write_all(&data)?;
            index.meshes.insert(
                hash.clone(),
                Span {
                    offset,
                    vertices: v.len().try_into()?,
                    indices: i.len().try_into()?,
                    primitives: g.submeshes.len(),
                    shared_mesh: g.shared_mesh_hash,
                    digest: sha256_hex(&data),
                },
            );
            offset += data.len() as u64;
        }
        check(&index, library, offset)?;
        let data = serde_json::to_vec(&index)?;
        writer.write_all(&data)?;
        writer.write_all(sha256_hex(&data).as_bytes())?;
        writer.write_all(&(data.len() as u64).to_le_bytes())?;
        writer.flush()?;
        drop(writer);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

impl Pack {
    pub(super) fn open(library: &Library) -> Option<Self> {
        let dir = std::env::var_os("VECTIS_CITY_CACHE").filter(|p| !p.is_empty() && p != "0")?;
        if library.catalog.geometries.is_empty() {
            return None;
        }
        let start = std::time::Instant::now();
        // Keys and mappings are immutable within a baked revision. A vertex
        // format or mesh processing change invalidates previously derived data.
        let id = sha256_hex(
            &serde_json::to_vec(&(
                "indexed-v1",
                &library.catalog.world_revision,
                library.catalog.importer_version,
                sha256_hex(include_bytes!("../../../../vectis-render/src/scene.rs")),
                library.catalog.geometries.keys().collect::<Vec<_>>(),
                library.catalog.materials.keys().collect::<Vec<_>>(),
            ))
            .ok()?,
        );
        let path = Path::new(&dir).join(format!("geometry-{id}.bin"));
        let mut hit = true;
        let result = Self::read(&path, library, &id).or_else(|_| -> Result<_> {
            hit = false;
            fs::create_dir_all(dir)?;
            build(library, &path, &id)?;
            Self::read(&path, library, &id)
        });
        match result {
            Ok(pack) => {
                if std::env::var_os("VECTIS_STARTUP_LOG").is_some() {
                    eprintln!(
                        "  Geometry pack {} ({:.3}s)",
                        if hit { "hit" } else { "built" },
                        start.elapsed().as_secs_f64()
                    );
                }
                Some(pack)
            }
            Err(e) => {
                eprintln!("  Geometry pack unavailable, using baked assets: {e:#}");
                None
            }
        }
    }

    fn read(path: &Path, library: &Library, id: &str) -> Result<Self> {
        let mut file = File::open(path)?;
        let end = file.seek(SeekFrom::End(-72))?;
        let mut footer = [0; 72];
        file.read_exact(&mut footer)?;
        let n = u64::from_le_bytes(footer[64..].try_into()?);
        ensure!(n <= end && n <= 64 << 20, "oversize geometry index");
        file.seek(SeekFrom::Start(end - n))?;
        let mut data = vec![0; n as usize];
        file.read_exact(&mut data)?;
        ensure!(
            sha256_hex(&data).as_bytes() == &footer[..64],
            "damaged index"
        );
        let index: Index = serde_json::from_slice(&data)?;
        ensure!(index.id == id, "stale geometry pack");
        check(&index, library, end - n)?;
        file.rewind()?;
        Ok(Self {
            preload: preload(path, &index, end - n),
            prepared: None,
            reader: BufReader::with_capacity(2 << 20, file),
            meshes: index.meshes,
            materials: index.materials,
            scratch: Vec::new(),
            path: path.to_owned(),
        })
    }

    pub(super) fn finish_upload(&mut self) {
        self.prepared = None;
        if let Some(worker) = self.preload.take() {
            let _ = worker.join();
        }
    }
    pub(super) fn mesh(&mut self, hash: &str) -> Option<(&[Vertex], &[u32], usize)> {
        let s = self.meshes.get(hash)?;
        let words = s.vertices as usize * VERT_WORDS;
        if let Some(worker) = self.preload.take() {
            self.prepared = worker.join().ok().flatten();
        }
        if let Some(data) = &self.prepared {
            let first = s.offset as usize / 4;
            let (vb, ib) = data.words()[first..first + words + s.indices as usize].split_at(words);
            return Some((bytemuck::cast_slice(vb), ib, s.primitives));
        }
        self.scratch.resize(words + s.indices as usize, 0);
        if self.reader.stream_position().ok()? != s.offset {
            self.reader.seek(SeekFrom::Start(s.offset)).ok()?;
        }
        let raw = bytemuck::cast_slice_mut(&mut self.scratch);
        if self.reader.read_exact(raw).is_err() || sha256_hex(raw) != s.digest {
            // The current draw falls back to the original validated geometry.
            // Discard only this derived pack, to regenerate it next launch.
            let _ = fs::remove_file(&self.path);
            return None;
        }
        let (vb, ib) = self.scratch.split_at(words);
        Some((bytemuck::cast_slice(vb), ib, s.primitives))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn startup_geometry_checks_each_span_before_upload() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("geometry.bin");
        let mut raw = Vec::new();
        let mut index = Index {
            id: "test".into(),
            materials: BTreeMap::new(),
            meshes: BTreeMap::new(),
        };
        for n in 1..=5_u32 {
            let words = vec![n; VERT_WORDS + 3];
            let bytes = bytemuck::cast_slice(&words);
            index.meshes.insert(
                n.to_string(),
                Span {
                    offset: raw.len() as u64,
                    vertices: 1,
                    indices: 3,
                    primitives: 1,
                    shared_mesh: n.to_string(),
                    digest: sha256_hex(bytes),
                },
            );
            raw.extend_from_slice(bytes);
        }
        fs::write(&path, &raw)?;
        let size = raw.len() as u64;
        let read = || preload(&path, &index, size).unwrap().join().unwrap();
        let mapped = read().unwrap();
        assert_eq!(bytemuck::cast_slice::<u32, u8>(mapped.words()), raw);
        assert!(File::options().write(true).open(&path).is_err());
        drop(mapped);
        assert!(Mapping::open(&path, 3).is_none());
        raw[VERT_WORDS * 4 + 12] ^= 1;
        fs::write(&path, &raw)?;
        assert!(read().is_none());
        fs::write(&path, &raw[..10])?;
        assert!(read().is_none());
        assert!(preload(&path, &index, 513 << 20).is_none());
        Ok(())
    }
}
