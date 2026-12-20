//! Optional local DXIL reuse for the city renderer. Cache I/O is best effort.
//! The normal compiler remains authoritative for errors and unsupported jobs.
use anyhow::Result;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;
use vectis_dxc::HlslJob;
use vectis_world::sha256_hex;

pub(super) fn startup_enabled() -> bool {
    std::env::var_os("VECTIS_CITY_CACHE").is_some_and(|v| !v.is_empty() && v != "0")
}

/// These operations are independent of the adapter and can overlap DXGI and
/// D3D12 device creation. Never cache a device capability or a probe result.
pub(super) fn discover_probe() -> Result<(vectis_protocol::DxcToolInfo, Vec<u8>)> {
    let dxc = crate::discover_dxc()?;
    let dir = crate::resolve_m0_shader_dir(None)?;
    let code = compile(&HlslJob {
        dxc: &dxc,
        source_path: &dir.join("compute_probe.hlsl"),
        entry_point: "cs_main",
        target_profile: "cs_6_6",
        include_dir: Some(&dir),
        options: &["-HV", "2021", "-WX", "-Zi", "-Qembed_debug"].map(String::from),
    })?;
    Ok((dxc, code))
}

// Multiple entry points share one source graph. Scope the snapshot to a
// single pipeline preparation, never across requests, frames or renderers.
#[derive(Default)]
struct Inputs {
    source: PathBuf,
    compiler: PathBuf,
    files: BTreeMap<PathBuf, String>,
    versions: Vec<Option<(u64, SystemTime)>>,
}

thread_local! {
    static BATCH: RefCell<Option<Inputs>> = const { RefCell::new(None) };
}

#[must_use]
pub(super) struct Batch(Option<Inputs>);

pub(super) fn batch() -> Option<Batch> {
    startup_enabled().then(|| Batch(BATCH.replace(Some(Inputs::default()))))
}

impl Drop for Batch {
    fn drop(&mut self) {
        BATCH.set(self.0.take());
    }
}

// Built-in city shaders only use quoted, sibling includes. Hash even inactive
// branches and nested includes. Defer other include syntaxes to DXC.
fn sources(path: &Path, files: &mut BTreeMap<PathBuf, String>) -> Option<()> {
    if files.contains_key(path) {
        return Some(());
    }
    let text = fs::read_to_string(path).ok()?;
    files.insert(path.to_owned(), sha256_hex(text.as_bytes()));
    for line in text.lines() {
        let Some(directive) = line.trim_start().strip_prefix('#') else {
            continue;
        };
        let Some(arg) = directive.trim_start().strip_prefix("include") else {
            continue;
        };
        let name = arg.trim().strip_prefix('"')?.strip_suffix('"')?;
        if name.is_empty() || name.contains(['/', '\\', ':']) || name == "." || name == ".." {
            return None;
        }
        sources(&path.with_file_name(name), files)?;
    }
    Some(())
}

fn key(job: &HlslJob<'_>) -> Option<String> {
    BATCH.with_borrow_mut(|batch| match batch {
        Some(inputs) => input_key(job, inputs),
        None => input_key(job, &mut Inputs::default()),
    })
}

fn input_key(job: &HlslJob<'_>, inputs: &mut Inputs) -> Option<String> {
    if job.include_dir.is_some() && job.include_dir != job.source_path.parent() {
        return None;
    }
    if inputs.source != job.source_path || inputs.files.is_empty() {
        let mut files = BTreeMap::new();
        sources(job.source_path, &mut files)?;
        inputs.source = job.source_path.to_owned();
        inputs.files = files;
    }
    if inputs.compiler != job.dxc.path || inputs.versions.is_empty() {
        inputs.compiler = job.dxc.path.clone();
        let dlls = ["dxcompiler.dll", "dxil.dll"].map(|name| job.dxc.path.with_file_name(name));
        inputs.versions = std::iter::once(&job.dxc.path)
            .chain(&dlls)
            .map(|p| {
                let m = fs::metadata(p).ok()?;
                Some((m.len(), m.modified().ok()?))
            })
            .collect();
    }
    let data = serde_json::to_vec(&(
        if job.include_dir.is_some() {
            "city-probe-v1"
        } else {
            "city-dxil-v1"
        },
        job.dxc,
        &inputs.versions,
        job.source_path,
        &inputs.files,
        job.entry_point,
        job.target_profile,
        job.options,
    ))
    .ok()?;
    Some(sha256_hex(&data))
}

fn load(path: &Path, key: &str) -> Option<Vec<u8>> {
    if fs::metadata(path).ok()?.len() > 64 << 20 {
        return None;
    }
    let record = fs::read(path).ok()?;
    let (header, code) = record.split_at_checked(128)?;
    (header[..64] == *key.as_bytes()
        && code.starts_with(b"DXBC")
        && header[64..] == *sha256_hex(code).as_bytes())
    .then(|| code.to_vec())
}

fn save(path: &Path, key: &str, code: &[u8]) -> std::io::Result<()> {
    static ID: AtomicU64 = AtomicU64::new(0);
    let id = ID.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("{}-{id}.tmp", std::process::id()));
    let mut file = fs::File::create_new(&tmp)?;
    let result = (|| {
        file.write_all(key.as_bytes())?;
        file.write_all(sha256_hex(code).as_bytes())?;
        file.write_all(code)?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

pub(super) fn compile(job: &HlslJob<'_>) -> Result<Vec<u8>> {
    let Some(root) =
        std::env::var_os("VECTIS_CITY_DXIL_CACHE").filter(|v| !v.is_empty() && v != "0")
    else {
        return Ok(job.compile()?);
    };
    let Some(id) = key(job) else {
        return Ok(job.compile()?);
    };
    let path = Path::new(&root).join(format!("{id}.dxil"));
    if let Some(code) = load(&path, &id) {
        return Ok(code);
    }
    let code = job.compile()?;
    // A source edit during DXC execution must not poison a warm cache entry.
    if input_key(job, &mut Inputs::default()).as_ref() == Some(&id)
        && fs::create_dir_all(root).is_ok()
    {
        let _ = save(&path, &id, &code);
    }
    Ok(code)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn nested_sources_options_and_corruption_invalidate_dxil() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let file = tmp.path().join("test.hlsl");
        fs::write(&file, "#include \"a.hlsli\"")?;
        fs::write(file.with_file_name("a.hlsli"), "# include \"b.hlsli\"")?;
        let leaf = file.with_file_name("b.hlsli");
        fs::write(&leaf, "original")?;
        let tool = vectis_protocol::DxcToolInfo {
            path: tmp.path().join("dxc.exe"),
            version_line: "test".into(),
            sdk_version: None,
        };
        let job = HlslJob {
            dxc: &tool,
            source_path: &file,
            target_profile: "ps_6_6",
            entry_point: "PS",
            include_dir: None,
            options: &[],
        };
        let id = key(&job).unwrap();
        let probe = HlslJob {
            include_dir: Some(tmp.path()),
            ..job
        };
        assert_ne!(key(&probe).unwrap(), id);
        let wrong_dir = HlslJob {
            include_dir: Some(Path::new("remote")),
            ..job
        };
        assert!(key(&wrong_dir).is_none());
        let cache = file.with_extension("dxil");
        save(&cache, &id, b"DXBC-test")?;
        assert_eq!(load(&cache, &id).unwrap(), b"DXBC-test");
        let vt = HlslJob {
            options: &["-DVECTIS_VT=1".to_owned()],
            ..job
        };
        assert_ne!(key(&vt).unwrap(), id);
        {
            // No process-global environment mutation in a parallel test.
            let _batch = Batch(BATCH.replace(Some(Inputs::default())));
            assert_eq!(key(&job).unwrap(), id);
            assert_ne!(key(&vt).unwrap(), id);
            fs::write(&leaf, "modified")?;
            assert_eq!(key(&job).unwrap(), id);
            assert_ne!(input_key(&job, &mut Inputs::default()).unwrap(), id);
        }
        assert_ne!(key(&job).unwrap(), id);
        fs::write(&leaf, "#include NONLOCAL")?;
        assert!(key(&job).is_none());
        let mut corrupt = fs::read(&cache)?;
        *corrupt.last_mut().unwrap() ^= 1;
        fs::write(&cache, corrupt)?;
        assert!(load(&cache, &id).is_none());
        Ok(())
    }
}
