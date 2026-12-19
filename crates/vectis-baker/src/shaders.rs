//! A mutable input-key lookup accelerates builds. Published worlds only refer
//! to immutable, content-addressed program records and DXIL containers.
use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};

use serde::{Deserialize, Serialize};
use vectis_dxc::{discover_dxc, resolve_m0_shader_dir, HlslJob};
use vectis_protocol::{DxcToolInfo, ErrorCode, ProtocolError};
use vectis_world::{sha256_hex, DependencyEntry, WorldManifest};

use crate::write_atomic_bytes;

const M1_VS: &str = "m1_box_vs";
const M1_PS: &str = "m1_box_ps";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    source: PathBuf,
    entry: String,
    target: String,
    #[serde(default)]
    defines: BTreeMap<String, String>,
    #[serde(default)]
    options: Vec<String>,
}

fn shader_error(msg: impl Into<String>) -> ProtocolError {
    ProtocolError::new(ErrorCode::ShaderCompileFailed, msg)
}

fn identifier(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .enumerate()
            .all(|(i, b)| b == b'_' || b.is_ascii_alphabetic() || (i > 0 && b.is_ascii_digit()))
}

impl Entry {
    fn arguments(&self) -> Result<Vec<String>, ProtocolError> {
        if !identifier(&self.entry)
            || !identifier(&self.target)
            || self
                .source
                .components()
                .any(|c| !matches!(c, Component::Normal(_)))
            || self.source.extension().and_then(|ext| ext.to_str()) != Some("hlsl")
        {
            return Err(shader_error(format!(
                "Invalid shader entry {} ({}) in {}",
                self.entry,
                self.target,
                self.source.display()
            )));
        }
        let mut args = vec!["-HV".to_owned(), "2021".to_owned(), "-WX".to_owned()];
        for (name, value) in &self.defines {
            if !identifier(name) {
                return Err(shader_error(format!("Invalid shader macro {name:?}")));
            }
            args.push(format!("-D{name}={value}"));
        }
        // The world cannot redirect outputs or supply its own dependency flags.
        for flag in &self.options {
            if !matches!(
                flag.as_str(),
                "-O0"
                    | "-O1"
                    | "-O2"
                    | "-O3"
                    | "-Od"
                    | "-Ges"
                    | "-Gis"
                    | "-Zpr"
                    | "-Zpc"
                    | "-enable-16bit-types"
            ) {
                return Err(shader_error(format!("Unsupported shader option {flag:?}")));
            }
            args.push(flag.clone());
        }
        Ok(args)
    }
}

#[derive(Serialize, Deserialize, PartialEq)]
struct Inputs {
    format_version: u32,
    dxc: DxcToolInfo,
    dxc_sha256: String,
    source: PathBuf,
    entry: String,
    target: String,
    arguments: Vec<String>,
    /// Canonical paths relative to shaders/, including the root source.
    files: BTreeMap<PathBuf, String>,
}

#[derive(Serialize, Deserialize)]
struct Program {
    inputs: Inputs,
    dxil_sha256: String,
}

fn encode(value: &impl Serialize) -> Result<Vec<u8>, ProtocolError> {
    serde_json::to_vec_pretty(value)
        .map_err(|e| shader_error(format!("Cannot serialize shader dependencies: {e}")))
}

fn read(path: &Path) -> Result<Vec<u8>, ProtocolError> {
    fs::read(path).map_err(|e| shader_error(format!("Cannot read {}: {e}", path.display())))
}

fn dependencies(
    root: &Path,
    job: &HlslJob<'_>,
) -> Result<BTreeMap<PathBuf, String>, ProtocolError> {
    let root = root
        .canonicalize()
        .map_err(|e| shader_error(e.to_string()))?;
    let mut files = BTreeMap::new();
    for path in job.dependencies()? {
        let path = path.canonicalize().map_err(|e| {
            shader_error(format!(
                "Unresolved shader dependency {}: {e}",
                path.display()
            ))
        })?;
        let relative = path.strip_prefix(&root).map_err(|_| {
            shader_error(format!(
                "Shader dependency outside {}: {}",
                root.display(),
                path.display()
            ))
        })?;
        files.insert(relative.to_owned(), sha256_hex(&read(&path)?));
    }
    Ok(files)
}

fn artifact(hash: &str, ext: &str) -> PathBuf {
    Path::new("shared/shaders").join(format!("{hash}.{ext}"))
}

fn checked_bytes(build: &Path, hash: &str, ext: &str) -> Result<Vec<u8>, ProtocolError> {
    if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(shader_error("Invalid shader artifact digest"));
    }
    let path = build.join(artifact(hash, ext));
    let bytes = read(&path)?;
    if sha256_hex(&bytes) != hash {
        return Err(shader_error(format!(
            "Shader digest mismatch in {}",
            path.display()
        )));
    }
    Ok(bytes)
}

// The outer DXIL container uses the DXBC magic. Find the actual DXIL part in
// its chunk table, rather than accepting an arbitrary file with a DXBC prefix.
fn is_dxil(bytes: &[u8]) -> bool {
    let word = |offset: usize| -> Option<usize> {
        Some(
            u32::from_le_bytes(bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?)
                as usize,
        )
    };
    if !bytes.starts_with(b"DXBC") || word(24) != Some(bytes.len()) {
        return false;
    }
    let Some(count) = word(28) else { return false };
    if count > (bytes.len() - 32) / 4 {
        return false;
    }
    (0..count).filter_map(|i| word(32 + i * 4)).any(|offset| {
        bytes.get(offset..).is_some_and(|part| {
            part.starts_with(b"DXIL")
                && word(offset + 4).is_some_and(|len| len >= 24 && len <= part.len() - 8)
        })
    })
}

fn load_program(build: &Path, digest: &str) -> Result<(Program, Vec<u8>), ProtocolError> {
    let program: Program = serde_json::from_slice(&checked_bytes(build, digest, "json")?)
        .map_err(|e| shader_error(format!("Invalid shader program {digest}: {e}")))?;
    let dxil = checked_bytes(build, &program.dxil_sha256, "dxil")?;
    if program.inputs.format_version != 1 || !is_dxil(&dxil) {
        return Err(shader_error(format!("Invalid DXIL program {digest}")));
    }
    Ok((program, dxil))
}

#[derive(Default)]
pub(crate) struct ShaderStats {
    pub compiled: usize,
    pub reused: usize,
}

fn entry_table(world: &Path) -> Result<(PathBuf, BTreeMap<String, Entry>), ProtocolError> {
    let local = world.with_file_name("shaders");
    let root = if local
        .join("entries.json")
        .try_exists()
        .map_err(|e| shader_error(e.to_string()))?
    {
        local
    } else {
        resolve_m0_shader_dir(None)?
            .parent()
            .ok_or_else(|| shader_error("Missing engine shader root"))?
            .to_owned()
    };
    let root = std::path::absolute(root).map_err(|e| shader_error(e.to_string()))?;
    let table = root.join("entries.json");
    let entries: BTreeMap<String, Entry> = serde_json::from_slice(&read(&table)?)
        .map_err(|e| shader_error(format!("Invalid {}: {e}", table.display())))?;
    if entries.is_empty() || entries.keys().any(|name| name.is_empty()) {
        return Err(shader_error(format!(
            "Expected named shaders in {}",
            table.display()
        )));
    }
    if entries.contains_key(M1_VS) != entries.contains_key(M1_PS)
        || entries
            .get(M1_VS)
            .is_some_and(|e| !e.target.starts_with("vs_6_"))
        || entries
            .get(M1_PS)
            .is_some_and(|e| !e.target.starts_with("ps_6_"))
    {
        return Err(shader_error(
            "m1_box_vs and m1_box_ps must form an SM 6 vertex/pixel pair",
        ));
    }
    Ok((root, entries))
}

pub(crate) fn bake_shaders(
    world: &Path,
    build: &Path,
    deps: &mut Vec<DependencyEntry>,
) -> Result<ShaderStats, ProtocolError> {
    let (root, entries) = entry_table(world)?;
    let dxc = discover_dxc()?;
    let dxc_sha256 = sha256_hex(&read(&dxc.path)?);
    let mut stats = ShaderStats::default();
    let mut sources = BTreeMap::new();
    for (name, entry) in entries {
        let args = entry.arguments()?;
        let source = root.join(&entry.source);
        let job = HlslJob {
            dxc: &dxc,
            source_path: &source,
            entry_point: &entry.entry,
            target_profile: &entry.target,
            include_dir: Some(&root),
            options: &args,
        };
        let inputs = Inputs {
            format_version: 1,
            dxc: dxc.clone(),
            dxc_sha256: dxc_sha256.clone(),
            source: entry.source.clone(),
            entry: entry.entry.clone(),
            target: entry.target.clone(),
            arguments: args.clone(),
            files: dependencies(&root, &job)?,
        };
        for (path, hash) in &inputs.files {
            if sources
                .insert(path.clone(), hash.clone())
                .is_some_and(|prev| prev != *hash)
            {
                return Err(shader_error(format!(
                    "Changed during shader bake: {}",
                    path.display()
                )));
            }
        }

        let key = sha256_hex(&encode(&inputs)?);
        let index = build.join(artifact(&key, "cache"));
        let hit = fs::read_to_string(&index).ok().and_then(|digest| {
            let (program, _) = load_program(build, &digest).ok()?;
            (program.inputs == inputs).then_some((digest, program.dxil_sha256))
        });
        let (digest, dxil_sha256) = if let Some(hit) = hit {
            stats.reused += 1;
            hit
        } else {
            let bytes = job.compile()?;
            if !is_dxil(&bytes) {
                return Err(shader_error(format!(
                    "DXC returned invalid DXIL for {name}"
                )));
            }
            // Avoid publishing a cache entry if the editor saved an input
            // between dependency discovery and code generation.
            if dependencies(&root, &job)? != inputs.files {
                return Err(shader_error(format!(
                    "Shader inputs changed while compiling {name}"
                )));
            }
            let dxil_sha256 = sha256_hex(&bytes);
            let record = encode(&Program {
                inputs,
                dxil_sha256: dxil_sha256.clone(),
            })?;
            let digest = sha256_hex(&record);
            write_atomic_bytes(&build.join(artifact(&dxil_sha256, "dxil")), &bytes)?;
            write_atomic_bytes(&build.join(artifact(&digest, "json")), &record)?;
            write_atomic_bytes(&index, digest.as_bytes())?;
            stats.compiled += 1;
            (digest, dxil_sha256)
        };
        for (kind, ext, sha256) in [
            ("shader_program", "json", digest),
            ("dxil", "dxil", dxil_sha256),
        ] {
            deps.push(DependencyEntry {
                name: name.clone(),
                kind: kind.to_owned(),
                path: artifact(&sha256, ext),
                sha256,
            });
        }
    }
    for (relative, sha256) in sources {
        deps.push(DependencyEntry {
            kind: "hlsl".to_owned(),
            name: relative.to_string_lossy().replace('\\', "/"),
            path: root.join(relative),
            sha256,
        });
    }
    Ok(stats)
}

/// Resolve one named program entirely from the selected published manifest,
/// without consulting the mutable cache index, the source tree or latest_revision.
pub fn load_world_shader(
    build: &Path,
    manifest: &WorldManifest,
    name: &str,
) -> Result<(DxcToolInfo, Vec<u8>), ProtocolError> {
    let binding = |kind: &str| {
        manifest
            .dependencies
            .iter()
            .find(|d| d.kind == kind && d.name == name)
            .ok_or_else(|| shader_error(format!("Missing {kind} binding for {name}")))
    };
    let record = binding("shader_program")?;
    let blob = binding("dxil")?;
    let (program, bytes) = load_program(build, &record.sha256)?;
    if record.path != artifact(&record.sha256, "json")
        || blob.path != artifact(&blob.sha256, "dxil")
        || blob.sha256 != program.dxil_sha256
    {
        return Err(shader_error(format!(
            "Inconsistent shader bindings for {name}"
        )));
    }
    Ok((program.inputs.dxc, bytes))
}

pub type M1Shaders = (DxcToolInfo, Vec<u8>, Vec<u8>);

/// No binding means a legacy world or a shader table without the M1 pass.
pub fn load_m1_shaders(
    build: &Path,
    manifest: &WorldManifest,
) -> Result<Option<M1Shaders>, ProtocolError> {
    if !manifest.dependencies.iter().any(|d| {
        matches!(d.kind.as_str(), "shader_program" | "dxil")
            && matches!(d.name.as_str(), M1_VS | M1_PS)
    }) {
        return Ok(None);
    }
    let (dxc, vs) = load_world_shader(build, manifest, M1_VS)?;
    let (ps_dxc, ps) = load_world_shader(build, manifest, M1_PS)?;
    if dxc != ps_dxc {
        return Err(shader_error("Mismatched compilers in M1 shader pair"));
    }
    Ok(Some((dxc, vs, ps)))
}
