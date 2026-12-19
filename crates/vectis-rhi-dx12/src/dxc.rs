//! Windows SDK `dxc.exe` auto-discovery and HLSL SM 6.6 -> DXIL compilation.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use vectis_protocol::{DxcToolInfo, ErrorCode, ProtocolError};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Discover `dxc.exe` automatically from:
/// 1. `VECTIS_DXC` environment override
/// 2. `PATH`
/// 3. Windows 10/11 SDK installations under `Windows Kits\10\bin\*\x64\dxc.exe` (highest SDK version first)
pub fn discover_dxc() -> Result<DxcToolInfo, ProtocolError> {
    if let Ok(explicit) = env::var("VECTIS_DXC") {
        let p = PathBuf::from(&explicit);
        if p.is_file() {
            return inspect_dxc(&p);
        }
        return Err(ProtocolError::new(
            ErrorCode::DxcNotFound,
            format!("VECTIS_DXC points to non-existent file: {}", p.display()),
        ));
    }

    if let Some(in_path) = find_on_path("dxc.exe") {
        return inspect_dxc(&in_path);
    }

    if let Some(sdk_dxc) = find_in_windows_kits() {
        return inspect_dxc(&sdk_dxc);
    }

    Err(ProtocolError::new(
        ErrorCode::DxcNotFound,
        "could not locate dxc.exe via VECTIS_DXC, PATH, or Windows Kits 10 SDK",
    ))
}

fn find_on_path(exe_name: &str) -> Option<PathBuf> {
    let paths = env::var_os("PATH")?;
    for dir in env::split_paths(&paths) {
        let candidate = dir.join(exe_name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn parse_sdk_version(folder_name: &str) -> Option<(u32, u32, u32, u32)> {
    let mut parts = folder_name.split('.');
    let a = parts.next()?.parse().ok()?;
    let b = parts.next()?.parse().ok()?;
    let c = parts.next()?.parse().ok()?;
    let d = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((a, b, c, d))
}

fn find_in_windows_kits() -> Option<PathBuf> {
    let mut roots = Vec::new();
    if let Ok(pf86) = env::var("ProgramFiles(x86)") {
        roots.push(PathBuf::from(pf86).join(r"Windows Kits\10\bin"));
    }
    roots.push(PathBuf::from(r"C:\Program Files (x86)\Windows Kits\10\bin"));

    let mut candidates: Vec<((u32, u32, u32, u32), PathBuf)> = Vec::new();
    for root in roots {
        let Ok(entries) = fs::read_dir(&root) else {
            continue;
        };
        for entry in entries.flatten() {
            let file_name = entry.file_name();
            let Some(name_str) = file_name.to_str() else {
                continue;
            };
            let Some(ver) = parse_sdk_version(name_str) else {
                continue;
            };
            let dxc_path = entry.path().join("x64").join("dxc.exe");
            if dxc_path.is_file() {
                candidates.push((ver, dxc_path));
            }
        }
    }

    candidates.sort_by_key(|a| std::cmp::Reverse(a.0));
    candidates.into_iter().next().map(|(_, p)| p)
}

fn extract_sdk_version_from_path(path: &Path) -> Option<String> {
    for comp in path.components() {
        let text = comp.as_os_str().to_string_lossy();
        if parse_sdk_version(&text).is_some() {
            return Some(text.into_owned());
        }
    }
    None
}

fn inspect_dxc(path: &Path) -> Result<DxcToolInfo, ProtocolError> {
    let output = Command::new(path).arg("--version").output().map_err(|e| {
        ProtocolError::new(
            ErrorCode::DxcNotFound,
            format!("failed to invoke dxc at {}: {e}", path.display()),
        )
    })?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let version_line = stdout
        .lines()
        .chain(stderr.lines())
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("unknown dxc version")
        .to_string();

    Ok(DxcToolInfo {
        path: path.to_path_buf(),
        version_line,
        sdk_version: extract_sdk_version_from_path(path),
    })
}

/// Compile an HLSL source file to DXIL bytecode using `dxc.exe`.
pub fn compile_hlsl(
    dxc: &DxcToolInfo,
    source_path: &Path,
    entry_point: &str,
    target_profile: &str,
    include_dir: Option<&Path>,
) -> Result<Vec<u8>, ProtocolError> {
    if !source_path.is_file() {
        return Err(ProtocolError::new(
            ErrorCode::ShaderCompileFailed,
            format!("HLSL source file does not exist: {}", source_path.display()),
        ));
    }

    let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let out_path = env::temp_dir().join(format!(
        "vectis_dxc_{pid}_{id}_{entry_point}_{target_profile}.dxil"
    ));

    let mut cmd = Command::new(&dxc.path);
    cmd.arg("-T")
        .arg(target_profile)
        .arg("-E")
        .arg(entry_point)
        .arg("-HV")
        .arg("2021")
        .arg("-WX")
        .arg("-Zi")
        .arg("-Qembed_debug")
        .arg("-Fo")
        .arg(&out_path);

    if let Some(inc) = include_dir {
        cmd.arg("-I").arg(inc);
    }

    cmd.arg(source_path);

    let output = cmd.output().map_err(|e| {
        ProtocolError::new(
            ErrorCode::ShaderCompileFailed,
            format!("failed to execute dxc.exe: {e}"),
        )
    })?;

    if !output.status.success() {
        let _ = fs::remove_file(&out_path);
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if !stderr.is_empty() { stderr } else { stdout };
        return Err(ProtocolError::new(
            ErrorCode::ShaderCompileFailed,
            format!(
                "DXC compilation failed for {} ({entry_point} @ {target_profile})",
                source_path.display()
            ),
        )
        .with_details(detail));
    }

    let bytes = fs::read(&out_path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read compiled DXIL {}: {e}", out_path.display()),
        )
    })?;
    let _ = fs::remove_file(&out_path);

    if bytes.is_empty() {
        return Err(ProtocolError::new(
            ErrorCode::ShaderCompileFailed,
            format!(
                "DXC produced empty DXIL output for {} ({entry_point})",
                source_path.display()
            ),
        ));
    }

    Ok(bytes)
}

/// Resolve the `shaders/m0` directory from an explicit override, current working directory,
/// executable ancestors, or the workspace compile-time manifest directory.
pub fn resolve_m0_shader_dir(override_dir: Option<&Path>) -> Result<PathBuf, ProtocolError> {
    if let Some(dir) = override_dir {
        if dir.join("triangle.hlsl").is_file() {
            return Ok(dir.to_path_buf());
        }
        let nested = dir.join("m0");
        if nested.join("triangle.hlsl").is_file() {
            return Ok(nested);
        }
        return Err(ProtocolError::new(
            ErrorCode::ShaderCompileFailed,
            format!(
                "explicit shader directory does not contain triangle.hlsl: {}",
                dir.display()
            ),
        ));
    }

    let mut search_roots = Vec::new();
    if let Ok(cwd) = env::current_dir() {
        search_roots.push(cwd);
    }
    if let Ok(exe) = env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(5) {
            search_roots.push(ancestor.to_path_buf());
        }
    }
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if let Some(ws_root) = manifest_dir.parent().and_then(|p| p.parent()) {
        search_roots.push(ws_root.to_path_buf());
    }

    for root in search_roots {
        let candidate = root.join("shaders").join("m0");
        if candidate.join("triangle.hlsl").is_file() {
            return Ok(candidate);
        }
    }

    Err(ProtocolError::new(
        ErrorCode::ShaderCompileFailed,
        "could not locate shaders/m0/triangle.hlsl; pass --shader-dir explicitly",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_windows_sdk_versions() {
        assert_eq!(parse_sdk_version("10.0.26100.0"), Some((10, 0, 26100, 0)));
        assert_eq!(parse_sdk_version("10.0.22621.0"), Some((10, 0, 22621, 0)));
        assert!(parse_sdk_version("10.0.26100.0") > parse_sdk_version("10.0.22621.0"));
        assert_eq!(parse_sdk_version("not-a-ver"), None);
    }

    #[test]
    fn discovers_dxc_and_compiles_m0_shaders() {
        let dxc = discover_dxc().expect("dxc.exe should be discoverable on Windows SDK host");
        assert!(dxc.path.is_file());
        assert!(!dxc.version_line.is_empty());

        let shader_dir = resolve_m0_shader_dir(None).expect("locate shaders/m0");
        let vs = compile_hlsl(
            &dxc,
            &shader_dir.join("triangle.hlsl"),
            "vs_main",
            "vs_6_6",
            Some(&shader_dir),
        )
        .expect("compile vs_6_6");
        let ps = compile_hlsl(
            &dxc,
            &shader_dir.join("triangle.hlsl"),
            "ps_main",
            "ps_6_6",
            Some(&shader_dir),
        )
        .expect("compile ps_6_6");
        let cs = compile_hlsl(
            &dxc,
            &shader_dir.join("compute_probe.hlsl"),
            "cs_main",
            "cs_6_6",
            Some(&shader_dir),
        )
        .expect("compile cs_6_6");

        assert!(vs.len() > 64);
        assert!(ps.len() > 64);
        assert!(cs.len() > 64);
    }
}
