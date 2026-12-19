//! The supervisor and worker race to create ONE marker, scoped to a private run directory.
//! Whoever wins decides whether the operation commits or is cancelled.
use std::{
    fs,
    path::{Path, PathBuf},
};
use vectis_protocol::{ErrorCode, ProtocolError};

pub const BUILD_DIR: &str = "VECTIS_BAKE_STAGING";
pub const START_GATE: &str = "VECTIS_JOB_START_GATE";
pub const JOB_DIR: &str = "VECTIS_SUPERVISED_JOB_DIR";
pub fn claim(dir: &Path) -> std::io::Result<bool> {
    match fs::create_dir(dir.join("decided")) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(false),
        Err(e) => Err(e),
    }
}
pub fn commit() -> Result<(), ProtocolError> {
    if let Some(dir) = std::env::var_os(JOB_DIR) {
        if !claim(Path::new(&dir))
            .map_err(|e| ProtocolError::new(ErrorCode::IoError, e.to_string()))?
        {
            return Err(ProtocolError::new(
                ErrorCode::Cancelled,
                "cancelled before publication",
            ));
        }
    }
    Ok(())
}
pub fn stage_path(root: &Path, run: &str, pid: u32) -> PathBuf {
    root.join(format!(".{run}.{pid}.staging"))
}
