//! Permanent snapshot metadata and supervised operations on immutable snapshots.
use crate::{
    AdapterSelection, CaptureViewRequest, ErrorCode, ProtocolError, SessionRunRequest,
    StreamConfig, ViewManifest,
};
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrozenInfo {
    pub engine_version: String,
    pub worker_sha256: String,
    pub manifest_sha256: String,
    pub provenance_sha256: String,
    pub replay_sha256: String,
    pub commits_sha256: String,
    pub render_index_sha256: String,
    pub published_unix_ms: u64,
    /// Absent means retain until explicit expiry. Only the render package can be released separately.
    pub expires_unix_ms: Option<u64>,
}

/// The original input, with a pinned revision and without test hooks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplayInput {
    pub session: SessionRunRequest,
    pub stream: Option<StreamConfig>,
    pub retention_secs: Option<u64>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptureAction {
    #[default]
    Capture,
    Release,
    Replay,
    Expire,
}

fn enabled() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraCaptureRequest {
    pub snapshot_root: PathBuf,
    pub snapshot_id: String,
    #[serde(default)]
    pub action: CaptureAction,
    #[serde(default)]
    pub views: Vec<CaptureViewRequest>,
    #[serde(default)]
    pub adapter: AdapterSelection,
    #[serde(default = "enabled")]
    pub enable_debug_layer: bool,
    #[serde(default)]
    pub enable_gbv: bool,
    /// Optional relocated build directory, used exclusively for replay.
    #[serde(default)]
    pub replay_build_dir: Option<PathBuf>,
    /// If present, must match the historical revision.
    #[serde(default)]
    pub world_revision: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptureReport {
    pub snapshot_id: String,
    pub run_id: String,
    pub world_revision: String,
    pub tick: u64,
    pub action: CaptureAction,
    pub views: Vec<ViewManifest>,
}

pub fn validate_id(id: &str) -> Result<(), ProtocolError> {
    if id.is_empty()
        || id.len() > 180
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "expected a single identifier containing letters, numbers, '-' or '_'",
        ));
    }
    Ok(())
}

pub fn validate_views(views: &[CaptureViewRequest]) -> Result<(), ProtocolError> {
    for (i, v) in views.iter().enumerate() {
        let err = |field: &str, why: &str| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("views[{i}].{field}: {why}"),
            )
        };
        if v.name.trim().is_empty() || v.name.chars().count() > 128 {
            return Err(err("name", "expected 1 to 128 characters"));
        }
        for (k, n) in [("width", v.width), ("height", v.height)] {
            if !(1..=8192).contains(&n) {
                return Err(err(k, "must be in 1..=8192"));
            }
        }
        if v.channels.is_empty()
            || v.channels
                .iter()
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != v.channels.len()
        {
            return Err(err(
                "channels",
                "specify at least one channel, without duplicates",
            ));
        }
        let c = v.camera;
        let size = [c.ortho_width, c.ortho_height, c.near_plane, c.far_plane];
        let axis = c.forward.cross(c.up).length();
        if ![c.position.x, c.position.y, c.position.z]
            .iter()
            .all(|n| n.is_finite())
            || !size.iter().all(|n| n.is_finite() && *n > 0.)
            || c.far_plane <= c.near_plane
            || !axis.is_finite()
            || axis <= f32::EPSILON
        {
            return Err(err(
                "camera",
                "expected finite nonparallel axes, positive size and 0 < near_plane < far_plane",
            ));
        }
    }
    Ok(())
}
