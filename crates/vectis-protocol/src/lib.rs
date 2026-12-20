//! Pure-CPU shared protocol contracts between `vectis-cli`, `vectis-supervisor`,
//! `vectis-app` (Worker), and future `vectis-mcp`.
//!
//! This crate intentionally has zero DX12 or OS-GPU dependencies so tools and CPU
//! tests can build and run independently.

pub mod history;
pub use history::*;
pub mod lighting;
pub use lighting::*;
pub mod m1;
pub use m1::*;
pub mod physics;
pub use physics::*;
mod weather;
pub use weather::{CloudTransition, Weather};

use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub fn validate_debug_flags(
    enable_debug_layer: bool,
    enable_gbv: bool,
) -> Result<(), ProtocolError> {
    if enable_gbv && !enable_debug_layer {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "GPU-based validation requires the Debug Layer (--gbv conflicts with --no-debug-layer)",
        ));
    }
    Ok(())
}

/// Stable engine error codes shared across CLI, Supervisor, Worker, and MCP.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum ErrorCode {
    InvalidArgument,
    DxcNotFound,
    ShaderCompileFailed,
    AdapterNotFound,
    UnsupportedDevice,
    Dx12Error,
    DeviceRemoved,
    IoError,
    WorkerSpawnFailed,
    WorkerTimeout,
    Cancelled,
    WorkerExited,
    SnapshotExpired,
    RenderStateExpired,
    WorldValidationFailed,
    BakeFailed,
    SourceStale,
    VerificationFailed,
    PhysicsBackendUnavailable,
    InvalidPhysicsParams,
    PhysicsChunkStalled,
    InternalError,
}

impl fmt::Display for ErrorCode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Self::InvalidArgument => "INVALID_ARGUMENT",
            Self::DxcNotFound => "DXC_NOT_FOUND",
            Self::ShaderCompileFailed => "SHADER_COMPILE_FAILED",
            Self::AdapterNotFound => "ADAPTER_NOT_FOUND",
            Self::UnsupportedDevice => "UNSUPPORTED_DEVICE",
            Self::Dx12Error => "DX12_ERROR",
            Self::DeviceRemoved => "DEVICE_REMOVED",
            Self::IoError => "IO_ERROR",
            Self::WorkerSpawnFailed => "WORKER_SPAWN_FAILED",
            Self::WorkerTimeout => "WORKER_TIMEOUT",
            Self::Cancelled => "CANCELLED",
            Self::WorkerExited => "WORKER_EXITED",
            Self::SnapshotExpired => "SNAPSHOT_EXPIRED",
            Self::RenderStateExpired => "RENDER_STATE_EXPIRED",
            Self::WorldValidationFailed => "WORLD_VALIDATION_FAILED",
            Self::BakeFailed => "BAKE_FAILED",
            Self::SourceStale => "SOURCE_STALE",
            Self::VerificationFailed => "VERIFICATION_FAILED",
            Self::PhysicsBackendUnavailable => "PHYSICS_BACKEND_UNAVAILABLE",
            Self::InvalidPhysicsParams => "INVALID_PHYSICS_PARAMS",
            Self::PhysicsChunkStalled => "PHYSICS_CHUNK_STALLED",
            Self::InternalError => "INTERNAL_ERROR",
        };
        f.write_str(s)
    }
}

/// Structured protocol error returned across process boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Error)]
#[error("[{code}] {message}")]
pub struct ProtocolError {
    pub code: ErrorCode,
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub details: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dred: Option<Box<DredReport>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub physics_diagnostic: Option<Box<PhysicsDiagnostic>>,
}

impl ProtocolError {
    pub fn new(code: ErrorCode, message: impl Into<String>) -> Self {
        Self {
            code,
            message: message.into(),
            details: None,
            dred: None,
            physics_diagnostic: None,
        }
    }

    pub fn with_details(mut self, details: impl Into<String>) -> Self {
        self.details = Some(details.into());
        self
    }

    pub fn with_dred(mut self, dred: DredReport) -> Self {
        self.dred = Some(Box::new(dred));
        self
    }

    pub fn with_physics_diagnostic(mut self, diagnostic: PhysicsDiagnostic) -> Self {
        self.physics_diagnostic = Some(Box::new(diagnostic));
        self
    }
}

/// Adapter Locally Unique Identifier formatted as `<high_hex>:<low_hex>` (e.g. `00000000:00012a34`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AdapterLuid {
    pub high: i32,
    pub low: u32,
}

impl AdapterLuid {
    pub const fn new(high: i32, low: u32) -> Self {
        Self { high, low }
    }
}

impl fmt::Display for AdapterLuid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:08x}:{:08x}", self.high as u32, self.low)
    }
}

impl FromStr for AdapterLuid {
    type Err = ProtocolError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        let (high_str, low_str) = trimmed.split_once(':').ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("invalid adapter LUID '{trimmed}', expected '<high_hex>:<low_hex>'"),
            )
        })?;
        let high_hex = high_str.strip_prefix("0x").unwrap_or(high_str);
        let low_hex = low_str.strip_prefix("0x").unwrap_or(low_str);

        let high_u32 = u32::from_str_radix(high_hex, 16).map_err(|_| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("invalid LUID high part '{high_str}'"),
            )
        })?;
        let low = u32::from_str_radix(low_hex, 16).map_err(|_| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("invalid LUID low part '{low_str}'"),
            )
        })?;

        Ok(Self {
            high: high_u32 as i32,
            low,
        })
    }
}

/// Explicit adapter selection policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum AdapterSelection {
    /// Prefer high-performance hardware adapter via DXGI `DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE`.
    #[default]
    HighPerformance,
    /// Select the exact adapter matching this LUID (re-enumerated per boot).
    Luid { luid: AdapterLuid },
    /// Explicitly select the Windows Advanced Rasterization Platform (WARP) software adapter.
    Warp,
}

/// Probe results for DX12 capabilities required by Vectis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceCapabilities {
    pub device_created: bool,
    pub highest_shader_model: String,
    pub supports_sm_6_6: bool,
    pub resource_binding_tier: u32,
    pub supports_binding_tier_3: bool,
    pub supports_bindless_root_signature: bool,
    pub supports_bindless_compute_probe: bool,
    #[serde(default)]
    pub supports_mesh_shaders: bool,
    #[serde(default)]
    pub supports_dxr_1_1: bool,
    pub probe_error: Option<String>,
}

/// Metadata describing an enumerated DXGI adapter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdapterInfo {
    pub enumeration_index: u32,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub subsys_id: u32,
    pub revision: u32,
    pub luid: AdapterLuid,
    pub dedicated_video_memory: u64,
    pub dedicated_system_memory: u64,
    pub shared_system_memory: u64,
    pub is_software: bool,
    pub is_warp_entry: bool,
    pub driver_version: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capabilities: Option<DeviceCapabilities>,
}

/// Discovered `dxc.exe` shader compiler metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DxcToolInfo {
    pub path: PathBuf,
    pub version_line: String,
    pub sdk_version: Option<String>,
}

/// Structured DRED crash diagnostics separating observed clues from confirmed root causes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DredReport {
    pub device_removed_reason_hex: String,
    pub confirmed_cause: Option<String>,
    pub suspected_pass: Option<String>,
    pub recent_completed_ops: Vec<String>,
    pub page_fault_va_hex: Option<String>,
    pub clues: Vec<String>,
}

/// RGBA8 pixel value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Rgba8 {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba8 {
    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self { r, g, b, a }
    }
}

/// Named pixel sample point for deterministic offscreen verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelProbeResult {
    pub label: String,
    pub x: u32,
    pub y: u32,
    pub actual: Rgba8,
    pub expected: Rgba8,
    pub matched: bool,
}

/// Parameters for M0 offscreen triangle verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderTriangleRequest {
    pub adapter: AdapterSelection,
    pub width: u32,
    pub height: u32,
    pub output_png: Option<PathBuf>,
    pub shader_dir: Option<PathBuf>,
    pub enable_debug_layer: bool,
    pub enable_gbv: bool,
}

impl Default for RenderTriangleRequest {
    fn default() -> Self {
        Self {
            adapter: AdapterSelection::HighPerformance,
            width: 512,
            height: 512,
            output_png: None,
            shader_dir: None,
            enable_debug_layer: true,
            enable_gbv: false,
        }
    }
}

/// Verification report returned from M0 offscreen triangle render.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderTriangleReport {
    pub run_id: String,
    pub adapter: AdapterInfo,
    pub dxc: DxcToolInfo,
    pub width: u32,
    pub height: u32,
    pub output_png: Option<PathBuf>,
    pub bindless_compute_magic_hex: String,
    pub pixel_probes: Vec<PixelProbeResult>,
    pub debug_layer_messages: Vec<String>,
    pub all_checks_passed: bool,
}

/// One world-space camera sample per fixed 60 Hz tick.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StreamConfig {
    pub mode: RunMode,
    pub seed: u64,
    pub track: Vec<[f64; 3]>,
    pub radius: u32,
    pub max_chunks: usize,
    pub cpu_budget: u64,
    #[serde(default)]
    pub gpu_budget: u64,
    pub timeout_ms: u64,
}

/// Requests sent from `vectis-supervisor` to an isolated `vectis-worker` process.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerRequest {
    Ping {
        run_id: String,
    },
    ListAdapters {
        run_id: String,
        probe_capabilities: bool,
        enable_debug_layer: bool,
    },
    RenderTriangle {
        run_id: String,
        request: RenderTriangleRequest,
    },
    SessionRun {
        run_id: String,
        request: Box<SessionRunRequest>,
    },
    Build {
        run_id: String,
        request: WorldBuildRequest,
    },
    CameraCapture {
        run_id: String,
        request: Box<CameraCaptureRequest>,
    },
    SessionJob {
        run_id: String,
        input: Box<ReplayInput>,
        replay_log: Option<PathBuf>,
    },
    StreamRun {
        run_id: String,
        request: Box<SessionRunRequest>,
        config: Box<StreamConfig>,
        replay_log: Option<PathBuf>,
    },
    /// Deterministic testing hook: signals readiness by writing `ready_file`, then
    /// writes an incomplete staging artifact and sleeps so a supervisor test can
    /// forcibly terminate the worker and verify `WORKER_EXITED` + recovery.
    HoldForKill {
        run_id: String,
        ready_file: PathBuf,
        staging_artifact: Option<PathBuf>,
        duration_ms: u64,
    },
}

impl WorkerRequest {
    pub fn run_id(&self) -> &str {
        match self {
            Self::Ping { run_id }
            | Self::ListAdapters { run_id, .. }
            | Self::RenderTriangle { run_id, .. }
            | Self::SessionRun { run_id, .. }
            | Self::Build { run_id, .. }
            | Self::CameraCapture { run_id, .. }
            | Self::SessionJob { run_id, .. }
            | Self::StreamRun { run_id, .. }
            | Self::HoldForKill { run_id, .. } => run_id,
        }
    }
}

/// Structured response payload produced by `vectis-worker`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum WorkerPayload {
    Pong {
        worker_pid: u32,
        version: String,
    },
    Adapters {
        dxc: Option<DxcToolInfo>,
        adapters: Vec<AdapterInfo>,
    },
    RenderTriangle {
        report: Box<RenderTriangleReport>,
    },
    SessionRun {
        report: Box<SessionRunReport>,
    },
    Build {
        report: Box<WorldBuildReport>,
    },
    CameraCapture {
        report: Box<CaptureReport>,
    },
    HoldCompleted {
        worker_pid: u32,
    },
}

/// Envelope returned by `vectis-worker` to `vectis-supervisor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkerResponse {
    pub run_id: String,
    pub ok: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub payload: Option<WorkerPayload>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ProtocolError>,
}

impl WorkerResponse {
    pub fn success(run_id: impl Into<String>, payload: WorkerPayload) -> Self {
        Self {
            run_id: run_id.into(),
            ok: true,
            payload: Some(payload),
            error: None,
        }
    }

    pub fn failure(run_id: impl Into<String>, error: ProtocolError) -> Self {
        Self {
            run_id: run_id.into(),
            ok: false,
            payload: None,
            error: Some(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapter_luid_roundtrip() {
        let luid = AdapterLuid::new(0x0000_0000, 0x0001_ab23);
        let formatted = luid.to_string();
        assert_eq!(formatted, "00000000:0001ab23");
        let parsed = AdapterLuid::from_str(&formatted).expect("parse valid LUID");
        assert_eq!(parsed, luid);
    }

    #[test]
    fn adapter_luid_negative_high_roundtrip() {
        let luid = AdapterLuid::new(-1, 0xdead_beef);
        let formatted = luid.to_string();
        assert_eq!(formatted, "ffffffff:deadbeef");
        let parsed = AdapterLuid::from_str(&formatted).expect("parse negative high LUID");
        assert_eq!(parsed, luid);
    }

    #[test]
    fn adapter_luid_invalid_rejected() {
        let err = AdapterLuid::from_str("not_a_luid").unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidArgument);
    }

    #[test]
    fn worker_request_and_response_json_roundtrip() {
        let req = WorkerRequest::RenderTriangle {
            run_id: "run-001".to_string(),
            request: RenderTriangleRequest {
                adapter: AdapterSelection::Warp,
                width: 256,
                height: 256,
                output_png: Some(PathBuf::from("out/tri.png")),
                shader_dir: None,
                enable_debug_layer: true,
                enable_gbv: false,
            },
        };
        let encoded = serde_json::to_string(&req).expect("serialize request");
        let decoded: WorkerRequest = serde_json::from_str(&encoded).expect("deserialize request");
        assert_eq!(decoded, req);

        let resp = WorkerResponse::failure(
            "run-001",
            ProtocolError::new(ErrorCode::WorkerExited, "worker terminated unexpectedly"),
        );
        let resp_json = serde_json::to_string(&resp).expect("serialize response");
        let resp_decoded: WorkerResponse =
            serde_json::from_str(&resp_json).expect("deserialize response");
        assert_eq!(resp_decoded, resp);
        assert_eq!(resp_decoded.error.unwrap().code, ErrorCode::WorkerExited);
    }
}
