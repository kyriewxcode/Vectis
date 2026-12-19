//! Isolated `vectis-worker` executable managed by `vectis-supervisor`.
//!
//! Reads a JSON `WorkerRequest` from `--request`, executes the operation inside this
//! isolated OS process, and atomically publishes a JSON `WorkerResponse` to `--response`.
//! Logs go strictly to stderr so stdout remains clean.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::Duration;

use clap::Parser;
use vectis_protocol::{ErrorCode, ProtocolError, WorkerPayload, WorkerRequest, WorkerResponse};

#[derive(Debug, Parser)]
#[command(
    name = "vectis-worker",
    version,
    about = "Vectis isolated runtime worker"
)]
struct WorkerArgs {
    /// Path to JSON-encoded WorkerRequest.
    #[arg(long)]
    request: PathBuf,
    /// Path where the atomic JSON-encoded WorkerResponse will be published.
    #[arg(long)]
    response: PathBuf,
}

fn write_atomic_json(path: &Path, response: &WorkerResponse) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create response dir: {e}"))?;
        }
    }
    let bytes =
        serde_json::to_vec_pretty(response).map_err(|e| format!("serialize response: {e}"))?;
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, &bytes).map_err(|e| format!("write temp response: {e}"))?;
    if path.exists() {
        let _ = fs::remove_file(path);
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename response into place: {e}")
    })
}

fn dispatch(req: WorkerRequest) -> WorkerResponse {
    let run_id = req.run_id().to_string();

    match req {
        WorkerRequest::Ping { .. } => WorkerResponse::success(
            run_id,
            WorkerPayload::Pong {
                worker_pid: std::process::id(),
                version: env!("CARGO_PKG_VERSION").to_string(),
            },
        ),
        WorkerRequest::ListAdapters {
            probe_capabilities,
            enable_debug_layer,
            ..
        } => {
            #[cfg(windows)]
            {
                let dxc = vectis_rhi_dx12::discover_dxc().ok();
                match vectis_rhi_dx12::enumerate_adapters(
                    probe_capabilities,
                    dxc.as_ref(),
                    enable_debug_layer,
                ) {
                    Ok(adapters) => {
                        WorkerResponse::success(run_id, WorkerPayload::Adapters { dxc, adapters })
                    }
                    Err(err) => WorkerResponse::failure(run_id, err),
                }
            }
            #[cfg(not(windows))]
            {
                let _ = (probe_capabilities, enable_debug_layer);
                WorkerResponse::failure(
                    run_id,
                    ProtocolError::new(
                        ErrorCode::UnsupportedDevice,
                        "DX12 adapter enumeration requires Windows",
                    ),
                )
            }
        }
        WorkerRequest::RenderTriangle { request, .. } => {
            #[cfg(windows)]
            {
                match vectis_rhi_dx12::render_m0_triangle(&run_id, &request) {
                    Ok(report) => WorkerResponse::success(
                        run_id,
                        WorkerPayload::RenderTriangle {
                            report: Box::new(report),
                        },
                    ),
                    Err(err) => WorkerResponse::failure(run_id, err),
                }
            }
            #[cfg(not(windows))]
            {
                let _ = request;
                WorkerResponse::failure(
                    run_id,
                    ProtocolError::new(
                        ErrorCode::UnsupportedDevice,
                        "DX12 offscreen rendering requires Windows",
                    ),
                )
            }
        }
        WorkerRequest::HoldForKill {
            ready_file,
            staging_artifact,
            duration_ms,
            ..
        } => {
            if let Some(ref staging) = staging_artifact {
                if let Some(parent) = staging.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let _ = fs::write(staging, b"INCOMPLETE_UNPUBLISHED_SNAPSHOT");
            }
            if let Some(parent) = ready_file.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(e) = fs::write(&ready_file, format!("{}", std::process::id())) {
                return WorkerResponse::failure(
                    run_id,
                    ProtocolError::new(ErrorCode::IoError, format!("write ready_file failed: {e}")),
                );
            }
            thread::sleep(Duration::from_millis(duration_ms));
            WorkerResponse::success(
                run_id,
                WorkerPayload::HoldCompleted {
                    worker_pid: std::process::id(),
                },
            )
        }
    }
}

fn main() -> ExitCode {
    let args = WorkerArgs::parse();

    let raw = match fs::read_to_string(&args.request) {
        Ok(s) => s,
        Err(e) => {
            let resp = WorkerResponse::failure(
                "unknown",
                ProtocolError::new(
                    ErrorCode::IoError,
                    format!(
                        "failed to read worker request {}: {e}",
                        args.request.display()
                    ),
                ),
            );
            let _ = write_atomic_json(&args.response, &resp);
            return ExitCode::from(2);
        }
    };

    let req: WorkerRequest = match serde_json::from_str(&raw) {
        Ok(r) => r,
        Err(e) => {
            let resp = WorkerResponse::failure(
                "unknown",
                ProtocolError::new(
                    ErrorCode::InvalidArgument,
                    format!("invalid worker request JSON: {e}"),
                ),
            );
            let _ = write_atomic_json(&args.response, &resp);
            return ExitCode::from(2);
        }
    };

    let resp = dispatch(req);
    let ok = resp.ok;
    if let Err(e) = write_atomic_json(&args.response, &resp) {
        eprintln!("vectis-worker fatal: {e}");
        return ExitCode::from(3);
    }

    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
