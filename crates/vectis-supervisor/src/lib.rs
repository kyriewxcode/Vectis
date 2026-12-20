//! Isolated Worker process supervisor shared by `vectis-cli` and `vectis-mcp`.
//!
//! Responsibilities:
//! - Launch an isolated `vectis-worker` child process per run
//! - Capture child logs separately so caller stdout remains clean
//! - Enforce execution timeout and forced termination handling
//! - Detect unexpected exits / crashes and return `ErrorCode::WorkerExited`
//! - Never expose unpublished/incomplete outputs when a worker crashes
//! - Remain healthy after a worker kill so subsequent runs succeed immediately

#[cfg(windows)]
mod job;
pub mod publication;
pub mod snapshot;
pub mod tools;
pub use snapshot::{inspect_snapshot, load_snapshot, pick_snapshot, query_snapshot_spatial};

/// Optional per-run sidecar file carrying recorded 60 Hz vehicle driving input segments.
pub const PHYSICS_INPUT_TRACK_FILE: &str = "physics_input_track.json";
/// Optional frozen snapshot artifact carrying per-vehicle 4-wheel runtime telemetry.
pub const VEHICLE_TELEMETRY_FILE: &str = "vehicle-telemetry.json";

use std::env;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use vectis_protocol::{ErrorCode, ProtocolError, WorkerPayload, WorkerRequest, WorkerResponse};

static RUN_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Execution options for a supervised worker run.
#[derive(Debug, Clone)]
pub struct RunOptions {
    pub timeout: Duration,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            timeout: Duration::from_secs(60),
        }
    }
}

/// Created exclusively for one run. Also cleans up failed setup paths.
struct RunDirectory(PathBuf);
impl Drop for RunDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Handle to a live supervised worker child process (used for async cancellation / kill tests).
pub struct ActiveWorker {
    run_id: String,
    child: Child,
    #[cfg(windows)]
    job: Option<std::os::windows::io::OwnedHandle>,
    run_dir: RunDirectory,
    response_path: PathBuf,
    stderr_log_path: PathBuf,
    cleanup_staging: Option<PathBuf>,
}

impl ActiveWorker {
    pub fn pid(&self) -> u32 {
        self.child.id()
    }

    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    /// Forcibly kill the worker process.
    pub fn kill(&mut self) -> Result<(), ProtocolError> {
        self.child.kill().map_err(|e| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!("failed to kill worker pid {}: {e}", self.child.id()),
            )
        })
    }

    /// Wait for the worker process to terminate (up to `timeout`) and collect its atomic response.
    pub fn wait_with_timeout(self, timeout: Duration) -> Result<WorkerPayload, ProtocolError> {
        self.wait_cancellable(timeout, &AtomicBool::new(false))
    }
    pub fn wait_cancellable(
        mut self,
        timeout: Duration,
        cancelled: &AtomicBool,
    ) -> Result<WorkerPayload, ProtocolError> {
        let mut committing = None;
        let start = Instant::now();
        let exit_status = loop {
            match self.child.try_wait() {
                Ok(Some(status)) => break status,
                Ok(None) => {
                    let cancel = cancelled.load(Ordering::Acquire);
                    if (cancel || start.elapsed() >= timeout) && committing.is_none() {
                        match publication::claim(&self.run_dir.0) {
                            Ok(true) => {
                                let _ = self.child.kill();
                                let _ = self.child.wait();
                                let reason = if cancel {
                                    ErrorCode::Cancelled
                                } else {
                                    ErrorCode::WorkerTimeout
                                };
                                let why = if cancel {
                                    "cancelled".into()
                                } else {
                                    format!("timed out after {} ms", timeout.as_millis())
                                };
                                return Err(ProtocolError::new(
                                    reason,
                                    format!("worker '{}' {why} before publication", self.run_id),
                                )
                                .with_details(read_log_tail(&self.stderr_log_path)));
                            }
                            Ok(false) => committing = Some(Instant::now()),
                            Err(e) => {
                                return Err(ProtocolError::new(ErrorCode::IoError, e.to_string()))
                            }
                        }
                    }
                    // Once publication wins we wait for the real atomic worker response.
                    // A crashed or stalled publisher cannot masquerade as success.
                    if committing.is_some_and(|t| t.elapsed() > Duration::from_secs(30)) {
                        return Err(ProtocolError::new(
                            ErrorCode::WorkerTimeout,
                            format!("{} stopped responding during publication", self.run_id),
                        ));
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) => {
                    return Err(ProtocolError::new(
                        ErrorCode::InternalError,
                        format!("failed to poll worker '{}': {e}", self.run_id),
                    ));
                }
            }
        };

        let stderr_tail = read_log_tail(&self.stderr_log_path);

        // Only a published atomic response file counts as valid output.
        if !self.response_path.is_file() {
            return Err(ProtocolError::new(
                ErrorCode::WorkerExited,
                format!(
                    "worker '{}' exited unexpectedly ({exit_status}) before publishing a response",
                    self.run_id
                ),
            )
            .with_details(stderr_tail));
        }

        let raw = fs::read_to_string(&self.response_path).map_err(|e| {
            ProtocolError::new(
                ErrorCode::IoError,
                format!("failed to read worker response: {e}"),
            )
        })?;

        let resp: WorkerResponse = serde_json::from_str(&raw).map_err(|e| {
            ProtocolError::new(
                ErrorCode::WorkerExited,
                format!("worker '{}' wrote invalid response JSON: {e}", self.run_id),
            )
            .with_details(stderr_tail.clone())
        })?;

        if resp.run_id != self.run_id {
            return Err(ProtocolError::new(
                ErrorCode::WorkerExited,
                "response run_id mismatch",
            ));
        }
        if resp.ok {
            resp.payload.ok_or_else(|| {
                ProtocolError::new(
                    ErrorCode::InternalError,
                    format!("worker '{}' succeeded without payload", self.run_id),
                )
            })
        } else {
            Err(resp.error.unwrap_or_else(|| {
                ProtocolError::new(
                    ErrorCode::WorkerExited,
                    format!("worker '{}' failed with status {exit_status}", self.run_id),
                )
                .with_details(stderr_tail)
            }))
        }
    }

    fn discard_unpublished_artifacts(&self) {
        if let Some(ref staging) = self.cleanup_staging {
            if staging.is_dir() {
                let _ = fs::remove_dir_all(staging);
            } else {
                let _ = fs::remove_file(staging);
            }
        }
    }
}

impl Drop for ActiveWorker {
    fn drop(&mut self) {
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        #[cfg(windows)]
        drop(self.job.take());
        self.discard_unpublished_artifacts();
    }
}

fn read_log_tail(path: &Path) -> String {
    let log = fs::read_to_string(path).unwrap_or_default();
    let text = log.trim();
    let start = text.ceil_char_boundary(text.len().saturating_sub(2048));
    text[start..].to_owned()
}

/// Long-lived supervisor capable of running sequential isolated `vectis-worker` jobs
/// and recovering cleanly after worker crashes or forced terminations.
#[derive(Debug, Clone)]
pub struct Supervisor {
    worker_exe: PathBuf,
    work_root: PathBuf,
}

impl Supervisor {
    pub fn new(worker_exe: PathBuf) -> Result<Self, ProtocolError> {
        if !worker_exe.is_file() {
            return Err(ProtocolError::new(
                ErrorCode::WorkerSpawnFailed,
                format!(
                    "vectis-worker executable not found at {}",
                    worker_exe.display()
                ),
            ));
        }
        let work_root = env::temp_dir().join("vectis-supervisor");
        fs::create_dir_all(&work_root).map_err(|e| {
            ProtocolError::new(
                ErrorCode::IoError,
                format!("failed to create supervisor work root: {e}"),
            )
        })?;
        Ok(Self {
            worker_exe,
            work_root,
        })
    }

    /// Locate `vectis-worker.exe` next to the current binary or via `VECTIS_WORKER_EXE`.
    pub fn discover() -> Result<Self, ProtocolError> {
        if let Ok(explicit) = env::var("VECTIS_WORKER_EXE") {
            return Self::new(PathBuf::from(explicit));
        }

        let exe_name = if cfg!(windows) {
            "vectis-worker.exe"
        } else {
            "vectis-worker"
        };

        if let Ok(current) = env::current_exe() {
            if let Some(dir) = current.parent() {
                let sibling = dir.join(exe_name);
                if sibling.is_file() {
                    return Self::new(sibling);
                }
                // Cargo integration tests place test binaries under `target/<profile>/deps/`.
                if let Some(parent_dir) = dir.parent() {
                    let parent_sibling = parent_dir.join(exe_name);
                    if parent_sibling.is_file() {
                        return Self::new(parent_sibling);
                    }
                }
            }
        }

        Err(ProtocolError::new(
            ErrorCode::WorkerSpawnFailed,
            format!(
                "could not locate {exe_name} adjacent to current executable; build `vectis-app` first or set VECTIS_WORKER_EXE"
            ),
        ))
    }

    pub fn worker_exe(&self) -> &Path {
        &self.worker_exe
    }

    /// Generate a fresh unique `run_id`.
    pub fn next_run_id(&self, prefix: &str) -> String {
        let seq = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
        let clock = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        format!("{prefix}-{clock:x}-{}-{seq}", std::process::id())
    }

    /// Spawn an isolated worker process for `request` without blocking on completion.
    pub fn spawn(&self, request: &WorkerRequest) -> Result<ActiveWorker, ProtocolError> {
        self.spawn_with_sidecar(request, &[])
    }

    /// Spawn an isolated worker process for `request`, writing optional sidecar files inside the
    /// per-run job directory alongside `request.json` before starting the child.
    pub fn spawn_with_sidecar(
        &self,
        request: &WorkerRequest,
        sidecars: &[(&str, &[u8])],
    ) -> Result<ActiveWorker, ProtocolError> {
        let run_id = request.run_id().to_string();
        vectis_protocol::validate_id(&run_id)?;
        let base = match request {
            WorkerRequest::SessionRun { request, .. }
            | WorkerRequest::StreamRun { request, .. } => Some(request.snapshot_root.clone()),
            WorkerRequest::SessionJob { input, .. } => Some(input.session.snapshot_root.clone()),
            WorkerRequest::CameraCapture { request, .. } => {
                vectis_protocol::validate_id(&request.snapshot_id)?;
                match request.action {
                    vectis_protocol::CaptureAction::Capture => Some(
                        request
                            .snapshot_root
                            .join(&request.snapshot_id)
                            .join("captures"),
                    ),
                    vectis_protocol::CaptureAction::Replay => Some(request.snapshot_root.clone()),
                    _ => None,
                }
            }
            WorkerRequest::Build { request, .. } => Some(request.build_dir.clone()),
            _ => None,
        };
        let seq = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
        let run_dir = self.work_root.join(format!(
            "run_{}_{}_{}_{seq}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos(),
            std::process::id(),
            sanitize_id(&run_id)
        ));
        fs::create_dir(&run_dir).map_err(|e| {
            ProtocolError::new(
                ErrorCode::IoError,
                format!("failed to create run directory {}: {e}", run_dir.display()),
            )
        })?;

        let directory = RunDirectory(run_dir.clone());
        let request_path = run_dir.join("request.json");
        let response_path = run_dir.join("response.json");
        let stdout_log_path = run_dir.join("worker_stdout.log");
        let stderr_log_path = run_dir.join("worker_stderr.log");

        let req_bytes = serde_json::to_vec_pretty(request).map_err(|e| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!("serialize WorkerRequest failed: {e}"),
            )
        })?;
        fs::write(&request_path, req_bytes).map_err(|e| {
            ProtocolError::new(
                ErrorCode::IoError,
                format!("write worker request file failed: {e}"),
            )
        })?;
        for (file_name, bytes) in sidecars {
            fs::write(run_dir.join(file_name), bytes).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::IoError,
                    format!("write worker sidecar '{file_name}' failed: {e}"),
                )
            })?;
        }

        let stdout_file = File::create(&stdout_log_path).map_err(|e| {
            ProtocolError::new(ErrorCode::IoError, format!("create stdout log failed: {e}"))
        })?;
        let stderr_file = File::create(&stderr_log_path).map_err(|e| {
            ProtocolError::new(ErrorCode::IoError, format!("create stderr log failed: {e}"))
        })?;

        let mut cmd = Command::new(&self.worker_exe);
        cmd.env(publication::JOB_DIR, &run_dir)
            .env_remove(publication::BUILD_DIR);
        if let WorkerRequest::Build { request, .. } = request {
            cmd.env(
                publication::BUILD_DIR,
                request.build_dir.join(format!(
                    ".{}.baking",
                    run_dir.file_name().unwrap().to_string_lossy()
                )),
            );
        }
        cmd.stdin(Stdio::null()).env_remove(publication::START_GATE);
        #[cfg(windows)]
        cmd.stdin(Stdio::piped())
            .env(publication::START_GATE, "1")
            .env("TEMP", &run_dir)
            .env("TMP", &run_dir);
        let child = cmd
            .arg("--request")
            .arg(&request_path)
            .arg("--response")
            .arg(&response_path)
            .stdout(Stdio::from(stdout_file))
            .stderr(Stdio::from(stderr_file))
            .spawn()
            .map_err(|e| {
                ProtocolError::new(
                    ErrorCode::WorkerSpawnFailed,
                    format!("failed to spawn {}: {e}", self.worker_exe.display()),
                )
            })?;

        let cleanup_staging = match request {
            WorkerRequest::HoldForKill {
                staging_artifact, ..
            } => staging_artifact.clone(),
            WorkerRequest::Build { request, .. } => Some(request.build_dir.join(format!(
                ".{}.baking",
                run_dir.file_name().unwrap().to_string_lossy()
            ))),
            _ => base.map(|root| publication::stage_path(&root, &run_id, child.id())),
        };

        let active = ActiveWorker {
            run_id,
            child,
            #[cfg(windows)]
            job: None,
            run_dir: directory,
            response_path,
            stderr_log_path,
            cleanup_staging,
        };
        #[cfg(windows)]
        let active = {
            let mut a = active;
            a.job = Some(job::attach(&mut a.child)?);
            a
        };
        Ok(active)
    }

    /// Execute a request end-to-end inside a fresh isolated worker process.
    pub fn execute(
        &self,
        request: &WorkerRequest,
        options: &RunOptions,
    ) -> Result<WorkerPayload, ProtocolError> {
        let worker = self.spawn(request)?;
        worker.wait_with_timeout(options.timeout)
    }

    /// Execute the deterministic M0 kill-and-recover acceptance check:
    /// 1. Launch worker in `HoldForKill` mode with an unpublished staging artifact
    /// 2. Wait for readiness, forcibly kill the worker process
    /// 3. Verify supervisor returns `WORKER_EXITED` and hides the incomplete staging artifact
    /// 4. Reuse the exact same `Supervisor` to run a fresh `Ping` and verify recovery
    pub fn verify_kill_and_recovery(&self) -> Result<(u32, u32), ProtocolError> {
        let kill_run_id = self.next_run_id("m0-kill");
        let probe_dir = self
            .work_root
            .join(format!("kill_probe_{}", sanitize_id(&kill_run_id)));
        fs::create_dir_all(&probe_dir).map_err(|e| {
            ProtocolError::new(ErrorCode::IoError, format!("create kill probe dir: {e}"))
        })?;

        let ready_file = probe_dir.join("ready.pid");
        let staging_artifact = probe_dir.join("unpublished_snapshot.tmp");

        let hold_req = WorkerRequest::HoldForKill {
            run_id: kill_run_id,
            ready_file: ready_file.clone(),
            staging_artifact: Some(staging_artifact.clone()),
            duration_ms: 15_000,
        };

        let mut active = self.spawn(&hold_req)?;
        let killed_pid = active.pid();

        // Wait until the worker signals readiness (up to 5 seconds).
        let wait_start = Instant::now();
        while !ready_file.is_file() {
            if wait_start.elapsed() > Duration::from_secs(5) {
                let _ = active.kill();
                let _ = fs::remove_dir_all(&probe_dir);
                return Err(ProtocolError::new(
                    ErrorCode::WorkerTimeout,
                    "worker did not signal readiness during kill-recovery verification",
                ));
            }
            thread::sleep(Duration::from_millis(10));
        }

        // Forcibly kill the worker before it can publish a response.
        active.kill()?;
        let kill_result = active.wait_with_timeout(Duration::from_secs(5));

        let staging_exists = staging_artifact.exists();
        let _ = fs::remove_dir_all(&probe_dir);

        match kill_result {
            Err(err) if err.code == ErrorCode::WorkerExited => {}
            other => {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!("expected WORKER_EXITED after forced kill, got: {other:?}"),
                ));
            }
        }

        if staging_exists {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                "incomplete staging artifact remained visible after worker kill",
            ));
        }

        // Immediately start the next run through the same supervisor instance.
        let recovery_req = WorkerRequest::Ping {
            run_id: self.next_run_id("m0-recover"),
        };
        let payload = self.execute(&recovery_req, &RunOptions::default())?;
        let recovered_pid = match payload {
            WorkerPayload::Pong { worker_pid, .. } => worker_pid,
            other => {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!("expected Pong on recovery run, got: {other:?}"),
                ));
            }
        };

        if recovered_pid == killed_pid {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                "recovery run reported identical PID as killed worker",
            ));
        }

        Ok((killed_pid, recovered_pid))
    }
}

fn sanitize_id(id: &str) -> String {
    id.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

#[cfg(test)]
#[test]
fn m5_diagnostics_utf8() {
    let path = env::temp_dir().join(format!("vectis-utf8-{}.log", std::process::id()));
    for (source, expected) in [
        ("中".repeat(683), "中".repeat(682)),
        (format!("🏙{}", "x".repeat(2047)), "x".repeat(2047)),
        (
            format!("{}\r\n", "界".repeat(682) + "ok"),
            "界".repeat(682) + "ok",
        ),
        ("a".repeat(4096), "a".repeat(2048)),
        (" \n".to_owned(), String::new()),
    ] {
        fs::write(&path, &source).unwrap();
        let tail = read_log_tail(&path);
        assert_eq!(tail, expected);
        assert!(tail.len() <= 2048 && source.trim().ends_with(&tail));
    }
    fs::remove_file(&path).unwrap();
    assert!(read_log_tail(&path).is_empty());
}
