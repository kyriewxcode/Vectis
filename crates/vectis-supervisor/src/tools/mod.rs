//! Shared typed dispatch for the CLI JSON subcommands and stdio MCP tools.
mod queries;
mod schema;
use super::{pick_snapshot, Supervisor, PHYSICS_INPUT_TRACK_FILE, VEHICLE_TELEMETRY_FILE};
pub use schema::list_tools;
use serde::{de::DeserializeOwned, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use vectis_protocol::{
    validate_debug_flags, validate_v04_views, validate_views, CameraCaptureRequest, ErrorCode,
    ProtocolError, ReplayInput, RunMode, SessionRunRequest, StreamConfig, WorkerPayload,
    WorkerRequest,
};

type Result<T> = std::result::Result<T, ProtocolError>;
fn invalid(why: impl Into<String>) -> ProtocolError {
    ProtocolError::new(ErrorCode::InvalidArgument, why)
}
fn decode<T: DeserializeOwned>(v: Value) -> Result<T> {
    serde_json::from_value(v).map_err(|e| invalid(e.to_string()))
}
fn encode<T: Serialize>(v: T) -> Result<Value> {
    // Preserve Serde's f32 JSON representation (e.g. the camera near plane 0.1)
    // instead of widening each value to its full f64 expansion in a Value.
    serde_json::to_vec(&v)
        .and_then(|bytes| serde_json::from_slice(&bytes))
        .map_err(|e| ProtocolError::new(ErrorCode::InternalError, e.to_string()))
}
fn take_path(args: &mut Value, key: &str) -> Option<PathBuf> {
    args.as_object_mut()?
        .remove(key)?
        .as_str()
        .map(PathBuf::from)
}
fn take_u64(args: &mut Value, key: &str) -> Option<u64> {
    args.as_object_mut()?.remove(key)?.as_u64()
}
fn default_field(args: &mut Value, key: &str, n: u64) {
    args.as_object_mut()
        .unwrap()
        .entry(key)
        .or_insert_with(|| json!(n));
}

fn extract_physics_input_track(args: &mut Value) -> Result<Option<Vec<u8>>> {
    let Some(raw) = args
        .as_object_mut()
        .and_then(|obj| obj.remove("physics_input_track"))
    else {
        return Ok(None);
    };
    let parsed: Value = match raw {
        Value::String(path) => {
            let bytes = fs::read(&path).map_err(|e| {
                ProtocolError::invalid_physics_params(
                    None,
                    "physics_input_track",
                    format!("failed to read driving input track '{path}': {e}"),
                )
            })?;
            serde_json::from_slice(&bytes).map_err(|e| {
                ProtocolError::invalid_physics_params(
                    None,
                    "physics_input_track",
                    format!("invalid driving input track JSON '{path}': {e}"),
                )
            })?
        }
        other @ Value::Object(_) => other,
        _ => {
            return Err(ProtocolError::invalid_physics_params(
                None,
                "physics_input_track",
                "physics_input_track must be a JSON file path or track object",
            ))
        }
    };
    if parsed["vehicle_entity_id"]
        .as_str()
        .is_none_or(|s| s.trim().is_empty())
    {
        return Err(ProtocolError::invalid_physics_params(
            None,
            "physics_input_track.vehicle_entity_id",
            "driving input track requires non-empty `vehicle_entity_id`",
        ));
    }
    if !parsed["segments"].is_array() {
        return Err(ProtocolError::invalid_physics_params(
            None,
            "physics_input_track.segments",
            "driving input track requires a `segments` array",
        ));
    }
    let bytes = serde_json::to_vec(&parsed)
        .map_err(|e| ProtocolError::new(ErrorCode::InternalError, e.to_string()))?;
    Ok(Some(bytes))
}

fn session(run_id: String, mut args: Value) -> Result<(WorkerRequest, Option<Vec<u8>>)> {
    let track_sidecar = extract_physics_input_track(&mut args)?;
    let replay_log = take_path(&mut args, "replay_log");
    let retention_secs = take_u64(&mut args, "retention_secs");
    let step = take_u64(&mut args, "capture_tick");
    let requested = args["target_tick"].as_u64();
    if matches!((step,requested),(Some(c),Some(t)) if c>t) {
        return Err(invalid("capture_tick exceeds target_tick"));
    }
    let config = args.as_object_mut().unwrap().remove("stream_config");
    let stream = if let Some(mut c) = config {
        for k in ["seed", "mode"] {
            if !c[k].is_null() && !args[k].is_null() && c[k] != args[k] {
                return Err(invalid(format!("stream_config.{k} conflicts with {k}")));
            }
            if !c[k].is_null() {
                args[k] = c[k].clone();
            }
        }
        c["mode"] = args.get("mode").cloned().unwrap_or_else(|| json!("replay"));
        c["seed"] = args.get("seed").cloned().unwrap_or_else(|| json!(42));
        for (k, v) in [
            ("radius", 1),
            ("max_chunks", 16),
            ("cpu_budget", 524288),
            ("gpu_budget", 0),
            ("timeout_ms", 5000),
        ] {
            default_field(&mut c, k, v);
        }
        let stream: StreamConfig = decode(c)?;
        let length = stream.track.len() as u64;
        let tick = step.or(requested).unwrap_or(length);
        if tick == 0 || tick > length || requested.is_some_and(|n| n > length) {
            return Err(invalid(
                "capture_tick and target_tick must be inside the supplied track (1-based)",
            ));
        }
        if replay_log.is_some() && stream.mode != RunMode::Replay {
            return Err(invalid("replay_log requires replay mode"));
        }
        // Preserve the full input so a longer replay log can be checked before slicing.
        args["target_tick"] = json!(tick);
        Some(stream)
    } else {
        if let Some(t) = step {
            args["target_tick"] = json!(t);
        }
        None
    };
    let session: SessionRunRequest = decode(args)?;
    validate_debug_flags(session.enable_debug_layer, session.enable_gbv)?;
    session.weather.validate()?;
    session.rendering.validate()?;
    session.physics.validate()?;
    validate_views(&session.views)?;
    validate_v04_views(&session.views)?;
    if let Some(q) = &session.spatial_query {
        queries::validate_query(q)?;
    }
    Ok((
        WorkerRequest::SessionJob {
            run_id,
            input: Box::new(ReplayInput {
                session,
                stream,
                retention_secs,
            }),
            replay_log,
        },
        track_sidecar,
    ))
}

/// One ID per operation. Long jobs own an isolated worker and a publication marker.
pub fn call(
    supervisor: &Supervisor,
    run_id: String,
    name: &str,
    mut args: Value,
    cancel: &AtomicBool,
) -> Result<Value> {
    schema::validate(name, &args)?;
    let timeout = if let Some(ms) = take_u64(&mut args, "timeout_ms") {
        Duration::from_millis(ms)
    } else {
        Duration::from_secs(take_u64(&mut args, "timeout_secs").unwrap_or(60))
    };
    if cancel.load(Ordering::Acquire) {
        return Err(ProtocolError::new(
            ErrorCode::Cancelled,
            format!("cancelled {run_id}"),
        ));
    }
    let mut sidecars: Vec<(&str, Vec<u8>)> = Vec::new();
    let req = match name {
        "vectis_world_validate" => {
            return encode(vectis_world::validate_world(Path::new(
                args["world_file"].as_str().unwrap(),
            )))
        }
        "vectis_pick" => return encode(pick_snapshot(&decode(args)?)?),
        "vectis_spatial_query" => return queries::spatial(&args, cancel),
        "vectis_ecs_inspect" => return queries::inspect(args),
        "vectis_build" => WorkerRequest::Build {
            run_id,
            request: decode(args)?,
        },
        "vectis_session_run" => {
            let (req, track) = session(run_id, args)?;
            if let Some(bytes) = track {
                sidecars.push((PHYSICS_INPUT_TRACK_FILE, bytes));
            }
            req
        }
        "vectis_camera_capture" => {
            let request: CameraCaptureRequest = decode(args)?;
            validate_debug_flags(request.enable_debug_layer, request.enable_gbv)?;
            validate_views(&request.views)?;
            validate_v04_views(&request.views)?;
            WorkerRequest::CameraCapture {
                run_id,
                request: Box::new(request),
            }
        }
        _ => return Err(invalid(format!("unknown tool {name}"))),
    };
    let sidecar_refs: Vec<(&str, &[u8])> =
        sidecars.iter().map(|(k, v)| (*k, v.as_slice())).collect();
    let snapshot_root = match &req {
        WorkerRequest::SessionJob { input, .. } => Some(input.session.snapshot_root.clone()),
        _ => None,
    };
    match supervisor
        .spawn_with_sidecar(&req, &sidecar_refs)?
        .wait_cancellable(timeout, cancel)?
    {
        WorkerPayload::Build { report } => encode(report),
        WorkerPayload::SessionRun { report } => {
            let mut out = encode(&report)?;
            if let Some(root) = snapshot_root {
                let telem_path = root
                    .join(&report.snapshot.snapshot_id)
                    .join(VEHICLE_TELEMETRY_FILE);
                if telem_path.is_file() {
                    if let Ok(bytes) = fs::read(&telem_path) {
                        if let Ok(telem) = serde_json::from_slice::<Value>(&bytes) {
                            out["vehicle_telemetry"] = telem;
                        }
                    }
                }
            }
            Ok(out)
        }
        WorkerPayload::CameraCapture { report } => encode(report),
        _ => Err(ProtocolError::new(
            ErrorCode::InternalError,
            "wrong worker result",
        )),
    }
}
