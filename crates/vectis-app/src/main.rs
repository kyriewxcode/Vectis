//! Isolated `vectis-worker` executable managed by `vectis-supervisor`.
//!
//! Reads a JSON `WorkerRequest` from `--request`, executes the operation inside this
//! isolated OS process, and atomically publishes a JSON `WorkerResponse` to `--response`.
//! Logs go strictly to stderr so stdout remains clean.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use vectis_math::ChunkCoord;
use vectis_protocol::{
    DiagnosticChannel, ErrorCode, ProtocolError, SessionRunReport, SessionRunRequest,
    SessionTimingsMs, SnapshotEntityRecord, SnapshotManifest, ViewManifest, WorkerPayload,
    WorkerRequest, WorkerResponse,
};
use vectis_spatial::run_spatial_query;
use vectis_world::{compute_logic_hash, load_baked_chunk, load_world_manifest, DeterministicRng};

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

fn execute_session_run(
    run_id: &str,
    req: &SessionRunRequest,
) -> Result<SessionRunReport, ProtocolError> {
    let total_start = Instant::now();
    let mut timings = SessionTimingsMs::default();

    // 1. Load published immutable WorldManifest and requested chunks.
    let load_start = Instant::now();
    let manifest = load_world_manifest(&req.build_dir, req.world_revision.as_deref())?;

    let mut resident_chunks: Vec<ChunkCoord> = match req.load_chunks {
        Some(ref explicit) => {
            let set: BTreeSet<ChunkCoord> = explicit.iter().copied().collect();
            set.into_iter().collect()
        }
        None => manifest.chunks.clone(),
    };
    resident_chunks.sort();
    resident_chunks.dedup();

    // Load static instance tables from resident `.vchunk` files, deduplicating by EntityId.
    let mut entity_map: BTreeMap<String, SnapshotEntityRecord> = BTreeMap::new();
    for &chunk in &resident_chunks {
        if let Some(baked) = load_baked_chunk(&req.build_dir, &manifest, chunk)? {
            for inst in baked.instances {
                entity_map
                    .entry(inst.entity_id.clone())
                    .or_insert_with(|| inst.to_snapshot_record());
            }
            // If cross-chunk external refs point to a primary chunk that is ALSO resident,
            // it is already present; if not resident and backfill is disabled, keep absent.
            if req.allow_backfill {
                for xref in baked.external_refs {
                    if !entity_map.contains_key(&xref.entity_id) {
                        if let Some(primary_baked) =
                            load_baked_chunk(&req.build_dir, &manifest, xref.primary_chunk)?
                        {
                            for inst in primary_baked.instances {
                                if inst.entity_id == xref.entity_id {
                                    entity_map
                                        .insert(inst.entity_id.clone(), inst.to_snapshot_record());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let entities: Vec<SnapshotEntityRecord> = entity_map.into_values().collect();
    timings.load_world_ms = load_start.elapsed().as_millis() as u64;

    // 2. Fixed 60 Hz deterministic simulation stepping from tick 0 to target_tick.
    let sim_start = Instant::now();
    let mut rng = DeterministicRng::from_seed(req.seed);
    for _tick in 0..req.target_tick {
        let _ = rng.next_u64();
    }
    let logic_hash = compute_logic_hash(
        req.target_tick,
        rng.state(),
        manifest.chunk_size,
        manifest.sun_angle_deg,
        &resident_chunks,
        &entities,
    );
    timings.simulate_ms = sim_start.elapsed().as_millis() as u64;

    // 3. Prepare staging directory for atomic immutable snapshot publication.
    let snapshot_id = format!("snap-{run_id}-t{}", req.target_tick);
    let staging_dir = req.snapshot_root.join(format!("{snapshot_id}.staging"));
    let final_dir = req.snapshot_root.join(&snapshot_id);
    if staging_dir.exists() {
        let _ = fs::remove_dir_all(&staging_dir);
    }
    fs::create_dir_all(&staging_dir).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!(
                "create snapshot staging dir {} failed: {e}",
                staging_dir.display()
            ),
        )
    })?;

    // 4. Render requested offscreen views (RGB + lossless R32_UINT entity_id) via DX12 MRT.
    let render_start = Instant::now();
    let mut view_manifests = Vec::new();
    let mut adapter_info = None;
    let mut dxc_info = None;
    let mut debug_layer_messages = Vec::new();

    if !req.views.is_empty() {
        #[cfg(windows)]
        {
            let mut mrt_specs = Vec::with_capacity(req.views.len());
            let mut view_ids = Vec::with_capacity(req.views.len());
            for (idx, v) in req.views.iter().enumerate() {
                let vid = format!("view-{idx:02}-{}", sanitize_name(&v.name));
                let stage_vdir = staging_dir.join("views").join(&vid);
                fs::create_dir_all(&stage_vdir).map_err(|e| {
                    ProtocolError::new(ErrorCode::IoError, format!("create view dir failed: {e}"))
                })?;

                let want_rgb = v.channels.contains(&DiagnosticChannel::Rgb);
                let want_id = v.channels.contains(&DiagnosticChannel::EntityId);

                mrt_specs.push(vectis_rhi_dx12::MrtViewSpec {
                    name: v.name.clone(),
                    width: v.width,
                    height: v.height,
                    camera: v.camera,
                    rgb_png_out: want_rgb.then(|| stage_vdir.join("rgb.png")),
                    entity_id_u32_out: want_id.then(|| stage_vdir.join("entity_id.u32")),
                });
                view_ids.push(vid);
            }

            let scene = vectis_rhi_dx12::MrtRenderScene {
                adapter: &req.adapter,
                enable_debug_layer: req.enable_debug_layer,
                enable_gbv: req.enable_gbv,
                shader_dir: req.shader_dir.as_deref(),
                chunk_size: manifest.chunk_size,
                sun_angle_deg: manifest.sun_angle_deg,
                entities: &entities,
            };

            let batch = vectis_rhi_dx12::render_m1_mrt_views(&scene, &mrt_specs)?;
            adapter_info = Some(batch.adapter);
            dxc_info = Some(batch.dxc);
            debug_layer_messages = batch.debug_layer_messages;

            for ((vreq, vid), vout) in req.views.iter().zip(view_ids).zip(batch.views) {
                let final_vdir = final_dir.join("views").join(&vid);
                let mut channels = BTreeMap::new();
                if vreq.channels.contains(&DiagnosticChannel::Rgb) {
                    channels.insert(DiagnosticChannel::Rgb, final_vdir.join("rgb.png"));
                }
                if vreq.channels.contains(&DiagnosticChannel::EntityId) {
                    channels.insert(
                        DiagnosticChannel::EntityId,
                        final_vdir.join("entity_id.u32"),
                    );
                }

                view_manifests.push(ViewManifest {
                    view_id: vid,
                    name: vout.name,
                    snapshot_id: snapshot_id.clone(),
                    width: vout.width,
                    height: vout.height,
                    camera: vreq.camera,
                    channels,
                    short_id_to_entity: vout
                        .short_id_to_entity
                        .into_iter()
                        .map(|(k, v)| (k.to_string(), v))
                        .collect(),
                });
            }
        }
        #[cfg(not(windows))]
        {
            return Err(ProtocolError::new(
                ErrorCode::UnsupportedDevice,
                "DX12 offscreen view rendering requires Windows",
            ));
        }
    }
    timings.render_readback_ms = render_start.elapsed().as_millis() as u64;

    // 5. Optional kill-before-publish hook for exception testing.
    if let Some(ref ready_file) = req.hold_before_publish_ready_file {
        if let Some(parent) = ready_file.parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(ready_file, format!("{}:{snapshot_id}", std::process::id())).map_err(|e| {
            ProtocolError::new(ErrorCode::IoError, format!("write ready file failed: {e}"))
        })?;
        thread::sleep(Duration::from_millis(req.hold_before_publish_ms.max(100)));
    }

    // 6. Assemble frozen SnapshotManifest and optional inline spatial query.
    let mut snapshot = SnapshotManifest {
        snapshot_id: snapshot_id.clone(),
        world_revision: manifest.world_revision.clone(),
        run_id: run_id.to_string(),
        mode: req.mode,
        seed: req.seed,
        tick: req.target_tick,
        logic_hash,
        build_dir: req.build_dir.clone(),
        chunk_size: manifest.chunk_size,
        all_world_chunks: manifest.chunks.clone(),
        resident_chunks,
        sun_angle_deg: manifest.sun_angle_deg,
        entities,
        views: view_manifests,
        adapter: adapter_info,
        dxc: dxc_info,
        debug_layer_messages,
        timings_ms: timings.clone(),
    };

    let query_start = Instant::now();
    let spatial_result = if let Some(ref sq) = req.spatial_query {
        Some(run_spatial_query(&snapshot, sq)?)
    } else {
        None
    };
    timings.spatial_query_ms = query_start.elapsed().as_millis() as u64;

    // 7. Atomically publish immutable snapshot directory (`staging -> final`).
    let pub_start = Instant::now();
    timings.publish_ms = pub_start.elapsed().as_millis() as u64;
    timings.total_worker_ms = total_start.elapsed().as_millis() as u64;
    snapshot.timings_ms = timings;

    let snap_bytes = serde_json::to_vec_pretty(&snapshot).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("serialize snapshot manifest failed: {e}"),
        )
    })?;
    fs::write(staging_dir.join("snapshot.json"), snap_bytes).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("write snapshot.json failed: {e}"),
        )
    })?;

    if final_dir.exists() {
        let _ = fs::remove_dir_all(&final_dir);
    }
    fs::rename(&staging_dir, &final_dir).map_err(|e| {
        let _ = fs::remove_dir_all(&staging_dir);
        ProtocolError::new(
            ErrorCode::IoError,
            format!(
                "atomic publish snapshot {} -> {} failed: {e}",
                staging_dir.display(),
                final_dir.display()
            ),
        )
    })?;

    Ok(SessionRunReport {
        snapshot,
        spatial_result,
    })
}

fn sanitize_name(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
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
        WorkerRequest::SessionRun { request, .. } => match execute_session_run(&run_id, &request) {
            Ok(report) => WorkerResponse::success(
                run_id,
                WorkerPayload::SessionRun {
                    report: Box::new(report),
                },
            ),
            Err(err) => WorkerResponse::failure(run_id, err),
        },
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
