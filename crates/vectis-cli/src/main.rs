//! `vectis` CLI — shared contract frontend over `vectis-baker`, `vectis-world`,
//! `vectis-supervisor`, and `vectis-worker`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Duration;

use clap::{Parser, Subcommand};
use vectis_baker::build_world;
use vectis_math::{ChunkCoord, OrthoCamera};
use vectis_protocol::{
    AdapterLuid, AdapterSelection, CaptureViewRequest, DiagnosticChannel, ErrorCode,
    InspectRequest, PickRequest, ProtocolError, RenderTriangleRequest, RunMode, SessionRunRequest,
    SpatialQueryKind, SpatialQueryRequest, WorkerPayload, WorkerRequest, WorldBuildRequest,
};
use vectis_supervisor::{
    inspect_snapshot, pick_snapshot, query_snapshot_spatial, RunOptions, Supervisor,
};
use vectis_world::validate_world;

#[derive(Debug, Parser)]
#[command(name = "vectis", version, about = "Vectis AI-First 3D Engine CLI")]
struct Cli {
    /// Enumerate DXGI adapters (plus WARP) with LUID, VRAM, driver version, and optional capabilities.
    #[arg(long)]
    list_adapters: bool,

    /// When listing adapters, also probe SM 6.6, Resource Binding Tier 3, Bindless Root Signature,
    /// and the SM 6.6 Bindless Compute readback probe.
    #[arg(long)]
    probe: bool,

    /// Emit structured JSON output instead of human-readable tables.
    #[arg(long, global = true)]
    json: bool,

    /// Select adapter preset (`high-performance` or `warp`).
    #[arg(long, global = true)]
    adapter: Option<String>,

    /// Select an exact DXGI adapter by LUID (`<high_hex>:<low_hex>`).
    #[arg(long, global = true)]
    adapter_luid: Option<String>,

    /// Disable DX12 Debug Layer (enabled by default).
    #[arg(long, global = true)]
    no_debug_layer: bool,

    /// Enable DX12 GPU-Based Validation (slower, deeper validation).
    #[arg(long, global = true)]
    gbv: bool,

    /// Worker timeout in seconds.
    #[arg(long, global = true, default_value_t = 60)]
    timeout_secs: u64,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Enumerate DXGI adapters and discovered DXC compiler version.
    ListAdapters {
        #[arg(long)]
        probe: bool,
    },
    /// Render the M0 Bindless SM 6.6 offscreen triangle, verify foreground/background pixels,
    /// and optionally save a PNG image.
    RenderTriangle {
        #[arg(long, default_value_t = 512)]
        width: u32,
        #[arg(long, default_value_t = 512)]
        height: u32,
        #[arg(long)]
        output: Option<PathBuf>,
        #[arg(long)]
        shader_dir: Option<PathBuf>,
    },
    /// Verify worker isolation by forcibly killing an active worker and launching a recovery run.
    VerifyRecovery,
    /// Verify basic worker IPC health.
    Ping,
    /// Validate a `.vworld` and its referenced `.vlayer` KDL files.
    Validate {
        #[arg(long)]
        world: PathBuf,
    },
    /// Incrementally or fully bake a `.vworld` project into versioned `.vchunk` artifacts.
    Build {
        #[arg(long)]
        world: PathBuf,
        #[arg(long)]
        build_dir: PathBuf,
        #[arg(long)]
        full: bool,
    },
    /// Execute a deterministic headless session run, capture top-down MRT views, and publish an immutable snapshot.
    Run {
        #[arg(long)]
        build_dir: PathBuf,
        #[arg(long)]
        snapshot_root: PathBuf,
        #[arg(long)]
        revision: Option<String>,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 300)]
        tick: u64,
        /// Optional semicolon-separated chunk list (e.g. "0,0;1,0").
        #[arg(long)]
        load_chunks: Option<String>,
        #[arg(long, default_value_t = 256.0)]
        cam_x: f64,
        #[arg(long, default_value_t = 50.0)]
        cam_y: f64,
        #[arg(long, default_value_t = 128.0)]
        cam_z: f64,
        #[arg(long, default_value_t = 24.0)]
        ortho_size: f32,
        #[arg(long, default_value_t = 512)]
        width: u32,
        #[arg(long, default_value_t = 512)]
        height: u32,
        #[arg(long)]
        no_capture: bool,
    },
    /// Pick pixel `(x, y)` on a published `(snapshot, view)` back to EntityId & KDL source provenance.
    Pick {
        #[arg(long)]
        snapshot_root: PathBuf,
        #[arg(long)]
        snapshot: String,
        #[arg(long)]
        view: String,
        #[arg(long)]
        x: u32,
        #[arg(long)]
        y: u32,
        #[arg(long)]
        field: Option<String>,
    },
    /// Run spatial overlap query on a published snapshot.
    SpatialQuery {
        #[arg(long)]
        snapshot_root: PathBuf,
        #[arg(long)]
        snapshot: String,
    },
    /// Inspect entities and field provenance on a published snapshot.
    Inspect {
        #[arg(long)]
        snapshot_root: PathBuf,
        #[arg(long)]
        snapshot: String,
        #[arg(long)]
        entity: Option<String>,
        #[arg(long)]
        globals: bool,
    },
}

fn parse_chunk_list(s: &str) -> Result<Vec<ChunkCoord>, ProtocolError> {
    let mut out = Vec::new();
    for part in s.split(';').map(str::trim).filter(|p| !p.is_empty()) {
        let (xs, zs) = part.split_once(',').ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("invalid chunk '{part}', expected 'x,z'"),
            )
        })?;
        let x: i32 = xs.trim().parse().map_err(|_| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("invalid chunk x '{xs}'"),
            )
        })?;
        let z: i32 = zs.trim().parse().map_err(|_| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("invalid chunk z '{zs}'"),
            )
        })?;
        out.push(ChunkCoord::new(x, z));
    }
    Ok(out)
}

fn resolve_adapter_selection(
    adapter_flag: Option<&str>,
    luid_flag: Option<&str>,
) -> Result<AdapterSelection, ProtocolError> {
    if adapter_flag.is_some() && luid_flag.is_some() {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "cannot specify both --adapter and --adapter-luid",
        ));
    }
    if let Some(luid_str) = luid_flag {
        let luid = AdapterLuid::from_str(luid_str)?;
        return Ok(AdapterSelection::Luid { luid });
    }
    match adapter_flag.map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("high-performance") | Some("hp") | Some("auto") => {
            Ok(AdapterSelection::HighPerformance)
        }
        Some("warp") => Ok(AdapterSelection::Warp),
        Some(other) => Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            format!("unsupported --adapter '{other}'; expected 'high-performance' or 'warp'"),
        )),
    }
}

fn run(cli: Cli) -> Result<(), ProtocolError> {
    let enable_debug_layer = !cli.no_debug_layer;
    let run_opts = RunOptions {
        timeout: Duration::from_secs(cli.timeout_secs),
    };

    // Pure CPU commands that do not need a worker process.
    match &cli.command {
        Some(Commands::Validate { world }) => {
            let report = validate_world(world);
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
                );
            } else if report.valid {
                println!(
                    "VALID: {} (schema v{}, {} layers, {} entities, {} chunks)",
                    report.world_file.display(),
                    report.schema_version,
                    report.layers_checked.len(),
                    report.entity_count,
                    report.chunk_count
                );
            } else {
                println!("INVALID: {} issue(s)", report.issues.len());
                for i in &report.issues {
                    if let Some(ref loc) = i.location {
                        println!(
                            "  [{}] {}:{}:{} ({}) {}",
                            i.code,
                            loc.file.display(),
                            loc.start_line,
                            loc.start_col,
                            loc.field_path,
                            i.message
                        );
                    } else {
                        println!("  [{}] {}", i.code, i.message);
                    }
                }
            }
            if !report.valid {
                return Err(ProtocolError::new(
                    ErrorCode::WorldValidationFailed,
                    format!("validation failed with {} issue(s)", report.issues.len()),
                ));
            }
            return Ok(());
        }
        Some(Commands::Build {
            world,
            build_dir,
            full,
        }) => {
            let report = build_world(&WorldBuildRequest {
                world_file: world.clone(),
                build_dir: build_dir.clone(),
                full_rebake: *full,
                compile_shaders: false,
            })?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
                );
            } else {
                println!("Revision : {}", report.world_revision);
                println!(
                    "Mode     : {}",
                    if report.incremental {
                        "incremental"
                    } else {
                        "full"
                    }
                );
                println!("Rust     : rebuilt={}", report.rust_rebuilt);
                println!(
                    "Entities : {} across {} chunk(s)",
                    report.total_entities, report.total_chunks
                );
                println!("Updated  : {:?}", report.updated_chunks);
                println!(
                    "Meshes   : reused={} written={}",
                    report.shared_meshes_reused, report.shared_meshes_written
                );
                println!("Bake ms  : {} ms", report.bake_ms);
            }
            return Ok(());
        }
        Some(Commands::Pick {
            snapshot_root,
            snapshot,
            view,
            x,
            y,
            field,
        }) => {
            let res = pick_snapshot(&PickRequest {
                snapshot_root: snapshot_root.clone(),
                snapshot_id: snapshot.clone(),
                view_id: view.clone(),
                x: *x,
                y: *y,
                field_path: field.clone(),
            })?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string())
                );
            } else if !res.hit {
                println!("Pixel ({}, {}) -> background (short_id=0)", res.x, res.y);
            } else {
                println!(
                    "Pixel ({}, {}) -> entity={} (short_id={})",
                    res.x,
                    res.y,
                    res.entity_id.as_deref().unwrap_or("?"),
                    res.short_id
                );
                if let Some(ref val) = res.effective_value {
                    println!(
                        "  {} = {}",
                        res.field_path.as_deref().unwrap_or("<field>"),
                        val
                    );
                }
                if let Some(ref loc) = res.provenance {
                    println!(
                        "  Source: {}:{}:{}..{}:{} (layer={}, stale={})",
                        loc.file.display(),
                        loc.start_line,
                        loc.start_col,
                        loc.end_line,
                        loc.end_col,
                        loc.layer,
                        res.source_stale
                    );
                }
            }
            return Ok(());
        }
        Some(Commands::SpatialQuery {
            snapshot_root,
            snapshot,
        }) => {
            let res = query_snapshot_spatial(&SpatialQueryRequest {
                snapshot_root: snapshot_root.clone(),
                snapshot_id: snapshot.clone(),
                query: SpatialQueryKind::OverlapAll { region: None },
            })?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string())
                );
            } else {
                println!(
                    "SpatialQuery [{}]: complete={} missing={:?} precision={} hits={}",
                    res.snapshot_id,
                    res.complete,
                    res.missing_chunks,
                    res.precision,
                    res.hits.len()
                );
                for h in &res.hits {
                    println!(
                        "  overlap {} <-> {} extents={:?}",
                        h.entity_a,
                        h.entity_b.as_deref().unwrap_or("-"),
                        h.overlap_extents
                    );
                }
            }
            return Ok(());
        }
        Some(Commands::Inspect {
            snapshot_root,
            snapshot,
            entity,
            globals,
        }) => {
            let res = inspect_snapshot(&InspectRequest {
                snapshot_root: snapshot_root.clone(),
                snapshot_id: snapshot.clone(),
                entity_id: entity.clone(),
                chunk: None,
                include_world_globals: *globals,
            })?;
            println!(
                "{}",
                serde_json::to_string_pretty(&res).unwrap_or_else(|_| "{}".to_string())
            );
            return Ok(());
        }
        _ => {}
    }

    let supervisor = Supervisor::discover()?;

    if cli.list_adapters {
        return cmd_list_adapters(
            &supervisor,
            &run_opts,
            cli.probe,
            enable_debug_layer,
            cli.json,
        );
    }

    match cli.command {
        Some(Commands::ListAdapters { probe }) => cmd_list_adapters(
            &supervisor,
            &run_opts,
            probe || cli.probe,
            enable_debug_layer,
            cli.json,
        ),
        Some(Commands::RenderTriangle {
            width,
            height,
            output,
            shader_dir,
        }) => {
            let adapter =
                resolve_adapter_selection(cli.adapter.as_deref(), cli.adapter_luid.as_deref())?;
            let req = WorkerRequest::RenderTriangle {
                run_id: supervisor.next_run_id("m0-triangle"),
                request: RenderTriangleRequest {
                    adapter,
                    width,
                    height,
                    output_png: output,
                    shader_dir,
                    enable_debug_layer,
                    enable_gbv: cli.gbv,
                },
            };
            let payload = supervisor.execute(&req, &run_opts)?;
            let WorkerPayload::RenderTriangle { report } = payload else {
                return Err(ProtocolError::new(
                    ErrorCode::InternalError,
                    "unexpected worker payload for RenderTriangle",
                ));
            };

            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
                );
            } else {
                println!("Run ID   : {}", report.run_id);
                println!(
                    "Adapter  : {} (LUID {}, software={}, driver={})",
                    report.adapter.name,
                    report.adapter.luid,
                    report.adapter.is_software,
                    report.adapter.driver_version.as_deref().unwrap_or("unknown")
                );
                println!(
                    "DXC      : {} [{}]",
                    report.dxc.path.display(),
                    report.dxc.version_line
                );
                println!("Compute  : Bindless UAV magic = {}", report.bindless_compute_magic_hex);
                println!("Target   : {}x{}", report.width, report.height);
                if let Some(ref png) = report.output_png {
                    println!("Output   : {}", png.display());
                }
                println!("Pixels   :");
                for p in &report.pixel_probes {
                    let mark = if p.matched { "OK" } else { "FAIL" };
                    println!(
                        "  [{mark}] {:<24} ({:>3},{:>3}) actual=({:>3},{:>3},{:>3},{:>3}) expected=({:>3},{:>3},{:>3},{:>3})",
                        p.label,
                        p.x,
                        p.y,
                        p.actual.r,
                        p.actual.g,
                        p.actual.b,
                        p.actual.a,
                        p.expected.r,
                        p.expected.g,
                        p.expected.b,
                        p.expected.a
                    );
                }
                println!("DX12 Msg : {}", report.debug_layer_messages.len());
                println!(
                    "Status   : {}",
                    if report.all_checks_passed {
                        "PASSED"
                    } else {
                        "FAILED"
                    }
                );
            }

            if !report.all_checks_passed {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    "one or more M0 offscreen render checks failed",
                ));
            }
            Ok(())
        }
        Some(Commands::Run {
            build_dir,
            snapshot_root,
            revision,
            seed,
            tick,
            load_chunks,
            cam_x,
            cam_y,
            cam_z,
            ortho_size,
            width,
            height,
            no_capture,
        }) => {
            let adapter =
                resolve_adapter_selection(cli.adapter.as_deref(), cli.adapter_luid.as_deref())?;
            let parsed_chunks = match load_chunks {
                Some(s) => Some(parse_chunk_list(&s)?),
                None => None,
            };
            let views = if no_capture {
                Vec::new()
            } else {
                vec![CaptureViewRequest {
                    name: "top_down".to_string(),
                    width,
                    height,
                    camera: OrthoCamera::top_down(
                        cam_x, cam_y, cam_z, ortho_size, ortho_size, 1.0, 100.0,
                    ),
                    channels: vec![DiagnosticChannel::Rgb, DiagnosticChannel::EntityId],
                }]
            };
            let run_id = supervisor.next_run_id("cli-run");
            let req = WorkerRequest::SessionRun {
                run_id,
                request: Box::new(SessionRunRequest {
                    build_dir,
                    world_revision: revision,
                    snapshot_root,
                    mode: RunMode::Replay,
                    seed,
                    target_tick: tick,
                    load_chunks: parsed_chunks,
                    allow_backfill: false,
                    adapter,
                    enable_debug_layer,
                    enable_gbv: cli.gbv,
                    shader_dir: None,
                    views,
                    spatial_query: Some(SpatialQueryKind::OverlapAll { region: None }),
                    hold_before_publish_ready_file: None,
                    hold_before_publish_ms: 0,
                }),
            };
            let payload = supervisor.execute(&req, &run_opts)?;
            let WorkerPayload::SessionRun { report } = payload else {
                return Err(ProtocolError::new(
                    ErrorCode::InternalError,
                    "unexpected worker payload for SessionRun",
                ));
            };
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".to_string())
                );
            } else {
                let s = &report.snapshot;
                println!("Snapshot : {}", s.snapshot_id);
                println!("Revision : {}", s.world_revision);
                println!("Tick     : {} (seed={})", s.tick, s.seed);
                println!("Hash     : {}", s.logic_hash);
                println!("Chunks   : {:?}", s.resident_chunks);
                println!("Entities : {}", s.entities.len());
                for v in &s.views {
                    println!(
                        "View     : {} ({}x{}) mapping={:?}",
                        v.view_id, v.width, v.height, v.short_id_to_entity
                    );
                }
                if let Some(ref sq) = report.spatial_result {
                    println!(
                        "Spatial  : complete={} missing={:?} hits={}",
                        sq.complete,
                        sq.missing_chunks,
                        sq.hits.len()
                    );
                }
                println!("Timings  : {:?}", s.timings_ms);
            }
            Ok(())
        }
        Some(Commands::VerifyRecovery) => {
            let (killed_pid, recovered_pid) = supervisor.verify_kill_and_recovery()?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": true,
                        "killed_worker_pid": killed_pid,
                        "recovered_worker_pid": recovered_pid,
                        "error_code_observed": "WORKER_EXITED"
                    })
                );
            } else {
                println!("Worker kill & recovery verified:");
                println!("  Killed PID    : {killed_pid} -> observed WORKER_EXITED, staging artifact hidden");
                println!("  Recovered PID : {recovered_pid} -> subsequent Ping succeeded on same Supervisor");
            }
            Ok(())
        }
        Some(Commands::Ping) => {
            let req = WorkerRequest::Ping {
                run_id: supervisor.next_run_id("m0-ping"),
            };
            let payload = supervisor.execute(&req, &run_opts)?;
            if cli.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).unwrap_or_else(|_| "{}".to_string())
                );
            } else if let WorkerPayload::Pong {
                worker_pid,
                version,
            } = payload
            {
                println!("Pong from vectis-worker v{version} (pid={worker_pid})");
            }
            Ok(())
        }
        None => Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "no command specified; try `--list-adapters`, `validate`, `build`, `run`, `pick`, or `--help`",
        )),
        _ => unreachable!(),
    }
}

fn cmd_list_adapters(
    supervisor: &Supervisor,
    run_opts: &RunOptions,
    probe: bool,
    enable_debug_layer: bool,
    json: bool,
) -> Result<(), ProtocolError> {
    let req = WorkerRequest::ListAdapters {
        run_id: supervisor.next_run_id("m0-adapters"),
        probe_capabilities: probe,
        enable_debug_layer,
    };
    let payload = supervisor.execute(&req, run_opts)?;
    let WorkerPayload::Adapters { dxc, adapters } = payload else {
        return Err(ProtocolError::new(
            ErrorCode::InternalError,
            "unexpected worker payload for ListAdapters",
        ));
    };

    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "dxc": dxc,
                "adapters": adapters,
            }))
            .unwrap_or_else(|_| "{}".to_string())
        );
        return Ok(());
    }

    match dxc {
        Some(ref info) => {
            println!(
                "DXC: {} (SDK={}) | {}",
                info.path.display(),
                info.sdk_version.as_deref().unwrap_or("n/a"),
                info.version_line
            );
        }
        None => println!("DXC: NOT FOUND"),
    }
    println!();
    for a in &adapters {
        let vram_mb = a.dedicated_video_memory / (1024 * 1024);
        let shared_mb = a.shared_system_memory / (1024 * 1024);
        let kind = if a.is_warp_entry {
            "WARP"
        } else if a.is_software {
            "SW"
        } else {
            "HW"
        };
        println!(
            "[#{:<2} {:<4}] {} | LUID={} | VRAM={} MiB | Shared={} MiB | Driver={}",
            a.enumeration_index,
            kind,
            a.name,
            a.luid,
            vram_mb,
            shared_mb,
            a.driver_version.as_deref().unwrap_or("n/a")
        );
        if let Some(ref caps) = a.capabilities {
            println!(
                "         Caps: created={} SM={} (6.6={}) Tier={} (T3={}) BindlessRS={} ComputeProbe={}{}",
                caps.device_created,
                caps.highest_shader_model,
                caps.supports_sm_6_6,
                caps.resource_binding_tier,
                caps.supports_binding_tier_3,
                caps.supports_bindless_root_signature,
                caps.supports_bindless_compute_probe,
                caps.probe_error
                    .as_deref()
                    .map(|e| format!(" | err={e}"))
                    .unwrap_or_default()
            );
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let json = cli.json;
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            if json {
                eprintln!(
                    "{}",
                    serde_json::to_string_pretty(&err).unwrap_or_else(|_| err.to_string())
                );
            } else {
                eprintln!("error: {err}");
                if let Some(ref details) = err.details {
                    if !details.is_empty() {
                        eprintln!("details:\n{details}");
                    }
                }
            }
            ExitCode::from(1)
        }
    }
}
