//! `vectis` CLI — shared contract frontend over `vectis-supervisor` and `vectis-worker`.

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Duration;

use clap::{Parser, Subcommand};
use vectis_protocol::{
    AdapterLuid, AdapterSelection, ErrorCode, ProtocolError, RenderTriangleRequest, WorkerPayload,
    WorkerRequest,
};
use vectis_supervisor::{RunOptions, Supervisor};

#[derive(Debug, Parser)]
#[command(
    name = "vectis",
    version,
    about = "Vectis AI-First 3D Engine CLI (M0 Minimal Runnable Foundation)"
)]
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

    /// Disable DX12 Debug Layer (enabled by default in M0).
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
        /// Probe SM 6.6 / Binding Tier 3 / Bindless compute capabilities on each adapter.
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
    let supervisor = Supervisor::discover()?;
    let run_opts = RunOptions {
        timeout: Duration::from_secs(cli.timeout_secs),
    };
    let enable_debug_layer = !cli.no_debug_layer;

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
        Some(Commands::ListAdapters { probe }) => {
            cmd_list_adapters(
                &supervisor,
                &run_opts,
                probe || cli.probe,
                enable_debug_layer,
                cli.json,
            )
        }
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
                    report
                        .adapter
                        .driver_version
                        .as_deref()
                        .unwrap_or("unknown")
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
                for msg in &report.debug_layer_messages {
                    println!("  - {msg}");
                }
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
            "no command specified; try `--list-adapters`, `render-triangle`, `verify-recovery`, or `--help`",
        )),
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
