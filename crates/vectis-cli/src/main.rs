//! `vectis` CLI — shared contract frontend over `vectis-baker`, `vectis-world`,
//! `vectis-supervisor`, and `vectis-worker`.

#[cfg(windows)]
mod bench;
#[cfg(windows)]
mod bench_drive;
mod city;
#[cfg(windows)]
mod cluster_cache;
#[cfg(windows)]
mod demo_v03;
#[cfg(windows)]
mod drive;
#[cfg(windows)]
mod drive_sim;
#[cfg(windows)]
mod flight;
#[cfg(windows)]
mod gpu;
#[cfg(windows)]
mod hud;
#[cfg(windows)]
mod viewport;

use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Duration;

use clap::{Parser, Subcommand};
use vectis_baker::build_world;
use vectis_math::{ChunkCoord, OrthoCamera};
use vectis_protocol::{
    AdapterLuid, AdapterSelection, CaptureViewRequest, DiagnosticChannel, ErrorCode, PickRequest,
    ProtocolError, RenderTriangleRequest, RunMode, SessionRunRequest, SpatialQueryKind,
    SpatialQueryRequest, WorkerPayload, WorkerRequest, WorldBuildRequest,
};
use vectis_supervisor::{pick_snapshot, query_snapshot_spatial, RunOptions, Supervisor};
use vectis_world::validate_world;

#[derive(Debug, Clone, Copy, clap::Args, serde::Serialize)]
struct WeatherArgs {
    /// Enable volumetric clouds and their shadows.
    #[arg(long)]
    clouds: bool,
    /// Cloud cover fraction, in [0,1].
    #[arg(long, default_value_t = 0.58)]
    cloud_coverage: f32,
    /// Animate coverage to this fraction over --cloud-ticks simulation steps.
    #[arg(long, requires = "clouds")]
    cloud_target: Option<f32>,
    #[arg(long, default_value_t = 600, value_parser = clap::value_parser!(u64).range(1..))]
    cloud_ticks: u64,
    /// Weather clock in seconds at the start of playback.
    #[arg(long, default_value_t = 0.)]
    weather_time: f32,
    #[arg(long, default_value_t = 42)]
    weather_seed: u32,
}

impl WeatherArgs {
    fn settings(self) -> vectis_protocol::Weather {
        vectis_protocol::Weather {
            enabled: self.clouds,
            coverage: self.cloud_coverage,
            time_seconds: self.weather_time,
            seed: self.weather_seed,
            transition: self
                .cloud_target
                .map(|target| vectis_protocol::CloudTransition {
                    target,
                    ticks: self.cloud_ticks,
                }),
        }
    }
}

#[derive(Debug, Clone, clap::Args, serde::Serialize)]
struct Appearance {
    /// Classify meshlets in compute and dispatch the visible ones directly to mesh shaders.
    #[arg(long)]
    mesh_shaders: bool,
    /// Stream detail pages under a budget. Implies --mesh-shaders.
    #[arg(long)]
    virtual_geometry: bool,
    /// Byte limit for meshlet pages, separate from the indexed scene.
    #[arg(long, default_value_t = 16 << 20, value_parser = clap::value_parser!(u64).range(1..))]
    mesh_budget: u64,
    /// Enable inline ray-traced shadows and reflections where DXR 1.1 is available.
    #[arg(long)]
    dxr: bool,
    #[command(flatten)]
    #[serde(flatten)]
    weather: WeatherArgs,
    /// Use previous-depth prediction with mandatory current-depth retest.
    #[arg(long)]
    hi_z: bool,
    /// Render four camera-stabilized cascades in a 3072-square depth atlas.
    #[arg(long)]
    shadows: bool,
    /// Use a GPU-integrated single-scattering sky and aerial perspective.
    #[arg(long)]
    physical_sky: bool,
    /// Linear post-lighting exposure multiplier before ACES tonemapping.
    #[arg(long)]
    exposure: Option<f32>,
    /// Shading mode: `pbr` (default) or `pure_texture` (unlit baseColor, zero lighting/tonemap).
    #[arg(long, value_parser = ["pbr", "pure_texture"])]
    shading_mode: Option<String>,
    /// Enable FXAA 3.11 post-tonemap antialiasing (disabled by default).
    #[arg(long)]
    fxaa: bool,
    /// Optional equirectangular HDRI environment map (`.exr` OpenEXR, `.hdr` RGBE, or `.png`) for IBL.
    #[arg(long)]
    hdri: Option<PathBuf>,
    /// Opt-in V0.4/V0.5 extended diagnostic channels (`hdr,direct,ambient,reflection,emissive,ao,local_direct,shadow_mask` or `all`).
    #[arg(long, value_delimiter = ',')]
    extra_channels: Vec<String>,
    /// Disable V0.5 clustered local lights (enabled by default when the world defines lights).
    #[arg(long)]
    no_local_lights: bool,
    /// Enable V0.5 soft solar shadows (PCSS on raster path or cone-sampled inline DXR 1.1).
    #[arg(long)]
    soft_shadows: bool,
    /// Override solar angular half-radius in degrees (0.0, 45.0] for soft solar shadows.
    #[arg(long)]
    sun_angular_radius: Option<f32>,
    /// Enable V0.5 local-light shadows (inline DXR 1.1 or non-DXR 4x4 spot shadow atlas fallback).
    #[arg(long)]
    local_shadows: bool,
    /// V0.5 IBL shading mode when `--hdri` is active (`split_sum` default or `legacy`).
    #[arg(long, value_parser = ["split_sum", "legacy"])]
    ibl_mode: Option<String>,
    /// Scale HDRI lighting only, leaving sky and exposure unchanged (0..64, default 1).
    #[arg(long)]
    ibl_intensity: Option<f32>,
    /// Enable ray-traced ambient occlusion with this radius in metres (0.05..100, requires --dxr).
    #[arg(long, requires = "dxr")]
    rtao_radius: Option<f32>,
}

impl Appearance {
    fn expanded_extra_channels(&self) -> Vec<String> {
        let mut out = Vec::new();
        for ch in &self.extra_channels {
            if ch == "all" {
                for &name in vectis_protocol::EXTRA_DIAGNOSTIC_CHANNELS {
                    if !out.iter().any(|existing| existing == name) {
                        out.push(name.to_string());
                    }
                }
            } else if !out.iter().any(|existing| existing == ch) {
                out.push(ch.clone());
            }
        }
        out
    }

    fn options(&self) -> vectis_protocol::RenderOptions {
        vectis_protocol::RenderOptions {
            mesh_shaders: self.mesh_shaders || self.virtual_geometry,
            virtual_geometry: self.virtual_geometry,
            mesh_budget: self.mesh_budget,
            dxr: self.dxr,
            hi_z: self.hi_z,
            shadows: self.shadows,
            physical_sky: self.physical_sky,
            exposure: self.exposure,
            shading_mode: self.shading_mode.clone(),
            fxaa: self.fxaa.then_some(true),
            hdri_path: self.hdri.as_ref().map(|p| p.to_string_lossy().into_owned()),
            extra_channels: self.expanded_extra_channels(),
            local_lights: self.no_local_lights.then_some(false),
            soft_shadows: self.soft_shadows.then_some(true),
            sun_angular_radius_deg: self.sun_angular_radius.map(f64::from),
            local_shadows: self.local_shadows.then_some(true),
            ibl_mode: self.ibl_mode.clone(),
            ibl_intensity: self.ibl_intensity,
            rtao_radius: self.rtao_radius,
        }
    }
}

#[derive(Debug, Clone, clap::Args, serde::Serialize)]
struct PhysicsArgs {
    /// Enable fixed-step rigid-body physics simulation (disabled by default).
    #[arg(long)]
    physics: bool,
    /// Physics backend implementation (`disabled` or `jolt`). Defaults to `jolt` when `--physics` is set.
    #[arg(long, value_parser = ["disabled", "jolt"])]
    physics_backend: Option<String>,
    /// Fixed physics step rate in Hz.
    #[arg(long, default_value_t = vectis_protocol::DEFAULT_PHYSICS_FIXED_DT_HZ, value_parser = clap::value_parser!(u32).range(1..=1000))]
    physics_hz: u32,
    /// Fixed substeps per simulation tick.
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=32))]
    physics_substeps: u32,
}

impl PhysicsArgs {
    fn config(&self) -> Result<vectis_protocol::PhysicsConfig, ProtocolError> {
        let backend = match self.physics_backend.as_deref() {
            Some("disabled") => vectis_protocol::PhysicsBackendKind::Disabled,
            Some("jolt") => vectis_protocol::PhysicsBackendKind::Jolt,
            None if self.physics => vectis_protocol::PhysicsBackendKind::Jolt,
            None => vectis_protocol::PhysicsBackendKind::Disabled,
            Some(other) => {
                return Err(ProtocolError::invalid_physics_params(
                    None,
                    "physics.backend",
                    format!("unsupported physics backend '{other}'"),
                ));
            }
        };
        let cfg = vectis_protocol::PhysicsConfig {
            enabled: self.physics,
            backend,
            fixed_dt_hz: self.physics_hz,
            substeps: self.physics_substeps,
            ..Default::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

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

#[derive(Debug, clap::Args)]
struct RunArgs {
    #[command(flatten)]
    appearance: Appearance,
    #[command(flatten)]
    physics: PhysicsArgs,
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
    /// JSON StreamConfig. Track length, seed and mode come from this file.
    #[arg(long, conflicts_with_all = ["load_chunks", "seed", "tick"])]
    stream_config: Option<PathBuf>,
    #[arg(long, requires = "stream_config")]
    replay_log: Option<PathBuf>,
    /// Publish after this fixed step. Must lie within the trajectory when supplied.
    #[arg(long)]
    capture_tick: Option<u64>,
    #[arg(long)]
    retention_secs: Option<u64>,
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
    /// Comma-separated diagnostic channels, or all.
    #[arg(long, default_value = "rgb,entity_id", value_delimiter = ',')]
    channels: Vec<String>,
    /// JSON array of CaptureViewRequest. Each entry owns its size and channel set.
    #[arg(long, conflicts_with = "no_capture")]
    views_file: Option<PathBuf>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Invoke any vectis_* tool with exactly its MCP arguments. Use --input - for stdin.
    Tool {
        name: String,
        #[arg(long, default_value = "-")]
        input: PathBuf,
    },
    /// Print the shared tool schemas as JSON.
    Tools,
    /// Append a batch of views, release state, replay a historical snapshot, or expire it.
    CameraCapture {
        #[arg(long)]
        snapshot_root: PathBuf,
        #[arg(long, alias = "snapshot-id")]
        snapshot: String,
        #[arg(long,default_value="capture",value_parser=["capture","release","replay","expire"])]
        action: String,
        #[arg(long)]
        views_file: Option<PathBuf>,
        #[arg(long)]
        replay_build_dir: Option<PathBuf>,
        #[arg(long)]
        revision: Option<String>,
    },
    /// Generate or stream a reproducible glTF city.
    #[command(subcommand)]
    City(Box<city::City>),
    /// Open the interactive V0.3 driving, character, and ragdoll viewport.
    #[cfg(windows)]
    Drive(Box<drive::DriveArgs>),
    /// Run the clean-launch headless V0.3 end-to-end demo (M15 + M16 + M18 + M13 capture).
    #[cfg(windows)]
    DemoV03(Box<demo_v03::DemoV03Args>),
    /// Benchmark 1080p/1440p driving performance with `--physics off` vs `--physics on`.
    #[cfg(windows)]
    BenchDrive(Box<bench_drive::BenchDriveArgs>),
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
        /// Compile the world's shader entries and bind their DXIL to the revision.
        #[arg(long)]
        compile_shaders: bool,
    },
    /// Execute a deterministic headless session run, capture top-down MRT views, and publish an immutable snapshot.
    Run(Box<RunArgs>),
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
        /// One query object or an ordered array of query objects.
        #[arg(long)]
        queries_file: Option<PathBuf>,
    },
    /// Inspect entities, local lights, and field provenance on a published snapshot.
    Inspect {
        #[arg(long)]
        snapshot_root: PathBuf,
        #[arg(long)]
        snapshot: String,
        #[arg(long)]
        entity: Option<String>,
        #[arg(long)]
        light: Option<String>,
        #[arg(long)]
        globals: bool,
        #[arg(long)]
        chunk: Option<String>,
        #[arg(long, value_delimiter = ',')]
        fields: Vec<String>,
        #[arg(long)]
        compare_snapshot_id: Option<String>,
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

fn read_json(path: &std::path::Path) -> Result<serde_json::Value, ProtocolError> {
    use std::io::Read;
    let mut data = Vec::new();
    if path == std::path::Path::new("-") {
        std::io::stdin()
            .read_to_end(&mut data)
            .map_err(|e| ProtocolError::new(ErrorCode::IoError, e.to_string()))?;
    } else {
        data = std::fs::read(path).map_err(|e| {
            ProtocolError::new(ErrorCode::IoError, format!("{}: {e}", path.display()))
        })?;
    }
    serde_json::from_slice(&data).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InvalidArgument,
            format!("{}: {e}", path.display()),
        )
    })
}
fn invoke_tool(name: &str, args: serde_json::Value) -> Result<(), ProtocolError> {
    let supervisor = Supervisor::discover()?;
    let result = vectis_supervisor::tools::call(
        &supervisor,
        supervisor.next_run_id("cli"),
        name,
        args,
        &std::sync::atomic::AtomicBool::new(false),
    )?;
    println!("{result}");
    Ok(())
}

fn run(cli: Cli) -> Result<(), ProtocolError> {
    let enable_debug_layer = !cli.no_debug_layer;
    vectis_protocol::validate_debug_flags(enable_debug_layer, cli.gbv)?;
    let run_opts = RunOptions {
        timeout: Duration::from_secs(cli.timeout_secs),
    };

    use serde_json::json;
    match &cli.command {
        Some(Commands::Tool { name, input }) => {
            let name = format!("vectis_{}", name.strip_prefix("vectis_").unwrap_or(name));
            return invoke_tool(&name, read_json(input)?);
        }
        Some(Commands::Tools) => {
            println!("{}", vectis_supervisor::tools::list_tools());
            return Ok(());
        }
        Some(Commands::CameraCapture {
            snapshot_root,
            snapshot,
            action,
            views_file,
            replay_build_dir,
            revision,
        }) => {
            let mut args = json!({"snapshot_root":snapshot_root,"snapshot_id":snapshot,"action":action,
                "adapter":resolve_adapter_selection(cli.adapter.as_deref(),cli.adapter_luid.as_deref())?,
                "enable_debug_layer":enable_debug_layer,"enable_gbv":cli.gbv,"timeout_secs":cli.timeout_secs});
            if let Some(path) = views_file {
                args["views"] = read_json(path)?;
            }
            if let Some(path) = replay_build_dir {
                args["replay_build_dir"] = json!(path);
            }
            if let Some(rev) = revision {
                args["world_revision"] = json!(rev);
            }
            return invoke_tool("vectis_camera_capture", args);
        }
        Some(Commands::City(cmd)) => return city::execute(cmd, &cli),
        #[cfg(windows)]
        Some(Commands::Drive(args)) => {
            return drive::execute(&cli, args).map_err(vectis_rhi_dx12::city::protocol_error);
        }
        #[cfg(windows)]
        Some(Commands::DemoV03(args)) => {
            return demo_v03::execute(&cli, args).map_err(vectis_rhi_dx12::city::protocol_error);
        }
        #[cfg(windows)]
        Some(Commands::BenchDrive(args)) => {
            return bench_drive::execute(&cli, args).map_err(vectis_rhi_dx12::city::protocol_error);
        }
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
            compile_shaders,
        }) => {
            let report = build_world(&WorldBuildRequest {
                world_file: world.clone(),
                build_dir: build_dir.clone(),
                full_rebake: *full,
                compile_shaders: *compile_shaders,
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
                    "Shaders  : recompiled={} compiled={} reused={}",
                    report.shaders_recompiled, report.shaders_compiled, report.shaders_reused
                );
                println!(
                    "Entities : {} across {} chunk(s)",
                    report.total_entities, report.total_chunks
                );
                println!("Updated  : {:?}", report.updated_chunks);
                println!(
                    "Meshes   : reused={} written={}",
                    report.shared_meshes_reused, report.shared_meshes_written
                );
                println!(
                    "Geometry : reused={} written={}",
                    report.geometries_reused, report.geometries_written
                );
                println!(
                    "Materials: reused={} written={}",
                    report.materials_reused, report.materials_written
                );
                println!(
                    "Textures : reused={} written={}",
                    report.textures_reused, report.textures_written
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
            queries_file,
        }) => {
            if let Some(path) = queries_file {
                let mut args = json!({"snapshot_root":snapshot_root,"snapshot_id":snapshot});
                let queries = read_json(path)?;
                let key = if queries.is_array() {
                    "queries"
                } else {
                    "query"
                };
                args[key] = queries;
                return invoke_tool("vectis_spatial_query", args);
            }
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
            light,
            globals,
            fields,
            chunk,
            compare_snapshot_id,
        }) => {
            let mut args = json!({"snapshot_root":snapshot_root,"snapshot_id":snapshot,"include_world_globals":globals});
            if let Some(id) = entity {
                args["entity_id"] = json!(id);
            }
            if let Some(id) = light {
                args["light_id"] = json!(id);
            }
            if let Some(id) = compare_snapshot_id {
                args["compare_snapshot_id"] = json!(id);
            }
            if !fields.is_empty() {
                args["fields"] = json!(fields);
            }
            if let Some(value) = chunk {
                let list = parse_chunk_list(value)?;
                if list.len() != 1 {
                    return Err(ProtocolError::new(
                        ErrorCode::InvalidArgument,
                        "specify one x,z chunk",
                    ));
                }
                args["chunk"] = json!(list[0]);
            }
            return invoke_tool("vectis_ecs_inspect", args);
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
        Some(Commands::Run(run_args)) => {
            let RunArgs {
                appearance,
                physics,
                build_dir,
                snapshot_root,
                revision,
                seed,
                tick,
                load_chunks,
                stream_config,
                replay_log,
                capture_tick,
                retention_secs,
                cam_x,
                cam_y,
                cam_z,
                ortho_size,
                width,
                height,
                no_capture,
                channels,
                views_file,
            } = *run_args;
            let adapter =
                resolve_adapter_selection(cli.adapter.as_deref(), cli.adapter_luid.as_deref())?;
            let parsed_chunks = match load_chunks {
                Some(s) => Some(parse_chunk_list(&s)?),
                None => None,
            };
            let views = if let Some(path)=views_file{
                serde_json::from_slice(&std::fs::read(&path).map_err(|e|ProtocolError::new(ErrorCode::IoError,e.to_string()))?)
                    .map_err(|e|ProtocolError::new(ErrorCode::InvalidArgument,format!("views: {e}")))?
            } else if no_capture {
                Vec::new()
            } else {
                let mut core_channels = Vec::new();
                let mut extra_channels = appearance.expanded_extra_channels();
                if channels == ["all"] {
                    use DiagnosticChannel::*;
                    core_channels = vec![
                        Rgb,
                        EntityId,
                        Albedo,
                        Normal,
                        Depth,
                        WireframeBounds,
                        OverdrawLod,
                    ];
                } else {
                    for name in &channels {
                        if vectis_protocol::EXTRA_DIAGNOSTIC_CHANNELS.contains(&name.as_str()) {
                            if !extra_channels.contains(name) {
                                extra_channels.push(name.clone());
                            }
                        } else {
                            let ch: DiagnosticChannel =
                                serde_json::from_value(serde_json::json!(name)).map_err(|e| {
                                    ProtocolError::new(
                                        ErrorCode::InvalidArgument,
                                        format!("channels: {e}"),
                                    )
                                })?;
                            core_channels.push(ch);
                        }
                    }
                }
                let mut vreq = CaptureViewRequest::ortho(
                    "top_down",
                    width,
                    height,
                    OrthoCamera::top_down(
                        cam_x, cam_y, cam_z, ortho_size, ortho_size, 1.0, 100.0,
                    ),
                    core_channels,
                );
                vreq.extra_channels = extra_channels;
                vec![vreq]
            };
            let physics_cfg = physics.config()?;
            let run_id = supervisor.next_run_id("cli-run");
            let mut request = Box::new(SessionRunRequest {
                    weather: appearance.weather.settings(),
                    rendering: appearance.options(),
                    physics: physics_cfg,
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
                });
            let stream = if let Some(path) = stream_config {
                let config: vectis_protocol::StreamConfig = serde_json::from_slice(
                    &std::fs::read(&path).map_err(|e| ProtocolError::new(ErrorCode::IoError, format!("{}: {e}", path.display())))?
                ).map_err(|e| ProtocolError::new(ErrorCode::InvalidArgument, format!("{}: {e}", path.display())))?;
                request.target_tick = config.track.len() as u64;
                request.seed = config.seed;
                request.mode = config.mode;
                Some(config)
            } else { None };
            if let Some(t)=capture_tick{
                if t>request.target_tick || (t==0 && stream.is_some()){
                    return Err(ProtocolError::new(ErrorCode::InvalidArgument,"capture_tick outside simulation range"));
                }
                request.target_tick=t;
            }
            let req=WorkerRequest::SessionJob{run_id,input:Box::new(vectis_protocol::ReplayInput{session:*request,stream,retention_secs}),replay_log};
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
                if s.timings_ms.physics.enabled || s.has_physics_state() {
                    println!(
                        "Physics  : enabled={} backend={} bodies={} contacts={} stalled={:?}",
                        s.timings_ms.physics.enabled,
                        s.timings_ms.physics.backend,
                        s.timings_ms.entity_physics.len(),
                        s.timings_ms.physics_contacts.len(),
                        s.timings_ms.physics_stalled_chunks
                    );
                }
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
                println!("Timings  : {:?}", *s.timings_ms);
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
                "         Caps: created={} SM={} (6.6={}) Tier={} (T3={}) BindlessRS={} ComputeProbe={} MeshShader={} DXR1.1={}{}",
                caps.device_created,
                caps.highest_shader_model,
                caps.supports_sm_6_6,
                caps.resource_binding_tier,
                caps.supports_binding_tier_3,
                caps.supports_bindless_root_signature,
                caps.supports_bindless_compute_probe,
                caps.supports_mesh_shaders,
                caps.supports_dxr_1_1,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_run_physics_flags_default_off_and_parse_overrides() {
        let off = Cli::try_parse_from([
            "vectis",
            "run",
            "--build-dir",
            "build",
            "--snapshot-root",
            "snaps",
        ])
        .expect("default run parses");
        match off.command {
            Some(Commands::Run(args)) => {
                let cfg = args.physics.config().expect("default physics config valid");
                assert!(!cfg.enabled);
                assert_eq!(cfg.backend, vectis_protocol::PhysicsBackendKind::Disabled);
                assert_eq!(cfg.fixed_dt_hz, 60);
                assert_eq!(cfg.substeps, 1);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let on = Cli::try_parse_from([
            "vectis",
            "run",
            "--build-dir",
            "build",
            "--snapshot-root",
            "snaps",
            "--physics",
            "--physics-backend",
            "jolt",
            "--physics-hz",
            "120",
            "--physics-substeps",
            "2",
        ])
        .expect("physics run parses");
        match on.command {
            Some(Commands::Run(args)) => {
                let cfg = args.physics.config().expect("enabled physics config valid");
                assert!(cfg.enabled);
                assert_eq!(cfg.backend, vectis_protocol::PhysicsBackendKind::Jolt);
                assert_eq!(cfg.fixed_dt_hz, 120);
                assert_eq!(cfg.substeps, 2);
            }
            other => panic!("unexpected command: {other:?}"),
        }

        let invalid = Cli::try_parse_from([
            "vectis",
            "run",
            "--build-dir",
            "build",
            "--snapshot-root",
            "snaps",
            "--physics",
            "--physics-backend",
            "disabled",
        ])
        .expect("cli parses combination");
        match invalid.command {
            Some(Commands::Run(args)) => {
                let err = args
                    .physics
                    .config()
                    .expect_err("enabled+disabled must fail");
                assert_eq!(err.code, ErrorCode::InvalidPhysicsParams);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[cfg(windows)]
    #[test]
    fn cli_v03_drive_demo_and_bench_subcommands_parse() {
        let drive_cli = Cli::try_parse_from([
            "vectis",
            "drive",
            "--world",
            "examples/driving_city/world.vworld",
            "--replay",
            "--physical-sky",
            "--shadows",
            "--smoke-frames",
            "60",
            "--hidden",
        ])
        .expect("vectis drive parses");
        assert!(matches!(drive_cli.command, Some(Commands::Drive(_))));

        let demo_cli = Cli::try_parse_from([
            "vectis",
            "demo-v03",
            "--out",
            "out/test-demo",
            "--width",
            "1280",
            "--height",
            "720",
        ])
        .expect("vectis demo-v03 parses");
        assert!(matches!(demo_cli.command, Some(Commands::DemoV03(_))));

        let bench_off = Cli::try_parse_from([
            "vectis",
            "--no-debug-layer",
            "--adapter-luid",
            "00000000:02b8c556",
            "bench-drive",
            "--out",
            "out/test-bench",
            "--width",
            "2560",
            "--height",
            "1440",
            "--frames",
            "1001",
            "--physics",
            "off",
        ])
        .expect("vectis bench-drive off parses");
        match bench_off.command {
            Some(Commands::BenchDrive(args)) => {
                assert_eq!(args.physics, bench_drive::DrivePhysicsMode::Off);
                assert_eq!(args.width, 2560);
                assert_eq!(args.height, 1440);
                assert_eq!(args.frames, 1001);
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }

    #[cfg(windows)]
    #[test]
    fn v03_drive_track_loads_and_covers_all_1170_ticks() {
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let track_path =
            manifest_dir.join("../../examples/driving_city/tracks/v03_drive_track.json");
        let track =
            drive_sim::DriveTrackFile::load(&track_path).expect("load v03_drive_track.json");
        assert_eq!(track.total_ticks, 1170);
        assert_eq!(track.fixed_dt_hz, 60);
        assert_eq!(track.vehicle_entity_id, "sedan_01");
        assert_eq!(track.segment_name_at_tick(0), "settle");
        assert_eq!(
            track.segment_name_at_tick(800),
            "turn_onto_south_avenue_crossing_256"
        );
        assert_eq!(
            track.segment_name_at_tick(1169),
            "emergency_brake_full_stop"
        );
    }

    #[cfg(all(windows, not(feature = "jolt")))]
    #[test]
    fn v03_jolt_commands_return_backend_unavailable_without_jolt_feature() {
        let cli = Cli::try_parse_from([
            "vectis",
            "--no-debug-layer",
            "--adapter-luid",
            "00000000:02b8c556",
            "demo-v03",
            "--out",
            "out/unused",
        ])
        .unwrap();
        let Some(Commands::DemoV03(args)) = &cli.command else {
            panic!("expected DemoV03");
        };
        let err = vectis_rhi_dx12::city::protocol_error(
            demo_v03::execute(&cli, args).expect_err("demo-v03 must fail without jolt feature"),
        );
        assert_eq!(err.code, ErrorCode::PhysicsBackendUnavailable);
    }

    #[cfg(all(windows, feature = "jolt"))]
    #[test]
    fn v03_drive_sim_spawns_driver_on_ground_and_handles_seat_and_curb_offset() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let world_file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/driving_city/world.vworld");
        let manifest = gpu::bake(&world_file, tmp.path()).expect("bake driving_city");
        let instances =
            drive_sim::load_baked_instances(tmp.path(), &manifest).expect("load instances");
        let mut sim =
            drive_sim::DriveSim::from_baked(manifest, instances).expect("create DriveSim");
        let c0 = sim.character_state().expect("character state");
        assert!(
            c0.position[1].abs() <= 0.02,
            "driver_01 foot must spawn on y=0.0 road, got y={:.3}",
            c0.position[1]
        );
        let init_bodies = sim.world.jolt_live_body_count();
        sim.enter_vehicle().expect("enter sedan_01");
        assert!(sim.is_seated());
        assert_eq!(sim.world.jolt_live_body_count(), init_bodies - 1);
        let exited = sim.exit_vehicle([-1.75, 0.0, 0.0]).expect("exit sedan_01");
        assert!(
            exited.position[1] <= 0.04,
            "driver_01 must exit onto y=0.0 road, got y={:.3}",
            exited.position[1]
        );
        assert_eq!(sim.world.jolt_live_body_count(), init_bodies);
    }

    #[test]
    fn cli_v05_appearance_flags_and_extra_channels_all_parse() {
        let parsed = Cli::try_parse_from([
            "vectis",
            "run",
            "--build-dir",
            "build",
            "--snapshot-root",
            "snaps",
            "--no-local-lights",
            "--soft-shadows",
            "--sun-angular-radius",
            "0.5",
            "--local-shadows",
            "--ibl-mode",
            "legacy",
            "--extra-channels",
            "all",
        ])
        .expect("v05 run flags parse");
        match parsed.command {
            Some(Commands::Run(args)) => {
                let opts = args.appearance.options();
                opts.validate().expect("valid v05 RenderOptions");
                assert_eq!(opts.local_lights, Some(false));
                assert!(!opts.effective_local_lights());
                assert_eq!(opts.soft_shadows, Some(true));
                assert_eq!(opts.sun_angular_radius_deg, Some(0.5));
                assert_eq!(opts.local_shadows, Some(true));
                assert_eq!(opts.ibl_mode.as_deref(), Some("legacy"));
                assert!(opts.extra_channels.contains(&"local_direct".to_string()));
                assert!(opts.extra_channels.contains(&"shadow_mask".to_string()));
                assert_eq!(
                    opts.extra_channels.len(),
                    vectis_protocol::EXTRA_DIAGNOSTIC_CHANNELS.len()
                );
            }
            other => panic!("unexpected command: {other:?}"),
        }

        // Default flags preserve RenderOptions::is_default() for V0.1–V0.4 backwards compat.
        let defaults = Cli::try_parse_from([
            "vectis",
            "run",
            "--build-dir",
            "build",
            "--snapshot-root",
            "snaps",
        ])
        .expect("default run flags parse");
        match defaults.command {
            Some(Commands::Run(args)) => {
                let opts = args.appearance.options();
                assert!(opts.is_default());
                assert!(opts.effective_local_lights());
                assert_eq!(opts.effective_ibl_mode(), "split_sum");
            }
            other => panic!("unexpected command: {other:?}"),
        }
    }
}
