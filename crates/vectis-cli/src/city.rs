//! Reproducible city fixture and four-pass CPU streaming verification.
use clap::Subcommand;
use serde_json::json;
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;
use vectis_math::{ChunkCoord, DVec3};
use vectis_protocol::{ErrorCode, ProtocolError, RunMode, StreamConfig, WorldBuildRequest};
use vectis_streaming::scheduler::Event;
use vectis_streaming::simulation::{Dispatch, RunLog, Simulation};
use vectis_world::{load_asset_catalog, load_world_manifest, WorldManifest};

#[derive(Debug, Subcommand)]
pub enum City {
    /// Open the native winit/DXGI city viewport.
    #[cfg(windows)]
    View(Box<super::viewport::Viewport>),
    /// Measure the RTX high panorama or budgeted low round trip.
    #[cfg(windows)]
    Bench(Box<super::bench::Bench>),
    /// Validate real compute and indirect draws, picking, seven outputs and GPU retirement.
    #[cfg(windows)]
    VerifyGpu {
        #[arg(long)]
        world: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Render a perspective view of a freshly baked city.
    #[cfg(windows)]
    Capture(Box<super::gpu::Capture>),
    /// Create a new 8×8 world, including editable KDL, glTF sources and camera tracks.
    Generate {
        #[arg(long)]
        out: PathBuf,
        #[arg(long, default_value_t = 1024)]
        instances: usize,
        /// Mix detailed high-rises, townhouses and trees on the same seeded plots.
        #[arg(long)]
        skyline: bool,
        /// Add four high-detail architectural districts and three fixed camera views.
        #[arg(long, conflicts_with = "skyline")]
        arcade: bool,
    },
    /// Bake once, compare two replay passes, then record and reproduce a constrained bench.
    Stream {
        #[arg(long)]
        world: PathBuf,
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        build_dir: PathBuf,
        #[arg(long, default_value_t = 1000)]
        ticks: u64,
        #[arg(long, default_value_t = 524288)]
        cpu_budget: u64,
    },
}

pub(super) fn execute(command: &City, cli: &super::Cli) -> Result<(), ProtocolError> {
    let as_json = cli.json;
    let (out, report) = match command {
        #[cfg(windows)]
        City::VerifyGpu { world, out } => {
            return super::gpu::verify(cli, world, out)
                .map_err(vectis_rhi_dx12::city::protocol_error)
        }
        #[cfg(windows)]
        City::View(o) => {
            return super::viewport::execute(cli, o).map_err(vectis_rhi_dx12::city::protocol_error)
        }
        #[cfg(windows)]
        City::Bench(b) => {
            return super::bench::execute(cli, b).map_err(vectis_rhi_dx12::city::protocol_error)
        }
        #[cfg(windows)]
        City::Capture(c) => {
            return super::gpu::capture(cli, c).map_err(vectis_rhi_dx12::city::protocol_error)
        }
        City::Generate {
            out,
            instances,
            skyline,
            arcade,
        } => {
            let result = if *arcade {
                vectis_city::generate_arcade(out, *instances)
            } else {
                vectis_city::generate_with_skyline(out, *instances, *skyline)
            }
            .map_err(|e| ProtocolError::new(ErrorCode::InvalidArgument, e))?;
            (out, json!(result))
        }
        City::Stream {
            world,
            out,
            build_dir,
            ticks,
            cpu_budget,
        } => (out, stream(world, out, build_dir, *ticks, *cpu_budget)?),
    };
    if as_json {
        println!("{report}");
    } else {
        println!(
            "{} instances in {} chunks. {}",
            report["instances"],
            report["chunks"],
            out.join("report.json").display()
        );
    }
    Ok(())
}

fn io(e: impl std::fmt::Display) -> ProtocolError {
    ProtocolError::new(ErrorCode::IoError, e.to_string())
}
fn failed(e: impl std::fmt::Display) -> ProtocolError {
    ProtocolError::new(ErrorCode::VerificationFailed, e.to_string())
}

fn write_rows(
    path: &Path,
    rows: impl IntoIterator<Item = serde_json::Value>,
) -> Result<(), ProtocolError> {
    let mut writer = BufWriter::new(File::create_new(path).map_err(io)?);
    for row in rows {
        serde_json::to_writer(&mut writer, &row).map_err(io)?;
        writer.write_all(b"\n").map_err(io)?;
    }
    writer.flush().map_err(io)
}

struct Pass {
    log: RunLog,
    events: Vec<Event>,
    order: Vec<[i32; 2]>,
    peak: u64,
    final_bytes: u64,
}

fn run_pass(
    dir: &Path,
    out: &Path,
    world: &WorldManifest,
    config: &StreamConfig,
    dispatch: Dispatch,
    replay: Option<&RunLog>,
) -> Result<Pass, ProtocolError> {
    let workers = if config.mode == RunMode::Bench { 3 } else { 1 };
    let mut sim = Simulation::new(dir, world, config, workers).map_err(failed)?;
    if let Err(e) = sim
        .execute(world, config, dispatch, replay)
        .and_then(|_| sim.drain(Duration::from_millis(config.timeout_ms)))
    {
        write_rows(
            &out.join("failure-events.jsonl"),
            sim.scheduler.events.iter().map(|e| json!(e)),
        )?;
        return Err(failed(e));
    }
    let final_bytes = sim.scheduler.usage().cpu_bytes;
    Ok(Pass {
        log: sim.log,
        events: sim.scheduler.events,
        order: sim.scheduler.read_order,
        peak: sim.scheduler.cpu_peak,
        final_bytes,
    })
}

/// Check the same start-cell texture was released and read again before recommit.
fn reloaded(events: &[Event], start: [i32; 2], textures: &BTreeSet<String>) -> bool {
    let mut reads = BTreeSet::new();
    let mut freed = BTreeSet::new();
    let mut committed = false;
    let mut evicted = false;
    let mut reread = false;
    for event in events.iter().filter(|e| e.chunk == start) {
        match event.op {
            "commit" if reread => return true,
            "commit" => committed = true,
            "evict" if committed => evicted = true,
            "read" if event.bytes > 0 => {
                if let Some(id) = event.asset.as_ref().filter(|id| textures.contains(*id)) {
                    reread |= freed.contains(id);
                    reads.insert(id);
                }
            }
            "release" if evicted => {
                if let Some(id) = event.asset.as_ref().filter(|id| reads.contains(*id)) {
                    freed.insert(id);
                }
            }
            _ => {}
        }
    }
    false
}

fn stream(
    world_file: &Path,
    out: &Path,
    dir: &Path,
    ticks: u64,
    cpu_budget: u64,
) -> Result<serde_json::Value, ProtocolError> {
    if ticks == 0 {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "expected a positive tick count",
        ));
    }
    fs::create_dir_all(out).map_err(io)?;
    if fs::read_dir(out).map_err(io)?.next().is_some() {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            "stream output directory must be empty",
        ));
    }
    let bake = vectis_baker::build_world(&WorldBuildRequest {
        world_file: world_file.to_path_buf(),
        build_dir: dir.to_path_buf(),
        full_rebake: false,
        compile_shaders: false,
    })?;
    let world = load_world_manifest(dir, Some(&bake.world_revision))?;
    let catalog = load_asset_catalog(dir, &bake.world_revision)?;
    let textures: BTreeSet<_> = catalog.textures.into_keys().collect();
    let meshes: BTreeSet<_> = catalog.geometries.into_keys().collect();
    let mut config = StreamConfig {
        mode: RunMode::Replay,
        seed: 42,
        radius: 1,
        max_chunks: 9,
        cpu_budget,
        gpu_budget: 0,
        timeout_ms: 10000,
        track: (1..=ticks)
            .map(|t| vectis_city::low_camera(t, ticks))
            .collect(),
    };
    let [x, y, z] = config.track[0];
    let origin = ChunkCoord::from_world_pos(DVec3::new(x, y, z), world.chunk_size);
    let start = [origin.x, origin.z];
    let first = run_pass(dir, out, &world, &config, Dispatch::ByDistance, None)?;
    let second = run_pass(dir, out, &world, &config, Dispatch::Shuffled(71), None)?;
    if first.order == second.order
        || first.order.iter().collect::<BTreeSet<_>>() != second.order.iter().collect()
    {
        return Err(failed(
            "replay passes did not complete the same chunks in different orders",
        ));
    }
    config.mode = RunMode::Bench;
    let bench = run_pass(dir, out, &world, &config, Dispatch::ByDistance, None)?;
    write_rows(
        &out.join("events.jsonl"),
        bench.events.iter().map(|e| json!(e)),
    )?;
    if !reloaded(&bench.events, start, &textures) {
        return Err(failed(
            "no start texture read, release, reread and recommit cycle observed",
        ));
    }
    let log_path = out.join("bench-log.json");
    fs::write(&log_path, serde_json::to_vec(&bench.log).map_err(io)?).map_err(io)?;
    let recorded = serde_json::from_slice(&fs::read(log_path).map_err(io)?).map_err(io)?;
    config.mode = RunMode::Replay;
    let replay = run_pass(
        dir,
        out,
        &world,
        &config,
        Dispatch::Shuffled(37),
        Some(&recorded),
    )?;
    let passes = [&first, &second, &bench, &replay];
    let cpu_peak = passes.iter().map(|p| p.peak).max().unwrap();
    let cpu_final = passes.iter().map(|p| p.final_bytes).max().unwrap();
    if cpu_peak == 0 || cpu_peak > cpu_budget || cpu_final != 0 {
        return Err(failed(format!(
            "CPU streaming budget failed: peak {cpu_peak}, final {cpu_final}, limit {cpu_budget}"
        )));
    }
    for (a, b) in first.log.ticks.iter().zip(&second.log.ticks) {
        if a != b {
            return Err(failed(format!(
                "replay divergence at tick {}: {a:?} vs {b:?}",
                a.tick
            )));
        }
    }
    write_rows(
        &out.join("hashes.jsonl"),
        (0..config.track.len()).map(|i| {
            json!({
                "tick": i+1, "first": first.log.ticks[i].hash, "second":second.log.ticks[i].hash,
                "bench":bench.log.ticks[i].hash, "replay": replay.log.ticks[i].hash,
            })
        }),
    )?;
    fs::write(
        out.join("stream-config.json"),
        serde_json::to_vec_pretty(&config).map_err(io)?,
    )
    .map_err(io)?;
    let report = json!({
        "revision":world.world_revision, "chunks":world.chunks.len(), "instances":world.entity_chunk_index.len(),
        "mesh_hashes":meshes,"texture_hashes":textures,"mesh_writes":bake.geometries_written,
        "cpu_budget":cpu_budget,"cpu_peak":cpu_peak,"cpu_final":cpu_final,
        "start":start, "ticks":ticks, "read_orders":[first.order,second.order],
        "max_chunks":config.max_chunks, "tick_hz":vectis_streaming::simulation::TICKS_PER_SECOND,
    });
    let partial = out.join("report.tmp");
    fs::write(&partial, serde_json::to_vec_pretty(&report).map_err(io)?).map_err(io)?;
    fs::rename(partial, out.join("report.json")).map_err(io)?;
    Ok(report)
}
