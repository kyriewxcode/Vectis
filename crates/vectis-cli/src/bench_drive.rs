//! V0.3 Driving Performance Benchmark (`vectis bench-drive`).
//!
//! Measures 1080p / 1440p driving frame timings along the identical recorded
//! trajectory with `--physics off` vs `--physics on`, exporting per-frame CSV,
//! per-frame JSONL, structured summary JSON, and a post-run visual diagnostic check.

#[cfg(not(feature = "jolt"))]
use super::drive_sim::{analytic_corridor_pose, is_sky_ground_collider};
use super::{
    drive_sim::{
        detect_actors, load_baked_instances, register_dynamic_visual_ids, DriveTrackFile,
        RecordedFramePose,
    },
    gpu, resolve_adapter_selection, Cli,
};
use anyhow::{ensure, Context, Result};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{BufWriter, Write},
    path::PathBuf,
    time::{Duration, Instant},
};
use vectis_math::Camera;
use vectis_protocol::DiagnosticChannel as Ch;
use vectis_render::scene::{Library, Sources};
use vectis_rhi_dx12::city::{FrameResult, Renderer, View};
use vectis_world::{load_asset_catalog, ChunkStaticInstance, WorldManifest};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum DrivePhysicsMode {
    Off,
    On,
}

#[derive(Debug, clap::Args)]
pub struct BenchDriveArgs {
    #[command(flatten)]
    pub appearance: super::gpu::Appearance,
    /// Path to the driving city `.vworld` file.
    #[arg(long, default_value = "examples/driving_city/world.vworld")]
    pub world: PathBuf,
    /// Optional 60 Hz recorded driving track JSON (defaults to `<world_dir>/tracks/v03_drive_track.json`).
    #[arg(long)]
    pub track: Option<PathBuf>,
    /// Empty output directory for CSV, JSONL, summary JSON, and diagnostic proof.
    #[arg(long)]
    pub out: PathBuf,
    #[arg(long, default_value_t = 1920)]
    pub width: u32,
    #[arg(long, default_value_t = 1080)]
    pub height: u32,
    #[arg(long, default_value_t = 1001, value_parser = clap::value_parser!(u64).range(120..=100000))]
    pub frames: u64,
    #[arg(long, default_value_t = 120, value_parser = clap::value_parser!(u64).range(0..=10000))]
    pub warmup: u64,
    /// Enable or disable live Jolt rigid-body/vehicle physics along the identical route.
    #[arg(long, value_enum, default_value_t = DrivePhysicsMode::On)]
    pub physics: DrivePhysicsMode,
}

#[derive(Debug, Clone, Serialize)]
struct DriveFrameRow {
    frame: u64,
    tick: u64,
    frame_ms: f64,
    cpu_ms: f64,
    gpu_ms: f64,
    queue_wait_ms: f64,
    physics_step_ms: f64,
    catchup_substeps: u32,
    missing_chunk_waits: u32,
    missing_chunk_stalls: u32,
    active_colliders: usize,
    visible: u32,
    instances: u32,
    triangles: u32,
    cpu_bytes: u64,
    gpu_bytes: u64,
    chunk_x: i32,
    chunk_z: i32,
    speed_mps: f64,
    passes: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize)]
struct MetricSummary {
    min: f64,
    p50: f64,
    p95: f64,
    p99: f64,
    max: f64,
    mean: f64,
}

fn summarize_metric(mut values: Vec<f64>) -> Result<MetricSummary> {
    ensure!(!values.is_empty(), "cannot summarize empty metric series");
    values.sort_by(|a, b| a.total_cmp(b));
    let n = values.len();
    let pct = |p: usize| -> f64 {
        let idx = (n * p).div_ceil(100).saturating_sub(1).min(n - 1);
        values[idx]
    };
    let mean = values.iter().sum::<f64>() / n as f64;
    Ok(MetricSummary {
        min: values[0],
        p50: pct(50),
        p95: pct(95),
        p99: pct(99),
        max: values[n - 1],
        mean,
    })
}

fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

#[repr(C)]
#[derive(Default)]
struct ProcessMemoryCounters {
    cb: u32,
    page_fault_count: u32,
    peak_working_set_size: usize,
    working_set_size: usize,
    quota_peak_paged_pool_usage: usize,
    quota_paged_pool_usage: usize,
    quota_peak_non_paged_pool_usage: usize,
    quota_non_paged_pool_usage: usize,
    pagefile_usage: usize,
    peak_pagefile_usage: usize,
}

#[link(name = "kernel32")]
extern "system" {
    fn K32GetProcessMemoryInfo(
        process: *mut core::ffi::c_void,
        ppsmemcounters: *mut ProcessMemoryCounters,
        cb: u32,
    ) -> i32;
}

fn process_memory_bytes() -> (u64, u64) {
    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        ..Default::default()
    };
    let ok = unsafe {
        let proc_handle = windows::Win32::System::Threading::GetCurrentProcess();
        K32GetProcessMemoryInfo(proc_handle.0, &mut counters, counters.cb)
    };
    if ok != 0 {
        (
            counters.working_set_size as u64,
            counters.peak_working_set_size as u64,
        )
    } else {
        (0, 0)
    }
}

fn build_view(args: &BenchDriveArgs, camera: Camera, tick: u64, capture: bool) -> View {
    let mut v = View::new(args.width, args.height, camera);
    args.appearance.apply(&mut v);
    v.weather = v.weather.at_tick(tick);
    v.capture = capture;
    v.lod_pixels = 32.0;
    v
}

fn resolve_ready(
    pending: &mut BTreeMap<u64, usize>,
    rows: &mut [DriveFrameRow],
    results: Vec<FrameResult>,
) -> Result<()> {
    for res in results {
        let t = res.telemetry;
        ensure!(t.dropped == 0, "GPU indirect command buffer overflow");
        if let Some(idx) = pending.remove(&t.frame) {
            let row = &mut rows[idx];
            row.gpu_ms = t.gpu_ms;
            row.visible = t.visible;
            row.instances = t.instances;
            row.triangles = t.triangles;
            row.passes = t
                .passes
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect();
        }
    }
    Ok(())
}

fn write_csv(path: &std::path::Path, rows: &[DriveFrameRow]) -> Result<()> {
    let mut w = BufWriter::new(File::create_new(path)?);
    writeln!(
        w,
        "frame,tick,frame_ms,cpu_ms,gpu_ms,queue_wait_ms,physics_step_ms,catchup_substeps,missing_chunk_waits,missing_chunk_stalls,active_colliders,visible,instances,triangles,cpu_bytes,gpu_bytes,chunk_x,chunk_z,speed_mps"
    )?;
    for r in rows {
        writeln!(
            w,
            "{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{},{},{},{},{},{},{},{},{:.6}",
            r.frame,
            r.tick,
            r.frame_ms,
            r.cpu_ms,
            r.gpu_ms,
            r.queue_wait_ms,
            r.physics_step_ms,
            r.catchup_substeps,
            r.missing_chunk_waits,
            r.missing_chunk_stalls,
            r.active_colliders,
            r.visible,
            r.instances,
            r.triangles,
            r.cpu_bytes,
            r.gpu_bytes,
            r.chunk_x,
            r.chunk_z,
            r.speed_mps
        )?;
    }
    w.flush()?;
    Ok(())
}

fn write_jsonl(path: &std::path::Path, rows: &[DriveFrameRow]) -> Result<()> {
    let mut w = BufWriter::new(File::create_new(path)?);
    for r in rows {
        serde_json::to_writer(&mut w, r)?;
        writeln!(w)?;
    }
    w.flush()?;
    Ok(())
}

fn run_diagnostic_check(
    renderer: &mut Renderer,
    args: &BenchDriveArgs,
    camera: Camera,
    tick: u64,
    vehicle_id: Option<&str>,
) -> Result<Value> {
    let mut v = build_view(args, camera, tick, true);
    v.channels = [Ch::Rgb, Ch::EntityId].into();
    if v.hi_z {
        renderer.capture(&v)?.verify()?;
    }
    let gpu = renderer.capture(&v)?;
    gpu.verify()?;
    let ids = gpu.ids()?;
    let fg = ids.iter().filter(|&&id| id != 0).count();
    ensure!(fg > 0, "empty diagnostic frame in bench-drive");

    let reference = renderer.capture(&View {
        reference: true,
        ..v.clone()
    })?;
    ensure!(
        reference.data[&Ch::EntityId] == gpu.data[&Ch::EntityId],
        "indirect vs CPU reference EntityId mismatch"
    );
    let max_rgb_error = reference.data[&Ch::Rgb]
        .iter()
        .zip(&gpu.data[&Ch::Rgb])
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    ensure!(
        max_rgb_error <= 1,
        "indirect vs CPU reference RGB error {max_rgb_error} > 1"
    );

    let sedan_picked = vehicle_id.is_some_and(|vid| {
        gpu.mapping
            .iter()
            .find(|(_, name)| name.as_str() == vid)
            .is_some_and(|(&short, _)| ids.contains(&short))
    });

    gpu.export(&v, &args.out.join("diagnostic"))?;
    Ok(json!({
        "camera": camera,
        "id_match": true,
        "max_rgb_error": max_rgb_error,
        "foreground_pixels": fg,
        "sedan_picked": sedan_picked,
        "indirect_gpu_ms": gpu.telemetry.gpu_ms,
        "path": "diagnostic",
    }))
}

struct PrerecordedTrajectory {
    init_records: Vec<vectis_protocol::SnapshotEntityRecord>,
    init_rots: BTreeMap<String, [f64; 4]>,
    poses: Vec<RecordedFramePose>,
    static_count: usize,
    dynamic_count: usize,
}

/// Pre-record the exact driving trajectory so `--physics off` renders the 100% identical
/// camera path and dynamic vehicle/wheel transforms with zero physics work in the timed loop.
#[cfg(feature = "jolt")]
fn prerecord_trajectory_jolt(
    manifest: &WorldManifest,
    instances: &[ChunkStaticInstance],
    track: &DriveTrackFile,
    count: u64,
) -> Result<PrerecordedTrajectory> {
    use crate::drive_sim::DriveSim;

    let mut sim = DriveSim::from_baked(manifest.clone(), instances.to_vec())?;
    sim.enter_vehicle()?;
    let (init_records, init_rots) = sim.initial_scene_records(true);
    let static_count = sim.static_visual_count(true);
    let dynamic_count = sim.dynamic_entity_count();

    let mut poses = Vec::with_capacity(count as usize);
    for i in 0..count {
        let track_tick = i % track.total_ticks;
        if i > 0 && track_tick == 0 {
            sim = DriveSim::from_baked(manifest.clone(), instances.to_vec())?;
            sim.enter_vehicle()?;
        }
        let inp = track.input_at_tick(track_tick);
        let t = sim.step_60hz("prerecord", Some(inp), None)?;
        let (dyn_ents, dyn_rots) = sim.interpolated_dynamic_updates(1.0);
        poses.push(RecordedFramePose {
            tick: i + 1,
            eye: sim.follow_cam.curr_eye,
            target: sim.follow_cam.curr_target,
            vehicle_pos: vectis_math::DVec3::from_array(t.vehicle_position),
            speed_mps: t.vehicle_speed_mps,
            chunk_coord: t.chunk_coord,
            dynamic_entities: dyn_ents,
            dynamic_rotations: dyn_rots,
        });
    }
    Ok(PrerecordedTrajectory {
        init_records,
        init_rots,
        poses,
        static_count,
        dynamic_count,
    })
}

#[cfg(not(feature = "jolt"))]
fn prerecord_trajectory_fallback(
    manifest: &WorldManifest,
    instances: &[ChunkStaticInstance],
    count: u64,
) -> PrerecordedTrajectory {
    let (vehicle_id, _) = detect_actors(instances);
    let vehicle_template = vehicle_id
        .as_deref()
        .and_then(|vid| instances.iter().find(|i| i.entity_id == vid));

    let mut init_records = Vec::new();
    let mut init_rots = BTreeMap::new();
    for inst in instances {
        if is_sky_ground_collider(&inst.entity_id) {
            continue;
        }
        init_records.push(inst.to_snapshot_record());
        if !vectis_protocol::is_identity_rotation(&inst.rotation) {
            init_rots.insert(inst.entity_id.clone(), inst.rotation);
        }
    }
    let poses: Vec<RecordedFramePose> = (0..count)
        .map(|i| {
            analytic_corridor_pose(
                i,
                count,
                manifest.chunk_size,
                &manifest.chunks,
                vehicle_template,
            )
        })
        .collect();
    let dynamic_count = usize::from(vehicle_template.is_some());
    let static_count = init_records.len().saturating_sub(dynamic_count);
    PrerecordedTrajectory {
        init_records,
        init_rots,
        poses,
        static_count,
        dynamic_count,
    }
}

#[cfg(feature = "jolt")]
#[allow(clippy::too_many_arguments)]
fn run_live_physics_loop(
    renderer: &mut Renderer,
    manifest: &WorldManifest,
    instances: &[ChunkStaticInstance],
    track: &DriveTrackFile,
    args: &BenchDriveArgs,
    aspect: f32,
) -> Result<(Vec<DriveFrameRow>, Camera, usize, usize, u64)> {
    use crate::drive_sim::DriveSim;

    // Warmup frames (excluded from measured stats).
    if args.warmup > 0 {
        let mut warm_sim = DriveSim::from_baked(manifest.clone(), instances.to_vec())?;
        warm_sim.enter_vehicle()?;
        for i in 0..args.warmup {
            let track_tick = i % track.total_ticks;
            let inp = track.input_at_tick(track_tick);
            let _ = warm_sim.step_60hz("warmup", Some(inp), None)?;
            let _ = renderer.take_ready()?;
            let (dyn_ents, dyn_rots) = warm_sim.interpolated_dynamic_updates(1.0);
            renderer.update_dynamic_instances(&dyn_ents, Some(&dyn_rots))?;
            let cam = warm_sim.follow_cam.camera(1.0, 57.0, aspect);
            let view = build_view(args, cam, i + 1, false);
            let fid = renderer.submitted() + 1;
            renderer.submit(fid, &view)?;
        }
        let _ = renderer.drain()?;
    }

    // Fresh deterministic DriveSim for the exact measured interval.
    let mut sim = DriveSim::from_baked(manifest.clone(), instances.to_vec())?;
    sim.enter_vehicle()?;
    let static_count = sim.static_visual_count(true);
    let dynamic_count = sim.dynamic_entity_count();
    let (init_dyn, init_rots) = sim.interpolated_dynamic_updates(1.0);
    renderer.update_dynamic_instances(&init_dyn, Some(&init_rots))?;

    let mut rows = Vec::with_capacity(args.frames as usize);
    let mut pending = BTreeMap::new();
    let mut last_camera = sim.follow_cam.camera(1.0, 57.0, aspect);
    let mut peak_ws = 0u64;
    let mut prev_instant = Instant::now();

    for i in 0..args.frames {
        let track_tick = i % track.total_ticks;
        if i > 0 && track_tick == 0 {
            sim = DriveSim::from_baked(manifest.clone(), instances.to_vec())?;
            sim.enter_vehicle()?;
        }
        let inp = track.input_at_tick(track_tick);
        let prev_wait = renderer.queue_wait();

        let t = sim.step_60hz("bench_drive", Some(inp), None)?;
        let ready_before = renderer.take_ready()?;
        resolve_ready(&mut pending, &mut rows, ready_before)?;

        let (dyn_ents, dyn_rots) = sim.interpolated_dynamic_updates(1.0);
        renderer.update_dynamic_instances(&dyn_ents, Some(&dyn_rots))?;

        let cam = sim.follow_cam.camera(1.0, 57.0, aspect);
        last_camera = cam;
        let view = build_view(args, cam, i + 1, false);
        let fid = renderer.submitted() + 1;
        let mem = renderer.memory();
        renderer.submit(fid, &view)?;

        let ready_after = renderer.take_ready()?;
        let now = Instant::now();
        let queue_wait = renderer.queue_wait() - prev_wait;
        let wall = now.duration_since(prev_instant);
        prev_instant = now;

        let wall_ms = ms(wall);
        let catchup = ((wall_ms / (1000.0 / 60.0)).floor() as u32).saturating_sub(1);
        let (ws, pws) = process_memory_bytes();
        peak_ws = peak_ws.max(pws);

        let idx = rows.len();
        rows.push(DriveFrameRow {
            frame: fid,
            tick: i + 1,
            frame_ms: wall_ms,
            cpu_ms: ms(wall.saturating_sub(queue_wait)),
            gpu_ms: 0.0,
            queue_wait_ms: ms(queue_wait),
            physics_step_ms: t.physics_step_ms,
            catchup_substeps: catchup,
            missing_chunk_waits: 0,
            missing_chunk_stalls: 0,
            active_colliders: t.active_colliders,
            visible: 0,
            instances: 0,
            triangles: 0,
            cpu_bytes: ws,
            gpu_bytes: mem.bytes + renderer.mesh_bytes() + renderer.dxr_bytes(),
            chunk_x: t.chunk_coord[0],
            chunk_z: t.chunk_coord[1],
            speed_mps: t.vehicle_speed_mps,
            passes: BTreeMap::new(),
        });
        pending.insert(fid, idx);
        resolve_ready(&mut pending, &mut rows, ready_after)?;
    }

    let drained = renderer.drain()?;
    resolve_ready(&mut pending, &mut rows, drained)?;
    ensure!(
        pending.is_empty(),
        "unresolved GPU frame timestamps remaining: {}",
        pending.len()
    );
    Ok((rows, last_camera, static_count, dynamic_count, peak_ws))
}

fn run_physics_off_loop(
    renderer: &mut Renderer,
    poses: &[RecordedFramePose],
    args: &BenchDriveArgs,
    aspect: f32,
) -> Result<(Vec<DriveFrameRow>, Camera, u64)> {
    // Warmup frames (excluded from measured stats).
    if args.warmup > 0 {
        for i in 0..args.warmup {
            let pose = &poses[(i as usize) % poses.len()];
            let _ = renderer.take_ready()?;
            renderer
                .update_dynamic_instances(&pose.dynamic_entities, Some(&pose.dynamic_rotations))?;
            let cam = Camera::look_at(pose.eye, pose.target, 57.0, aspect);
            let view = build_view(args, cam, i + 1, false);
            let fid = renderer.submitted() + 1;
            renderer.submit(fid, &view)?;
        }
        let _ = renderer.drain()?;
    }

    let mut rows = Vec::with_capacity(args.frames as usize);
    let mut pending = BTreeMap::new();
    let mut last_camera = Camera::look_at(poses[0].eye, poses[0].target, 57.0, aspect);
    let mut peak_ws = 0u64;
    let mut prev_instant = Instant::now();

    for i in 0..args.frames {
        let pose = &poses[(i as usize) % poses.len()];
        let prev_wait = renderer.queue_wait();

        let ready_before = renderer.take_ready()?;
        resolve_ready(&mut pending, &mut rows, ready_before)?;

        renderer.update_dynamic_instances(&pose.dynamic_entities, Some(&pose.dynamic_rotations))?;

        let cam = Camera::look_at(pose.eye, pose.target, 57.0, aspect);
        last_camera = cam;
        let view = build_view(args, cam, i + 1, false);
        let fid = renderer.submitted() + 1;
        let mem = renderer.memory();
        renderer.submit(fid, &view)?;

        let ready_after = renderer.take_ready()?;
        let now = Instant::now();
        let queue_wait = renderer.queue_wait() - prev_wait;
        let wall = now.duration_since(prev_instant);
        prev_instant = now;

        let wall_ms = ms(wall);
        let (ws, pws) = process_memory_bytes();
        peak_ws = peak_ws.max(pws);

        let idx = rows.len();
        rows.push(DriveFrameRow {
            frame: fid,
            tick: i + 1,
            frame_ms: wall_ms,
            cpu_ms: ms(wall.saturating_sub(queue_wait)),
            gpu_ms: 0.0,
            queue_wait_ms: ms(queue_wait),
            physics_step_ms: 0.0,
            catchup_substeps: 0,
            missing_chunk_waits: 0,
            missing_chunk_stalls: 0,
            active_colliders: 0,
            visible: 0,
            instances: 0,
            triangles: 0,
            cpu_bytes: ws,
            gpu_bytes: mem.bytes + renderer.mesh_bytes() + renderer.dxr_bytes(),
            chunk_x: pose.chunk_coord[0],
            chunk_z: pose.chunk_coord[1],
            speed_mps: pose.speed_mps,
            passes: BTreeMap::new(),
        });
        pending.insert(fid, idx);
        resolve_ready(&mut pending, &mut rows, ready_after)?;
    }

    let drained = renderer.drain()?;
    resolve_ready(&mut pending, &mut rows, drained)?;
    ensure!(
        pending.is_empty(),
        "unresolved GPU frame timestamps remaining: {}",
        pending.len()
    );
    Ok((rows, last_camera, peak_ws))
}

pub fn execute(cli: &Cli, args: &BenchDriveArgs) -> Result<()> {
    #[cfg(not(feature = "jolt"))]
    if args.physics == DrivePhysicsMode::On {
        return Err(super::drive_sim::jolt_unavailable_error());
    }

    ensure!(
        cli.no_debug_layer && !cli.gbv,
        "bench-drive requires --no-debug-layer and no GBV"
    );
    ensure!(
        cli.adapter_luid.is_some(),
        "bench-drive requires an explicit --adapter-luid"
    );
    ensure!(
        args.width > 0 && args.height > 0 && args.frames >= 120,
        "invalid bench-drive sample parameters"
    );

    let launch = Instant::now();
    gpu::fresh(&args.out)?;
    let build_dir = args.out.join("build");
    let manifest = gpu::bake(&args.world, &build_dir)?;
    let instances = load_baked_instances(&build_dir, &manifest)?;
    let _catalog = load_asset_catalog(&build_dir, &manifest.world_revision)?;

    let track_path = args
        .track
        .clone()
        .or_else(|| DriveTrackFile::default_path_for_world(&args.world))
        .context("could not locate v03_drive_track.json; specify --track")?;
    let _track = DriveTrackFile::load(&track_path)?;

    let (vehicle_id, character_id) = detect_actors(&instances);
    let adapter = resolve_adapter_selection(cli.adapter.as_deref(), cli.adapter_luid.as_deref())?;
    let mut library = Library::open(&build_dir, &manifest)?;
    register_dynamic_visual_ids(&mut library, vehicle_id.as_deref(), character_id.as_deref());
    let mut renderer = Renderer::new(library, &adapter, false, false, 256 << 20)?;
    ensure!(
        !renderer.adapter().is_software,
        "bench-drive requires a hardware GPU"
    );

    let aspect = args.width as f32 / args.height as f32;
    let preparation_ms = ms(launch.elapsed());

    let (rows, last_camera, static_count, dynamic_count, peak_ws, physics_backend_meta) = match args
        .physics
    {
        DrivePhysicsMode::On => {
            #[cfg(feature = "jolt")]
            {
                let boot =
                    crate::drive_sim::DriveSim::from_baked(manifest.clone(), instances.clone())?;
                let (init_records, init_rots) = boot.initial_scene_records(true);
                renderer.update_with_rotations(
                    &init_records,
                    &init_rots,
                    &manifest.chunks,
                    &Sources::default(),
                )?;
                drop(boot);

                let (rows, cam, sc, dc, pws) = run_live_physics_loop(
                    &mut renderer,
                    &manifest,
                    &instances,
                    &_track,
                    args,
                    aspect,
                )?;
                (
                    rows,
                    cam,
                    sc,
                    dc,
                    pws,
                    json!(crate::drive_sim::DriveSim::backend_metadata()),
                )
            }
            #[cfg(not(feature = "jolt"))]
            {
                unreachable!("checked above")
            }
        }
        DrivePhysicsMode::Off => {
            #[cfg(feature = "jolt")]
            let traj = prerecord_trajectory_jolt(&manifest, &instances, &_track, args.frames)?;
            #[cfg(not(feature = "jolt"))]
            let traj = prerecord_trajectory_fallback(&manifest, &instances, args.frames);

            renderer.update_with_rotations(
                &traj.init_records,
                &traj.init_rots,
                &manifest.chunks,
                &Sources::default(),
            )?;
            let (rows, cam, pws) = run_physics_off_loop(&mut renderer, &traj.poses, args, aspect)?;
            (
                rows,
                cam,
                traj.static_count,
                traj.dynamic_count,
                pws,
                json!({"backend_name": "disabled", "available": false}),
            )
        }
    };

    let sample_view = build_view(args, last_camera, args.frames, false);
    let render_path = renderer.render_path(&sample_view);
    let diag = run_diagnostic_check(
        &mut renderer,
        args,
        last_camera,
        args.frames,
        vehicle_id.as_deref(),
    )?;
    let _ = renderer.drain()?;
    let messages = renderer.messages();
    ensure!(
        messages.is_empty(),
        "bench-drive DX12 diagnostics: {messages:?}"
    );

    write_csv(&args.out.join("frames.csv"), &rows)?;
    write_jsonl(&args.out.join("frames.jsonl"), &rows)?;

    let whole_frame_ms = summarize_metric(rows.iter().map(|r| r.frame_ms).collect())?;
    let cpu_frame_ms = summarize_metric(rows.iter().map(|r| r.cpu_ms).collect())?;
    let gpu_frame_ms = summarize_metric(rows.iter().map(|r| r.gpu_ms).collect())?;
    let queue_wait_ms = summarize_metric(rows.iter().map(|r| r.queue_wait_ms).collect())?;
    let physics_step_ms = summarize_metric(rows.iter().map(|r| r.physics_step_ms).collect())?;

    let frames_over_8_33_ms = rows.iter().filter(|r| r.frame_ms > 8.33).count();
    let frames_over_16_67_ms = rows.iter().filter(|r| r.frame_ms > 16.67).count();
    let catchup_substeps_total: u64 = rows.iter().map(|r| u64::from(r.catchup_substeps)).sum();
    let catchup_substeps_max = rows.iter().map(|r| r.catchup_substeps).max().unwrap_or(0);
    let missing_chunk_waits: u64 = rows.iter().map(|r| u64::from(r.missing_chunk_waits)).sum();
    let missing_chunk_stalls: u64 = rows.iter().map(|r| u64::from(r.missing_chunk_stalls)).sum();
    let active_collider_count = rows.iter().map(|r| r.active_colliders).max().unwrap_or(0);
    let peak_gpu_bytes = rows
        .iter()
        .map(|r| r.gpu_bytes)
        .max()
        .unwrap_or(0)
        .max(renderer.memory().peak);
    let peak_cpu_bytes = rows
        .iter()
        .map(|r| r.cpu_bytes)
        .max()
        .unwrap_or(0)
        .max(peak_ws);

    let summary = json!({
        "adapter": renderer.adapter(),
        "dxc": renderer.dxc(),
        "world": args.world,
        "track": track_path,
        "revision": manifest.world_revision,
        "build": {
            "package": env!("CARGO_PKG_VERSION"),
            "profile": if cfg!(debug_assertions) { "debug" } else { "release" },
            "shader": vectis_world::sha256_hex(include_bytes!("../../../shaders/city.hlsl")),
        },
        "width": args.width,
        "height": args.height,
        "frames": rows.len(),
        "warmup_frames": args.warmup,
        "physics_mode": args.physics,
        "physics_enabled": args.physics == DrivePhysicsMode::On,
        "physics_backend": physics_backend_meta,
        "appearance": args.appearance,
        "path": render_path,
        "preparation_ms": preparation_ms,
        "debug_layer": false,
        "gpu_validation": false,
        "whole_frame_ms": whole_frame_ms,
        "frames_over_8_33_ms": frames_over_8_33_ms,
        "frames_over_16_67_ms": frames_over_16_67_ms,
        "cpu_frame_ms": cpu_frame_ms,
        "gpu_frame_ms": gpu_frame_ms,
        "queue_wait_ms": queue_wait_ms,
        "physics_step_ms": physics_step_ms,
        "catchup_substeps_total": catchup_substeps_total,
        "catchup_substeps_max": catchup_substeps_max,
        "missing_chunk_waits": missing_chunk_waits,
        "missing_chunk_stalls": missing_chunk_stalls,
        "active_collider_count": active_collider_count,
        "static_instance_count": static_count,
        "dynamic_instance_count": dynamic_count,
        "peak_cpu_bytes": peak_cpu_bytes,
        "peak_gpu_bytes": peak_gpu_bytes,
        "final_gpu_bytes": renderer.memory().bytes,
        "target_ms": 8.33,
        "p99_gap_ms": whole_frame_ms.p99 - 8.33,
        "target_met": whole_frame_ms.p99 <= 8.33,
        "diagnostic": diag,
        "debug_messages": messages,
    });

    let serialized = serde_json::to_vec_pretty(&summary)?;
    fs::write(args.out.join("summary.json"), &serialized)?;
    fs::write(args.out.join("report.json"), &serialized)?;

    if cli.json {
        println!("{summary}");
    } else {
        println!(
            "{}  physics={:?}  {}x{}  P50={:.3}ms P95={:.3}ms P99={:.3}ms max={:.3}ms  phys_P99={:.4}ms  >8.33ms={}  {} frames",
            renderer.adapter().name,
            args.physics,
            args.width,
            args.height,
            whole_frame_ms.p50,
            whole_frame_ms.p95,
            whole_frame_ms.p99,
            whole_frame_ms.max,
            physics_step_ms.p99,
            frames_over_8_33_ms,
            rows.len()
        );
    }
    Ok(())
}
