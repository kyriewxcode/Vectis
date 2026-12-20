//! High/low Streaming City benchmark. Storage preparation, first frame, warmup
//! and reference captures are deliberately outside the measured interval.
use super::{flight::Flight, gpu, Cli};
use anyhow::{ensure, Context, Result};
use clap::ValueEnum;
use serde::Serialize;
use serde_json::{json, Value};
use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    time::{Duration, Instant},
};
use vectis_math::{Camera, DVec3};
use vectis_protocol::DiagnosticChannel as Ch;
use vectis_render::metrics::{CpuStages, Frame, Samples, Stats};

mod profile;
use vectis_rhi_dx12::city::{FrameResult, View};

#[derive(Clone, Copy, Debug, Serialize, ValueEnum, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Scenario {
    High,
    Low,
}
#[derive(Clone, Copy, Debug, Serialize, ValueEnum, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Cache {
    Cold,
    Warm,
}

#[derive(clap::Args, Debug)]
pub struct Bench {
    #[command(flatten)]
    appearance: super::gpu::Appearance,
    #[arg(long)]
    world: PathBuf,
    #[arg(long)]
    out: PathBuf,
    #[arg(long)]
    scenario: Scenario,
    #[arg(long)]
    cache: Cache,
    #[arg(long, default_value_t = 1920)]
    width: u32,
    #[arg(long, default_value_t = 1080)]
    height: u32,
    #[arg(long,default_value_t=1001,value_parser=clap::value_parser!(u64).range(120..=100000))]
    frames: u64,
    #[arg(long)]
    cpu_budget: Option<u64>,
    #[arg(long)]
    gpu_budget: Option<u64>,
    /// Optional perspective camera waypoint track JSON (e.g. Bistro descent_track.json).
    #[arg(long)]
    track: Option<PathBuf>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct TrackWaypoint {
    t_norm: f64,
    eye: [f64; 3],
    target: [f64; 3],
    #[serde(default)]
    up: Option<[f64; 3]>,
    #[serde(default)]
    fov_y_deg: Option<f32>,
    #[serde(default)]
    near: Option<f32>,
    #[serde(default)]
    far: Option<f32>,
}

#[derive(Debug, Clone, serde::Deserialize)]
struct CameraTrack {
    #[serde(default)]
    name: Option<String>,
    waypoints: Vec<TrackWaypoint>,
}

impl CameraTrack {
    fn load(path: &Path) -> Result<Self> {
        let raw = fs::read_to_string(path)
            .with_context(|| format!("reading camera track {}", path.display()))?;
        let mut track: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parsing camera track {}", path.display()))?;
        ensure!(
            !track.waypoints.is_empty(),
            "camera track {} has no waypoints",
            path.display()
        );
        track
            .waypoints
            .sort_by(|a, b| a.t_norm.total_cmp(&b.t_norm));
        Ok(track)
    }

    fn sample(&self, i: u64, n: u64) -> ([f64; 3], [f64; 3], [f64; 3], f32, f32, f32) {
        let t = if n <= 1 {
            0.0
        } else {
            (i as f64 / (n - 1) as f64).clamp(0.0, 1.0)
        };
        let wps = &self.waypoints;
        if wps.len() == 1 || t <= wps[0].t_norm {
            let w = &wps[0];
            return (
                w.eye,
                w.target,
                w.up.unwrap_or([0.0, 1.0, 0.0]),
                w.fov_y_deg.unwrap_or(50.0),
                w.near.unwrap_or(0.25),
                w.far.unwrap_or(2048.0),
            );
        }
        let last = wps.last().unwrap();
        if t >= last.t_norm {
            return (
                last.eye,
                last.target,
                last.up.unwrap_or([0.0, 1.0, 0.0]),
                last.fov_y_deg.unwrap_or(50.0),
                last.near.unwrap_or(0.25),
                last.far.unwrap_or(2048.0),
            );
        }
        let mut idx = 0usize;
        while idx + 2 < wps.len() && wps[idx + 1].t_norm < t {
            idx += 1;
        }
        let a = &wps[idx];
        let b = &wps[idx + 1];
        let span = (b.t_norm - a.t_norm).max(1e-9);
        let u = ((t - a.t_norm) / span).clamp(0.0, 1.0);
        let lerp3 = |p: [f64; 3], q: [f64; 3]| {
            [
                p[0] + (q[0] - p[0]) * u,
                p[1] + (q[1] - p[1]) * u,
                p[2] + (q[2] - p[2]) * u,
            ]
        };
        let lerp_f32 = |p: f32, q: f32| p + (q - p) * u as f32;
        (
            lerp3(a.eye, b.eye),
            lerp3(a.target, b.target),
            lerp3(
                a.up.unwrap_or([0.0, 1.0, 0.0]),
                b.up.unwrap_or([0.0, 1.0, 0.0]),
            ),
            lerp_f32(a.fov_y_deg.unwrap_or(50.0), b.fov_y_deg.unwrap_or(50.0)),
            lerp_f32(a.near.unwrap_or(0.25), b.near.unwrap_or(0.25)),
            lerp_f32(a.far.unwrap_or(2048.0), b.far.unwrap_or(2048.0)),
        )
    }

    fn position(&self, i: u64, n: u64) -> DVec3 {
        let (eye, ..) = self.sample(i, n);
        DVec3::new(eye[0], eye[1], eye[2])
    }

    fn view(&self, i: u64, n: u64, width: u32, height: u32) -> Result<View> {
        let (eye, target, up, fov_y_deg, near, far) = self.sample(i, n);
        let pc = vectis_protocol::PerspectiveCamera {
            eye,
            target,
            up: [up[0] as f32, up[1] as f32, up[2] as f32],
            fov_y_deg,
            near,
            far,
        };
        let camera = pc
            .to_math_camera(width, height)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut v = View::new(width, height, camera);
        v.capture = false;
        v.lod_pixels = 32.;
        Ok(v)
    }
}
fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.
}
fn write_rows<T: Serialize>(path: &Path, rows: &[T]) -> Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    for r in rows {
        serde_json::to_writer(&mut out, r)?;
        writeln!(out)?;
    }
    out.flush()?;
    Ok(())
}

impl Scenario {
    pub fn position(self, i: u64, n: u64) -> DVec3 {
        let [x, y, z] = match self {
            Self::Low => vectis_city::low_camera(i + 1, n),
            Self::High => vectis_city::high_camera(i + 1, n),
        };
        DVec3::new(x, y, z)
    }
    pub fn view(self, i: u64, n: u64, width: u32, height: u32) -> View {
        let eye = self.position(i, n);
        let offset = match self {
            Self::Low => {
                let leg = (i.min(n - 2) * 4) / (n - 1);
                let step = if leg.is_multiple_of(2) { 24. } else { -24. };
                DVec3::new(step, -8., step)
            }
            Self::High => DVec3::new(0., -1., 0.),
        };
        let camera = Camera::look_at(eye, eye + offset, 60., width as f32 / height as f32);
        let mut v = View::new(width, height, camera);
        v.capture = false;
        v.lod_pixels = 32.;
        v
    }
}
fn resolve(samples: &mut Samples, results: Vec<FrameResult>) -> Result<()> {
    for result in results {
        let t = result.telemetry;
        ensure!(t.dropped == 0, "GPU command buffer overflow");
        samples.resolve(t.frame, |r| {
            r.gpu_ms = t.gpu_ms;
            r.passes = t
                .passes
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect();
            r.visible = t.visible;
            r.triangles = t.triangles;
            r.occlusion = t.occlusion;
            r.mesh = t.mesh;
            r.dxr = t.dxr;
            r.near = t.near;
            r.instances = t.instances;
            r.fence = t.fence;
            r.frequency = t.frequency;
        })?;
    }
    Ok(())
}

// The diagonal route covers four 1792 m legs on each axis. A fixed 18-step
// lead can jump over the next cell on short flights. Stop at the first step
// reaching half a cell or at the usual 18-step limit, whichever comes first.
fn prefetch_steps(frames: u64) -> u64 {
    frames
        .saturating_sub(1)
        .div_ceil(4 * 1792 / 128)
        .clamp(1, 18)
}

fn run_frames(
    f: &mut Flight,
    b: &Bench,
    track: Option<&CameraTrack>,
    n: u64,
) -> Result<Vec<Frame>> {
    let mut samples = Samples::default();
    let mut previous = Instant::now();
    for i in 0..n {
        let view_start = Instant::now();
        let mut v = if let Some(tr) = track {
            tr.view(i, b.frames, b.width, b.height)?
        } else {
            b.scenario.view(i, b.frames, b.width, b.height)
        };
        b.appearance.apply(&mut v);
        f.apply_world_lighting(&mut v, b.appearance.sun_angular_radius.is_none());
        // Repeat the same weather clock on warmup and measured flights.
        v.weather = v.weather.at_tick(i);
        let p = v.camera.position;
        let next_i = (i + prefetch_steps(b.frames)).min(b.frames - 1);
        let predicted = if let Some(tr) = track {
            tr.position(next_i, b.frames)
        } else {
            b.scenario.position(next_i, b.frames)
        };
        let tick = f.tick + 1;
        let prev_wait = f.renderer.queue_wait();
        let stream_start = Instant::now();
        let step = f.step(tick, p, predicted)?;
        let submit_start = Instant::now();
        let frame = f.renderer.submitted() + 1;
        let before = f.renderer.memory();
        f.renderer.submit(frame, &v)?;
        let collect_start = Instant::now();
        f.record()?;
        let ready = f.renderer.take_ready()?;
        let now = Instant::now();
        let queue_wait = f.renderer.queue_wait() - prev_wait;
        let wall = now.duration_since(previous);
        samples.start(Frame {
            cpu_stages_ms: Some(CpuStages {
                // The existing frame clock includes processing the preceding sample.
                bookkeeping: ms(view_start - previous),
                view: ms(stream_start - view_start),
                streaming: ms((submit_start - stream_start).saturating_sub(step.wait)),
                submit: ms((collect_start - submit_start).saturating_sub(queue_wait)),
                collect_results: ms(now - collect_start),
            }),
            frame,
            tick,
            cpu_ms: ms(wall.saturating_sub(step.wait + queue_wait)),
            queue_wait_ms: ms(queue_wait),
            frame_ms: ms(wall),
            wait_ms: ms(step.wait),
            chunks: step.chunks,
            missing: step.missing,
            cpu_bytes: step.cpu_bytes,
            gpu_bytes: before.bytes,
            camera: step.camera,
            position: [p.x, p.y, p.z],
            upload_bytes: step.uploads,
            retiring_bytes: before.pending,
            ..Default::default()
        })?;
        previous = now;
        resolve(&mut samples, ready)?;
    }
    resolve(&mut samples, f.renderer.drain()?)?;
    f.record()?;
    samples.finish(n as usize)
}

pub(super) fn check_cycle(events: &[Value]) -> Result<String> {
    let mut cycle = std::collections::BTreeMap::<String, usize>::new();
    for event in events.iter().filter(|e| e["chunk"] == json!([0, 0])) {
        let Some(hash) = event["asset"].as_str() else {
            continue;
        };
        let phase = cycle.entry(hash.to_owned()).or_default();
        let op = event["op"].as_str().unwrap_or("");
        if event["bytes"].as_u64().unwrap_or(0) == 0 {
            continue;
        }
        match (*phase, op) {
            (0, "read") | (1, "upload") | (3, "read") => *phase += 1,
            (2, "release") => {
                ensure!(
                    event["completed"].as_u64().context("missing completion")?
                        >= event["fence"].as_u64().context("missing fence")?,
                    "premature descriptor release"
                );
                *phase += 1;
            }
            (4, "upload") => return Ok(hash.to_owned()),
            _ => {}
        }
    }
    anyhow::bail!("no physical texture eviction and reload at (0,0)")
}

fn diagnostic(f: &mut Flight, b: &Bench, track: Option<&CameraTrack>) -> Result<Value> {
    let mut v = if let Some(tr) = track {
        tr.view(b.frames - 1, b.frames, b.width, b.height)?
    } else {
        let mut v = b.scenario.view(b.frames - 1, b.frames, b.width, b.height);
        // Return to the initial viewing direction for a reproducible comparison.
        if b.scenario == Scenario::Low {
            v = b.scenario.view(0, b.frames, b.width, b.height);
        }
        v
    };
    b.appearance.apply(&mut v);
    f.apply_world_lighting(&mut v, b.appearance.sun_angular_radius.is_none());
    v.capture = true;
    v.channels = [Ch::Rgb, Ch::EntityId].into();
    if v.hi_z {
        f.renderer.capture(&v)?.verify()?;
    }
    let gpu = f.renderer.capture(&v)?;
    gpu.verify()?;
    let ids = gpu.ids()?;
    ensure!(ids.iter().any(|&id| id > 0), "empty diagnostic frame");
    let reference = f.renderer.capture(&View {
        reference: true,
        ..v.clone()
    })?;
    ensure!(
        reference.data[&Ch::EntityId] == gpu.data[&Ch::EntityId],
        "frustum reference ID mismatch"
    );
    let error = reference.data[&Ch::Rgb]
        .iter()
        .zip(&gpu.data[&Ch::Rgb])
        .map(|(a, b)| a.abs_diff(*b))
        .max()
        .unwrap_or(0);
    ensure!(error <= 1, "reference RGB error {error}");
    gpu.export(&v, &b.out.join("diagnostic"))?;
    Ok(
        json!({"camera":v.camera,"indirect":gpu.telemetry,"reference":reference.telemetry,"max_rgb_error":error,
        "id_match":true,"foreground_pixels":ids.iter().filter(|&&i|i!=0).count(),"path":"diagnostic"}),
    )
}

fn quality(a: &super::gpu::Appearance) -> Value {
    json!({
        "pipeline": "ggx-metallic-roughness",
        "exposure": a.exposure.unwrap_or(1.0),
        "vertical_fov_deg": 60.0,
        "lod_pixels": 32.0,
        "tone_curve": "ACES fitted / sRGB",
        "culling": if a.hi_z { "frustum + two-phase Hi-Z" } else { "current frustum" },
        "environment": if a.physical_sky { "single-scattering atmosphere" } else { "analytic grid and horizon" },
        "hi_z": a.hi_z,
        "cascaded_shadows": a.shadows,
        "physical_sky": a.physical_sky,
        "fxaa": a.fxaa,
        "shading_mode": a.shading_mode.as_deref().unwrap_or("pbr"),
        "local_lights": !a.no_local_lights,
        "soft_shadows": a.soft_shadows,
        "sun_angular_radius_deg": a.sun_angular_radius,
        "local_shadows": a.local_shadows,
        "ibl_mode": a.ibl_mode.as_deref().unwrap_or("split_sum"),
        "requested": a,
        "hud": false,
        "samples": 1
    })
}

fn rendering_stats(rows: &[Frame]) -> Value {
    let pages = rows.iter().filter_map(|r| r.mesh.as_ref());
    let rays = rows.iter().filter_map(|r| r.dxr);
    let tracked = rows.iter().map(|r| {
        r.gpu_bytes
            + r.mesh.as_ref().map_or(0, |m| m.resident_bytes)
            + r.dxr.map_or(0, |d| d.resident_bytes)
    });
    let triangles = rows
        .iter()
        .map(|r| {
            let count = r
                .mesh
                .as_ref()
                .map(|m| m.triangles)
                .or_else(|| r.occlusion.map(|o| o.triangles))
                .unwrap_or(r.triangles);
            u64::from(count)
        })
        .sum::<u64>();
    json!({
        "meshlets":pages.clone().map(|m|u64::from(m.meshlets)).sum::<u64>(),
        "culled_meshlets":pages.clone().map(|m|u64::from(m.culled)).sum::<u64>(),
        "occluded_meshlets":pages.clone().map(|m|u64::from(m.occluded_meshlets)).sum::<u64>(),
        "rendered_triangles":triangles,
        "page_uploads":pages.clone().map(|m|u64::from(m.uploads)).sum::<u64>(),
        "page_evictions":pages.clone().map(|m|u64::from(m.evictions)).sum::<u64>(),
        "page_reuploads":pages.clone().map(|m|u64::from(m.reuploads)).sum::<u64>(),
        "page_read_bytes":pages.clone().map(|m|m.read_bytes).sum::<u64>(),
        "page_peak_bytes":pages.clone().map(|m|m.resident_bytes).max(),
        "fallback_frames":pages.filter(|m| m.fallback_instances>0).count(),
        "dxr_rebuilds":rays.clone().filter(|d| d.rebuilt).count(),
        "dxr_peak_bytes":rays.map(|d|d.resident_bytes).max(),
        "scene_pages_dxr_peak_bytes":tracked.max(),
    })
}
impl Cache {
    fn warmup(self, n: u64) -> u64 {
        match self {
            Cache::Cold => 0,
            Cache::Warm => n,
        }
    }
}
pub fn execute(cli: &Cli, b: &Bench) -> Result<()> {
    b.appearance
        .options()
        .validate()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        cli.no_debug_layer && !cli.gbv,
        "benchmark requires --no-debug-layer and no GBV"
    );
    ensure!(
        cli.adapter_luid.is_some(),
        "benchmark requires an explicit --adapter-luid"
    );
    ensure!(
        b.width > 0 && b.height > 0 && b.frames >= 120,
        "invalid sample request"
    );
    let launch = Instant::now();
    let track = b.track.as_deref().map(CameraTrack::load).transpose()?;
    gpu::fresh(&b.out)?;
    let dir = b.out.join("build");
    let w = gpu::bake(&b.world, &dir)?;
    let total = w.entity_chunk_index.len();
    if track.is_none() {
        ensure!(
            w.chunks.len() == 64 && total >= 10000,
            "use city generate --instances 10000"
        );
    } else {
        ensure!(total > 0, "empty world");
    }
    let catalog = vectis_world::load_asset_catalog(&dir, &w.world_revision)?;
    let meshes = catalog
        .geometries
        .keys()
        .chain(
            w.dependencies
                .iter()
                .filter(|d| d.kind == "lod_geometry")
                .map(|d| &d.sha256),
        )
        .collect::<BTreeSet<_>>()
        .len();
    let texture_bytes = catalog
        .textures
        .values()
        .map(|t| t.decoded_bytes)
        .sum::<u64>();
    let geom_bytes = catalog
        .geometries
        .values()
        .map(|g| g.decoded_bytes)
        .sum::<u64>();
    let high = b.scenario == Scenario::High || track.is_some();
    let detailed = geom_bytes > 32768;
    let cpu_budget = b.cpu_budget.unwrap_or_else(|| {
        if track.is_some() {
            (texture_bytes + geom_bytes)
                .saturating_add(512 << 20)
                .max(512 << 20)
        } else {
            match (high, detailed) {
                (true, _) => 16 << 20,
                (false, true) => 8 << 20,
                (false, false) => 1152 << 10,
            }
        }
    });
    let gpu_budget = b.gpu_budget.unwrap_or_else(|| {
        if track.is_some() {
            gpu::auto_gpu_budget(&dir, &w, 4 << 30)
        } else {
            match (high, detailed) {
                (_, true) => 96 << 20,
                (true, false) => 32 << 20,
                (false, false) => 8 << 20,
            }
        }
    });
    let engine = gpu::renderer(cli, &w, &dir, gpu_budget)?;
    ensure!(
        !engine.adapter().is_software,
        "performance benchmark requires hardware"
    );
    let mut requested = if let Some(ref tr) = track {
        tr.view(0, b.frames, b.width, b.height)?
    } else {
        b.scenario.view(0, b.frames, b.width, b.height)
    };
    b.appearance.apply_world(&mut requested, &w);
    let path = engine.render_path(&requested);
    let mut flight = Flight::new(engine, &dir, &w, high, cpu_budget, gpu_budget)?;
    let preparation_ms = ms(launch.elapsed());
    let initial = run_frames(&mut flight, b, track.as_ref(), 1)?.remove(0);
    let first_ready_ms = ms(launch.elapsed());
    let warmup_frames = b.cache.warmup(b.frames);
    if warmup_frames > 0 {
        let warm = run_frames(&mut flight, b, track.as_ref(), warmup_frames)?;
        write_rows(&b.out.join("warmup.jsonl"), &warm)?;
    }
    let start = Instant::now();
    let rows = run_frames(&mut flight, b, track.as_ref(), b.frames)?;
    let duration_ms = ms(start.elapsed());
    let mut stats = Stats::summarize(&rows)?;
    stats.cpu_peak = stats.cpu_peak.max(flight.cpu_peak());
    stats.gpu_peak = stats.gpu_peak.max(flight.renderer.memory().peak);
    ensure!(
        stats.cpu_peak <= cpu_budget && stats.gpu_peak <= gpu_budget,
        "budget overrun (cpu {} > {} or gpu {} > {})",
        stats.cpu_peak,
        cpu_budget,
        stats.gpu_peak,
        gpu_budget
    );
    write_rows(&b.out.join("frames.jsonl"), &rows)?;
    fs::write(
        b.out.join("profile.json"),
        serde_json::to_vec_pretty(&profile::report(&rows)?)?,
    )?;
    if track.is_some() {
        ensure!(
            rows.iter().any(|x| x.visible > 0),
            "no visible instances along track"
        );
    } else if high {
        ensure!(
            rows.iter()
                .any(|x| x.chunks == 64 && x.visible as usize == total),
            "no full panorama"
        );
    } else {
        let mut route = rows.iter().map(|f| f.camera);
        for cell in [[0, 0], [7, 7], [0, 0], [7, 7], [0, 0]] {
            ensure!(
                route.any(|x| x == cell),
                "incomplete round trip at {cell:?}"
            );
        }
    }
    let diag = diagnostic(&mut flight, b, track.as_ref())?;
    flight.shutdown()?;
    write_rows(&b.out.join("events.jsonl"), &flight.events)?;
    let cycle = if high {
        None
    } else {
        Some(check_cycle(&flight.events)?)
    };
    let messages = flight.renderer.messages();
    ensure!(messages.is_empty(), "device reported {messages:?}");
    let memory = flight.renderer.memory();
    let mut report = json!({
        "adapter":flight.renderer.adapter(),"dxc":flight.renderer.dxc(),"revision":w.world_revision,
        "build":{"package":env!("CARGO_PKG_VERSION"),"profile":if cfg!(debug_assertions){"debug"}else{"release"},
            "shader":vectis_world::sha256_hex(include_bytes!("../../../shaders/city.hlsl")),
            "mesh":vectis_world::sha256_hex(include_bytes!("../../../shaders/mesh.hlsli")),
            "raytracing":vectis_world::sha256_hex(include_bytes!("../../../shaders/raytracing.hlsli")),
            "weather":vectis_world::sha256_hex(include_bytes!("../../../shaders/weather.hlsli"))},
        "occlusion":b.appearance.hi_z.then(||json!({
            "candidates":rows.iter().filter_map(|r|r.occlusion).map(|o|u64::from(o.candidates)).sum::<u64>(),
            "recovered":rows.iter().filter_map(|r|r.occlusion).map(|o|u64::from(o.recovered)).sum::<u64>(),
            "culled":rows.iter().filter_map(|r|r.occlusion).map(|o|u64::from(o.culled)).sum::<u64>(),
            "submitted":rows.iter().filter_map(|r|r.occlusion).map(|o|u64::from(o.submitted)).sum::<u64>()})),
        "quality":quality(&b.appearance),"scenario":b.scenario,"track":track.as_ref().and_then(|t|t.name.as_deref()),"width":b.width,"height":b.height,"cache":b.cache,
        "cache_scope":"cold process or one same-process route, OS and driver caches unchanged",
        "preparation_ms":preparation_ms,"first_frame":initial,"first_ready_ms":first_ready_ms,
        "warmup_frames":warmup_frames,"instances":total,"meshes":meshes,"texture_bytes":texture_bytes,
        "gpu_validation":false,"debug_layer":false,"sync_capture":false,"cpu_budget":cpu_budget,"gpu_budget":gpu_budget,
        "cpu_final":flight.cpu_final(),"gpu_final":memory.bytes,"after_drain":memory,
        "start":rows[0].camera,"stats":stats,"duration_ms":duration_ms,"sample_count":rows.len(),
        "near_peak":rows.iter().map(|r|r.near).max(),"far_peak":rows.iter().map(|r|r.visible-r.near).max(),
        "start_texture_reloaded":cycle,"diagnostic":diag,"target_ms":8.33,"p99_gap_ms":stats.frame_ms.p99-8.33,
        "queue_wait_ms":vectis_render::metrics::distribution(rows.iter().map(|r|r.queue_wait_ms).collect())?,
        "target_met":stats.frame_ms.p99<=8.33
    });
    report["path"] = json!(path);
    report["prefetch_steps"] = json!(prefetch_steps(b.frames));
    report["rendering_stats"] = rendering_stats(&rows);
    report["mesh_final"] = json!(flight.renderer.mesh_bytes());
    report["dxr_final"] = json!(flight.renderer.dxr_bytes());
    fs::write(
        b.out.join("report.json"),
        serde_json::to_vec_pretty(&report)?,
    )?;
    if cli.json {
        println!("{report}")
    } else {
        println!(
            "{}  {:?} {:?}  {}x{}  P99 {:.3} ms  {} frames",
            flight.renderer.adapter().name,
            b.scenario,
            b.cache,
            b.width,
            b.height,
            stats.frame_ms.p99,
            rows.len()
        );
    }
    Ok(())
}

#[test]
fn m11_short_flight_prefetch_and_triangle_accounting() {
    use vectis_render::metrics::{MeshStats, OcclusionStats};
    assert_eq!(prefetch_steps(1001), 18);
    for frames in [120, 241, 500, 1001] {
        let d = Scenario::Low.position(prefetch_steps(frames), frames)
            - Scenario::Low.position(0, frames);
        let stride = 4. * 1792. / (frames - 1) as f64;
        assert!(d.x >= 128. && d.x < 128. + stride && d.x < 256. && d.z == d.x);
    }
    let mut row = Frame {
        triangles: 30,
        ..Default::default()
    };
    let mut frames = vec![row.clone()];
    row.occlusion = Some(OcclusionStats {
        history_valid: true,
        early: 1,
        candidates: 2,
        recovered: 1,
        culled: 1,
        submitted: 2,
        triangles: 20,
        near: 1,
    });
    frames.push(row.clone());
    row.mesh = Some(MeshStats {
        triangles: 16,
        ..Default::default()
    });
    frames.push(row);
    assert_eq!(rendering_stats(&frames)["rendered_triangles"], 66);
}

#[test]
fn m4_bench_cache_modes() {
    assert_eq!(Cache::Cold.warmup(121), 0);
    assert_eq!(Cache::Warm.warmup(121), 121);
    use clap::Parser;
    assert!(super::Cli::try_parse_from([
        "vectis",
        "city",
        "bench",
        "--world",
        "a",
        "--out",
        "b",
        "--cache",
        "cold",
        "--scenario",
        "low",
        "--frames",
        "119"
    ])
    .is_err());
}
#[test]
fn m4_bench_report() {
    let rows: Vec<_> = (0..121)
        .map(|f| Frame {
            frame: f,
            tick: f,
            frame_ms: f as f64 / 10. + 0.1,
            cpu_ms: 0.1,
            gpu_ms: 0.2,
            ..Default::default()
        })
        .collect();
    let stats = Stats::summarize(&rows).unwrap();
    assert_eq!(stats.frame_ms.p99, 12.);
    assert!(Stats::summarize(&[]).is_err());
    assert!(check_cycle(&[]).is_err());
}
