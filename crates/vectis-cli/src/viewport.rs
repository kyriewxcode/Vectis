use super::{flight::Flight, gpu, hud::Panel, Cli};
use anyhow::{ensure, Context, Result};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use vectis_math::DVec3;
use vectis_protocol::DiagnosticChannel as Ch;
use vectis_render::{
    controls::{Controls, Input, Track},
    metrics::{distribution, Frame},
};
use vectis_rhi_dx12::city::{surface::Surface, DisplayMode, FrameResult, View};
use windows::Win32::Foundation::HWND;
use winit::{
    application::ApplicationHandler,
    dpi::PhysicalSize,
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    raw_window_handle::{HasWindowHandle, RawWindowHandle},
    window::{Window, WindowId},
};

#[derive(Debug, clap::Args)]
pub struct Viewport {
    #[command(flatten)]
    cluster: gpu::ClusterOptions,
    #[command(flatten)]
    appearance: super::gpu::Appearance,
    #[arg(long)]
    world: PathBuf,
    #[arg(long)]
    build_dir: Option<PathBuf>,
    /// Use the latest published revision, ignoring edits to its source assets.
    #[arg(long, requires = "build_dir")]
    use_baked: bool,
    #[arg(long, default_value_t = 1280)]
    width: u32,
    #[arg(long, default_value_t = 720)]
    height: u32,
    /// Optional initial camera eye `x,y,z` in world meters.
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    eye: Option<Vec<f64>>,
    /// Optional initial camera target `x,y,z` in world meters.
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    target: Option<Vec<f64>>,
    /// Optional vertical field of view in degrees (default 57).
    #[arg(long)]
    fov: Option<f32>,
    /// Override the world sun azimuth and elevation (degrees).
    #[arg(long, value_delimiter = ',', allow_hyphen_values = true)]
    sun: Option<Vec<f64>>,
    /// GPU VRAM budget in bytes (default 192 MiB; use 4294967296 for 4 GiB Bistro).
    #[arg(long)]
    gpu_budget: Option<u64>,
    /// CPU streaming chunk budget in bytes (default 32 MiB; use 4294967296 for Bistro).
    #[arg(long)]
    cpu_budget: Option<u64>,
    /// Maximum wait for loading a batch of required chunks, in seconds.
    #[arg(long, default_value_t = 20, value_parser = clap::value_parser!(u32).range(1..))]
    stream_timeout_secs: u32,
    /// Scale factor on WASD/QE movement speed (default 1.0 = 30 m/s; use 0.2 for street walk).
    #[arg(long, default_value_t = 1.0)]
    move_scale: f64,
    /// Write fixed-step camera inputs to a new JSON file on exit.
    #[arg(long, conflicts_with = "play")]
    record: Option<PathBuf>,
    #[arg(long)]
    play: Option<PathBuf>,
    #[arg(long)]
    no_hud: bool,
    /// Open the grouped profiler instead of the overview. G toggles both layouts.
    #[arg(long, conflicts_with = "no_hud")]
    hud_details: bool,
    /// Initial live view: 1 RGB, 2 ID, 3 albedo, 4 normals, 5 depth,
    /// 6 bounds, 7 overdraw, 8 meshlets, 9 LOD.
    #[arg(long, value_parser=clap::value_parser!(u8).range(1..=9))]
    debug_view: Option<u8>,
    /// Cycle display modes every frame and report warm frame intervals.
    #[arg(long, requires = "smoke_frames", conflicts_with = "debug_view")]
    cycle_debug: bool,
    /// Exercise the real swapchain and close after a bounded number of frames.
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..=100000))]
    smoke_frames: Option<u64>,
    #[arg(long, requires = "smoke_frames")]
    hidden: bool,
    /// Explicit post-HUD swapchain proof (last smoke frame only).
    #[arg(long, requires = "smoke_frames")]
    screenshot: Option<PathBuf>,
    /// Save all nine views from one camera after warmup or completed playback.
    #[arg(long, requires = "smoke_frames", conflicts_with_all = ["debug_view", "cycle_debug", "screenshot", "record"])]
    debug_shots: Option<PathBuf>,
    /// Replay at fixed resolution, saving five LOD views and per-frame selection data.
    #[arg(long, requires_all = ["smoke_frames", "play", "cluster_lod", "virtual_geometry"],
          conflicts_with_all = ["debug_view", "debug_shots", "cycle_debug", "screenshot"])]
    lod_shots: Option<PathBuf>,
    /// Time a fixed-size camera replay with live streaming and no screenshot readback.
    #[arg(long, requires_all = ["play", "smoke_frames"],
          conflicts_with_all = ["lod_shots", "debug_shots", "cycle_debug", "screenshot"])]
    frame_trace: Option<PathBuf>,
}

#[derive(Default, serde::Serialize)]
struct ReplayFrame {
    frame: u64,
    tick: u64,
    step_ms: f64,
    submit_ms: f64,
    present_ms: f64,
    draw_ms: f64,
    gpu_ms: Option<f64>,
    mesh: Option<vectis_render::metrics::MeshStats>,
    vt: Option<[usize; 4]>,
}

/// Cumulative counters stay bounded during long flights. Keep first-load
/// demand separate from the last frame, which may reuse a stationary cut.
#[derive(Default, serde::Serialize)]
struct StreamReport {
    frames: u64,
    peak_bytes: u64,
    peak_pending: u64,
    first_pages: u32,
    uploads: u64,
    evictions: u64,
    reuploads: u64,
    fallback_frames: u64,
    visited_groups: u64,
    total_groups: u64,
    reused_cuts: u64,
    finer: u64,
    coarser: u64,
}

impl StreamReport {
    fn observe(&mut self, m: &vectis_render::metrics::MeshStats) {
        if self.frames == 0 {
            self.first_pages = m.uploads;
        }
        self.frames += 1;
        self.peak_bytes = self.peak_bytes.max(m.resident_bytes);
        self.peak_pending = self.peak_pending.max(m.pending_bytes);
        self.uploads += u64::from(m.uploads);
        self.evictions += u64::from(m.evictions);
        self.reuploads += u64::from(m.reuploads);
        self.fallback_frames += u64::from(m.fallback_groups != 0);
        self.finer += u64::from(m.lod_changes[0]);
        self.coarser += u64::from(m.lod_changes[1]);
        if m.traversal_groups != 0 {
            self.visited_groups += u64::from(m.traversal_groups);
            self.total_groups += u64::from(m.hierarchy_groups);
        } else if m.hierarchy_groups != 0 {
            self.reused_cuts += 1;
        }
    }
}

#[derive(Default)]
struct Startup {
    start: Option<Instant>,
    first_present_ms: Option<f64>,
}
impl Startup {
    fn log(&self, phase: &str) {
        if let Some(start) = self.start {
            eprintln!("[city +{:6.2}s] {phase}", start.elapsed().as_secs_f64());
        }
    }
}

struct App<'a> {
    startup: Startup,
    stream_report: StreamReport,
    lod_trace: Vec<serde_json::Value>,
    replay_frames: Vec<ReplayFrame>,
    options: &'a Viewport,
    surface: Option<Surface>,
    flight: Flight,
    window: Option<Arc<Window>>,
    controls: Controls,
    keys: BTreeSet<KeyCode>,
    drag: bool,
    mouse: Option<(f64, f64)>,
    last: Instant,
    frame: u64,
    hud: Panel,
    pending: BTreeMap<u64, Frame>,
    error: Option<anyhow::Error>,
    visited: BTreeSet<Ch>,
    mode: DisplayMode,
    mesh_available: bool,
    lod_error: Option<f32>,
    modes: BTreeSet<DisplayMode>,
    channel_ms: Vec<f64>,
    sizes: BTreeSet<[u32; 2]>,
}

pub(crate) fn display_key(key: KeyCode) -> Option<u8> {
    use KeyCode::*;
    Some(match key {
        Digit1 | Numpad1 => 1,
        Digit2 | Numpad2 => 2,
        Digit3 | Numpad3 => 3,
        Digit4 | Numpad4 => 4,
        Digit5 | Numpad5 => 5,
        Digit6 | Numpad6 => 6,
        Digit7 | Numpad7 => 7,
        Digit8 | Numpad8 => 8,
        Digit9 | Numpad9 => 9,
        _ => return None,
    })
}

pub(crate) fn display_mode(digit: u8) -> DisplayMode {
    use DisplayMode::*;
    [
        Rgb, EntityId, Albedo, Normal, Depth, Bounds, Overdraw, Meshlets, Lod,
    ][usize::from(digit - 1)]
}

impl App<'_> {
    fn select(&mut self, digit: u8) {
        if digit != 8 || self.mesh_available {
            self.mode = display_mode(digit);
            if let Some(ch) = self.mode.channel() {
                self.controls.channel = ch;
            }
        }
    }
    fn initialize(&mut self, el: &ActiveEventLoop) -> Result<()> {
        let [w, h] = self.controls.size;
        let window = Arc::new(
            el.create_window(
                Window::default_attributes()
                    .with_title("Vectis | Streaming City")
                    .with_inner_size(PhysicalSize::new(w, h))
                    .with_visible(!self.options.hidden),
            )?,
        );
        let RawWindowHandle::Win32(handle) = window.window_handle()?.as_raw() else {
            anyhow::bail!("Win32 window required")
        };
        let hwnd = HWND(handle.hwnd.get() as *mut _);
        let size = window.inner_size();
        self.controls.resize([size.width, size.height]);
        self.surface = Some(Surface::new(
            &self.flight.renderer,
            hwnd,
            size.width,
            size.height,
        )?);
        self.window = Some(window);
        self.last = Instant::now();
        Ok(())
    }
    fn motion(&self) -> Input {
        use KeyCode::*;
        let key = |code| f64::from(u8::from(self.keys.contains(&code)));
        let s = self.options.move_scale.clamp(0.02, 10.0);
        Input {
            forward: (key(KeyW) - key(KeyS)) * s,
            right: (key(KeyD) - key(KeyA)) * s,
            rise: (key(KeyE) - key(KeyQ)) * s,
            fast: self.keys.contains(&ShiftLeft),
            ..Default::default()
        }
    }
    fn sample(&mut self, s: FrameResult) {
        let t = s.telemetry;
        // GPU counters can arrive several frames after the CPU submits work.
        if let Some(row) = self.replay_frames.get_mut(t.frame as usize - 1) {
            row.gpu_ms = Some(t.gpu_ms);
            row.mesh.clone_from(&t.mesh);
        }
        if let Some(m) = t.mesh.as_ref().filter(|m| m.streaming) {
            self.stream_report.observe(m);
            if self.options.lod_shots.is_some() {
                let samples = &self.controls.track.samples;
                let sample = &samples[(t.frame as usize).min(samples.len()) - 1];
                self.lod_trace.push(json!({
                    "frame": t.frame, "tick": sample.tick, "pose": sample.pose,
                    "levels": m.lod_histogram, "finer": m.lod_changes[0],
                    "coarser": m.lod_changes[1], "fallback": m.fallback_groups,
                    "triangles": m.triangles, "visited": m.traversal_groups,
                    "fixed": (m.meshlets - m.culled).saturating_sub(m.lod_histogram.iter().sum())
                }));
            }
        }
        if let Some(mut row) = self.pending.remove(&t.frame) {
            row.gpu_ms = t.gpu_ms;
            row.visible = t.visible;
            row.instances = t.instances;
            row.triangles = t.triangles;
            row.near = t.near;
            row.occlusion = t.occlusion;
            row.vsm = t.vsm;
            row.mesh = t.mesh;
            row.dxr = t.dxr;
            row.fence = t.fence;
            row.frequency = t.frequency;
            row.passes = t
                .passes
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect();
            self.hud.push_completed(row, t.gpu_end_tick);
        }
    }
    fn draw(&mut self, el: &ActiveEventLoop) -> Result<()> {
        if el.exiting() || !self.controls.active() || self.surface.is_none() {
            return Ok(());
        }
        let now = Instant::now();
        let dt = (now - self.last).as_secs_f64();
        self.last = now;
        let smoke = self.options.smoke_frames.is_some();
        let mut shot = None;
        if let Some(dir) = &self.options.lod_shots {
            let last = self.controls.track.samples.len() as u64 - 1;
            if (0..=4).any(|i| self.frame == i * last / 4) {
                shot = Some(dir.join(format!("lod-{:05}.png", self.frame + 1)));
            }
        } else if let Some(dir) = &self.options.debug_shots {
            // Keep the original framebuffer size and the same camera for every
            // channel. Finish with RGB so the summary describes the lit pass.
            let remaining = self.options.smoke_frames.unwrap() - self.frame;
            if remaining <= 9 {
                let digit = (10 - remaining as u8) % 9 + 1;
                self.select(digit);
                shot = Some(dir.join(format!("{digit}-{:?}.png", self.mode).to_ascii_lowercase()));
            }
        } else if smoke && self.options.frame_trace.is_none() {
            if self.frame == 4 {
                let size = PhysicalSize::new(self.options.width + 21, self.options.height + 13);
                let _ = self.window.as_ref().unwrap().request_inner_size(size);
            }
            if self.options.cycle_debug {
                // Exclude startup and the synthetic resize from the distribution.
                if self.frame >= 10 {
                    self.channel_ms.push(dt * 1000.);
                }
                let mut digit = (self.frame % if self.mesh_available { 9 } else { 8 }) as u8 + 1;
                if !self.mesh_available && digit == 8 {
                    digit = 9;
                }
                self.select(digit);
            } else if self.options.debug_view.is_none() {
                // Preserve the original seven-channel short smoke test.
                let end = if self.options.smoke_frames >= Some(12) {
                    11
                } else {
                    9
                };
                if (2..end).contains(&self.frame) {
                    self.select((self.frame - 1) as u8);
                } else if self.frame == end {
                    self.select(1);
                }
            }
        }
        let [w, h] = self.controls.size;
        self.sizes.insert([w, h]);
        let mut motion = self.motion();
        if smoke && !self.controls.playback && !self.controls.paused {
            motion.forward = 1.;
            self.controls.drag(0.5, 0.1);
        }
        self.controls
            .advance(if smoke { 1. / 60. } else { dt }, motion);
        self.modes.insert(self.mode);
        if let Some(ch) = self.mode.channel() {
            self.visited.insert(ch);
        }
        self.frame += 1;
        let pose = self.controls.pose;
        let p = pose.position;
        let dir = pose.direction();
        let predicted = p + DVec3::new(dir.x * 48., 0., dir.z * 48.);
        if self.frame == 1 {
            self.startup.log("Loading initial cells and GPU resources");
        }
        let step = self.flight.step(self.controls.tick, p, predicted)?;
        let step_ms = now.elapsed().as_secs_f64() * 1000.;
        if self.frame == 1 {
            self.startup.log("Preparing shaders and visible mesh pages");
        }
        let mut camera = pose.camera(w as f32 / h as f32);
        if let Some(fov) = self.options.fov {
            camera = vectis_math::Camera::look_at(
                pose.position,
                pose.position + pose.direction(),
                fov,
                w as f32 / h as f32,
            );
        }
        let mut view = View::new(w, h, camera);
        self.options.appearance.apply(&mut view);
        self.options.cluster.apply(&mut view);
        if let Some(error) = self.lod_error {
            view.cluster_lod_error = error;
        }
        self.flight.apply_world_lighting(
            &mut view,
            self.options.appearance.sun_angular_radius.is_none(),
        );
        if let Some(s) = &self.options.sun {
            if s.len() == 2 {
                view.sun = Some([s[0], s[1]]);
            }
        }
        view.weather = view.weather.at_tick(self.controls.tick);
        view.lod_pixels = 32.;
        view.set_display(self.mode);
        view.wait_for_mesh_detail = self.options.lod_shots.is_some()
            || (self.options.debug_shots.is_some() && self.controls.paused);
        view.mesh_shaders |=
            self.options.debug_view == Some(8) || self.options.debug_shots.is_some();
        let memory = self.flight.renderer.memory();
        self.pending.insert(
            self.frame,
            Frame {
                frame: self.frame,
                tick: self.controls.tick,
                cpu_bytes: step.cpu_bytes,
                gpu_bytes: memory.bytes,
                camera: step.camera,
                missing: step.missing,
                chunks: step.chunks,
                upload_bytes: step.uploads,
                retiring_bytes: memory.pending,
                ..Default::default()
            },
        );
        let submit = Instant::now();
        self.flight.renderer.submit(self.frame, &view)?;
        if self.options.frame_trace.is_some() {
            self.replay_frames.push(ReplayFrame {
                frame: self.frame,
                tick: self.controls.tick,
                step_ms,
                submit_ms: submit.elapsed().as_secs_f64() * 1000.,
                ..Default::default()
            });
        }
        for s in self.flight.renderer.take_ready()? {
            self.sample(s);
        }
        self.flight.record()?;
        // Interactive sessions keep bounded history. Input tracks are opt-in.
        self.flight.events.clear();
        self.pending.retain(|id, _| *id + 6 >= self.frame);
        self.hud.gpu_budget = self.flight.gpu_budget;
        self.hud.vt = self.flight.renderer.vt_progress();
        self.hud
            .layout(&self.controls, self.frame, self.mode, self.mesh_available)?;
        if let Some(path) = shot {
            self.surface.as_mut().unwrap().request_screenshot(path);
        } else if self.options.smoke_frames == Some(self.frame) {
            if let Some(path) = &self.options.screenshot {
                self.surface
                    .as_mut()
                    .unwrap()
                    .request_screenshot(path.clone());
            }
        }
        let present = Instant::now();
        self.surface.as_mut().unwrap().present(
            &self.flight.renderer,
            None,
            &mut self.hud.mesh,
            !smoke,
        )?;
        if let Some(row) = self.replay_frames.last_mut() {
            row.present_ms = present.elapsed().as_secs_f64() * 1000.;
            row.draw_ms = now.elapsed().as_secs_f64() * 1000.;
            row.vt = self.hud.vt;
        }
        if self.frame == 1 {
            self.startup.first_present_ms = self
                .startup
                .start
                .map(|s| s.elapsed().as_secs_f64() * 1000.);
            self.startup.log("First frame presented");
            self.last = Instant::now();
        }
        if self.options.smoke_frames.is_some_and(|n| self.frame >= n) {
            el.exit();
        }
        Ok(())
    }
    fn fail(&mut self, el: &ActiveEventLoop, e: anyhow::Error) {
        self.error = Some(e);
        el.exit();
    }
    fn resize(&mut self, size: PhysicalSize<u32>) -> Result<()> {
        self.controls.resize([size.width, size.height]);
        self.last = Instant::now();
        if let Some(s) = &mut self.surface {
            s.resize(&mut self.flight.renderer, size.width, size.height)?;
        }
        Ok(())
    }
    fn key(&mut self, key: KeyCode, pressed: bool, el: &ActiveEventLoop) {
        use KeyCode::*;
        if !pressed {
            self.keys.remove(&key);
            return;
        }
        if !self.keys.insert(key) {
            return;
        }
        if key == Escape {
            el.exit();
            return;
        }
        if let Some(error) = &mut self.lod_error {
            match key {
                BracketLeft => *error = if *error <= 0.125 { 0. } else { *error * 0.5 },
                BracketRight => *error = (*error * 2.).clamp(0.125, 128.),
                Digit0 | Numpad0 => {
                    *error = if *error > 0. {
                        0.
                    } else {
                        self.options
                            .cluster
                            .lod_error
                            .filter(|&n| n > 0.)
                            .unwrap_or(2.)
                    }
                }
                _ => {}
            }
            self.hud.lod_error = Some(*error);
        }
        if key == KeyG {
            self.hud.details = !self.hud.details;
            self.controls.hud = true;
        }
        if let Some(digit) = display_key(key) {
            self.select(digit);
        } else if let Some(ch) = match key {
            KeyH => Some('h'),
            KeyP => Some('p'),
            KeyR => Some('r'),
            KeyL => Some('l'),
            Tab => Some('\t'),
            _ => None,
        } {
            self.controls.hotkey(ch);
        }
    }
}
impl ApplicationHandler for App<'_> {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.window.is_none() {
            if let Err(e) = self.initialize(el) {
                self.fail(el, e);
            }
        }
    }
    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if let Err(e) = self.resize(size) {
                    self.fail(el, e)
                }
            }
            WindowEvent::Focused(focused) => {
                self.keys.clear();
                self.drag = false;
                self.mouse = None;
                self.last = Instant::now();
                self.controls
                    .focus(focused || self.options.smoke_frames.is_some());
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    self.key(code, event.state == ElementState::Pressed, el);
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => self.drag = state == ElementState::Pressed,
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((x, y)) = self.mouse {
                    if self.drag {
                        self.controls.drag(position.x - x, position.y - y);
                    }
                }
                self.mouse = Some((position.x, position.y));
            }
            WindowEvent::RedrawRequested if !self.options.hidden => {
                if let Err(e) = self.draw(el) {
                    self.fail(el, e);
                }
            }
            _ => {}
        }
    }
    fn about_to_wait(&mut self, el: &ActiveEventLoop) {
        if self.controls.active() {
            el.set_control_flow(ControlFlow::Poll);
            if self.options.hidden {
                if let Err(e) = self.draw(el) {
                    self.fail(el, e);
                }
            } else if let Some(w) = &self.window {
                w.request_redraw();
            }
        } else {
            el.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_millis(200),
            ));
        }
    }
}

pub fn execute(cli: &Cli, o: &Viewport) -> Result<()> {
    let startup = Startup {
        start: std::env::var_os("VECTIS_STARTUP_LOG").map(|_| Instant::now()),
        ..Default::default()
    };
    startup.log("Opening world");
    o.appearance
        .options()
        .validate()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    ensure!(
        o.width > 0 && o.height > 0 && o.width <= 8192 && o.height <= 8192,
        "invalid window size"
    );
    if let Some(p) = &o.record {
        ensure!(!p.exists(), "track file exists: {}", p.display());
    }
    if let Some(p) = &o.frame_trace {
        ensure!(!p.exists(), "trace file exists: {}", p.display());
    }
    if let Some(dir) = &o.debug_shots {
        ensure!(
            o.smoke_frames.is_some_and(|n| n >= 12),
            "--debug-shots requires at least 12 smoke frames"
        );
        gpu::fresh(dir)?;
    }
    let dir = o
        .build_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("out/city-view-cache"));
    let world = if o.use_baked {
        let world = vectis_world::load_world_manifest(&dir, None)?;
        ensure!(
            world.world_file.canonicalize()? == o.world.canonicalize()?,
            "the published scene in {} belongs to a different world",
            dir.display()
        );
        world
    } else {
        gpu::bake(&o.world, &dir)?
    };
    let mut controls = Controls::new(world.world_revision.clone(), [o.width, o.height]);
    if let Some(fov) = o.fov {
        ensure!(
            fov.is_finite() && fov > 0.0 && fov < 180.0,
            "expected finite --fov in (0, 180) degrees"
        );
    }
    ensure!(
        o.move_scale.is_finite() && o.move_scale > 0.0,
        "expected finite positive --move-scale"
    );
    if let Some(e) = &o.eye {
        ensure!(
            e.len() == 3 && e.iter().all(|v| v.is_finite()),
            "expected finite --eye x,y,z"
        );
        controls.pose.position = DVec3::new(e[0], e[1], e[2]);
    }
    if let Some(t) = &o.target {
        ensure!(
            t.len() == 3 && t.iter().all(|v| v.is_finite()),
            "expected finite --target x,y,z"
        );
        let dir_vec = (DVec3::new(t[0], t[1], t[2]) - controls.pose.position)
            .try_normalize()
            .context("--eye and --target must not coincide")?;
        controls.pose.yaw = dir_vec.x.atan2(dir_vec.z);
        controls.pose.pitch = dir_vec.y.clamp(-1.0, 1.0).asin().clamp(-1.553, 1.553);
    }
    if o.eye.is_some() || o.target.is_some() {
        controls.prev_pose = controls.pose;
        controls.track.start = controls.pose;
    }
    if let Some(s) = &o.sun {
        ensure!(
            s.len() == 2 && s[0].is_finite() && (-90.0..=90.0).contains(&s[1]),
            "expected --sun azimuth,elevation"
        );
    }
    controls.hud = !o.no_hud;
    if o.debug_shots.is_some() {
        controls.paused = true;
    }
    if let Some(path) = &o.play {
        let track: Track = serde_json::from_slice(&fs::read(path)?)?;
        track.check(&world.world_revision)?;
        if let Some(dir) = &o.lod_shots {
            ensure!(track.samples.len() >= 5 && o.smoke_frames.unwrap_or_default() >= track.samples.len() as u64,
                "--lod-shots requires at least five track samples and enough frames for the whole track");
            gpu::fresh(dir)?;
        }
        if o.debug_shots.is_some() {
            ensure!(
                o.smoke_frames.unwrap_or_default() >= track.samples.len() as u64 + 12,
                "leave at least 12 smoke frames after playback for fixed-camera debug shots"
            );
        }
        controls.track = track;
        controls.play();
    }
    if o.record.is_some() {
        controls.record();
    }
    let gpu_budget = o.gpu_budget.unwrap_or(192 << 20);
    let cpu_budget = o.cpu_budget.unwrap_or(32 << 20);
    startup.log("Loading geometry index and DX12 pipelines");
    let mut flight = Flight::viewport(
        &dir,
        &world,
        cpu_budget,
        gpu_budget,
        controls.pose.position,
        || gpu::renderer_with_lod(cli, &world, &dir, gpu_budget, &o.cluster),
    )?;
    startup.log("Streaming index ready");
    let aspect = o.width as f32 / o.height as f32;
    let initial_camera = match o.fov {
        Some(fov) => vectis_math::Camera::look_at(
            controls.pose.position,
            controls.pose.position + controls.pose.direction(),
            fov,
            aspect,
        ),
        None => controls.pose.camera(aspect),
    };
    let mut initial = View::new(o.width, o.height, initial_camera);
    o.appearance.apply_world(&mut initial, &world);
    o.cluster.apply(&mut initial);
    if let Some(s) = &o.sun {
        initial.sun = Some([s[0], s[1]]);
    }
    initial.mesh_shaders |= o.debug_view == Some(8) || o.debug_shots.is_some();
    let path = flight.renderer.render_path(&initial);
    if path.virtual_geometry
        && o.cluster.cluster_lod
        && o.debug_shots.is_none()
        && o.lod_shots.is_none()
    {
        flight.renderer.prefetch_mesh_boot(initial.mesh_budget);
    }
    ensure!(
        (o.debug_view != Some(8) && o.debug_shots.is_none() && o.lod_shots.is_none())
            || path.mesh_shaders,
        "meshlet debug view requires Mesh Shader support and baked meshlet pages"
    );
    flight.stream_timeout = Duration::from_secs(o.stream_timeout_secs.into());
    flight.renderer.set_vt_blocking(o.debug_shots.is_some());
    let el = EventLoop::new()?;
    let mut hud = Panel::default();
    hud.details = o.hud_details;
    let mut app = App {
        startup,
        stream_report: StreamReport::default(),
        lod_trace: Vec::new(),
        replay_frames: Vec::new(),
        options: o,
        surface: None,
        flight,
        window: None,
        controls,
        keys: BTreeSet::new(),
        drag: false,
        mouse: None,
        last: Instant::now(),
        frame: 0,
        hud,
        pending: BTreeMap::new(),
        error: None,
        visited: BTreeSet::new(),
        mode: DisplayMode::Rgb,
        mesh_available: path.mesh_shaders,
        lod_error: (o.cluster.cluster_lod && path.mesh_shaders)
            .then_some(initial.cluster_lod_error),
        modes: BTreeSet::new(),
        channel_ms: Vec::new(),
        sizes: BTreeSet::new(),
    };
    app.select(if o.lod_shots.is_some() {
        9
    } else {
        o.debug_view.unwrap_or(1)
    });
    app.hud.lod_error = app.lod_error;
    el.run_app(&mut app)?;
    if let Some(e) = app.error {
        return Err(e);
    }
    if let Some(s) = &mut app.surface {
        s.drain()?;
    }
    for result in app.flight.renderer.drain()? {
        app.sample(result);
    }
    if let Some(dir) = &o.lod_shots {
        ensure!(
            app.lod_trace.len() as u64 == app.frame,
            "incomplete LOD telemetry"
        );
        fs::write(dir.join("lod.json"), serde_json::to_vec(&app.lod_trace)?)?;
    }
    let vt = app.flight.renderer.vt_stats();
    app.flight.shutdown()?;
    if let Some(path) = &o.frame_trace {
        serde_json::to_writer(fs::File::create_new(path)?, &app.replay_frames)?;
    }
    let messages = app.flight.renderer.messages();
    ensure!(
        messages.is_empty(),
        "viewport DX12 diagnostics: {messages:?}"
    );
    let track = &app.controls.track;
    let saved = if !track.samples.is_empty() && o.play.is_none() {
        track.check(&world.world_revision)?;
        let dest = o
            .record
            .clone()
            .unwrap_or_else(|| dir.join(format!("flight-{}.json", std::process::id())));
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        serde_json::to_writer(fs::File::create_new(&dest)?, track)?;
        Some(dest)
    } else {
        None
    };
    let samples = app.channel_ms.len();
    let channel_ms = if samples > 0 {
        Some(distribution(app.channel_ms)?)
    } else {
        None
    };
    println!(
        "{}",
        json!({"adapter":app.flight.renderer.adapter(),"frames":app.frame,"tick":app.controls.tick,
        "channels":app.visited,"sizes":app.sizes,"track":saved,"pose":app.controls.pose,
        "display_modes":app.modes.iter().map(|m| format!("{m:?}")).collect::<Vec<_>>(),"vt":vt,
        "channel_ms":channel_ms,"channel_samples":samples,"first_present_ms":app.startup.first_present_ms,
        "cluster_stream":(app.stream_report.frames != 0).then_some(&app.stream_report),
        "cluster_lod_error":app.lod_error,"mesh":app.hud.model.sample(app.frame).and_then(|f| f.mesh.as_ref()),
        "path":path,"appearance":o.appearance,"weather":initial.weather.at_tick(app.controls.tick),
        "debug_messages":messages,"hud_vertices":app.hud.mesh.verts.len()})
    );
    Ok(())
}
