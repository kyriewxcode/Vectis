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
    diagnostics::visualize,
    metrics::Frame,
};
use vectis_rhi_dx12::city::{surface::Surface, FrameResult, View};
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
    appearance: super::gpu::Appearance,
    #[arg(long)]
    world: PathBuf,
    #[arg(long)]
    build_dir: Option<PathBuf>,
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
    /// Exercise the real swapchain and close after a bounded number of frames.
    #[arg(long,value_parser=clap::value_parser!(u64).range(1..=100000))]
    smoke_frames: Option<u64>,
    #[arg(long, requires = "smoke_frames")]
    hidden: bool,
    /// Explicit post-HUD swapchain proof (last smoke frame only).
    #[arg(long, requires = "smoke_frames")]
    screenshot: Option<PathBuf>,
}

struct App<'a> {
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
    sizes: BTreeSet<[u32; 2]>,
}

fn display_data(s: &FrameResult, v: &View, ch: Ch) -> Result<Vec<u8>> {
    if ch == Ch::EntityId {
        let mut rgba = Vec::with_capacity(v.width as usize * v.height as usize * 4);
        for id in s.ids()? {
            let [a, b, c, _] = id.wrapping_mul(0x9e3779b1).rotate_left(7).to_le_bytes();
            rgba.extend_from_slice(&[a, b, c, 255]);
        }
        Ok(rgba)
    } else {
        let f = v
            .camera
            .prepare(v.height, v.lod_pixels)
            .map_err(anyhow::Error::msg)?;
        visualize(ch, s.data.get(&ch).context("missing viewport channel")?, &f)
    }
}

impl App<'_> {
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
        if let Some(mut row) = self.pending.remove(&t.frame) {
            row.gpu_ms = t.gpu_ms;
            row.visible = t.visible;
            row.instances = t.instances;
            row.triangles = t.triangles;
            row.near = t.near;
            row.occlusion = t.occlusion;
            row.mesh = t.mesh;
            row.dxr = t.dxr;
            row.fence = t.fence;
            row.frequency = t.frequency;
            row.passes = t
                .passes
                .into_iter()
                .map(|(k, v)| (k.to_owned(), v))
                .collect();
            self.hud.push(row);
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
        if smoke {
            if self.frame == 4 {
                let size = PhysicalSize::new(self.options.width + 21, self.options.height + 13);
                let _ = self.window.as_ref().unwrap().request_inner_size(size);
            }
            // Two RGB frames first so the ring produces HUD samples before cycling channels.
            if (2..9).contains(&self.frame) {
                self.controls
                    .hotkey((b'1' + (self.frame - 2) as u8) as char);
            }
            if self.frame == 9 {
                self.controls.hotkey('1');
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
        let ch = self.controls.channel;
        self.visited.insert(ch);
        self.frame += 1;
        let pose = self.controls.pose;
        let p = pose.position;
        let dir = pose.direction();
        let predicted = p + DVec3::new(dir.x * 48., 0., dir.z * 48.);
        let step = self.flight.step(self.controls.tick, p, predicted)?;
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
        view.channels = [ch].into();
        view.capture = ch != Ch::Rgb;
        if ch == Ch::WireframeBounds {
            self.flight.prepare_bounds()?;
        }
        let memory = self.flight.renderer.memory();
        self.pending.insert(
            self.frame,
            Frame {
                frame: self.frame,
                tick: self.controls.tick,
                frame_ms: dt * 1000.,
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
        let pixels = if view.capture {
            let s = self.flight.renderer.capture(&view)?;
            s.verify()?;
            let data = display_data(&s, &view, ch)?;
            self.sample(s);
            Some(data)
        } else {
            self.flight.renderer.submit(self.frame, &view)?;
            None
        };
        for s in self.flight.renderer.take_ready()? {
            self.sample(s);
        }
        self.flight.record()?;
        // Interactive sessions keep bounded history. Input tracks are opt-in.
        self.flight.events.clear();
        self.pending.retain(|id, _| *id + 6 >= self.frame);
        self.hud.layout(&self.controls, self.frame)?;
        if self.options.smoke_frames == Some(self.frame) {
            if let Some(path) = &self.options.screenshot {
                self.surface
                    .as_mut()
                    .unwrap()
                    .request_screenshot(path.clone());
            }
        }
        self.surface.as_mut().unwrap().present(
            &self.flight.renderer,
            pixels.as_deref(),
            &mut self.hud.mesh,
            !smoke,
        )?;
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
        if key == KeyG {
            self.hud.details = !self.hud.details;
            self.controls.hud = true;
        }
        if let Some(ch) = match key {
            Digit1 => Some('1'),
            Digit2 => Some('2'),
            Digit3 => Some('3'),
            Digit4 => Some('4'),
            Digit5 => Some('5'),
            Digit6 => Some('6'),
            Digit7 => Some('7'),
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
    let dir = o
        .build_dir
        .clone()
        .unwrap_or_else(|| PathBuf::from("out/city-view-cache"));
    let world = gpu::bake(&o.world, &dir)?;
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
    if let Some(path) = &o.play {
        let track: Track = serde_json::from_slice(&fs::read(path)?)?;
        track.check(&world.world_revision)?;
        controls.track = track;
        controls.play();
    }
    if o.record.is_some() {
        controls.record();
    }
    let gpu_budget = o.gpu_budget.unwrap_or(192 << 20);
    let cpu_budget = o.cpu_budget.unwrap_or(32 << 20);
    let renderer = gpu::renderer(cli, &world, &dir, gpu_budget)?;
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
    if let Some(s) = &o.sun {
        initial.sun = Some([s[0], s[1]]);
    }
    let path = renderer.render_path(&initial);
    let flight = Flight::new(renderer, &dir, &world, false, cpu_budget, gpu_budget)?;
    let el = EventLoop::new()?;
    let mut app = App {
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
        hud: Panel::default(),
        pending: BTreeMap::new(),
        error: None,
        visited: BTreeSet::new(),
        sizes: BTreeSet::new(),
    };
    el.run_app(&mut app)?;
    if let Some(e) = app.error {
        return Err(e);
    }
    if let Some(s) = &mut app.surface {
        s.drain()?;
    }
    app.flight.shutdown()?;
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
    println!(
        "{}",
        json!({"adapter":app.flight.renderer.adapter(),"frames":app.frame,"tick":app.controls.tick,
        "channels":app.visited,"sizes":app.sizes,"track":saved,"pose":app.controls.pose,
        "path":path,"appearance":o.appearance,"weather":initial.weather.at_tick(app.controls.tick),
        "debug_messages":messages,"hud_vertices":app.hud.mesh.verts.len()})
    );
    Ok(())
}
