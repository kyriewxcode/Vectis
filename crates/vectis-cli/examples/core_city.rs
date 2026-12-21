//! DX12 viewer for an offline pack produced by tools/packed_city.
#[cfg(windows)]
#[path = "../src/hud.rs"]
mod hud;
#[cfg(windows)]
#[path = "core_city/lod.rs"]
mod lod;
#[cfg(windows)]
#[path = "core_city/pages.rs"]
mod pages;
#[cfg(not(windows))]
fn main() {
    eprintln!("The packed scene viewer requires Windows and DirectX 12.");
}
#[cfg(windows)]
fn main() -> anyhow::Result<()> {
    app::run()
}
#[cfg(windows)]
mod app {
    use super::hud::Panel;
    use anyhow::{ensure, Context, Result};
    use clap::Parser;
    use std::{fs, path::PathBuf};
    use vectis_math::{Camera, DVec3};
    use vectis_render::{
        controls::{Controls, Pose},
        metrics::Frame,
    };
    use vectis_rhi_dx12::city::{FrameResult, Renderer, View};

    struct ProfileSample {
        total: f64,
        shadow_updates: u32,
        visibility: f64,
        resolve: f64,
        blend: f64,
    }

    #[derive(Parser)]
    struct Args {
        /// Directory containing geometry.json and the packed buffers.
        dir: PathBuf,
        /// Export the five original presets, or only the selected --preset, then exit.
        #[arg(long)]
        capture: Option<PathBuf>,
        /// Initial camera (1-5 city views, 6 waterfront). Also selects a single capture.
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=6))]
        preset: Option<u8>,
        /// Frame a sample triangle from the material audit. The camera may be occluded.
        #[arg(long, conflicts_with_all = ["preset", "smoke", "prepare_only", "lod_walk"])]
        inspect: Option<u32>,
        /// Capture RGB and material IDs at all listed audit samples without shadows.
        #[arg(long, requires="capture", conflicts_with_all=["inspect","preset","smoke","debug_view"])]
        audit_batch: Option<PathBuf>,
        #[arg(long)]
        debug: bool,
        #[arg(long, default_value_t = 6550)]
        budget_mib: u32,
        #[arg(long)]
        smoke: bool,
        /// Measure N extra uncapped frames per preset after VG and VT settle.
        #[arg(long, requires = "smoke", value_parser = clap::value_parser!(u32).range(1..=3600))]
        profile_frames: Option<u32>,
        /// Use the original indexed path, skipping cluster preparation.
        #[arg(long)]
        indexed: bool,
        /// Keep every cluster resident, for comparison with the streaming path.
        #[arg(long, conflicts_with = "indexed")]
        resident_lod: bool,
        /// Additional budget for 64 KiB refinement pages. Roots are in the scene budget.
        #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(1..=8192))]
        mesh_budget_mib: u32,
        /// Prepare the cluster cache and exit without opening a GPU device.
        #[arg(long, conflicts_with_all = ["indexed", "capture", "debug_shots", "lod_walk", "smoke"])]
        prepare_only: bool,
        /// Screen-space error in pixels. Zero locks every meshlet at full detail.
        #[arg(long, default_value_t = 2.)]
        lod_error: f32,
        /// Start with the performance panel hidden. Press H to toggle it.
        #[arg(long)]
        no_hud: bool,
        /// Initial viewport or capture channel, matching F1-F10.
        #[arg(long, value_parser = clap::value_parser!(u8).range(1..=10), default_value_t = 1)]
        debug_view: u8,
        /// Save post-HUD images for all supported channels (street by default), then exit.
        #[arg(long, conflicts_with_all = ["capture", "no_hud"])]
        debug_shots: Option<PathBuf>,
        /// Record 201 GPU LOD samples and five images moving forward 32 m and back.
        #[arg(long, conflicts_with_all = ["capture", "debug_shots", "indexed"])]
        lod_walk: Option<PathBuf>,
        /// Use shaded RGB on the same forward/return route for shadow cache checks.
        #[arg(long, requires = "lod_walk")]
        walk_rgb: bool,
        /// Window or smoke test width in pixels. Capture presets stay at 1080p.
        #[arg(long, default_value_t = 1600, value_parser = clap::value_parser!(u32).range(1..=8192))]
        width: u32,
        #[arg(long, default_value_t = 900, value_parser = clap::value_parser!(u32).range(1..=8192))]
        height: u32,
    }

    const NAMES: [&str; 6] = ["sky", "street", "palm", "center", "map", "waterfront"];
    const MODES: [DisplayMode; 10] = [
        DisplayMode::Rgb,
        DisplayMode::EntityId,
        DisplayMode::Albedo,
        DisplayMode::Normal,
        DisplayMode::Depth,
        DisplayMode::Bounds,
        DisplayMode::Overdraw,
        DisplayMode::Meshlets,
        DisplayMode::Lod,
        DisplayMode::TexelDensity,
    ];

    fn supported_mode(index: usize, mesh: bool) -> Option<DisplayMode> {
        MODES
            .get(index)
            .copied()
            .filter(|mode| mesh || !matches!(mode, DisplayMode::Meshlets | DisplayMode::Lod))
    }

    fn inspection_pose(data: &[u8], material: u32) -> Result<(Pose, f32)> {
        #[derive(serde::Deserialize)]
        struct Audit {
            materials: Vec<Sample>,
        }
        #[derive(serde::Deserialize)]
        struct Sample {
            material: u32,
            camera: Option<[f64; 6]>,
        }
        let audit: Audit = serde_json::from_slice(data)?;
        let camera = audit
            .materials
            .into_iter()
            .find(|s| s.material == material)
            .and_then(|s| s.camera)
            .with_context(|| format!("No audit sample for material {material}"))?;
        sample_pose(camera)
    }

    fn sample_pose([x, y, z, a, b, c]: [f64; 6]) -> Result<(Pose, f32)> {
        let position = DVec3::new(x, y, z);
        let d = (DVec3::new(a, b, c) - position)
            .try_normalize()
            .context("Invalid audit camera")?;
        Ok((
            Pose {
                position,
                yaw: d.x.atan2(d.z),
                pitch: d.y.clamp(-1., 1.).asin(),
            },
            55.,
        ))
    }

    fn preset(n: usize) -> (Pose, f32) {
        let (p, t, fov) = match n {
            1 => (
                [-121.80862975, 4.65182136, -308.56658468],
                [-122.77862975, 4.72582136, -308.33558468],
                59.,
            ),
            2 => ([36., 4.45, 28.], [43., 7., 3.], 61.),
            3 => ([235., 240., 330.], [-125., 60., -275.], 55.),
            4 => ([0., 1080., 10.], [0., 0., 0.], 62.),
            5 => ([337.59, 6.09, 320.57], [330.94, 1.68, 313.11], 53.),
            _ => ([865., 620., 889.], [0., 0., 0.], 53.),
        };
        let position = DVec3::new(p[0], p[1], p[2]);
        let d = (DVec3::new(t[0], t[1], t[2]) - position)
            .try_normalize()
            .unwrap();
        (
            Pose {
                position,
                yaw: d.x.atan2(d.z),
                pitch: d.y.asin(),
            },
            fov,
        )
    }
    fn camera_view(pose: Pose, fov: f32, w: u32, h: u32, lod_error: Option<f32>) -> View {
        let cam = Camera::look_at(
            pose.position,
            pose.position + pose.direction(),
            fov,
            w as f32 / h as f32,
        );
        let mut v = View::new(w, h, cam);
        v.physical_sky = true;
        v.fxaa = true;
        v.exposure = 0.92;
        v.shadows = true;
        v.virtual_shadows = !matches!(
            std::env::var("VECTIS_VSM").as_deref(),
            Ok("0" | "off" | "false")
        );
        v.hi_z = true;
        v.mesh_shaders = lod_error.is_some();
        v.cluster_lod_error = lod_error.unwrap_or_default();
        v
    }
    pub(super) fn run() -> Result<()> {
        let startup = Instant::now();
        let args = Args::parse();
        let selected = args.preset.map(|n| usize::from(n - 1));
        let inspection = if let Some(material) = args.inspect {
            let path = std::env::var_os("VECTIS_MATERIAL_AUDIT")
                .map(PathBuf::from)
                .unwrap_or_else(|| args.dir.join("audit.json"));
            let data = fs::read(&path).with_context(|| {
                format!(
                    "Run audit_materials.py first. Missing audit at {}",
                    path.display()
                )
            })?;
            Some(inspection_pose(&data, material)?)
        } else {
            None
        };
        ensure!(
            args.lod_error.is_finite() && (0.0..=128.).contains(&args.lod_error),
            "--lod-error must be finite and in [0,128]"
        );
        if let Some(dir) = args
            .capture
            .as_ref()
            .or(args.debug_shots.as_ref())
            .or(args.lod_walk.as_ref())
        {
            ensure!(
                !dir.exists() || dir.read_dir()?.next().is_none(),
                "choose a new or empty capture directory: {}",
                dir.display()
            );
        }
        let lod_path = if args.indexed {
            None
        } else {
            let dense = super::lod::prepare(&args.dir)?;
            Some(if args.resident_lod {
                dense
            } else {
                super::pages::prepare(&dense)?
            })
        };
        if args.prepare_only {
            return Ok(());
        }
        eprintln!("[core] Opening packed scene and DX12 pipelines");
        let budget = u64::from(args.budget_mib) << 20;
        let mut renderer = Renderer::open_packed_scene_with_lod(
            &args.dir,
            budget,
            args.debug,
            lod_path.as_deref(),
        )?;
        let street = args.debug_shots.is_some() || args.lod_walk.is_some();
        let (pose, fov) =
            inspection.unwrap_or_else(|| preset(selected.unwrap_or(usize::from(street))));
        let [width, height] = if args.capture.is_some() && args.audit_batch.is_none() {
            [1920, 1080]
        } else {
            [args.width, args.height]
        };
        let mesh_budget = u64::from(args.mesh_budget_mib) << 20;
        let mut initial = camera_view(pose, fov, width, height, lod_path.map(|_| args.lod_error));
        initial.mesh_budget = mesh_budget;
        initial.virtual_geometry = initial.mesh_shaders && !args.resident_lod;
        let path = renderer.render_path(&initial);
        eprintln!("[core] Render path {}", serde_json::to_string(&path)?);
        let lod_error = path.mesh_shaders.then_some(args.lod_error);
        let mode = supported_mode(usize::from(args.debug_view - 1), path.mesh_shaders)
            .unwrap_or_else(|| {
                eprintln!(
                    "[core] F{} requires active mesh shaders. Showing RGB.",
                    args.debug_view
                );
                DisplayMode::Rgb
            });
        ensure!(
            args.lod_walk.is_none() || path.mesh_shaders,
            "--lod-walk requires Mesh Shader support"
        );
        eprintln!(
            "[core +{:.3}s] Scene ready",
            startup.elapsed().as_secs_f64()
        );
        // Native captures verify the visibility stream. Viewport debug colors
        // require the display pass, so use a hidden surface for those channels.
        let shots = if let Some(batch) = &args.audit_batch {
            let samples: std::collections::BTreeMap<u32, [f64; 6]> =
                serde_json::from_slice(&fs::read(batch)?)?;
            ensure!(!samples.is_empty(), "empty material batch");
            samples
                .into_iter()
                .map(|(id, camera)| {
                    let (pose, fov) = sample_pose(camera)?;
                    Ok((format!("material-{id}"), pose, fov))
                })
                .collect::<Result<Vec<_>>>()?
        } else if let Some(id) = args.inspect {
            vec![(format!("material-{id}"), pose, fov)]
        } else {
            selected
                .map_or(0..5, |n| n..n + 1)
                .map(|n| {
                    let (pose, fov) = preset(n);
                    (NAMES[n].to_owned(), pose, fov)
                })
                .collect()
        };
        if let Some(dir) = args
            .capture
            .as_ref()
            .filter(|_| mode == DisplayMode::Rgb && args.audit_batch.is_none())
        {
            for (name, pose, fov) in shots {
                let mut view = camera_view(pose, fov, width, height, lod_error);
                view.mesh_budget = mesh_budget;
                view.virtual_geometry = path.virtual_geometry;
                let folder = dir.join(&name);
                fs::create_dir_all(&folder)?;
                eprintln!("Rendering {name}");
                let frame = renderer.capture(&view)?;
                if let Some(stats) = renderer.vt_stats() {
                    eprintln!("VT {}", serde_json::to_string(&stats)?);
                    fs::write(folder.join("vt.json"), serde_json::to_vec_pretty(&stats)?)?;
                }
                let report = serde_json::to_string_pretty(&frame.telemetry)?;
                eprintln!("{report}");
                fs::write(folder.join("telemetry.json"), report)?;
                frame.export(&view, &folder)?;
                frame.verify()?;
            }
            ensure!(
                renderer.messages().is_empty(),
                "{:?}",
                renderer.messages().iter().take(4).collect::<Vec<_>>()
            );
            return Ok(());
        }
        let mut hud = Panel::default();
        hud.packed = true;
        hud.details = true;
        hud.gpu_budget = budget
            + if path.virtual_geometry {
                mesh_budget
            } else {
                0
            };
        hud.lod_error = lod_error;
        let mut controls = Controls::new("core".into(), [width, height]);
        controls.hud = !args.no_hud && args.capture.is_none() && args.lod_walk.is_none();
        let mut viewer = Viewer {
            startup,
            size: PhysicalSize::new(width, height),
            surface: None,
            window: None,
            renderer,
            keys: HashSet::new(),
            dragging: false,
            cursor: None,
            last: Instant::now(),
            pose,
            fov,
            frames: 0,
            vt_idle: 0,
            mesh_budget,
            virtual_geometry: path.virtual_geometry,
            selected,
            profile_frames: args.profile_frames,
            samples: None,
            smoke: args.smoke
                || args.debug_shots.is_some()
                || args.capture.is_some()
                || args.lod_walk.is_some(),
            debug_shots: args.debug_shots,
            audit_batch: args.audit_batch.is_some(),
            capture: args.capture.map(|dir| (dir, shots)),
            lod_walk: args.lod_walk,
            walk_rgb: args.walk_rgb,
            resume_error: if args.lod_error > 0. {
                args.lod_error
            } else {
                2.
            },
            mode,
            hud,
            controls,
            pending: Default::default(),
            error: None,
        };
        EventLoop::new()?.run_app(&mut viewer)?;
        if let Some(e) = viewer.error {
            return Err(e);
        }
        if let Some(surface) = viewer.surface.as_mut() {
            surface.drain()?;
        }
        viewer.renderer.drain()?;
        let messages = viewer.renderer.messages();
        ensure!(
            messages.is_empty(),
            "{:?}",
            messages.iter().take(4).collect::<Vec<_>>()
        );
        eprintln!("Presented {} frames", viewer.frames);
        Ok(())
    }

    use std::{collections::HashSet, time::Instant};
    use vectis_rhi_dx12::city::{surface::Surface, DisplayMode};
    use windows::Win32::Foundation::HWND;
    use winit::{
        application::ApplicationHandler,
        dpi::PhysicalSize,
        event::{ElementState, MouseButton, WindowEvent},
        event_loop::{ActiveEventLoop, EventLoop},
        keyboard::{KeyCode, PhysicalKey},
        raw_window_handle::{HasWindowHandle, RawWindowHandle},
        window::{Window, WindowId},
    };

    type CaptureShots = (PathBuf, Vec<(String, Pose, f32)>);

    struct Viewer {
        mode: DisplayMode,
        hud: Panel,
        controls: Controls,
        pending: std::collections::BTreeMap<u64, Frame>,
        debug_shots: Option<PathBuf>,
        audit_batch: bool,
        capture: Option<CaptureShots>,
        lod_walk: Option<PathBuf>,
        walk_rgb: bool,
        resume_error: f32,
        startup: Instant,
        size: PhysicalSize<u32>,
        surface: Option<Surface>,
        window: Option<Window>,
        renderer: Renderer,
        keys: HashSet<KeyCode>,
        dragging: bool,
        cursor: Option<(f64, f64)>,
        last: Instant,
        pose: Pose,
        fov: f32,
        frames: u64,
        vt_idle: u8,
        mesh_budget: u64,
        virtual_geometry: bool,
        selected: Option<usize>,
        profile_frames: Option<u32>,
        samples: Option<Vec<ProfileSample>>,
        smoke: bool,
        error: Option<anyhow::Error>,
    }
    // Fixed horizontal trajectory independent of frame rate and camera pitch.
    fn walk_pose(mut pose: Pose, step: u32) -> Pose {
        let distance = f64::from(step.min(200 - step)) * 0.32;
        let (s, c) = pose.yaw.sin_cos();
        pose.position = pose.position + DVec3::new(s, 0., c).scale(distance);
        pose
    }

    impl Viewer {
        fn open(&mut self, el: &ActiveEventLoop) -> Result<()> {
            let win = el.create_window(
                Window::default_attributes()
                    .with_title(if self.hud.lod_error.is_some() {
                        "Vectis | City core | 1-6 cameras | F1-F9 channels | F10 density | [ ] LOD error | 0 lock | G graph | H HUD"
                    } else {
                        "Vectis | City core | 1-6 cameras | F1-F7 channels | F10 density | G graph | H HUD"
                    })
                    .with_inner_size(self.size)
                    .with_visible(!self.smoke),
            )?;
            let RawWindowHandle::Win32(handle) = win.window_handle()?.as_raw() else {
                anyhow::bail!("Win32 required")
            };
            let size = win.inner_size();
            self.surface = Some(Surface::new(
                &self.renderer,
                HWND(handle.hwnd.get() as *mut _),
                size.width,
                size.height,
            )?);
            self.window = Some(win);
            // Invisible windows don't reliably receive redraw events on Win32.
            if let Some((dir, shots)) = self.capture.take() {
                for (name, pose, fov) in shots {
                    (self.pose, self.fov) = (pose, fov);
                    let folder = dir.join(name);
                    fs::create_dir_all(&folder)?;
                    if self.audit_batch {
                        self.mode = DisplayMode::Rgb;
                    }
                    self.warm_up()?;
                    let name = format!("{:?}.png", self.mode).to_ascii_lowercase();
                    self.surface
                        .as_mut()
                        .unwrap()
                        .request_screenshot(folder.join(name));
                    self.draw()?;
                    let report = serde_json::to_string_pretty(self.read_frame()?)?;
                    eprintln!("{report}");
                    fs::write(folder.join("telemetry.json"), report)?;
                    if self.audit_batch {
                        self.mode = DisplayMode::MaterialId;
                        self.surface
                            .as_mut()
                            .unwrap()
                            .request_screenshot(folder.join("id.png"));
                        self.draw()?;
                        self.read_frame()?;
                    }
                    if let Some(stats) = self.renderer.vt_stats() {
                        fs::write(folder.join("vt.json"), serde_json::to_vec_pretty(&stats)?)?;
                    }
                }
                el.exit();
            } else if let Some(dir) = self.lod_walk.take() {
                fs::create_dir_all(&dir)?;
                self.mode = if self.walk_rgb {
                    DisplayMode::Rgb
                } else {
                    DisplayMode::Lod
                };
                self.warm_up()?;
                let start = self.pose;
                let mut trace = Vec::with_capacity(201);
                for i in 0_u32..=200 {
                    self.pose = walk_pose(start, i);
                    if i.is_multiple_of(50) {
                        self.surface
                            .as_mut()
                            .unwrap()
                            .request_screenshot(dir.join(format!("lod-{i:03}.png")));
                    }
                    self.draw()?;
                    let pose = self.pose;
                    let error = self.hud.lod_error;
                    let frame = self.read_frame()?;
                    let m = frame.mesh.as_ref().context("missing mesh counters")?;
                    let fixed =
                        (m.meshlets - m.culled).saturating_sub(m.lod_histogram.iter().sum());
                    trace.push(serde_json::json!({
                        "step": i, "frame": frame.frame, "pose": pose, "lod_error": error,
                        "levels": m.lod_histogram, "fixed": fixed, "triangles": m.triangles,
                        "skipped": m.lod_skipped, "gpu_ms": frame.gpu_ms, "vsm": frame.vsm,
                        "sun_depth_ms": frame.passes.get("sun_depth"), "rgb": self.walk_rgb
                    }));
                }
                fs::write(dir.join("lod.json"), serde_json::to_vec(&trace)?)?;
                el.exit();
            } else if let Some(dir) = self.debug_shots.take() {
                fs::create_dir_all(&dir)?;
                self.mode = DisplayMode::Rgb;
                self.warm_up()?;
                for i in 0..MODES.len() {
                    let Some(mode) = supported_mode(i, self.hud.lod_error.is_some()) else {
                        continue;
                    };
                    self.mode = mode;
                    for _ in 0..6 {
                        self.draw()?;
                    }
                    ensure!(
                        self.hud.model.sample(self.frames).is_some(),
                        "missing GPU counters for {mode:?}"
                    );
                    let file = dir.join(format!("{}-{mode:?}.png", i + 1).to_ascii_lowercase());
                    self.surface
                        .as_mut()
                        .unwrap()
                        .request_screenshot(file.clone());
                    self.draw()?;
                    fs::write(
                        file.with_extension("json"),
                        serde_json::to_vec_pretty(self.read_frame()?)?,
                    )?;
                    ensure!(!self.hud.mesh.verts.is_empty(), "empty HUD");
                    eprintln!("Captured {mode:?} with HUD");
                }
                self.mode = DisplayMode::Rgb;
                self.hud.details = false;
                for _ in 0..6 {
                    self.draw()?;
                }
                self.surface
                    .as_mut()
                    .unwrap()
                    .request_screenshot(dir.join("graph.png"));
                self.draw()?;
                self.controls.hud = false;
                self.surface
                    .as_mut()
                    .unwrap()
                    .request_screenshot(dir.join("clean.png"));
                self.draw()?;
                ensure!(self.hud.mesh.verts.is_empty(), "HUD still visible");
                el.exit();
            } else if self.smoke {
                for (n, name) in NAMES.iter().enumerate() {
                    if self.selected.is_some_and(|id| id != n) {
                        continue;
                    }
                    (self.pose, self.fov) = preset(n);
                    self.vt_idle = 0;
                    let start = Instant::now();
                    let first = self.frames;
                    // Keep cold start and camera cuts separate from steady-state timings.
                    let entry = if self.profile_frames.is_some() {
                        self.draw()?;
                        Some(self.read_frame()?.clone())
                    } else {
                        None
                    };
                    loop {
                        self.draw()?;
                        if self.vt_idle >= 6 {
                            break;
                        }
                        ensure!(
                            start.elapsed().as_secs() < 90,
                            "VT streaming timed out at {name}"
                        );
                    }
                    if let Some(stats) = self.renderer.vt_stats() {
                        eprintln!("{name} VT {}", serde_json::to_string(&stats)?);
                    }
                    eprintln!(
                        "[core] {name} settled in {:.3}s ({} frames)",
                        start.elapsed().as_secs_f64(),
                        self.frames - first
                    );
                    if let (Some(count), Some(entry)) = (self.profile_frames, entry) {
                        self.profile(name, count, &entry)?;
                    }
                }
                el.exit();
            } else {
                self.window.as_ref().unwrap().request_redraw();
            }
            Ok(())
        }

        fn profile(&mut self, name: &str, count: u32, entry: &Frame) -> Result<()> {
            self.read_frame()?;
            self.samples = Some(Vec::with_capacity(count as usize));
            let start = Instant::now();
            for _ in 0..count {
                self.draw()?;
            }
            let last = self.read_frame()?.clone();
            let elapsed = start.elapsed().as_secs_f64();
            let samples = self.samples.take().unwrap();
            ensure!(samples.len() == count as usize, "incomplete GPU profile");
            let updated: u64 = samples.iter().map(|s| u64::from(s.shadow_updates)).sum();
            let sorted = |get: fn(&ProfileSample) -> f64| {
                let mut values: Vec<_> = samples.iter().map(get).collect();
                values.sort_unstable_by(f64::total_cmp);
                values
            };
            let times = sorted(|s| s.total);
            let mid = times.len() / 2;
            let report = serde_json::json!({
                "preset": name, "frames": count, "fps": f64::from(count) / elapsed,
                "gpu_median_ms": times[times.len()/2],
                "gpu_p95_ms": times[(times.len()*95).div_ceil(100)-1],
                "phase_median_ms": {
                    "hiz_depth_plus_diag_depth": sorted(|s| s.visibility)[mid],
                    "opaque": sorted(|s| s.resolve)[mid],
                    "blend": sorted(|s| s.blend)[mid],
                },
                "entry": entry, "warm_vsm_updates": updated,
                "last": last,
            });
            println!("{report}");
            Ok(())
        }

        fn warm_up(&mut self) -> Result<()> {
            self.vt_idle = 0;
            let start = Instant::now();
            while self.vt_idle < 6 {
                self.draw()?;
                ensure!(start.elapsed().as_secs() < 90, "VT warmup timed out");
            }
            Ok(())
        }

        // Readback for diagnostics only. Never label a prior frame's delayed
        // GPU results with the position or display mode of a new camera.
        fn read_frame(&mut self) -> Result<&Frame> {
            for result in self.renderer.drain()? {
                self.sample(result);
            }
            self.hud
                .model
                .sample(self.frames)
                .filter(|f| f.frame == self.frames)
                .context("missing GPU counters for captured frame")
        }

        fn sample(&mut self, result: FrameResult) {
            let t = result.telemetry;
            if let Some(times) = &mut self.samples {
                let pass = |name: &str| t.passes.get(name).copied().unwrap_or_default();
                times.push(ProfileSample {
                    total: t.gpu_ms,
                    shadow_updates: t.vsm.map_or(0, |v| v.updated),
                    visibility: pass("hiz_depth") + pass("diag_depth"),
                    resolve: pass("opaque"),
                    blend: pass("blend"),
                });
            }
            if let Some(mut frame) = self.pending.remove(&t.frame) {
                frame.gpu_ms = t.gpu_ms;
                frame.visible = t.visible;
                frame.instances = t.instances;
                frame.triangles = t.triangles;
                frame.near = t.near;
                frame.occlusion = t.occlusion;
                frame.vsm = t.vsm;
                frame.mesh = t.mesh;
                frame.fence = t.fence;
                frame.frequency = t.frequency;
                frame.passes = t
                    .passes
                    .into_iter()
                    .map(|(k, v)| (k.to_owned(), v))
                    .collect();
                self.hud.push_completed(frame, t.gpu_end_tick);
            }
        }

        fn draw(&mut self) -> Result<()> {
            use KeyCode::*;
            let win = self.window.as_ref().unwrap();
            let size = win.inner_size();
            if size.width == 0 || size.height == 0 {
                return Ok(());
            }
            let elapsed = self.last.elapsed().as_secs_f64();
            let dt = elapsed.min(0.1);
            self.last = Instant::now();
            let pressed = |k| self.keys.contains(&k);
            let axis = |a, b| f64::from(pressed(a) as i32 - pressed(b) as i32);
            let speed = if pressed(ShiftLeft) || pressed(ShiftRight) {
                150.
            } else if self.pose.position.y < 16. {
                5.
            } else {
                32.
            };
            let (s, c) = self.pose.yaw.sin_cos();
            let side = axis(KeyD, KeyA);
            self.pose.position = self.pose.position
                + (self.pose.direction().scale(axis(KeyW, KeyS))
                    + DVec3::new(-side * c, axis(KeyE, KeyQ), side * s))
                .scale(dt * speed);
            let mut view = camera_view(
                self.pose,
                self.fov,
                size.width,
                size.height,
                self.hud.lod_error,
            );
            view.set_display(self.mode);
            if self.audit_batch {
                view.shadows = false;
            }
            view.mesh_budget = self.mesh_budget;
            view.virtual_geometry = self.virtual_geometry;
            self.frames += 1;
            self.pending.insert(
                self.frames,
                Frame {
                    frame: self.frames,
                    position: self.pose.position.to_array(),
                    gpu_bytes: self.renderer.memory().bytes + self.renderer.mesh_bytes(),
                    ..Default::default()
                },
            );
            self.renderer.submit(self.frames, &view)?;
            for result in self.renderer.take_ready()? {
                self.sample(result);
            }
            self.pending.retain(|id, _| *id + 6 >= self.frames);
            self.controls.resize([size.width, size.height]);
            let progress = self.renderer.vt_progress();
            self.hud.vt = progress;
            self.hud.layout(
                &self.controls,
                self.frames,
                self.mode,
                self.hud.lod_error.is_some(),
            )?;
            self.surface.as_mut().unwrap().present(
                &self.renderer,
                None,
                &mut self.hud.mesh,
                false,
            )?;
            if self.frames == 1 {
                eprintln!(
                    "[core +{:.3}s] First frame presented ({}x{})",
                    self.startup.elapsed().as_secs_f64(),
                    size.width,
                    size.height
                );
                self.last = Instant::now();
            }
            if self.renderer.packed_detail_pending() {
                self.vt_idle = 0;
            } else if let Some([capacity, _, requested, missing]) = progress {
                self.vt_idle = if missing <= requested.saturating_sub(capacity) {
                    self.vt_idle.saturating_add(1)
                } else {
                    0
                };
            } else {
                self.vt_idle = self.vt_idle.saturating_add(1);
            }
            if !self.smoke
                && (!self.keys.is_empty()
                    || self.window.as_ref().unwrap().has_focus()
                    || self.vt_idle < 6)
            {
                self.window.as_ref().unwrap().request_redraw();
            }
            Ok(())
        }

        fn event(&mut self, el: &ActiveEventLoop, event: WindowEvent) -> Result<()> {
            use KeyCode::*;
            if !matches!(event, WindowEvent::RedrawRequested) || !self.keys.is_empty() {
                self.vt_idle = 0;
            }
            match event {
                WindowEvent::CloseRequested => el.exit(),
                WindowEvent::RedrawRequested if !self.smoke => return self.draw(),
                WindowEvent::Resized(s) => {
                    self.surface
                        .as_mut()
                        .unwrap()
                        .resize(&mut self.renderer, s.width, s.height)?
                }
                WindowEvent::Focused(false) => {
                    self.dragging = false;
                    self.cursor = None;
                    self.keys.clear();
                }
                WindowEvent::Focused(true) => self.last = Instant::now(),
                WindowEvent::KeyboardInput { event, .. } => {
                    if let PhysicalKey::Code(k) = event.physical_key {
                        if event.state == ElementState::Released {
                            self.keys.remove(&k);
                        } else if !event.repeat {
                            if k == Escape {
                                el.exit();
                            }
                            if let Some(index) = [F1, F2, F3, F4, F5, F6, F7, F8, F9, F10]
                                .iter()
                                .position(|&key| key == k)
                            {
                                self.mode = supported_mode(index, self.hud.lod_error.is_some())
                                    .unwrap_or(DisplayMode::Rgb);
                            }
                            if let Some(error) = self.hud.lod_error.as_mut() {
                                match k {
                                    BracketLeft => {
                                        *error = if *error <= 0.125 { 0. } else { *error * 0.5 }
                                    }
                                    BracketRight => *error = (*error * 2.).clamp(0.125, 128.),
                                    Digit0 | Numpad0 => {
                                        *error = if *error > 0. { 0. } else { self.resume_error }
                                    }
                                    _ => {}
                                }
                                if *error > 0. {
                                    self.resume_error = *error;
                                }
                            }
                            if k == KeyH {
                                self.controls.hud = !self.controls.hud;
                            }
                            if k == KeyG {
                                self.hud.details = !self.hud.details;
                                self.controls.hud = true;
                            }
                            if let Some(n) = [Digit1, Digit2, Digit3, Digit4, Digit5, Digit6]
                                .iter()
                                .position(|&v| v == k)
                            {
                                (self.pose, self.fov) = preset(n);
                            }
                            if matches!(
                                k,
                                KeyW | KeyA | KeyS | KeyD | KeyQ | KeyE | ShiftLeft | ShiftRight
                            ) {
                                if self.keys.is_empty() {
                                    self.last = Instant::now();
                                }
                                self.keys.insert(k);
                            }
                        }
                    }
                }
                WindowEvent::MouseInput {
                    state,
                    button: MouseButton::Left,
                    ..
                } => self.dragging = state == ElementState::Pressed,
                WindowEvent::CursorMoved { position, .. } => {
                    let prev = self.cursor.replace((position.x, position.y));
                    if !self.dragging {
                        return Ok(());
                    }
                    if let Some((x, y)) = prev {
                        self.pose.yaw -= (position.x - x) * 0.003;
                        self.pose.pitch =
                            (self.pose.pitch - (position.y - y) * 0.003).clamp(-1.56, 1.56);
                    }
                }
                _ => return Ok(()),
            }
            self.window.as_ref().unwrap().request_redraw();
            Ok(())
        }
    }
    impl ApplicationHandler for Viewer {
        fn resumed(&mut self, el: &ActiveEventLoop) {
            if self.window.is_none() {
                if let Err(e) = self.open(el) {
                    self.error = Some(e);
                    el.exit();
                }
            }
        }
        fn window_event(&mut self, el: &ActiveEventLoop, _: WindowId, event: WindowEvent) {
            if let Err(e) = self.event(el, event) {
                self.error = Some(e);
                el.exit();
            }
        }
    }

    #[test]
    fn packed_debug_modes_and_leaf_lock() {
        let args = Args::try_parse_from([
            "core_city",
            "pack",
            "--debug-view",
            "9",
            "--lod-error",
            "0",
            "--preset",
            "6",
        ])
        .unwrap();
        assert_eq!(
            supported_mode(usize::from(args.debug_view - 1), true),
            Some(DisplayMode::Lod)
        );
        assert_eq!(supported_mode(7, true), Some(DisplayMode::Meshlets));
        assert_eq!(supported_mode(7, false), None);
        assert_eq!(supported_mode(8, false), None);
        for mesh in [false, true] {
            assert_eq!(supported_mode(9, mesh), Some(DisplayMode::TexelDensity));
        }
        let (pose, fov) = preset(usize::from(args.preset.unwrap() - 1));
        let locked = camera_view(pose, fov, 1920, 1080, Some(args.lod_error));
        assert!(locked.hi_z && locked.mesh_shaders && !locked.virtual_geometry);
        assert_eq!(locked.cluster_lod_error, 0.);
        assert!(!camera_view(pose, fov, 1920, 1080, None).mesh_shaders);
        assert!(
            Args::try_parse_from(["core_city", "pack", "--indexed", "--prepare-only"]).is_err()
        );
    }

    #[test]
    fn inspection_uses_material_id_not_report_order() {
        let data = br#"{"materials":[{"material":72,"camera":[1,2,3,1,2,4]},{"material":0,"camera":null}]}"#;
        let (p, _) = inspection_pose(data, 72).unwrap();
        assert_eq!(p.position.to_array(), [1., 2., 3.]);
        assert_eq!(p.direction().to_array(), [0., 0., 1.]);
        assert!(inspection_pose(data, 0).is_err());
        assert!(inspection_pose(data, 11).is_err());
    }

    #[test]
    fn packed_walk_has_equal_outbound_and_return_poses() {
        let (start, _) = preset(1);
        assert_eq!(walk_pose(start, 0), start);
        let far = walk_pose(start, 100);
        assert_eq!(far.position.y, start.position.y);
        assert!(((far.position - start.position).length() - 32.).abs() < 1e-10);
        for i in 0..=100 {
            assert_eq!(walk_pose(start, i), walk_pose(start, 200 - i));
        }
    }
}
