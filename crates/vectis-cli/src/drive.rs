//! Interactive V0.3 Driving + Character + Ragdoll Viewport (`vectis drive`).
//!
//! Runs Jolt physics strictly at 60 Hz via `FixedClock` while interpolating
//! chassis, 4 independent wheels, character, 7 ragdoll limbs, dynamic props,
//! and `FollowCamera` smoothly at display refresh rate (120+ FPS) via `RenderPose::interpolate`.

#[cfg(feature = "jolt")]
use super::gpu;
use super::Cli;
use anyhow::Result;
use std::path::PathBuf;

#[derive(Debug, clap::Args)]
pub struct DriveArgs {
    #[command(flatten)]
    pub appearance: super::gpu::Appearance,
    /// Path to the `.vworld` scene (defaults to `examples/driving_city/world.vworld`).
    #[arg(long, default_value = "examples/driving_city/world.vworld")]
    pub world: PathBuf,
    /// Optional 60 Hz driving track JSON for F3 / `--replay` deterministic playback.
    #[arg(long)]
    pub track: Option<PathBuf>,
    /// Bake cache directory.
    #[arg(long)]
    pub build_dir: Option<PathBuf>,
    #[arg(long, default_value_t = 1600)]
    pub width: u32,
    #[arg(long, default_value_t = 900)]
    pub height: u32,
    /// Start on foot beside the sedan instead of seated in the driver's seat.
    #[arg(long)]
    pub on_foot: bool,
    /// Immediately begin deterministic replay of `--track` (or `tracks/v03_drive_track.json`).
    #[arg(long)]
    pub replay: bool,
    /// Hide the egui driving HUD.
    #[arg(long)]
    pub no_hud: bool,
    /// Exercise the real swapchain and exit after a bounded number of frames.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..=100000))]
    pub smoke_frames: Option<u64>,
    #[arg(long, requires = "smoke_frames")]
    pub hidden: bool,
    /// Explicit post-HUD swapchain screenshot on the final smoke frame.
    #[arg(long, requires = "smoke_frames")]
    pub screenshot: Option<PathBuf>,
}

#[cfg(not(feature = "jolt"))]
pub fn execute(_cli: &Cli, _args: &DriveArgs) -> Result<()> {
    Err(super::drive_sim::jolt_unavailable_error())
}

#[cfg(feature = "jolt")]
pub fn execute(cli: &Cli, args: &DriveArgs) -> Result<()> {
    inner::execute(cli, args)
}

#[cfg(feature = "jolt")]
mod inner {
    use super::*;
    use crate::drive_sim::{
        load_baked_instances, register_dynamic_visual_ids, DriveControlInput, DriveSim,
        DriveTickTelemetry, DriveTrackFile,
    };
    use crate::resolve_adapter_selection;
    use anyhow::{ensure, Context};
    use egui::{epaint::Primitive, pos2, vec2, Align2, Color32, FontId, Rect};
    use serde_json::json;
    use std::collections::BTreeSet;
    use std::sync::Arc;
    use std::time::{Duration, Instant};
    use vectis_math::DVec3;
    use vectis_physics_jolt::{quat_from_axis_angle, CharacterInput};
    use vectis_protocol::DiagnosticChannel as Ch;
    use vectis_render::{
        controls::{FixedClock, Pose},
        diagnostics::visualize,
        scene::{Library, Sources},
    };
    use vectis_rhi_dx12::city::{
        surface::{Batch, HudVertex, Overlay, Surface},
        FrameResult, Renderer, View,
    };
    use vectis_world::{ChunkStaticInstance, WorldManifest};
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

    const MAX_CATCHUP_SUBSTEPS: u32 = 4;

    #[derive(Default)]
    struct DriveHud {
        mesh: Overlay,
        context: egui::Context,
        last_gpu_ms: f64,
        last_visible: u32,
        last_instances: u32,
        last_triangles: u32,
        gpu_frame_seen: bool,
    }

    struct HudSnapshot<'a> {
        width: u32,
        height: u32,
        show: bool,
        frame_ms: f64,
        channel: Ch,
        free_cam: bool,
        replay_active: bool,
        replay_tick: u64,
        replay_total: u64,
        clock: FixedClock,
        missing_stalls: u64,
        hint: &'a str,
        telemetry: &'a DriveTickTelemetry,
    }

    impl DriveHud {
        fn push_frame_result(&mut self, res: &FrameResult) {
            self.last_gpu_ms = res.telemetry.gpu_ms;
            self.last_visible = res.telemetry.visible;
            self.last_instances = res.telemetry.instances;
            self.last_triangles = res.telemetry.triangles;
            self.gpu_frame_seen = true;
        }

        fn layout(&mut self, snap: &HudSnapshot<'_>) -> Result<()> {
            self.mesh.verts.clear();
            self.mesh.batches.clear();
            if !snap.show {
                return Ok(());
            }
            let width = snap.width as f32;
            let height = snap.height as f32;
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(pos2(0.0, 0.0), vec2(width, height))),
                ..Default::default()
            };

            let fps = if snap.frame_ms > 0.05 {
                1000.0 / snap.frame_ms
            } else {
                0.0
            };
            let kmh = snap.telemetry.vehicle_speed_mps * 3.6;
            let cam_mode = if snap.free_cam { "FREE" } else { "FOLLOW" };
            let run_mode = if snap.clock.paused {
                "PAUSED"
            } else if snap.replay_active {
                "REPLAY"
            } else {
                "LIVE"
            };
            let gpu_str = if self.gpu_frame_seen {
                format!("{:>5.2} ms", self.last_gpu_ms)
            } else {
                "  -- ms".to_string()
            };

            let mut lines = Vec::with_capacity(14);
            lines.push(format!(
                "{:>5.0} fps   frame {:>5.2} ms   GPU {}   phys {:>5.3} ms",
                fps, snap.frame_ms, gpu_str, snap.telemetry.physics_step_ms
            ));
            lines.push(format!(
                "Speed {:>5.1} m/s ({:>5.1} km/h)   RPM {:>5.0}   Gear {:>2}",
                snap.telemetry.vehicle_speed_mps,
                kmh,
                snap.telemetry.engine_rpm,
                snap.telemetry.gear
            ));
            for pair in snap.telemetry.wheels.chunks(2) {
                let fmt_w = |w: &crate::drive_sim::WheelTelemetry| {
                    let g = if w.grounded { "G" } else { "-" };
                    let pct = (w.suspension_compression * 100.0).round() as i32;
                    format!("{}[{}] {:.2}m {:>3}%", w.name, g, w.suspension_length, pct)
                };
                if pair.len() == 2 {
                    lines.push(format!("{}    {}", fmt_w(&pair[0]), fmt_w(&pair[1])));
                } else if let Some(w) = pair.first() {
                    lines.push(fmt_w(w));
                }
            }
            lines.push(format!(
                "Tick {:>6}   Catch-up {:>3}   Chunk ({:>2}, {:>2})   Stalls {}",
                snap.clock.tick,
                snap.clock.total_catchup_steps,
                snap.telemetry.chunk_coord[0],
                snap.telemetry.chunk_coord[1],
                snap.missing_stalls
            ));
            lines.push(format!(
                "Bodies {:>3}   Constraints {:>2}   Contacts {:>2}   Draw {}/{}",
                snap.telemetry.live_body_count,
                snap.telemetry.constraint_count,
                snap.telemetry.contact_count,
                self.last_visible,
                self.last_instances
            ));
            if snap.replay_active {
                lines.push(format!(
                    "Replay Track  tick {} / {}   phase: {}",
                    snap.replay_tick, snap.replay_total, snap.telemetry.phase
                ));
            } else if !snap.hint.is_empty() {
                lines.push(snap.hint.to_string());
            }

            let mut out = self.context.run_ui(raw, |ui| {
                let painter = ui.painter();
                let accent = Color32::from_rgb(103, 230, 199);
                let warn = Color32::from_rgb(255, 198, 92);
                let muted = Color32::from_rgb(163, 184, 199);
                let bottom = 114.0 + lines.len() as f32 * 18.0;
                painter.rect_filled(
                    Rect::from_min_max(pos2(14.0, 14.0), pos2(608.0, bottom)),
                    8.0,
                    Color32::from_rgba_unmultiplied(10, 19, 29, 232),
                );
                painter.rect_filled(
                    Rect::from_min_size(pos2(26.0, 27.0), vec2(3.0, 15.0)),
                    1.0,
                    accent,
                );
                let text = |x, y, body: String, color| {
                    painter.text(
                        pos2(x, y),
                        Align2::LEFT_TOP,
                        body,
                        FontId::monospace(13.5),
                        color,
                    );
                };
                text(
                    39.0,
                    26.0,
                    format!(
                        "VECTIS V0.3  /  {}  /  {}  /  {}  /  {:?}",
                        snap.telemetry.control_mode, cam_mode, run_mode, snap.channel
                    ),
                    accent,
                );
                for (i, line) in lines.iter().enumerate() {
                    let color = if i < 2 {
                        Color32::WHITE
                    } else if line.starts_with("Replay") {
                        warn
                    } else {
                        muted
                    };
                    text(26.0, 54.0 + 18.0 * i as f32, line.to_owned(), color);
                }
                text(
                    26.0,
                    bottom - 40.0,
                    "WASD drive/walk   Space brake/jump   E enter/exit   R ragdoll/recover"
                        .to_string(),
                    accent,
                );
                text(
                    26.0,
                    bottom - 22.0,
                    "F1 wireframe   F2 follow/free cam   F3 replay   P pause   H HUD   Esc exit"
                        .to_string(),
                    muted,
                );
            });

            for (id, deltas) in out.textures_delta.set.drain() {
                for delta in deltas {
                    ensure!(id == egui::TextureId::Managed(0), "unexpected egui texture");
                    let egui::ImageData::Color(image) = delta.image;
                    let [w, h] = image.resolution();
                    if delta.pos.is_none() {
                        self.mesh.dims = [w as u32, h as u32];
                        self.mesh.image.resize(w * h, 0);
                    }
                    let [x, y] = delta.pos.unwrap_or([0, 0]);
                    let stride = self.mesh.dims[0] as usize;
                    ensure!(
                        x + w <= stride && y + h <= self.mesh.dims[1] as usize,
                        "egui font patch out of range"
                    );
                    for (j, row) in image.pixels().chunks_exact(w).enumerate() {
                        let start = (y + j) * stride + x;
                        for (dst, p) in self.mesh.image[start..start + w].iter_mut().zip(row) {
                            *dst = u32::from_le_bytes(p.to_array());
                        }
                    }
                    self.mesh.dirty = true;
                }
            }
            out.textures_delta.clear();
            let scale = out.pixels_per_point;
            for clipped in self.context.tessellate(out.shapes, scale) {
                let Primitive::Mesh(mesh) = clipped.primitive else {
                    continue;
                };
                ensure!(
                    mesh.texture_id == egui::TextureId::Managed(0),
                    "unexpected overlay texture"
                );
                let first = self.mesh.verts.len() as u32;
                for idx in mesh.indices {
                    let v = &mesh.vertices[idx as usize];
                    self.mesh.verts.push(HudVertex {
                        pos: [
                            v.pos.x * scale * 2.0 / width - 1.0,
                            1.0 - v.pos.y * scale * 2.0 / height,
                        ],
                        uv: [v.uv.x, v.uv.y],
                        color: u32::from_le_bytes(v.color.to_array()),
                    });
                }
                let clip = clipped.clip_rect;
                let x = |v: f32| (v * scale).clamp(0.0, width).round() as i32;
                let y = |v: f32| (v * scale).clamp(0.0, height).round() as i32;
                self.mesh.batches.push(Batch {
                    first,
                    count: self.mesh.verts.len() as u32 - first,
                    scissor: [x(clip.min.x), y(clip.min.y), x(clip.max.x), y(clip.max.y)],
                });
            }
            Ok(())
        }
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

    struct DriveApp<'a> {
        args: &'a DriveArgs,
        manifest: WorldManifest,
        instances: Vec<ChunkStaticInstance>,
        sim: DriveSim,
        renderer: Renderer,
        surface: Option<Surface>,
        window: Option<Arc<Window>>,
        track: Option<DriveTrackFile>,
        replay_active: bool,
        replay_tick: u64,
        clock: FixedClock,
        free_cam: bool,
        free_pose: Pose,
        channel: Ch,
        wireframe_overlay: bool,
        show_hud: bool,
        focused: bool,
        size: [u32; 2],
        keys: BTreeSet<KeyCode>,
        drag: bool,
        mouse: Option<(f64, f64)>,
        last_instant: Instant,
        frame: u64,
        hud: DriveHud,
        last_telemetry: DriveTickTelemetry,
        hint: String,
        visited_channels: BTreeSet<Ch>,
        error: Option<anyhow::Error>,
    }

    impl DriveApp<'_> {
        fn initialize(&mut self, el: &ActiveEventLoop) -> Result<()> {
            let [w, h] = self.size;
            let window = Arc::new(
                el.create_window(
                    Window::default_attributes()
                        .with_title("Vectis V0.3 | Driving City")
                        .with_inner_size(PhysicalSize::new(w, h))
                        .with_visible(!self.args.hidden),
                )?,
            );
            let RawWindowHandle::Win32(handle) = window.window_handle()?.as_raw() else {
                anyhow::bail!("Win32 window required")
            };
            let hwnd = HWND(handle.hwnd.get() as *mut _);
            let size = window.inner_size();
            self.size = [size.width.max(1), size.height.max(1)];
            self.surface = Some(Surface::new(
                &self.renderer,
                hwnd,
                self.size[0],
                self.size[1],
            )?);
            self.window = Some(window);
            self.last_instant = Instant::now();
            Ok(())
        }

        fn restart_replay(&mut self) -> Result<()> {
            let Some(track) = &self.track else {
                self.hint = "No driving track JSON found for F3 replay".to_string();
                return Ok(());
            };
            let mut fresh = DriveSim::from_baked(self.manifest.clone(), self.instances.clone())?;
            fresh.enter_vehicle()?;
            let (dyn_ents, dyn_rots) = fresh.interpolated_dynamic_updates(1.0);
            self.renderer
                .update_dynamic_instances(&dyn_ents, Some(&dyn_rots))?;
            self.sim = fresh;
            self.clock = FixedClock::new();
            self.replay_active = true;
            self.replay_tick = 0;
            self.free_cam = false;
            self.last_telemetry = self.sim.collect_telemetry("replay_start", 0.0, 0)?;
            self.hint = format!(
                "Replaying {} ({} ticks)",
                track.vehicle_entity_id, track.total_ticks
            );
            Ok(())
        }

        fn live_vehicle_input(&self) -> DriveControlInput {
            use KeyCode::*;
            let held = |k| self.keys.contains(&k);
            let mut throttle = 0.0_f32;
            let mut brake = 0.0_f32;
            if held(KeyW) || held(ArrowUp) {
                throttle += 1.0;
            }
            if held(KeyS) || held(ArrowDown) {
                let fwd = self
                    .sim
                    .vehicle_state()
                    .map(|v| v.forward_speed_mps)
                    .unwrap_or(0.0);
                if fwd > 0.5 {
                    brake = 1.0;
                } else {
                    throttle -= 0.7;
                }
            }
            let steer = (if held(KeyD) || held(ArrowRight) {
                1.0
            } else {
                0.0
            }) - (if held(KeyA) || held(ArrowLeft) {
                1.0
            } else {
                0.0
            });
            let handbrake = if held(Space) { 1.0 } else { 0.0 };
            DriveControlInput {
                throttle,
                brake,
                steer,
                handbrake,
            }
        }

        fn live_character_input(&self) -> CharacterInput {
            use KeyCode::*;
            let held = |k| self.keys.contains(&k);
            let fwd_in = (if held(KeyW) || held(ArrowUp) {
                1.0
            } else {
                0.0
            }) - (if held(KeyS) || held(ArrowDown) {
                1.0
            } else {
                0.0
            });
            let right_in = (if held(KeyD) || held(ArrowRight) {
                1.0
            } else {
                0.0
            }) - (if held(KeyA) || held(ArrowLeft) {
                1.0
            } else {
                0.0
            });
            let cam_dir = self.sim.follow_cam.curr_target - self.sim.follow_cam.curr_eye;
            let fwd = DVec3::new(cam_dir.x, 0.0, cam_dir.z)
                .try_normalize()
                .unwrap_or(DVec3::UNIT_X);
            let right = DVec3::new(-fwd.z, 0.0, fwd.x);
            let raw = fwd.scale(fwd_in) + right.scale(right_in);
            let speed = if held(ShiftLeft) { 5.2 } else { 3.2 };
            let vel = raw
                .try_normalize()
                .map(|d| d.scale(speed))
                .unwrap_or(DVec3::ZERO);
            let rotation = raw.try_normalize().map(|d| {
                let yaw = d.x.atan2(d.z);
                quat_from_axis_angle([0.0, 1.0, 0.0], yaw)
            });
            CharacterInput {
                desired_velocity_xz: [vel.x, vel.z],
                jump_velocity_y: if held(Space) { 4.6 } else { 0.0 },
                rotation,
            }
        }

        fn step_free_camera(&mut self, dt: f64) {
            use KeyCode::*;
            let held = |k| f64::from(u8::from(self.keys.contains(&k)));
            let f = self.free_pose.direction();
            let (s, c) = self.free_pose.yaw.sin_cos();
            let speed = if self.keys.contains(&ShiftLeft) {
                64.0
            } else {
                22.0
            };
            let dist = speed * dt;
            let forward = held(KeyW) - held(KeyS);
            let right = held(KeyD) - held(KeyA);
            let rise = held(KeyE) - held(KeyQ);
            self.free_pose.position = self.free_pose.position
                + DVec3::new(
                    dist * (forward * f.x - right * c),
                    dist * (forward * f.y + rise),
                    dist * (forward * f.z + right * s),
                );
        }

        fn draw(&mut self, el: &ActiveEventLoop) -> Result<()> {
            if el.exiting() || self.surface.is_none() || self.size[0] == 0 || self.size[1] == 0 {
                return Ok(());
            }
            if !self.focused && self.args.smoke_frames.is_none() {
                return Ok(());
            }

            let now = Instant::now();
            let wall_dt = (now - self.last_instant).as_secs_f64();
            self.last_instant = now;
            let smoke = self.args.smoke_frames.is_some();
            // In smoke mode exercise exact 120 FPS cadence on a 60 Hz physics clock!
            let sim_dt = if smoke { 1.0 / 120.0 } else { wall_dt };

            if smoke {
                if self.frame == 10 {
                    self.wireframe_overlay = true;
                    self.renderer.set_debug_wireframe_overlay(true);
                } else if self.frame == 15 {
                    self.wireframe_overlay = false;
                    self.renderer.set_debug_wireframe_overlay(false);
                } else if self.frame == 20 {
                    self.channel = Ch::WireframeBounds;
                } else if self.frame == 22 {
                    self.channel = Ch::Rgb;
                }
            }

            if self.free_cam {
                self.step_free_camera(sim_dt);
            }

            // Strictly 60 Hz fixed stepping decoupled from 120+ FPS display refresh.
            let substeps = self.clock.consume_steps(sim_dt, MAX_CATCHUP_SUBSTEPS);
            for _ in 0..substeps {
                if self.replay_active {
                    let (vi, phase, finished) = match &self.track {
                        Some(t) => {
                            let inp = t.input_at_tick(self.replay_tick);
                            let name = t.segment_name_at_tick(self.replay_tick).to_string();
                            let done = self.replay_tick + 1 >= t.total_ticks;
                            (inp, name, done)
                        }
                        None => (DriveControlInput::default(), "idle".to_string(), true),
                    };
                    self.last_telemetry = self.sim.step_60hz(&phase, Some(vi), None)?;
                    self.replay_tick += 1;
                    if finished {
                        self.replay_active = false;
                        self.hint = "Replay finished (press F3 to replay again)".to_string();
                    }
                } else if self.free_cam {
                    self.last_telemetry = self.sim.step_60hz("free_cam", None, None)?;
                } else if self.sim.is_seated() {
                    let vi = if smoke {
                        DriveControlInput {
                            throttle: 0.65,
                            brake: 0.0,
                            steer: 0.0,
                            handbrake: 0.0,
                        }
                    } else {
                        self.live_vehicle_input()
                    };
                    self.last_telemetry = self.sim.step_60hz("drive_live", Some(vi), None)?;
                } else if self.sim.is_ragdoll() {
                    self.last_telemetry = self.sim.step_60hz("ragdoll_live", None, None)?;
                } else {
                    let ci = self.live_character_input();
                    self.last_telemetry = self.sim.step_60hz("walk_live", None, Some(ci))?;
                }
            }

            // Drain completed GPU frames first so instance arena slots recycle cleanly.
            for ready in self.renderer.take_ready()? {
                self.hud.push_frame_result(&ready);
            }

            let alpha = self.clock.alpha();
            let (dyn_ents, dyn_rots) = self.sim.interpolated_dynamic_updates(alpha);
            self.renderer
                .update_dynamic_instances(&dyn_ents, Some(&dyn_rots))?;

            let [w, h] = self.size;
            let aspect = w as f32 / h as f32;
            let camera = if self.free_cam {
                self.free_pose.camera(aspect)
            } else {
                self.sim.follow_cam.camera(alpha, 57.0, aspect)
            };

            let ch = self.channel;
            self.visited_channels.insert(ch);
            self.frame += 1;

            let mut view = View::new(w, h, camera);
            self.args.appearance.apply(&mut view);
            view.weather = view.weather.at_tick(self.clock.tick);
            view.lod_pixels = 32.0;
            view.channels = [ch].into();
            view.capture = ch != Ch::Rgb;

            if self.wireframe_overlay || ch == Ch::WireframeBounds {
                let dbg = self.sim.build_collision_debug(alpha)?;
                self.renderer.set_collision_debug(dbg);
            } else {
                self.renderer.clear_collision_debug();
            }

            let pixels = if view.capture {
                let res = self.renderer.capture(&view)?;
                res.verify()?;
                let data = display_data(&res, &view, ch)?;
                self.hud.push_frame_result(&res);
                Some(data)
            } else {
                self.renderer.submit(self.frame, &view)?;
                None
            };

            for ready in self.renderer.take_ready()? {
                self.hud.push_frame_result(&ready);
            }

            let replay_total = self.track.as_ref().map_or(0, |t| t.total_ticks);
            let hud_snap = HudSnapshot {
                width: w,
                height: h,
                show: self.show_hud,
                frame_ms: wall_dt * 1000.0,
                channel: ch,
                free_cam: self.free_cam,
                replay_active: self.replay_active,
                replay_tick: self.replay_tick,
                replay_total,
                clock: self.clock,
                missing_stalls: self.sim.missing_chunk_stalls,
                hint: &self.hint,
                telemetry: &self.last_telemetry,
            };
            self.hud.layout(&hud_snap)?;

            if self.args.smoke_frames == Some(self.frame) {
                if let Some(path) = &self.args.screenshot {
                    self.surface
                        .as_mut()
                        .unwrap()
                        .request_screenshot(path.clone());
                }
            }

            self.surface.as_mut().unwrap().present(
                &self.renderer,
                pixels.as_deref(),
                &mut self.hud.mesh,
                !smoke,
            )?;

            if self.args.smoke_frames.is_some_and(|n| self.frame >= n) {
                el.exit();
            }
            Ok(())
        }

        fn fail(&mut self, el: &ActiveEventLoop, e: anyhow::Error) {
            self.error = Some(e);
            el.exit();
        }

        fn resize(&mut self, size: PhysicalSize<u32>) -> Result<()> {
            self.size = [size.width, size.height];
            self.last_instant = Instant::now();
            self.clock.reset_fraction();
            if let Some(s) = &mut self.surface {
                s.resize(&mut self.renderer, size.width, size.height)?;
            }
            Ok(())
        }

        fn handle_key(&mut self, key: KeyCode, pressed: bool, el: &ActiveEventLoop) {
            use KeyCode::*;
            if !pressed {
                self.keys.remove(&key);
                return;
            }
            if !self.keys.insert(key) {
                return;
            }
            match key {
                Escape => el.exit(),
                KeyP => {
                    self.clock.paused = !self.clock.paused;
                    self.hint = if self.clock.paused {
                        "Simulation paused (P to resume)".to_string()
                    } else {
                        String::new()
                    };
                }
                KeyH => self.show_hud = !self.show_hud,
                F1 => {
                    self.wireframe_overlay = !self.wireframe_overlay;
                    self.renderer
                        .set_debug_wireframe_overlay(self.wireframe_overlay);
                    self.hint = if self.wireframe_overlay {
                        "GPU collision wireframe overlay ON (F1 to hide, 6 for full bounds)"
                            .to_string()
                    } else {
                        "GPU collision wireframe overlay OFF".to_string()
                    };
                }
                F2 => {
                    self.free_cam = !self.free_cam;
                    if self.free_cam {
                        let eye = self.sim.follow_cam.curr_eye;
                        let dir = (self.sim.follow_cam.curr_target - eye)
                            .try_normalize()
                            .unwrap_or(DVec3::UNIT_X);
                        self.free_pose = Pose {
                            position: eye,
                            yaw: dir.x.atan2(dir.z),
                            pitch: dir.y.clamp(-0.99, 0.99).asin(),
                        };
                        self.hint = "Free camera active (F2 for follow camera)".to_string();
                    } else {
                        self.hint = "Follow camera active".to_string();
                    }
                }
                F3 => {
                    if self.replay_active {
                        self.replay_active = false;
                        self.hint = "Replay stopped — manual control active".to_string();
                    } else if let Err(e) = self.restart_replay() {
                        self.fail(el, e);
                    }
                }
                KeyE if !self.free_cam => {
                    self.replay_active = false;
                    match self.sim.toggle_seat() {
                        Ok(seated) => {
                            self.hint = if seated {
                                "Entered sedan_01 (WASD to drive, Space handbrake)".to_string()
                            } else {
                                "Exited sedan_01 (WASD walk, Space jump, R ragdoll)".to_string()
                            };
                            if let Ok(t) = self.sim.collect_telemetry("seat_toggle", 0.0, 0) {
                                self.last_telemetry = t;
                            }
                        }
                        Err(e) => self.hint = format!("Seat toggle: {e}"),
                    }
                }
                KeyR => {
                    self.replay_active = false;
                    if self.sim.is_ragdoll() {
                        match self.sim.recover_from_ragdoll() {
                            Ok(_) => {
                                self.hint = "Recovered walking control from ragdoll".to_string();
                                if let Ok(t) = self.sim.collect_telemetry("recover", 0.0, 0) {
                                    self.last_telemetry = t;
                                }
                            }
                            Err(e) => self.hint = format!("Recover failed: {e}"),
                        }
                    } else if self.sim.is_seated() {
                        self.hint = "Press E to exit car before pressing R for ragdoll".to_string();
                    } else {
                        match self.sim.trigger_ragdoll([0.0, 2.0, -4.5], None) {
                            Ok(_) => {
                                self.hint =
                                    "Constrained 7-limb ragdoll active (press R to recover)"
                                        .to_string();
                                if let Ok(t) = self.sim.collect_telemetry("ragdoll", 0.0, 0) {
                                    self.last_telemetry = t;
                                }
                            }
                            Err(e) => self.hint = format!("Ragdoll failed: {e}"),
                        }
                    }
                }
                Digit1 => self.channel = Ch::Rgb,
                Digit2 => self.channel = Ch::EntityId,
                Digit3 => self.channel = Ch::Albedo,
                Digit4 => self.channel = Ch::Normal,
                Digit5 => self.channel = Ch::Depth,
                Digit6 => self.channel = Ch::WireframeBounds,
                Digit7 => self.channel = Ch::OverdrawLod,
                _ => {}
            }
        }
    }

    impl ApplicationHandler for DriveApp<'_> {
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
                        self.fail(el, e);
                    }
                }
                WindowEvent::Focused(focused) => {
                    self.keys.clear();
                    self.drag = false;
                    self.mouse = None;
                    self.last_instant = Instant::now();
                    self.focused = focused || self.args.smoke_frames.is_some();
                }
                WindowEvent::KeyboardInput { event, .. } => {
                    if let PhysicalKey::Code(code) = event.physical_key {
                        self.handle_key(code, event.state == ElementState::Pressed, el);
                    }
                }
                WindowEvent::MouseInput {
                    state,
                    button: MouseButton::Left,
                    ..
                } => self.drag = state == ElementState::Pressed,
                WindowEvent::CursorMoved { position, .. } => {
                    if let Some((x, y)) = self.mouse {
                        if self.drag && self.free_cam {
                            self.free_pose.yaw += (position.x - x) * 0.004;
                            self.free_pose.pitch = (self.free_pose.pitch
                                - (position.y - y) * 0.004)
                                .clamp(-1.55, 1.55);
                        }
                    }
                    self.mouse = Some((position.x, position.y));
                }
                WindowEvent::RedrawRequested if !self.args.hidden => {
                    if let Err(e) = self.draw(el) {
                        self.fail(el, e);
                    }
                }
                _ => {}
            }
        }

        fn about_to_wait(&mut self, el: &ActiveEventLoop) {
            let active = self.focused || self.args.smoke_frames.is_some();
            if active && self.size[0] > 0 && self.size[1] > 0 {
                el.set_control_flow(ControlFlow::Poll);
                if self.args.hidden {
                    if let Err(e) = self.draw(el) {
                        self.fail(el, e);
                    }
                } else if let Some(w) = &self.window {
                    w.request_redraw();
                }
            } else {
                el.set_control_flow(ControlFlow::WaitUntil(
                    Instant::now() + Duration::from_millis(100),
                ));
            }
        }
    }

    pub fn execute(cli: &Cli, args: &DriveArgs) -> Result<()> {
        ensure!(
            args.width > 0 && args.height > 0 && args.width <= 8192 && args.height <= 8192,
            "invalid window size"
        );
        let dir = args
            .build_dir
            .clone()
            .unwrap_or_else(|| PathBuf::from("out/v03-drive-cache"));
        let manifest = gpu::bake(&args.world, &dir)?;
        let instances = load_baked_instances(&dir, &manifest)?;
        let mut sim = DriveSim::from_baked(manifest.clone(), instances.clone())?;

        let track_path = args
            .track
            .clone()
            .or_else(|| DriveTrackFile::default_path_for_world(&args.world));
        let track = match track_path {
            Some(p) => Some(DriveTrackFile::load(&p)?),
            None => None,
        };

        if !args.on_foot || args.replay {
            sim.enter_vehicle()?;
        }

        let adapter =
            resolve_adapter_selection(cli.adapter.as_deref(), cli.adapter_luid.as_deref())?;
        let mut library = Library::open(&dir, &manifest)?;
        register_dynamic_visual_ids(&mut library, Some(&sim.vehicle_id), Some(&sim.character_id));
        let mut renderer =
            Renderer::new(library, &adapter, !cli.no_debug_layer, cli.gbv, 192 << 20)?;

        let (initial_records, initial_rotations) = sim.initial_scene_records(true);
        renderer.update_with_rotations(
            &initial_records,
            &initial_rotations,
            &manifest.chunks,
            &Sources::default(),
        )?;

        let last_telemetry = sim.collect_telemetry("init", 0.0, 0)?;
        let replay_active = args.replay && track.is_some();
        let el = EventLoop::new()?;
        let mut app = DriveApp {
            args,
            manifest,
            instances,
            sim,
            renderer,
            surface: None,
            window: None,
            track,
            replay_active,
            replay_tick: 0,
            clock: FixedClock::new(),
            free_cam: false,
            free_pose: Pose::default(),
            channel: Ch::Rgb,
            wireframe_overlay: false,
            show_hud: !args.no_hud,
            focused: true,
            size: [args.width, args.height],
            keys: BTreeSet::new(),
            drag: false,
            mouse: None,
            last_instant: Instant::now(),
            frame: 0,
            hud: DriveHud::default(),
            last_telemetry,
            hint: if replay_active {
                "Replaying recorded V0.3 drive track (F3 to stop)".to_string()
            } else {
                String::new()
            },
            visited_channels: BTreeSet::new(),
            error: None,
        };

        el.run_app(&mut app)?;
        if let Some(e) = app.error {
            return Err(e);
        }
        if let Some(s) = &mut app.surface {
            s.drain()?;
        }
        let _ = app.renderer.drain()?;
        let messages = app.renderer.messages();
        ensure!(
            messages.is_empty(),
            "drive viewport DX12 diagnostics: {messages:?}"
        );
        println!(
            "{}",
            json!({
                "adapter": app.renderer.adapter(),
                "frames": app.frame,
                "physics_ticks": app.clock.tick,
                "catchup_substeps": app.clock.total_catchup_steps,
                "control_mode": app.sim.control_mode_label(),
                "vehicle_position": app.last_telemetry.vehicle_position,
                "vehicle_speed_mps": app.last_telemetry.vehicle_speed_mps,
                "channels": app.visited_channels,
                "debug_messages": messages,
                "hud_vertices": app.hud.mesh.verts.len(),
            })
        );
        Ok(())
    }
}
