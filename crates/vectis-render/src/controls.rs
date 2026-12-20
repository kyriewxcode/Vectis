//! Window-independent controls and telemetry. Camera tracks advance at exactly
//! 60 Hz. A monitor refresh does not imply a simulation tick.
use crate::metrics::Frame;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use vectis_math::{Camera, DVec3, Quat};
use vectis_protocol::DiagnosticChannel;

pub const SIM_HZ: f64 = 60.0;
pub const SIM_DT: f64 = 1.0 / SIM_HZ;

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    pub forward: f64,
    pub right: f64,
    pub rise: f64,
    pub yaw: f64,
    pub pitch: f64,
    pub fast: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    pub position: DVec3,
    pub yaw: f64,
    pub pitch: f64,
}
impl Default for Pose {
    fn default() -> Self {
        Self {
            position: DVec3::new(1395., 74., 880.),
            yaw: (-45.8_f64).to_radians(),
            pitch: (-12.5_f64).to_radians(),
        }
    }
}
impl Pose {
    pub fn direction(self) -> DVec3 {
        let (s, c) = self.yaw.sin_cos();
        let (v, h) = self.pitch.sin_cos();
        DVec3::new(s * h, v, c * h)
    }
    fn step(&mut self, input: Input) {
        self.yaw += input.yaw;
        self.pitch = (self.pitch + input.pitch).clamp(-1.553, 1.553);
        let f = self.direction();
        let (s, c) = self.yaw.sin_cos();
        let step = if input.fast { 144. } else { 30. } / 60.;
        self.position = self.position
            + DVec3::new(
                step * (input.forward * f.x - input.right * c),
                step * (input.forward * f.y + input.rise),
                step * (input.forward * f.z + input.right * s),
            );
    }
    pub fn camera(self, aspect: f32) -> Camera {
        Camera::look_at(self.position, self.position + self.direction(), 57., aspect)
    }
    pub fn lerp(a: Self, b: Self, alpha: f64) -> Self {
        let t = alpha.clamp(0.0, 1.0);
        let dyaw = (b.yaw - a.yaw).sin().atan2((b.yaw - a.yaw).cos());
        Self {
            position: a.position + (b.position - a.position).scale(t),
            yaw: a.yaw + dyaw * t,
            pitch: a.pitch + (b.pitch - a.pitch) * t,
        }
    }
}

/// Render-interpolated 64-bit rigid-body pose (`position` + unit `xyzw` quaternion).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RenderPose {
    pub position: DVec3,
    pub rotation: [f64; 4],
}

impl Default for RenderPose {
    fn default() -> Self {
        Self {
            position: DVec3::ZERO,
            rotation: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

impl RenderPose {
    pub const fn new(position: DVec3, rotation: [f64; 4]) -> Self {
        Self { position, rotation }
    }

    /// Interpolate between adjacent 60 Hz simulation poses at render fraction `alpha` in `[0, 1]`.
    /// Uses 64-bit linear position interpolation and shortest-arc spherical linear quaternion interpolation.
    pub fn interpolate(prev: Self, curr: Self, alpha: f64) -> Self {
        let t = alpha.clamp(0.0, 1.0);
        if t <= 0.0 {
            return prev;
        }
        if t >= 1.0 {
            return curr;
        }
        let pos = prev.position + (curr.position - prev.position).scale(t);
        let rot = Quat::from_xyzw(prev.rotation)
            .slerp(Quat::from_xyzw(curr.rotation), t)
            .to_xyzw();
        Self {
            position: pos,
            rotation: rot,
        }
    }
}

/// Fixed 60 Hz simulation clock decoupled from monitor refresh rate (e.g., 120 FPS display).
/// Freezes stepping and interpolation fraction on pause or missing-collision-chunk stall.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedClock {
    pub tick: u64,
    fraction: f64,
    pub paused: bool,
    pub stalled: bool,
    pub total_catchup_steps: u64,
}

impl Default for FixedClock {
    fn default() -> Self {
        Self::new()
    }
}

impl FixedClock {
    pub const fn new() -> Self {
        Self {
            tick: 0,
            fraction: 0.0,
            paused: false,
            stalled: false,
            total_catchup_steps: 0,
        }
    }

    /// Advance accumulator by `dt` seconds and return how many fixed 60 Hz simulation steps
    /// should execute on this frame (0 on intermediate 120 FPS frames, capped by `max_substeps`).
    /// Never advances while `paused` or `stalled`.
    pub fn consume_steps(&mut self, dt: f64, max_substeps: u32) -> u32 {
        if self.paused || self.stalled || !dt.is_finite() || dt <= 0.0 {
            return 0;
        }
        let limit = max_substeps.max(1);
        self.fraction += dt.clamp(0.0, 0.25) * SIM_HZ;
        let mut steps = 0u32;
        while self.fraction + 1e-9 >= 1.0 && steps < limit {
            self.fraction = (self.fraction - 1.0).max(0.0);
            self.tick += 1;
            steps += 1;
        }
        if steps == limit && self.fraction >= 1.0 {
            self.fraction = 1.0 - 1e-6;
        }
        if steps > 1 {
            self.total_catchup_steps += u64::from(steps - 1);
        }
        steps
    }

    /// Current interpolation fraction in `[0.0, 1.0]` between `prev` and `curr` tick poses.
    pub fn alpha(&self) -> f64 {
        self.fraction.clamp(0.0, 1.0)
    }

    /// Snap to exact latest integer tick (`alpha == 1.0`) for headless snapshots or replay end.
    pub fn snap_integer_tick(&mut self) {
        self.fraction = 1.0;
    }

    /// Clear accumulated sub-tick fraction (e.g., on focus loss, resize, or replay start).
    pub fn reset_fraction(&mut self) {
        self.fraction = 0.0;
    }
}

/// Fixed-step 60 Hz driving and character input sample for M15/M16 recording and replay.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriveInput {
    pub throttle: f32,
    pub brake: f32,
    pub steer: f32,
    pub handbrake: bool,
    pub toggle_seat: bool,
    pub walk_forward: f32,
    pub walk_right: f32,
    pub jump: bool,
}

/// Deterministic 60 Hz chase camera derived purely from vehicle/character pose (never alters physics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FollowCamera {
    pub distance: f64,
    pub height: f64,
    pub look_ahead: f64,
    pub look_height: f64,
    pub prev_eye: DVec3,
    pub curr_eye: DVec3,
    pub prev_target: DVec3,
    pub curr_target: DVec3,
    initialized: bool,
}

impl Default for FollowCamera {
    fn default() -> Self {
        Self {
            distance: 7.5,
            height: 2.8,
            look_ahead: 3.0,
            look_height: 1.1,
            prev_eye: DVec3::ZERO,
            curr_eye: DVec3::ZERO,
            prev_target: DVec3::ZERO,
            curr_target: DVec3::ZERO,
            initialized: false,
        }
    }
}

impl FollowCamera {
    pub fn snap(&mut self, target_pos: DVec3, forward: DVec3) {
        let f = DVec3::new(forward.x, 0.0, forward.z)
            .try_normalize()
            .unwrap_or(DVec3::UNIT_Z);
        let eye = target_pos - f.scale(self.distance) + DVec3::UNIT_Y.scale(self.height);
        let target = target_pos + f.scale(self.look_ahead) + DVec3::UNIT_Y.scale(self.look_height);
        self.prev_eye = eye;
        self.curr_eye = eye;
        self.prev_target = target;
        self.curr_target = target;
        self.initialized = true;
    }

    pub fn step_tick(&mut self, target_pos: DVec3, forward: DVec3) {
        if !self.initialized {
            self.snap(target_pos, forward);
            return;
        }
        let f = DVec3::new(forward.x, 0.0, forward.z)
            .try_normalize()
            .unwrap_or(DVec3::UNIT_Z);
        let desired_eye = target_pos - f.scale(self.distance) + DVec3::UNIT_Y.scale(self.height);
        let desired_target =
            target_pos + f.scale(self.look_ahead) + DVec3::UNIT_Y.scale(self.look_height);
        self.prev_eye = self.curr_eye;
        self.prev_target = self.curr_target;
        let follow = 0.16;
        self.curr_eye = self.curr_eye + (desired_eye - self.curr_eye).scale(follow);
        self.curr_target = self.curr_target + (desired_target - self.curr_target).scale(0.28);
    }

    pub fn camera(&self, alpha: f64, vertical_fov_deg: f32, aspect: f32) -> Camera {
        let t = alpha.clamp(0.0, 1.0);
        let eye = self.prev_eye + (self.curr_eye - self.prev_eye).scale(t);
        let target = self.prev_target + (self.curr_target - self.prev_target).scale(t);
        Camera::look_at(eye, target, vertical_fov_deg, aspect)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sample {
    pub tick: u64,
    pub input: Input,
    pub pose: Pose,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Track {
    pub hz: u32,
    pub revision: String,
    pub start: Pose,
    pub samples: Vec<Sample>,
}
impl Track {
    pub fn new(revision: String, start: Pose) -> Self {
        Self {
            hz: 60,
            revision,
            start,
            samples: Vec::new(),
        }
    }
    pub fn check(&self, revision: &str) -> Result<()> {
        ensure!(
            self.hz == 60 && self.revision == revision && !self.samples.is_empty(),
            "incompatible or empty camera track"
        );
        let mut pose = self.start;
        for (i, s) in self.samples.iter().enumerate() {
            pose.step(s.input);
            let d = s.pose.position - pose.position;
            ensure!(
                s.pose.position.is_finite()
                    && s.tick == i as u64 + 1
                    && [
                        d.x,
                        d.y,
                        d.z,
                        pose.yaw - s.pose.yaw,
                        pose.pitch - s.pose.pitch
                    ]
                    .into_iter()
                    .all(|n| n.abs() < 1e-7),
                "camera replay diverged at tick {}",
                s.tick
            );
        }
        Ok(())
    }
}

pub struct Controls {
    pub pose: Pose,
    pub prev_pose: Pose,
    pub tick: u64,
    pub size: [u32; 2],
    pub focused: bool,
    pub hud: bool,
    pub hud_focus: bool,
    pub paused: bool,
    pub channel: DiagnosticChannel,
    pub recording: bool,
    pub playback: bool,
    pub track: Track,
    cursor: usize,
    fraction: f64,
    mouse: [f64; 2],
}
impl Controls {
    pub fn new(revision: String, size: [u32; 2]) -> Self {
        let pose = Pose::default();
        Self {
            pose,
            prev_pose: pose,
            tick: 0,
            size,
            focused: true,
            hud: true,
            hud_focus: false,
            paused: false,
            channel: DiagnosticChannel::Rgb,
            recording: false,
            playback: false,
            track: Track::new(revision, pose),
            cursor: 0,
            fraction: 0.,
            mouse: [0.; 2],
        }
    }
    pub fn alpha(&self) -> f64 {
        self.fraction.clamp(0.0, 1.0)
    }
    pub fn interpolated_pose(&self) -> Pose {
        Pose::lerp(self.prev_pose, self.pose, self.alpha())
    }
    pub fn active(&self) -> bool {
        self.focused && !self.size.contains(&0)
    }
    pub fn focus(&mut self, focus: bool) {
        self.focused = focus;
        self.prev_pose = self.pose;
        self.fraction = 0.;
        self.mouse = [0.; 2];
    }
    pub fn resize(&mut self, size: [u32; 2]) {
        self.size = size;
        self.prev_pose = self.pose;
        self.fraction = 0.;
        self.mouse = [0.; 2];
    }
    pub fn drag(&mut self, dx: f64, dy: f64) {
        if self.active() && !self.hud_focus && !self.playback && !self.paused {
            self.mouse[0] -= dx * 0.003;
            self.mouse[1] -= dy * 0.003;
        }
    }
    pub fn record(&mut self) {
        if !self.recording {
            self.track = Track::new(self.track.revision.clone(), self.pose);
            self.playback = false;
            self.paused = false;
        }
        self.recording = !self.recording;
    }
    pub fn play(&mut self) {
        if self.track.samples.is_empty() {
            return;
        }
        self.recording = false;
        self.playback = true;
        self.paused = false;
        self.cursor = 0;
        self.pose = self.track.start;
        self.prev_pose = self.track.start;
        self.fraction = 0.;
        self.mouse = [0.; 2];
    }
    pub fn advance(&mut self, dt: f64, input: Input) {
        let _ = self.advance_steps(dt, input);
    }
    pub fn advance_steps(&mut self, dt: f64, mut input: Input) -> u32 {
        if !self.active() || self.paused {
            return 0;
        }
        if self.hud_focus {
            input = Input::default();
            self.mouse = [0.; 2];
        }
        self.fraction += dt.clamp(0., 0.25) * SIM_HZ;
        let mut steps = 0u32;
        while self.fraction + 1e-9 >= 1. {
            self.fraction -= 1.;
            self.tick += 1;
            steps += 1;
            self.prev_pose = self.pose;
            if self.playback {
                self.pose = self.track.samples[self.cursor].pose;
                self.cursor += 1;
                if self.cursor == self.track.samples.len() {
                    self.playback = false;
                    self.paused = true;
                    self.prev_pose = self.pose;
                    self.fraction = 0.;
                    break;
                }
            } else {
                input.yaw = self.mouse[0];
                input.pitch = self.mouse[1];
                self.mouse = [0.; 2];
                self.pose.step(input);
                if self.recording {
                    self.track.samples.push(Sample {
                        tick: self.track.samples.len() as u64 + 1,
                        input,
                        pose: self.pose,
                    });
                }
            }
        }
        steps
    }
    pub fn hotkey(&mut self, key: char) {
        use DiagnosticChannel::*;
        match key {
            '1'..='7' => {
                self.channel = [
                    Rgb,
                    EntityId,
                    Albedo,
                    Normal,
                    Depth,
                    WireframeBounds,
                    OverdrawLod,
                ][key as usize - '1' as usize];
            }
            'h' => {
                self.hud = !self.hud;
                self.hud_focus &= self.hud;
            }
            '\t' if self.hud => self.hud_focus = !self.hud_focus,
            'p' => {
                self.paused = !self.paused;
                self.mouse = [0.; 2];
            }
            'r' if !self.hud_focus => self.record(),
            'l' if !self.hud_focus => self.play(),
            _ => {}
        }
    }
}

/// The same model is usable by the offscreen frame viewer. Never label a
/// delayed GPU sample with a newer frame's CPU statistics.
#[derive(Default)]
pub struct Hud {
    latest: Option<Frame>,
}
impl Hud {
    pub fn push(&mut self, frame: Frame) {
        if self.latest.as_ref().is_none_or(|s| s.frame < frame.frame) {
            self.latest = Some(frame);
        }
    }
    pub fn sample(&self, current: u64) -> Option<&Frame> {
        self.latest
            .as_ref()
            .filter(|v| v.frame <= current && current - v.frame <= 3 && v.gpu_ms > 0.)
    }
}

#[test]
fn m4_viewport_camera_track() {
    let mut c = Controls::new("rev".into(), [1024, 720]);
    c.record();
    for _ in 0..120 {
        c.drag(2., 1.);
        c.advance(
            1. / 60.,
            Input {
                forward: 1.,
                right: 0.5,
                ..Default::default()
            },
        );
    }
    c.record();
    c.track.check("rev").unwrap();
    let end = c.pose;
    assert_ne!(c.track.start, end);
    for fps in [30, 60, 144] {
        c.play();
        for _ in 0..fps {
            c.advance(1. / fps as f64, Input::default());
        }
        assert_eq!(c.pose, c.track.samples[59].pose);
        for _ in 0..fps {
            c.advance(1. / fps as f64, Input::default());
        }
        assert_eq!(c.pose, end);
    }
    c.track.samples[42].pose.position.x += 0.1;
    assert!(c.track.check("rev").is_err());
}

#[test]
fn m4_viewport_resize() {
    let mut c = Controls::new("rev".into(), [1024, 720]);
    c.resize([0, 0]);
    c.advance(60., Input::default());
    assert_eq!(c.tick, 0);
    c.resize([801, 450]);
    c.focus(false);
    c.advance(80., Input::default());
    c.focus(true);
    c.advance(1. / 60., Input::default());
    assert_eq!(c.tick, 1);
    assert_eq!(c.size, [801, 450]);
}

#[test]
fn m4_hud_telemetry() {
    let mut hud = Hud::default();
    assert!(hud.sample(1).is_none());
    for id in [1, 4, 2] {
        hud.push(Frame {
            frame: id,
            gpu_ms: 2.,
            visible: 0,
            ..Default::default()
        });
    }
    assert_eq!(hud.sample(5).unwrap().frame, 4);
    assert_eq!(hud.sample(6).unwrap().visible, 0);
    assert!(hud.sample(8).is_none());
}
#[test]
fn m4_hud_input() {
    let mut c = Controls::new("rev".into(), [500, 500]);
    let mut channels = std::collections::BTreeSet::new();
    for key in '1'..='7' {
        c.hotkey(key);
        channels.insert(c.channel);
    }
    assert_eq!(channels.len(), 7);
    let origin = c.pose;
    c.hotkey('\t');
    c.drag(80., 90.);
    c.advance(
        1. / 60.,
        Input {
            forward: 1.,
            ..Default::default()
        },
    );
    assert_eq!(c.pose, origin);
    c.hotkey('h');
    assert!(!c.hud_focus && !c.hud);
    c.hotkey('p');
    assert!(c.paused);
}

#[test]
fn m15_fixed_clock_120fps_interpolation_and_stall_freeze() {
    let mut clock = FixedClock::new();
    let mut steps_120 = Vec::new();
    let mut alphas_120 = Vec::new();
    for _ in 0..120 {
        steps_120.push(clock.consume_steps(1.0 / 120.0, 4));
        alphas_120.push(clock.alpha());
    }
    assert_eq!(clock.tick, 60, "120 FPS must advance physics at 60 Hz");
    assert_eq!(steps_120.iter().copied().sum::<u32>(), 60);
    assert!(steps_120[0] == 0 && (alphas_120[0] - 0.5).abs() < 1e-9);
    assert!(steps_120[1] == 1 && alphas_120[1].abs() < 1e-9);
    assert_eq!(clock.total_catchup_steps, 0);

    // Pause and missing-collision-chunk stall must freeze both tick and alpha.
    assert_eq!(clock.consume_steps(1.0 / 120.0, 4), 0);
    let frozen_alpha = clock.alpha();
    assert!((frozen_alpha - 0.5).abs() < 1e-9);
    clock.stalled = true;
    assert_eq!(clock.consume_steps(0.1, 4), 0);
    assert_eq!(clock.tick, 60);
    assert_eq!(clock.alpha(), frozen_alpha);
    clock.stalled = false;
    clock.paused = true;
    assert_eq!(clock.consume_steps(0.1, 4), 0);
    assert_eq!(clock.tick, 60);
    assert_eq!(clock.alpha(), frozen_alpha);
    clock.paused = false;

    // Slow frame catch-up caps at max_substeps and records catch-up count.
    let catchup = clock.consume_steps(0.1, 4);
    assert_eq!(catchup, 4);
    assert_eq!(clock.total_catchup_steps, 3);
    clock.snap_integer_tick();
    assert_eq!(clock.alpha(), 1.0);

    // RenderPose interpolation takes shortest quaternion arc even with antipodal -q.
    let a = RenderPose::new(DVec3::new(0.0, 1.0, 0.0), [0.0, 0.0, 0.0, 1.0]);
    let q90 = Quat::from_euler_deg(0.0, 90.0, 0.0);
    let b = RenderPose::new(DVec3::new(10.0, 1.0, 0.0), [-q90.x, -q90.y, -q90.z, -q90.w]);
    let mid = RenderPose::interpolate(a, b, 0.5);
    assert!((mid.position.x - 5.0).abs() < 1e-12);
    let expected = Quat::from_euler_deg(0.0, 45.0, 0.0).rotate_vec3(DVec3::UNIT_X);
    let actual = Quat::from_xyzw(mid.rotation).rotate_vec3(DVec3::UNIT_X);
    assert!((actual.x - expected.x).abs() < 1e-12 && (actual.z - expected.z).abs() < 1e-12);

    // Controls::interpolated_pose moves smoothly across 120 FPS frames.
    let mut ctrl = Controls::new("rev".into(), [1280, 720]);
    let p0 = ctrl.pose;
    assert_eq!(
        ctrl.advance_steps(
            1.0 / 60.0,
            Input {
                forward: 1.0,
                ..Default::default()
            }
        ),
        1
    );
    let p1 = ctrl.pose;
    assert_ne!(p0.position, p1.position);
    assert_eq!(ctrl.advance_steps(1.0 / 120.0, Input::default()), 0);
    let half = ctrl.interpolated_pose();
    let expected_mid = p0.position + (p1.position - p0.position).scale(0.5);
    assert!((half.position.x - expected_mid.x).abs() < 1e-9);
    assert!((half.position.z - expected_mid.z).abs() < 1e-9);
}
