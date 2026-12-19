//! Window-independent controls and telemetry. Camera tracks advance at exactly
//! 60 Hz. A monitor refresh does not imply a simulation tick.
use crate::metrics::Frame;
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};
use vectis_math::{Camera, DVec3};
use vectis_protocol::DiagnosticChannel;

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
    pub fn active(&self) -> bool {
        self.focused && !self.size.contains(&0)
    }
    pub fn focus(&mut self, focus: bool) {
        self.focused = focus;
        self.fraction = 0.;
        self.mouse = [0.; 2];
    }
    pub fn resize(&mut self, size: [u32; 2]) {
        self.size = size;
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
        self.fraction = 0.;
        self.mouse = [0.; 2];
    }
    pub fn advance(&mut self, dt: f64, mut input: Input) {
        if !self.active() || self.paused {
            return;
        }
        if self.hud_focus {
            input = Input::default();
            self.mouse = [0.; 2];
        }
        self.fraction += dt.clamp(0., 0.25) * 60.;
        while self.fraction + 1e-9 >= 1. {
            self.fraction -= 1.;
            self.tick += 1;
            if self.playback {
                self.pose = self.track.samples[self.cursor].pose;
                self.cursor += 1;
                if self.cursor == self.track.samples.len() {
                    self.playback = false;
                    self.paused = true;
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
