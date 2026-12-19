//! Presentation state shared by live views and immutable camera captures.
use crate::{ErrorCode, ProtocolError};
use serde::{Deserialize, Serialize};
use vectis_math::DVec3;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CloudTransition {
    pub target: f32,
    pub ticks: u64,
}

/// Session requests give the time at tick zero. A view or published snapshot
/// holds the sampled time, so adding a camera never depends on wall-clock time.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Weather {
    pub enabled: bool,
    /// Fractional coverage in [0,1]. Zero is a clear sky.
    pub coverage: f32,
    pub time_seconds: f32,
    pub seed: u32,
    /// Optional cloud front. A sampled snapshot holds only its resolved coverage.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transition: Option<CloudTransition>,
}

impl Default for Weather {
    fn default() -> Self {
        Self {
            enabled: false,
            coverage: 0.58,
            time_seconds: 0.,
            seed: 42,
            transition: None,
        }
    }
}

impl Weather {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    pub fn validate(&self) -> Result<(), ProtocolError> {
        if self
            .transition
            .is_some_and(|t| t.ticks == 0 || !(0.0..=1.0).contains(&t.target))
        {
            return Err(ProtocolError::new(
                ErrorCode::InvalidArgument,
                "weather.transition requires positive ticks and a target in [0, 1]",
            ));
        }
        if !(0.0..=1.0).contains(&self.coverage) {
            return Err(ProtocolError::new(
                ErrorCode::InvalidArgument,
                "weather.coverage must be in [0, 1]",
            ));
        }
        if !self.time_seconds.is_finite() || self.time_seconds < 0. {
            return Err(ProtocolError::new(
                ErrorCode::InvalidArgument,
                "weather.time_seconds must be finite and nonnegative",
            ));
        }
        Ok(())
    }

    /// The 32 km periodic field advects at (+12, +4) m/s. Both axes
    /// repeat after 8192 s. Reduce before converting to f32 so even long
    /// sessions retain sub-tick precision, independent of the render rate.
    pub fn at_tick(mut self, tick: u64) -> Self {
        if self.validate().is_err() {
            return self; // Preserve bad input for the view validator.
        }
        if let Some(t) = self.transition.take() {
            let alpha = (tick.min(t.ticks) as f64) / (t.ticks as f64);
            let k = alpha * alpha * (3.0 - 2.0 * alpha);
            self.coverage = (f64::from(self.coverage) * (1. - k) + f64::from(t.target) * k) as f32;
        }
        if self.enabled && self.time_seconds.is_finite() && self.time_seconds >= 0. {
            let seconds = f64::from(self.time_seconds) % 8192.0 + (tick % (8192 * 60)) as f64 / 60.;
            self.time_seconds = (seconds % 8192.0) as f32;
        }
        self
    }

    /// Packed uint4 in the DX12 view buffer. Keep each world origin periodic
    /// in f64 before converting to f32. The display grid's 256 m wrap cannot
    /// be used for clouds, which would jump whenever the camera changes cell.
    pub fn gpu_constants(self, camera: DVec3) -> [u32; 4] {
        if !self.enabled || self.coverage == 0. {
            return [0; 4];
        }
        let phase = |position: f64, speed: f64| {
            let drift = (f64::from(self.time_seconds) % 8192.) * speed;
            ((position.rem_euclid(32768.) - drift).rem_euclid(32768.) as f32).to_bits()
        };
        [
            self.coverage.to_bits(),
            self.seed,
            phase(camera.x, 12.),
            phase(camera.z, 4.),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m10_cloud_front_is_frozen_at_the_sampled_tick() {
        let mut w = Weather {
            enabled: true,
            coverage: 0.,
            transition: Some(CloudTransition {
                target: 1.,
                ticks: 600,
            }),
            ..Default::default()
        };
        for (tick, expected) in [(0, 0.), (300, 0.5), (600, 1.), (u64::MAX, 1.)] {
            let sample = w.at_tick(tick);
            assert_eq!(sample.coverage, expected);
            assert!(sample.transition.is_none());
        }
        w.transition.as_mut().unwrap().ticks = 0;
        assert!(w.at_tick(300).validate().is_err());
    }

    #[test]
    fn m10_weather_input_and_legacy_defaults() {
        let legacy: Weather = serde_json::from_str("{}").unwrap();
        let eye = DVec3::new(1., 1., 1.);
        assert_eq!(legacy.at_tick(180).gpu_constants(eye), [0; 4]);
        let cloudy = Weather {
            enabled: true,
            ..legacy
        };
        let clear = Weather {
            coverage: 0.,
            ..cloudy
        };
        assert_eq!(clear.gpu_constants(eye), [0; 4]);
        assert_eq!(cloudy.at_tick(300).time_seconds, 5.);
        assert_eq!(cloudy.at_tick(300), cloudy.at_tick(300 + 8192 * 60));
        for coverage in [-0.001, 1.01, f32::NAN] {
            assert!(Weather { coverage, ..cloudy }.validate().is_err());
        }
        for time_seconds in [-1., f32::INFINITY, f32::NAN] {
            assert!(Weather {
                time_seconds,
                ..cloudy
            }
            .validate()
            .is_err());
        }
        assert!(serde_json::from_str::<Weather>(r#"{"wind":3}"#).is_err());
    }

    #[test]
    fn m10_cloud_origin_stays_anchored_across_cells() {
        let w = Weather {
            enabled: true,
            seed: u32::MAX,
            ..Weather::default()
        };
        let eye = DVec3::new(255.5, 0., -2.);
        let start = w.gpu_constants(eye);
        assert_eq!(start[1], u32::MAX);
        assert_eq!(
            start,
            w.at_tick(60).gpu_constants(eye + DVec3::new(12., 0., 4.))
        );
        assert_eq!(
            start,
            w.gpu_constants(eye + DVec3::new(32768. * 1e8, 2., -32768. * 1e8))
        );
        assert_ne!(start, w.at_tick(1).gpu_constants(eye));
    }
}
