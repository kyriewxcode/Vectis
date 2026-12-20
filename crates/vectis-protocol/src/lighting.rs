//! Shared V0.5 local lighting specifications, inspection records, and pixel-to-light
//! provenance contracts (M25/M26/M27/M28).

use std::fmt;

use serde::{Deserialize, Serialize};
use vectis_math::{ChunkCoord, DVec3};

use crate::{ErrorCode, InspectedField, ProtocolError, SourceLocation};

/// Default linear RGB color for local lights when `color` is omitted in KDL.
pub const DEFAULT_LIGHT_COLOR: [f32; 3] = [1.0, 1.0, 1.0];

/// Default inner cone half-angle in degrees for spot lights.
pub const DEFAULT_SPOT_INNER_CONE_DEG: f32 = 25.0;

/// Default outer cone half-angle in degrees for spot lights.
pub const DEFAULT_SPOT_OUTER_CONE_DEG: f32 = 45.0;

/// Default shadow depth/ray bias in meters for local lights.
pub const DEFAULT_LIGHT_SHADOW_BIAS: f32 = 0.002;

/// Default soft-shadow source radius and near-field attenuation floor in meters.
pub const DEFAULT_LIGHT_SOURCE_RADIUS: f32 = 0.05;

/// Default solar angular half-radius in degrees (~0.53 deg apparent solar diameter).
pub const DEFAULT_SUN_ANGULAR_RADIUS_DEG: f64 = 0.265;

/// Valid V0.5 IBL shading modes when an environment map (`hdri_path`) is active.
pub const IBL_MODES: &[&str] = &["split_sum", "legacy"];

/// Canonical provenance and inspection field paths for a KDL `light` declaration.
pub const LIGHT_PROVENANCE_FIELDS: &[&str] = &[
    "kind",
    "position",
    "position.x",
    "position.y",
    "position.z",
    "color",
    "color.r",
    "color.g",
    "color.b",
    "intensity",
    "range",
    "direction",
    "direction.x",
    "direction.y",
    "direction.z",
    "inner_cone_deg",
    "outer_cone_deg",
    "cast_shadows",
    "shadow_bias",
    "source_radius",
    "enabled",
    "fixture_entity",
];

fn default_light_color() -> [f32; 3] {
    DEFAULT_LIGHT_COLOR
}

fn default_light_shadow_bias() -> f32 {
    DEFAULT_LIGHT_SHADOW_BIAS
}

fn default_light_source_radius() -> f32 {
    DEFAULT_LIGHT_SOURCE_RADIUS
}

fn default_light_enabled() -> bool {
    true
}

/// Supported local punctual light kinds in V0.5 (M25).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LightKind {
    Point,
    Spot,
}

impl LightKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Point => "point",
            Self::Spot => "spot",
        }
    }
}

impl fmt::Display for LightKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Effective local light resolved from layered `.vlayer` KDL files and persisted in
/// `WorldManifest.lights` and `SnapshotDiagnostics.local_lights`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalLightSpec {
    pub light_id: String,
    pub kind: LightKind,
    /// 64-bit world position in meters.
    pub position: DVec3,
    /// Spatial chunk owning `position` (`ChunkCoord::from_world_pos(position, chunk_size)`).
    pub home_chunk: ChunkCoord,
    /// Linear RGB color (`>= 0.0`, default `[1.0, 1.0, 1.0]`).
    #[serde(default = "default_light_color")]
    pub color: [f32; 3],
    /// Linear luminous intensity in candela (`cd`, finite `>= 0.0`).
    pub intensity: f32,
    /// Smooth window cutoff radius in meters (finite `> 0.0`).
    pub range: f32,
    /// Normalized world-space emission direction for `Spot` lights (`None` for `Point`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub direction: Option<[f32; 3]>,
    /// Spot inner cone half-angle in degrees `[0.0, 89.0]` (`None` for `Point`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inner_cone_deg: Option<f32>,
    /// Spot outer cone half-angle in degrees `(0.0, 89.5]` with `inner <= outer` (`None` for `Point`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outer_cone_deg: Option<f32>,
    /// Whether this light casts local shadows (default `false`).
    #[serde(default)]
    pub cast_shadows: bool,
    /// Depth / ray bias in meters (default `0.002`, finite `>= 0.0`).
    #[serde(default = "default_light_shadow_bias")]
    pub shadow_bias: f32,
    /// Soft-shadow source radius and near-field attenuation floor in meters (default `0.05`, finite `>= 0.0`).
    #[serde(default = "default_light_source_radius")]
    pub source_radius: f32,
    /// Whether this light is active during shading (default `true`).
    #[serde(default = "default_light_enabled")]
    pub enabled: bool,
    /// Optional associated physical fixture `entity_id`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixture_entity: Option<String>,
}

impl LocalLightSpec {
    /// All canonical field paths tracked for provenance and `vectis_ecs_inspect`.
    pub fn all_field_paths() -> &'static [&'static str] {
        LIGHT_PROVENANCE_FIELDS
    }

    /// Resolve a canonical light field path into its effective JSON value.
    pub fn field_value_json(&self, field_path: &str) -> Option<serde_json::Value> {
        match field_path {
            "kind" => Some(serde_json::json!(self.kind)),
            "position" => Some(serde_json::json!({
                "x": self.position.x,
                "y": self.position.y,
                "z": self.position.z,
            })),
            "position.x" => Some(serde_json::json!(self.position.x)),
            "position.y" => Some(serde_json::json!(self.position.y)),
            "position.z" => Some(serde_json::json!(self.position.z)),
            "color" => Some(serde_json::json!({
                "r": self.color[0],
                "g": self.color[1],
                "b": self.color[2],
            })),
            "color.r" => Some(serde_json::json!(self.color[0])),
            "color.g" => Some(serde_json::json!(self.color[1])),
            "color.b" => Some(serde_json::json!(self.color[2])),
            "intensity" => Some(serde_json::json!(self.intensity)),
            "range" => Some(serde_json::json!(self.range)),
            "direction" => self.direction.map(|d| {
                serde_json::json!({
                    "x": d[0],
                    "y": d[1],
                    "z": d[2],
                })
            }),
            "direction.x" => self.direction.map(|d| serde_json::json!(d[0])),
            "direction.y" => self.direction.map(|d| serde_json::json!(d[1])),
            "direction.z" => self.direction.map(|d| serde_json::json!(d[2])),
            "inner_cone_deg" => self.inner_cone_deg.map(|v| serde_json::json!(v)),
            "outer_cone_deg" => self.outer_cone_deg.map(|v| serde_json::json!(v)),
            "cast_shadows" => Some(serde_json::json!(self.cast_shadows)),
            "shadow_bias" => Some(serde_json::json!(self.shadow_bias)),
            "source_radius" => Some(serde_json::json!(self.source_radius)),
            "enabled" => Some(serde_json::json!(self.enabled)),
            "fixture_entity" => self.fixture_entity.as_ref().map(|e| serde_json::json!(e)),
            _ => None,
        }
    }

    /// Validate numerical bounds and point/spot invariants on this light specification.
    pub fn validate(&self) -> Result<(), ProtocolError> {
        let bad = |msg: String| ProtocolError::new(ErrorCode::InvalidArgument, msg);
        if self.light_id.is_empty() {
            return Err(bad("light_id must not be empty".to_string()));
        }
        if !self.position.x.is_finite()
            || !self.position.y.is_finite()
            || !self.position.z.is_finite()
        {
            return Err(bad(format!(
                "light '{}' position must be finite",
                self.light_id
            )));
        }
        if !self.color.iter().all(|c| c.is_finite() && *c >= 0.0) {
            return Err(bad(format!(
                "light '{}' color channels must be finite and >= 0.0",
                self.light_id
            )));
        }
        if !self.intensity.is_finite() || self.intensity < 0.0 {
            return Err(bad(format!(
                "light '{}' intensity must be finite and >= 0.0",
                self.light_id
            )));
        }
        if !self.range.is_finite() || self.range <= 0.0 {
            return Err(bad(format!(
                "light '{}' range must be finite and > 0.0",
                self.light_id
            )));
        }
        if !self.shadow_bias.is_finite() || self.shadow_bias < 0.0 {
            return Err(bad(format!(
                "light '{}' shadow_bias must be finite and >= 0.0",
                self.light_id
            )));
        }
        if !self.source_radius.is_finite() || self.source_radius < 0.0 {
            return Err(bad(format!(
                "light '{}' source_radius must be finite and >= 0.0",
                self.light_id
            )));
        }
        match self.kind {
            LightKind::Point => {
                if self.direction.is_some() {
                    return Err(bad(format!(
                        "point light '{}' must not specify direction",
                        self.light_id
                    )));
                }
                if self.inner_cone_deg.is_some() || self.outer_cone_deg.is_some() {
                    return Err(bad(format!(
                        "point light '{}' must not specify spot cone angles",
                        self.light_id
                    )));
                }
            }
            LightKind::Spot => {
                let Some(dir) = self.direction else {
                    return Err(bad(format!(
                        "spot light '{}' requires a non-zero direction",
                        self.light_id
                    )));
                };
                if !dir.iter().all(|c| c.is_finite()) {
                    return Err(bad(format!(
                        "spot light '{}' direction must be finite",
                        self.light_id
                    )));
                }
                let len_sq = f64::from(dir[0]) * f64::from(dir[0])
                    + f64::from(dir[1]) * f64::from(dir[1])
                    + f64::from(dir[2]) * f64::from(dir[2]);
                if len_sq <= 1e-12 {
                    return Err(bad(format!(
                        "spot light '{}' direction must be non-zero",
                        self.light_id
                    )));
                }
                let inner = self.inner_cone_deg.unwrap_or(DEFAULT_SPOT_INNER_CONE_DEG);
                let outer = self.outer_cone_deg.unwrap_or(DEFAULT_SPOT_OUTER_CONE_DEG);
                if !inner.is_finite() || !(0.0..=89.0).contains(&inner) {
                    return Err(bad(format!(
                        "spot light '{}' inner_cone_deg ({inner}) must be in [0.0, 89.0]",
                        self.light_id
                    )));
                }
                if !outer.is_finite() || outer <= 0.0 || outer > 89.5 {
                    return Err(bad(format!(
                        "spot light '{}' outer_cone_deg ({outer}) must be in (0.0, 89.5]",
                        self.light_id
                    )));
                }
                if inner > outer {
                    return Err(bad(format!(
                        "spot light '{}' inner_cone_deg ({inner}) must be <= outer_cone_deg ({outer})",
                        self.light_id
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Inspected local light details returned by `vectis_ecs_inspect` (M28).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InspectedLight {
    pub light_id: String,
    pub kind: LightKind,
    pub home_chunk: ChunkCoord,
    pub spec: LocalLightSpec,
    pub fields: Vec<InspectedField>,
}

/// Per-light radiance contribution, occlusion factor, and `.vlayer` source provenance
/// computed for a picked pixel (M28).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PickLightContributor {
    pub light_id: String,
    pub kind: LightKind,
    pub distance_m: f64,
    pub unshadowed_radiance_rgb: [f32; 3],
    pub shadowed_radiance_rgb: [f32; 3],
    pub contribution_share: f32,
    pub shadow_factor: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixture_entity: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intensity_provenance: Option<SourceLocation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_provenance: Option<SourceLocation>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub position_provenance: Option<SourceLocation>,
    pub source_stale: bool,
}

/// M28 pixel-to-lighting provenance attached to [`crate::PickResult`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightProvenance {
    /// Local light ID with the largest shadowed radiance contribution at the picked pixel.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dominant_local_light_id: Option<String>,
    pub sun_visibility: f32,
    pub sun_radiance_rgb: [f32; 3],
    pub total_local_radiance_rgb: [f32; 3],
    /// Optional GPU `shadow_mask.f32x4` readback sample at `(x, y)` for cross-checking.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_shadow_mask: Option<[f32; 4]>,
    /// Contributing local lights sorted by descending shadowed luminance.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub contributors: Vec<PickLightContributor>,
}

/// Validate V0.5 optional lighting/IBL fields on [`crate::RenderOptions`].
pub fn validate_render_v05_fields(
    prefix: &str,
    sun_angular_radius_deg: Option<f64>,
    ibl_mode: Option<&str>,
) -> Result<(), ProtocolError> {
    if let Some(deg) = sun_angular_radius_deg {
        if !deg.is_finite() || deg <= 0.0 || deg > 45.0 {
            return Err(ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!(
                    "{prefix}sun_angular_radius_deg must be finite and in (0.0, 45.0], got {deg}"
                ),
            ));
        }
    }
    if let Some(mode) = ibl_mode {
        if !IBL_MODES.contains(&mode) {
            return Err(ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!(
                    "{prefix}ibl_mode '{mode}' is invalid (expected one of: {})",
                    IBL_MODES.join(", ")
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_light_spec_roundtrip_and_field_lookup() {
        let spot = LocalLightSpec {
            light_id: "es_lamp_plaza_01".to_string(),
            kind: LightKind::Spot,
            position: DVec3::new(-12.4, 4.65, 18.2),
            home_chunk: ChunkCoord::new(-1, 0),
            color: [1.0, 0.78, 0.46],
            intensity: 420.0,
            range: 22.0,
            direction: Some([0.0, -1.0, 0.0]),
            inner_cone_deg: Some(22.0),
            outer_cone_deg: Some(52.0),
            cast_shadows: true,
            shadow_bias: 0.004,
            source_radius: 0.12,
            enabled: true,
            fixture_entity: Some("es_park_light_lamppost3_001".to_string()),
        };
        spot.validate().expect("valid spot light");
        let encoded = serde_json::to_string(&spot).expect("serialize spot");
        let decoded: LocalLightSpec = serde_json::from_str(&encoded).expect("deserialize spot");
        assert_eq!(decoded, spot);
        for &field in LocalLightSpec::all_field_paths() {
            assert!(
                spot.field_value_json(field).is_some(),
                "spot light should resolve field '{field}'"
            );
        }

        let point = LocalLightSpec {
            light_id: "es_sconce_01".to_string(),
            kind: LightKind::Point,
            position: DVec3::new(1.0, 2.0, 3.0),
            home_chunk: ChunkCoord::new(0, 0),
            color: DEFAULT_LIGHT_COLOR,
            intensity: 100.0,
            range: 10.0,
            direction: None,
            inner_cone_deg: None,
            outer_cone_deg: None,
            cast_shadows: false,
            shadow_bias: DEFAULT_LIGHT_SHADOW_BIAS,
            source_radius: DEFAULT_LIGHT_SOURCE_RADIUS,
            enabled: true,
            fixture_entity: None,
        };
        point.validate().expect("valid point light");
        assert!(point.field_value_json("direction").is_none());
        assert!(point.field_value_json("inner_cone_deg").is_none());
        assert!(point.field_value_json("fixture_entity").is_none());
        assert_eq!(
            point.field_value_json("kind"),
            Some(serde_json::json!("point"))
        );
    }

    #[test]
    fn local_light_spec_rejects_invalid_configurations() {
        let mut bad_spot = LocalLightSpec {
            light_id: "bad_spot".to_string(),
            kind: LightKind::Spot,
            position: DVec3::ZERO,
            home_chunk: ChunkCoord::new(0, 0),
            color: [1.0, 1.0, 1.0],
            intensity: 100.0,
            range: 10.0,
            direction: Some([0.0, -1.0, 0.0]),
            inner_cone_deg: Some(60.0),
            outer_cone_deg: Some(40.0),
            cast_shadows: false,
            shadow_bias: 0.002,
            source_radius: 0.05,
            enabled: true,
            fixture_entity: None,
        };
        assert!(bad_spot.validate().is_err());

        bad_spot.inner_cone_deg = Some(20.0);
        bad_spot.outer_cone_deg = Some(40.0);
        bad_spot.direction = Some([0.0, 0.0, 0.0]);
        assert!(bad_spot.validate().is_err());

        let bad_point = LocalLightSpec {
            kind: LightKind::Point,
            direction: Some([0.0, -1.0, 0.0]),
            inner_cone_deg: None,
            outer_cone_deg: None,
            ..bad_spot
        };
        assert!(bad_point.validate().is_err());
    }
}
