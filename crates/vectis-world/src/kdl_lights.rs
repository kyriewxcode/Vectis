//! KDL v2 parsing, validation, non-destructive override merging, and field-level
//! provenance tracking for V0.5 layered `light` declarations (M25/M28).

use std::collections::BTreeMap;
use std::path::Path;

use kdl::{KdlEntry, KdlNode, KdlValue};
use vectis_math::{ChunkCoord, DVec3};
use vectis_protocol::{
    LightKind, LocalLightSpec, SourceLocation, WorldValidationIssue, DEFAULT_LIGHT_COLOR,
    DEFAULT_LIGHT_SHADOW_BIAS, DEFAULT_LIGHT_SOURCE_RADIUS, DEFAULT_SPOT_INNER_CONE_DEG,
    DEFAULT_SPOT_OUTER_CONE_DEG,
};

use crate::kdl_parse::LineIndex;

#[derive(Debug, Clone, Default)]
pub(crate) struct PartialLight {
    pub saw_kind: bool,
    pub kind: Option<(LightKind, SourceLocation)>,
    pub pos_node_loc: Option<SourceLocation>,
    pub pos_x: Option<(f64, SourceLocation)>,
    pub pos_y: Option<(f64, SourceLocation)>,
    pub pos_z: Option<(f64, SourceLocation)>,
    pub col_node_loc: Option<SourceLocation>,
    pub col_r: Option<(f32, SourceLocation)>,
    pub col_g: Option<(f32, SourceLocation)>,
    pub col_b: Option<(f32, SourceLocation)>,
    pub intensity: Option<(f32, SourceLocation)>,
    pub range: Option<(f32, SourceLocation)>,
    pub dir_node_loc: Option<SourceLocation>,
    pub dir_x: Option<(f64, SourceLocation)>,
    pub dir_y: Option<(f64, SourceLocation)>,
    pub dir_z: Option<(f64, SourceLocation)>,
    pub inner_cone_deg: Option<(f32, SourceLocation)>,
    pub outer_cone_deg: Option<(f32, SourceLocation)>,
    pub cast_shadows: Option<(bool, SourceLocation)>,
    pub shadow_bias: Option<(f32, SourceLocation)>,
    pub source_radius: Option<(f32, SourceLocation)>,
    pub enabled: Option<(bool, SourceLocation)>,
    /// `Some((Some(id), loc))` sets `fixture_entity`; `Some((None, loc))` clears it (`#null`).
    pub fixture_entity: Option<(Option<String>, SourceLocation)>,
}

fn entry_as_f64(entry: &KdlEntry) -> Option<f64> {
    match entry.value() {
        KdlValue::Float(v) if v.is_finite() => Some(*v),
        KdlValue::Integer(i) => Some(*i as f64),
        _ => None,
    }
}

fn entry_as_f32(entry: &KdlEntry) -> Option<f32> {
    let v = entry_as_f64(entry)?;
    let f = v as f32;
    f.is_finite().then_some(if f == 0.0 { 0.0 } else { f })
}

fn entry_as_bool(entry: &KdlEntry) -> Option<bool> {
    match entry.value() {
        KdlValue::Bool(b) => Some(*b),
        _ => None,
    }
}

fn entry_as_str(entry: &KdlEntry) -> Option<&str> {
    match entry.value() {
        KdlValue::String(s) => Some(s.as_str()),
        _ => None,
    }
}

fn node_span_bounds(node: &KdlNode) -> (usize, usize) {
    let sp = node.span();
    (sp.offset(), sp.offset() + sp.len())
}

fn entry_span_bounds(entry: &KdlEntry) -> (usize, usize) {
    let sp = entry.span();
    (sp.offset(), sp.offset() + sp.len())
}

fn normalize_direction(dir: [f64; 3]) -> Option<[f32; 3]> {
    let len_sq = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
    if !len_sq.is_finite() || len_sq <= 1e-18 {
        return None;
    }
    let inv = 1.0 / len_sq.sqrt();
    let canon = |v: f64| {
        let f = (v * inv) as f32;
        if f == 0.0 {
            0.0
        } else {
            f
        }
    };
    let out = [canon(dir[0]), canon(dir[1]), canon(dir[2])];
    if out.iter().all(|c| c.is_finite()) {
        Some(out)
    } else {
        None
    }
}

pub(crate) fn parse_light_body(
    node: &KdlNode,
    light_id: &str,
    file: &Path,
    layer: &str,
    line_index: &LineIndex,
    hash: &str,
    issues: &mut Vec<WorldValidationIssue>,
) -> PartialLight {
    let mut partial = PartialLight::default();
    let Some(children) = node.children() else {
        let (s, e) = node_span_bounds(node);
        issues.push(WorldValidationIssue {
            code: "MISSING_BODY".to_string(),
            message: format!("light/override '{light_id}' requires a child block `{{ ... }}`"),
            location: Some(line_index.make_location(file, layer, light_id, s, e, hash)),
        });
        return partial;
    };

    for child in children.nodes() {
        let name = child.name().value();
        let (ns, ne) = node_span_bounds(child);
        match name {
            "kind" => {
                partial.saw_kind = true;
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "kind", es, ee, hash);
                    match entry_as_str(arg) {
                        Some("point") => partial.kind = Some((LightKind::Point, loc)),
                        Some("spot") => partial.kind = Some((LightKind::Spot, loc)),
                        Some(other) => issues.push(WorldValidationIssue {
                            code: "INVALID_LIGHT_KIND".to_string(),
                            message: format!(
                                "`kind` on light '{light_id}' has unsupported value '{other}' (expected \"point\" or \"spot\")"
                            ),
                            location: Some(loc),
                        }),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!("`kind` on light '{light_id}' must be a string"),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`kind` on light '{light_id}' requires \"point\" or \"spot\""
                        ),
                        location: Some(line_index.make_location(file, layer, "kind", ns, ne, hash)),
                    });
                }
            }
            "position" => {
                partial.pos_node_loc =
                    Some(line_index.make_location(file, layer, "position", ns, ne, hash));
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some("x") => {
                            let loc =
                                line_index.make_location(file, layer, "position.x", es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => partial.pos_x = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`position.x` on light '{light_id}' must be a finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("y") => {
                            let loc =
                                line_index.make_location(file, layer, "position.y", es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => partial.pos_y = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`position.y` on light '{light_id}' must be a finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("z") => {
                            let loc =
                                line_index.make_location(file, layer, "position.z", es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => partial.pos_z = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`position.z` on light '{light_id}' must be a finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `position` on light '{light_id}' (expected x, y, z)",
                                other
                            ),
                            location: Some(
                                line_index.make_location(file, layer, "position", es, ee, hash),
                            ),
                        }),
                    }
                }
            }
            "color" => {
                partial.col_node_loc =
                    Some(line_index.make_location(file, layer, "color", ns, ne, hash));
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some("r") => {
                            let loc =
                                line_index.make_location(file, layer, "color.r", es, ee, hash);
                            match entry_as_f32(entry).filter(|&v| v >= 0.0) {
                                Some(v) => partial.col_r = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`color.r` on light '{light_id}' must be a finite number >= 0.0"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("g") => {
                            let loc =
                                line_index.make_location(file, layer, "color.g", es, ee, hash);
                            match entry_as_f32(entry).filter(|&v| v >= 0.0) {
                                Some(v) => partial.col_g = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`color.g` on light '{light_id}' must be a finite number >= 0.0"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("b") => {
                            let loc =
                                line_index.make_location(file, layer, "color.b", es, ee, hash);
                            match entry_as_f32(entry).filter(|&v| v >= 0.0) {
                                Some(v) => partial.col_b = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`color.b` on light '{light_id}' must be a finite number >= 0.0"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `color` on light '{light_id}' (expected r, g, b)",
                                other
                            ),
                            location: Some(
                                line_index.make_location(file, layer, "color", es, ee, hash),
                            ),
                        }),
                    }
                }
            }
            "intensity" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "intensity", es, ee, hash);
                    match entry_as_f32(arg).filter(|&v| v >= 0.0) {
                        Some(v) => partial.intensity = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`intensity` on light '{light_id}' must be a finite number >= 0.0"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`intensity` on light '{light_id}' requires a non-negative number"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "intensity",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "range" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "range", es, ee, hash);
                    match entry_as_f32(arg).filter(|&v| v > 0.0) {
                        Some(v) => partial.range = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`range` on light '{light_id}' must be a positive finite number"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`range` on light '{light_id}' requires a positive number"
                        ),
                        location: Some(
                            line_index.make_location(file, layer, "range", ns, ne, hash),
                        ),
                    });
                }
            }
            "direction" => {
                partial.dir_node_loc =
                    Some(line_index.make_location(file, layer, "direction", ns, ne, hash));
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some("x") => {
                            let loc =
                                line_index.make_location(file, layer, "direction.x", es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => partial.dir_x = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`direction.x` on light '{light_id}' must be a finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("y") => {
                            let loc =
                                line_index.make_location(file, layer, "direction.y", es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => partial.dir_y = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`direction.y` on light '{light_id}' must be a finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("z") => {
                            let loc =
                                line_index.make_location(file, layer, "direction.z", es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => partial.dir_z = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`direction.z` on light '{light_id}' must be a finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `direction` on light '{light_id}' (expected x, y, z)",
                                other
                            ),
                            location: Some(
                                line_index.make_location(file, layer, "direction", es, ee, hash),
                            ),
                        }),
                    }
                }
            }
            "inner_cone_deg" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "inner_cone_deg", es, ee, hash);
                    match entry_as_f32(arg) {
                        Some(v) if (0.0..=89.0).contains(&v) => {
                            partial.inner_cone_deg = Some((v, loc));
                        }
                        Some(v) => issues.push(WorldValidationIssue {
                            code: "INVALID_SPOT_CONE".to_string(),
                            message: format!(
                                "`inner_cone_deg` on light '{light_id}' ({v}) must be in [0.0, 89.0]"
                            ),
                            location: Some(loc),
                        }),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`inner_cone_deg` on light '{light_id}' must be a finite number"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`inner_cone_deg` on light '{light_id}' requires a numeric angle in [0.0, 89.0]"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "inner_cone_deg",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "outer_cone_deg" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "outer_cone_deg", es, ee, hash);
                    match entry_as_f32(arg) {
                        Some(v) if v > 0.0 && v <= 89.5 => {
                            partial.outer_cone_deg = Some((v, loc));
                        }
                        Some(v) => issues.push(WorldValidationIssue {
                            code: "INVALID_SPOT_CONE".to_string(),
                            message: format!(
                                "`outer_cone_deg` on light '{light_id}' ({v}) must be in (0.0, 89.5]"
                            ),
                            location: Some(loc),
                        }),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`outer_cone_deg` on light '{light_id}' must be a finite number"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`outer_cone_deg` on light '{light_id}' requires a numeric angle in (0.0, 89.5]"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "outer_cone_deg",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "cast_shadows" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "cast_shadows", es, ee, hash);
                    match entry_as_bool(arg) {
                        Some(b) => partial.cast_shadows = Some((b, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`cast_shadows` on light '{light_id}' must be a KDL boolean (#true or #false)"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`cast_shadows` on light '{light_id}' requires #true or #false"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "cast_shadows",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "shadow_bias" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "shadow_bias", es, ee, hash);
                    match entry_as_f32(arg).filter(|&v| v >= 0.0) {
                        Some(v) => partial.shadow_bias = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`shadow_bias` on light '{light_id}' must be a finite number >= 0.0"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`shadow_bias` on light '{light_id}' requires a non-negative number"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "shadow_bias",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "source_radius" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "source_radius", es, ee, hash);
                    match entry_as_f32(arg).filter(|&v| v >= 0.0) {
                        Some(v) => partial.source_radius = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`source_radius` on light '{light_id}' must be a finite number >= 0.0"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`source_radius` on light '{light_id}' requires a non-negative number"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "source_radius",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "enabled" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "enabled", es, ee, hash);
                    match entry_as_bool(arg) {
                        Some(b) => partial.enabled = Some((b, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`enabled` on light '{light_id}' must be a KDL boolean (#true or #false)"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`enabled` on light '{light_id}' requires #true or #false"
                        ),
                        location: Some(
                            line_index.make_location(file, layer, "enabled", ns, ne, hash),
                        ),
                    });
                }
            }
            "fixture_entity" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "fixture_entity", es, ee, hash);
                    match arg.value() {
                        KdlValue::String(s) if !s.is_empty() => {
                            partial.fixture_entity = Some((Some(s.clone()), loc));
                        }
                        KdlValue::Null => {
                            partial.fixture_entity = Some((None, loc));
                        }
                        _ => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`fixture_entity` on light '{light_id}' must be a non-empty entity ID string (or #null)"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`fixture_entity` on light '{light_id}' requires an entity ID string"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "fixture_entity",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            other => {
                issues.push(WorldValidationIssue {
                    code: "UNKNOWN_FIELD".to_string(),
                    message: format!("unknown field node `{other}` inside light '{light_id}'"),
                    location: Some(line_index.make_location(file, layer, other, ns, ne, hash)),
                });
            }
        }
    }

    partial
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_new_light(
    light_id: &str,
    node_loc: SourceLocation,
    partial: PartialLight,
    chunk_size: f64,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
    issues: &mut Vec<WorldValidationIssue>,
) -> Option<LocalLightSpec> {
    let mut missing: Vec<&str> = Vec::new();
    if partial.kind.is_none() && !partial.saw_kind {
        missing.push("kind");
    }
    if partial.pos_x.is_none() {
        missing.push("position.x");
    }
    if partial.pos_y.is_none() {
        missing.push("position.y");
    }
    if partial.pos_z.is_none() {
        missing.push("position.z");
    }
    if partial.intensity.is_none() {
        missing.push("intensity");
    }
    if partial.range.is_none() {
        missing.push("range");
    }

    let kind_opt = partial.kind.as_ref().map(|(k, _)| *k);
    if kind_opt == Some(LightKind::Spot) {
        if partial.dir_x.is_none() {
            missing.push("direction.x");
        }
        if partial.dir_y.is_none() {
            missing.push("direction.y");
        }
        if partial.dir_z.is_none() {
            missing.push("direction.z");
        }
    }

    if !missing.is_empty() {
        issues.push(WorldValidationIssue {
            code: "MISSING_REQUIRED_FIELD".to_string(),
            message: format!(
                "light '{light_id}' missing required fields: {}",
                missing.join(", ")
            ),
            location: Some(node_loc),
        });
        return None;
    }

    let (kind, kind_loc) = partial.kind?;
    let (px, px_loc) = partial.pos_x.unwrap();
    let (py, py_loc) = partial.pos_y.unwrap();
    let (pz, pz_loc) = partial.pos_z.unwrap();
    let (intensity, intensity_loc) = partial.intensity.unwrap();
    let (range, range_loc) = partial.range.unwrap();

    let mut invalid = false;

    let (direction, inner_cone_deg, outer_cone_deg) = match kind {
        LightKind::Point => {
            if let Some(dir_loc) = partial.dir_node_loc.clone() {
                issues.push(WorldValidationIssue {
                    code: "INVALID_LIGHT_DIRECTION".to_string(),
                    message: format!(
                        "point light '{light_id}' must not declare `direction` (only spot lights accept direction)"
                    ),
                    location: Some(dir_loc),
                });
                invalid = true;
            }
            if let Some((_, loc)) = partial.inner_cone_deg.as_ref() {
                issues.push(WorldValidationIssue {
                    code: "INVALID_SPOT_CONE".to_string(),
                    message: format!("point light '{light_id}' must not declare `inner_cone_deg`"),
                    location: Some(loc.clone()),
                });
                invalid = true;
            }
            if let Some((_, loc)) = partial.outer_cone_deg.as_ref() {
                issues.push(WorldValidationIssue {
                    code: "INVALID_SPOT_CONE".to_string(),
                    message: format!("point light '{light_id}' must not declare `outer_cone_deg`"),
                    location: Some(loc.clone()),
                });
                invalid = true;
            }
            (None, None, None)
        }
        LightKind::Spot => {
            let (dx, dx_loc) = partial.dir_x.unwrap();
            let (dy, dy_loc) = partial.dir_y.unwrap();
            let (dz, dz_loc) = partial.dir_z.unwrap();
            let unit_dir = match normalize_direction([dx, dy, dz]) {
                Some(d) => {
                    if let Some(loc) = partial.dir_node_loc.clone() {
                        provenance.insert((light_id.to_string(), "direction".to_string()), loc);
                    }
                    provenance.insert((light_id.to_string(), "direction.x".to_string()), dx_loc);
                    provenance.insert((light_id.to_string(), "direction.y".to_string()), dy_loc);
                    provenance.insert((light_id.to_string(), "direction.z".to_string()), dz_loc);
                    Some(d)
                }
                None => {
                    issues.push(WorldValidationIssue {
                        code: "INVALID_LIGHT_DIRECTION".to_string(),
                        message: format!(
                            "spot light '{light_id}' `direction` must be a non-zero finite vector"
                        ),
                        location: partial.dir_node_loc.clone().or(Some(node_loc.clone())),
                    });
                    invalid = true;
                    None
                }
            };

            let inner = partial
                .inner_cone_deg
                .as_ref()
                .map(|(v, _)| *v)
                .unwrap_or(DEFAULT_SPOT_INNER_CONE_DEG);
            let outer = partial
                .outer_cone_deg
                .as_ref()
                .map(|(v, _)| *v)
                .unwrap_or(DEFAULT_SPOT_OUTER_CONE_DEG);
            if inner > outer {
                let loc = partial
                    .inner_cone_deg
                    .as_ref()
                    .map(|(_, l)| l.clone())
                    .or_else(|| partial.outer_cone_deg.as_ref().map(|(_, l)| l.clone()))
                    .unwrap_or_else(|| node_loc.clone());
                issues.push(WorldValidationIssue {
                    code: "INVALID_SPOT_CONE".to_string(),
                    message: format!(
                        "spot light '{light_id}' requires inner_cone_deg ({inner}) <= outer_cone_deg ({outer})"
                    ),
                    location: Some(loc),
                });
                invalid = true;
            } else {
                if let Some((_, loc)) = partial.inner_cone_deg {
                    provenance.insert((light_id.to_string(), "inner_cone_deg".to_string()), loc);
                }
                if let Some((_, loc)) = partial.outer_cone_deg {
                    provenance.insert((light_id.to_string(), "outer_cone_deg".to_string()), loc);
                }
            }

            (unit_dir, Some(inner), Some(outer))
        }
    };

    if invalid {
        return None;
    }

    provenance.insert((light_id.to_string(), "kind".to_string()), kind_loc);
    if let Some(pos_loc) = partial.pos_node_loc {
        provenance.insert((light_id.to_string(), "position".to_string()), pos_loc);
    }
    provenance.insert((light_id.to_string(), "position.x".to_string()), px_loc);
    provenance.insert((light_id.to_string(), "position.y".to_string()), py_loc);
    provenance.insert((light_id.to_string(), "position.z".to_string()), pz_loc);
    provenance.insert(
        (light_id.to_string(), "intensity".to_string()),
        intensity_loc,
    );
    provenance.insert((light_id.to_string(), "range".to_string()), range_loc);

    let mut color = DEFAULT_LIGHT_COLOR;
    if partial.col_r.is_some() || partial.col_g.is_some() || partial.col_b.is_some() {
        if let Some(col_loc) = partial.col_node_loc {
            provenance.insert((light_id.to_string(), "color".to_string()), col_loc);
        }
    }
    if let Some((v, loc)) = partial.col_r {
        color[0] = v;
        provenance.insert((light_id.to_string(), "color.r".to_string()), loc);
    }
    if let Some((v, loc)) = partial.col_g {
        color[1] = v;
        provenance.insert((light_id.to_string(), "color.g".to_string()), loc);
    }
    if let Some((v, loc)) = partial.col_b {
        color[2] = v;
        provenance.insert((light_id.to_string(), "color.b".to_string()), loc);
    }

    let cast_shadows = partial
        .cast_shadows
        .map(|(v, loc)| {
            provenance.insert((light_id.to_string(), "cast_shadows".to_string()), loc);
            v
        })
        .unwrap_or(false);
    let shadow_bias = partial
        .shadow_bias
        .map(|(v, loc)| {
            provenance.insert((light_id.to_string(), "shadow_bias".to_string()), loc);
            v
        })
        .unwrap_or(DEFAULT_LIGHT_SHADOW_BIAS);
    let source_radius = partial
        .source_radius
        .map(|(v, loc)| {
            provenance.insert((light_id.to_string(), "source_radius".to_string()), loc);
            v
        })
        .unwrap_or(DEFAULT_LIGHT_SOURCE_RADIUS);
    let enabled = partial
        .enabled
        .map(|(v, loc)| {
            provenance.insert((light_id.to_string(), "enabled".to_string()), loc);
            v
        })
        .unwrap_or(true);
    let fixture_entity = partial.fixture_entity.and_then(|(v, loc)| {
        provenance.insert((light_id.to_string(), "fixture_entity".to_string()), loc);
        v
    });

    let position = DVec3::new(px, py, pz);
    let home_chunk = ChunkCoord::from_world_pos(position, chunk_size);

    Some(LocalLightSpec {
        light_id: light_id.to_string(),
        kind,
        position,
        home_chunk,
        color,
        intensity,
        range,
        direction,
        inner_cone_deg,
        outer_cone_deg,
        cast_shadows,
        shadow_bias,
        source_radius,
        enabled,
        fixture_entity,
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_light_override(
    light_id: &str,
    node_loc: SourceLocation,
    partial: PartialLight,
    target: &mut LocalLightSpec,
    chunk_size: f64,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
    issues: &mut Vec<WorldValidationIssue>,
) {
    let effective_kind = partial
        .kind
        .as_ref()
        .map(|(k, _)| *k)
        .unwrap_or(target.kind);
    if let Some((k, loc)) = partial.kind {
        target.kind = k;
        provenance.insert((light_id.to_string(), "kind".to_string()), loc);
    }

    let pos_touched = partial.pos_x.is_some() || partial.pos_y.is_some() || partial.pos_z.is_some();
    if pos_touched {
        if let Some(loc) = partial.pos_node_loc {
            provenance.insert((light_id.to_string(), "position".to_string()), loc);
        }
        if let Some((v, loc)) = partial.pos_x {
            target.position.x = v;
            provenance.insert((light_id.to_string(), "position.x".to_string()), loc);
        }
        if let Some((v, loc)) = partial.pos_y {
            target.position.y = v;
            provenance.insert((light_id.to_string(), "position.y".to_string()), loc);
        }
        if let Some((v, loc)) = partial.pos_z {
            target.position.z = v;
            provenance.insert((light_id.to_string(), "position.z".to_string()), loc);
        }
        target.home_chunk = ChunkCoord::from_world_pos(target.position, chunk_size);
    }

    let col_touched = partial.col_r.is_some() || partial.col_g.is_some() || partial.col_b.is_some();
    if col_touched {
        if let Some(loc) = partial.col_node_loc {
            provenance.insert((light_id.to_string(), "color".to_string()), loc);
        }
        if let Some((v, loc)) = partial.col_r {
            target.color[0] = v;
            provenance.insert((light_id.to_string(), "color.r".to_string()), loc);
        }
        if let Some((v, loc)) = partial.col_g {
            target.color[1] = v;
            provenance.insert((light_id.to_string(), "color.g".to_string()), loc);
        }
        if let Some((v, loc)) = partial.col_b {
            target.color[2] = v;
            provenance.insert((light_id.to_string(), "color.b".to_string()), loc);
        }
    }

    if let Some((v, loc)) = partial.intensity {
        target.intensity = v;
        provenance.insert((light_id.to_string(), "intensity".to_string()), loc);
    }
    if let Some((v, loc)) = partial.range {
        target.range = v;
        provenance.insert((light_id.to_string(), "range".to_string()), loc);
    }

    match effective_kind {
        LightKind::Point => {
            if let Some(dir_loc) = partial.dir_node_loc {
                issues.push(WorldValidationIssue {
                    code: "INVALID_LIGHT_DIRECTION".to_string(),
                    message: format!(
                        "point light '{light_id}' cannot override `direction` (only spot lights accept direction)"
                    ),
                    location: Some(dir_loc),
                });
            }
            if let Some((_, loc)) = partial.inner_cone_deg {
                issues.push(WorldValidationIssue {
                    code: "INVALID_SPOT_CONE".to_string(),
                    message: format!("point light '{light_id}' cannot override `inner_cone_deg`"),
                    location: Some(loc),
                });
            }
            if let Some((_, loc)) = partial.outer_cone_deg {
                issues.push(WorldValidationIssue {
                    code: "INVALID_SPOT_CONE".to_string(),
                    message: format!("point light '{light_id}' cannot override `outer_cone_deg`"),
                    location: Some(loc),
                });
            }
            target.direction = None;
            target.inner_cone_deg = None;
            target.outer_cone_deg = None;
            for f in [
                "direction",
                "direction.x",
                "direction.y",
                "direction.z",
                "inner_cone_deg",
                "outer_cone_deg",
            ] {
                provenance.remove(&(light_id.to_string(), f.to_string()));
            }
        }
        LightKind::Spot => {
            let dir_touched =
                partial.dir_x.is_some() || partial.dir_y.is_some() || partial.dir_z.is_some();
            if dir_touched {
                let prev = target.direction.unwrap_or([0.0, 0.0, 0.0]);
                if target.direction.is_none()
                    && (partial.dir_x.is_none()
                        || partial.dir_y.is_none()
                        || partial.dir_z.is_none())
                {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_REQUIRED_FIELD".to_string(),
                        message: format!(
                            "spot light '{light_id}' override switching to spot requires full direction x, y, z"
                        ),
                        location: partial.dir_node_loc.or(Some(node_loc.clone())),
                    });
                } else {
                    let next_raw = [
                        partial
                            .dir_x
                            .as_ref()
                            .map(|(v, _)| *v)
                            .unwrap_or(f64::from(prev[0])),
                        partial
                            .dir_y
                            .as_ref()
                            .map(|(v, _)| *v)
                            .unwrap_or(f64::from(prev[1])),
                        partial
                            .dir_z
                            .as_ref()
                            .map(|(v, _)| *v)
                            .unwrap_or(f64::from(prev[2])),
                    ];
                    match normalize_direction(next_raw) {
                        Some(unit) => {
                            target.direction = Some(unit);
                            if let Some(loc) = partial.dir_node_loc {
                                provenance
                                    .insert((light_id.to_string(), "direction".to_string()), loc);
                            }
                            if let Some((_, loc)) = partial.dir_x {
                                provenance
                                    .insert((light_id.to_string(), "direction.x".to_string()), loc);
                            }
                            if let Some((_, loc)) = partial.dir_y {
                                provenance
                                    .insert((light_id.to_string(), "direction.y".to_string()), loc);
                            }
                            if let Some((_, loc)) = partial.dir_z {
                                provenance
                                    .insert((light_id.to_string(), "direction.z".to_string()), loc);
                            }
                        }
                        None => issues.push(WorldValidationIssue {
                            code: "INVALID_LIGHT_DIRECTION".to_string(),
                            message: format!(
                                "spot light '{light_id}' `direction` override must be a non-zero finite vector"
                            ),
                            location: partial.dir_node_loc.or(Some(node_loc.clone())),
                        }),
                    }
                }
            } else if target.direction.is_none() {
                issues.push(WorldValidationIssue {
                    code: "MISSING_REQUIRED_FIELD".to_string(),
                    message: format!(
                        "light '{light_id}' changed to `spot` must specify `direction`"
                    ),
                    location: Some(node_loc.clone()),
                });
            }

            let next_inner = partial
                .inner_cone_deg
                .as_ref()
                .map(|(v, _)| *v)
                .or(target.inner_cone_deg)
                .unwrap_or(DEFAULT_SPOT_INNER_CONE_DEG);
            let next_outer = partial
                .outer_cone_deg
                .as_ref()
                .map(|(v, _)| *v)
                .or(target.outer_cone_deg)
                .unwrap_or(DEFAULT_SPOT_OUTER_CONE_DEG);
            if next_inner > next_outer {
                let loc = partial
                    .inner_cone_deg
                    .as_ref()
                    .map(|(_, l)| l.clone())
                    .or_else(|| partial.outer_cone_deg.as_ref().map(|(_, l)| l.clone()))
                    .unwrap_or(node_loc);
                issues.push(WorldValidationIssue {
                    code: "INVALID_SPOT_CONE".to_string(),
                    message: format!(
                        "spot light '{light_id}' requires inner_cone_deg ({next_inner}) <= outer_cone_deg ({next_outer})"
                    ),
                    location: Some(loc),
                });
            } else {
                target.inner_cone_deg = Some(next_inner);
                target.outer_cone_deg = Some(next_outer);
                if let Some((_, loc)) = partial.inner_cone_deg {
                    provenance.insert((light_id.to_string(), "inner_cone_deg".to_string()), loc);
                }
                if let Some((_, loc)) = partial.outer_cone_deg {
                    provenance.insert((light_id.to_string(), "outer_cone_deg".to_string()), loc);
                }
            }
        }
    }

    if let Some((v, loc)) = partial.cast_shadows {
        target.cast_shadows = v;
        provenance.insert((light_id.to_string(), "cast_shadows".to_string()), loc);
    }
    if let Some((v, loc)) = partial.shadow_bias {
        target.shadow_bias = v;
        provenance.insert((light_id.to_string(), "shadow_bias".to_string()), loc);
    }
    if let Some((v, loc)) = partial.source_radius {
        target.source_radius = v;
        provenance.insert((light_id.to_string(), "source_radius".to_string()), loc);
    }
    if let Some((v, loc)) = partial.enabled {
        target.enabled = v;
        provenance.insert((light_id.to_string(), "enabled".to_string()), loc);
    }
    if let Some((v, loc)) = partial.fixture_entity {
        target.fixture_entity = v;
        provenance.insert((light_id.to_string(), "fixture_entity".to_string()), loc);
    }
}
