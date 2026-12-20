//! KDL v2 parsing, validation, non-destructive override merging, and field-level provenance
//! tracking for entity `rotation`, entity `physics` (rigid-body/collider/suspension), and
//! world-level `physics` blocks.

use std::collections::BTreeMap;
use std::path::Path;

use kdl::{KdlEntry, KdlNode, KdlValue};
use vectis_math::{DVec3, Quat};
use vectis_protocol::{
    identity_rotation_xyzw, EntityPhysicsSpec, PhysicsBackendKind, PhysicsBodyKind,
    PhysicsColliderShape, PhysicsConfig, PhysicsWorldSpaceMode, SourceLocation,
    VehicleSuspensionParams, WorldValidationIssue,
};

use crate::kdl_parse::{LineIndex, WORLD_GLOBAL_KEY};

#[derive(Debug, Clone, Default)]
pub(crate) struct PartialRotation {
    pub node_loc: Option<SourceLocation>,
    pub pitch: Option<(f64, SourceLocation)>,
    pub yaw: Option<(f64, SourceLocation)>,
    pub roll: Option<(f64, SourceLocation)>,
    pub qx: Option<(f64, SourceLocation)>,
    pub qy: Option<(f64, SourceLocation)>,
    pub qz: Option<(f64, SourceLocation)>,
    pub qw: Option<(f64, SourceLocation)>,
}

impl PartialRotation {
    pub fn has_euler(&self) -> bool {
        self.pitch.is_some() || self.yaw.is_some() || self.roll.is_some()
    }

    pub fn has_quat(&self) -> bool {
        self.qx.is_some() || self.qy.is_some() || self.qz.is_some() || self.qw.is_some()
    }

    pub fn is_empty(&self) -> bool {
        !self.has_euler() && !self.has_quat()
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PartialCollider {
    pub shape: Option<(String, SourceLocation)>,
    pub x: Option<(f64, SourceLocation)>,
    pub y: Option<(f64, SourceLocation)>,
    pub z: Option<(f64, SourceLocation)>,
    pub radius: Option<(f64, SourceLocation)>,
    pub half_height: Option<(f64, SourceLocation)>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PartialSuspension {
    pub rest_length: Option<(f64, SourceLocation)>,
    pub max_travel: Option<(f64, SourceLocation)>,
    pub stiffness: Option<(f64, SourceLocation)>,
    pub damping: Option<(f64, SourceLocation)>,
    pub wheel_radius: Option<(f64, SourceLocation)>,
    pub wheel_width: Option<(f64, SourceLocation)>,
    pub max_steer_deg: Option<(f64, SourceLocation)>,
    pub max_drive_torque: Option<(f64, SourceLocation)>,
    pub max_brake_torque: Option<(f64, SourceLocation)>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PartialPhysics {
    pub block_loc: Option<SourceLocation>,
    pub body_kind: Option<(PhysicsBodyKind, SourceLocation)>,
    pub collider: Option<PartialCollider>,
    pub mass: Option<(f64, SourceLocation)>,
    pub restitution: Option<(f64, SourceLocation)>,
    pub friction: Option<(f64, SourceLocation)>,
    pub linear_damping: Option<(f64, SourceLocation)>,
    pub angular_damping: Option<(f64, SourceLocation)>,
    pub lock_rotation: Option<(bool, SourceLocation)>,
    pub collision_group: Option<(u32, SourceLocation)>,
    pub collision_mask: Option<(u32, SourceLocation)>,
    pub lin_vel_x: Option<(f64, SourceLocation)>,
    pub lin_vel_y: Option<(f64, SourceLocation)>,
    pub lin_vel_z: Option<(f64, SourceLocation)>,
    pub ang_vel_x: Option<(f64, SourceLocation)>,
    pub ang_vel_y: Option<(f64, SourceLocation)>,
    pub ang_vel_z: Option<(f64, SourceLocation)>,
    pub suspension: Option<PartialSuspension>,
}

fn entry_as_f64(entry: &KdlEntry) -> Option<f64> {
    match entry.value() {
        KdlValue::Float(v) if v.is_finite() => Some(*v),
        KdlValue::Integer(i) => Some(*i as f64),
        _ => None,
    }
}

fn entry_as_u32(entry: &KdlEntry) -> Option<u32> {
    match entry.value() {
        KdlValue::Integer(i) if *i >= 0 && *i <= u32::MAX as i128 => Some(*i as u32),
        _ => None,
    }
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

pub(crate) fn parse_rotation_node(
    child: &KdlNode,
    entity_id: &str,
    file: &Path,
    layer: &str,
    line_index: &LineIndex,
    hash: &str,
    issues: &mut Vec<WorldValidationIssue>,
) -> PartialRotation {
    let (ns, ne) = node_span_bounds(child);
    let mut rot = PartialRotation {
        node_loc: Some(line_index.make_location(file, layer, "rotation", ns, ne, hash)),
        ..Default::default()
    };

    for entry in child.entries() {
        let (es, ee) = entry_span_bounds(entry);
        match entry.name().map(|id| id.value()) {
            Some("pitch") => match entry_as_f64(entry) {
                Some(v) => {
                    rot.pitch = Some((
                        v,
                        line_index.make_location(file, layer, "rotation.pitch", es, ee, hash),
                    ));
                }
                None => issues.push(WorldValidationIssue {
                    code: "FIELD_TYPE_ERROR".to_string(),
                    message: format!("`rotation.pitch` on '{entity_id}' must be a finite number"),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        "rotation.pitch",
                        es,
                        ee,
                        hash,
                    )),
                }),
            },
            Some("yaw") => match entry_as_f64(entry) {
                Some(v) => {
                    rot.yaw = Some((
                        v,
                        line_index.make_location(file, layer, "rotation.yaw", es, ee, hash),
                    ));
                }
                None => issues.push(WorldValidationIssue {
                    code: "FIELD_TYPE_ERROR".to_string(),
                    message: format!("`rotation.yaw` on '{entity_id}' must be a finite number"),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        "rotation.yaw",
                        es,
                        ee,
                        hash,
                    )),
                }),
            },
            Some("roll") => match entry_as_f64(entry) {
                Some(v) => {
                    rot.roll = Some((
                        v,
                        line_index.make_location(file, layer, "rotation.roll", es, ee, hash),
                    ));
                }
                None => issues.push(WorldValidationIssue {
                    code: "FIELD_TYPE_ERROR".to_string(),
                    message: format!("`rotation.roll` on '{entity_id}' must be a finite number"),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        "rotation.roll",
                        es,
                        ee,
                        hash,
                    )),
                }),
            },
            Some("qx") => match entry_as_f64(entry) {
                Some(v) => {
                    rot.qx = Some((
                        v,
                        line_index.make_location(file, layer, "rotation.qx", es, ee, hash),
                    ));
                }
                None => issues.push(WorldValidationIssue {
                    code: "FIELD_TYPE_ERROR".to_string(),
                    message: format!("`rotation.qx` on '{entity_id}' must be a finite number"),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        "rotation.qx",
                        es,
                        ee,
                        hash,
                    )),
                }),
            },
            Some("qy") => match entry_as_f64(entry) {
                Some(v) => {
                    rot.qy = Some((
                        v,
                        line_index.make_location(file, layer, "rotation.qy", es, ee, hash),
                    ));
                }
                None => issues.push(WorldValidationIssue {
                    code: "FIELD_TYPE_ERROR".to_string(),
                    message: format!("`rotation.qy` on '{entity_id}' must be a finite number"),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        "rotation.qy",
                        es,
                        ee,
                        hash,
                    )),
                }),
            },
            Some("qz") => match entry_as_f64(entry) {
                Some(v) => {
                    rot.qz = Some((
                        v,
                        line_index.make_location(file, layer, "rotation.qz", es, ee, hash),
                    ));
                }
                None => issues.push(WorldValidationIssue {
                    code: "FIELD_TYPE_ERROR".to_string(),
                    message: format!("`rotation.qz` on '{entity_id}' must be a finite number"),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        "rotation.qz",
                        es,
                        ee,
                        hash,
                    )),
                }),
            },
            Some("qw") => match entry_as_f64(entry) {
                Some(v) => {
                    rot.qw = Some((
                        v,
                        line_index.make_location(file, layer, "rotation.qw", es, ee, hash),
                    ));
                }
                None => issues.push(WorldValidationIssue {
                    code: "FIELD_TYPE_ERROR".to_string(),
                    message: format!("`rotation.qw` on '{entity_id}' must be a finite number"),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        "rotation.qw",
                        es,
                        ee,
                        hash,
                    )),
                }),
            },
            other => issues.push(WorldValidationIssue {
                code: "UNKNOWN_PROPERTY".to_string(),
                message: format!(
                    "unknown property {:?} in `rotation` on '{entity_id}' (expected pitch/yaw/roll or qx/qy/qz/qw)",
                    other
                ),
                location: Some(line_index.make_location(file, layer, "rotation", es, ee, hash)),
            }),
        }
    }

    if rot.has_euler() && rot.has_quat() {
        issues.push(WorldValidationIssue {
            code: "INVALID_ROTATION".to_string(),
            message: format!(
                "`rotation` on '{entity_id}' cannot mix Euler (pitch/yaw/roll) and quaternion (qx/qy/qz/qw) properties"
            ),
            location: rot.node_loc.clone(),
        });
    }

    rot
}

pub(crate) fn apply_rotation_to_new_entity(
    entity_id: &str,
    partial: Option<PartialRotation>,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
    issues: &mut Vec<WorldValidationIssue>,
) -> ([f64; 4], Option<[f64; 3]>) {
    let Some(rot) = partial else {
        return (identity_rotation_xyzw(), None);
    };
    if rot.is_empty() || (rot.has_euler() && rot.has_quat()) {
        return (identity_rotation_xyzw(), None);
    }
    if let Some(loc) = rot.node_loc.clone() {
        provenance.insert((entity_id.to_string(), "rotation".to_string()), loc);
    }

    if rot.has_euler() {
        let pitch = rot
            .pitch
            .map(|(v, loc)| {
                provenance.insert((entity_id.to_string(), "rotation.pitch".to_string()), loc);
                v
            })
            .unwrap_or(0.0);
        let yaw = rot
            .yaw
            .map(|(v, loc)| {
                provenance.insert((entity_id.to_string(), "rotation.yaw".to_string()), loc);
                v
            })
            .unwrap_or(0.0);
        let roll = rot
            .roll
            .map(|(v, loc)| {
                provenance.insert((entity_id.to_string(), "rotation.roll".to_string()), loc);
                v
            })
            .unwrap_or(0.0);
        let q = Quat::from_euler_deg(pitch, yaw, roll).canonicalize();
        (q.to_xyzw(), Some([pitch, yaw, roll]))
    } else {
        match (rot.qx, rot.qy, rot.qz, rot.qw) {
            (Some((x, lx)), Some((y, ly)), Some((z, lz)), Some((w, lw))) => {
                let raw = Quat::new(x, y, z, w);
                if let Some(unit) = raw.try_normalize() {
                    provenance.insert((entity_id.to_string(), "rotation.qx".to_string()), lx);
                    provenance.insert((entity_id.to_string(), "rotation.qy".to_string()), ly);
                    provenance.insert((entity_id.to_string(), "rotation.qz".to_string()), lz);
                    provenance.insert((entity_id.to_string(), "rotation.qw".to_string()), lw);
                    (unit.canonicalize().to_xyzw(), None)
                } else {
                    issues.push(WorldValidationIssue {
                        code: "INVALID_ROTATION".to_string(),
                        message: format!(
                            "`rotation` quaternion on '{entity_id}' must be non-zero and finite"
                        ),
                        location: rot.node_loc,
                    });
                    (identity_rotation_xyzw(), None)
                }
            }
            _ => {
                issues.push(WorldValidationIssue {
                    code: "MISSING_REQUIRED_FIELD".to_string(),
                    message: format!(
                        "`rotation` quaternion on '{entity_id}' requires all four properties: qx, qy, qz, qw"
                    ),
                    location: rot.node_loc,
                });
                (identity_rotation_xyzw(), None)
            }
        }
    }
}

pub(crate) fn apply_rotation_override(
    entity_id: &str,
    partial: Option<PartialRotation>,
    target_rotation: &mut [f64; 4],
    target_euler: &mut Option<[f64; 3]>,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
    issues: &mut Vec<WorldValidationIssue>,
) {
    let Some(rot) = partial else {
        return;
    };
    if rot.is_empty() || (rot.has_euler() && rot.has_quat()) {
        return;
    }
    if let Some(loc) = rot.node_loc.clone() {
        provenance.insert((entity_id.to_string(), "rotation".to_string()), loc);
    }

    if rot.has_euler() {
        let mut euler = target_euler.unwrap_or([0.0, 0.0, 0.0]);
        if let Some((v, loc)) = rot.pitch {
            euler[0] = v;
            provenance.insert((entity_id.to_string(), "rotation.pitch".to_string()), loc);
        }
        if let Some((v, loc)) = rot.yaw {
            euler[1] = v;
            provenance.insert((entity_id.to_string(), "rotation.yaw".to_string()), loc);
        }
        if let Some((v, loc)) = rot.roll {
            euler[2] = v;
            provenance.insert((entity_id.to_string(), "rotation.roll".to_string()), loc);
        }
        *target_euler = Some(euler);
        *target_rotation = Quat::from_euler_deg(euler[0], euler[1], euler[2])
            .canonicalize()
            .to_xyzw();
    } else {
        let mut q = *target_rotation;
        if let Some((v, loc)) = rot.qx {
            q[0] = v;
            provenance.insert((entity_id.to_string(), "rotation.qx".to_string()), loc);
        }
        if let Some((v, loc)) = rot.qy {
            q[1] = v;
            provenance.insert((entity_id.to_string(), "rotation.qy".to_string()), loc);
        }
        if let Some((v, loc)) = rot.qz {
            q[2] = v;
            provenance.insert((entity_id.to_string(), "rotation.qz".to_string()), loc);
        }
        if let Some((v, loc)) = rot.qw {
            q[3] = v;
            provenance.insert((entity_id.to_string(), "rotation.qw".to_string()), loc);
        }
        if let Some(unit) = Quat::from_xyzw(q).try_normalize() {
            *target_rotation = unit.canonicalize().to_xyzw();
            *target_euler = None;
        } else {
            issues.push(WorldValidationIssue {
                code: "INVALID_ROTATION".to_string(),
                message: format!(
                    "`rotation` quaternion override on '{entity_id}' must be non-zero and finite"
                ),
                location: rot.node_loc,
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn parse_suspension_block(
    node: &KdlNode,
    entity_id: &str,
    file: &Path,
    layer: &str,
    line_index: &LineIndex,
    hash: &str,
    issues: &mut Vec<WorldValidationIssue>,
) -> PartialSuspension {
    let mut susp = PartialSuspension::default();
    let Some(children) = node.children() else {
        let (s, e) = node_span_bounds(node);
        issues.push(WorldValidationIssue {
            code: "MISSING_BODY".to_string(),
            message: format!("`physics.suspension` on '{entity_id}' requires a child block"),
            location: Some(line_index.make_location(file, layer, "physics.suspension", s, e, hash)),
        });
        return susp;
    };

    for child in children.nodes() {
        let name = child.name().value();
        let (ns, ne) = node_span_bounds(child);
        let field_path = format!("physics.suspension.{name}");
        let parse_scalar = |strictly_positive: bool,
                            max_opt: Option<f64>,
                            issues: &mut Vec<WorldValidationIssue>| {
            let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) else {
                issues.push(WorldValidationIssue {
                    code: "MISSING_ARGUMENT".to_string(),
                    message: format!("`{field_path}` on '{entity_id}' requires a numeric value"),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        &field_path,
                        ns,
                        ne,
                        hash,
                    )),
                });
                return None;
            };
            let (es, ee) = entry_span_bounds(arg);
            let loc = line_index.make_location(file, layer, &field_path, es, ee, hash);
            match entry_as_f64(arg) {
                Some(v)
                    if (if strictly_positive { v > 0.0 } else { v >= 0.0 })
                        && max_opt.is_none_or(|m| v <= m) =>
                {
                    Some((v, loc))
                }
                _ => {
                    issues.push(WorldValidationIssue {
                        code: "FIELD_TYPE_ERROR".to_string(),
                        message: format!(
                            "`{field_path}` on '{entity_id}' has an invalid or out-of-range value"
                        ),
                        location: Some(loc),
                    });
                    None
                }
            }
        };

        match name {
            "rest_length" => susp.rest_length = parse_scalar(true, None, issues),
            "max_travel" => susp.max_travel = parse_scalar(true, None, issues),
            "stiffness" => susp.stiffness = parse_scalar(true, None, issues),
            "damping" => susp.damping = parse_scalar(false, None, issues),
            "wheel_radius" => susp.wheel_radius = parse_scalar(true, None, issues),
            "wheel_width" => susp.wheel_width = parse_scalar(true, None, issues),
            "max_steer_deg" => susp.max_steer_deg = parse_scalar(false, Some(89.0), issues),
            "max_drive_torque" => susp.max_drive_torque = parse_scalar(false, None, issues),
            "max_brake_torque" => susp.max_brake_torque = parse_scalar(false, None, issues),
            other => issues.push(WorldValidationIssue {
                code: "UNKNOWN_FIELD".to_string(),
                message: format!(
                    "unknown field `{other}` inside `physics.suspension` on '{entity_id}'"
                ),
                location: Some(line_index.make_location(file, layer, &field_path, ns, ne, hash)),
            }),
        }
    }

    susp
}

pub(crate) fn parse_entity_physics_block(
    node: &KdlNode,
    entity_id: &str,
    file: &Path,
    layer: &str,
    line_index: &LineIndex,
    hash: &str,
    issues: &mut Vec<WorldValidationIssue>,
) -> PartialPhysics {
    let (bs, be) = node_span_bounds(node);
    let mut phys = PartialPhysics {
        block_loc: Some(line_index.make_location(file, layer, "physics", bs, be, hash)),
        ..Default::default()
    };

    let Some(children) = node.children() else {
        issues.push(WorldValidationIssue {
            code: "MISSING_BODY".to_string(),
            message: format!("`physics` on '{entity_id}' requires a child block `{{ ... }}`"),
            location: phys.block_loc.clone(),
        });
        return phys;
    };

    for child in children.nodes() {
        let name = child.name().value();
        let (ns, ne) = node_span_bounds(child);
        match name {
            "body" => {
                let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`physics.body` on '{entity_id}' requires \"static\", \"dynamic\", or \"kinematic\""
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "physics.body",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                    continue;
                };
                let (es, ee) = entry_span_bounds(arg);
                let loc = line_index.make_location(file, layer, "physics.body", es, ee, hash);
                match entry_as_str(arg) {
                    Some("static") => phys.body_kind = Some((PhysicsBodyKind::Static, loc)),
                    Some("dynamic") => phys.body_kind = Some((PhysicsBodyKind::Dynamic, loc)),
                    Some("kinematic") => phys.body_kind = Some((PhysicsBodyKind::Kinematic, loc)),
                    _ => issues.push(WorldValidationIssue {
                        code: "FIELD_TYPE_ERROR".to_string(),
                        message: format!(
                            "`physics.body` on '{entity_id}' must be \"static\", \"dynamic\", or \"kinematic\""
                        ),
                        location: Some(loc),
                    }),
                }
            }
            "collider" => {
                let mut col = PartialCollider::default();
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        None => {
                            let loc = line_index.make_location(
                                file,
                                layer,
                                "physics.collider",
                                es,
                                ee,
                                hash,
                            );
                            match entry_as_str(entry) {
                                Some(s @ ("box" | "sphere" | "capsule" | "mesh")) => {
                                    col.shape = Some((s.to_string(), loc));
                                }
                                _ => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`physics.collider` shape on '{entity_id}' must be \"box\", \"sphere\", \"capsule\", or \"mesh\""
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("x") => {
                            let loc = line_index.make_location(
                                file,
                                layer,
                                "physics.collider.x",
                                es,
                                ee,
                                hash,
                            );
                            match entry_as_f64(entry).filter(|&v| v > 0.0) {
                                Some(v) => col.x = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`physics.collider.x` on '{entity_id}' must be a positive finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("y") => {
                            let loc = line_index.make_location(
                                file,
                                layer,
                                "physics.collider.y",
                                es,
                                ee,
                                hash,
                            );
                            match entry_as_f64(entry).filter(|&v| v > 0.0) {
                                Some(v) => col.y = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`physics.collider.y` on '{entity_id}' must be a positive finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("z") => {
                            let loc = line_index.make_location(
                                file,
                                layer,
                                "physics.collider.z",
                                es,
                                ee,
                                hash,
                            );
                            match entry_as_f64(entry).filter(|&v| v > 0.0) {
                                Some(v) => col.z = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`physics.collider.z` on '{entity_id}' must be a positive finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("radius") => {
                            let loc = line_index.make_location(
                                file,
                                layer,
                                "physics.collider.radius",
                                es,
                                ee,
                                hash,
                            );
                            match entry_as_f64(entry).filter(|&v| v > 0.0) {
                                Some(v) => col.radius = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`physics.collider.radius` on '{entity_id}' must be a positive finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        Some("half_height") => {
                            let loc = line_index.make_location(
                                file,
                                layer,
                                "physics.collider.half_height",
                                es,
                                ee,
                                hash,
                            );
                            match entry_as_f64(entry).filter(|&v| v >= 0.0) {
                                Some(v) => col.half_height = Some((v, loc)),
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!(
                                        "`physics.collider.half_height` on '{entity_id}' must be a non-negative finite number"
                                    ),
                                    location: Some(loc),
                                }),
                            }
                        }
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `physics.collider` on '{entity_id}'",
                                other
                            ),
                            location: Some(line_index.make_location(
                                file,
                                layer,
                                "physics.collider",
                                es,
                                ee,
                                hash,
                            )),
                        }),
                    }
                }
                phys.collider = Some(col);
            }
            "mass" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(file, layer, "physics.mass", es, ee, hash);
                    match entry_as_f64(arg).filter(|&v| v > 0.0) {
                        Some(v) => phys.mass = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`physics.mass` on '{entity_id}' must be a positive finite number"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`physics.mass` on '{entity_id}' requires a positive number"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "physics.mass",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "restitution" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc =
                        line_index.make_location(file, layer, "physics.restitution", es, ee, hash);
                    match entry_as_f64(arg).filter(|v| (0.0..=1.0).contains(v)) {
                        Some(v) => phys.restitution = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`physics.restitution` on '{entity_id}' must be in [0.0, 1.0]"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`physics.restitution` on '{entity_id}' requires a number in [0.0, 1.0]"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "physics.restitution",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "friction" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc =
                        line_index.make_location(file, layer, "physics.friction", es, ee, hash);
                    match entry_as_f64(arg).filter(|&v| v >= 0.0) {
                        Some(v) => phys.friction = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!("`physics.friction` on '{entity_id}' must be >= 0.0"),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!("`physics.friction` on '{entity_id}' requires a number"),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "physics.friction",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "linear_damping" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(
                        file,
                        layer,
                        "physics.linear_damping",
                        es,
                        ee,
                        hash,
                    );
                    match entry_as_f64(arg).filter(|&v| v >= 0.0) {
                        Some(v) => phys.linear_damping = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`physics.linear_damping` on '{entity_id}' must be >= 0.0"
                            ),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "angular_damping" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(
                        file,
                        layer,
                        "physics.angular_damping",
                        es,
                        ee,
                        hash,
                    );
                    match entry_as_f64(arg).filter(|&v| v >= 0.0) {
                        Some(v) => phys.angular_damping = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`physics.angular_damping` on '{entity_id}' must be >= 0.0"
                            ),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "lock_rotation" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(
                        file,
                        layer,
                        "physics.lock_rotation",
                        es,
                        ee,
                        hash,
                    );
                    match entry_as_bool(arg) {
                        Some(b) => phys.lock_rotation = Some((b, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`physics.lock_rotation` on '{entity_id}' must be a boolean (`#true` or `#false`)"
                            ),
                            location: Some(loc),
                        }),
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!(
                            "`physics.lock_rotation` on '{entity_id}' requires `#true` or `#false`"
                        ),
                        location: Some(line_index.make_location(
                            file,
                            layer,
                            "physics.lock_rotation",
                            ns,
                            ne,
                            hash,
                        )),
                    });
                }
            }
            "collision_group" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(
                        file,
                        layer,
                        "physics.collision_group",
                        es,
                        ee,
                        hash,
                    );
                    match entry_as_u32(arg) {
                        Some(v) => phys.collision_group = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`physics.collision_group` on '{entity_id}' must be an unsigned 32-bit integer"
                            ),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "collision_mask" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(
                        file,
                        layer,
                        "physics.collision_mask",
                        es,
                        ee,
                        hash,
                    );
                    match entry_as_u32(arg) {
                        Some(v) => phys.collision_mask = Some((v, loc)),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!(
                                "`physics.collision_mask` on '{entity_id}' must be an unsigned 32-bit integer"
                            ),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "linear_velocity" => {
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some(axis @ ("x" | "y" | "z")) => {
                            let fp = format!("physics.linear_velocity.{axis}");
                            let loc = line_index.make_location(file, layer, &fp, es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => match axis {
                                    "x" => phys.lin_vel_x = Some((v, loc)),
                                    "y" => phys.lin_vel_y = Some((v, loc)),
                                    _ => phys.lin_vel_z = Some((v, loc)),
                                },
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!("`{fp}` on '{entity_id}' must be a finite number"),
                                    location: Some(loc),
                                }),
                            }
                        }
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `physics.linear_velocity` on '{entity_id}'",
                                other
                            ),
                            location: Some(line_index.make_location(
                                file,
                                layer,
                                "physics.linear_velocity",
                                es,
                                ee,
                                hash,
                            )),
                        }),
                    }
                }
            }
            "angular_velocity" => {
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some(axis @ ("x" | "y" | "z")) => {
                            let fp = format!("physics.angular_velocity.{axis}");
                            let loc = line_index.make_location(file, layer, &fp, es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => match axis {
                                    "x" => phys.ang_vel_x = Some((v, loc)),
                                    "y" => phys.ang_vel_y = Some((v, loc)),
                                    _ => phys.ang_vel_z = Some((v, loc)),
                                },
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!("`{fp}` on '{entity_id}' must be a finite number"),
                                    location: Some(loc),
                                }),
                            }
                        }
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `physics.angular_velocity` on '{entity_id}'",
                                other
                            ),
                            location: Some(line_index.make_location(
                                file,
                                layer,
                                "physics.angular_velocity",
                                es,
                                ee,
                                hash,
                            )),
                        }),
                    }
                }
            }
            "suspension" => {
                phys.suspension = Some(parse_suspension_block(
                    child, entity_id, file, layer, line_index, hash, issues,
                ));
            }
            other => issues.push(WorldValidationIssue {
                code: "UNKNOWN_FIELD".to_string(),
                message: format!("unknown field `{other}` inside `physics` on '{entity_id}'"),
                location: Some(line_index.make_location(
                    file,
                    layer,
                    &format!("physics.{other}"),
                    ns,
                    ne,
                    hash,
                )),
            }),
        }
    }

    phys
}

fn merge_collider(
    entity_id: &str,
    partial: PartialCollider,
    existing: &mut Option<PhysicsColliderShape>,
    fallback_half_extents: DVec3,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
    issues: &mut Vec<WorldValidationIssue>,
    fallback_loc: Option<SourceLocation>,
) {
    let shape_name = if let Some((s, loc)) = partial.shape {
        provenance.insert((entity_id.to_string(), "physics.collider".to_string()), loc);
        s
    } else if let Some(ref cur) = existing {
        cur.shape_name().to_string()
    } else {
        issues.push(WorldValidationIssue {
            code: "MISSING_ARGUMENT".to_string(),
            message: format!(
                "`physics.collider` on '{entity_id}' requires a shape (\"box\", \"sphere\", \"capsule\", or \"mesh\")"
            ),
            location: fallback_loc,
        });
        return;
    };

    match shape_name.as_str() {
        "box" => {
            let mut ext = match existing {
                Some(PhysicsColliderShape::Box { half_extents }) => *half_extents,
                _ => fallback_half_extents,
            };
            if let Some((v, loc)) = partial.x {
                ext.x = v;
                provenance.insert(
                    (entity_id.to_string(), "physics.collider.x".to_string()),
                    loc,
                );
            }
            if let Some((v, loc)) = partial.y {
                ext.y = v;
                provenance.insert(
                    (entity_id.to_string(), "physics.collider.y".to_string()),
                    loc,
                );
            }
            if let Some((v, loc)) = partial.z {
                ext.z = v;
                provenance.insert(
                    (entity_id.to_string(), "physics.collider.z".to_string()),
                    loc,
                );
            }
            *existing = Some(PhysicsColliderShape::Box { half_extents: ext });
        }
        "sphere" => {
            let base_r = match existing {
                Some(PhysicsColliderShape::Sphere { radius }) => Some(*radius),
                _ => None,
            };
            let radius = match partial.radius {
                Some((v, loc)) => {
                    provenance.insert(
                        (entity_id.to_string(), "physics.collider.radius".to_string()),
                        loc,
                    );
                    Some(v)
                }
                None => base_r,
            };
            if let Some(r) = radius {
                *existing = Some(PhysicsColliderShape::Sphere { radius: r });
            } else {
                issues.push(WorldValidationIssue {
                    code: "MISSING_REQUIRED_FIELD".to_string(),
                    message: format!("sphere collider on '{entity_id}' requires `radius=...`"),
                    location: fallback_loc,
                });
            }
        }
        "capsule" => {
            let (base_r, base_hh) = match existing {
                Some(PhysicsColliderShape::Capsule {
                    radius,
                    half_height,
                }) => (Some(*radius), Some(*half_height)),
                _ => (None, None),
            };
            let radius = match partial.radius {
                Some((v, loc)) => {
                    provenance.insert(
                        (entity_id.to_string(), "physics.collider.radius".to_string()),
                        loc,
                    );
                    Some(v)
                }
                None => base_r,
            };
            let half_height = match partial.half_height {
                Some((v, loc)) => {
                    provenance.insert(
                        (
                            entity_id.to_string(),
                            "physics.collider.half_height".to_string(),
                        ),
                        loc,
                    );
                    Some(v)
                }
                None => base_hh,
            };
            match (radius, half_height) {
                (Some(r), Some(hh)) => {
                    *existing = Some(PhysicsColliderShape::Capsule {
                        radius: r,
                        half_height: hh,
                    });
                }
                _ => issues.push(WorldValidationIssue {
                    code: "MISSING_REQUIRED_FIELD".to_string(),
                    message: format!(
                        "capsule collider on '{entity_id}' requires `radius=...` and `half_height=...`"
                    ),
                    location: fallback_loc,
                }),
            }
        }
        "mesh" => {
            *existing = Some(PhysicsColliderShape::Mesh);
        }
        _ => {}
    }
}

fn merge_suspension(
    entity_id: &str,
    partial: PartialSuspension,
    target: &mut Option<VehicleSuspensionParams>,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
) {
    let susp = target.get_or_insert_with(VehicleSuspensionParams::default);
    let mut set_field = |opt: Option<(f64, SourceLocation)>, dst: &mut f64, path: &str| {
        if let Some((v, loc)) = opt {
            *dst = v;
            provenance.insert((entity_id.to_string(), path.to_string()), loc);
        }
    };
    set_field(
        partial.rest_length,
        &mut susp.rest_length,
        "physics.suspension.rest_length",
    );
    set_field(
        partial.max_travel,
        &mut susp.max_travel,
        "physics.suspension.max_travel",
    );
    set_field(
        partial.stiffness,
        &mut susp.stiffness,
        "physics.suspension.stiffness",
    );
    set_field(
        partial.damping,
        &mut susp.damping,
        "physics.suspension.damping",
    );
    set_field(
        partial.wheel_radius,
        &mut susp.wheel_radius,
        "physics.suspension.wheel_radius",
    );
    set_field(
        partial.wheel_width,
        &mut susp.wheel_width,
        "physics.suspension.wheel_width",
    );
    set_field(
        partial.max_steer_deg,
        &mut susp.max_steer_deg,
        "physics.suspension.max_steer_deg",
    );
    set_field(
        partial.max_drive_torque,
        &mut susp.max_drive_torque,
        "physics.suspension.max_drive_torque",
    );
    set_field(
        partial.max_brake_torque,
        &mut susp.max_brake_torque,
        "physics.suspension.max_brake_torque",
    );
}

pub(crate) fn merge_entity_physics(
    entity_id: &str,
    partial: Option<PartialPhysics>,
    is_new_entity: bool,
    entity_half_extents: DVec3,
    target: &mut Option<EntityPhysicsSpec>,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
    issues: &mut Vec<WorldValidationIssue>,
) {
    let Some(p) = partial else {
        return;
    };
    let block_loc = p.block_loc.clone();

    if is_new_entity && p.body_kind.is_none() {
        issues.push(WorldValidationIssue {
            code: "MISSING_REQUIRED_FIELD".to_string(),
            message: format!(
                "entity '{entity_id}' physics block requires `body \"static\" | \"dynamic\" | \"kinematic\"`"
            ),
            location: block_loc.clone(),
        });
        return;
    }

    let spec = target.get_or_insert_with(EntityPhysicsSpec::default);

    if let Some((kind, loc)) = p.body_kind {
        spec.body_kind = kind;
        provenance.insert((entity_id.to_string(), "physics.body".to_string()), loc);
    }
    if let Some(col) = p.collider {
        merge_collider(
            entity_id,
            col,
            &mut spec.collider,
            entity_half_extents,
            provenance,
            issues,
            block_loc.clone(),
        );
    }
    if let Some((v, loc)) = p.mass {
        spec.mass = Some(v);
        provenance.insert((entity_id.to_string(), "physics.mass".to_string()), loc);
    }
    if let Some((v, loc)) = p.restitution {
        spec.restitution = v;
        provenance.insert(
            (entity_id.to_string(), "physics.restitution".to_string()),
            loc,
        );
    }
    if let Some((v, loc)) = p.friction {
        spec.friction = v;
        provenance.insert((entity_id.to_string(), "physics.friction".to_string()), loc);
    }
    if let Some((v, loc)) = p.linear_damping {
        spec.linear_damping = v;
        provenance.insert(
            (entity_id.to_string(), "physics.linear_damping".to_string()),
            loc,
        );
    }
    if let Some((v, loc)) = p.angular_damping {
        spec.angular_damping = v;
        provenance.insert(
            (entity_id.to_string(), "physics.angular_damping".to_string()),
            loc,
        );
    }
    if let Some((b, loc)) = p.lock_rotation {
        spec.lock_rotation = b;
        provenance.insert(
            (entity_id.to_string(), "physics.lock_rotation".to_string()),
            loc,
        );
    }
    if let Some((v, loc)) = p.collision_group {
        spec.collision_group = v;
        provenance.insert(
            (entity_id.to_string(), "physics.collision_group".to_string()),
            loc,
        );
    }
    if let Some((v, loc)) = p.collision_mask {
        spec.collision_mask = v;
        provenance.insert(
            (entity_id.to_string(), "physics.collision_mask".to_string()),
            loc,
        );
    }
    if p.lin_vel_x.is_some() || p.lin_vel_y.is_some() || p.lin_vel_z.is_some() {
        let mut lv = spec.initial_linear_velocity.unwrap_or(DVec3::ZERO);
        if let Some((v, loc)) = p.lin_vel_x {
            lv.x = v;
            provenance.insert(
                (
                    entity_id.to_string(),
                    "physics.linear_velocity.x".to_string(),
                ),
                loc,
            );
        }
        if let Some((v, loc)) = p.lin_vel_y {
            lv.y = v;
            provenance.insert(
                (
                    entity_id.to_string(),
                    "physics.linear_velocity.y".to_string(),
                ),
                loc,
            );
        }
        if let Some((v, loc)) = p.lin_vel_z {
            lv.z = v;
            provenance.insert(
                (
                    entity_id.to_string(),
                    "physics.linear_velocity.z".to_string(),
                ),
                loc,
            );
        }
        spec.initial_linear_velocity = Some(lv);
    }
    if p.ang_vel_x.is_some() || p.ang_vel_y.is_some() || p.ang_vel_z.is_some() {
        let mut av = spec.initial_angular_velocity.unwrap_or(DVec3::ZERO);
        if let Some((v, loc)) = p.ang_vel_x {
            av.x = v;
            provenance.insert(
                (
                    entity_id.to_string(),
                    "physics.angular_velocity.x".to_string(),
                ),
                loc,
            );
        }
        if let Some((v, loc)) = p.ang_vel_y {
            av.y = v;
            provenance.insert(
                (
                    entity_id.to_string(),
                    "physics.angular_velocity.y".to_string(),
                ),
                loc,
            );
        }
        if let Some((v, loc)) = p.ang_vel_z {
            av.z = v;
            provenance.insert(
                (
                    entity_id.to_string(),
                    "physics.angular_velocity.z".to_string(),
                ),
                loc,
            );
        }
        spec.initial_angular_velocity = Some(av);
    }
    if let Some(susp) = p.suspension {
        merge_suspension(entity_id, susp, &mut spec.suspension, provenance);
    }

    if let Err(err) = spec.validate(entity_id) {
        issues.push(WorldValidationIssue {
            code: "INVALID_PHYSICS_PARAMS".to_string(),
            message: err.message,
            location: block_loc,
        });
    }
}

/// Parse an optional world-level `physics { ... }` block in `.vworld` or `.vlayer`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn parse_world_physics_block(
    node: &KdlNode,
    file: &Path,
    layer: &str,
    line_index: &LineIndex,
    hash: &str,
    world_physics: &mut Option<PhysicsConfig>,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
    issues: &mut Vec<WorldValidationIssue>,
) {
    let (bs, be) = node_span_bounds(node);
    let block_loc = line_index.make_location(file, layer, "physics", bs, be, hash);
    let Some(children) = node.children() else {
        issues.push(WorldValidationIssue {
            code: "INVALID_PHYSICS_BLOCK".to_string(),
            message: "`physics` node requires a child block `{ ... }`".to_string(),
            location: Some(block_loc),
        });
        return;
    };

    let cfg = world_physics.get_or_insert_with(PhysicsConfig::default);

    for child in children.nodes() {
        let name = child.name().value();
        let (ns, ne) = node_span_bounds(child);
        match name {
            "enabled" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc =
                        line_index.make_location(file, layer, "physics.enabled", es, ee, hash);
                    match entry_as_bool(arg) {
                        Some(b) => {
                            cfg.enabled = b;
                            provenance.insert(
                                (WORLD_GLOBAL_KEY.to_string(), "physics.enabled".to_string()),
                                loc,
                            );
                        }
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`physics.enabled` must be a boolean (`#true` or `#false`)"
                                .to_string(),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "backend" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc =
                        line_index.make_location(file, layer, "physics.backend", es, ee, hash);
                    match entry_as_str(arg) {
                        Some("disabled") => {
                            cfg.backend = PhysicsBackendKind::Disabled;
                            provenance.insert(
                                (WORLD_GLOBAL_KEY.to_string(), "physics.backend".to_string()),
                                loc,
                            );
                        }
                        Some("jolt") => {
                            cfg.backend = PhysicsBackendKind::Jolt;
                            provenance.insert(
                                (WORLD_GLOBAL_KEY.to_string(), "physics.backend".to_string()),
                                loc,
                            );
                        }
                        _ => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`physics.backend` must be \"disabled\" or \"jolt\""
                                .to_string(),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "fixed_dt_hz" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc =
                        line_index.make_location(file, layer, "physics.fixed_dt_hz", es, ee, hash);
                    match entry_as_u32(arg).filter(|&v| (1..=1000).contains(&v)) {
                        Some(v) => {
                            cfg.fixed_dt_hz = v;
                            provenance.insert(
                                (
                                    WORLD_GLOBAL_KEY.to_string(),
                                    "physics.fixed_dt_hz".to_string(),
                                ),
                                loc,
                            );
                        }
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`physics.fixed_dt_hz` must be an integer in 1..=1000"
                                .to_string(),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "substeps" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc =
                        line_index.make_location(file, layer, "physics.substeps", es, ee, hash);
                    match entry_as_u32(arg).filter(|&v| (1..=32).contains(&v)) {
                        Some(v) => {
                            cfg.substeps = v;
                            provenance.insert(
                                (WORLD_GLOBAL_KEY.to_string(), "physics.substeps".to_string()),
                                loc,
                            );
                        }
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`physics.substeps` must be an integer in 1..=32".to_string(),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "large_world_mode" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    let loc = line_index.make_location(
                        file,
                        layer,
                        "physics.large_world_mode",
                        es,
                        ee,
                        hash,
                    );
                    match entry_as_str(arg) {
                        Some("auto") => {
                            cfg.large_world_mode = PhysicsWorldSpaceMode::Auto;
                            provenance.insert(
                                (
                                    WORLD_GLOBAL_KEY.to_string(),
                                    "physics.large_world_mode".to_string(),
                                ),
                                loc,
                            );
                        }
                        Some("world_f64") => {
                            cfg.large_world_mode = PhysicsWorldSpaceMode::WorldF64;
                            provenance.insert(
                                (
                                    WORLD_GLOBAL_KEY.to_string(),
                                    "physics.large_world_mode".to_string(),
                                ),
                                loc,
                            );
                        }
                        Some("local_origin") => {
                            cfg.large_world_mode = PhysicsWorldSpaceMode::LocalOrigin;
                            provenance.insert(
                                (
                                    WORLD_GLOBAL_KEY.to_string(),
                                    "physics.large_world_mode".to_string(),
                                ),
                                loc,
                            );
                        }
                        _ => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`physics.large_world_mode` must be \"auto\", \"world_f64\", or \"local_origin\"".to_string(),
                            location: Some(loc),
                        }),
                    }
                }
            }
            "gravity" => {
                let mut saw_any = false;
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some(axis @ ("x" | "y" | "z")) => {
                            let fp = format!("physics.gravity.{axis}");
                            let loc = line_index.make_location(file, layer, &fp, es, ee, hash);
                            match entry_as_f64(entry) {
                                Some(v) => {
                                    let idx = match axis {
                                        "x" => 0,
                                        "y" => 1,
                                        _ => 2,
                                    };
                                    cfg.gravity[idx] = v;
                                    provenance.insert((WORLD_GLOBAL_KEY.to_string(), fp), loc);
                                    saw_any = true;
                                }
                                None => issues.push(WorldValidationIssue {
                                    code: "FIELD_TYPE_ERROR".to_string(),
                                    message: format!("`{fp}` must be a finite number"),
                                    location: Some(loc),
                                }),
                            }
                        }
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `physics.gravity` (expected x, y, z)",
                                other
                            ),
                            location: Some(line_index.make_location(
                                file,
                                layer,
                                "physics.gravity",
                                es,
                                ee,
                                hash,
                            )),
                        }),
                    }
                }
                if saw_any {
                    provenance.insert(
                        (WORLD_GLOBAL_KEY.to_string(), "physics.gravity".to_string()),
                        line_index.make_location(file, layer, "physics.gravity", ns, ne, hash),
                    );
                }
            }
            other => issues.push(WorldValidationIssue {
                code: "UNKNOWN_NODE".to_string(),
                message: format!("unknown node `{other}` inside world `physics` block"),
                location: Some(line_index.make_location(
                    file,
                    layer,
                    &format!("physics.{other}"),
                    ns,
                    ne,
                    hash,
                )),
            }),
        }
    }

    if let Err(err) = cfg.validate() {
        issues.push(WorldValidationIssue {
            code: "INVALID_PHYSICS_PARAMS".to_string(),
            message: err.message,
            location: Some(block_loc),
        });
    }
}

/// Extract a JSON value for any entity `rotation.*` or `physics.*` field path.
pub(crate) fn entity_rotation_or_physics_field_json(
    rotation: [f64; 4],
    rotation_euler_deg: Option<[f64; 3]>,
    physics: Option<&EntityPhysicsSpec>,
    field_path: &str,
) -> Option<serde_json::Value> {
    match field_path {
        "rotation" => Some(serde_json::json!({
            "qx": rotation[0],
            "qy": rotation[1],
            "qz": rotation[2],
            "qw": rotation[3],
        })),
        "rotation.qx" => Some(serde_json::json!(rotation[0])),
        "rotation.qy" => Some(serde_json::json!(rotation[1])),
        "rotation.qz" => Some(serde_json::json!(rotation[2])),
        "rotation.qw" => Some(serde_json::json!(rotation[3])),
        "rotation.pitch" => rotation_euler_deg.map(|e| serde_json::json!(e[0])),
        "rotation.yaw" => rotation_euler_deg.map(|e| serde_json::json!(e[1])),
        "rotation.roll" => rotation_euler_deg.map(|e| serde_json::json!(e[2])),
        _ => {
            let p = physics?;
            match field_path {
                "physics.body" => Some(serde_json::json!(p.body_kind)),
                "physics.collider" => p.collider.as_ref().map(|c| serde_json::json!(c)),
                "physics.collider.x" => match p.collider {
                    Some(PhysicsColliderShape::Box { half_extents }) => {
                        Some(serde_json::json!(half_extents.x))
                    }
                    _ => None,
                },
                "physics.collider.y" => match p.collider {
                    Some(PhysicsColliderShape::Box { half_extents }) => {
                        Some(serde_json::json!(half_extents.y))
                    }
                    _ => None,
                },
                "physics.collider.z" => match p.collider {
                    Some(PhysicsColliderShape::Box { half_extents }) => {
                        Some(serde_json::json!(half_extents.z))
                    }
                    _ => None,
                },
                "physics.collider.radius" => match p.collider {
                    Some(PhysicsColliderShape::Sphere { radius })
                    | Some(PhysicsColliderShape::Capsule { radius, .. }) => {
                        Some(serde_json::json!(radius))
                    }
                    _ => None,
                },
                "physics.collider.half_height" => match p.collider {
                    Some(PhysicsColliderShape::Capsule { half_height, .. }) => {
                        Some(serde_json::json!(half_height))
                    }
                    _ => None,
                },
                "physics.mass" => p.mass.map(|v| serde_json::json!(v)),
                "physics.restitution" => Some(serde_json::json!(p.restitution)),
                "physics.friction" => Some(serde_json::json!(p.friction)),
                "physics.linear_damping" => Some(serde_json::json!(p.linear_damping)),
                "physics.angular_damping" => Some(serde_json::json!(p.angular_damping)),
                "physics.lock_rotation" => Some(serde_json::json!(p.lock_rotation)),
                "physics.collision_group" => Some(serde_json::json!(p.collision_group)),
                "physics.collision_mask" => Some(serde_json::json!(p.collision_mask)),
                "physics.linear_velocity.x" => {
                    p.initial_linear_velocity.map(|v| serde_json::json!(v.x))
                }
                "physics.linear_velocity.y" => {
                    p.initial_linear_velocity.map(|v| serde_json::json!(v.y))
                }
                "physics.linear_velocity.z" => {
                    p.initial_linear_velocity.map(|v| serde_json::json!(v.z))
                }
                "physics.angular_velocity.x" => {
                    p.initial_angular_velocity.map(|v| serde_json::json!(v.x))
                }
                "physics.angular_velocity.y" => {
                    p.initial_angular_velocity.map(|v| serde_json::json!(v.y))
                }
                "physics.angular_velocity.z" => {
                    p.initial_angular_velocity.map(|v| serde_json::json!(v.z))
                }
                "physics.suspension.rest_length" => p
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.rest_length)),
                "physics.suspension.max_travel" => p
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.max_travel)),
                "physics.suspension.stiffness" => p
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.stiffness)),
                "physics.suspension.damping" => {
                    p.suspension.as_ref().map(|s| serde_json::json!(s.damping))
                }
                "physics.suspension.wheel_radius" => p
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.wheel_radius)),
                "physics.suspension.wheel_width" => p
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.wheel_width)),
                "physics.suspension.max_steer_deg" => p
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.max_steer_deg)),
                "physics.suspension.max_drive_torque" => p
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.max_drive_torque)),
                "physics.suspension.max_brake_torque" => p
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.max_brake_torque)),
                _ => None,
            }
        }
    }
}
