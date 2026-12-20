//! KDL v2 parser and validator for `.vworld` and `.vlayer` files with exact byte/line/column
//! provenance spans and non-destructive Layer/Override/Remove composition.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use kdl::{KdlDocument, KdlEntry, KdlNode, KdlValue};
use sha2::{Digest, Sha256};
use vectis_math::{Aabb64, ChunkCoord, DVec3, Quat, DEFAULT_CHUNK_SIZE_METERS};
use vectis_protocol::{
    is_identity_rotation, EntityInitialParams, EntityPhysicsSpec, ErrorCode, LocalLightSpec,
    PhysicsConfig, ProtocolError, SourceLocation, WorldValidateReport, WorldValidationIssue,
};

use crate::assets::{
    classify_world_asset, home_chunk_for_aabb, transform_local_bounds_to_world_rotated,
    WorldAssetKind, UNIT_BOX_LOCAL_BOUNDS,
};
use crate::gltf_import::{GltfImportSettings, ImportedGltfAsset, ParsedGltfFile};
use crate::kdl_lights::{apply_light_override, build_new_light, parse_light_body};
use crate::kdl_physics::{
    apply_rotation_override, apply_rotation_to_new_entity, entity_rotation_or_physics_field_json,
    merge_entity_physics, parse_entity_physics_block, parse_rotation_node,
    parse_world_physics_block, PartialPhysics, PartialRotation,
};

pub const WORLD_SCHEMA_VERSION: u32 = 1;
pub const WORLD_GLOBAL_KEY: &str = "__world__";

/// Line start byte-offset table for fast `(byte_start, byte_end) -> (line, col)` mapping.
pub struct LineIndex {
    line_starts: Vec<usize>,
    /// Extra UTF-8 bytes to discount when converting bytes to scalar columns.
    continuation_bytes: Vec<usize>,
    len: usize,
}

impl LineIndex {
    pub fn new(text: &str) -> Self {
        let mut line_starts = vec![0usize];
        let mut continuation_bytes = Vec::new();
        for (idx, ch) in text.char_indices() {
            let next = idx + ch.len_utf8();
            if !ch.is_ascii() {
                continuation_bytes.extend(idx + 1..next);
            }
            // KDL v2 treats a CRLF pair as a single newline.
            match ch {
                '\r' if text.as_bytes().get(next) == Some(&b'\n') => {}
                '\r' | '\n' | '\u{85}' | '\u{b}' | '\u{c}' | '\u{2028}' | '\u{2029}' => {
                    line_starts.push(next);
                }
                _ => {}
            }
        }
        Self {
            line_starts,
            continuation_bytes,
            len: text.len(),
        }
    }

    pub fn line_col(&self, offset: usize) -> (usize, usize) {
        let clamped = offset.min(self.len);
        let line_idx = match self.line_starts.binary_search(&clamped) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let start = self.line_starts[line_idx];
        let extra = self.continuation_bytes.partition_point(|&i| i <= clamped)
            - self.continuation_bytes.partition_point(|&i| i < start);
        let col = clamped - start - extra;
        (line_idx + 1, col + 1)
    }

    pub fn make_location(
        &self,
        file: &Path,
        layer: &str,
        field_path: &str,
        byte_start: usize,
        byte_end: usize,
        source_sha256: &str,
    ) -> SourceLocation {
        let (start_line, start_col) = self.line_col(byte_start);
        let (end_line, end_col) = self.line_col(byte_end);
        SourceLocation {
            file: file.to_path_buf(),
            layer: layer.to_string(),
            field_path: field_path.to_string(),
            byte_start,
            byte_end,
            start_line,
            start_col,
            end_line,
            end_col,
            source_sha256: source_sha256.to_string(),
        }
    }
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Canonical merged entity resolved across the layer stack.
#[derive(Debug, Clone, PartialEq)]
pub struct MergedEntity {
    pub entity_id: String,
    pub asset: String,
    pub position: DVec3,
    pub rotation: [f64; 4],
    pub rotation_euler_deg: Option<[f64; 3]>,
    pub half_extents: DVec3,
    pub color: [f32; 3],
    pub physics: Option<EntityPhysicsSpec>,
    pub home_chunk: ChunkCoord,
    pub intersected_chunks: Vec<ChunkCoord>,
    pub aabb: Aabb64,
}

impl MergedEntity {
    pub fn to_initial_params(&self) -> EntityInitialParams {
        EntityInitialParams {
            position: self.position,
            rotation: self.rotation,
            half_extents: self.half_extents,
            physics: self.physics.clone(),
        }
    }

    pub fn field_value_json(&self, field_path: &str) -> Option<serde_json::Value> {
        match field_path {
            "asset" => Some(serde_json::json!(self.asset)),
            "position" => Some(serde_json::json!({
                "x": self.position.x,
                "y": self.position.y,
                "z": self.position.z
            })),
            "position.x" => Some(serde_json::json!(self.position.x)),
            "position.y" => Some(serde_json::json!(self.position.y)),
            "position.z" => Some(serde_json::json!(self.position.z)),
            "half_extents" => Some(serde_json::json!({
                "x": self.half_extents.x,
                "y": self.half_extents.y,
                "z": self.half_extents.z
            })),
            "half_extents.x" => Some(serde_json::json!(self.half_extents.x)),
            "half_extents.y" => Some(serde_json::json!(self.half_extents.y)),
            "half_extents.z" => Some(serde_json::json!(self.half_extents.z)),
            "color" => Some(serde_json::json!({
                "r": self.color[0],
                "g": self.color[1],
                "b": self.color[2]
            })),
            "color.r" => Some(serde_json::json!(self.color[0])),
            "color.g" => Some(serde_json::json!(self.color[1])),
            "color.b" => Some(serde_json::json!(self.color[2])),
            other => entity_rotation_or_physics_field_json(
                self.rotation,
                self.rotation_euler_deg,
                self.physics.as_ref(),
                other,
            ),
        }
    }

    pub fn all_field_paths() -> &'static [&'static str] {
        &[
            "asset",
            "position.x",
            "position.y",
            "position.z",
            "half_extents.x",
            "half_extents.y",
            "half_extents.z",
            "color.r",
            "color.g",
            "color.b",
            "rotation",
            "rotation.qx",
            "rotation.qy",
            "rotation.qz",
            "rotation.qw",
            "rotation.pitch",
            "rotation.yaw",
            "rotation.roll",
            "physics.body",
            "physics.collider",
            "physics.collider.x",
            "physics.collider.y",
            "physics.collider.z",
            "physics.collider.radius",
            "physics.collider.half_height",
            "physics.mass",
            "physics.restitution",
            "physics.friction",
            "physics.linear_damping",
            "physics.angular_damping",
            "physics.lock_rotation",
            "physics.collision_group",
            "physics.collision_mask",
            "physics.linear_velocity.x",
            "physics.linear_velocity.y",
            "physics.linear_velocity.z",
            "physics.angular_velocity.x",
            "physics.angular_velocity.y",
            "physics.angular_velocity.z",
            "physics.suspension.rest_length",
            "physics.suspension.max_travel",
            "physics.suspension.stiffness",
            "physics.suspension.damping",
            "physics.suspension.wheel_radius",
            "physics.suspension.wheel_width",
            "physics.suspension.max_steer_deg",
            "physics.suspension.max_drive_torque",
            "physics.suspension.max_brake_torque",
        ]
    }
}

/// Global world settings resolved across `.vworld` defaults and `.vlayer` overrides.
#[derive(Debug, Clone, PartialEq)]
pub struct MergedWorldGlobals {
    pub schema_version: u32,
    pub chunk_size: f64,
    pub units: String,
    pub sun_angle_deg: [f64; 2], // [azimuth, elevation]
    pub sun_angular_radius_deg: Option<f64>,
    pub physics: Option<PhysicsConfig>,
}

impl MergedWorldGlobals {
    pub fn field_value_json(&self, field_path: &str) -> Option<serde_json::Value> {
        match field_path {
            "chunk_size" => Some(serde_json::json!(self.chunk_size)),
            "units" => Some(serde_json::json!(self.units)),
            "lighting.sun_angle" => Some(serde_json::json!({
                "azimuth": self.sun_angle_deg[0],
                "elevation": self.sun_angle_deg[1]
            })),
            "lighting.sun_angle.azimuth" => Some(serde_json::json!(self.sun_angle_deg[0])),
            "lighting.sun_angle.elevation" => Some(serde_json::json!(self.sun_angle_deg[1])),
            "lighting.sun_angular_radius_deg" => {
                self.sun_angular_radius_deg.map(|v| serde_json::json!(v))
            }
            "physics.enabled" => self.physics.as_ref().map(|p| serde_json::json!(p.enabled)),
            "physics.backend" => self.physics.as_ref().map(|p| serde_json::json!(p.backend)),
            "physics.fixed_dt_hz" => self
                .physics
                .as_ref()
                .map(|p| serde_json::json!(p.fixed_dt_hz)),
            "physics.substeps" => self.physics.as_ref().map(|p| serde_json::json!(p.substeps)),
            "physics.large_world_mode" => self
                .physics
                .as_ref()
                .map(|p| serde_json::json!(p.large_world_mode)),
            "physics.gravity" => self.physics.as_ref().map(|p| {
                serde_json::json!({
                    "x": p.gravity[0],
                    "y": p.gravity[1],
                    "z": p.gravity[2]
                })
            }),
            "physics.gravity.x" => self
                .physics
                .as_ref()
                .map(|p| serde_json::json!(p.gravity[0])),
            "physics.gravity.y" => self
                .physics
                .as_ref()
                .map(|p| serde_json::json!(p.gravity[1])),
            "physics.gravity.z" => self
                .physics
                .as_ref()
                .map(|p| serde_json::json!(p.gravity[2])),
            _ => None,
        }
    }

    pub fn all_field_paths() -> &'static [&'static str] {
        &[
            "chunk_size",
            "units",
            "lighting.sun_angle",
            "lighting.sun_angle.azimuth",
            "lighting.sun_angle.elevation",
            "lighting.sun_angular_radius_deg",
            "physics.enabled",
            "physics.backend",
            "physics.fixed_dt_hz",
            "physics.substeps",
            "physics.large_world_mode",
            "physics.gravity",
            "physics.gravity.x",
            "physics.gravity.y",
            "physics.gravity.z",
        ]
    }
}

/// Source dependency entry captured during parsing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFileDigest {
    pub layer_name: String,
    pub path: PathBuf,
    pub sha256: String,
}

/// Fully validated and merged KDL world with field-level provenance index.
#[derive(Debug, Clone)]
pub struct MergedWorld {
    pub world_file: PathBuf,
    pub globals: MergedWorldGlobals,
    pub layer_order: Vec<String>,
    pub source_files: Vec<SourceFileDigest>,
    pub entities: BTreeMap<String, MergedEntity>,
    /// Effective local lights keyed by `light_id` (disjoint from `entities`).
    pub lights: BTreeMap<String, LocalLightSpec>,
    /// Keyed by `(entity_or_light_or_world_global_key, field_path)` -> final effective `SourceLocation`.
    pub provenance: BTreeMap<(String, String), SourceLocation>,
}

impl MergedWorld {
    pub fn all_chunks(&self) -> Vec<ChunkCoord> {
        let mut set = BTreeSet::new();
        for e in self.entities.values() {
            set.insert(e.home_chunk);
            for c in &e.intersected_chunks {
                set.insert(*c);
            }
        }
        set.into_iter().collect()
    }

    /// Recompute every entity's world AABB, primary `home_chunk`, and `intersected_chunks`
    /// from its effective asset local bounds.
    pub fn apply_asset_local_bounds(&mut self, local_bounds_by_asset: &BTreeMap<String, Aabb64>) {
        let chunk_size = self.globals.chunk_size;
        for entity in self.entities.values_mut() {
            if let Some(&local_bounds) = local_bounds_by_asset.get(&entity.asset) {
                let rot_quat = if is_identity_rotation(&entity.rotation) {
                    Quat::IDENTITY
                } else {
                    Quat::from_xyzw(entity.rotation).normalize()
                };
                entity.aabb = transform_local_bounds_to_world_rotated(
                    local_bounds,
                    entity.position,
                    entity.half_extents,
                    rot_quat,
                );
                entity.home_chunk = home_chunk_for_aabb(&entity.aabb, chunk_size);
                entity.intersected_chunks = entity.aabb.intersected_chunks(chunk_size);
            }
        }
    }
}

#[derive(Debug, Clone)]
struct LayerRef {
    name: String,
    path: PathBuf,
    location: SourceLocation,
}

#[derive(Debug, Clone)]
struct PartialEntity {
    asset: Option<(String, SourceLocation)>,
    pos_x: Option<(f64, SourceLocation)>,
    pos_y: Option<(f64, SourceLocation)>,
    pos_z: Option<(f64, SourceLocation)>,
    ext_x: Option<(f64, SourceLocation)>,
    ext_y: Option<(f64, SourceLocation)>,
    ext_z: Option<(f64, SourceLocation)>,
    col_r: Option<(f32, SourceLocation)>,
    col_g: Option<(f32, SourceLocation)>,
    col_b: Option<(f32, SourceLocation)>,
    rotation: Option<PartialRotation>,
    physics: Option<PartialPhysics>,
}

impl PartialEntity {
    fn empty() -> Self {
        Self {
            asset: None,
            pos_x: None,
            pos_y: None,
            pos_z: None,
            ext_x: None,
            ext_y: None,
            ext_z: None,
            col_r: None,
            col_g: None,
            col_b: None,
            rotation: None,
            physics: None,
        }
    }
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

fn parse_kdl_file(
    file: &Path,
    layer_name: &str,
    issues: &mut Vec<WorldValidationIssue>,
) -> Option<(KdlDocument, LineIndex, String)> {
    let text = match fs::read_to_string(file) {
        Ok(s) => s,
        Err(e) => {
            issues.push(WorldValidationIssue {
                code: "FILE_READ_ERROR".to_string(),
                message: format!("failed to read {}: {e}", file.display()),
                location: None,
            });
            return None;
        }
    };
    let hash = sha256_hex(text.as_bytes());
    let line_index = LineIndex::new(&text);

    match KdlDocument::parse(&text) {
        Ok(doc) => Some((doc, line_index, hash)),
        Err(e) => {
            if e.diagnostics.is_empty() {
                issues.push(WorldValidationIssue {
                    code: "KDL_SYNTAX_ERROR".to_string(),
                    message: format!("failed to parse KDL file {}: {e}", file.display()),
                    location: None,
                });
            }
            for diagnostic in e.diagnostics {
                let start = diagnostic.span.offset();
                let end = start + diagnostic.span.len();
                issues.push(WorldValidationIssue {
                    code: "KDL_SYNTAX_ERROR".to_string(),
                    message: format!("failed to parse KDL file {}: {diagnostic}", file.display()),
                    location: Some(
                        line_index.make_location(file, layer_name, "<syntax>", start, end, &hash),
                    ),
                });
            }
            None
        }
    }
}

struct ParseFileCtx<'a> {
    file: &'a Path,
    layer: &'a str,
    line_index: &'a LineIndex,
    hash: &'a str,
}

fn parse_lighting_block(
    node: &KdlNode,
    ctx: &ParseFileCtx<'_>,
    sun_angle: &mut [f64; 2],
    sun_angular_radius_deg: &mut Option<f64>,
    provenance: &mut BTreeMap<(String, String), SourceLocation>,
    issues: &mut Vec<WorldValidationIssue>,
) {
    let (file, layer, line_index, hash) = (ctx.file, ctx.layer, ctx.line_index, ctx.hash);
    let Some(children) = node.children() else {
        let (s, e) = node_span_bounds(node);
        issues.push(WorldValidationIssue {
            code: "INVALID_LIGHTING_BLOCK".to_string(),
            message: "`lighting` node requires a child block `{ sun_angle ... }`".to_string(),
            location: Some(line_index.make_location(file, layer, "lighting", s, e, hash)),
        });
        return;
    };

    for child in children.nodes() {
        let name = child.name().value();
        let (ns, ne) = node_span_bounds(child);
        if name == "sun_angle" {
            let mut saw_any = false;
            for entry in child.entries() {
                let (es, ee) = entry_span_bounds(entry);
                match entry.name().map(|id| id.value()) {
                    Some("azimuth") => {
                        if let Some(v) = entry_as_f64(entry) {
                            sun_angle[0] = v;
                            provenance.insert(
                                (
                                    WORLD_GLOBAL_KEY.to_string(),
                                    "lighting.sun_angle.azimuth".to_string(),
                                ),
                                line_index.make_location(
                                    file,
                                    layer,
                                    "lighting.sun_angle.azimuth",
                                    es,
                                    ee,
                                    hash,
                                ),
                            );
                            saw_any = true;
                        } else {
                            issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: "`lighting.sun_angle.azimuth` must be a finite number"
                                    .to_string(),
                                location: Some(line_index.make_location(
                                    file,
                                    layer,
                                    "lighting.sun_angle.azimuth",
                                    es,
                                    ee,
                                    hash,
                                )),
                            });
                        }
                    }
                    Some("elevation") => {
                        if let Some(v) = entry_as_f64(entry) {
                            sun_angle[1] = v;
                            provenance.insert(
                                (
                                    WORLD_GLOBAL_KEY.to_string(),
                                    "lighting.sun_angle.elevation".to_string(),
                                ),
                                line_index.make_location(
                                    file,
                                    layer,
                                    "lighting.sun_angle.elevation",
                                    es,
                                    ee,
                                    hash,
                                ),
                            );
                            saw_any = true;
                        } else {
                            issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: "`lighting.sun_angle.elevation` must be a finite number"
                                    .to_string(),
                                location: Some(line_index.make_location(
                                    file,
                                    layer,
                                    "lighting.sun_angle.elevation",
                                    es,
                                    ee,
                                    hash,
                                )),
                            });
                        }
                    }
                    other => {
                        issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `lighting.sun_angle` (expected `azimuth` / `elevation`)",
                                other
                            ),
                            location: Some(line_index.make_location(
                                file,
                                layer,
                                "lighting.sun_angle",
                                es,
                                ee,
                                hash,
                            )),
                        });
                    }
                }
            }
            if saw_any {
                provenance.insert(
                    (
                        WORLD_GLOBAL_KEY.to_string(),
                        "lighting.sun_angle".to_string(),
                    ),
                    line_index.make_location(file, layer, "lighting.sun_angle", ns, ne, hash),
                );
            }
        } else if name == "sun_angular_radius_deg" {
            if let Some(entry) = child.entries().first().filter(|e| e.name().is_none()) {
                let (es, ee) = entry_span_bounds(entry);
                let loc = line_index.make_location(
                    file,
                    layer,
                    "lighting.sun_angular_radius_deg",
                    es,
                    ee,
                    hash,
                );
                match entry_as_f64(entry).filter(|&v| v > 0.0 && v <= 45.0) {
                    Some(v) => {
                        *sun_angular_radius_deg = Some(v);
                        provenance.insert(
                            (
                                WORLD_GLOBAL_KEY.to_string(),
                                "lighting.sun_angular_radius_deg".to_string(),
                            ),
                            loc,
                        );
                    }
                    None => issues.push(WorldValidationIssue {
                        code: "FIELD_TYPE_ERROR".to_string(),
                        message:
                            "`lighting.sun_angular_radius_deg` must be a finite number in (0.0, 45.0]"
                                .to_string(),
                        location: Some(loc),
                    }),
                }
            } else {
                issues.push(WorldValidationIssue {
                    code: "MISSING_ARGUMENT".to_string(),
                    message:
                        "`lighting.sun_angular_radius_deg` requires a positive numeric angle in degrees"
                            .to_string(),
                    location: Some(line_index.make_location(
                        file,
                        layer,
                        "lighting.sun_angular_radius_deg",
                        ns,
                        ne,
                        hash,
                    )),
                });
            }
        } else {
            issues.push(WorldValidationIssue {
                code: "UNKNOWN_NODE".to_string(),
                message: format!("unknown node `{name}` inside `lighting` block"),
                location: Some(line_index.make_location(
                    file,
                    layer,
                    &format!("lighting.{name}"),
                    ns,
                    ne,
                    hash,
                )),
            });
        }
    }
}

fn parse_entity_body(
    node: &KdlNode,
    entity_id: &str,
    file: &Path,
    layer: &str,
    line_index: &LineIndex,
    hash: &str,
    issues: &mut Vec<WorldValidationIssue>,
) -> PartialEntity {
    let mut partial = PartialEntity::empty();
    let Some(children) = node.children() else {
        let (s, e) = node_span_bounds(node);
        issues.push(WorldValidationIssue {
            code: "MISSING_BODY".to_string(),
            message: format!("entity/override '{entity_id}' requires a child block `{{ ... }}`"),
            location: Some(line_index.make_location(file, layer, entity_id, s, e, hash)),
        });
        return partial;
    };

    for child in children.nodes() {
        let name = child.name().value();
        let (ns, ne) = node_span_bounds(child);
        match name {
            "asset" => {
                if let Some(arg) = child.entries().first().filter(|e| e.name().is_none()) {
                    let (es, ee) = entry_span_bounds(arg);
                    if let Some(s) = entry_as_str(arg) {
                        partial.asset = Some((
                            s.to_string(),
                            line_index.make_location(file, layer, "asset", es, ee, hash),
                        ));
                    } else {
                        issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: format!("`asset` on '{entity_id}' must be a string"),
                            location: Some(
                                line_index.make_location(file, layer, "asset", es, ee, hash),
                            ),
                        });
                    }
                } else {
                    issues.push(WorldValidationIssue {
                        code: "MISSING_ARGUMENT".to_string(),
                        message: format!("`asset` on '{entity_id}' requires a string path"),
                        location: Some(
                            line_index.make_location(file, layer, "asset", ns, ne, hash),
                        ),
                    });
                }
            }
            "position" => {
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some("x") => match entry_as_f64(entry) {
                            Some(v) => {
                                partial.pos_x = Some((
                                    v,
                                    line_index.make_location(file, layer, "position.x", es, ee, hash),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!("`position.x` on '{entity_id}' must be a finite number"),
                                location: Some(line_index.make_location(
                                    file,
                                    layer,
                                    "position.x",
                                    es,
                                    ee,
                                    hash,
                                )),
                            }),
                        },
                        Some("y") => match entry_as_f64(entry) {
                            Some(v) => {
                                partial.pos_y = Some((
                                    v,
                                    line_index.make_location(file, layer, "position.y", es, ee, hash),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!("`position.y` on '{entity_id}' must be a finite number"),
                                location: Some(line_index.make_location(
                                    file,
                                    layer,
                                    "position.y",
                                    es,
                                    ee,
                                    hash,
                                )),
                            }),
                        },
                        Some("z") => match entry_as_f64(entry) {
                            Some(v) => {
                                partial.pos_z = Some((
                                    v,
                                    line_index.make_location(file, layer, "position.z", es, ee, hash),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!("`position.z` on '{entity_id}' must be a finite number"),
                                location: Some(line_index.make_location(
                                    file,
                                    layer,
                                    "position.z",
                                    es,
                                    ee,
                                    hash,
                                )),
                            }),
                        },
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `position` on '{entity_id}' (expected x, y, z)",
                                other
                            ),
                            location: Some(line_index.make_location(
                                file,
                                layer,
                                "position",
                                es,
                                ee,
                                hash,
                            )),
                        }),
                    }
                }
            }
            "half_extents" => {
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some("x") => match entry_as_f64(entry).filter(|&v| v > 0.0) {
                            Some(v) => {
                                partial.ext_x = Some((
                                    v,
                                    line_index.make_location(
                                        file,
                                        layer,
                                        "half_extents.x",
                                        es,
                                        ee,
                                        hash,
                                    ),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!(
                                    "`half_extents.x` on '{entity_id}' must be a positive finite number"
                                ),
                                location: Some(line_index.make_location(
                                    file,
                                    layer,
                                    "half_extents.x",
                                    es,
                                    ee,
                                    hash,
                                )),
                            }),
                        },
                        Some("y") => match entry_as_f64(entry).filter(|&v| v > 0.0) {
                            Some(v) => {
                                partial.ext_y = Some((
                                    v,
                                    line_index.make_location(
                                        file,
                                        layer,
                                        "half_extents.y",
                                        es,
                                        ee,
                                        hash,
                                    ),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!(
                                    "`half_extents.y` on '{entity_id}' must be a positive finite number"
                                ),
                                location: Some(line_index.make_location(
                                    file,
                                    layer,
                                    "half_extents.y",
                                    es,
                                    ee,
                                    hash,
                                )),
                            }),
                        },
                        Some("z") => match entry_as_f64(entry).filter(|&v| v > 0.0) {
                            Some(v) => {
                                partial.ext_z = Some((
                                    v,
                                    line_index.make_location(
                                        file,
                                        layer,
                                        "half_extents.z",
                                        es,
                                        ee,
                                        hash,
                                    ),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!(
                                    "`half_extents.z` on '{entity_id}' must be a positive finite number"
                                ),
                                location: Some(line_index.make_location(
                                    file,
                                    layer,
                                    "half_extents.z",
                                    es,
                                    ee,
                                    hash,
                                )),
                            }),
                        },
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `half_extents` on '{entity_id}'",
                                other
                            ),
                            location: Some(line_index.make_location(
                                file,
                                layer,
                                "half_extents",
                                es,
                                ee,
                                hash,
                            )),
                        }),
                    }
                }
            }
            "color" => {
                for entry in child.entries() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry.name().map(|id| id.value()) {
                        Some("r") => match entry_as_f64(entry) {
                            Some(v) => {
                                partial.col_r = Some((
                                    v as f32,
                                    line_index.make_location(file, layer, "color.r", es, ee, hash),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!("`color.r` on '{entity_id}' must be numeric"),
                                location: Some(
                                    line_index.make_location(file, layer, "color.r", es, ee, hash),
                                ),
                            }),
                        },
                        Some("g") => match entry_as_f64(entry) {
                            Some(v) => {
                                partial.col_g = Some((
                                    v as f32,
                                    line_index.make_location(file, layer, "color.g", es, ee, hash),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!("`color.g` on '{entity_id}' must be numeric"),
                                location: Some(
                                    line_index.make_location(file, layer, "color.g", es, ee, hash),
                                ),
                            }),
                        },
                        Some("b") => match entry_as_f64(entry) {
                            Some(v) => {
                                partial.col_b = Some((
                                    v as f32,
                                    line_index.make_location(file, layer, "color.b", es, ee, hash),
                                ))
                            }
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: format!("`color.b` on '{entity_id}' must be numeric"),
                                location: Some(
                                    line_index.make_location(file, layer, "color.b", es, ee, hash),
                                ),
                            }),
                        },
                        other => issues.push(WorldValidationIssue {
                            code: "UNKNOWN_PROPERTY".to_string(),
                            message: format!(
                                "unknown property {:?} in `color` on '{entity_id}'",
                                other
                            ),
                            location: Some(
                                line_index.make_location(file, layer, "color", es, ee, hash),
                            ),
                        }),
                    }
                }
            }
            "rotation" => {
                partial.rotation = Some(parse_rotation_node(
                    child, entity_id, file, layer, line_index, hash, issues,
                ));
            }
            "physics" => {
                partial.physics = Some(parse_entity_physics_block(
                    child, entity_id, file, layer, line_index, hash, issues,
                ));
            }
            other => {
                issues.push(WorldValidationIssue {
                    code: "UNKNOWN_FIELD".to_string(),
                    message: format!("unknown field node `{other}` inside entity '{entity_id}'"),
                    location: Some(line_index.make_location(file, layer, other, ns, ne, hash)),
                });
            }
        }
    }

    partial
}

/// Resolved effective asset referenced by one or more entities in a validated world.
#[derive(Debug, Clone)]
pub enum ResolvedWorldAsset {
    BuiltinBox,
    LegacyProxyBox,
    Gltf(Box<ImportedGltfAsset>),
}

impl ResolvedWorldAsset {
    pub fn local_bounds(&self) -> Aabb64 {
        match self {
            Self::BuiltinBox | Self::LegacyProxyBox => UNIT_BOX_LOCAL_BOUNDS,
            Self::Gltf(imported) => imported.local_bounds,
        }
    }

    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::BuiltinBox => "builtin_box",
            Self::LegacyProxyBox => "legacy_proxy_box",
            Self::Gltf(_) => "gltf",
        }
    }
}

/// Validate and merge a `.vworld` file and all referenced `.vlayer` files, validating all
/// effective entity assets (including local `.gltf`, external `.bin`, materials, and `.png`)
/// and computing world AABBs and chunk membership from effective asset geometry.
pub fn load_and_merge_world(world_file: &Path) -> Result<MergedWorld, WorldValidateReport> {
    load_and_merge_world_with_assets(world_file, &GltfImportSettings::default())
        .map(|(merged, _)| merged)
}

/// Parse and merge ONLY the KDL `.vworld` + `.vlayer` hierarchy (entities, lights, globals,
/// provenance, and source file digests) without opening or decoding external `.gltf` files.
///
/// Entity `aabb` / `home_chunk` / `intersected_chunks` reflect unit-box local bounds until
/// [`MergedWorld::apply_asset_local_bounds`] is called with each effective asset's local bounds.
pub fn parse_and_merge_kdl_world(world_file: &Path) -> Result<MergedWorld, WorldValidateReport> {
    let (merged, issues) = parse_and_merge_kdl_only(world_file)?;
    if issues.is_empty() {
        Ok(merged)
    } else {
        Err(WorldValidateReport {
            valid: false,
            world_file: world_file.to_path_buf(),
            schema_version: merged.globals.schema_version,
            layers_checked: merged.layer_order.clone(),
            entity_count: merged.entities.len(),
            light_count: merged.lights.len(),
            chunk_count: merged.all_chunks().len(),
            issues,
        })
    }
}

fn parse_and_merge_kdl_only(
    world_file: &Path,
) -> Result<(MergedWorld, Vec<WorldValidationIssue>), WorldValidateReport> {
    let mut issues = Vec::new();
    let world_dir = world_file.parent().unwrap_or_else(|| Path::new("."));

    let Some((world_doc, world_lines, world_hash)) =
        parse_kdl_file(world_file, "world", &mut issues)
    else {
        return Err(WorldValidateReport {
            valid: false,
            world_file: world_file.to_path_buf(),
            schema_version: 0,
            layers_checked: Vec::new(),
            entity_count: 0,
            light_count: 0,
            chunk_count: 0,
            issues,
        });
    };

    let mut schema_version: Option<u32> = None;
    let mut chunk_size = DEFAULT_CHUNK_SIZE_METERS;
    let mut units = "meters".to_string();
    let mut sun_angle = [35.0_f64, 55.0_f64];
    let mut sun_angular_radius_deg: Option<f64> = None;
    let mut world_physics: Option<PhysicsConfig> = None;
    let mut layers: Vec<LayerRef> = Vec::new();
    let mut provenance: BTreeMap<(String, String), SourceLocation> = BTreeMap::new();

    for node in world_doc.nodes() {
        let name = node.name().value();
        let (ns, ne) = node_span_bounds(node);
        match name {
            "schema_version" => {
                if let Some(entry) = node.entries().first() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry_as_u32(entry) {
                        Some(v) if v == WORLD_SCHEMA_VERSION => schema_version = Some(v),
                        Some(v) => issues.push(WorldValidationIssue {
                            code: "UNSUPPORTED_SCHEMA_VERSION".to_string(),
                            message: format!(
                                "unsupported schema_version {v} (expected {WORLD_SCHEMA_VERSION})"
                            ),
                            location: Some(world_lines.make_location(
                                world_file,
                                "world",
                                "schema_version",
                                es,
                                ee,
                                &world_hash,
                            )),
                        }),
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`schema_version` must be an integer".to_string(),
                            location: Some(world_lines.make_location(
                                world_file,
                                "world",
                                "schema_version",
                                es,
                                ee,
                                &world_hash,
                            )),
                        }),
                    }
                }
            }
            "chunk_size" => {
                if let Some(entry) = node.entries().first() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry_as_f64(entry).filter(|&v| v > 0.0) {
                        Some(v) => {
                            chunk_size = v;
                            provenance.insert(
                                (WORLD_GLOBAL_KEY.to_string(), "chunk_size".to_string()),
                                world_lines.make_location(
                                    world_file,
                                    "world",
                                    "chunk_size",
                                    es,
                                    ee,
                                    &world_hash,
                                ),
                            );
                        }
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`chunk_size` must be a positive finite number".to_string(),
                            location: Some(world_lines.make_location(
                                world_file,
                                "world",
                                "chunk_size",
                                es,
                                ee,
                                &world_hash,
                            )),
                        }),
                    }
                }
            }
            "units" => {
                if let Some(entry) = node.entries().first() {
                    let (es, ee) = entry_span_bounds(entry);
                    match entry_as_str(entry) {
                        Some(s) => {
                            units = s.to_string();
                            provenance.insert(
                                (WORLD_GLOBAL_KEY.to_string(), "units".to_string()),
                                world_lines.make_location(
                                    world_file,
                                    "world",
                                    "units",
                                    es,
                                    ee,
                                    &world_hash,
                                ),
                            );
                        }
                        None => issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`units` must be a string".to_string(),
                            location: Some(world_lines.make_location(
                                world_file,
                                "world",
                                "units",
                                es,
                                ee,
                                &world_hash,
                            )),
                        }),
                    }
                }
            }
            "lighting" => {
                let pctx = ParseFileCtx {
                    file: world_file,
                    layer: "world",
                    line_index: &world_lines,
                    hash: &world_hash,
                };
                parse_lighting_block(
                    node,
                    &pctx,
                    &mut sun_angle,
                    &mut sun_angular_radius_deg,
                    &mut provenance,
                    &mut issues,
                );
            }
            "physics" => {
                parse_world_physics_block(
                    node,
                    world_file,
                    "world",
                    &world_lines,
                    &world_hash,
                    &mut world_physics,
                    &mut provenance,
                    &mut issues,
                );
            }
            "layers" => {
                if let Some(children) = node.children() {
                    let mut seen_layer_names = BTreeSet::new();
                    for child in children.nodes() {
                        let (cs, ce) = node_span_bounds(child);
                        if child.name().value() != "layer" {
                            issues.push(WorldValidationIssue {
                                code: "UNKNOWN_NODE".to_string(),
                                message: format!(
                                    "unexpected node `{}` inside `layers` (expected `layer`)",
                                    child.name().value()
                                ),
                                location: Some(world_lines.make_location(
                                    world_file,
                                    "world",
                                    "layers",
                                    cs,
                                    ce,
                                    &world_hash,
                                )),
                            });
                            continue;
                        }
                        let layer_name = child
                            .entries()
                            .iter()
                            .find(|e| e.name().is_none())
                            .and_then(entry_as_str);
                        let layer_path = child
                            .entries()
                            .iter()
                            .find(|e| e.name().map(|id| id.value()) == Some("path"))
                            .and_then(entry_as_str);

                        match (layer_name, layer_path) {
                            (Some(lname), Some(lpath)) => {
                                if !seen_layer_names.insert(lname.to_string()) {
                                    issues.push(WorldValidationIssue {
                                        code: "DUPLICATE_LAYER".to_string(),
                                        message: format!("duplicate layer name '{lname}'"),
                                        location: Some(world_lines.make_location(
                                            world_file,
                                            "world",
                                            "layers",
                                            cs,
                                            ce,
                                            &world_hash,
                                        )),
                                    });
                                    continue;
                                }
                                layers.push(LayerRef {
                                    name: lname.to_string(),
                                    path: world_dir.join(lpath),
                                    location: world_lines.make_location(
                                        world_file,
                                        "world",
                                        &format!("layers.{lname}"),
                                        cs,
                                        ce,
                                        &world_hash,
                                    ),
                                });
                            }
                            _ => issues.push(WorldValidationIssue {
                                code: "INVALID_LAYER_DECL".to_string(),
                                message: "`layer` requires positional name and `path=\"...\"`"
                                    .to_string(),
                                location: Some(world_lines.make_location(
                                    world_file,
                                    "world",
                                    "layers",
                                    cs,
                                    ce,
                                    &world_hash,
                                )),
                            }),
                        }
                    }
                }
            }
            other => {
                issues.push(WorldValidationIssue {
                    code: "UNKNOWN_NODE".to_string(),
                    message: format!("unknown top-level node `{other}` in world file"),
                    location: Some(world_lines.make_location(
                        world_file,
                        "world",
                        other,
                        ns,
                        ne,
                        &world_hash,
                    )),
                });
            }
        }
    }

    if schema_version.is_none() {
        issues.push(WorldValidationIssue {
            code: "MISSING_SCHEMA_VERSION".to_string(),
            message: "world file must declare `schema_version 1`".to_string(),
            location: Some(world_lines.make_location(
                world_file,
                "world",
                "schema_version",
                0,
                0,
                &world_hash,
            )),
        });
    }

    let mut source_files = vec![SourceFileDigest {
        layer_name: "world".to_string(),
        path: world_file.to_path_buf(),
        sha256: world_hash,
    }];

    // Active entities/lights and tombstones (strictly disjoint ID namespaces).
    let mut entities: BTreeMap<String, MergedEntity> = BTreeMap::new();
    let mut removed_entities: BTreeSet<String> = BTreeSet::new();
    let mut lights: BTreeMap<String, LocalLightSpec> = BTreeMap::new();
    let mut removed_lights: BTreeSet<String> = BTreeSet::new();
    let mut layer_order = Vec::new();

    for lref in &layers {
        layer_order.push(lref.name.clone());
        let Some((doc, llines, lhash)) = parse_kdl_file(&lref.path, &lref.name, &mut issues) else {
            if let Some(last) = issues.last_mut() {
                if last.location.is_none() {
                    last.location = Some(lref.location.clone());
                }
            }
            continue;
        };

        source_files.push(SourceFileDigest {
            layer_name: lref.name.clone(),
            path: lref.path.clone(),
            sha256: lhash.clone(),
        });

        let mut layer_schema_ok = false;
        let mut declared_entities_in_this_layer = BTreeSet::new();
        let mut declared_lights_in_this_layer = BTreeSet::new();

        for node in doc.nodes() {
            let name = node.name().value();
            let (ns, ne) = node_span_bounds(node);

            match name {
                "schema_version" => {
                    if let Some(entry) = node.entries().first() {
                        let (es, ee) = entry_span_bounds(entry);
                        match entry_as_u32(entry) {
                            Some(v) if v == WORLD_SCHEMA_VERSION => layer_schema_ok = true,
                            Some(v) => issues.push(WorldValidationIssue {
                                code: "UNSUPPORTED_SCHEMA_VERSION".to_string(),
                                message: format!(
                                    "layer '{}' has unsupported schema_version {v}",
                                    lref.name
                                ),
                                location: Some(llines.make_location(
                                    &lref.path,
                                    &lref.name,
                                    "schema_version",
                                    es,
                                    ee,
                                    &lhash,
                                )),
                            }),
                            None => issues.push(WorldValidationIssue {
                                code: "FIELD_TYPE_ERROR".to_string(),
                                message: "`schema_version` must be an integer".to_string(),
                                location: Some(llines.make_location(
                                    &lref.path,
                                    &lref.name,
                                    "schema_version",
                                    es,
                                    ee,
                                    &lhash,
                                )),
                            }),
                        }
                    }
                }
                "lighting" => {
                    let pctx = ParseFileCtx {
                        file: &lref.path,
                        layer: &lref.name,
                        line_index: &llines,
                        hash: &lhash,
                    };
                    parse_lighting_block(
                        node,
                        &pctx,
                        &mut sun_angle,
                        &mut sun_angular_radius_deg,
                        &mut provenance,
                        &mut issues,
                    );
                }
                "physics" => {
                    parse_world_physics_block(
                        node,
                        &lref.path,
                        &lref.name,
                        &llines,
                        &lhash,
                        &mut world_physics,
                        &mut provenance,
                        &mut issues,
                    );
                }
                "entity" => {
                    let Some(id_entry) = node.entries().first().filter(|e| e.name().is_none())
                    else {
                        issues.push(WorldValidationIssue {
                            code: "MISSING_ENTITY_ID".to_string(),
                            message: "`entity` node requires a string ID argument".to_string(),
                            location: Some(
                                llines.make_location(
                                    &lref.path, &lref.name, "entity", ns, ne, &lhash,
                                ),
                            ),
                        });
                        continue;
                    };
                    let (ies, iee) = entry_span_bounds(id_entry);
                    let Some(entity_id) = entry_as_str(id_entry) else {
                        issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`entity` ID must be a string".to_string(),
                            location: Some(
                                llines.make_location(
                                    &lref.path, &lref.name, "entity", ies, iee, &lhash,
                                ),
                            ),
                        });
                        continue;
                    };

                    if declared_lights_in_this_layer.contains(entity_id)
                        || lights.contains_key(entity_id)
                        || removed_lights.contains(entity_id)
                    {
                        issues.push(WorldValidationIssue {
                            code: "ID_NAMESPACE_COLLISION".to_string(),
                            message: format!(
                                "entity ID '{entity_id}' collides with an existing or removed light ID"
                            ),
                            location: Some(llines.make_location(
                                &lref.path,
                                &lref.name,
                                entity_id,
                                ies,
                                iee,
                                &lhash,
                            )),
                        });
                        continue;
                    }

                    if !declared_entities_in_this_layer.insert(entity_id.to_string())
                        || entities.contains_key(entity_id)
                        || removed_entities.contains(entity_id)
                    {
                        issues.push(WorldValidationIssue {
                            code: "DUPLICATE_ENTITY_ID".to_string(),
                            message: format!(
                                "duplicate entity declaration '{entity_id}' (use `override` in higher layers)"
                            ),
                            location: Some(llines.make_location(
                                &lref.path,
                                &lref.name,
                                entity_id,
                                ies,
                                iee,
                                &lhash,
                            )),
                        });
                        continue;
                    }

                    let partial = parse_entity_body(
                        node,
                        entity_id,
                        &lref.path,
                        &lref.name,
                        &llines,
                        &lhash,
                        &mut issues,
                    );

                    // Base entity requires asset, position (x,y,z), and half_extents (x,y,z).
                    let missing: Vec<&str> = [
                        (partial.asset.is_none(), "asset"),
                        (partial.pos_x.is_none(), "position.x"),
                        (partial.pos_y.is_none(), "position.y"),
                        (partial.pos_z.is_none(), "position.z"),
                        (partial.ext_x.is_none(), "half_extents.x"),
                        (partial.ext_y.is_none(), "half_extents.y"),
                        (partial.ext_z.is_none(), "half_extents.z"),
                    ]
                    .into_iter()
                    .filter(|(m, _)| *m)
                    .map(|(_, f)| f)
                    .collect();

                    if !missing.is_empty() {
                        issues.push(WorldValidationIssue {
                            code: "MISSING_REQUIRED_FIELD".to_string(),
                            message: format!(
                                "entity '{entity_id}' missing required fields: {}",
                                missing.join(", ")
                            ),
                            location: Some(
                                llines.make_location(
                                    &lref.path, &lref.name, entity_id, ns, ne, &lhash,
                                ),
                            ),
                        });
                        continue;
                    }

                    let (asset, asset_loc) = partial.asset.unwrap();
                    let (px, px_loc) = partial.pos_x.unwrap();
                    let (py, py_loc) = partial.pos_y.unwrap();
                    let (pz, pz_loc) = partial.pos_z.unwrap();
                    let (ex, ex_loc) = partial.ext_x.unwrap();
                    let (ey, ey_loc) = partial.ext_y.unwrap();
                    let (ez, ez_loc) = partial.ext_z.unwrap();
                    let cr = partial
                        .col_r
                        .map(|(v, loc)| {
                            provenance.insert((entity_id.to_string(), "color.r".to_string()), loc);
                            v
                        })
                        .unwrap_or(0.75);
                    let cg = partial
                        .col_g
                        .map(|(v, loc)| {
                            provenance.insert((entity_id.to_string(), "color.g".to_string()), loc);
                            v
                        })
                        .unwrap_or(0.75);
                    let cb = partial
                        .col_b
                        .map(|(v, loc)| {
                            provenance.insert((entity_id.to_string(), "color.b".to_string()), loc);
                            v
                        })
                        .unwrap_or(0.75);

                    provenance.insert((entity_id.to_string(), "asset".to_string()), asset_loc);
                    provenance.insert((entity_id.to_string(), "position.x".to_string()), px_loc);
                    provenance.insert((entity_id.to_string(), "position.y".to_string()), py_loc);
                    provenance.insert((entity_id.to_string(), "position.z".to_string()), pz_loc);
                    provenance.insert(
                        (entity_id.to_string(), "half_extents.x".to_string()),
                        ex_loc,
                    );
                    provenance.insert(
                        (entity_id.to_string(), "half_extents.y".to_string()),
                        ey_loc,
                    );
                    provenance.insert(
                        (entity_id.to_string(), "half_extents.z".to_string()),
                        ez_loc,
                    );

                    let pos = DVec3::new(px, py, pz);
                    let ext = DVec3::new(ex, ey, ez);
                    let (rotation, rotation_euler_deg) = apply_rotation_to_new_entity(
                        entity_id,
                        partial.rotation,
                        &mut provenance,
                        &mut issues,
                    );
                    let mut physics = None;
                    merge_entity_physics(
                        entity_id,
                        partial.physics,
                        true,
                        ext,
                        &mut physics,
                        &mut provenance,
                        &mut issues,
                    );
                    let rot_quat = if is_identity_rotation(&rotation) {
                        Quat::IDENTITY
                    } else {
                        Quat::from_xyzw(rotation).normalize()
                    };
                    let aabb = transform_local_bounds_to_world_rotated(
                        UNIT_BOX_LOCAL_BOUNDS,
                        pos,
                        ext,
                        rot_quat,
                    );
                    let home_chunk = ChunkCoord::from_world_pos(pos, chunk_size);
                    let intersected_chunks = aabb.intersected_chunks(chunk_size);

                    entities.insert(
                        entity_id.to_string(),
                        MergedEntity {
                            entity_id: entity_id.to_string(),
                            asset,
                            position: pos,
                            rotation,
                            rotation_euler_deg,
                            half_extents: ext,
                            color: [cr, cg, cb],
                            physics,
                            home_chunk,
                            intersected_chunks,
                            aabb,
                        },
                    );
                }
                "light" => {
                    let Some(id_entry) = node.entries().first().filter(|e| e.name().is_none())
                    else {
                        issues.push(WorldValidationIssue {
                            code: "MISSING_LIGHT_ID".to_string(),
                            message: "`light` node requires a string ID argument".to_string(),
                            location: Some(
                                llines
                                    .make_location(&lref.path, &lref.name, "light", ns, ne, &lhash),
                            ),
                        });
                        continue;
                    };
                    let (ies, iee) = entry_span_bounds(id_entry);
                    let Some(light_id) = entry_as_str(id_entry) else {
                        issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`light` ID must be a string".to_string(),
                            location: Some(
                                llines.make_location(
                                    &lref.path, &lref.name, "light", ies, iee, &lhash,
                                ),
                            ),
                        });
                        continue;
                    };
                    if light_id.is_empty() {
                        issues.push(WorldValidationIssue {
                            code: "MISSING_LIGHT_ID".to_string(),
                            message: "`light` ID must not be empty".to_string(),
                            location: Some(
                                llines.make_location(
                                    &lref.path, &lref.name, "light", ies, iee, &lhash,
                                ),
                            ),
                        });
                        continue;
                    }

                    if declared_entities_in_this_layer.contains(light_id)
                        || entities.contains_key(light_id)
                        || removed_entities.contains(light_id)
                    {
                        issues.push(WorldValidationIssue {
                            code: "ID_NAMESPACE_COLLISION".to_string(),
                            message: format!(
                                "light ID '{light_id}' collides with an existing or removed entity ID"
                            ),
                            location: Some(llines.make_location(
                                &lref.path, &lref.name, light_id, ies, iee, &lhash,
                            )),
                        });
                        continue;
                    }

                    if !declared_lights_in_this_layer.insert(light_id.to_string())
                        || lights.contains_key(light_id)
                        || removed_lights.contains(light_id)
                    {
                        issues.push(WorldValidationIssue {
                            code: "DUPLICATE_LIGHT_ID".to_string(),
                            message: format!(
                                "duplicate light declaration '{light_id}' (use `override` in higher layers)"
                            ),
                            location: Some(llines.make_location(
                                &lref.path, &lref.name, light_id, ies, iee, &lhash,
                            )),
                        });
                        continue;
                    }

                    let partial = parse_light_body(
                        node,
                        light_id,
                        &lref.path,
                        &lref.name,
                        &llines,
                        &lhash,
                        &mut issues,
                    );
                    let node_loc =
                        llines.make_location(&lref.path, &lref.name, light_id, ns, ne, &lhash);
                    if let Some(spec) = build_new_light(
                        light_id,
                        node_loc,
                        partial,
                        chunk_size,
                        &mut provenance,
                        &mut issues,
                    ) {
                        lights.insert(light_id.to_string(), spec);
                    }
                }
                "override" => {
                    let Some(id_entry) = node.entries().first().filter(|e| e.name().is_none())
                    else {
                        issues.push(WorldValidationIssue {
                            code: "MISSING_ENTITY_ID".to_string(),
                            message: "`override` node requires a target entity or light ID"
                                .to_string(),
                            location: Some(
                                llines.make_location(
                                    &lref.path, &lref.name, "override", ns, ne, &lhash,
                                ),
                            ),
                        });
                        continue;
                    };
                    let (ies, iee) = entry_span_bounds(id_entry);
                    let Some(target_id) = entry_as_str(id_entry) else {
                        issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`override` target ID must be a string".to_string(),
                            location: Some(llines.make_location(
                                &lref.path, &lref.name, "override", ies, iee, &lhash,
                            )),
                        });
                        continue;
                    };

                    if removed_entities.contains(target_id) {
                        issues.push(WorldValidationIssue {
                            code: "OVERRIDE_REMOVED_ENTITY".to_string(),
                            message: format!(
                                "cannot override entity '{target_id}' because it was removed in a lower layer or earlier statement"
                            ),
                            location: Some(llines.make_location(
                                &lref.path,
                                &lref.name,
                                target_id,
                                ies,
                                iee,
                                &lhash,
                            )),
                        });
                        continue;
                    }

                    if removed_lights.contains(target_id) {
                        issues.push(WorldValidationIssue {
                            code: "OVERRIDE_REMOVED_LIGHT".to_string(),
                            message: format!(
                                "cannot override light '{target_id}' because it was removed in a lower layer or earlier statement"
                            ),
                            location: Some(llines.make_location(
                                &lref.path,
                                &lref.name,
                                target_id,
                                ies,
                                iee,
                                &lhash,
                            )),
                        });
                        continue;
                    }

                    if let Some(target_light) = lights.get_mut(target_id) {
                        let partial = parse_light_body(
                            node,
                            target_id,
                            &lref.path,
                            &lref.name,
                            &llines,
                            &lhash,
                            &mut issues,
                        );
                        let node_loc =
                            llines.make_location(&lref.path, &lref.name, target_id, ns, ne, &lhash);
                        apply_light_override(
                            target_id,
                            node_loc,
                            partial,
                            target_light,
                            chunk_size,
                            &mut provenance,
                            &mut issues,
                        );
                        continue;
                    }

                    let entity_id = target_id;
                    let Some(target) = entities.get_mut(entity_id) else {
                        issues.push(WorldValidationIssue {
                            code: "UNKNOWN_ENTITY_ID".to_string(),
                            message: format!(
                                "`override` references unknown entity or light '{entity_id}'"
                            ),
                            location: Some(llines.make_location(
                                &lref.path, &lref.name, entity_id, ies, iee, &lhash,
                            )),
                        });
                        continue;
                    };

                    let partial = parse_entity_body(
                        node,
                        entity_id,
                        &lref.path,
                        &lref.name,
                        &llines,
                        &lhash,
                        &mut issues,
                    );

                    // Only replace fields explicitly written in this override block.
                    if let Some((v, loc)) = partial.asset {
                        target.asset = v;
                        provenance.insert((entity_id.to_string(), "asset".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.pos_x {
                        target.position.x = v;
                        provenance.insert((entity_id.to_string(), "position.x".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.pos_y {
                        target.position.y = v;
                        provenance.insert((entity_id.to_string(), "position.y".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.pos_z {
                        target.position.z = v;
                        provenance.insert((entity_id.to_string(), "position.z".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.ext_x {
                        target.half_extents.x = v;
                        provenance
                            .insert((entity_id.to_string(), "half_extents.x".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.ext_y {
                        target.half_extents.y = v;
                        provenance
                            .insert((entity_id.to_string(), "half_extents.y".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.ext_z {
                        target.half_extents.z = v;
                        provenance
                            .insert((entity_id.to_string(), "half_extents.z".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.col_r {
                        target.color[0] = v;
                        provenance.insert((entity_id.to_string(), "color.r".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.col_g {
                        target.color[1] = v;
                        provenance.insert((entity_id.to_string(), "color.g".to_string()), loc);
                    }
                    if let Some((v, loc)) = partial.col_b {
                        target.color[2] = v;
                        provenance.insert((entity_id.to_string(), "color.b".to_string()), loc);
                    }
                    apply_rotation_override(
                        entity_id,
                        partial.rotation,
                        &mut target.rotation,
                        &mut target.rotation_euler_deg,
                        &mut provenance,
                        &mut issues,
                    );
                    merge_entity_physics(
                        entity_id,
                        partial.physics,
                        false,
                        target.half_extents,
                        &mut target.physics,
                        &mut provenance,
                        &mut issues,
                    );

                    // Recompute spatial bounds and chunk membership after override.
                    let rot_quat = if is_identity_rotation(&target.rotation) {
                        Quat::IDENTITY
                    } else {
                        Quat::from_xyzw(target.rotation).normalize()
                    };
                    target.aabb = transform_local_bounds_to_world_rotated(
                        UNIT_BOX_LOCAL_BOUNDS,
                        target.position,
                        target.half_extents,
                        rot_quat,
                    );
                    target.home_chunk = ChunkCoord::from_world_pos(target.position, chunk_size);
                    target.intersected_chunks = target.aabb.intersected_chunks(chunk_size);
                }
                "remove" => {
                    let Some(id_entry) = node.entries().first().filter(|e| e.name().is_none())
                    else {
                        issues.push(WorldValidationIssue {
                            code: "MISSING_ENTITY_ID".to_string(),
                            message: "`remove` node requires a target entity ID".to_string(),
                            location: Some(
                                llines.make_location(
                                    &lref.path, &lref.name, "remove", ns, ne, &lhash,
                                ),
                            ),
                        });
                        continue;
                    };
                    let (ies, iee) = entry_span_bounds(id_entry);
                    let Some(entity_id) = entry_as_str(id_entry) else {
                        issues.push(WorldValidationIssue {
                            code: "FIELD_TYPE_ERROR".to_string(),
                            message: "`remove` target ID must be a string".to_string(),
                            location: Some(
                                llines.make_location(
                                    &lref.path, &lref.name, "remove", ies, iee, &lhash,
                                ),
                            ),
                        });
                        continue;
                    };

                    if removed_entities.contains(entity_id) || removed_lights.contains(entity_id) {
                        issues.push(WorldValidationIssue {
                            code: "REMOVE_ALREADY_REMOVED".to_string(),
                            message: format!("'{entity_id}' was already removed"),
                            location: Some(llines.make_location(
                                &lref.path, &lref.name, entity_id, ies, iee, &lhash,
                            )),
                        });
                        continue;
                    }
                    if entities.remove(entity_id).is_some() {
                        removed_entities.insert(entity_id.to_string());
                        provenance.retain(|(eid, _), _| eid != entity_id);
                    } else if lights.remove(entity_id).is_some() {
                        removed_lights.insert(entity_id.to_string());
                        provenance.retain(|(lid, _), _| lid != entity_id);
                    } else {
                        issues.push(WorldValidationIssue {
                            code: "UNKNOWN_ENTITY_ID".to_string(),
                            message: format!(
                                "`remove` references unknown entity or light '{entity_id}'"
                            ),
                            location: Some(llines.make_location(
                                &lref.path, &lref.name, entity_id, ies, iee, &lhash,
                            )),
                        });
                        continue;
                    }
                }
                other => {
                    issues.push(WorldValidationIssue {
                        code: "UNKNOWN_NODE".to_string(),
                        message: format!(
                            "unknown top-level node `{other}` in layer '{}'",
                            lref.name
                        ),
                        location: Some(
                            llines.make_location(&lref.path, &lref.name, other, ns, ne, &lhash),
                        ),
                    });
                }
            }
        }

        if !layer_schema_ok {
            issues.push(WorldValidationIssue {
                code: "MISSING_SCHEMA_VERSION".to_string(),
                message: format!("layer '{}' must declare `schema_version 1`", lref.name),
                location: Some(llines.make_location(
                    &lref.path,
                    &lref.name,
                    "schema_version",
                    0,
                    0,
                    &lhash,
                )),
            });
        }
    }

    let merged = MergedWorld {
        world_file: world_file.to_path_buf(),
        globals: MergedWorldGlobals {
            schema_version: schema_version.unwrap_or(0),
            chunk_size,
            units,
            sun_angle_deg: sun_angle,
            sun_angular_radius_deg,
            physics: world_physics,
        },
        layer_order,
        source_files,
        entities,
        lights,
        provenance,
    };

    Ok((merged, issues))
}

/// Validate and merge a `.vworld` project with explicit [`GltfImportSettings`], returning both
/// the merged world and all resolved effective assets.
///
/// Multiple `#mesh=<idx>` references pointing to the same `.gltf` file share a single
/// [`ParsedGltfFile`] JSON parse, `.bin` load, and PNG decode cache.
pub fn load_and_merge_world_with_assets(
    world_file: &Path,
    import_settings: &GltfImportSettings,
) -> Result<(MergedWorld, BTreeMap<String, ResolvedWorldAsset>), WorldValidateReport> {
    let (mut merged, mut issues) = parse_and_merge_kdl_only(world_file)?;
    let world_dir = world_file.parent().unwrap_or_else(|| Path::new("."));

    // Resolve and validate all effective assets referenced by surviving entities,
    // grouping glTF references by path so multi-mesh instanced worlds parse each `.gltf` once.
    let mut asset_users: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (eid, entity) in &merged.entities {
        asset_users
            .entry(entity.asset.clone())
            .or_default()
            .push(eid.clone());
    }

    let mut resolved_assets: BTreeMap<String, ResolvedWorldAsset> = BTreeMap::new();
    let mut gltf_groups: BTreeMap<PathBuf, Vec<(String, Option<usize>)>> = BTreeMap::new();

    for (asset_id, users) in &asset_users {
        match classify_world_asset(world_dir, asset_id) {
            Ok(WorldAssetKind::BuiltinBox) => {
                resolved_assets.insert(asset_id.clone(), ResolvedWorldAsset::BuiltinBox);
            }
            Ok(WorldAssetKind::LegacyProxyBox) => {
                resolved_assets.insert(asset_id.clone(), ResolvedWorldAsset::LegacyProxyBox);
            }
            Ok(WorldAssetKind::Gltf { path, mesh_index }) => {
                gltf_groups
                    .entry(path)
                    .or_default()
                    .push((asset_id.clone(), mesh_index));
            }
            Err(reason) => {
                for eid in users {
                    issues.push(WorldValidationIssue {
                        code: "UNKNOWN_ASSET".to_string(),
                        message: format!("entity '{eid}': {reason}"),
                        location: merged
                            .provenance
                            .get(&(eid.clone(), "asset".to_string()))
                            .cloned(),
                    });
                }
            }
        }
    }

    for (gltf_path, requests) in gltf_groups {
        if !gltf_path.is_file() {
            for (asset_id, _) in &requests {
                if let Some(users) = asset_users.get(asset_id) {
                    for eid in users {
                        issues.push(WorldValidationIssue {
                            code: "ASSET_NOT_FOUND".to_string(),
                            message: format!(
                                "entity '{eid}' references missing glTF asset '{asset_id}' (resolved: {})",
                                gltf_path.display()
                            ),
                            location: merged
                                .provenance
                                .get(&(eid.clone(), "asset".to_string()))
                                .cloned(),
                        });
                    }
                }
            }
            continue;
        }

        let mut parsed = match ParsedGltfFile::open(&gltf_path) {
            Ok(p) => p,
            Err(err) => {
                let code = if err.code == ErrorCode::IoError {
                    "ASSET_DEPENDENCY_ERROR"
                } else {
                    "GLTF_IMPORT_ERROR"
                };
                for (asset_id, _) in &requests {
                    if let Some(users) = asset_users.get(asset_id) {
                        for eid in users {
                            issues.push(WorldValidationIssue {
                                code: code.to_string(),
                                message: format!(
                                    "entity '{eid}' asset '{asset_id}' failed to import: {}",
                                    err.message
                                ),
                                location: merged
                                    .provenance
                                    .get(&(eid.clone(), "asset".to_string()))
                                    .cloned(),
                            });
                        }
                    }
                }
                continue;
            }
        };

        for (asset_id, mesh_index) in requests {
            let res = match mesh_index {
                None => parsed.import_default_scene(import_settings),
                Some(idx) => parsed.import_mesh_local(idx, import_settings),
            };
            match res {
                Ok(imported) => {
                    resolved_assets.insert(asset_id, ResolvedWorldAsset::Gltf(Box::new(imported)));
                }
                Err(err) => {
                    let code = if err.code == ErrorCode::IoError {
                        "ASSET_DEPENDENCY_ERROR"
                    } else {
                        "GLTF_IMPORT_ERROR"
                    };
                    if let Some(users) = asset_users.get(&asset_id) {
                        for eid in users {
                            issues.push(WorldValidationIssue {
                                code: code.to_string(),
                                message: format!(
                                    "entity '{eid}' asset '{asset_id}' failed to import: {}",
                                    err.message
                                ),
                                location: merged
                                    .provenance
                                    .get(&(eid.clone(), "asset".to_string()))
                                    .cloned(),
                            });
                        }
                    }
                }
            }
        }
    }

    let local_bounds: BTreeMap<String, Aabb64> = resolved_assets
        .iter()
        .map(|(k, v)| (k.clone(), v.local_bounds()))
        .collect();
    merged.apply_asset_local_bounds(&local_bounds);

    if issues.is_empty() {
        Ok((merged, resolved_assets))
    } else {
        Err(WorldValidateReport {
            valid: false,
            world_file: world_file.to_path_buf(),
            schema_version: merged.globals.schema_version,
            layers_checked: merged.layer_order.clone(),
            entity_count: merged.entities.len(),
            light_count: merged.lights.len(),
            chunk_count: merged.all_chunks().len(),
            issues,
        })
    }
}

/// Validate a `.vworld` + layers and referenced glTF assets and return a structured `WorldValidateReport`.
pub fn validate_world(world_file: &Path) -> WorldValidateReport {
    validate_world_with_settings(world_file, &GltfImportSettings::default())
}

/// Validate a `.vworld` + layers and referenced glTF assets with explicit [`GltfImportSettings`].
///
/// Uses single-parse [`ParsedGltfFile`] validation without retaining multi-GiB decoded PNG pixel
/// buffers in memory across meshes, keeping peak RAM bounded even on 10M-tri scenes.
pub fn validate_world_with_settings(
    world_file: &Path,
    import_settings: &GltfImportSettings,
) -> WorldValidateReport {
    let (mut merged, mut issues) = match parse_and_merge_kdl_only(world_file) {
        Ok(pair) => pair,
        Err(report) => return report,
    };
    let world_dir = world_file.parent().unwrap_or_else(|| Path::new("."));

    let mut asset_users: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (eid, entity) in &merged.entities {
        asset_users
            .entry(entity.asset.clone())
            .or_default()
            .push(eid.clone());
    }

    let mut local_bounds: BTreeMap<String, Aabb64> = BTreeMap::new();
    let mut gltf_groups: BTreeMap<PathBuf, Vec<(String, Option<usize>)>> = BTreeMap::new();

    for (asset_id, users) in &asset_users {
        match classify_world_asset(world_dir, asset_id) {
            Ok(WorldAssetKind::BuiltinBox | WorldAssetKind::LegacyProxyBox) => {
                local_bounds.insert(asset_id.clone(), UNIT_BOX_LOCAL_BOUNDS);
            }
            Ok(WorldAssetKind::Gltf { path, mesh_index }) => {
                gltf_groups
                    .entry(path)
                    .or_default()
                    .push((asset_id.clone(), mesh_index));
            }
            Err(reason) => {
                for eid in users {
                    issues.push(WorldValidationIssue {
                        code: "UNKNOWN_ASSET".to_string(),
                        message: format!("entity '{eid}': {reason}"),
                        location: merged
                            .provenance
                            .get(&(eid.clone(), "asset".to_string()))
                            .cloned(),
                    });
                }
            }
        }
    }

    for (gltf_path, requests) in gltf_groups {
        if !gltf_path.is_file() {
            for (asset_id, _) in &requests {
                if let Some(users) = asset_users.get(asset_id) {
                    for eid in users {
                        issues.push(WorldValidationIssue {
                            code: "ASSET_NOT_FOUND".to_string(),
                            message: format!(
                                "entity '{eid}' references missing glTF asset '{asset_id}' (resolved: {})",
                                gltf_path.display()
                            ),
                            location: merged
                                .provenance
                                .get(&(eid.clone(), "asset".to_string()))
                                .cloned(),
                        });
                    }
                }
            }
            continue;
        }

        let mut parsed = match ParsedGltfFile::open(&gltf_path) {
            Ok(p) => p,
            Err(err) => {
                let code = if err.code == ErrorCode::IoError {
                    "ASSET_DEPENDENCY_ERROR"
                } else {
                    "GLTF_IMPORT_ERROR"
                };
                for (asset_id, _) in &requests {
                    if let Some(users) = asset_users.get(asset_id) {
                        for eid in users {
                            issues.push(WorldValidationIssue {
                                code: code.to_string(),
                                message: format!(
                                    "entity '{eid}' asset '{asset_id}' failed to import: {}",
                                    err.message
                                ),
                                location: merged
                                    .provenance
                                    .get(&(eid.clone(), "asset".to_string()))
                                    .cloned(),
                            });
                        }
                    }
                }
                continue;
            }
        };

        for (asset_id, mesh_index) in requests {
            let res = match mesh_index {
                None => parsed.validate_default_scene_bounds(import_settings),
                Some(idx) => parsed.validate_mesh_local_bounds(idx, import_settings),
            };
            match res {
                Ok(bounds) => {
                    local_bounds.insert(asset_id, bounds);
                }
                Err(err) => {
                    let code = if err.code == ErrorCode::IoError {
                        "ASSET_DEPENDENCY_ERROR"
                    } else {
                        "GLTF_IMPORT_ERROR"
                    };
                    if let Some(users) = asset_users.get(&asset_id) {
                        for eid in users {
                            issues.push(WorldValidationIssue {
                                code: code.to_string(),
                                message: format!(
                                    "entity '{eid}' asset '{asset_id}' failed to import: {}",
                                    err.message
                                ),
                                location: merged
                                    .provenance
                                    .get(&(eid.clone(), "asset".to_string()))
                                    .cloned(),
                            });
                        }
                    }
                }
            }
        }
    }

    merged.apply_asset_local_bounds(&local_bounds);

    WorldValidateReport {
        valid: issues.is_empty(),
        world_file: world_file.to_path_buf(),
        schema_version: merged.globals.schema_version,
        layers_checked: merged.layer_order.clone(),
        entity_count: merged.entities.len(),
        light_count: merged.lights.len(),
        chunk_count: merged.all_chunks().len(),
        issues,
    }
}

/// Convert a failed `WorldValidateReport` into a `ProtocolError` carrying exact details.
pub fn validation_report_to_error(report: &WorldValidateReport) -> ProtocolError {
    let summary = report
        .issues
        .iter()
        .map(|i| {
            if let Some(ref loc) = i.location {
                format!(
                    "[{}] {}:{}:{} ({}) - {}",
                    i.code,
                    loc.file.display(),
                    loc.start_line,
                    loc.start_col,
                    loc.field_path,
                    i.message
                )
            } else {
                format!("[{}] {}", i.code, i.message)
            }
        })
        .collect::<Vec<_>>()
        .join("\n");

    ProtocolError::new(
        ErrorCode::WorldValidationFailed,
        format!(
            "world validation failed with {} issue(s) for {}",
            report.issues.len(),
            report.world_file.display()
        ),
    )
    .with_details(summary)
}

#[cfg(test)]
#[test]
fn m5_diagnostics_kdl_span() {
    let path = std::env::temp_dir().join(format!("vectis-kdl-span-{}.vworld", std::process::id()));
    let input = "schema_version 1\r\n// 场景\r\nchunk_size 256.0\r\n/* 城🏙 */ }\r\n";
    fs::write(&path, input).unwrap();
    let report = validate_world(&path);
    fs::remove_file(&path).unwrap();
    let issue = report
        .issues
        .iter()
        .find(|i| i.code == "KDL_SYNTAX_ERROR")
        .unwrap();
    let location = issue.location.as_ref().unwrap();
    let offset = input.find('}').unwrap();
    assert_eq!(
        (location.byte_start, location.byte_end),
        (offset, offset + 1)
    );
    assert_eq!((location.start_line, location.start_col), (4, 10));
    assert_eq!((location.end_line, location.end_col), (4, 11));
    assert_eq!(location.source_sha256, sha256_hex(input.as_bytes()));
    assert_eq!(location.layer, "world");

    let text = "中🦀\r\n乙\u{2028}丙\r末";
    let index = LineIndex::new(text);
    assert_eq!(index.line_col("中🦀".len()), (1, 3));
    assert_eq!(index.line_col(text.find('乙').unwrap()), (2, 1));
    assert_eq!(index.line_col(text.find('丙').unwrap()), (3, 1));
    assert_eq!(index.line_col(usize::MAX), (4, 2));
}
