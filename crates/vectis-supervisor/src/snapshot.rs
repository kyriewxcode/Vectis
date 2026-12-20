//! Immutable published snapshot reader and M1 query operations (`vectis_pick`,
//! `vectis_spatial_query`, `vectis_ecs_inspect`) shared by `vectis-cli` and `vectis-mcp`.
//!
//! All queries operate strictly on published immutable snapshots and remain readable
//! even after the `vectis-worker` process that produced them has exited.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::PathBuf;
use vectis_world::ProvenanceIndex;

fn corrupt(why: impl Into<String>) -> ProtocolError {
    ProtocolError::new(ErrorCode::VerificationFailed, why)
}
fn io(e: std::io::Error) -> ProtocolError {
    ProtocolError::new(ErrorCode::IoError, e.to_string())
}

pub fn ensure_live(dir: &Path, snapshot: &SnapshotManifest) -> Result<(), ProtocolError> {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64;
    let expiry = snapshot
        .timings_ms
        .frozen
        .as_ref()
        .and_then(|info| info.expires_unix_ms);
    if dir.join("expired").try_exists().map_err(io)? || expiry.is_some_and(|t| now >= t) {
        return Err(ProtocolError::new(
            ErrorCode::SnapshotExpired,
            format!("{} expired", snapshot.snapshot_id),
        ));
    }
    Ok(())
}

fn provenance(root: &Path, s: &SnapshotManifest) -> Result<ProvenanceIndex, ProtocolError> {
    let Some(f) = s.timings_ms.frozen.as_ref() else {
        return load_provenance_index(&s.build_dir, &s.world_revision);
    };
    let bytes = fs::read(root.join(&s.snapshot_id).join("provenance.json")).map_err(io)?;
    if sha256_hex(&bytes) != f.provenance_sha256 {
        return Err(corrupt("provenance digest mismatch"));
    }
    let index: ProvenanceIndex =
        serde_json::from_slice(&bytes).map_err(|e| corrupt(e.to_string()))?;
    if index.world_revision != s.world_revision {
        return Err(corrupt("provenance revision mismatch"));
    }
    Ok(index)
}
use std::path::Path;

use vectis_math::{Aabb64, DVec3, Projection};
use vectis_protocol::{
    is_identity_rotation, DiagnosticChannel, ErrorCode, InspectRequest, InspectResult,
    InspectedEntity, InspectedField, InspectedLight, LightKind, LightProvenance, LocalLightSpec,
    MaterialProvenance, PhysicsColliderShape, PickLightContributor, PickRequest, PickResult,
    PickTextureSlotProvenance, ProtocolError, SnapshotEntityRecord, SnapshotManifest,
    SourceLocation, SpatialQueryRequest, SpatialQueryResult, DEFAULT_SPOT_INNER_CONE_DEG,
    DEFAULT_SPOT_OUTER_CONE_DEG,
};
use vectis_spatial::run_spatial_query;
use vectis_world::{
    load_and_validate_geometry_asset, load_and_validate_material_asset,
    load_and_validate_texture_asset, load_asset_catalog, load_provenance_index, sha256_hex,
    texture_slot_channel_roles, AlphaMode, AssetCatalogManifest, ColorSpace, LoadedGeometryAsset,
    LoadedTextureAsset, MaterialAsset, MergedEntity, MergedWorldGlobals, TextureWrap,
    WORLD_GLOBAL_KEY,
};

/// Load an immutable published `SnapshotManifest`. Returns `SNAPSHOT_EXPIRED` if the
/// snapshot does not exist or was never atomically published.
pub fn load_snapshot(
    snapshot_root: &Path,
    snapshot_id: &str,
) -> Result<SnapshotManifest, ProtocolError> {
    vectis_protocol::validate_id(snapshot_id)?;
    let dir = snapshot_root.join(snapshot_id);
    let path = dir.join("snapshot.json");
    if !path.is_file() {
        return Err(ProtocolError::new(
            ErrorCode::SnapshotExpired,
            format!(
                "snapshot '{snapshot_id}' is missing, expired, or was never published under {}",
                snapshot_root.display()
            ),
        ));
    }
    let raw = fs::read_to_string(&path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read snapshot manifest {}: {e}", path.display()),
        )
    })?;
    let mut snapshot: SnapshotManifest = serde_json::from_str(&raw).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid snapshot manifest {}: {e}", path.display()),
        )
    })?;
    if snapshot.snapshot_id != snapshot_id {
        return Err(corrupt("snapshot directory ID mismatch"));
    }
    ensure_live(&dir, &snapshot)?;
    let batches = dir.join("captures");
    if batches.try_exists().map_err(io)? {
        let mut paths = Vec::new();
        for item in fs::read_dir(batches).map_err(io)? {
            let entry = item.map_err(io)?;
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if entry.file_type().map_err(io)?.is_dir() {
                paths.push(entry.path());
            }
        }
        paths.sort();
        for path in paths {
            let bytes = fs::read(path.join("views.json")).map_err(io)?;
            let batch: Vec<vectis_protocol::ViewManifest> =
                serde_json::from_slice(&bytes).map_err(|e| corrupt(e.to_string()))?;
            snapshot.views.extend(batch);
        }
    }
    let mut ids = BTreeSet::new();
    for view in &snapshot.views {
        if view.snapshot_id != snapshot_id || !ids.insert(&view.view_id) {
            return Err(corrupt("view mismatch or duplicate view ID"));
        }
    }
    if snapshot.timings_ms.spatial_dependencies.is_none() {
        let resident: std::collections::BTreeSet<_> = snapshot.resident_chunks.iter().collect();
        if !snapshot
            .all_world_chunks
            .iter()
            .all(|c| resident.contains(c))
        {
            let world = vectis_world::load_world_manifest(
                &snapshot.build_dir,
                Some(&snapshot.world_revision),
            )?;
            if world.world_revision != snapshot.world_revision
                || world.chunks != snapshot.all_world_chunks
            {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    "legacy snapshot world mismatch",
                ));
            }
            snapshot.timings_ms.spatial_dependencies =
                Some(vectis_world::stream_index::missing_dependencies(
                    &snapshot.build_dir,
                    &world,
                    &snapshot.resident_chunks,
                    &snapshot.entities,
                )?);
        }
    }
    Ok(snapshot)
}

fn snapshot_entity_field_value(
    snapshot: &SnapshotManifest,
    e: &SnapshotEntityRecord,
    field_path: &str,
    explicit_request: bool,
) -> Option<serde_json::Value> {
    match field_path {
        "asset" => Some(serde_json::json!(e.asset)),
        "position" => Some(serde_json::json!({
            "x": e.position.x,
            "y": e.position.y,
            "z": e.position.z
        })),
        "position.x" => Some(serde_json::json!(e.position.x)),
        "position.y" => Some(serde_json::json!(e.position.y)),
        "position.z" => Some(serde_json::json!(e.position.z)),
        "half_extents" => Some(serde_json::json!({
            "x": e.half_extents.x,
            "y": e.half_extents.y,
            "z": e.half_extents.z
        })),
        "half_extents.x" => Some(serde_json::json!(e.half_extents.x)),
        "half_extents.y" => Some(serde_json::json!(e.half_extents.y)),
        "half_extents.z" => Some(serde_json::json!(e.half_extents.z)),
        "color" => Some(serde_json::json!({
            "r": e.color[0],
            "g": e.color[1],
            "b": e.color[2]
        })),
        "color.r" => Some(serde_json::json!(e.color[0])),
        "color.g" => Some(serde_json::json!(e.color[1])),
        "color.b" => Some(serde_json::json!(e.color[2])),
        "rotation" | "rotation.qx" | "rotation.qy" | "rotation.qz" | "rotation.qw" => {
            let rot = snapshot.entity_rotation(&e.entity_id);
            if !explicit_request && is_identity_rotation(&rot) {
                return None;
            }
            match field_path {
                "rotation" => Some(serde_json::json!({
                    "qx": rot[0],
                    "qy": rot[1],
                    "qz": rot[2],
                    "qw": rot[3]
                })),
                "rotation.qx" => Some(serde_json::json!(rot[0])),
                "rotation.qy" => Some(serde_json::json!(rot[1])),
                "rotation.qz" => Some(serde_json::json!(rot[2])),
                "rotation.qw" => Some(serde_json::json!(rot[3])),
                _ => None,
            }
        }
        other if other.starts_with("physics.") => {
            let spec = snapshot
                .entity_initial_params(&e.entity_id)
                .and_then(|p| p.physics.as_ref())?;
            match other {
                "physics.body" => Some(serde_json::json!(spec.body_kind)),
                "physics.collider" => spec.collider.as_ref().map(|c| serde_json::json!(c)),
                "physics.collider.x" => match spec.collider {
                    Some(PhysicsColliderShape::Box { half_extents }) => {
                        Some(serde_json::json!(half_extents.x))
                    }
                    _ => None,
                },
                "physics.collider.y" => match spec.collider {
                    Some(PhysicsColliderShape::Box { half_extents }) => {
                        Some(serde_json::json!(half_extents.y))
                    }
                    _ => None,
                },
                "physics.collider.z" => match spec.collider {
                    Some(PhysicsColliderShape::Box { half_extents }) => {
                        Some(serde_json::json!(half_extents.z))
                    }
                    _ => None,
                },
                "physics.collider.radius" => match spec.collider {
                    Some(PhysicsColliderShape::Sphere { radius })
                    | Some(PhysicsColliderShape::Capsule { radius, .. }) => {
                        Some(serde_json::json!(radius))
                    }
                    _ => None,
                },
                "physics.collider.half_height" => match spec.collider {
                    Some(PhysicsColliderShape::Capsule { half_height, .. }) => {
                        Some(serde_json::json!(half_height))
                    }
                    _ => None,
                },
                "physics.mass" => spec.mass.map(|v| serde_json::json!(v)),
                "physics.restitution" => Some(serde_json::json!(spec.restitution)),
                "physics.friction" => Some(serde_json::json!(spec.friction)),
                "physics.linear_damping" => Some(serde_json::json!(spec.linear_damping)),
                "physics.angular_damping" => Some(serde_json::json!(spec.angular_damping)),
                "physics.lock_rotation" => Some(serde_json::json!(spec.lock_rotation)),
                "physics.collision_group" => Some(serde_json::json!(spec.collision_group)),
                "physics.collision_mask" => Some(serde_json::json!(spec.collision_mask)),
                "physics.linear_velocity.x" => {
                    spec.initial_linear_velocity.map(|v| serde_json::json!(v.x))
                }
                "physics.linear_velocity.y" => {
                    spec.initial_linear_velocity.map(|v| serde_json::json!(v.y))
                }
                "physics.linear_velocity.z" => {
                    spec.initial_linear_velocity.map(|v| serde_json::json!(v.z))
                }
                "physics.angular_velocity.x" => spec
                    .initial_angular_velocity
                    .map(|v| serde_json::json!(v.x)),
                "physics.angular_velocity.y" => spec
                    .initial_angular_velocity
                    .map(|v| serde_json::json!(v.y)),
                "physics.angular_velocity.z" => spec
                    .initial_angular_velocity
                    .map(|v| serde_json::json!(v.z)),
                "physics.suspension.rest_length" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.rest_length)),
                "physics.suspension.max_travel" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.max_travel)),
                "physics.suspension.stiffness" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.stiffness)),
                "physics.suspension.damping" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.damping)),
                "physics.suspension.wheel_radius" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.wheel_radius)),
                "physics.suspension.wheel_width" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.wheel_width)),
                "physics.suspension.max_steer_deg" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.max_steer_deg)),
                "physics.suspension.max_drive_torque" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.max_drive_torque)),
                "physics.suspension.max_brake_torque" => spec
                    .suspension
                    .as_ref()
                    .map(|s| serde_json::json!(s.max_brake_torque)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn lookup_field_provenance<'a>(
    index: &'a ProvenanceIndex,
    entity_id: &str,
    field_path: &str,
) -> Option<&'a vectis_protocol::SourceLocation> {
    index.lookup(entity_id, field_path).or_else(|| {
        if matches!(
            field_path,
            "rotation.qx" | "rotation.qy" | "rotation.qz" | "rotation.qw"
        ) {
            index.lookup(entity_id, "rotation")
        } else {
            None
        }
    })
}

fn check_source_stale(loc: &vectis_protocol::SourceLocation) -> bool {
    match fs::read(&loc.file) {
        Ok(bytes) => sha256_hex(&bytes) != loc.source_sha256,
        Err(_) => true,
    }
}

fn srgb_u8_to_linear(v: u8) -> f32 {
    let c = (v as f32) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn wrap_uv_coord(v: f64, wrap: TextureWrap) -> f64 {
    match wrap {
        TextureWrap::Repeat => v.rem_euclid(1.0),
        TextureWrap::ClampToEdge => v.clamp(0.0, 1.0),
        TextureWrap::MirroredRepeat => {
            let period = v.rem_euclid(2.0);
            if period <= 1.0 {
                period
            } else {
                2.0 - period
            }
        }
    }
}

fn sample_texture_nearest(
    tex: &LoadedTextureAsset,
    uv: [f32; 2],
    wrap_s: TextureWrap,
    wrap_t: TextureWrap,
) -> ([u32; 2], [u8; 4], [f32; 4]) {
    let w = tex.metadata.width;
    let h = tex.metadata.height;
    let u = wrap_uv_coord(f64::from(uv[0]), wrap_s);
    let v = wrap_uv_coord(f64::from(uv[1]), wrap_t);
    let tx = ((u * f64::from(w)).floor() as i64).clamp(0, i64::from(w) - 1) as u32;
    let ty = ((v * f64::from(h)).floor() as i64).clamp(0, i64::from(h) - 1) as u32;
    let off = ((ty as usize) * (w as usize) + (tx as usize)) * 4;
    let raw = [
        tex.rgba8_pixels[off],
        tex.rgba8_pixels[off + 1],
        tex.rgba8_pixels[off + 2],
        tex.rgba8_pixels[off + 3],
    ];
    let decoded = match tex.metadata.color_space {
        ColorSpace::Srgb => [
            srgb_u8_to_linear(raw[0]),
            srgb_u8_to_linear(raw[1]),
            srgb_u8_to_linear(raw[2]),
            (raw[3] as f32) / 255.0,
        ],
        ColorSpace::Linear => [
            (raw[0] as f32) / 255.0,
            (raw[1] as f32) / 255.0,
            (raw[2] as f32) / 255.0,
            (raw[3] as f32) / 255.0,
        ],
    };
    ([tx, ty], raw, decoded)
}

fn build_pixel_ray(
    view: &vectis_protocol::ViewManifest,
    x: u32,
    y: u32,
) -> Result<(DVec3, DVec3, DVec3, f64, f64), ProtocolError> {
    let ndc_x = ((f64::from(x) + 0.5) / f64::from(view.width)) * 2.0 - 1.0;
    let ndc_y = 1.0 - ((f64::from(y) + 0.5) / f64::from(view.height)) * 2.0;

    if let Some(ref p) = view.perspective_camera {
        p.validate()?;
        let eye = DVec3::from_array(p.eye);
        let target = DVec3::from_array(p.target);
        let forward = (target - eye).normalize();
        let up_hint = DVec3::new(f64::from(p.up[0]), f64::from(p.up[1]), f64::from(p.up[2]));
        let right = forward.cross(up_hint).normalize();
        let up = right.cross(forward).normalize();
        let tan_half_y = (0.5 * f64::from(p.fov_y_deg).to_radians()).tan();
        let aspect = f64::from(view.width) / f64::from(view.height);
        let tan_half_x = tan_half_y * aspect;
        let dir = (forward + right * (ndc_x * tan_half_x) + up * (ndc_y * tan_half_y)).normalize();
        return Ok((eye, dir, forward, f64::from(p.near), f64::from(p.far)));
    }

    let cam = view.effective_camera()?;
    let forward = DVec3::new(
        f64::from(cam.forward.x),
        f64::from(cam.forward.y),
        f64::from(cam.forward.z),
    )
    .normalize();
    let up_hint = DVec3::new(
        f64::from(cam.up.x),
        f64::from(cam.up.y),
        f64::from(cam.up.z),
    );
    let right = forward.cross(up_hint).normalize();
    let up = right.cross(forward).normalize();
    match cam.projection {
        Projection::Ortho { width, height } => {
            let origin = cam.position
                + right * (ndc_x * 0.5 * f64::from(width))
                + up * (ndc_y * 0.5 * f64::from(height));
            Ok((
                origin,
                forward,
                forward,
                f64::from(cam.near),
                f64::from(cam.far),
            ))
        }
        Projection::Perspective {
            vertical_fov_deg,
            aspect,
        } => {
            let tan_half_y = (0.5 * f64::from(vertical_fov_deg).to_radians()).tan();
            let tan_half_x = tan_half_y * f64::from(aspect);
            let dir =
                (forward + right * (ndc_x * tan_half_x) + up * (ndc_y * tan_half_y)).normalize();
            Ok((
                cam.position,
                dir,
                forward,
                f64::from(cam.near),
                f64::from(cam.far),
            ))
        }
    }
}

fn color_space_str(cs: ColorSpace) -> &'static str {
    match cs {
        ColorSpace::Srgb => "srgb",
        ColorSpace::Linear => "linear",
    }
}

fn alpha_mode_str(mode: AlphaMode) -> &'static str {
    match mode {
        AlphaMode::Opaque => "OPAQUE",
        AlphaMode::Mask => "MASK",
        AlphaMode::Blend => "BLEND",
    }
}

fn interpolate_vertex_color(colors: [[u8; 4]; 3], weights: [f64; 3]) -> [f32; 4] {
    std::array::from_fn(|i| {
        ((weights[0] * f64::from(colors[0][i])
            + weights[1] * f64::from(colors[1][i])
            + weights[2] * f64::from(colors[2][i]))
            / 255.0) as f32
    })
}

/// Per-pick asset cache shared between M23 material provenance and M28 shadow raycasting
/// so geometries, materials, and textures are loaded at most once per pick call.
struct PickAssetCache {
    build_dir: PathBuf,
    catalog: Option<AssetCatalogManifest>,
    geometries: BTreeMap<String, LoadedGeometryAsset>,
    materials: BTreeMap<String, MaterialAsset>,
    textures: BTreeMap<String, LoadedTextureAsset>,
}

impl PickAssetCache {
    fn new(snapshot: &SnapshotManifest) -> Self {
        let catalog = load_asset_catalog(&snapshot.build_dir, &snapshot.world_revision).ok();
        Self {
            build_dir: snapshot.build_dir.clone(),
            catalog,
            geometries: BTreeMap::new(),
            materials: BTreeMap::new(),
            textures: BTreeMap::new(),
        }
    }

    fn load_geometry(&mut self, hash: &str) -> Result<&LoadedGeometryAsset, ProtocolError> {
        if !self.geometries.contains_key(hash) {
            let loaded = load_and_validate_geometry_asset(&self.build_dir, hash)?;
            self.geometries.insert(hash.to_string(), loaded);
        }
        Ok(&self.geometries[hash])
    }

    fn load_material(&mut self, hash: &str) -> Result<&MaterialAsset, ProtocolError> {
        if !self.materials.contains_key(hash) {
            let (mat, _) = load_and_validate_material_asset(&self.build_dir, hash)?;
            self.materials.insert(hash.to_string(), mat);
        }
        Ok(&self.materials[hash])
    }

    fn load_texture(&mut self, hash: &str) -> Result<&LoadedTextureAsset, ProtocolError> {
        if !self.textures.contains_key(hash) {
            let loaded = load_and_validate_texture_asset(&self.build_dir, hash)?;
            self.textures.insert(hash.to_string(), loaded);
        }
        Ok(&self.textures[hash])
    }
}

struct SurfaceLightInputs {
    world_hit_position: DVec3,
    shading_normal: DVec3,
    geometric_normal: DVec3,
    view_dir: DVec3,
    base_rgb: [f64; 3],
    metallic: f64,
    roughness: f64,
}

fn fallback_tangent_dvec3(n: DVec3) -> DVec3 {
    let helper = if n.x.abs() < 0.9 {
        DVec3::new(1.0, 0.0, 0.0)
    } else {
        DVec3::new(0.0, 1.0, 0.0)
    };
    let t = helper - n * n.dot(helper);
    let len_sq = t.length_squared();
    if len_sq > 1e-16 {
        t * (1.0 / len_sq.sqrt())
    } else {
        DVec3::new(1.0, 0.0, 0.0)
    }
}

/// Resolve M23 pixel-to-material, geometry, UV, texture channel, and KDL layer provenance
/// by casting the exact view pixel ray against the winning entity's transformed `GeometryAsset`.
/// Also returns exact f64 hit position, shading normal, view direction, and PBR material
/// parameters for M28 pixel-to-light provenance reuse.
fn resolve_material_provenance(
    snapshot: &SnapshotManifest,
    view: &vectis_protocol::ViewManifest,
    entity: &SnapshotEntityRecord,
    x: u32,
    y: u32,
    provenance_index: &ProvenanceIndex,
    cache: &mut PickAssetCache,
) -> Result<(Option<MaterialProvenance>, Option<SurfaceLightInputs>), ProtocolError> {
    let Some(binding) = cache
        .catalog
        .as_ref()
        .and_then(|cat| cat.assets.get(&entity.asset))
        .cloned()
    else {
        return Ok((None, None));
    };

    let hx = entity.half_extents.x;
    let hy = entity.half_extents.y;
    let hz = entity.half_extents.z;
    if hx.abs() <= 1e-12 || hy.abs() <= 1e-12 || hz.abs() <= 1e-12 {
        return Ok((None, None));
    }

    let (ray_origin, ray_dir, cam_forward, near, far) = build_pixel_ray(view, x, y)?;
    let cos_fwd = ray_dir.dot(cam_forward);
    if !cos_fwd.is_finite() || cos_fwd <= 1e-9 {
        return Ok((None, None));
    }
    let min_t = near / cos_fwd;
    let max_t = far / cos_fwd;

    let q = snapshot.entity_quat(&entity.entity_id);
    let inv_q = q.conjugate();
    let o_rot = inv_q.rotate_vec3(ray_origin - entity.position);
    let d_rot = inv_q.rotate_vec3(ray_dir);
    let local_origin = DVec3::new(o_rot.x / hx, o_rot.y / hy, o_rot.z / hz);
    let local_dir = DVec3::new(d_rot.x / hx, d_rot.y / hy, d_rot.z / hz);

    // Ensure geometry and needed materials are cached before borrowing geometry.
    cache.load_geometry(&binding.geometry_hash)?;
    for mat_hash in &binding.submesh_materials {
        cache.load_material(mat_hash)?;
    }

    struct TriHit {
        t: f64,
        submesh_index: usize,
        triangle_index: u32,
        uv0: [f32; 2],
        uv1: [f32; 2],
        color: [f32; 4],
        local_normal: DVec3,
        local_tangent: [f64; 4],
        is_front_face: bool,
    }

    let mut best: Option<TriHit> = None;

    let submesh_count = cache.geometries[&binding.geometry_hash]
        .asset
        .submeshes
        .len();
    for submesh_index in 0..submesh_count {
        let (local_bounds, first_index, index_count) = {
            let sm = &cache.geometries[&binding.geometry_hash].asset.submeshes[submesh_index];
            (sm.local_bounds, sm.first_index, sm.index_count)
        };
        let cur_max = best.as_ref().map_or(max_t, |b| b.t);
        if local_bounds
            .intersect_ray(local_origin, local_dir, cur_max)
            .is_none()
        {
            continue;
        }
        let Some(mat_hash) = binding.submesh_materials.get(submesh_index) else {
            continue;
        };
        let (alpha_mode, alpha_cutoff, base_alpha_factor, base_color_tex) = {
            let mat = &cache.materials[mat_hash];
            (
                mat.alpha_mode,
                mat.alpha_cutoff,
                mat.base_color_factor[3],
                mat.base_color_texture.clone(),
            )
        };
        // The blended color pass leaves the opaque depth and ID buffers intact.
        if alpha_mode == AlphaMode::Blend {
            continue;
        }
        if alpha_mode == AlphaMode::Mask {
            if let Some(ref bc_tex) = base_color_tex {
                cache.load_texture(&bc_tex.texture_hash)?;
            }
        }

        let geom = &cache.geometries[&binding.geometry_hash].asset;
        let start = first_index as usize;
        let end = start + index_count as usize;
        for (tri_local, tri) in geom.indices[start..end]
            .as_chunks::<3>()
            .0
            .iter()
            .enumerate()
        {
            let v0 = &geom.vertices[tri[0] as usize];
            let v1 = &geom.vertices[tri[1] as usize];
            let v2 = &geom.vertices[tri[2] as usize];

            let p0 = DVec3::new(
                f64::from(v0.position[0]),
                f64::from(v0.position[1]),
                f64::from(v0.position[2]),
            );
            let p1 = DVec3::new(
                f64::from(v1.position[0]),
                f64::from(v1.position[1]),
                f64::from(v1.position[2]),
            );
            let p2 = DVec3::new(
                f64::from(v2.position[0]),
                f64::from(v2.position[1]),
                f64::from(v2.position[2]),
            );

            let e1 = p1 - p0;
            let e2 = p2 - p0;
            let pvec = local_dir.cross(e2);
            let det = e1.dot(pvec);
            // Match DX12 `D3D12_CULL_MODE_NONE`: accept both triangle windings so the nearest
            // surface wins depth just like the GPU rasterizer (including `builtin:box`).
            if det.abs() <= 1e-12 {
                continue;
            }
            let inv_det = 1.0 / det;
            let tvec = local_origin - p0;
            let u_bary = tvec.dot(pvec) * inv_det;
            if !(-1e-6..=1.0 + 1e-6).contains(&u_bary) {
                continue;
            }
            let qvec = tvec.cross(e1);
            let v_bary = local_dir.dot(qvec) * inv_det;
            if v_bary < -1e-6 || u_bary + v_bary > 1.0 + 1e-6 {
                continue;
            }
            let t = e2.dot(qvec) * inv_det;
            let limit = best.as_ref().map_or(max_t, |b| b.t);
            if !t.is_finite() || t < min_t || t > max_t || t >= limit {
                continue;
            }

            let w1 = u_bary.clamp(0.0, 1.0);
            let w2 = v_bary.clamp(0.0, 1.0);
            let w0 = (1.0 - w1 - w2).clamp(0.0, 1.0);
            let wsum = (w0 + w1 + w2).max(1e-12);
            let (b0, b1, b2) = (w0 / wsum, w1 / wsum, w2 / wsum);

            let uv0 = [
                (b0 * f64::from(v0.uv0[0]) + b1 * f64::from(v1.uv0[0]) + b2 * f64::from(v2.uv0[0]))
                    as f32,
                (b0 * f64::from(v0.uv0[1]) + b1 * f64::from(v1.uv0[1]) + b2 * f64::from(v2.uv0[1]))
                    as f32,
            ];
            let uv1 = [
                (b0 * f64::from(v0.uv1[0]) + b1 * f64::from(v1.uv1[0]) + b2 * f64::from(v2.uv1[0]))
                    as f32,
                (b0 * f64::from(v0.uv1[1]) + b1 * f64::from(v1.uv1[1]) + b2 * f64::from(v2.uv1[1]))
                    as f32,
            ];

            let color = interpolate_vertex_color([v0.color, v1.color, v2.color], [b0, b1, b2]);
            // Respect glTF 2.0 MASK alpha cutoff (`alpha < alphaCutoff` discarded, `>=` kept).
            if alpha_mode == AlphaMode::Mask {
                let mut alpha = base_alpha_factor * color[3];
                if let Some(ref bc_tex) = base_color_tex {
                    let tex = &cache.textures[&bc_tex.texture_hash];
                    let sample_uv = if bc_tex.uv_set == 1 { uv1 } else { uv0 };
                    let (_xy, raw_rgba, _lin) = sample_texture_nearest(
                        tex,
                        sample_uv,
                        bc_tex.sampler.wrap_s,
                        bc_tex.sampler.wrap_t,
                    );
                    alpha *= (raw_rgba[3] as f32) / 255.0;
                }
                if alpha < alpha_cutoff {
                    continue;
                }
            }

            let local_normal = DVec3::new(
                b0 * f64::from(v0.normal[0])
                    + b1 * f64::from(v1.normal[0])
                    + b2 * f64::from(v2.normal[0]),
                b0 * f64::from(v0.normal[1])
                    + b1 * f64::from(v1.normal[1])
                    + b2 * f64::from(v2.normal[1]),
                b0 * f64::from(v0.normal[2])
                    + b1 * f64::from(v1.normal[2])
                    + b2 * f64::from(v2.normal[2]),
            );
            let local_tangent = [
                b0 * f64::from(v0.tangent[0])
                    + b1 * f64::from(v1.tangent[0])
                    + b2 * f64::from(v2.tangent[0]),
                b0 * f64::from(v0.tangent[1])
                    + b1 * f64::from(v1.tangent[1])
                    + b2 * f64::from(v2.tangent[1]),
                b0 * f64::from(v0.tangent[2])
                    + b1 * f64::from(v1.tangent[2])
                    + b2 * f64::from(v2.tangent[2]),
                if (b0 * f64::from(v0.tangent[3])
                    + b1 * f64::from(v1.tangent[3])
                    + b2 * f64::from(v2.tangent[3]))
                    < 0.0
                {
                    -1.0
                } else {
                    1.0
                },
            ];

            best = Some(TriHit {
                t,
                submesh_index,
                triangle_index: (first_index / 3) + (tri_local as u32),
                uv0,
                uv1,
                color,
                local_normal,
                local_tangent,
                is_front_face: det > 0.0,
            });
        }
    }

    let Some(hit) = best else {
        return Ok((None, None));
    };

    let mat_hash = &binding.submesh_materials[hit.submesh_index];
    let mat = cache.materials[mat_hash].clone();
    let src_info = binding.submesh_material_sources.get(hit.submesh_index);

    let shared_orm = mat
        .metallic_roughness_texture
        .as_ref()
        .map(|b| b.texture_hash.as_str())
        .is_some()
        && mat
            .metallic_roughness_texture
            .as_ref()
            .map(|b| b.texture_hash.as_str())
            == mat
                .occlusion_texture
                .as_ref()
                .map(|b| b.texture_hash.as_str());

    let mut textures = Vec::new();
    let mut base_rgb = std::array::from_fn(|i| {
        f64::from(mat.base_color_factor[i]) * f64::from(entity.color[i]) * f64::from(hit.color[i])
    });
    let mut metallic = f64::from(mat.metallic_factor);
    let mut roughness = f64::from(mat.roughness_factor);
    let mut normal_map_sample: Option<[f64; 3]> = None;

    for (slot_name, tb) in mat.all_texture_bindings() {
        cache.load_texture(&tb.texture_hash)?;
        let tex = &cache.textures[&tb.texture_hash];
        let sample_uv = if tb.uv_set == 1 { hit.uv1 } else { hit.uv0 };
        let (texel_xy, sampled_rgba8, decoded_linear) =
            sample_texture_nearest(tex, sample_uv, tb.sampler.wrap_s, tb.sampler.wrap_t);
        match slot_name {
            "baseColorTexture" => {
                base_rgb[0] *= f64::from(decoded_linear[0]);
                base_rgb[1] *= f64::from(decoded_linear[1]);
                base_rgb[2] *= f64::from(decoded_linear[2]);
            }
            "metallicRoughnessTexture" => {
                roughness *= f64::from(decoded_linear[1]);
                metallic *= f64::from(decoded_linear[2]);
            }
            "normalTexture" => {
                normal_map_sample = Some([
                    f64::from(decoded_linear[0]) * 2.0 - 1.0,
                    f64::from(decoded_linear[1]) * 2.0 - 1.0,
                    f64::from(decoded_linear[2]) * 2.0 - 1.0,
                ]);
            }
            _ => {}
        }
        let slot_src = src_info.and_then(|s| s.texture_slots.iter().find(|t| t.slot == slot_name));
        let channel_roles = slot_src
            .map(|s| s.channel_roles.clone())
            .unwrap_or_else(|| texture_slot_channel_roles(slot_name, shared_orm).to_string());
        textures.push(PickTextureSlotProvenance {
            slot: slot_name.to_string(),
            source_uri: slot_src.map(|s| s.source_uri.clone()),
            resolved_path: slot_src.map(|s| s.resolved_path.clone()),
            texture_hash: tb.texture_hash.clone(),
            color_space: color_space_str(tb.color_space).to_string(),
            tex_coord: tb.uv_set,
            uv: sample_uv,
            texel_xy,
            dimensions: [tex.metadata.width, tex.metadata.height],
            channel_roles,
            sampled_rgba8,
            decoded_linear,
        });
    }

    // Reconstruct world-space geometric & shading normal verbatim with `shaders/city.hlsl`.
    let n_scaled = DVec3::new(
        hit.local_normal.x / hx,
        hit.local_normal.y / hy,
        hit.local_normal.z / hz,
    );
    let n_rot = q.rotate_vec3(n_scaled);
    let mut geom_n = if n_rot.length_squared() > 1e-16 {
        n_rot.normalize()
    } else {
        (-ray_dir).normalize()
    };
    let t_raw = q.rotate_vec3(DVec3::new(
        hit.local_tangent[0] * hx,
        hit.local_tangent[1] * hy,
        hit.local_tangent[2] * hz,
    ));
    let t_orth = t_raw - geom_n * geom_n.dot(t_raw);
    let mut t_vec = if t_orth.length_squared() > 1e-12 {
        t_orth.normalize()
    } else {
        fallback_tangent_dvec3(geom_n)
    };
    let mut b_vec = geom_n.cross(t_vec) * hit.local_tangent[3];
    if !hit.is_front_face && mat.double_sided {
        geom_n = geom_n * -1.0;
        t_vec = t_vec * -1.0;
        b_vec = b_vec * -1.0;
    }
    let shading_normal = if let Some(mut n_ts) = normal_map_sample {
        n_ts[0] *= f64::from(mat.normal_scale);
        n_ts[1] *= f64::from(mat.normal_scale);
        let world_n = t_vec * n_ts[0] + b_vec * n_ts[1] + geom_n * n_ts[2];
        if world_n.length_squared() > 1e-12 {
            world_n.normalize()
        } else {
            geom_n
        }
    } else {
        geom_n
    };

    let world_hit_position = ray_origin + ray_dir * hit.t;
    let view_dir = (-ray_dir).normalize();
    let surface = SurfaceLightInputs {
        world_hit_position,
        shading_normal,
        geometric_normal: geom_n,
        view_dir,
        base_rgb,
        metallic: metallic.clamp(0.0, 1.0),
        roughness: roughness.clamp(0.0, 1.0),
    };

    let asset_provenance = provenance_index.lookup(&entity.entity_id, "asset").cloned();
    let asset_source_stale = asset_provenance.as_ref().is_some_and(check_source_stale);

    let material_provenance = MaterialProvenance {
        asset: entity.asset.clone(),
        geometry_hash: binding.geometry_hash.clone(),
        submesh_index: hit.submesh_index,
        triangle_index: hit.triangle_index,
        material_hash: mat_hash.clone(),
        material_name: src_info.and_then(|s| s.material_name.clone()),
        alpha_mode: alpha_mode_str(mat.alpha_mode).to_string(),
        alpha_cutoff: mat.alpha_cutoff,
        double_sided: mat.double_sided,
        base_color_factor: mat.base_color_factor,
        metallic_factor: mat.metallic_factor,
        roughness_factor: mat.roughness_factor,
        normal_scale: mat.normal_scale,
        occlusion_strength: mat.occlusion_strength,
        emissive_factor: mat.emissive_factor,
        emissive_strength: mat.emissive_strength,
        world_hit_position,
        uv0: hit.uv0,
        uv1: hit.uv1,
        textures,
        asset_provenance,
        asset_source_stale,
    };

    Ok((Some(material_provenance), Some(surface)))
}

fn aabb_union(a: Aabb64, b: Aabb64) -> Aabb64 {
    Aabb64 {
        min: a.min.min(b.min),
        max: a.max.max(b.max),
    }
}

struct ShadowBvhNode {
    bounds: Aabb64,
    left: usize,
    right: usize,
    start: usize,
    count: usize,
}

/// Lightweight AABB BVH over snapshot entities for fast M28 shadow raycasting.
struct ShadowEntityBvh {
    nodes: Vec<ShadowBvhNode>,
    order: Vec<usize>,
    bounds: Vec<Aabb64>,
}

impl ShadowEntityBvh {
    fn build(snapshot: &SnapshotManifest) -> Self {
        let bounds: Vec<Aabb64> = snapshot
            .entities
            .iter()
            .map(|e| {
                let obb_bounds = snapshot.entity_obb(e).world_aabb();
                aabb_union(e.aabb, obb_bounds)
            })
            .collect();
        let mut order: Vec<usize> = (0..bounds.len()).collect();
        let mut nodes = Vec::with_capacity(bounds.len().saturating_mul(2).max(1));
        if !order.is_empty() {
            Self::build_node(&bounds, &mut order, &mut nodes, 0, bounds.len());
        }
        Self {
            nodes,
            order,
            bounds,
        }
    }

    fn build_node(
        bounds: &[Aabb64],
        order: &mut [usize],
        nodes: &mut Vec<ShadowBvhNode>,
        start: usize,
        count: usize,
    ) -> usize {
        let mut node_bounds = bounds[order[start]];
        let mut cmin = node_bounds.center();
        let mut cmax = cmin;
        for &idx in &order[start + 1..start + count] {
            let b = bounds[idx];
            node_bounds = aabb_union(node_bounds, b);
            let c = b.center();
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }

        let node_idx = nodes.len();
        if count <= 4 {
            nodes.push(ShadowBvhNode {
                bounds: node_bounds,
                left: 0,
                right: 0,
                start,
                count,
            });
            return node_idx;
        }

        let extent = cmax - cmin;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        let axis_coord = |idx: usize| -> f64 {
            let c = bounds[idx].center();
            match axis {
                0 => c.x,
                1 => c.y,
                _ => c.z,
            }
        };
        let mid = count / 2;
        order[start..start + count]
            .select_nth_unstable_by(mid, |&a, &b| axis_coord(a).total_cmp(&axis_coord(b)));

        nodes.push(ShadowBvhNode {
            bounds: node_bounds,
            left: 0,
            right: 0,
            start,
            count: 0,
        });
        let left = Self::build_node(bounds, order, nodes, start, mid);
        let right = Self::build_node(bounds, order, nodes, start + mid, count - mid);
        nodes[node_idx].left = left;
        nodes[node_idx].right = right;
        node_idx
    }

    fn query_ray(&self, origin: DVec3, dir: DVec3, max_t: f64) -> Vec<(f64, usize)> {
        if self.nodes.is_empty() || max_t <= 0.0 {
            return Vec::new();
        }
        let mut out = Vec::new();
        let mut stack = vec![0usize];
        while let Some(node_idx) = stack.pop() {
            let node = &self.nodes[node_idx];
            if node.bounds.intersect_ray(origin, dir, max_t).is_none() {
                continue;
            }
            if node.count > 0 {
                for &entity_idx in &self.order[node.start..node.start + node.count] {
                    if let Some(t) = self.bounds[entity_idx].intersect_ray(origin, dir, max_t) {
                        out.push((t, entity_idx));
                    }
                }
            } else {
                stack.push(node.right);
                stack.push(node.left);
            }
        }
        out.sort_by(|a, b| a.0.total_cmp(&b.0));
        out
    }
}

struct SceneShadowRaycaster<'a> {
    snapshot: &'a SnapshotManifest,
    bvh: ShadowEntityBvh,
    cache: &'a mut PickAssetCache,
}

impl<'a> SceneShadowRaycaster<'a> {
    fn new(snapshot: &'a SnapshotManifest, cache: &'a mut PickAssetCache) -> Self {
        let bvh = ShadowEntityBvh::build(snapshot);
        Self {
            snapshot,
            bvh,
            cache,
        }
    }

    fn is_occluded(
        &mut self,
        origin: DVec3,
        dir: DVec3,
        t_min: f64,
        t_max: f64,
        ignore_entity: Option<&str>,
    ) -> Result<bool, ProtocolError> {
        if !t_max.is_finite() || t_max <= t_min {
            return Ok(false);
        }
        let candidates = self.bvh.query_ray(origin, dir, t_max);
        for (_, entity_idx) in candidates {
            let cand = &self.snapshot.entities[entity_idx];
            if ignore_entity.is_some_and(|ig| ig == cand.entity_id) {
                continue;
            }
            let binding = self
                .cache
                .catalog
                .as_ref()
                .and_then(|cat| cat.assets.get(&cand.asset))
                .cloned();
            if let Some(binding) = binding {
                let hx = cand.half_extents.x;
                let hy = cand.half_extents.y;
                let hz = cand.half_extents.z;
                if hx.abs() <= 1e-12 || hy.abs() <= 1e-12 || hz.abs() <= 1e-12 {
                    continue;
                }
                let inv_q = self.snapshot.entity_quat(&cand.entity_id).conjugate();
                let o_rot = inv_q.rotate_vec3(origin - cand.position);
                let d_rot = inv_q.rotate_vec3(dir);
                let local_origin = DVec3::new(o_rot.x / hx, o_rot.y / hy, o_rot.z / hz);
                let local_dir = DVec3::new(d_rot.x / hx, d_rot.y / hy, d_rot.z / hz);

                self.cache.load_geometry(&binding.geometry_hash)?;
                let submesh_count = self.cache.geometries[&binding.geometry_hash]
                    .asset
                    .submeshes
                    .len();
                for submesh_index in 0..submesh_count {
                    let (local_bounds, first_index, index_count) = {
                        let sm = &self.cache.geometries[&binding.geometry_hash]
                            .asset
                            .submeshes[submesh_index];
                        (sm.local_bounds, sm.first_index, sm.index_count)
                    };
                    if local_bounds
                        .intersect_ray(local_origin, local_dir, t_max)
                        .is_none()
                    {
                        continue;
                    }
                    let (alpha_mode, alpha_cutoff, base_alpha_factor, base_color_tex) =
                        if let Some(mat_hash) = binding.submesh_materials.get(submesh_index) {
                            self.cache.load_material(mat_hash)?;
                            let mat = &self.cache.materials[mat_hash];
                            (
                                mat.alpha_mode,
                                mat.alpha_cutoff,
                                mat.base_color_factor[3],
                                mat.base_color_texture.clone(),
                            )
                        } else {
                            (AlphaMode::Opaque, 0.5, 1.0, None)
                        };
                    if alpha_mode == AlphaMode::Blend {
                        continue;
                    }
                    if alpha_mode == AlphaMode::Mask {
                        if let Some(ref bc_tex) = base_color_tex {
                            self.cache.load_texture(&bc_tex.texture_hash)?;
                        }
                    }

                    let geom = &self.cache.geometries[&binding.geometry_hash].asset;
                    let start = first_index as usize;
                    let end = start + index_count as usize;
                    for tri in geom.indices[start..end].as_chunks::<3>().0 {
                        let v0 = &geom.vertices[tri[0] as usize];
                        let v1 = &geom.vertices[tri[1] as usize];
                        let v2 = &geom.vertices[tri[2] as usize];

                        let p0 = DVec3::new(
                            f64::from(v0.position[0]),
                            f64::from(v0.position[1]),
                            f64::from(v0.position[2]),
                        );
                        let p1 = DVec3::new(
                            f64::from(v1.position[0]),
                            f64::from(v1.position[1]),
                            f64::from(v1.position[2]),
                        );
                        let p2 = DVec3::new(
                            f64::from(v2.position[0]),
                            f64::from(v2.position[1]),
                            f64::from(v2.position[2]),
                        );
                        let e1 = p1 - p0;
                        let e2 = p2 - p0;
                        let pvec = local_dir.cross(e2);
                        let det = e1.dot(pvec);
                        if det.abs() <= 1e-12 {
                            continue;
                        }
                        let inv_det = 1.0 / det;
                        let tvec = local_origin - p0;
                        let u_bary = tvec.dot(pvec) * inv_det;
                        if !(-1e-6..=1.0 + 1e-6).contains(&u_bary) {
                            continue;
                        }
                        let qvec = tvec.cross(e1);
                        let v_bary = local_dir.dot(qvec) * inv_det;
                        if v_bary < -1e-6 || u_bary + v_bary > 1.0 + 1e-6 {
                            continue;
                        }
                        let t = e2.dot(qvec) * inv_det;
                        if !t.is_finite() || t < t_min || t > t_max {
                            continue;
                        }

                        if alpha_mode == AlphaMode::Mask {
                            let w1 = u_bary.clamp(0.0, 1.0);
                            let w2 = v_bary.clamp(0.0, 1.0);
                            let w0 = (1.0 - w1 - w2).clamp(0.0, 1.0);
                            let wsum = (w0 + w1 + w2).max(1e-12);
                            let (b0, b1, b2) = (w0 / wsum, w1 / wsum, w2 / wsum);
                            let uv0 = [
                                (b0 * f64::from(v0.uv0[0])
                                    + b1 * f64::from(v1.uv0[0])
                                    + b2 * f64::from(v2.uv0[0]))
                                    as f32,
                                (b0 * f64::from(v0.uv0[1])
                                    + b1 * f64::from(v1.uv0[1])
                                    + b2 * f64::from(v2.uv0[1]))
                                    as f32,
                            ];
                            let uv1 = [
                                (b0 * f64::from(v0.uv1[0])
                                    + b1 * f64::from(v1.uv1[0])
                                    + b2 * f64::from(v2.uv1[0]))
                                    as f32,
                                (b0 * f64::from(v0.uv1[1])
                                    + b1 * f64::from(v1.uv1[1])
                                    + b2 * f64::from(v2.uv1[1]))
                                    as f32,
                            ];
                            let color = interpolate_vertex_color(
                                [v0.color, v1.color, v2.color],
                                [b0, b1, b2],
                            );
                            let mut alpha = base_alpha_factor * color[3];
                            if let Some(ref bc_tex) = base_color_tex {
                                let tex = &self.cache.textures[&bc_tex.texture_hash];
                                let sample_uv = if bc_tex.uv_set == 1 { uv1 } else { uv0 };
                                let (_xy, raw_rgba, _lin) = sample_texture_nearest(
                                    tex,
                                    sample_uv,
                                    bc_tex.sampler.wrap_s,
                                    bc_tex.sampler.wrap_t,
                                );
                                alpha *= (raw_rgba[3] as f32) / 255.0;
                            }
                            if alpha < alpha_cutoff {
                                continue;
                            }
                        }

                        return Ok(true);
                    }
                }
            } else if let Some(hit) = self
                .snapshot
                .entity_obb(cand)
                .intersect_ray(origin, dir, t_max)
            {
                if hit.t >= t_min && hit.t <= t_max {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

fn luminance_rec709_f64(rgb: [f64; 3]) -> f64 {
    0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
}

fn smoothstep_f64(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact M25 Frostbite / glTF `KHR_lights_punctual` smooth-window distance attenuation.
fn frostbite_distance_attenuation_f64(dist_sq: f64, range: f64, source_radius: f64) -> f64 {
    let inv_range_sq = 1.0 / (range * range);
    let factor = dist_sq * inv_range_sq;
    let falloff = (1.0 - factor * factor).clamp(0.0, 1.0);
    let denom = dist_sq.max((source_radius * source_radius).max(0.01));
    (falloff * falloff) / denom
}

/// Exact M25 smooth quadratic angular spot cone attenuation.
fn spot_cone_attenuation_f64(
    light_to_surface_dir: DVec3,
    spot_dir: DVec3,
    inner_cone_deg: f64,
    outer_cone_deg: f64,
) -> f64 {
    let cos_inner = inner_cone_deg.to_radians().cos();
    let cos_outer = outer_cone_deg.to_radians().cos();
    let inv_cos_delta = 1.0 / (cos_inner - cos_outer).max(1e-4);
    let cos_theta = light_to_surface_dir.normalize().dot(spot_dir.normalize());
    let t = ((cos_theta - cos_outer) * inv_cos_delta).clamp(0.0, 1.0);
    t * t
}

/// Exact float64 Cook-Torrance GGX direct BRDF matching `shaders/city.hlsl::shade` and
/// `tools/verify_v05.py::cook_torrance_ggx_direct_f64`.
fn cook_torrance_ggx_direct_f64(
    base_rgb: [f64; 3],
    metallic: f64,
    roughness: f64,
    normal: DVec3,
    view_dir: DVec3,
    light_dir: DVec3,
    radiance_rgb: [f64; 3],
) -> [f64; 3] {
    let n = normal.normalize();
    let v = view_dir.normalize();
    let l = light_dir.normalize();
    let nl = n.dot(l).clamp(0.0, 1.0);
    if nl <= 0.0 {
        return [0.0, 0.0, 0.0];
    }
    let nv = n.dot(v).clamp(0.0, 1.0).max(0.001);
    let hv = l + v;
    let hv_len = hv.length();
    if hv_len < 1e-8 {
        return [0.0, 0.0, 0.0];
    }
    let h = hv * (1.0 / hv_len);
    let nh = n.dot(h).clamp(0.0, 1.0);
    let vh = v.dot(h).clamp(0.0, 1.0);

    let a = (roughness * roughness).max(0.0025);
    let a2 = (a * a).clamp(6.25e-6, 1.0);
    let denom = nh * nh * (a2 - 1.0) + 1.0;
    let d_term = a2 / (std::f64::consts::PI * (denom * denom).max(1e-11));
    let g_denom = nl * (nv * nv * (1.0 - a2) + a2).sqrt() + nv * (nl * nl * (1.0 - a2) + a2).sqrt();
    let g_vis = 0.5 / g_denom.max(0.0001);
    let pow5 = (1.0 - vh).powi(5);

    let mut out = [0.0_f64; 3];
    for c in 0..3 {
        let f0 = 0.04 + (base_rgb[c] - 0.04) * metallic;
        let f_term = f0 + (1.0 - f0) * pow5;
        let diff = base_rgb[c] * (1.0 - metallic) * (1.0 - f_term) / std::f64::consts::PI;
        let spec = f_term * d_term * g_vis;
        out[c] = (diff + spec) * nl * radiance_rgb[c];
    }
    out
}

fn read_gpu_shadow_mask_pixel(
    view: &vectis_protocol::ViewManifest,
    x: u32,
    y: u32,
) -> Option<[f32; 4]> {
    let path = view.extra_channels.get("shadow_mask")?;
    let bytes = fs::read(path).ok()?;
    let expected = (view.width as usize)
        .checked_mul(view.height as usize)?
        .checked_mul(16)?;
    if bytes.len() != expected {
        return None;
    }
    let off = ((y as usize) * (view.width as usize) + (x as usize)) * 16;
    let r = f32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
    let g = f32::from_le_bytes(bytes[off + 4..off + 8].try_into().ok()?);
    let b = f32::from_le_bytes(bytes[off + 8..off + 12].try_into().ok()?);
    let a = f32::from_le_bytes(bytes[off + 12..off + 16].try_into().ok()?);
    Some([r, g, b, a])
}

fn fallback_surface_for_entity(
    snapshot: &SnapshotManifest,
    view: &vectis_protocol::ViewManifest,
    entity: &SnapshotEntityRecord,
    x: u32,
    y: u32,
) -> Result<SurfaceLightInputs, ProtocolError> {
    let (ray_origin, ray_dir, cam_forward, near, far) = build_pixel_ray(view, x, y)?;
    let cos_fwd = ray_dir.dot(cam_forward).max(1e-9);
    let max_t = far / cos_fwd;
    let min_t = near / cos_fwd;
    let (world_hit_position, normal) = if let Some(hit) = snapshot
        .entity_obb(entity)
        .intersect_ray(ray_origin, ray_dir, max_t)
    {
        if hit.t >= min_t {
            (hit.point, hit.normal.normalize())
        } else {
            (entity.position, (-ray_dir).normalize())
        }
    } else if let Some(hit) = entity
        .aabb
        .intersect_ray_with_normal(ray_origin, ray_dir, max_t)
    {
        (hit.point, hit.normal.normalize())
    } else {
        (entity.position, (-ray_dir).normalize())
    };
    Ok(SurfaceLightInputs {
        world_hit_position,
        shading_normal: normal,
        geometric_normal: normal,
        view_dir: (-ray_dir).normalize(),
        base_rgb: [
            f64::from(entity.color[0]),
            f64::from(entity.color[1]),
            f64::from(entity.color[2]),
        ],
        metallic: 0.0,
        roughness: 0.5,
    })
}

fn lookup_light_color_provenance(
    index: &ProvenanceIndex,
    light_id: &str,
) -> Option<SourceLocation> {
    index
        .lookup(light_id, "color")
        .or_else(|| index.lookup(light_id, "color.r"))
        .or_else(|| index.lookup(light_id, "color.g"))
        .or_else(|| index.lookup(light_id, "color.b"))
        .cloned()
}

fn lookup_light_position_provenance(
    index: &ProvenanceIndex,
    light_id: &str,
) -> Option<SourceLocation> {
    index
        .lookup(light_id, "position")
        .or_else(|| index.lookup(light_id, "position.x"))
        .or_else(|| index.lookup(light_id, "position.y"))
        .or_else(|| index.lookup(light_id, "position.z"))
        .cloned()
}

/// Resolve M28 pixel-to-lighting provenance for a picked surface pixel when the snapshot
/// contains one or more local lights.
fn resolve_light_provenance(
    snapshot: &SnapshotManifest,
    view: &vectis_protocol::ViewManifest,
    surface: &SurfaceLightInputs,
    x: u32,
    y: u32,
    provenance_index: &ProvenanceIndex,
    cache: &mut PickAssetCache,
) -> Result<LightProvenance, ProtocolError> {
    let mut raycaster = SceneShadowRaycaster::new(snapshot, cache);
    let bias_n = if surface.shading_normal.dot(surface.geometric_normal) > 0.1 {
        surface.shading_normal
    } else {
        surface.geometric_normal
    };

    // 1. Evaluate sun visibility & direct solar radiance matching `shaders/city.hlsl::shade`.
    let az = snapshot.sun_angle_deg[0].to_radians();
    let el = snapshot.sun_angle_deg[1].to_radians();
    let sun_dir = DVec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()).normalize();
    let daylight = if snapshot.timings_ms.rendering.physical_sky {
        let t = smoothstep_f64(0.03, 0.77, sun_dir.y);
        let s = smoothstep_f64(-0.01, 0.12, sun_dir.y);
        [
            (4.2 + (4.1 - 4.2) * t) * s,
            (1.27 + (3.66 - 1.27) * t) * s,
            (0.55 + (3.25 - 0.55) * t) * s,
        ]
    } else {
        let s = smoothstep_f64(-0.08, -0.001, sun_dir.y);
        [3.75 * s, 3.4 * s, 3.05 * s]
    };
    let sun_above_horizon = daylight.iter().any(|&c| c > 1e-12);
    let sun_nl = surface.shading_normal.dot(sun_dir);
    let sun_visibility = if sun_above_horizon && sun_nl > 0.0 {
        let sun_origin = surface.world_hit_position + bias_n * 0.01;
        let occluded = raycaster.is_occluded(sun_origin, sun_dir, 1e-4, 8192.0, None)?;
        if occluded {
            0.0_f32
        } else {
            1.0_f32
        }
    } else {
        0.0_f32
    };
    let sun_rad_f64 = if sun_visibility > 0.0 {
        let scaled_daylight = [
            daylight[0] * f64::from(sun_visibility),
            daylight[1] * f64::from(sun_visibility),
            daylight[2] * f64::from(sun_visibility),
        ];
        cook_torrance_ggx_direct_f64(
            surface.base_rgb,
            surface.metallic,
            surface.roughness,
            surface.shading_normal,
            surface.view_dir,
            sun_dir,
            scaled_daylight,
        )
    } else {
        [0.0, 0.0, 0.0]
    };
    let sun_radiance_rgb = [
        sun_rad_f64[0] as f32,
        sun_rad_f64[1] as f32,
        sun_rad_f64[2] as f32,
    ];

    // 2. Evaluate all enabled local lights in range with exact Frostbite + spot + GGX + shadows.
    struct ScoredContributor {
        contributor: PickLightContributor,
        shadowed_luma: f64,
        unshadowed_luma: f64,
    }

    let mut source_hashes = BTreeMap::<PathBuf, Option<String>>::new();
    let mut is_stale = |loc: &SourceLocation| -> bool {
        let digest = source_hashes
            .entry(loc.file.clone())
            .or_insert_with(|| fs::read(&loc.file).ok().map(|v| sha256_hex(&v)));
        digest.as_ref() != Some(&loc.source_sha256)
    };

    let mut scored = Vec::new();
    let mut total_local_f64 = [0.0_f64; 3];
    let mut total_shadowed_luma = 0.0_f64;

    for light in snapshot.local_lights() {
        if !light.enabled || light.intensity <= 0.0 || light.range <= 0.0 {
            continue;
        }
        let to_l = light.position - surface.world_hit_position;
        let dist_sq = to_l.length_squared();
        let range = f64::from(light.range);
        if !dist_sq.is_finite() || dist_sq >= range * range || dist_sq <= 1e-18 {
            continue;
        }
        let dist = dist_sq.sqrt();
        let l_dir = to_l * (1.0 / dist);
        let nl = surface.shading_normal.dot(l_dir);
        if nl <= 0.0 {
            continue;
        }

        let atten =
            frostbite_distance_attenuation_f64(dist_sq, range, f64::from(light.source_radius));
        let spot = match light.kind {
            LightKind::Point => 1.0,
            LightKind::Spot => {
                let Some(dir) = light.direction else {
                    continue;
                };
                let spot_dir = DVec3::new(f64::from(dir[0]), f64::from(dir[1]), f64::from(dir[2]));
                if spot_dir.length_squared() <= 1e-12 {
                    continue;
                }
                let inner = f64::from(light.inner_cone_deg.unwrap_or(DEFAULT_SPOT_INNER_CONE_DEG));
                let outer = f64::from(light.outer_cone_deg.unwrap_or(DEFAULT_SPOT_OUTER_CONE_DEG));
                spot_cone_attenuation_f64(l_dir * -1.0, spot_dir, inner, outer)
            }
        };
        if spot <= 0.0 {
            continue;
        }

        let incident_scale = f64::from(light.intensity) * atten * spot;
        let incident_rgb = [
            f64::from(light.color[0]) * incident_scale,
            f64::from(light.color[1]) * incident_scale,
            f64::from(light.color[2]) * incident_scale,
        ];
        let unshadowed = cook_torrance_ggx_direct_f64(
            surface.base_rgb,
            surface.metallic,
            surface.roughness,
            surface.shading_normal,
            surface.view_dir,
            l_dir,
            incident_rgb,
        );
        let unshadowed_luma = luminance_rec709_f64(unshadowed);
        if unshadowed_luma <= 1e-12 {
            continue;
        }

        let shadow_factor = if light.cast_shadows {
            let bias = f64::from(light.shadow_bias).max(0.01);
            let shadow_origin = surface.world_hit_position + bias_n * bias;
            let to_light = light.position - shadow_origin;
            let bias_dist = to_light.length();
            if bias_dist <= 1e-6 {
                1.0_f64
            } else {
                let s_dir = to_light * (1.0 / bias_dist);
                let t_max =
                    (bias_dist - f64::from(light.source_radius) - f64::from(light.shadow_bias))
                        .max(0.001);
                let occluded = raycaster.is_occluded(
                    shadow_origin,
                    s_dir,
                    1e-4,
                    t_max,
                    light.fixture_entity.as_deref(),
                )?;
                if occluded {
                    0.0_f64
                } else {
                    1.0_f64
                }
            }
        } else {
            1.0_f64
        };

        let shadowed = [
            unshadowed[0] * shadow_factor,
            unshadowed[1] * shadow_factor,
            unshadowed[2] * shadow_factor,
        ];
        let shadowed_luma = luminance_rec709_f64(shadowed);
        total_local_f64[0] += shadowed[0];
        total_local_f64[1] += shadowed[1];
        total_local_f64[2] += shadowed[2];
        total_shadowed_luma += shadowed_luma;

        let intensity_provenance = provenance_index
            .lookup(&light.light_id, "intensity")
            .cloned();
        let color_provenance = lookup_light_color_provenance(provenance_index, &light.light_id);
        let position_provenance =
            lookup_light_position_provenance(provenance_index, &light.light_id);
        let source_stale = intensity_provenance.as_ref().is_some_and(&mut is_stale)
            || color_provenance.as_ref().is_some_and(&mut is_stale)
            || position_provenance.as_ref().is_some_and(&mut is_stale);

        scored.push(ScoredContributor {
            contributor: PickLightContributor {
                light_id: light.light_id.clone(),
                kind: light.kind,
                distance_m: dist,
                unshadowed_radiance_rgb: [
                    unshadowed[0] as f32,
                    unshadowed[1] as f32,
                    unshadowed[2] as f32,
                ],
                shadowed_radiance_rgb: [shadowed[0] as f32, shadowed[1] as f32, shadowed[2] as f32],
                contribution_share: 0.0,
                shadow_factor: shadow_factor as f32,
                fixture_entity: light.fixture_entity.clone(),
                intensity_provenance,
                color_provenance,
                position_provenance,
                source_stale,
            },
            shadowed_luma,
            unshadowed_luma,
        });
    }

    scored.sort_by(|a, b| {
        b.shadowed_luma
            .total_cmp(&a.shadowed_luma)
            .then_with(|| b.unshadowed_luma.total_cmp(&a.unshadowed_luma))
            .then_with(|| a.contributor.light_id.cmp(&b.contributor.light_id))
    });

    for item in &mut scored {
        item.contributor.contribution_share = if total_shadowed_luma > 1e-12 {
            (item.shadowed_luma / total_shadowed_luma) as f32
        } else {
            0.0
        };
    }

    let dominant_local_light_id = scored
        .first()
        .filter(|s| s.shadowed_luma > 0.0)
        .map(|s| s.contributor.light_id.clone());
    let contributors = scored.into_iter().map(|s| s.contributor).collect();
    let gpu_shadow_mask = read_gpu_shadow_mask_pixel(view, x, y);

    Ok(LightProvenance {
        dominant_local_light_id,
        sun_visibility,
        sun_radiance_rgb,
        total_local_radiance_rgb: [
            total_local_f64[0] as f32,
            total_local_f64[1] as f32,
            total_local_f64[2] as f32,
        ],
        gpu_shadow_mask,
        contributors,
    })
}

/// Resolve an integer pixel `(x, y)` (top-left origin) from an immutable snapshot's lossless
/// `entity_id` buffer back to persistent `EntityId`, effective field value, and exact KDL
/// source provenance.
pub fn pick_snapshot(req: &PickRequest) -> Result<PickResult, ProtocolError> {
    let snapshot = load_snapshot(&req.snapshot_root, &req.snapshot_id)?;

    let view = snapshot
        .views
        .iter()
        .find(|v| v.view_id == req.view_id)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!(
                    "view_id '{}' does not belong to snapshot '{}'",
                    req.view_id, req.snapshot_id
                ),
            )
        })?;

    if req.x >= view.width || req.y >= view.height {
        return Err(ProtocolError::new(
            ErrorCode::InvalidArgument,
            format!(
                "pixel ({}, {}) out of bounds for view '{}' ({}x{})",
                req.x, req.y, view.view_id, view.width, view.height
            ),
        ));
    }

    let id_path = view
        .channels
        .get(&DiagnosticChannel::EntityId)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!(
                    "view '{}' was not captured with `entity_id` channel",
                    view.view_id
                ),
            )
        })?;

    let id_bytes = fs::read(id_path).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("failed to read entity_id buffer {}: {e}", id_path.display()),
        )
    })?;
    let expected_len = (view.width as usize) * (view.height as usize) * 4;
    if id_bytes.len() != expected_len {
        return Err(ProtocolError::new(
            ErrorCode::InternalError,
            format!(
                "entity_id buffer size mismatch: got {}, expected {expected_len}",
                id_bytes.len()
            ),
        ));
    }

    let offset = ((req.y as usize) * (view.width as usize) + (req.x as usize)) * 4;
    let short_id = u32::from_le_bytes([
        id_bytes[offset],
        id_bytes[offset + 1],
        id_bytes[offset + 2],
        id_bytes[offset + 3],
    ]);

    if short_id == 0 {
        return Ok(PickResult {
            snapshot_id: snapshot.snapshot_id,
            view_id: view.view_id.clone(),
            world_revision: snapshot.world_revision,
            x: req.x,
            y: req.y,
            hit: false,
            short_id: 0,
            entity_id: None,
            field_path: req.field_path.clone(),
            effective_value: None,
            provenance: None,
            source_stale: false,
            material_provenance: None,
            light_provenance: None,
        });
    }

    let entity_id = view
        .resolve_short_id(short_id)
        .map(str::to_string)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!(
                    "short_id {short_id} missing from view '{}' mapping",
                    view.view_id
                ),
            )
        })?;

    let entity = snapshot
        .entities
        .iter()
        .find(|e| e.entity_id == entity_id)
        .ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InternalError,
                format!("entity '{entity_id}' missing from snapshot entities"),
            )
        })?;

    let provenance_index = provenance(&req.snapshot_root, &snapshot)?;

    let (effective_value, provenance, source_stale) = if let Some(ref fpath) = req.field_path {
        let val = snapshot_entity_field_value(&snapshot, entity, fpath, true).ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("unknown entity field_path '{fpath}'"),
            )
        })?;
        let prov = lookup_field_provenance(&provenance_index, &entity_id, fpath).cloned();
        let stale = prov.as_ref().is_some_and(check_source_stale);
        (Some(val), prov, stale)
    } else {
        // Default provenance falls back to `position.x` or `asset` so caller always gets a file link.
        let prov = provenance_index
            .lookup(&entity_id, "position.x")
            .or_else(|| provenance_index.lookup(&entity_id, "asset"))
            .cloned();
        let stale = prov.as_ref().is_some_and(check_source_stale);
        (None, prov, stale)
    };

    let mut asset_cache = PickAssetCache::new(&snapshot);
    let (material_provenance, surface_hit) = resolve_material_provenance(
        &snapshot,
        view,
        entity,
        req.x,
        req.y,
        &provenance_index,
        &mut asset_cache,
    )?;

    let light_provenance = if !snapshot.local_lights().is_empty() {
        let surface = match surface_hit {
            Some(s) => s,
            None => fallback_surface_for_entity(&snapshot, view, entity, req.x, req.y)?,
        };
        Some(resolve_light_provenance(
            &snapshot,
            view,
            &surface,
            req.x,
            req.y,
            &provenance_index,
            &mut asset_cache,
        )?)
    } else {
        None
    };

    Ok(PickResult {
        snapshot_id: snapshot.snapshot_id,
        view_id: view.view_id.clone(),
        world_revision: snapshot.world_revision,
        x: req.x,
        y: req.y,
        hit: true,
        short_id,
        entity_id: Some(entity_id),
        field_path: req.field_path.clone(),
        effective_value,
        provenance,
        source_stale,
        material_provenance,
        light_provenance,
    })
}

/// Execute `vectis_spatial_query` against an immutable published snapshot.
pub fn query_snapshot_spatial(
    req: &SpatialQueryRequest,
) -> Result<SpatialQueryResult, ProtocolError> {
    let snapshot = load_snapshot(&req.snapshot_root, &req.snapshot_id)?;
    run_spatial_query(&snapshot, &req.query)
}

/// Execute `vectis_ecs_inspect` against an immutable published snapshot's static instance table
/// and global world config.
pub fn inspect_snapshot(req: &InspectRequest) -> Result<InspectResult, ProtocolError> {
    inspect_selected(req, None)
}
pub(crate) fn inspect_selected(
    req: &InspectRequest,
    filter: Option<&BTreeSet<String>>,
) -> Result<InspectResult, ProtocolError> {
    let snapshot = load_snapshot(&req.snapshot_root, &req.snapshot_id)?;
    let prov_index = provenance(&req.snapshot_root, &snapshot)?;

    let mut sources = BTreeMap::<PathBuf, Option<String>>::new();
    let mut stale_file = |loc: &vectis_protocol::SourceLocation| {
        let digest = sources
            .entry(loc.file.clone())
            .or_insert_with(|| fs::read(&loc.file).ok().map(|v| sha256_hex(&v)));
        digest.as_ref() != Some(&loc.source_sha256)
    };
    let mut entities = Vec::new();
    let include_entities = req.entity_id.is_some() || req.light_id.is_none();
    if include_entities {
        for e in &snapshot.entities {
            if let Some(ref target_id) = req.entity_id {
                if &e.entity_id != target_id {
                    continue;
                }
            }
            if let Some(target_chunk) = req.chunk {
                if e.home_chunk != target_chunk && !e.intersected_chunks.contains(&target_chunk) {
                    continue;
                }
            }

            let mut fields = Vec::new();
            for &fpath in MergedEntity::all_field_paths() {
                if filter.is_some_and(|fields| !fields.contains(fpath)) {
                    continue;
                }
                if let Some(val) =
                    snapshot_entity_field_value(&snapshot, e, fpath, filter.is_some())
                {
                    let prov = lookup_field_provenance(&prov_index, &e.entity_id, fpath).cloned();
                    let stale = prov.as_ref().is_some_and(&mut stale_file);
                    fields.push(InspectedField {
                        field_path: fpath.to_string(),
                        value: val,
                        provenance: prov,
                        source_stale: stale,
                    });
                }
            }

            entities.push(InspectedEntity {
                entity_id: e.entity_id.clone(),
                home_chunk: e.home_chunk,
                intersected_chunks: e.intersected_chunks.clone(),
                mesh_hash: e.mesh_hash.clone(),
                aabb: e.aabb,
                rotation: snapshot.entity_rotation(&e.entity_id),
                physics_state: snapshot.entity_physics_state(&e.entity_id).cloned(),
                initial_params: snapshot.entity_initial_params(&e.entity_id).cloned(),
                fields,
            });
        }
    }

    let mut lights = Vec::new();
    let include_lights = req.light_id.is_some() || req.entity_id.is_none();
    if include_lights {
        for light in snapshot.local_lights() {
            if let Some(ref target_id) = req.light_id {
                if &light.light_id != target_id {
                    continue;
                }
            }
            if let Some(target_chunk) = req.chunk {
                if light.home_chunk != target_chunk {
                    continue;
                }
            }

            let mut fields = Vec::new();
            for &fpath in LocalLightSpec::all_field_paths() {
                if filter.is_some_and(|fs| !fs.contains(fpath)) {
                    continue;
                }
                if let Some(val) = light.field_value_json(fpath) {
                    let prov = prov_index.lookup(&light.light_id, fpath).cloned();
                    let stale = prov.as_ref().is_some_and(&mut stale_file);
                    fields.push(InspectedField {
                        field_path: fpath.to_string(),
                        value: val,
                        provenance: prov,
                        source_stale: stale,
                    });
                }
            }

            lights.push(InspectedLight {
                light_id: light.light_id.clone(),
                kind: light.kind,
                home_chunk: light.home_chunk,
                spec: light.clone(),
                fields,
            });
        }
    }

    let mut world_globals = Vec::new();
    if req.include_world_globals {
        let sun_angular_radius_deg = snapshot
            .timings_ms
            .rendering
            .sun_angular_radius_deg
            .or_else(|| {
                vectis_world::load_world_manifest(
                    &snapshot.build_dir,
                    Some(&snapshot.world_revision),
                )
                .ok()
                .and_then(|w| w.sun_angular_radius_deg)
            });
        let globals = MergedWorldGlobals {
            schema_version: 1,
            chunk_size: snapshot.chunk_size,
            units: "meters".to_string(),
            sun_angle_deg: snapshot.sun_angle_deg,
            sun_angular_radius_deg,
            physics: (!snapshot.timings_ms.physics.is_default())
                .then(|| snapshot.timings_ms.physics.clone()),
        };
        for &fpath in MergedWorldGlobals::all_field_paths() {
            if filter.is_some_and(|fields| !fields.contains(fpath)) {
                continue;
            }
            if let Some(val) = globals.field_value_json(fpath) {
                let prov = prov_index.lookup(WORLD_GLOBAL_KEY, fpath).cloned();
                let stale = prov.as_ref().is_some_and(&mut stale_file);
                world_globals.push(InspectedField {
                    field_path: fpath.to_string(),
                    value: val,
                    provenance: prov,
                    source_stale: stale,
                });
            }
        }
    }

    Ok(InspectResult {
        snapshot_id: snapshot.snapshot_id,
        world_revision: snapshot.world_revision,
        resident_chunks: snapshot.resident_chunks,
        entities,
        lights,
        world_globals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vectis_math::ChunkCoord;
    use vectis_protocol::{PerspectiveCamera, RunMode, SnapshotDiagnostics, ViewManifest};
    use vectis_world::{
        asset_catalog_path, build_submesh_material_sources, encode_geometry_binary,
        import_gltf_static, load_and_merge_world_with_assets, shared_geometry_path,
        shared_material_path, shared_texture_meta_path, shared_texture_pixels_path,
        ArtifactRefEntry, AssetBindingRecord, AssetCatalogManifest, GeometryAsset,
        GltfImportSettings, MaterialAsset, ResolvedWorldAsset, TextureArtifactRefEntry,
        TextureAsset, ASSET_CATALOG_FORMAT_VERSION,
    };

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("canonicalize repo root")
    }

    #[test]
    fn pick_interpolates_linear_color_and_alpha_before_mask_cutoff() {
        let colors = [[255, 0, 0, 0], [0, 255, 0, 255], [0, 0, 255, 255]];
        assert_eq!(
            interpolate_vertex_color(colors, [0.4, 0.1, 0.5]),
            [0.4, 0.1, 0.5, 0.6]
        );
        assert_eq!(alpha_mode_str(AlphaMode::Blend), "BLEND");
    }

    /// Minimal self-contained baker helper inside `vectis-supervisor` unit tests (avoids extra
    /// dev-dependency on `vectis-baker` while writing identical V0.4 `assets.json`, `provenance.json`,
    /// binary `.vgeom`, `.vmat`, `.vtex`, `.rgba8`).
    fn bake_world_for_pick_test(
        world_file: &Path,
        build_dir: &Path,
        rev: &str,
    ) -> vectis_world::MergedWorld {
        let settings = GltfImportSettings::default();
        let (merged, resolved) =
            load_and_merge_world_with_assets(world_file, &settings).expect("load test world");

        let mut catalog = AssetCatalogManifest {
            format_version: ASSET_CATALOG_FORMAT_VERSION,
            world_revision: rev.to_string(),
            importer_version: settings.importer_version,
            import_settings: settings.clone(),
            assets: BTreeMap::new(),
            geometries: BTreeMap::new(),
            materials: BTreeMap::new(),
            textures: BTreeMap::new(),
        };

        for (asset_id, r) in &resolved {
            match r {
                ResolvedWorldAsset::BuiltinBox | ResolvedWorldAsset::LegacyProxyBox => {
                    let g = GeometryAsset::unit_box(&settings);
                    let m = MaterialAsset::default_opaque();
                    let gpath = shared_geometry_path(build_dir, &g.geometry_hash);
                    fs::create_dir_all(gpath.parent().unwrap()).unwrap();
                    let gbytes = encode_geometry_binary(&g).unwrap();
                    fs::write(&gpath, &gbytes).unwrap();
                    let mpath = shared_material_path(build_dir, &m.material_hash);
                    fs::create_dir_all(mpath.parent().unwrap()).unwrap();
                    let mbytes = serde_json::to_vec_pretty(&m).unwrap();
                    fs::write(&mpath, &mbytes).unwrap();
                    catalog.geometries.insert(
                        g.geometry_hash.clone(),
                        ArtifactRefEntry {
                            path: PathBuf::from("shared/geometries")
                                .join(format!("{}.vgeom", g.geometry_hash)),
                            sha256: g.geometry_hash.clone(),
                            disk_bytes: gbytes.len() as u64,
                            decoded_bytes: g.decoded_bytes,
                            vertex_count: g.vertex_count,
                            index_count: g.index_count,
                        },
                    );
                    catalog.materials.insert(
                        m.material_hash.clone(),
                        ArtifactRefEntry {
                            path: PathBuf::from("shared/materials")
                                .join(format!("{}.vmat", m.material_hash)),
                            sha256: m.material_hash.clone(),
                            disk_bytes: mbytes.len() as u64,
                            decoded_bytes: std::mem::size_of::<MaterialAsset>() as u64,
                            vertex_count: 0,
                            index_count: 0,
                        },
                    );
                    catalog.assets.insert(
                        asset_id.clone(),
                        AssetBindingRecord {
                            asset_id: asset_id.clone(),
                            kind: r.kind_name().to_string(),
                            geometry_hash: g.geometry_hash.clone(),
                            shared_mesh_hash: g.shared_mesh_hash.clone(),
                            local_bounds: g.local_bounds,
                            submesh_materials: vec![m.material_hash.clone()],
                            texture_hashes: Vec::new(),
                            submesh_material_sources: Vec::new(),
                        },
                    );
                }
                ResolvedWorldAsset::Gltf(imported) => {
                    let g = GeometryAsset::from_imported_geometry(&imported.geometry, &settings);
                    let gpath = shared_geometry_path(build_dir, &g.geometry_hash);
                    fs::create_dir_all(gpath.parent().unwrap()).unwrap();
                    let gbytes = encode_geometry_binary(&g).unwrap();
                    fs::write(&gpath, &gbytes).unwrap();
                    catalog.geometries.insert(
                        g.geometry_hash.clone(),
                        ArtifactRefEntry {
                            path: PathBuf::from("shared/geometries")
                                .join(format!("{}.vgeom", g.geometry_hash)),
                            sha256: g.geometry_hash.clone(),
                            disk_bytes: gbytes.len() as u64,
                            decoded_bytes: g.decoded_bytes,
                            vertex_count: g.vertex_count,
                            index_count: g.index_count,
                        },
                    );

                    let mut tex_hashes = Vec::new();
                    for tex in &imported.textures {
                        let ta = TextureAsset::from_imported(tex);
                        let mp = shared_texture_meta_path(build_dir, &ta.texture_hash);
                        let pp = shared_texture_pixels_path(build_dir, &ta.texture_hash);
                        fs::create_dir_all(mp.parent().unwrap()).unwrap();
                        let mb = serde_json::to_vec_pretty(&ta).unwrap();
                        fs::write(&pp, &tex.rgba8_pixels).unwrap();
                        fs::write(&mp, &mb).unwrap();
                        catalog.textures.insert(
                            ta.texture_hash.clone(),
                            TextureArtifactRefEntry {
                                metadata_path: PathBuf::from("shared/textures")
                                    .join(format!("{}.vtex", ta.texture_hash)),
                                pixels_path: ta.pixels_file.clone(),
                                sha256: ta.texture_hash.clone(),
                                width: ta.width,
                                height: ta.height,
                                color_space: ta.color_space,
                                pixel_format: ta.pixel_format,
                                source_png_disk_bytes: ta.source_png_disk_bytes,
                                artifact_disk_bytes: (mb.len() + tex.rgba8_pixels.len()) as u64,
                                decoded_bytes: ta.decoded_bytes,
                            },
                        );
                        tex_hashes.push(ta.texture_hash);
                    }

                    let mut mat_hashes = Vec::new();
                    for mat in &imported.materials {
                        let ma = MaterialAsset::from_imported(mat, &tex_hashes);
                        let mp = shared_material_path(build_dir, &ma.material_hash);
                        fs::create_dir_all(mp.parent().unwrap()).unwrap();
                        let mb = serde_json::to_vec_pretty(&ma).unwrap();
                        fs::write(&mp, &mb).unwrap();
                        catalog.materials.insert(
                            ma.material_hash.clone(),
                            ArtifactRefEntry {
                                path: PathBuf::from("shared/materials")
                                    .join(format!("{}.vmat", ma.material_hash)),
                                sha256: ma.material_hash.clone(),
                                disk_bytes: mb.len() as u64,
                                decoded_bytes: std::mem::size_of::<MaterialAsset>() as u64,
                                vertex_count: 0,
                                index_count: 0,
                            },
                        );
                        mat_hashes.push(ma.material_hash);
                    }

                    let submesh_materials: Vec<String> = imported
                        .geometry
                        .primitives
                        .iter()
                        .map(|p| mat_hashes[p.material_slot].clone())
                        .collect();
                    let sources =
                        build_submesh_material_sources(imported, &mat_hashes, &tex_hashes);
                    let mut uniq_tex = BTreeSet::new();
                    for s in &sources {
                        for ts in &s.texture_slots {
                            uniq_tex.insert(ts.texture_hash.clone());
                        }
                    }
                    catalog.assets.insert(
                        asset_id.clone(),
                        AssetBindingRecord {
                            asset_id: asset_id.clone(),
                            kind: "gltf".to_string(),
                            geometry_hash: g.geometry_hash.clone(),
                            shared_mesh_hash: g.shared_mesh_hash.clone(),
                            local_bounds: imported.local_bounds,
                            submesh_materials,
                            texture_hashes: uniq_tex.into_iter().collect(),
                            submesh_material_sources: sources,
                        },
                    );
                }
            }
        }

        let cat_path = asset_catalog_path(build_dir, rev);
        fs::create_dir_all(cat_path.parent().unwrap()).unwrap();
        fs::write(&cat_path, serde_json::to_vec_pretty(&catalog).unwrap()).unwrap();

        let mut prov_entries: BTreeMap<String, BTreeMap<String, vectis_protocol::SourceLocation>> =
            BTreeMap::new();
        for ((k, f), loc) in &merged.provenance {
            prov_entries
                .entry(k.clone())
                .or_default()
                .insert(f.clone(), loc.clone());
        }
        let prov = ProvenanceIndex {
            world_revision: rev.to_string(),
            entries: prov_entries,
        };
        let prov_path = build_dir
            .join("revisions")
            .join(rev)
            .join("provenance.json");
        fs::write(&prov_path, serde_json::to_vec_pretty(&prov).unwrap()).unwrap();
        merged
    }

    #[allow(clippy::too_many_arguments)]
    fn write_test_snapshot(
        snapshot_root: &Path,
        snapshot_id: &str,
        rev: &str,
        build_dir: &Path,
        merged: &vectis_world::MergedWorld,
        view_id: &str,
        width: u32,
        height: u32,
        persp: Option<PerspectiveCamera>,
        ortho: vectis_math::OrthoCamera,
        target_entity_id: &str,
    ) {
        let snap_dir = snapshot_root.join(snapshot_id);
        let view_dir = snap_dir.join("views").join(view_id);
        fs::create_dir_all(&view_dir).unwrap();

        // Fill lossless entity_id.u32 buffer with short_id=1 for all pixels.
        let id_path = view_dir.join("entity_id.u32");
        let mut id_buf = Vec::with_capacity((width as usize) * (height as usize) * 4);
        for _ in 0..(width as usize) * (height as usize) {
            id_buf.extend_from_slice(&1u32.to_le_bytes());
        }
        fs::write(&id_path, &id_buf).unwrap();

        let mut channels = BTreeMap::new();
        channels.insert(DiagnosticChannel::EntityId, id_path);
        let mut short_id_to_entity = BTreeMap::new();
        short_id_to_entity.insert("1".to_string(), target_entity_id.to_string());

        let entities: Vec<SnapshotEntityRecord> = merged
            .entities
            .values()
            .map(|e| SnapshotEntityRecord {
                entity_id: e.entity_id.clone(),
                home_chunk: e.home_chunk,
                intersected_chunks: e.intersected_chunks.clone(),
                asset: e.asset.clone(),
                mesh_hash: "test_mesh".to_string(),
                position: e.position,
                half_extents: e.half_extents,
                color: e.color,
                aabb: e.aabb,
            })
            .collect();

        let mut manifest = SnapshotManifest {
            snapshot_id: snapshot_id.to_string(),
            world_revision: rev.to_string(),
            run_id: "test-run".to_string(),
            mode: RunMode::Replay,
            seed: 42,
            tick: 0,
            logic_hash: "logic".to_string(),
            build_dir: build_dir.to_path_buf(),
            chunk_size: merged.globals.chunk_size,
            all_world_chunks: vec![ChunkCoord::new(0, 0)],
            resident_chunks: vec![ChunkCoord::new(0, 0)],
            sun_angle_deg: merged.globals.sun_angle_deg,
            entities,
            views: vec![ViewManifest {
                view_id: view_id.to_string(),
                name: view_id.to_string(),
                snapshot_id: snapshot_id.to_string(),
                width,
                height,
                camera: ortho,
                perspective_camera: persp,
                channels,
                extra_channels: BTreeMap::new(),
                short_id_to_entity,
                render_path: None,
            }],
            adapter: None,
            dxc: None,
            debug_layer_messages: Vec::new(),
            timings_ms: SnapshotDiagnostics {
                local_lights: merged.lights.values().cloned().collect(),
                ..SnapshotDiagnostics::default()
            },
        };
        for e in merged.entities.values() {
            manifest.set_entity_rotation(e.entity_id.clone(), e.rotation);
        }
        fs::write(
            snap_dir.join("snapshot.json"),
            serde_json::to_vec_pretty(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn m23_pick_snapshot_perspective_faulty_vs_clean_roughness_and_mask_cutout() {
        let root = repo_root();
        let tmp = std::env::temp_dir().join(format!("vectis_m23_pick_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let build_dir = tmp.join("build");
        let snap_root = tmp.join("snapshots");
        fs::create_dir_all(&build_dir).unwrap();
        fs::create_dir_all(&snap_root).unwrap();

        let rig_dir = root.join("artifacts/v04/assets/street_props/rig_world");
        let merged_fault = bake_world_for_pick_test(
            &rig_dir.join("world_m23_fault.vworld"),
            &build_dir,
            "rev-m23-fault",
        );
        let merged_clean =
            bake_world_for_pick_test(&rig_dir.join("world.vworld"), &build_dir, "rev-m23-clean");

        let cam_closeup = PerspectiveCamera {
            eye: [2.15, 0.55, 2.252],
            target: [2.15, 0.55, 0.252],
            up: [0.0, 1.0, 0.0],
            fov_y_deg: 50.0,
            near: 0.25,
            far: 200.0,
        };
        let default_ortho = vectis_protocol::default_compat_ortho_camera();

        write_test_snapshot(
            &snap_root,
            "snap-fault",
            "rev-m23-fault",
            &build_dir,
            &merged_fault,
            "cam_m23_closeup",
            1920,
            1080,
            Some(cam_closeup),
            default_ortho,
            "prop_m23_matte_panel",
        );
        write_test_snapshot(
            &snap_root,
            "snap-clean",
            "rev-m23-clean",
            &build_dir,
            &merged_clean,
            "cam_m23_closeup",
            1920,
            1080,
            Some(cam_closeup),
            default_ortho,
            "prop_m23_matte_panel",
        );

        // Pick BOTH left (856, 540) and right (1063, 540) mirrored halves on faulty & clean snapshots!
        for (px, py) in [(856u32, 540u32), (1063u32, 540u32)] {
            let pick_fault = pick_snapshot(&PickRequest {
                snapshot_root: snap_root.clone(),
                snapshot_id: "snap-fault".to_string(),
                view_id: "cam_m23_closeup".to_string(),
                x: px,
                y: py,
                field_path: Some("asset".to_string()),
            })
            .expect("pick faulty panel");
            assert!(pick_fault.hit);
            assert_eq!(
                pick_fault.entity_id.as_deref(),
                Some("prop_m23_matte_panel")
            );
            let mp_f = pick_fault
                .material_provenance
                .expect("material_provenance must be populated");
            assert_eq!(mp_f.submesh_index, 1);
            assert_eq!(
                mp_f.material_name.as_deref(),
                Some("mat_m23_matte_panel_faulty_roughness")
            );
            assert_eq!(
                mp_f.asset_provenance.as_ref().unwrap().layer,
                "m23_fault_override"
            );
            let mr_f = mp_f
                .textures
                .iter()
                .find(|s| s.slot == "metallicRoughnessTexture")
                .expect("MR texture slot");
            assert_eq!(
                mr_f.source_uri.as_deref(),
                Some("prop_m23_panel_orm_faulty_linear.png")
            );
            assert_eq!(mr_f.color_space, "linear");
            assert_eq!(mr_f.tex_coord, 0);
            assert_eq!(mr_f.channel_roles, "R=occlusion, G=roughness, B=metallic");
            assert_eq!(
                mr_f.sampled_rgba8,
                [255, 20, 0, 255],
                "faulty roughness G must be 20"
            );
            assert!((mr_f.decoded_linear[1] - (20.0 / 255.0)).abs() < 1e-4);

            let albedo_f = mp_f
                .textures
                .iter()
                .find(|s| s.slot == "baseColorTexture")
                .unwrap();
            assert_eq!(albedo_f.sampled_rgba8, [156, 152, 146, 255]);
            assert_eq!(albedo_f.color_space, "srgb");

            let pick_clean = pick_snapshot(&PickRequest {
                snapshot_root: snap_root.clone(),
                snapshot_id: "snap-clean".to_string(),
                view_id: "cam_m23_closeup".to_string(),
                x: px,
                y: py,
                field_path: Some("asset".to_string()),
            })
            .expect("pick clean panel");
            let mp_c = pick_clean.material_provenance.unwrap();
            assert_eq!(mp_c.submesh_index, 1);
            assert_eq!(mp_c.geometry_hash, mp_f.geometry_hash);
            assert_ne!(mp_c.material_hash, mp_f.material_hash);
            assert_eq!(
                mp_c.material_name.as_deref(),
                Some("mat_m23_matte_panel_clean")
            );
            assert_eq!(mp_c.asset_provenance.as_ref().unwrap().layer, "base_rig");
            let mr_c = mp_c
                .textures
                .iter()
                .find(|s| s.slot == "metallicRoughnessTexture")
                .unwrap();
            assert_eq!(
                mr_c.source_uri.as_deref(),
                Some("prop_m23_panel_orm_linear.png")
            );
            assert_eq!(
                mr_c.sampled_rgba8,
                [255, 217, 0, 255],
                "clean roughness G must be 217"
            );
            assert!((mr_c.decoded_linear[1] - (217.0 / 255.0)).abs() < 1e-4);
        }

        // Verify MCP `vectis_ecs_inspect` exposes `material_summary` for prop_m23_matte_panel!
        let dummy_sup =
            crate::Supervisor::new(std::env::current_exe().unwrap()).expect("supervisor");
        let inspected = crate::tools::call(
            &dummy_sup,
            "test-inspect".to_string(),
            "vectis_ecs_inspect",
            serde_json::json!({
                "snapshot_root": snap_root.to_string_lossy(),
                "snapshot_id": "snap-fault",
                "entity_id": "prop_m23_matte_panel"
            }),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("vectis_ecs_inspect tool");
        let summary = &inspected["entities"][0]["material_summary"];
        assert_eq!(
            summary["submeshes"][1]["material_name"],
            "mat_m23_matte_panel_faulty_roughness"
        );
        // Verify MCP `vectis_pick` returns full `material_provenance` via tool schema & dispatch!
        let picked_json = crate::tools::call(
            &dummy_sup,
            "test-pick".to_string(),
            "vectis_pick",
            serde_json::json!({
                "snapshot_root": snap_root.to_string_lossy(),
                "snapshot_id": "snap-fault",
                "view_id": "cam_m23_closeup",
                "x": 856,
                "y": 540,
                "field_path": "asset"
            }),
            &std::sync::atomic::AtomicBool::new(false),
        )
        .expect("vectis_pick tool");
        assert_eq!(
            picked_json["material_provenance"]["material_name"],
            "mat_m23_matte_panel_faulty_roughness"
        );
        // Verify V0.4 perspective camera + rendering schema validation in tools::list_tools
        let tools_list = crate::tools::list_tools();
        let sess_tool = tools_list["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "vectis_session_run")
            .unwrap();
        let validator = jsonschema::validator_for(&sess_tool["inputSchema"]).unwrap();
        assert!(validator
            .validate(&serde_json::json!({
                "build_dir": "build",
                "snapshot_root": "snaps",
                "rendering": {
                    "exposure": 2.0,
                    "shading_mode": "pure_texture",
                    "fxaa": true,
                    "hdri_path": "env.hdr",
                    "extra_channels": ["hdr", "direct", "ao"]
                },
                "views": [{
                    "name": "cam_m23",
                    "width": 1920,
                    "height": 1080,
                    "perspective_camera": {
                        "eye": [2.15, 0.55, 2.252],
                        "target": [2.15, 0.55, 0.252],
                        "fov_y_deg": 50.0
                    },
                    "channels": ["rgb", "entity_id"],
                    "extra_channels": ["hdr"]
                }]
            }))
            .is_ok());

        // Verify examples/bistro_lookdev/views.json deserializes & validates against both Rust and JSON Schema!
        let bistro_views_path = root.join("examples/bistro_lookdev/views.json");
        if bistro_views_path.is_file() {
            let bistro_views_val: serde_json::Value =
                serde_json::from_slice(&fs::read(&bistro_views_path).unwrap()).unwrap();
            let bistro_views: Vec<vectis_protocol::CaptureViewRequest> =
                serde_json::from_value(bistro_views_val.clone()).unwrap();
            assert_eq!(bistro_views.len(), 4);
            vectis_protocol::validate_views(&bistro_views).unwrap();
            vectis_protocol::validate_v04_views(&bistro_views).unwrap();
            assert!(validator
                .validate(&serde_json::json!({
                    "build_dir": "build",
                    "snapshot_root": "snaps",
                    "views": bistro_views_val
                }))
                .is_ok());
        }

        // Verify MASK alpha cutoff (alphaCutoff=0.6: 152 discarded, 153 & 154 kept!) on cutout_fence.gltf!
        let fence_gltf =
            root.join("artifacts/v04/assets/materials/emissive_and_mask/cutout_fence.gltf");
        let fence_imported = import_gltf_static(&fence_gltf).unwrap();
        let fence_world_dir = tmp.join("fence_world");
        let fence_layers = fence_world_dir.join("layers");
        fs::create_dir_all(&fence_layers).unwrap();
        // Copy cutout_fence assets into fence_world/assets so KDL relative path works
        let fence_assets = fence_world_dir.join("assets");
        fs::create_dir_all(&fence_assets).unwrap();
        for dep in &fence_imported.dependencies {
            fs::copy(&dep.path, fence_assets.join(dep.path.file_name().unwrap())).unwrap();
        }
        let fence_world = fence_world_dir.join("world.vworld");
        fs::write(
            &fence_world,
            "schema_version 1\nchunk_size 256.0\nlayers {\n  layer \"base\" path=\"layers/base.vlayer\"\n}\n",
        )
        .unwrap();
        fs::write(
            fence_layers.join("base.vlayer"),
            r#"
schema_version 1
entity "fence" {
    asset "assets/cutout_fence.gltf"
    position x=0.0 y=0.0 z=0.0
    half_extents x=1.0 y=1.0 z=1.0
    color r=1.0 g=1.0 b=1.0
}
"#,
        )
        .unwrap();
        let merged_fence = bake_world_for_pick_test(&fence_world, &build_dir, "rev-fence");
        // Straight-on ortho camera covering x in [-1, 1], y in [0, 2] looking along -Z from z=5!
        let fence_ortho = vectis_math::OrthoCamera {
            position: DVec3::new(0.0, 1.0, 5.0),
            forward: vectis_math::Vec3::new(0.0, 0.0, -1.0),
            up: vectis_math::Vec3::new(0.0, 1.0, 0.0),
            ortho_width: 2.0,
            ortho_height: 2.0,
            near_plane: 0.1,
            far_plane: 20.0,
        };
        write_test_snapshot(
            &snap_root,
            "snap-fence",
            "rev-fence",
            &build_dir,
            &merged_fence,
            "ortho_fence",
            200,
            200,
            None,
            fence_ortho,
            "fence",
        );

        let project_px = |wx: f64, wy: f64| -> (u32, u32) {
            let (px, py, _) = fence_ortho.project_world_to_pixel(DVec3::new(wx, wy, 0.0), 200, 200);
            (px as u32, py as u32)
        };
        // alpha=152 (< 0.6) -> ray passes through cutout, returns material_provenance = None!
        let (x152, y152) = project_px(-0.666016, 0.173633);
        let p152 = pick_snapshot(&PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: "snap-fence".to_string(),
            view_id: "ortho_fence".to_string(),
            x: x152,
            y: y152,
            field_path: None,
        })
        .unwrap();
        assert!(
            p152.material_provenance.is_none(),
            "alpha=152 (< alphaCutoff 0.6) must be discarded by MASK test"
        );

        // alpha=153 (== 0.6) -> kept!
        let (x153, y153) = project_px(0.001953, 0.173633);
        let p153 = pick_snapshot(&PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: "snap-fence".to_string(),
            view_id: "ortho_fence".to_string(),
            x: x153,
            y: y153,
            field_path: None,
        })
        .unwrap();
        let mp153 = p153
            .material_provenance
            .expect("alpha=153 (== alphaCutoff 0.6) must be KEPT by MASK test");
        assert_eq!(mp153.submesh_index, 1);
        assert_eq!(mp153.alpha_mode, "MASK");
        assert!((mp153.alpha_cutoff - 0.6).abs() < 1e-6);
        assert_eq!(mp153.textures[0].sampled_rgba8[3], 153);

        // alpha=154 (> 0.6) -> kept!
        let (x154, y154) = project_px(0.669922, 0.173633);
        let p154 = pick_snapshot(&PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: "snap-fence".to_string(),
            view_id: "ortho_fence".to_string(),
            x: x154,
            y: y154,
            field_path: None,
        })
        .unwrap();
        let mp154 = p154
            .material_provenance
            .expect("alpha=154 (> alphaCutoff 0.6) must be KEPT by MASK test");
        assert_eq!(mp154.textures[0].sampled_rgba8[3], 154);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn m28_pick_light_provenance_shadows_fixture_ignore_and_inspect_diff() {
        let tmp = std::env::temp_dir().join(format!("vectis_m28_pick_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let world_dir = tmp.join("world");
        let layers_dir = world_dir.join("layers");
        let build_dir = tmp.join("build");
        let snap_root = tmp.join("snapshots");
        fs::create_dir_all(&layers_dir).unwrap();
        fs::create_dir_all(&build_dir).unwrap();
        fs::create_dir_all(&snap_root).unwrap();

        let world_file = world_dir.join("world.vworld");
        fs::write(
            &world_file,
            r#"
schema_version 1
chunk_size 256.0
units "meters"
lighting {
    sun_angle azimuth=135.0 elevation=-6.0
    sun_angular_radius_deg 0.45
}
layers {
    layer "base" path="layers/base.vlayer"
    layer "lights" path="layers/lights.vlayer"
    layer "fault_override" path="layers/fault_override.vlayer"
}
"#,
        )
        .unwrap();

        // Ground slab at y=0 (top face at y=0.0), lamp fixture enclosing hero light, and an occluder wall
        // blocking `occluded_spot` from reaching the center probe (0, 0, 0).
        fs::write(
            layers_dir.join("base.vlayer"),
            r#"
schema_version 1
entity "ground_pad" {
    asset "builtin:box"
    position x=0.0 y=-0.5 z=0.0
    half_extents x=20.0 y=0.5 z=20.0
    color r=0.8 g=0.8 b=0.8
}
entity "hero_fixture" {
    asset "builtin:box"
    position x=0.0 y=4.0 z=0.0
    half_extents x=0.6 y=0.6 z=0.6
    color r=0.5 g=0.5 b=0.5
}
entity "shadow_wall" {
    asset "builtin:box"
    position x=3.0 y=1.5 z=0.0
    half_extents x=0.3 y=2.0 z=3.0
    color r=0.4 g=0.4 b=0.4
}
"#,
        )
        .unwrap();

        fs::write(
            layers_dir.join("lights.vlayer"),
            r#"
schema_version 1
light "lamp_hero" {
    kind "point"
    position x=0.0 y=4.0 z=0.0
    color r=1.0 g=0.72 b=0.34
    intensity 420.0
    range 18.0
    cast_shadows #true
    shadow_bias 0.004
    source_radius 0.14
    enabled #true
    fixture_entity "hero_fixture"
}
light "lamp_fill" {
    kind "spot"
    position x=-4.0 y=4.0 z=0.0
    color r=1.0 g=0.80 b=0.50
    intensity 220.0
    range 18.0
    direction x=0.707107 y=-0.707107 z=0.0
    inner_cone_deg 20.0
    outer_cone_deg 55.0
    cast_shadows #true
    shadow_bias 0.004
    source_radius 0.10
    enabled #true
}
light "lamp_occluded" {
    kind "point"
    position x=6.0 y=2.5 z=0.0
    color r=0.2 g=0.3 b=1.0
    intensity 900.0
    range 18.0
    cast_shadows #true
    shadow_bias 0.004
    source_radius 0.10
    enabled #true
}
light "lamp_disabled" {
    kind "point"
    position x=0.0 y=2.0 z=0.0
    color r=1.0 g=0.0 b=0.0
    intensity 5000.0
    range 20.0
    enabled #false
}
"#,
        )
        .unwrap();

        let override_path = layers_dir.join("fault_override.vlayer");
        fs::write(
            &override_path,
            r#"
schema_version 1
override "lamp_hero" {
    intensity 2500.0
    color r=0.10 g=1.00 b=0.15
}
"#,
        )
        .unwrap();

        let merged_fault = bake_world_for_pick_test(&world_file, &build_dir, "rev-m28-fault");
        let cam = PerspectiveCamera {
            eye: [0.0, 2.5, 6.0],
            target: [0.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            fov_y_deg: 50.0,
            near: 0.1,
            far: 200.0,
        };
        let default_ortho = vectis_protocol::default_compat_ortho_camera();

        write_test_snapshot(
            &snap_root,
            "snap-m28-fault",
            "rev-m28-fault",
            &build_dir,
            &merged_fault,
            "cam_dusk",
            200,
            200,
            Some(cam),
            default_ortho,
            "ground_pad",
        );

        // Attach a synthetic `shadow_mask.f32x4` extra channel to test GPU cross-check readback.
        let mask_path = snap_root.join("snap-m28-fault/views/cam_dusk/shadow_mask.f32x4");
        let mut mask_bytes = Vec::with_capacity(200 * 200 * 16);
        for _ in 0..(200 * 200) {
            for val in [0.0_f32, 0.75_f32, 1.0_f32, 0.5_f32] {
                mask_bytes.extend_from_slice(&val.to_le_bytes());
            }
        }
        fs::write(&mask_path, &mask_bytes).unwrap();
        let snap_manifest_path = snap_root.join("snap-m28-fault/snapshot.json");
        let mut snap_manifest: SnapshotManifest =
            serde_json::from_slice(&fs::read(&snap_manifest_path).unwrap()).unwrap();
        snap_manifest.views[0]
            .extra_channels
            .insert("shadow_mask".to_string(), mask_path);
        fs::write(
            &snap_manifest_path,
            serde_json::to_vec_pretty(&snap_manifest).unwrap(),
        )
        .unwrap();

        // Center pixel (100, 100) hits ground_pad at (0, 0, 0), normal (0, 1, 0).
        let pick_fault = pick_snapshot(&PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: "snap-m28-fault".to_string(),
            view_id: "cam_dusk".to_string(),
            x: 100,
            y: 100,
            field_path: None,
        })
        .expect("pick fault pixel");
        assert!(pick_fault.hit);
        let lp_fault = pick_fault
            .light_provenance
            .expect("light_provenance must be populated when snapshot has local lights");
        assert_eq!(
            lp_fault.dominant_local_light_id.as_deref(),
            Some("lamp_hero")
        );
        assert_eq!(lp_fault.sun_visibility, 0.0, "dusk sun below horizon");
        assert_eq!(lp_fault.sun_radiance_rgb, [0.0, 0.0, 0.0]);
        assert_eq!(lp_fault.gpu_shadow_mask, Some([0.0, 0.75, 1.0, 0.5]));
        // Disabled light must not appear; hero, fill, and occluded appear (3 contributors).
        assert_eq!(lp_fault.contributors.len(), 3);
        let c_hero = &lp_fault.contributors[0];
        assert_eq!(c_hero.light_id, "lamp_hero");
        assert_eq!(c_hero.kind, LightKind::Point);
        assert!(
            (c_hero.shadow_factor - 1.0).abs() < 1e-6,
            "fixture_entity self-ignore must prevent hero_fixture from occluding lamp_hero"
        );
        assert_eq!(c_hero.fixture_entity.as_deref(), Some("hero_fixture"));
        assert!(c_hero.contribution_share > 0.90);
        assert_eq!(
            c_hero.intensity_provenance.as_ref().unwrap().layer,
            "fault_override"
        );
        assert_eq!(
            c_hero.color_provenance.as_ref().unwrap().layer,
            "fault_override"
        );
        assert_eq!(c_hero.position_provenance.as_ref().unwrap().layer, "lights");
        assert!(!c_hero.source_stale);

        let c_fill = &lp_fault.contributors[1];
        assert_eq!(c_fill.light_id, "lamp_fill");
        assert_eq!(c_fill.kind, LightKind::Spot);
        assert!((c_fill.shadow_factor - 1.0).abs() < 1e-6);

        let c_occ = &lp_fault.contributors[2];
        assert_eq!(c_occ.light_id, "lamp_occluded");
        assert_eq!(
            c_occ.shadow_factor, 0.0,
            "shadow_wall must occlude lamp_occluded"
        );
        assert_eq!(c_occ.shadowed_radiance_rgb, [0.0, 0.0, 0.0]);
        assert!(c_occ.unshadowed_radiance_rgb[2] > 0.0);
        assert_eq!(c_occ.contribution_share, 0.0);

        let share_sum: f32 = lp_fault
            .contributors
            .iter()
            .map(|c| c.contribution_share)
            .sum();
        assert!((share_sum - 1.0).abs() < 1e-5);

        // Now remove the fault override -> clean snapshot + check stale detection on old snapshot!
        fs::write(&override_path, "schema_version 1\n").unwrap();
        let pick_fault_stale = pick_snapshot(&PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: "snap-m28-fault".to_string(),
            view_id: "cam_dusk".to_string(),
            x: 100,
            y: 100,
            field_path: None,
        })
        .unwrap();
        assert!(
            pick_fault_stale.light_provenance.unwrap().contributors[0].source_stale,
            "modifying fault_override.vlayer must mark lamp_hero source_stale on old snapshot"
        );

        let merged_clean = bake_world_for_pick_test(&world_file, &build_dir, "rev-m28-clean");
        write_test_snapshot(
            &snap_root,
            "snap-m28-clean",
            "rev-m28-clean",
            &build_dir,
            &merged_clean,
            "cam_dusk",
            200,
            200,
            Some(cam),
            default_ortho,
            "ground_pad",
        );

        let pick_clean = pick_snapshot(&PickRequest {
            snapshot_root: snap_root.clone(),
            snapshot_id: "snap-m28-clean".to_string(),
            view_id: "cam_dusk".to_string(),
            x: 100,
            y: 100,
            field_path: None,
        })
        .unwrap();
        let lp_clean = pick_clean.light_provenance.unwrap();
        assert_eq!(
            lp_clean.dominant_local_light_id.as_deref(),
            Some("lamp_hero")
        );
        assert_eq!(
            lp_clean.contributors[0]
                .intensity_provenance
                .as_ref()
                .unwrap()
                .layer,
            "lights"
        );
        assert!(!lp_clean.contributors[0].source_stale);
        assert!(
            lp_fault.total_local_radiance_rgb[1] > lp_clean.total_local_radiance_rgb[1] * 4.0,
            "fault green radiance must greatly exceed clean green radiance"
        );

        // Verify `vectis_ecs_inspect` light listing, light_id filtering, fields filter, and compare_snapshot_id diff!
        let dummy_sup =
            crate::Supervisor::new(std::env::current_exe().unwrap()).expect("supervisor");
        let cancel = std::sync::atomic::AtomicBool::new(false);

        let inspected_one = crate::tools::call(
            &dummy_sup,
            "test-inspect-light".to_string(),
            "vectis_ecs_inspect",
            serde_json::json!({
                "snapshot_root": snap_root.to_string_lossy(),
                "snapshot_id": "snap-m28-clean",
                "light_id": "lamp_hero",
                "fields": ["intensity", "color"],
                "compare_snapshot_id": "snap-m28-fault"
            }),
            &cancel,
        )
        .expect("vectis_ecs_inspect light diff");
        assert!(
            inspected_one["entities"].as_array().unwrap().is_empty(),
            "light_id-only inspect should omit entities"
        );
        assert_eq!(inspected_one["lights"].as_array().unwrap().len(), 1);
        assert_eq!(inspected_one["lights"][0]["light_id"], "lamp_hero");
        assert_eq!(inspected_one["lights"][0]["spec"]["intensity"], 420.0);
        let changes = inspected_one["changes"].as_array().unwrap();
        assert_eq!(
            changes.len(),
            2,
            "expected intensity + color diff: {changes:?}"
        );
        let intensity_diff = changes
            .iter()
            .find(|c| c["light_id"] == "lamp_hero" && c["field_path"] == "intensity")
            .expect("intensity diff");
        assert_eq!(intensity_diff["before"]["value"], 2500.0);
        assert_eq!(intensity_diff["after"]["value"], 420.0);
        assert_eq!(
            intensity_diff["before"]["provenance"]["layer"],
            "fault_override"
        );
        assert_eq!(intensity_diff["after"]["provenance"]["layer"], "lights");

        // Verify V0.5 tool schemas accept all new V0.5 options & extra channels!
        let tools_list = crate::tools::list_tools();
        let sess_tool = tools_list["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "vectis_session_run")
            .unwrap();
        let sess_validator = jsonschema::validator_for(&sess_tool["inputSchema"]).unwrap();
        assert!(sess_validator
            .validate(&serde_json::json!({
                "build_dir": "build",
                "snapshot_root": "snaps",
                "rendering": {
                    "shadows": true,
                    "local_lights": true,
                    "soft_shadows": true,
                    "sun_angular_radius_deg": 0.5,
                    "local_shadows": true,
                    "ibl_mode": "split_sum",
                    "extra_channels": ["hdr", "local_direct", "shadow_mask"]
                },
                "views": [{
                    "name": "dusk",
                    "width": 1920,
                    "height": 1080,
                    "perspective_camera": {
                        "eye": [0.0, 2.5, 6.0],
                        "target": [0.0, 0.0, 0.0],
                        "fov_y_deg": 50.0
                    },
                    "channels": ["rgb", "entity_id"],
                    "extra_channels": ["local_direct", "shadow_mask"]
                }]
            }))
            .is_ok());

        let inspect_tool = tools_list["tools"]
            .as_array()
            .unwrap()
            .iter()
            .find(|t| t["name"] == "vectis_ecs_inspect")
            .unwrap();
        let inspect_validator = jsonschema::validator_for(&inspect_tool["inputSchema"]).unwrap();
        assert!(inspect_validator
            .validate(&serde_json::json!({
                "snapshot_root": "snaps",
                "snapshot_id": "snap-m28-clean",
                "light_id": "lamp_hero",
                "compare_snapshot_id": "snap-m28-fault"
            }))
            .is_ok());

        let _ = fs::remove_dir_all(&tmp);
    }
}
