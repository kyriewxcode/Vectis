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

use vectis_math::{DVec3, Projection};
use vectis_protocol::{
    is_identity_rotation, DiagnosticChannel, ErrorCode, InspectRequest, InspectResult,
    InspectedEntity, InspectedField, MaterialProvenance, PhysicsColliderShape, PickRequest,
    PickResult, PickTextureSlotProvenance, ProtocolError, SnapshotEntityRecord, SnapshotManifest,
    SpatialQueryRequest, SpatialQueryResult,
};
use vectis_spatial::run_spatial_query;
use vectis_world::{
    load_and_validate_geometry_asset, load_and_validate_material_asset,
    load_and_validate_texture_asset, load_asset_catalog, load_provenance_index, sha256_hex,
    texture_slot_channel_roles, AlphaMode, ColorSpace, LoadedTextureAsset, MaterialAsset,
    MergedEntity, MergedWorldGlobals, TextureWrap, WORLD_GLOBAL_KEY,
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
    }
}

/// Resolve M23 pixel-to-material, geometry, UV, texture channel, and KDL layer provenance
/// by casting the exact view pixel ray against the winning entity's transformed `GeometryAsset`.
fn resolve_material_provenance(
    snapshot: &SnapshotManifest,
    view: &vectis_protocol::ViewManifest,
    entity: &SnapshotEntityRecord,
    x: u32,
    y: u32,
    provenance_index: &ProvenanceIndex,
) -> Result<Option<MaterialProvenance>, ProtocolError> {
    let Ok(catalog) = load_asset_catalog(&snapshot.build_dir, &snapshot.world_revision) else {
        return Ok(None);
    };
    let Some(binding) = catalog.assets.get(&entity.asset) else {
        return Ok(None);
    };
    let loaded_geom =
        load_and_validate_geometry_asset(&snapshot.build_dir, &binding.geometry_hash)?;
    let geom = &loaded_geom.asset;

    let hx = entity.half_extents.x;
    let hy = entity.half_extents.y;
    let hz = entity.half_extents.z;
    if hx.abs() <= 1e-12 || hy.abs() <= 1e-12 || hz.abs() <= 1e-12 {
        return Ok(None);
    }

    let (ray_origin, ray_dir, cam_forward, near, far) = build_pixel_ray(view, x, y)?;
    let cos_fwd = ray_dir.dot(cam_forward);
    if !cos_fwd.is_finite() || cos_fwd <= 1e-9 {
        return Ok(None);
    }
    let min_t = near / cos_fwd;
    let max_t = far / cos_fwd;

    let q = snapshot.entity_quat(&entity.entity_id);
    let inv_q = q.conjugate();
    let o_rot = inv_q.rotate_vec3(ray_origin - entity.position);
    let d_rot = inv_q.rotate_vec3(ray_dir);
    let local_origin = DVec3::new(o_rot.x / hx, o_rot.y / hy, o_rot.z / hz);
    let local_dir = DVec3::new(d_rot.x / hx, d_rot.y / hy, d_rot.z / hz);

    let mut materials_cache: BTreeMap<String, MaterialAsset> = BTreeMap::new();
    let mut textures_cache: BTreeMap<String, LoadedTextureAsset> = BTreeMap::new();

    struct TriHit {
        t: f64,
        submesh_index: usize,
        triangle_index: u32,
        uv0: [f32; 2],
        uv1: [f32; 2],
    }

    let mut best: Option<TriHit> = None;

    for (submesh_index, sm) in geom.submeshes.iter().enumerate() {
        let cur_max = best.as_ref().map_or(max_t, |b| b.t);
        if sm
            .local_bounds
            .intersect_ray(local_origin, local_dir, cur_max)
            .is_none()
        {
            continue;
        }
        let Some(mat_hash) = binding.submesh_materials.get(submesh_index) else {
            continue;
        };
        if !materials_cache.contains_key(mat_hash) {
            let (mat, _) = load_and_validate_material_asset(&snapshot.build_dir, mat_hash)?;
            materials_cache.insert(mat_hash.clone(), mat);
        }
        let mat = &materials_cache[mat_hash];

        let start = sm.first_index as usize;
        let end = start + sm.index_count as usize;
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
            if mat.double_sided {
                if det.abs() <= 1e-12 {
                    continue;
                }
            } else if det <= 1e-12 {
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

            // Respect glTF 2.0 MASK alpha cutoff (`alpha < alphaCutoff` discarded, `>=` kept).
            if mat.alpha_mode == AlphaMode::Mask {
                let mut alpha = mat.base_color_factor[3];
                if let Some(ref bc_tex) = mat.base_color_texture {
                    if !textures_cache.contains_key(&bc_tex.texture_hash) {
                        let loaded = load_and_validate_texture_asset(
                            &snapshot.build_dir,
                            &bc_tex.texture_hash,
                        )?;
                        textures_cache.insert(bc_tex.texture_hash.clone(), loaded);
                    }
                    let tex = &textures_cache[&bc_tex.texture_hash];
                    let sample_uv = if bc_tex.uv_set == 1 { uv1 } else { uv0 };
                    let (_xy, raw_rgba, _lin) = sample_texture_nearest(
                        tex,
                        sample_uv,
                        bc_tex.sampler.wrap_s,
                        bc_tex.sampler.wrap_t,
                    );
                    alpha *= (raw_rgba[3] as f32) / 255.0;
                }
                if alpha < mat.alpha_cutoff {
                    continue;
                }
            }

            best = Some(TriHit {
                t,
                submesh_index,
                triangle_index: (sm.first_index / 3) + (tri_local as u32),
                uv0,
                uv1,
            });
        }
    }

    let Some(hit) = best else {
        return Ok(None);
    };

    let mat_hash = &binding.submesh_materials[hit.submesh_index];
    let mat = &materials_cache[mat_hash];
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
    for (slot_name, tb) in mat.all_texture_bindings() {
        if !textures_cache.contains_key(&tb.texture_hash) {
            let loaded = load_and_validate_texture_asset(&snapshot.build_dir, &tb.texture_hash)?;
            textures_cache.insert(tb.texture_hash.clone(), loaded);
        }
        let tex = &textures_cache[&tb.texture_hash];
        let sample_uv = if tb.uv_set == 1 { hit.uv1 } else { hit.uv0 };
        let (texel_xy, sampled_rgba8, decoded_linear) =
            sample_texture_nearest(tex, sample_uv, tb.sampler.wrap_s, tb.sampler.wrap_t);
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

    let asset_provenance = provenance_index.lookup(&entity.entity_id, "asset").cloned();
    let asset_source_stale = asset_provenance.as_ref().is_some_and(check_source_stale);

    Ok(Some(MaterialProvenance {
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
        world_hit_position: ray_origin + ray_dir * hit.t,
        uv0: hit.uv0,
        uv1: hit.uv1,
        textures,
        asset_provenance,
        asset_source_stale,
    }))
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

    let material_provenance =
        resolve_material_provenance(&snapshot, view, entity, req.x, req.y, &provenance_index)?;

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
        light_provenance: None,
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
            if let Some(val) = snapshot_entity_field_value(&snapshot, e, fpath, filter.is_some()) {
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

    let mut world_globals = Vec::new();
    if req.include_world_globals {
        let globals = MergedWorldGlobals {
            schema_version: 1,
            chunk_size: snapshot.chunk_size,
            units: "meters".to_string(),
            sun_angle_deg: snapshot.sun_angle_deg,
            sun_angular_radius_deg: None,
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
        lights: Vec::new(),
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
            timings_ms: SnapshotDiagnostics::default(),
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
}
