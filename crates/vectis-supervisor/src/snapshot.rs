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

use vectis_protocol::{
    is_identity_rotation, DiagnosticChannel, ErrorCode, InspectRequest, InspectResult,
    InspectedEntity, InspectedField, PhysicsColliderShape, PickRequest, PickResult, ProtocolError,
    SnapshotEntityRecord, SnapshotManifest, SpatialQueryRequest, SpatialQueryResult,
};
use vectis_spatial::run_spatial_query;
use vectis_world::{
    load_provenance_index, sha256_hex, MergedEntity, MergedWorldGlobals, WORLD_GLOBAL_KEY,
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
        world_globals,
    })
}
