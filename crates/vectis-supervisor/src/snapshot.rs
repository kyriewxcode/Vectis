//! Immutable published snapshot reader and M1 query operations (`vectis_pick`,
//! `vectis_spatial_query`, `vectis_ecs_inspect`) shared by `vectis-cli` and `vectis-mcp`.
//!
//! All queries operate strictly on published immutable snapshots and remain readable
//! even after the `vectis-worker` process that produced them has exited.

use std::fs;
use std::path::Path;

use vectis_protocol::{
    DiagnosticChannel, ErrorCode, InspectRequest, InspectResult, InspectedEntity, InspectedField,
    PickRequest, PickResult, ProtocolError, SnapshotEntityRecord, SnapshotManifest,
    SpatialQueryRequest, SpatialQueryResult,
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
    let path = snapshot_root.join(snapshot_id).join("snapshot.json");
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
    serde_json::from_str(&raw).map_err(|e| {
        ProtocolError::new(
            ErrorCode::InternalError,
            format!("invalid snapshot manifest {}: {e}", path.display()),
        )
    })
}

fn entity_field_value(e: &SnapshotEntityRecord, field_path: &str) -> Option<serde_json::Value> {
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
        _ => None,
    }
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

    let provenance_index = load_provenance_index(&snapshot.build_dir, &snapshot.world_revision)?;

    let (effective_value, provenance, source_stale) = if let Some(ref fpath) = req.field_path {
        let val = entity_field_value(entity, fpath).ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::InvalidArgument,
                format!("unknown entity field_path '{fpath}'"),
            )
        })?;
        let prov = provenance_index.lookup(&entity_id, fpath).cloned();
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
    let snapshot = load_snapshot(&req.snapshot_root, &req.snapshot_id)?;
    let prov_index = load_provenance_index(&snapshot.build_dir, &snapshot.world_revision)?;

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
            if let Some(val) = entity_field_value(e, fpath) {
                let prov = prov_index.lookup(&e.entity_id, fpath).cloned();
                let stale = prov.as_ref().is_some_and(check_source_stale);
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
        };
        for &fpath in MergedWorldGlobals::all_field_paths() {
            if let Some(val) = globals.field_value_json(fpath) {
                let prov = prov_index.lookup(WORLD_GLOBAL_KEY, fpath).cloned();
                let stale = prov.as_ref().is_some_and(check_source_stale);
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
