use super::{decode, encode, invalid, Result};
use crate::{load_snapshot, snapshot::inspect_selected};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use vectis_math::Aabb64;
use vectis_protocol::{
    ErrorCode, InspectRequest, InspectResult, LocalLightSpec, ProtocolError, SnapshotManifest,
    SpatialQueryKind,
};
use vectis_spatial::{ExactBoxSpatialIndex, SpatialBackend};
use vectis_world::{MergedEntity, MergedWorldGlobals};

fn check_area(area: &Aabb64) -> Result<()> {
    let (a, b) = (area.min, area.max);
    if a.x > b.x || a.y > b.y || a.z > b.z {
        return Err(invalid("region.min must not exceed region.max"));
    }
    Ok(())
}
pub(super) fn validate_query(q: &SpatialQueryKind) -> Result<()> {
    match q {
        SpatialQueryKind::Region { region }
        | SpatialQueryKind::OverlapAll {
            region: Some(region),
        } => check_area(region),
        SpatialQueryKind::Raycast { direction, .. }
            if direction.x == 0. && direction.y == 0. && direction.z == 0. =>
        {
            Err(invalid("direction must be nonzero"))
        }
        _ => Ok(()),
    }
}
struct Queries<'a> {
    snapshot: &'a SnapshotManifest,
    index: ExactBoxSpatialIndex,
    cancel: &'a AtomicBool,
}
impl Queries<'_> {
    fn check(&self) -> Result<()> {
        if self.cancel.load(Ordering::Acquire) {
            return Err(ProtocolError::new(
                ErrorCode::Cancelled,
                "spatial query cancelled",
            ));
        }
        Ok(())
    }
    fn run(&self, q: &SpatialQueryKind) -> Result<vectis_protocol::SpatialQueryResult> {
        validate_query(q)?;
        self.index
            .execute_query(&self.snapshot.snapshot_id, &self.snapshot.world_revision, q)
    }
    fn one(&self, q: &Value) -> Result<Value> {
        self.check()?;
        if q["kind"] == "floating" {
            return self.floating(q);
        }
        let query: SpatialQueryKind = decode(q.clone())?;
        let result = self.run(&query)?;
        let mut value = encode(&result)?;
        value["kind"] = q["kind"].clone();
        for (i, hit) in result.hits.iter().enumerate() {
            value["hits"][i]["precision"] = json!(self.index.hit_precision(hit));
        }
        Ok(value)
    }

    /// Test the footprint against the ground and all supporting tops in a vertical slab.
    /// The BVH is shared by the whole batch. A missing neighbor can hide a support.
    fn floating(&self, q: &Value) -> Result<Value> {
        let area: Option<Aabb64> = decode(q["region"].clone())?;
        let id = q["entity_id"].as_str();
        let ground = q["ground_y"].as_f64().unwrap_or(0.);
        let tolerance = q["tolerance"].as_f64().unwrap_or(0.01);
        let range = q["support_range"].as_f64().unwrap_or(1.);
        if range < tolerance {
            return Err(invalid("support_range must be at least tolerance"));
        }
        let s = self.snapshot;
        let selected = id.and_then(|id| s.entities.iter().find(|e| e.entity_id == id));
        let mut missing = BTreeSet::new();
        if let Some(roi) = area {
            missing.extend(
                self.run(&SpatialQueryKind::Region { region: roi })?
                    .missing_chunks,
            );
        } else if let Some(e) = selected {
            missing.extend(
                self.run(&SpatialQueryKind::Region { region: e.aabb })?
                    .missing_chunks,
            );
        } else {
            missing.extend(
                s.all_world_chunks
                    .iter()
                    .filter(|c| !s.resident_chunks.contains(c))
                    .copied(),
            );
        }
        if id.is_some() && selected.is_none() && missing.is_empty() {
            return Err(invalid("entity_id not found in the snapshot"));
        }
        let mut hits = Vec::new();
        let mut candidate = false;
        for e in &s.entities {
            self.check()?;
            let a = e.aabb;
            if id.is_some_and(|id| id != e.entity_id)
                || area.is_some_and(|b| a.overlap_extents(&b).is_none())
            {
                continue;
            }
            let bottom = a.min.y;
            let complex = e.asset.to_ascii_lowercase().ends_with(".gltf");
            candidate |= complex;
            if bottom - ground <= tolerance {
                continue;
            }
            let mut region = a;
            region.min.y = (bottom - range).next_down();
            region.max.y = (bottom + tolerance).next_up();
            if !region.min.y.is_finite() || !region.max.y.is_finite() {
                return Err(invalid("support_range overflow"));
            }
            let supports = self.run(&SpatialQueryKind::Region { region })?;
            missing.extend(supports.missing_chunks);
            let mut closest = ground;
            let mut mesh_contact = false;
            for hit in supports.hits {
                if hit.entity_a == e.entity_id {
                    continue;
                }
                let top = hit.aabb_a.max.y;
                if top <= bottom + tolerance && bottom - top <= range {
                    if self.index.hit_precision(&hit) == "aabb_candidate" {
                        mesh_contact |= bottom - top <= tolerance;
                    } else {
                        closest = closest.max(top);
                    }
                }
            }
            let gap = bottom - closest;
            if gap > tolerance {
                let approximate = complex || mesh_contact;
                candidate |= approximate;
                hits.push(
                    json!({"entity_a":e.entity_id,"aabb_a":a,"gap":gap,"support_y":closest,
                    "possible_mesh_support":mesh_contact,
                    "precision":if approximate{"aabb_candidate"}else{"exact_box"}}),
                );
            }
        }
        hits.sort_by(|a, b| a["entity_a"].as_str().cmp(&b["entity_a"].as_str()));
        Ok(
            json!({"snapshot_id":s.snapshot_id,"world_revision":s.world_revision,"kind":"floating",
            "complete":missing.is_empty(),"missing_chunks":missing,"hits":hits,
            "precision":if candidate{"aabb_candidate"}else{"exact_box"},
            "ground_y":ground,"support_range":range,"tolerance":tolerance,
            "support_rule":"Ground plane or positive XZ overlap with a top surface in [bottom - support_range, bottom + tolerance], in metres. Incomplete results are provisional."}),
        )
    }
}

pub fn spatial(args: &Value, cancel: &AtomicBool) -> Result<Value> {
    let s = load_snapshot(
        Path::new(args["snapshot_root"].as_str().unwrap()),
        args["snapshot_id"].as_str().unwrap(),
    )?;
    let q = Queries {
        index: ExactBoxSpatialIndex::for_queries(&s),
        snapshot: &s,
        cancel,
    };
    if let Some(items) = args["queries"].as_array() {
        let mut results = Vec::new();
        let mut missing = BTreeSet::new();
        for (i, item) in items.iter().enumerate() {
            let res = q.one(item).map_err(|mut e| {
                e.message = format!("queries[{i}].{}", e.message);
                e
            })?;
            missing.extend(decode::<Vec<vectis_math::ChunkCoord>>(
                res["missing_chunks"].clone(),
            )?);
            results.push(res);
        }
        Ok(
            json!({"snapshot_id":s.snapshot_id,"world_revision":s.world_revision,"results":results,
            "complete":missing.is_empty(),"missing_chunks":missing}),
        )
    } else {
        q.one(&args["query"])
    }
}

fn field_map(
    data: &InspectResult,
) -> BTreeMap<(Option<&str>, &str), &vectis_protocol::InspectedField> {
    let mut fields = BTreeMap::new();
    for e in &data.entities {
        for field in &e.fields {
            fields.insert(
                (Some(e.entity_id.as_str()), field.field_path.as_str()),
                field,
            );
        }
    }
    for field in &data.world_globals {
        fields.insert((None, field.field_path.as_str()), field);
    }
    fields
}
fn light_field_map(
    data: &InspectResult,
) -> BTreeMap<(&str, &str), &vectis_protocol::InspectedField> {
    let mut fields = BTreeMap::new();
    for light in &data.lights {
        for field in &light.fields {
            fields.insert((light.light_id.as_str(), field.field_path.as_str()), field);
        }
    }
    fields
}

pub fn inspect(mut args: Value) -> Result<Value> {
    let compare = args["compare_snapshot_id"].as_str().map(str::to_owned);
    let fields: Option<BTreeSet<String>> = decode(args["fields"].take())?;
    if let Some(names) = &fields {
        for field in names {
            if !MergedEntity::all_field_paths().contains(&field.as_str())
                && !MergedWorldGlobals::all_field_paths().contains(&field.as_str())
                && !LocalLightSpec::all_field_paths().contains(&field.as_str())
            {
                return Err(invalid(format!("fields: unknown field {field}")));
            }
        }
    }
    let mut req: InspectRequest = decode(args)?;
    if fields.as_ref().is_some_and(|set| {
        set.iter()
            .any(|f| MergedWorldGlobals::all_field_paths().contains(&f.as_str()))
    }) {
        req.include_world_globals = true;
    }
    let data = inspect_selected(&req, fields.as_ref())?;
    let mut value = encode(&data)?;
    let has_entities = value["entities"]
        .as_array()
        .is_some_and(|arr| !arr.is_empty());
    if has_entities {
        if let Ok(snapshot) = load_snapshot(&req.snapshot_root, &req.snapshot_id) {
            if let Ok(catalog) =
                vectis_world::load_asset_catalog(&snapshot.build_dir, &snapshot.world_revision)
            {
                let entity_assets: BTreeMap<&str, &str> = snapshot
                    .entities
                    .iter()
                    .map(|e| (e.entity_id.as_str(), e.asset.as_str()))
                    .collect();
                if let Some(entities) = value["entities"].as_array_mut() {
                    for ent in entities {
                        let Some(eid) = ent["entity_id"].as_str() else {
                            continue;
                        };
                        let Some(&asset_id) = entity_assets.get(eid) else {
                            continue;
                        };
                        let Some(binding) = catalog.assets.get(asset_id) else {
                            continue;
                        };
                        let mut submeshes = Vec::with_capacity(binding.submesh_materials.len());
                        for (idx, mat_hash) in binding.submesh_materials.iter().enumerate() {
                            let mat_info = vectis_world::load_and_validate_material_asset(
                                &snapshot.build_dir,
                                mat_hash,
                            )
                            .ok()
                            .map(|(m, _)| m);
                            let src_info = binding.submesh_material_sources.get(idx);
                            submeshes.push(json!({
                                "submesh_index": idx,
                                "material_hash": mat_hash,
                                "material_name": src_info.and_then(|s| s.material_name.clone()),
                                "alpha_mode": mat_info.as_ref().map(|m| m.alpha_mode),
                                "alpha_cutoff": mat_info.as_ref().map(|m| m.alpha_cutoff),
                                "double_sided": mat_info.as_ref().map(|m| m.double_sided),
                                "base_color_factor": mat_info.as_ref().map(|m| m.base_color_factor),
                                "metallic_factor": mat_info.as_ref().map(|m| m.metallic_factor),
                                "roughness_factor": mat_info.as_ref().map(|m| m.roughness_factor),
                                "emissive_factor": mat_info.as_ref().map(|m| m.emissive_factor),
                                "emissive_strength": mat_info.as_ref().map(|m| m.emissive_strength),
                                "texture_slots": src_info.map(|s| &s.texture_slots),
                            }));
                        }
                        ent["material_summary"] = json!({
                            "asset": asset_id,
                            "geometry_hash": binding.geometry_hash,
                            "submeshes": submeshes,
                        });
                    }
                }
            }
        }
    }
    let telem_path = req
        .snapshot_root
        .join(&req.snapshot_id)
        .join(crate::VEHICLE_TELEMETRY_FILE);
    if has_entities && telem_path.is_file() {
        if let Ok(bytes) = std::fs::read(&telem_path) {
            if let Ok(Value::Object(telem_map)) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(entities) = value["entities"].as_array_mut() {
                    for ent in entities {
                        if let Some(eid) = ent["entity_id"].as_str() {
                            if let Some(vt) = telem_map.get(eid) {
                                ent["vehicle_telemetry"] = vt.clone();
                            }
                        }
                    }
                }
            }
        }
    }
    if let Some(id) = compare {
        req.snapshot_id = id.clone();
        let old = inspect_selected(&req, fields.as_ref())?;
        let before = field_map(&old);
        let after = field_map(&data);
        let keys = before.keys().chain(after.keys()).collect::<BTreeSet<_>>();
        let mut changes = Vec::new();
        for key in keys {
            let (a, b) = (before.get(key), after.get(key));
            if a != b {
                changes.push(json!({"entity_id":key.0,"field_path":key.1,"before":a,"after":b}));
            }
        }
        let light_before = light_field_map(&old);
        let light_after = light_field_map(&data);
        let light_keys = light_before
            .keys()
            .chain(light_after.keys())
            .collect::<BTreeSet<_>>();
        for key in light_keys {
            let (a, b) = (light_before.get(key), light_after.get(key));
            if a != b {
                changes.push(json!({"light_id":key.0,"field_path":key.1,"before":a,"after":b}));
            }
        }
        value["compare_snapshot_id"] = json!(id);
        value["changes"] = json!(changes);
    }
    Ok(value)
}
