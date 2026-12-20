//! The primary catalog remains the M2 CPU working set. Additional render geometry
//! lives in the same content store and is bound by revision dependencies.
use super::*;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Level {
    asset: String,
    first_index: u32,
    index_count: u32,
}

fn invalid(msg: impl Into<String>) -> ProtocolError {
    ProtocolError::new(ErrorCode::BakeFailed, msg.into())
}

pub(super) fn bake(
    req: &WorldBuildRequest,
    opts: &WorldBuildOptions,
    bindings: &BTreeMap<String, AssetBindingRecord>,
    primary: &StagedArtifacts,
) -> Result<Vec<DependencyEntry>, ProtocolError> {
    let root = req.world_file.parent().unwrap_or(Path::new("."));
    let path = root.join("lods.json");
    let raw = match fs::read(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(invalid(format!("{}: {e}", path.display()))),
    };
    let table: BTreeMap<String, [Level; 2]> =
        serde_json::from_slice(&raw).map_err(|e| invalid(format!("{}: {e}", path.display())))?;
    let mut deps = vec![DependencyEntry {
        kind: "lod_table".into(),
        name: "lods.json".into(),
        path,
        sha256: sha256_hex(&raw),
    }];
    let mut extra = StagedArtifacts::default();
    for (name, [near, far]) in table {
        let Some(binding) = bindings.get(&name) else {
            continue;
        };
        let loaded_detailed;
        let detailed = if let Some(g) = primary.geometries.get(&binding.geometry_hash) {
            g
        } else {
            loaded_detailed =
                load_and_validate_geometry_asset(&req.build_dir, &binding.geometry_hash)?;
            &loaded_detailed.asset
        };
        if near.asset != name || near.first_index != 0 || near.index_count != detailed.index_count {
            return Err(invalid(format!(
                "lods.json near range disagrees with {name}"
            )));
        }
        let WorldAssetKind::Gltf {
            path: src,
            mesh_index,
        } = classify_world_asset(root, &far.asset).map_err(invalid)?
        else {
            return Err(invalid(format!("expected glTF LOD for {name}")));
        };
        let imported = match mesh_index {
            None => import_gltf_static_with_settings(&src, &opts.import_settings)?,
            Some(idx) => {
                let mut parsed = ParsedGltfFile::open(&src)?;
                import_gltf_mesh_local(&mut parsed, idx, &opts.import_settings)?
            }
        };
        let simple =
            GeometryAsset::from_imported_geometry(&imported.geometry, &opts.import_settings);
        if far.first_index != 0
            || far.index_count != simple.index_count
            || far.index_count >= near.index_count
            || simple.local_bounds != detailed.local_bounds
            || simple.submeshes.len() != binding.submesh_materials.len()
        {
            return Err(invalid(format!(
                "lods.json far geometry/range mismatch for {name}"
            )));
        }
        // LOD replaces geometry only. Primitive i retains material i of the near mesh.
        for dep in imported.dependencies {
            deps.push(DependencyEntry {
                kind: format!("lod_source_{}", dep.kind),
                name: format!("{name}#{}", dep.uri),
                path: dep.path,
                sha256: dep.sha256,
            });
        }
        let hash = simple.geometry_hash.clone();
        deps.push(DependencyEntry {
            kind: "lod_geometry".into(),
            name,
            path: shared_geometry_path(Path::new(""), &hash),
            sha256: hash.clone(),
        });
        extra.geometries.entry(hash).or_insert(simple);
    }
    write_staged_artifacts(&req.build_dir, req.full_rebake, opts.fail_at, &extra)?;
    for hash in extra.geometries.keys() {
        load_and_validate_geometry_asset(&req.build_dir, hash)?;
    }
    Ok(deps)
}
