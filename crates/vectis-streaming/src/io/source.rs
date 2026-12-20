//! File-backed chunk decoding and content-addressed sharing within a revision.
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use sha2::{Digest, Sha256};
use vectis_math::ChunkCoord;
use vectis_protocol::is_identity_rotation;
use vectis_world::assets::{
    load_geometry_with_reader, load_material_with_reader, load_texture_with_reader,
};
use vectis_world::residency::validate_instance_mesh_binding;
use vectis_world::stream_index::instance_bytes;
use vectis_world::{
    chunk_key, load_asset_catalog, sha256_hex, validate_baked_chunk_header, AssetCatalogManifest,
    BakedChunk, WorldManifest, CHUNK_FORMAT_VERSION,
};

use super::{DiskRead, IoPhase, LoadedChunk, RequestId, Resource, ResourceKey, Shared};

enum Entry<V> {
    Loading(Arc<OnceLock<Result<Arc<V>, String>>>),
    Resident(Weak<V>),
}

/// Waiters share the in-progress read, including a failure. A later attempt can
/// retry failures. A successful entry never pins the payload once owners leave.
struct Pool<K, V>(Mutex<BTreeMap<K, Entry<V>>>);

impl<K: Ord + Clone, V> Pool<K, V> {
    fn new() -> Self {
        Self(Mutex::default())
    }

    fn acquire(&self, key: &K, load: impl FnOnce() -> Result<V, String>) -> Result<Arc<V>, String> {
        let flight = {
            let mut map = self.0.lock().unwrap();
            match map.get(key) {
                Some(Entry::Loading(flight)) => Arc::clone(flight),
                existing => {
                    if let Some(Entry::Resident(weak)) = existing {
                        if let Some(payload) = weak.upgrade() {
                            return Ok(payload);
                        }
                    }
                    let flight = Arc::new(OnceLock::new());
                    map.insert(key.clone(), Entry::Loading(Arc::clone(&flight)));
                    flight
                }
            }
        };
        // No map or queue lock is held while a file is read or a waiter sleeps.
        let result = flight.get_or_init(|| load().map(Arc::new)).clone();
        let mut map = self.0.lock().unwrap();
        if matches!(map.get(key), Some(Entry::Loading(current)) if Arc::ptr_eq(&flight, current)) {
            if let Ok(payload) = &result {
                map.insert(key.clone(), Entry::Resident(Arc::downgrade(payload)));
            } else {
                map.remove(key);
            }
        }
        result
    }
}

pub(super) struct Source {
    root: PathBuf,
    pub(super) manifest: WorldManifest,
    pub(super) catalog: AssetCatalogManifest,
    pub(super) assets: super::AssetSource,
    files: Pool<ChunkCoord, BakedChunk>,
    resources: Pool<ResourceKey, Resource>,
}

impl Source {
    pub(super) fn open(
        root: &Path,
        manifest: &WorldManifest,
        assets: super::AssetSource,
    ) -> Result<Self, String> {
        if manifest.format_version != CHUNK_FORMAT_VERSION {
            return Err(format!(
                "unsupported manifest version {}",
                manifest.format_version
            ));
        }
        let catalog =
            load_asset_catalog(root, &manifest.world_revision).map_err(|e| e.to_string())?;
        Ok(Self {
            root: root.to_owned(),
            manifest: manifest.clone(),
            catalog,
            assets,
            files: Pool::new(),
            resources: Pool::new(),
        })
    }

    fn chunk(
        &self,
        shared: &Shared,
        id: &RequestId,
        chunk: ChunkCoord,
    ) -> Result<Arc<BakedChunk>, String> {
        self.files.acquire(&chunk, || {
            let relative = self
                .manifest
                .chunk_files
                .get(&chunk_key(chunk))
                .ok_or_else(|| format!("missing chunk {chunk} in revision {}", id.revision))?;
            if relative
                .components()
                .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
            {
                return Err(format!("invalid chunk path {}", relative.display()));
            }
            let path = self.root.join(relative);
            let raw = fs::read(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
            shared.record(DiskRead {
                id: id.clone(),
                chunk,
                resource: None,
                bytes: raw.len() as u64,
            });
            // The baker names immutable chunks with a 16-digit content digest.
            if let Some((_, digest)) = path
                .file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| s.rsplit_once('_'))
            {
                if digest.len() == 16 && !sha256_hex(&raw).starts_with(digest) {
                    return Err(format!("chunk content mismatch: {}", path.display()));
                }
            }
            let file: BakedChunk = serde_json::from_slice(&raw)
                .map_err(|e| format!("decoding {}: {e}", path.display()))?;
            if file.chunk != chunk {
                return Err(format!(
                    "requested {chunk}, decoded {} in {}",
                    file.chunk,
                    path.display()
                ));
            }
            validate_baked_chunk_header(&self.manifest, &file).map_err(|e| e.to_string())?;
            for instance in &file.instances {
                validate_instance_mesh_binding(&self.manifest, chunk, instance)
                    .map_err(|e| e.to_string())?;
                if self.manifest.entity_chunk_index.get(&instance.entity_id) != Some(&chunk) {
                    return Err(format!(
                        "unexpected owner {chunk} for {}",
                        instance.entity_id
                    ));
                }
            }
            Ok(file)
        })
    }

    fn resource(
        &self,
        shared: &Shared,
        id: &RequestId,
        key: &ResourceKey,
    ) -> Result<Arc<Resource>, String> {
        self.resources.acquire(key, || {
            let expected = match key {
                ResourceKey::Geometry(h) => self.catalog.geometries.get(h).map(|e| e.decoded_bytes),
                ResourceKey::Material(h) => self.catalog.materials.get(h).map(|e| e.decoded_bytes),
                ResourceKey::Texture(h) => self.catalog.textures.get(h).map(|e| e.decoded_bytes),
            }
            .ok_or_else(|| format!("missing catalog entry for {key:?}"))?;
            let mut bytes = 0;
            let read = |path: &Path| {
                let data = fs::read(path)?;
                bytes += data.len() as u64;
                Ok(data)
            };
            let decoded = match key {
                ResourceKey::Geometry(h) => {
                    load_geometry_with_reader(&self.root, h, read).map(Resource::Geometry)
                }
                ResourceKey::Material(h) => load_material_with_reader(&self.root, h, read)
                    .map(|(m, _)| Resource::Material(m)),
                ResourceKey::Texture(h) => {
                    load_texture_with_reader(&self.root, h, read).map(Resource::Texture)
                }
            };
            if bytes > 0 {
                shared.record(DiskRead {
                    id: id.clone(),
                    chunk: id.chunk,
                    resource: Some(key.clone()),
                    bytes,
                });
            }
            let resource = decoded.map_err(|e| e.to_string())?;
            if resource.cpu_bytes() != expected {
                return Err(format!("catalog byte mismatch for {key:?}"));
            }
            Ok(resource)
        })
    }

    pub(super) fn load(&self, shared: &Shared, id: &RequestId) -> Result<LoadedChunk, String> {
        let file = self.chunk(shared, id, id.chunk)?;
        if !shared.enter(id, IoPhase::Decoding) {
            return Err("request cancelled".into());
        }
        // Backfill only the referenced primary records. An external reference
        // never recursively pulls in the primary chunk's other dependencies.
        let mut entities = BTreeMap::new();
        let mut rotations = BTreeMap::new();
        let mut physics_specs = BTreeMap::new();
        let mut initial_params = BTreeMap::new();
        for instance in &file.instances {
            if entities
                .insert(instance.entity_id.clone(), instance.to_snapshot_record())
                .is_some()
            {
                return Err(format!("duplicate instance {}", instance.entity_id));
            }
            if !is_identity_rotation(&instance.rotation) {
                rotations.insert(instance.entity_id.clone(), instance.rotation);
            }
            if let Some(ref spec) = instance.physics {
                physics_specs.insert(instance.entity_id.clone(), spec.clone());
                initial_params.insert(instance.entity_id.clone(), instance.to_initial_params());
            } else if !is_identity_rotation(&instance.rotation) {
                initial_params.insert(instance.entity_id.clone(), instance.to_initial_params());
            }
        }
        let mut owners = BTreeMap::new();
        for reference in &file.external_refs {
            let home = reference.primary_chunk;
            let owner = match owners.entry(home) {
                std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                std::collections::btree_map::Entry::Vacant(entry) => {
                    if !shared.current(id) {
                        return Err("request cancelled".into());
                    }
                    entry.insert(self.chunk(shared, id, home)?)
                }
            };
            let index = owner
                .instances
                .binary_search_by(|i| i.entity_id.cmp(&reference.entity_id))
                .map_err(|_| format!("missing primary {} in {home}", reference.entity_id))?;
            let instance = &owner.instances[index];
            if !instance.intersected_chunks.contains(&id.chunk)
                || entities
                    .insert(instance.entity_id.clone(), instance.to_snapshot_record())
                    .is_some()
            {
                return Err(format!(
                    "invalid external reference {} in {}",
                    instance.entity_id, id.chunk
                ));
            }
            if !is_identity_rotation(&instance.rotation) {
                rotations.insert(instance.entity_id.clone(), instance.rotation);
            }
            if let Some(ref spec) = instance.physics {
                physics_specs.insert(instance.entity_id.clone(), spec.clone());
                initial_params.insert(instance.entity_id.clone(), instance.to_initial_params());
            } else if !is_identity_rotation(&instance.rotation) {
                initial_params.insert(instance.entity_id.clone(), instance.to_initial_params());
            }
        }
        let mut resources = BTreeMap::new();
        let mut bindings = Sha256::new();
        let assets: BTreeSet<_> = entities.values().map(|i| &i.asset).collect();
        for asset in assets {
            let binding = self
                .catalog
                .assets
                .get(asset)
                .ok_or_else(|| format!("missing catalog binding for {asset}"))?;
            let geometry = ResourceKey::Geometry(binding.geometry_hash.clone());
            // A resource set alone cannot distinguish two assets exchanging materials.
            bindings.update(
                serde_json::to_vec(&(
                    asset,
                    &binding.geometry_hash,
                    &binding.submesh_materials,
                    &binding.texture_hashes,
                ))
                .map_err(|e| e.to_string())?,
            );
            if self.assets == super::AssetSource::RenderPack {
                if self.manifest.shared_meshes.get(asset) != Some(&binding.shared_mesh_hash) {
                    return Err(format!("packed geometry binding mismatch for {asset}"));
                }
                continue;
            }
            let keys = std::iter::once(geometry.clone())
                .chain(
                    binding
                        .submesh_materials
                        .iter()
                        .cloned()
                        .map(ResourceKey::Material),
                )
                .chain(
                    binding
                        .texture_hashes
                        .iter()
                        .filter(|_| self.assets == super::AssetSource::Baked)
                        .cloned()
                        .map(ResourceKey::Texture),
                );
            for key in keys {
                if let std::collections::btree_map::Entry::Vacant(entry) = resources.entry(key) {
                    if !shared.current(id) {
                        return Err("request cancelled".into());
                    }
                    let payload = self.resource(shared, id, entry.key())?;
                    entry.insert(payload);
                }
            }
            let Resource::Geometry(data) = &*resources[&geometry] else {
                unreachable!()
            };
            if self.manifest.shared_meshes.get(asset) != Some(&binding.shared_mesh_hash)
                || data.asset.shared_mesh_hash != binding.shared_mesh_hash
                || data.asset.submeshes.len() != binding.submesh_materials.len()
            {
                return Err(format!("geometry binding mismatch for {asset}"));
            }
            // External pixels are resolved from the same catalog by the renderer.
            // Keep hashes in the binding digest and check material slots either way.
            for hash in &binding.submesh_materials {
                let Resource::Material(mat) = &*resources[&ResourceKey::Material(hash.clone())]
                else {
                    unreachable!()
                };
                for (_slot, tex) in mat.all_texture_bindings() {
                    if !binding.texture_hashes.contains(&tex.texture_hash)
                        || !self.catalog.textures.contains_key(&tex.texture_hash)
                    {
                        return Err(format!("missing texture binding for {asset}"));
                    }
                }
            }
        }
        Ok(LoadedChunk {
            chunk: id.chunk,
            binding_digest: bindings.finalize().into(),
            instance_bytes: entities.values().map(instance_bytes).sum(),
            entities: entities.into_values().collect(),
            rotations,
            physics_specs,
            initial_params,
            resources,
        })
    }
}
