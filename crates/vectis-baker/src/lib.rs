//! Incremental and full world baker producing content-addressed shared meshes,
//! separated geometry/material/texture artifacts, versioned asset reference tables,
//! immutable `.vchunk` static instance tables, provenance indices, and atomically
//! published `WorldManifest` revisions.

pub mod cluster_lod;
mod lod;
pub mod meshlet;
mod shaders;
pub use shaders::{load_m1_shaders, load_world_shader, M1Shaders};

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use sha2::{Digest, Sha256};
use vectis_math::{Aabb64, ChunkCoord};
use vectis_protocol::{
    ErrorCode, LightKind, LocalLightSpec, ProtocolError, WorldBuildReport, WorldBuildRequest,
    WorldValidateReport, WorldValidationIssue,
};
use vectis_world::{
    build_submesh_material_sources, chunk_key, compute_bake_format_versions_hash,
    compute_import_config_hash, compute_shared_mesh_hash, encode_geometry_binary,
    encode_shared_mesh_binary, load_and_validate_shared_mesh, load_provenance_index,
    load_world_manifest, parse_and_merge_kdl_world, sha256_hex, shared_mesh_path,
    validate_baked_chunk_header, validation_report_to_error, BakedChunk, ChunkStaticInstance,
    CrossChunkRef, DependencyEntry, LatestRevisionPointer, MergedWorld, ProvenanceIndex,
    SharedMeshAsset, SubmeshMaterialSourceInfo, WorldManifest, CHUNK_FORMAT_VERSION,
};

pub use vectis_world::{
    asset_catalog_path, classify_world_asset, compute_geometry_hash, compute_logic_hash_v3,
    compute_material_hash, compute_texture_hash, decode_geometry_bytes, decode_png_bytes_rgba8,
    decode_png_rgba8, decode_shared_mesh_bytes, home_chunk_for_aabb, import_gltf_mesh_local,
    import_gltf_static, import_gltf_static_with_settings, load_and_validate_geometry_asset,
    load_and_validate_material_asset, load_and_validate_texture_asset, load_asset_catalog,
    shared_geometry_path, shared_material_path, shared_texture_meta_path,
    shared_texture_pixels_path, texture_slot_channel_roles, transform_local_bounds_to_world,
    validate_world, validate_world_with_settings, AlphaMode, ArtifactRefEntry, AssetBindingRecord,
    AssetCatalogManifest, ColorSpace, DecodedPng, GeometryAsset, GeometrySubmesh,
    GltfImportSettings, GltfVertex, ImportedGltfAsset, ImportedGltfDependency,
    ImportedGltfGeometry, ImportedGltfMaterial, ImportedGltfTexture, ImportedMaterialTextureRef,
    ImportedPrimitive, LoadedCatalogAsset, LoadedGeometryAsset, LoadedTextureAsset, MaterialAsset,
    MaterialHashParams, MaterialTextureBinding, ParsedGltfFile, SharedAssetCache,
    SharedAssetCacheStats, TextureArtifactRefEntry, TextureAsset, TextureMagFilter,
    TextureMinFilter, TexturePixelFormat, TextureSamplerDesc, TextureSlotSourceInfo, TextureWrap,
    WorldAssetKind, ASSET_CATALOG_FORMAT_VERSION, GEOMETRY_ARTIFACT_VERSION, GEOMETRY_BINARY_MAGIC,
    GLTF_IMPORTER_VERSION, GLTF_VERTEX_STRIDE_BYTES, MATERIAL_ARTIFACT_VERSION,
    SHARED_MESH_BINARY_MAGIC, SHARED_MESH_BINARY_VERSION, TEXTURE_ARTIFACT_VERSION,
    UNIT_BOX_LOCAL_BOUNDS,
};

static ATOMIC_TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Stages where mid-bake I/O or verification failures can be simulated to verify
/// atomic publication and preservation of the previously published revision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BakeFailStage {
    WriteSharedGeometry,
    WriteSharedMaterial,
    WriteSharedTexture,
    WriteChunk,
    WriteProvenance,
    WriteAssetCatalog,
    WriteManifest,
    VerifyArtifacts,
    PublishLatestPointer,
}

/// Optional baker configuration extending [`WorldBuildRequest`].
#[derive(Debug, Clone, Default)]
pub struct WorldBuildOptions {
    pub import_settings: GltfImportSettings,
    pub fail_at: Option<BakeFailStage>,
}

/// Result of standalone glTF artifact baking (`bake_gltf_artifacts`).
#[derive(Debug, Clone, PartialEq)]
pub struct BakedGltfArtifactsReport {
    pub source_gltf: PathBuf,
    pub import_settings: GltfImportSettings,
    pub geometry_hash: String,
    pub shared_mesh_hash: String,
    pub local_bounds: Aabb64,
    pub submesh_materials: Vec<String>,
    pub texture_hashes: Vec<String>,
    pub geometries_reused: usize,
    pub geometries_written: usize,
    pub shared_meshes_reused: usize,
    pub shared_meshes_written: usize,
    pub materials_reused: usize,
    pub materials_written: usize,
    pub textures_reused: usize,
    pub textures_written: usize,
    pub dependencies: Vec<ImportedGltfDependency>,
}

/// Build the canonical unit box mesh `[-1, 1]^3` (scaled per instance by `half_extents`)
/// with outward face normals for simple directional shading.
pub fn build_unit_box_mesh(asset_id: &str) -> SharedMeshAsset {
    #[rustfmt::skip]
    let vertices: Vec<[f32; 6]> = vec![
        // +Y (top roof)
        [-1.0,  1.0, -1.0,  0.0,  1.0,  0.0],
        [ 1.0,  1.0, -1.0,  0.0,  1.0,  0.0],
        [ 1.0,  1.0,  1.0,  0.0,  1.0,  0.0],
        [-1.0,  1.0,  1.0,  0.0,  1.0,  0.0],
        // -Y (bottom)
        [-1.0, -1.0,  1.0,  0.0, -1.0,  0.0],
        [ 1.0, -1.0,  1.0,  0.0, -1.0,  0.0],
        [ 1.0, -1.0, -1.0,  0.0, -1.0,  0.0],
        [-1.0, -1.0, -1.0,  0.0, -1.0,  0.0],
        // +X
        [ 1.0, -1.0, -1.0,  1.0,  0.0,  0.0],
        [ 1.0, -1.0,  1.0,  1.0,  0.0,  0.0],
        [ 1.0,  1.0,  1.0,  1.0,  0.0,  0.0],
        [ 1.0,  1.0, -1.0,  1.0,  0.0,  0.0],
        // -X
        [-1.0, -1.0,  1.0, -1.0,  0.0,  0.0],
        [-1.0, -1.0, -1.0, -1.0,  0.0,  0.0],
        [-1.0,  1.0, -1.0, -1.0,  0.0,  0.0],
        [-1.0,  1.0,  1.0, -1.0,  0.0,  0.0],
        // +Z
        [-1.0, -1.0,  1.0,  0.0,  0.0,  1.0],
        [ 1.0, -1.0,  1.0,  0.0,  0.0,  1.0],
        [ 1.0,  1.0,  1.0,  0.0,  0.0,  1.0],
        [-1.0,  1.0,  1.0,  0.0,  0.0,  1.0],
        // -Z
        [ 1.0, -1.0, -1.0,  0.0,  0.0, -1.0],
        [-1.0, -1.0, -1.0,  0.0,  0.0, -1.0],
        [-1.0,  1.0, -1.0,  0.0,  0.0, -1.0],
        [ 1.0,  1.0, -1.0,  0.0,  0.0, -1.0],
    ];

    let mut indices = Vec::with_capacity(36);
    for face in 0..6u32 {
        let base = face * 4;
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    let mesh_hash = compute_shared_mesh_hash(&vertices, &indices);

    SharedMeshAsset {
        mesh_hash,
        asset_id: asset_id.to_string(),
        vertex_count: vertices.len() as u32,
        index_count: indices.len() as u32,
        vertices,
        indices,
    }
}

/// Write `bytes` to a unique sibling temporary file, flush & sync it to disk, and
/// atomically replace `path` via `fs::rename` WITHOUT deleting the previous `path` first.
fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> Result<(), ProtocolError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::IoError,
                    format!("create dir {} failed: {e}", parent.display()),
                )
            })?;
        }
    }
    let seq = ATOMIC_TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let temp_name = format!("{file_name}.tmp.{}.{seq}", std::process::id());
    let tmp = if let Some(stage) = std::env::var_os("VECTIS_BAKE_STAGING") {
        let stage = PathBuf::from(stage);
        fs::create_dir_all(&stage)
            .map_err(|e| ProtocolError::new(ErrorCode::IoError, e.to_string()))?;
        stage.join(temp_name)
    } else {
        path.with_file_name(temp_name)
    };
    {
        let mut file = fs::File::create(&tmp).map_err(|e| {
            ProtocolError::new(
                ErrorCode::IoError,
                format!("create temp file {} failed: {e}", tmp.display()),
            )
        })?;
        file.write_all(bytes).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            ProtocolError::new(
                ErrorCode::IoError,
                format!("write temp file {} failed: {e}", tmp.display()),
            )
        })?;
        file.sync_all().map_err(|e| {
            let _ = fs::remove_file(&tmp);
            ProtocolError::new(
                ErrorCode::IoError,
                format!("sync temp file {} failed: {e}", tmp.display()),
            )
        })?;
    }
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        ProtocolError::new(
            ErrorCode::IoError,
            format!("atomic publish {} failed: {e}", path.display()),
        )
    })
}

fn maybe_fail(fail_at: Option<BakeFailStage>, stage: BakeFailStage) -> Result<(), ProtocolError> {
    if fail_at == Some(stage) {
        return Err(ProtocolError::new(
            ErrorCode::IoError,
            format!("simulated I/O failure at bake stage {stage:?}"),
        ));
    }
    Ok(())
}

fn file_disk_bytes(path: &Path) -> Result<u64, ProtocolError> {
    fs::metadata(path).map(|m| m.len()).map_err(|e| {
        ProtocolError::new(
            ErrorCode::IoError,
            format!("stat artifact {} failed: {e}", path.display()),
        )
    })
}

const STAGED_TEXTURE_PIXEL_BUDGET_BYTES: usize = 512 * 1024 * 1024;

enum StagedTexturePixels {
    InMemory(Vec<u8>),
    ReDecodeFrom(PathBuf),
}

#[derive(Default)]
struct StagedArtifacts {
    meshes: BTreeMap<String, SharedMeshAsset>,
    geometries: BTreeMap<String, GeometryAsset>,
    materials: BTreeMap<String, MaterialAsset>,
    textures: BTreeMap<String, (TextureAsset, StagedTexturePixels)>,
    in_memory_texture_bytes: usize,
}

#[derive(Default)]
struct ArtifactWriteStats {
    shared_meshes_reused: usize,
    shared_meshes_written: usize,
    geometries_reused: usize,
    geometries_written: usize,
    materials_reused: usize,
    materials_written: usize,
    textures_reused: usize,
    textures_written: usize,
    catalog_geometries: BTreeMap<String, ArtifactRefEntry>,
    catalog_materials: BTreeMap<String, ArtifactRefEntry>,
    catalog_textures: BTreeMap<String, TextureArtifactRefEntry>,
}

fn stage_imported_gltf(
    imported: &ImportedGltfAsset,
    import_settings: &GltfImportSettings,
    staged: &mut StagedArtifacts,
) -> (
    String,
    String,
    Vec<String>,
    Vec<String>,
    Vec<SubmeshMaterialSourceInfo>,
) {
    let mut known_tex_hashes = BTreeMap::new();
    stage_imported_gltf_dedup(imported, import_settings, staged, &mut known_tex_hashes)
}

fn stage_imported_gltf_dedup(
    imported: &ImportedGltfAsset,
    import_settings: &GltfImportSettings,
    staged: &mut StagedArtifacts,
    known_tex_hashes: &mut BTreeMap<(PathBuf, ColorSpace), String>,
) -> (
    String,
    String,
    Vec<String>,
    Vec<String>,
    Vec<SubmeshMaterialSourceInfo>,
) {
    let geom = GeometryAsset::from_imported_geometry(&imported.geometry, import_settings);
    let geometry_hash = geom.geometry_hash.clone();
    let shared_mesh = geom.to_shared_mesh_asset(&format!("geometry:{geometry_hash}"));
    let shared_mesh_hash = shared_mesh.mesh_hash.clone();

    staged
        .geometries
        .entry(geometry_hash.clone())
        .or_insert(geom);
    staged
        .meshes
        .entry(shared_mesh_hash.clone())
        .or_insert(shared_mesh);

    let mut imported_tex_hashes = Vec::with_capacity(imported.textures.len());
    for tex in &imported.textures {
        let tex_key = (tex.resolved_path.clone(), tex.color_space);
        let thash = if let Some(existing) = known_tex_hashes.get(&tex_key) {
            existing.clone()
        } else {
            let tex_asset = TextureAsset::from_imported(tex);
            let h = tex_asset.texture_hash.clone();
            if !staged.textures.contains_key(&h) {
                let pixels = if staged.in_memory_texture_bytes + tex.rgba8_pixels.len()
                    <= STAGED_TEXTURE_PIXEL_BUDGET_BYTES
                {
                    staged.in_memory_texture_bytes += tex.rgba8_pixels.len();
                    StagedTexturePixels::InMemory(tex.rgba8_pixels.clone())
                } else {
                    StagedTexturePixels::ReDecodeFrom(tex.resolved_path.clone())
                };
                staged.textures.insert(h.clone(), (tex_asset, pixels));
            }
            known_tex_hashes.insert(tex_key, h.clone());
            h
        };
        imported_tex_hashes.push(thash);
    }

    let mut imported_mat_hashes = Vec::with_capacity(imported.materials.len());
    for mat in &imported.materials {
        let mat_asset = MaterialAsset::from_imported(mat, &imported_tex_hashes);
        let mhash = mat_asset.material_hash.clone();
        staged.materials.entry(mhash.clone()).or_insert(mat_asset);
        imported_mat_hashes.push(mhash);
    }

    let mut submesh_materials = Vec::with_capacity(imported.geometry.primitives.len());
    let mut used_textures = BTreeSet::new();
    for prim in &imported.geometry.primitives {
        let mat_hash = imported_mat_hashes[prim.material_slot].clone();
        if let Some(mat_asset) = staged.materials.get(&mat_hash) {
            for (_slot, tb) in mat_asset.all_texture_bindings() {
                used_textures.insert(tb.texture_hash.clone());
            }
        }
        submesh_materials.push(mat_hash);
    }
    let submesh_material_sources =
        build_submesh_material_sources(imported, &imported_mat_hashes, &imported_tex_hashes);

    (
        geometry_hash,
        shared_mesh_hash,
        submesh_materials,
        used_textures.into_iter().collect(),
        submesh_material_sources,
    )
}

fn write_staged_artifacts(
    build_dir: &Path,
    full_rebake: bool,
    fail_at: Option<BakeFailStage>,
    staged: &StagedArtifacts,
) -> Result<ArtifactWriteStats, ProtocolError> {
    let mut stats = ArtifactWriteStats::default();

    // 1. Textures (`.rgba8` pixel payload + `.vtex` metadata)
    for (tex_hash, (tex_meta, pixel_source)) in &staged.textures {
        let meta_path = shared_texture_meta_path(build_dir, tex_hash);
        let pixels_path = shared_texture_pixels_path(build_dir, tex_hash);
        let (meta_disk, pixels_disk) =
            if !full_rebake && meta_path.is_file() && pixels_path.is_file() {
                stats.textures_reused += 1;
                (file_disk_bytes(&meta_path)?, file_disk_bytes(&pixels_path)?)
            } else {
                maybe_fail(fail_at, BakeFailStage::WriteSharedTexture)?;
                let meta_bytes = serde_json::to_vec_pretty(tex_meta).map_err(|e| {
                    ProtocolError::new(
                        ErrorCode::BakeFailed,
                        format!("serialize texture metadata '{tex_hash}' failed: {e}"),
                    )
                })?;
                let pixels_len = match pixel_source {
                    StagedTexturePixels::InMemory(rgba8_pixels) => {
                        write_atomic_bytes(&pixels_path, rgba8_pixels)?;
                        rgba8_pixels.len() as u64
                    }
                    StagedTexturePixels::ReDecodeFrom(src_path) => {
                        let decoded = decode_png_rgba8(src_path)?;
                        let actual_sha = sha256_hex(&decoded.rgba8_pixels);
                        if actual_sha != tex_meta.pixels_sha256 {
                            return Err(ProtocolError::new(
                                ErrorCode::VerificationFailed,
                                format!(
                                    "texture '{}' changed on disk during bake",
                                    src_path.display()
                                ),
                            ));
                        }
                        write_atomic_bytes(&pixels_path, &decoded.rgba8_pixels)?;
                        decoded.rgba8_pixels.len() as u64
                    }
                };
                write_atomic_bytes(&meta_path, &meta_bytes)?;
                stats.textures_written += 1;
                (meta_bytes.len() as u64, pixels_len)
            };

        stats.catalog_textures.insert(
            tex_hash.clone(),
            TextureArtifactRefEntry {
                metadata_path: PathBuf::from("shared")
                    .join("textures")
                    .join(format!("{tex_hash}.vtex")),
                pixels_path: tex_meta.pixels_file.clone(),
                sha256: tex_hash.clone(),
                width: tex_meta.width,
                height: tex_meta.height,
                color_space: tex_meta.color_space,
                pixel_format: tex_meta.pixel_format,
                source_png_disk_bytes: tex_meta.source_png_disk_bytes,
                artifact_disk_bytes: meta_disk + pixels_disk,
                decoded_bytes: tex_meta.decoded_bytes,
            },
        );
    }

    // 2. Materials (`.vmat`)
    for (mat_hash, mat_asset) in &staged.materials {
        let mat_path = shared_material_path(build_dir, mat_hash);
        let disk_bytes = if !full_rebake && mat_path.is_file() {
            stats.materials_reused += 1;
            file_disk_bytes(&mat_path)?
        } else {
            maybe_fail(fail_at, BakeFailStage::WriteSharedMaterial)?;
            let bytes = serde_json::to_vec_pretty(mat_asset).map_err(|e| {
                ProtocolError::new(
                    ErrorCode::BakeFailed,
                    format!("serialize material '{mat_hash}' failed: {e}"),
                )
            })?;
            write_atomic_bytes(&mat_path, &bytes)?;
            stats.materials_written += 1;
            bytes.len() as u64
        };
        stats.catalog_materials.insert(
            mat_hash.clone(),
            ArtifactRefEntry {
                path: PathBuf::from("shared")
                    .join("materials")
                    .join(format!("{mat_hash}.vmat")),
                sha256: mat_hash.clone(),
                disk_bytes,
                decoded_bytes: std::mem::size_of::<MaterialAsset>() as u64,
                vertex_count: 0,
                index_count: 0,
            },
        );
    }

    // 3. Separated geometry artifacts (`.vgeom` framed binary v2/v3)
    for (geom_hash, geom_asset) in &staged.geometries {
        let geom_path = shared_geometry_path(build_dir, geom_hash);
        let disk_bytes = if !full_rebake && geom_path.is_file() {
            stats.geometries_reused += 1;
            file_disk_bytes(&geom_path)?
        } else {
            maybe_fail(fail_at, BakeFailStage::WriteSharedGeometry)?;
            let bytes = encode_geometry_binary(geom_asset)?;
            write_atomic_bytes(&geom_path, &bytes)?;
            stats.geometries_written += 1;
            bytes.len() as u64
        };
        stats.catalog_geometries.insert(
            geom_hash.clone(),
            ArtifactRefEntry {
                path: PathBuf::from("shared")
                    .join("geometries")
                    .join(format!("{geom_hash}.vgeom")),
                sha256: geom_hash.clone(),
                disk_bytes,
                decoded_bytes: geom_asset.decoded_bytes,
                vertex_count: geom_asset.vertex_count,
                index_count: geom_asset.index_count,
            },
        );
    }

    // 4. Backward-compatible SharedMeshAsset (`.vmesh` framed binary)
    for (mesh_hash, mesh_asset) in &staged.meshes {
        let mesh_path = shared_mesh_path(build_dir, mesh_hash);
        if !full_rebake && mesh_path.is_file() {
            stats.shared_meshes_reused += 1;
        } else {
            maybe_fail(fail_at, BakeFailStage::WriteSharedGeometry)?;
            let bytes = encode_shared_mesh_binary(mesh_asset)?;
            write_atomic_bytes(&mesh_path, &bytes)?;
            stats.shared_meshes_written += 1;
        }
    }

    Ok(stats)
}

/// Independently import and bake a single `.gltf` into content-addressed geometry,
/// shared mesh, material, and texture artifacts under `build_dir`.
///
/// Validates the entire `.gltf`, external `.bin`, materials, and external `.png` images
/// in memory before writing any artifact to disk (so corrupted inputs produce zero
/// publishable artifacts).
pub fn bake_gltf_artifacts(
    gltf_path: &Path,
    build_dir: &Path,
    settings: &GltfImportSettings,
) -> Result<BakedGltfArtifactsReport, ProtocolError> {
    let imported = import_gltf_static_with_settings(gltf_path, settings)?;
    let mut staged = StagedArtifacts::default();
    let (geometry_hash, shared_mesh_hash, submesh_materials, texture_hashes, _sources) =
        stage_imported_gltf(&imported, settings, &mut staged);

    let write_stats = write_staged_artifacts(build_dir, false, None, &staged)?;

    // Strictly verify every referenced artifact on disk before returning success.
    load_and_validate_geometry_asset(build_dir, &geometry_hash)?;
    load_and_validate_shared_mesh(build_dir, &shared_mesh_hash)?;
    for mat_hash in &submesh_materials {
        load_and_validate_material_asset(build_dir, mat_hash)?;
    }
    for tex_hash in &texture_hashes {
        load_and_validate_texture_asset(build_dir, tex_hash)?;
    }

    Ok(BakedGltfArtifactsReport {
        source_gltf: imported.source_gltf,
        import_settings: imported.import_settings,
        geometry_hash,
        shared_mesh_hash,
        local_bounds: imported.local_bounds,
        submesh_materials,
        texture_hashes,
        geometries_reused: write_stats.geometries_reused,
        geometries_written: write_stats.geometries_written,
        shared_meshes_reused: write_stats.shared_meshes_reused,
        shared_meshes_written: write_stats.shared_meshes_written,
        materials_reused: write_stats.materials_reused,
        materials_written: write_stats.materials_written,
        textures_reused: write_stats.textures_reused,
        textures_written: write_stats.textures_written,
        dependencies: imported.dependencies,
    })
}

fn sha256_file_streaming(path: &Path) -> Option<String> {
    let mut file = fs::File::open(path).ok()?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).ok()?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    Some(out)
}

fn hash_files_parallel(paths: &[PathBuf]) -> BTreeMap<PathBuf, Option<String>> {
    if paths.len() < 4 {
        return paths
            .iter()
            .map(|p| (p.clone(), sha256_file_streaming(p)))
            .collect();
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(paths.len());
    let chunk_size = paths.len().div_ceil(threads);
    let mut out = BTreeMap::new();
    std::thread::scope(|scope| {
        let handles: Vec<_> = paths
            .chunks(chunk_size)
            .map(|chunk| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .map(|p| (p.clone(), sha256_file_streaming(p)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        for h in handles {
            if let Ok(part) = h.join() {
                for (p, digest) in part {
                    out.insert(p, digest);
                }
            }
        }
    });
    out
}

fn prev_artifacts_present_on_disk(
    build_dir: &Path,
    prev_catalog: &AssetCatalogManifest,
    binding: &AssetBindingRecord,
) -> bool {
    let Some(geom_ref) = prev_catalog.geometries.get(&binding.geometry_hash) else {
        return false;
    };
    if fs::metadata(shared_geometry_path(build_dir, &binding.geometry_hash))
        .ok()
        .is_none_or(|m| !m.is_file() || m.len() != geom_ref.disk_bytes)
    {
        return false;
    }
    if fs::metadata(shared_mesh_path(build_dir, &binding.shared_mesh_hash))
        .ok()
        .is_none_or(|m| !m.is_file() || m.len() == 0)
    {
        return false;
    }
    for mat_hash in &binding.submesh_materials {
        let Some(mat_ref) = prev_catalog.materials.get(mat_hash) else {
            return false;
        };
        if fs::metadata(shared_material_path(build_dir, mat_hash))
            .ok()
            .is_none_or(|m| !m.is_file() || m.len() != mat_ref.disk_bytes)
        {
            return false;
        }
    }
    for tex_hash in &binding.texture_hashes {
        let Some(tex_ref) = prev_catalog.textures.get(tex_hash) else {
            return false;
        };
        let meta_len = fs::metadata(shared_texture_meta_path(build_dir, tex_hash))
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());
        let pixels_len = fs::metadata(shared_texture_pixels_path(build_dir, tex_hash))
            .ok()
            .filter(|m| m.is_file())
            .map(|m| m.len());
        match (meta_len, pixels_len) {
            (Some(ml), Some(pl))
                if ml + pl == tex_ref.artifact_disk_bytes && pl == tex_ref.decoded_bytes => {}
            _ => return false,
        }
    }
    true
}

fn verify_revision_before_publish(
    build_dir: &Path,
    world_revision: &str,
    prev_verified: Option<(&WorldManifest, &AssetCatalogManifest)>,
) -> Result<(), ProtocolError> {
    let manifest = load_world_manifest(build_dir, Some(world_revision))?;
    if manifest.world_revision != world_revision {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "manifest world_revision '{}' does not match expected '{world_revision}'",
                manifest.world_revision
            ),
        ));
    }

    let prov = load_provenance_index(build_dir, world_revision)?;
    if prov.world_revision != world_revision {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "provenance world_revision '{}' does not match expected '{world_revision}'",
                prov.world_revision
            ),
        ));
    }

    let catalog = load_asset_catalog(build_dir, world_revision)?;

    for program in manifest
        .dependencies
        .iter()
        .filter(|d| d.kind == "shader_program")
    {
        load_world_shader(build_dir, &manifest, &program.name)?;
    }

    let prev_shared_mesh_hashes: BTreeSet<&str> = prev_verified
        .map(|(pm, _)| pm.shared_meshes.values().map(String::as_str).collect())
        .unwrap_or_default();

    // Verify all unique shared meshes, geometries, materials, and textures on disk.
    // Artifacts already verified in `prev_verified` whose on-disk existence & byte length
    // remain unchanged take a fast stat check; all new/modified artifacts undergo full validation.
    let mut verified_meshes = BTreeSet::new();
    for mesh_hash in manifest.shared_meshes.values() {
        if verified_meshes.insert(mesh_hash.clone()) {
            let fast_ok = prev_shared_mesh_hashes.contains(mesh_hash.as_str())
                && fs::metadata(shared_mesh_path(build_dir, mesh_hash))
                    .ok()
                    .is_some_and(|m| m.is_file() && m.len() > 0);
            if !fast_ok {
                load_and_validate_shared_mesh(build_dir, mesh_hash)?;
            }
        }
    }

    for (geom_hash, entry) in &catalog.geometries {
        let fast_ok = prev_verified.is_some_and(|(_, pc)| {
            pc.geometries
                .get(geom_hash)
                .is_some_and(|pe| pe.disk_bytes == entry.disk_bytes)
                && fs::metadata(shared_geometry_path(build_dir, geom_hash))
                    .ok()
                    .is_some_and(|m| m.is_file() && m.len() == entry.disk_bytes)
        });
        if !fast_ok {
            load_and_validate_geometry_asset(build_dir, geom_hash)?;
        }
    }
    for (tex_hash, entry) in &catalog.textures {
        let fast_ok = prev_verified.is_some_and(|(_, pc)| {
            pc.textures.get(tex_hash).is_some_and(|pe| {
                pe.artifact_disk_bytes == entry.artifact_disk_bytes
                    && pe.decoded_bytes == entry.decoded_bytes
            }) && {
                let meta_len = fs::metadata(shared_texture_meta_path(build_dir, tex_hash))
                    .ok()
                    .filter(|m| m.is_file())
                    .map(|m| m.len());
                let pixels_len = fs::metadata(shared_texture_pixels_path(build_dir, tex_hash))
                    .ok()
                    .filter(|m| m.is_file())
                    .map(|m| m.len());
                matches!(
                    (meta_len, pixels_len),
                    (Some(ml), Some(pl))
                        if ml + pl == entry.artifact_disk_bytes && pl == entry.decoded_bytes
                )
            }
        });
        if !fast_ok {
            load_and_validate_texture_asset(build_dir, tex_hash)?;
        }
    }
    for (mat_hash, entry) in &catalog.materials {
        let fast_ok = prev_verified.is_some_and(|(_, pc)| {
            pc.materials
                .get(mat_hash)
                .is_some_and(|pe| pe.disk_bytes == entry.disk_bytes)
                && fs::metadata(shared_material_path(build_dir, mat_hash))
                    .ok()
                    .is_some_and(|m| m.is_file() && m.len() == entry.disk_bytes)
        });
        if !fast_ok {
            let (mat, _) = load_and_validate_material_asset(build_dir, mat_hash)?;
            for (slot_name, tb) in mat.all_texture_bindings() {
                if !catalog.textures.contains_key(&tb.texture_hash) {
                    return Err(ProtocolError::new(
                        ErrorCode::VerificationFailed,
                        format!(
                            "material '{mat_hash}' slot '{slot_name}' references undeclared texture '{}' in catalog '{world_revision}'",
                            tb.texture_hash
                        ),
                    ));
                }
            }
        }
    }

    if catalog.assets.len() != manifest.shared_meshes.len() {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            format!(
                "asset catalog asset count ({}) disagrees with manifest.shared_meshes ({})",
                catalog.assets.len(),
                manifest.shared_meshes.len()
            ),
        ));
    }

    for (asset_id, binding) in &catalog.assets {
        let Some(manifest_mesh_hash) = manifest.shared_meshes.get(asset_id) else {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("catalog asset '{asset_id}' missing from WorldManifest.shared_meshes"),
            ));
        };
        if manifest_mesh_hash != &binding.shared_mesh_hash {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "catalog asset '{asset_id}' shared_mesh_hash '{}' disagrees with manifest '{manifest_mesh_hash}'",
                    binding.shared_mesh_hash
                ),
            ));
        }
        if !catalog.geometries.contains_key(&binding.geometry_hash) {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!(
                    "catalog asset '{asset_id}' references missing geometry '{}'",
                    binding.geometry_hash
                ),
            ));
        }
        for mat_hash in &binding.submesh_materials {
            if !catalog.materials.contains_key(mat_hash) {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!("catalog asset '{asset_id}' references missing material '{mat_hash}'"),
                ));
            }
        }
        for tex_hash in &binding.texture_hashes {
            if !catalog.textures.contains_key(tex_hash) {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!("catalog asset '{asset_id}' references missing texture '{tex_hash}'"),
                ));
            }
        }
    }

    // Verify all chunks referenced by manifest exist, parse cleanly, and match shared mesh bindings.
    for &coord in &manifest.chunks {
        let Some(baked) = vectis_world::load_baked_chunk(build_dir, &manifest, coord)? else {
            return Err(ProtocolError::new(
                ErrorCode::VerificationFailed,
                format!("declared chunk {coord} missing from chunk_files"),
            ));
        };
        validate_baked_chunk_header(&manifest, &baked)?;
        for inst in &baked.instances {
            if inst.home_chunk != coord {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!(
                        "chunk {coord} instance '{}' declares mismatched home_chunk {}",
                        inst.entity_id, inst.home_chunk
                    ),
                ));
            }
            if manifest.shared_meshes.get(&inst.asset) != Some(&inst.mesh_hash) {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!(
                        "chunk {coord} instance '{}' mesh_hash '{}' disagrees with manifest",
                        inst.entity_id, inst.mesh_hash
                    ),
                ));
            }
            if manifest.entity_chunk_index.get(&inst.entity_id) != Some(&coord) {
                return Err(ProtocolError::new(
                    ErrorCode::VerificationFailed,
                    format!(
                        "chunk {coord} instance '{}' missing or mismatched in entity_chunk_index",
                        inst.entity_id
                    ),
                ));
            }
        }
    }

    Ok(())
}

fn canonical_f64_bits(v: f64) -> [u8; 8] {
    let norm = if v == 0.0 { 0.0 } else { v };
    norm.to_bits().to_le_bytes()
}

fn canonical_f32_bits(v: f32) -> [u8; 4] {
    let norm = if v == 0.0 { 0.0 } else { v };
    norm.to_bits().to_le_bytes()
}

fn hash_local_light_for_revision(hasher: &mut Sha256, light: &LocalLightSpec) {
    hasher.update((light.light_id.len() as u64).to_le_bytes());
    hasher.update(light.light_id.as_bytes());
    hasher.update([match light.kind {
        LightKind::Point => 0u8,
        LightKind::Spot => 1u8,
    }]);
    hasher.update(canonical_f64_bits(light.position.x));
    hasher.update(canonical_f64_bits(light.position.y));
    hasher.update(canonical_f64_bits(light.position.z));
    hasher.update(light.home_chunk.x.to_le_bytes());
    hasher.update(light.home_chunk.z.to_le_bytes());
    for c in light.color {
        hasher.update(canonical_f32_bits(c));
    }
    hasher.update(canonical_f32_bits(light.intensity));
    hasher.update(canonical_f32_bits(light.range));
    match light.direction {
        None => hasher.update([0u8]),
        Some(dir) => {
            hasher.update([1u8]);
            for c in dir {
                hasher.update(canonical_f32_bits(c));
            }
        }
    }
    match light.inner_cone_deg {
        None => hasher.update([0u8]),
        Some(v) => {
            hasher.update([1u8]);
            hasher.update(canonical_f32_bits(v));
        }
    }
    match light.outer_cone_deg {
        None => hasher.update([0u8]),
        Some(v) => {
            hasher.update([1u8]);
            hasher.update(canonical_f32_bits(v));
        }
    }
    hasher.update([u8::from(light.cast_shadows), u8::from(light.enabled)]);
    hasher.update(canonical_f32_bits(light.shadow_bias));
    hasher.update(canonical_f32_bits(light.source_radius));
    match light.fixture_entity.as_deref() {
        None => hasher.update([0u8]),
        Some(eid) => {
            hasher.update([1u8]);
            hasher.update((eid.len() as u64).to_le_bytes());
            hasher.update(eid.as_bytes());
        }
    }
}

fn compute_world_revision(
    merged: &MergedWorld,
    dependencies: &[DependencyEntry],
    chunk_hashes: &BTreeMap<String, String>,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"VECTIS_WORLD_REVISION_V1");
    hasher.update(CHUNK_FORMAT_VERSION.to_le_bytes());
    hasher.update(merged.globals.chunk_size.to_bits().to_le_bytes());
    hasher.update(merged.globals.sun_angle_deg[0].to_bits().to_le_bytes());
    hasher.update(merged.globals.sun_angle_deg[1].to_bits().to_le_bytes());
    if let Some(radius) = merged.globals.sun_angular_radius_deg {
        hasher.update(b"VECTIS_SUN_ANGULAR_RADIUS_V1");
        hasher.update(canonical_f64_bits(radius));
    }
    if let Some(ref phys) = merged.globals.physics {
        hasher.update(b"VECTIS_WORLD_PHYSICS_V1");
        if let Ok(bytes) = serde_json::to_vec(phys) {
            hasher.update(bytes);
        }
    }
    if !merged.lights.is_empty() {
        hasher.update(b"VECTIS_WORLD_LIGHTS_V1");
        hasher.update((merged.lights.len() as u64).to_le_bytes());
        for light in merged.lights.values() {
            hash_local_light_for_revision(&mut hasher, light);
        }
    }
    for dep in dependencies {
        hasher.update(dep.kind.as_bytes());
        hasher.update(dep.name.as_bytes());
        hasher.update(dep.sha256.as_bytes());
    }
    for (ck, ch) in chunk_hashes {
        hasher.update(ck.as_bytes());
        hasher.update(ch.as_bytes());
    }
    let digest = hasher.finalize();
    let mut short_hex = String::with_capacity(20);
    short_hex.push_str("rev-");
    for b in &digest[..8] {
        use std::fmt::Write;
        let _ = write!(&mut short_hex, "{b:02x}");
    }
    short_hex
}

/// Incrementally or fully bake a KDL `.vworld` + `.vlayer` project (with `builtin:box` and
/// local glTF 2.0 assets) into content-addressed geometries, shared meshes, materials,
/// textures, immutable `.vchunk` files, provenance index, versioned asset catalog, and
/// atomically published `WorldManifest`.
///
/// Editing only `.vworld`/`.vlayer` never triggers Rust compilation (`rust_rebuilt = false`).
/// On validation or I/O failure, the previously published `latest_revision.json` remains intact.
pub fn build_world(req: &WorldBuildRequest) -> Result<WorldBuildReport, ProtocolError> {
    build_world_with_options(req, &WorldBuildOptions::default())
}

/// Execute [`build_world`] with explicit [`WorldBuildOptions`] (custom import settings and/or
/// deterministic failure-stage injection for atomic-publish testing).
pub fn build_world_with_options(
    req: &WorldBuildRequest,
    opts: &WorldBuildOptions,
) -> Result<WorldBuildReport, ProtocolError> {
    build_with_publish_guard(req, opts, || Ok(()))
}

/// Supervised builds decide cancellation immediately before switching the revision pointer.
pub fn build_with_publish_guard(
    req: &WorldBuildRequest,
    opts: &WorldBuildOptions,
    before_publish: impl FnOnce() -> Result<(), ProtocolError>,
) -> Result<WorldBuildReport, ProtocolError> {
    let start = Instant::now();

    // 1. Parse & validate KDL world (`.vworld` + `.vlayer` entities, lights, globals) strictly
    //    before touching any files or creating directories under `build_dir`.
    let mut merged =
        parse_and_merge_kdl_world(&req.world_file).map_err(|r| validation_report_to_error(&r))?;
    let world_dir = req.world_file.parent().unwrap_or_else(|| Path::new("."));

    // Peek at previously published manifest & catalog (read-only; creates zero files/dirs) to
    // enable incremental glTF/PNG/meshlet reuse when source files & settings are unchanged.
    let pre_prev_manifest =
        if !req.full_rebake && req.build_dir.join("latest_revision.json").is_file() {
            load_world_manifest(&req.build_dir, None).ok()
        } else {
            None
        };
    let pre_prev_catalog = pre_prev_manifest
        .as_ref()
        .and_then(|pm| load_asset_catalog(&req.build_dir, &pm.world_revision).ok());

    let expected_import_hash = compute_import_config_hash(&opts.import_settings);
    let expected_formats_hash = compute_bake_format_versions_hash();
    let prev_fast_pair = pre_prev_manifest
        .as_ref()
        .zip(pre_prev_catalog.as_ref())
        .filter(|(pm, pc)| {
            !req.full_rebake
                && pc.import_settings == opts.import_settings
                && pc.importer_version == opts.import_settings.importer_version
                && pm.dependencies.iter().any(|d| {
                    d.kind == "import_config"
                        && d.name == "gltf_import_settings"
                        && d.sha256 == expected_import_hash
                })
                && pm.dependencies.iter().any(|d| {
                    d.kind == "format_version"
                        && d.name == "vectis_bake_formats"
                        && d.sha256 == expected_formats_hash
                })
        });

    let mut asset_users: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for (eid, entity) in &merged.entities {
        asset_users
            .entry(entity.asset.clone())
            .or_default()
            .push(eid.clone());
    }

    let mut issues: Vec<WorldValidationIssue> = Vec::new();
    let mut staged = StagedArtifacts::default();
    let mut shared_meshes = BTreeMap::new();
    let mut asset_bindings = BTreeMap::new();
    let mut local_bounds_by_asset = BTreeMap::new();
    let mut gltf_source_deps: BTreeMap<(String, String), DependencyEntry> = BTreeMap::new();
    let mut reused_catalog_geometries: BTreeMap<String, ArtifactRefEntry> = BTreeMap::new();
    let mut reused_catalog_materials: BTreeMap<String, ArtifactRefEntry> = BTreeMap::new();
    let mut reused_catalog_textures: BTreeMap<String, TextureArtifactRefEntry> = BTreeMap::new();
    let mut reused_shared_mesh_hashes: BTreeSet<String> = BTreeSet::new();

    // Classify all effective asset IDs and separate glTF references for reuse check / grouped parse.
    let mut gltf_refs: Vec<(String, PathBuf, Option<usize>)> = Vec::new();
    for (asset_id, users) in &asset_users {
        match classify_world_asset(world_dir, asset_id) {
            Ok(WorldAssetKind::BuiltinBox) => {
                let geom = GeometryAsset::unit_box(&opts.import_settings);
                let geometry_hash = geom.geometry_hash.clone();
                let mesh = build_unit_box_mesh("builtin:box");
                let shared_mesh_hash = mesh.mesh_hash.clone();
                let mat = MaterialAsset::default_opaque();
                let mat_hash = mat.material_hash.clone();

                staged
                    .geometries
                    .entry(geometry_hash.clone())
                    .or_insert(geom);
                staged
                    .meshes
                    .entry(shared_mesh_hash.clone())
                    .or_insert(mesh);
                staged.materials.entry(mat_hash.clone()).or_insert(mat);

                shared_meshes.insert(asset_id.clone(), shared_mesh_hash.clone());
                local_bounds_by_asset.insert(asset_id.clone(), UNIT_BOX_LOCAL_BOUNDS);
                asset_bindings.insert(
                    asset_id.clone(),
                    AssetBindingRecord {
                        asset_id: asset_id.clone(),
                        kind: "builtin_box".to_string(),
                        geometry_hash,
                        shared_mesh_hash,
                        local_bounds: UNIT_BOX_LOCAL_BOUNDS,
                        submesh_materials: vec![mat_hash.clone()],
                        texture_hashes: Vec::new(),
                        submesh_material_sources: vec![SubmeshMaterialSourceInfo {
                            submesh_index: 0,
                            gltf_material_index: None,
                            material_name: Some("builtin_default_opaque".to_string()),
                            material_hash: mat_hash,
                            texture_slots: Vec::new(),
                        }],
                    },
                );
            }
            Ok(WorldAssetKind::LegacyProxyBox) => {
                let geom = GeometryAsset::unit_box(&opts.import_settings);
                let geometry_hash = geom.geometry_hash.clone();
                let mesh = build_unit_box_mesh("builtin:box");
                let shared_mesh_hash = mesh.mesh_hash.clone();
                let mat = MaterialAsset::default_opaque();
                let mat_hash = mat.material_hash.clone();

                staged
                    .geometries
                    .entry(geometry_hash.clone())
                    .or_insert(geom);
                staged
                    .meshes
                    .entry(shared_mesh_hash.clone())
                    .or_insert(mesh);
                staged.materials.entry(mat_hash.clone()).or_insert(mat);

                shared_meshes.insert(asset_id.clone(), shared_mesh_hash.clone());
                local_bounds_by_asset.insert(asset_id.clone(), UNIT_BOX_LOCAL_BOUNDS);
                asset_bindings.insert(
                    asset_id.clone(),
                    AssetBindingRecord {
                        asset_id: asset_id.clone(),
                        kind: "legacy_proxy_box".to_string(),
                        geometry_hash,
                        shared_mesh_hash,
                        local_bounds: UNIT_BOX_LOCAL_BOUNDS,
                        submesh_materials: vec![mat_hash.clone()],
                        texture_hashes: Vec::new(),
                        submesh_material_sources: vec![SubmeshMaterialSourceInfo {
                            submesh_index: 0,
                            gltf_material_index: None,
                            material_name: Some("builtin_default_opaque".to_string()),
                            material_hash: mat_hash,
                            texture_slots: Vec::new(),
                        }],
                    },
                );
            }
            Ok(WorldAssetKind::Gltf { path, mesh_index }) => {
                gltf_refs.push((asset_id.clone(), path, mesh_index));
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

    // Incremental fast-path: verify source SHA-256 hashes in parallel for candidate glTF assets
    // whose baked artifacts are already on disk from `prev_manifest` / `prev_catalog`.
    let mut needs_import_groups: BTreeMap<PathBuf, Vec<(String, Option<usize>)>> = BTreeMap::new();
    if let Some((pm, pc)) = prev_fast_pair {
        let mut prev_asset_source_deps: BTreeMap<&str, Vec<&DependencyEntry>> = BTreeMap::new();
        for dep in &pm.dependencies {
            if dep.kind == "gltf" {
                prev_asset_source_deps
                    .entry(dep.name.as_str())
                    .or_default()
                    .push(dep);
            } else if dep.kind == "gltf_buffer" || dep.kind == "gltf_image" {
                if let Some((aid, _uri)) = dep.name.rsplit_once('#') {
                    prev_asset_source_deps.entry(aid).or_default().push(dep);
                }
            }
        }

        let mut candidates: Vec<(String, PathBuf, Option<usize>)> = Vec::new();
        let mut unique_source_paths: BTreeSet<PathBuf> = BTreeSet::new();

        for (asset_id, gltf_path, mesh_index) in gltf_refs {
            let can_candidate = pc
                .assets
                .get(&asset_id)
                .filter(|b| prev_artifacts_present_on_disk(&req.build_dir, pc, b))
                .is_some()
                && prev_asset_source_deps
                    .get(asset_id.as_str())
                    .is_some_and(|deps| {
                        deps.iter().any(|d| d.kind == "gltf" && d.path == gltf_path)
                    });
            if can_candidate {
                if let Some(deps) = prev_asset_source_deps.get(asset_id.as_str()) {
                    for d in deps {
                        unique_source_paths.insert(d.path.clone());
                    }
                }
                candidates.push((asset_id, gltf_path, mesh_index));
            } else {
                needs_import_groups
                    .entry(gltf_path)
                    .or_default()
                    .push((asset_id, mesh_index));
            }
        }

        let unique_vec: Vec<PathBuf> = unique_source_paths.into_iter().collect();
        let computed_hashes = hash_files_parallel(&unique_vec);

        for (asset_id, gltf_path, mesh_index) in candidates {
            let deps = prev_asset_source_deps
                .get(asset_id.as_str())
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let all_match = !deps.is_empty()
                && deps.iter().all(|d| {
                    computed_hashes.get(&d.path).and_then(|opt| opt.as_deref())
                        == Some(d.sha256.as_str())
                });
            if all_match {
                let binding = pc.assets[&asset_id].clone();
                shared_meshes.insert(asset_id.clone(), binding.shared_mesh_hash.clone());
                local_bounds_by_asset.insert(asset_id.clone(), binding.local_bounds);
                reused_shared_mesh_hashes.insert(binding.shared_mesh_hash.clone());
                if let Some(gref) = pc.geometries.get(&binding.geometry_hash) {
                    reused_catalog_geometries
                        .entry(binding.geometry_hash.clone())
                        .or_insert_with(|| gref.clone());
                }
                for mhash in &binding.submesh_materials {
                    if let Some(mref) = pc.materials.get(mhash) {
                        reused_catalog_materials
                            .entry(mhash.clone())
                            .or_insert_with(|| mref.clone());
                    }
                }
                for thash in &binding.texture_hashes {
                    if let Some(tref) = pc.textures.get(thash) {
                        reused_catalog_textures
                            .entry(thash.clone())
                            .or_insert_with(|| tref.clone());
                    }
                }
                asset_bindings.insert(asset_id.clone(), binding);
                for d in deps {
                    gltf_source_deps
                        .entry((d.kind.clone(), d.name.clone()))
                        .or_insert_with(|| (*d).clone());
                }
            } else {
                needs_import_groups
                    .entry(gltf_path)
                    .or_default()
                    .push((asset_id, mesh_index));
            }
        }
    } else {
        for (asset_id, gltf_path, mesh_index) in gltf_refs {
            needs_import_groups
                .entry(gltf_path)
                .or_default()
                .push((asset_id, mesh_index));
        }
    }

    // Import any new or modified glTF assets using one `ParsedGltfFile` per `.gltf` file
    // and deduplicated PNG decoding across all `#mesh=<idx>` references.
    let mut known_tex_hashes: BTreeMap<(PathBuf, ColorSpace), String> = BTreeMap::new();
    let mut captured_tex_keys: BTreeSet<(PathBuf, ColorSpace)> = BTreeSet::new();

    for (gltf_path, requests) in needs_import_groups {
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
                None => parsed.import_default_scene_skipping_pixels(
                    &opts.import_settings,
                    &captured_tex_keys,
                ),
                Some(idx) => parsed.import_mesh_local_skipping_pixels(
                    idx,
                    &opts.import_settings,
                    &captured_tex_keys,
                ),
            };
            match res {
                Ok(imported) => {
                    let (
                        geometry_hash,
                        shared_mesh_hash,
                        submesh_materials,
                        texture_hashes,
                        submesh_material_sources,
                    ) = stage_imported_gltf_dedup(
                        &imported,
                        &opts.import_settings,
                        &mut staged,
                        &mut known_tex_hashes,
                    );
                    for k in known_tex_hashes.keys() {
                        captured_tex_keys.insert(k.clone());
                    }

                    shared_meshes.insert(asset_id.clone(), shared_mesh_hash.clone());
                    local_bounds_by_asset.insert(asset_id.clone(), imported.local_bounds);
                    asset_bindings.insert(
                        asset_id.clone(),
                        AssetBindingRecord {
                            asset_id: asset_id.clone(),
                            kind: "gltf".to_string(),
                            geometry_hash,
                            shared_mesh_hash,
                            local_bounds: imported.local_bounds,
                            submesh_materials,
                            texture_hashes,
                            submesh_material_sources,
                        },
                    );

                    for dep in &imported.dependencies {
                        let dep_name = if dep.kind == "gltf" {
                            asset_id.clone()
                        } else {
                            format!("{asset_id}#{}", dep.uri)
                        };
                        gltf_source_deps
                            .entry((dep.kind.clone(), dep_name.clone()))
                            .or_insert_with(|| DependencyEntry {
                                kind: dep.kind.clone(),
                                name: dep_name,
                                path: dep.path.clone(),
                                sha256: dep.sha256.clone(),
                            });
                    }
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

    if !issues.is_empty() {
        let report = WorldValidateReport {
            valid: false,
            world_file: req.world_file.clone(),
            schema_version: merged.globals.schema_version,
            layers_checked: merged.layer_order.clone(),
            entity_count: merged.entities.len(),
            light_count: merged.lights.len(),
            chunk_count: merged.all_chunks().len(),
            issues,
        };
        return Err(validation_report_to_error(&report));
    }

    // Recompute every entity's world AABB & chunk ownership from effective asset local bounds.
    merged.apply_asset_local_bounds(&local_bounds_by_asset);

    // Serialize publishers to this cache across CLI/MCP processes. The lock is
    // released by the OS on worker termination. Never unlink the lock file, as
    // that would let another publisher acquire a different file while we write.
    fs::create_dir_all(&req.build_dir).map_err(|e| {
        ProtocolError::new(ErrorCode::IoError, format!("create build directory: {e}"))
    })?;
    let writer = fs::File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(req.build_dir.join(".writer.lock"))
        .map_err(|e| ProtocolError::new(ErrorCode::IoError, format!("open build lock: {e}")))?;
    writer
        .lock()
        .map_err(|e| ProtocolError::new(ErrorCode::IoError, format!("acquire build lock: {e}")))?;

    // 2. Load previous published manifest & catalog under lock for incremental chunk/meshlet diffs.
    let prev_manifest = load_world_manifest(&req.build_dir, None).ok();
    let prev_catalog = prev_manifest
        .as_ref()
        .and_then(|pm| load_asset_catalog(&req.build_dir, &pm.world_revision).ok());
    let previous_revision = prev_manifest.as_ref().map(|m| m.world_revision.clone());
    let incremental = !req.full_rebake && prev_manifest.is_some();

    let lod_dependencies = lod::bake(req, opts, &asset_bindings, &staged)?;
    // Write / reuse content-addressed shared artifacts on disk.
    let mut artifact_stats =
        write_staged_artifacts(&req.build_dir, req.full_rebake, opts.fail_at, &staged)?;

    // Merge fast-path reused catalog artifacts and reuse statistics (deduplicated against `staged`).
    for (ghash, entry) in reused_catalog_geometries {
        if !artifact_stats.catalog_geometries.contains_key(&ghash) {
            artifact_stats.geometries_reused += 1;
            artifact_stats.catalog_geometries.insert(ghash, entry);
        }
    }
    for (mhash, entry) in reused_catalog_materials {
        if !artifact_stats.catalog_materials.contains_key(&mhash) {
            artifact_stats.materials_reused += 1;
            artifact_stats.catalog_materials.insert(mhash, entry);
        }
    }
    for (thash, entry) in reused_catalog_textures {
        if !artifact_stats.catalog_textures.contains_key(&thash) {
            artifact_stats.textures_reused += 1;
            artifact_stats.catalog_textures.insert(thash, entry);
        }
    }
    for mesh_hash in reused_shared_mesh_hashes {
        if !staged.meshes.contains_key(&mesh_hash) {
            artifact_stats.shared_meshes_reused += 1;
        }
    }

    // 4. Partition merged entities into per-chunk static instance tables + cross-chunk refs.
    //    Chunks reference shared resources only (never inline mesh/material/texture payloads).
    let mut chunk_map: BTreeMap<ChunkCoord, BakedChunk> = BTreeMap::new();
    let mut entity_chunk_index: BTreeMap<String, ChunkCoord> = BTreeMap::new();

    for entity in merged.entities.values() {
        let mesh_hash = shared_meshes.get(&entity.asset).cloned().ok_or_else(|| {
            ProtocolError::new(
                ErrorCode::BakeFailed,
                format!("missing baked mesh hash for asset '{}'", entity.asset),
            )
        })?;

        let chunk_origin = entity.home_chunk.origin(merged.globals.chunk_size);
        let local_pos = (entity.position - chunk_origin).to_f32_array();

        let inst = ChunkStaticInstance {
            entity_id: entity.entity_id.clone(),
            home_chunk: entity.home_chunk,
            intersected_chunks: entity.intersected_chunks.clone(),
            asset: entity.asset.clone(),
            mesh_hash,
            local_position: local_pos,
            world_position: entity.position,
            half_extents: entity.half_extents,
            color: entity.color,
            aabb: entity.aabb,
            rotation: entity.rotation,
            physics: entity.physics.clone(),
        };

        entity_chunk_index.insert(entity.entity_id.clone(), entity.home_chunk);

        chunk_map
            .entry(entity.home_chunk)
            .or_insert_with(|| BakedChunk {
                format_version: CHUNK_FORMAT_VERSION,
                chunk: entity.home_chunk,
                chunk_size: merged.globals.chunk_size,
                instances: Vec::new(),
                external_refs: Vec::new(),
            })
            .instances
            .push(inst);

        for &ic in &entity.intersected_chunks {
            if ic != entity.home_chunk {
                chunk_map
                    .entry(ic)
                    .or_insert_with(|| BakedChunk {
                        format_version: CHUNK_FORMAT_VERSION,
                        chunk: ic,
                        chunk_size: merged.globals.chunk_size,
                        instances: Vec::new(),
                        external_refs: Vec::new(),
                    })
                    .external_refs
                    .push(CrossChunkRef {
                        entity_id: entity.entity_id.clone(),
                        primary_chunk: entity.home_chunk,
                    });
            }
        }
    }

    // Sort instances & external_refs deterministically inside every chunk.
    for baked in chunk_map.values_mut() {
        baked
            .instances
            .sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
        baked
            .external_refs
            .sort_by(|a, b| a.entity_id.cmp(&b.entity_id));
    }

    // 5. Write content-addressed immutable `.vchunk` files and compute affected chunk union.
    let chunks_dir = req.build_dir.join("chunks");
    fs::create_dir_all(&chunks_dir).map_err(|e| {
        ProtocolError::new(ErrorCode::IoError, format!("create chunks dir failed: {e}"))
    })?;

    let mut chunk_files: BTreeMap<String, PathBuf> = BTreeMap::new();
    let mut chunk_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut updated_chunks_set: BTreeSet<ChunkCoord> = BTreeSet::new();

    for (&coord, baked) in &chunk_map {
        let bytes = serde_json::to_vec_pretty(baked).map_err(|e| {
            ProtocolError::new(
                ErrorCode::BakeFailed,
                format!("serialize chunk {coord} failed: {e}"),
            )
        })?;
        let hash = sha256_hex(&bytes);
        let short_hash = &hash[..16];
        let rel_path = PathBuf::from("chunks")
            .join(format!("chunk_{}_{}_{short_hash}.vchunk", coord.x, coord.z));
        let full_path = req.build_dir.join(&rel_path);

        let key = chunk_key(coord);
        let unchanged_from_prev = prev_manifest
            .as_ref()
            .and_then(|pm| pm.chunk_files.get(&key))
            .is_some_and(|prev_rel| prev_rel == &rel_path && full_path.is_file());

        if req.full_rebake || !unchanged_from_prev {
            maybe_fail(opts.fail_at, BakeFailStage::WriteChunk)?;
            write_atomic_bytes(&full_path, &bytes)?;
            updated_chunks_set.insert(coord);
        }

        chunk_files.insert(key.clone(), rel_path);
        chunk_hashes.insert(key, hash);
    }

    // Any chunk that existed in previous revision but is now empty/removed is part of
    // the affected chunk union so callers can see both old and new chunks were updated.
    if let Some(ref pm) = prev_manifest {
        for &old_chunk in &pm.chunks {
            if !chunk_map.contains_key(&old_chunk) {
                updated_chunks_set.insert(old_chunk);
            }
        }
    }

    // 6. Assemble complete dependency manifest covering world/layers, external glTF buffers &
    //    images, import configuration, format versions, and shared content-addressed artifacts.
    let mut dependencies: Vec<DependencyEntry> = merged
        .source_files
        .iter()
        .map(|sf| DependencyEntry {
            kind: if sf.layer_name == "world" {
                "world".to_string()
            } else {
                "layer".to_string()
            },
            name: sf.layer_name.clone(),
            path: sf.path.clone(),
            sha256: sf.sha256.clone(),
        })
        .collect();
    dependencies.extend(gltf_source_deps.into_values());
    dependencies.extend(lod_dependencies);
    let required_geometries: BTreeSet<String> =
        artifact_stats.catalog_geometries.keys().cloned().collect();
    meshlet::publish(
        &req.build_dir,
        &staged.geometries,
        &required_geometries,
        prev_manifest.as_ref(),
        req.full_rebake,
        &mut dependencies,
    )?;
    dependencies.push(DependencyEntry {
        kind: "import_config".to_string(),
        name: "gltf_import_settings".to_string(),
        path: PathBuf::from("config").join("gltf_import_settings.json"),
        sha256: compute_import_config_hash(&opts.import_settings),
    });
    dependencies.push(DependencyEntry {
        kind: "format_version".to_string(),
        name: "vectis_bake_formats".to_string(),
        path: PathBuf::from("config").join("format_versions.json"),
        sha256: compute_bake_format_versions_hash(),
    });
    for (asset_id, mhash) in &shared_meshes {
        dependencies.push(DependencyEntry {
            kind: "shared_mesh".to_string(),
            name: asset_id.clone(),
            path: PathBuf::from("shared")
                .join("meshes")
                .join(format!("{mhash}.vmesh")),
            sha256: mhash.clone(),
        });
    }
    for (ghash, entry) in &artifact_stats.catalog_geometries {
        dependencies.push(DependencyEntry {
            kind: "shared_geometry".to_string(),
            name: ghash.clone(),
            path: entry.path.clone(),
            sha256: ghash.clone(),
        });
    }
    for (mhash, entry) in &artifact_stats.catalog_materials {
        dependencies.push(DependencyEntry {
            kind: "shared_material".to_string(),
            name: mhash.clone(),
            path: entry.path.clone(),
            sha256: mhash.clone(),
        });
    }
    for (thash, entry) in &artifact_stats.catalog_textures {
        dependencies.push(DependencyEntry {
            kind: "shared_texture".to_string(),
            name: thash.clone(),
            path: entry.metadata_path.clone(),
            sha256: thash.clone(),
        });
    }
    let shader_stats = if req.compile_shaders {
        shaders::bake_shaders(&req.world_file, &req.build_dir, &mut dependencies)?
    } else {
        shaders::ShaderStats::default()
    };
    dependencies.sort_by(|a, b| (&a.kind, &a.name, &a.path).cmp(&(&b.kind, &b.name, &b.path)));

    let world_revision = compute_world_revision(&merged, &dependencies, &chunk_hashes);
    let rev_dir = req.build_dir.join("revisions").join(&world_revision);
    let prov_rel = PathBuf::from("revisions")
        .join(&world_revision)
        .join("provenance.json");
    let manifest_path = rev_dir.join("manifest.json");
    let prov_path = rev_dir.join("provenance.json");
    let catalog_path = asset_catalog_path(&req.build_dir, &world_revision);

    let mut prov_entries: BTreeMap<String, BTreeMap<String, vectis_protocol::SourceLocation>> =
        BTreeMap::new();
    for ((entity_or_global, field_path), loc) in &merged.provenance {
        prov_entries
            .entry(entity_or_global.clone())
            .or_default()
            .insert(field_path.clone(), loc.clone());
    }
    let prov_index = ProvenanceIndex {
        world_revision: world_revision.clone(),
        entries: prov_entries,
    };

    let asset_catalog = AssetCatalogManifest {
        format_version: ASSET_CATALOG_FORMAT_VERSION,
        world_revision: world_revision.clone(),
        importer_version: opts.import_settings.importer_version,
        import_settings: opts.import_settings.clone(),
        assets: asset_bindings,
        geometries: artifact_stats.catalog_geometries,
        materials: artifact_stats.catalog_materials,
        textures: artifact_stats.catalog_textures,
    };

    let chunks_sorted: Vec<ChunkCoord> = chunk_map.keys().copied().collect();
    let lights_sorted: Vec<LocalLightSpec> = merged.lights.values().cloned().collect();
    let manifest = WorldManifest {
        format_version: CHUNK_FORMAT_VERSION,
        world_revision: world_revision.clone(),
        world_file: req.world_file.clone(),
        chunk_size: merged.globals.chunk_size,
        units: merged.globals.units.clone(),
        sun_angle_deg: merged.globals.sun_angle_deg,
        layer_order: merged.layer_order.clone(),
        chunks: chunks_sorted.clone(),
        chunk_files,
        entity_chunk_index,
        shared_meshes,
        dependencies,
        provenance_file: prov_rel,
        physics: merged.globals.physics.clone(),
        lights: lights_sorted,
        sun_angular_radius_deg: merged.globals.sun_angular_radius_deg,
    };

    // 7. Write provenance, asset catalog, and manifest atomically into `revisions/<rev>/`.
    maybe_fail(opts.fail_at, BakeFailStage::WriteProvenance)?;
    let prov_bytes = serde_json::to_vec_pretty(&prov_index).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize provenance index failed: {e}"),
        )
    })?;
    write_atomic_bytes(&prov_path, &prov_bytes)?;

    maybe_fail(opts.fail_at, BakeFailStage::WriteAssetCatalog)?;
    let catalog_bytes = serde_json::to_vec_pretty(&asset_catalog).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize asset catalog failed: {e}"),
        )
    })?;
    write_atomic_bytes(&catalog_path, &catalog_bytes)?;

    let index = vectis_world::stream_index::build_index(&manifest, &chunk_map)?;
    let index_bytes = serde_json::to_vec(&index).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize streaming index failed: {e}"),
        )
    })?;
    write_atomic_bytes(&rev_dir.join("streaming.json"), &index_bytes)?;
    if fs::read(rev_dir.join("streaming.json")).map_err(|e| {
        ProtocolError::new(ErrorCode::IoError, format!("verify streaming index: {e}"))
    })? != index_bytes
    {
        return Err(ProtocolError::new(
            ErrorCode::VerificationFailed,
            "streaming index changed before publication",
        ));
    }

    maybe_fail(opts.fail_at, BakeFailStage::WriteManifest)?;
    let manifest_bytes = serde_json::to_vec_pretty(&manifest).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize world manifest failed: {e}"),
        )
    })?;
    write_atomic_bytes(&manifest_path, &manifest_bytes)?;

    // 8. Strictly verify EVERY artifact, catalog entry, chunk, and manifest on disk BEFORE
    //    atomically switching `latest_revision.json`.
    maybe_fail(opts.fail_at, BakeFailStage::VerifyArtifacts)?;
    let prev_verified = if !req.full_rebake {
        prev_manifest.as_ref().zip(prev_catalog.as_ref())
    } else {
        None
    };
    verify_revision_before_publish(&req.build_dir, &world_revision, prev_verified)?;

    // 9. Atomically flip `latest_revision.json` in place without deleting the old pointer first.
    maybe_fail(opts.fail_at, BakeFailStage::PublishLatestPointer)?;
    let latest_ptr = LatestRevisionPointer {
        world_revision: world_revision.clone(),
    };
    let latest_bytes = serde_json::to_vec_pretty(&latest_ptr).map_err(|e| {
        ProtocolError::new(
            ErrorCode::BakeFailed,
            format!("serialize latest_revision pointer failed: {e}"),
        )
    })?;
    before_publish()?;
    write_atomic_bytes(&req.build_dir.join("latest_revision.json"), &latest_bytes)?;

    Ok(WorldBuildReport {
        world_revision,
        previous_revision,
        build_dir: req.build_dir.clone(),
        incremental,
        rust_rebuilt: false,
        shaders_recompiled: shader_stats.compiled > 0,
        shaders_compiled: shader_stats.compiled,
        shaders_reused: shader_stats.reused,
        updated_chunks: updated_chunks_set.into_iter().collect(),
        total_chunks: chunks_sorted.len(),
        total_entities: merged.entities.len(),
        shared_meshes_reused: artifact_stats.shared_meshes_reused,
        shared_meshes_written: artifact_stats.shared_meshes_written,
        geometries_reused: artifact_stats.geometries_reused,
        geometries_written: artifact_stats.geometries_written,
        materials_reused: artifact_stats.materials_reused,
        materials_written: artifact_stats.materials_written,
        textures_reused: artifact_stats.textures_reused,
        textures_written: artifact_stats.textures_written,
        bake_ms: start.elapsed().as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use vectis_world::load_baked_chunk;

    #[test]
    fn incremental_cross_chunk_move_matches_full_rebake_and_preserves_prev_on_error() {
        let base = std::env::temp_dir().join(format!("vectis_baker_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let src = base.join("src");
        let build_inc = base.join("build_inc");
        let build_full = base.join("build_full");
        fs::create_dir_all(src.join("layers")).unwrap();

        let world_file = src.join("world.vworld");
        let base_layer = src.join("layers/base_city.vlayer");
        let ov_layer = src.join("layers/props_override.vlayer");

        fs::write(
            &world_file,
            r#"
schema_version 1
chunk_size 256.0
units "meters"
layers {
    layer "base_city" path="layers/base_city.vlayer"
    layer "props_override" path="layers/props_override.vlayer"
}
"#,
        )
        .unwrap();
        fs::write(
            &base_layer,
            r#"
schema_version 1
entity "building_a" {
    asset "builtin:box"
    position x=252.0 y=6.0 z=128.0
    half_extents x=1.0 y=6.0 z=1.0
}
entity "building_b" {
    asset "builtin:box"
    position x=261.5 y=4.0 z=128.0
    half_extents x=1.0 y=4.0 z=1.0
}
"#,
        )
        .unwrap();
        fs::write(&ov_layer, "schema_version 1\n").unwrap();

        // Baseline bake
        let r0 = build_world(&WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_inc.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .expect("baseline bake");
        assert_eq!(r0.total_chunks, 2);
        assert_eq!(r0.shared_meshes_written, 1);
        assert!(!r0.rust_rebuilt);

        // Move building_a across boundary x=256 into chunk (1,0)
        fs::write(
            &ov_layer,
            r#"
schema_version 1
override "building_a" {
    position x=260.0
}
"#,
        )
        .unwrap();

        let r1 = build_world(&WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_inc.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .expect("incremental bake after cross-chunk move");
        assert!(r1.incremental);
        assert!(!r1.rust_rebuilt);
        assert_eq!(r1.shared_meshes_reused, 1);
        assert_eq!(r1.shared_meshes_written, 0);
        // Both old chunk (0,0) and new chunk (1,0) are reported in updated_chunks!
        assert_eq!(
            r1.updated_chunks,
            vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]
        );

        // Full rebake into separate dir must yield identical normalized manifest & chunk contents
        let r_full = build_world(&WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_full.clone(),
            full_rebake: true,
            compile_shaders: false,
        })
        .expect("full rebake");

        let m_inc = load_world_manifest(&build_inc, None).unwrap();
        let m_full = load_world_manifest(&build_full, None).unwrap();
        assert_eq!(m_inc.world_revision, m_full.world_revision);
        assert_eq!(m_inc.chunks, m_full.chunks);
        assert_eq!(m_inc.entity_chunk_index, m_full.entity_chunk_index);
        assert_eq!(m_inc.shared_meshes, m_full.shared_meshes);
        assert_eq!(r_full.world_revision, r1.world_revision);

        let c0 = load_baked_chunk(&build_inc, &m_inc, ChunkCoord::new(0, 0)).unwrap();
        assert!(c0.is_none(), "old chunk (0,0) must have no building_a");
        let c1 = load_baked_chunk(&build_inc, &m_inc, ChunkCoord::new(1, 0))
            .unwrap()
            .expect("chunk (1,0) exists");
        assert_eq!(c1.instances.len(), 2);

        // Broken override must fail validation and keep previous latest_revision intact!
        fs::write(
            &ov_layer,
            "schema_version 1\noverride \"missing\" { position x=1.0 }\n",
        )
        .unwrap();
        let err = build_world(&WorldBuildRequest {
            world_file: world_file.clone(),
            build_dir: build_inc.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::WorldValidationFailed);
        let m_after_err = load_world_manifest(&build_inc, None).unwrap();
        assert_eq!(m_after_err.world_revision, r1.world_revision);

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn physics_box_and_ramp_examples_bake_rotations_physics_and_provenance() {
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp = std::env::temp_dir().join(format!(
            "vectis_baker_physics_examples_{}_{stamp}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        // 1. M12 physics_box sample
        let box_build = tmp.join("build_box");
        let box_rep = build_world(&WorldBuildRequest {
            world_file: manifest_dir.join("../../examples/physics_box/world.vworld"),
            build_dir: box_build.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .expect("bake physics_box");
        assert_eq!(box_rep.total_entities, 2);
        assert_eq!(box_rep.total_chunks, 1);

        let box_manifest = load_world_manifest(&box_build, Some(&box_rep.world_revision)).unwrap();
        let world_phys = box_manifest.physics.as_ref().expect("world physics");
        assert!(!world_phys.enabled, "physics_box defaults physics OFF");
        let chunk = load_baked_chunk(&box_build, &box_manifest, ChunkCoord::new(0, 0))
            .unwrap()
            .expect("chunk (0,0)");
        let falling = chunk
            .instances
            .iter()
            .find(|i| i.entity_id == "falling_box")
            .expect("falling_box");
        assert_eq!(falling.rotation, vectis_protocol::IDENTITY_ROTATION_XYZW);
        let falling_phys = falling.physics.as_ref().expect("falling_box physics");
        assert_eq!(
            falling_phys.body_kind,
            vectis_protocol::PhysicsBodyKind::Dynamic
        );
        assert_eq!(falling_phys.mass, Some(10.0));
        assert_eq!(falling_phys.restitution, 0.0);
        assert!(falling_phys.lock_rotation);
        let prov = load_provenance_index(&box_build, &box_rep.world_revision).unwrap();
        assert_eq!(
            prov.lookup("falling_box", "physics.mass").unwrap().layer,
            "base_physics"
        );

        // 2. M13 physics_ramp sample
        let ramp_build = tmp.join("build_ramp");
        let ramp_rep = build_world(&WorldBuildRequest {
            world_file: manifest_dir.join("../../examples/physics_ramp/world.vworld"),
            build_dir: ramp_build.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .expect("bake physics_ramp");
        assert_eq!(ramp_rep.total_entities, 4);
        assert_eq!(ramp_rep.total_chunks, 1);

        let ramp_manifest =
            load_world_manifest(&ramp_build, Some(&ramp_rep.world_revision)).unwrap();
        let rchunk = load_baked_chunk(&ramp_build, &ramp_manifest, ChunkCoord::new(0, 0))
            .unwrap()
            .expect("chunk (0,0)");
        let ramp = rchunk
            .instances
            .iter()
            .find(|i| i.entity_id == "tilted_ramp")
            .expect("tilted_ramp");
        assert!(!vectis_protocol::is_identity_rotation(&ramp.rotation));
        let tumbler = rchunk
            .instances
            .iter()
            .find(|i| i.entity_id == "tumbling_box")
            .expect("tumbling_box");
        assert!(!vectis_protocol::is_identity_rotation(&tumbler.rotation));
        assert!(!tumbler.physics.as_ref().unwrap().lock_rotation);
        let marker = rchunk
            .instances
            .iter()
            .find(|i| i.entity_id == "rotated_marker")
            .expect("rotated_marker");
        assert!(!vectis_protocol::is_identity_rotation(&marker.rotation));

        // 3. Incremental override of physics/suspension parameter reuses shared meshes/geometries.
        let src = tmp.join("src_susp");
        let susp_build = tmp.join("build_susp");
        fs::create_dir_all(src.join("layers")).unwrap();
        let wfile = src.join("world.vworld");
        let base_l = src.join("layers/base.vlayer");
        let ov_l = src.join("layers/override.vlayer");
        fs::write(
            &wfile,
            r#"
schema_version 1
chunk_size 256.0
layers {
    layer "base" path="layers/base.vlayer"
    layer "override" path="layers/override.vlayer"
}
"#,
        )
        .unwrap();
        fs::write(
            &base_l,
            r#"
schema_version 1
entity "car" {
    asset "builtin:box"
    position x=32.0 y=1.0 z=32.0
    half_extents x=1.0 y=0.5 z=2.0
    physics {
        body "dynamic"
        mass 1200.0
        suspension {
            stiffness 28000.0
            damping 3500.0
        }
    }
}
"#,
        )
        .unwrap();
        fs::write(&ov_l, "schema_version 1\n").unwrap();
        let r1 = build_world(&WorldBuildRequest {
            world_file: wfile.clone(),
            build_dir: susp_build.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap();
        fs::write(
            &ov_l,
            r#"
schema_version 1
override "car" {
    physics {
        suspension {
            stiffness 18000.0
        }
    }
}
"#,
        )
        .unwrap();
        let r2 = build_world(&WorldBuildRequest {
            world_file: wfile,
            build_dir: susp_build.clone(),
            full_rebake: false,
            compile_shaders: false,
        })
        .unwrap();
        assert_ne!(r1.world_revision, r2.world_revision);
        assert_eq!(r2.shared_meshes_written, 0);
        assert_eq!(r2.geometries_written, 0);
        assert_eq!(r2.updated_chunks, vec![ChunkCoord::new(0, 0)]);
        let m2 = load_world_manifest(&susp_build, Some(&r2.world_revision)).unwrap();
        let c2 = load_baked_chunk(&susp_build, &m2, ChunkCoord::new(0, 0))
            .unwrap()
            .unwrap();
        let car_susp = c2.instances[0]
            .physics
            .as_ref()
            .unwrap()
            .suspension
            .as_ref()
            .unwrap();
        assert_eq!(car_susp.stiffness, 18_000.0);
        assert_eq!(car_susp.damping, 3_500.0);
        let p2 = load_provenance_index(&susp_build, &r2.world_revision).unwrap();
        assert_eq!(
            p2.lookup("car", "physics.suspension.stiffness")
                .unwrap()
                .layer,
            "override"
        );
        assert_eq!(
            p2.lookup("car", "physics.suspension.damping")
                .unwrap()
                .layer,
            "base"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
