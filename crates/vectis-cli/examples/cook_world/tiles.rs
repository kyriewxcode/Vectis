//! Multi-tile `world_tiles.json` (`--mode tiles`) unified open-world cooker.
//!
//! Produces the EXACT same unified format (`world.json`, `meshes.bin`, `mesh_packs/`,
//! deduplicated `materials.bin`, `bindings.bin`, `texture_inputs.json`, `cells/*.cell`)
//! as `--mode gltf`, with zero cross-tile or cross-cell mesh duplication!

use crate::cells::{classify_mesh_name, cook_world_cells, ResolvedInstance};
use crate::format::{
    read_cell, WorldJson, WorldMesh, MESH_FLAG_ALPHA_BLEND, MESH_FLAG_ALPHA_MASK,
    MESH_FLAG_MIRRORED, WORLD_FORMAT, WORLD_VERSION,
};
use crate::geometry::{
    pack_single_mesh, BufferReader, MeshPackWriter, PackMeshHints, PackedMeshData,
    DEFAULT_MAX_PACK_BYTES,
};
use crate::gltf_stream::{
    parse_gltf_materials_only, parse_gltf_streaming, GltfAccessor, GltfBuffer, GltfBufferView,
    GltfMesh, ParsedGltf,
};
use crate::materials::{
    is_skipped_tile_material, normalize_lexical_path, pack_material_sanitized, percent_decode,
    resolve_tile_image_uri, scan_cooked_texture_health, GlobalTextureRegistry, MaterialDeduper,
    MaterialSanitizeMode, TextureHealth,
};
use crate::transform::{
    decompose_world_affine, mat3_from_rot_scale, mat3_mul, mat3_mul_vec, quat_to_f32_canonical,
    Mat3, MAT3_IDENTITY,
};
use anyhow::{ensure, Context, Result};
use bytemuck::cast_slice;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use vectis_math::{DVec3, Quat};
use vectis_render::scene::{MAT_FLAG_ALPHA_BLEND, MAT_FLAG_ALPHA_MASK};

#[derive(Debug, Deserialize)]
struct WorldTilesManifest {
    tiles: Vec<TileEntry>,
}

#[derive(Clone, Debug, Deserialize)]
struct TileEntry {
    tile_id: String,
    #[serde(default)]
    gx: i32,
    #[serde(default)]
    gy: i32,
    pbr_gltf: String,
    #[serde(default)]
    entity_count: u64,
}

enum TileFilter {
    All,
    Names(Vec<String>),
    BBox {
        min_gx: i32,
        min_gy: i32,
        max_gx: i32,
        max_gy: i32,
    },
}

fn parse_tile_filter(spec: Option<&str>) -> Result<TileFilter> {
    let Some(s) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(TileFilter::All);
    };
    if let Some(rest) = s.strip_prefix("bbox:") {
        let parts: Vec<i32> = rest
            .split(',')
            .map(|p| p.trim().parse::<i32>())
            .collect::<std::result::Result<_, _>>()
            .with_context(|| {
                format!("invalid bbox filter {s:?} (expected bbox:min_gx,min_gy,max_gx,max_gy)")
            })?;
        ensure!(parts.len() == 4, "bbox filter needs 4 integers");
        return Ok(TileFilter::BBox {
            min_gx: parts[0],
            min_gy: parts[1],
            max_gx: parts[2],
            max_gy: parts[3],
        });
    }
    Ok(TileFilter::Names(
        s.split(',').map(|x| x.trim().to_owned()).collect(),
    ))
}

/// Iterative f64 hierarchy traversal shared by both `--mode gltf` and `--mode tiles`.
pub fn traverse_gltf_nodes(
    gltf: &ParsedGltf,
    mut on_instance: impl FnMut(u32, DVec3, Quat, [f64; 3], bool, bool),
) -> Result<(u64, u64)> {
    let mut dropped_zero_scale = 0u64;
    let mut sheared_count = 0u64;
    let scene = gltf
        .scenes
        .get(gltf.scene)
        .context("missing active glTF scene")?;

    let mut stack: Vec<(u32, DVec3, Mat3, u32)> = Vec::with_capacity(64);
    for &root_id in scene.nodes.iter().rev() {
        stack.push((root_id, DVec3::ZERO, MAT3_IDENTITY, 0));
    }

    while let Some((node_idx, parent_t, parent_a, depth)) = stack.pop() {
        ensure!(depth <= 64, "node hierarchy depth > 64 (cycle?)");
        let node = gltf
            .nodes
            .get(node_idx as usize)
            .with_context(|| format!("invalid node index {node_idx}"))?;

        let (local_t, local_a) = if let Some(m) = gltf.node_matrices.get(&node_idx) {
            (
                DVec3::new(m[12], m[13], m[14]),
                [
                    [m[0], m[4], m[8]],
                    [m[1], m[5], m[9]],
                    [m[2], m[6], m[10]],
                ],
            )
        } else {
            let t = DVec3::from_array(node.translation);
            let q = Quat::from_xyzw(node.rotation).normalize();
            let a = mat3_from_rot_scale(q, node.scale);
            (t, a)
        };

        let world_t = parent_t + mat3_mul_vec(&parent_a, local_t);
        let world_a = mat3_mul(&parent_a, &local_a);

        if node.mesh >= 0 {
            let mesh_id = node.mesh as u32;
            ensure!(
                (mesh_id as usize) < gltf.meshes.len(),
                "node {node_idx}: invalid mesh {mesh_id}"
            );
            match decompose_world_affine(&world_a) {
                Some(f) => {
                    if f.had_shear {
                        sheared_count += 1;
                    }
                    on_instance(
                        mesh_id,
                        world_t,
                        f.rotation,
                        f.scale,
                        f.mirrored,
                        f.had_shear,
                    );
                }
                None => {
                    dropped_zero_scale += 1;
                }
            }
        }

        if node.children_len > 0 {
            let start = node.children_start as usize;
            let end = start + node.children_len as usize;
            let children = &gltf.all_children[start..end];
            for &child_id in children.iter().rev() {
                stack.push((child_id, world_t, world_a, depth + 1));
            }
        }
    }

    Ok((dropped_zero_scale, sheared_count))
}

/// Returns `true` if a RAGE tile mesh name is a destruction/damaged/smashed/fallen
/// alternate state, dirty pool alternate state, or invisible editor/GI/shadow/light/VFX proxy
/// that causes overlapping duplicate geometry when all map states are exported together.
pub fn is_proxy_tile_mesh_name(name: Option<&str>) -> bool {
    let Some(raw) = name else {
        return false;
    };
    let s = raw.to_ascii_lowercase();
    // Invisible GI, crane, shadow, spotlight volume, and VFX emitter proxies.
    if s == "light_spo"
        || s.starts_with("light_spo_")
        || s.starts_with("vfx_")
        || s.starts_with("proxy_")
        || s.contains("_gi_proxy")
        || s.contains("_crane_proxy")
        || s.ends_with("_proxy")
        || s.contains("_proxy0")
        || s.contains("_proxy1")
        || s.contains("_proxy2")
        || s.ends_with("_shad")
        || s.contains("_shad_")
        || s.contains("_mission_lod")
        || s.ends_with("_slod")
        || s.contains("_slod_")
    {
        return true;
    }
    // Destruction / smashed / damaged / collapsed-crane alternate mission states overlapping intact meshes.
    if s.starts_with("des_")
        || s.contains("_des_")
        || s.ends_with("_des")
        || s.contains("_presmash")
        || s.contains("_pre_smash")
        || s.contains("_smashed")
        || s.contains("_crane_smash")
        || s.contains("_crane_fallen")
        || s.ends_with("_dmg")
        || s.contains("_dmg_")
        || s.contains("damaged")
        || s.contains("ceilingdamage")
        || s.starts_with("prop_am_crane_tower_boom_mission_")
        || s.starts_with("prop_am_crane_tower_collar_")
    {
        return true;
    }
    // Dirty alternate pool water overlapping clean pool water at identical height.
    if s.contains("pool_water") && s.contains("_dirty") {
        return true;
    }
    false
}

/// Compute a collision-free SHA-256 deduplication key for a glTF mesh across tiles.
/// Two meshes in different tiles hash identically iff they reference the exact same
/// buffer URIs, byte offsets, counts, attribute accessors, deduplicated material IDs,
/// skip/blend flags, and mirror flag.
#[allow(clippy::too_many_arguments)]
fn compute_mesh_dedup_hash(
    mesh: &GltfMesh,
    mirrored: bool,
    accessors: &[GltfAccessor],
    views: &[GltfBufferView],
    canon_buf_uris: &[String],
    tile_mat_to_global: &[u32],
    skip_materials: &[bool],
    blend_materials: &[bool],
    uv_promote_materials: &[bool],
) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([u8::from(mirrored)]);
    hasher.update((mesh.primitives.len() as u32).to_le_bytes());

    let hash_acc = |h: &mut Sha256, acc_opt: Option<u32>| {
        match acc_opt {
            None => h.update([0u8]),
            Some(idx) => {
                h.update([1u8]);
                if let Some(acc) = accessors.get(idx as usize) {
                    h.update(acc.count.to_le_bytes());
                    h.update(acc.component_type.to_le_bytes());
                    h.update([u8::from(acc.normalized)]);
                    if let Some(bv_idx) = acc.buffer_view {
                        if let Some(bv) = views.get(bv_idx as usize) {
                            if let Some(uri) = canon_buf_uris.get(bv.buffer as usize) {
                                h.update((uri.len() as u32).to_le_bytes());
                                h.update(uri.as_bytes());
                            }
                            let abs_off = bv.byte_offset + acc.byte_offset;
                            h.update(abs_off.to_le_bytes());
                            h.update(bv.byte_stride.unwrap_or(0).to_le_bytes());
                        }
                    }
                }
            }
        }
    };

    for pr in &mesh.primitives {
        if pr.mode != 4 || pr.attributes.position.is_none() {
            continue;
        }
        let raw_mat = pr.material.unwrap_or(0) as usize;
        if skip_materials.get(raw_mat).copied().unwrap_or(false) {
            continue;
        }
        let mat_id = tile_mat_to_global.get(raw_mat).copied().unwrap_or(0);
        let is_blend = blend_materials.get(raw_mat).copied().unwrap_or(false);
        let allow_uv = uv_promote_materials.get(raw_mat).copied().unwrap_or(false);
        hasher.update(mat_id.to_le_bytes());
        hasher.update([u8::from(is_blend), u8::from(allow_uv)]);
        hash_acc(&mut hasher, pr.indices);
        hash_acc(&mut hasher, pr.attributes.position);
        hash_acc(&mut hasher, pr.attributes.normal);
        hash_acc(&mut hasher, pr.attributes.tangent);
        hash_acc(&mut hasher, pr.attributes.texcoord_0);
        hash_acc(&mut hasher, pr.attributes.texcoord_1);
        hash_acc(&mut hasher, pr.attributes.color_0);
        if is_blend {
            hash_acc(&mut hasher, pr.attributes.raw_color_0);
        }
    }

    hasher.finalize().into()
}

fn canonicalize_buffer_uris(
    world_root: &Path,
    gltf_dir: &Path,
    buffers: &[GltfBuffer],
) -> Vec<String> {
    let norm_root = normalize_lexical_path(world_root);
    buffers
        .iter()
        .map(|b| {
            let uri = b.uri.as_deref().unwrap_or("");
            let decoded = percent_decode(uri);
            let norm = normalize_lexical_path(&gltf_dir.join(decoded));
            norm.strip_prefix(&norm_root)
                .unwrap_or(&norm)
                .to_string_lossy()
                .replace('\\', "/")
                .to_ascii_lowercase()
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
pub fn cook_tiles_world(
    manifest_path: &Path,
    out_dir: &Path,
    tile_filter: Option<&str>,
    max_tiles: Option<usize>,
    cell_size_m: f64,
    macro_cell_size_m: f64,
    tier0_min_diag: f64,
    tier1_min_diag: f64,
    threads: usize,
) -> Result<()> {
    let total_start = Instant::now();
    let world_root = manifest_path
        .parent()
        .context("world_tiles.json missing parent dir")?;
    let manifest: WorldTilesManifest = serde_json::from_slice(&fs::read(manifest_path)?)
        .with_context(|| format!("parsing {}", manifest_path.display()))?;

    let filter = parse_tile_filter(tile_filter)?;
    let mut selected: Vec<TileEntry> = manifest
        .tiles
        .into_iter()
        .filter(|t| {
            let exists = world_root.join(&t.pbr_gltf).exists();
            if !exists || t.entity_count == 0 {
                return false;
            }
            match &filter {
                TileFilter::All => true,
                TileFilter::Names(names) => names
                    .iter()
                    .any(|n| t.tile_id == *n || t.tile_id.starts_with(n)),
                TileFilter::BBox {
                    min_gx,
                    min_gy,
                    max_gx,
                    max_gy,
                } => t.gx >= *min_gx && t.gx <= *max_gx && t.gy >= *min_gy && t.gy <= *max_gy,
            }
        })
        .collect();
    selected.sort_by(|a, b| a.tile_id.cmp(&b.tile_id));
    if let Some(limit) = max_tiles {
        selected.truncate(limit);
    }
    ensure!(
        !selected.is_empty(),
        "no matching tiles found in {}",
        manifest_path.display()
    );

    fs::create_dir_all(out_dir)?;
    eprintln!(
        "[tiles] cooking {} tiles from {} -> {} ({} threads)",
        selected.len(),
        manifest_path.display(),
        out_dir.display(),
        threads
    );

    // =========================================================================
    // Pass 1: Parallel scan of materials/textures/images -> texture_inputs.json FIRST!
    // =========================================================================
    let tex_start = Instant::now();
    let scan_workers = threads.min(16).min(selected.len()).max(1);
    let next_tile = AtomicUsize::new(0);
    let partial_regs: Vec<GlobalTextureRegistry> = std::thread::scope(|s| -> Result<_> {
        let mut handles = Vec::with_capacity(scan_workers);
        let selected_ref = &selected;
        let next_ref = &next_tile;
        for _ in 0..scan_workers {
            handles.push(s.spawn(move || -> Result<GlobalTextureRegistry> {
                let mut reg = GlobalTextureRegistry::default();
                loop {
                    let i = next_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= selected_ref.len() {
                        break;
                    }
                    let gltf_path = world_root.join(&selected_ref[i].pbr_gltf);
                    let gltf_dir = gltf_path.parent().context("tile gltf missing parent")?;
                    let (mats, texs, imgs) = parse_gltf_materials_only(&gltf_path)
                        .with_context(|| format!("Pass 1 scanning {}", selected_ref[i].tile_id))?;
                    reg.register_gltf_materials(world_root, gltf_dir, &mats, &texs, &imgs)?;
                }
                Ok(reg)
            }));
        }
        let mut regs = Vec::with_capacity(scan_workers);
        for h in handles {
            regs.push(
                h.join()
                    .map_err(|_| anyhow::anyhow!("tile texture scan thread panicked"))??,
            );
        }
        Ok(regs)
    })?;

    let mut tex_registry = GlobalTextureRegistry::default();
    for r in partial_regs {
        tex_registry.merge(r);
    }
    let (tex_manifest, tex_lookup) = tex_registry.finalize();
    let texture_count = u32::try_from(tex_manifest.len()).context("texture count overflow")?;
    let srgb_count = tex_manifest.iter().filter(|&&(_, _, s)| s == 1).count();
    let linear_count = tex_manifest.len() - srgb_count;
    {
        let f = File::create(out_dir.join("texture_inputs.json"))?;
        let mut w = BufWriter::with_capacity(2 << 20, f);
        serde_json::to_writer(&mut w, &tex_manifest)?;
    }
    eprintln!(
        "[tiles] Pass 1 DONE in {:.2}s: wrote texture_inputs.json ({texture_count} unique textures: {srgb_count} sRGB, {linear_count} linear)",
        tex_start.elapsed().as_secs_f32()
    );
    drop(tex_manifest);

    // Audit existing cooked BC7 textures (if textures.json is present) to detect any all-zero
    // or 4x4 solid-white placeholder textures WITHOUT altering compacted texture IDs!
    let tex_health = scan_cooked_texture_health(out_dir, texture_count as usize, threads);
    let tex_health_opt = (!tex_health.is_empty()).then_some(tex_health.as_slice());

    // =========================================================================
    // Pass 2: Stream tiles -> deduplicate materials & meshes across all tiles
    //         into chunked mesh_packs/pack_NNNN.bin (<= 2 GiB) + collect instances.
    // =========================================================================
    let pack_start = Instant::now();
    // Clean any stale pack files before writing fresh packs (never touches bc7/ or textures.json).
    let packs_dir = out_dir.join("mesh_packs");
    if packs_dir.exists() {
        for entry in fs::read_dir(&packs_dir)? {
            let p = entry?.path();
            if p.extension().is_some_and(|e| e == "bin") {
                let _ = fs::remove_file(p);
            }
        }
    }
    let mut pack_writer = MeshPackWriter::new(out_dir, DEFAULT_MAX_PACK_BYTES)?;
    let mut mat_deduper = MaterialDeduper::default();
    let mut mesh_dedup = HashMap::<[u8; 32], Option<u32>>::with_capacity(150_000);
    let mut world_meshes = Vec::<WorldMesh>::with_capacity(150_000);
    let mut mesh_tags = Vec::<u8>::with_capacity(150_000);
    let mut bindings = Vec::<u32>::with_capacity(500_000);
    let mut resolved_instances = Vec::<ResolvedInstance>::with_capacity(1_600_000);
    let mut buf_file_cache = HashMap::<PathBuf, (Arc<File>, u64)>::new();

    let mut raw_materials_total = 0u64;
    let mut skipped_tile_mats_total = 0u64;
    let mut skipped_proxy_insts = 0u64;
    let mut skipped_stray_high_insts = 0u64;
    let mut raw_mesh_refs_total = 0u64;
    let mut dedup_mesh_hits = 0u64;
    let mut bad_meshes_skipped = 0u64;
    let mut dropped_zero_scale = 0u64;
    let mut mirrored_instances = 0u64;
    let mut sheared_instances = 0u64;

    for (tile_idx, tile) in selected.iter().enumerate() {
        let gltf_path = world_root.join(&tile.pbr_gltf);
        let gltf_dir = gltf_path.parent().context("tile gltf missing parent")?;
        let gltf = parse_gltf_streaming(&gltf_path, false)
            .with_context(|| format!("Pass 2 parsing {}", tile.tile_id))?;

        // 1. Pack, sanitize & deduplicate this tile's materials globally + build skip/blend/UV masks.
        raw_materials_total += gltf.materials.len() as u64;
        let mut tile_mat_to_global = Vec::with_capacity(gltf.materials.len());
        let mut skip_materials = vec![false; gltf.materials.len()];
        let mut blend_materials = vec![false; gltf.materials.len()];
        let mut uv_promote_materials = vec![false; gltf.materials.len()];

        for (mi, gm) in gltf.materials.iter().enumerate() {
            let resolve_tex = |tex_idx: u32, srgb: u8| -> Result<u32> {
                let img_idx = gltf
                    .textures
                    .get(tex_idx as usize)
                    .and_then(|t| t.source)
                    .with_context(|| {
                        format!("tile {} mat {mi}: bad texture {tex_idx}", tile.tile_id)
                    })?;
                let uri = gltf
                    .images
                    .get(img_idx as usize)
                    .and_then(|im| im.uri.as_deref())
                    .with_context(|| {
                        format!("tile {} mat {mi}: missing image uri", tile.tile_id)
                    })?;
                let (rel, _) = resolve_tile_image_uri(world_root, gltf_dir, uri)?;
                tex_lookup
                    .get(&(rel.clone(), srgb))
                    .copied()
                    .with_context(|| format!("missing compacted texture ({rel}, {srgb})"))
            };
            let base_tid = gm
                .pbr_metallic_roughness
                .as_ref()
                .and_then(|p| p.base_color_texture)
                .map(|t| resolve_tex(t.index, 1))
                .transpose()?;
            let base_health = base_tid
                .and_then(|id| tex_health_opt.and_then(|h| h.get(id as usize).copied()))
                .unwrap_or(TextureHealth::Normal);

            if is_skipped_tile_material(gm, base_health) {
                skip_materials[mi] = true;
                skipped_tile_mats_total += 1;
            }
            let alpha_mode = gm.alpha_mode.as_deref().unwrap_or("OPAQUE");
            if alpha_mode == "BLEND" {
                blend_materials[mi] = true;
            }
            if !skip_materials[mi] && alpha_mode == "OPAQUE" {
                let pbr = gm.pbr_metallic_roughness.as_ref();
                let base_uses_uv0 = pbr
                    .and_then(|p| p.base_color_texture)
                    .is_some_and(|t| t.tex_coord.unwrap_or(0) == 0);
                let norm_uses_uv0 = gm
                    .normal_texture
                    .map_or(true, |n| n.tex_coord.unwrap_or(0) == 0);
                let sh = gm
                    .extras
                    .as_ref()
                    .and_then(|e| e.shader_name.as_deref())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                let is_tiling_surface = !sh.contains("sign")
                    && !sh.contains("text")
                    && !sh.contains("decal")
                    && !sh.contains("emissive")
                    && !sh.contains("glass")
                    && !sh.contains("water");
                if base_uses_uv0 && norm_uses_uv0 && is_tiling_surface {
                    uv_promote_materials[mi] = true;
                }
            }

            let pm = pack_material_sanitized(
                gm,
                resolve_tex,
                tex_health_opt,
                None,
                MaterialSanitizeMode::TilesRage,
            )?;
            tile_mat_to_global.push(mat_deduper.intern(pm));
        }

        // Pre-mark proxy/destruction meshes and meshes whose primitives are all skipped.
        let mut skip_meshes = vec![false; gltf.meshes.len()];
        for (mi, mesh) in gltf.meshes.iter().enumerate() {
            if is_proxy_tile_mesh_name(mesh.name.as_deref()) {
                skip_meshes[mi] = true;
                continue;
            }
            let any_kept = mesh.primitives.iter().any(|pr| {
                pr.mode == 4
                    && pr.attributes.position.is_some()
                    && !skip_materials
                        .get(pr.material.unwrap_or(0) as usize)
                        .copied()
                        .unwrap_or(false)
            });
            if !any_kept {
                skip_meshes[mi] = true;
            }
        }

        // 2. Resolve node hierarchy for this tile (skipping proxy/destruction meshes).
        let mut tile_insts = Vec::<ResolvedInstance>::new();
        let mut used_local = Vec::<(u32, bool)>::new();
        let mut seen_local = HashMap::<(u32, bool), ()>::new();
        let (dropped, sheared) =
            traverse_gltf_nodes(&gltf, |orig_mesh_id, pos, rot, scale, mirrored, _| {
                if skip_meshes[orig_mesh_id as usize] {
                    skipped_proxy_insts += 1;
                    return;
                }
                if mirrored {
                    mirrored_instances += 1;
                }
                if seen_local.insert((orig_mesh_id, mirrored), ()).is_none() {
                    used_local.push((orig_mesh_id, mirrored));
                }
                tile_insts.push(ResolvedInstance {
                    mesh_idx: orig_mesh_id,
                    flags: u32::from(mirrored),
                    pos: pos.to_array(),
                    rot: quat_to_f32_canonical(rot),
                    scale: [scale[0] as f32, scale[1] as f32, scale[2] as f32],
                });
            })?;
        dropped_zero_scale += dropped;
        sheared_instances += sheared;

        // 3. Deduplicate tile's unique meshes against global `mesh_dedup`.
        let canon_bufs = canonicalize_buffer_uris(world_root, gltf_dir, &gltf.buffers);
        let mut local_to_global = HashMap::<(u32, bool), Option<u32>>::with_capacity(used_local.len());
        let mut to_pack = Vec::<(u32, bool, [u8; 32])>::new();

        for (orig_mesh_id, mirrored) in used_local {
            raw_mesh_refs_total += 1;
            let hash = compute_mesh_dedup_hash(
                &gltf.meshes[orig_mesh_id as usize],
                mirrored,
                &gltf.accessors,
                &gltf.buffer_views,
                &canon_bufs,
                &tile_mat_to_global,
                &skip_materials,
                &blend_materials,
                &uv_promote_materials,
            );
            if let Some(&existing) = mesh_dedup.get(&hash) {
                dedup_mesh_hits += 1;
                local_to_global.insert((orig_mesh_id, mirrored), existing);
            } else {
                // Reserve placeholder so duplicate hashes within the same tile don't double-pack.
                mesh_dedup.insert(hash, None);
                to_pack.push((orig_mesh_id, mirrored, hash));
            }
        }

        // 4. Pack only the NEW unique meshes of this tile in parallel!
        if !to_pack.is_empty() {
            let reader =
                BufferReader::open_with_cache(gltf_dir, &gltf.buffers, &mut buf_file_cache)?;
            let next_m = AtomicUsize::new(0);
            let workers = threads.min(to_pack.len()).max(1);
            let mut packed_results: Vec<Option<Result<PackedMeshData>>> =
                (0..to_pack.len()).map(|_| None).collect();

            let batch_out: Vec<(usize, Result<PackedMeshData>)> =
                std::thread::scope(|s| -> Result<_> {
                    let mut handles = Vec::with_capacity(workers);
                    let to_pack_ref = &to_pack;
                    let next_ref = &next_m;
                    let reader_ref = &reader;
                    let gltf_ref = &gltf;
                    let hints = PackMeshHints {
                        skip_materials: Some(&skip_materials),
                        blend_materials: Some(&blend_materials),
                        uv_promote_materials: Some(&uv_promote_materials),
                    };
                    for _ in 0..workers {
                        handles.push(s.spawn(move || {
                            let mut local = Vec::new();
                            loop {
                                let i = next_ref.fetch_add(1, Ordering::Relaxed);
                                if i >= to_pack_ref.len() {
                                    break;
                                }
                                let (orig_id, mirrored, _) = to_pack_ref[i];
                                let res = pack_single_mesh(
                                    reader_ref,
                                    &gltf_ref.accessors,
                                    &gltf_ref.buffer_views,
                                    &gltf_ref.meshes[orig_id as usize],
                                    mirrored,
                                    hints,
                                );
                                local.push((i, res));
                            }
                            local
                        }));
                    }
                    let mut all = Vec::with_capacity(to_pack.len());
                    for h in handles {
                        all.extend(
                            h.join()
                                .map_err(|_| anyhow::anyhow!("tile mesh packer panicked"))?,
                        );
                    }
                    Ok(all)
                })?;

            for (i, res) in batch_out {
                packed_results[i] = Some(res);
            }

            for (i, res_opt) in packed_results.into_iter().enumerate() {
                let (orig_id, mirrored, hash) = to_pack[i];
                match res_opt.unwrap() {
                    Ok(data) => {
                        let (pack_id, vertex_byte_offset, index_byte_offset) =
                            pack_writer.write_mesh(&data.vertices, &data.indices)?;
                        let binding_first =
                            u32::try_from(bindings.len()).context("bindings overflow")?;
                        let mut flags = if mirrored { MESH_FLAG_MIRRORED } else { 0 };
                        for orig_mat in &data.prim_materials {
                            let mat_id = tile_mat_to_global[*orig_mat as usize];
                            let m = &mat_deduper.materials[mat_id as usize];
                            if m.flags & MAT_FLAG_ALPHA_MASK != 0 {
                                flags |= MESH_FLAG_ALPHA_MASK;
                            }
                            if m.flags & MAT_FLAG_ALPHA_BLEND != 0 {
                                flags |= MESH_FLAG_ALPHA_BLEND;
                            }
                            bindings.push(mat_id);
                        }
                        let mesh_id = world_meshes.len() as u32;
                        world_meshes.push(WorldMesh {
                            pack_id,
                            vertex_count: data.vertices.len() as u32,
                            index_count: data.indices.len() as u32,
                            binding_first,
                            binding_count: data.prim_materials.len() as u32,
                            flags,
                            vertex_byte_offset,
                            index_byte_offset,
                            local_min: data.local_min,
                            local_max: data.local_max,
                        });
                        mesh_tags.push(classify_mesh_name(
                            gltf.meshes[orig_id as usize].name.as_deref(),
                        ));
                        mesh_dedup.insert(hash, Some(mesh_id));
                        local_to_global.insert((orig_id, mirrored), Some(mesh_id));
                    }
                    Err(e) => {
                        bad_meshes_skipped += 1;
                        if bad_meshes_skipped <= 10 {
                            eprintln!(
                                "[tiles] warn: skipping broken mesh {} in {}: {e:#}",
                                orig_id, tile.tile_id
                            );
                        }
                        mesh_dedup.insert(hash, None);
                        local_to_global.insert((orig_id, mirrored), None);
                    }
                }
            }
        }

        // 5. Append remapped instances (filtering out stray high-altitude small props > 500 m).
        for mut inst in tile_insts {
            if let Some(Some(global_mesh_id)) =
                local_to_global.get(&(inst.mesh_idx, inst.is_mirrored()))
            {
                let wm = &world_meshes[*global_mesh_id as usize];
                if inst.pos[1] > 500.0 {
                    let dx = (wm.local_max[0] - wm.local_min[0]) * inst.scale[0].abs();
                    let dy = (wm.local_max[1] - wm.local_min[1]) * inst.scale[1].abs();
                    let dz = (wm.local_max[2] - wm.local_min[2]) * inst.scale[2].abs();
                    let diag = (dx * dx + dy * dy + dz * dz).sqrt();
                    if diag < 50.0 {
                        skipped_stray_high_insts += 1;
                        continue;
                    }
                }
                inst.mesh_idx = *global_mesh_id;
                resolved_instances.push(inst);
            }
        }

        if (tile_idx + 1) % 10 == 0 || tile_idx + 1 == selected.len() {
            eprintln!(
                "[tiles] Pass 2: {}/{} tiles | {} unique meshes (dedup hits={}) | {} dedup mats (from {}, {} skipped) | {} proxy + {} stray filtered | {:.2} GiB packs | {} insts in {:.1}s",
                tile_idx + 1,
                selected.len(),
                world_meshes.len(),
                dedup_mesh_hits,
                mat_deduper.materials.len(),
                raw_materials_total,
                skipped_tile_mats_total,
                skipped_proxy_insts,
                skipped_stray_high_insts,
                pack_writer.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                resolved_instances.len(),
                pack_start.elapsed().as_secs_f32()
            );
        }
    }

    let (mesh_packs, total_vertices, total_indices, total_pack_bytes) = pack_writer.finish()?;
    fs::write(out_dir.join("materials.bin"), cast_slice(&mat_deduper.materials))?;
    fs::write(out_dir.join("bindings.bin"), cast_slice(&bindings))?;
    fs::write(out_dir.join("meshes.bin"), cast_slice(&world_meshes))?;

    let material_count = mat_deduper.materials.len() as u32;
    let binding_count = bindings.len() as u32;
    drop(mat_deduper);
    drop(bindings);
    drop(mesh_dedup);
    drop(tex_lookup);
    drop(buf_file_cache);

    eprintln!(
        "[tiles] Pass 2 DONE in {:.1}s: {} packs ({:.2} GiB), {} unique meshes (from {} tile-mesh refs, {} mirrored insts, {} zero-scale dropped, {} bad skipped, {} sheared), {} dedup materials (from {})",
        pack_start.elapsed().as_secs_f32(),
        mesh_packs.len(),
        total_pack_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        world_meshes.len(),
        raw_mesh_refs_total,
        mirrored_instances,
        dropped_zero_scale,
        bad_meshes_skipped,
        sheared_instances,
        material_count,
        raw_materials_total
    );

    // =========================================================================
    // Pass 3: Unified 3-tier cells (`VWCL`) + 8 unobstructed landmarks + world.json.
    // =========================================================================
    let cells_out = cook_world_cells(
        out_dir,
        &resolved_instances,
        &world_meshes,
        &mesh_tags,
        cell_size_m,
        macro_cell_size_m,
        tier0_min_diag,
        tier1_min_diag,
        false,
        threads,
    )?;

    let tier_cell_counts = [
        cells_out.cells.iter().filter(|c| c.tier == 0).count(),
        cells_out.cells.iter().filter(|c| c.tier == 1).count(),
        cells_out.cells.iter().filter(|c| c.tier == 2).count(),
    ];
    let default_spawn = cells_out.landmarks[0].clone();
    let world_json = WorldJson {
        format: WORLD_FORMAT.into(),
        version: WORLD_VERSION,
        source: manifest_path.to_string_lossy().into_owned(),
        cell_size_m,
        macro_cell_size_m,
        recommended_radii: [1600.0, 650.0, 260.0],
        mesh_count: world_meshes.len() as u32,
        material_count,
        binding_count,
        texture_count,
        total_vertices,
        total_indices,
        total_instances: cells_out.total_instances,
        total_triangles: cells_out.total_triangles,
        tier_counts: cells_out.tier_counts,
        world_min: cells_out.world_min,
        world_max: cells_out.world_max,
        mesh_packs,
        default_spawn,
        landmarks: cells_out.landmarks,
        cells: cells_out.cells,
    };
    {
        let mut w = BufWriter::new(File::create(out_dir.join("world.json"))?);
        serde_json::to_writer_pretty(&mut w, &world_json)?;
    }

    // Spot-validate first, middle, and last .cell files.
    for idx in [0, world_json.cells.len() / 2, world_json.cells.len() - 1] {
        let entry = &world_json.cells[idx];
        let (hdr, insts, refs) = read_cell(&out_dir.join(&entry.file))?;
        ensure!(
            hdr.tier == entry.tier
                && hdr.cx == entry.cx
                && hdr.cz == entry.cz
                && insts.len() as u32 == entry.instance_count
                && refs.len() as u32 == entry.unique_mesh_count,
            "VWCL spot validation failed on {}",
            entry.file
        );
    }

    eprintln!(
        "[tiles] ALL DONE in {:.1}s: {} cells (T0={}, T1={}, T2={}), {} instances, {:.2}B instanced tris, {} meshes, {} mats, {} textures, {} packs -> {}",
        total_start.elapsed().as_secs_f64(),
        world_json.cells.len(),
        tier_cell_counts[0],
        tier_cell_counts[1],
        tier_cell_counts[2],
        world_json.total_instances,
        world_json.total_triangles as f64 / 1e9,
        world_json.mesh_count,
        world_json.material_count,
        world_json.texture_count,
        world_json.mesh_packs.len(),
        out_dir.display()
    );
    Ok(())
}
