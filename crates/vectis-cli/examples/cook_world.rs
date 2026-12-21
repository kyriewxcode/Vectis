//! Vectis Unified Open-World Streaming Cooker (`vectis-open-world` v1).
//!
//! Produces ONE single unified on-disk format (`world.json`, `meshes.bin`,
//! `mesh_packs/pack_NNNN.bin`, deduplicated `materials.bin`, `bindings.bin`,
//! `texture_inputs.json`, `cells/t{0,1,2}_X_Z.cell`, and optional `cluster_lod/`)
//! for BOTH:
//! - `--mode gltf`: Merged mega-glTF worlds (e.g. UE5 `CitySample_BigCity_glTF`)
//! - `--mode tiles`: Multi-tile `world_tiles.json` worlds (e.g. GTA6 250-tile fullmap)

#[path = "cook_world/cells.rs"]
mod cells;
#[path = "cook_world/format.rs"]
mod format;
#[path = "cook_world/geometry.rs"]
mod geometry;
#[path = "cook_world/gltf_stream.rs"]
mod gltf_stream;
#[path = "cook_world/materials.rs"]
mod materials;
#[path = "cook_world/tiles.rs"]
mod tiles;
#[path = "cook_world/transform.rs"]
mod transform;
#[path = "cook_world/vg.rs"]
mod vg;

use anyhow::{bail, ensure, Context, Result};
use bytemuck::cast_slice;
use clap::{Parser, ValueEnum};
use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::BufWriter;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
enum CookMode {
    Gltf,
    Tiles,
}

#[derive(Parser, Debug)]
#[command(
    name = "cook_world",
    about = "Vectis Unified Open-World Streaming Cooker (BigCity glTF & GTA6 250-tile)"
)]
struct Cli {
    /// Input archetype: `gltf` (merged `.gltf`) or `tiles` (`world_tiles.json`).
    #[arg(long, value_enum, default_value_t = CookMode::Gltf)]
    mode: CookMode,

    /// Input `.gltf` file (`--mode gltf`) or `world_tiles.json` (`--mode tiles`).
    #[arg(long)]
    input: Option<PathBuf>,

    /// Output cooked world directory (e.g. `out/big_city_world` or `out/gta6_world`).
    #[arg(long)]
    output: PathBuf,

    /// Skip Virtual Geometry / Cluster LOD baking (`--mode gltf`).
    #[arg(long)]
    skip_vg: bool,

    /// Run ONLY Virtual Geometry / Cluster LOD baking on an already-cooked `--output` directory.
    #[arg(long)]
    vg_only: bool,

    /// Worker thread count (default: logical cores capped at 24).
    #[arg(long)]
    threads: Option<usize>,

    /// Tier 1 & Tier 2 cell edge length in meters.
    #[arg(long, default_value_t = 256.0)]
    cell_size: f64,

    /// Tier 0 macro cell edge length in meters.
    #[arg(long, default_value_t = 1024.0)]
    macro_cell_size: f64,

    /// Minimum world AABB diagonal (m) for Tier 0 (`macro`). Defaults: 15.0 (`gltf`), 35.0 (`tiles`).
    #[arg(long)]
    tier0_min_diag: Option<f64>,

    /// Minimum world AABB diagonal (m) for Tier 1 (`mid`). Defaults: 5.0 (`gltf`), 8.0 (`tiles`).
    #[arg(long)]
    tier1_min_diag: Option<f64>,

    /// Tile filter for `--mode tiles`: comma-separated tile IDs/prefixes OR `bbox:min_gx,min_gy,max_gx,max_gy`.
    #[arg(long)]
    tile_filter: Option<String>,

    /// Maximum number of tiles to cook in `--mode tiles`.
    #[arg(long)]
    max_tiles: Option<usize>,
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(4, |n| n.get())
        .min(24)
}

/// Returns `true` for authoring skybox/sun/collision/editor proxy meshes that should be
/// filtered out during `--mode gltf` cook (never matching architectural `*_Column_*`).
pub fn is_proxy_gltf_mesh(name: Option<&str>) -> bool {
    let Some(raw) = name else {
        return false;
    };
    let low = raw.to_ascii_lowercase();
    matches!(
        low.as_str(),
        "sm_dome" | "sm_sphere" | "sm_sun" | "sm_skysphere" | "bp_sky_sphere" | "cube" | "cube_nanite"
    ) || low.contains("skydome")
        || low.contains("skysphere")
        || low.contains("sm_freeway_col_")
        || low.contains("collision")
}

#[allow(clippy::too_many_arguments)]
fn cook_gltf_world(
    input_gltf: &Path,
    out_dir: &Path,
    cell_size_m: f64,
    macro_cell_size_m: f64,
    tier0_min_diag: f64,
    tier1_min_diag: f64,
    threads: usize,
    skip_vg: bool,
) -> Result<()> {
    let total_start = Instant::now();
    fs::create_dir_all(out_dir)?;
    let gltf_dir = input_gltf
        .parent()
        .context("input glTF path has no parent directory")?;

    eprintln!(
        "[cook] Phase 1: stream-parsing {} ({} threads available)...",
        input_gltf.display(),
        threads
    );
    let parse_start = Instant::now();
    let mut parsed = gltf_stream::parse_gltf_streaming(input_gltf, true)?;
    eprintln!(
        "[cook] parsed glTF in {:.2}s: {} nodes, {} meshes, {} materials, {} textures, {} images, {} buffers, {} accessors",
        parse_start.elapsed().as_secs_f32(),
        parsed.nodes.len(),
        parsed.meshes.len(),
        parsed.materials.len(),
        parsed.textures.len(),
        parsed.images.len(),
        parsed.buffers.len(),
        parsed.accessors.len(),
    );

    // Phase 2: Locked texture compaction (§2 Mode A) + deduplicated materials.bin + texture_inputs.json.
    let mat_start = Instant::now();
    let (compacted_tex, tex_lookup) = materials::compact_textures_mode_a(
        &parsed.materials,
        &parsed.textures,
        parsed.images.len(),
    )?;
    let srgb_count = compacted_tex.iter().filter(|&&(_, s)| s == 1).count();
    let linear_count = compacted_tex.len() - srgb_count;
    let texture_count = u32::try_from(compacted_tex.len()).context("texture count overflow")?;

    // Emit texture_inputs.json (`[[tex_id, source_abs_path, srgb], ...]`).
    let tex_inputs: Vec<(u32, String, u8)> = compacted_tex
        .iter()
        .enumerate()
        .map(|(tid, &(img_idx, srgb))| {
            let uri = parsed.images[img_idx as usize]
                .uri
                .as_deref()
                .unwrap_or("");
            let abs = materials::normalize_lexical_path(
                &gltf_dir.join(materials::percent_decode(uri)),
            );
            (tid as u32, abs.to_string_lossy().into_owned(), srgb)
        })
        .collect();
    {
        let mut w = BufWriter::new(File::create(out_dir.join("texture_inputs.json"))?);
        serde_json::to_writer(&mut w, &tex_inputs)?;
    }

    // Audit already-cooked BC7 textures (if textures.json exists) so broken all-zero UE5 VT
    // exports are cleanly detached/repaired while keeping texture IDs 0..K-1 100% locked!
    let tex_health = materials::scan_cooked_texture_health(out_dir, texture_count as usize, threads);
    let tex_health_opt = (!tex_health.is_empty()).then_some(tex_health.as_slice());

    let (dedup_materials, orig_mat_to_dedup) = materials::pack_materials_mode_a_sanitized(
        &parsed.materials,
        &parsed.textures,
        &parsed.images,
        &tex_lookup,
        tex_health_opt,
        materials::MaterialSanitizeMode::GltfUe5,
    )?;
    fs::write(out_dir.join("materials.bin"), cast_slice(&dedup_materials))?;

    // Build proxy + invisible/zero-alpha BLEND material skip masks AFTER texture compaction
    // so compacted texture IDs 0..K-1 remain 100% identical to `textures.json`!
    let mut skip_materials = vec![false; parsed.materials.len()];
    let mut proxy_mat_count = 0usize;
    let mut invis_blend_mat_count = 0usize;
    for (mi, m) in parsed.materials.iter().enumerate() {
        let base_zero_rgba = m
            .pbr_metallic_roughness
            .as_ref()
            .and_then(|p| p.base_color_texture)
            .and_then(|t| parsed.textures.get(t.index as usize))
            .and_then(|t| t.source)
            .and_then(|img| tex_lookup.get(&(img, 1)).copied())
            .and_then(|tid| tex_health_opt.and_then(|h| h.get(tid as usize).copied()))
            .is_some_and(|h| h == materials::TextureHealth::AllZeroRgba);

        if materials::is_proxy_material(m) {
            skip_materials[mi] = true;
            proxy_mat_count += 1;
        } else if materials::is_invisible_blend_material(m)
            || (m.alpha_mode.as_deref() == Some("BLEND") && base_zero_rgba)
        {
            skip_materials[mi] = true;
            invis_blend_mat_count += 1;
        }
    }

    let mut skip_meshes = vec![false; parsed.meshes.len()];
    let mut proxy_mesh_count = 0usize;
    let mut invis_mesh_count = 0usize;
    for (mi, mesh) in parsed.meshes.iter().enumerate() {
        if is_proxy_gltf_mesh(mesh.name.as_deref()) {
            skip_meshes[mi] = true;
            proxy_mesh_count += 1;
            continue;
        }
        let any_kept_prim = mesh.primitives.iter().any(|pr| {
            pr.mode == 4
                && pr.attributes.position.is_some()
                && !skip_materials
                    .get(pr.material.unwrap_or(0) as usize)
                    .copied()
                    .unwrap_or(false)
        });
        if !any_kept_prim {
            skip_meshes[mi] = true;
            invis_mesh_count += 1;
        }
    }
    eprintln!(
        "[cook] Phase 2: compacted {texture_count} unique (image, srgb) textures ({srgb_count} sRGB, {linear_count} linear), {} dedup materials (from {}), filtered {proxy_mat_count} proxy + {invis_blend_mat_count} invisible BLEND mats -> {proxy_mesh_count} proxy + {invis_mesh_count} invisible meshes skipped in {:.2}s",
        dedup_materials.len(),
        parsed.materials.len(),
        mat_start.elapsed().as_secs_f32()
    );

    // Phase 3: Resolve multi-level node hierarchy in f64 world space.
    let xform_start = Instant::now();
    let mut resolved = Vec::<cells::ResolvedInstance>::with_capacity(parsed.nodes.len());
    let mut used_variants = BTreeSet::<(bool, u32)>::new();
    let mut mirrored_instances = 0u64;
    let mut filtered_instances = 0u64;
    let (dropped_zero_scale, sheared_instances) =
        tiles::traverse_gltf_nodes(&parsed, |mesh_id, pos, rot, scale, mirrored, _| {
            if skip_meshes[mesh_id as usize] {
                filtered_instances += 1;
                return;
            }
            if mirrored {
                mirrored_instances += 1;
            }
            used_variants.insert((mirrored, mesh_id));
            resolved.push(cells::ResolvedInstance {
                mesh_idx: mesh_id,
                flags: u32::from(mirrored),
                pos: pos.to_array(),
                rot: transform::quat_to_f32_canonical(rot),
                scale: [scale[0] as f32, scale[1] as f32, scale[2] as f32],
            });
        })?;
    // Free ~950 MB of CompactNode + children pool IMMEDIATELY!
    parsed.nodes.clear();
    parsed.nodes.shrink_to_fit();
    parsed.all_children.clear();
    parsed.all_children.shrink_to_fit();
    parsed.node_matrices.clear();
    parsed.node_matrices.shrink_to_fit();

    let orig_used = used_variants.iter().filter(|&&(m, _)| !m).count();
    let mirrored_used = used_variants.iter().filter(|&&(m, _)| m).count();
    eprintln!(
        "[cook] Phase 3: resolved {} instances ({filtered_instances} proxy/invisible filtered, {mirrored_instances} mirrored, {dropped_zero_scale} dropped zero-scale, {sheared_instances} sheared) -> {orig_used} normal + {mirrored_used} mirrored meshes in {:.2}s",
        resolved.len(),
        xform_start.elapsed().as_secs_f32()
    );

    // Order variants: non-mirrored first, then lazily created mirrored copies.
    let variants: Vec<(u32, bool)> = used_variants
        .into_iter()
        .map(|(mirrored, orig_id)| (orig_id, mirrored))
        .collect();

    // Phase 4: Pack mesh packs (mesh_packs/pack_NNNN.bin), meshes.bin, bindings.bin.
    eprintln!(
        "[cook] Phase 4: packing {} mesh variants into mesh_packs/ ({} threads)...",
        variants.len(),
        threads
    );
    let reader = geometry::BufferReader::open(gltf_dir, &parsed.buffers)?;
    let geom = geometry::cook_gltf_mesh_packs(
        out_dir,
        &reader,
        &parsed.accessors,
        &parsed.buffer_views,
        &parsed.meshes,
        &dedup_materials,
        &orig_mat_to_dedup,
        &skip_materials,
        &variants,
        threads,
    )?;

    let mut cooked_mesh_tags = vec![0u8; geom.meshes.len()];
    for (&(orig_id, _mirrored), &mesh_id) in &geom.variant_map {
        let name = parsed.meshes[orig_id as usize].name.as_deref();
        cooked_mesh_tags[mesh_id as usize] = cells::classify_mesh_name(name);
    }
    drop(reader);
    drop(parsed);

    resolved.retain_mut(|inst| {
        let mirrored = inst.is_mirrored();
        if let Some(&cooked_id) = geom.variant_map.get(&(inst.mesh_idx, mirrored)) {
            inst.mesh_idx = cooked_id;
            true
        } else {
            false
        }
    });

    eprintln!(
        "[cook] packed geometry: {} meshes in {} pack(s) ({:.2} GiB), {} verts ({:.2} GiB), {} tris ({:.2} GiB indices), {} bindings",
        geom.meshes.len(),
        geom.mesh_packs.len(),
        geom.total_pack_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        geom.total_vertices,
        (geom.total_vertices * 32) as f64 / (1024.0 * 1024.0 * 1024.0),
        geom.total_indices / 3,
        (geom.total_indices * 4) as f64 / (1024.0 * 1024.0 * 1024.0),
        geom.bindings.len()
    );

    // Phase 5: Cook 3-tier unified VWCL .cell files + discover 8 unobstructed landmarks.
    eprintln!(
        "[cook] Phase 5: cooking 3-tier World Partition .cell files (tier0>={tier0_min_diag}m, tier1>={tier1_min_diag}m) & landmarks..."
    );
    let cells_out = cells::cook_world_cells(
        out_dir,
        &resolved,
        &geom.meshes,
        &cooked_mesh_tags,
        cell_size_m,
        macro_cell_size_m,
        tier0_min_diag,
        tier1_min_diag,
        true,
        threads,
    )?;

    let tier_cell_counts = [
        cells_out.cells.iter().filter(|c| c.tier == 0).count(),
        cells_out.cells.iter().filter(|c| c.tier == 1).count(),
        cells_out.cells.iter().filter(|c| c.tier == 2).count(),
    ];
    let default_spawn = cells_out.landmarks[0].clone();
    // Choose recommended streaming radii matched to tier thresholds so Downtown stays well
    // inside the default 524K GPU instance budget with zero budget eviction churn.
    let recommended_radii = if tier1_min_diag <= 5.5 {
        [16000.0, 850.0, 220.0]
    } else {
        [16000.0, 1400.0, 280.0]
    };
    let world_json = format::WorldJson {
        format: format::WORLD_FORMAT.into(),
        version: format::WORLD_VERSION,
        source: input_gltf.to_string_lossy().into_owned(),
        cell_size_m,
        macro_cell_size_m,
        recommended_radii,
        mesh_count: geom.meshes.len() as u32,
        material_count: dedup_materials.len() as u32,
        binding_count: geom.bindings.len() as u32,
        texture_count,
        total_vertices: geom.total_vertices,
        total_indices: geom.total_indices,
        total_instances: cells_out.total_instances,
        total_triangles: cells_out.total_triangles,
        tier_counts: cells_out.tier_counts,
        world_min: cells_out.world_min,
        world_max: cells_out.world_max,
        mesh_packs: geom.mesh_packs,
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
        let (hdr, insts, refs) = format::read_cell(&out_dir.join(&entry.file))?;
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
        "[cook] Geometry + Cells DONE in {:.1}s: {} total cells (T0={}, T1={}, T2={}), {} instances, {:.2}B instanced tris, world=[{:.1},{:.1},{:.1}]..[{:.1},{:.1},{:.1}]",
        total_start.elapsed().as_secs_f64(),
        world_json.cells.len(),
        tier_cell_counts[0],
        tier_cell_counts[1],
        tier_cell_counts[2],
        world_json.total_instances,
        world_json.total_triangles as f64 / 1e9,
        world_json.world_min[0],
        world_json.world_min[1],
        world_json.world_min[2],
        world_json.world_max[0],
        world_json.world_max[1],
        world_json.world_max[2],
    );

    // Free all cook memory before Virtual Geometry baking!
    drop(resolved);
    drop(world_json);
    drop(geom.meshes);
    drop(geom.bindings);
    drop(geom.variant_map);
    drop(dedup_materials);
    drop(cooked_mesh_tags);

    // Phase 6: Virtual Geometry / Cluster LOD baking into cluster_lod/.
    if !skip_vg {
        let vg_report = vg::bake_virtual_geometry(out_dir, threads)?;
        eprintln!(
            "[cook] Phase 6 VG DONE in {:.1}s: {} meshes, {} nodes, {} detail pages ({:.1} MiB .vg-bin, {:.1} MiB .vg-pages, {:.1} MiB dense)",
            vg_report.elapsed_s,
            vg_report.vg_meshes,
            vg_report.stats.nodes,
            vg_report.detail_pages,
            vg_report.resident_bytes as f64 / (1024.0 * 1024.0),
            (vg_report.detail_pages * 65536) as f64 / (1024.0 * 1024.0),
            vg_report.dense_bytes as f64 / (1024.0 * 1024.0),
        );
    }

    eprintln!(
        "[cook] ALL DONE in {:.1}s -> {}",
        total_start.elapsed().as_secs_f64(),
        out_dir.display()
    );
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let threads = cli.threads.unwrap_or_else(default_threads).max(1);

    if cli.vg_only {
        let report = vg::bake_virtual_geometry(&cli.output, threads)?;
        eprintln!(
            "[cook --vg-only] DONE in {:.1}s: {} vg_meshes, {} nodes, {} detail pages",
            report.elapsed_s, report.vg_meshes, report.stats.nodes, report.detail_pages
        );
        return Ok(());
    }

    let Some(input) = cli.input.as_deref() else {
        bail!("--input is required unless --vg-only is specified");
    };

    match cli.mode {
        CookMode::Gltf => cook_gltf_world(
            input,
            &cli.output,
            cli.cell_size,
            cli.macro_cell_size,
            cli.tier0_min_diag
                .unwrap_or(cells::DEFAULT_GLTF_TIER0_MIN_DIAG),
            cli.tier1_min_diag
                .unwrap_or(cells::DEFAULT_GLTF_TIER1_MIN_DIAG),
            threads,
            cli.skip_vg,
        ),
        CookMode::Tiles => tiles::cook_tiles_world(
            input,
            &cli.output,
            cli.tile_filter.as_deref(),
            cli.max_tiles,
            cli.cell_size,
            cli.macro_cell_size,
            cli.tier0_min_diag
                .unwrap_or(cells::DEFAULT_TILES_TIER0_MIN_DIAG),
            cli.tier1_min_diag
                .unwrap_or(cells::DEFAULT_TILES_TIER1_MIN_DIAG),
            threads,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{
        read_cell, write_cell, WorldCellHeader, WorldCellInstance, WorldCellMeshRef, VWCL_MAGIC,
        VWCL_VERSION,
    };
    use crate::geometry::{
        pack_oct10, pack_single_mesh, unpack_oct10, BufferReader, MeshPackWriter,
    };
    use crate::gltf_stream::{
        parse_gltf_from_reader, GltfMaterial, GltfNormalTextureInfo, GltfPbrMetallicRoughness,
        GltfTexture, GltfTextureInfo,
    };
    use crate::materials::{
        compact_textures_mode_a, pack_materials_mode_a, resolve_tile_image_uri, MaterialDeduper,
        NO_TEXTURE,
    };
    use crate::transform::{
        decompose_world_affine, factor_negative_scale, mat3_from_rot_scale, mat3_mul,
        mat3_mul_vec, mat3_to_quat,
    };
    use vectis_math::{DVec3, Quat};
    use vectis_render::scene::Material;

    fn assert_dvec3_approx(a: DVec3, b: DVec3, eps: f64) {
        assert!(
            (a.x - b.x).abs() <= eps && (a.y - b.y).abs() <= eps && (a.z - b.z).abs() <= eps,
            "expected {b:?}, got {a:?} (eps={eps})"
        );
    }

    #[test]
    fn negative_scale_all_8_octants_quaternion_and_mirror_exactness() {
        let base_rots = [
            Quat::IDENTITY,
            Quat::from_euler_deg(23.5, -137.0, 41.25),
            Quat::from_euler_deg(180.0, 0.0, 0.0),
            Quat::from_euler_deg(0.0, 90.0, -90.0),
        ];
        let p_test = DVec3::new(1.75, -2.5, 3.25);
        let n_test = DVec3::new(0.3, -0.7, 0.64807407).normalize();
        let mags = [2.3, 0.7, 5.1];

        for r_world in base_rots {
            for mask in 0u8..8 {
                let sx = if mask & 1 != 0 { -mags[0] } else { mags[0] };
                let sy = if mask & 2 != 0 { -mags[1] } else { mags[1] };
                let sz = if mask & 4 != 0 { -mags[2] } else { mags[2] };
                let raw_scale = [sx, sy, sz];
                let expected_mirror = (sx * sy * sz) < 0.0;

                let factored = factor_negative_scale(r_world, raw_scale).unwrap();
                assert_eq!(factored.mirrored, expected_mirror);
                assert!(factored.scale.iter().all(|&s| s > 0.0));

                let a_mat = mat3_from_rot_scale(r_world, raw_scale);
                let decomp = decompose_world_affine(&a_mat).unwrap();
                assert_eq!(decomp.mirrored, expected_mirror);
                assert!(!decomp.had_shear);

                for k in 0..3 {
                    assert!((factored.scale[k] - decomp.scale[k]).abs() < 1e-12);
                }
                assert_dvec3_approx(
                    factored.rotation.rotate_vec3(p_test),
                    decomp.rotation.rotate_vec3(p_test),
                    1e-11,
                );

                let orig_world_p = mat3_mul_vec(&a_mat, p_test);
                let mesh_p = if factored.mirrored {
                    DVec3::new(-p_test.x, p_test.y, p_test.z)
                } else {
                    p_test
                };
                let gpu_world_p = factored.rotation.rotate_vec3(DVec3::new(
                    mesh_p.x * factored.scale[0],
                    mesh_p.y * factored.scale[1],
                    mesh_p.z * factored.scale[2],
                ));
                assert_dvec3_approx(gpu_world_p, orig_world_p, 1e-11);

                let orig_world_n = r_world
                    .rotate_vec3(DVec3::new(n_test.x / sx, n_test.y / sy, n_test.z / sz))
                    .normalize();
                let mesh_n = if factored.mirrored {
                    DVec3::new(-n_test.x, n_test.y, n_test.z)
                } else {
                    n_test
                };
                let gpu_world_n = factored
                    .rotation
                    .rotate_vec3(DVec3::new(
                        mesh_n.x / factored.scale[0],
                        mesh_n.y / factored.scale[1],
                        mesh_n.z / factored.scale[2],
                    ))
                    .normalize();
                assert_dvec3_approx(gpu_world_n, orig_world_n, 1e-11);
            }
        }

        assert!(factor_negative_scale(Quat::IDENTITY, [0.0, 1.0, 1.0]).is_none());
        assert!(factor_negative_scale(Quat::IDENTITY, [1.0, 1e-7, 1.0]).is_none());
        assert!(factor_negative_scale(Quat::IDENTITY, [1.0, 1.0, -5e-7]).is_none());
    }

    #[test]
    fn parent_reflection_composed_with_child_rotation_matches_matrix() {
        let a_parent = mat3_from_rot_scale(Quat::IDENTITY, [-1.0, 1.0, 1.0]);
        let r_child = Quat::from_axis_angle(DVec3::UNIT_Y, std::f64::consts::FRAC_PI_2);
        let a_child = mat3_from_rot_scale(r_child, [2.0, 3.0, 4.0]);
        let a_world = mat3_mul(&a_parent, &a_child);

        let decomp = decompose_world_affine(&a_world).unwrap();
        assert!(decomp.mirrored);
        assert!(!decomp.had_shear);

        let p = DVec3::new(1.5, -0.5, 2.25);
        let expected = mat3_mul_vec(&a_world, p);
        let mirrored_p = DVec3::new(-p.x, p.y, p.z);
        let actual = decomp.rotation.rotate_vec3(DVec3::new(
            mirrored_p.x * decomp.scale[0],
            mirrored_p.y * decomp.scale[1],
            mirrored_p.z * decomp.scale[2],
        ));
        assert_dvec3_approx(actual, expected, 1e-12);

        for q in [
            Quat::IDENTITY,
            Quat::new(1.0, 0.0, 0.0, 0.0),
            Quat::new(0.0, 1.0, 0.0, 0.0),
            Quat::new(0.0, 0.0, 1.0, 0.0),
            Quat::from_euler_deg(-45.0, 120.0, 179.0),
        ] {
            let m = q.to_mat3();
            let rt = mat3_to_quat(&m);
            assert_dvec3_approx(rt.rotate_vec3(p), q.rotate_vec3(p), 1e-12);
        }
    }

    #[test]
    fn mirrored_mesh_packing_flips_x_winding_and_handedness() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let positions: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 0.0, 1.0]];
        let normals: [[f32; 3]; 3] = [[1.0, 0.0, 0.0]; 3];
        let tangents: [[f32; 4]; 3] = [[0.0, 1.0, 0.0, 1.0]; 3];
        let uvs: [[f32; 2]; 3] = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let indices: [u16; 3] = [0, 1, 2];

        let mut bin = Vec::new();
        let off_p = bin.len();
        bin.extend_from_slice(cast_slice(&positions));
        let off_n = bin.len();
        bin.extend_from_slice(cast_slice(&normals));
        let off_t = bin.len();
        bin.extend_from_slice(cast_slice(&tangents));
        let off_u = bin.len();
        bin.extend_from_slice(cast_slice(&uvs));
        let off_i = bin.len();
        bin.extend_from_slice(cast_slice(&indices));
        fs::write(tmp.path().join("tri.bin"), &bin)?;

        let gltf_json = format!(
            r#"{{
            "asset": {{"version": "2.0"}},
            "scene": 0,
            "scenes": [{{"nodes": [0]}}],
            "nodes": [{{"mesh": 0}}],
            "meshes": [{{"name": "Tri", "primitives": [{{"attributes": {{"POSITION": 0, "NORMAL": 1, "TANGENT": 2, "TEXCOORD_0": 3}}, "indices": 4, "material": 0}}]}}],
            "materials": [{{"name": "Mat0"}}],
            "buffers": [{{"uri": "tri.bin", "byteLength": {}}}],
            "bufferViews": [
                {{"buffer": 0, "byteOffset": {off_p}, "byteLength": 36}},
                {{"buffer": 0, "byteOffset": {off_n}, "byteLength": 36}},
                {{"buffer": 0, "byteOffset": {off_t}, "byteLength": 48}},
                {{"buffer": 0, "byteOffset": {off_u}, "byteLength": 24}},
                {{"buffer": 0, "byteOffset": {off_i}, "byteLength": 6}}
            ],
            "accessors": [
                {{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"}},
                {{"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC3"}},
                {{"bufferView": 2, "componentType": 5126, "count": 3, "type": "VEC4"}},
                {{"bufferView": 3, "componentType": 5126, "count": 3, "type": "VEC2"}},
                {{"bufferView": 4, "componentType": 5123, "count": 3, "type": "SCALAR"}}
            ]
        }}"#,
            bin.len()
        );
        let parsed = parse_gltf_from_reader(gltf_json.as_bytes())?;
        let reader = BufferReader::open(tmp.path(), &parsed.buffers)?;
        let normal_pack = pack_single_mesh(
            &reader,
            &parsed.accessors,
            &parsed.buffer_views,
            &parsed.meshes[0],
            false,
            geometry::PackMeshHints::default(),
        )?;
        let mirror_pack = pack_single_mesh(
            &reader,
            &parsed.accessors,
            &parsed.buffer_views,
            &parsed.meshes[0],
            true,
            geometry::PackMeshHints::default(),
        )?;

        assert_eq!(normal_pack.indices, vec![0, 1, 2]);
        assert_eq!(mirror_pack.indices, vec![0, 2, 1]);
        assert_eq!(f32::from_bits(normal_pack.vertices[0][0]), 1.0);
        assert_eq!(f32::from_bits(mirror_pack.vertices[0][0]), -1.0);
        assert!(unpack_oct10(normal_pack.vertices[0][3])[0] > 0.99);
        assert!(unpack_oct10(mirror_pack.vertices[0][3])[0] < -0.99);
        assert_eq!((normal_pack.vertices[0][3] >> 20) & 1, 0);
        assert_eq!((mirror_pack.vertices[0][3] >> 20) & 1, 1);

        let diag = [0.57735026f32, -0.57735026, -0.57735026];
        let rt = unpack_oct10(pack_oct10(diag));
        let dot = diag[0] * rt[0] + diag[1] * rt[1] + diag[2] * rt[2];
        assert!(dot > 0.9999);
        Ok(())
    }

    #[test]
    fn vwcl_cell_and_mesh_pack_rollover_roundtrip() -> Result<()> {
        let tmp = tempfile::tempdir()?;
        let cell_path = tmp.path().join("t1_-5_3.cell");
        let instances = vec![
            WorldCellInstance {
                mesh_id: 7,
                short_id: 42,
                position: [12.5, 4.25, 99.0],
                scale: [2.0, 2.0, 2.0],
                rotation: [0.0, 0.70710677, 0.0, 0.70710677],
                center: [12.5, 14.25, 99.0],
                extent: [10.0, 10.0, 10.0],
            },
            WorldCellInstance {
                mesh_id: 12,
                short_id: 99,
                position: [1.0, 0.5, 2.0],
                scale: [1.0, 1.0, 1.0],
                rotation: [0.0, 0.0, 0.0, 1.0],
                center: [1.0, 1.5, 2.0],
                extent: [1.0, 1.0, 1.0],
            },
        ];
        let mesh_refs = vec![
            WorldCellMeshRef {
                mesh_id: 7,
                max_scale: 2.0,
                max_extent: 17.32,
                instance_count: 1,
            },
            WorldCellMeshRef {
                mesh_id: 12,
                max_scale: 1.0,
                max_extent: 1.73,
                instance_count: 1,
            },
        ];
        let hdr = WorldCellHeader {
            magic: VWCL_MAGIC,
            version: VWCL_VERSION,
            tier: 1,
            cx: -5,
            cz: 3,
            instance_count: instances.len() as u32,
            unique_mesh_count: mesh_refs.len() as u32,
            blend_instance_count: 0,
            origin_x: -1280.0,
            origin_y: 0.0,
            origin_z: 768.0,
            _pad: [0; 2],
        };
        let written = write_cell(&cell_path, &hdr, &instances, &mesh_refs)?;
        assert_eq!(written, 64 + 2 * 72 + 2 * 16);
        let (hdr2, inst2, refs2) = read_cell(&cell_path)?;
        assert_eq!(hdr, hdr2);
        assert_eq!(instances, inst2);
        assert_eq!(mesh_refs, refs2);

        // Verify MeshPackWriter rolls over cleanly when exceeding pack limit and preserves alignment.
        let mut pw = MeshPackWriter::new(tmp.path(), 256)?;
        let (p0, v0, i0) = pw.write_mesh(&[[1; 8]; 4], &[0, 1, 2])?; // 128 + 12 + 20 pad = 160B -> pack 0
        let (p1, v1, i1) = pw.write_mesh(&[[2; 8]; 4], &[0, 1, 2])?; // 160B -> exceeds 256B -> pack 1!
        assert_eq!((p0, v0, i0), (0, 0, 128));
        assert_eq!((p1, v1, i1), (1, 0, 128));
        let (packs, tv, ti, _) = pw.finish()?;
        assert_eq!(packs, vec!["mesh_packs/pack_0000.bin", "mesh_packs/pack_0001.bin"]);
        assert_eq!((tv, ti), (8, 6));
        Ok(())
    }

    #[test]
    fn texture_compaction_and_material_dedup_contract() -> Result<()> {
        let textures = vec![
            GltfTexture { source: Some(2) },
            GltfTexture { source: Some(4) },
            GltfTexture { source: Some(1) },
            GltfTexture { source: Some(4) },
        ];
        let materials = vec![
            GltfMaterial {
                pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                    base_color_texture: Some(GltfTextureInfo { index: 1, tex_coord: Some(0) }),
                    metallic_roughness_texture: Some(GltfTextureInfo { index: 2, tex_coord: Some(1) }),
                    ..Default::default()
                }),
                normal_texture: Some(GltfNormalTextureInfo { index: 0, tex_coord: Some(0), scale: Some(1.0) }),
                ..Default::default()
            },
            GltfMaterial {
                pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                    base_color_texture: Some(GltfTextureInfo { index: 0, tex_coord: Some(0) }),
                    ..Default::default()
                }),
                emissive_texture: Some(GltfTextureInfo { index: 3, tex_coord: Some(0) }),
                ..Default::default()
            },
            // Exact duplicate of material 0 -> must deduplicate!
            GltfMaterial {
                pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                    base_color_texture: Some(GltfTextureInfo { index: 3, tex_coord: Some(0) }),
                    metallic_roughness_texture: Some(GltfTextureInfo { index: 2, tex_coord: Some(1) }),
                    ..Default::default()
                }),
                normal_texture: Some(GltfNormalTextureInfo { index: 0, tex_coord: Some(0), scale: Some(1.0) }),
                ..Default::default()
            },
        ];

        let (pairs, lookup) = compact_textures_mode_a(&materials, &textures, 5)?;
        assert_eq!(pairs, vec![(1, 0), (2, 0), (2, 1), (4, 1)]);
        let (dedup, remap) = pack_materials_mode_a(&materials, &textures, &lookup)?;
        assert_eq!(dedup.len(), 2);
        assert_eq!(remap, vec![0, 1, 0]);
        assert_eq!(dedup[0].base_tex, 3);
        assert_eq!(dedup[0].mr_tex, 0);
        assert_eq!(dedup[0].normal_tex, 1);
        assert_eq!(dedup[0].occ_tex, NO_TEXTURE);
        assert_eq!(dedup[0].uv_sets, 1 << 2);
        assert_eq!(dedup[1].base_tex, 2);
        assert_eq!(dedup[1].emissive_tex, 3);

        // Verify -0.0 canonicalization in MaterialDeduper.
        let mut md = MaterialDeduper::default();
        let mut m_pos = Material::default();
        m_pos.base_color_factor = [0.0, 1.0, 0.0, 1.0];
        let mut m_neg = m_pos;
        m_neg.base_color_factor[0] = -0.0;
        assert_eq!(md.intern(m_pos), 0);
        assert_eq!(md.intern(m_neg), 0);
        assert_eq!(md.materials.len(), 1);

        // Verify Mode B lowercase forward-slash relative path normalization.
        let (rel, _) = resolve_tile_image_uri(
            Path::new(r"C:\world"),
            Path::new(r"C:\world\tiles"),
            "../Textures/ABC_123.PNG",
        )?;
        assert_eq!(rel, "textures/abc_123.png");
        Ok(())
    }

    #[test]
    fn proxy_collision_invisible_blend_and_detached_roof_filters() {
        // Sky/sun & collision proxies MUST be excluded; architectural columns/vis MUST stay!
        assert!(is_proxy_gltf_mesh(Some("SM_dome")));
        assert!(is_proxy_gltf_mesh(Some("SM_sphere")));
        assert!(is_proxy_gltf_mesh(Some("SM_sun")));
        assert!(is_proxy_gltf_mesh(Some("SM_FREEWAY_COL_02_38")));
        assert!(is_proxy_gltf_mesh(Some("SM_square_upper_collision_A")));
        assert!(!is_proxy_gltf_mesh(Some("SM_BLDG_Column_01")));
        assert!(!is_proxy_gltf_mesh(Some("SM_FREEWAY_VIS_846")));
        assert!(!is_proxy_gltf_mesh(Some("SM_BLDG_NYA_Wall_04_N1")));
        assert!(gltf_stream::is_proxy_node_name_bytes(b"GroundCollisionCube"));
        assert!(gltf_stream::is_proxy_node_name_bytes(b"TrafficCube_01"));
        assert!(gltf_stream::is_proxy_node_name_bytes(b"TrafficCube_02"));
        assert!(!gltf_stream::is_proxy_node_name_bytes(b"SM_BLDG_Wall_01"));

        // Proxy & invisible BLEND materials.
        let sky = GltfMaterial {
            name: Some("M_sky".into()),
            ..Default::default()
        };
        let tr = GltfMaterial {
            name: Some("Transparent_Road".into()),
            ..Default::default()
        };
        let invis_decal = GltfMaterial {
            name: Some("White_Line_00_inst".into()),
            alpha_mode: Some("BLEND".into()),
            pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                base_color_factor: Some([0.0, 0.0, 0.0, 0.0]),
                ..Default::default()
            }),
            ..Default::default()
        };
        let textured_glass = GltfMaterial {
            name: Some("M_Glass".into()),
            alpha_mode: Some("BLEND".into()),
            pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                base_color_factor: Some([0.0, 0.0, 0.0, 0.0]),
                base_color_texture: Some(GltfTextureInfo {
                    index: 0,
                    tex_coord: Some(0),
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        let opaque_black = GltfMaterial {
            name: Some("M_CarPaint".into()),
            alpha_mode: Some("OPAQUE".into()),
            pbr_metallic_roughness: Some(GltfPbrMetallicRoughness {
                base_color_factor: Some([0.0, 0.0, 0.0, 1.0]),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(materials::is_proxy_material(&sky));
        assert!(materials::is_proxy_material(&tr));
        assert!(materials::is_invisible_blend_material(&invis_decal));
        assert!(!materials::is_invisible_blend_material(&textured_glass));
        assert!(!materials::is_invisible_blend_material(&opaque_black));

        // Detached roof slabs, rooftop mechanical/penthouse/HVAC units, and floating upper-floor
        // modular walls (bottom > 22m) demote from Tier 0 -> Tier 1; bridges & grounded walls stay Tier 0.
        for name in [
            "SM_arbitrary_roof_820",
            "SM_roof_AC_LargeEnd_Left_A_N1",
            "BP_Roof_Mechanical_01",
            "Roof_HeroChase_A01",
            "SM_Building_Penthouse_A",
            "SM_HVAC_Unit_Large",
        ] {
            let tag = cells::classify_mesh_name(Some(name));
            assert_eq!(cells::classify_tier(40.0, 0.0, 15.0, 5.0, tag, true), 1);
        }
        let bridge_tag = cells::classify_mesh_name(Some("SM_FREEWAY_BRIDGE_1"));
        assert_eq!(cells::classify_tier(142.0, 30.0, 15.0, 5.0, bridge_tag, true), 0);
        // Floating upper-floor modular wall (bottom at y=120m) demotes to Tier 1; grounded stays Tier 0.
        assert_eq!(cells::classify_tier(18.0, 120.0, 15.0, 5.0, 0, true), 1);
        assert_eq!(cells::classify_tier(18.0, 0.5, 15.0, 5.0, 0, true), 0);
        assert_eq!(cells::classify_tier(6.5, 0.0, 15.0, 5.0, 0, true), 1);
        assert_eq!(cells::classify_tier(3.0, 0.0, 15.0, 5.0, 0, true), 2);
    }

    #[test]
    fn bc7_pixel0_decoder_and_fullmap_overlap_material_sanitization() -> Result<()> {
        // Real BC7 1x1 tail blocks captured from Big City & GTA6 cooked DDS files:
        // All-zero RGBA (T_Barricade_A_C.png)
        let blk_zero_rgba: [u8; 16] = [
            0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00,
        ];
        assert_eq!(materials::decode_bc7_pixel0(&blk_zero_rgba), Some([0, 0, 0, 0]));

        // All-zero RGB opaque (T_bgbuildingsa_D.jpg)
        let blk_zero_rgb: [u8; 16] = [
            0x10, 0x00, 0x00, 0x00, 0xc0, 0x0f, 0x00, 0x00, 0x00, 0x00, 0xf8, 0xff, 0xff, 0xff,
            0xff, 0xff,
        ];
        assert_eq!(materials::decode_bc7_pixel0(&blk_zero_rgb), Some([0, 0, 0, 255]));

        // 4x4 solid pure-white placeholder (6bf927dda1d1d067.png=[255,253,255,255] & d245a912b16fd4bd.png=[255,255,255,255])
        let blk_white_m5: [u8; 16] = [
            0x20, 0x7f, 0x80, 0x1f, 0xf0, 0x07, 0xfc, 0x03, 0xf8, 0xff, 0xff, 0xff, 0xfd, 0xff,
            0xff, 0xff,
        ];
        assert_eq!(
            materials::decode_bc7_pixel0(&blk_white_m5),
            Some([255, 253, 255, 255])
        );
        let blk_white_m4: [u8; 16] = [
            0x10, 0x1f, 0x7c, 0xf0, 0xc1, 0x0f, 0xf8, 0xff, 0xff, 0xff, 0xf9, 0xff, 0xff, 0xff,
            0xff, 0xff,
        ];
        assert_eq!(
            materials::decode_bc7_pixel0(&blk_white_m4),
            Some([255, 255, 255, 255])
        );

        // UE5 candela emissiveStrength compression: preserves <=1.5, tames 17.25 bank & 65504 neon.
        assert!((materials::normalize_ue5_emissive_strength(1.0) - 1.0).abs() < 1e-9);
        let bank_em = materials::normalize_ue5_emissive_strength(17.25);
        assert!(bank_em > 2.0 && bank_em < 3.0, "bank_em={bank_em}");
        let neon_em = materials::normalize_ue5_emissive_strength(65504.0);
        assert!(neon_em > 6.5 && neon_em < 9.0, "neon_em={neon_em}");

        // RAGE tile proxy/destruction mesh name filters (zero false positives on real props/buildings!).
        assert!(tiles::is_proxy_tile_mesh_name(Some("bk_04_crane_fallen")));
        assert!(tiles::is_proxy_tile_mesh_name(Some("des_bil_pent_balconies_large_02")));
        assert!(tiles::is_proxy_tile_mesh_name(Some("bk_04_pool_water_10_dirty")));
        assert!(tiles::is_proxy_tile_mesh_name(Some("bk_04_glass_solid_base_a_shad")));
        assert!(tiles::is_proxy_tile_mesh_name(Some("bk_01_carpark_gi_proxy")));
        assert!(tiles::is_proxy_tile_mesh_name(Some("light_spo")));
        assert!(tiles::is_proxy_tile_mesh_name(Some("vfx_dummy_01")));
        assert!(!tiles::is_proxy_tile_mesh_name(Some("bk_04_pool_water_10")));
        assert!(!tiles::is_proxy_tile_mesh_name(Some("light_int_furn_pendant_11a")));
        assert!(!tiles::is_proxy_tile_mesh_name(Some("bk_04_skygarage_crane_intact")));
        assert!(!tiles::is_proxy_tile_mesh_name(Some("mint_wall_art_01a")));

        // RAGE material filters: normal_only, solid-white 4x4 decal_blend_text, untextured non-water BLEND.
        let mut mat_norm_only = GltfMaterial::default();
        mat_norm_only.alpha_mode = Some("BLEND".into());
        mat_norm_only.extras = Some(gltf_stream::GltfMaterialExtras {
            shader_name: Some("standard_decal_normal_only_ground".into()),
        });
        assert!(materials::is_skipped_tile_material(
            &mat_norm_only,
            materials::TextureHealth::SolidWhite4x4
        ));

        let mut mat_text_4x4 = GltfMaterial::default();
        mat_text_4x4.alpha_mode = Some("BLEND".into());
        mat_text_4x4.pbr_metallic_roughness = Some(GltfPbrMetallicRoughness {
            base_color_texture: Some(GltfTextureInfo {
                index: 0,
                tex_coord: Some(0),
            }),
            ..Default::default()
        });
        mat_text_4x4.extras = Some(gltf_stream::GltfMaterialExtras {
            shader_name: Some("standard_decal_blend_text".into()),
        });
        assert!(materials::is_skipped_tile_material(
            &mat_text_4x4,
            materials::TextureHealth::SolidWhite4x4
        ));

        // Water without baseColorTexture MUST be kept!
        let mut mat_water = GltfMaterial::default();
        mat_water.alpha_mode = Some("BLEND".into());
        mat_water.extras = Some(gltf_stream::GltfMaterialExtras {
            shader_name: Some("water_micro_geom".into()),
        });
        assert!(!materials::is_skipped_tile_material(
            &mat_water,
            materials::TextureHealth::Normal
        ));

        // Selective doubleSided on RAGE opaque: solid building loses doubleSided, foliage/cutout keeps it.
        assert!(!materials::rage_shader_needs_double_sided("standard"));
        assert!(!materials::rage_shader_needs_double_sided("standard_2lyr_pxm_ground"));
        assert!(materials::rage_shader_needs_double_sided("standard_doublesided"));
        assert!(materials::rage_shader_needs_double_sided("trees_standard_wind"));
        assert!(materials::rage_shader_needs_double_sided("standard_glass_breakable"));

        // Exact-duplicate instance deduplication across both worlds.
        let inst = cells::ResolvedInstance {
            mesh_idx: 42,
            flags: 0,
            pos: [10.0, 2.0, -5.0],
            rot: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0, 1.0, 1.0],
        };
        let inst_dup = cells::ResolvedInstance {
            pos: [10.002, 2.001, -5.002],
            rot: [0.0, 0.0, 0.0, -1.0], // equivalent canonical quaternion!
            ..inst
        };
        let inst_other = cells::ResolvedInstance {
            pos: [15.0, 2.0, -5.0],
            ..inst
        };
        let (deduped, removed) = cells::deduplicate_exact_instances(&[inst, inst_dup, inst_other]);
        assert_eq!(removed, 1);
        assert_eq!(deduped.len(), 2);
        Ok(())
    }

    #[test]
    fn landmark4_clamps_sky_outliers_and_looks_down_at_skyline() {
        let mut col = cells::LandmarkCollector::new();
        // Populate downtown buildings (ground y=0.6, towers up to 220m) + an extreme 20km outlier.
        for x in 0..5 {
            for z in 0..5 {
                let cx = x as f64 * 64.0;
                let cz = z as f64 * 64.0;
                col.observe(
                    DVec3::new(cx, 0.3, cz),
                    DVec3::new(10.0, 0.3, 10.0),
                    cells::MESH_TAG_ROAD,
                );
                for _ in 0..12 {
                    col.observe(
                        DVec3::new(cx, 110.0, cz),
                        DVec3::new(12.0, 110.0, 12.0),
                        cells::MESH_TAG_BUILDING,
                    );
                }
            }
        }
        // Extreme sky outlier must be ignored.
        col.observe(
            DVec3::new(128.0, 10000.0, 128.0),
            DVec3::new(20000.0, 10000.0, 20000.0),
            0,
        );
        let lms = col.discover_landmarks();
        assert_eq!(lms.len(), 8);
        let l4 = &lms[3];
        assert_eq!(l4.name, "High Skyline Overview");
        assert!(
            l4.target[1] >= 25.0 && l4.target[1] <= 110.0,
            "Landmark 4 target.y must be clamped to realistic skyline height, got {}",
            l4.target[1]
        );
        assert!(
            l4.eye[1] > l4.target[1] + 50.0,
            "Landmark 4 must look downward at skyline: eye.y={} vs target.y={}",
            l4.eye[1],
            l4.target[1]
        );
    }
}
