//! End-to-end DX12 GPU integration tests for the unified open-world streaming renderer.
//! Exercises real DX12 command recording, async VB/IB CopyBufferRegion, lazy BC7 VT tails,
//! 18 km f64 origins, LRU mesh/material eviction, fence-deferred retirement, dynamic VSM
//! dirty-rect invalidation, CSM fallback, and Cluster LOD / VG Visibility Buffer with
//! fragmented arena slots under the DX12 Debug Layer.
#![cfg(windows)]

use anyhow::Result;
use bytemuck::{cast_slice, Pod, Zeroable};
use serde_json::json;
use std::fs;
use std::path::{Path, PathBuf};
use vectis_math::{Camera, DVec3};
use vectis_protocol::DiagnosticChannel as Channel;
use vectis_render::diagnostics::ExtraChannel;
use vectis_render::scene::{Material, MAT_FLAG_ALPHA_BLEND, MAT_FLAG_ALPHA_MASK, MAT_FLAG_DOUBLE_SIDED};
use vectis_rhi_dx12::city::{
    read_streaming_vt_tail, Renderer, StreamingCellInstance, StreamingCellMeshRef,
    StreamingCellPayload, StreamingMeshPayload, StreamingVtTailPayload, StreamingWorldConfig,
    View, MAX_INDEX_POOL_BYTES, MAX_VERTEX_POOL_BYTES,
};

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct WorldMeshRecord {
    pack_id: u32,
    vertex_count: u32,
    index_count: u32,
    binding_first: u32,
    binding_count: u32,
    flags: u32,
    vertex_byte_offset: u64,
    index_byte_offset: u64,
    local_min: [f32; 3],
    local_max: [f32; 3],
}
const _: () = assert!(std::mem::size_of::<WorldMeshRecord>() == 64);

fn pack_vertex(pos: [f32; 3], primitive: u32, rgba: u32) -> [u32; 8] {
    // Oct10 encoding for +Z normal (0, 0, 1) -> (512, 512), +X tangent.
    let normal_sign = 512u32 | (512u32 << 10);
    let tangent_seg = (1023u32 | (512u32 << 10)) | (primitive << 20);
    // f16 (0.5, 0.5) = 0x3800_3800
    let uv = 0x3800_3800u32;
    [
        pos[0].to_bits(),
        pos[1].to_bits(),
        pos[2].to_bits(),
        normal_sign,
        tangent_seg,
        uv,
        uv,
        rgba,
    ]
}

/// Build a unit-ish box mesh (8 verts, 12 triangles = 36 indices) with configurable half-extent.
fn box_mesh_data(half: f32, primitive: u32, rgba: u32) -> (Vec<[u32; 8]>, Vec<u32>) {
    let corners = [
        [-half, -half, -half],
        [half, -half, -half],
        [half, half, -half],
        [-half, half, -half],
        [-half, -half, half],
        [half, -half, half],
        [half, half, half],
        [-half, half, half],
    ];
    let verts = corners
        .into_iter()
        .map(|p| pack_vertex(p, primitive, rgba))
        .collect();
    let indices = vec![
        // -Z face (facing -Z)
        0, 2, 1, 0, 3, 2, // +Z face
        4, 5, 6, 4, 6, 7, // -X face
        0, 4, 7, 0, 7, 3, // +X face
        1, 2, 6, 1, 6, 5, // -Y face
        0, 1, 5, 0, 5, 4, // +Y face
        3, 7, 6, 3, 6, 2,
    ];
    (verts, indices)
}

fn bc7_payload_len(w: u32, h: u32) -> u64 {
    let mips = w.max(h).ilog2() + 1;
    (0..mips)
        .map(|i| {
            let bx = u64::from((w >> (i + 2)).max(1));
            let by = u64::from((h >> (i + 2)).max(1));
            bx * by * 16
        })
        .sum()
}

fn write_bc7_dds(path: &Path, w: u32, h: u32, srgb: bool) -> Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mips = w.max(h).ilog2() + 1;
    let payload_len = bc7_payload_len(w, h);
    let mut bytes = vec![0u8; 148 + payload_len as usize];
    bytes[..4].copy_from_slice(b"DDS ");
    bytes[84..88].copy_from_slice(b"DX10");
    let dxgi_fmt: u32 = if srgb { 99 } else { 98 };
    for (off, val) in [
        (4usize, 124u32),
        (12, h),
        (16, w),
        (28, mips),
        (76, 32),
        (80, 4),
        (128, dxgi_fmt),
        (132, 3),
        (140, 1),
    ] {
        bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
    // Fill every 16-byte BC7 block with valid Mode 6 solid white opaque endpoints.
    let solid_white_bc7: [u8; 16] = [
        0x40, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00,
    ];
    for block in bytes[148..].chunks_exact_mut(16) {
        block.copy_from_slice(&solid_white_bc7);
    }
    fs::write(path, &bytes)?;
    Ok(payload_len)
}

struct TestWorld {
    dir: tempfile::TempDir,
    meshes: Vec<(Vec<[u32; 8]>, Vec<u32>)>,
    vg_bin: Option<PathBuf>,
}

fn create_test_world(
    mesh_count: u32,
    with_textures: bool,
    with_vg: bool,
) -> Result<TestWorld> {
    let dir = tempfile::tempdir()?;
    let root = dir.path();
    fs::create_dir_all(root.join("mesh_packs"))?;

    let mut materials = Vec::new();
    let mut texture_rows = Vec::new();
    let texture_count = if with_textures { mesh_count } else { 0 };
    for i in 0..mesh_count {
        let base_tex = if with_textures {
            let rel = format!("bc7/srgb/t{i:05}.dds");
            let payload = write_bc7_dds(&root.join(&rel), 128, 128, true)?;
            texture_rows.push(json!([i, rel, 128, 128, 148, payload, 1]));
            i
        } else {
            u32::MAX
        };
        let is_blend = i == mesh_count.saturating_sub(1) && mesh_count >= 3;
        let is_mask = i == 1 && mesh_count >= 2 && !is_blend;
        let mut flags = MAT_FLAG_DOUBLE_SIDED;
        if is_blend {
            flags |= MAT_FLAG_ALPHA_BLEND;
        } else if is_mask {
            flags |= MAT_FLAG_ALPHA_MASK;
        }
        materials.push(Material {
            base_color_factor: [
                0.2 + 0.15 * ((i % 5) as f32),
                0.35 + 0.1 * ((i % 4) as f32),
                0.8 - 0.1 * ((i % 3) as f32),
                if is_blend { 0.5 } else { 1.0 },
            ],
            emissive_and_cutoff: [0.0, 0.0, 0.0, 0.5],
            pbr_params: [0.0, 0.7, 1.0, 1.0],
            base_tex,
            base_smp: 0,
            mr_tex: u32::MAX,
            mr_smp: 0,
            normal_tex: u32::MAX,
            normal_smp: 0,
            occ_tex: u32::MAX,
            occ_smp: 0,
            emissive_tex: u32::MAX,
            emissive_smp: 0,
            uv_sets: 0,
            flags,
        });
    }

    let mut pack_bytes: Vec<u8> = Vec::new();
    let mut world_meshes: Vec<WorldMeshRecord> = Vec::new();
    let mut bindings: Vec<u32> = Vec::new();
    let mut raw_meshes = Vec::new();
    let mut total_vertices = 0u64;
    let mut total_indices = 0u64;

    for i in 0..mesh_count {
        let half = 2.0 + 0.25 * (i as f32);
        let (verts, idxs) = box_mesh_data(half, 0, 0xffff_ffff);
        let v_off = pack_bytes.len() as u64;
        pack_bytes.extend_from_slice(cast_slice(&verts));
        let i_off = pack_bytes.len() as u64;
        pack_bytes.extend_from_slice(cast_slice(&idxs));
        let bind_first = bindings.len() as u32;
        bindings.push(i);
        world_meshes.push(WorldMeshRecord {
            pack_id: 0,
            vertex_count: verts.len() as u32,
            index_count: idxs.len() as u32,
            binding_first: bind_first,
            binding_count: 1,
            flags: 0,
            vertex_byte_offset: v_off,
            index_byte_offset: i_off,
            local_min: [-half; 3],
            local_max: [half; 3],
        });
        total_vertices += verts.len() as u64;
        total_indices += idxs.len() as u64;
        raw_meshes.push((verts, idxs));
    }

    fs::write(root.join("mesh_packs/pack_0000.bin"), &pack_bytes)?;
    fs::write(root.join("meshes.bin"), cast_slice(&world_meshes))?;
    fs::write(root.join("materials.bin"), cast_slice(&materials))?;
    fs::write(root.join("bindings.bin"), cast_slice(&bindings))?;
    if with_textures {
        fs::write(
            root.join("textures.json"),
            serde_json::to_vec(&texture_rows)?,
        )?;
    }
    let world_json = json!({
        "format": "vectis-open-world",
        "version": 1,
        "source": "unit-test",
        "cell_size_m": 256.0,
        "macro_cell_size_m": 1024.0,
        "mesh_count": mesh_count,
        "material_count": materials.len(),
        "binding_count": bindings.len(),
        "texture_count": texture_count,
        "total_vertices": total_vertices,
        "total_indices": total_indices,
        "total_instances": 0,
        "total_triangles": 0,
        "tier_counts": [0, 0, 0],
        "world_min": [-20000.0, -100.0, -20000.0],
        "world_max": [20000.0, 500.0, 20000.0],
        "mesh_packs": ["mesh_packs/pack_0000.bin"],
        "default_spawn": { "name": "Origin", "eye": [0.0, 4.5, -15.0], "target": [0.0, 2.0, 0.0], "fov": 60.0 },
        "landmarks": [],
        "cells": []
    });
    fs::write(root.join("world.json"), serde_json::to_vec_pretty(&world_json)?)?;

    let vg_bin = if with_vg {
        let lod_dir = root.join("cluster_lod");
        fs::create_dir_all(&lod_dir)?;
        let vg_path = lod_dir.join("cluster-lod.vg-bin");
        // Dense directory: 2 words per binding, then per-mesh [node_ptr=0, cluster_offset, cluster_record].
        let mut words = vec![0u32; bindings.len() * 2];
        let mut vg_meshes = Vec::new();
        for (i, ((verts, idxs), wm)) in raw_meshes.iter().zip(&world_meshes).enumerate() {
            let key = wm.binding_first as usize;
            words.push(0u32); // node_ptr = 0 (flat root)
            let first = words.len() as u32;
            words[key * 2] = first;
            words[key * 2 + 1] = 1; // 1 root cluster
            let record_offset = first + 1;
            words.push(record_offset);
            // Cluster record: [lo.x, lo.y, lo.z, nv, hi.x, hi.y, hi.z, nt, vert_ids..., tris...]
            let nv = verts.len() as u32;
            let nt = (idxs.len() / 3) as u32;
            words.extend([
                wm.local_min[0].to_bits(),
                wm.local_min[1].to_bits(),
                wm.local_min[2].to_bits(),
                nv,
                wm.local_max[0].to_bits(),
                wm.local_max[1].to_bits(),
                wm.local_max[2].to_bits(),
                nt,
            ]);
            words.extend(0..nv);
            for tri in idxs.chunks_exact(3) {
                words.push(u32::from_le_bytes([
                    tri[0] as u8,
                    tri[1] as u8,
                    tri[2] as u8,
                    0,
                ]));
            }
            let r = (wm.local_max[0] - wm.local_min[0]) * 0.87;
            vg_meshes.push(json!({
                "key": i,
                "roots": 1,
                "first_page": 0,
                "sphere_radius": r,
                "pages": []
            }));
        }
        fs::write(&vg_path, cast_slice(&words))?;
        fs::write(vg_path.with_extension("vg-pages"), &[])?;
        fs::write(
            vg_path.with_extension("vg-json"),
            serde_json::to_vec(&json!({ "meshes": vg_meshes }))?,
        )?;
        Some(vg_path)
    } else {
        None
    };

    Ok(TestWorld {
        dir,
        meshes: raw_meshes,
        vg_bin,
    })
}

fn make_cell(
    cell_id: u32,
    tier: u32,
    origin: DVec3,
    mesh_ids: &[u32],
    short_id_base: u32,
    world: Option<&TestWorld>,
) -> StreamingCellPayload {
    let mut instances = Vec::with_capacity(mesh_ids.len());
    let mut unique_refs = std::collections::BTreeMap::<u32, u32>::new();
    let mut bmin = DVec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
    let mut bmax = DVec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (idx, &mesh_id) in mesh_ids.iter().enumerate() {
        let local_pos = [(idx as f32 - 0.5) * 6.0, 2.5, 0.0];
        let extent = [3.0, 3.0, 3.0];
        instances.push(StreamingCellInstance {
            mesh_id,
            short_id: short_id_base + idx as u32,
            position: local_pos,
            scale: [1.0, 1.0, 1.0],
            rotation: [0.0, 0.0, 0.0, 1.0],
            center: local_pos,
            extent,
        });
        *unique_refs.entry(mesh_id).or_insert(0) += 1;
        for k in 0..3 {
            let w_c = origin.to_array()[k] + f64::from(local_pos[k]);
            let lo = w_c - f64::from(extent[k]);
            let hi = w_c + f64::from(extent[k]);
            match k {
                0 => {
                    bmin.x = bmin.x.min(lo);
                    bmax.x = bmax.x.max(hi);
                }
                1 => {
                    bmin.y = bmin.y.min(lo);
                    bmax.y = bmax.y.max(hi);
                }
                _ => {
                    bmin.z = bmin.z.min(lo);
                    bmax.z = bmax.z.max(hi);
                }
            }
        }
    }
    let mesh_refs = unique_refs
        .iter()
        .map(|(&mesh_id, &count)| StreamingCellMeshRef {
            mesh_id,
            max_scale: 1.0,
            max_extent: 3.0,
            instance_count: count,
        })
        .collect();
    let meshes = if let Some(w) = world {
        unique_refs
            .keys()
            .map(|&mesh_id| {
                let (verts, idxs) = &w.meshes[mesh_id as usize];
                StreamingMeshPayload {
                    mesh_id,
                    vertices: verts.clone(),
                    indices: idxs.clone(),
                }
            })
            .collect()
    } else {
        Vec::new()
    };
    StreamingCellPayload {
        cell_id,
        tier,
        cx: (origin.x / 256.0) as i32,
        cz: (origin.z / 256.0) as i32,
        origin,
        bounds_min: bmin,
        bounds_max: bmax,
        instances,
        mesh_refs,
        meshes,
        vt_tails: Vec::new(),
    }
}

fn non_background_entity_pixels(frame: &vectis_rhi_dx12::city::FrameResult) -> usize {
    frame
        .ids()
        .unwrap()
        .into_iter()
        .filter(|&id| id != 0)
        .count()
}

#[test]
fn streaming_world_18km_mount_render_capture_and_lazy_vt_zero_debug_errors() -> Result<()> {
    let world = create_test_world(3, true, false)?;
    let config = StreamingWorldConfig {
        budget_bytes: 512 << 20,
        max_active_instances: 1024,
        max_resident_cells: 16,
        vertex_pool_bytes: 1 << 20,
        index_pool_bytes: 1 << 20,
        max_active_materials: 64,
        max_active_bindings: 256,
        debug: true,
    };
    let mut r = Renderer::open_streaming_world(world.dir.path(), config, None)?;
    assert!(!r.is_streaming_mesh_resident(0));
    // Worlds with <= 16,384 textures eagerly preload all BC7 VT mip tails at startup.
    assert_eq!(r.streaming_world_stats().resident_vt_tails, 3);
    assert!(r.is_vt_tail_resident(0));
    assert!(r.is_vt_tail_resident(1));
    assert!(r.is_vt_tail_resident(2));
    assert!(r.missing_vt_textures_for_meshes(&[0, 1, 2]).is_empty());

    // Mount a cell 18 km from origin (opaque + mask + blend meshes).
    let far_origin = DVec3::new(16_384.0, 0.0, -12_288.0);
    let mounted = r.mount_streaming_cell(make_cell(10, 1, far_origin, &[0, 1, 2], 100, Some(&world)))?;
    assert!(mounted);
    assert!(r.is_streaming_mesh_resident(0));
    assert!(r.is_streaming_mesh_resident(1));
    assert!(r.is_streaming_mesh_resident(2));
    let stats = r.streaming_world_stats();
    assert_eq!(stats.resident_cells, 1);
    assert_eq!(stats.tier_cells, [0, 1, 0]);
    assert_eq!(stats.active_instances, 3);
    assert_eq!(stats.active_blend_instances, 1);
    assert_eq!(stats.resident_meshes, 3);
    assert_eq!(stats.resident_vt_tails, 3);
    r.flush_streaming_world_updates()?;

    // Capture at 18 km looking directly at the cell, with shadows (VSM) and Hi-Z enabled.
    let cam = Camera::look_at(
        far_origin + DVec3::new(0.0, 4.0, -18.0),
        far_origin + DVec3::new(0.0, 2.5, 0.0),
        60.0,
        1.0,
    );
    let mut view = View::new(256, 256, cam);
    view.channels = [Channel::Rgb, Channel::EntityId].into();
    view.shadows = true;
    view.hi_z = true;
    view.virtual_shadows = true;
    let frame = r.capture(&view)?;
    frame.verify()?;
    assert!(
        non_background_entity_pixels(&frame) > 500,
        "expected visible rendered geometry at 18 km cell origin"
    );
    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn streaming_world_tight_pool_lru_eviction_and_fence_retirement() -> Result<()> {
    // 6 distinct meshes (8 verts each = 48 verts total); cap VB pool to 24 verts (3 meshes max)
    // and max_resident_cells to 2 so mounting/unmounting exercises chunk-slot recycling,
    // LRU mesh & material eviction, fence-deferred retirement, and zero VRAM leaks.
    let world = create_test_world(6, false, false)?;
    let config = StreamingWorldConfig {
        budget_bytes: 256 << 20,
        max_active_instances: 64,
        max_resident_cells: 2,
        vertex_pool_bytes: 24 * 32, // fits exactly 3 meshes (24 vertices)
        index_pool_bytes: 108 * 4,  // fits exactly 3 meshes (108 indices)
        max_active_materials: 3,    // fits exactly 3 materials
        max_active_bindings: 3,
        debug: true,
    };
    let mut r = Renderer::open_streaming_world(world.dir.path(), config, None)?;
    let cam = Camera::look_at(DVec3::new(0.0, 4.0, -20.0), DVec3::new(0.0, 2.5, 0.0), 60.0, 1.0);
    let mut view = View::new(128, 128, cam);
    view.capture = false;
    view.shadows = true;

    // Mount cells 0 (mesh 0) and 1 (meshes 1, 2): fills all 2 cell slots & all 3 mesh/material slots.
    assert!(r.mount_streaming_cell(make_cell(0, 2, DVec3::ZERO, &[0], 1, Some(&world)))?);
    assert!(r.mount_streaming_cell(make_cell(1, 2, DVec3::new(12.0, 0.0, 0.0), &[1, 2], 10, Some(&world)))?);
    r.flush_streaming_world_updates()?;

    // Cell 2 must cleanly return Ok(false) because max_resident_cells == 2 is full.
    assert!(!r.mount_streaming_cell(make_cell(2, 2, DVec3::new(24.0, 0.0, 0.0), &[3], 20, Some(&world)))?);

    // Hold a live GPU frame in flight while unmounting cell 0!
    let gate = r.hold()?;
    let held_fence = r.submit(1, &view)?;
    assert!(r.unmount_streaming_cell(0)?);
    assert_eq!(r.streaming_world_stats().cached_unreferenced_meshes, 1);
    assert!(r.memory().pending > 0, "retired chunk/instance slots must wait for held fence");
    // While frame 1 is still held, cell 0's chunk slot is NOT reclaimed yet -> mounting cell 2 returns Ok(false)!
    assert!(!r.mount_streaming_cell(make_cell(2, 2, DVec3::new(24.0, 0.0, 0.0), &[3], 20, Some(&world)))?);
    assert!(r.completed() < held_fence);

    // Release hold and drain GPU -> fence completes -> chunk slot reclaimed, mesh 0 cached with completed fence!
    gate.release()?;
    r.drain()?;
    let baseline_bytes = r.memory().bytes;

    // Now mounting cell 2 (mesh 3) MUST auto-evict cached unreferenced mesh 0 & material 0 in LRU order and succeed!
    assert!(r.mount_streaming_cell(make_cell(2, 2, DVec3::new(24.0, 0.0, 0.0), &[3], 20, Some(&world)))?);
    assert!(!r.is_streaming_mesh_resident(0), "mesh 0 should have been LRU-evicted");
    assert!(r.is_streaming_mesh_resident(3), "mesh 3 should now be resident");
    assert!(r.streaming_world_stats().mesh_evictions_total >= 1);
    r.flush_streaming_world_updates()?;

    // Run 12 load/evict churn cycles across meshes 0..6 (even without pre-supplied mesh payloads,
    // exercising the race-free mesh_packs fallback reader too!) and verify stable VRAM + 0 debug errors.
    let mut current_id = 2u32;
    for cycle in 0..12u32 {
        r.submit(u64::from(cycle) + 2, &view)?;
        r.drain()?;
        assert!(r.unmount_streaming_cell(current_id)?);
        let next_id = current_id + 1;
        let mesh_id = (cycle + 4) % 6;
        // Pass None for world on odd cycles to test fallback pack read.
        let payload = make_cell(
            next_id,
            2,
            DVec3::new(f64::from(cycle) * 2.0, 0.0, 0.0),
            &[mesh_id],
            100 + cycle * 10,
            if cycle % 2 == 0 { Some(&world) } else { None },
        );
        assert!(r.mount_streaming_cell(payload)?);
        r.flush_streaming_world_updates()?;
        current_id = next_id;
    }
    r.submit(20, &view)?;
    r.drain()?;

    let final_bytes = r.memory().bytes;
    assert_eq!(
        final_bytes, baseline_bytes,
        "VRAM bytes must stay constant across load/evict churn (baseline={baseline_bytes}, final={final_bytes})"
    );
    assert_eq!(r.memory().pending, 0);
    assert_eq!(r.memory().uploading, 0);
    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn streaming_world_vsm_dirty_rect_invalidation_and_csm_fallback() -> Result<()> {
    let world = create_test_world(2, false, false)?;
    let config = StreamingWorldConfig {
        budget_bytes: 256 << 20,
        max_active_instances: 256,
        max_resident_cells: 16,
        vertex_pool_bytes: 1 << 20,
        index_pool_bytes: 1 << 20,
        max_active_materials: 16,
        max_active_bindings: 64,
        debug: true,
    };
    let mut r = Renderer::open_streaming_world(world.dir.path(), config, None)?;
    let origin = DVec3::new(8_192.0, 0.0, -4_096.0);
    assert!(r.mount_streaming_cell(make_cell(0, 1, origin, &[0], 1, Some(&world)))?);
    r.flush_streaming_world_updates()?;

    let cam = Camera::look_at(
        origin + DVec3::new(0.0, 8.0, -25.0),
        origin + DVec3::new(0.0, 2.0, 0.0),
        60.0,
        1.0,
    );
    let mut view = View::new(128, 128, cam);
    view.capture = false;
    view.shadows = true;
    view.virtual_shadows = true;

    // Frame 1: cold VSM populates cache.
    r.submit(1, &view)?;
    let cold = r.drain()?.pop().unwrap();
    let cold_vsm = cold.telemetry.vsm.expect("VSM telemetry missing");
    assert!(cold_vsm.updated > 0 && cold_vsm.resident > 0);

    // Frame 2: steady camera -> warm VSM does 0 page updates.
    r.submit(2, &view)?;
    let warm = r.drain()?.pop().unwrap();
    assert_eq!(warm.telemetry.vsm.unwrap().updated, 0);

    // Mount a distant cell 15 km away -> MUST NOT invalidate any resident VSM pages around camera!
    assert!(r.mount_streaming_cell(make_cell(
        1,
        0,
        origin + DVec3::new(15_000.0, 0.0, 0.0),
        &[1],
        10,
        Some(&world)
    ))?);
    r.flush_streaming_world_updates()?;
    assert_eq!(r.streaming_world_stats().vsm_invalidations, 0);

    // Mount a nearby cell right in front of the camera -> MUST invalidate overlapping pages only!
    assert!(r.mount_streaming_cell(make_cell(
        2,
        2,
        origin + DVec3::new(4.0, 0.0, 4.0),
        &[1],
        20,
        Some(&world)
    ))?);
    r.flush_streaming_world_updates()?;
    let inv_after_mount = r.streaming_world_stats().vsm_invalidations;
    assert!(
        inv_after_mount > 0,
        "nearby cell mount must invalidate overlapping VSM pages"
    );
    r.submit(3, &view)?;
    let after_mount = r.drain()?.pop().unwrap();
    let vsm3 = after_mount.telemetry.vsm.unwrap();
    assert!(vsm3.updated > 0 && vsm3.updated < cold_vsm.resident);

    // Verify CSM fallback (virtual_shadows = false) renders cleanly with zero DX12 errors.
    view.virtual_shadows = false;
    r.submit(4, &view)?;
    let csm = r.drain()?.pop().unwrap();
    assert!(csm.telemetry.vsm.is_none());

    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn streaming_world_vg_cluster_lod_visbuffer_fragmented_slots_zero_debug_errors() -> Result<()> {
    let world = create_test_world(3, true, true)?;
    let config = StreamingWorldConfig {
        budget_bytes: 512 << 20,
        max_active_instances: 1024,
        max_resident_cells: 16,
        vertex_pool_bytes: 1 << 20,
        index_pool_bytes: 1 << 20,
        max_active_materials: 64,
        max_active_bindings: 256,
        debug: true,
    };
    let mut r = Renderer::open_streaming_world(
        world.dir.path(),
        config,
        world.vg_bin.as_deref(),
    )?;
    // When Cluster LOD / VG fits the pool, meshes are preloaded and pinned.
    if r.adapter()
        .capabilities
        .as_ref()
        .is_some_and(|c| c.supports_mesh_shaders)
    {
        assert!(r.is_streaming_mesh_resident(0));
        assert!(r.is_streaming_mesh_resident(1));
        assert!(r.is_streaming_mesh_resident(2));
    }

    // Mount cell 0 (slots 0..3) and cell 1 (slots 3..4), then UNMOUNT cell 0 so
    // cell 1's single surviving instance sits at GPU arena slot 3 while active_instances == 1!
    // This directly validates shaders/visibility.hlsli with fragmented streaming slots!
    let origin = DVec3::new(4_096.0, 0.0, 2_048.0);
    assert!(r.mount_streaming_cell(make_cell(0, 1, origin + DVec3::new(100.0, 0.0, 0.0), &[0, 1, 0], 1, None))?);
    assert!(r.mount_streaming_cell(make_cell(1, 1, origin, &[0], 50, None))?);
    r.flush_streaming_world_updates()?;

    assert!(r.unmount_streaming_cell(0)?);
    r.flush_streaming_world_updates()?;
    assert_eq!(r.streaming_world_stats().active_instances, 1);

    let cam = Camera::look_at(
        origin + DVec3::new(-3.0, 3.0, -14.0),
        origin + DVec3::new(-3.0, 2.5, 0.0),
        60.0,
        1.0,
    );
    // Single RGB channel + Hi-Z + Mesh Shaders + VG activates the hardware Visibility Buffer!
    let mut view = View::new(128, 128, cam);
    view.channels = [Channel::Rgb].into();
    view.mesh_shaders = true;
    view.virtual_geometry = true;
    view.hi_z = true;
    view.shadows = true;
    view.virtual_shadows = true;
    view.environment = false; // Solid clear background (16, 24, 40) so box pixels stand out cleanly.
    let frame = r.capture(&view)?;
    frame.verify()?;
    if r.adapter()
        .capabilities
        .as_ref()
        .is_some_and(|c| c.supports_mesh_shaders)
    {
        let mesh = frame.telemetry.mesh.as_ref().expect("mesh telemetry missing");
        assert!(
            mesh.visibility_buffer,
            "expected hardware visibility buffer active for packed streaming VG view"
        );
        assert!(!mesh.micro_raster, "packed_micro must stay disabled for streaming worlds");
    }
    let rgb = &frame.data[&Channel::Rgb];
    let lit_pixels = rgb
        .chunks_exact(4)
        .filter(|px| px[0] != 16 || px[1] != 24 || px[2] != 40)
        .count();
    assert!(
        lit_pixels > 200,
        "Visibility buffer dropped fragmented arena slot (lit_pixels={lit_pixels})"
    );

    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn streaming_world_wave2_preupload_offthread_vt_tails_and_zero_active_ring_churn() -> Result<()> {
    struct EnvGuard {
        key: &'static str,
        prev: Option<std::ffi::OsString>,
    }
    impl EnvGuard {
        fn set(key: &'static str, val: &str) -> Self {
            let prev = std::env::var_os(key);
            unsafe {
                std::env::set_var(key, val);
            }
            Self { key, prev }
        }
    }
    impl Drop for EnvGuard {
        fn drop(&mut self) {
            unsafe {
                match &self.prev {
                    Some(v) => std::env::set_var(self.key, v),
                    None => std::env::remove_var(self.key),
                }
            }
        }
    }

    // Force lazy VT mode (simulating GTA6's 71,407 > 16,384 textures) to test
    // off-thread VT tail pre-reads + batched staging + incremental preupload_streaming_meshes.
    let _lazy_guard = EnvGuard::set("VECTIS_STREAMING_EAGER_VT_MAX", "0");
    let world = create_test_world(4, true, false)?;
    let config = StreamingWorldConfig {
        budget_bytes: 512 << 20,
        max_active_instances: 1024,
        max_resident_cells: 16,
        vertex_pool_bytes: 1 << 20,
        index_pool_bytes: 1 << 20,
        max_active_materials: 64,
        max_active_bindings: 256,
        debug: true,
    };
    let mut r = Renderer::open_streaming_world(world.dir.path(), config, None)?;
    assert_eq!(r.streaming_world_stats().resident_vt_tails, 0);
    assert!(!r.is_vt_tail_resident(0));
    assert_eq!(r.missing_vt_textures_for_meshes(&[2, 0, 2, 1]), vec![0, 1, 2]);

    // Helper to read off-thread BC7 VT tail payloads using the exported stateless helper.
    let read_tails = |ids: &[u32]| -> Result<Vec<StreamingVtTailPayload>> {
        ids.iter()
            .map(|&tex_id| {
                let path = world.dir.path().join(format!("bc7/srgb/t{tex_id:05}.dds"));
                let tail_bytes = read_streaming_vt_tail(&path, 128, 128, true, 148)?;
                Ok(StreamingVtTailPayload { tex_id, tail_bytes })
            })
            .collect()
    };

    // Drip-feed meshes [0, 1] + tails [0, 1] via preupload_streaming_meshes (batch 1).
    let batch1_meshes: Vec<StreamingMeshPayload> = [0u32, 1]
        .into_iter()
        .map(|mesh_id| StreamingMeshPayload {
            mesh_id,
            vertices: world.meshes[mesh_id as usize].0.clone(),
            indices: world.meshes[mesh_id as usize].1.clone(),
        })
        .collect();
    let uploaded1 = r.preupload_streaming_meshes(batch1_meshes, read_tails(&[0, 1])?)?;
    assert_eq!(uploaded1, 2);
    assert!(r.is_streaming_mesh_resident(0));
    assert!(r.is_streaming_mesh_resident(1));
    assert!(r.is_vt_tail_resident(0));
    assert!(r.is_vt_tail_resident(1));
    assert!(!r.is_vt_tail_resident(2));
    assert_eq!(r.missing_vt_textures_for_meshes(&[0, 1, 2]), vec![2]);
    assert_eq!(r.streaming_world_stats().cached_unreferenced_meshes, 2);

    // Batch 2: drip-feed mesh [2] + tail [2] (and pass already-resident mesh [0] to verify dedup).
    let batch2_meshes: Vec<StreamingMeshPayload> = [0u32, 2]
        .into_iter()
        .map(|mesh_id| StreamingMeshPayload {
            mesh_id,
            vertices: world.meshes[mesh_id as usize].0.clone(),
            indices: world.meshes[mesh_id as usize].1.clone(),
        })
        .collect();
    let uploaded2 = r.preupload_streaming_meshes(batch2_meshes, read_tails(&[2])?)?;
    assert_eq!(uploaded2, 2);
    assert!(r.is_streaming_mesh_resident(2));
    assert!(r.is_vt_tail_resident(2));
    assert!(r.missing_vt_textures_for_meshes(&[0, 1, 2]).is_empty());
    assert_eq!(r.streaming_world_stats().mesh_uploads_total, 3);

    // Submit a frame so the preuploaded async copies + batched VT tail upload execute on GPU.
    let cam = Camera::look_at(
        DVec3::new(0.0, 4.0, -20.0),
        DVec3::new(0.0, 2.5, 0.0),
        60.0,
        1.0,
    );
    let mut view = View::new(128, 128, cam);
    view.capture = false;
    view.shadows = true;
    r.submit(1, &view)?;
    r.drain()?;

    // Mount cell referencing pre-uploaded meshes [0, 1, 2] with empty meshes/vt_tails:
    // ZERO additional mesh or VT tail uploads must occur!
    assert!(r.mount_streaming_cell(make_cell(100, 1, DVec3::ZERO, &[0, 1, 2], 1, None))?);
    assert_eq!(r.streaming_world_stats().mesh_uploads_total, 3);
    assert_eq!(r.streaming_world_stats().cached_unreferenced_meshes, 0);
    r.flush_streaming_world_updates()?;
    r.submit(2, &view)?;
    r.drain()?;

    // Verify persistent 4-slot mapped active_slots ring produces ZERO staging allocations
    // across 20 mount/unmount flushes of already-resident meshes.
    let steady_bytes = r.memory().bytes;
    assert_eq!(r.memory().uploading, 0);
    for i in 0..20u32 {
        let id = 200 + i;
        assert!(r.mount_streaming_cell(make_cell(
            id,
            1,
            DVec3::new(f64::from(i) * 4.0, 0.0, 10.0),
            &[0],
            500 + i,
            None
        ))?);
        r.flush_streaming_world_updates()?;
        assert_eq!(
            r.memory().uploading,
            0,
            "flush {i} allocated transient active_slots staging buffer"
        );
        assert_eq!(
            r.memory().bytes,
            steady_bytes,
            "flush {i} changed steady VRAM bytes"
        );
        r.submit(10 + u64::from(i), &view)?;
        r.drain()?;
        assert!(r.unmount_streaming_cell(id)?);
        r.flush_streaming_world_updates()?;
        assert_eq!(r.memory().uploading, 0);
    }

    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn streaming_world_wave2_vsm_interactive_budget_and_tier2_skip() -> Result<()> {
    let world = create_test_world(2, false, false)?;
    let config = StreamingWorldConfig {
        budget_bytes: 256 << 20,
        max_active_instances: 256,
        max_resident_cells: 16,
        vertex_pool_bytes: 1 << 20,
        index_pool_bytes: 1 << 20,
        max_active_materials: 16,
        max_active_bindings: 64,
        debug: true,
    };
    let mut r = Renderer::open_streaming_world(world.dir.path(), config, None)?;
    let origin = DVec3::new(4_096.0, 0.0, -4_096.0);
    assert!(r.mount_streaming_cell(make_cell(0, 1, origin, &[0], 1, Some(&world)))?);
    r.flush_streaming_world_updates()?;

    let cam = Camera::look_at(
        origin + DVec3::new(0.0, 12.0, -40.0),
        origin + DVec3::new(0.0, 2.0, 20.0),
        60.0,
        1.0,
    );
    let mut view = View::new(128, 128, cam);
    view.capture = false;
    view.shadows = true;
    view.virtual_shadows = true;

    // Cold VSM frame populates cache without budget cap.
    r.submit(1, &view)?;
    let cold = r.drain()?.pop().unwrap().telemetry.vsm.unwrap();
    assert!(cold.updated > 20 && cold.resident > 20);

    // Mount a Tier 2 micro-prop cell 200 m ahead (outside L0 ±24 m & L1 ±96 m, inside L2 ±384 m):
    // Tier 2 MUST skip outer cascades L2-L3, producing 0 invalidations!
    let inv_before_t2 = r.streaming_world_stats().vsm_invalidations;
    assert!(r.mount_streaming_cell(make_cell(
        1,
        2,
        origin + DVec3::new(0.0, 0.0, 200.0),
        &[1],
        10,
        Some(&world)
    ))?);
    r.flush_streaming_world_updates()?;
    assert_eq!(
        r.streaming_world_stats().vsm_invalidations,
        inv_before_t2,
        "Tier 2 cell outside L0/L1 must not invalidate outer cascades L2/L3"
    );

    // Mount a huge Tier 0 cell covering the entire camera neighborhood (> 20 pages invalidated).
    let mut huge = make_cell(2, 0, origin, &[1], 20, Some(&world));
    huge.bounds_min = origin + DVec3::new(-300.0, -10.0, -300.0);
    huge.bounds_max = origin + DVec3::new(300.0, 60.0, 300.0);
    assert!(r.mount_streaming_cell(huge)?);
    r.flush_streaming_world_updates()?;
    assert!(r.streaming_world_stats().vsm_invalidations > 20);

    // Warm interactive frame caps VSM updates to <= 20 pages/frame!
    r.submit(2, &view)?;
    let warm_budgeted = r.drain()?.pop().unwrap().telemetry.vsm.unwrap();
    assert!(
        warm_budgeted.updated > 0 && warm_budgeted.updated <= 20,
        "expected interactive VSM budget <= 20, got {}",
        warm_budgeted.updated
    );

    // Capture mode with explicit `vsm_page_budget = Some(20)` (flythrough keyframes) MUST stay capped!
    let mut budgeted_cap = view.clone();
    budgeted_cap.capture = true;
    budgeted_cap.vsm_page_budget = Some(20);
    // Wipe EVERY resident VSM page via a huge world-spanning Tier 0 mount to verify `cold_started`
    // prevents resetting to unlimited mid-flight even when all cached pages are invalidated!
    let mut giant = make_cell(3, 0, origin, &[1], 30, Some(&world));
    giant.bounds_min = origin + DVec3::new(-10_000.0, -100.0, -10_000.0);
    giant.bounds_max = origin + DVec3::new(10_000.0, 500.0, 10_000.0);
    assert!(r.mount_streaming_cell(giant)?);
    r.flush_streaming_world_updates()?;
    r.submit(3, &view)?;
    let post_wipe_interactive = r.drain()?.pop().unwrap().telemetry.vsm.unwrap();
    assert!(
        post_wipe_interactive.updated > 0 && post_wipe_interactive.updated <= 20,
        "full mid-flight invalidation must stay capped at <= 20 (got {})",
        post_wipe_interactive.updated
    );
    let cap_budgeted_frame = r.capture(&budgeted_cap)?;
    let cap_budgeted_vsm = cap_budgeted_frame.telemetry.vsm.unwrap();
    assert!(
        cap_budgeted_vsm.updated > 0 && cap_budgeted_vsm.updated <= 20,
        "expected capture with vsm_page_budget=Some(20) to stay <= 20 (got {})",
        cap_budgeted_vsm.updated
    );

    // Standalone capture (`view.capture = true, vsm_page_budget = None`) renders ALL remaining dirty pages!
    let mut cap_view = view.clone();
    cap_view.capture = true;
    cap_view.vsm_page_budget = None;
    let cap_frame = r.capture(&cap_view)?;
    let cap_vsm = cap_frame.telemetry.vsm.unwrap();
    assert!(
        cap_vsm.updated > 20,
        "expected capture VSM to flush all remaining dirty pages without interactive cap (got {})",
        cap_vsm.updated
    );

    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn streaming_world_wave3_persistent_mesh_staging_ring_and_inflight_lru_guard() -> Result<()> {
    // 4 meshes (8 verts each); cap VB pool to 16 verts (2 meshes max) with 512 MiB budget
    // so the persistent 4 x 24 MiB mesh staging ring activates and produces ZERO transient uploads!
    let world = create_test_world(4, false, false)?;
    let config = StreamingWorldConfig {
        budget_bytes: 512 << 20,
        max_active_instances: 128,
        max_resident_cells: 8,
        vertex_pool_bytes: 16 * 32, // fits exactly 2 meshes
        index_pool_bytes: 72 * 4,   // fits exactly 2 meshes
        max_active_materials: 2,
        max_active_bindings: 2,
        debug: true,
    };
    let mut r = Renderer::open_streaming_world(world.dir.path(), config, None)?;
    let cam = Camera::look_at(
        DVec3::new(0.0, 4.0, -20.0),
        DVec3::new(0.0, 2.5, 0.0),
        60.0,
        1.0,
    );
    let mut view = View::new(128, 128, cam);
    view.capture = false;

    // First preupload activates the persistent 4x24 MiB mesh staging ring -> uploading stays 0!
    let up0 = r.preupload_streaming_meshes(
        vec![
            StreamingMeshPayload {
                mesh_id: 0,
                vertices: world.meshes[0].0.clone(),
                indices: world.meshes[0].1.clone(),
            },
            StreamingMeshPayload {
                mesh_id: 1,
                vertices: world.meshes[1].0.clone(),
                indices: world.meshes[1].1.clone(),
            },
        ],
        Vec::new(),
    )?;
    assert_eq!(up0, 2);
    assert_eq!(
        r.memory().uploading,
        0,
        "persistent mesh staging ring must avoid transient staging allocations"
    );
    let ring_steady_bytes = r.memory().bytes;
    assert!(r.mount_streaming_cell(make_cell(0, 1, DVec3::ZERO, &[0], 1, None))?);
    assert!(r.mount_streaming_cell(make_cell(1, 1, DVec3::new(12.0, 0.0, 0.0), &[1], 10, None))?);
    r.flush_streaming_world_updates()?;

    // Hold frame 1 in flight while unmounting cell 0 (mesh 0 becomes refcount=0, fence > completed).
    let gate = r.hold()?;
    let _held = r.submit(1, &view)?;
    assert!(r.unmount_streaming_cell(0)?);
    // Trying to preupload mesh 2 while mesh 0's fence is still in flight MUST NOT spin or nuke mesh 0!
    let up_blocked = r.preupload_streaming_meshes(
        vec![StreamingMeshPayload {
            mesh_id: 2,
            vertices: world.meshes[2].0.clone(),
            indices: world.meshes[2].1.clone(),
        }],
        Vec::new(),
    )?;
    assert_eq!(up_blocked, 0);
    assert!(
        r.is_streaming_mesh_resident(0),
        "in-flight unreferenced mesh must stay cached until its fence completes"
    );
    assert_eq!(r.streaming_world_stats().mesh_evictions_total, 0);

    // Release hold & drain -> fence completes -> O(log N) LRU immediately evicts mesh 0 & uploads mesh 2
    // into the persistent staging ring with ZERO transient allocations and exact steady VRAM!
    gate.release()?;
    r.drain()?;
    let up2 = r.preupload_streaming_meshes(
        vec![StreamingMeshPayload {
            mesh_id: 2,
            vertices: world.meshes[2].0.clone(),
            indices: world.meshes[2].1.clone(),
        }],
        Vec::new(),
    )?;
    assert_eq!(up2, 1);
    assert!(!r.is_streaming_mesh_resident(0));
    assert!(r.is_streaming_mesh_resident(2));
    assert_eq!(r.streaming_world_stats().mesh_evictions_total, 1);
    assert_eq!(r.memory().uploading, 0);
    assert_eq!(r.memory().bytes, ring_steady_bytes);

    r.submit(2, &view)?;
    r.drain()?;
    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

#[test]
fn streaming_world_wave2_pool_ceiling_and_indexed_hiz_diag_depth_reuse() -> Result<()> {
    let world = create_test_world(3, false, false)?;
    // Deliberately request pool sizes above the DX12 single-buffer ceiling to verify safe clamping.
    let config = StreamingWorldConfig {
        budget_bytes: 512 << 20,
        max_active_instances: 256,
        max_resident_cells: 16,
        vertex_pool_bytes: MAX_VERTEX_POOL_BYTES + (256 << 20),
        index_pool_bytes: MAX_INDEX_POOL_BYTES + (256 << 20),
        max_active_materials: 64,
        max_active_bindings: 256,
        debug: true,
    };
    let mut r = Renderer::open_streaming_world(world.dir.path(), config, None)?;
    assert!(u64::from(r.streaming_world_stats().max_vertices) * 32 <= MAX_VERTEX_POOL_BYTES);
    assert!(u64::from(r.streaming_world_stats().max_indices) * 4 <= MAX_INDEX_POOL_BYTES);

    let origin = DVec3::new(1024.0, 0.0, -2048.0);
    assert!(r.mount_streaming_cell(make_cell(0, 1, origin, &[0, 1, 2], 10, Some(&world)))?);
    r.flush_streaming_world_updates()?;

    let cam = Camera::look_at(
        origin + DVec3::new(0.0, 4.0, -18.0),
        origin + DVec3::new(0.0, 2.5, 0.0),
        60.0,
        1.0,
    );
    // Requesting ExtraChannel::ShadowMask activates depth_prepass (`diag_depth`) in indexed mode.
    let mut view_hiz = View::new(128, 128, cam);
    view_hiz.channels = [Channel::Rgb, Channel::EntityId, Channel::Depth].into();
    view_hiz.extra_channels = [ExtraChannel::ShadowMask].into();
    view_hiz.hi_z = true;
    view_hiz.shadows = true;
    view_hiz.virtual_shadows = true;

    // Prime Hi-Z history with frame 1, then capture frame 2 (exercises early + late Hi-Z streams).
    let _prime = r.capture(&view_hiz)?;
    let with_hiz = r.capture(&view_hiz)?;
    with_hiz.verify()?;

    let mut view_nohiz = view_hiz.clone();
    view_nohiz.hi_z = false;
    let without_hiz = r.capture(&view_nohiz)?;
    without_hiz.verify()?;

    assert!(non_background_entity_pixels(&with_hiz) > 200);
    assert_eq!(
        with_hiz.data[&Channel::EntityId],
        without_hiz.data[&Channel::EntityId],
        "indexed Hi-Z diag_depth CopyResource reuse must match non-Hi-Z EntityId bit-for-bit"
    );
    assert_eq!(
        with_hiz.data[&Channel::Depth],
        without_hiz.data[&Channel::Depth],
        "indexed Hi-Z diag_depth CopyResource reuse must match non-Hi-Z Depth bit-for-bit"
    );

    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages: {msgs:#?}");
    Ok(())
}

/// Optional real-dataset smoke test against `out/big_city_world/` (run with `--ignored`).
/// Verifies cold startup, Cluster LOD / VG preload, real `.cell` mounting around
/// `default_spawn`, lazy BC7 VT tails, VisBuffer + VSM + Hi-Z rendering, and 0 DX12 debug errors.
#[test]
#[ignore]
fn smoke_real_big_city_world() -> Result<()> {
    #[repr(C)]
    #[derive(Clone, Copy, Default, Pod, Zeroable)]
    struct CellHeader {
        magic: [u8; 4],
        version: u32,
        tier: u32,
        cx: i32,
        cz: i32,
        instance_count: u32,
        unique_mesh_count: u32,
        blend_instance_count: u32,
        origin_x: f64,
        origin_y: f64,
        origin_z: f64,
        _pad: [u32; 2],
    }
    #[derive(serde::Deserialize)]
    struct Spawn {
        eye: [f64; 3],
        target: [f64; 3],
        fov: f64,
    }
    #[derive(serde::Deserialize)]
    struct CellEntry {
        id: u32,
        tier: u32,
        file: String,
        bounds_min: [f64; 3],
        bounds_max: [f64; 3],
    }
    #[derive(serde::Deserialize)]
    struct WorldIndex {
        default_spawn: Spawn,
        cells: Vec<CellEntry>,
    }

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../out/big_city_world");
    let vg_bin = root.join("cluster_lod/cluster-lod.vg-bin");
    let t0 = std::time::Instant::now();
    let index: WorldIndex = serde_json::from_reader(fs::File::open(root.join("world.json"))?)?;
    let mut r = Renderer::open_streaming_world(
        &root,
        StreamingWorldConfig {
            debug: true,
            ..Default::default()
        },
        vg_bin.exists().then_some(vg_bin.as_path()),
    )?;
    eprintln!(
        "[smoke] open_streaming_world took {:.3}s, stats={:?}",
        t0.elapsed().as_secs_f64(),
        r.streaming_world_stats()
    );

    let eye = DVec3::from_array(index.default_spawn.eye);
    let target = DVec3::from_array(index.default_spawn.target);
    let mut selected: Vec<&CellEntry> = index
        .cells
        .iter()
        .filter(|c| {
            let cx = 0.5 * (c.bounds_min[0] + c.bounds_max[0]);
            let cz = 0.5 * (c.bounds_min[2] + c.bounds_max[2]);
            let dist = (cx - eye.x).hypot(cz - eye.z);
            c.tier == 0 || (c.tier == 1 && dist < 800.0) || (c.tier == 2 && dist < 350.0)
        })
        .collect();
    selected.sort_by(|a, b| {
        let da = (0.5 * (a.bounds_min[0] + a.bounds_max[0]) - eye.x)
            .hypot(0.5 * (a.bounds_min[2] + a.bounds_max[2]) - eye.z);
        let db = (0.5 * (b.bounds_min[0] + b.bounds_max[0]) - eye.x)
            .hypot(0.5 * (b.bounds_min[2] + b.bounds_max[2]) - eye.z);
        (a.tier, da.to_bits()).cmp(&(b.tier, db.to_bits()))
    });

    let t_mount = std::time::Instant::now();
    let mut mounted_ids = Vec::new();
    for entry in selected.into_iter().take(48) {
        let bytes = fs::read(root.join(&entry.file))?;
        let hdr: CellHeader = bytemuck::pod_read_unaligned(&bytes[..64]);
        assert_eq!(&hdr.magic, b"VWCL");
        let inst_bytes = hdr.instance_count as usize * std::mem::size_of::<StreamingCellInstance>();
        let ref_bytes = hdr.unique_mesh_count as usize * std::mem::size_of::<StreamingCellMeshRef>();
        assert_eq!(bytes.len(), 64 + inst_bytes + ref_bytes);
        let instances: Vec<StreamingCellInstance> =
            bytemuck::cast_slice(&bytes[64..64 + inst_bytes]).to_vec();
        let mesh_refs: Vec<StreamingCellMeshRef> =
            bytemuck::cast_slice(&bytes[64 + inst_bytes..]).to_vec();
        let ok = r.mount_streaming_cell(StreamingCellPayload {
            cell_id: entry.id,
            tier: hdr.tier,
            cx: hdr.cx,
            cz: hdr.cz,
            origin: DVec3::new(hdr.origin_x, hdr.origin_y, hdr.origin_z),
            bounds_min: DVec3::from_array(entry.bounds_min),
            bounds_max: DVec3::from_array(entry.bounds_max),
            instances,
            mesh_refs,
            meshes: Vec::new(),
            vt_tails: Vec::new(),
        })?;
        if ok {
            mounted_ids.push(entry.id);
        }
    }
    r.flush_streaming_world_updates()?;
    eprintln!(
        "[smoke] mounted {} cells in {:.3}s, stats={:?}",
        mounted_ids.len(),
        t_mount.elapsed().as_secs_f64(),
        r.streaming_world_stats()
    );

    let cam = Camera::look_at(eye, target, index.default_spawn.fov as f32, 16.0 / 9.0);
    let mut view = View::new(1280, 720, cam);
    view.capture = false;
    view.mesh_shaders = true;
    view.virtual_geometry = true;
    view.mesh_budget = 512 << 20;
    view.cluster_lod_error = 2.0;
    view.hi_z = true;
    view.shadows = true;
    view.virtual_shadows = true;
    view.physical_sky = true;

    for f in 1..=5u64 {
        r.submit(f, &view)?;
        let res = r.drain()?.pop().unwrap();
        eprintln!(
            "[smoke] frame {f}: gpu_ms={:.3}, visible={}/{}, tris={}, mesh={:?}, vsm={:?}",
            res.telemetry.gpu_ms,
            res.telemetry.visible,
            res.telemetry.instances,
            res.telemetry.triangles,
            res.telemetry.mesh.as_ref().map(|m| (m.visibility_buffer, m.meshlets, m.triangles, m.resident_bytes >> 20)),
            res.telemetry.vsm.as_ref().map(|v| (v.resident, v.updated, v.draws))
        );
    }

    // Exercise dynamic unmount + remount during live VSM & VG.
    if let Some(&victim) = mounted_ids.last() {
        assert!(r.unmount_streaming_cell(victim)?);
        r.flush_streaming_world_updates()?;
        r.submit(6, &view)?;
        r.drain()?;
    }

    let msgs = r.messages();
    assert!(msgs.is_empty(), "DX12 debug messages on real BigCity: {msgs:#?}");
    Ok(())
}
