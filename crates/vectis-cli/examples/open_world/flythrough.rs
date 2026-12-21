//! Automated multi-kilometer open-world streaming flythrough path and metrics report.
use super::format::{CellMeta, Landmark, WorldManifest};
use anyhow::{ensure, Result};
use serde::Serialize;
use std::f64::consts::PI;
use vectis_math::DVec3;
use vectis_render::controls::Pose;
use vectis_rhi_dx12::city::VtStats;

#[derive(Clone, Debug)]
struct Waypoint {
    pos: DVec3,
    look_dir: DVec3,
    fov: f32,
}

#[derive(Clone, Debug)]
pub struct FlythroughSample {
    pub frame: u32,
    pub pose: Pose,
    pub fov: f32,
    pub velocity: DVec3,
    pub distance_m: f64,
    pub keyframe_index: Option<usize>,
}

/// Precomputed smooth multi-kilometer spline through world landmarks (round-trip to start),
/// clearing building rooftops along inter-landmark transits using `world.json` cell AABBs.
pub struct FlythroughPath {
    pub samples: Vec<FlythroughSample>,
    pub total_distance_m: f64,
    pub waypoint_names: Vec<String>,
}

impl FlythroughPath {
    pub fn build(manifest: &WorldManifest, total_frames: u32, num_keyframes: usize) -> Result<Self> {
        ensure!(total_frames >= 16, "flythrough requires at least 16 frames");
        let landmarks = manifest.effective_landmarks();
        let (waypoints, waypoint_names) = build_waypoints(manifest, &landmarks)?;
        ensure!(waypoints.len() >= 2, "flythrough requires at least 2 waypoints");

        // Allocate frames per segment proportionally to Euclidean distance (with a minimum floor).
        let seg_count = waypoints.len() - 1;
        let seg_dists: Vec<f64> = (0..seg_count)
            .map(|i| (waypoints[i + 1].pos - waypoints[i].pos).length().max(1.0))
            .collect();
        let total_chord: f64 = seg_dists.iter().sum();

        let mut seg_frames: Vec<usize> = seg_dists
            .iter()
            .map(|&d| ((d / total_chord) * (total_frames as f64 - 1.0)).round() as usize)
            .map(|n| n.max(2))
            .collect();
        let target_steps = (total_frames - 1) as usize;
        let mut sum: usize = seg_frames.iter().sum();
        while sum > target_steps {
            if let Some((idx, _)) = seg_frames
                .iter()
                .enumerate()
                .filter(|(_, &n)| n > 2)
                .max_by_key(|(_, &n)| n)
            {
                seg_frames[idx] -= 1;
                sum -= 1;
            } else {
                break;
            }
        }
        while sum < target_steps {
            if let Some((idx, _)) = seg_dists
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
            {
                seg_frames[idx] += 1;
                sum += 1;
            } else {
                break;
            }
        }

        // Sample positions along centripetal Catmull-Rom spline with rooftop-clearing altitude profile.
        let mut positions = Vec::with_capacity(total_frames as usize);
        let mut look_blends = Vec::with_capacity(total_frames as usize);
        let mut fovs = Vec::with_capacity(total_frames as usize);

        for seg in 0..seg_count {
            let p0 = waypoints[seg.saturating_sub(1)].pos;
            let p1 = waypoints[seg].pos;
            let p2 = waypoints[seg + 1].pos;
            let p3 = waypoints[(seg + 2).min(waypoints.len() - 1)].pos;
            let horiz_dist = ((p2.x - p1.x).powi(2) + (p2.z - p1.z).powi(2)).sqrt();
            let steps = seg_frames[seg];
            let end_step = if seg + 1 == seg_count { steps + 1 } else { steps };

            // Precompute rooftop ceiling along the segment so the camera rises cleanly above
            // adjacent buildings before translating through downtown blocks.
            let mut seg_rooftop_y = p1.y.max(p2.y);
            if horiz_dist > 120.0 {
                for probe in 1..=7 {
                    let pu = probe as f64 / 8.0;
                    let pt = catmull_rom_centripetal(p0, p1, p2, p3, pu);
                    seg_rooftop_y = seg_rooftop_y.max(local_rooftop_y(&manifest.cells, pt.x, pt.z));
                }
            }
            let cruise_y = if horiz_dist > 120.0 {
                (seg_rooftop_y + 35.0).clamp(135.0, 360.0)
            } else {
                p1.y.max(p2.y)
            };

            for s in 0..end_step {
                let u = s as f64 / steps as f64;
                // When departing or arriving at a low street landmark on a long transit,
                // ease horizontal motion at the ends so the camera climbs vertically out of
                // the street canyon first, cruises clear above skyscrapers, then descends cleanly.
                let low_start = horiz_dist > 120.0 && p1.y < cruise_y - 40.0;
                let low_end = horiz_dist > 120.0 && p2.y < cruise_y - 40.0;
                let u_horiz = if low_start || low_end {
                    let lo = if low_start { 0.10 } else { 0.0 };
                    let hi = if low_end { 0.90 } else { 1.0 };
                    let t = ((u - lo) / (hi - lo)).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else {
                    u
                };

                let mut pos = catmull_rom_centripetal(p0, p1, p2, p3, u_horiz);
                let smooth_u = u * u * (3.0 - 2.0 * u);
                let base_y = p1.y + (p2.y - p1.y) * smooth_u;
                if horiz_dist > 120.0 {
                    // Steep rise (0..0.14), flat aerial plateau (0.14..0.86), smooth descent (0.86..1.0).
                    let plateau = smoothstep(0.0, 0.14, u) * smoothstep(1.0, 0.86, u);
                    let cell_roof = local_rooftop_y(&manifest.cells, pos.x, pos.z);
                    let target_y = cruise_y.max((cell_roof + 30.0).min(420.0));
                    let desired_y = base_y + (target_y - base_y).max(0.0) * plateau;
                    pos.y = desired_y.max(p1.y.min(p2.y));
                } else {
                    pos.y = base_y.max(p1.y.min(p2.y));
                }
                positions.push(pos);

                // Smoothly blend landmark view direction near endpoints with forward flight tangent mid-segment.
                let w_mid = (PI * u).sin().powi(2);
                let l1 = waypoints[seg].look_dir;
                let l2 = waypoints[seg + 1].look_dir;
                let base_dir = (l1.scale(1.0 - u) + l2.scale(u))
                    .try_normalize()
                    .unwrap_or(l1);
                look_blends.push((base_dir, w_mid));

                let fov =
                    waypoints[seg].fov + (waypoints[seg + 1].fov - waypoints[seg].fov) * u as f32;
                fovs.push(fov);
            }
        }

        // Apply a light 3-tap altitude smoothing pass (preserving exact landmark endpoints)
        // so cruise height transitions smoothly across cell boundaries without dipping below roofs.
        if positions.len() > 4 {
            let orig_y: Vec<f64> = positions.iter().map(|p| p.y).collect();
            for i in 1..positions.len() - 1 {
                let smoothed = 0.25 * orig_y[i - 1] + 0.5 * orig_y[i] + 0.25 * orig_y[i + 1];
                positions[i].y = positions[i].y.max(smoothed);
            }
        }

        let n = positions.len();
        let keyframe_frames = compute_keyframe_indices(n, num_keyframes);

        let mut samples = Vec::with_capacity(n);
        let mut cumulative_dist = 0.0;
        let virtual_dt = 1.0 / 60.0;
        for i in 0..n {
            if i > 0 {
                cumulative_dist += (positions[i] - positions[i - 1]).length();
            }
            let prev = positions[i.saturating_sub(1)];
            let next = positions[(i + 1).min(n - 1)];
            let step_vec = if i == 0 {
                next - positions[0]
            } else if i + 1 == n {
                positions[i] - prev
            } else {
                (next - prev).scale(0.5)
            };
            let velocity = step_vec.scale(1.0 / virtual_dt);
            let horiz_step = DVec3::new(step_vec.x, 0.0, step_vec.z);
            let tangent = horiz_step
                .try_normalize()
                .or_else(|| step_vec.try_normalize())
                .unwrap_or(look_blends[i].0);
            let pitched_tangent = if positions[i].y > 50.0 {
                DVec3::new(tangent.x, -0.22, tangent.z)
                    .try_normalize()
                    .unwrap_or(tangent)
            } else {
                tangent
            };
            let (base_dir, w_mid) = look_blends[i];
            let mix = 0.70 * w_mid;
            let dir = (base_dir.scale(1.0 - mix) + pitched_tangent.scale(mix))
                .try_normalize()
                .unwrap_or(base_dir);
            let pose = Pose {
                position: positions[i],
                yaw: dir.x.atan2(dir.z),
                pitch: dir.y.clamp(-1.0, 1.0).asin().clamp(-1.50, 1.50),
            };
            let keyframe_index = keyframe_frames.iter().position(|&f| f == i);
            samples.push(FlythroughSample {
                frame: i as u32,
                pose,
                fov: fovs[i],
                velocity,
                distance_m: cumulative_dist,
                keyframe_index,
            });
        }

        Ok(Self {
            samples,
            total_distance_m: cumulative_dist,
            waypoint_names,
        })
    }
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Query maximum building rooftop height around `(x, z)` from manifest cell AABBs,
/// ignoring anomalous sky-dome cells (`bounds_max.y > 1200 m`).
fn local_rooftop_y(cells: &[CellMeta], x: f64, z: f64) -> f64 {
    let pad = 128.0;
    let mut max_y: f64 = 0.0;
    for c in cells {
        if c.bounds_max[1] > 1_200.0 || c.bounds_max[1] < -50.0 {
            continue;
        }
        // Prefer Tier 1/2 (256 m) cell heights for tighter local accuracy; fall back to Tier 0 if tall.
        let horiz_hit = x >= c.bounds_min[0] - pad
            && x <= c.bounds_max[0] + pad
            && z >= c.bounds_min[2] - pad
            && z <= c.bounds_max[2] + pad;
        if horiz_hit {
            max_y = max_y.max(c.bounds_max[1]);
        }
    }
    max_y
}

fn build_waypoints(
    manifest: &WorldManifest,
    landmarks: &[Landmark],
) -> Result<(Vec<Waypoint>, Vec<String>)> {
    let mut waypoints = Vec::new();
    let mut names = Vec::new();
    for lm in landmarks {
        let (pose, fov) = lm.to_pose()?;
        let dup = waypoints
            .last()
            .is_some_and(|prev: &Waypoint| (prev.pos - pose.position).length() < 10.0);
        if !dup {
            waypoints.push(Waypoint {
                pos: pose.position,
                look_dir: pose.direction(),
                fov,
            });
            names.push(lm.name.clone());
        }
    }

    if waypoints.len() < 2 {
        let start = waypoints[0].clone();
        let span_x = (manifest.world_max[0] - manifest.world_min[0]).clamp(600.0, 4_000.0);
        let span_z = (manifest.world_max[2] - manifest.world_min[2]).clamp(600.0, 4_000.0);
        let radius_x = (span_x * 0.30).clamp(350.0, 1_600.0);
        let radius_z = (span_z * 0.30).clamp(350.0, 1_600.0);
        let cruise_y = start.pos.y.max(120.0);
        let center_x = 0.5 * (manifest.world_min[0] + manifest.world_max[0]);
        let center_z = 0.5 * (manifest.world_min[2] + manifest.world_max[2]);
        let anchor = DVec3::new(
            start.pos.x.clamp(center_x - radius_x, center_x + radius_x),
            cruise_y,
            start.pos.z.clamp(center_z - radius_z, center_z + radius_z),
        );
        let offsets = [
            (DVec3::new(radius_x, 35.0, 0.0), "East Sweep"),
            (DVec3::new(radius_x * 0.4, 55.0, radius_z), "North-East Turn"),
            (DVec3::new(-radius_x * 0.6, 40.0, radius_z * 0.6), "West Return"),
        ];
        for (off, label) in offsets {
            let pos = anchor + off;
            let look = (start.pos - pos).try_normalize().unwrap_or(DVec3::UNIT_Z);
            waypoints.push(Waypoint {
                pos,
                look_dir: look,
                fov: start.fov,
            });
            names.push(label.to_owned());
        }
    }

    if (waypoints.last().unwrap().pos - waypoints[0].pos).length() > 10.0 {
        waypoints.push(waypoints[0].clone());
        names.push(format!("{} (Return)", names[0]));
    }
    Ok((waypoints, names))
}

/// Centripetal Catmull-Rom (`alpha = 0.5`) — guarantees zero cusps or self-intersections.
fn catmull_rom_centripetal(p0: DVec3, p1: DVec3, p2: DVec3, p3: DVec3, u: f64) -> DVec3 {
    let dt = |a: DVec3, b: DVec3| (b - a).length().sqrt().max(1e-4);
    let t0 = 0.0;
    let t1 = t0 + dt(p0, p1);
    let t2 = t1 + dt(p1, p2);
    let t3 = t2 + dt(p2, p3);
    let t = t1 + u.clamp(0.0, 1.0) * (t2 - t1);

    let lerp_t = |a: DVec3, b: DVec3, ta: f64, tb: f64| {
        let denom = (tb - ta).max(1e-6);
        let alpha = (t - ta) / denom;
        a.scale(1.0 - alpha) + b.scale(alpha)
    };
    let a1 = lerp_t(p0, p1, t0, t1);
    let a2 = lerp_t(p1, p2, t1, t2);
    let a3 = lerp_t(p2, p3, t2, t3);
    let b1 = lerp_t(a1, a2, t0, t2);
    let b2 = lerp_t(a2, a3, t1, t3);
    lerp_t(b1, b2, t1, t2)
}

fn compute_keyframe_indices(total_frames: usize, requested: usize) -> Vec<usize> {
    if total_frames == 0 || requested == 0 {
        return Vec::new();
    }
    let count = requested.min(total_frames);
    if count == 1 {
        return vec![0];
    }
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let idx = (k * (total_frames - 1)) / (count - 1);
        if out.last().copied() != Some(idx) {
            out.push(idx);
        }
    }
    out
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct TimingSummary {
    pub samples: usize,
    pub mean: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl TimingSummary {
    pub fn from_values(mut values: Vec<f64>) -> Self {
        values.retain(|v| v.is_finite() && *v >= 0.0);
        if values.is_empty() {
            return Self::default();
        }
        values.sort_unstable_by(f64::total_cmp);
        let n = values.len();
        let mean = values.iter().sum::<f64>() / n as f64;
        let pct = |p: usize| values[(n * p).div_ceil(100).saturating_sub(1)];
        Self {
            samples: n,
            mean,
            p50: pct(50),
            p95: pct(95),
            p99: pct(99),
            max: values[n - 1],
        }
    }
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct VramSnapshot {
    pub scene_bytes: u64,
    pub mesh_bytes: u64,
    pub total_bytes: u64,
    pub resident_cells: u32,
    pub active_instances: u32,
    pub resident_meshes: u32,
    pub cached_unreferenced_meshes: u32,
    pub active_vertices: u32,
    pub active_indices: u32,
    pub active_materials: u32,
    pub resident_vt_tails: u32,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct VramLeakReport {
    pub before: VramSnapshot,
    pub mid: VramSnapshot,
    pub end: VramSnapshot,
    pub delta_bytes: i64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct StreamingSummary {
    pub mounted_total: u64,
    pub unmounted_total: u64,
    pub mesh_uploads_total: u64,
    pub mesh_evictions_total: u64,
    pub budget_evictions: u64,
    pub mount_retries: u64,
    pub peak_active_instances: u32,
    pub peak_resident_cells: u32,
    pub peak_resident_meshes: u32,
    pub peak_active_vertices: u32,
    pub peak_active_indices: u32,
    pub peak_active_materials: u32,
    pub peak_vt_tails: u32,
    pub total_world_instances: u64,
    pub total_world_meshes: u32,
    pub total_io_bytes: u64,
    pub avg_io_mb_s: f64,
    pub vsm_invalidations: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct VgSummary {
    pub active: bool,
    pub peak_resident_bytes: u64,
    pub peak_missing_pages: u32,
    pub total_uploads: u64,
    pub total_evictions: u64,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct VsmSummary {
    pub total_updates: u64,
    pub peak_resident_pages: u32,
    pub final_resident_pages: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct KeyframeRecord {
    pub index: usize,
    pub frame: u32,
    pub file: String,
    pub distance_m: f64,
    pub eye: [f64; 3],
    pub resident_cells: u32,
    pub active_instances: u32,
    pub gpu_ms: f64,
}

/// Per-frame root-cause breakdown for the slowest frames during `--flythrough`.
#[derive(Clone, Debug, Default, Serialize)]
pub struct SlowFrameRecord {
    pub flythrough_frame: u32,
    pub global_frame: u64,
    pub wall_ms: f64,
    pub gpu_ms: f64,
    pub streaming_tick_ms: f64,
    pub submit_present_ms: f64,
    pub mounted: usize,
    pub unmounted: usize,
    pub budget_evictions: u64,
    pub mount_retries: u64,
    pub mesh_uploads: u64,
    pub vt_tails_loaded: u32,
    pub vsm_invalidated: u64,
    pub vsm_updated: u32,
    pub vg_uploads: u32,
    pub top_passes: Vec<(String, f64)>,
}

#[derive(Clone, Debug, Serialize)]
pub struct FlythroughReport {
    pub world_dir: String,
    pub resolution: [u32; 2],
    pub total_frames: u32,
    pub distance_m: f64,
    pub elapsed_secs: f64,
    pub avg_fps: f64,
    pub waypoints: Vec<String>,
    pub gpu_ms: TimingSummary,
    pub frame_ms: TimingSummary,
    pub frame_ms_including_screenshots: TimingSummary,
    pub gpu_hitches_over_33_33ms: usize,
    pub gpu_hitches_over_16_67ms: usize,
    pub gpu_hitches_over_8_33ms: usize,
    pub frame_hitches_over_33_33ms: usize,
    pub frame_hitches_over_16_67ms: usize,
    pub frame_hitches_over_8_33ms: usize,
    pub top_slow_frames: Vec<SlowFrameRecord>,
    pub streaming: StreamingSummary,
    pub vg: VgSummary,
    pub vt: Option<VtStats>,
    pub vsm: VsmSummary,
    pub vram: VramLeakReport,
    pub keyframes: Vec<KeyframeRecord>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{CellMeta, Landmark, WorldManifest};

    fn test_manifest(landmarks: Vec<Landmark>, cells: Vec<CellMeta>) -> WorldManifest {
        WorldManifest {
            format: "vectis-open-world".into(),
            version: 1,
            source: "test".into(),
            cell_size_m: 256.0,
            macro_cell_size_m: 1024.0,
            recommended_radii: None,
            mesh_count: 10,
            material_count: 4,
            binding_count: 10,
            texture_count: 10,
            total_vertices: 1000,
            total_indices: 3000,
            total_instances: 1000,
            total_triangles: 10_000,
            tier_counts: [100, 300, 600],
            world_min: [-4000.0, 0.0, -4000.0],
            world_max: [4000.0, 400.0, 4000.0],
            mesh_packs: vec!["mesh_packs/pack_0000.bin".into()],
            default_spawn: landmarks[0].clone(),
            landmarks,
            cells,
        }
    }

    #[test]
    fn flythrough_path_clears_skyscrapers_and_ignores_sky_dome() {
        let landmarks = vec![
            Landmark {
                name: "Downtown".into(),
                eye: [0.0, 10.0, 0.0],
                target: [100.0, 10.0, 0.0],
                fov: 60.0,
            },
            Landmark {
                name: "Midtown".into(),
                eye: [1500.0, 12.0, 0.0],
                target: [1600.0, 12.0, 0.0],
                fov: 60.0,
            },
        ];
        let cells = vec![
            // 180 m skyscraper block halfway between Downtown and Midtown
            CellMeta {
                id: 0,
                tier: 1,
                cx: 3,
                cz: 0,
                file: "cells/t1_3_0.cell".into(),
                origin: [600.0, 0.0, -128.0],
                bounds_min: [600.0, 0.0, -128.0],
                bounds_max: [900.0, 180.0, 128.0],
                instance_count: 100,
                unique_mesh_count: 10,
                triangle_count: 1000,
                byte_size: 8000,
            },
            // Anomalous 20 km sky dome cell — must be ignored by rooftop clearance!
            CellMeta {
                id: 1,
                tier: 0,
                cx: 0,
                cz: 0,
                file: "cells/t0_0_0.cell".into(),
                origin: [0.0, 0.0, 0.0],
                bounds_min: [-20000.0, -50.0, -20000.0],
                bounds_max: [20000.0, 20000.0, 20000.0],
                instance_count: 1,
                unique_mesh_count: 1,
                triangle_count: 100,
                byte_size: 200,
            },
        ];
        let manifest = test_manifest(landmarks, cells);
        let path = FlythroughPath::build(&manifest, 300, 8).unwrap();
        assert_eq!(path.samples.len(), 300);
        // Mid-transit over the 180 m skyscraper (x in 650..850) must fly above rooftop (> 200 m)
        // and NOT launch to 20,000 m due to the sky dome!
        let over_block: Vec<f64> = path
            .samples
            .iter()
            .filter(|s| s.pose.position.x > 650.0 && s.pose.position.x < 850.0)
            .map(|s| s.pose.position.y)
            .collect();
        assert!(!over_block.is_empty());
        assert!(
            over_block.iter().all(|&y| (205.0..=420.0).contains(&y)),
            "expected cruise clearance above 180 m skyscraper and below 420 m, got {:?}",
            over_block
        );
        // Starts and returns cleanly to exact landmark 0.
        assert!((path.samples.first().unwrap().pose.position - path.samples.last().unwrap().pose.position).length() < 1e-6);
        assert!(path
            .samples
            .iter()
            .all(|s| s.pose.position.is_finite() && s.pose.position.y >= 10.0 - 1e-6));
    }

    #[test]
    fn single_landmark_synthesizes_multi_km_tour() {
        let manifest = test_manifest(
            vec![Landmark {
                name: "Only Spawn".into(),
                eye: [0.0, 10.0, 0.0],
                target: [50.0, 10.0, 0.0],
                fov: 60.0,
            }],
            vec![],
        );
        let path = FlythroughPath::build(&manifest, 300, 6).unwrap();
        assert_eq!(path.samples.len(), 300);
        assert!(path.total_distance_m > 2000.0);
        assert_eq!(
            path.samples
                .iter()
                .filter(|s| s.keyframe_index.is_some())
                .count(),
            6
        );
    }

    #[test]
    fn timing_summary_quantiles() {
        let vals: Vec<f64> = (1..=100).map(|v| v as f64).collect();
        let s = TimingSummary::from_values(vals);
        assert_eq!(s.samples, 100);
        assert_eq!(s.p50, 50.0);
        assert_eq!(s.p95, 95.0);
        assert_eq!(s.p99, 99.0);
        assert_eq!(s.max, 100.0);
        assert!((s.mean - 50.5).abs() < 1e-9);
    }
}
