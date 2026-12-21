//! 3-tier World Partition cell cooking (`VWCL`), parallel writer, and
//! automated scenic unobstructed 8-landmark discovery.

use crate::format::{
    write_cell, CellManifestEntry, Landmark, WorldCellHeader, WorldCellInstance, WorldCellMeshRef,
    WorldMesh, MESH_FLAG_ALPHA_BLEND, VWCL_MAGIC, VWCL_VERSION,
};
use crate::transform::{compute_world_aabb, quat_to_f32_canonical};
use anyhow::{ensure, Result};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;
use vectis_math::{Aabb64, DVec3, Quat};

pub const DEFAULT_GLTF_TIER0_MIN_DIAG: f64 = 15.0;
pub const DEFAULT_GLTF_TIER1_MIN_DIAG: f64 = 5.0;
pub const DEFAULT_TILES_TIER0_MIN_DIAG: f64 = 35.0;
pub const DEFAULT_TILES_TIER1_MIN_DIAG: f64 = 8.0;

pub const MESH_TAG_ROAD: u8 = 1 << 0;
pub const MESH_TAG_HIGHWAY: u8 = 1 << 1;
pub const MESH_TAG_BUILDING: u8 = 1 << 2;
/// Flat modular rooftop cap slabs, mechanical/HVAC/penthouse units (`SM_roof*`, `BP_Roof*`,
/// `Roof_*`, `*Penthouse*`, `*Mechanical*`, `*HVAC*`, `Pier_Roof*`) that must load/unload
/// in Tier 1 alongside their building walls so they never float detached beyond `mid_radius`.
pub const MESH_TAG_DETACHED_ROOF: u8 = 1 << 3;

/// Classify mesh name heuristically for landmark road/highway/building discovery and roof tiering.
pub fn classify_mesh_name(name: Option<&str>) -> u8 {
    let Some(raw) = name else {
        return 0;
    };
    let s = raw.to_ascii_lowercase();
    let is_prop = s.contains("lamp")
        || s.contains("sign")
        || s.contains("pole")
        || s.contains("trash")
        || s.contains("bench")
        || s.contains("prop")
        || s.contains("car")
        || s.contains("veh")
        || s.contains("tree")
        || s.contains("hydrant")
        || s.contains("cone")
        || s.contains("barrier")
        || s.contains("manhole")
        || s.contains("decal")
        || s.contains("cable")
        || s.contains("wire");

    let mut tag = 0u8;
    if !is_prop
        && !s.contains("pillar")
        && !s.contains("column")
        && !s.contains("underside")
        && (s.contains("sm_freeway_vis")
            || s.contains("sm_freeway_bridge")
            || s.contains("freeway")
            || s.contains("highway")
            || s.contains("overpass")
            || s.contains("bridge")
            || s.contains("viaduct")
            || s.contains("interchange"))
    {
        tag |= MESH_TAG_HIGHWAY;
    }
    if !is_prop
        && (s.contains("road")
            || s.contains("street")
            || s.contains("sidewalk")
            || s.contains("asphalt")
            || s.contains("pavement")
            || s.contains("curb")
            || s.contains("intersection")
            || s.contains("crosswalk")
            || s.contains("lane")
            || s.contains("plaza")
            || s.contains("ground"))
    {
        tag |= MESH_TAG_ROAD;
    }
    if !is_prop
        && (s.contains("bldg")
            || s.contains("building")
            || s.contains("tower")
            || s.contains("skyscraper")
            || s.contains("facade")
            || s.contains("bgcity")
            || s.contains("bgbuilding")
            || s.contains("suburb")
            || s.contains("wall"))
    {
        tag |= MESH_TAG_BUILDING;
    }
    if s.starts_with("sm_arbitrary_roof")
        || s.starts_with("sm_roof")
        || s.starts_with("bp_roof")
        || s.starts_with("roof_")
        || s.starts_with("pier_roof")
        || s.contains("penthouse")
        || s.contains("mechanical")
        || s.contains("hvac")
    {
        tag |= MESH_TAG_DETACHED_ROOF;
    }
    tag
}

/// Compact resolved world-space mesh instance before cell bucketing (56 bytes).
#[derive(Clone, Copy, Debug)]
pub struct ResolvedInstance {
    /// Original glTF mesh index before remapping, then final `mesh_id` into `meshes.bin`.
    pub mesh_idx: u32,
    /// Bit 0: mirrored (`det < 0`).
    pub flags: u32,
    pub pos: [f64; 3],
    pub rot: [f32; 4],
    pub scale: [f32; 3],
}

impl ResolvedInstance {
    #[inline]
    pub fn is_mirrored(&self) -> bool {
        (self.flags & 1) != 0
    }
}

#[inline]
pub fn classify_tier(
    diag: f64,
    world_min_y: f64,
    tier0_min_diag: f64,
    tier1_min_diag: f64,
    mesh_tag: u8,
    demote_floating_upper: bool,
) -> u8 {
    if diag >= tier0_min_diag {
        let is_detached_roof = (mesh_tag & MESH_TAG_DETACHED_ROOF) != 0;
        // Any non-highway, non-grounded modular upper piece (bottom > 22 m above ground)
        // cannot stand on its own when lower floors unload in Tier 1; keep it in Tier 1
        // so wide aerial panoramas have zero floating upper-floor fragments or penthouses.
        let is_floating_upper =
            demote_floating_upper && world_min_y > 22.0 && (mesh_tag & MESH_TAG_HIGHWAY) == 0;
        if is_detached_roof || is_floating_upper {
            1
        } else {
            0
        }
    } else if diag >= tier1_min_diag {
        1
    } else {
        2
    }
}

#[inline]
pub fn cell_size_for_tier(tier: u8, cell_size_m: f64, macro_cell_size_m: f64) -> f64 {
    if tier == 0 {
        macro_cell_size_m
    } else {
        cell_size_m
    }
}

#[inline]
pub fn cell_coord_from_center(center: DVec3, cell_size: f64) -> (i32, i32) {
    (
        (center.x / cell_size).floor() as i32,
        (center.z / cell_size).floor() as i32,
    )
}

#[inline]
pub fn cell_origin(cx: i32, cz: i32, cell_size: f64) -> DVec3 {
    DVec3::new(cx as f64 * cell_size, 0.0, cz as f64 * cell_size)
}

#[derive(Clone, Default)]
pub struct LandmarkTileStat {
    pub instances: u32,
    pub tall_buildings: u32,
    pub max_y: f64,
    pub road_y_sum: f64,
    pub road_count: u32,
    pub flat_y_sum: f64,
    pub flat_count: u32,
    pub highway_y_sum: f64,
    pub highway_count: u32,
}

impl LandmarkTileStat {
    pub fn ground_y(&self) -> Option<f64> {
        if self.road_count > 0 {
            Some(self.road_y_sum / self.road_count as f64)
        } else if self.flat_count > 0 {
            Some(self.flat_y_sum / self.flat_count as f64)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
pub struct SurfaceSample {
    pub pos: DVec3,
    pub tag: u8,
}

pub struct LandmarkCollector {
    pub tile_size: f64,
    pub tiles: HashMap<(i32, i32), LandmarkTileStat>,
    pub world_min: DVec3,
    pub world_max: DVec3,
    pub road_samples: HashMap<(i32, i32), Vec<SurfaceSample>>,
    pub highway_samples: Vec<SurfaceSample>,
    pub obstacle_bins: HashMap<(i32, i32), Vec<Aabb64>>,
    total_obstacles: usize,
}

impl LandmarkCollector {
    pub fn new() -> Self {
        Self {
            tile_size: 64.0,
            tiles: HashMap::with_capacity(65536),
            world_min: DVec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY),
            world_max: DVec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY),
            road_samples: HashMap::with_capacity(16384),
            highway_samples: Vec::with_capacity(4096),
            obstacle_bins: HashMap::with_capacity(8192),
            total_obstacles: 0,
        }
    }

    pub fn observe(&mut self, center: DVec3, extent: DVec3, mesh_tag: u8) {
        let min_p = center - extent;
        let max_p = center + extent;
        self.world_min = self.world_min.min(min_p);
        self.world_max = self.world_max.max(max_p);

        let tx = (center.x / self.tile_size).floor() as i32;
        let tz = (center.z / self.tile_size).floor() as i32;
        let stat = self.tiles.entry((tx, tz)).or_default();
        stat.instances += 1;
        if max_p.y > stat.max_y && max_p.y < 1500.0 {
            stat.max_y = max_p.y;
        }
        let h = extent.y * 2.0;
        let w = (extent.x * 2.0).max(extent.z * 2.0);
        if max_p.y > 40.0 && max_p.y < 1500.0 && h > 10.0 {
            stat.tall_buildings += 1;
        }

        let is_road = (mesh_tag & MESH_TAG_ROAD) != 0 && h < 4.5 && w >= 2.0;
        let is_highway = (mesh_tag & MESH_TAG_HIGHWAY) != 0 && w >= 6.0;
        if is_road {
            stat.road_y_sum += max_p.y;
            stat.road_count += 1;
            let list = self.road_samples.entry((tx, tz)).or_default();
            if list.len() < 4 {
                list.push(SurfaceSample {
                    pos: DVec3::new(center.x, max_p.y, center.z),
                    tag: MESH_TAG_ROAD,
                });
            }
        } else if h < 1.5 && w >= 6.0 && max_p.y < 40.0 && max_p.y > -50.0 {
            stat.flat_y_sum += max_p.y;
            stat.flat_count += 1;
            if stat.road_count == 0 {
                let list = self.road_samples.entry((tx, tz)).or_default();
                if list.len() < 2 {
                    list.push(SurfaceSample {
                        pos: DVec3::new(center.x, max_p.y, center.z),
                        tag: 0,
                    });
                }
            }
        }

        if is_highway && max_p.y > 6.0 && h < 20.0 {
            stat.highway_y_sum += max_p.y;
            stat.highway_count += 1;
            if self.highway_samples.len() < 8192 {
                self.highway_samples.push(SurfaceSample {
                    pos: DVec3::new(center.x, max_p.y, center.z),
                    tag: MESH_TAG_HIGHWAY,
                });
            }
        }

        if !is_road && h >= 1.8 && w >= 1.0 && self.total_obstacles < 3_500_000 {
            let bx = (center.x / 256.0).floor() as i32;
            let bz = (center.z / 256.0).floor() as i32;
            let bin = self.obstacle_bins.entry((bx, bz)).or_default();
            if bin.len() < 6000 {
                bin.push(Aabb64 {
                    min: min_p,
                    max: max_p,
                });
                self.total_obstacles += 1;
            }
        }
    }

    fn gather_obstacles_near(&self, p: DVec3, radius_bins: i32) -> Vec<Aabb64> {
        let bx = (p.x / 256.0).floor() as i32;
        let bz = (p.z / 256.0).floor() as i32;
        let mut out = Vec::new();
        for dz in -radius_bins..=radius_bins {
            for dx in -radius_bins..=radius_bins {
                if let Some(bin) = self.obstacle_bins.get(&(bx + dx, bz + dz)) {
                    out.extend_from_slice(bin);
                }
            }
        }
        out
    }

    fn is_clear_point(p: DVec3, obstacles: &[Aabb64], margin_xz: f64, margin_y: f64) -> bool {
        for b in obstacles {
            if p.x >= b.min.x - margin_xz
                && p.x <= b.max.x + margin_xz
                && p.z >= b.min.z - margin_xz
                && p.z <= b.max.z + margin_xz
                && p.y >= b.min.y - margin_y
                && p.y <= b.max.y + margin_y
            {
                return false;
            }
        }
        true
    }

    fn ray_clearance(eye: DVec3, dir: DVec3, max_dist: f64, obstacles: &[Aabb64]) -> f64 {
        let mut best = max_dist;
        for b in obstacles {
            if let Some(t) = b.intersect_ray(eye, dir, best) {
                if t > 0.01 && t < best {
                    best = t;
                }
            }
        }
        best
    }

    /// Cast a 3-ray horizontal FOV fan (`0°, +angle, -angle`) to ensure the camera frame is
    /// genuinely open and not obliquely grazing a building facade or behind a parapet.
    fn fan_clearance(
        eye: DVec3,
        dir: DVec3,
        half_angle_rad: f64,
        max_dist: f64,
        obstacles: &[Aabb64],
    ) -> (f64, f64) {
        let center = Self::ray_clearance(eye, dir, max_dist, obstacles);
        let (s, c) = half_angle_rad.sin_cos();
        let left = DVec3::new(dir.x * c - dir.z * s, dir.y, dir.x * s + dir.z * c).normalize();
        let right = DVec3::new(dir.x * c + dir.z * s, dir.y, -dir.x * s + dir.z * c).normalize();
        let cl = Self::ray_clearance(eye, left, max_dist, obstacles);
        let cr = Self::ray_clearance(eye, right, max_dist, obstacles);
        (center, center.min(cl).min(cr))
    }

    fn neighborhood_tallness(&self, tx: i32, tz: i32, r: i32) -> (f64, f64, u64) {
        let mut max_y = 0.0f64;
        let mut tall = 0.0f64;
        let mut inst = 0u64;
        for dz in -r..=r {
            for dx in -r..=r {
                if let Some(s) = self.tiles.get(&(tx + dx, tz + dz)) {
                    max_y = max_y.max(s.max_y);
                    tall += s.tall_buildings as f64;
                    inst += s.instances as u64;
                }
            }
        }
        (max_y, tall, inst)
    }

    fn local_ground_y(&self, x: f64, z: f64) -> f64 {
        let tx = (x / self.tile_size).floor() as i32;
        let tz = (z / self.tile_size).floor() as i32;
        for r in 0..=4 {
            let mut sum = 0.0;
            let mut cnt = 0u32;
            for dz in -r..=r {
                for dx in -r..=r {
                    if let Some(s) = self.tiles.get(&(tx + dx, tz + dz)) {
                        if let Some(gy) = s.ground_y() {
                            sum += gy;
                            cnt += 1;
                        }
                    }
                }
            }
            if cnt > 0 {
                return sum / cnt as f64;
            }
        }
        self.world_min.y.max(0.0)
    }

    fn find_unobstructed_street_view(
        &self,
        center_tx: i32,
        center_tz: i32,
        tile_radius: i32,
        eye_height_above_surface: f64,
        pitch_up: f64,
        prefer_toward: Option<DVec3>,
    ) -> Option<(DVec3, DVec3, f64, f64)> {
        let center_p = DVec3::new(
            (center_tx as f64 + 0.5) * self.tile_size,
            0.0,
            (center_tz as f64 + 0.5) * self.tile_size,
        );
        let obstacles = self.gather_obstacles_near(center_p, 2);

        let mut candidates = Vec::new();
        for dz in -tile_radius..=tile_radius {
            for dx in -tile_radius..=tile_radius {
                if let Some(samples) = self.road_samples.get(&(center_tx + dx, center_tz + dz)) {
                    candidates.extend_from_slice(samples);
                }
            }
        }
        if candidates.is_empty() {
            for dz in -2..=2 {
                for dx in -2..=2 {
                    let x = ((center_tx + dx) as f64 + 0.5) * self.tile_size;
                    let z = ((center_tz + dz) as f64 + 0.5) * self.tile_size;
                    let gy = self.local_ground_y(x, z);
                    candidates.push(SurfaceSample {
                        pos: DVec3::new(x, gy, z),
                        tag: 0,
                    });
                }
            }
        }

        let dirs: [DVec3; 8] = [
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(0.70710678, 0.0, 0.70710678),
            DVec3::new(0.0, 0.0, 1.0),
            DVec3::new(-0.70710678, 0.0, 0.70710678),
            DVec3::new(-1.0, 0.0, 0.0),
            DVec3::new(-0.70710678, 0.0, -0.70710678),
            DVec3::new(0.0, 0.0, -1.0),
            DVec3::new(0.70710678, 0.0, -0.70710678),
        ];

        let mut best: Option<(f64, DVec3, DVec3, f64, f64)> = None;
        for sample in candidates.into_iter().take(800) {
            let eye = DVec3::new(
                sample.pos.x,
                sample.pos.y + eye_height_above_surface,
                sample.pos.z,
            );
            if !Self::is_clear_point(eye, &obstacles, 5.0, 2.0) {
                continue;
            }
            let stx = (eye.x / self.tile_size).floor() as i32;
            let stz = (eye.z / self.tile_size).floor() as i32;
            let (local_max_y, local_tall, local_inst) = self.neighborhood_tallness(stx, stz, 2);

            for base_dir in dirs {
                let ray_dir = DVec3::new(base_dir.x, pitch_up, base_dir.z).normalize();
                let (center_clear, min_fan_clear) =
                    Self::fan_clearance(eye, ray_dir, 0.36, 260.0, &obstacles);
                if center_clear < 60.0 || min_fan_clear < 35.0 {
                    continue;
                }
                let clear = 0.5 * center_clear + 0.5 * min_fan_clear;
                let ahead = eye + base_dir.scale(150.0);
                let atx = (ahead.x / self.tile_size).floor() as i32;
                let atz = (ahead.z / self.tile_size).floor() as i32;
                let (ahead_max_y, ahead_tall, ahead_inst) = self.neighborhood_tallness(atx, atz, 2);

                let road_bonus = if sample.tag == MESH_TAG_ROAD { 1.4 } else { 1.0 };
                let toward_bonus = if let Some(goal) = prefer_toward {
                    let to_goal = DVec3::new(goal.x - eye.x, 0.0, goal.z - eye.z).normalize();
                    0.5 + 0.5 * to_goal.dot(base_dir).max(0.0)
                } else {
                    1.0
                };
                let score = road_bonus
                    * toward_bonus
                    * clear.min(200.0)
                    * (1.0
                        + 0.02 * local_max_y.min(250.0)
                        + 0.03 * ahead_max_y.min(250.0)
                        + 0.004 * (local_tall + ahead_tall).min(1500.0)
                        + 0.0001 * ((local_inst + ahead_inst) as f64).min(80_000.0));

                if best.as_ref().is_none_or(|b| score > b.0) {
                    let target = eye + ray_dir.scale(100.0);
                    best = Some((score, eye, target, sample.pos.y, min_fan_clear));
                }
            }
        }
        best.map(|(_, eye, target, gy, clear)| (eye, target, gy, clear))
    }

    fn lift_above_obstacles(&self, mut eye: DVec3, min_clearance: f64) -> DVec3 {
        let obstacles = self.gather_obstacles_near(eye, 1);
        let mut needed_y = eye.y;
        for b in &obstacles {
            if eye.x >= b.min.x - 15.0
                && eye.x <= b.max.x + 15.0
                && eye.z >= b.min.z - 15.0
                && eye.z <= b.max.z + 15.0
            {
                needed_y = needed_y.max(b.max.y + min_clearance);
            }
        }
        eye.y = needed_y;
        eye
    }

    fn find_dense_tile_in_ring(
        &self,
        center: DVec3,
        min_dist: f64,
        max_dist: f64,
        min_max_y: f64,
    ) -> Option<(i32, i32)> {
        let mut best: Option<(f64, (i32, i32))> = None;
        for (&(tx, tz), stat) in &self.tiles {
            if stat.instances < 8 || stat.max_y < min_max_y {
                continue;
            }
            let x = (tx as f64 + 0.5) * self.tile_size;
            let z = (tz as f64 + 0.5) * self.tile_size;
            let d = (x - center.x).hypot(z - center.z);
            if d < min_dist || d > max_dist {
                continue;
            }
            let (max_y, tall, inst) = self.neighborhood_tallness(tx, tz, 2);
            let score = (inst as f64) + tall * 30.0 + max_y * 8.0;
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, (tx, tz)));
            }
        }
        best.map(|(_, coord)| coord)
    }

    pub fn discover_landmarks(&self) -> Vec<Landmark> {
        let fallback_center = if self.world_min.x.is_finite() && self.world_max.x.is_finite() {
            (self.world_min + self.world_max).scale(0.5)
        } else {
            DVec3::ZERO
        };
        let span_x = (self.world_max.x - self.world_min.x).max(100.0);
        let span_z = (self.world_max.z - self.world_min.z).max(100.0);
        let world_span = span_x.hypot(span_z);

        let mut downtown_tile = (
            (fallback_center.x / self.tile_size).floor() as i32,
            (fallback_center.z / self.tile_size).floor() as i32,
        );
        let mut best_downtown_score = -1.0f64;
        let mut tallest_tile = downtown_tile;
        let mut best_tall_score = -1.0f64;

        for (&(tx, tz), stat) in &self.tiles {
            if stat.instances < 10 {
                continue;
            }
            let (max_y, tall, inst) = self.neighborhood_tallness(tx, tz, 2);
            let dt_score = tall * 25.0 + max_y * 15.0 + (inst as f64).sqrt() * 20.0;
            if dt_score > best_downtown_score {
                best_downtown_score = dt_score;
                downtown_tile = (tx, tz);
            }
            let canyon_score = max_y * 40.0 + tall * 35.0;
            if canyon_score > best_tall_score {
                best_tall_score = canyon_score;
                tallest_tile = (tx, tz);
            }
        }

        let dt_center = DVec3::new(
            (downtown_tile.0 as f64 + 0.5) * self.tile_size,
            self.local_ground_y(
                (downtown_tile.0 as f64 + 0.5) * self.tile_size,
                (downtown_tile.1 as f64 + 0.5) * self.tile_size,
            ),
            (downtown_tile.1 as f64 + 0.5) * self.tile_size,
        );
        let dt_max_y = self
            .neighborhood_tallness(downtown_tile.0, downtown_tile.1, 3)
            .0
            .clamp(40.0, 320.0);

        let mut landmarks = Vec::with_capacity(8);

        // 1. Downtown Street (default_spawn).
        let lm1 = if let Some((eye, target, gy, clear)) = self.find_unobstructed_street_view(
            downtown_tile.0,
            downtown_tile.1,
            5,
            4.5,
            0.05,
            None,
        ) {
            eprintln!(
                "[landmark 1] Downtown Street: eye=({:.1}, {:.1}, {:.1}) ground_y={:.1} clear={:.0}m",
                eye.x, eye.y, eye.z, gy, clear
            );
            Landmark {
                name: "Downtown Street".into(),
                eye: eye.to_array(),
                target: target.to_array(),
                fov: 60.0,
            }
        } else {
            let eye = self.lift_above_obstacles(
                DVec3::new(dt_center.x, dt_center.y + 8.0, dt_center.z),
                4.5,
            );
            Landmark {
                name: "Downtown Street".into(),
                eye: eye.to_array(),
                target: [eye.x + 80.0, eye.y + 4.0, eye.z],
                fov: 60.0,
            }
        };
        landmarks.push(lm1);

        // 2. Skyscraper Canyon.
        let lm2 = if let Some((eye, target, gy, clear)) = self.find_unobstructed_street_view(
            tallest_tile.0,
            tallest_tile.1,
            4,
            22.0,
            0.16,
            Some(dt_center),
        ) {
            eprintln!(
                "[landmark 2] Skyscraper Canyon: eye=({:.1}, {:.1}, {:.1}) ground_y={:.1} clear={:.0}m",
                eye.x, eye.y, eye.z, gy, clear
            );
            Landmark {
                name: "Skyscraper Canyon".into(),
                eye: eye.to_array(),
                target: target.to_array(),
                fov: 62.0,
            }
        } else {
            let eye = self.lift_above_obstacles(
                DVec3::new(dt_center.x + 120.0, dt_center.y + 35.0, dt_center.z - 120.0),
                12.0,
            );
            Landmark {
                name: "Skyscraper Canyon".into(),
                eye: eye.to_array(),
                target: [dt_center.x, dt_center.y + dt_max_y * 0.45, dt_center.z],
                fov: 62.0,
            }
        };
        landmarks.push(lm2);

        // 3. Elevated Highway (open elevated deck, wide FOV fan clearance, zero parapet blocking).
        let lm3 = {
            let mut best_hw: Option<(f64, DVec3, DVec3, f64)> = None;
            for sample in &self.highway_samples {
                let dist = (sample.pos.x - dt_center.x).hypot(sample.pos.z - dt_center.z);
                if dist < 250.0 || dist > (world_span * 0.4).max(1800.0) {
                    continue;
                }
                let gy = self.local_ground_y(sample.pos.x, sample.pos.z);
                let elev = sample.pos.y - gy;
                if elev < 8.0 || elev > 55.0 {
                    continue;
                }
                let eye = DVec3::new(sample.pos.x, sample.pos.y + 9.0, sample.pos.z);
                let obs = self.gather_obstacles_near(eye, 1);
                if !Self::is_clear_point(eye, &obs, 6.0, 3.0) {
                    continue;
                }
                let to_dt = DVec3::new(
                    dt_center.x - eye.x,
                    (dt_center.y + 40.0 - eye.y).clamp(-15.0, 45.0),
                    dt_center.z - eye.z,
                )
                .normalize();
                let (center_c, min_fan) = Self::fan_clearance(eye, to_dt, 0.38, 280.0, &obs);
                if center_c < 120.0 || min_fan < 80.0 {
                    continue;
                }
                let score = (0.5 * center_c + 0.5 * min_fan).min(240.0)
                    * (1.0 + elev * 0.05)
                    / (1.0 + dist / 1500.0);
                if best_hw.as_ref().is_none_or(|b| score > b.0) {
                    best_hw = Some((score, eye, eye + to_dt.scale(180.0), min_fan));
                }
            }
            if let Some((_, eye, target, min_fan)) = best_hw {
                eprintln!(
                    "[landmark 3] Elevated Highway: eye=({:.1}, {:.1}, {:.1}) fan_clear={:.0}m",
                    eye.x, eye.y, eye.z, min_fan
                );
                Landmark {
                    name: "Elevated Highway".into(),
                    eye: eye.to_array(),
                    target: target.to_array(),
                    fov: 60.0,
                }
            } else {
                let offset = (world_span * 0.06).clamp(180.0, 650.0);
                let raw = DVec3::new(
                    dt_center.x + offset,
                    dt_center.y + 48.0,
                    dt_center.z + offset * 0.5,
                );
                let eye = self.lift_above_obstacles(raw, 14.0);
                Landmark {
                    name: "Elevated Highway".into(),
                    eye: eye.to_array(),
                    target: [dt_center.x, dt_center.y + 45.0, dt_center.z],
                    fov: 60.0,
                }
            }
        };
        landmarks.push(lm3);

        // 4. High Skyline Overview (always elevated above downtown looking slightly down at the skyline).
        let overview_dist = (world_span * 0.05).clamp(280.0, 650.0);
        let overview_target_y = dt_center.y + (dt_max_y * 0.30).clamp(30.0, 95.0);
        let overview_y = (dt_center.y + dt_max_y * 0.85)
            .clamp(overview_target_y + 80.0, dt_center.y + 240.0);
        let overview_eye = self.lift_above_obstacles(
            DVec3::new(
                dt_center.x - overview_dist * 0.8,
                overview_y,
                dt_center.z - overview_dist * 0.6,
            ),
            20.0,
        );
        eprintln!(
            "[landmark 4] High Skyline Overview: eye=({:.1}, {:.1}, {:.1}) target=({:.1}, {:.1}, {:.1})",
            overview_eye.x,
            overview_eye.y,
            overview_eye.z,
            dt_center.x,
            overview_target_y,
            dt_center.z
        );
        landmarks.push(Landmark {
            name: "High Skyline Overview".into(),
            eye: overview_eye.to_array(),
            target: [dt_center.x, overview_target_y, dt_center.z],
            fov: 55.0,
        });

        // 5. Midtown Avenue.
        let mid_min_d = (world_span * 0.04).clamp(250.0, 750.0);
        let mid_max_d = (world_span * 0.12).clamp(600.0, 1600.0);
        let mid_tile = self
            .find_dense_tile_in_ring(dt_center, mid_min_d, mid_max_d, 10.0)
            .unwrap_or((downtown_tile.0 + 10, downtown_tile.1 + 6));
        let lm5 = if let Some((eye, target, gy, clear)) = self.find_unobstructed_street_view(
            mid_tile.0,
            mid_tile.1,
            4,
            9.0,
            0.06,
            Some(dt_center),
        ) {
            eprintln!(
                "[landmark 5] Midtown Avenue: eye=({:.1}, {:.1}, {:.1}) ground_y={:.1} clear={:.0}m",
                eye.x, eye.y, eye.z, gy, clear
            );
            Landmark {
                name: "Midtown Avenue".into(),
                eye: eye.to_array(),
                target: target.to_array(),
                fov: 60.0,
            }
        } else {
            let cx = (mid_tile.0 as f64 + 0.5) * self.tile_size;
            let cz = (mid_tile.1 as f64 + 0.5) * self.tile_size;
            let gy = self.local_ground_y(cx, cz);
            let eye = self.lift_above_obstacles(DVec3::new(cx, gy + 24.0, cz), 8.0);
            Landmark {
                name: "Midtown Avenue".into(),
                eye: eye.to_array(),
                target: [dt_center.x, dt_center.y + 45.0, dt_center.z],
                fov: 60.0,
            }
        };
        landmarks.push(lm5);

        // 6. Secondary District.
        let sec_min_d = (world_span * 0.09).clamp(450.0, 1500.0);
        let sec_max_d = (world_span * 0.28).clamp(1200.0, 4500.0);
        let sec_tile = self
            .find_dense_tile_in_ring(dt_center, sec_min_d, sec_max_d, 5.0)
            .unwrap_or((downtown_tile.0 - 20, downtown_tile.1 + 18));
        let lm6 = if let Some((eye, target, gy, clear)) = self.find_unobstructed_street_view(
            sec_tile.0,
            sec_tile.1,
            5,
            12.0,
            0.04,
            Some(dt_center),
        ) {
            eprintln!(
                "[landmark 6] Secondary District: eye=({:.1}, {:.1}, {:.1}) ground_y={:.1} clear={:.0}m",
                eye.x, eye.y, eye.z, gy, clear
            );
            Landmark {
                name: "Secondary District".into(),
                eye: eye.to_array(),
                target: target.to_array(),
                fov: 60.0,
            }
        } else {
            let cx = (sec_tile.0 as f64 + 0.5) * self.tile_size;
            let cz = (sec_tile.1 as f64 + 0.5) * self.tile_size;
            let gy = self.local_ground_y(cx, cz);
            let eye = self.lift_above_obstacles(DVec3::new(cx, gy + 32.0, cz), 10.0);
            Landmark {
                name: "Secondary District".into(),
                eye: eye.to_array(),
                target: [dt_center.x, dt_center.y + 40.0, dt_center.z],
                fov: 60.0,
            }
        };
        landmarks.push(lm6);

        // 7. Suburbs & Outskirts (verified unobstructed wide-FOV view overlooking outskirts toward skyline).
        let sub_min_d = (world_span * 0.16).clamp(700.0, 2600.0);
        let sub_max_d = (world_span * 0.42).clamp(1800.0, 6500.0);
        // Prefer genuine low-rise outskirts (max_y < 65 m) so we don't spawn inside a secondary skyscraper cluster.
        let sub_tile = {
            let mut best_low: Option<(f64, (i32, i32))> = None;
            for (&(tx, tz), stat) in &self.tiles {
                if stat.instances < 8 || stat.max_y < 4.0 || stat.max_y > 65.0 {
                    continue;
                }
                let x = (tx as f64 + 0.5) * self.tile_size;
                let z = (tz as f64 + 0.5) * self.tile_size;
                let d = (x - dt_center.x).hypot(z - dt_center.z);
                if d < sub_min_d || d > sub_max_d {
                    continue;
                }
                let (n_max_y, _, n_inst) = self.neighborhood_tallness(tx, tz, 2);
                if n_max_y > 85.0 {
                    continue;
                }
                let score = (n_inst as f64) / (1.0 + n_max_y * 0.05);
                if best_low.as_ref().is_none_or(|b| score > b.0) {
                    best_low = Some((score, (tx, tz)));
                }
            }
            best_low
                .map(|(_, c)| c)
                .or_else(|| self.find_dense_tile_in_ring(dt_center, sub_min_d, sub_max_d, 2.0))
                .unwrap_or((downtown_tile.0 + 35, downtown_tile.1 - 30))
        };
        let lm7 = {
            let cx = (sub_tile.0 as f64 + 0.5) * self.tile_size;
            let cz = (sub_tile.1 as f64 + 0.5) * self.tile_size;
            let gy = self.local_ground_y(cx, cz);
            let (local_max_y, _, _) = self.neighborhood_tallness(sub_tile.0, sub_tile.1, 2);
            let mut eye = self.lift_above_obstacles(
                DVec3::new(cx, (gy + 36.0).max(local_max_y + 18.0), cz),
                16.0,
            );
            let obs = self.gather_obstacles_near(eye, 2);
            let target = DVec3::new(dt_center.x, dt_center.y + 55.0, dt_center.z);
            // Step eye upward until the entire 44-degree FOV fan toward Downtown clears >= 150m.
            for _ in 0..20 {
                let dir = (target - eye).normalize();
                let (cc, mf) = Self::fan_clearance(eye, dir, 0.38, 260.0, &obs);
                if Self::is_clear_point(eye, &obs, 8.0, 4.0) && cc >= 200.0 && mf >= 150.0 {
                    break;
                }
                eye.y += 14.0;
            }
            eprintln!(
                "[landmark 7] Suburbs & Outskirts: eye=({:.1}, {:.1}, {:.1}) ground_y={:.1} local_max_y={:.1}",
                eye.x, eye.y, eye.z, gy, local_max_y
            );
            Landmark {
                name: "Suburbs & Outskirts".into(),
                eye: eye.to_array(),
                target: target.to_array(),
                fov: 60.0,
            }
        };
        landmarks.push(lm7);

        // 8. Distant Panorama: evaluate 4 diagonal azimuths around downtown and pick the one
        // hovering over populated dry land (never empty ocean seabed) looking back at the skyline.
        let pano_dist = (world_span * 0.14).clamp(600.0, 2200.0);
        let pano_y =
            (dt_center.y + dt_max_y * 1.4).clamp(dt_center.y + 180.0, dt_center.y + 360.0);
        const PANO_DIRS: [(f64, f64); 4] = [
            (0.75, -0.66),
            (-0.75, -0.66),
            (-0.75, 0.66),
            (0.75, 0.66),
        ];
        let mut best_pano = (f64::NEG_INFINITY, DVec3::new(dt_center.x + pano_dist * 0.75, pano_y, dt_center.z - pano_dist * 0.66));
        for (dx, dz) in PANO_DIRS {
            let px = dt_center.x + pano_dist * dx;
            let pz = dt_center.z + pano_dist * dz;
            // Sample city density along the sightline from 25%..100% of pano_dist.
            let mut land_score = 0.0f64;
            for frac in [0.35, 0.55, 0.75, 0.95] {
                let sx = dt_center.x + pano_dist * frac * dx;
                let sz = dt_center.z + pano_dist * frac * dz;
                let tx = (sx / self.tile_size).floor() as i32;
                let tz = (sz / self.tile_size).floor() as i32;
                let (my, tall, inst) = self.neighborhood_tallness(tx, tz, 3);
                let gy = self.local_ground_y(sx, sz);
                if gy > -5.0 && inst > 20 {
                    land_score += (inst as f64).sqrt() * 10.0 + tall * 5.0 + my.min(200.0);
                } else {
                    land_score -= 50.0;
                }
            }
            if land_score > best_pano.0 {
                best_pano = (land_score, DVec3::new(px, pano_y, pz));
            }
        }
        let pano_eye = self.lift_above_obstacles(best_pano.1, 25.0);
        eprintln!(
            "[landmark 8] Distant Panorama: eye=({:.1}, {:.1}, {:.1}) land_score={:.0}",
            pano_eye.x, pano_eye.y, pano_eye.z, best_pano.0
        );
        landmarks.push(Landmark {
            name: "Distant Panorama".into(),
            eye: pano_eye.to_array(),
            target: [dt_center.x, dt_center.y + 30.0, dt_center.z],
            fov: 55.0,
        });

        landmarks
    }
}

pub struct CellsOutput {
    pub cells: Vec<CellManifestEntry>,
    pub tier_counts: [u64; 3],
    pub total_instances: u64,
    pub total_triangles: u64,
    pub world_min: [f64; 3],
    pub world_max: [f64; 3],
    pub landmarks: Vec<Landmark>,
}

/// Deduplicate exact overlapping instances sharing the same `(mesh_idx, mirrored_flag)` and
/// identical world transform within 1 cm translation / 1e-3 quaternion & scale tolerance.
/// Eliminates duplicate `.ymap` containers and duplicate UE5 level placements across both worlds.
pub fn deduplicate_exact_instances(instances: &[ResolvedInstance]) -> (Vec<ResolvedInstance>, usize) {
    #[derive(Hash, PartialEq, Eq)]
    struct PoseKey {
        mesh_idx: u32,
        mirrored: u8,
        pos: [i64; 3],
        rot: [i32; 4],
        scale: [i32; 3],
    }

    let mut seen = std::collections::HashSet::<PoseKey>::with_capacity(instances.len());
    let mut out = Vec::with_capacity(instances.len());
    let mut removed = 0usize;

    for &inst in instances {
        let q = quat_to_f32_canonical(Quat::from_f32_xyzw(inst.rot));
        let key = PoseKey {
            mesh_idx: inst.mesh_idx,
            mirrored: (inst.flags & 1) as u8,
            pos: [
                (inst.pos[0] * 100.0).round() as i64,
                (inst.pos[1] * 100.0).round() as i64,
                (inst.pos[2] * 100.0).round() as i64,
            ],
            rot: [
                (q[0] * 1000.0).round() as i32,
                (q[1] * 1000.0).round() as i32,
                (q[2] * 1000.0).round() as i32,
                (q[3] * 1000.0).round() as i32,
            ],
            scale: [
                (inst.scale[0] * 1000.0).round() as i32,
                (inst.scale[1] * 1000.0).round() as i32,
                (inst.scale[2] * 1000.0).round() as i32,
            ],
        };
        if seen.insert(key) {
            out.push(inst);
        } else {
            removed += 1;
        }
    }
    (out, removed)
}

/// Partition all resolved instances into 3-tier unified `VWCL` `.cell` files,
/// sort each cell by descending diagonal, write `cells/t{tier}_{cx}_{cz}.cell` in parallel,
/// and discover 8 unobstructed landmarks. Used identically by BOTH `--mode gltf` and `--mode tiles`!
#[allow(clippy::too_many_arguments)]
pub fn cook_world_cells(
    out_dir: &Path,
    raw_instances: &[ResolvedInstance],
    world_meshes: &[WorldMesh],
    mesh_tags: &[u8],
    cell_size_m: f64,
    macro_cell_size_m: f64,
    tier0_min_diag: f64,
    tier1_min_diag: f64,
    demote_floating_upper: bool,
    threads: usize,
) -> Result<CellsOutput> {
    let start = Instant::now();
    let (dedup_vec, dup_removed) = deduplicate_exact_instances(raw_instances);
    if dup_removed > 0 {
        eprintln!(
            "[cook] deduplicated {dup_removed} exact overlapping instances ({} -> {}) in {:.2}s",
            raw_instances.len(),
            dedup_vec.len(),
            start.elapsed().as_secs_f32()
        );
    }
    let instances = dedup_vec.as_slice();
    let cells_dir = out_dir.join("cells");
    if cells_dir.exists() {
        for entry in std::fs::read_dir(&cells_dir)? {
            let p = entry?.path();
            if p.extension().is_some_and(|e| e == "cell") {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    std::fs::create_dir_all(&cells_dir)?;

    let n = instances.len();
    ensure!(n > 0, "no valid mesh instances to cook");
    ensure!(
        n < u32::MAX as usize,
        "instance count exceeds u32::MAX short_id space"
    );

    // Pass 1: classify each instance's (tier, cx, cz), collect world bounds & landmark stats.
    let mut cell_ids_by_key = BTreeMap::<(u8, i32, i32), u32>::new();
    let mut cell_keys = Vec::<(u8, i32, i32)>::new();
    let mut cell_counts = Vec::<u32>::new();
    let mut inst_cell = vec![0u32; n];
    let mut tier_counts = [0u64; 3];
    let mut total_triangles = 0u64;
    let mut landmarks_col = LandmarkCollector::new();

    for (idx, inst) in instances.iter().enumerate() {
        let wm = &world_meshes[inst.mesh_idx as usize];
        let q = Quat::from_f32_xyzw(inst.rot);
        let scale = [
            inst.scale[0] as f64,
            inst.scale[1] as f64,
            inst.scale[2] as f64,
        ];
        let (center, extent) = compute_world_aabb(
            DVec3::from_array(inst.pos),
            q,
            scale,
            wm.local_min,
            wm.local_max,
        );
        let diag = 2.0 * extent.length();
        let world_min_y = center.y - extent.y;
        let tag = mesh_tags.get(inst.mesh_idx as usize).copied().unwrap_or(0);
        let tier = classify_tier(
            diag,
            world_min_y,
            tier0_min_diag,
            tier1_min_diag,
            tag,
            demote_floating_upper,
        );
        tier_counts[tier as usize] += 1;
        total_triangles += u64::from(wm.index_count / 3);

        let csize = cell_size_for_tier(tier, cell_size_m, macro_cell_size_m);
        let (cx, cz) = cell_coord_from_center(center, csize);
        let key = (tier, cx, cz);
        let cid = match cell_ids_by_key.get(&key) {
            Some(&id) => {
                cell_counts[id as usize] += 1;
                id
            }
            None => {
                let id = cell_keys.len() as u32;
                cell_ids_by_key.insert(key, id);
                cell_keys.push(key);
                cell_counts.push(1);
                id
            }
        };
        inst_cell[idx] = cid;

        landmarks_col.observe(center, extent, tag);
    }

    // Re-order cell IDs canonically by (tier, cx, cz) so manifest IDs are deterministic 0..C-1.
    let num_cells = cell_keys.len();
    let mut old_to_new = vec![0u32; num_cells];
    let mut ordered_keys = Vec::with_capacity(num_cells);
    let mut ordered_counts = Vec::with_capacity(num_cells);
    for (new_id, (&key, &old_id)) in cell_ids_by_key.iter().enumerate() {
        old_to_new[old_id as usize] = new_id as u32;
        ordered_keys.push(key);
        ordered_counts.push(cell_counts[old_id as usize]);
    }
    drop(cell_ids_by_key);
    drop(cell_keys);
    drop(cell_counts);

    let mut offsets = vec![0usize; num_cells + 1];
    for i in 0..num_cells {
        offsets[i + 1] = offsets[i] + ordered_counts[i] as usize;
    }
    let mut cursor = offsets[..num_cells].to_vec();
    let mut buckets = vec![0u32; n];
    for (idx, &old_cid) in inst_cell.iter().enumerate() {
        let cid = old_to_new[old_cid as usize] as usize;
        buckets[cursor[cid]] = idx as u32;
        cursor[cid] += 1;
    }
    drop(inst_cell);
    drop(cursor);
    drop(old_to_new);

    eprintln!(
        "[cook] classified {} instances into {} cells (T0={}, T1={}, T2={}) in {:.2}s",
        n,
        num_cells,
        tier_counts[0],
        tier_counts[1],
        tier_counts[2],
        start.elapsed().as_secs_f32()
    );

    // Pass 2: write all .cell files in parallel.
    let write_start = Instant::now();
    let next_cell = AtomicUsize::new(0);
    let workers = threads.min(num_cells).max(1);
    let mut manifest_entries: Vec<Option<CellManifestEntry>> =
        (0..num_cells).map(|_| None).collect();

    let produced: Vec<CellManifestEntry> = std::thread::scope(|s| -> Result<_> {
        let mut handles = Vec::with_capacity(workers);
        let ordered_keys = &ordered_keys;
        let offsets = &offsets;
        let buckets = &buckets;
        let cells_dir = &cells_dir;
        let next_cell_ref = &next_cell;
        for _ in 0..workers {
            handles.push(s.spawn(move || -> Result<Vec<CellManifestEntry>> {
                let mut local = Vec::new();
                loop {
                    let cid = next_cell_ref.fetch_add(1, Ordering::Relaxed);
                    if cid >= num_cells {
                        break;
                    }
                    let (tier, cx, cz) = ordered_keys[cid];
                    let csize = cell_size_for_tier(tier, cell_size_m, macro_cell_size_m);
                    let origin = cell_origin(cx, cz, csize);
                    let slice = &buckets[offsets[cid]..offsets[cid + 1]];

                    let mut items = Vec::<(f64, WorldCellInstance, u32)>::with_capacity(slice.len());
                    let mut bounds_min = DVec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
                    let mut bounds_max =
                        DVec3::new(f64::NEG_INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
                    let mut tri_count = 0u64;
                    let mut blend_count = 0u32;
                    let mut ref_map = HashMap::<u32, WorldCellMeshRef>::new();

                    for &raw_idx in slice {
                        let inst = &instances[raw_idx as usize];
                        let mesh_id = inst.mesh_idx;
                        let wm = &world_meshes[mesh_id as usize];
                        let q = Quat::from_f32_xyzw(inst.rot);
                        let scale_f64 = [
                            inst.scale[0] as f64,
                            inst.scale[1] as f64,
                            inst.scale[2] as f64,
                        ];
                        let world_pos = DVec3::from_array(inst.pos);
                        let (world_center, world_extent) = compute_world_aabb(
                            world_pos,
                            q,
                            scale_f64,
                            wm.local_min,
                            wm.local_max,
                        );
                        bounds_min = bounds_min.min(world_center - world_extent);
                        bounds_max = bounds_max.max(world_center + world_extent);
                        let diag = 2.0 * world_extent.length();
                        tri_count += u64::from(wm.index_count / 3);
                        if (wm.flags & MESH_FLAG_ALPHA_BLEND) != 0 {
                            blend_count += 1;
                        }

                        let max_s = inst.scale[0].max(inst.scale[1]).max(inst.scale[2]);
                        let max_e = world_extent.length() as f32;
                        let entry = ref_map.entry(mesh_id).or_insert(WorldCellMeshRef {
                            mesh_id,
                            max_scale: 0.0,
                            max_extent: 0.0,
                            instance_count: 0,
                        });
                        entry.max_scale = entry.max_scale.max(max_s);
                        entry.max_extent = entry.max_extent.max(max_e);
                        entry.instance_count += 1;

                        let cell_inst = WorldCellInstance {
                            mesh_id,
                            short_id: raw_idx + 1,
                            position: (world_pos - origin).to_f32_array(),
                            scale: inst.scale,
                            rotation: quat_to_f32_canonical(q),
                            center: (world_center - origin).to_f32_array(),
                            extent: world_extent.to_f32_array(),
                        };
                        items.push((diag, cell_inst, raw_idx + 1));
                    }

                    // Sort descending by world AABB diagonal (deterministic tie-break by short_id).
                    items.sort_unstable_by(|a, b| {
                        b.0.total_cmp(&a.0).then_with(|| a.2.cmp(&b.2))
                    });
                    let cell_instances: Vec<WorldCellInstance> =
                        items.into_iter().map(|(_, ci, _)| ci).collect();

                    let mut mesh_refs: Vec<WorldCellMeshRef> = ref_map.into_values().collect();
                    mesh_refs.sort_unstable_by_key(|r| r.mesh_id);

                    let rel_file = format!("cells/t{tier}_{cx}_{cz}.cell");
                    let full_path = cells_dir.join(format!("t{tier}_{cx}_{cz}.cell"));
                    let header = WorldCellHeader {
                        magic: VWCL_MAGIC,
                        version: VWCL_VERSION,
                        tier: u32::from(tier),
                        cx,
                        cz,
                        instance_count: cell_instances.len() as u32,
                        unique_mesh_count: mesh_refs.len() as u32,
                        blend_instance_count: blend_count,
                        origin_x: origin.x,
                        origin_y: origin.y,
                        origin_z: origin.z,
                        _pad: [0; 2],
                    };
                    let byte_size = write_cell(&full_path, &header, &cell_instances, &mesh_refs)?;
                    local.push(CellManifestEntry {
                        id: cid as u32,
                        tier: u32::from(tier),
                        cx,
                        cz,
                        file: rel_file,
                        origin: origin.to_array(),
                        bounds_min: bounds_min.to_array(),
                        bounds_max: bounds_max.to_array(),
                        instance_count: cell_instances.len() as u32,
                        unique_mesh_count: mesh_refs.len() as u32,
                        triangle_count: tri_count,
                        byte_size,
                    });
                }
                Ok(local)
            }));
        }
        let mut all = Vec::with_capacity(num_cells);
        for h in handles {
            all.extend(
                h.join()
                    .map_err(|_| anyhow::anyhow!("cell writer thread panicked"))??,
            );
        }
        Ok(all)
    })?;

    for entry in produced {
        let id = entry.id as usize;
        manifest_entries[id] = Some(entry);
    }
    let cells: Vec<CellManifestEntry> = manifest_entries.into_iter().map(Option::unwrap).collect();
    eprintln!(
        "[cook] wrote {} .cell files in {:.2}s",
        cells.len(),
        write_start.elapsed().as_secs_f32()
    );

    let lm_start = Instant::now();
    let landmarks = landmarks_col.discover_landmarks();
    eprintln!(
        "[cook] discovered {} unobstructed landmarks in {:.2}s",
        landmarks.len(),
        lm_start.elapsed().as_secs_f32()
    );

    Ok(CellsOutput {
        cells,
        tier_counts,
        total_instances: n as u64,
        total_triangles,
        world_min: landmarks_col.world_min.to_array(),
        world_max: landmarks_col.world_max.to_array(),
        landmarks,
    })
}
