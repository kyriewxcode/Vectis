//! 64-bit world coordinates, half-open chunk indexing, camera-relative f32 transforms,
//! exact f64 AABBs, and Reversed-Z camera projection for DirectX 12.

pub mod camera;
pub mod obb;
pub mod quat;
pub use camera::{Camera, Frustum, Projection};
pub use obb::{Obb64, RayObbHit};
pub use quat::{Quat, Quat32};
use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

use serde::{Deserialize, Serialize};

/// Default chunk edge length along X and Z in meters.
pub const DEFAULT_CHUNK_SIZE_METERS: f64 = 256.0;

/// 64-bit world-space 3D vector (Y-up, right-handed or left-handed explicit in camera).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct DVec3 {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl DVec3 {
    pub const ZERO: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };
    pub const UNIT_X: Self = Self {
        x: 1.0,
        y: 0.0,
        z: 0.0,
    };
    pub const UNIT_Y: Self = Self {
        x: 0.0,
        y: 1.0,
        z: 0.0,
    };
    pub const UNIT_Z: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 1.0,
    };

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }

    pub const fn from_array(v: [f64; 3]) -> Self {
        Self {
            x: v[0],
            y: v[1],
            z: v[2],
        }
    }

    pub const fn to_array(self) -> [f64; 3] {
        [self.x, self.y, self.z]
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite()
    }

    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    pub fn length_squared(self) -> f64 {
        self.dot(self)
    }

    pub fn length(self) -> f64 {
        self.length_squared().sqrt()
    }

    pub fn try_normalize(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }
        let len = self.length();
        if !len.is_finite() || len < 1e-12 {
            return None;
        }
        Some(self.scale(1.0 / len))
    }

    pub fn normalize(self) -> Self {
        self.try_normalize().unwrap_or(Self::ZERO)
    }

    pub fn scale(self, s: f64) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }

    pub fn abs(self) -> Self {
        Self::new(self.x.abs(), self.y.abs(), self.z.abs())
    }

    pub fn min(self, rhs: Self) -> Self {
        Self::new(self.x.min(rhs.x), self.y.min(rhs.y), self.z.min(rhs.z))
    }

    pub fn max(self, rhs: Self) -> Self {
        Self::new(self.x.max(rhs.x), self.y.max(rhs.y), self.z.max(rhs.z))
    }

    pub fn to_f32_array(self) -> [f32; 3] {
        [self.x as f32, self.y as f32, self.z as f32]
    }
}

impl Mul<f64> for DVec3 {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self::Output {
        self.scale(rhs)
    }
}

impl Neg for DVec3 {
    type Output = Self;

    fn neg(self) -> Self::Output {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl Add for DVec3 {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl Sub for DVec3 {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

/// 32-bit float vector for chunk-local transforms and GPU uploads.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z
    }

    pub fn cross(self, rhs: Self) -> Self {
        Self::new(
            self.y * rhs.z - self.z * rhs.y,
            self.z * rhs.x - self.x * rhs.z,
            self.x * rhs.y - self.y * rhs.x,
        )
    }

    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 1e-8 {
            Self::new(self.x / len, self.y / len, self.z / len)
        } else {
            Self::new(0.0, 0.0, 0.0)
        }
    }

    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }
}

/// 2D horizontal spatial chunk index `(cx, cz)`.
/// Each chunk owns half-open intervals `[cx * size, (cx + 1) * size)` along X and Z.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ChunkCoord {
    pub x: i32,
    pub z: i32,
}

impl ChunkCoord {
    pub const fn new(x: i32, z: i32) -> Self {
        Self { x, z }
    }

    /// World-space minimum corner `(x * chunk_size, 0.0, z * chunk_size)` in f64.
    pub fn origin(self, chunk_size: f64) -> DVec3 {
        DVec3::new(self.x as f64 * chunk_size, 0.0, self.z as f64 * chunk_size)
    }

    /// Compute the owning chunk for a world position using `floor(position / size)`.
    /// Half-open intervals: `x = 256.0` belongs to chunk `x = 1`, `-0.001` belongs to `x = -1`.
    pub fn from_world_pos(pos: DVec3, chunk_size: f64) -> Self {
        debug_assert!(chunk_size > 0.0 && chunk_size.is_finite());
        let cx = (pos.x / chunk_size).floor() as i32;
        let cz = (pos.z / chunk_size).floor() as i32;
        Self { x: cx, z: cz }
    }

    /// Compute camera-relative chunk origin `(chunk_origin - camera_origin)` in f64,
    /// then downcast to f32 for per-frame GPU upload without rewriting static instances.
    pub fn relative_origin_f32(self, chunk_size: f64, camera_origin: DVec3) -> [f32; 3] {
        self.origin(chunk_size).sub(camera_origin).to_f32_array()
    }
}

impl fmt::Display for ChunkCoord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "({}, {})", self.x, self.z)
    }
}

/// Axis-aligned bounding box in 64-bit world space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Aabb64 {
    pub min: DVec3,
    pub max: DVec3,
}

impl Aabb64 {
    pub fn from_center_half_extents(center: DVec3, half_extents: DVec3) -> Self {
        Self {
            min: center.sub(half_extents),
            max: center.add(half_extents),
        }
    }

    pub fn center(&self) -> DVec3 {
        DVec3::new(
            0.5 * (self.min.x + self.max.x),
            0.5 * (self.min.y + self.max.y),
            0.5 * (self.min.z + self.max.z),
        )
    }

    pub fn half_extents(&self) -> DVec3 {
        DVec3::new(
            0.5 * (self.max.x - self.min.x),
            0.5 * (self.max.y - self.min.y),
            0.5 * (self.max.z - self.min.z),
        )
    }

    /// Compute strict interior overlap extents `(dx, dy, dz)`.
    /// Returns `Some(DVec3)` iff the two boxes strictly overlap along all three axes (`dx > 0 && dy > 0 && dz > 0`).
    pub fn overlap_extents(&self, other: &Self) -> Option<DVec3> {
        let ox = self.max.x.min(other.max.x) - self.min.x.max(other.min.x);
        let oy = self.max.y.min(other.max.y) - self.min.y.max(other.min.y);
        let oz = self.max.z.min(other.max.z) - self.min.z.max(other.min.z);
        if ox > 0.0 && oy > 0.0 && oz > 0.0 {
            Some(DVec3::new(ox, oy, oz))
        } else {
            None
        }
    }

    /// Test one known chunk without allocating every cell of a potentially huge query box.
    pub fn covers_chunk(&self, c: ChunkCoord, chunk_size: f64) -> bool {
        let axis = |lo: f64, hi: f64, i: i32| {
            let index = i as f64;
            (lo / chunk_size).floor() <= index
                && if hi <= lo {
                    (lo / chunk_size).floor() >= index
                } else {
                    hi / chunk_size > index
                }
        };
        axis(self.min.x, self.max.x, c.x) && axis(self.min.z, self.max.z, c.z)
    }

    /// Return all chunks whose half-open horizontal bounds `[cx*size, (cx+1)*size)` intersect
    /// this box's horizontal footprint.
    ///
    /// If `max.x` lands exactly on a chunk boundary (and `max.x > min.x`), the chunk starting
    /// at `max.x` is NOT considered intersected because chunk intervals are half-open `[min, max)`.
    pub fn intersected_chunks(&self, chunk_size: f64) -> Vec<ChunkCoord> {
        let min_cx = (self.min.x / chunk_size).floor() as i32;
        let min_cz = (self.min.z / chunk_size).floor() as i32;

        let max_cx = max_edge_chunk(self.min.x, self.max.x, chunk_size);
        let max_cz = max_edge_chunk(self.min.z, self.max.z, chunk_size);

        let mut chunks = Vec::new();
        for cz in min_cz..=max_cz {
            for cx in min_cx..=max_cx {
                chunks.push(ChunkCoord::new(cx, cz));
            }
        }
        chunks.sort();
        chunks
    }

    /// Closed-box point containment test.
    pub fn contains_point(&self, p: DVec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }

    /// Closed-box containment test: returns `true` if `other` lies completely inside `self`.
    pub fn contains_aabb(&self, other: &Self) -> bool {
        other.min.x >= self.min.x
            && other.min.y >= self.min.y
            && other.min.z >= self.min.z
            && other.max.x <= self.max.x
            && other.max.y <= self.max.y
            && other.max.z <= self.max.z
    }

    /// Ray-box intersection returning distance `t`, world point, and outward face normal.
    pub fn intersect_ray_with_normal(
        &self,
        origin: DVec3,
        dir: DVec3,
        max_t: f64,
    ) -> Option<RayObbHit> {
        Obb64::from_aabb(self).intersect_ray(origin, dir, max_t)
    }

    /// Ray-box intersection (`origin + t * dir`, `t >= 0`, up to `max_t`).
    /// Returns nearest hit distance `t` if intersected.
    pub fn intersect_ray(&self, origin: DVec3, dir: DVec3, max_t: f64) -> Option<f64> {
        let mut tmin = 0.0_f64;
        let mut tmax = max_t;

        let axes = [
            (origin.x, dir.x, self.min.x, self.max.x),
            (origin.y, dir.y, self.min.y, self.max.y),
            (origin.z, dir.z, self.min.z, self.max.z),
        ];

        for (o, d, bmin, bmax) in axes {
            if d.abs() < 1e-12 {
                if o < bmin || o > bmax {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d;
                let mut t1 = (bmin - o) * inv_d;
                let mut t2 = (bmax - o) * inv_d;
                if t1 > t2 {
                    std::mem::swap(&mut t1, &mut t2);
                }
                tmin = tmin.max(t1);
                tmax = tmax.min(t2);
                if tmin > tmax {
                    return None;
                }
            }
        }
        Some(tmin)
    }
}

fn max_edge_chunk(min_val: f64, max_val: f64, chunk_size: f64) -> i32 {
    if max_val <= min_val {
        return (min_val / chunk_size).floor() as i32;
    }
    let raw = max_val / chunk_size;
    let floored = raw.floor();
    // Exact boundary on the upper edge does not enter the next half-open chunk `[k*s, (k+1)*s)`.
    if (raw - floored).abs() == 0.0 {
        (floored as i32).saturating_sub(1)
    } else {
        floored as i32
    }
}

/// Top-down or arbitrary orthographic camera operating in camera-relative coordinates
/// with DirectX 12 floating-point **Reversed-Z** (`near -> 1.0`, `far -> 0.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrthoCamera {
    /// Camera world position in 64-bit meters.
    pub position: DVec3,
    /// Normalized forward look direction.
    pub forward: Vec3,
    /// Normalized up vector (top of image in screen space).
    pub up: Vec3,
    /// Full orthographic width in meters.
    pub ortho_width: f32,
    /// Full orthographic height in meters.
    pub ortho_height: f32,
    /// Near plane distance (> 0).
    pub near_plane: f32,
    /// Far plane distance (> near_plane).
    pub far_plane: f32,
}

impl OrthoCamera {
    /// Construct a top-down orthographic camera centered at `(center_x, height_y, center_z)`:
    /// - Screen +X (right) = World +X
    /// - Screen +Y (down, top-left pixel origin) = World +Z (so screen-up = World -Z)
    /// - Looking along World -Y
    pub fn top_down(
        center_x: f64,
        height_y: f64,
        center_z: f64,
        ortho_width: f32,
        ortho_height: f32,
        near_plane: f32,
        far_plane: f32,
    ) -> Self {
        Self {
            position: DVec3::new(center_x, height_y, center_z),
            forward: Vec3::new(0.0, -1.0, 0.0),
            up: Vec3::new(0.0, 0.0, -1.0),
            ortho_width,
            ortho_height,
            near_plane,
            far_plane,
        }
    }

    /// Basis vectors `(right, up, forward)` such that:
    /// - `dot(p_rel, right)` maps to NDC +X (right)
    /// - `dot(p_rel, up)` maps to NDC +Y (top)
    /// - `dot(p_rel, forward)` is positive viewing distance `d`, mapped to Reversed-Z NDC depth:
    ///   `z_ndc = (far - d) / (far - near)` (`d = near -> 1.0`, `d = far -> 0.0`).
    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let f = self.forward.normalize();
        // Right = forward x up (so for forward=(0,-1,0), up=(0,0,-1): f x up = (1, 0, 0) = +X).
        let r = f.cross(self.up).normalize();
        let u = r.cross(f).normalize();
        (r, u, f)
    }

    /// Build a row-major 4x4 matrix `M` transforming a camera-relative f32 point `p_rel = (p - cam_pos)`
    /// into DX12 clip space via `mul(M, float4(p_rel, 1.0))` with Reversed-Z depth `[0, 1]`.
    pub fn view_proj_relative_rows(&self) -> [[f32; 4]; 4] {
        let (r, u, f) = self.basis();
        let sx = 2.0 / self.ortho_width;
        let sy = 2.0 / self.ortho_height;
        let inv_range = 1.0 / (self.far_plane - self.near_plane);

        // Reversed-Z: depth = (far - d) / (far - near) = (-inv_range) * d + far * inv_range
        [
            [r.x * sx, r.y * sx, r.z * sx, 0.0],
            [u.x * sy, u.y * sy, u.z * sy, 0.0],
            [
                -f.x * inv_range,
                -f.y * inv_range,
                -f.z * inv_range,
                self.far_plane * inv_range,
            ],
            [0.0, 0.0, 0.0, 1.0],
        ]
    }

    /// Project a 64-bit world point into top-left origin integer pixel coordinates `(px, py)`
    /// and Reversed-Z depth `[0.0, 1.0]`.
    pub fn project_world_to_pixel(
        &self,
        world_pos: DVec3,
        width: u32,
        height: u32,
    ) -> (i32, i32, f32) {
        let rel = world_pos.sub(self.position).to_f32_array();
        let m = self.view_proj_relative_rows();
        let ndc_x = m[0][0] * rel[0] + m[0][1] * rel[1] + m[0][2] * rel[2] + m[0][3];
        let ndc_y = m[1][0] * rel[0] + m[1][1] * rel[1] + m[1][2] * rel[2] + m[1][3];
        let ndc_z = m[2][0] * rel[0] + m[2][1] * rel[1] + m[2][2] * rel[2] + m[2][3];

        // DX12 viewport mapping: x_px = (ndc_x * 0.5 + 0.5) * width, y_px = (0.5 - ndc_y * 0.5) * height.
        let fx = (ndc_x * 0.5 + 0.5) * (width as f32);
        let fy = (0.5 - ndc_y * 0.5) * (height as f32);
        (fx.floor() as i32, fy.floor() as i32, ndc_z)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_coord_positive_negative_and_exact_boundaries() {
        let s = DEFAULT_CHUNK_SIZE_METERS;
        // Origin and exact upper boundary [0, 256)
        assert_eq!(
            ChunkCoord::from_world_pos(DVec3::new(0.0, 0.0, 0.0), s),
            ChunkCoord::new(0, 0)
        );
        assert_eq!(
            ChunkCoord::from_world_pos(DVec3::new(255.999999, 10.0, 255.999999), s),
            ChunkCoord::new(0, 0)
        );
        assert_eq!(
            ChunkCoord::from_world_pos(DVec3::new(256.0, 0.0, 0.0), s),
            ChunkCoord::new(1, 0)
        );
        assert_eq!(
            ChunkCoord::from_world_pos(DVec3::new(256.0, 0.0, 256.0), s),
            ChunkCoord::new(1, 1)
        );

        // Negative coordinates and exact negative boundaries [-256, 0), [-512, -256)
        assert_eq!(
            ChunkCoord::from_world_pos(DVec3::new(-0.000001, 0.0, -0.000001), s),
            ChunkCoord::new(-1, -1)
        );
        assert_eq!(
            ChunkCoord::from_world_pos(DVec3::new(-256.0, 0.0, -256.0), s),
            ChunkCoord::new(-1, -1)
        );
        assert_eq!(
            ChunkCoord::from_world_pos(DVec3::new(-256.000001, 0.0, 0.0), s),
            ChunkCoord::new(-2, 0)
        );
    }

    #[test]
    fn aabb_intersected_chunks_respects_half_open_boundaries() {
        let s = 256.0;
        // Exactly touching x = 256 from the left: [254, 256) -> only chunk (0, 0)
        let left_touch = Aabb64 {
            min: DVec3::new(254.0, 0.0, 127.0),
            max: DVec3::new(256.0, 10.0, 129.0),
        };
        assert_eq!(
            left_touch.intersected_chunks(s),
            vec![ChunkCoord::new(0, 0)]
        );

        // Straddling x = 256: [255, 257] -> chunks (0, 0) and (1, 0)
        let straddle = Aabb64 {
            min: DVec3::new(255.0, 0.0, 127.0),
            max: DVec3::new(257.0, 10.0, 129.0),
        };
        assert_eq!(
            straddle.intersected_chunks(s),
            vec![ChunkCoord::new(0, 0), ChunkCoord::new(1, 0)]
        );

        // Negative straddling x = 0 and z = 0: [-1, 1] -> 4 chunks
        let neg_straddle = Aabb64 {
            min: DVec3::new(-1.0, 0.0, -1.0),
            max: DVec3::new(1.0, 5.0, 1.0),
        };
        assert_eq!(
            neg_straddle.intersected_chunks(s),
            vec![
                ChunkCoord::new(-1, -1),
                ChunkCoord::new(-1, 0),
                ChunkCoord::new(0, -1),
                ChunkCoord::new(0, 0),
            ]
        );
    }

    #[test]
    fn m1_box_overlap_is_exact_half_meter() {
        let a_after = Aabb64::from_center_half_extents(
            DVec3::new(260.0, 6.0, 128.0),
            DVec3::new(1.0, 6.0, 1.0),
        );
        let b = Aabb64::from_center_half_extents(
            DVec3::new(261.5, 4.0, 128.0),
            DVec3::new(1.0, 4.0, 1.0),
        );
        let ov = a_after.overlap_extents(&b).expect("A and B must overlap");
        assert!((ov.x - 0.5).abs() < 1e-12);
        assert!((ov.y - 8.0).abs() < 1e-12);
        assert!((ov.z - 2.0).abs() < 1e-12);

        let a_before = Aabb64::from_center_half_extents(
            DVec3::new(252.0, 6.0, 128.0),
            DVec3::new(1.0, 6.0, 1.0),
        );
        assert!(a_before.overlap_extents(&b).is_none());
    }

    #[test]
    fn ortho_top_down_reversed_z_and_pixel_projection() {
        let cam = OrthoCamera::top_down(256.0, 50.0, 128.0, 24.0, 24.0, 1.0, 100.0);

        // Higher roof (y=12, dist=38) has GREATER Reversed-Z depth than lower roof (y=8, dist=42).
        let (qx, qy, qz_high) =
            cam.project_world_to_pixel(DVec3::new(252.0, 12.0, 128.0), 512, 512);
        let (px, py, pz_low) = cam.project_world_to_pixel(DVec3::new(260.0, 8.0, 128.0), 512, 512);

        assert_eq!((qx, qy), (170, 256));
        assert_eq!((px, py), (341, 256));
        assert!(
            qz_high > pz_low,
            "Reversed-Z: closer roof must have larger depth"
        );
        assert!(qz_high > 0.0 && qz_high < 1.0);
        assert!(pz_low > 0.0 && pz_low < 1.0);
    }

    #[test]
    fn camera_relative_chunk_origin_preserves_precision_far_from_origin() {
        // 50 km away from world origin (chunk 195)
        let chunk = ChunkCoord::new(195, -195);
        let chunk_origin = chunk.origin(256.0);
        let cam_pos = chunk_origin.add(DVec3::new(12.25, 40.0, -3.5));
        let rel = chunk.relative_origin_f32(256.0, cam_pos);
        assert!((rel[0] + 12.25).abs() < 1e-6);
        assert!((rel[1] + 40.0).abs() < 1e-6);
        assert!((rel[2] - 3.5).abs() < 1e-6);
    }
}
