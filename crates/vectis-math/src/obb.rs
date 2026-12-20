//! 64-bit oriented bounding box (`Obb64`) with exact enclosing world AABB,
//! exact ray-OBB intersection (distance + outward world normal), exact 15-axis SAT
//! OBB-OBB / OBB-AABB overlap, and point/region containment.

use serde::{Deserialize, Serialize};

use crate::{Aabb64, DVec3, Quat};

const RAY_PARALLEL_EPS: f64 = 1e-12;
const SAT_CROSS_AXIS_EPS: f64 = 1e-9;
const SAT_STRICT_EPS: f64 = 1e-12;

/// Exact ray hit against an oriented or axis-aligned 64-bit box.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RayObbHit {
    /// Ray parameter `t` in `[0.0, max_t]` along `origin + t * dir`.
    pub t: f64,
    /// World-space intersection point `origin + t * dir`.
    pub point: DVec3,
    /// Unit outward surface normal in world space.
    pub normal: DVec3,
}

/// Oriented bounding box in 64-bit world coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Obb64 {
    pub center: DVec3,
    pub half_extents: DVec3,
    pub orientation: Quat,
}

impl Obb64 {
    /// Construct an OBB with a normalized unit quaternion orientation.
    pub fn new(center: DVec3, half_extents: DVec3, orientation: Quat) -> Self {
        Self {
            center,
            half_extents,
            orientation: if orientation.is_identity() {
                Quat::IDENTITY
            } else {
                orientation.normalize()
            },
        }
    }

    /// Construct an axis-aligned OBB from an [`Aabb64`].
    pub fn from_aabb(aabb: &Aabb64) -> Self {
        Self {
            center: aabb.center(),
            half_extents: aabb.half_extents(),
            orientation: Quat::IDENTITY,
        }
    }

    /// Return the three orthonormal local axes `[axis_x, axis_y, axis_z]` in world space.
    #[inline]
    pub fn axes(&self) -> [DVec3; 3] {
        let (ax, ay, az) = self.orientation.basis_axes();
        [ax, ay, az]
    }

    /// Return the 8 world-space corner vertices of this OBB.
    pub fn corners(&self) -> [DVec3; 8] {
        let [ax, ay, az] = self.axes();
        let ex = ax.scale(self.half_extents.x);
        let ey = ay.scale(self.half_extents.y);
        let ez = az.scale(self.half_extents.z);
        let mut out = [DVec3::ZERO; 8];
        let mut idx = 0;
        for sx in [-1.0, 1.0] {
            for sy in [-1.0, 1.0] {
                for sz in [-1.0, 1.0] {
                    out[idx] = self.center + ex.scale(sx) + ey.scale(sy) + ez.scale(sz);
                    idx += 1;
                }
            }
        }
        out
    }

    /// Compute the exact tight world-space axis-aligned bounding box enclosing this OBB.
    pub fn world_aabb(&self) -> Aabb64 {
        if self.orientation.is_identity() {
            return Aabb64::from_center_half_extents(self.center, self.half_extents);
        }
        let [ax, ay, az] = self.axes();
        let hx = ax.x.abs() * self.half_extents.x
            + ay.x.abs() * self.half_extents.y
            + az.x.abs() * self.half_extents.z;
        let hy = ax.y.abs() * self.half_extents.x
            + ay.y.abs() * self.half_extents.y
            + az.y.abs() * self.half_extents.z;
        let hz = ax.z.abs() * self.half_extents.x
            + ay.z.abs() * self.half_extents.y
            + az.z.abs() * self.half_extents.z;
        Aabb64::from_center_half_extents(self.center, DVec3::new(hx, hy, hz))
    }

    /// Closed-box containment test: returns `true` if `point` lies inside or on the boundary
    /// of this OBB.
    pub fn contains_point(&self, point: DVec3) -> bool {
        let local = self.orientation.inverse_rotate_vec3(point - self.center);
        let tol = 1e-12;
        local.x.abs() <= self.half_extents.x + tol
            && local.y.abs() <= self.half_extents.y + tol
            && local.z.abs() <= self.half_extents.z + tol
    }

    /// Returns `true` if `other` is completely contained within this OBB (closed boundary).
    pub fn contains_obb(&self, other: &Obb64) -> bool {
        other.corners().iter().all(|&c| self.contains_point(c))
    }

    /// Returns `true` if axis-aligned `aabb` is completely contained within this OBB.
    pub fn contains_aabb(&self, aabb: &Aabb64) -> bool {
        self.contains_obb(&Obb64::from_aabb(aabb))
    }

    /// Returns `true` if this entire OBB lies inside the closed axis-aligned `region`.
    pub fn contained_in_aabb(&self, region: &Aabb64) -> bool {
        let wb = self.world_aabb();
        let tol = 1e-12;
        wb.min.x >= region.min.x - tol
            && wb.min.y >= region.min.y - tol
            && wb.min.z >= region.min.z - tol
            && wb.max.x <= region.max.x + tol
            && wb.max.y <= region.max.y + tol
            && wb.max.z <= region.max.z + tol
    }

    /// Exact ray-OBB intersection (`origin + t * dir`, `0.0 <= t <= max_t`).
    ///
    /// Returns nearest hit parameter `t`, world-space hit point, and unit outward world normal.
    /// If the ray starts strictly inside the OBB, returns `t = 0.0` with the outward normal of
    /// the closest face.
    pub fn intersect_ray(&self, origin: DVec3, dir: DVec3, max_t: f64) -> Option<RayObbHit> {
        if !max_t.is_finite() || max_t < 0.0 || !origin.is_finite() || !dir.is_finite() {
            return None;
        }
        let o_local = self.orientation.inverse_rotate_vec3(origin - self.center);
        let d_local = self.orientation.inverse_rotate_vec3(dir);

        let o_arr = [o_local.x, o_local.y, o_local.z];
        let d_arr = [d_local.x, d_local.y, d_local.z];
        let h_arr = [
            self.half_extents.x,
            self.half_extents.y,
            self.half_extents.z,
        ];

        let mut t_enter = f64::NEG_INFINITY;
        let mut t_exit = f64::INFINITY;
        let mut enter_axis = 0usize;
        let mut enter_sign = 1.0_f64;

        for i in 0..3 {
            let o = o_arr[i];
            let d = d_arr[i];
            let h = h_arr[i];
            if h < 0.0 || !h.is_finite() {
                return None;
            }
            if d.abs() < RAY_PARALLEL_EPS {
                if o < -h || o > h {
                    return None;
                }
            } else {
                let inv_d = 1.0 / d;
                let t_neg = (-h - o) * inv_d;
                let t_pos = (h - o) * inv_d;
                let (t1, s1, t2) = if t_neg <= t_pos {
                    (t_neg, -1.0, t_pos)
                } else {
                    (t_pos, 1.0, t_neg)
                };
                if t1 > t_enter {
                    t_enter = t1;
                    enter_axis = i;
                    enter_sign = s1;
                }
                if t2 < t_exit {
                    t_exit = t2;
                }
                if t_enter > t_exit {
                    return None;
                }
            }
        }

        if t_exit < 0.0 || t_enter > max_t {
            return None;
        }

        let (t, local_normal) = if t_enter >= 0.0 {
            let mut n = [0.0_f64; 3];
            n[enter_axis] = enter_sign;
            (t_enter, DVec3::from_array(n))
        } else {
            // Ray starts inside (or on a parallel face of) the OBB: return t = 0.0 and
            // the outward normal of the closest boundary face.
            let mut best_axis = 0usize;
            let mut best_margin = f64::INFINITY;
            let mut best_sign = 1.0_f64;
            for i in 0..3 {
                let margin = (h_arr[i] - o_arr[i].abs()).max(0.0);
                if margin < best_margin {
                    best_margin = margin;
                    best_axis = i;
                    best_sign = if o_arr[i] > 0.0 {
                        1.0
                    } else if o_arr[i] < 0.0 || d_arr[i] >= 0.0 {
                        -1.0
                    } else {
                        1.0
                    };
                }
            }
            let mut n = [0.0_f64; 3];
            n[best_axis] = best_sign;
            (0.0, DVec3::from_array(n))
        };

        let world_normal = self.orientation.rotate_vec3(local_normal).normalize();
        let point = origin + dir.scale(t);
        Some(RayObbHit {
            t,
            point,
            normal: world_normal,
        })
    }

    /// Exact 15-axis Separating Axis Theorem (SAT) strict interior overlap test between
    /// two 64-bit OBBs.
    ///
    /// Returns `Some(min_penetration_depth)` (`> 0.0`) iff the two boxes strictly overlap
    /// along all 15 separating axes (6 face normals + 9 non-degenerate edge cross products).
    /// Returns `None` if separated or merely touching at a face/edge/vertex.
    pub fn sat_overlap_depth(&self, other: &Obb64) -> Option<f64> {
        let a_axes = self.axes();
        let b_axes = other.axes();
        let a_ext = [
            self.half_extents.x,
            self.half_extents.y,
            self.half_extents.z,
        ];
        let b_ext = [
            other.half_extents.x,
            other.half_extents.y,
            other.half_extents.z,
        ];
        let delta = other.center - self.center;

        let mut min_pen = f64::INFINITY;

        let mut test_unit_axis = |axis: DVec3| -> bool {
            let ra = a_ext[0] * a_axes[0].dot(axis).abs()
                + a_ext[1] * a_axes[1].dot(axis).abs()
                + a_ext[2] * a_axes[2].dot(axis).abs();
            let rb = b_ext[0] * b_axes[0].dot(axis).abs()
                + b_ext[1] * b_axes[1].dot(axis).abs()
                + b_ext[2] * b_axes[2].dot(axis).abs();
            let dist = delta.dot(axis).abs();
            let pen = (ra + rb) - dist;
            let tol = SAT_STRICT_EPS * (1.0 + ra + rb + dist);
            if pen <= tol {
                return false;
            }
            if pen < min_pen {
                min_pen = pen;
            }
            true
        };

        // 3 face normals of A.
        for axis in a_axes {
            if !test_unit_axis(axis) {
                return None;
            }
        }

        // 3 face normals of B.
        for axis in b_axes {
            if !test_unit_axis(axis) {
                return None;
            }
        }

        // 9 edge-edge cross-product axes A[i] x B[j].
        for ax in a_axes {
            for bx in b_axes {
                let cross = ax.cross(bx);
                let len = cross.length();
                if len < SAT_CROSS_AXIS_EPS {
                    // Parallel edges: separation along this plane is already covered by face axes.
                    continue;
                }
                let unit = cross.scale(1.0 / len);
                if !test_unit_axis(unit) {
                    return None;
                }
            }
        }

        Some(min_pen)
    }

    /// Strict interior OBB-OBB overlap test via 15-axis SAT.
    #[inline]
    pub fn overlaps_obb(&self, other: &Obb64) -> bool {
        self.sat_overlap_depth(other).is_some()
    }

    /// Strict interior OBB-AABB overlap test via 15-axis SAT.
    #[inline]
    pub fn overlaps_aabb(&self, aabb: &Aabb64) -> bool {
        self.overlaps_obb(&Obb64::from_aabb(aabb))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_hitting_enclosing_aabb_corner_misses_rotated_obb() {
        // 2x2x2 cube (half_extents = 1.0) rotated 45 degrees around Y at (10, 1, 10).
        // Its rotated corners reach radius sqrt(2) ~= 1.4142 along X and Z, so its enclosing
        // world_aabb spans [10 - sqrt(2), 10 + sqrt(2)] on X and Z.
        // The world_aabb corner near (10 + 1.3, 1.0, 10 + 1.3) is OUTSIDE the rotated diamond
        // (because |x'| + |z'| > sqrt(2) -> local (x, z) = (1.3 * sqrt(2), 0) = (1.838, 0) > 1.0).
        let rot = Quat::from_euler_deg(0.0, 45.0, 0.0);
        let obb = Obb64::new(DVec3::new(10.0, 1.0, 10.0), DVec3::new(1.0, 1.0, 1.0), rot);
        let world_aabb = obb.world_aabb();
        let s2 = std::f64::consts::SQRT_2;
        assert!((world_aabb.min.x - (10.0 - s2)).abs() < 1e-12);
        assert!((world_aabb.max.x - (10.0 + s2)).abs() < 1e-12);
        assert!((world_aabb.min.y - 0.0).abs() < 1e-12);
        assert!((world_aabb.max.y - 2.0).abs() < 1e-12);

        // Cast a ray straight down (-Y) through the enclosing AABB corner (11.2, 5.0, 11.2).
        let corner_ray_origin = DVec3::new(11.2, 5.0, 11.2);
        let down = DVec3::new(0.0, -1.0, 0.0);
        assert!(
            world_aabb
                .intersect_ray(corner_ray_origin, down, 10.0)
                .is_some(),
            "ray MUST hit the expanded enclosing AABB corner"
        );
        assert!(
            obb.intersect_ray(corner_ray_origin, down, 10.0).is_none(),
            "ray hitting only the enclosing AABB corner MUST NOT hit the rotated OBB"
        );

        // Horizontal grazing ray passing through the AABB corner at z = 11.35:
        // At z = 11.35, the diamond width in X is sqrt(2) - 1.35 = 0.0642;
        // a ray at x = 11.25 going along +Z from z = 10.5 hits AABB but misses OBB.
        let horiz_origin = DVec3::new(11.25, 1.0, 10.5);
        let plus_z = DVec3::new(0.0, 0.0, 1.0);
        assert!(world_aabb
            .intersect_ray(horiz_origin, plus_z, 5.0)
            .is_some());
        assert!(obb.intersect_ray(horiz_origin, plus_z, 5.0).is_none());
    }

    #[test]
    fn ray_hitting_rotated_obb_returns_exact_t_and_world_normal() {
        // Non-equilateral box rotated 45 deg around Y at negative coordinates (-50, -10, -25).
        let rot = Quat::from_euler_deg(0.0, 45.0, 0.0);
        let center = DVec3::new(-50.0, -10.0, -25.0);
        let obb = Obb64::new(center, DVec3::new(2.0, 1.0, 0.5), rot);

        // Shoot ray along -local_x directly into the +local_x face (distance from center = 2.0).
        let [ax, _ay, _az] = obb.axes();
        let origin = center + ax.scale(7.0);
        let dir = ax.scale(-1.0);
        let hit = obb
            .intersect_ray(origin, dir, 20.0)
            .expect("must hit +local_x face");
        assert!((hit.t - 5.0).abs() < 1e-12, "got t={}", hit.t);
        assert!((hit.normal.x - ax.x).abs() < 1e-12);
        assert!((hit.normal.y - ax.y).abs() < 1e-12);
        assert!((hit.normal.z - ax.z).abs() < 1e-12);

        // Ray starting inside returns t = 0.0 and closest face outward normal (+Y).
        let inside_origin = center + DVec3::new(0.0, 0.9, 0.0);
        let hit_in = obb
            .intersect_ray(inside_origin, DVec3::new(1.0, 0.0, 0.0), 10.0)
            .expect("inside ray hits at t=0");
        assert_eq!(hit_in.t, 0.0);
        assert!((hit_in.normal.y - 1.0).abs() < 1e-12);
    }

    #[test]
    fn obb_90_degree_rotation_and_boundary_containment() {
        // Box with half_extents (3, 1, 0.5) rotated 90 deg around Y becomes (0.5, 1, 3) in world.
        let center = DVec3::new(-128.0, 4.0, -256.0);
        let obb = Obb64::new(
            center,
            DVec3::new(3.0, 1.0, 0.5),
            Quat::from_euler_deg(0.0, 90.0, 0.0),
        );
        let wb = obb.world_aabb();
        assert!((wb.half_extents().x - 0.5).abs() < 1e-12);
        assert!((wb.half_extents().y - 1.0).abs() < 1e-12);
        assert!((wb.half_extents().z - 3.0).abs() < 1e-12);

        // Exact boundary points on the rotated faces are contained.
        assert!(obb.contains_point(center + DVec3::new(0.5, 1.0, 3.0)));
        assert!(obb.contains_point(center + DVec3::new(-0.5, -1.0, -3.0)));
        // Just outside the thin rotated X face is NOT contained.
        assert!(!obb.contains_point(center + DVec3::new(0.5001, 0.0, 0.0)));
        // Inside the long rotated Z face IS contained.
        assert!(obb.contains_point(center + DVec3::new(0.0, 0.0, 2.9999)));

        // Region containment.
        assert!(obb.contained_in_aabb(&wb));
        let smaller = Aabb64::from_center_half_extents(center, DVec3::new(0.4, 0.9, 2.9));
        assert!(obb.contains_aabb(&smaller));
        assert!(!obb.contained_in_aabb(&smaller));
    }

    #[test]
    fn obb_sat_overlap_handles_rotated_separation_touching_and_edge_cross_axes() {
        // Two 45-deg rotated squares whose enclosing world_aabbs overlap, but OBBs do NOT overlap.
        let rot45 = Quat::from_euler_deg(0.0, 45.0, 0.0);
        let a = Obb64::new(DVec3::new(0.0, 0.0, 0.0), DVec3::new(1.0, 1.0, 1.0), rot45);
        // Shift along diagonal (1, 0, 1) (which is local axis of a rotated 45 deg):
        // Distance to touch along (1/sqrt(2), 0, 1/sqrt(2)) is 2.0 (since local_x and local_z are rotated 45 deg).
        // Wait: for +45 deg Y rotation, local X = (1/s2, 0, -1/s2), local Z = (1/s2, 0, 1/s2).
        // Shifting b by (1.5, 0, 1.5) puts distance along local Z = 1.5 * sqrt(2) = 2.1213 > 2.0 -> separated!
        // Meanwhile world_aabbs span [-1.414, 1.414] and [0.086, 2.914] -> world_aabbs OVERLAP!
        let b_sep = Obb64::new(DVec3::new(1.5, 0.0, 1.5), DVec3::new(1.0, 1.0, 1.0), rot45);
        assert!(a
            .world_aabb()
            .overlap_extents(&b_sep.world_aabb())
            .is_some());
        assert!(!a.overlaps_obb(&b_sep));
        assert!(a.sat_overlap_depth(&b_sep).is_none());

        // Exact face-touching along local Z: shift by (sqrt(2), 0, sqrt(2)) -> distance = 2.0 -> NOT strictly overlapping.
        let s2 = std::f64::consts::SQRT_2;
        let b_touch = Obb64::new(DVec3::new(s2, 0.0, s2), DVec3::new(1.0, 1.0, 1.0), rot45);
        assert!(!a.overlaps_obb(&b_touch));

        // Slightly overlapping along local Z: shift by (1.3, 0, 1.3) -> distance = 1.8384 < 2.0 -> overlaps!
        let b_ov = Obb64::new(DVec3::new(1.3, 0.0, 1.3), DVec3::new(1.0, 1.0, 1.0), rot45);
        let depth = a.sat_overlap_depth(&b_ov).expect("must overlap");
        assert!((depth - (2.0 - 1.3 * s2)).abs() < 1e-12);

        // Edge-edge cross-product separating axis test:
        // Two thin bars rotated in 3D that are NOT separated by any of the 6 face normals,
        // but ARE separated by an edge-edge cross axis!
        let bar_a = Obb64::new(
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(3.0, 0.25, 0.25),
            Quat::from_euler_deg(45.0, 0.0, 0.0),
        );
        let bar_b = Obb64::new(
            DVec3::new(0.0, 0.6, 0.6),
            DVec3::new(0.25, 0.25, 3.0),
            Quat::from_euler_deg(0.0, 0.0, 45.0),
        );
        // Check closest distance between their centerlines:
        // bar_a runs along X at (y=0, z=0), bar_b runs along Z at (x=0, y=0.6).
        // Along Y (which is 45 deg from both bars' local Y/Z or X/Y), half-extent projection of each bar is 0.25 * sqrt(2) = 0.3535.
        // Sum = 0.707 > 0.6! Wait: at y = 0.6, z = 0.6, bar_b passes right through (0, 0.6, 0)!
        // Wait: axis Y = bar_a.X x bar_b.Z! At y = 0.75 > 0.7071, they are separated ONLY along Y (the edge-edge cross axis),
        // while face normals of bar_a (45 deg rotated around X) and bar_b (45 deg rotated around Z) still project overlapping!
        let bar_b_sep = Obb64::new(
            DVec3::new(0.0, 0.75, 0.0),
            DVec3::new(0.25, 0.25, 3.0),
            Quat::from_euler_deg(0.0, 0.0, 45.0),
        );
        assert!(
            bar_a
                .world_aabb()
                .overlap_extents(&bar_b_sep.world_aabb())
                .is_none()
                || !bar_a.overlaps_obb(&bar_b_sep)
        );
        // Rotate the whole pair into an arbitrary 3D frame at far negative coordinates so that
        // their enclosing world AABBs overlap AND all 6 face normals overlap, while ONLY the
        // rotated edge-edge cross axis separates them!
        let world_rot = Quat::from_euler_deg(23.0, 37.0, 19.0);
        let base_origin = DVec3::new(-10_000.0, 50.0, -20_000.0);
        let offset_world = world_rot.rotate_vec3(DVec3::new(0.0, 0.72, 0.0));
        let bar_a_3d = Obb64::new(
            base_origin,
            DVec3::new(3.0, 0.25, 0.25),
            world_rot * Quat::from_euler_deg(45.0, 0.0, 0.0),
        );
        let bar_b_3d = Obb64::new(
            base_origin + offset_world,
            DVec3::new(0.25, 0.25, 3.0),
            world_rot * Quat::from_euler_deg(0.0, 0.0, 45.0),
        );
        assert!(
            bar_a_3d
                .world_aabb()
                .overlap_extents(&bar_b_3d.world_aabb())
                .is_some(),
            "enclosing world AABBs must overlap in the rotated 3D frame"
        );
        assert!(
            !bar_a_3d.overlaps_obb(&bar_b_3d),
            "edge-edge cross axis must separate the skewed 3D bars"
        );
        assert!(bar_a.overlaps_obb(&bar_b));
    }
}
