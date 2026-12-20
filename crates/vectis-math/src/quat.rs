//! 64-bit (`Quat`) and 32-bit (`Quat32`) Hamilton unit quaternions (`[x, y, z, w]`)
//! for right-handed Y-up 3D orientations.

use std::ops::Mul;

use serde::{Deserialize, Serialize};

use crate::{DVec3, Vec3};

const NORM_EPS: f64 = 1e-12;
const NORM_EPS_F32: f32 = 1e-6;

/// Right-handed 64-bit quaternion stored as `(x, y, z, w)` matching glTF, Jolt, and HLSL layouts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quat {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub w: f64,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline]
    pub const fn new(x: f64, y: f64, z: f64, w: f64) -> Self {
        Self { x, y, z, w }
    }

    #[inline]
    pub const fn from_xyzw(xyzw: [f64; 4]) -> Self {
        Self {
            x: xyzw[0],
            y: xyzw[1],
            z: xyzw[2],
            w: xyzw[3],
        }
    }

    #[inline]
    pub const fn to_xyzw(self) -> [f64; 4] {
        [self.x, self.y, self.z, self.w]
    }

    #[inline]
    pub const fn from_f32_xyzw(xyzw: [f32; 4]) -> Self {
        Self {
            x: xyzw[0] as f64,
            y: xyzw[1] as f64,
            z: xyzw[2] as f64,
            w: xyzw[3] as f64,
        }
    }

    #[inline]
    pub fn to_f32_xyzw(self) -> [f32; 4] {
        let q = self.normalize();
        [q.x as f32, q.y as f32, q.z as f32, q.w as f32]
    }

    #[inline]
    pub fn to_f32(self) -> Quat32 {
        Quat32::from_xyzw(self.to_f32_xyzw())
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }

    #[inline]
    pub fn length_squared(self) -> f64 {
        self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
    }

    #[inline]
    pub fn length(self) -> f64 {
        self.length_squared().sqrt()
    }

    /// Normalize to unit length, returning `None` if non-finite or degenerate (`length < 1e-12`).
    #[inline]
    pub fn try_normalize(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }
        let len = self.length();
        if !len.is_finite() || len < NORM_EPS {
            return None;
        }
        let inv = 1.0 / len;
        Some(Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
            w: self.w * inv,
        })
    }

    /// Normalize to unit length, falling back to [`Quat::IDENTITY`] if degenerate.
    #[inline]
    pub fn normalize(self) -> Self {
        self.try_normalize().unwrap_or(Self::IDENTITY)
    }

    /// Return the unique canonical representative of this unit rotation (eliminating `-0.0`
    /// and choosing the hemisphere where the first non-zero component of `(w, x, y, z)` is positive),
    /// ensuring `q` and `-q` serialize and hash identically.
    pub fn canonicalize(self) -> Self {
        let q = self.normalize();
        let clean = |v: f64| if v == 0.0 { 0.0 } else { v };
        let (x, y, z, w) = (clean(q.x), clean(q.y), clean(q.z), clean(q.w));
        let negate =
            w < 0.0 || (w == 0.0 && (x < 0.0 || (x == 0.0 && (y < 0.0 || (y == 0.0 && z < 0.0)))));
        if negate {
            Self {
                x: clean(-x),
                y: clean(-y),
                z: clean(-z),
                w: clean(-w),
            }
        } else {
            Self { x, y, z, w }
        }
    }

    /// Exact bit-level check for canonical identity `[0, 0, 0, 1]`.
    #[inline]
    pub fn is_identity(self) -> bool {
        self.x == 0.0 && self.y == 0.0 && self.z == 0.0 && self.w == 1.0
    }

    /// Check whether this quaternion represents the identity rotation within `eps`
    /// (treating both `+w` and `-w` as equivalent).
    #[inline]
    pub fn is_near_identity(self, eps: f64) -> bool {
        let Some(q) = self.try_normalize() else {
            return false;
        };
        q.x.abs() <= eps && q.y.abs() <= eps && q.z.abs() <= eps && (q.w.abs() - 1.0).abs() <= eps
    }

    /// Construct a unit rotation around `axis` by `angle_rad` (right-hand rule).
    /// Returns `None` if `axis` is zero or non-finite, or `angle_rad` is non-finite.
    pub fn try_from_axis_angle(axis: DVec3, angle_rad: f64) -> Option<Self> {
        if !angle_rad.is_finite() {
            return None;
        }
        let unit = axis.try_normalize()?;
        let half = 0.5 * angle_rad;
        let (s, c) = half.sin_cos();
        Some(Self {
            x: unit.x * s,
            y: unit.y * s,
            z: unit.z * s,
            w: c,
        })
    }

    /// Construct a unit rotation around `axis` by `angle_rad` (right-hand rule),
    /// falling back to [`Quat::IDENTITY`] if `axis` is degenerate.
    pub fn from_axis_angle(axis: DVec3, angle_rad: f64) -> Self {
        Self::try_from_axis_angle(axis, angle_rad).unwrap_or(Self::IDENTITY)
    }

    /// Construct from Euler angles in radians using intrinsic YXZ order
    /// (`q = q_y(yaw_y) * q_x(pitch_x) * q_z(roll_z)`).
    pub fn from_euler_rad(pitch_x_rad: f64, yaw_y_rad: f64, roll_z_rad: f64) -> Self {
        let qy = Self::from_axis_angle(DVec3::UNIT_Y, yaw_y_rad);
        let qx = Self::from_axis_angle(DVec3::UNIT_X, pitch_x_rad);
        let qz = Self::from_axis_angle(DVec3::UNIT_Z, roll_z_rad);
        qy.mul(qx).mul(qz).normalize()
    }

    /// Construct from Euler angles in degrees using intrinsic YXZ order
    /// (`q = q_y(yaw_y_deg) * q_x(pitch_x_deg) * q_z(roll_z_deg)`).
    pub fn from_euler_deg(pitch_x_deg: f64, yaw_y_deg: f64, roll_z_deg: f64) -> Self {
        Self::from_euler_rad(
            pitch_x_deg.to_radians(),
            yaw_y_deg.to_radians(),
            roll_z_deg.to_radians(),
        )
    }

    #[inline]
    pub const fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    #[inline]
    pub fn inverse(self) -> Self {
        let len_sq = self.length_squared();
        if !len_sq.is_finite() || len_sq < NORM_EPS * NORM_EPS {
            Self::IDENTITY
        } else {
            let inv = 1.0 / len_sq;
            Self {
                x: -self.x * inv,
                y: -self.y * inv,
                z: -self.z * inv,
                w: self.w * inv,
            }
        }
    }

    #[inline]
    pub fn dot(self, rhs: Self) -> f64 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    /// Hamilton quaternion product `self * rhs` (applies `rhs` first, then `self`).
    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    /// Rotate a 64-bit 3D vector by this unit quaternion (`q * (v, 0) * q^-1`).
    #[inline]
    pub fn rotate_vec3(self, v: DVec3) -> DVec3 {
        if self.is_identity() {
            return v;
        }
        let qv = DVec3::new(self.x, self.y, self.z);
        let t = qv.cross(v).scale(2.0);
        v + t.scale(self.w) + qv.cross(t)
    }

    /// Rotate a 64-bit 3D vector by the inverse of this unit quaternion (`q^-1 * (v, 0) * q`).
    #[inline]
    pub fn inverse_rotate_vec3(self, v: DVec3) -> DVec3 {
        if self.is_identity() {
            return v;
        }
        self.conjugate().rotate_vec3(v)
    }

    /// Rotate a 32-bit 3D vector using 64-bit intermediate precision.
    #[inline]
    pub fn rotate_vec3_f32(self, v: Vec3) -> Vec3 {
        let r = self.rotate_vec3(DVec3::new(v.x as f64, v.y as f64, v.z as f64));
        Vec3::new(r.x as f32, r.y as f32, r.z as f32)
    }

    /// Return the three orthonormal rotated basis vectors `(axis_x, axis_y, axis_z)`.
    #[inline]
    pub fn basis_axes(self) -> (DVec3, DVec3, DVec3) {
        if self.is_identity() {
            return (DVec3::UNIT_X, DVec3::UNIT_Y, DVec3::UNIT_Z);
        }
        let q = self.normalize();
        let xx = q.x * q.x;
        let yy = q.y * q.y;
        let zz = q.z * q.z;
        let xy = q.x * q.y;
        let xz = q.x * q.z;
        let yz = q.y * q.z;
        let wx = q.w * q.x;
        let wy = q.w * q.y;
        let wz = q.w * q.z;

        let ax = DVec3::new(1.0 - 2.0 * (yy + zz), 2.0 * (xy + wz), 2.0 * (xz - wy));
        let ay = DVec3::new(2.0 * (xy - wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz + wx));
        let az = DVec3::new(2.0 * (xz + wy), 2.0 * (yz - wx), 1.0 - 2.0 * (xx + yy));
        (ax, ay, az)
    }

    /// Return a row-major 3x3 rotation matrix `M` such that `M * v == self.rotate_vec3(v)`.
    #[inline]
    pub fn to_mat3(self) -> [[f64; 3]; 3] {
        let (ax, ay, az) = self.basis_axes();
        [[ax.x, ay.x, az.x], [ax.y, ay.y, az.y], [ax.z, ay.z, az.z]]
    }

    /// Return a row-major f32 3x3 rotation matrix for GPU upload.
    #[inline]
    pub fn to_mat3_f32(self) -> [[f32; 3]; 3] {
        let m = self.to_mat3();
        [
            [m[0][0] as f32, m[0][1] as f32, m[0][2] as f32],
            [m[1][0] as f32, m[1][1] as f32, m[1][2] as f32],
            [m[2][0] as f32, m[2][1] as f32, m[2][2] as f32],
        ]
    }

    /// Shortest-path spherical linear interpolation between `self` and `other` at `t` in `[0, 1]`.
    pub fn slerp(self, other: Self, t: f64) -> Self {
        let a = self.normalize();
        let mut b = other.normalize();
        let mut dot = a.dot(b);
        if dot < 0.0 {
            b = Self::new(-b.x, -b.y, -b.z, -b.w);
            dot = -dot;
        }
        let dot = dot.clamp(0.0, 1.0);
        if dot > 1.0 - 1e-6 {
            return Self::new(
                a.x + t * (b.x - a.x),
                a.y + t * (b.y - a.y),
                a.z + t * (b.z - a.z),
                a.w + t * (b.w - a.w),
            )
            .normalize();
        }
        let theta = dot.acos();
        let sin_theta = theta.sin();
        let wa = ((1.0 - t) * theta).sin() / sin_theta;
        let wb = (t * theta).sin() / sin_theta;
        Self::new(
            wa * a.x + wb * b.x,
            wa * a.y + wb * b.y,
            wa * a.z + wb * b.z,
            wa * a.w + wb * b.w,
        )
        .normalize()
    }
}

impl Mul for Quat {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Quat::mul(self, rhs)
    }
}

/// 32-bit quaternion `(x, y, z, w)` for GPU instance buffers and render interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Quat32 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat32 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat32 {
    pub const IDENTITY: Self = Self {
        x: 0.0,
        y: 0.0,
        z: 0.0,
        w: 1.0,
    };

    #[inline]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[inline]
    pub const fn from_xyzw(xyzw: [f32; 4]) -> Self {
        Self {
            x: xyzw[0],
            y: xyzw[1],
            z: xyzw[2],
            w: xyzw[3],
        }
    }

    #[inline]
    pub const fn to_xyzw(self) -> [f32; 4] {
        [self.x, self.y, self.z, self.w]
    }

    #[inline]
    pub const fn to_f64(self) -> Quat {
        Quat::from_f32_xyzw(self.to_xyzw())
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite() && self.z.is_finite() && self.w.is_finite()
    }

    #[inline]
    pub fn length(self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w).sqrt()
    }

    #[inline]
    pub fn try_normalize(self) -> Option<Self> {
        if !self.is_finite() {
            return None;
        }
        let len = self.length();
        if !len.is_finite() || len < NORM_EPS_F32 {
            return None;
        }
        let inv = 1.0 / len;
        Some(Self {
            x: self.x * inv,
            y: self.y * inv,
            z: self.z * inv,
            w: self.w * inv,
        })
    }

    #[inline]
    pub fn normalize(self) -> Self {
        self.try_normalize().unwrap_or(Self::IDENTITY)
    }

    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle_rad: f32) -> Self {
        Quat::from_axis_angle(
            DVec3::new(axis.x as f64, axis.y as f64, axis.z as f64),
            angle_rad as f64,
        )
        .to_f32()
    }

    #[inline]
    pub fn from_euler_deg(pitch_x_deg: f32, yaw_y_deg: f32, roll_z_deg: f32) -> Self {
        Quat::from_euler_deg(pitch_x_deg as f64, yaw_y_deg as f64, roll_z_deg as f64).to_f32()
    }

    #[inline]
    pub const fn conjugate(self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
            z: -self.z,
            w: self.w,
        }
    }

    #[allow(clippy::should_implement_trait)]
    #[inline]
    pub fn mul(self, rhs: Self) -> Self {
        Self {
            x: self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            y: self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            z: self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            w: self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        }
    }

    #[inline]
    pub fn rotate_vec3(self, v: Vec3) -> Vec3 {
        let qv = Vec3::new(self.x, self.y, self.z);
        let cross1 = qv.cross(v);
        let t = Vec3::new(2.0 * cross1.x, 2.0 * cross1.y, 2.0 * cross1.z);
        let cross2 = qv.cross(t);
        Vec3::new(
            v.x + self.w * t.x + cross2.x,
            v.y + self.w * t.y + cross2.y,
            v.z + self.w * t.z + cross2.z,
        )
    }

    #[inline]
    pub fn to_mat3(self) -> [[f32; 3]; 3] {
        self.to_f64().to_mat3_f32()
    }

    #[inline]
    pub fn slerp(self, other: Self, t: f32) -> Self {
        self.to_f64().slerp(other.to_f64(), t as f64).to_f32()
    }
}

impl Mul for Quat32 {
    type Output = Self;

    #[inline]
    fn mul(self, rhs: Self) -> Self::Output {
        Quat32::mul(self, rhs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx_vec3(a: DVec3, b: DVec3, eps: f64) {
        assert!(
            (a.x - b.x).abs() <= eps && (a.y - b.y).abs() <= eps && (a.z - b.z).abs() <= eps,
            "expected {b:?}, got {a:?} (eps={eps})"
        );
    }

    #[test]
    fn quat_identity_and_normalization() {
        let id = Quat::identity();
        assert!(id.is_identity());
        assert!(id.is_near_identity(1e-12));
        assert_eq!(id.to_xyzw(), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(id.to_f32_xyzw(), [0.0, 0.0, 0.0, 1.0]);

        let unnorm = Quat::new(0.0, 2.0, 0.0, 2.0);
        let n = unnorm.try_normalize().unwrap();
        assert!((n.length() - 1.0).abs() < 1e-12);
        assert!(Quat::new(0.0, 0.0, 0.0, 0.0).try_normalize().is_none());
        assert!(Quat::new(f64::NAN, 0.0, 0.0, 1.0).try_normalize().is_none());

        // q and -q canonicalize identically.
        let q = Quat::from_axis_angle(DVec3::UNIT_Y, std::f64::consts::FRAC_PI_4);
        let neg_q = Quat::new(-q.x, -q.y, -q.z, -q.w);
        assert_eq!(q.canonicalize(), neg_q.canonicalize());
        assert!(Quat::new(0.0, 0.0, 0.0, -1.0).is_near_identity(1e-12));
    }

    #[test]
    fn quat_axis_angle_euler_mul_and_mat3_consistency() {
        // +90 deg around +Y maps +Z -> +X and +X -> -Z (right-handed Y-up).
        let qy90 = Quat::from_axis_angle(DVec3::UNIT_Y, std::f64::consts::FRAC_PI_2);
        approx_vec3(qy90.rotate_vec3(DVec3::UNIT_Z), DVec3::UNIT_X, 1e-12);
        approx_vec3(
            qy90.rotate_vec3(DVec3::UNIT_X),
            DVec3::new(0.0, 0.0, -1.0),
            1e-12,
        );
        approx_vec3(qy90.rotate_vec3(DVec3::UNIT_Y), DVec3::UNIT_Y, 1e-12);

        // 45 deg around Y composed twice equals 90 deg around Y.
        let qy45 = Quat::from_euler_deg(0.0, 45.0, 0.0);
        let composed = qy45 * qy45;
        let v = DVec3::new(3.5, -2.25, 7.0);
        approx_vec3(composed.rotate_vec3(v), qy90.rotate_vec3(v), 1e-12);

        // Arbitrary Euler rotation matches row-major to_mat3 multiplication and inverse_rotate_vec3.
        let q = Quat::from_euler_deg(27.5, -63.0, 14.25);
        let m = q.to_mat3();
        let mv = DVec3::new(
            m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
            m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
            m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
        );
        let qv = q.rotate_vec3(v);
        approx_vec3(mv, qv, 1e-12);
        approx_vec3(q.inverse_rotate_vec3(qv), v, 1e-12);

        // f32 quaternion parity.
        let q32 = q.to_f32();
        let v32 = Vec3::new(v.x as f32, v.y as f32, v.z as f32);
        let rv32 = q32.rotate_vec3(v32);
        assert!((rv32.x - qv.x as f32).abs() < 1e-4);
        assert!((rv32.y - qv.y as f32).abs() < 1e-4);
        assert!((rv32.z - qv.z as f32).abs() < 1e-4);
    }

    #[test]
    fn quat_slerp_shortest_path_and_endpoints() {
        let a = Quat::identity();
        let b = Quat::from_euler_deg(0.0, 90.0, 0.0);
        let mid = a.slerp(b, 0.5);
        let expected_mid = Quat::from_euler_deg(0.0, 45.0, 0.0);
        approx_vec3(
            mid.rotate_vec3(DVec3::UNIT_X),
            expected_mid.rotate_vec3(DVec3::UNIT_X),
            1e-12,
        );

        // Antipodal representation -b must still take shortest path to 45 deg, not 225 deg!
        let neg_b = Quat::new(-b.x, -b.y, -b.z, -b.w);
        let mid_antipodal = a.slerp(neg_b, 0.5);
        approx_vec3(
            mid_antipodal.rotate_vec3(DVec3::UNIT_X),
            expected_mid.rotate_vec3(DVec3::UNIT_X),
            1e-12,
        );

        // Endpoints and near-identical fallback.
        approx_vec3(
            a.slerp(b, 0.0).rotate_vec3(DVec3::UNIT_X),
            DVec3::UNIT_X,
            1e-12,
        );
        approx_vec3(
            a.slerp(b, 1.0).rotate_vec3(DVec3::UNIT_X),
            b.rotate_vec3(DVec3::UNIT_X),
            1e-12,
        );
        let near = Quat::from_euler_deg(0.0, 1e-5, 0.0);
        let mid_near = a.slerp(near, 0.5);
        assert!((mid_near.length() - 1.0).abs() < 1e-12);
    }
}
