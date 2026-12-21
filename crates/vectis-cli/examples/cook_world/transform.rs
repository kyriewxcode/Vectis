//! 64-bit world transform hierarchy resolution, negative-scale factoring,
//! affine 3x3 decomposition, and exact AABB projection.

use vectis_math::{DVec3, Quat};

pub const ZERO_SCALE_EPS: f64 = 1e-6;

/// 3x3 row-major matrix (`m[row][col]`) applied as `M * v`.
pub type Mat3 = [[f64; 3]; 3];

pub const MAT3_IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

#[inline]
pub fn mat3_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
pub fn mat3_mul_vec(m: &Mat3, v: DVec3) -> DVec3 {
    DVec3::new(
        m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
        m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
        m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
    )
}

#[inline]
pub fn mat3_abs_mul_vec(m: &Mat3, v: DVec3) -> DVec3 {
    DVec3::new(
        m[0][0].abs() * v.x + m[0][1].abs() * v.y + m[0][2].abs() * v.z,
        m[1][0].abs() * v.x + m[1][1].abs() * v.y + m[1][2].abs() * v.z,
        m[2][0].abs() * v.x + m[2][1].abs() * v.y + m[2][2].abs() * v.z,
    )
}

#[inline]
pub fn mat3_from_rot_scale(rot: Quat, scale: [f64; 3]) -> Mat3 {
    let r = rot.to_mat3();
    [
        [r[0][0] * scale[0], r[0][1] * scale[1], r[0][2] * scale[2]],
        [r[1][0] * scale[0], r[1][1] * scale[1], r[1][2] * scale[2]],
        [r[2][0] * scale[0], r[2][1] * scale[1], r[2][2] * scale[2]],
    ]
}

/// Convert a proper orthonormal row-major 3x3 rotation matrix (`det = +1`)
/// to a canonical unit `Quat` using Shepperd's numerically stable branch selection.
pub fn mat3_to_quat(m: &Mat3) -> Quat {
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0; // s = 4 * w
        Quat::new(
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        )
    } else if m[0][0] >= m[1][1] && m[0][0] >= m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).max(0.0).sqrt() * 2.0; // s = 4 * x
        Quat::new(
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        )
    } else if m[1][1] >= m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).max(0.0).sqrt() * 2.0; // s = 4 * y
        Quat::new(
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        )
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).max(0.0).sqrt() * 2.0; // s = 4 * z
        Quat::new(
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        )
    };
    q.canonicalize()
}

/// Result of factoring a world linear transform into GPU-ready positive scale,
/// proper unit rotation, and an optional X-mirror flag (`diag(-1, 1, 1)` baked into mesh).
#[derive(Clone, Copy, Debug)]
pub struct FactoredTransform {
    pub rotation: Quat,
    pub scale: [f64; 3],
    pub mirrored: bool,
    pub had_shear: bool,
}

/// Direct TRS negative-scale factoring when the linear transform is already `R_world * diag(sx, sy, sz)`:
/// - Drops zero-scale (`|s_i| < 1e-6`).
/// - Even # of negatives (`sx*sy*sz > 0`): fold 180° rotation `R_fix` into `R_world' = R_world * R_fix`,
///   keep `scale = |scale| > 0`, `mirrored = false`.
/// - Odd # of negatives (`sx*sy*sz < 0`): `diag(sx, sy, sz) = R_fix * diag(|sx|, |sy|, |sz|) * diag(-1, 1, 1)`,
///   fold `R_world' = R_world * R_fix`, keep `scale = |scale| > 0`, `mirrored = true`.
#[allow(dead_code)]
pub fn factor_negative_scale(r_world: Quat, scale: [f64; 3]) -> Option<FactoredTransform> {
    if !r_world.is_finite() || !scale.iter().all(|v| v.is_finite()) {
        return None;
    }
    let mag = [scale[0].abs(), scale[1].abs(), scale[2].abs()];
    if mag[0] < ZERO_SCALE_EPS || mag[1] < ZERO_SCALE_EPS || mag[2] < ZERO_SCALE_EPS {
        return None;
    }
    let r_unit = r_world.try_normalize()?;
    let sx = scale[0] < 0.0;
    let sy = scale[1] < 0.0;
    let sz = scale[2] < 0.0;
    let mirrored = sx ^ sy ^ sz;
    // Effective sign triple for proper rotation R_fix:
    // If mirrored, flip X sign so (-sign_x, sign_y, sign_z) has product +1.
    let rx = if mirrored { !sx } else { sx };
    let r_fix = match (rx, sy, sz) {
        (false, false, false) => Quat::IDENTITY,             // (+1, +1, +1)
        (false, true, true) => Quat::new(1.0, 0.0, 0.0, 0.0), // (+1, -1, -1) = 180° X
        (true, false, true) => Quat::new(0.0, 1.0, 0.0, 0.0), // (-1, +1, -1) = 180° Y
        (true, true, false) => Quat::new(0.0, 0.0, 1.0, 0.0), // (-1, -1, +1) = 180° Z
        _ => unreachable!("sign product is guaranteed +1"),
    };
    let rotation = (r_unit * r_fix).canonicalize();
    Some(FactoredTransform {
        rotation,
        scale: mag,
        mirrored,
        had_shear: false,
    })
}

/// Decompose an arbitrary `f64` 3x3 world linear matrix `A = A_parent * R_local * S_local`
/// into `R_final * diag(mag) * (diag(-1, 1, 1) if mirrored else I)`.
///
/// Exact to machine precision whenever the columns of `A` are orthogonal (which includes
/// ALL combinations of rotations, uniform scales, commuting non-uniform scales, and
/// parent/child reflections in any order!). If minor shear exists from non-commuting
/// parent non-uniform scale + child rotation, orthonormalizes via Gram-Schmidt so `R_final`
/// is always a valid proper rotation with `det = +1`.
pub fn decompose_world_affine(a: &Mat3) -> Option<FactoredTransform> {
    if !a.iter().flatten().all(|v| v.is_finite()) {
        return None;
    }
    let c0 = DVec3::new(a[0][0], a[1][0], a[2][0]);
    let c1 = DVec3::new(a[0][1], a[1][1], a[2][1]);
    let c2 = DVec3::new(a[0][2], a[1][2], a[2][2]);

    let sx = c0.length();
    let sy = c1.length();
    let sz = c2.length();
    if sx < ZERO_SCALE_EPS || sy < ZERO_SCALE_EPS || sz < ZERO_SCALE_EPS {
        return None;
    }

    let mut u0 = c0.scale(1.0 / sx);
    let mut u1 = c1.scale(1.0 / sy);
    let mut u2 = c2.scale(1.0 / sz);

    let det = u0.dot(u1.cross(u2));
    if det.abs() < ZERO_SCALE_EPS {
        return None;
    }

    let mirrored = det < 0.0;
    if mirrored {
        // Right-multiply by diag(-1, 1, 1) -> negates column 0 so det becomes +|det|.
        u0 = -u0;
    }

    let shear_metric = u0.dot(u1).abs() + u1.dot(u2).abs() + u2.dot(u0).abs();
    let had_shear = shear_metric > 1e-4;
    if shear_metric > 1e-10 {
        // Modified Gram-Schmidt orthonormalization preserving handedness (+1).
        u1 = (u1 - u0.scale(u0.dot(u1))).try_normalize()?;
        u2 = u0.cross(u1).try_normalize()?;
    }

    let rot_mat: Mat3 = [
        [u0.x, u1.x, u2.x],
        [u0.y, u1.y, u2.y],
        [u0.z, u1.z, u2.z],
    ];
    let rotation = mat3_to_quat(&rot_mat);
    Some(FactoredTransform {
        rotation,
        scale: [sx, sy, sz],
        mirrored,
        had_shear,
    })
}

/// Convert a canonicalized `f64` unit quaternion to canonicalized `f32` `[x, y, z, w]`.
pub fn quat_to_f32_canonical(q: Quat) -> [f32; 4] {
    let c = q.canonicalize();
    if c.is_identity() {
        return [0.0, 0.0, 0.0, 1.0];
    }
    let clean = |v: f32| if v == 0.0 { 0.0 } else { v };
    let out = [
        clean(c.x as f32),
        clean(c.y as f32),
        clean(c.z as f32),
        clean(c.w as f32),
    ];
    let len = (out[0] * out[0] + out[1] * out[1] + out[2] * out[2] + out[3] * out[3]).sqrt();
    if len > 0.0 && (len - 1.0).abs() > 1e-6 {
        [out[0] / len, out[1] / len, out[2] / len, out[3] / len]
    } else {
        out
    }
}

/// Compute exact `f64` world-space AABB `(world_center, world_half_extent)` for a mesh
/// with cooked local bounds `[local_min, local_max]` rendered at `(world_pos, rotation, scale)`.
#[inline]
pub fn compute_world_aabb(
    world_pos: DVec3,
    rotation: Quat,
    scale: [f64; 3],
    local_min: [f32; 3],
    local_max: [f32; 3],
) -> (DVec3, DVec3) {
    let lo = DVec3::new(local_min[0] as f64, local_min[1] as f64, local_min[2] as f64);
    let hi = DVec3::new(local_max[0] as f64, local_max[1] as f64, local_max[2] as f64);
    let local_center = (lo + hi).scale(0.5);
    let local_half = (hi - lo).scale(0.5);
    let m = mat3_from_rot_scale(rotation, scale);
    let center = world_pos + mat3_mul_vec(&m, local_center);
    let extent = mat3_abs_mul_vec(&m, local_half);
    (center, extent)
}
