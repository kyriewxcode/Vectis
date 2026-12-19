//! World Y up. Forward distance is positive, clip.w is either distance or 1.
//! Clip Z is reversed and finite (near = 1, far = 0).
use super::{DVec3, OrthoCamera, Vec3};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    Ortho { width: f32, height: f32 },
    Perspective { vertical_fov_deg: f32, aspect: f32 },
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Camera {
    pub position: DVec3,
    pub forward: Vec3,
    pub up: Vec3,
    pub near: f32,
    pub far: f32,
    pub projection: Projection,
}

impl From<OrthoCamera> for Camera {
    fn from(c: OrthoCamera) -> Self {
        Self {
            position: c.position,
            forward: c.forward,
            up: c.up,
            near: c.near_plane,
            far: c.far_plane,
            projection: Projection::Ortho {
                width: c.ortho_width,
                height: c.ortho_height,
            },
        }
    }
}

impl Camera {
    pub fn look_at(position: DVec3, target: DVec3, vertical_fov_deg: f32, aspect: f32) -> Self {
        let v = target - position;
        let forward = Vec3::new(v.x as f32, v.y as f32, v.z as f32).normalize();
        let up = if forward.y.abs() > 0.9999 {
            Vec3::new(0., 0., -1.)
        } else {
            Vec3::new(0., 1., 0.)
        };
        Self {
            position,
            forward,
            up,
            near: 0.25,
            far: 8192.,
            projection: Projection::Perspective {
                vertical_fov_deg,
                aspect,
            },
        }
    }

    pub fn prepare(self, height: u32, lod_pixels: f32) -> Result<Frustum, &'static str> {
        let positive = |f: f32| f.is_finite() && f > 0.;
        let n = self.near;
        let f = self.far;
        if !self.position.is_finite()
            || !positive(n)
            || !positive(f)
            || f <= n
            || !positive(lod_pixels)
            || height == 0
        {
            return Err("invalid camera position, near/far, viewport or LOD threshold");
        }
        let forward = self.forward.normalize();
        let right = forward.cross(self.up).normalize();
        let up = right.cross(forward).normalize();
        if [right, up, forward]
            .iter()
            .any(|v| !(0.999..=1.001).contains(&v.length()))
        {
            return Err("degenerate camera basis");
        }
        let (sx, sy, perspective) = match self.projection {
            Projection::Ortho { width, height } if positive(width) && positive(height) => {
                (2. / width, 2. / height, false)
            }
            Projection::Perspective {
                vertical_fov_deg,
                aspect,
            } if positive(aspect) && positive(vertical_fov_deg) && vertical_fov_deg < 180. => {
                let sy = (0.5 * vertical_fov_deg.to_radians()).tan().recip();
                (sy / aspect, sy, true)
            }
            _ => return Err("invalid projection"),
        };
        let zscale = if perspective { n } else { 1. } / (f - n);
        if ![sx, sy, zscale, zscale * f, sy * height as f32]
            .into_iter()
            .all(positive)
        {
            return Err("projection overflows");
        }
        let row = |v: Vec3, s: f32, w: f32| [v.x * s, v.y * s, v.z * s, w];
        let x = row(right, sx, 0.);
        let y = row(up, sy, 0.);
        let w = if perspective {
            row(forward, 1., 0.)
        } else {
            [0., 0., 0., 1.]
        };
        let side = |a: [f32; 4], sign: f32| std::array::from_fn(|i| w[i] + sign * a[i]);
        let planes = [
            side(x, 1.),
            side(x, -1.),
            side(y, 1.),
            side(y, -1.),
            row(forward, 1., -n),
            row(forward, -1., f),
        ];
        Ok(Frustum {
            rows: [x, y, row(forward, -zscale, zscale * f), w],
            planes,
            lod: [
                sy * height as f32,
                lod_pixels,
                n,
                if perspective { 1. } else { 0. },
            ],
        })
    }
}

/// Plane equations are relative to the eye. HLSL consumes the exact same coefficients.
#[derive(Clone, Copy, Debug)]
pub struct Frustum {
    pub rows: [[f32; 4]; 4],
    pub planes: [[f32; 4]; 6],
    /// Vertical pixels per half extent, detail cutoff, near plane and perspective flag.
    pub lod: [f32; 4],
}

pub fn dot3(p: [f32; 4], v: [f32; 3]) -> f32 {
    (p[0] * v[0] + p[1] * v[1]) + p[2] * v[2]
}

impl Frustum {
    /// Conservative separating-plane test. Allow for f32 rounding at large relative distances.
    /// A near-plane intersection always uses the detailed mesh, as does equality at cutoff.
    pub fn classify(&self, c: [f32; 3], e: [f32; 3], has_far: bool) -> Option<u32> {
        let mut closest = 0.;
        for (i, p) in self.planes.iter().copied().enumerate() {
            let a = p.map(f32::abs);
            let d = dot3(p, c) + p[3];
            let r = dot3(a, e);
            let tol = 1e-6 * (1. + dot3(a, c.map(f32::abs)) + a[3] + r);
            if d + r < -tol {
                return None;
            }
            if i == 4 {
                closest = d - r
            }
        }
        let [factor, cutoff, near, perspective] = self.lod;
        let divisor = if perspective == 1. {
            closest + near
        } else {
            1.
        };
        let span = e[0].max(e[1]).max(e[2]) * factor;
        Some(u32::from(
            has_far && closest > 0. && span < divisor * cutoff,
        ))
    }
    pub fn pixel(&self, v: [f32; 3], width: u32, height: u32) -> [f32; 3] {
        let [x, y, z, w] = self.rows.map(|p| dot3(p, v) + p[3]);
        [
            (0.5 + x * 0.5 / w) * width as f32,
            (0.5 - y * 0.5 / w) * height as f32,
            z / w,
        ]
    }
    pub fn linear_depth(&self, z: f32) -> f32 {
        let n = self.lod[2];
        let f = self.planes[5][3];
        if self.lod[3] != 0. {
            n / (z * (1. - n / f) + n / f)
        } else {
            f - z * (f - n)
        }
    }
}
