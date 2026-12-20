//! Lossless raw attachments, and explicit display transforms for diagnostic PNGs.
use anyhow::{ensure, Result};
use vectis_math::{Aabb64, Camera, ChunkCoord, DVec3, Frustum, Obb64, Quat};
use vectis_protocol::{PhysicsContact, SnapshotEntityRecord};

pub const CELL: [u8; 4] = [41, 196, 255, 255];
pub const ENTITY: [u8; 4] = [255, 207, 69, 255];
pub const NODE: [u8; 4] = [196, 98, 255, 255];
pub const OBB_COLLIDER: [u8; 4] = [82, 255, 168, 255];
pub const STATIC_COLLIDER: [u8; 4] = [94, 180, 255, 255];
pub const CAPSULE: [u8; 4] = [255, 138, 76, 255];
pub const WHEEL: [u8; 4] = [245, 245, 110, 255];
pub const CONTACT_POINT: [u8; 4] = [255, 64, 96, 255];
pub const CONTACT_NORMAL: [u8; 4] = [255, 96, 224, 255];

/// Collision debug wireframe primitive (M13 OBB/ramp/contacts, M15 wheel, M16 capsule).
#[derive(Clone, Debug, PartialEq)]
pub enum DebugShape {
    /// Oriented box collider (dynamic rigid body or tilted static ramp).
    Obb {
        center: DVec3,
        half_extents: DVec3,
        rotation: [f64; 4],
        is_static: bool,
    },
    /// Arbitrary convex/wedge ramp or static collision edge list.
    WireMesh {
        vertices: Vec<DVec3>,
        edges: Vec<[u32; 2]>,
        color: [u8; 4],
    },
    /// Capsule aligned along local Y axis (`height = 2 * half_height + 2 * radius`), rotated by `rotation`.
    Capsule {
        center: DVec3,
        half_height: f64,
        radius: f64,
        rotation: [f64; 4],
    },
    /// Vehicle wheel rim cylinder (local X = axle) and suspension ray.
    Wheel {
        hub_center: DVec3,
        rotation: [f64; 4],
        radius: f64,
        half_width: f64,
        suspension_anchor: DVec3,
        contact_point: Option<DVec3>,
    },
    /// Contact point marker and outward surface normal arrow.
    Contact {
        point: DVec3,
        normal: DVec3,
        depth: f64,
    },
}

/// Optional collision debug wireframe payload. Empty by default (0 ms overhead when disabled).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CollisionDebugData {
    pub shapes: Vec<DebugShape>,
}

impl CollisionDebugData {
    pub fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }

    pub fn clear(&mut self) {
        self.shapes.clear();
    }

    pub fn push_obb(&mut self, obb: Obb64, is_static: bool) {
        self.shapes.push(DebugShape::Obb {
            center: obb.center,
            half_extents: obb.half_extents,
            rotation: obb.orientation.to_xyzw(),
            is_static,
        });
    }

    pub fn push_contacts(&mut self, contacts: &[PhysicsContact]) {
        for c in contacts {
            self.shapes.push(DebugShape::Contact {
                point: c.point,
                normal: c.normal,
                depth: c.penetration_depth,
            });
        }
    }

    pub fn from_contacts(contacts: &[PhysicsContact]) -> Self {
        let mut data = Self::default();
        data.push_contacts(contacts);
        data
    }

    pub fn push_entity_obbs(
        &mut self,
        entities: &[SnapshotEntityRecord],
        rotations: Option<&BTreeMap<String, [f64; 4]>>,
        is_static: bool,
    ) {
        for e in entities {
            let rotation = rotations
                .and_then(|m| m.get(&e.entity_id).copied())
                .unwrap_or(vectis_protocol::IDENTITY_ROTATION_XYZW);
            self.shapes.push(DebugShape::Obb {
                center: e.position,
                half_extents: e.half_extents,
                rotation,
                is_static,
            });
        }
    }
}

fn push_obb_segments(
    obb: &Obb64,
    camera_pos: DVec3,
    color: [u8; 4],
    out: &mut Vec<([f32; 3], [f32; 3], [u8; 4])>,
) {
    let corners = obb.corners().map(|p| (p - camera_pos).to_f32_array());
    for i in 0..8 {
        for mask in [1, 2, 4] {
            if i & mask == 0 {
                out.push((corners[i], corners[i | mask], color));
            }
        }
    }
}

/// Expand collision debug shapes into camera-relative 3D line segments `(a, b, rgba8)`.
/// Shared by CPU `WireframeBounds` rasterization and optional interactive debug overlays.
pub fn emit_collision_segments(
    data: &CollisionDebugData,
    camera_pos: DVec3,
    out: &mut Vec<([f32; 3], [f32; 3], [u8; 4])>,
) {
    const RING: usize = 16;
    const ARC: usize = 8;
    let to_cam = |p: DVec3| (p - camera_pos).to_f32_array();
    for shape in &data.shapes {
        match shape {
            DebugShape::Obb {
                center,
                half_extents,
                rotation,
                is_static,
            } => {
                let obb = Obb64::new(*center, *half_extents, Quat::from_xyzw(*rotation));
                let color = if *is_static {
                    STATIC_COLLIDER
                } else {
                    OBB_COLLIDER
                };
                push_obb_segments(&obb, camera_pos, color, out);
            }
            DebugShape::WireMesh {
                vertices,
                edges,
                color,
            } => {
                let rel: Vec<[f32; 3]> = vertices.iter().map(|&p| to_cam(p)).collect();
                for &[a, b] in edges {
                    if let (Some(&pa), Some(&pb)) = (rel.get(a as usize), rel.get(b as usize)) {
                        out.push((pa, pb, *color));
                    }
                }
            }
            DebugShape::Capsule {
                center,
                half_height,
                radius,
                rotation,
            } => {
                let q = Quat::from_xyzw(*rotation).normalize();
                let xform = |local: DVec3| to_cam(*center + q.rotate_vec3(local));
                let r = radius.max(0.0);
                let hh = half_height.max(0.0);
                for &sign in &[-1.0_f64, 1.0_f64] {
                    let y = sign * hh;
                    for i in 0..RING {
                        let a0 = (i as f64) * std::f64::consts::TAU / RING as f64;
                        let a1 = ((i + 1) as f64) * std::f64::consts::TAU / RING as f64;
                        let p0 = xform(DVec3::new(r * a0.cos(), y, r * a0.sin()));
                        let p1 = xform(DVec3::new(r * a1.cos(), y, r * a1.sin()));
                        out.push((p0, p1, CAPSULE));
                    }
                    // Two orthogonal hemisphere meridian arcs per cap.
                    for i in 0..ARC {
                        let t0 = (i as f64) * std::f64::consts::PI / ARC as f64;
                        let t1 = ((i + 1) as f64) * std::f64::consts::PI / ARC as f64;
                        let (c0, s0) = (t0.cos(), t0.sin());
                        let (c1, s1) = (t1.cos(), t1.sin());
                        out.push((
                            xform(DVec3::new(r * c0, y + sign * r * s0, 0.0)),
                            xform(DVec3::new(r * c1, y + sign * r * s1, 0.0)),
                            CAPSULE,
                        ));
                        out.push((
                            xform(DVec3::new(0.0, y + sign * r * s0, r * c0)),
                            xform(DVec3::new(0.0, y + sign * r * s1, r * c1)),
                            CAPSULE,
                        ));
                    }
                }
                for (dx, dz) in [(r, 0.0), (-r, 0.0), (0.0, r), (0.0, -r)] {
                    out.push((
                        xform(DVec3::new(dx, -hh, dz)),
                        xform(DVec3::new(dx, hh, dz)),
                        CAPSULE,
                    ));
                }
            }
            DebugShape::Wheel {
                hub_center,
                rotation,
                radius,
                half_width,
                suspension_anchor,
                contact_point,
            } => {
                let q = Quat::from_xyzw(*rotation).normalize();
                let xform = |local: DVec3| to_cam(*hub_center + q.rotate_vec3(local));
                let r = radius.max(0.0);
                let hw = half_width.max(0.0);
                for &side in &[-hw, hw] {
                    for i in 0..RING {
                        let a0 = (i as f64) * std::f64::consts::TAU / RING as f64;
                        let a1 = ((i + 1) as f64) * std::f64::consts::TAU / RING as f64;
                        let p0 = xform(DVec3::new(side, r * a0.sin(), r * a0.cos()));
                        let p1 = xform(DVec3::new(side, r * a1.sin(), r * a1.cos()));
                        out.push((p0, p1, WHEEL));
                    }
                }
                for k in 0..4 {
                    let a = (k as f64) * std::f64::consts::FRAC_PI_2;
                    let (sy, cz) = (r * a.sin(), r * a.cos());
                    out.push((
                        xform(DVec3::new(-hw, sy, cz)),
                        xform(DVec3::new(hw, sy, cz)),
                        WHEEL,
                    ));
                }
                out.push((
                    xform(DVec3::new(hw, -r, 0.0)),
                    xform(DVec3::new(hw, r, 0.0)),
                    WHEEL,
                ));
                out.push((
                    xform(DVec3::new(hw, 0.0, -r)),
                    xform(DVec3::new(hw, 0.0, r)),
                    WHEEL,
                ));
                let end = contact_point
                    .unwrap_or_else(|| *hub_center - q.rotate_vec3(DVec3::UNIT_Y).scale(r));
                let ray_color = if contact_point.is_some() {
                    CONTACT_POINT
                } else {
                    CELL
                };
                out.push((to_cam(*suspension_anchor), to_cam(end), ray_color));
            }
            DebugShape::Contact {
                point,
                normal,
                depth,
            } => {
                let arm = 0.08;
                for axis in [DVec3::UNIT_X, DVec3::UNIT_Y, DVec3::UNIT_Z] {
                    let d = axis.scale(arm);
                    out.push((to_cam(*point - d), to_cam(*point + d), CONTACT_POINT));
                }
                if let Some(n) = normal.try_normalize() {
                    let len = 0.35 + depth.max(0.0);
                    let tip = *point + n.scale(len);
                    out.push((to_cam(*point), to_cam(tip), CONTACT_NORMAL));
                    let ref_axis = if n.y.abs() < 0.9 {
                        DVec3::UNIT_Y
                    } else {
                        DVec3::UNIT_X
                    };
                    if let Some(side) = n.cross(ref_axis).try_normalize() {
                        let back = tip - n.scale(0.08);
                        out.push((to_cam(tip), to_cam(back + side.scale(0.05)), CONTACT_NORMAL));
                        out.push((to_cam(tip), to_cam(back - side.scale(0.05)), CONTACT_NORMAL));
                    }
                }
            }
        }
    }
}

pub fn bounds(
    entities: &[SnapshotEntityRecord],
    cells: &[ChunkCoord],
    side: f64,
    camera: Camera,
    width: u32,
    height: u32,
    tree_depth: Option<usize>,
) -> Result<Vec<u8>> {
    bounds_with_debug(
        entities, None, None, cells, side, camera, width, height, tree_depth,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn bounds_with_debug(
    entities: &[SnapshotEntityRecord],
    rotations: Option<&BTreeMap<String, [f64; 4]>>,
    collision: Option<&CollisionDebugData>,
    cells: &[ChunkCoord],
    side: f64,
    camera: Camera,
    width: u32,
    height: u32,
    tree_depth: Option<usize>,
) -> Result<Vec<u8>> {
    ensure!(
        width > 0 && height > 0 && (width as u64 * height as u64) <= 33_554_432,
        "invalid diagnostic resolution"
    );
    let frustum = camera.prepare(height, 1.).map_err(anyhow::Error::msg)?;
    let mut pixels = [11, 17, 29, 255].repeat((width * height) as usize);
    let mut draw = |a: Aabb64, color: [u8; 4]| {
        let v: [[f32; 3]; 8] = std::array::from_fn(|i| {
            let p = DVec3::new(
                if i & 1 == 0 { a.min.x } else { a.max.x },
                if i & 2 == 0 { a.min.y } else { a.max.y },
                if i & 4 == 0 { a.min.z } else { a.max.z },
            );
            (p - camera.position).to_f32_array()
        });
        for i in 0..8 {
            for mask in [1, 2, 4] {
                if i & mask == 0 {
                    line(
                        &mut pixels,
                        [width, height],
                        &frustum,
                        v[i],
                        v[i | mask],
                        color,
                    );
                }
            }
        }
    };
    if let Some(limit) = tree_depth {
        for (_, a) in vectis_spatial::diagnostic_tree(entities, limit) {
            draw(a, NODE);
        }
    }
    for &cell in cells {
        let min = cell.origin(side);
        draw(
            Aabb64 {
                min,
                max: min + DVec3::new(side, 0., side),
            },
            CELL,
        );
    }
    for e in entities {
        draw(e.aabb, ENTITY);
    }
    let mut extra = Vec::new();
    if let Some(rot_map) = rotations {
        for e in entities {
            if let Some(&raw) = rot_map.get(&e.entity_id) {
                let q = Quat::from_xyzw(raw);
                if !q.is_near_identity(1e-9) {
                    let obb = Obb64::new(e.position, e.half_extents, q);
                    push_obb_segments(&obb, camera.position, OBB_COLLIDER, &mut extra);
                }
            }
        }
    }
    if let Some(dbg) = collision.filter(|d| !d.is_empty()) {
        emit_collision_segments(dbg, camera.position, &mut extra);
    }
    for (a, b, color) in extra {
        line(&mut pixels, [width, height], &frustum, a, b, color);
    }
    Ok(pixels)
}

fn line(
    pixels: &mut [u8],
    [w, h]: [u32; 2],
    f: &Frustum,
    mut a: [f32; 3],
    mut b: [f32; 3],
    color: [u8; 4],
) {
    for plane in f.planes {
        let d = |v| vectis_math::camera::dot3(plane, v) + plane[3];
        let (u, v) = (d(a), d(b));
        if u < 0. && v < 0. {
            return;
        }
        if (u < 0.) != (v < 0.) {
            let q = std::array::from_fn(|i| a[i] + (b[i] - a[i]) * (u / (u - v)));
            if u < 0. {
                a = q
            } else {
                b = q
            }
        }
    }
    let [x, y, _] = f.pixel(a, w, h);
    let [x1, y1, _] = f.pixel(b, w, h);
    if ![x, y, x1, y1].iter().all(|n| n.is_finite()) {
        return;
    }
    let steps = (x1 - x)
        .abs()
        .max((y1 - y).abs())
        .ceil()
        .clamp(1., (w + h) as f32) as u32;
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let px = ((x + (x1 - x) * t) as u32).min(w - 1);
        let py = ((y + (y1 - y) * t) as u32).min(h - 1);
        let offset = ((py * w + px) * 4) as usize;
        pixels[offset..offset + 4].copy_from_slice(&color);
    }
}

use anyhow::Context;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use vectis_protocol::DiagnosticChannel as Channel;

fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    ensure!(
        rgba.len() == w as usize * h as usize * 4,
        "invalid RGBA size {}",
        path.display()
    );
    let mut encoder = png::Encoder::new(std::io::BufWriter::new(File::create_new(path)?), w, h);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgba)?;
    writer.finish()?;
    Ok(())
}

fn unorm(c: f32) -> u8 {
    (c.clamp(0., 1.) * 255.).round() as u8
}
fn srgb(c: f32) -> u8 {
    unorm(if c <= 0.0031308 {
        12.92 * c
    } else {
        1.055 * c.powf(1. / 2.4) - 0.055
    })
}
fn float(b: &[u8]) -> f32 {
    f32::from_le_bytes(b[..4].try_into().unwrap())
}

pub fn heat(n: u32) -> [u8; 4] {
    match n {
        0 => [9, 14, 24, 255],
        1 => [21, 96, 151, 255],
        2 => [33, 192, 182, 255],
        3 => [255, 210, 54, 255],
        4..=6 => [255, 113, 31, 255],
        _ => [240, 33, 65, 255],
    }
}
pub fn visualize(channel: Channel, raw: &[u8], f: &Frustum) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    match channel {
        Channel::Albedo | Channel::Normal => {
            for pixel in raw.as_chunks::<16>().0 {
                let rgb = [float(pixel), float(&pixel[4..]), float(&pixel[8..])];
                ensure!(
                    rgb.into_iter().all(f32::is_finite),
                    "invalid {channel:?} value"
                );
                let bytes = if float(&pixel[12..]) == 0. {
                    [0; 3]
                } else if channel == Channel::Albedo {
                    rgb.map(srgb)
                } else {
                    rgb.map(|v| unorm(v * 0.5 + 0.5))
                };
                out.extend_from_slice(&bytes);
                out.push(255);
            }
        }
        Channel::Depth => {
            for z in raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
            {
                ensure!(z.is_finite() && (0.0..=1.0).contains(&z), "invalid depth");
                let gray = if z == 0. {
                    0
                } else {
                    unorm(1. - f.linear_depth(z).ln_1p() / f.planes[5][3].ln_1p()).max(1)
                };
                out.extend_from_slice(&[gray, gray, gray, 255]);
            }
        }
        Channel::OverdrawLod => {
            for p in raw.as_chunks::<4>().0 {
                out.extend_from_slice(&heat(u32::from_le_bytes(*p)));
            }
        }
        _ => out.extend_from_slice(raw),
    }
    Ok(out)
}

pub fn lod_image(ids: &[u8], levels: &BTreeMap<u32, u32>) -> Result<Vec<u8>> {
    let mut bytes = Vec::with_capacity(ids.len());
    for b in ids.as_chunks::<4>().0 {
        let id = u32::from_le_bytes(*b);
        let color = if id == 0 {
            [9, 14, 24, 255]
        } else if *levels.get(&id).context("ID missing from LOD commands")? == 0 {
            [255, 147, 42, 255]
        } else {
            [55, 173, 255, 255]
        };
        bytes.extend_from_slice(&color);
    }
    Ok(bytes)
}

/// Save only caller-selected channels. Returned paths are relative to the view directory.
pub struct Export<'a> {
    pub width: u32,
    pub height: u32,
    pub camera: Camera,
    pub channels: &'a BTreeSet<Channel>,
    pub raw: &'a BTreeMap<Channel, Vec<u8>>,
    pub lods: Option<&'a BTreeMap<u32, u32>>,
}
impl Export<'_> {
    pub fn save(&self, path: &Path) -> Result<BTreeMap<Channel, PathBuf>> {
        let mut files = BTreeMap::new();
        let mut numeric = BTreeMap::new();
        fs::create_dir_all(path)?;
        let f = self
            .camera
            .prepare(self.height, 1.)
            .map_err(anyhow::Error::msg)?;
        for &ch in self.channels {
            let name = serde_json::to_value(ch)?.as_str().unwrap().to_owned();
            let raw = self
                .raw
                .get(&ch)
                .with_context(|| format!("missing {name}"))?;
            let count = self.width as usize * self.height as usize;
            let stride = if matches!(ch, Channel::Albedo | Channel::Normal) {
                16
            } else {
                4
            };
            ensure!(raw.len() == count * stride, "invalid {name} length");
            let file = if ch == Channel::EntityId {
                let file = PathBuf::from("entity_id.u32");
                fs::write(path.join(&file), raw)?;
                file
            } else {
                let file = PathBuf::from(format!("{name}.png"));
                let bytes = if let (Channel::OverdrawLod, Some(levels)) = (ch, self.lods) {
                    lod_image(
                        self.raw
                            .get(&Channel::EntityId)
                            .context("missing ID for LOD map")?,
                        levels,
                    )?
                } else {
                    visualize(ch, raw, &f)?
                };
                write_png(&path.join(&file), self.width, self.height, &bytes)?;
                file
            };
            let extra = match ch {
                Channel::Albedo | Channel::Normal => Some((format!("{name}.f32x4"), raw.clone())),
                Channel::Depth => {
                    let mut depth = Vec::with_capacity(raw.len());
                    for z in raw
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                    {
                        let distance = if z > 0. { f.linear_depth(z) } else { 0. };
                        depth.extend_from_slice(&distance.to_le_bytes());
                    }
                    Some(("depth_m.f32".to_string(), depth))
                }
                Channel::OverdrawLod => Some(("fragments.u32".to_string(), raw.clone())),
                _ => None,
            };
            if let Some((file, data)) = extra {
                fs::write(path.join(&file), data)?;
                numeric.insert(name, file);
            }
            files.insert(ch, file);
        }
        fs::write(
            path.join("channels.json"),
            serde_json::to_vec_pretty(&json!({
                "width":self.width,"height":self.height,"camera":self.camera,"channels":files,
                "raw":numeric,"origin":"top-left, tightly packed, little endian",
                "rgb":"sRGB, filmic tone curve","albedo":"linear RGB and coverage in A, preview sRGB",
                "normal":"unit world XYZ with Y up, coverage in A, preview 0.5*N+0.5",
                "depth":"forward meters reconstructed from reversed Z, clear Z 0 invalid, log preview nearer brighter",
                "wireframe_bounds":{
                    "cell":CELL,"entity":ENTITY,"bvh":NODE,
                    "obb":OBB_COLLIDER,"static_collider":STATIC_COLLIDER,
                    "capsule":CAPSULE,"wheel":WHEEL,
                    "contact_point":CONTACT_POINT,"contact_normal":CONTACT_NORMAL
                },
                "overdraw_lod":{"mode":if self.lods.is_some(){"lod"}else{"overdraw"},
                    "rule":"fragments before depth test, both faces, no background or UI",
                    "legend":{"0":heat(0),"1":heat(1),"2":heat(2),"3":heat(3),"4-6":heat(4),"7+":heat(7)},
                    "lod0":"orange","lod1":"blue"}
            }))?,
        )?;
        Ok(files)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vectis_math::OrthoCamera;

    #[test]
    fn m13_wireframe_rotated_obb_and_collision_primitives() {
        let rot = Quat::from_euler_deg(0.0, 45.0, 0.0);
        let obb = Obb64::new(DVec3::new(0.0, 1.0, 0.0), DVec3::new(2.0, 1.0, 1.0), rot);
        let entity = SnapshotEntityRecord {
            entity_id: "box_rot".into(),
            home_chunk: ChunkCoord::new(0, 0),
            intersected_chunks: vec![ChunkCoord::new(0, 0)],
            asset: "builtin:box".into(),
            mesh_hash: "0".repeat(64),
            position: obb.center,
            half_extents: obb.half_extents,
            color: [1.0, 0.5, 0.2],
            aabb: obb.world_aabb(),
        };
        let cam: Camera = OrthoCamera::top_down(0.0, 20.0, 0.0, 10.0, 10.0, 0.1, 100.0).into();
        let baseline = bounds(
            std::slice::from_ref(&entity),
            &[],
            256.0,
            cam,
            128,
            128,
            None,
        )
        .unwrap();
        let mut rots = BTreeMap::new();
        rots.insert(entity.entity_id.clone(), [0.0, 0.0, 0.0, 1.0]);
        let identity_with_map = bounds_with_debug(
            std::slice::from_ref(&entity),
            Some(&rots),
            None,
            &[],
            256.0,
            cam,
            128,
            128,
            None,
        )
        .unwrap();
        assert_eq!(baseline, identity_with_map);

        rots.insert(entity.entity_id.clone(), rot.to_xyzw());
        let mut debug = CollisionDebugData::default();
        debug.shapes.push(DebugShape::Capsule {
            center: DVec3::new(-2.5, 1.0, 0.0),
            half_height: 0.45,
            radius: 0.35,
            rotation: [0.0, 0.0, 0.0, 1.0],
        });
        debug.shapes.push(DebugShape::Wheel {
            hub_center: DVec3::new(2.5, 0.4, 0.0),
            rotation: [0.0, 0.0, 0.0, 1.0],
            radius: 0.38,
            half_width: 0.14,
            suspension_anchor: DVec3::new(2.5, 0.9, 0.0),
            contact_point: Some(DVec3::new(2.5, 0.0, 0.0)),
        });
        debug.shapes.push(DebugShape::Contact {
            point: DVec3::new(0.0, 0.0, 0.0),
            normal: DVec3::UNIT_Y,
            depth: 0.01,
        });
        let mut segs = Vec::new();
        emit_collision_segments(&debug, cam.position, &mut segs);
        assert!(segs.len() > 80);

        let img = bounds_with_debug(
            std::slice::from_ref(&entity),
            Some(&rots),
            Some(&debug),
            &[],
            256.0,
            cam,
            128,
            128,
            None,
        )
        .unwrap();
        let has_color = |c: [u8; 4]| img.as_chunks::<4>().0.contains(&c);
        assert!(has_color(ENTITY), "outer AABB missing");
        assert!(has_color(OBB_COLLIDER), "rotated OBB wireframe missing");
        assert!(has_color(CAPSULE), "capsule wireframe missing");
        assert!(has_color(WHEEL), "wheel wireframe missing");
        assert!(has_color(CONTACT_POINT), "contact point missing");
    }
}
