//! Packed 32-byte vertex & u32 index encoding, thread-safe glTF accessor reader,
//! tangent-frame reconstruction, mirrored mesh generation (`flags |= 4`),
//! and chunked `mesh_packs/pack_NNNN.bin` (`<= 2 GiB`) writer.

use crate::format::{
    WorldMesh, MESH_FLAG_ALPHA_BLEND, MESH_FLAG_ALPHA_MASK, MESH_FLAG_MIRRORED,
};
use crate::gltf_stream::{AccessorType, GltfAccessor, GltfBuffer, GltfBufferView, GltfMesh};
use crate::materials::percent_decode;
use anyhow::{bail, ensure, Context, Result};
use bytemuck::cast_slice;
use half::f16;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::os::windows::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;
use vectis_render::scene::{Material, MAT_FLAG_ALPHA_BLEND, MAT_FLAG_ALPHA_MASK};

pub const COMPONENT_U8: u32 = 5121;
pub const COMPONENT_U16: u32 = 5123;
pub const COMPONENT_U32: u32 = 5125;
pub const COMPONENT_F32: u32 = 5126;

/// Maximum byte size of a single `mesh_packs/pack_NNNN.bin` file (2 GiB).
pub const DEFAULT_MAX_PACK_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Thread-safe read-only handle to all external `.bin` buffers of a glTF.
pub struct BufferReader {
    files: Vec<(Arc<File>, u64)>,
}

impl BufferReader {
    pub fn open(gltf_dir: &Path, buffers: &[GltfBuffer]) -> Result<Self> {
        let mut cache = HashMap::<PathBuf, (Arc<File>, u64)>::new();
        Self::open_with_cache(gltf_dir, buffers, &mut cache)
    }

    pub fn open_with_cache(
        gltf_dir: &Path,
        buffers: &[GltfBuffer],
        cache: &mut HashMap<PathBuf, (Arc<File>, u64)>,
    ) -> Result<Self> {
        let mut files = Vec::with_capacity(buffers.len());
        for (i, b) in buffers.iter().enumerate() {
            let uri = b
                .uri
                .as_deref()
                .with_context(|| format!("buffer {i} missing uri"))?;
            let decoded = percent_decode(uri);
            let path = gltf_dir.join(&decoded);
            let (file, file_len) = match cache.get(&path) {
                Some(entry) => entry.clone(),
                None => {
                    let f = File::open(&path)
                        .with_context(|| format!("opening buffer {}: {}", i, path.display()))?;
                    let len = f.metadata()?.len();
                    let entry = (Arc::new(f), len);
                    cache.insert(path.clone(), entry.clone());
                    entry
                }
            };
            ensure!(
                b.byte_length > 0 && b.byte_length <= file_len,
                "buffer {i} ({}) byteLength {} exceeds file size {file_len}",
                path.display(),
                b.byte_length
            );
            files.push((file, b.byte_length));
        }
        Ok(Self { files })
    }

    fn read_exact_at(&self, buffer_idx: usize, offset: u64, dst: &mut [u8]) -> Result<()> {
        let (file, limit) = self
            .files
            .get(buffer_idx)
            .with_context(|| format!("invalid buffer index {buffer_idx}"))?;
        ensure!(
            offset
                .checked_add(dst.len() as u64)
                .is_some_and(|end| end <= *limit),
            "buffer {buffer_idx} read out of range ({offset} + {} > {limit})",
            dst.len()
        );
        let mut done = 0usize;
        while done < dst.len() {
            let n = file.seek_read(&mut dst[done..], offset + done as u64)?;
            ensure!(n > 0, "unexpected EOF in buffer {buffer_idx}");
            done += n;
        }
        Ok(())
    }

    fn read_accessor_bytes(
        &self,
        accessors: &[GltfAccessor],
        views: &[GltfBufferView],
        accessor_idx: u32,
        expected_kind: AccessorType,
        allowed_components: &[u32],
    ) -> Result<(Vec<u8>, usize, usize, u32)> {
        let acc = accessors
            .get(accessor_idx as usize)
            .with_context(|| format!("invalid accessor {accessor_idx}"))?;
        ensure!(
            acc.sparse.is_none(),
            "accessor {accessor_idx}: sparse unsupported"
        );
        ensure!(
            acc.kind == expected_kind,
            "accessor {accessor_idx}: expected {expected_kind:?}, got {:?}",
            acc.kind
        );
        ensure!(
            allowed_components.contains(&acc.component_type),
            "accessor {accessor_idx}: unsupported componentType {}",
            acc.component_type
        );
        ensure!(acc.count > 0, "accessor {accessor_idx}: zero count");

        let bv_idx = acc
            .buffer_view
            .with_context(|| format!("accessor {accessor_idx} missing bufferView"))?;
        let bv = views
            .get(bv_idx as usize)
            .with_context(|| format!("accessor {accessor_idx}: invalid bufferView {bv_idx}"))?;

        let comp_bytes = match acc.component_type {
            COMPONENT_U8 => 1usize,
            COMPONENT_U16 => 2usize,
            COMPONENT_U32 | COMPONENT_F32 => 4usize,
            other => bail!("unsupported component type {other}"),
        };
        let row_bytes = comp_bytes * acc.kind.components();
        let stride = bv.byte_stride.map_or(row_bytes, |s| s as usize);
        ensure!(
            stride >= row_bytes,
            "accessor {accessor_idx}: byteStride {stride} < row_bytes {row_bytes}"
        );
        let count = acc.count as usize;
        let span = (count - 1) * stride + row_bytes;
        ensure!(
            acc.byte_offset + span as u64 <= bv.byte_length,
            "accessor {accessor_idx}: range exceeds bufferView length"
        );
        let start = bv.byte_offset + acc.byte_offset;
        let mut raw = vec![0u8; span];
        self.read_exact_at(bv.buffer as usize, start, &mut raw)?;
        Ok((raw, count, stride, acc.component_type))
    }

    pub fn read_indices(
        &self,
        accessors: &[GltfAccessor],
        views: &[GltfBufferView],
        accessor_idx: u32,
    ) -> Result<Vec<u32>> {
        let (raw, count, stride, comp) = self.read_accessor_bytes(
            accessors,
            views,
            accessor_idx,
            AccessorType::Scalar,
            &[COMPONENT_U8, COMPONENT_U16, COMPONENT_U32],
        )?;
        let mut out = Vec::with_capacity(count);
        match comp {
            COMPONENT_U8 => {
                for i in 0..count {
                    out.push(raw[i * stride] as u32);
                }
            }
            COMPONENT_U16 => {
                for i in 0..count {
                    let off = i * stride;
                    out.push(u16::from_le_bytes([raw[off], raw[off + 1]]) as u32);
                }
            }
            COMPONENT_U32 => {
                for i in 0..count {
                    let off = i * stride;
                    out.push(u32::from_le_bytes([
                        raw[off],
                        raw[off + 1],
                        raw[off + 2],
                        raw[off + 3],
                    ]));
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    }

    pub fn read_vec2_f32(
        &self,
        accessors: &[GltfAccessor],
        views: &[GltfBufferView],
        accessor_idx: u32,
    ) -> Result<Vec<[f32; 2]>> {
        let (raw, count, stride, _) = self.read_accessor_bytes(
            accessors,
            views,
            accessor_idx,
            AccessorType::Vec2,
            &[COMPONENT_F32],
        )?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let o = i * stride;
            let x = f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
            let y = f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
            ensure!(x.is_finite() && y.is_finite(), "non-finite VEC2 attribute");
            out.push([x, y]);
        }
        Ok(out)
    }

    pub fn read_vec3_f32(
        &self,
        accessors: &[GltfAccessor],
        views: &[GltfBufferView],
        accessor_idx: u32,
    ) -> Result<Vec<[f32; 3]>> {
        let (raw, count, stride, _) = self.read_accessor_bytes(
            accessors,
            views,
            accessor_idx,
            AccessorType::Vec3,
            &[COMPONENT_F32],
        )?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let o = i * stride;
            let x = f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
            let y = f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
            let z = f32::from_le_bytes(raw[o + 8..o + 12].try_into().unwrap());
            ensure!(
                x.is_finite() && y.is_finite() && z.is_finite(),
                "non-finite VEC3 attribute"
            );
            out.push([x, y, z]);
        }
        Ok(out)
    }

    pub fn read_vec4_f32(
        &self,
        accessors: &[GltfAccessor],
        views: &[GltfBufferView],
        accessor_idx: u32,
    ) -> Result<Vec<[f32; 4]>> {
        let (raw, count, stride, _) = self.read_accessor_bytes(
            accessors,
            views,
            accessor_idx,
            AccessorType::Vec4,
            &[COMPONENT_F32],
        )?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let o = i * stride;
            let x = f32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
            let y = f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap());
            let z = f32::from_le_bytes(raw[o + 8..o + 12].try_into().unwrap());
            let w = f32::from_le_bytes(raw[o + 12..o + 16].try_into().unwrap());
            ensure!(
                x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite(),
                "non-finite VEC4 attribute"
            );
            out.push([x, y, z, w]);
        }
        Ok(out)
    }

    pub fn read_color0_rgba8(
        &self,
        accessors: &[GltfAccessor],
        views: &[GltfBufferView],
        accessor_idx: u32,
    ) -> Result<Vec<u32>> {
        let acc = accessors
            .get(accessor_idx as usize)
            .with_context(|| format!("invalid COLOR_0 accessor {accessor_idx}"))?;
        let (raw, count, stride, comp) = self.read_accessor_bytes(
            accessors,
            views,
            accessor_idx,
            acc.kind,
            &[COMPONENT_U8, COMPONENT_U16, COMPONENT_F32],
        )?;
        let channels = match acc.kind {
            AccessorType::Vec3 => 3,
            AccessorType::Vec4 => 4,
            other => bail!("unsupported COLOR_0 type {other:?}"),
        };
        let mut out = Vec::with_capacity(count);
        match comp {
            COMPONENT_U8 => {
                for i in 0..count {
                    let o = i * stride;
                    let a = if channels == 4 { raw[o + 3] } else { 255 };
                    out.push(u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], a]));
                }
            }
            COMPONENT_U16 => {
                for i in 0..count {
                    let o = i * stride;
                    let r = (u16::from_le_bytes([raw[o], raw[o + 1]]) >> 8) as u8;
                    let g = (u16::from_le_bytes([raw[o + 2], raw[o + 3]]) >> 8) as u8;
                    let b = (u16::from_le_bytes([raw[o + 4], raw[o + 5]]) >> 8) as u8;
                    let a = if channels == 4 {
                        (u16::from_le_bytes([raw[o + 6], raw[o + 7]]) >> 8) as u8
                    } else {
                        255
                    };
                    out.push(u32::from_le_bytes([r, g, b, a]));
                }
            }
            COMPONENT_F32 => {
                for i in 0..count {
                    let o = i * stride;
                    let to_u8 = |f: f32| (f.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let r = to_u8(f32::from_le_bytes(raw[o..o + 4].try_into().unwrap()));
                    let g = to_u8(f32::from_le_bytes(raw[o + 4..o + 8].try_into().unwrap()));
                    let b = to_u8(f32::from_le_bytes(raw[o + 8..o + 12].try_into().unwrap()));
                    let a = if channels == 4 {
                        to_u8(f32::from_le_bytes(raw[o + 12..o + 16].try_into().unwrap()))
                    } else {
                        255
                    };
                    out.push(u32::from_le_bytes([r, g, b, a]));
                }
            }
            _ => unreachable!(),
        }
        Ok(out)
    }
}

/// Octahedral 10+10 bit encoding matching `tools/packed_city/geometry.py` & `shaders/packed_vertex.hlsli`.
#[inline]
pub fn pack_oct10(v: [f32; 3]) -> u32 {
    let denom = (v[0].abs() + v[1].abs() + v[2].abs()).max(1e-8);
    let mut ox = v[0] / denom;
    let mut oy = v[1] / denom;
    if v[2] < 0.0 {
        let sx = if ox >= 0.0 { 1.0 } else { -1.0 };
        let sy = if oy >= 0.0 { 1.0 } else { -1.0 };
        let nx = (1.0 - oy.abs()) * sx;
        let ny = (1.0 - ox.abs()) * sy;
        ox = nx;
        oy = ny;
    }
    let bx = ((ox + 1.0) * 511.5).round().clamp(0.0, 1023.0) as u32;
    let by = ((oy + 1.0) * 511.5).round().clamp(0.0, 1023.0) as u32;
    bx | (by << 10)
}

/// Inverse of `pack_oct10`, identical to `shaders/packed_vertex.hlsli` and `core_city/lod.rs`.
#[inline]
pub fn unpack_oct10(bits: u32) -> [f32; 3] {
    let x = (bits & 1023) as f32 / 511.5 - 1.0;
    let y = ((bits >> 10) & 1023) as f32 / 511.5 - 1.0;
    let z = 1.0 - x.abs() - y.abs();
    let n = if z < 0.0 {
        [(1.0 - y.abs()).copysign(x), (1.0 - x.abs()).copysign(y), z]
    } else {
        [x, y, z]
    };
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    if len > 0.0 {
        [n[0] / len, n[1] / len, n[2] / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Pack `[u, v]` into two IEEE f16 values matching `tools/packed_city/geometry.py`.
#[inline]
pub fn pack_uv_f16(uv: [f32; 2]) -> u32 {
    let u = f16::from_f32(uv[0].clamp(-65000.0, 65000.0)).to_bits() as u32;
    let v = f16::from_f32(uv[1].clamp(-65000.0, 65000.0)).to_bits() as u32;
    u | (v << 16)
}

#[inline]
fn vec3_sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_norm(a: [f32; 3]) -> [f32; 3] {
    let l = vec3_dot(a, a).sqrt().max(1e-12);
    [a[0] / l, a[1] / l, a[2] / l]
}

/// Output of packing a single mesh (all its primitives combined, optionally mirrored).
pub struct PackedMeshData {
    pub vertices: Vec<[u32; 8]>,
    pub indices: Vec<u32>,
    /// Original glTF material index per emitted primitive (length == `binding_count`).
    pub prim_materials: Vec<u32>,
    pub local_min: [f32; 3],
    pub local_max: [f32; 3],
}

/// Optional per-material hints passed into `pack_single_mesh` during unified world cooking.
#[derive(Clone, Copy, Default)]
pub struct PackMeshHints<'a> {
    /// Primitives whose raw glTF material index is `true` are dropped cleanly.
    pub skip_materials: Option<&'a [bool]>,
    /// Primitives whose raw glTF material index is `true` use `alphaMode == "BLEND"`;
    /// enables restoring authored `_COLOR0.a` vertex-alpha feathering when `COLOR_0.a` is 255.
    pub blend_materials: Option<&'a [bool]>,
    /// Primitives whose raw glTF material index is `true` are eligible for automatic low-density
    /// UV0 -> UV1 promotion when UV0 is severely stretched (<24 tex/m) and UV1 is >=4x sharper.
    pub uv_promote_materials: Option<&'a [bool]>,
}

/// Returns `true` when `uv0` has severely low texel density (<24 texels/m assuming a 1024 px
/// texture) while `uv1` is valid, non-degenerate, >=4x denser, and >=128 texels/m.
fn should_promote_uv1(
    pos: &[[f32; 3]],
    uv0: &[[f32; 2]],
    uv1: &[[f32; 2]],
    tris: &[[u32; 3]],
) -> bool {
    const MAX_SAMPLE_TRIS: usize = 256;
    let step = (tris.len() / MAX_SAMPLE_TRIS).max(1);
    let mut ratios_0 = Vec::with_capacity(tris.len().min(MAX_SAMPLE_TRIS));
    let mut ratios_1 = Vec::with_capacity(tris.len().min(MAX_SAMPLE_TRIS));
    let mut total_area = 0.0f64;

    for t in tris.iter().step_by(step).take(MAX_SAMPLE_TRIS) {
        let pa = pos[t[0] as usize];
        let pb = pos[t[1] as usize];
        let pc = pos[t[2] as usize];
        let e1 = vec3_sub(pb, pa);
        let e2 = vec3_sub(pc, pa);
        let cr = vec3_cross(e1, e2);
        let area2 = (cr[0] * cr[0] + cr[1] * cr[1] + cr[2] * cr[2]).sqrt() as f64;
        if area2 < 0.04 {
            continue;
        }
        total_area += area2 * 0.5;
        let uv_det = |uvs: &[[f32; 2]]| -> f64 {
            let a = uvs[t[0] as usize];
            let b = uvs[t[1] as usize];
            let c = uvs[t[2] as usize];
            let du1 = (b[0] - a[0]) as f64;
            let dv1 = (b[1] - a[1]) as f64;
            let du2 = (c[0] - a[0]) as f64;
            let dv2 = (c[1] - a[1]) as f64;
            (du1 * dv2 - dv1 * du2).abs()
        };
        let d0 = uv_det(uv0);
        let d1 = uv_det(uv1);
        if d0 > 1e-12 && d1 > 1e-12 {
            // Texels per meter assuming a 1024x1024 texture.
            ratios_0.push((d0 * (1024.0 * 1024.0) / area2).sqrt());
            ratios_1.push((d1 * (1024.0 * 1024.0) / area2).sqrt());
        }
    }
    if total_area < 1.0 || ratios_0.len() < 4 {
        return false;
    }
    ratios_0.sort_by(|a, b| a.total_cmp(b));
    ratios_1.sort_by(|a, b| a.total_cmp(b));
    let med0 = ratios_0[ratios_0.len() / 2];
    let med1 = ratios_1[ratios_1.len() / 2];
    med0 > 0.0 && med0 < 24.0 && med1 >= 128.0 && med1 >= 4.0 * med0
}

/// Pack all primitives of one glTF mesh into 32-byte packed vertices + mesh-local u32 indices.
/// If `mirrored == true`, reflects along X (`diag(-1, 1, 1)`): negates `pos.x`, `normal.x`,
/// `tangent.x`, flips tangent handedness bit, and swaps triangle winding `(i0, i2, i1)`.
/// Primitives whose material is marked `true` in `hints.skip_materials` are dropped cleanly.
pub fn pack_single_mesh(
    reader: &BufferReader,
    accessors: &[GltfAccessor],
    views: &[GltfBufferView],
    mesh: &GltfMesh,
    mirrored: bool,
    hints: PackMeshHints<'_>,
) -> Result<PackedMeshData> {
    let mut vertices = Vec::<[u32; 8]>::new();
    let mut indices = Vec::<u32>::new();
    let mut prim_materials = Vec::<u32>::with_capacity(mesh.primitives.len());
    let mut local_min = [f32::INFINITY; 3];
    let mut local_max = [f32::NEG_INFINITY; 3];

    ensure!(
        !mesh.primitives.is_empty() && mesh.primitives.len() <= 4096,
        "invalid primitive count {}",
        mesh.primitives.len()
    );

    for pr in &mesh.primitives {
        if pr.mode != 4 {
            continue;
        }
        let Some(pos_acc) = pr.attributes.position else {
            continue;
        };
        let mat_idx = pr.material.unwrap_or(0);
        if hints
            .skip_materials
            .is_some_and(|skip| skip.get(mat_idx as usize).copied().unwrap_or(false))
        {
            continue;
        }
        let segment = prim_materials.len();
        ensure!(segment < 4096, "mesh exceeds 4096 primitives");

        let mut pos = reader.read_vec3_f32(accessors, views, pos_acc)?;
        let raw_idx = match pr.indices {
            Some(idx_acc) => reader.read_indices(accessors, views, idx_acc)?,
            None => (0..pos.len() as u32).collect(),
        };
        ensure!(
            raw_idx.len().is_multiple_of(3),
            "primitive index count {} not divisible by 3",
            raw_idx.len()
        );
        let vcount = pos.len();
        let mut tris = Vec::<[u32; 3]>::with_capacity(raw_idx.len() / 3);
        for chunk in raw_idx.chunks_exact(3) {
            let [a, b, c] = [chunk[0], chunk[1], chunk[2]];
            ensure!(
                (a as usize) < vcount && (b as usize) < vcount && (c as usize) < vcount,
                "primitive triangle index out of bounds"
            );
            if a != b && b != c && c != a {
                tris.push([a, b, c]);
            }
        }
        if tris.is_empty() {
            continue;
        }

        let uv1 = match pr.attributes.texcoord_1 {
            Some(id) => {
                let v = reader.read_vec2_f32(accessors, views, id)?;
                ensure!(v.len() == vcount, "TEXCOORD_1 count mismatch");
                Some(v)
            }
            None => None,
        };
        let mut uv0 = match pr.attributes.texcoord_0 {
            Some(id) => {
                let v = reader.read_vec2_f32(accessors, views, id)?;
                ensure!(v.len() == vcount, "TEXCOORD_0 count mismatch");
                v
            }
            None => uv1.clone().unwrap_or_else(|| vec![[0.0, 0.0]; vcount]),
        };
        // Promote severely stretched UV0 (<24 tex/m) to valid, crisp UV1 (>=4x denser & >=128 tex/m)
        // on eligible opaque materials BEFORE tangent-frame reconstruction.
        if let Some(ref u1) = uv1 {
            let allow_promote = hints
                .uv_promote_materials
                .is_some_and(|m| m.get(mat_idx as usize).copied().unwrap_or(false));
            if allow_promote && should_promote_uv1(&pos, &uv0, u1, &tris) {
                uv0.copy_from_slice(u1);
            }
        }
        let mut normals = match pr.attributes.normal {
            Some(id) => {
                let v = reader.read_vec3_f32(accessors, views, id)?;
                ensure!(v.len() == vcount, "NORMAL count mismatch");
                v
            }
            None => vec![[0.0, 0.0, 0.0]; vcount],
        };
        let tangents_in = match pr.attributes.tangent {
            Some(id) => {
                let v = reader.read_vec4_f32(accessors, views, id)?;
                ensure!(v.len() == vcount, "TANGENT count mismatch");
                Some(v)
            }
            None => None,
        };
        let mut colors = match pr.attributes.color_0 {
            Some(id) => {
                let v = reader.read_color0_rgba8(accessors, views, id)?;
                ensure!(v.len() == vcount, "COLOR_0 count mismatch");
                Some(v)
            }
            None => None,
        };
        // On RAGE BLEND decals & breakable glass, authored per-vertex fade alpha lives in `_COLOR0.a`
        // while glTF `COLOR_0.a` was exported as constant 255. Restore `_COLOR0.a` whenever it carries
        // real non-zero fading/translucency (`max_a > 0 && min_a < 255`) and `COLOR_0.a` is flat 255.
        let is_blend_mat = hints
            .blend_materials
            .is_some_and(|b| b.get(mat_idx as usize).copied().unwrap_or(false));
        if is_blend_mat {
            if let Some(raw_id) = pr.attributes.raw_color_0 {
                let c0_flat_opaque = colors
                    .as_ref()
                    .map_or(true, |c| c.iter().all(|&rgba| (rgba >> 24) == 255));
                if c0_flat_opaque {
                    if let Ok(raw_cols) = reader.read_color0_rgba8(accessors, views, raw_id) {
                        if raw_cols.len() == vcount {
                            let mut min_a = 255u8;
                            let mut max_a = 0u8;
                            for &rgba in &raw_cols {
                                let a = (rgba >> 24) as u8;
                                min_a = min_a.min(a);
                                max_a = max_a.max(a);
                            }
                            if max_a > 0 && min_a < 255 {
                                let dst = colors.get_or_insert_with(|| vec![0xFFFF_FFFF; vcount]);
                                for (d, &r) in dst.iter_mut().zip(raw_cols.iter()) {
                                    *d = (*d & 0x00FF_FFFF) | (r & 0xFF00_0000);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut need_normal_repair = false;
        for n in &normals {
            if vec3_dot(*n, *n) < 1e-12 {
                need_normal_repair = true;
                break;
            }
        }
        if need_normal_repair {
            let mut accum = vec![[0.0f32; 3]; vcount];
            for &[a, b, c] in &tris {
                let pa = pos[a as usize];
                let e1 = vec3_sub(pos[b as usize], pa);
                let e2 = vec3_sub(pos[c as usize], pa);
                let fn_ = vec3_cross(e1, e2);
                for idx in [a, b, c] {
                    let dst = &mut accum[idx as usize];
                    dst[0] += fn_[0];
                    dst[1] += fn_[1];
                    dst[2] += fn_[2];
                }
            }
            for i in 0..vcount {
                if vec3_dot(normals[i], normals[i]) < 1e-12 {
                    let a = accum[i];
                    normals[i] = if vec3_dot(a, a) < 1e-15 {
                        [0.0, 1.0, 0.0]
                    } else {
                        a
                    };
                }
            }
        }
        for n in &mut normals {
            *n = vec3_norm(*n);
        }

        let (mut tangents, mut negative) = if let Some(tin) = tangents_in {
            let mut tvec = Vec::with_capacity(vcount);
            let mut neg = Vec::with_capacity(vcount);
            for t in tin {
                tvec.push([t[0], t[1], t[2]]);
                neg.push(t[3] < 0.0);
            }
            (tvec, neg)
        } else {
            let mut t_acc = vec![[0.0f32; 3]; vcount];
            let mut b_acc = vec![[0.0f32; 3]; vcount];
            for &[a, b, c] in &tris {
                let pa = pos[a as usize];
                let e1 = vec3_sub(pos[b as usize], pa);
                let e2 = vec3_sub(pos[c as usize], pa);
                let uva = uv0[a as usize];
                let u = [uv0[b as usize][0] - uva[0], uv0[b as usize][1] - uva[1]];
                let v = [uv0[c as usize][0] - uva[0], uv0[c as usize][1] - uva[1]];
                let det = u[0] * v[1] - v[0] * u[1];
                let hand = if det > 0.0 {
                    1.0f32
                } else if det < 0.0 {
                    -1.0f32
                } else {
                    0.0f32
                };
                if hand != 0.0 {
                    let tx = vec3_norm([
                        (e1[0] * v[1] - e2[0] * u[1]) * hand,
                        (e1[1] * v[1] - e2[1] * u[1]) * hand,
                        (e1[2] * v[1] - e2[2] * u[1]) * hand,
                    ]);
                    let bx = vec3_norm([
                        (e2[0] * u[0] - e1[0] * v[0]) * hand,
                        (e2[1] * u[0] - e1[1] * v[0]) * hand,
                        (e2[2] * u[0] - e1[2] * v[0]) * hand,
                    ]);
                    for idx in [a, b, c] {
                        let td = &mut t_acc[idx as usize];
                        let bd = &mut b_acc[idx as usize];
                        for k in 0..3 {
                            td[k] += tx[k];
                            bd[k] += bx[k];
                        }
                    }
                }
            }
            let mut neg = Vec::with_capacity(vcount);
            for i in 0..vcount {
                let bit = vec3_cross(normals[i], t_acc[i]);
                neg.push(vec3_dot(bit, b_acc[i]) < 0.0);
            }
            (t_acc, neg)
        };

        for i in 0..vcount {
            let n = normals[i];
            let t = tangents[i];
            let dot = vec3_dot(t, n);
            let mut o = [t[0] - n[0] * dot, t[1] - n[1] * dot, t[2] - n[2] * dot];
            if vec3_dot(o, o) < 1e-14 {
                let axis = if n[1].abs() < 0.95 {
                    [0.0, 1.0, 0.0]
                } else {
                    [1.0, 0.0, 0.0]
                };
                o = vec3_cross(n, axis);
            }
            tangents[i] = vec3_norm(o);
        }

        if mirrored {
            for p in &mut pos {
                p[0] = -p[0];
            }
            for n in &mut normals {
                n[0] = -n[0];
            }
            for t in &mut tangents {
                t[0] = -t[0];
            }
            for neg in &mut negative {
                *neg = !*neg;
            }
        }

        let vert_offset = vertices.len() as u32;
        vertices.reserve(vcount);
        let seg_bits = (segment as u32) << 20;
        for i in 0..vcount {
            let p = pos[i];
            for k in 0..3 {
                local_min[k] = local_min[k].min(p[k]);
                local_max[k] = local_max[k].max(p[k]);
            }
            let n_word = pack_oct10(normals[i]) | (u32::from(negative[i]) << 20);
            let t_word = pack_oct10(tangents[i]) | seg_bits;
            let uv0_word = pack_uv_f16(uv0[i]);
            let uv1_word = uv1.as_ref().map_or(0, |u| pack_uv_f16(u[i]));
            let col_word = colors.as_ref().map_or(0xFFFF_FFFF, |c| c[i]);
            vertices.push([
                p[0].to_bits(),
                p[1].to_bits(),
                p[2].to_bits(),
                n_word,
                t_word,
                uv0_word,
                uv1_word,
                col_word,
            ]);
        }

        indices.reserve(tris.len() * 3);
        if mirrored {
            for [a, b, c] in tris {
                indices.push(a + vert_offset);
                indices.push(c + vert_offset);
                indices.push(b + vert_offset);
            }
        } else {
            for [a, b, c] in tris {
                indices.push(a + vert_offset);
                indices.push(b + vert_offset);
                indices.push(c + vert_offset);
            }
        }
        prim_materials.push(mat_idx);
    }

    ensure!(
        !indices.is_empty() && !vertices.is_empty(),
        "mesh produced zero non-degenerate triangles"
    );
    Ok(PackedMeshData {
        vertices,
        indices,
        prim_materials,
        local_min,
        local_max,
    })
}

/// Chunked random-access geometry pack writer (`mesh_packs/pack_NNNN.bin`, each <= `max_pack_bytes`).
/// Guarantees each mesh's vertices and indices live contiguously inside ONE pack file, 32-byte aligned.
pub struct MeshPackWriter {
    packs_dir: PathBuf,
    max_pack_bytes: u64,
    pack_paths: Vec<String>,
    current: Option<(u32, BufWriter<File>, u64)>,
    pub total_vertices: u64,
    pub total_indices: u64,
    pub total_bytes: u64,
}

impl MeshPackWriter {
    pub fn new(out_dir: &Path, max_pack_bytes: u64) -> Result<Self> {
        let packs_dir = out_dir.join("mesh_packs");
        fs::create_dir_all(&packs_dir)?;
        Ok(Self {
            packs_dir,
            max_pack_bytes,
            pack_paths: Vec::new(),
            current: None,
            total_vertices: 0,
            total_indices: 0,
            total_bytes: 0,
        })
    }

    fn open_next_pack(&mut self) -> Result<()> {
        if let Some((_, mut w, _)) = self.current.take() {
            w.flush()?;
        }
        let pack_id = self.pack_paths.len() as u32;
        let rel = format!("mesh_packs/pack_{pack_id:04}.bin");
        let full = self.packs_dir.join(format!("pack_{pack_id:04}.bin"));
        let file = File::create(&full).with_context(|| format!("creating {}", full.display()))?;
        let writer = BufWriter::with_capacity(8 << 20, file);
        self.pack_paths.push(rel);
        self.current = Some((pack_id, writer, 0));
        Ok(())
    }

    /// Append one mesh's vertices and indices into a single pack, returning
    /// `(pack_id, vertex_byte_offset, index_byte_offset)`.
    pub fn write_mesh(
        &mut self,
        vertices: &[[u32; 8]],
        indices: &[u32],
    ) -> Result<(u32, u64, u64)> {
        let v_bytes = (vertices.len() as u64) * 32;
        let i_bytes = (indices.len() as u64) * 4;
        // Pad index section up to 32-byte multiple so the next mesh's vertices stay 32B aligned.
        let i_pad = (32 - (i_bytes % 32)) % 32;
        let needed = v_bytes + i_bytes + i_pad;

        let need_new = match &self.current {
            None => true,
            Some((_, _, used)) => *used > 0 && (*used + needed) > self.max_pack_bytes,
        };
        if need_new {
            self.open_next_pack()?;
        }

        let (pack_id, writer, offset) = self.current.as_mut().unwrap();
        let pid = *pack_id;
        let vertex_byte_offset = *offset;
        writer.write_all(cast_slice(vertices))?;
        *offset += v_bytes;

        let index_byte_offset = *offset;
        writer.write_all(cast_slice(indices))?;
        *offset += i_bytes;

        if i_pad > 0 {
            const ZEROS: [u8; 32] = [0u8; 32];
            writer.write_all(&ZEROS[..i_pad as usize])?;
            *offset += i_pad;
        }

        self.total_vertices += vertices.len() as u64;
        self.total_indices += indices.len() as u64;
        self.total_bytes += needed;
        Ok((pid, vertex_byte_offset, index_byte_offset))
    }

    pub fn finish(mut self) -> Result<(Vec<String>, u64, u64, u64)> {
        if let Some((_, mut w, _)) = self.current.take() {
            w.flush()?;
        }
        Ok((
            self.pack_paths,
            self.total_vertices,
            self.total_indices,
            self.total_bytes,
        ))
    }
}

pub struct PackedGltfGeometry {
    pub meshes: Vec<WorldMesh>,
    pub bindings: Vec<u32>,
    pub mesh_packs: Vec<String>,
    pub total_vertices: u64,
    pub total_indices: u64,
    pub total_pack_bytes: u64,
    /// Map `(orig_mesh_idx, mirrored)` -> `mesh_id` in `meshes`.
    pub variant_map: HashMap<(u32, bool), u32>,
}

/// Pack all required `(orig_mesh_idx, mirrored)` variants from a single glTF in parallel batches
/// into `mesh_packs/pack_NNNN.bin`, writing `meshes.bin` and `bindings.bin`.
#[allow(clippy::too_many_arguments)]
pub fn cook_gltf_mesh_packs(
    out_dir: &Path,
    reader: &BufferReader,
    accessors: &[GltfAccessor],
    views: &[GltfBufferView],
    gltf_meshes: &[GltfMesh],
    dedup_materials: &[Material],
    orig_mat_to_dedup: &[u32],
    skip_materials: &[bool],
    variants: &[(u32, bool)],
    threads: usize,
) -> Result<PackedGltfGeometry> {
    let start = Instant::now();
    // Clean any stale pack files before writing fresh packs (never touches bc7/ or textures.json).
    let packs_dir = out_dir.join("mesh_packs");
    if packs_dir.exists() {
        for entry in fs::read_dir(&packs_dir)? {
            let p = entry?.path();
            if p.extension().is_some_and(|e| e == "bin") {
                let _ = fs::remove_file(p);
            }
        }
    }
    let mut pack_writer = MeshPackWriter::new(out_dir, DEFAULT_MAX_PACK_BYTES)?;
    let mut world_meshes = Vec::with_capacity(variants.len());
    let mut bindings = Vec::<u32>::new();
    let mut variant_map = HashMap::<(u32, bool), u32>::with_capacity(variants.len());
    let mut skipped_empty_variants = 0usize;

    let batch_size = (threads * 32).max(64);
    let mut batch_start = 0usize;
    while batch_start < variants.len() {
        let batch_end = (batch_start + batch_size).min(variants.len());
        let slice = &variants[batch_start..batch_end];
        let mut results: Vec<Option<Option<PackedMeshData>>> = (0..slice.len()).map(|_| None).collect();

        let next = std::sync::atomic::AtomicUsize::new(0);
        let workers = threads.min(slice.len()).max(1);
        let packed_batch: Vec<(usize, Option<PackedMeshData>)> = std::thread::scope(|s| -> Result<_> {
            let mut handles = Vec::with_capacity(workers);
            let next_ref = &next;
            for _ in 0..workers {
                handles.push(s.spawn(move || -> Result<Vec<(usize, Option<PackedMeshData>)>> {
                    let mut local = Vec::new();
                    loop {
                        let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= slice.len() {
                            break;
                        }
                        let (orig_id, mirrored) = slice[idx];
                        let mesh = &gltf_meshes[orig_id as usize];
                        let has_kept_prim = mesh.primitives.iter().any(|pr| {
                            pr.mode == 4
                                && pr.attributes.position.is_some()
                                && !skip_materials
                                    .get(pr.material.unwrap_or(0) as usize)
                                    .copied()
                                    .unwrap_or(false)
                        });
                        if !has_kept_prim {
                            local.push((idx, None));
                            continue;
                        }
                        let data = pack_single_mesh(
                            reader,
                            accessors,
                            views,
                            mesh,
                            mirrored,
                            PackMeshHints {
                                skip_materials: Some(skip_materials),
                                blend_materials: None,
                                uv_promote_materials: None,
                            },
                        )
                        .with_context(|| {
                            format!("packing mesh {orig_id} (mirrored={mirrored})")
                        })?;
                        local.push((idx, Some(data)));
                    }
                    Ok(local)
                }));
            }
            let mut combined = Vec::with_capacity(slice.len());
            for h in handles {
                combined.extend(
                    h.join()
                        .map_err(|_| anyhow::anyhow!("geometry packer worker panicked"))??,
                );
            }
            Ok(combined)
        })?;

        for (idx, data) in packed_batch {
            results[idx] = Some(data);
        }

        for (local_i, data_opt) in results.into_iter().enumerate() {
            let Some(data) = data_opt.unwrap() else {
                skipped_empty_variants += 1;
                continue;
            };
            let (orig_id, mirrored) = slice[local_i];

            let (pack_id, vertex_byte_offset, index_byte_offset) =
                pack_writer.write_mesh(&data.vertices, &data.indices)?;

            let binding_first = u32::try_from(bindings.len()).context("bindings overflow")?;
            let mut flags = if mirrored { MESH_FLAG_MIRRORED } else { 0 };
            for &orig_mat in &data.prim_materials {
                let mat_id = *orig_mat_to_dedup
                    .get(orig_mat as usize)
                    .with_context(|| format!("mesh {orig_id}: invalid material {orig_mat}"))?;
                let m = &dedup_materials[mat_id as usize];
                if m.flags & MAT_FLAG_ALPHA_MASK != 0 {
                    flags |= MESH_FLAG_ALPHA_MASK;
                }
                if m.flags & MAT_FLAG_ALPHA_BLEND != 0 {
                    flags |= MESH_FLAG_ALPHA_BLEND;
                }
                bindings.push(mat_id);
            }

            let mesh_id = world_meshes.len() as u32;
            world_meshes.push(WorldMesh {
                pack_id,
                vertex_count: u32::try_from(data.vertices.len()).context("vertex_count overflow")?,
                index_count: u32::try_from(data.indices.len()).context("index_count overflow")?,
                binding_first,
                binding_count: data.prim_materials.len() as u32,
                flags,
                vertex_byte_offset,
                index_byte_offset,
                local_min: data.local_min,
                local_max: data.local_max,
            });
            variant_map.insert((orig_id, mirrored), mesh_id);
        }

        if batch_start / 2000 != batch_end / 2000 || batch_end == variants.len() {
            eprintln!(
                "[cook] packed {batch_end}/{} mesh variants ({:.1}M verts, {:.1}M tris, {:.2} GiB, {skipped_empty_variants} filtered) in {:.2}s",
                variants.len(),
                pack_writer.total_vertices as f64 / 1e6,
                (pack_writer.total_indices / 3) as f64 / 1e6,
                pack_writer.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                start.elapsed().as_secs_f32()
            );
        }
        batch_start = batch_end;
    }

    let (mesh_packs, total_vertices, total_indices, total_pack_bytes) = pack_writer.finish()?;
    fs::write(out_dir.join("bindings.bin"), cast_slice(&bindings))?;
    fs::write(out_dir.join("meshes.bin"), cast_slice(&world_meshes))?;

    Ok(PackedGltfGeometry {
        meshes: world_meshes,
        bindings,
        mesh_packs,
        total_vertices,
        total_indices,
        total_pack_bytes,
        variant_map,
    })
}
