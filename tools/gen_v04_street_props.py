#!/usr/bin/env python3
"""Deterministic pure-stdlib generator for the Vectis V0.4 M22/M23
Bistro Street-Corner LookDev Calibration Rig.

Outputs under artifacts/v04/assets/street_props/:
  1. prop_gray_sphere.gltf              - 18% diffuse gray LookDev sphere (D=0.60m, plinth 0.10m, H=0.70m)
  2. prop_metal_sphere.gltf             - Chrome metallic LookDev sphere (D=0.60m, plinth 0.10m, H=0.70m)
  3. prop_roughness_ladder.gltf         - 6-step dielectric+metallic roughness ladder rack (1.80x1.20x0.30m)
  4. prop_m23_matte_panel.gltf          - Compact LookDev matte reference panel w/ mirrored UV seam (0.80x1.00x0.16m)
  5. prop_m23_matte_panel_faulty_roughness.gltf - M23 pre-seeded roughness-channel fault preset (shares .bin/albedo/normal)
  6. rig_world/                         - Standalone Vectis KDL world + M23 fault override layer
  7. rig_world_m2_compat/               - M2-loader-compatible dry-run proxy world (shares exact .bin geometry)
  8. fault_spec.json, dimensions_and_layout.json, README.md

Zero external dependencies (Python stdlib only). 100% byte-for-byte deterministic.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import zlib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "artifacts" / "v04" / "assets" / "street_props"

# glTF 2.0 constants
COMP_UNSIGNED_INT = 5125
COMP_FLOAT = 5126
TARGET_ARRAY_BUFFER = 34962
TARGET_ELEMENT_ARRAY_BUFFER = 34963
FILTER_NEAREST = 9728
FILTER_LINEAR = 9729
FILTER_LINEAR_MIPMAP_LINEAR = 9987
WRAP_CLAMP_TO_EDGE = 33071
WRAP_REPEAT = 10497


# ---------------------------------------------------------------------------
# Color space & math helpers
# ---------------------------------------------------------------------------

def srgb_u8_to_linear(u8: int) -> float:
    s = u8 / 255.0
    if s <= 0.04045:
        return s / 12.92
    return ((s + 0.055) / 1.055) ** 2.4


def linear_to_srgb_u8(lin: float) -> int:
    lin = max(0.0, min(1.0, lin))
    if lin <= 0.0031308:
        s = 12.92 * lin
    else:
        s = 1.055 * (lin ** (1.0 / 2.4)) - 0.055
    return int(round(max(0.0, min(1.0, s)) * 255.0))


def f32(v: float) -> float:
    """Quantize to IEEE-754 float32 and canonicalize -0.0 -> +0.0."""
    q = struct.unpack("<f", struct.pack("<f", float(v)))[0]
    if not math.isfinite(q):
        raise ValueError(f"Non-finite float value: {v}")
    return 0.0 if q == 0.0 else q


def v3_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_scale(a: tuple[float, float, float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def v3_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v3_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v3_len(a: tuple[float, float, float]) -> float:
    return math.sqrt(v3_dot(a, a))


def v3_norm(a: tuple[float, float, float]) -> tuple[float, float, float]:
    l = v3_len(a)
    if l < 1e-12:
        raise ValueError(f"Cannot normalize zero vector {a}")
    return (a[0] / l, a[1] / l, a[2] / l)


# ---------------------------------------------------------------------------
# Vectis quaternion & camera math (mirrors crates/vectis-math/src/quat.rs & camera.rs)
# ---------------------------------------------------------------------------

def quat_from_axis_angle(axis: tuple[float, float, float], rad: float) -> tuple[float, float, float, float]:
    u = v3_norm(axis)
    h = 0.5 * rad
    s, c = math.sin(h), math.cos(h)
    return (u[0] * s, u[1] * s, u[2] * s, c)


def quat_mul(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_from_euler_deg(pitch_deg: float, yaw_deg: float, roll_deg: float) -> tuple[float, float, float, float]:
    """Intrinsic YXZ order: q = q_y(yaw) * q_x(pitch) * q_z(roll), matching Vectis Quat::from_euler_deg."""
    qy = quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(yaw_deg))
    qx = quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(pitch_deg))
    qz = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(roll_deg))
    q = quat_mul(quat_mul(qy, qx), qz)
    l = math.sqrt(sum(c * c for c in q))
    q = tuple(c / l for c in q)
    # Canonicalize hemisphere (matching Quat::canonicalize)
    x, y, z, w = (0.0 if c == 0.0 else c for c in q)
    if w < 0.0 or (w == 0.0 and (x < 0.0 or (x == 0.0 and (y < 0.0 or (y == 0.0 and z < 0.0))))):
        x, y, z, w = -x, -y, -z, -w
    return (0.0 if x == 0.0 else x, 0.0 if y == 0.0 else y, 0.0 if z == 0.0 else z, 0.0 if w == 0.0 else w)


def quat_rotate_vec3(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    qx, qy, qz, qw = q
    qv = (qx, qy, qz)
    t = v3_scale(v3_cross(qv, v), 2.0)
    return v3_add(v3_add(v, v3_scale(t, qw)), v3_cross(qv, t))


def transform_point_vectis(
    v_local: tuple[float, float, float],
    position: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    quat_xyzw: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Exact Vectis transform: v_world = position + q.rotate(v_local * half_extents)."""
    scaled = (v_local[0] * half_extents[0], v_local[1] * half_extents[1], v_local[2] * half_extents[2])
    rot = quat_rotate_vec3(quat_xyzw, scaled)
    return v3_add(position, rot)


def transform_local_bounds_world(
    local_min: tuple[float, float, float],
    local_max: tuple[float, float, float],
    position: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    quat_xyzw: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float], list[tuple[float, float, float]]]:
    corners = []
    for ix in (local_min[0], local_max[0]):
        for iy in (local_min[1], local_max[1]):
            for iz in (local_min[2], local_max[2]):
                corners.append(transform_point_vectis((ix, iy, iz), position, half_extents, quat_xyzw))
    wmin = (min(c[0] for c in corners), min(c[1] for c in corners), min(c[2] for c in corners))
    wmax = (max(c[0] for c in corners), max(c[1] for c in corners), max(c[2] for c in corners))
    return wmin, wmax, corners


def project_point_vectis(
    world_pt: tuple[float, float, float],
    cam_pos: tuple[float, float, float],
    cam_target: tuple[float, float, float],
    vfov_deg: float,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Exact Vectis perspective projection matching crates/vectis-math/src/camera.rs."""
    fwd = v3_norm(v3_sub(cam_target, cam_pos))
    up_hint = (0.0, 0.0, -1.0) if abs(fwd[1]) > 0.9999 else (0.0, 1.0, 0.0)
    right = v3_norm(v3_cross(fwd, up_hint))
    up = v3_norm(v3_cross(right, fwd))

    aspect = width / float(height)
    sy = 1.0 / math.tan(0.5 * math.radians(vfov_deg))
    sx = sy / aspect

    rel = v3_sub(world_pt, cam_pos)
    z_fwd = v3_dot(rel, fwd)
    x_right = v3_dot(rel, right)
    y_up = v3_dot(rel, up)

    ndc_x = (x_right * sx) / z_fwd
    ndc_y = (y_up * sy) / z_fwd
    # Top-left pixel origin (0,0), x right, y down (matching docs/rendering_and_snapshots.md)
    px_x = (ndc_x * 0.5 + 0.5) * width
    px_y = (0.5 - ndc_y * 0.5) * height
    return {
        "depth_m": round(z_fwd, 6),
        "ndc_x": round(ndc_x, 6),
        "ndc_y": round(ndc_y, 6),
        "px_x": round(px_x, 2),
        "px_y": round(px_y, 2),
        "in_frame": (z_fwd > 0.25) and (0.0 <= px_x < width) and (0.0 <= px_y < height),
    }


# ---------------------------------------------------------------------------
# Pure-Python deterministic PNG encoder (RGB / RGBA, 8-bit)
# ---------------------------------------------------------------------------

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png(width: int, height: int, channels: int, pixels: bytes | bytearray) -> bytes:
    if channels == 3:
        color_type = 2
    elif channels == 4:
        color_type = 6
    else:
        raise ValueError(f"Unsupported PNG channel count: {channels}")
    expected = width * height * channels
    if len(pixels) != expected:
        raise ValueError(f"Pixel buffer size {len(pixels)} != expected {expected}")

    row_bytes = width * channels
    raw = bytearray((row_bytes + 1) * height)
    dst = 0
    for y in range(height):
        raw[dst] = 0  # Filter type 0 (None) — fast & 100% deterministic
        dst += 1
        src = y * row_bytes
        raw[dst : dst + row_bytes] = pixels[src : src + row_bytes]
        dst += row_bytes

    compressed = zlib.compress(bytes(raw), level=9)
    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def make_solid_rgb(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    return bytes(rgb) * (width * height)


def write_bytes(path: Path, data: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def write_text(path: Path, text: str) -> str:
    return write_bytes(path, text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Geometry primitive builder (strict CCW, unit normals, unit orthogonal tangents)
# ---------------------------------------------------------------------------

class PrimitiveBuilder:
    def __init__(self, material_index: int, name: str = "") -> None:
        self.material_index = material_index
        self.name = name
        self.positions: list[tuple[float, float, float]] = []
        self.normals: list[tuple[float, float, float]] = []
        self.tangents: list[tuple[float, float, float, float]] = []
        self.uvs: list[tuple[float, float]] = []
        self.indices: list[int] = []

    def add_vertex(
        self,
        pos: tuple[float, float, float],
        norm: tuple[float, float, float],
        tan: tuple[float, float, float, float],
        uv: tuple[float, float],
    ) -> int:
        n = v3_norm(norm)
        t_xyz = v3_norm((tan[0], tan[1], tan[2]))
        # Gram-Schmidt orthogonalize T against N
        d = v3_dot(n, t_xyz)
        t_orth = v3_norm(v3_sub(t_xyz, v3_scale(n, d)))
        w = 1.0 if tan[3] >= 0.0 else -1.0

        idx = len(self.positions)
        self.positions.append((f32(pos[0]), f32(pos[1]), f32(pos[2])))
        self.normals.append((f32(n[0]), f32(n[1]), f32(n[2])))
        self.tangents.append((f32(t_orth[0]), f32(t_orth[1]), f32(t_orth[2]), f32(w)))
        self.uvs.append((f32(uv[0]), f32(uv[1])))
        return idx

    def add_tri(self, i0: int, i1: int, i2: int) -> None:
        self.indices.extend((i0, i1, i2))

    def add_quad_ccw(
        self,
        p00: tuple[float, float, float],  # bottom-left (u0, v1) or (u_left, v_bot)
        p10: tuple[float, float, float],  # bottom-right
        p11: tuple[float, float, float],  # top-right
        p01: tuple[float, float, float],  # top-left
        uv00: tuple[float, float],
        uv10: tuple[float, float],
        uv11: tuple[float, float],
        uv01: tuple[float, float],
        normal: tuple[float, float, float] | None = None,
    ) -> None:
        """Add a CCW quad (p00 -> p10 -> p11, p00 -> p11 -> p01) with exact OpenGL tangent basis.

        Convention (glTF 2.0 + OpenGL +Y normal maps):
          T = +dp/du, B_gl = -dp/dv_gltf, w = +1 if dot(cross(N, T), B_gl) >= 0 else -1.
        """
        e1 = v3_sub(p10, p00)
        e2 = v3_sub(p01, p00)
        n = v3_norm(normal if normal is not None else v3_cross(e1, e2))

        # Solve e1 = T*du1 + B_gltf*dv1, e2 = T*du2 + B_gltf*dv2
        du1, dv1 = uv10[0] - uv00[0], uv10[1] - uv00[1]
        du2, dv2 = uv01[0] - uv00[0], uv01[1] - uv00[1]
        det = du1 * dv2 - dv1 * du2
        if abs(det) > 1e-12:
            inv_det = 1.0 / det
            t_vec = v3_scale(v3_sub(v3_scale(e1, dv2), v3_scale(e2, dv1)), inv_det)
            b_gltf = v3_scale(v3_sub(v3_scale(e2, du1), v3_scale(e1, du2)), inv_det)
            t_unit = v3_norm(t_vec)
            # OpenGL normal-map +Y points toward decreasing glTF v (-dp/dv_gltf)
            b_gl = v3_norm(v3_scale(b_gltf, -1.0))
            w = 1.0 if v3_dot(v3_cross(n, t_unit), b_gl) >= 0.0 else -1.0
        else:
            t_unit = v3_norm(e1)
            w = 1.0

        tan = (t_unit[0], t_unit[1], t_unit[2], w)
        v0 = self.add_vertex(p00, n, tan, uv00)
        v1 = self.add_vertex(p10, n, tan, uv10)
        v2 = self.add_vertex(p11, n, tan, uv11)
        v3 = self.add_vertex(p01, n, tan, uv01)
        self.add_tri(v0, v1, v2)
        self.add_tri(v0, v2, v3)

    def add_box(
        self,
        xmin: float,
        xmax: float,
        ymin: float,
        ymax: float,
        zmin: float,
        zmax: float,
    ) -> None:
        """Add an axis-aligned box with outward CCW faces and metric UVs."""
        w = xmax - xmin
        h = ymax - ymin
        d = zmax - zmin
        # +Z front
        self.add_quad_ccw(
            (xmin, ymin, zmax), (xmax, ymin, zmax), (xmax, ymax, zmax), (xmin, ymax, zmax),
            (0.0, h), (w, h), (w, 0.0), (0.0, 0.0), (0.0, 0.0, 1.0),
        )
        # -Z back
        self.add_quad_ccw(
            (xmax, ymin, zmin), (xmin, ymin, zmin), (xmin, ymax, zmin), (xmax, ymax, zmin),
            (0.0, h), (w, h), (w, 0.0), (0.0, 0.0), (0.0, 0.0, -1.0),
        )
        # +X right
        self.add_quad_ccw(
            (xmax, ymin, zmax), (xmax, ymin, zmin), (xmax, ymax, zmin), (xmax, ymax, zmax),
            (0.0, h), (d, h), (d, 0.0), (0.0, 0.0), (1.0, 0.0, 0.0),
        )
        # -X left
        self.add_quad_ccw(
            (xmin, ymin, zmin), (xmin, ymin, zmax), (xmin, ymax, zmax), (xmin, ymax, zmin),
            (0.0, h), (d, h), (d, 0.0), (0.0, 0.0), (-1.0, 0.0, 0.0),
        )
        # +Y top
        self.add_quad_ccw(
            (xmin, ymax, zmax), (xmax, ymax, zmax), (xmax, ymax, zmin), (xmin, ymax, zmin),
            (0.0, d), (w, d), (w, 0.0), (0.0, 0.0), (0.0, 1.0, 0.0),
        )
        # -Y bottom
        self.add_quad_ccw(
            (xmin, ymin, zmin), (xmax, ymin, zmin), (xmax, ymin, zmax), (xmin, ymin, zmax),
            (0.0, d), (w, d), (w, 0.0), (0.0, 0.0), (0.0, -1.0, 0.0),
        )

    def add_uv_sphere(
        self,
        center: tuple[float, float, float],
        radius: float,
        lon_segs: int = 48,
        lat_segs: int = 24,
        uv_u_range: tuple[float, float] = (0.0, 1.0),
        uv_v_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """Add a smooth right-handed CCW UV sphere with exact analytic tangents everywhere.

        Avoids degenerate zero-area cap triangles by emitting pole fans cleanly with
        non-zero triangle area and exact analytic longitude tangents (w = +1.0).
        """
        cx, cy, cz = center
        u0, u1 = uv_u_range
        v0, v1 = uv_v_range

        # Build latitude rings from j=0 (top pole, phi=0) to j=lat_segs (bottom pole, phi=pi)
        ring_starts: list[int] = []
        for j in range(lat_segs + 1):
            t_v = j / lat_segs
            phi = math.pi * t_v
            sin_p = math.sin(phi)
            cos_p = math.cos(phi)
            # Snap exact pole Y to prevent float trig drift from min/max bounds
            if j == 0:
                sin_p, cos_p = 0.0, 1.0
            elif j == lat_segs:
                sin_p, cos_p = 0.0, -1.0
            elif j * 2 == lat_segs:
                sin_p, cos_p = 1.0, 0.0

            v_coord = v0 + (v1 - v0) * t_v
            ring_starts.append(len(self.positions))
            for i in range(lon_segs + 1):
                t_u = i / lon_segs
                theta = -math.pi + 2.0 * math.pi * t_u
                sin_t = math.sin(theta)
                cos_t = math.cos(theta)
                if i == 0 or i == lon_segs:
                    sin_t, cos_t = 0.0, -1.0
                elif i * 2 == lon_segs:
                    sin_t, cos_t = 0.0, 1.0
                elif i * 4 == lon_segs:
                    sin_t, cos_t = -1.0, 0.0
                elif i * 4 == 3 * lon_segs:
                    sin_t, cos_t = 1.0, 0.0

                nx = sin_p * sin_t
                ny = cos_p
                nz = sin_p * cos_t
                px = cx + radius * nx
                py = cy + radius * ny
                pz = cz + radius * nz
                # Analytic +du tangent (cos(theta), 0, -sin(theta)); cross(N, T) == -dp/dv == B_gl -> w = +1.0
                tx = cos_t
                ty = 0.0
                tz = -sin_t
                u_coord = u0 + (u1 - u0) * t_u
                self.add_vertex((px, py, pz), (nx, ny, nz), (tx, ty, tz, 1.0), (u_coord, v_coord))

        stride = lon_segs + 1
        for j in range(lat_segs):
            r0 = ring_starts[j]
            r1 = ring_starts[j + 1]
            for i in range(lon_segs):
                a = r0 + i
                b = r1 + i
                c = r1 + i + 1
                d = r0 + i + 1
                if j == 0:
                    # Top pole fan: single non-degenerate CCW triangle (a is pole, b -> c goes +theta)
                    self.add_tri(a, b, c)
                elif j == lat_segs - 1:
                    # Bottom pole fan: single non-degenerate CCW triangle (b is pole)
                    self.add_tri(a, b, d)
                else:
                    self.add_tri(a, b, c)
                    self.add_tri(a, c, d)

    def add_cylinder_y(
        self,
        center_xz: tuple[float, float],
        y0: float,
        y1: float,
        r0: float,
        r1: float,
        segs: int = 32,
        cap_bottom: bool = True,
        cap_top: bool = True,
    ) -> None:
        """Add a vertical frustum/cylinder along +Y with exact CCW winding and unit tangents."""
        cx, cz = center_xz
        h = y1 - y0
        dr = r0 - r1
        slope_len = math.hypot(h, dr)
        ny_side = dr / slope_len
        nr_side = h / slope_len

        # Side strip
        base = len(self.positions)
        for i in range(segs + 1):
            t_u = i / segs
            theta = 2.0 * math.pi * t_u
            sin_t, cos_t = math.sin(theta), math.cos(theta)
            if i == 0 or i == segs:
                sin_t, cos_t = 0.0, 1.0
            n = (nr_side * sin_t, ny_side, nr_side * cos_t)
            tan = (cos_t, 0.0, -sin_t, 1.0)
            self.add_vertex((cx + r0 * sin_t, y0, cz + r0 * cos_t), n, tan, (t_u, 1.0))
            self.add_vertex((cx + r1 * sin_t, y1, cz + r1 * cos_t), n, tan, (t_u, 0.0))

        for i in range(segs):
            b0 = base + 2 * i
            t0 = b0 + 1
            b1 = b0 + 2
            t1 = b0 + 3
            self.add_tri(b0, b1, t1)
            self.add_tri(b0, t1, t0)

        if cap_top and r1 > 1e-6:
            c_idx = self.add_vertex((cx, y1, cz), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0, 1.0), (0.5, 0.5))
            rim = len(self.positions)
            for i in range(segs):
                theta = 2.0 * math.pi * (i / segs)
                sin_t, cos_t = math.sin(theta), math.cos(theta)
                self.add_vertex(
                    (cx + r1 * sin_t, y1, cz + r1 * cos_t),
                    (0.0, 1.0, 0.0),
                    (1.0, 0.0, 0.0, 1.0),
                    (0.5 + 0.5 * sin_t, 0.5 - 0.5 * cos_t),
                )
            for i in range(segs):
                # Looking down from +Y: (sin_t, cos_t) advances CCW as theta increases (+Z -> +X is CCW? Wait: cross((0,0,1), (1,0,0)) = (0,+1,0) -> YES! +Z -> +X is CCW around +Y!)
                self.add_tri(c_idx, rim + i, rim + ((i + 1) % segs))

        if cap_bottom and r0 > 1e-6:
            c_idx = self.add_vertex((cx, y0, cz), (0.0, -1.0, 0.0), (1.0, 0.0, 0.0, 1.0), (0.5, 0.5))
            rim = len(self.positions)
            for i in range(segs):
                theta = 2.0 * math.pi * (i / segs)
                sin_t, cos_t = math.sin(theta), math.cos(theta)
                self.add_vertex(
                    (cx + r0 * sin_t, y0, cz + r0 * cos_t),
                    (0.0, -1.0, 0.0),
                    (1.0, 0.0, 0.0, 1.0),
                    (0.5 + 0.5 * sin_t, 0.5 + 0.5 * cos_t),
                )
            for i in range(segs):
                self.add_tri(c_idx, rim + ((i + 1) % segs), rim + i)

    def validate(self) -> None:
        vcount = len(self.positions)
        assert vcount > 0, "Empty primitive"
        assert len(self.normals) == vcount
        assert len(self.tangents) == vcount
        assert len(self.uvs) == vcount
        assert len(self.indices) >= 3 and len(self.indices) % 3 == 0

        for i in range(vcount):
            n = self.normals[i]
            t = self.tangents[i]
            assert abs(v3_len(n) - 1.0) < 1e-4, f"Non-unit normal {n} at {i}"
            assert abs(v3_len((t[0], t[1], t[2])) - 1.0) < 1e-4, f"Non-unit tangent {t} at {i}"
            assert abs(v3_dot(n, (t[0], t[1], t[2]))) < 1e-4, f"Non-orthogonal N/T at {i}"
            assert t[3] in (-1.0, 1.0), f"Invalid tangent.w {t[3]} at {i}"

        for k in range(0, len(self.indices), 3):
            i0, i1, i2 = self.indices[k], self.indices[k + 1], self.indices[k + 2]
            assert 0 <= i0 < vcount and 0 <= i1 < vcount and 0 <= i2 < vcount
            p0, p1, p2 = self.positions[i0], self.positions[i1], self.positions[i2]
            face = v3_cross(v3_sub(p1, p0), v3_sub(p2, p0))
            area2 = v3_len(face)
            assert area2 > 1e-10, f"Degenerate triangle ({i0},{i1},{i2}) in {self.name}"
            navg = v3_add(v3_add(self.normals[i0], self.normals[i1]), self.normals[i2])
            assert v3_dot(face, navg) > 0.0, f"CW/inverted triangle ({i0},{i1},{i2}) in {self.name}"


# ---------------------------------------------------------------------------
# glTF 2.0 + .bin packager (supports emitting both full V0.4 & M2-compat proxy from same .bin!)
# ---------------------------------------------------------------------------

def pack_primitives_bin(prims: list[PrimitiveBuilder]) -> tuple[bytes, list[dict[str, Any]]]:
    """Pack primitives into a single 4-byte aligned .bin buffer and return layout metadata."""
    blob = bytearray()
    layouts: list[dict[str, Any]] = []

    def append_aligned(raw: bytes) -> tuple[int, int]:
        while len(blob) % 4 != 0:
            blob.append(0)
        offset = len(blob)
        blob.extend(raw)
        return offset, len(raw)

    for prim in prims:
        prim.validate()
        vcount = len(prim.positions)
        icount = len(prim.indices)

        pos_bytes = b"".join(struct.pack("<3f", *p) for p in prim.positions)
        norm_bytes = b"".join(struct.pack("<3f", *n) for n in prim.normals)
        tan_bytes = b"".join(struct.pack("<4f", *t) for t in prim.tangents)
        uv_bytes = b"".join(struct.pack("<2f", *u) for u in prim.uvs)
        idx_bytes = b"".join(struct.pack("<I", idx) for idx in prim.indices)

        pos_off, pos_len = append_aligned(pos_bytes)
        norm_off, norm_len = append_aligned(norm_bytes)
        tan_off, tan_len = append_aligned(tan_bytes)
        uv_off, uv_len = append_aligned(uv_bytes)
        idx_off, idx_len = append_aligned(idx_bytes)

        def vec_minmax(vecs: list[tuple[float, ...]], dim: int) -> tuple[list[float], list[float]]:
            return (
                [min(v[d] for v in vecs) for d in range(dim)],
                [max(v[d] for v in vecs) for d in range(dim)],
            )

        pmin, pmax = vec_minmax(prim.positions, 3)
        nmin, nmax = vec_minmax(prim.normals, 3)
        tmin, tmax = vec_minmax(prim.tangents, 4)
        umin, umax = vec_minmax(prim.uvs, 2)

        layouts.append({
            "name": prim.name,
            "material": prim.material_index,
            "vertex_count": vcount,
            "index_count": icount,
            "pos": {"offset": pos_off, "length": pos_len, "min": pmin, "max": pmax},
            "norm": {"offset": norm_off, "length": norm_len, "min": nmin, "max": nmax},
            "tan": {"offset": tan_off, "length": tan_len, "min": tmin, "max": tmax},
            "uv": {"offset": uv_off, "length": uv_len, "min": umin, "max": umax},
            "idx": {"offset": idx_off, "length": idx_len, "min": [min(prim.indices)], "max": [max(prim.indices)]},
        })

    return bytes(blob), layouts


def build_gltf_json(
    asset_name: str,
    bin_uri: str,
    bin_byte_length: int,
    layouts: list[dict[str, Any]],
    materials: list[dict[str, Any]],
    textures: list[dict[str, Any]],
    images: list[dict[str, Any]],
    samplers: list[dict[str, Any]],
    include_tangent: bool = True,
    material_overrides: list[int] | None = None,
) -> dict[str, Any]:
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    gltf_prims: list[dict[str, Any]] = []

    for pi, lay in enumerate(layouts):
        vcount = lay["vertex_count"]
        icount = lay["index_count"]

        def add_bv_acc(
            info: dict[str, Any],
            target: int,
            comp_type: int,
            acc_type: str,
            count: int,
        ) -> int:
            bv_idx = len(buffer_views)
            buffer_views.append({
                "buffer": 0,
                "byteOffset": info["offset"],
                "byteLength": info["length"],
                "target": target,
            })
            acc_idx = len(accessors)
            accessors.append({
                "bufferView": bv_idx,
                "componentType": comp_type,
                "count": count,
                "type": acc_type,
                "min": info["min"],
                "max": info["max"],
            })
            return acc_idx

        pos_acc = add_bv_acc(lay["pos"], TARGET_ARRAY_BUFFER, COMP_FLOAT, "VEC3", vcount)
        norm_acc = add_bv_acc(lay["norm"], TARGET_ARRAY_BUFFER, COMP_FLOAT, "VEC3", vcount)
        attrs: dict[str, int] = {
            "POSITION": pos_acc,
            "NORMAL": norm_acc,
        }
        if include_tangent:
            tan_acc = add_bv_acc(lay["tan"], TARGET_ARRAY_BUFFER, COMP_FLOAT, "VEC4", vcount)
            attrs["TANGENT"] = tan_acc
        uv_acc = add_bv_acc(lay["uv"], TARGET_ARRAY_BUFFER, COMP_FLOAT, "VEC2", vcount)
        attrs["TEXCOORD_0"] = uv_acc
        idx_acc = add_bv_acc(lay["idx"], TARGET_ELEMENT_ARRAY_BUFFER, COMP_UNSIGNED_INT, "SCALAR", icount)

        mat_idx = material_overrides[pi] if material_overrides is not None else lay["material"]
        gltf_prims.append({
            "attributes": attrs,
            "indices": idx_acc,
            "material": mat_idx,
            "mode": 4,
        })

    doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "Vectis tools/gen_v04_street_props.py (Bistro LookDev Rig)",
        },
        "scene": 0,
        "scenes": [{"name": asset_name, "nodes": [0]}],
        "nodes": [{"name": asset_name, "mesh": 0}],
        "meshes": [{"name": f"{asset_name}_mesh", "primitives": gltf_prims}],
        "buffers": [{"uri": bin_uri, "byteLength": bin_byte_length}],
        "bufferViews": buffer_views,
        "accessors": accessors,
        "materials": materials,
    }
    if samplers:
        doc["samplers"] = samplers
    if images:
        doc["images"] = images
    if textures:
        doc["textures"] = textures
    return doc


def compute_prims_bounds(prims: list[PrimitiveBuilder]) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    xs = [p[0] for pr in prims for p in pr.positions]
    ys = [p[1] for pr in prims for p in pr.positions]
    zs = [p[2] for pr in prims for p in pr.positions]
    return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


# ---------------------------------------------------------------------------
# Calibrated Texture Generators
# ---------------------------------------------------------------------------

def generate_roughness_ladder_textures() -> tuple[bytes, bytes, list[dict[str, Any]]]:
    """Generate 512x256 sRGB albedo and linear ORM for the 6x2 roughness ladder.

    Columns 0..5: roughness [0.05, 0.20, 0.40, 0.60, 0.80, 1.00] -> G = [13, 51, 102, 153, 204, 255].
    Row 0 (y in [0, 128), top):    metallic = 1.0 (B = 255), albedo sRGB = 243 (~0.90 linear chrome/silver).
    Row 1 (y in [128, 256), bottom): metallic = 0.0 (B = 0),   albedo sRGB = 118 (18% linear gray dielectric).
    """
    w, h = 512, 256
    nominal_rough = [0.05, 0.20, 0.40, 0.60, 0.80, 1.00]
    rough_u8 = [13, 51, 102, 153, 204, 255]
    col_bounds = [0, 85, 171, 256, 341, 427, 512]

    albedo = bytearray(w * h * 3)
    orm = bytearray(w * h * 3)

    for y in range(h):
        is_metal = y < 128
        a_val = 243 if is_metal else 118
        b_val = 255 if is_metal else 0
        for col in range(6):
            g_val = rough_u8[col]
            x0, x1 = col_bounds[col], col_bounds[col + 1]
            for x in range(x0, x1):
                off = (y * w + x) * 3
                albedo[off] = a_val
                albedo[off + 1] = a_val
                albedo[off + 2] = a_val
                orm[off] = 255  # AO = 1.0
                orm[off + 1] = g_val
                orm[off + 2] = b_val

    steps_meta = []
    for col in range(6):
        x0, x1 = col_bounds[col], col_bounds[col + 1]
        xc = (x0 + x1) // 2
        steps_meta.append({
            "step_index": col,
            "nominal_roughness": nominal_rough[col],
            "roughness_u8": rough_u8[col],
            "quantized_roughness": round(rough_u8[col] / 255.0, 6),
            "px_x_range": [x0, x1],
            "probe_px_x": xc,
            "uv_u_center": round((xc + 0.5) / w, 6),
            "uv_u_cell_safe": [round((x0 + 18) / w, 6), round((x1 - 18) / w, 6)],
        })

    return encode_png(w, h, 3, albedo), encode_png(w, h, 3, orm), steps_meta


def generate_m23_panel_textures() -> tuple[bytes, bytes, bytes, bytes, dict[str, Any]]:
    """Generate 256x256 textures for the compact M23 LookDev Matte Reference Panel.

    Features:
      - Albedo (sRGB): clean matte neutral stone/gray (156, 152, 146) interior with crisp 18% gray (118) border
        and asymmetric tick marks near the u=1 seam edge so UV mirroring across x=0 is immediately visible.
      - Normal (linear, OpenGL +Y up): exact flat [128, 128, 255] inside the central calibration probe zone
        (px in [64, 192) x [64, 192)), surrounded by analytic chamfered panel bevels & a raised ridge near u=0.84
        whose slopes verify mirrored tangent handedness (+1 left, -1 right) across the center seam.
      - Clean ORM (linear): R = AO (255 face, 192 recessed bevel grooves), G = 217 (0.85098 matte), B = 0 (dielectric).
      - Faulty ORM (linear): R = BIT-IDENTICAL AO, G = 20 (0.07843 glossy fault!), B = 0 (BIT-IDENTICAL).
    """
    w, h = 256, 256
    # Analytic height field in [0.0, 1.0] for crisp OpenGL tangent-space bevels
    height_map = [[0.5] * w for _ in range(h)]
    ao_map = [[255] * w for _ in range(h)]

    def groove_profile(dist: float, half_width: float) -> float:
        """Smooth triangular/trapezoidal recessed groove in [0, 1]."""
        if dist >= half_width:
            return 0.0
        return 1.0 - (dist / half_width)

    for y in range(h):
        for x in range(w):
            hval = 0.5
            ao = 255

            # Outer border recessed groove around the perimeter frame (pixels 20..36 from outer edges)
            # Note: right edge (x -> 255, u -> 1.0) is the mirror seam x = 0!
            # Keep the center probe zone [64, 192) x [64, 192) 100% flat (hval = 0.5, ao = 255).
            d_outer_box = min(x, y, h - 1 - y)
            # Frame groove at dist 22..34 on left/top/bottom
            g_frame = groove_profile(abs(d_outer_box - 28.0), 6.0)
            if x >= 220 and 36 <= y <= 219:
                # Raised vertical alignment rib cleanly inside frame groove near mirror seam (x in [224, 238])
                if 224 <= x <= 238:
                    t = (x - 224) / 14.0
                    # Raised ridge peaking at x=231 (t=0.5)
                    ridge = 1.0 - abs(2.0 * t - 1.0)
                    hval += 0.35 * ridge
            if 244 <= x <= 251 and 22 <= y <= 233:
                # Recessed seam bevel right next to x=0 mirror line
                g_seam = groove_profile(abs(x - 247.5), 3.5)
                hval -= 0.30 * g_seam
                ao = min(ao, int(round(255 - 63 * g_seam)))  # drops to 192 at center of groove

            if g_frame > 0.0 and x < 244:
                hval -= 0.30 * g_frame
                ao = min(ao, int(round(255 - 63 * g_frame)))  # drops to 192 at center of groove

            # Corner bevel chevrons outside the central probe zone [64, 192)
            if (x < 56 or x >= 200) and (y < 56 or y >= 200):
                pass  # already cleanly framed by border groove

            # Enforce strict exact flatness inside the central probe box [64, 192) x [64, 192)
            if 64 <= x < 192 and 64 <= y < 192:
                hval = 0.5
                ao = 255

            height_map[y][x] = hval
            ao_map[y][x] = ao

    albedo = bytearray(w * h * 3)
    normal = bytearray(w * h * 3)
    orm_clean = bytearray(w * h * 3)
    orm_faulty = bytearray(w * h * 3)

    slope_scale = 3.5
    for y in range(h):
        ym = max(0, y - 1)
        yp = min(h - 1, y + 1)
        for x in range(w):
            xm = max(0, x - 1)
            xp = min(w - 1, x + 1)

            # Albedo design: matte neutral stone-gray (156,152,146) interior, 18% gray (118) frame,
            # dark groove accent (96), subtle crosshair & calibration corner ticks outside probe zone
            if 64 <= x < 192 and 64 <= y < 192:
                ar, ag, ab = 156, 152, 146
            elif x < 22 or y < 22 or y >= 234:
                ar, ag, ab = 118, 118, 118  # 18% gray perimeter rim
            elif ao_map[y][x] < 230:
                ar, ag, ab = 104, 102, 99   # recessed bevel shadow tint
            elif 224 <= x <= 238 and 36 <= y <= 219:
                # Warm terracotta/ochre calibration alignment stripe beside the mirror seam
                ar, ag, ab = 186, 134, 102
            else:
                # Subtle 16px metric grid on the surround outside [64,192)
                if (x % 16 == 0) or (y % 16 == 0):
                    ar, ag, ab = 136, 134, 130
                else:
                    ar, ag, ab = 156, 152, 146

            # Analytic tangent-space OpenGL +Y normal
            if 64 <= x < 192 and 64 <= y < 192:
                nr_u8, ng_u8, nb_u8 = 128, 128, 255
            else:
                dh_du = (height_map[y][xp] - height_map[y][xm]) * 0.5 * slope_scale
                # Note: y increases downward (+v_gltf), so OpenGL +Y (up = -v_gltf) gradient is -(h(y-1) - h(y+1)) = (h(y+1) - h(y-1))
                # Check: if top edge of a raised bump has higher h below (y+1) than above (y-1), normal tilts UP (+Y -> +ng)!
                # Wait: h_up = height_map[ym], h_down = height_map[yp].
                # dh/dy_gl = (h_up - h_down) / 2. Normal = normalize((-dh/du, -dh/dy_gl, 1)) = normalize((-dh_du, (h_down - h_up)/2, 1)).
                # Verify: on top edge of a raised bump, h_down > h_up -> ny > 0 -> G > 128 -> tilts UP (+Y)! Exact!
                dh_dy_gl = (height_map[ym][x] - height_map[yp][x]) * 0.5 * slope_scale
                nx, ny, nz = v3_norm((-dh_du, -dh_dy_gl, 1.0))
                nr_u8 = max(0, min(255, int(round((nx * 0.5 + 0.5) * 255.0))))
                ng_u8 = max(0, min(255, int(round((ny * 0.5 + 0.5) * 255.0))))
                nb_u8 = max(128, min(255, int(round((nz * 0.5 + 0.5) * 255.0))))

            off = (y * w + x) * 3
            albedo[off] = ar
            albedo[off + 1] = ag
            albedo[off + 2] = ab

            normal[off] = nr_u8
            normal[off + 1] = ng_u8
            normal[off + 2] = nb_u8

            ao_u8 = ao_map[y][x]
            orm_clean[off] = ao_u8
            orm_clean[off + 1] = 217  # 217/255 = 0.8509804 (matte baseline)
            orm_clean[off + 2] = 0    # dielectric

            orm_faulty[off] = ao_u8   # BIT-IDENTICAL R (AO)
            orm_faulty[off + 1] = 20  # 20/255 = 0.0784314 (corrupted glossy fault!)
            orm_faulty[off + 2] = 0   # BIT-IDENTICAL B (Metallic)

    # Pixel-level invariance self-test
    for idx in range(0, w * h * 3, 3):
        assert orm_clean[idx] == orm_faulty[idx], "AO R channel drifted!"
        assert orm_clean[idx + 2] == orm_faulty[idx + 2] == 0, "Metallic B channel drifted!"
        assert orm_clean[idx + 1] == 217 and orm_faulty[idx + 1] == 20, "Roughness G mismatch!"

    meta = {
        "resolution": [w, h],
        "flat_probe_px_box": [64, 64, 192, 192],
        "probe_pixel": [128, 128],
        "probe_uv": [round((128 + 0.5) / w, 6), round((128 + 0.5) / h, 6)],
        "probe_albedo_srgb_u8": [156, 152, 146],
        "probe_albedo_linear": [round(srgb_u8_to_linear(c), 6) for c in (156, 152, 146)],
        "probe_normal_u8": [128, 128, 255],
        "probe_orm_clean_u8": [255, 217, 0],
        "probe_orm_faulty_u8": [255, 20, 0],
        "groove_probe_pixel": [28, 128],
        "groove_probe_orm_clean_u8": [ao_map[128][28], 217, 0],
        "groove_probe_orm_faulty_u8": [ao_map[128][28], 20, 0],
        "seam_ridge_px_x_range": [224, 238],
    }
    return (
        encode_png(w, h, 3, albedo),
        encode_png(w, h, 3, normal),
        encode_png(w, h, 3, orm_clean),
        encode_png(w, h, 3, orm_faulty),
        meta,
    )


# ---------------------------------------------------------------------------
# Prop Geometry Builders (all Y-up, meters, CCW, min_y = 0.000)
# ---------------------------------------------------------------------------

def build_calibration_sphere_prims(radius: float = 0.30, plinth_h: float = 0.10) -> list[PrimitiveBuilder]:
    """Build a 0.60m diameter LookDev sphere resting cleanly on a 0.10m chamfered dark matte plinth.

    Exact total dimensions: W = 0.600m, H = 0.700m, D = 0.600m, min_y = 0.000m.
    Primitive 0: Sphere (material 0), y in [0.10, 0.70].
    Primitive 1: Plinth (material 1), y in [0.00, 0.10] + recessed collar up to y = 0.115 inside sphere shadow.
    """
    sphere = PrimitiveBuilder(material_index=0, name="calibration_sphere")
    sphere.add_uv_sphere(center=(0.0, plinth_h + radius, 0.0), radius=radius, lon_segs=64, lat_segs=32)

    plinth = PrimitiveBuilder(material_index=1, name="calibration_plinth")
    # Chamfered cylindrical pedestal (diameter 0.40m <= 0.60m sphere diameter)
    # Bottom foot y=0.00 -> 0.015 (bevel out from r=0.195 to r=0.200)
    plinth.add_cylinder_y((0.0, 0.0), 0.000, 0.015, 0.195, 0.200, segs=32, cap_bottom=True, cap_top=False)
    # Main cylindrical body y=0.015 -> 0.088 (r=0.200)
    plinth.add_cylinder_y((0.0, 0.0), 0.015, 0.088, 0.200, 0.200, segs=32, cap_bottom=False, cap_top=False)
    # Top chamfer y=0.088 -> 0.100 (r=0.200 -> 0.185)
    plinth.add_cylinder_y((0.0, 0.0), 0.088, 0.100, 0.200, 0.185, segs=32, cap_bottom=False, cap_top=True)
    # Seated cradle collar y=0.100 -> 0.114 (r=0.115 -> 0.090; sphere radius at y=0.114 is sqrt(0.3^2-0.286^2)=0.0906m)
    plinth.add_cylinder_y((0.0, 0.0), 0.100, 0.114, 0.115, 0.090, segs=32, cap_bottom=False, cap_top=True)

    return [sphere, plinth]


def build_roughness_ladder_prims(steps_meta: list[dict[str, Any]]) -> tuple[list[PrimitiveBuilder], list[dict[str, Any]]]:
    """Build 6-step dual-row roughness ladder rack (exact 1.80m x 1.20m x 0.30m, min_y = 0.000).

    Primitive 0: Dark matte calibration rack frame + sphere mounting pins (material 0).
    Primitives 1..6: Top row metallic=1.0 spheres (roughness 0.05..1.00, material 1 in full glTF).
    Primitives 7..12: Bottom row dielectric=0.0 spheres (roughness 0.05..1.00, material 1 in full glTF).
    """
    frame = PrimitiveBuilder(material_index=0, name="ladder_rack_frame")
    # Two full-depth stabilizer feet resting cleanly on y = 0.000 (z in [-0.15, +0.15], x in [-0.90, +0.90])
    frame.add_box(-0.90, -0.82, 0.00, 0.06, -0.15, 0.15)
    frame.add_box(0.82, 0.90, 0.00, 0.06, -0.15, 0.15)
    # Bottom crossbar resting on y = 0.000
    frame.add_box(-0.82, 0.82, 0.00, 0.06, -0.09, -0.03)
    # Left & right vertical uprights up to exact H = 1.200m
    frame.add_box(-0.90, -0.84, 0.06, 1.20, -0.09, 0.03)
    frame.add_box(0.84, 0.90, 0.06, 1.20, -0.09, 0.03)
    # Top rail reaching y = 1.200m
    frame.add_box(-0.84, 0.84, 1.14, 1.20, -0.09, 0.03)
    # Mid divider bar between metallic (top) and dielectric (bottom) rows
    frame.add_box(-0.84, 0.84, 0.63, 0.67, -0.09, -0.02)
    # Matte recessed back baffle behind both rows
    frame.add_box(-0.84, 0.84, 0.06, 1.14, -0.09, -0.06)

    col_xs = [-0.65, -0.39, -0.13, 0.13, 0.39, 0.65]
    rows = [
        {"row_name": "metallic", "row_index": 0, "y_center": 0.88, "metallic": 1.0, "uv_v_safe": (0.10, 0.40)},
        {"row_name": "dielectric", "row_index": 1, "y_center": 0.38, "metallic": 0.0, "uv_v_safe": (0.60, 0.90)},
    ]
    sphere_r = 0.11  # diameter = 0.22m
    sphere_z = 0.03  # front tip at z = +0.14m <= 0.15m

    prims: list[PrimitiveBuilder] = [frame]
    sample_records: list[dict[str, Any]] = []

    for row in rows:
        yc = row["y_center"]
        v_range = row["uv_v_safe"]
        for col_idx, xc in enumerate(col_xs):
            step = steps_meta[col_idx]
            # Short horizontal mounting stem connecting back baffle (z=-0.06) into sphere rear (z=0.03)
            frame.add_box(xc - 0.018, xc + 0.018, yc - 0.018, yc + 0.018, -0.06, sphere_z - 0.04)

            sp = PrimitiveBuilder(
                material_index=1,
                name=f"sphere_{row['row_name']}_r{step['roughness_u8']:03d}",
            )
            sp.add_uv_sphere(
                center=(xc, yc, sphere_z),
                radius=sphere_r,
                lon_segs=36,
                lat_segs=18,
                uv_u_range=tuple(step["uv_u_cell_safe"]),
                uv_v_range=v_range,
            )
            prims.append(sp)
            sample_records.append({
                "primitive_index": len(prims) - 1,
                "row": row["row_name"],
                "step_index": col_idx,
                "local_center": [xc, yc, sphere_z],
                "radius_m": sphere_r,
                "metallic": row["metallic"],
                "metallic_u8": 255 if row["metallic"] > 0.5 else 0,
                "albedo_srgb_u8": 243 if row["metallic"] > 0.5 else 118,
                "nominal_roughness": step["nominal_roughness"],
                "roughness_u8": step["roughness_u8"],
                "quantized_roughness": step["quantized_roughness"],
                "probe_px": [step["probe_px_x"], 64 if row["row_index"] == 0 else 192],
            })

    return prims, sample_records


def build_m23_matte_panel_prims() -> list[PrimitiveBuilder]:
    """Build compact LookDev M23 matte reference panel (exact 0.80m x 1.00m x 0.16m, min_y = 0.000).

    Primitive 0: Dark matte calibration base foot + backing housing (material 0).
    Primitive 1: Front calibrated matte face split at x=0 with mirrored UVs and opposite tangent
                 handedness (left x in [-0.36, 0.0]: u 0->1, T=(+1,0,0,+1);
                             right x in [0.0, +0.36]: u 1->0, T=(-1,0,0,-1)).
    """
    housing = PrimitiveBuilder(material_index=0, name="m23_panel_housing")
    # Heavy calibration foot resting cleanly on y = 0.000 (0.80m x 0.10m x 0.16m)
    housing.add_box(-0.40, 0.40, 0.00, 0.10, -0.08, 0.08)
    # Upright backing frame (0.80m x 0.90m x 0.10m, y in [0.10, 1.00], z in [-0.05, +0.05])
    housing.add_box(-0.40, 0.40, 0.10, 1.00, -0.05, 0.05)

    face = PrimitiveBuilder(material_index=1, name="m23_panel_mirrored_face")
    z_front = 0.052
    y_bot, y_top = 0.14, 0.96
    # Left half: x in [-0.36, 0.0], u: 0.0 -> 1.0, v: 0.0 (top) -> 1.0 (bottom) => T = (+1, 0, 0, +1)
    face.add_quad_ccw(
        (-0.36, y_bot, z_front), (0.00, y_bot, z_front), (0.00, y_top, z_front), (-0.36, y_top, z_front),
        (0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0),
        normal=(0.0, 0.0, 1.0),
    )
    # Right half (mirrored UV across x = 0): x in [0.0, +0.36], u: 1.0 -> 0.0, v: 0.0 -> 1.0 => T = (-1, 0, 0, -1)
    face.add_quad_ccw(
        (0.00, y_bot, z_front), (0.36, y_bot, z_front), (0.36, y_top, z_front), (0.00, y_top, z_front),
        (1.0, 1.0), (0.0, 1.0), (0.0, 0.0), (1.0, 0.0),
        normal=(0.0, 0.0, 1.0),
    )

    # Verify mirrored tangent handedness across x = 0 seam
    ws = {t[3] for t in face.tangents}
    assert ws == {-1.0, 1.0}, f"Expected both +1 and -1 tangent handedness on mirrored panel, got {ws}"
    return [housing, face]


# ---------------------------------------------------------------------------
# Main generator pipeline
# ---------------------------------------------------------------------------

def generate_all() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rig_dir = OUT_DIR / "rig_world"
    m2_dir = OUT_DIR / "rig_world_m2_compat"
    proxies_dir = m2_dir / "proxies"

    file_hashes: dict[str, dict[str, Any]] = {}

    def record(path: Path, data: bytes) -> str:
        digest = write_bytes(path, data)
        rel = path.relative_to(OUT_DIR).as_posix()
        file_hashes[rel] = {"bytes": len(data), "sha256": digest}
        return digest

    def record_text(path: Path, text: str) -> str:
        return record(path, text.encode("utf-8"))

    def record_json(path: Path, obj: Any) -> str:
        return record_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")

    # 1. Generate all calibrated PNG textures
    record(OUT_DIR / "prop_plinth_albedo_srgb.png", encode_png(64, 64, 3, make_solid_rgb(64, 64, (52, 52, 54))))
    record(OUT_DIR / "prop_plinth_orm_linear.png", encode_png(64, 64, 3, make_solid_rgb(64, 64, (255, 230, 0))))

    record(OUT_DIR / "prop_gray_sphere_albedo_srgb.png", encode_png(64, 64, 3, make_solid_rgb(64, 64, (118, 118, 118))))
    record(OUT_DIR / "prop_gray_sphere_orm_linear.png", encode_png(64, 64, 3, make_solid_rgb(64, 64, (255, 255, 0))))

    record(OUT_DIR / "prop_metal_sphere_albedo_srgb.png", encode_png(64, 64, 3, make_solid_rgb(64, 64, (246, 246, 246))))
    record(OUT_DIR / "prop_metal_sphere_orm_linear.png", encode_png(64, 64, 3, make_solid_rgb(64, 64, (255, 13, 255))))

    ladder_albedo_png, ladder_orm_png, ladder_steps_meta = generate_roughness_ladder_textures()
    record(OUT_DIR / "prop_roughness_ladder_albedo_srgb.png", ladder_albedo_png)
    record(OUT_DIR / "prop_roughness_ladder_orm_linear.png", ladder_orm_png)

    panel_albedo_png, panel_normal_png, panel_orm_clean_png, panel_orm_faulty_png, panel_tex_meta = (
        generate_m23_panel_textures()
    )
    record(OUT_DIR / "prop_m23_panel_albedo_srgb.png", panel_albedo_png)
    record(OUT_DIR / "prop_m23_panel_normal_linear.png", panel_normal_png)
    record(OUT_DIR / "prop_m23_panel_orm_linear.png", panel_orm_clean_png)
    record(OUT_DIR / "prop_m23_panel_orm_faulty_linear.png", panel_orm_faulty_png)

    linear_repeat_sampler = {
        "magFilter": FILTER_LINEAR,
        "minFilter": FILTER_LINEAR_MIPMAP_LINEAR,
        "wrapS": WRAP_REPEAT,
        "wrapT": WRAP_REPEAT,
    }
    linear_clamp_sampler = {
        "magFilter": FILTER_LINEAR,
        "minFilter": FILTER_LINEAR_MIPMAP_LINEAR,
        "wrapS": WRAP_CLAMP_TO_EDGE,
        "wrapT": WRAP_CLAMP_TO_EDGE,
    }

    # 2. Build geometries, pack .bin files, and emit full V0.4 glTFs + M2-compat proxy glTFs
    prop_bounds: dict[str, dict[str, Any]] = {}

    # --- Prop A: 18% Gray Reference Sphere ---
    gray_prims = build_calibration_sphere_prims(radius=0.30, plinth_h=0.10)
    gray_bin, gray_layouts = pack_primitives_bin(gray_prims)
    record(OUT_DIR / "prop_gray_sphere.bin", gray_bin)
    gmin, gmax = compute_prims_bounds(gray_prims)
    assert abs(gmin[1] - 0.0) < 1e-6 and abs((gmax[1] - gmin[1]) - 0.70) < 1e-5
    assert abs((gmax[0] - gmin[0]) - 0.60) < 1e-5 and abs((gmax[2] - gmin[2]) - 0.60) < 1e-5
    prop_bounds["prop_gray_sphere"] = {"min": list(gmin), "max": list(gmax)}

    gray_gltf = build_gltf_json(
        asset_name="prop_gray_sphere",
        bin_uri="prop_gray_sphere.bin",
        bin_byte_length=len(gray_bin),
        layouts=gray_layouts,
        samplers=[linear_repeat_sampler],
        images=[
            {"uri": "prop_gray_sphere_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "prop_gray_sphere_orm_linear.png", "mimeType": "image/png"},
            {"uri": "prop_plinth_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "prop_plinth_orm_linear.png", "mimeType": "image/png"},
        ],
        textures=[
            {"sampler": 0, "source": 0},
            {"sampler": 0, "source": 1},
            {"sampler": 0, "source": 2},
            {"sampler": 0, "source": 3},
        ],
        materials=[
            {
                "name": "mat_gray_18_sphere",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 1, "texCoord": 0},
                },
                "occlusionTexture": {"index": 1, "texCoord": 0, "strength": 1.0},
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
            {
                "name": "mat_calibration_plinth",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 2, "texCoord": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 3, "texCoord": 0},
                },
                "occlusionTexture": {"index": 3, "texCoord": 0, "strength": 1.0},
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
        ],
        include_tangent=True,
    )
    record_json(OUT_DIR / "prop_gray_sphere.gltf", gray_gltf)

    gray_proxy = build_gltf_json(
        asset_name="prop_gray_sphere_m2_proxy",
        bin_uri="../../prop_gray_sphere.bin",
        bin_byte_length=len(gray_bin),
        layouts=gray_layouts,
        samplers=[linear_repeat_sampler],
        images=[
            {"uri": "../../prop_gray_sphere_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "../../prop_plinth_albedo_srgb.png", "mimeType": "image/png"},
        ],
        textures=[{"sampler": 0, "source": 0}, {"sampler": 0, "source": 1}],
        materials=[
            {
                "name": "mat_gray_18_sphere_m2",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                },
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
            {
                "name": "mat_calibration_plinth_m2",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 1, "texCoord": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": round(230 / 255.0, 6),
                },
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
        ],
        include_tangent=False,
    )
    record_json(proxies_dir / "prop_gray_sphere.gltf", gray_proxy)

    # --- Prop B: Chrome Metallic Reference Sphere ---
    metal_prims = build_calibration_sphere_prims(radius=0.30, plinth_h=0.10)
    metal_bin, metal_layouts = pack_primitives_bin(metal_prims)
    record(OUT_DIR / "prop_metal_sphere.bin", metal_bin)
    mmin, mmax = compute_prims_bounds(metal_prims)
    assert abs(mmin[1] - 0.0) < 1e-6 and abs((mmax[1] - mmin[1]) - 0.70) < 1e-5
    prop_bounds["prop_metal_sphere"] = {"min": list(mmin), "max": list(mmax)}

    metal_gltf = build_gltf_json(
        asset_name="prop_metal_sphere",
        bin_uri="prop_metal_sphere.bin",
        bin_byte_length=len(metal_bin),
        layouts=metal_layouts,
        samplers=[linear_repeat_sampler],
        images=[
            {"uri": "prop_metal_sphere_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "prop_metal_sphere_orm_linear.png", "mimeType": "image/png"},
            {"uri": "prop_plinth_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "prop_plinth_orm_linear.png", "mimeType": "image/png"},
        ],
        textures=[
            {"sampler": 0, "source": 0},
            {"sampler": 0, "source": 1},
            {"sampler": 0, "source": 2},
            {"sampler": 0, "source": 3},
        ],
        materials=[
            {
                "name": "mat_chrome_metal_sphere",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 1, "texCoord": 0},
                },
                "occlusionTexture": {"index": 1, "texCoord": 0, "strength": 1.0},
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
            {
                "name": "mat_calibration_plinth",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 2, "texCoord": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 3, "texCoord": 0},
                },
                "occlusionTexture": {"index": 3, "texCoord": 0, "strength": 1.0},
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
        ],
        include_tangent=True,
    )
    record_json(OUT_DIR / "prop_metal_sphere.gltf", metal_gltf)

    metal_proxy = build_gltf_json(
        asset_name="prop_metal_sphere_m2_proxy",
        bin_uri="../../prop_metal_sphere.bin",
        bin_byte_length=len(metal_bin),
        layouts=metal_layouts,
        samplers=[linear_repeat_sampler],
        images=[
            {"uri": "../../prop_metal_sphere_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "../../prop_plinth_albedo_srgb.png", "mimeType": "image/png"},
        ],
        textures=[{"sampler": 0, "source": 0}, {"sampler": 0, "source": 1}],
        materials=[
            {
                "name": "mat_chrome_metal_sphere_m2",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": 1.0,
                    "roughnessFactor": round(13 / 255.0, 6),
                },
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
            {
                "name": "mat_calibration_plinth_m2",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 1, "texCoord": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": round(230 / 255.0, 6),
                },
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
        ],
        include_tangent=False,
    )
    record_json(proxies_dir / "prop_metal_sphere.gltf", metal_proxy)

    # --- Prop C: 6-Step Dual-Row Roughness Ladder Rack ---
    ladder_prims, ladder_samples = build_roughness_ladder_prims(ladder_steps_meta)
    ladder_bin, ladder_layouts = pack_primitives_bin(ladder_prims)
    record(OUT_DIR / "prop_roughness_ladder.bin", ladder_bin)
    lmin, lmax = compute_prims_bounds(ladder_prims)
    assert abs(lmin[1] - 0.0) < 1e-6
    assert abs((lmax[0] - lmin[0]) - 1.80) < 1e-5
    assert abs((lmax[1] - lmin[1]) - 1.20) < 1e-5
    assert abs((lmax[2] - lmin[2]) - 0.30) < 1e-5
    prop_bounds["prop_roughness_ladder"] = {"min": list(lmin), "max": list(lmax)}

    ladder_gltf = build_gltf_json(
        asset_name="prop_roughness_ladder",
        bin_uri="prop_roughness_ladder.bin",
        bin_byte_length=len(ladder_bin),
        layouts=ladder_layouts,
        samplers=[linear_clamp_sampler, linear_repeat_sampler],
        images=[
            {"uri": "prop_plinth_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "prop_plinth_orm_linear.png", "mimeType": "image/png"},
            {"uri": "prop_roughness_ladder_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "prop_roughness_ladder_orm_linear.png", "mimeType": "image/png"},
        ],
        textures=[
            {"sampler": 1, "source": 0},
            {"sampler": 1, "source": 1},
            {"sampler": 0, "source": 2},
            {"sampler": 0, "source": 3},
        ],
        materials=[
            {
                "name": "mat_calibration_plinth",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": 0.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 1, "texCoord": 0},
                },
                "occlusionTexture": {"index": 1, "texCoord": 0, "strength": 1.0},
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
            {
                "name": "mat_roughness_ladder_samples",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 2, "texCoord": 0},
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 3, "texCoord": 0},
                },
                "occlusionTexture": {"index": 3, "texCoord": 0, "strength": 1.0},
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            },
        ],
        include_tangent=True,
    )
    record_json(OUT_DIR / "prop_roughness_ladder.gltf", ladder_gltf)

    # M2-compat proxy assigns per-sphere scalar roughness/metallic materials while sharing exact .bin!
    ladder_proxy_mats = [
        {
            "name": "mat_calibration_plinth_m2",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0, "texCoord": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": round(230 / 255.0, 6),
            },
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        }
    ]
    for s in ladder_samples:
        ladder_proxy_mats.append({
            "name": f"mat_ladder_{s['row']}_r{s['roughness_u8']:03d}_m2",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 1, "texCoord": 0},
                "metallicFactor": s["metallic"],
                "roughnessFactor": s["quantized_roughness"],
            },
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        })
    ladder_proxy = build_gltf_json(
        asset_name="prop_roughness_ladder_m2_proxy",
        bin_uri="../../prop_roughness_ladder.bin",
        bin_byte_length=len(ladder_bin),
        layouts=ladder_layouts,
        samplers=[linear_clamp_sampler, linear_repeat_sampler],
        images=[
            {"uri": "../../prop_plinth_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "../../prop_roughness_ladder_albedo_srgb.png", "mimeType": "image/png"},
        ],
        textures=[{"sampler": 1, "source": 0}, {"sampler": 0, "source": 1}],
        materials=ladder_proxy_mats,
        include_tangent=False,
        material_overrides=list(range(len(ladder_proxy_mats))),
    )
    record_json(proxies_dir / "prop_roughness_ladder.gltf", ladder_proxy)

    # --- Prop D: Compact M23 Matte Reference Panel + Pre-seeded Faulty Roughness Twin ---
    panel_prims = build_m23_matte_panel_prims()
    panel_bin, panel_layouts = pack_primitives_bin(panel_prims)
    panel_bin_sha = record(OUT_DIR / "prop_m23_matte_panel.bin", panel_bin)
    pmin, pmax = compute_prims_bounds(panel_prims)
    assert abs(pmin[1] - 0.0) < 1e-6
    assert abs((pmax[0] - pmin[0]) - 0.80) < 1e-5
    assert abs((pmax[1] - pmin[1]) - 1.00) < 1e-5
    assert abs((pmax[2] - pmin[2]) - 0.16) < 1e-5
    prop_bounds["prop_m23_matte_panel"] = {"min": list(pmin), "max": list(pmax)}

    def make_panel_gltf(asset_name: str, mat_name: str, orm_uri: str) -> dict[str, Any]:
        return build_gltf_json(
            asset_name=asset_name,
            bin_uri="prop_m23_matte_panel.bin",
            bin_byte_length=len(panel_bin),
            layouts=panel_layouts,
            samplers=[linear_clamp_sampler, linear_repeat_sampler],
            images=[
                {"uri": "prop_plinth_albedo_srgb.png", "mimeType": "image/png"},
                {"uri": "prop_plinth_orm_linear.png", "mimeType": "image/png"},
                {"uri": "prop_m23_panel_albedo_srgb.png", "mimeType": "image/png"},
                {"uri": "prop_m23_panel_normal_linear.png", "mimeType": "image/png"},
                {"uri": orm_uri, "mimeType": "image/png"},
            ],
            textures=[
                {"sampler": 1, "source": 0},
                {"sampler": 1, "source": 1},
                {"sampler": 0, "source": 2},
                {"sampler": 0, "source": 3},
                {"sampler": 0, "source": 4},
            ],
            materials=[
                {
                    "name": "mat_calibration_plinth",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 1.0,
                        "metallicRoughnessTexture": {"index": 1, "texCoord": 0},
                    },
                    "occlusionTexture": {"index": 1, "texCoord": 0, "strength": 1.0},
                    "alphaMode": "OPAQUE",
                    "doubleSided": False,
                },
                {
                    "name": mat_name,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 2, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 1.0,
                        "metallicRoughnessTexture": {"index": 4, "texCoord": 0},
                    },
                    "normalTexture": {"index": 3, "texCoord": 0, "scale": 1.0},
                    "occlusionTexture": {"index": 4, "texCoord": 0, "strength": 1.0},
                    "alphaMode": "OPAQUE",
                    "doubleSided": False,
                },
            ],
            include_tangent=True,
        )

    record_json(
        OUT_DIR / "prop_m23_matte_panel.gltf",
        make_panel_gltf("prop_m23_matte_panel", "mat_m23_matte_panel_clean", "prop_m23_panel_orm_linear.png"),
    )
    record_json(
        OUT_DIR / "prop_m23_matte_panel_faulty_roughness.gltf",
        make_panel_gltf(
            "prop_m23_matte_panel_faulty_roughness",
            "mat_m23_matte_panel_faulty_roughness",
            "prop_m23_panel_orm_faulty_linear.png",
        ),
    )

    def make_panel_proxy(asset_name: str, mat_name: str, roughness_scalar: float) -> dict[str, Any]:
        return build_gltf_json(
            asset_name=asset_name,
            bin_uri="../../prop_m23_matte_panel.bin",
            bin_byte_length=len(panel_bin),
            layouts=panel_layouts,
            samplers=[linear_clamp_sampler, linear_repeat_sampler],
            images=[
                {"uri": "../../prop_plinth_albedo_srgb.png", "mimeType": "image/png"},
                {"uri": "../../prop_m23_panel_albedo_srgb.png", "mimeType": "image/png"},
            ],
            textures=[{"sampler": 1, "source": 0}, {"sampler": 0, "source": 1}],
            materials=[
                {
                    "name": "mat_calibration_plinth_m2",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": round(230 / 255.0, 6),
                    },
                    "alphaMode": "OPAQUE",
                    "doubleSided": False,
                },
                {
                    "name": mat_name,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 1, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": roughness_scalar,
                    },
                    "alphaMode": "OPAQUE",
                    "doubleSided": False,
                },
            ],
            include_tangent=False,
        )

    record_json(
        proxies_dir / "prop_m23_matte_panel.gltf",
        make_panel_proxy("prop_m23_matte_panel_m2_proxy", "mat_m23_matte_panel_clean_m2", round(217 / 255.0, 6)),
    )
    record_json(
        proxies_dir / "prop_m23_matte_panel_faulty_roughness.gltf",
        make_panel_proxy(
            "prop_m23_matte_panel_faulty_roughness_m2_proxy",
            "mat_m23_matte_panel_faulty_m2",
            round(20 / 255.0, 6),
        ),
    )

    # 3. Standalone KDL Rig World + M2-Compat Dry-Run World
    # Street-corner LookDev arc (~4.8m wide x 1.0m deep) ready for Bistro sidewalk drop-in!
    entities_spec = [
        {
            "entity_id": "prop_gray_sphere",
            "asset_v04": "../prop_gray_sphere.gltf",
            "asset_m2": "proxies/prop_gray_sphere.gltf",
            "position": [-1.95, 0.0, 0.45],
            "half_extents": [1.0, 1.0, 1.0],
            "rotation_euler_deg": [0.0, 14.0, 0.0],
            "color": [1.0, 1.0, 1.0],
            "role": "18% diffuse gray LookDev reference sphere (D=0.60m, plinth 0.10m, H=0.70m)",
            "calibration": {
                "sphere_albedo_srgb_u8": [118, 118, 118],
                "sphere_albedo_linear_target": 0.18,
                "sphere_albedo_linear_decoded": round(srgb_u8_to_linear(118), 6),
                "sphere_orm_u8": [255, 255, 0],
                "sphere_roughness": 1.0,
                "sphere_metallic": 0.0,
            },
        },
        {
            "entity_id": "prop_metal_sphere",
            "asset_v04": "../prop_metal_sphere.gltf",
            "asset_m2": "proxies/prop_metal_sphere.gltf",
            "position": [-1.05, 0.0, 0.45],
            "half_extents": [1.0, 1.0, 1.0],
            "rotation_euler_deg": [0.0, 8.0, 0.0],
            "color": [1.0, 1.0, 1.0],
            "role": "Chrome metallic LookDev reference sphere (D=0.60m, plinth 0.10m, H=0.70m)",
            "calibration": {
                "sphere_albedo_srgb_u8": [246, 246, 246],
                "sphere_albedo_linear_target": 0.92,
                "sphere_albedo_linear_decoded": round(srgb_u8_to_linear(246), 6),
                "sphere_orm_u8": [255, 13, 255],
                "sphere_roughness_nominal": 0.05,
                "sphere_roughness_quantized": round(13 / 255.0, 6),
                "sphere_metallic": 1.0,
            },
        },
        {
            "entity_id": "prop_roughness_ladder",
            "asset_v04": "../prop_roughness_ladder.gltf",
            "asset_m2": "proxies/prop_roughness_ladder.gltf",
            "position": [0.45, 0.0, 0.0],
            "half_extents": [1.0, 1.0, 1.0],
            "rotation_euler_deg": [0.0, -3.0, 0.0],
            "color": [1.0, 1.0, 1.0],
            "role": "6-step dual-row (metallic + dielectric) roughness ladder rack (1.80x1.20x0.30m)",
            "calibration": {
                "roughness_steps_nominal": [0.05, 0.20, 0.40, 0.60, 0.80, 1.00],
                "roughness_steps_u8": [13, 51, 102, 153, 204, 255],
                "top_row_metallic": 1.0,
                "top_row_albedo_srgb_u8": [243, 243, 243],
                "bottom_row_metallic": 0.0,
                "bottom_row_albedo_srgb_u8": [118, 118, 118],
                "samples": ladder_samples,
            },
        },
        {
            "entity_id": "prop_m23_matte_panel",
            "asset_v04": "../prop_m23_matte_panel.gltf",
            "asset_m2": "proxies/prop_m23_matte_panel.gltf",
            "position": [2.15, 0.0, 0.20],
            "half_extents": [1.0, 1.0, 1.0],
            "rotation_euler_deg": None,  # exact identity quaternion [0,0,0,1]
            "color": [1.0, 1.0, 1.0],
            "role": "Compact LookDev matte reference panel w/ mirrored UV seam & M23 roughness-fault target (0.80x1.00x0.16m)",
            "calibration": panel_tex_meta,
        },
    ]

    def render_vworld(include_fault: bool, title_note: str) -> str:
        lines = [
            f"// {title_note}",
            "schema_version 1",
            "chunk_size 256.0",
            'units "meters"',
            "",
            "lighting {",
            "    sun_angle azimuth=38.0 elevation=48.0",
            "}",
            "",
            "layers {",
            '    layer "base_rig" path="layers/base_rig.vlayer"',
        ]
        if include_fault:
            lines.append('    layer "m23_fault_override" path="layers/m23_fault_override.vlayer"')
        lines.append("}")
        return "\n".join(lines) + "\n"

    def render_base_vlayer(use_m2: bool) -> str:
        lines = [
            "// Bistro Street-Corner LookDev Calibration Rig - Base Layer",
            "// Vectis local-to-world: v_world = position + rotation.rotate_vec3(v_local * half_extents)",
            "// Every glTF prop is authored in real-world meters with min_y = 0.000, so position.y = 0.0",
            "// and half_extents = (1.0, 1.0, 1.0) guarantee exact 1:1 metric scale and y = 0.000 ground contact.",
            "// Explicit neutral `color r=1.0 g=1.0 b=1.0` is required on textured glTF entities because Vectis",
            "// multiplies `base = m.factor.rgb * instance.tint * tex.rgb` (and omits default to 0.75).",
            "schema_version 1",
            "",
            'entity "ground_slab" {',
            '    asset "builtin:box"',
            "    position x=0.0 y=-0.25 z=0.0",
            "    half_extents x=20.0 y=0.25 z=20.0",
            "    color r=0.28 g=0.28 b=0.29",
            "}",
        ]
        for ent in entities_spec:
            asset_path = ent["asset_m2"] if use_m2 else ent["asset_v04"]
            px, py, pz = ent["position"]
            ex, ey, ez = ent["half_extents"]
            cr, cg, cb = ent["color"]
            lines.extend([
                "",
                f'entity "{ent["entity_id"]}" {{',
                f'    asset "{asset_path}"',
                f"    position x={px} y={py} z={pz}",
                f"    half_extents x={ex} y={ey} z={ez}",
            ])
            if ent["rotation_euler_deg"] is not None:
                rp, ry, rr = ent["rotation_euler_deg"]
                lines.append(f"    rotation pitch={rp} yaw={ry} roll={rr}")
            lines.extend([
                f"    color r={cr} g={cg} b={cb}",
                "}",
            ])
        return "\n".join(lines) + "\n"

    def render_fault_vlayer(use_m2: bool) -> str:
        fault_asset = (
            "proxies/prop_m23_matte_panel_faulty_roughness.gltf"
            if use_m2
            else "../prop_m23_matte_panel_faulty_roughness.gltf"
        )
        return (
            "// M23 Pre-seeded Roughness-Channel Fault Override Layer\n"
            "// Swaps ONLY prop_m23_matte_panel to the glossy G=20 (0.078) fault twin while sharing\n"
            "// bit-identical prop_m23_matte_panel.bin geometry, albedo, normal map, AO (R), and metallic (B).\n"
            "schema_version 1\n"
            "\n"
            'override "prop_m23_matte_panel" {\n'
            f'    asset "{fault_asset}"\n'
            "}\n"
        )

    record_text(
        rig_dir / "world.vworld",
        render_vworld(False, "Vectis V0.4 M22 Bistro Street-Corner LookDev Calibration Rig (Clean Baseline)"),
    )
    record_text(
        rig_dir / "world_m23_fault.vworld",
        render_vworld(True, "Vectis V0.4 M23 Pre-seeded Roughness-Channel Fault Preset World"),
    )
    record_text(rig_dir / "layers" / "base_rig.vlayer", render_base_vlayer(False))
    record_text(rig_dir / "layers" / "m23_fault_override.vlayer", render_fault_vlayer(False))

    record_text(
        m2_dir / "world.vworld",
        render_vworld(False, "Vectis M2-Compatible Dry-Run LookDev Rig (Clean Baseline; omits TANGENT/ORM/normalTexture)"),
    )
    record_text(
        m2_dir / "world_m23_fault.vworld",
        render_vworld(True, "Vectis M2-Compatible Dry-Run M23 Fault World (scalar roughnessFactor=20/255 override)"),
    )
    record_text(m2_dir / "layers" / "base_rig.vlayer", render_base_vlayer(True))
    record_text(m2_dir / "layers" / "m23_fault_override.vlayer", render_fault_vlayer(True))

    # 4. Compute exact world bounds, ground contact, and screen-space projections
    cameras = [
        {
            "camera_id": "cam_street_corner_8m",
            "role": "Primary 8m street-corner LookDev inspection view (all 4 props unobstructed)",
            "position": [0.0, 1.50, 8.00],
            "target": [0.0, 0.75, 0.00],
            "vertical_fov_deg": 50.0,
            "resolution": [1920, 1080],
        },
        {
            "camera_id": "cam_oblique_occlusion",
            "role": "Low side-oblique street view with intentional prop-over-prop depth occlusion",
            "position": [-4.60, 0.85, 1.75],
            "target": [1.50, 0.60, 0.15],
            "vertical_fov_deg": 50.0,
            "resolution": [1920, 1080],
        },
        {
            "camera_id": "cam_m23_closeup",
            "role": "Straight-on 2.0m close-up of prop_m23_matte_panel for M23 pixel-to-UV/channel picking",
            "position": [2.15, 0.55, 2.252],
            "target": [2.15, 0.55, 0.252],
            "vertical_fov_deg": 50.0,
            "resolution": [1920, 1080],
        },
    ]

    prop_layout_entries: list[dict[str, Any]] = []
    cam0_boxes: dict[str, tuple[float, float, float, float, float]] = {}
    cam1_boxes: dict[str, tuple[float, float, float, float, float]] = {}

    for ent in entities_spec:
        eid = ent["entity_id"]
        lmin = tuple(prop_bounds[eid]["min"])
        lmax = tuple(prop_bounds[eid]["max"])
        pos = tuple(ent["position"])
        ext = tuple(ent["half_extents"])
        if ent["rotation_euler_deg"] is not None:
            q = quat_from_euler_deg(*ent["rotation_euler_deg"])
        else:
            q = (0.0, 0.0, 0.0, 1.0)

        wmin, wmax, corners = transform_local_bounds_world(lmin, lmax, pos, ext, q)
        assert abs(wmin[1] - 0.0) < 1e-6, f"Ground contact violated for {eid}: world min_y={wmin[1]}"

        projections: dict[str, Any] = {}
        for cam in cameras:
            proj_pts = [
                project_point_vectis(c, tuple(cam["position"]), tuple(cam["target"]), cam["vertical_fov_deg"], cam["resolution"][0], cam["resolution"][1])
                for c in corners
            ]
            min_x = min(p["px_x"] for p in proj_pts)
            max_x = max(p["px_x"] for p in proj_pts)
            min_y = min(p["px_y"] for p in proj_pts)
            max_y = max(p["px_y"] for p in proj_pts)
            min_d = min(p["depth_m"] for p in proj_pts)
            max_d = max(p["depth_m"] for p in proj_pts)
            all_in = all(p["in_frame"] for p in proj_pts)
            projections[cam["camera_id"]] = {
                "px_bbox_xyxy": [round(min_x, 2), round(min_y, 2), round(max_x, 2), round(max_y, 2)],
                "projected_width_px": round(max_x - min_x, 2),
                "projected_height_px": round(max_y - min_y, 2),
                "depth_range_m": [round(min_d, 4), round(max_d, 4)],
                "fully_in_frame": all_in,
            }
            if cam["camera_id"] == "cam_street_corner_8m":
                assert all_in, f"{eid} clipped out of cam_street_corner_8m!"
                cam0_boxes[eid] = (min_x, min_y, max_x, max_y, 0.5 * (min_d + max_d))
            elif cam["camera_id"] == "cam_oblique_occlusion":
                cam1_boxes[eid] = (min_x, min_y, max_x, max_y, 0.5 * (min_d + max_d))

        prop_layout_entries.append({
            "entity_id": eid,
            "role": ent["role"],
            "asset_v04": ent["asset_v04"],
            "asset_m2_compat": ent["asset_m2"],
            "kdl_position": ent["position"],
            "kdl_half_extents": ent["half_extents"],
            "kdl_rotation_euler_deg": ent["rotation_euler_deg"] or [0.0, 0.0, 0.0],
            "quaternion_xyzw": [round(c, 8) for c in q],
            "local_bounds_m": {
                "min": [round(c, 6) for c in lmin],
                "max": [round(c, 6) for c in lmax],
                "dimensions_whd_m": [round(lmax[0] - lmin[0], 6), round(lmax[1] - lmin[1], 6), round(lmax[2] - lmin[2], 6)],
            },
            "world_bounds_m": {
                "min": [round(c, 6) for c in wmin],
                "max": [round(c, 6) for c in wmax],
            },
            "ground_contact": {
                "expected_ground_y_m": 0.0,
                "world_min_y_m": round(wmin[1], 6),
                "clearance_error_m": round(abs(wmin[1] - 0.0), 6),
                "grounded": abs(wmin[1] - 0.0) < 1e-6,
            },
            "screen_projections": projections,
            "calibration": ent["calibration"],
        })

    def find_overlaps(boxes: dict[str, tuple[float, float, float, float, float]]) -> list[dict[str, Any]]:
        ids = list(boxes.keys())
        overlaps = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = ids[i], ids[j]
                ax0, ay0, ax1, ay1, ad = boxes[a]
                bx0, by0, bx1, by1, bd = boxes[b]
                ox = min(ax1, bx1) - max(ax0, bx0)
                oy = min(ay1, by1) - max(ay0, by0)
                if ox > 0.0 and oy > 0.0:
                    fg, bg = (a, b) if ad < bd else (b, a)
                    overlaps.append({
                        "foreground": fg,
                        "background": bg,
                        "overlap_px_wh": [round(ox, 2), round(oy, 2)],
                    })
        return overlaps

    cam0_overlaps = find_overlaps(cam0_boxes)
    cam1_overlaps = find_overlaps(cam1_boxes)
    assert len(cam0_overlaps) == 0, f"Unexpected overlap in cam_street_corner_8m: {cam0_overlaps}"
    assert len(cam1_overlaps) >= 1, "Expected intentional occlusion pairs in cam_oblique_occlusion!"

    # 5. Build M23 fault_spec.json with exact probe coordinates on both mirrored halves
    # Left half: x in [-0.36, 0.0] maps u 0->1, y in [0.14, 0.96] maps v 1->0
    # At pixel (128, 128) -> u = 128.5/256 = 0.501953, v = 128.5/256 = 0.501953:
    u_probe = 128.5 / 256.0
    v_probe = 128.5 / 256.0
    local_y_probe = 0.96 - v_probe * (0.96 - 0.14)  # 0.548398m
    local_z_probe = 0.052
    panel_pos = (2.15, 0.0, 0.20)
    panel_probes = []
    for side_label, lx, tw in (
        ("left_unmirrored_half", -0.36 + u_probe * 0.36, 1.0),
        ("right_mirrored_half", 0.36 - u_probe * 0.36, -1.0),
    ):
        wpt = (panel_pos[0] + lx, panel_pos[1] + local_y_probe, panel_pos[2] + local_z_probe)
        panel_probes.append({
            "label": side_label,
            "tangent_handedness_w": tw,
            "texel_xy": [128, 128],
            "uv": [round(u_probe, 6), round(v_probe, 6)],
            "local_xyz_m": [round(lx, 6), round(local_y_probe, 6), round(local_z_probe, 6)],
            "world_xyz_m": [round(wpt[0], 6), round(wpt[1], 6), round(wpt[2], 6)],
            "projected_px_cam_street_corner_8m": project_point_vectis(
                wpt, tuple(cameras[0]["position"]), tuple(cameras[0]["target"]), 50.0, 1920, 1080
            ),
            "projected_px_cam_m23_closeup": project_point_vectis(
                wpt, tuple(cameras[2]["position"]), tuple(cameras[2]["target"]), 50.0, 1920, 1080
            ),
            "expected_clean_orm_u8": [255, 217, 0],
            "expected_clean_orm_linear": [1.0, round(217 / 255.0, 6), 0.0],
            "expected_faulty_orm_u8": [255, 20, 0],
            "expected_faulty_orm_linear": [1.0, round(20 / 255.0, 6), 0.0],
            "expected_normal_u8": [128, 128, 255],
            "expected_albedo_srgb_u8": [156, 152, 146],
        })

    fault_spec = {
        "schema_version": 1,
        "milestone": "M23",
        "title": "Pre-seeded Roughness-Channel Fault Preset (LookDev Matte Panel)",
        "entity_id": "prop_m23_matte_panel",
        "material_name_clean": "mat_m23_matte_panel_clean",
        "material_name_faulty": "mat_m23_matte_panel_faulty_roughness",
        "corrupted_channel": "G",
        "channel_meaning": "glTF metallicRoughnessTexture green channel (perceptual roughness)",
        "kdl_worlds": {
            "clean_baseline_world": "rig_world/world.vworld",
            "fault_preset_world": "rig_world/world_m23_fault.vworld",
            "fault_override_layer": "rig_world/layers/m23_fault_override.vlayer",
            "override_field_path": "asset",
            "m2_compat_clean_world": "rig_world_m2_compat/world.vworld",
            "m2_compat_fault_world": "rig_world_m2_compat/world_m23_fault.vworld",
        },
        "assets": {
            "baseline_gltf": "prop_m23_matte_panel.gltf",
            "baseline_gltf_sha256": file_hashes["prop_m23_matte_panel.gltf"]["sha256"],
            "faulty_gltf": "prop_m23_matte_panel_faulty_roughness.gltf",
            "faulty_gltf_sha256": file_hashes["prop_m23_matte_panel_faulty_roughness.gltf"]["sha256"],
            "shared_geometry_bin": "prop_m23_matte_panel.bin",
            "shared_geometry_bin_sha256": panel_bin_sha,
            "shared_albedo_png": "prop_m23_panel_albedo_srgb.png",
            "shared_albedo_sha256": file_hashes["prop_m23_panel_albedo_srgb.png"]["sha256"],
            "shared_normal_png": "prop_m23_panel_normal_linear.png",
            "shared_normal_sha256": file_hashes["prop_m23_panel_normal_linear.png"]["sha256"],
            "baseline_orm_png": "prop_m23_panel_orm_linear.png",
            "baseline_orm_sha256": file_hashes["prop_m23_panel_orm_linear.png"]["sha256"],
            "faulty_orm_png": "prop_m23_panel_orm_faulty_linear.png",
            "faulty_orm_sha256": file_hashes["prop_m23_panel_orm_faulty_linear.png"]["sha256"],
        },
        "channel_invariance": {
            "R_ao_bit_identical_all_pixels": True,
            "B_metallic_bit_identical_all_pixels": True,
            "G_clean_u8": 217,
            "G_clean_linear": round(217 / 255.0, 6),
            "G_faulty_u8": 20,
            "G_faulty_linear": round(20 / 255.0, 6),
            "G_delta_u8": -197,
            "G_delta_linear": round((20 - 217) / 255.0, 6),
            "groove_ao_probe_px": [28, 128],
            "groove_ao_clean_and_faulty_u8": panel_tex_meta["groove_probe_orm_clean_u8"][0],
        },
        "probes": panel_probes,
        "incremental_rebake_contract": {
            "geometry_hash_unchanged_on_fault_and_fix": True,
            "zero_geometry_rewrites_expected": True,
            "only_orm_texture_and_material_change": True,
            "undo_restores_exact_baseline_world_revision_and_readback": True,
            "old_snapshot_remains_queryable_after_fix_and_undo": True,
        },
    }
    record_json(OUT_DIR / "fault_spec.json", fault_spec)

    # 6. Write README.md BEFORE dimensions_and_layout.json so README's SHA-256 is also indexed
    gray_lin_str = f"{srgb_u8_to_linear(118):.6f}"
    metal_lin_str = f"{srgb_u8_to_linear(246):.6f}"
    readme_text = f"""# Vectis V0.4 M22/M23 · Bistro Street-Corner LookDev Calibration Rig

This directory contains the deterministic **Bistro Street-Corner LookDev Calibration Rig** and **M23 Pre-seeded Roughness-Channel Fault Preset** generated by [`tools/gen_v04_street_props.py`](../../../../tools/gen_v04_street_props.py) (Python stdlib only, zero external dependencies).

Per the V0.4 scene decision, **Amazon Lumberyard Bistro** provides the AAA Parisian architectural environment (brick/stone walls, wrought-iron railings, cutout foliage, illuminated street signage), while this rig provides mathematically exact, re-lightable LookDev calibration targets designed to drop cleanly onto any Bistro street corner at `y = 0.000 m`.

## Vectis Local-to-World Transform Verification

Verified directly against [`crates/vectis-world/src/assets.rs`](../../../../crates/vectis-world/src/assets.rs) (`transform_local_bounds_to_world_rotated`):

```text
v_world = position + rotation.rotate_vec3(v_local * half_extents)
```

- Every glTF prop here is authored right-handed, **Y-up, real-world meters**, CCW front faces, with its base resting cleanly at **`local min_y = 0.000000`**.
- Placing any prop in KDL with `position y=0.0` and `half_extents x=1.0 y=1.0 z=1.0` (with any Y-axis `rotation yaw=...`) guarantees **exact 1:1 real-world metric dimensions** and **exact `world min_y = 0.000 m` ground contact**.
- All textured glTF entities explicitly declare neutral `color r=1.0 g=1.0 b=1.0` so Vectis's instance tint (`base = m.factor.rgb * i.tint * tex.rgb`, defaulting to `0.75` if omitted) never alters calibrated sRGB albedo values.
- The standalone test ground slab uses `builtin:box` (local bounds `[-1, 1]^3`) at `position y=-0.25`, `half_extents y=0.25`, placing its top surface at exact `y = 0.000 m`.

## Asset Inventory & Calibrated Reference Values

| Asset | Exact Dimensions (W x H x D) | Ground Contact | Calibrated Material Parameters |
| --- | --- | --- | --- |
| `prop_gray_sphere.gltf` | `0.60 x 0.70 x 0.60 m` (sphere Ø `0.60 m`, plinth `0.10 m`) | `min_y = 0.000 m` | 18% diffuse gray: sRGB `(118, 118, 118)` (`linear {gray_lin_str}`), ORM `(255, 255, 0)` (`roughness = 1.0`, `metallic = 0.0`) |
| `prop_metal_sphere.gltf` | `0.60 x 0.70 x 0.60 m` (sphere Ø `0.60 m`, plinth `0.10 m`) | `min_y = 0.000 m` | Chrome metal: sRGB `(246, 246, 246)` (`linear {metal_lin_str}`), ORM `(255, 13, 255)` (`roughness = 13/255 ≈ 0.050980`, `metallic = 1.0`) |
| `prop_roughness_ladder.gltf` | `1.80 x 1.20 x 0.30 m` (12 spheres Ø `0.22 m` on rack) | `min_y = 0.000 m` | 6 roughness steps `[0.05, 0.20, 0.40, 0.60, 0.80, 1.00]` (`G = [13, 51, 102, 153, 204, 255]`), top row `metallic = 1.0` (`sRGB 243`), bottom row `metallic = 0.0` (`sRGB 118`) |
| `prop_m23_matte_panel.gltf` | `0.80 x 1.00 x 0.16 m` | `min_y = 0.000 m` | Mirrored UV seam at `x = 0` (`TANGENT.w = +1` left / `-1` right), flat `[128,128,255]` normal in probe center + OpenGL `+Y` bevels, matte ORM `G = 217/255 (0.850980)`, `B = 0`, groove AO `R = 192` |
| `prop_m23_matte_panel_faulty_roughness.gltf` | `0.80 x 1.00 x 0.16 m` (exact shared `.bin`) | `min_y = 0.000 m` | **M23 fault twin**: shares exact `.bin`, albedo, normal, AO (`R`), and metallic (`B=0`); corrupts ONLY roughness `G: 217 -> 20 (0.078431)` |

All main `.gltf` files include explicit `POSITION`, `NORMAL`, `TANGENT` (unit orthogonal with `w ∈ {{-1, +1}}`), `TEXCOORD_0`, `UNSIGNED_INT` `indices`, exact `min`/`max` on every accessor, and 4-byte aligned `bufferViews`.

## Standalone KDL Worlds & M2 Dry-Run Compatibility

- **`rig_world/world.vworld`**: Clean M22 LookDev baseline (`layers/base_rig.vlayer`). All 4 props span `4.80 m x 0.95 m` in a clean street-corner arc (`y = 0.000 m`), 100% unobstructed from `cam_street_corner_8m` (`(0, 1.5, 8) -> (0, 0.75, 0)`, 1920x1080, 50° vFOV).
- **`rig_world/world_m23_fault.vworld`**: Stacks `layers/m23_fault_override.vlayer` over `base_rig.vlayer` to activate the pre-seeded M23 glossy roughness fault (`G = 20`) on `prop_m23_matte_panel`.
- **`rig_world_m2_compat/`**: Dry-run compatible twin worlds (`world.vworld` and `world_m23_fault.vworld`) whose `proxies/*.gltf` reference the **exact same `../../prop_*.bin` geometry** and sRGB albedo PNGs while omitting `TANGENT`, `normalTexture`, `occlusionTexture`, and `metallicRoughnessTexture` (which the pre-M21 M2 `gltf_import.rs` rejects), substituting exact scalar `roughnessFactor` / `metallicFactor` values (including per-step scalar materials on the 12 roughness-ladder spheres and `217/255` vs `20/255` on the M23 panel).

## M23 Pixel-to-Channel Fault / Fix / Undo Workflow

See [`fault_spec.json`](fault_spec.json) for exact SHA-256 hashes, pixel/UV/world probe coordinates, and invariance assertions:

1. Bake and capture `rig_world/world_m23_fault.vworld` from `cam_street_corner_8m` or `cam_m23_closeup`.
2. Pick either mirrored probe on `prop_m23_matte_panel` (`texel (128, 128)`, `UV (0.501953, 0.501953)`): verify readback traces to entity `prop_m23_matte_panel`, override layer `rig_world/layers/m23_fault_override.vlayer` (`asset`), material `mat_m23_matte_panel_faulty_roughness`, texture `prop_m23_panel_orm_faulty_linear.png`, channel `G = 20/255 (0.078431)` (while `R` and `B` match baseline).
3. Fix by removing/reverting the override in `m23_fault_override.vlayer` (pointing back to `../prop_m23_matte_panel.gltf`).
4. Incrementally re-bake into the same build dir: confirm `.vgeom` hash is unchanged (`prop_m23_matte_panel.bin` is bit-identical) with zero geometry rewrites, and re-captured roughness reads `217/255 (0.850980)`.
5. Undo the edit and re-bake: confirm old snapshots remain queryable and readback restores deterministically.

## Regeneration & Determinism

```powershell
python -B tools/gen_v04_street_props.py
```

Running the generator repeatedly produces byte-for-byte identical `.gltf`, `.bin`, `.png`, `.vworld`, `.vlayer`, `.json`, and `.md` outputs verified against [`dimensions_and_layout.json`](dimensions_and_layout.json).
"""
    record_text(OUT_DIR / "README.md", readme_text)

    # 7. Write dimensions_and_layout.json (includes SHA-256 of every generated file except itself)
    dimensions_and_layout = {
        "schema_version": 1,
        "milestone": "M22_M23_Bistro_LookDev_Rig",
        "vectis_transform_contract": {
            "source_reference": "crates/vectis-world/src/assets.rs::transform_local_bounds_to_world_rotated",
            "formula": "v_world = position + rotation.rotate_vec3(v_local * half_extents)",
            "unit_scale_kdl_half_extents": [1.0, 1.0, 1.0],
            "neutral_kdl_color_tint": [1.0, 1.0, 1.0],
            "ground_plane_y_m": 0.0,
            "coordinate_system": "right-handed Y-up, meters, CCW front faces",
            "tangent_convention": "glTF 2.0 + OpenGL +Y normal map: T=+dp/du, B_gl=-dp/dv, w=sign(dot(cross(N,T),B_gl))",
        },
        "ground_slab": {
            "entity_id": "ground_slab",
            "asset": "builtin:box",
            "local_bounds_m": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]},
            "kdl_position": [0.0, -0.25, 0.0],
            "kdl_half_extents": [20.0, 0.25, 20.0],
            "world_bounds_m": {"min": [-20.0, -0.5, -20.0], "max": [20.0, 0.0, 20.0]},
            "top_surface_y_m": 0.0,
        },
        "cameras": cameras,
        "props": prop_layout_entries,
        "occlusion_analysis": {
            "cam_street_corner_8m_overlaps": cam0_overlaps,
            "cam_street_corner_8m_all_unobstructed": len(cam0_overlaps) == 0,
            "cam_oblique_occlusion_pairs": cam1_overlaps,
        },
        "generated_files": dict(sorted(file_hashes.items())),
    }
    record_json(OUT_DIR / "dimensions_and_layout.json", dimensions_and_layout)

    return {
        "file_count": len(file_hashes),
        "out_dir": str(OUT_DIR),
        "cam0_overlaps": len(cam0_overlaps),
        "cam1_overlaps": len(cam1_overlaps),
    }


if __name__ == "__main__":
    summary = generate_all()
    print(json.dumps(summary, indent=2))
