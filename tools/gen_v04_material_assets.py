#!/usr/bin/env python3
"""Deterministic generator for Vectis V0.4 M21 glTF 2.0 Material Pipeline Test Asset Suite.

Generates under artifacts/v04/assets/materials/:
  - brick_wall/        Mirrored UV brick wall (explicit tangent, no-tangent, flat normal,
                       incremental retexture sharing exact .bin, and edge cases: degenerate UV,
                       non-uniform scale [2.0, 0.5, 1.0], negative reflection scale [-1.0, 1.0, 1.0])
  - channel_spheres/   Packed ORM quad & sphere, separate AO(R) + MR(G,B) sphere,
                       and multi-UV (TEXCOORD_0/1) + independent glTF sampler matrix
  - emissive_and_mask/ Illuminated sign (LDR + KHR_materials_emissive_strength=3.0),
                       alpha-mask cutout fence (alphaCutoff=0.5 lattice + exact alphaCutoff=0.6
                       152/153/154 threshold strip), and matte checkerboard backdrop at z=-1.0
  - invalid/           Four negative error fixtures (unknown_material_extension, missing_uv1,
                       missing_uv0, unsupported_alpha_blend), otherwise strictly valid glTF 2.0
  - reference_values.json  Precomputed texel ground truth, sampler readbacks, tangent/transform
                           expectations, negative fixture specs, and SHA-256 of every file
  - README.md          Chinese/technical specification and regeneration command

Zero external dependencies (Python standard library only). 100% deterministic.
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
OUT_ROOT = REPO_ROOT / "artifacts" / "v04" / "assets" / "materials"

GENERATOR_NAME = "Vectis tools/gen_v04_material_assets.py"

# glTF 2.0 constants
COMPONENT_UNSIGNED_INT = 5125
COMPONENT_FLOAT = 5126
TARGET_ARRAY_BUFFER = 34962
TARGET_ELEMENT_ARRAY_BUFFER = 34963
MODE_TRIANGLES = 4

FILTER_NEAREST = 9728
FILTER_LINEAR = 9729
FILTER_LINEAR_MIPMAP_LINEAR = 9987

WRAP_CLAMP_TO_EDGE = 33071
WRAP_MIRRORED_REPEAT = 33648
WRAP_REPEAT = 10497


# ---------------------------------------------------------------------------
# Pure-Python deterministic RGBA8 PNG encoder & color math
# ---------------------------------------------------------------------------


def srgb_u8_to_linear(v: int) -> float:
    c = v / 255.0
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb_float(c: float) -> float:
    c = max(0.0, min(1.0, c))
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def round6(v: float) -> float:
    r = round(v, 6)
    return 0.0 if r == 0.0 else r


def canon_f32(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError(f"Non-finite float encountered: {v}")
    packed = struct.unpack("<f", struct.pack("<f", float(v)))[0]
    return 0.0 if packed == 0.0 else packed


def clamp_u8(v: float) -> int:
    return max(0, min(255, int(round(v))))


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_png_rgba8(width: int, height: int, rgba_bytes: bytes | bytearray) -> bytes:
    expected = width * height * 4
    if len(rgba_bytes) != expected:
        raise ValueError(f"RGBA buffer length {len(rgba_bytes)} != {expected}")
    sig = b"\x89PNG\r\n\x1a\n"
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    row_stride = width * 4
    raw = bytearray((row_stride + 1) * height)
    mv = memoryview(rgba_bytes)
    dst_off = 0
    src_off = 0
    for _ in range(height):
        raw[dst_off] = 0  # Filter type 0 (None)
        raw[dst_off + 1 : dst_off + 1 + row_stride] = mv[src_off : src_off + row_stride]
        dst_off += row_stride + 1
        src_off += row_stride
    compressed = zlib.compress(bytes(raw), level=9)
    return (
        sig
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


class ImageRGBA:
    """In-memory RGBA8 image (top-left origin: py=0 is v=0, px=0 is u=0)."""

    def __init__(self, width: int, height: int, fill: tuple[int, int, int, int] = (0, 0, 0, 255)) -> None:
        self.width = width
        self.height = height
        r, g, b, a = fill
        self.buf = bytearray(bytes((r, g, b, a)) * (width * height))

    def set_px(self, x: int, y: int, rgba: tuple[int, int, int, int]) -> None:
        if 0 <= x < self.width and 0 <= y < self.height:
            off = (y * self.width + x) * 4
            self.buf[off] = rgba[0]
            self.buf[off + 1] = rgba[1]
            self.buf[off + 2] = rgba[2]
            self.buf[off + 3] = rgba[3]

    def get_px(self, x: int, y: int) -> list[int]:
        off = (y * self.width + x) * 4
        return [self.buf[off], self.buf[off + 1], self.buf[off + 2], self.buf[off + 3]]

    def fill_rect(self, x0: int, y0: int, x1: int, y1: int, rgba: tuple[int, int, int, int]) -> None:
        rx0 = max(0, x0)
        ry0 = max(0, y0)
        rx1 = min(self.width, x1)
        ry1 = min(self.height, y1)
        if rx0 >= rx1 or ry0 >= ry1:
            return
        row_bytes = bytes(rgba) * (rx1 - rx0)
        w4 = self.width * 4
        span = (rx1 - rx0) * 4
        for y in range(ry0, ry1):
            off = y * w4 + rx0 * 4
            self.buf[off : off + span] = row_bytes

    def to_png_bytes(self) -> bytes:
        return encode_png_rgba8(self.width, self.height, self.buf)


# ---------------------------------------------------------------------------
# Vector math helpers
# ---------------------------------------------------------------------------


def v3_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v3_cross(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v3_norm(v: tuple[float, float, float]) -> tuple[float, float, float]:
    length = math.sqrt(v3_dot(v, v))
    if length <= 1e-12:
        raise ValueError(f"Zero-length vector: {v}")
    return (v[0] / length, v[1] / length, v[2] / length)


# ---------------------------------------------------------------------------
# Deterministic glTF 2.0 binary buffer & accessor builder
# ---------------------------------------------------------------------------


class BinBuilder:
    """Packs strictly 4-byte-aligned glTF 2.0 bufferViews & accessors with exact f32 min/max."""

    def __init__(self) -> None:
        self.data = bytearray()
        self.buffer_views: list[dict[str, Any]] = []
        self.accessors: list[dict[str, Any]] = []

    def _align4(self) -> None:
        rem = len(self.data) % 4
        if rem:
            self.data.extend(b"\x00" * (4 - rem))

    def add_float_attr(
        self,
        values: list[tuple[float, ...]],
        accessor_type: str,
        components: int,
        name: str | None = None,
    ) -> int:
        if not values:
            raise ValueError("Empty float attribute")
        self._align4()
        byte_offset = len(self.data)
        mins = [float("inf")] * components
        maxs = [float("-inf")] * components
        fmt = "<" + ("f" * components)
        for tup in values:
            if len(tup) != components:
                raise ValueError(f"Expected {components} components, got {len(tup)}")
            clean = [canon_f32(c) for c in tup]
            for i, c in enumerate(clean):
                if c < mins[i]:
                    mins[i] = c
                if c > maxs[i]:
                    maxs[i] = c
            self.data.extend(struct.pack(fmt, *clean))
        byte_length = len(self.data) - byte_offset
        bv_idx = len(self.buffer_views)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
            "target": TARGET_ARRAY_BUFFER,
        }
        if name:
            bv["name"] = name
        self.buffer_views.append(bv)

        acc_idx = len(self.accessors)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": COMPONENT_FLOAT,
            "count": len(values),
            "type": accessor_type,
            "min": mins,
            "max": maxs,
        }
        if name:
            acc["name"] = name
        self.accessors.append(acc)
        return acc_idx

    def add_indices_u32(self, indices: list[int], vertex_count: int, name: str | None = None) -> int:
        if not indices or len(indices) % 3 != 0:
            raise ValueError(f"Invalid triangle index count: {len(indices)}")
        self._align4()
        byte_offset = len(self.data)
        mn = min(indices)
        mx = max(indices)
        if mn < 0 or mx >= vertex_count:
            raise ValueError(f"Index out of bounds: min={mn}, max={mx}, vcount={vertex_count}")
        for idx in indices:
            self.data.extend(struct.pack("<I", idx))
        byte_length = len(self.data) - byte_offset
        bv_idx = len(self.buffer_views)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": byte_length,
            "target": TARGET_ELEMENT_ARRAY_BUFFER,
        }
        if name:
            bv["name"] = name
        self.buffer_views.append(bv)

        acc_idx = len(self.accessors)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "byteOffset": 0,
            "componentType": COMPONENT_UNSIGNED_INT,
            "count": len(indices),
            "type": "SCALAR",
            "min": [mn],
            "max": [mx],
        }
        if name:
            acc["name"] = name
        self.accessors.append(acc)
        return acc_idx

    def add_primitive(
        self,
        *,
        positions: list[tuple[float, float, float]],
        normals: list[tuple[float, float, float]],
        indices: list[int],
        tangents: list[tuple[float, float, float, float]] | None = None,
        uv0: list[tuple[float, float]] | None = None,
        uv1: list[tuple[float, float]] | None = None,
        material: int = 0,
        prefix: str = "prim",
    ) -> dict[str, Any]:
        vcount = len(positions)
        if len(normals) != vcount:
            raise ValueError("NORMAL count mismatch")
        for n in normals:
            length = math.sqrt(v3_dot(n, n))
            if abs(length - 1.0) > 1e-4:
                raise ValueError(f"Non-unit normal {n} (len={length})")
        attrs: dict[str, int] = {
            "POSITION": self.add_float_attr(positions, "VEC3", 3, f"{prefix}_position"),
            "NORMAL": self.add_float_attr(normals, "VEC3", 3, f"{prefix}_normal"),
        }
        if tangents is not None:
            if len(tangents) != vcount:
                raise ValueError("TANGENT count mismatch")
            for t, n in zip(tangents, normals):
                tlen = math.sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2])
                if abs(tlen - 1.0) > 1e-4:
                    raise ValueError(f"Non-unit tangent {t} (len={tlen})")
                if abs(v3_dot((t[0], t[1], t[2]), n)) > 1e-4:
                    raise ValueError(f"Tangent {t} not orthogonal to normal {n}")
                if t[3] not in (-1.0, 1.0):
                    raise ValueError(f"Tangent w must be -1.0 or +1.0, got {t[3]}")
            attrs["TANGENT"] = self.add_float_attr(tangents, "VEC4", 4, f"{prefix}_tangent")
        if uv0 is not None:
            if len(uv0) != vcount:
                raise ValueError("TEXCOORD_0 count mismatch")
            attrs["TEXCOORD_0"] = self.add_float_attr(uv0, "VEC2", 2, f"{prefix}_uv0")
        if uv1 is not None:
            if len(uv1) != vcount:
                raise ValueError("TEXCOORD_1 count mismatch")
            attrs["TEXCOORD_1"] = self.add_float_attr(uv1, "VEC2", 2, f"{prefix}_uv1")
        idx_acc = self.add_indices_u32(indices, vcount, f"{prefix}_indices")
        return {
            "attributes": attrs,
            "indices": idx_acc,
            "material": material,
            "mode": MODE_TRIANGLES,
        }


# ---------------------------------------------------------------------------
# Geometry generators (Y-up, meters, CCW front faces, glTF 2.0 UV/tangent)
# ---------------------------------------------------------------------------


def make_quad_xy(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z: float,
    u0: float = 0.0,
    u1: float = 1.0,
    v_top: float = 0.0,
    v_bottom: float = 1.0,
    uv1_rot90: bool = False,
    uv1_range: tuple[float, float, float, float] | None = None,
) -> dict[str, Any]:
    """CCW quad facing +Z (N = [0, 0, +1]).

    glTF 2.0 tangent frame:
      T = normalize(dP/du), B_img_up = normalize(-dP/dv)
      w = +1 if dot(cross(N, T), B_img_up) > 0 else -1
    """
    positions = [
        (x0, y0, z),
        (x1, y0, z),
        (x1, y1, z),
        (x0, y1, z),
    ]
    normals = [(0.0, 0.0, 1.0)] * 4
    uv0 = [
        (u0, v_bottom),
        (u1, v_bottom),
        (u1, v_top),
        (u0, v_top),
    ]
    du = u1 - u0
    dv = v_top - v_bottom  # negative when v_top=0, v_bottom=1
    tx = 1.0 if du >= 0.0 else -1.0
    # Image UP = -dP/dv: as y increases (y0->y1), v changes by dv;
    # so dP/dv points along sign(dv) * +Y, hence -dP/dv points along -sign(dv) * +Y.
    by = 1.0 if dv <= 0.0 else -1.0
    # cross(N=(0,0,1), T=(tx,0,0)) = (0, tx, 0)
    w = 1.0 if (tx * by) > 0.0 else -1.0
    tangents = [(tx, 0.0, 0.0, w)] * 4

    uv1: list[tuple[float, float]] = []
    if uv1_range is not None:
        a0, a1, b_top, b_bot = uv1_range
        base_uv1 = [(a0, b_bot), (a1, b_bot), (a1, b_top), (a0, b_top)]
    else:
        base_uv1 = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    for uu, vv in base_uv1:
        if uv1_rot90:
            uv1.append((1.0 - vv, uu))
        else:
            uv1.append((uu, vv))

    indices = [0, 1, 2, 0, 2, 3]
    return {
        "positions": positions,
        "normals": normals,
        "tangents": tangents,
        "uv0": uv0,
        "uv1": uv1,
        "indices": indices,
    }


def make_uv_sphere(
    radius: float = 0.5,
    center: tuple[float, float, float] = (0.0, 0.5, 0.0),
    rings: int = 32,
    segments: int = 64,
) -> dict[str, Any]:
    """Smooth UV sphere with unit normals, unit tangents (w=+1.0), TEXCOORD_0, rotated TEXCOORD_1.

    Uses non-degenerate pole triangles (single triangle per segment at north/south poles).
    Parametrization:
      phi = (u - 0.5) * 2*pi  (u=0.5 faces +Z)
      theta = v * pi          (v=0 at north pole +Y, v=1 at south pole -Y)
      P = center + R * (sin(theta)*sin(phi), cos(theta), sin(theta)*cos(phi))
      N = (sin(theta)*sin(phi), cos(theta), sin(theta)*cos(phi))
      T = (cos(phi), 0, -sin(phi))   [points along +dP/du]
      cross(N, T) = (-cos(theta)*sin(phi), +sin(theta), -cos(theta)*cos(phi)) == -dP/dv (image UP)
      => tangent.w = +1.0 everywhere!
    """
    cx, cy, cz = center
    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    tangents: list[tuple[float, float, float, float]] = []
    uv0: list[tuple[float, float]] = []
    uv1: list[tuple[float, float]] = []

    cols = segments + 1
    for iy in range(rings + 1):
        v = iy / rings
        theta = v * math.pi
        sin_t = math.sin(theta)
        cos_t = math.cos(theta)
        for ix in range(cols):
            u = ix / segments
            phi = (u - 0.5) * 2.0 * math.pi
            sin_p = math.sin(phi)
            cos_p = math.cos(phi)

            nx = sin_t * sin_p
            ny = cos_t
            nz = sin_t * cos_p
            n = v3_norm((nx, ny, nz))

            tx = cos_p
            ty = 0.0
            tz = -sin_p
            t = v3_norm((tx, ty, tz))

            positions.append((cx + radius * n[0], cy + radius * n[1], cz + radius * n[2]))
            normals.append(n)
            tangents.append((t[0], t[1], t[2], 1.0))
            uv0.append((u, v))
            # Distinct TEXCOORD_1: 90 deg CW rotation (u1, v1) = (1 - v0, u0)
            uv1.append((1.0 - v, u))

    indices: list[int] = []
    for iy in range(rings):
        for ix in range(segments):
            p00 = iy * cols + ix
            p10 = (iy + 1) * cols + ix
            p11 = (iy + 1) * cols + (ix + 1)
            p01 = iy * cols + (ix + 1)
            if iy == 0:
                # North pole: p00 and p01 coincide; emit only non-degenerate (p00, p10, p11)
                indices.extend([p00, p10, p11])
            elif iy == rings - 1:
                # South pole: p10 and p11 coincide; emit only non-degenerate (p00, p10, p01)
                indices.extend([p00, p10, p01])
            else:
                indices.extend([p00, p10, p11, p00, p11, p01])

    return {
        "positions": positions,
        "normals": normals,
        "tangents": tangents,
        "uv0": uv0,
        "uv1": uv1,
        "indices": indices,
    }


def append_box_to_mesh(
    positions: list[tuple[float, float, float]],
    normals: list[tuple[float, float, float]],
    tangents: list[tuple[float, float, float, float]],
    uv0: list[tuple[float, float]],
    indices: list[int],
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    z0: float,
    z1: float,
) -> None:
    """Append an axis-aligned 6-face CCW box with valid normals, tangents (w=+1), and UVs."""
    faces = [
        # +Z front
        ([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], (0.0, 0.0, 1.0), (1.0, 0.0, 0.0, 1.0)),
        # -Z back
        ([(x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0)], (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0, 1.0)),
        # +X right
        ([(x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1)], (1.0, 0.0, 0.0), (0.0, 0.0, -1.0, 1.0)),
        # -X left
        ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 1.0)),
        # +Y top
        ([(x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0)], (0.0, 1.0, 0.0), (1.0, 0.0, 0.0, 1.0)),
        # -Y bottom
        ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], (0.0, -1.0, 0.0), (1.0, 0.0, 0.0, 1.0)),
    ]
    face_uvs = [(0.0, 1.0), (1.0, 1.0), (1.0, 0.0), (0.0, 0.0)]
    for verts, norm, tang in faces:
        base = len(positions)
        for v, uv in zip(verts, face_uvs):
            positions.append(v)
            normals.append(norm)
            tangents.append(tang)
            uv0.append(uv)
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])


def make_faceted_gable_panel(
    width: float = 1.0,
    height: float = 2.0,
    peak_z: float = 0.25,
) -> dict[str, Any]:
    """4-facet shallow pyramid/gable facing +Z with non-axis-aligned tilted normals.

    Every facet has non-zero nx, ny, nz (or non-zero nx/nz and ny/nz) so non-uniform
    scaling [2.0, 0.5, 1.0] and negative reflection [-1.0, 1.0, 1.0] visibly and
    measurably differentiate inverse-transpose normal & tangent-handedness math.
    Footprint: x in [-width/2, +width/2], y in [0, height], z in [0, peak_z].
    """
    hw = width * 0.5
    p_bl = (-hw, 0.0, 0.0)
    p_br = (hw, 0.0, 0.0)
    p_tr = (hw, height, 0.0)
    p_tl = (-hw, height, 0.0)
    p_mid = (0.0, height * 0.5, peak_z)

    # 4 triangular facets around apex p_mid: bottom, right, top, left (all CCW facing +Z)
    tris = [
        # (p0, p1, p2), (uv0, uv1, uv2)
        ((p_bl, p_br, p_mid), ((0.0, 1.0), (1.0, 1.0), (0.5, 0.5))),
        ((p_br, p_tr, p_mid), ((1.0, 1.0), (1.0, 0.0), (0.5, 0.5))),
        ((p_tr, p_tl, p_mid), ((1.0, 0.0), (0.0, 0.0), (0.5, 0.5))),
        ((p_tl, p_bl, p_mid), ((0.0, 0.0), (0.0, 1.0), (0.5, 0.5))),
    ]

    positions: list[tuple[float, float, float]] = []
    normals: list[tuple[float, float, float]] = []
    tangents: list[tuple[float, float, float, float]] = []
    uv0: list[tuple[float, float]] = []
    indices: list[int] = []
    facet_info: list[dict[str, Any]] = []

    for f_idx, ((a, b, c), (ua, ub, uc)) in enumerate(tris):
        e1 = v3_sub(b, a)
        e2 = v3_sub(c, a)
        n = v3_norm(v3_cross(e1, e2))

        du1, dv1 = ub[0] - ua[0], ub[1] - ua[1]
        du2, dv2 = uc[0] - ua[0], uc[1] - ua[1]
        det_uv = du1 * dv2 - du2 * dv1
        inv_det = 1.0 / det_uv
        # dP/du and dP/dv
        dp_du = (
            (e1[0] * dv2 - e2[0] * dv1) * inv_det,
            (e1[1] * dv2 - e2[1] * dv1) * inv_det,
            (e1[2] * dv2 - e2[2] * dv1) * inv_det,
        )
        dp_dv = (
            (e2[0] * du1 - e1[0] * du2) * inv_det,
            (e2[1] * du1 - e1[1] * du2) * inv_det,
            (e2[2] * du1 - e1[2] * du2) * inv_det,
        )
        # Orthonormalize T against N
        ndott = v3_dot(n, dp_du)
        t_ortho = v3_norm((dp_du[0] - n[0] * ndott, dp_du[1] - n[1] * ndott, dp_du[2] - n[2] * ndott))
        # glTF 2.0 OpenGL normal map convention: B_img_up = -dP/dv
        b_img_up = (-dp_dv[0], -dp_dv[1], -dp_dv[2])
        w = 1.0 if v3_dot(v3_cross(n, t_ortho), b_img_up) >= 0.0 else -1.0

        base = len(positions)
        for pt, uv in zip((a, b, c), (ua, ub, uc)):
            positions.append(pt)
            normals.append(n)
            tangents.append((t_ortho[0], t_ortho[1], t_ortho[2], w))
            uv0.append(uv)
        indices.extend([base, base + 1, base + 2])
        facet_info.append(
            {
                "facet_index": f_idx,
                "local_normal": [round6(n[0]), round6(n[1]), round6(n[2])],
                "local_tangent": [round6(t_ortho[0]), round6(t_ortho[1]), round6(t_ortho[2]), w],
            }
        )

    return {
        "positions": positions,
        "normals": normals,
        "tangents": tangents,
        "uv0": uv0,
        "indices": indices,
        "facets": facet_info,
    }


# ---------------------------------------------------------------------------
# File registry for deterministic write + SHA-256 manifest tracking
# ---------------------------------------------------------------------------


class AssetRegistry:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.files: dict[str, dict[str, Any]] = {}

    def write_bytes(self, rel_path: str, payload: bytes, meta: dict[str, Any]) -> str:
        full = self.root / rel_path
        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        entry = {"bytes": len(payload), "sha256": digest}
        entry.update(meta)
        self.files[rel_path.replace("\\", "/")] = entry
        return digest

    def write_png(self, rel_path: str, img: ImageRGBA, color_space: str, role: str) -> str:
        payload = img.to_png_bytes()
        return self.write_bytes(
            rel_path,
            payload,
            {
                "kind": "png",
                "width": img.width,
                "height": img.height,
                "channels": 4,
                "color_space": color_space,
                "role": role,
            },
        )

    def write_bin(self, rel_path: str, bb: BinBuilder, role: str) -> str:
        payload = bytes(bb.data)
        return self.write_bytes(
            rel_path,
            payload,
            {
                "kind": "bin",
                "buffer_views": len(bb.buffer_views),
                "accessors": len(bb.accessors),
                "role": role,
            },
        )

    def write_gltf(self, rel_path: str, gltf_doc: dict[str, Any], role: str) -> str:
        text = json.dumps(gltf_doc, indent=2, ensure_ascii=False) + "\n"
        payload = text.encode("utf-8")
        # Count vertices & triangles across meshes
        v_total = 0
        t_total = 0
        accessors = gltf_doc.get("accessors", [])
        for m in gltf_doc.get("meshes", []):
            for p in m.get("primitives", []):
                pos_idx = p["attributes"]["POSITION"]
                v_total += accessors[pos_idx]["count"]
                idx_acc = p.get("indices")
                if idx_acc is not None:
                    t_total += accessors[idx_acc]["count"] // 3
                else:
                    t_total += accessors[pos_idx]["count"] // 3
        return self.write_bytes(
            rel_path,
            payload,
            {
                "kind": "gltf",
                "meshes": len(gltf_doc.get("meshes", [])),
                "nodes": len(gltf_doc.get("nodes", [])),
                "materials": len(gltf_doc.get("materials", [])),
                "vertices": v_total,
                "triangles": t_total,
                "role": role,
            },
        )

    def write_text(self, rel_path: str, text: str, kind: str, role: str) -> str:
        payload = text.replace("\r\n", "\n").encode("utf-8")
        return self.write_bytes(rel_path, payload, {"kind": kind, "role": role})


def make_gltf_base(
    *,
    bin_uri: str,
    bb: BinBuilder,
    scene_name: str,
    nodes: list[dict[str, Any]],
    meshes: list[dict[str, Any]],
    materials: list[dict[str, Any]],
    images: list[dict[str, Any]] | None = None,
    samplers: list[dict[str, Any]] | None = None,
    textures: list[dict[str, Any]] | None = None,
    scene_nodes: list[int] | None = None,
    extensions_used: list[str] | None = None,
) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": GENERATOR_NAME,
        },
        "scene": 0,
        "scenes": [
            {
                "name": scene_name,
                "nodes": scene_nodes if scene_nodes is not None else list(range(len(nodes))),
            }
        ],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
    }
    if extensions_used:
        doc["extensionsUsed"] = extensions_used
    if textures:
        doc["textures"] = textures
    if images:
        doc["images"] = images
    if samplers:
        doc["samplers"] = samplers
    doc["buffers"] = [{"uri": bin_uri, "byteLength": len(bb.data)}]
    doc["bufferViews"] = bb.buffer_views
    doc["accessors"] = bb.accessors
    return doc


# ---------------------------------------------------------------------------
# Suite A: Mirrored UV Brick Wall
# ---------------------------------------------------------------------------


def _brick_hash(course: int, col: int) -> int:
    return ((course * 73856093) ^ (col * 19349663) ^ 0x5A3C) & 0xFFFF


def generate_brick_wall_suite(reg: AssetRegistry) -> dict[str, Any]:
    W, H = 512, 512
    brick_w = 128
    brick_h = 64
    mortar_half = 4
    bevel_w = 10

    albedo = ImageRGBA(W, H)
    albedo_alt = ImageRGBA(W, H)
    normal = ImageRGBA(W, H)
    normal_flat = ImageRGBA(W, H, fill=(128, 128, 255, 255))
    orm = ImageRGBA(W, H)

    # Exact bevel normal encodings (OpenGL +X right, +Y up, +Z out):
    # flat: (0, 0, 1) -> [128, 128, 255]
    # left (-X): (-0.6, 0, 0.8) -> [51, 128, 230]
    # right (+X): (+0.6, 0, 0.8) -> [204, 128, 230]
    # top (+Y): (0, +0.6, 0.8) -> [128, 204, 230]
    # bottom (-Y): (0, -0.6, 0.8) -> [128, 51, 230]
    # corner: normalize(±0.6, ±0.6, 0.8) = (±0.514496, ±0.514496, 0.685994)
    c_xy = 0.6 / math.sqrt(0.6 * 0.6 + 0.6 * 0.6 + 0.8 * 0.8)
    c_z = 0.8 / math.sqrt(0.6 * 0.6 + 0.6 * 0.6 + 0.8 * 0.8)
    c_pos = clamp_u8((c_xy * 0.5 + 0.5) * 255.0)
    c_neg = clamp_u8((-c_xy * 0.5 + 0.5) * 255.0)
    c_zb = clamp_u8((c_z * 0.5 + 0.5) * 255.0)

    for py in range(H):
        course = py // brick_h
        ly = py % brick_h
        x_shift = (brick_w // 2) if (course % 2 == 1) else 0
        for px in range(W):
            sx = (px + x_shift) % W
            col = sx // brick_w
            lx = sx % brick_w

            in_mortar = (
                lx < mortar_half
                or lx >= brick_w - mortar_half
                or ly < mortar_half
                or ly >= brick_h - mortar_half
            )
            if in_mortar:
                # Mortar joint
                # Subtle deterministic grain outside probe rows
                albedo.set_px(px, py, (186, 178, 166, 255))
                albedo_alt.set_px(px, py, (192, 198, 204, 255))
                normal.set_px(px, py, (128, 128, 255, 255))
                orm.set_px(px, py, (102, 230, 0, 255))
                continue

            left_bev = lx < mortar_half + bevel_w
            right_bev = lx >= brick_w - mortar_half - bevel_w
            top_bev = ly < mortar_half + bevel_w
            bot_bev = ly >= brick_h - mortar_half - bevel_w

            # Base brick palette (terracotta red/ochre) & alt palette (glazed slate teal/blue)
            hval = _brick_hash(course, col)
            var = ((hval % 5) - 2) * 6  # -12, -6, 0, +6, +12 (deterministic per brick)
            # Keep course 0, col 0 (px in [4..123], py in [4..59]) at var=0 for crisp canonical probes
            if course == 0 and col == 0:
                var = 0

            base_r = clamp_u8(168 + var)
            base_g = clamp_u8(74 + var // 2)
            base_b = clamp_u8(54 + var // 3)

            alt_r = clamp_u8(52 + var // 3)
            alt_g = clamp_u8(122 + var // 2)
            alt_b = clamp_u8(168 + var)

            is_bevel = left_bev or right_bev or top_bev or bot_bev
            if is_bevel:
                # Slightly darker bevel edge on albedo for crisp visual brick definition
                albedo.set_px(px, py, (clamp_u8(base_r * 0.82), clamp_u8(base_g * 0.82), clamp_u8(base_b * 0.82), 255))
                albedo_alt.set_px(px, py, (clamp_u8(alt_r * 0.82), clamp_u8(alt_g * 0.82), clamp_u8(alt_b * 0.82), 255))
                orm.set_px(px, py, (191, 191, 0, 255))

                # Directional tangent-space normal (OpenGL +X right, +Y up, +Z out)
                if left_bev and top_bev:
                    normal.set_px(px, py, (c_neg, c_pos, c_zb, 255))
                elif right_bev and top_bev:
                    normal.set_px(px, py, (c_pos, c_pos, c_zb, 255))
                elif left_bev and bot_bev:
                    normal.set_px(px, py, (c_neg, c_neg, c_zb, 255))
                elif right_bev and bot_bev:
                    normal.set_px(px, py, (c_pos, c_neg, c_zb, 255))
                elif left_bev:
                    normal.set_px(px, py, (51, 128, 230, 255))
                elif right_bev:
                    normal.set_px(px, py, (204, 128, 230, 255))
                elif top_bev:
                    normal.set_px(px, py, (128, 204, 230, 255))
                else:
                    normal.set_px(px, py, (128, 51, 230, 255))
            else:
                # Flat brick face center
                albedo.set_px(px, py, (base_r, base_g, base_b, 255))
                albedo_alt.set_px(px, py, (alt_r, alt_g, alt_b, 255))
                normal.set_px(px, py, (128, 128, 255, 255))
                orm.set_px(px, py, (255, 153, 0, 255))

    reg.write_png("brick_wall/brick_albedo_srgb.png", albedo, "srgb", "M21 brick wall primary albedo (sRGB)")
    reg.write_png("brick_wall/brick_albedo_alt_srgb.png", albedo_alt, "srgb", "M21 brick wall alternate hue albedo (sRGB) for incremental geometry reuse")
    reg.write_png("brick_wall/brick_normal_linear.png", normal, "linear", "M21 brick wall directional bevel normal map (OpenGL +X right, +Y up, +Z out)")
    reg.write_png("brick_wall/brick_normal_flat_linear.png", normal_flat, "linear", "M21 exact [128,128,255] flat tangent-space normal map")
    reg.write_png("brick_wall/brick_orm_linear.png", orm, "linear", "M21 brick wall packed ORM (R=mortar AO, G=roughness, B=0 metallic)")

    # Shared mirrored UV brick wall geometry: two halves joined at vertical seam x = 0
    # Left half:  x in [-1, 0], y in [0, 2], u in [0, 1], v in [0 top, 1 bottom], T=[+1,0,0], w=+1.0
    # Right half: x in [ 0,+1], y in [0, 2], u in [1, 0], v in [0 top, 1 bottom], T=[-1,0,0], w=-1.0
    left = make_quad_xy(-1.0, 0.0, 0.0, 2.0, 0.0, u0=0.0, u1=1.0, v_top=0.0, v_bottom=1.0)
    right = make_quad_xy(0.0, 1.0, 0.0, 2.0, 0.0, u0=1.0, u1=0.0, v_top=0.0, v_bottom=1.0)

    comb_pos = left["positions"] + right["positions"]
    comb_norm = left["normals"] + right["normals"]
    comb_tang = left["tangents"] + right["tangents"]
    comb_uv0 = left["uv0"] + right["uv0"]
    comb_idx = left["indices"] + [i + 4 for i in right["indices"]]

    # 1. brick_wall_mirrored_tangent.gltf (+ .bin shared with flat_normal & retextured)
    bb_tan = BinBuilder()
    prim_tan = bb_tan.add_primitive(
        positions=comb_pos,
        normals=comb_norm,
        tangents=comb_tang,
        uv0=comb_uv0,
        indices=comb_idx,
        material=0,
        prefix="brick_mirrored_tangent",
    )
    bin_tan_sha = reg.write_bin(
        "brick_wall/brick_wall_mirrored_tangent.bin",
        bb_tan,
        "Shared mirrored UV brick wall geometry with explicit TANGENT (reused by flat_normal & retextured)",
    )

    def _brick_gltf(
        *,
        scene_name: str,
        bin_uri: str,
        bb: BinBuilder,
        prim: dict[str, Any],
        albedo_uri: str,
        normal_uri: str,
        mat_name: str,
    ) -> dict[str, Any]:
        return make_gltf_base(
            bin_uri=bin_uri,
            bb=bb,
            scene_name=scene_name,
            nodes=[{"name": "brick_wall_root", "mesh": 0}],
            meshes=[{"name": "brick_wall_mesh", "primitives": [prim]}],
            materials=[
                {
                    "name": mat_name,
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 1.0,
                        "roughnessFactor": 1.0,
                        "metallicRoughnessTexture": {"index": 2, "texCoord": 0},
                    },
                    "normalTexture": {"index": 1, "texCoord": 0, "scale": 1.0},
                    "occlusionTexture": {"index": 2, "texCoord": 0, "strength": 1.0},
                    "alphaMode": "OPAQUE",
                    "doubleSided": False,
                }
            ],
            samplers=[
                {
                    "name": "brick_trilinear_repeat",
                    "magFilter": FILTER_LINEAR,
                    "minFilter": FILTER_LINEAR_MIPMAP_LINEAR,
                    "wrapS": WRAP_REPEAT,
                    "wrapT": WRAP_REPEAT,
                }
            ],
            images=[
                {"uri": albedo_uri, "mimeType": "image/png"},
                {"uri": normal_uri, "mimeType": "image/png"},
                {"uri": "brick_orm_linear.png", "mimeType": "image/png"},
            ],
            textures=[
                {"sampler": 0, "source": 0},
                {"sampler": 0, "source": 1},
                {"sampler": 0, "source": 2},
            ],
        )

    reg.write_gltf(
        "brick_wall/brick_wall_mirrored_tangent.gltf",
        _brick_gltf(
            scene_name="brick_wall_mirrored_tangent",
            bin_uri="brick_wall_mirrored_tangent.bin",
            bb=bb_tan,
            prim=prim_tan,
            albedo_uri="brick_albedo_srgb.png",
            normal_uri="brick_normal_linear.png",
            mat_name="brick_wall_pbr",
        ),
        "Mirrored UV brick wall with explicit TANGENT (w=+1 left, w=-1 right)",
    )

    # 2. brick_wall_mirrored_no_tangent.gltf (omits TANGENT attribute)
    bb_notan = BinBuilder()
    prim_notan = bb_notan.add_primitive(
        positions=comb_pos,
        normals=comb_norm,
        tangents=None,
        uv0=comb_uv0,
        indices=comb_idx,
        material=0,
        prefix="brick_mirrored_no_tangent",
    )
    reg.write_bin(
        "brick_wall/brick_wall_mirrored_no_tangent.bin",
        bb_notan,
        "Mirrored UV brick wall geometry without TANGENT (for UV-derivative tangent generation)",
    )
    reg.write_gltf(
        "brick_wall/brick_wall_mirrored_no_tangent.gltf",
        _brick_gltf(
            scene_name="brick_wall_mirrored_no_tangent",
            bin_uri="brick_wall_mirrored_no_tangent.bin",
            bb=bb_notan,
            prim=prim_notan,
            albedo_uri="brick_albedo_srgb.png",
            normal_uri="brick_normal_linear.png",
            mat_name="brick_wall_pbr_no_tangent",
        ),
        "Mirrored UV brick wall WITHOUT TANGENT attribute",
    )

    # 3. brick_wall_flat_normal.gltf (reuses exact brick_wall_mirrored_tangent.bin)
    reg.write_gltf(
        "brick_wall/brick_wall_flat_normal.gltf",
        _brick_gltf(
            scene_name="brick_wall_flat_normal",
            bin_uri="brick_wall_mirrored_tangent.bin",
            bb=bb_tan,
            prim=prim_tan,
            albedo_uri="brick_albedo_srgb.png",
            normal_uri="brick_normal_flat_linear.png",
            mat_name="brick_wall_flat_normal_pbr",
        ),
        "Mirrored UV brick wall with exact [128,128,255] flat normal map",
    )

    # 4. brick_wall_retextured.gltf (reuses EXACT brick_wall_mirrored_tangent.bin; ONLY albedo changes)
    reg.write_gltf(
        "brick_wall/brick_wall_retextured.gltf",
        _brick_gltf(
            scene_name="brick_wall_retextured",
            bin_uri="brick_wall_mirrored_tangent.bin",
            bb=bb_tan,
            prim=prim_tan,
            albedo_uri="brick_albedo_alt_srgb.png",
            normal_uri="brick_normal_linear.png",
            mat_name="brick_wall_pbr_retextured",
        ),
        "Incremental geometry-reuse pair: shares brick_wall_mirrored_tangent.bin with only albedo changed",
    )

    # 5. brick_wall_edge_cases.gltf (degenerate UV, non-uniform scale [2, 0.5, 1], negative scale [-1, 1, 1])
    bb_edge = BinBuilder()

    # Node 0: degenerate UV triangle + valid UV triangle in same primitive (no explicit TANGENT)
    # Triangle 0: vertices 0,1,2 all share UV (0.5, 0.5) => zero UV area!
    # Triangle 1: vertices 3,4,5 have valid non-degenerate UVs.
    deg_pos = [
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        (1.0, 2.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 2.0, 0.0),
        (-1.0, 2.0, 0.0),
    ]
    deg_norm = [(0.0, 0.0, 1.0)] * 6
    deg_uv0 = [
        (0.5, 0.5),
        (0.5, 0.5),
        (0.5, 0.5),
        (0.0, 1.0),
        (1.0, 0.0),
        (0.0, 0.0),
    ]
    deg_idx = [0, 1, 2, 3, 4, 5]
    prim_deg = bb_edge.add_primitive(
        positions=deg_pos,
        normals=deg_norm,
        tangents=None,
        uv0=deg_uv0,
        indices=deg_idx,
        material=0,
        prefix="edge_degenerate_uv",
    )

    # Node 1 & Node 2: angled 4-facet gable mesh so non-uniform scale and negative reflection
    # measurably transform normals via inverse-transpose and flip tangent handedness.
    gable = make_faceted_gable_panel(width=1.0, height=2.0, peak_z=0.35)
    prim_gable = bb_edge.add_primitive(
        positions=gable["positions"],
        normals=gable["normals"],
        tangents=gable["tangents"],
        uv0=gable["uv0"],
        indices=gable["indices"],
        material=0,
        prefix="edge_faceted_gable",
    )

    reg.write_bin(
        "brick_wall/brick_wall_edge_cases.bin",
        bb_edge,
        "Geometry for degenerate UV, non-uniform scale [2,0.5,1], and negative scale [-1,1,1] edge cases",
    )

    edge_gltf = make_gltf_base(
        bin_uri="brick_wall_edge_cases.bin",
        bb=bb_edge,
        scene_name="brick_wall_edge_cases",
        nodes=[
            {
                "name": "edge_degenerate_uv",
                "mesh": 0,
                "translation": [-3.0, 0.0, 0.0],
            },
            {
                "name": "edge_non_uniform_scale",
                "mesh": 1,
                "translation": [0.0, 0.0, 0.0],
                "scale": [2.0, 0.5, 1.0],
            },
            {
                "name": "edge_negative_scale",
                "mesh": 1,
                "translation": [3.0, 0.0, 0.0],
                "scale": [-1.0, 1.0, 1.0],
            },
        ],
        meshes=[
            {"name": "degenerate_uv_mesh", "primitives": [prim_deg]},
            {"name": "faceted_gable_mesh", "primitives": [prim_gable]},
        ],
        materials=[
            {
                "name": "brick_wall_edge_pbr",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                    "baseColorTexture": {"index": 0, "texCoord": 0},
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                    "metallicRoughnessTexture": {"index": 2, "texCoord": 0},
                },
                "normalTexture": {"index": 1, "texCoord": 0, "scale": 1.0},
                "occlusionTexture": {"index": 2, "texCoord": 0, "strength": 1.0},
                "alphaMode": "OPAQUE",
                "doubleSided": False,
            }
        ],
        samplers=[
            {
                "name": "brick_trilinear_repeat",
                "magFilter": FILTER_LINEAR,
                "minFilter": FILTER_LINEAR_MIPMAP_LINEAR,
                "wrapS": WRAP_REPEAT,
                "wrapT": WRAP_REPEAT,
            }
        ],
        images=[
            {"uri": "brick_albedo_srgb.png", "mimeType": "image/png"},
            {"uri": "brick_normal_linear.png", "mimeType": "image/png"},
            {"uri": "brick_orm_linear.png", "mimeType": "image/png"},
        ],
        textures=[
            {"sampler": 0, "source": 0},
            {"sampler": 0, "source": 1},
            {"sampler": 0, "source": 2},
        ],
    )
    reg.write_gltf(
        "brick_wall/brick_wall_edge_cases.gltf",
        edge_gltf,
        "Multi-node edge case fixture: degenerate UV, non-uniform scale [2,0.5,1], negative scale [-1,1,1]",
    )

    # Compute exact reference probe table for brick_wall
    # Course 0, brick 0 occupies px in [4..123], py in [4..59]:
    #   flat center:  (px=64,  py=32)
    #   mortar joint: (px=1,   py=1)
    #   left bevel:   (px=9,   py=32)  (-X slope)
    #   right bevel:  (px=118, py=32)  (+X slope)
    #   top bevel:    (px=64,  py=9)   (+Y slope)
    #   bottom bevel: (px=64,  py=54)  (-Y slope)
    probe_specs = [
        ("brick_face_center", 64, 32),
        ("mortar_recess", 1, 1),
        ("left_bevel_neg_x", 9, 32),
        ("right_bevel_pos_x", 118, 32),
        ("top_bevel_pos_y", 64, 9),
        ("bottom_bevel_neg_y", 64, 54),
    ]
    brick_probes: list[dict[str, Any]] = []
    for label, px, py in probe_specs:
        u = (px + 0.5) / W
        v = (py + 0.5) / H
        alb_u8 = albedo.get_px(px, py)
        alt_u8 = albedo_alt.get_px(px, py)
        nrm_u8 = normal.get_px(px, py)
        flt_u8 = normal_flat.get_px(px, py)
        orm_u8 = orm.get_px(px, py)

        # Decode tangent-space normal
        tn_raw = (
            (nrm_u8[0] / 255.0) * 2.0 - 1.0,
            (nrm_u8[1] / 255.0) * 2.0 - 1.0,
            (nrm_u8[2] / 255.0) * 2.0 - 1.0,
        )
        tn = v3_norm(tn_raw)
        # Left half:  T=(+1,0,0), B=(0,+1,0), N=(0,0,+1)
        wn_left = v3_norm((tn[0], tn[1], tn[2]))
        # Right half: T=(-1,0,0), B=(0,+1,0), N=(0,0,+1)
        wn_right = v3_norm((-tn[0], tn[1], tn[2]))

        brick_probes.append(
            {
                "label": label,
                "texel_xy": [px, py],
                "uv": [round6(u), round6(v)],
                "albedo_srgb_u8": alb_u8,
                "albedo_linear_rgb": [round6(srgb_u8_to_linear(c)) for c in alb_u8[:3]],
                "albedo_alt_srgb_u8": alt_u8,
                "albedo_alt_linear_rgb": [round6(srgb_u8_to_linear(c)) for c in alt_u8[:3]],
                "normal_u8": nrm_u8,
                "normal_flat_u8": flt_u8,
                "tangent_space_normal": [round6(c) for c in tn],
                "world_normal_left_half": [round6(c) for c in wn_left],
                "world_normal_right_half_mirrored": [round6(c) for c in wn_right],
                "orm_u8": orm_u8,
                "orm_linear": {
                    "occlusion_r": round6(orm_u8[0] / 255.0),
                    "roughness_g": round6(orm_u8[1] / 255.0),
                    "metallic_b": round6(orm_u8[2] / 255.0),
                },
            }
        )

    # Exact transformed normal/tangent ground truth for edge cases (non-uniform & negative scale)
    non_uniform_facets = []
    negative_facets = []
    for f in gable["facets"]:
        nx, ny, nz = f["local_normal"]
        tx, ty, tz, tw = f["local_tangent"]
        # Scale [2.0, 0.5, 1.0]: inverse-transpose = diag(0.5, 2.0, 1.0)
        n_nu = v3_norm((nx * 0.5, ny * 2.0, nz * 1.0))
        n_nu_wrong = v3_norm((nx * 2.0, ny * 0.5, nz * 1.0))
        t_nu_raw = (tx * 2.0, ty * 0.5, tz * 1.0)
        nd = v3_dot(n_nu, t_nu_raw)
        t_nu = v3_norm((t_nu_raw[0] - n_nu[0] * nd, t_nu_raw[1] - n_nu[1] * nd, t_nu_raw[2] - n_nu[2] * nd))
        non_uniform_facets.append(
            {
                "facet_index": f["facet_index"],
                "local_normal": f["local_normal"],
                "expected_world_normal_inv_transpose": [round6(c) for c in n_nu],
                "wrong_world_normal_if_uncorrected": [round6(c) for c in n_nu_wrong],
                "expected_world_tangent": [round6(t_nu[0]), round6(t_nu[1]), round6(t_nu[2]), tw],
            }
        )
        # Scale [-1.0, 1.0, 1.0]: det = -1 < 0 => winding flips, inv-transpose = diag(-1, 1, 1), w flips sign
        n_neg = v3_norm((-nx, ny, nz))
        t_neg = v3_norm((-tx, ty, tz))
        negative_facets.append(
            {
                "facet_index": f["facet_index"],
                "local_normal": f["local_normal"],
                "expected_world_normal": [round6(c) for c in n_neg],
                "expected_world_tangent": [round6(t_neg[0]), round6(t_neg[1]), round6(t_neg[2]), -tw],
                "winding_flipped": True,
            }
        )

    return {
        "seam_x": 0.0,
        "wall_bounds_meters": {"min": [-1.0, 0.0, 0.0], "max": [1.0, 2.0, 0.0]},
        "tangent_convention": {
            "uv_origin": "top-left (u=0 left, v=0 top)",
            "normal_map_convention": "OpenGL tangent space (+X right / +T, +Y up / +B = -dP/dv, +Z out / +N)",
            "bitangent_formula": "cross(N, T.xyz) * T.w",
            "left_half": {"x_range": [-1.0, 0.0], "u_range": [0.0, 1.0], "normal": [0.0, 0.0, 1.0], "tangent": [1.0, 0.0, 0.0, 1.0], "bitangent": [0.0, 1.0, 0.0]},
            "right_half": {"x_range": [0.0, 1.0], "u_range": [1.0, 0.0], "normal": [0.0, 0.0, 1.0], "tangent": [-1.0, 0.0, 0.0, -1.0], "bitangent": [0.0, 1.0, 0.0]},
        },
        "geometry_reuse_pair": {
            "baseline_gltf": "brick_wall/brick_wall_mirrored_tangent.gltf",
            "retextured_gltf": "brick_wall/brick_wall_retextured.gltf",
            "flat_normal_gltf": "brick_wall/brick_wall_flat_normal.gltf",
            "shared_bin": "brick_wall/brick_wall_mirrored_tangent.bin",
            "shared_bin_sha256": bin_tan_sha,
            "changed_texture_only": {
                "from": "brick_wall/brick_albedo_srgb.png",
                "to": "brick_wall/brick_albedo_alt_srgb.png",
            },
        },
        "flat_normal_exact_u8": [128, 128, 255, 255],
        "probes": brick_probes,
        "edge_cases": {
            "gltf": "brick_wall/brick_wall_edge_cases.gltf",
            "node_0_degenerate_uv": {
                "node_name": "edge_degenerate_uv",
                "translation": [-3.0, 0.0, 0.0],
                "degenerate_triangle_indices": [0, 1, 2],
                "degenerate_uvs": [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
                "valid_triangle_indices": [3, 4, 5],
                "expected_behavior": "Zero UV area triangle produces finite unit orthonormal fallback tangent without NaN/Inf",
            },
            "node_1_non_uniform_scale": {
                "node_name": "edge_non_uniform_scale",
                "scale": [2.0, 0.5, 1.0],
                "facets": non_uniform_facets,
            },
            "node_2_negative_scale": {
                "node_name": "edge_negative_scale",
                "translation": [3.0, 0.0, 0.0],
                "scale": [-1.0, 1.0, 1.0],
                "det": -1.0,
                "facets": negative_facets,
            },
        },
    }


# ---------------------------------------------------------------------------
# Suite B: Channel-Separated Material Spheres & UV/Sampler Matrix
# ---------------------------------------------------------------------------


def _wrap_coord(u: float, wrap_mode: int) -> float:
    if wrap_mode == WRAP_REPEAT:
        return u - math.floor(u)
    if wrap_mode == WRAP_CLAMP_TO_EDGE:
        return max(0.0, min(1.0, u))
    if wrap_mode == WRAP_MIRRORED_REPEAT:
        # Exact glTF / OpenGL / D3D MIRRORED_REPEAT:
        # floor(u) even -> frac(u); floor(u) odd -> 1 - frac(u)
        fl = math.floor(u)
        fr = u - fl
        if fl % 2 == 0:
            return fr
        return 1.0 - fr
    raise ValueError(f"Unsupported wrap mode: {wrap_mode}")


def _wrap_texel_index(i: int, size: int, wrap_mode: int) -> int:
    if wrap_mode == WRAP_REPEAT:
        return i % size
    if wrap_mode == WRAP_CLAMP_TO_EDGE:
        return max(0, min(size - 1, i))
    if wrap_mode == WRAP_MIRRORED_REPEAT:
        period = 2 * size
        m = i % period
        if m < size:
            return m
        return period - 1 - m
    raise ValueError(f"Unsupported wrap mode: {wrap_mode}")


def sample_image_reference(
    img: ImageRGBA,
    u: float,
    v: float,
    wrap_s: int,
    wrap_t: int,
    filter_mode: int,
    is_srgb: bool,
) -> dict[str, Any]:
    """Exact CPU reference sampler for mip 0 (DX12 / Vulkan / glTF 2.0 convention).

    For sRGB textures, hardware decodes each fetched texel to linear BEFORE bilinear filtering.
    """
    W, H = img.width, img.height
    wu = _wrap_coord(u, wrap_s)
    wv = _wrap_coord(v, wrap_t)

    if filter_mode == FILTER_NEAREST:
        ix = min(W - 1, int(math.floor(wu * W)))
        iy = min(H - 1, int(math.floor(wv * H)))
        px_u8 = img.get_px(ix, iy)
        lin = [
            round6(srgb_u8_to_linear(c) if is_srgb else (c / 255.0))
            for c in px_u8[:3]
        ] + [round6(px_u8[3] / 255.0)]
        return {
            "wrapped_uv": [round6(wu), round6(wv)],
            "nearest_texel_xy": [ix, iy],
            "raw_u8": px_u8,
            "decoded_linear_rgba": lin,
        }

    # LINEAR (also mip-0 reference for LINEAR_MIPMAP_LINEAR at 1:1 / magnified view)
    tx = wu * W - 0.5
    ty = wv * H - 0.5
    i0 = math.floor(tx)
    j0 = math.floor(ty)
    fx = tx - i0
    fy = ty - j0
    i1 = i0 + 1
    j1 = j0 + 1

    ix0 = _wrap_texel_index(i0, W, wrap_s)
    ix1 = _wrap_texel_index(i1, W, wrap_s)
    iy0 = _wrap_texel_index(j0, H, wrap_t)
    iy1 = _wrap_texel_index(j1, H, wrap_t)

    c00 = img.get_px(ix0, iy0)
    c10 = img.get_px(ix1, iy0)
    c01 = img.get_px(ix0, iy1)
    c11 = img.get_px(ix1, iy1)

    def _dec(px: list[int]) -> list[float]:
        return [
            (srgb_u8_to_linear(c) if is_srgb else (c / 255.0)) for c in px[:3]
        ] + [px[3] / 255.0]

    d00, d10, d01, d11 = _dec(c00), _dec(c10), _dec(c01), _dec(c11)
    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    lin = [
        round6(w00 * d00[c] + w10 * d10[c] + w01 * d01[c] + w11 * d11[c])
        for c in range(4)
    ]
    srgb_post = [
        clamp_u8(linear_to_srgb_float(lin[c]) * 255.0) if is_srgb else clamp_u8(lin[c] * 255.0)
        for c in range(3)
    ] + [clamp_u8(lin[3] * 255.0)]

    return {
        "wrapped_uv": [round6(wu), round6(wv)],
        "bilinear_texels": [
            {"xy": [ix0, iy0], "weight": round6(w00), "raw_u8": c00},
            {"xy": [ix1, iy0], "weight": round6(w10), "raw_u8": c10},
            {"xy": [ix0, iy1], "weight": round6(w01), "raw_u8": c01},
            {"xy": [ix1, iy1], "weight": round6(w11), "raw_u8": c11},
        ],
        "decoded_linear_rgba": lin,
        "srgb_encoded_u8_reference": srgb_post,
    }


def generate_channel_spheres_suite(reg: AssetRegistry) -> dict[str, Any]:
    # 1. Packed ORM 4x4 orthogonal verification grid (512x512 linear)
    orm_img = ImageRGBA(512, 512)
    # Row 0: Pure AO sweep (G=204, B=0)
    # Row 1: Dielectric Roughness sweep (R=255, B=0)
    # Row 2: Metallic Roughness sweep (R=255, B=255)
    # Row 3: Metallic sweep (R=255, G=102)
    orm_rows: list[tuple[str, list[tuple[int, int, int]]]] = [
        ("ao_sweep_dielectric", [(51, 204, 0), (102, 204, 0), (179, 204, 0), (255, 204, 0)]),
        ("roughness_sweep_dielectric", [(255, 26, 0), (255, 102, 0), (255, 179, 0), (255, 255, 0)]),
        ("roughness_sweep_metallic", [(255, 26, 255), (255, 102, 255), (255, 179, 255), (255, 255, 255)]),
        ("metallic_sweep", [(255, 102, 0), (255, 102, 85), (255, 102, 170), (255, 102, 255)]),
    ]
    orm_strength = 0.75
    orm_rough_factor = 0.85
    orm_metal_factor = 0.90
    orm_base_color = [0.75, 0.75, 0.75, 1.0]

    orm_blocks_ref: list[dict[str, Any]] = []
    for row, (row_label, cols) in enumerate(orm_rows):
        for col, (r, g, b) in enumerate(cols):
            orm_img.fill_rect(col * 128, row * 128, (col + 1) * 128, (row + 1) * 128, (r, g, b, 255))
            px = col * 128 + 64
            py = row * 128 + 64
            ao_raw = r / 255.0
            rough_raw = g / 255.0
            metal_raw = b / 255.0
            eff_ao = 1.0 + orm_strength * (ao_raw - 1.0)
            eff_rough = rough_raw * orm_rough_factor
            eff_metal = metal_raw * orm_metal_factor
            orm_blocks_ref.append(
                {
                    "row": row,
                    "col": col,
                    "sweep": row_label,
                    "center_texel_xy": [px, py],
                    "center_uv": [round6((px + 0.5) / 512.0), round6((py + 0.5) / 512.0)],
                    "raw_u8": [r, g, b, 255],
                    "decoded_linear": {
                        "ao_r": round6(ao_raw),
                        "roughness_g": round6(rough_raw),
                        "metallic_b": round6(metal_raw),
                    },
                    "effective_with_factors": {
                        "ao": round6(eff_ao),
                        "roughness": round6(eff_rough),
                        "metallic": round6(eff_metal),
                    },
                }
            )
    reg.write_png("channel_spheres/orm_grid_linear.png", orm_img, "linear", "4x4 orthogonal linear ORM verification blocks")

    # 2. Separate occlusion_r_linear.png (R varies across 4 cols; G=17, B=238 constant sentinels)
    occ_img = ImageRGBA(512, 512)
    occ_vals = [51, 119, 187, 255]
    occ_sentinel_g, occ_sentinel_b = 17, 238
    for col, r in enumerate(occ_vals):
        occ_img.fill_rect(col * 128, 0, (col + 1) * 128, 512, (r, occ_sentinel_g, occ_sentinel_b, 255))
    reg.write_png("channel_spheres/occlusion_r_linear.png", occ_img, "linear", "Separate AO map: R varies across 4 bands, G/B constant sentinels")

    # 3. Separate mr_gb_linear.png (R=34 constant sentinel; G varies across 4 cols, B across 4 rows)
    mr_img = ImageRGBA(512, 512)
    mr_sentinel_r = 34
    mr_g_vals = [26, 102, 179, 255]
    mr_b_vals = [0, 85, 170, 255]
    sep_strength = 0.80
    sep_rough_factor = 0.90
    sep_metal_factor = 0.80
    sep_base_color = [0.8, 0.8, 0.8, 1.0]
    sep_blocks_ref: list[dict[str, Any]] = []
    for row, b in enumerate(mr_b_vals):
        for col, g in enumerate(mr_g_vals):
            mr_img.fill_rect(col * 128, row * 128, (col + 1) * 128, (row + 1) * 128, (mr_sentinel_r, g, b, 255))
            px = col * 128 + 64
            py = row * 128 + 64
            r_ao = occ_vals[col]
            sep_blocks_ref.append(
                {
                    "row": row,
                    "col": col,
                    "center_texel_xy": [px, py],
                    "center_uv": [round6((px + 0.5) / 512.0), round6((py + 0.5) / 512.0)],
                    "occlusion_tex_u8": [r_ao, occ_sentinel_g, occ_sentinel_b, 255],
                    "mr_tex_u8": [mr_sentinel_r, g, b, 255],
                    "effective_with_factors": {
                        "ao_from_occlusion_r_only": round6(1.0 + sep_strength * (r_ao / 255.0 - 1.0)),
                        "roughness_from_mr_g_only": round6((g / 255.0) * sep_rough_factor),
                        "metallic_from_mr_b_only": round6((b / 255.0) * sep_metal_factor),
                    },
                }
            )
    reg.write_png("channel_spheres/mr_gb_linear.png", mr_img, "linear", "Separate Metallic-Roughness map: R constant sentinel, G/B vary orthogonally")

    # 4. UV / Sampler probe textures (256x256)
    # 16 completely distinct vivid sRGB colors in 4x4 grid (64x64 px per cell)
    uv_palette: list[list[tuple[int, int, int]]] = [
        [(230, 42, 42), (242, 146, 32), (240, 224, 48), (132, 214, 52)],
        [(36, 186, 86), (34, 198, 182), (44, 142, 232), (62, 74, 224)],
        [(142, 62, 224), (214, 58, 192), (236, 98, 148), (186, 118, 68)],
        [(64, 68, 76), (134, 142, 152), (206, 212, 220), (250, 246, 236)],
    ]
    uv_probe_img = ImageRGBA(256, 256)
    for row in range(4):
        for col in range(4):
            r, g, b = uv_palette[row][col]
            uv_probe_img.fill_rect(col * 64, row * 64, (col + 1) * 64, (row + 1) * 64, (r, g, b, 255))
    reg.write_png("channel_spheres/uv_probe_grid_srgb.png", uv_probe_img, "srgb", "4x4 16-color sRGB probe mosaic for UV/sampler readback verification")

    # Distinct 2x2 linear ORM quadrants (128x128 px per quadrant) for TEXCOORD_0 vs TEXCOORD_1 swap checks
    uv1_quad_vals: list[list[tuple[int, int, int]]] = [
        [(64, 51, 0), (128, 128, 85)],
        [(192, 204, 170), (255, 242, 255)],
    ]
    uv1_orm_img = ImageRGBA(256, 256)
    for row in range(2):
        for col in range(2):
            r, g, b = uv1_quad_vals[row][col]
            uv1_orm_img.fill_rect(col * 128, row * 128, (col + 1) * 128, (row + 1) * 128, (r, g, b, 255))
    reg.write_png("channel_spheres/uv1_orm_quadrants_linear.png", uv1_orm_img, "linear", "2x2 distinct linear ORM quadrants for TEXCOORD_0 vs TEXCOORD_1 slot testing")

    # Build orm_channels_quad.gltf
    q_orm = make_quad_xy(-1.0, 1.0, 0.0, 2.0, 0.0, uv1_rot90=True)
    bb_orm_q = BinBuilder()
    prim_orm_q = bb_orm_q.add_primitive(
        positions=q_orm["positions"],
        normals=q_orm["normals"],
        tangents=q_orm["tangents"],
        uv0=q_orm["uv0"],
        uv1=q_orm["uv1"],
        indices=q_orm["indices"],
        material=0,
        prefix="orm_quad",
    )
    reg.write_bin("channel_spheres/orm_channels_quad.bin", bb_orm_q, "Flat 2x2m ORM verification quad with TEXCOORD_0 and rotated TEXCOORD_1")
    orm_mat_def = {
        "name": "packed_orm_channels_mat",
        "pbrMetallicRoughness": {
            "baseColorFactor": orm_base_color,
            "metallicFactor": orm_metal_factor,
            "roughnessFactor": orm_rough_factor,
            "metallicRoughnessTexture": {"index": 0, "texCoord": 0},
        },
        "occlusionTexture": {"index": 0, "texCoord": 0, "strength": orm_strength},
        "alphaMode": "OPAQUE",
        "doubleSided": False,
    }
    orm_sampler_def = [
        {
            "name": "orm_clamp_nearest",
            "magFilter": FILTER_NEAREST,
            "minFilter": FILTER_NEAREST,
            "wrapS": WRAP_CLAMP_TO_EDGE,
            "wrapT": WRAP_CLAMP_TO_EDGE,
        }
    ]
    reg.write_gltf(
        "channel_spheres/orm_channels_quad.gltf",
        make_gltf_base(
            bin_uri="orm_channels_quad.bin",
            bb=bb_orm_q,
            scene_name="orm_channels_quad",
            nodes=[{"name": "orm_channels_quad", "mesh": 0}],
            meshes=[{"name": "orm_channels_quad_mesh", "primitives": [prim_orm_q]}],
            materials=[orm_mat_def],
            samplers=orm_sampler_def,
            images=[{"uri": "orm_grid_linear.png", "mimeType": "image/png"}],
            textures=[{"sampler": 0, "source": 0}],
        ),
        "Packed ORM verification quad with explicit non-1.0 strength/roughness/metallic factors",
    )

    # Build orm_channels_sphere.gltf
    sphere_geo = make_uv_sphere(radius=0.5, center=(0.0, 0.5, 0.0), rings=32, segments=64)
    bb_orm_s = BinBuilder()
    prim_orm_s = bb_orm_s.add_primitive(
        positions=sphere_geo["positions"],
        normals=sphere_geo["normals"],
        tangents=sphere_geo["tangents"],
        uv0=sphere_geo["uv0"],
        uv1=sphere_geo["uv1"],
        indices=sphere_geo["indices"],
        material=0,
        prefix="orm_sphere",
    )
    reg.write_bin("channel_spheres/orm_channels_sphere.bin", bb_orm_s, "Smooth UV sphere (R=0.5m) with TANGENT, TEXCOORD_0, rotated TEXCOORD_1")
    reg.write_gltf(
        "channel_spheres/orm_channels_sphere.gltf",
        make_gltf_base(
            bin_uri="orm_channels_sphere.bin",
            bb=bb_orm_s,
            scene_name="orm_channels_sphere",
            nodes=[{"name": "orm_channels_sphere", "mesh": 0}],
            meshes=[{"name": "orm_channels_sphere_mesh", "primitives": [prim_orm_s]}],
            materials=[orm_mat_def],
            samplers=orm_sampler_def,
            images=[{"uri": "orm_grid_linear.png", "mimeType": "image/png"}],
            textures=[{"sampler": 0, "source": 0}],
        ),
        "Packed ORM verification sphere with explicit non-1.0 strength/roughness/metallic factors",
    )

    # Build separate_channels_sphere.gltf (separate occlusion_r_linear.png & mr_gb_linear.png)
    bb_sep_s = BinBuilder()
    prim_sep_s = bb_sep_s.add_primitive(
        positions=sphere_geo["positions"],
        normals=sphere_geo["normals"],
        tangents=sphere_geo["tangents"],
        uv0=sphere_geo["uv0"],
        uv1=sphere_geo["uv1"],
        indices=sphere_geo["indices"],
        material=0,
        prefix="separate_channels_sphere",
    )
    reg.write_bin("channel_spheres/separate_channels_sphere.bin", bb_sep_s, "Smooth UV sphere for separate AO(R) and MR(G,B) channel isolation")
    reg.write_gltf(
        "channel_spheres/separate_channels_sphere.gltf",
        make_gltf_base(
            bin_uri="separate_channels_sphere.bin",
            bb=bb_sep_s,
            scene_name="separate_channels_sphere",
            nodes=[{"name": "separate_channels_sphere", "mesh": 0}],
            meshes=[{"name": "separate_channels_sphere_mesh", "primitives": [prim_sep_s]}],
            materials=[
                {
                    "name": "separate_channels_pbr",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": sep_base_color,
                        "metallicFactor": sep_metal_factor,
                        "roughnessFactor": sep_rough_factor,
                        "metallicRoughnessTexture": {"index": 1, "texCoord": 0},
                    },
                    "occlusionTexture": {"index": 0, "texCoord": 0, "strength": sep_strength},
                    "alphaMode": "OPAQUE",
                    "doubleSided": False,
                }
            ],
            samplers=orm_sampler_def,
            images=[
                {"uri": "occlusion_r_linear.png", "mimeType": "image/png"},
                {"uri": "mr_gb_linear.png", "mimeType": "image/png"},
            ],
            textures=[
                {"sampler": 0, "source": 0},
                {"sampler": 0, "source": 1},
            ],
        ),
        "Separate-texture AO(R) and MR(G,B) verification sphere with sentinel unused channels",
    )

    # Build uv_sampler_matrix.gltf (5 side-by-side 1m x 1m quads)
    bb_mat = BinBuilder()
    quad_configs = [
        ("quad_repeat_nearest", -3.0, -2.0, -0.5, 1.5, -0.5, 1.5, 0),
        ("quad_clamp_nearest", -1.75, -0.75, -0.5, 1.5, -0.5, 1.5, 1),
        ("quad_mirrored_linear", -0.5, 0.5, -0.5, 1.5, -0.5, 1.5, 2),
        ("quad_repeat_trilinear", 0.75, 1.75, -0.5, 1.5, -0.5, 1.5, 3),
        ("quad_uv1_basecolor_uv0_mr_swap", 2.0, 3.0, 0.0, 1.0, 0.0, 1.0, 4),
    ]
    mat_meshes: list[dict[str, Any]] = []
    mat_nodes: list[dict[str, Any]] = []
    for idx, (qname, x0, x1, u0, u1, v_top, v_bot, mat_id) in enumerate(quad_configs):
        q = make_quad_xy(x0, x1, 0.0, 1.0, 0.0, u0=u0, u1=u1, v_top=v_top, v_bottom=v_bot, uv1_rot90=True)
        prim = bb_mat.add_primitive(
            positions=q["positions"],
            normals=q["normals"],
            tangents=q["tangents"],
            uv0=q["uv0"],
            uv1=q["uv1"],
            indices=q["indices"],
            material=mat_id,
            prefix=qname,
        )
        mat_meshes.append({"name": f"{qname}_mesh", "primitives": [prim]})
        mat_nodes.append({"name": qname, "mesh": idx})

    reg.write_bin("channel_spheres/uv_sampler_matrix.bin", bb_mat, "5-quad UV set (TEXCOORD_0/1) and sampler wrap/filter verification matrix")

    samplers_matrix = [
        {"name": "repeat_nearest", "magFilter": FILTER_NEAREST, "minFilter": FILTER_NEAREST, "wrapS": WRAP_REPEAT, "wrapT": WRAP_REPEAT},
        {"name": "clamp_nearest", "magFilter": FILTER_NEAREST, "minFilter": FILTER_NEAREST, "wrapS": WRAP_CLAMP_TO_EDGE, "wrapT": WRAP_CLAMP_TO_EDGE},
        {"name": "mirrored_linear", "magFilter": FILTER_LINEAR, "minFilter": FILTER_LINEAR, "wrapS": WRAP_MIRRORED_REPEAT, "wrapT": WRAP_MIRRORED_REPEAT},
        {"name": "repeat_trilinear", "magFilter": FILTER_LINEAR, "minFilter": FILTER_LINEAR_MIPMAP_LINEAR, "wrapS": WRAP_REPEAT, "wrapT": WRAP_REPEAT},
    ]
    # Textures:
    # 0: uv_probe_grid_srgb + sampler 0 (REPEAT+NEAREST)
    # 1: uv_probe_grid_srgb + sampler 1 (CLAMP+NEAREST)
    # 2: uv_probe_grid_srgb + sampler 2 (MIRRORED+LINEAR)
    # 3: uv_probe_grid_srgb + sampler 3 (REPEAT+LINEAR_MIPMAP_LINEAR)
    # 4: uv1_orm_quadrants_linear + sampler 1 (CLAMP+NEAREST)
    materials_matrix = [
        {
            "name": "mat_repeat_nearest_uv0_mr_uv1",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0, "texCoord": 0},
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
                "metallicRoughnessTexture": {"index": 4, "texCoord": 1},
            },
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        },
        {
            "name": "mat_clamp_nearest_uv0",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 1, "texCoord": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8,
            },
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        },
        {
            "name": "mat_mirrored_linear_uv0",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 2, "texCoord": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8,
            },
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        },
        {
            "name": "mat_repeat_trilinear_uv0",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 3, "texCoord": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.8,
            },
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        },
        {
            "name": "mat_uv1_basecolor_uv0_mr_uv1_ao",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0, "texCoord": 1},
                "metallicFactor": 1.0,
                "roughnessFactor": 1.0,
                "metallicRoughnessTexture": {"index": 4, "texCoord": 0},
            },
            "occlusionTexture": {"index": 4, "texCoord": 1, "strength": 1.0},
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        },
    ]
    reg.write_gltf(
        "channel_spheres/uv_sampler_matrix.gltf",
        make_gltf_base(
            bin_uri="uv_sampler_matrix.bin",
            bb=bb_mat,
            scene_name="uv_sampler_matrix",
            nodes=mat_nodes,
            meshes=mat_meshes,
            materials=materials_matrix,
            samplers=samplers_matrix,
            images=[
                {"uri": "uv_probe_grid_srgb.png", "mimeType": "image/png"},
                {"uri": "uv1_orm_quadrants_linear.png", "mimeType": "image/png"},
            ],
            textures=[
                {"sampler": 0, "source": 0},
                {"sampler": 1, "source": 0},
                {"sampler": 2, "source": 0},
                {"sampler": 3, "source": 0},
                {"sampler": 1, "source": 1},
            ],
        ),
        "Multi-UV (TEXCOORD_0 vs TEXCOORD_1) and independent glTF sampler wrap/filter matrix",
    )

    # Precompute exact expected texel readbacks at documented probe UVs across [-0.5, 1.5]
    sampler_probe_uvs = [
        ("neg_quadrant", -0.375, -0.375),
        ("pos_overflow_u", 1.375, 0.125),
        ("neg_u_pos_v_overflow", -0.125, 1.375),
        ("interior_cell_0_0", 0.125, 0.125),
        ("filter_edge_75_25", 63.75 / 256.0, 0.125),
        ("mirrored_seam_edge_75_25", 1.0 + 0.75 / 256.0, 0.375),
    ]
    sampler_probes_ref: list[dict[str, Any]] = []
    for label, pu, pv in sampler_probe_uvs:
        sampler_probes_ref.append(
            {
                "label": label,
                "probe_uv0": [round6(pu), round6(pv)],
                "repeat_nearest": sample_image_reference(uv_probe_img, pu, pv, WRAP_REPEAT, WRAP_REPEAT, FILTER_NEAREST, True),
                "clamp_nearest": sample_image_reference(uv_probe_img, pu, pv, WRAP_CLAMP_TO_EDGE, WRAP_CLAMP_TO_EDGE, FILTER_NEAREST, True),
                "mirrored_linear": sample_image_reference(uv_probe_img, pu, pv, WRAP_MIRRORED_REPEAT, WRAP_MIRRORED_REPEAT, FILTER_LINEAR, True),
                "repeat_trilinear_mip0": sample_image_reference(uv_probe_img, pu, pv, WRAP_REPEAT, WRAP_REPEAT, FILTER_LINEAR, True),
            }
        )

    # Precompute TEXCOORD_0 vs TEXCOORD_1 swap probes on Quad 4 (u1 = 1 - v0, v1 = u0)
    uv_swap_probes: list[dict[str, Any]] = []
    for label, u0_p, v0_p in [
        ("top_left_quadrant", 0.25, 0.25),
        ("top_right_quadrant", 0.75, 0.25),
        ("bottom_left_quadrant", 0.25, 0.75),
        ("bottom_right_quadrant", 0.75, 0.75),
    ]:
        u1_p, v1_p = 1.0 - v0_p, u0_p
        uv_swap_probes.append(
            {
                "label": label,
                "texcoord_0": [u0_p, v0_p],
                "texcoord_1_rot90cw": [u1_p, v1_p],
                "baseColorTexture_texCoord1": sample_image_reference(uv_probe_img, u1_p, v1_p, WRAP_REPEAT, WRAP_REPEAT, FILTER_NEAREST, True),
                "baseColorTexture_if_wrongly_uv0": sample_image_reference(uv_probe_img, u0_p, v0_p, WRAP_REPEAT, WRAP_REPEAT, FILTER_NEAREST, True),
                "metallicRoughnessTexture_texCoord0": sample_image_reference(uv1_orm_img, u0_p, v0_p, WRAP_CLAMP_TO_EDGE, WRAP_CLAMP_TO_EDGE, FILTER_NEAREST, False),
                "occlusionTexture_texCoord1": sample_image_reference(uv1_orm_img, u1_p, v1_p, WRAP_CLAMP_TO_EDGE, WRAP_CLAMP_TO_EDGE, FILTER_NEAREST, False),
            }
        )

    return {
        "orm_packed": {
            "gltfs": ["channel_spheres/orm_channels_quad.gltf", "channel_spheres/orm_channels_sphere.gltf"],
            "texture": "channel_spheres/orm_grid_linear.png",
            "material_factors": {
                "baseColorFactor": orm_base_color,
                "occlusionTexture_strength": orm_strength,
                "roughnessFactor": orm_rough_factor,
                "metallicFactor": orm_metal_factor,
            },
            "texcoord_1_mapping": "(u1, v1) = (1.0 - v0, u0)",
            "blocks": orm_blocks_ref,
        },
        "separate_channels": {
            "gltf": "channel_spheres/separate_channels_sphere.gltf",
            "occlusion_texture": "channel_spheres/occlusion_r_linear.png",
            "metallic_roughness_texture": "channel_spheres/mr_gb_linear.png",
            "sentinel_unused_channels": {
                "occlusion_g_sentinel_u8": occ_sentinel_g,
                "occlusion_b_sentinel_u8": occ_sentinel_b,
                "mr_r_sentinel_u8": mr_sentinel_r,
            },
            "material_factors": {
                "baseColorFactor": sep_base_color,
                "occlusionTexture_strength": sep_strength,
                "roughnessFactor": sep_rough_factor,
                "metallicFactor": sep_metal_factor,
            },
            "ao_indirect_note": "glTF occlusionTexture.r modulates indirect/ambient lighting ONLY, never direct light.",
            "blocks": sep_blocks_ref,
        },
        "uv_sampler_matrix": {
            "gltf": "channel_spheres/uv_sampler_matrix.gltf",
            "uv0_range_on_sampler_quads": [-0.5, 1.5],
            "samplers": samplers_matrix,
            "sampler_probes": sampler_probes_ref,
            "uv_set_swap_probes_quad4": uv_swap_probes,
        },
    }


# ---------------------------------------------------------------------------
# Suite C: Emissive Sign & Alpha-Mask Cutout Fence
# ---------------------------------------------------------------------------


# Minimal crisp 5x7 pixel bitmap font for illuminated sign header ("VECTIS 04")
_FONT_5X7: dict[str, list[str]] = {
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "C": ["01111", "10000", "10000", "10000", "10000", "10000", "01111"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "4": ["10001", "10001", "10001", "11111", "00001", "00001", "00001"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    ">": ["10000", "01000", "00100", "00010", "00100", "01000", "10000"],
}


def _draw_text(
    img: ImageRGBA,
    text: str,
    x0: int,
    y0: int,
    scale: int,
    rgba: tuple[int, int, int, int],
) -> None:
    cx = x0
    for ch in text:
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for gy, row in enumerate(glyph):
            for gx, bit in enumerate(row):
                if bit == "1":
                    img.fill_rect(
                        cx + gx * scale,
                        y0 + gy * scale,
                        cx + (gx + 1) * scale,
                        y0 + (gy + 1) * scale,
                        rgba,
                    )
        cx += 6 * scale


def generate_emissive_and_mask_suite(reg: AssetRegistry) -> dict[str, Any]:
    # --- 1. Emissive Sign textures (512x256 sRGB) ---
    SW, SH = 512, 256
    sign_albedo = ImageRGBA(SW, SH, fill=(14, 16, 20, 255))
    sign_emissive = ImageRGBA(SW, SH, fill=(0, 0, 0, 255))

    # Crisp dark bezel border & header divider on albedo
    sign_albedo.fill_rect(0, 0, SW, 10, (28, 32, 38, 255))
    sign_albedo.fill_rect(0, SH - 10, SW, SH, (28, 32, 38, 255))
    sign_albedo.fill_rect(0, 0, 10, SH, (28, 32, 38, 255))
    sign_albedo.fill_rect(SW - 10, 0, SW, SH, (28, 32, 38, 255))
    sign_albedo.fill_rect(18, 124, SW - 18, 130, (44, 52, 62, 255))

    # Illuminated header banner ("VECTIS 04 >")
    _draw_text(sign_albedo, "VECTIS 04 >", 28, 34, 7, (220, 232, 245, 255))
    _draw_text(sign_emissive, "VECTIS 04 >", 28, 34, 7, (255, 224, 140, 255))

    # Five calibrated sRGB emissive blocks along bottom half (y in [146, 236])
    emissive_blocks_spec = [
        ("block_0_unlit_zero", (0, 0, 0), (24, 26, 30)),
        ("block_1_mid_gray_18pct", (118, 118, 118), (48, 48, 48)),
        ("block_2_warm_amber", (255, 188, 64), (72, 52, 24)),
        ("block_3_vivid_cyan", (64, 230, 255), (24, 62, 72)),
        ("block_4_peak_white", (255, 255, 255), (80, 80, 80)),
    ]
    hdr_strength = 3.0
    block_w = 84
    block_gap = 14
    start_x = 18
    by0, by1 = 146, 236
    emissive_blocks_ref: list[dict[str, Any]] = []
    for i, (label, em_rgb, alb_rgb) in enumerate(emissive_blocks_spec):
        bx0 = start_x + i * (block_w + block_gap)
        bx1 = bx0 + block_w
        sign_albedo.fill_rect(bx0, by0, bx1, by1, (*alb_rgb, 255))
        sign_emissive.fill_rect(bx0, by0, bx1, by1, (*em_rgb, 255))
        cx = (bx0 + bx1) // 2
        cy = (by0 + by1) // 2
        lin_em = [srgb_u8_to_linear(c) for c in em_rgb]
        emissive_blocks_ref.append(
            {
                "label": label,
                "rect_px": [bx0, by0, bx1, by1],
                "center_texel_xy": [cx, cy],
                "center_uv": [round6((cx + 0.5) / SW), round6((cy + 0.5) / SH)],
                "albedo_srgb_u8": [*alb_rgb, 255],
                "emissive_srgb_u8": [*em_rgb, 255],
                "expected_emissive_linear_ldr": [round6(c) for c in lin_em],
                "expected_emissive_linear_hdr_3x": [round6(c * hdr_strength) for c in lin_em],
            }
        )

    reg.write_png("emissive_and_mask/sign_albedo_srgb.png", sign_albedo, "srgb", "Illuminated sign baseColor (sRGB)")
    reg.write_png("emissive_and_mask/sign_emissive_srgb.png", sign_emissive, "srgb", "Illuminated sign calibrated emissive texture (sRGB)")

    # Build emissive_sign.bin: hollow 3D dark frame (1.6m x 0.9m x 0.12m, y in [0, 0.9]) + recessed front sign face
    frame_pos: list[tuple[float, float, float]] = []
    frame_norm: list[tuple[float, float, float]] = []
    frame_tang: list[tuple[float, float, float, float]] = []
    frame_uv0: list[tuple[float, float]] = []
    frame_idx: list[int] = []
    # Top rail, bottom rail, left rail, right rail, back backing plate (zero overlap with front face!)
    append_box_to_mesh(frame_pos, frame_norm, frame_tang, frame_uv0, frame_idx, -0.80, 0.80, 0.80, 0.90, -0.06, 0.06)
    append_box_to_mesh(frame_pos, frame_norm, frame_tang, frame_uv0, frame_idx, -0.80, 0.80, 0.00, 0.10, -0.06, 0.06)
    append_box_to_mesh(frame_pos, frame_norm, frame_tang, frame_uv0, frame_idx, -0.80, -0.70, 0.10, 0.80, -0.06, 0.06)
    append_box_to_mesh(frame_pos, frame_norm, frame_tang, frame_uv0, frame_idx, 0.70, 0.80, 0.10, 0.80, -0.06, 0.06)
    append_box_to_mesh(frame_pos, frame_norm, frame_tang, frame_uv0, frame_idx, -0.70, 0.70, 0.10, 0.80, -0.06, 0.02)

    sign_face = make_quad_xy(-0.70, 0.70, 0.10, 0.80, 0.04)

    bb_sign = BinBuilder()
    prim_frame = bb_sign.add_primitive(
        positions=frame_pos,
        normals=frame_norm,
        tangents=frame_tang,
        uv0=frame_uv0,
        indices=frame_idx,
        material=0,
        prefix="sign_frame",
    )
    prim_face = bb_sign.add_primitive(
        positions=sign_face["positions"],
        normals=sign_face["normals"],
        tangents=sign_face["tangents"],
        uv0=sign_face["uv0"],
        indices=sign_face["indices"],
        material=1,
        prefix="sign_face",
    )
    sign_bin_sha = reg.write_bin("emissive_and_mask/emissive_sign.bin", bb_sign, "3D sign housing + front illuminated panel (shared by LDR and HDR glTFs)")

    def _sign_gltf(hdr: bool) -> dict[str, Any]:
        face_mat: dict[str, Any] = {
            "name": "sign_illuminated_face_hdr" if hdr else "sign_illuminated_face",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                "baseColorTexture": {"index": 0, "texCoord": 0},
                "metallicFactor": 0.0,
                "roughnessFactor": 0.35,
            },
            "emissiveTexture": {"index": 1, "texCoord": 0},
            "emissiveFactor": [1.0, 1.0, 1.0],
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        }
        if hdr:
            face_mat["extensions"] = {
                "KHR_materials_emissive_strength": {"emissiveStrength": hdr_strength}
            }
        return make_gltf_base(
            bin_uri="emissive_sign.bin",
            bb=bb_sign,
            scene_name="emissive_sign_hdr" if hdr else "emissive_sign",
            nodes=[{"name": "emissive_sign_root", "mesh": 0}],
            meshes=[{"name": "emissive_sign_mesh", "primitives": [prim_frame, prim_face]}],
            materials=[
                {
                    "name": "sign_dark_frame",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.05, 0.05, 0.06, 1.0],
                        "metallicFactor": 0.6,
                        "roughnessFactor": 0.45,
                    },
                    "emissiveFactor": [0.0, 0.0, 0.0],
                    "alphaMode": "OPAQUE",
                    "doubleSided": False,
                },
                face_mat,
            ],
            samplers=[
                {
                    "name": "sign_clamp_nearest",
                    "magFilter": FILTER_NEAREST,
                    "minFilter": FILTER_NEAREST,
                    "wrapS": WRAP_CLAMP_TO_EDGE,
                    "wrapT": WRAP_CLAMP_TO_EDGE,
                }
            ],
            images=[
                {"uri": "sign_albedo_srgb.png", "mimeType": "image/png"},
                {"uri": "sign_emissive_srgb.png", "mimeType": "image/png"},
            ],
            textures=[
                {"sampler": 0, "source": 0},
                {"sampler": 0, "source": 1},
            ],
            extensions_used=["KHR_materials_emissive_strength"] if hdr else None,
        )

    reg.write_gltf("emissive_and_mask/emissive_sign.gltf", _sign_gltf(hdr=False), "Emissive illuminated sign (LDR emissiveFactor=[1,1,1])")
    reg.write_gltf("emissive_and_mask/emissive_sign_hdr.gltf", _sign_gltf(hdr=True), "HDR emissive illuminated sign (KHR_materials_emissive_strength=3.0)")

    # --- 2. Alpha-Mask Cutout Fence (main lattice alphaCutoff=0.5 + exact 0.6 threshold strip) ---
    FW, FH = 512, 512
    # Start fully transparent (alpha=0, dark iron RGB so bilinear edge fringes stay dark, never white!)
    fence_img = ImageRGBA(FW, FH, fill=(38, 42, 48, 0))
    iron_dark = (42, 46, 54, 255)
    iron_hi = (72, 78, 88, 255)

    # Outer border frame (24px thick)
    fence_img.fill_rect(0, 0, FW, 24, iron_dark)
    fence_img.fill_rect(0, FH - 24, FW, FH, iron_dark)
    fence_img.fill_rect(0, 0, 24, FH, iron_dark)
    fence_img.fill_rect(FW - 24, 0, FW, FH, iron_dark)

    # Horizontal crossbars: top-mid rail (y=156..176), lower-mid rail (y=336..356)
    fence_img.fill_rect(0, 156, FW, 176, iron_dark)
    fence_img.fill_rect(0, 336, FW, 356, iron_dark)
    fence_img.fill_rect(24, 160, FW - 24, 164, iron_hi)
    fence_img.fill_rect(24, 340, FW - 24, 344, iron_hi)

    # Vertical pickets at x = 160..180 and x = 332..352 -> creates 3x2 HUGE clean open apertures
    # Top apertures:    x in [24..160], [180..332], [352..488], y in [24..156]   (~136x132 px clear!)
    # Middle apertures: x in [24..160], [180..332], [352..488], y in [176..336]  (~136x160 px clear!)
    # Bottom apertures: x in [24..160] (left), [180..332] (mid), [352..488] (right), y in [356..488]
    fence_img.fill_rect(160, 0, 180, FH, iron_dark)
    fence_img.fill_rect(332, 0, 352, FH, iron_dark)
    fence_img.fill_rect(164, 24, 168, FH - 24, iron_hi)
    fence_img.fill_rect(336, 24, 340, FH - 24, iron_hi)

    # Add crisp diagonal iron lattice bars inside the 3 TOP apertures ONLY, leaving the 3 MIDDLE
    # apertures completely wide open (136x160 px) for unobstructed pass-through probes!
    for ax0, ax1 in [(24, 160), (180, 332), (352, 488)]:
        aw = ax1 - ax0
        ah = 156 - 24
        for py in range(24, 156):
            t = (py - 24) / ah
            cx1 = int(ax0 + t * aw)
            cx2 = int(ax1 - t * aw)
            for dx in range(-5, 6):
                fence_img.set_px(cx1 + dx, py, iron_dark)
                fence_img.set_px(cx2 + dx, py, iron_dark)

    # Bottom-left aperture (x in [48..136], y in [380..464]): exact alpha=127 (< 0.5 -> DISCARD!)
    fence_img.fill_rect(48, 380, 136, 464, (224, 48, 48, 127))
    # Bottom-right aperture (x in [376..464], y in [380..464]): exact alpha=128 (> 0.5 -> KEEP!)
    fence_img.fill_rect(376, 380, 464, 464, (48, 212, 92, 128))
    # Bottom-center aperture (x in [180..332], y in [356..488]) stays wide open alpha=0!

    reg.write_png("emissive_and_mask/fence_rgba_srgb.png", fence_img, "srgb_rgb_linear_alpha", "Alpha-mask cutout lattice fence (alphaCutoff=0.5, open holes + 127/128 boundary patches)")

    # Second texture for exact alphaCutoff = 0.6 (exact 153/255 in 8-bit!)
    TW, TH = 512, 128
    thresh_img = ImageRGBA(TW, TH, fill=(0, 0, 0, 0))
    # Band 0: x in [0..170]   -> alpha = 152 (152/255 < 0.6 => DISCARD)
    # Band 1: x in [170..342] -> alpha = 153 (153/255 == 0.6 => KEEP per glTF alpha >= alphaCutoff)
    # Band 2: x in [342..512] -> alpha = 154 (154/255 > 0.6 => KEEP)
    thresh_img.fill_rect(0, 0, 170, TH, (230, 55, 55, 152))
    thresh_img.fill_rect(170, 0, 342, TH, (240, 195, 40, 153))
    thresh_img.fill_rect(342, 0, TW, TH, (45, 215, 110, 154))
    reg.write_png("emissive_and_mask/fence_exact_threshold_rgba_srgb.png", thresh_img, "srgb_rgb_linear_alpha", "Exact alphaCutoff=0.6 3-band strip: A=152 (<0.6 discard), A=153 (==0.6 keep), A=154 (>0.6 keep)")

    # Build cutout_fence.gltf (2 primitives in one mesh at z=0.0, x in [-1.0, +1.0], total y in [0.0, 2.0])
    # Primitive 0: main lattice fence  (y in [0.35, 2.00], alphaCutoff = 0.5)
    # Primitive 1: exact threshold strip (y in [0.00, 0.35], alphaCutoff = 0.6)
    fence_main_q = make_quad_xy(-1.0, 1.0, 0.35, 2.00, 0.0)
    fence_strip_q = make_quad_xy(-1.0, 1.0, 0.00, 0.35, 0.0)

    bb_fence = BinBuilder()
    prim_fence_main = bb_fence.add_primitive(
        positions=fence_main_q["positions"],
        normals=fence_main_q["normals"],
        tangents=fence_main_q["tangents"],
        uv0=fence_main_q["uv0"],
        indices=fence_main_q["indices"],
        material=0,
        prefix="cutout_main_lattice",
    )
    prim_fence_strip = bb_fence.add_primitive(
        positions=fence_strip_q["positions"],
        normals=fence_strip_q["normals"],
        tangents=fence_strip_q["tangents"],
        uv0=fence_strip_q["uv0"],
        indices=fence_strip_q["indices"],
        material=1,
        prefix="cutout_exact_threshold",
    )
    reg.write_bin("emissive_and_mask/cutout_fence.bin", bb_fence, "Cutout fence (main lattice + exact alphaCutoff=0.6 3-band strip)")
    reg.write_gltf(
        "emissive_and_mask/cutout_fence.gltf",
        make_gltf_base(
            bin_uri="cutout_fence.bin",
            bb=bb_fence,
            scene_name="cutout_fence",
            nodes=[{"name": "cutout_fence_root", "mesh": 0}],
            meshes=[{"name": "cutout_fence_mesh", "primitives": [prim_fence_main, prim_fence_strip]}],
            materials=[
                {
                    "name": "cutout_main_lattice_mat",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 0.4,
                        "roughnessFactor": 0.55,
                    },
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.5,
                    "doubleSided": True,
                },
                {
                    "name": "cutout_exact_threshold",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 1, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.8,
                    },
                    "alphaMode": "MASK",
                    "alphaCutoff": 0.6,
                    "doubleSided": True,
                },
            ],
            samplers=[
                {
                    "name": "fence_clamp_nearest",
                    "magFilter": FILTER_NEAREST,
                    "minFilter": FILTER_NEAREST,
                    "wrapS": WRAP_CLAMP_TO_EDGE,
                    "wrapT": WRAP_CLAMP_TO_EDGE,
                }
            ],
            images=[
                {"uri": "fence_rgba_srgb.png", "mimeType": "image/png"},
                {"uri": "fence_exact_threshold_rgba_srgb.png", "mimeType": "image/png"},
            ],
            textures=[
                {"sampler": 0, "source": 0},
                {"sampler": 0, "source": 1},
            ],
        ),
        "Alpha-mask cutout fence (alphaCutoff=0.5 lattice + exact alphaCutoff=0.6 152/153/154 strip)",
    )

    # --- 3. Cutout Backdrop (matte colored checkerboard at z = -1.0 behind cutout_fence) ---
    BW, BH = 512, 512
    backdrop_img = ImageRGBA(BW, BH)
    cb_blue = (45, 105, 185, 255)
    cb_cream = (235, 220, 175, 255)
    cell = 64  # 8x8 checkerboard
    for row in range(8):
        for col in range(8):
            color = cb_blue if ((row + col) % 2 == 0) else cb_cream
            backdrop_img.fill_rect(col * cell, row * cell, (col + 1) * cell, (row + 1) * cell, color)
    reg.write_png("emissive_and_mask/backdrop_checker_srgb.png", backdrop_img, "srgb", "Matte 8x8 colored checkerboard backdrop behind cutout_fence.gltf")

    bd_x0, bd_x1 = -1.3, 1.3
    bd_y0, bd_y1 = 0.0, 2.4
    bd_z = -1.0
    backdrop_q = make_quad_xy(bd_x0, bd_x1, bd_y0, bd_y1, bd_z)
    bb_bd = BinBuilder()
    prim_bd = bb_bd.add_primitive(
        positions=backdrop_q["positions"],
        normals=backdrop_q["normals"],
        tangents=backdrop_q["tangents"],
        uv0=backdrop_q["uv0"],
        indices=backdrop_q["indices"],
        material=0,
        prefix="cutout_backdrop",
    )
    reg.write_bin("emissive_and_mask/cutout_backdrop.bin", bb_bd, "Matte checkerboard backdrop quad at z=-1.0")
    reg.write_gltf(
        "emissive_and_mask/cutout_backdrop.gltf",
        make_gltf_base(
            bin_uri="cutout_backdrop.bin",
            bb=bb_bd,
            scene_name="cutout_backdrop",
            nodes=[{"name": "cutout_backdrop_root", "mesh": 0}],
            meshes=[{"name": "cutout_backdrop_mesh", "primitives": [prim_bd]}],
            materials=[
                {
                    "name": "cutout_backdrop_matte",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.9,
                    },
                    "alphaMode": "OPAQUE",
                    "doubleSided": False,
                }
            ],
            samplers=[
                {
                    "name": "backdrop_clamp_nearest",
                    "magFilter": FILTER_NEAREST,
                    "minFilter": FILTER_NEAREST,
                    "wrapS": WRAP_CLAMP_TO_EDGE,
                    "wrapT": WRAP_CLAMP_TO_EDGE,
                }
            ],
            images=[{"uri": "backdrop_checker_srgb.png", "mimeType": "image/png"}],
            textures=[{"sampler": 0, "source": 0}],
        ),
        "Matte checkerboard backdrop placed at z=-1.0 behind cutout_fence.gltf",
    )

    def _backdrop_hit_at_xy(wx: float, wy: float) -> dict[str, Any]:
        bu = (wx - bd_x0) / (bd_x1 - bd_x0)
        bv = 1.0 - (wy - bd_y0) / (bd_y1 - bd_y0)
        bpx = min(BW - 1, max(0, int(math.floor(bu * BW))))
        bpy = min(BH - 1, max(0, int(math.floor(bv * BH))))
        rgba = backdrop_img.get_px(bpx, bpy)
        return {
            "world_xyz": [round6(wx), round6(wy), bd_z],
            "backdrop_uv": [round6(bu), round6(bv)],
            "backdrop_texel_xy": [bpx, bpy],
            "backdrop_srgb_u8": rgba,
            "backdrop_linear_rgb": [round6(srgb_u8_to_linear(c)) for c in rgba[:3]],
        }

    # Fence probe coordinates (main lattice y in [0.35, 2.00], x in [-1, 1])
    main_probes = []
    for label, px, py, expected_action in [
        ("solid_vertical_picket", 170, 256, "keep"),
        ("open_hole_center", 256, 256, "discard_passthrough"),
        ("open_hole_left", 92, 256, "discard_passthrough"),
        ("open_hole_right", 420, 256, "discard_passthrough"),
        ("boundary_alpha_127_below_0_5", 92, 422, "discard_passthrough"),
        ("boundary_alpha_128_above_0_5", 420, 422, "keep"),
    ]:
        u = (px + 0.5) / FW
        v = (py + 0.5) / FH
        wx = -1.0 + 2.0 * u
        wy = 2.00 - (2.00 - 0.35) * v
        rgba = fence_img.get_px(px, py)
        entry: dict[str, Any] = {
            "label": label,
            "texel_xy": [px, py],
            "uv": [round6(u), round6(v)],
            "fence_world_xyz": [round6(wx), round6(wy), 0.0],
            "raw_u8": rgba,
            "alpha_linear": round6(rgba[3] / 255.0),
            "alpha_cutoff": 0.5,
            "expected": expected_action,
        }
        if expected_action == "discard_passthrough":
            entry["passthrough_backdrop_hit"] = _backdrop_hit_at_xy(wx, wy)
        main_probes.append(entry)

    # Exact threshold strip probes (y in [0.00, 0.35], x in [-1, 1], alphaCutoff = 0.6 == 153/255 exact)
    exact_probes = []
    for label, px, py, relation, expected_action in [
        ("band_below_cutoff_152", 85, 64, "<", "discard_passthrough"),
        ("band_equal_cutoff_153", 256, 64, "==", "keep"),
        ("band_above_cutoff_154", 427, 64, ">", "keep"),
    ]:
        u = (px + 0.5) / TW
        v = (py + 0.5) / TH
        wx = -1.0 + 2.0 * u
        wy = 0.35 - 0.35 * v
        rgba = thresh_img.get_px(px, py)
        entry = {
            "label": label,
            "texel_xy": [px, py],
            "uv": [round6(u), round6(v)],
            "fence_world_xyz": [round6(wx), round6(wy), 0.0],
            "raw_u8": rgba,
            "alpha_u8": rgba[3],
            "alpha_linear": round6(rgba[3] / 255.0),
            "alpha_cutoff": 0.6,
            "alpha_cutoff_exact_u8": 153,
            "relation_to_cutoff": relation,
            "expected": expected_action,
        }
        if expected_action == "discard_passthrough":
            entry["passthrough_backdrop_hit"] = _backdrop_hit_at_xy(wx, wy)
        exact_probes.append(entry)

    return {
        "emissive_sign": {
            "ldr_gltf": "emissive_and_mask/emissive_sign.gltf",
            "hdr_gltf": "emissive_and_mask/emissive_sign_hdr.gltf",
            "shared_bin": "emissive_and_mask/emissive_sign.bin",
            "shared_bin_sha256": sign_bin_sha,
            "hdr_extension": "KHR_materials_emissive_strength",
            "hdr_emissive_strength": hdr_strength,
            "calibrated_blocks": emissive_blocks_ref,
        },
        "cutout_fence": {
            "gltf": "emissive_and_mask/cutout_fence.gltf",
            "backdrop_gltf": "emissive_and_mask/cutout_backdrop.gltf",
            "fence_z": 0.0,
            "backdrop_z": bd_z,
            "gltf_mask_rule": "discard if alpha < alphaCutoff; keep (opaque) if alpha >= alphaCutoff",
            "exact_153_over_255_f32_equal_0_6": (
                struct.pack("<f", 153.0 / 255.0) == struct.pack("<f", 0.6)
            ),
            "main_lattice_probes": main_probes,
            "exact_threshold_0_6_probes": exact_probes,
        },
    }


# ---------------------------------------------------------------------------
# Suite D: Negative / Error Fixtures (otherwise strictly valid glTF 2.0)
# ---------------------------------------------------------------------------


def generate_invalid_fixtures_suite(reg: AssetRegistry) -> list[dict[str, Any]]:
    # Valid 64x64 helper textures so PNG decoding never fails before the targeted material check
    valid_srgb = ImageRGBA(64, 64, fill=(140, 160, 180, 255))
    valid_linear = ImageRGBA(64, 64, fill=(255, 128, 0, 255))
    valid_rgba_blend = ImageRGBA(64, 64, fill=(100, 180, 220, 128))
    reg.write_png("invalid/invalid_valid_srgb.png", valid_srgb, "srgb", "Valid sRGB baseColor PNG used by negative fixtures")
    reg.write_png("invalid/invalid_valid_linear.png", valid_linear, "linear", "Valid linear ORM PNG used by negative fixtures")
    reg.write_png("invalid/invalid_valid_rgba_srgb.png", valid_rgba_blend, "srgb_rgb_linear_alpha", "Valid semi-transparent RGBA PNG used by unsupported_alpha_blend fixture")

    q = make_quad_xy(-0.5, 0.5, 0.0, 1.0, 0.0)

    # Shared .bin WITH TEXCOORD_0 + TANGENT (for unknown_material_extension, missing_uv1, unsupported_alpha_blend)
    bb_uv0 = BinBuilder()
    prim_uv0 = bb_uv0.add_primitive(
        positions=q["positions"],
        normals=q["normals"],
        tangents=q["tangents"],
        uv0=q["uv0"],
        indices=q["indices"],
        material=0,
        prefix="invalid_quad_uv0",
    )
    reg.write_bin("invalid/invalid_quad_uv0.bin", bb_uv0, "Valid quad geometry with POSITION, NORMAL, TANGENT, TEXCOORD_0 (no TEXCOORD_1)")

    # Separate .bin WITHOUT TEXCOORD_0 (for missing_uv0)
    bb_nouv = BinBuilder()
    prim_nouv = bb_nouv.add_primitive(
        positions=q["positions"],
        normals=q["normals"],
        tangents=None,
        uv0=None,
        indices=q["indices"],
        material=0,
        prefix="invalid_quad_no_uv",
    )
    reg.write_bin("invalid/invalid_quad_no_uv.bin", bb_nouv, "Valid quad geometry with POSITION and NORMAL only (omits TEXCOORD_0)")

    default_sampler = [
        {
            "name": "valid_sampler",
            "magFilter": FILTER_LINEAR,
            "minFilter": FILTER_LINEAR,
            "wrapS": WRAP_REPEAT,
            "wrapT": WRAP_REPEAT,
        }
    ]

    # 1. unknown_material_extension.gltf
    reg.write_gltf(
        "invalid/unknown_material_extension.gltf",
        make_gltf_base(
            bin_uri="invalid_quad_uv0.bin",
            bb=bb_uv0,
            scene_name="invalid_unknown_material_extension",
            nodes=[{"name": "quad_node", "mesh": 0}],
            meshes=[{"name": "quad_mesh", "primitives": [prim_uv0]}],
            materials=[
                {
                    "name": "mat_with_unknown_extension",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.5,
                    },
                    "alphaMode": "OPAQUE",
                    "extensions": {
                        "VECTIS_unsupported_pbr_ext": {
                            "mode": "unsupported_test",
                            "strength": 1.0,
                        }
                    },
                }
            ],
            samplers=default_sampler,
            images=[{"uri": "invalid_valid_srgb.png", "mimeType": "image/png"}],
            textures=[{"sampler": 0, "source": 0}],
            extensions_used=["VECTIS_unsupported_pbr_ext"],
        ),
        "Negative fixture: unknown material extension VECTIS_unsupported_pbr_ext",
    )

    # 2. missing_uv1.gltf
    reg.write_gltf(
        "invalid/missing_uv1.gltf",
        make_gltf_base(
            bin_uri="invalid_quad_uv0.bin",
            bb=bb_uv0,
            scene_name="invalid_missing_uv1",
            nodes=[{"name": "quad_node", "mesh": 0}],
            meshes=[{"name": "quad_mesh", "primitives": [prim_uv0]}],
            materials=[
                {
                    "name": "mat_requires_missing_uv1",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 1.0,
                        "roughnessFactor": 1.0,
                        "metallicRoughnessTexture": {"index": 1, "texCoord": 1},
                    },
                    "alphaMode": "OPAQUE",
                }
            ],
            samplers=default_sampler,
            images=[
                {"uri": "invalid_valid_srgb.png", "mimeType": "image/png"},
                {"uri": "invalid_valid_linear.png", "mimeType": "image/png"},
            ],
            textures=[
                {"sampler": 0, "source": 0},
                {"sampler": 0, "source": 1},
            ],
        ),
        "Negative fixture: metallicRoughnessTexture requests texCoord=1 on primitive lacking TEXCOORD_1",
    )

    # 3. missing_uv0.gltf
    reg.write_gltf(
        "invalid/missing_uv0.gltf",
        make_gltf_base(
            bin_uri="invalid_quad_no_uv.bin",
            bb=bb_nouv,
            scene_name="invalid_missing_uv0",
            nodes=[{"name": "quad_node", "mesh": 0}],
            meshes=[{"name": "quad_mesh", "primitives": [prim_nouv]}],
            materials=[
                {
                    "name": "mat_requires_missing_uv0",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 1.0],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.5,
                    },
                    "alphaMode": "OPAQUE",
                }
            ],
            samplers=default_sampler,
            images=[{"uri": "invalid_valid_srgb.png", "mimeType": "image/png"}],
            textures=[{"sampler": 0, "source": 0}],
        ),
        "Negative fixture: baseColorTexture requests texCoord=0 on primitive omitting TEXCOORD_0",
    )

    # 4. unsupported_alpha_blend.gltf
    reg.write_gltf(
        "invalid/unsupported_alpha_blend.gltf",
        make_gltf_base(
            bin_uri="invalid_quad_uv0.bin",
            bb=bb_uv0,
            scene_name="invalid_unsupported_alpha_blend",
            nodes=[{"name": "quad_node", "mesh": 0}],
            meshes=[{"name": "quad_mesh", "primitives": [prim_uv0]}],
            materials=[
                {
                    "name": "mat_unsupported_blend",
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 1.0, 1.0, 0.75],
                        "baseColorTexture": {"index": 0, "texCoord": 0},
                        "metallicFactor": 0.0,
                        "roughnessFactor": 0.5,
                    },
                    "alphaMode": "BLEND",
                }
            ],
            samplers=default_sampler,
            images=[{"uri": "invalid_valid_rgba_srgb.png", "mimeType": "image/png"}],
            textures=[{"sampler": 0, "source": 0}],
        ),
        "Negative fixture: unsupported alphaMode=BLEND",
    )

    return [
        {
            "file": "invalid/unknown_material_extension.gltf",
            "expected_error_category": "unknown_material_extension",
            "json_fields": ["extensionsUsed", "materials[0].extensions.VECTIS_unsupported_pbr_ext"],
            "description": "Valid glTF 2.0 geometry/texture except unknown material extension VECTIS_unsupported_pbr_ext.",
        },
        {
            "file": "invalid/missing_uv1.gltf",
            "expected_error_category": "missing_uv_set",
            "json_fields": [
                "meshes[0].primitives[0].attributes",
                "materials[0].pbrMetallicRoughness.metallicRoughnessTexture.texCoord",
            ],
            "description": "Primitive provides only TEXCOORD_0 while metallicRoughnessTexture requires texCoord=1 (TEXCOORD_1).",
        },
        {
            "file": "invalid/missing_uv0.gltf",
            "expected_error_category": "missing_uv_set",
            "json_fields": [
                "meshes[0].primitives[0].attributes",
                "materials[0].pbrMetallicRoughness.baseColorTexture.texCoord",
            ],
            "description": "Primitive omits TEXCOORD_0 while baseColorTexture requires texCoord=0 (TEXCOORD_0).",
        },
        {
            "file": "invalid/unsupported_alpha_blend.gltf",
            "expected_error_category": "unsupported_alpha_mode",
            "json_fields": ["materials[0].alphaMode"],
            "description": "Valid glTF 2.0 geometry and RGBA texture using unsupported alphaMode='BLEND'.",
        },
    ]


# ---------------------------------------------------------------------------
# README.md writer
# ---------------------------------------------------------------------------


def build_readme() -> str:
    return """# Vectis V0.4 · M21 glTF 2.0 材质链路测试资产集

本目录包含面向 [V0.4 开发计划](../../V0.4开发计划.md)（M21 / M23）的数学精确、确定性生成的 glTF 2.0 材质单元测试与负向错误样例集，与真实场景资产（Amazon Lumberyard Bistro）及 Khronos 官方一致性样例形成互补。

## 目录结构

| 子目录 | 目标与覆盖项 | 核心文件 |
| --- | --- | --- |
| `brick_wall/` | 镜像 UV 砖墙：显式切线手性（左 `w=+1` / 右 `w=-1`）、无切线 UV 推导、平坦法线 `[128,128,255]` 还原、仅改贴图复用 `.bin` 几何、退化 UV / 非均匀缩放 `[2.0, 0.5, 1.0]` / 负尺度 `[-1.0, 1.0, 1.0]` | `brick_wall_mirrored_tangent.gltf`, `brick_wall_mirrored_no_tangent.gltf`, `brick_wall_flat_normal.gltf`, `brick_wall_retextured.gltf`, `brick_wall_edge_cases.gltf` |
| `channel_spheres/` | 分通道材质球与 UV/采样器矩阵：4×4 正交打包 ORM（含非 1.0 `strength`/`roughnessFactor`/`metallicFactor`）、分离 AO(R)+MR(G,B) 哨兵隔离、5 联面片独立采样器（`REPEAT+NEAREST`、`CLAMP_TO_EDGE+NEAREST`、`MIRRORED_REPEAT+LINEAR`、`REPEAT+LINEAR_MIPMAP_LINEAR`）及 `TEXCOORD_0`/`TEXCOORD_1` 互换 | `orm_channels_quad.gltf`, `orm_channels_sphere.gltf`, `separate_channels_sphere.gltf`, `uv_sampler_matrix.gltf` |
| `emissive_and_mask/` | 自发光标牌（LDR 与 `KHR_materials_emissive_strength: 3.0` HDR 标定色块）、`MASK` 镂空栅栏（主格栅 `alphaCutoff: 0.5` + `127/128` 边界块；第二子网格 `cutout_exact_threshold` 使用精确 `alphaCutoff: 0.6 == 153/255` 的 `152 / 153 / 154` 三段条带）及后方 `z = -1.0` 哑光棋盘格背景板 | `emissive_sign.gltf`, `emissive_sign_hdr.gltf`, `cutout_fence.gltf`, `cutout_backdrop.gltf` |
| `invalid/` | 负向错误夹具（除目标错误外其余全部符合 glTF 2.0 规范，用于验证导入器精准报出文件与 JSON 字段） | `unknown_material_extension.gltf`, `missing_uv1.gltf`, `missing_uv0.gltf`, `unsupported_alpha_blend.gltf` |

## 坐标、切线与色彩约定

- **几何与格式**：本地 `.gltf`（`asset.version == "2.0"`）+ 外部相对路径 `.bin` + 外部相对路径 RGBA8 `.png`；右手系 Y 向上、单位米、CCW 正面绕序、4 字节对齐 `bufferViews`、精确 IEEE-754 `float32` `min`/`max`。
- **切线空间与法线贴图**：UV 原点 `(0, 0)` 在纹理左上角；`T = tangent.xyz` 沿 `+∂P/∂u`；`B = cross(N, T) * tangent.w` 沿 `-∂P/∂v`（图像向上）；法线贴图遵循 glTF 2.0 / OpenGL `+X` 右、`+Y` 上、`+Z` 朝外约定。镜像砖墙左半（`x ∈ [-1, 0]`）为 `T = [+1, 0, 0, +1]`，右半（`x ∈ [0, +1]`）为 `T = [-1, 0, 0, -1]`，两侧重构副切线均为 `(0, +1, 0)`。
- **色彩空间**：`baseColorTexture` 与 `emissiveTexture` RGB 为 sRGB（`baseColorTexture` Alpha 保持线性）；`normalTexture`、`occlusionTexture`、`metallicRoughnessTexture` 全部为线性。
- **增量几何复用**：`brick_wall_retextured.gltf`、`brick_wall_flat_normal.gltf` 与 `brick_wall_mirrored_tangent.gltf` 引用**完全相同的** `brick_wall_mirrored_tangent.bin`，仅替换贴图 URI，用于验证 M21“只改贴图时复用未变几何”。
- **精确 Alpha 阈值设计**：在 8 位无符号通道中 `153 / 255 == 0.6`（IEEE-754 `float32(153/255) == float32(0.6)` 逐位一致）。`cutout_exact_threshold` 子网格设置 `alphaCutoff: 0.6`，三段条带分别写入 `152`（`< 0.6` 剔除穿透到 `cutout_backdrop.gltf`）、`153`（`== 0.6` 按 glTF 2.0 `alpha >= alphaCutoff` 保留）、`154`（`> 0.6` 保留）。

## 基准数据与确定性重生成

- 全部探针 UV、原始 8 位纹素、解码线性值、采样器包裹/过滤参考读数、切线手性、非均匀/负尺度期望法线、Alpha 阈值穿透命中点、负向夹具期望字段及所有生成文件的 SHA-256 均记录在 [`reference_values.json`](./reference_values.json)。
- 重生成命令（仅依赖 Python 标准库，无第三方依赖）：

```powershell
python -B tools/gen_v04_material_assets.py
```

连续执行两次上述命令生成的所有文件保持字节级完全一致。
"""


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    reg = AssetRegistry(OUT_ROOT)

    brick_ref = generate_brick_wall_suite(reg)
    channel_ref = generate_channel_spheres_suite(reg)
    emissive_mask_ref = generate_emissive_and_mask_suite(reg)
    invalid_ref = generate_invalid_fixtures_suite(reg)

    readme_text = build_readme()
    reg.write_text("README.md", readme_text, kind="markdown", role="M21 asset suite specification and regeneration guide")

    # Sort files deterministically before writing reference_values.json
    ref_doc: dict[str, Any] = {
        "schema_version": 1,
        "generator": GENERATOR_NAME,
        "conventions": {
            "gltf_version": "2.0",
            "up_axis": "+Y",
            "units": "meters",
            "front_face_winding": "CCW",
            "uv_origin": "top-left (0,0)",
            "tangent_bitangent_formula": "B = cross(N, T.xyz) * T.w",
            "normal_map_convention": "OpenGL (+X right, +Y up, +Z out)",
            "srgb_eotf": "IEC 61966-2-1 (c <= 0.04045 ? c/12.92 : ((c+0.055)/1.055)^2.4)",
            "alpha_mask_rule": "keep if alpha >= alphaCutoff else discard",
        },
        "brick_wall": brick_ref,
        "channel_spheres": channel_ref,
        "emissive_and_mask": emissive_mask_ref,
        "invalid_fixtures": invalid_ref,
        "files": dict(sorted(reg.files.items())),
    }

    ref_path = OUT_ROOT / "reference_values.json"
    ref_text = json.dumps(ref_doc, indent=2, ensure_ascii=False) + "\n"
    ref_path.write_bytes(ref_text.encode("utf-8"))

    print(f"Generated {len(reg.files)} asset files + reference_values.json under {OUT_ROOT}")


if __name__ == "__main__":
    main()
