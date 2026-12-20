"""Vectis V0.4 independent quality-gate & hardware verification suite (M20–M23).

100% Python stdlib — zero third-party dependencies, independent float64 CPU
reference formulas (never copies renderer outputs as baselines).

Usage:
  # Phase A / offline CPU reference math + fixture integrity self-test:
  python -W error -B tools/verify_v04.py --self-test

  # Full V0.4 live gate on RTX 5080 (+ WARP spot check + V0.2 regression):
  python -B tools/verify_v04.py --out out/v04-verification/run1 --part all

  # Individual milestone gates:
  python -B tools/verify_v04.py --out out/v04-verification/m20 --part m20
  python -B tools/verify_v04.py --out out/v04-verification/m21 --part m21
  python -B tools/verify_v04.py --out out/v04-verification/m22 --part m22
  python -B tools/verify_v04.py --out out/v04-verification/m23 --part m23
  python -B tools/verify_v04.py --out out/v04-verification/warp --part warp
  python -B tools/verify_v04.py --out out/v04-verification/reg --part regression
"""
from __future__ import annotations

import argparse
import array
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import struct
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from typing import Any, Callable, Iterable, Sequence

from verify_workspace import ROOT, source_digest

# ---------------------------------------------------------------------------
# Paths & Configurable CLI Flags (aligned in Phase B with v04-pipeline/renderer)
# ---------------------------------------------------------------------------

EXE = ROOT / "target/release/vectis.exe"
MCP_EXE = ROOT / "target/release/vectis-mcp.exe"
WORKER_EXE = ROOT / "target/release/vectis-worker.exe"

CAL_DIR = ROOT / "artifacts/v04/assets/calibration"
MAT_DIR = ROOT / "artifacts/v04/assets/materials"
PROPS_DIR = ROOT / "artifacts/v04/assets/street_props"
BISTRO_DIR = ROOT / "artifacts/bistro"
BISTRO_EXAMPLE_DIR = ROOT / "examples/bistro_lookdev"

CAL_REF_JSON = CAL_DIR / "reference_values.json"
MAT_REF_JSON = MAT_DIR / "reference_values.json"
FAULT_SPEC_JSON = PROPS_DIR / "fault_spec.json"
PROPS_LAYOUT_JSON = PROPS_DIR / "dimensions_and_layout.json"

# Central CLI flag mapping for V0.4 features (updated in Phase B if names differ).
CLI_FLAGS: dict[str, Any] = {
    "shading_mode_flag": "--shading-mode",
    "shading_mode_pure_texture": "pure_texture",
    "shading_mode_pbr": "pbr",
    "fxaa_flag": "--fxaa",
    "gpu_budget_flag": "--gpu-budget",
    "bistro_gpu_budget_bytes": 4 << 30,  # 4 GiB for 2.83M-tri / 405-tex Bistro
    "hdri_flag": "--hdri",
    "default_hdri": str(ROOT / "artifacts/bistro/source/Bistro_v5_2/san_giuseppe_bridge_4k.hdr"),
    "m20_channels": "rgb,entity_id,albedo,normal,depth,hdr,direct,ambient,reflection,emissive,ao",
    "m21_channels": "rgb,entity_id,albedo,normal,depth,hdr,direct,ambient,reflection,emissive,ao",
    "m22_channels": "rgb,entity_id,albedo,normal,depth,wireframe_bounds,hdr",
    "bench_track_flag": "--track",
}

# M20 acceptance thresholds (from artifacts/v04/V0.4开发计划.md)
M20_EXPOSURES = (0.5, 1.0, 2.0)
M20_HDR_REL_TOL = 0.005
M20_HDR_ABS_NEAR_BLACK_TOL = 0.0001
M20_DISPLAY_U8_MAX_DELTA = 1
M20_HDR_INVARIANCE_ABS_TOL = 1e-5

# glTF 2.0 sampler constants
GLTF_NEAREST = 9728
GLTF_LINEAR = 9729
GLTF_REPEAT = 10497
GLTF_CLAMP_TO_EDGE = 33071
GLTF_MIRRORED_REPEAT = 33648


# ---------------------------------------------------------------------------
# Core Helpers
# ---------------------------------------------------------------------------

def require(condition: Any, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def round_half_up_u8(v: float) -> int:
    return int(math.floor(clamp(v, 0.0, 1.0) * 255.0 + 0.5))


# ---------------------------------------------------------------------------
# Independent Float64 CPU Reference Math (IEC 61966-2-1 + Narkowicz ACES)
# ---------------------------------------------------------------------------

def srgb_to_linear_f64(c: float) -> float:
    """IEC 61966-2-1 sRGB EOTF (sRGB [0,1] -> scene linear [0,1])."""
    if c <= 0.0:
        return 0.0
    if c >= 1.0:
        return 1.0
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def srgb_u8_to_linear_f64(u: int) -> float:
    return srgb_to_linear_f64(u / 255.0)


def linear_to_srgb_f64(c: float) -> float:
    """IEC 61966-2-1 sRGB OETF (linear [0,1] -> display sRGB [0,1])."""
    c = clamp(c, 0.0, 1.0)
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def linear_to_srgb_u8(c: float) -> int:
    return round_half_up_u8(linear_to_srgb_f64(c))


def aces_narkowicz_f64(c: float) -> float:
    """Narkowicz ACES filmic tonemapper matching shaders/city.hlsl::tone."""
    x = max(c, 0.0)
    num = x * (2.51 * x + 0.03)
    den = x * (2.43 * x + 0.59) + 0.14
    return clamp(num / den, 0.0, 1.0)


def hdr_to_display_srgb_f64(
    hdr_rgb: Sequence[float], exposure: float = 1.0
) -> tuple[float, float, float]:
    return (
        linear_to_srgb_f64(aces_narkowicz_f64(max(hdr_rgb[0] * exposure, 0.0))),
        linear_to_srgb_f64(aces_narkowicz_f64(max(hdr_rgb[1] * exposure, 0.0))),
        linear_to_srgb_f64(aces_narkowicz_f64(max(hdr_rgb[2] * exposure, 0.0))),
    )


def hdr_to_display_srgb_u8(
    hdr_rgb: Sequence[float], exposure: float = 1.0
) -> tuple[int, int, int]:
    s = hdr_to_display_srgb_f64(hdr_rgb, exposure)
    return (round_half_up_u8(s[0]), round_half_up_u8(s[1]), round_half_up_u8(s[2]))


# ---------------------------------------------------------------------------
# Independent Vector, Normal-Map, Sampler & Vectis Camera Projection Math
# ---------------------------------------------------------------------------

def vec3_sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vec3_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vec3_cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def vec3_len(v: Sequence[float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def vec3_norm(v: Sequence[float]) -> tuple[float, float, float]:
    ln = vec3_len(v)
    require(ln > 0.0 and math.isfinite(ln), f"cannot normalize degenerate vector {v}")
    return (v[0] / ln, v[1] / ln, v[2] / ln)


def decode_normal_u8(rgb_u8: Sequence[int]) -> tuple[float, float, float]:
    """Decode RGBA8 linear tangent-space normal map [0..255] -> unit tangent vector."""
    nx = (rgb_u8[0] / 255.0) * 2.0 - 1.0
    ny = (rgb_u8[1] / 255.0) * 2.0 - 1.0
    nz = (rgb_u8[2] / 255.0) * 2.0 - 1.0
    return vec3_norm((nx, ny, nz))


def reconstruct_world_normal(
    n_ts: Sequence[float],
    geom_normal: Sequence[float],
    tangent_xyzw: Sequence[float],
    normal_scale: float = 1.0,
) -> tuple[float, float, float]:
    """glTF 2.0 OpenGL TBN reconstruction: B = cross(N, T.xyz) * T.w."""
    n = vec3_norm(geom_normal)
    t = vec3_norm(tangent_xyzw[:3])
    w = tangent_xyzw[3]
    b = vec3_cross(n, t)
    b = (b[0] * w, b[1] * w, b[2] * w)
    sx = n_ts[0] * normal_scale
    sy = n_ts[1] * normal_scale
    sz = n_ts[2]
    return vec3_norm((
        sx * t[0] + sy * b[0] + sz * n[0],
        sx * t[1] + sy * b[1] + sz * n[1],
        sx * t[2] + sy * b[2] + sz * n[2],
    ))


def project_world_to_pixel(
    world_xyz: Sequence[float],
    eye: Sequence[float],
    target: Sequence[float],
    fov_y_deg: float,
    width: int,
    height: int,
    up: Sequence[float] = (0.0, 1.0, 0.0),
    near: float = 0.25,
    far: float = 8192.0,
) -> tuple[float, float, float, bool]:
    """Independent perspective projection matching crates/vectis-math/src/camera.rs.

    Returns (px_x, px_y, forward_depth_m, in_frame) where top-left is (0, 0).
    """
    fwd = vec3_norm(vec3_sub(target, eye))
    up_hint = (0.0, 0.0, -1.0) if abs(fwd[1]) > 0.9999 else tuple(up)
    right = vec3_norm(vec3_cross(fwd, up_hint))
    cam_up = vec3_norm(vec3_cross(right, fwd))

    rel = vec3_sub(world_xyz, eye)
    depth = vec3_dot(rel, fwd)
    if depth <= 0.0:
        return (math.nan, math.nan, depth, False)

    aspect = width / float(height)
    sy = 1.0 / math.tan(math.radians(0.5 * fov_y_deg))
    sx = sy / aspect
    ndc_x = (vec3_dot(rel, right) * sx) / depth
    ndc_y = (vec3_dot(rel, cam_up) * sy) / depth
    px_x = (0.5 + 0.5 * ndc_x) * width
    px_y = (0.5 - 0.5 * ndc_y) * height
    in_frame = (
        near <= depth <= far
        and 0.0 <= px_x < float(width)
        and 0.0 <= px_y < float(height)
    )
    return (px_x, px_y, depth, in_frame)


def wrap_texcoord(u: float, wrap_mode: int) -> float:
    """glTF 2.0 / D3D12 texture addressing wrap mode."""
    if wrap_mode == GLTF_CLAMP_TO_EDGE:
        return clamp(u, 0.0, 1.0)
    if wrap_mode == GLTF_REPEAT:
        return u - math.floor(u)
    if wrap_mode == GLTF_MIRRORED_REPEAT:
        period = math.floor(u)
        frac = u - period
        return (1.0 - frac) if (int(period) & 1) else frac
    raise ValueError(f"unsupported wrap mode {wrap_mode}")


def wrap_texel_index(idx: int, size: int, wrap_mode: int) -> int:
    if wrap_mode == GLTF_CLAMP_TO_EDGE:
        return max(0, min(size - 1, idx))
    if wrap_mode == GLTF_REPEAT:
        return idx % size
    if wrap_mode == GLTF_MIRRORED_REPEAT:
        period = idx // size
        rem = idx % size
        return (size - 1 - rem) if (period & 1) else rem
    raise ValueError(f"unsupported wrap mode {wrap_mode}")


def sample_texture_cpu(
    rgba8: bytes | bytearray,
    width: int,
    height: int,
    u: float,
    v: float,
    wrap_s: int,
    wrap_t: int,
    mag_filter: int,
    is_srgb: bool,
) -> tuple[float, float, float, float]:
    """Independent CPU reference sampler (NEAREST or LINEAR bilinear in decoded linear)."""
    def fetch_linear(tx: int, ty: int) -> tuple[float, float, float, float]:
        off = (ty * width + tx) * 4
        r, g, b, a = rgba8[off], rgba8[off + 1], rgba8[off + 2], rgba8[off + 3]
        if is_srgb:
            return (
                srgb_u8_to_linear_f64(r),
                srgb_u8_to_linear_f64(g),
                srgb_u8_to_linear_f64(b),
                a / 255.0,
            )
        return (r / 255.0, g / 255.0, b / 255.0, a / 255.0)

    wu = wrap_texcoord(u, wrap_s)
    wv = wrap_texcoord(v, wrap_t)
    if mag_filter == GLTF_NEAREST:
        tx = min(width - 1, max(0, int(math.floor(wu * width))))
        ty = min(height - 1, max(0, int(math.floor(wv * height))))
        return fetch_linear(tx, ty)

    if mag_filter == GLTF_LINEAR:
        fx = wu * width - 0.5
        fy = wv * height - 0.5
        x0 = math.floor(fx)
        y0 = math.floor(fy)
        ax = fx - x0
        ay = fy - y0
        ix0 = wrap_texel_index(x0, width, wrap_s)
        ix1 = wrap_texel_index(x0 + 1, width, wrap_s)
        iy0 = wrap_texel_index(y0, height, wrap_t)
        iy1 = wrap_texel_index(y0 + 1, height, wrap_t)
        c00 = fetch_linear(ix0, iy0)
        c10 = fetch_linear(ix1, iy0)
        c01 = fetch_linear(ix0, iy1)
        c11 = fetch_linear(ix1, iy1)
        w00 = (1.0 - ax) * (1.0 - ay)
        w10 = ax * (1.0 - ay)
        w01 = (1.0 - ax) * ay
        w11 = ax * ay
        return tuple(
            c00[i] * w00 + c10[i] * w10 + c01[i] * w01 + c11[i] * w11
            for i in range(4)
        )  # type: ignore[return-value]

    raise ValueError(f"unsupported filter {mag_filter}")


# ---------------------------------------------------------------------------
# Pure-Stdlib PNG Reader & Writer + Vectis Raw Channel Readers
# ---------------------------------------------------------------------------

def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png_rgba8(path: Path) -> tuple[int, int, bytearray]:
    """Pure-stdlib PNG decoder supporting color types 0, 2, 3, 4, 6 (8-bit, non-interlaced)."""
    data = path.read_bytes()
    require(len(data) >= 33 and data[:8] == b"\x89PNG\r\n\x1a\n", f"invalid PNG signature: {path}")
    pos = 8
    width = height = bit_depth = color_type = interlace = -1
    palette: bytes | None = None
    trns: bytes | None = None
    idat_parts: list[bytes] = []
    saw_iend = False

    while pos < len(data):
        require(pos + 12 <= len(data), f"truncated PNG chunk in {path}")
        length = struct.unpack_from(">I", data, pos)[0]
        ctype = data[pos + 4 : pos + 8]
        payload_start = pos + 8
        payload_end = payload_start + length
        require(payload_end + 4 <= len(data), f"truncated PNG payload {ctype!r} in {path}")
        payload = data[payload_start:payload_end]
        crc_expected = struct.unpack_from(">I", data, payload_end)[0]
        crc_actual = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        require(crc_actual == crc_expected, f"PNG CRC mismatch in {path} chunk {ctype!r}")
        pos = payload_end + 4

        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            require(comp == 0 and filt == 0, f"unsupported PNG compression/filter in {path}")
            require(interlace == 0, f"interlaced PNG not supported: {path}")
            require(bit_depth == 8, f"only 8-bit PNG supported (got {bit_depth}): {path}")
        elif ctype == b"PLTE":
            palette = payload
        elif ctype == b"tRNS":
            trns = payload
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            saw_iend = True
            break

    require(saw_iend and width > 0 and height > 0, f"incomplete PNG {path}")
    bpp_map = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    require(color_type in bpp_map, f"unsupported PNG color type {color_type} in {path}")
    bpp = bpp_map[color_type]
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_parts))
    require(len(raw) == height * (stride + 1), f"unexpected PNG decompressed size in {path}")

    recon = bytearray(height * stride)
    prev_row = bytearray(stride)
    for y in range(height):
        row_start = y * (stride + 1)
        ftype = raw[row_start]
        src = raw[row_start + 1 : row_start + 1 + stride]
        cur = bytearray(stride)
        if ftype == 0:
            cur[:] = src
        elif ftype == 1:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + left) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                cur[i] = (src[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = cur[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                cur[i] = (src[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise RuntimeError(f"unsupported PNG scanline filter {ftype} in {path}")
        recon[y * stride : (y + 1) * stride] = cur
        prev_row = cur

    if color_type == 6:
        return width, height, recon

    out = bytearray(width * height * 4)
    if color_type == 2:
        for i in range(width * height):
            out[i * 4 : i * 4 + 3] = recon[i * 3 : i * 3 + 3]
            out[i * 4 + 3] = 255
    elif color_type == 0:
        for i in range(width * height):
            g = recon[i]
            out[i * 4 : i * 4 + 4] = bytes((g, g, g, 255))
    elif color_type == 4:
        for i in range(width * height):
            g, a = recon[i * 2], recon[i * 2 + 1]
            out[i * 4 : i * 4 + 4] = bytes((g, g, g, a))
    elif color_type == 3:
        require(palette is not None, f"indexed PNG missing PLTE: {path}")
        for i in range(width * height):
            idx = recon[i]
            out[i * 4 : i * 4 + 3] = palette[idx * 3 : idx * 3 + 3]
            out[i * 4 + 3] = trns[idx] if (trns is not None and idx < len(trns)) else 255
    return width, height, out


def write_png_rgba8(path: Path, width: int, height: int, rgba: bytes | bytearray) -> None:
    require(len(rgba) == width * height * 4, "RGBA buffer length mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    stride = width * 4
    rows = bytearray((stride + 1) * height)
    for y in range(height):
        rows[y * (stride + 1)] = 0
        rows[y * (stride + 1) + 1 : (y + 1) * (stride + 1)] = rgba[y * stride : (y + 1) * stride]

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(bytes(rows), level=6))
        + chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def read_f32x4(path: Path, width: int, height: int) -> array.array:
    raw = path.read_bytes()
    expected = width * height * 16
    require(len(raw) == expected, f"{path.name}: expected {expected} bytes, got {len(raw)}")
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def read_f32(path: Path, width: int, height: int) -> array.array:
    raw = path.read_bytes()
    expected = width * height * 4
    require(len(raw) == expected, f"{path.name}: expected {expected} bytes, got {len(raw)}")
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def read_u32(path: Path, width: int, height: int) -> array.array:
    raw = path.read_bytes()
    expected = width * height * 4
    require(len(raw) == expected, f"{path.name}: expected {expected} bytes, got {len(raw)}")
    arr = array.array("I")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def pixel_rgba8(buf: bytes | bytearray, width: int, height: int, x: int, y: int) -> tuple[int, int, int, int]:
    require(0 <= x < width and 0 <= y < height, f"pixel ({x},{y}) out of {width}x{height}")
    o = (y * width + x) * 4
    return (buf[o], buf[o + 1], buf[o + 2], buf[o + 3])


def pixel_f32x4(buf: array.array, width: int, height: int, x: int, y: int) -> tuple[float, float, float, float]:
    require(0 <= x < width and 0 <= y < height, f"pixel ({x},{y}) out of {width}x{height}")
    o = (y * width + x) * 4
    return (float(buf[o]), float(buf[o + 1]), float(buf[o + 2]), float(buf[o + 3]))


def sample_patch_median_f32x4(
    buf: array.array, width: int, height: int, cx: int, cy: int, radius: int = 2
) -> tuple[float, float, float, float]:
    """Median sample inside a small window around (cx, cy) to reject 1-px edge noise."""
    xs = [min(width - 1, max(0, cx + dx)) for dx in range(-radius, radius + 1)]
    ys = [min(height - 1, max(0, cy + dy)) for dy in range(-radius, radius + 1)]
    ch: list[list[float]] = [[], [], [], []]
    for y in ys:
        for x in xs:
            v = pixel_f32x4(buf, width, height, x, y)
            for c in range(4):
                ch[c].append(v[c])
    return tuple(float(statistics.median(c)) for c in ch)  # type: ignore[return-value]


def sample_patch_median_rgba8(
    buf: bytes | bytearray, width: int, height: int, cx: int, cy: int, radius: int = 2
) -> tuple[int, int, int, int]:
    xs = [min(width - 1, max(0, cx + dx)) for dx in range(-radius, radius + 1)]
    ys = [min(height - 1, max(0, cy + dy)) for dy in range(-radius, radius + 1)]
    ch: list[list[int]] = [[], [], [], []]
    for y in ys:
        for x in xs:
            v = pixel_rgba8(buf, width, height, x, y)
            for c in range(4):
                ch[c].append(v[c])
    return tuple(int(round(statistics.median(c))) for c in ch)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# M20 Quantitative Evaluators & Image Diff Utilities
# ---------------------------------------------------------------------------

def image_diff_stats(
    rgba_a: bytes | bytearray,
    rgba_b: bytes | bytearray,
    width: int,
    height: int,
    diff_png_out: Path | None = None,
    amplify: int = 16,
) -> dict[str, Any]:
    require(len(rgba_a) == len(rgba_b) == width * height * 4, "image dimensions mismatch")
    max_delta = 0
    sum_abs = 0
    sum_sq = 0
    changed_pixels = 0
    worst_xy = [0, 0]
    diff_buf = bytearray(width * height * 4) if diff_png_out is not None else None

    for idx in range(width * height):
        o = idx * 4
        dr = abs(rgba_a[o] - rgba_b[o])
        dg = abs(rgba_a[o + 1] - rgba_b[o + 1])
        db = abs(rgba_a[o + 2] - rgba_b[o + 2])
        m = dr if dr >= dg else dg
        if db > m:
            m = db
        if m > 0:
            changed_pixels += 1
            sum_abs += dr + dg + db
            sum_sq += dr * dr + dg * dg + db * db
            if m > max_delta:
                max_delta = m
                worst_xy = [idx % width, idx // width]
        if diff_buf is not None:
            diff_buf[o] = min(255, dr * amplify)
            diff_buf[o + 1] = min(255, dg * amplify)
            diff_buf[o + 2] = min(255, db * amplify)
            diff_buf[o + 3] = 255

    if diff_png_out is not None and diff_buf is not None:
        write_png_rgba8(diff_png_out, width, height, diff_buf)

    n_channels = width * height * 3
    mse = sum_sq / n_channels if n_channels else 0.0
    psnr = 999.0 if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)
    return {
        "width": width,
        "height": height,
        "max_abs_delta": max_delta,
        "mean_abs_delta": sum_abs / n_channels if n_channels else 0.0,
        "changed_pixels": changed_pixels,
        "changed_fraction": changed_pixels / (width * height) if width * height else 0.0,
        "psnr_db": round(psnr, 4),
        "worst_xy": worst_xy,
        "sha256_a": sha256_bytes(rgba_a),
        "sha256_b": sha256_bytes(rgba_b),
    }


def evaluate_m20_channel_sum(
    hdr: array.array,
    direct: array.array,
    ambient: array.array,
    reflection: array.array,
    emissive: array.array,
    width: int,
    height: int,
    entity_ids: array.array | None = None,
    rel_tol: float = M20_HDR_REL_TOL,
    abs_near_black: float = M20_HDR_ABS_NEAR_BLACK_TOL,
) -> dict[str, Any]:
    """Verify hdr == direct + ambient + reflection + emissive on every covered pixel."""
    total_checked = 0
    failed = 0
    non_finite = 0
    max_abs_err = 0.0
    max_rel_err = 0.0
    worst_pixel: dict[str, Any] | None = None

    for idx in range(width * height):
        if entity_ids is not None and entity_ids[idx] == 0:
            continue
        o = idx * 4
        h_a = hdr[o + 3]
        if entity_ids is None and h_a == 0.0:
            continue
        total_checked += 1
        for c in range(3):
            hv = float(hdr[o + c])
            sv = (
                float(direct[o + c])
                + float(ambient[o + c])
                + float(reflection[o + c])
                + float(emissive[o + c])
            )
            if not (math.isfinite(hv) and math.isfinite(sv)):
                non_finite += 1
                failed += 1
                continue
            abs_err = abs(hv - sv)
            scale = max(abs(hv), abs(sv))
            rel_err = abs_err / scale if scale > 1e-12 else 0.0
            allowed = max(abs_near_black, rel_tol * scale)
            if abs_err > max_abs_err:
                max_abs_err = abs_err
            if scale >= 0.02 and rel_err > max_rel_err:
                max_rel_err = rel_err
            if abs_err > allowed:
                failed += 1
                if worst_pixel is None or (abs_err - allowed) > worst_pixel["excess"]:
                    worst_pixel = {
                        "x": idx % width,
                        "y": idx // width,
                        "channel": c,
                        "hdr": hv,
                        "sum": sv,
                        "direct": float(direct[o + c]),
                        "ambient": float(ambient[o + c]),
                        "reflection": float(reflection[o + c]),
                        "emissive": float(emissive[o + c]),
                        "abs_err": abs_err,
                        "rel_err": rel_err,
                        "allowed": allowed,
                        "excess": abs_err - allowed,
                    }

    return {
        "passed": total_checked > 0 and failed == 0 and non_finite == 0,
        "pixels_checked": total_checked,
        "failed_components": failed,
        "non_finite_components": non_finite,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "rel_tol": rel_tol,
        "abs_near_black_tol": abs_near_black,
        "worst_failure": worst_pixel,
    }


def evaluate_m20_tonemap_parity(
    hdr: array.array,
    rgb_rgba8: bytes | bytearray,
    width: int,
    height: int,
    exposure: float,
    entity_ids: array.array | None = None,
    max_u8_delta: int = M20_DISPLAY_U8_MAX_DELTA,
    diff_png_out: Path | None = None,
) -> dict[str, Any]:
    """Compare independent CPU Narkowicz ACES + IEC sRGB of hdr.f32x4 against rgb.png."""
    checked = 0
    non_finite = 0
    exceeded = 0
    max_delta = 0
    worst_pixel: dict[str, Any] | None = None
    diff_buf = bytearray(width * height * 4) if diff_png_out is not None else None

    for idx in range(width * height):
        o = idx * 4
        if entity_ids is not None and entity_ids[idx] == 0:
            if diff_buf is not None:
                diff_buf[o + 3] = 255
            continue
        hr, hg, hb = float(hdr[o]), float(hdr[o + 1]), float(hdr[o + 2])
        if not (math.isfinite(hr) and math.isfinite(hg) and math.isfinite(hb)):
            non_finite += 1
            exceeded += 1
            continue
        checked += 1
        exp_u8 = hdr_to_display_srgb_u8((hr, hg, hb), exposure)
        got_u8 = (rgb_rgba8[o], rgb_rgba8[o + 1], rgb_rgba8[o + 2])
        dr = abs(exp_u8[0] - got_u8[0])
        dg = abs(exp_u8[1] - got_u8[1])
        db = abs(exp_u8[2] - got_u8[2])
        m = max(dr, dg, db)
        if m > max_delta:
            max_delta = m
        if m > max_u8_delta:
            exceeded += 1
            if worst_pixel is None or m > worst_pixel["max_channel_delta"]:
                worst_pixel = {
                    "x": idx % width,
                    "y": idx // width,
                    "hdr": [hr, hg, hb],
                    "exposure": exposure,
                    "expected_srgb_u8": list(exp_u8),
                    "actual_srgb_u8": list(got_u8),
                    "max_channel_delta": m,
                }
        if diff_buf is not None:
            diff_buf[o] = min(255, dr * 64)
            diff_buf[o + 1] = min(255, dg * 64)
            diff_buf[o + 2] = min(255, db * 64)
            diff_buf[o + 3] = 255

    if diff_png_out is not None and diff_buf is not None:
        write_png_rgba8(diff_png_out, width, height, diff_buf)

    return {
        "passed": checked > 0 and non_finite == 0 and exceeded == 0,
        "exposure": exposure,
        "pixels_checked": checked,
        "non_finite_pixels": non_finite,
        "exceeded_pixels": exceeded,
        "max_u8_channel_delta": max_delta,
        "threshold_u8_delta": max_u8_delta,
        "worst_failure": worst_pixel,
    }


def evaluate_hdr_stats(hdr: array.array, width: int, height: int) -> dict[str, Any]:
    """Summary finiteness, dynamic range (>1.0 readable), and non-black checks."""
    non_finite = 0
    gt_one_pixels = 0
    non_black_pixels = 0
    min_lum = math.inf
    max_lum = -math.inf
    max_comp = -math.inf
    sum_lum = 0.0
    total = width * height
    for idx in range(total):
        o = idx * 4
        r, g, b = float(hdr[o]), float(hdr[o + 1]), float(hdr[o + 2])
        if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b)):
            non_finite += 1
            continue
        lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
        if lum < min_lum:
            min_lum = lum
        if lum > max_lum:
            max_lum = lum
        mc = max(r, g, b)
        if mc > max_comp:
            max_comp = mc
        if mc > 1.0:
            gt_one_pixels += 1
        if lum > 1e-4:
            non_black_pixels += 1
        sum_lum += lum
    return {
        "total_pixels": total,
        "non_finite_pixels": non_finite,
        "gt_one_pixels": gt_one_pixels,
        "non_black_pixels": non_black_pixels,
        "non_black_fraction": non_black_pixels / total if total else 0.0,
        "min_luminance": 0.0 if not math.isfinite(min_lum) else min_lum,
        "max_luminance": 0.0 if not math.isfinite(max_lum) else max_lum,
        "max_component": 0.0 if not math.isfinite(max_comp) else max_comp,
        "mean_luminance": sum_lum / max(1, total - non_finite),
    }


def evaluate_exposure_invariance(
    hdr_by_exposure: dict[float, array.array],
    width: int,
    height: int,
    abs_tol: float = M20_HDR_INVARIANCE_ABS_TOL,
) -> dict[str, Any]:
    """Assert pre-exposure linear hdr.f32x4 is unchanged across 0.5x, 1.0x, 2.0x."""
    exposures = sorted(hdr_by_exposure.keys())
    require(len(exposures) >= 2, "need at least 2 exposures to check HDR invariance")
    ref_exp = 1.0 if 1.0 in hdr_by_exposure else exposures[0]
    ref = hdr_by_exposure[ref_exp]
    max_diff = 0.0
    non_finite = 0
    worst: dict[str, Any] | None = None
    for exp in exposures:
        if exp == ref_exp:
            continue
        cur = hdr_by_exposure[exp]
        require(len(cur) == len(ref), "HDR buffer length mismatch across exposures")
        for idx in range(width * height):
            o = idx * 4
            for c in range(3):
                a = float(ref[o + c])
                b = float(cur[o + c])
                if not (math.isfinite(a) and math.isfinite(b)):
                    non_finite += 1
                    continue
                d = abs(a - b)
                if d > max_diff:
                    max_diff = d
                    worst = {
                        "exposure": exp,
                        "ref_exposure": ref_exp,
                        "x": idx % width,
                        "y": idx // width,
                        "channel": c,
                        "ref_value": a,
                        "other_value": b,
                        "abs_diff": d,
                    }
    return {
        "passed": non_finite == 0 and max_diff <= abs_tol,
        "exposures": exposures,
        "max_abs_diff": max_diff,
        "abs_tol": abs_tol,
        "non_finite": non_finite,
        "worst_diff": worst,
    }


# ---------------------------------------------------------------------------
# Phase A Self-Test: Independent Cross-Check of Math, Decoders & Reference JSONs
# ---------------------------------------------------------------------------

def run_self_test() -> dict[str, Any]:
    """Verify all CPU reference formulas, PNG I/O, projection, sampler, and asset JSONs."""
    checks: dict[str, Any] = {}

    # 1. IEC 61966-2-1 sRGB round-trip across all 256 8-bit levels
    max_rt_err = 0
    for u in range(256):
        lin = srgb_u8_to_linear_f64(u)
        back = linear_to_srgb_u8(lin)
        max_rt_err = max(max_rt_err, abs(back - u))
        require(back == u, f"sRGB round-trip failed for u8={u}: lin={lin} -> {back}")
    # Verify exact 18% gray sRGB 118
    gray18_lin = srgb_u8_to_linear_f64(118)
    require(abs(gray18_lin - 0.1811642442) < 1e-9, f"gray18 decode mismatch: {gray18_lin}")
    checks["srgb_256_roundtrip_exact"] = True
    checks["gray18_srgb118_linear"] = round(gray18_lin, 10)

    # 2. Cross-check all 120 patches in calibration/reference_values.json
    cal_ref = read_json(CAL_REF_JSON)
    cal_checked = 0
    for patch in cal_ref["patches"]:
        if patch["srgb_u8"] is not None:
            for c in range(3):
                got = srgb_u8_to_linear_f64(patch["srgb_u8"][c])
                ref_v = patch["iec61966_linear_rgb"][c]
                require(
                    abs(got - ref_v) <= 1e-6,
                    f"{patch['patch_id']}[{c}] sRGB decode {got} != {ref_v}",
                )
        for model_key in (
            "expected_lighting_unit_nl1",
            "expected_lighting_unit_irradiance",
            "expected_lighting_with_irradiance_multiplier",
        ):
            block = patch.get(model_key)
            if not block:
                continue
            pre_hdr = block["pre_tonemap_hdr"]
            for exp_str, exp_u8_ref in block["aces_display_srgb_u8"].items():
                exp = float(exp_str)
                tm_ref = block["aces_tonemapped_linear"][exp_str]
                srgb_f_ref = block["aces_display_srgb_float"][exp_str]
                for c in range(3):
                    tm_got = aces_narkowicz_f64(pre_hdr[c] * exp)
                    require(
                        abs(tm_got - tm_ref[c]) <= 1e-6,
                        f"{patch['patch_id']} {model_key} exp={exp} ACES {tm_got} != {tm_ref[c]}",
                    )
                    sf_got = linear_to_srgb_f64(tm_got)
                    require(
                        abs(sf_got - srgb_f_ref[c]) <= 1e-6,
                        f"{patch['patch_id']} {model_key} exp={exp} sRGB {sf_got} != {srgb_f_ref[c]}",
                    )
                u8_got = hdr_to_display_srgb_u8(pre_hdr, exp)
                require(
                    list(u8_got) == list(exp_u8_ref),
                    f"{patch['patch_id']} {model_key} exp={exp} u8 {u8_got} != {exp_u8_ref}",
                )
        cal_checked += 1
    require(cal_checked == 120, f"expected 120 calibration patches, got {cal_checked}")
    checks["calibration_reference_patches_verified"] = cal_checked

    # 3. Cross-check PNG decoder + M21 brick wall normal reconstruction & sampler probes
    mat_ref = read_json(MAT_REF_JSON)
    # 3a. Brick wall normal reconstruction (left vs right mirrored half)
    bw = mat_ref["brick_wall"]
    left_t = bw["tangent_convention"]["left_half"]["tangent"]
    right_t = bw["tangent_convention"]["right_half"]["tangent"]
    bw_n = bw["tangent_convention"]["left_half"]["normal"]
    bw_probes_checked = 0
    for probe in bw["probes"]:
        n_ts = decode_normal_u8(probe["normal_u8"])
        n_left = reconstruct_world_normal(n_ts, bw_n, left_t, 1.0)
        n_right = reconstruct_world_normal(n_ts, bw_n, right_t, 1.0)
        for c in range(3):
            require(
                abs(n_left[c] - probe["world_normal_left_half"][c]) <= 1e-4,
                f"brick probe {probe['label']} left[{c}] {n_left} != {probe['world_normal_left_half']}",
            )
            require(
                abs(n_right[c] - probe["world_normal_right_half_mirrored"][c]) <= 1e-4,
                f"brick probe {probe['label']} right[{c}] {n_right} != {probe['world_normal_right_half_mirrored']}",
            )
        bw_probes_checked += 1
    checks["m21_brick_normal_probes_verified"] = bw_probes_checked

    # 3b. Read real PNG & verify all 24 sampler probes in uv_sampler_matrix
    uv_png_path = MAT_DIR / "channel_spheres/uv_probe_grid_srgb.png"
    pw, ph, p_rgba = read_png_rgba8(uv_png_path)
    require((pw, ph) == (256, 256), f"unexpected uv_probe_grid_srgb dims {pw}x{ph}")
    sampler_map = {
        "repeat_nearest": (GLTF_REPEAT, GLTF_REPEAT, GLTF_NEAREST),
        "clamp_nearest": (GLTF_CLAMP_TO_EDGE, GLTF_CLAMP_TO_EDGE, GLTF_NEAREST),
        "mirrored_linear": (GLTF_MIRRORED_REPEAT, GLTF_MIRRORED_REPEAT, GLTF_LINEAR),
        "repeat_trilinear_mip0": (GLTF_REPEAT, GLTF_REPEAT, GLTF_LINEAR),
    }
    sampler_probes_checked = 0
    for sp in mat_ref["channel_spheres"]["uv_sampler_matrix"]["sampler_probes"]:
        u0, v0 = sp["probe_uv0"]
        for key, (ws, wt, filt) in sampler_map.items():
            got_lin = sample_texture_cpu(p_rgba, pw, ph, u0, v0, ws, wt, filt, is_srgb=True)
            ref_lin = sp[key]["decoded_linear_rgba"]
            # probe_uv0 in JSON is rounded to 6 decimals (<= 0.5e-6 * 256 = 1.3e-4 bilinear weight shift)
            tol = 2e-4 if filt == GLTF_LINEAR else 1e-5
            for c in range(4):
                require(
                    abs(got_lin[c] - ref_lin[c]) <= tol,
                    f"sampler probe {sp['label']} {key}[{c}] {got_lin} != {ref_lin}",
                )
            # When bilinear_texels weights are recorded, verify exact weighted sum to 1e-5!
            if "bilinear_texels" in sp[key]:
                acc = [0.0, 0.0, 0.0, 0.0]
                for bt in sp[key]["bilinear_texels"]:
                    bw_t = bt["weight"]
                    ru8 = bt["raw_u8"]
                    acc[0] += bw_t * srgb_u8_to_linear_f64(ru8[0])
                    acc[1] += bw_t * srgb_u8_to_linear_f64(ru8[1])
                    acc[2] += bw_t * srgb_u8_to_linear_f64(ru8[2])
                    acc[3] += bw_t * (ru8[3] / 255.0)
                for c in range(4):
                    require(
                        abs(acc[c] - ref_lin[c]) <= 1e-5,
                        f"sampler probe {sp['label']} {key} exact weights[{c}] {acc[c]} != {ref_lin[c]}",
                    )
            sampler_probes_checked += 1
    checks["m21_sampler_probes_verified"] = sampler_probes_checked

    # 3c. Verify exact IEEE-754 float32 alpha cutoff 152 / 153 / 154 vs 0.6
    a152 = struct.unpack("<f", struct.pack("<f", 152.0 / 255.0))[0]
    a153 = struct.unpack("<f", struct.pack("<f", 153.0 / 255.0))[0]
    a154 = struct.unpack("<f", struct.pack("<f", 154.0 / 255.0))[0]
    c06 = struct.unpack("<f", struct.pack("<f", 0.6))[0]
    require(a152 < c06 and a153 == c06 and a154 > c06, "exact float32 alphaCutoff=0.6 check failed")
    checks["m21_exact_alpha_cutoff_0_6_f32"] = True

    # 4. Cross-check camera projection against street_props/fault_spec.json
    fault_spec = read_json(FAULT_SPEC_JSON)
    props_layout = read_json(PROPS_LAYOUT_JSON)
    cam_by_id = {c["camera_id"]: c for c in props_layout["cameras"]}
    proj_checked = 0
    for probe in fault_spec["probes"]:
        wpos = probe["world_xyz_m"]
        for cam_key, ref_key in (
            ("cam_street_corner_8m", "projected_px_cam_street_corner_8m"),
            ("cam_m23_closeup", "projected_px_cam_m23_closeup"),
        ):
            cam = cam_by_id[cam_key]
            px, py, depth, in_frame = project_world_to_pixel(
                wpos,
                cam["position"],
                cam["target"],
                cam["vertical_fov_deg"],
                cam["resolution"][0],
                cam["resolution"][1],
            )
            ref = probe[ref_key]
            require(in_frame == ref["in_frame"], f"projection in_frame mismatch for {probe['label']} {cam_key}")
            require(abs(px - ref["px_x"]) <= 0.05, f"px_x mismatch {px} != {ref['px_x']}")
            require(abs(py - ref["px_y"]) <= 0.05, f"px_y mismatch {py} != {ref['px_y']}")
            require(abs(depth - ref["depth_m"]) <= 1e-4, f"depth mismatch {depth} != {ref['depth_m']}")
            proj_checked += 1
    checks["m23_camera_projection_probes_verified"] = proj_checked

    # 5. Verify M23 fault ORM vs clean ORM exact channel invariance on actual PNGs
    clean_w, clean_h, clean_orm = read_png_rgba8(PROPS_DIR / fault_spec["assets"]["baseline_orm_png"])
    fault_w, fault_h, fault_orm = read_png_rgba8(PROPS_DIR / fault_spec["assets"]["faulty_orm_png"])
    require((clean_w, clean_h) == (fault_w, fault_h) == (256, 256), "M23 ORM dims mismatch")
    for i in range(clean_w * clean_h):
        o = i * 4
        require(clean_orm[o] == fault_orm[o], f"M23 ORM R(AO) changed at px {i}")
        require(clean_orm[o + 2] == fault_orm[o + 2], f"M23 ORM B(metallic) changed at px {i}")
        require(clean_orm[o + 3] == fault_orm[o + 3], f"M23 ORM A changed at px {i}")
    p128_clean = pixel_rgba8(clean_orm, clean_w, clean_h, 128, 128)
    p128_fault = pixel_rgba8(fault_orm, fault_w, fault_h, 128, 128)
    require(p128_clean == (255, 217, 0, 255), f"unexpected clean ORM at (128,128): {p128_clean}")
    require(p128_fault == (255, 20, 0, 255), f"unexpected fault ORM at (128,128): {p128_fault}")
    checks["m23_orm_channel_invariance_verified"] = True

    # 5b. Cross-check Bistro views.json + queries.json projections if present
    bistro_views_path = BISTRO_EXAMPLE_DIR / "views.json"
    bistro_queries_path = BISTRO_EXAMPLE_DIR / "queries.json"
    if bistro_views_path.is_file() and bistro_queries_path.is_file():
        b_views = {v["name"]: v for v in read_json(bistro_views_path)}
        b_queries = read_json(bistro_queries_path)
        bistro_proj_checked = 0
        for qkey in ("bistro_facade_pick", "bistro_sign_pick", "m23_panel_pick", "m23_panel_pick_mirrored"):
            q = b_queries[qkey]
            vspec = b_views[q["view"]]
            pc = vspec["perspective_camera"]
            px, py, _d, in_f = project_world_to_pixel(
                q["world_hit_xyz"],
                pc["eye"],
                pc["target"],
                pc["fov_y_deg"],
                vspec["width"],
                vspec["height"],
                up=pc.get("up", [0.0, 1.0, 0.0]),
                near=pc.get("near", 0.25),
                far=pc.get("far", 2048.0),
            )
            require(in_f, f"Bistro query {qkey} projected out of frame")
            require(
                abs(px - q["x"]) <= 1.0 and abs(py - q["y"]) <= 1.0,
                f"Bistro query {qkey} projection ({px:.2f},{py:.2f}) != ({q['x']},{q['y']})",
            )
            bistro_proj_checked += 1
        checks["bistro_queries_projection_verified"] = bistro_proj_checked

    # 6. Synthetic end-to-end test of M20 evaluators & PNG write/read round-trip
    w, h = 8, 4
    n = w * h
    direct = array.array("f", [0.0] * (n * 4))
    ambient = array.array("f", [0.0] * (n * 4))
    refl = array.array("f", [0.0] * (n * 4))
    emis = array.array("f", [0.0] * (n * 4))
    hdr_1x = array.array("f", [0.0] * (n * 4))
    eids = array.array("I", [1] * n)
    rgb_by_exp: dict[float, bytearray] = {e: bytearray(n * 4) for e in M20_EXPOSURES}
    for i in range(n):
        o = i * 4
        val = (i / (n - 1)) * 16.0  # covers near-black 0.0 up to HDR 16.0
        direct[o : o + 4] = array.array("f", [val * 0.4, val * 0.3, val * 0.2, 1.0])
        ambient[o : o + 4] = array.array("f", [val * 0.1, val * 0.1, val * 0.1, 1.0])
        refl[o : o + 4] = array.array("f", [val * 0.05, val * 0.05, val * 0.05, 1.0])
        emis[o : o + 4] = array.array("f", [val * 0.45, val * 0.55, val * 0.65, 1.0])
        hr = direct[o] + ambient[o] + refl[o] + emis[o]
        hg = direct[o + 1] + ambient[o + 1] + refl[o + 1] + emis[o + 1]
        hb = direct[o + 2] + ambient[o + 2] + refl[o + 2] + emis[o + 2]
        hdr_1x[o : o + 4] = array.array("f", [hr, hg, hb, 1.0])
        for exp in M20_EXPOSURES:
            u8 = hdr_to_display_srgb_u8((hr, hg, hb), exp)
            rgb_by_exp[exp][o : o + 4] = bytes((u8[0], u8[1], u8[2], 255))

    sum_res = evaluate_m20_channel_sum(hdr_1x, direct, ambient, refl, emis, w, h, eids)
    require(sum_res["passed"], f"synthetic M20 sum check failed: {sum_res}")
    inv_res = evaluate_exposure_invariance({e: hdr_1x for e in M20_EXPOSURES}, w, h)
    require(inv_res["passed"], f"synthetic M20 invariance failed: {inv_res}")
    for exp in M20_EXPOSURES:
        tm_res = evaluate_m20_tonemap_parity(hdr_1x, rgb_by_exp[exp], w, h, exp, eids)
        require(tm_res["passed"] and tm_res["max_u8_channel_delta"] == 0, f"synthetic tonemap failed: {tm_res}")
    # Verify negative sensitivity: corrupting a pixel by +2 u8 MUST fail tonemap parity
    corrupted = bytearray(rgb_by_exp[1.0])
    corrupted[4] = min(255, corrupted[4] + 2) if corrupted[4] <= 253 else corrupted[4] - 2
    bad_tm = evaluate_m20_tonemap_parity(hdr_1x, corrupted, w, h, 1.0, eids)
    require(not bad_tm["passed"] and bad_tm["max_u8_channel_delta"] == 2, "negative tonemap check failed")
    # Verify negative sensitivity: corrupting HDR by 1% MUST fail channel sum check
    bad_hdr = array.array("f", hdr_1x)
    bad_hdr[(n - 1) * 4] *= 1.01
    bad_sum = evaluate_m20_channel_sum(bad_hdr, direct, ambient, refl, emis, w, h, eids)
    require(not bad_sum["passed"], "negative channel-sum check failed")
    # Verify PNG write -> read round-trip in temp dir
    with tempfile.TemporaryDirectory(prefix="vectis-v04-selftest-") as tmp:
        p = Path(tmp) / "roundtrip.png"
        write_png_rgba8(p, w, h, rgb_by_exp[1.0])
        rw, rh, rbuf = read_png_rgba8(p)
        require((rw, rh) == (w, h) and rbuf == rgb_by_exp[1.0], "PNG write/read round-trip mismatch")
    checks["synthetic_m20_evaluators_positive_and_negative"] = True
    checks["png_write_read_roundtrip_exact"] = True

    return {"passed": True, "checks": checks}


# ---------------------------------------------------------------------------
# Subprocess, Adapter Discovery & MCP JSON-RPC Client
# ---------------------------------------------------------------------------

def run_vectis(
    *args: Any,
    timeout: int = 300,
    expect_ok: bool = True,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["VECTIS_WORKER_EXE"] = str(WORKER_EXE)
    if env_extra:
        env.update(env_extra)
    proc = subprocess.run(
        [str(EXE), *[str(a) for a in args]],
        cwd=ROOT,
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if expect_ok and proc.returncode != 0:
        raise RuntimeError(
            f"vectis {args} failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout[-1500:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def pick_hardware_adapter(out: Path, requested_luid: str | None) -> tuple[str, dict[str, Any], dict[str, Any]]:
    proc = run_vectis("--list-adapters", "--probe", "--json")
    hardware = json.loads(proc.stdout)
    save_json(out / "devices.json", hardware)
    candidates: dict[str, dict[str, Any]] = {}
    warp_adapter: dict[str, Any] | None = None
    for adapter in hardware["adapters"]:
        caps = adapter.get("capabilities") or {}
        if adapter.get("is_warp_entry"):
            warp_adapter = adapter
        if (
            not adapter["is_software"]
            and caps.get("device_created")
            and caps.get("supports_sm_6_6")
            and caps.get("supports_mesh_shaders")
            and caps.get("supports_dxr_1_1")
        ):
            uid = adapter["luid"]
            luid_str = f"{uid['high'] & 0xFFFFFFFF:08x}:{uid['low'] & 0xFFFFFFFF:08x}"
            candidates[luid_str] = adapter
    require(candidates, "requires DX12 hardware adapter supporting SM 6.6, Mesh Shaders, and DXR 1.1")
    if requested_luid:
        luid = requested_luid.lower()
        require(luid in candidates, f"requested --adapter-luid {luid} not in {list(candidates)}")
    else:
        # Prefer discrete NVIDIA RTX if present, else first capable hardware adapter
        luid = next(
            (k for k, v in candidates.items() if v.get("vendor_id") == 0x10DE),
            next(iter(candidates)),
        )
    return luid, candidates[luid], warp_adapter or {}


@contextmanager
def mcp_session(log_dir: Path, timeout_secs: float = 300.0):
    """Real JSON-RPC 2.0 stdio client against target/release/vectis-mcp.exe."""
    require(MCP_EXE.is_file(), f"missing MCP server binary: {MCP_EXE}")
    log_dir.mkdir(parents=True, exist_ok=True)
    stderr_log = log_dir / "mcp.stderr.log"
    trace_log = log_dir / "mcp.jsonl"
    env = dict(os.environ)
    env["VECTIS_WORKER_EXE"] = str(WORKER_EXE)
    with stderr_log.open("wb") as err_file:
        proc = subprocess.Popen(
            [str(MCP_EXE)],
            cwd=ROOT,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err_file,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        seq = 0

        def rpc(method: str, params: dict[str, Any], notify: bool = False) -> Any:
            nonlocal seq
            req: dict[str, Any] = {"jsonrpc": "2.0", "method": method, "params": params}
            if not notify:
                seq += 1
                req["id"] = seq
            timer = threading.Timer(timeout_secs, proc.kill)
            timer.start()
            try:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write((json.dumps(req) + "\n").encode("utf-8"))
                proc.stdin.flush()
                if notify:
                    return None
                raw = proc.stdout.readline(128 << 20)
                require(raw.endswith(b"\n"), f"MCP {method} truncated/EOF; inspect {stderr_log}")
                reply = json.loads(raw)
            finally:
                timer.cancel()
            require(
                reply.get("jsonrpc") == "2.0" and reply.get("id") == seq and "result" in reply,
                f"MCP {method} error: {str(reply.get('error', reply))[:600]}",
            )
            return reply["result"]

        def call(tool: str, **arguments: Any) -> dict[str, Any]:
            full_name = tool if tool.startswith("vectis_") else f"vectis_{tool}"
            res = rpc("tools/call", {"name": full_name, "arguments": arguments})
            payload = res.get("structuredContent")
            require(
                isinstance(payload, dict) and not res.get("isError"),
                f"MCP tool {full_name} failed: {str(payload or res)[:800]}",
            )
            with trace_log.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": seq,
                            "tool": full_name,
                            "world_revision": payload.get("world_revision"),
                            "snapshot_id": payload.get("snapshot_id"),
                        }
                    )
                    + "\n"
                )
            return payload

        try:
            init = rpc(
                "initialize",
                {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {},
                    "clientInfo": {"name": "vectis-verify-v04", "version": "1"},
                },
            )
            require(init["serverInfo"]["name"] == "vectis-mcp", f"unexpected MCP server: {init}")
            rpc("notifications/initialized", {}, notify=True)
            tools = {t["name"] for t in rpc("tools/list", {})["tools"]}
            needed = {
                "vectis_world_validate",
                "vectis_build",
                "vectis_session_run",
                "vectis_camera_capture",
                "vectis_pick",
                "vectis_spatial_query",
                "vectis_ecs_inspect",
            }
            require(needed <= tools, f"MCP server missing tools: {sorted(needed - tools)}")
            yield call
        finally:
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=8)
            except (OSError, subprocess.TimeoutExpired):
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=8)
            finally:
                if proc.stdout:
                    proc.stdout.close()


# ---------------------------------------------------------------------------
# Disposable KDL World Staging Helpers (NEVER touches artifacts/ or examples/)
# ---------------------------------------------------------------------------

def _kdl_rel_path(from_dir: Path, target_file: Path) -> str:
    return os.path.relpath(target_file.resolve(), from_dir.resolve()).replace("\\", "/")


def write_staged_world(
    dest_dir: Path,
    entities: Sequence[dict[str, Any]],
    sun_azimuth_deg: float = 90.0,
    sun_elevation_deg: float = 30.0,
    chunk_size: float = 256.0,
) -> tuple[Path, Path]:
    """Create a disposable .vworld + layers/base.vlayer in dest_dir."""
    layers_dir = dest_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    world_file = dest_dir / "world.vworld"
    layer_file = layers_dir / "base.vlayer"

    world_kdl = (
        "schema_version 1\n"
        f"chunk_size {chunk_size:.1f}\n"
        'units "meters"\n\n'
        "lighting {\n"
        f"    sun_angle azimuth={sun_azimuth_deg:.3f} elevation={sun_elevation_deg:.3f}\n"
        "}\n\n"
        "layers {\n"
        '    layer "base" path="layers/base.vlayer"\n'
        "}\n"
    )
    lines = ["schema_version 1\n"]
    for ent in entities:
        asset_path = ent["asset"]
        if isinstance(asset_path, Path):
            asset_str = _kdl_rel_path(dest_dir, asset_path)
        else:
            asset_str = str(asset_path)
        pos = ent.get("position", (0.0, 0.0, 0.0))
        he = ent.get("half_extents", (1.0, 1.0, 1.0))
        col = ent.get("color", (1.0, 1.0, 1.0))
        lines.append(f'entity "{ent["id"]}" {{\n')
        lines.append(f'    asset "{asset_str}"\n')
        lines.append(f"    position x={pos[0]:.6f} y={pos[1]:.6f} z={pos[2]:.6f}\n")
        lines.append(f"    half_extents x={he[0]:.6f} y={he[1]:.6f} z={he[2]:.6f}\n")
        lines.append(f"    color r={col[0]:.6f} g={col[1]:.6f} b={col[2]:.6f}\n")
        if "rotation_euler_deg" in ent:
            rot = ent["rotation_euler_deg"]
            lines.append(f"    rotation pitch={rot[0]:.6f} yaw={rot[1]:.6f} roll={rot[2]:.6f}\n")
        lines.append("}\n\n")

    world_file.write_text(world_kdl, encoding="utf-8")
    layer_file.write_text("".join(lines), encoding="utf-8")
    return world_file, layer_file


def capture_view(
    world: Path,
    out_dir: Path,
    eye: Sequence[float],
    target: Sequence[float],
    fov: float,
    width: int,
    height: int,
    channels: str,
    adapter_args: Sequence[str],
    *,
    sun: tuple[float, float] | None = None,
    exposure: float = 1.0,
    extra_args: Sequence[str] = (),
    timeout: int = 300,
) -> dict[str, Any]:
    """Invoke `vectis city capture` and return parsed report.json."""
    args: list[Any] = [
        *adapter_args,
        "city",
        "capture",
        "--world",
        world,
        "--out",
        out_dir,
        "--eye",
        ",".join(f"{v:.6f}" for v in eye),
        "--target",
        ",".join(f"{v:.6f}" for v in target),
        "--fov",
        f"{fov:.4f}",
        "--width",
        width,
        "--height",
        height,
        "--exposure",
        f"{exposure:.6f}",
        "--channels",
        channels,
    ]
    if sun is not None:
        args += ["--sun", f"{sun[0]:.4f},{sun[1]:.4f}"]
    args.extend(extra_args)
    run_vectis(*args, timeout=timeout)
    report = read_json(out_dir / "report.json")
    require(not report.get("debug_messages"), f"{out_dir.name} DX12 debug messages: {report.get('debug_messages')}")
    return report


# ---------------------------------------------------------------------------
# Gate 1: M20 Linear HDR & Exposure Calibration Gate
# ---------------------------------------------------------------------------

def run_m20_gate(
    out: Path,
    adapter_args: Sequence[str],
    exposures: Sequence[float] = M20_EXPOSURES,
    width: int = 1280,
    height: int = 720,
) -> dict[str, Any]:
    """M20: 18% gray card, 12-step grayscale, >1.0 HDR highlight ramp, swatches at 0.5x/1x/2x."""
    m20_dir = out / "m20"
    m20_dir.mkdir(parents=True, exist_ok=True)
    cal_ref = read_json(CAL_REF_JSON)

    # Validate stock compat world too
    compat_world = CAL_DIR / "world/world.vworld"
    val_proc = run_vectis("--json", "validate", "--world", compat_world)
    compat_val = json.loads(val_proc.stdout)
    require(compat_val.get("valid"), f"M20 compat world invalid: {compat_val}")

    # Stage calibration_board.gltf (with KHR_materials_emissive_strength 0.25..16.0)
    mount = cal_ref["world_mount"]
    world_file, _ = write_staged_world(
        m20_dir / "world_hdr_board",
        entities=[
            {
                "id": mount["entity_id"],
                "asset": CAL_DIR / "calibration_board.gltf",
                "position": mount["position"],
                "half_extents": mount["half_extents"],
                "color": mount["color_tint"],
            }
        ],
        sun_azimuth_deg=90.0,
        sun_elevation_deg=30.0,
    )
    cam = mount["recommended_camera"]
    eye = cam["eye"]
    target = cam["target"]
    fov = cam["vertical_fov_deg"]

    hdr_by_exp: dict[float, array.array] = {}
    rgb_by_exp: dict[float, bytearray] = {}
    per_exp_summary: dict[str, Any] = {}

    for exp in exposures:
        label = f"exp_{exp:.1f}x".replace(".", "_")
        cap_dir = m20_dir / label
        print(f"[M20] capture {label}", flush=True)
        report = capture_view(
            world=world_file,
            out_dir=cap_dir,
            eye=eye,
            target=target,
            fov=fov,
            width=width,
            height=height,
            channels=CLI_FLAGS["m20_channels"],
            adapter_args=adapter_args,
            sun=(90.0, 30.0),
            exposure=exp,
            extra_args=["--no-environment"],
        )

        channels_meta = read_json(cap_dir / "channels.json")
        # Verify extended channels are exported & documented
        for ch_name in ("hdr", "direct", "ambient", "reflection", "emissive", "ao"):
            require(
                ch_name in channels_meta.get("channels", {}) or ch_name in channels_meta.get("raw", {}),
                f"M20 {label} missing extended diagnostic channel '{ch_name}' in channels.json",
            )

        rw, rh, rgb_buf = read_png_rgba8(cap_dir / "rgb.png")
        require((rw, rh) == (width, height), f"M20 {label} rgb.png dims {(rw, rh)} != {(width, height)}")
        eids = read_u32(cap_dir / "entity_id.u32", width, height)
        albedo = read_f32x4(cap_dir / "albedo.f32x4", width, height)
        hdr = read_f32x4(cap_dir / "hdr.f32x4", width, height)
        direct = read_f32x4(cap_dir / "direct.f32x4", width, height)
        ambient = read_f32x4(cap_dir / "ambient.f32x4", width, height)
        reflection = read_f32x4(cap_dir / "reflection.f32x4", width, height)
        emissive = read_f32x4(cap_dir / "emissive.f32x4", width, height)

        hdr_by_exp[exp] = hdr
        rgb_by_exp[exp] = rgb_buf

        sum_check = evaluate_m20_channel_sum(
            hdr, direct, ambient, reflection, emissive, width, height, entity_ids=eids
        )
        require(sum_check["passed"], f"M20 {label} channel sum failed: {sum_check}")

        tm_check = evaluate_m20_tonemap_parity(
            hdr,
            rgb_buf,
            width,
            height,
            exposure=exp,
            entity_ids=eids,
            diff_png_out=m20_dir / f"diff_tonemap_{label}.png",
        )
        require(tm_check["passed"], f"M20 {label} CPU tonemap parity failed: {tm_check}")

        hdr_stats = evaluate_hdr_stats(hdr, width, height)
        require(
            hdr_stats["non_finite_pixels"] == 0 and hdr_stats["gt_one_pixels"] > 0,
            f"M20 {label} HDR stats invalid (require finite & >1.0 readable): {hdr_stats}",
        )

        # Sample calibration_board.gltf patches
        board_patches = [p for p in cal_ref["patches"] if p["asset"] == "calibration_board.gltf"]
        patch_readings: dict[str, Any] = {}
        gray_steps_hdr: list[tuple[str, float]] = []
        gray_steps_alb: list[tuple[str, float]] = []
        highlight_steps_hdr: list[tuple[str, float]] = []

        for patch in board_patches:
            if patch["section"] == "backing":
                continue
            px, py, _depth, in_frame = project_world_to_pixel(
                patch["world_center"], eye, target, fov, width, height
            )
            require(in_frame, f"M20 patch {patch['patch_id']} out of frame: ({px},{py})")
            ix, iy = int(round(px)), int(round(py))
            require(eids[iy * width + ix] != 0, f"M20 patch {patch['patch_id']} not covered at ({ix},{iy})")

            alb_med = sample_patch_median_f32x4(albedo, width, height, ix, iy, radius=2)
            hdr_med = sample_patch_median_f32x4(hdr, width, height, ix, iy, radius=2)
            em_med = sample_patch_median_f32x4(emissive, width, height, ix, iy, radius=2)
            rgb_med = sample_patch_median_rgba8(rgb_buf, width, height, ix, iy, radius=2)

            # Verify albedo sRGB decoding against independent IEC 61966-2-1 reference * baseColorFactor
            bcf = patch["material_params"]["base_color_factor"]
            if patch.get("texture") is not None:
                expected_alb = [patch["iec61966_linear_rgb"][c] * bcf[c] for c in range(3)]
            else:
                expected_alb = [bcf[c] for c in range(3)]
            for c in range(3):
                require(
                    abs(alb_med[c] - expected_alb[c]) <= 0.005,
                    f"M20 {label} {patch['patch_id']} albedo[{c}] {alb_med[c]:.5f} != {expected_alb[c]:.5f}",
                )

            # Verify independent CPU tonemap on patch median
            cpu_u8 = hdr_to_display_srgb_u8(hdr_med[:3], exp)
            for c in range(3):
                require(
                    abs(cpu_u8[c] - rgb_med[c]) <= M20_DISPLAY_U8_MAX_DELTA,
                    f"M20 {label} {patch['patch_id']} rgb[{c}] {rgb_med[c]} != cpu {cpu_u8[c]}",
                )

            lum_hdr = 0.2126 * hdr_med[0] + 0.7152 * hdr_med[1] + 0.0722 * hdr_med[2]
            lum_alb = 0.2126 * alb_med[0] + 0.7152 * alb_med[1] + 0.0722 * alb_med[2]
            if patch["section"] == "grayscale_ramp":
                gray_steps_hdr.append((patch["patch_id"], lum_hdr))
                gray_steps_alb.append((patch["patch_id"], lum_alb))
            elif patch["section"] == "highlight_ramp_emissive_strength":
                highlight_steps_hdr.append((patch["patch_id"], lum_hdr))
                # Verify emissive channel carries HDR emissive_strength
                es = patch["material_params"]["emissive_strength"]
                require(
                    abs(em_med[0] - es) <= max(0.01, 0.02 * es),
                    f"M20 {label} {patch['patch_id']} emissive {em_med[0]:.4f} != expected {es}",
                )

            patch_readings[patch["patch_id"]] = {
                "pixel": [ix, iy],
                "albedo_linear": [round(v, 6) for v in alb_med[:3]],
                "hdr_linear": [round(v, 6) for v in hdr_med[:3]],
                "emissive_linear": [round(v, 6) for v in em_med[:3]],
                "rgb_srgb_u8": list(rgb_med[:3]),
                "cpu_expected_srgb_u8": list(cpu_u8),
            }

        # Strict monotonicity on 12-step grayscale and 7-step HDR highlight ramp
        gray_steps_hdr.sort()
        gray_steps_alb.sort()
        highlight_steps_hdr.sort()
        for idx_s in range(1, len(gray_steps_alb)):
            require(
                gray_steps_alb[idx_s][1] > gray_steps_alb[idx_s - 1][1],
                f"M20 {label} grayscale albedo not strictly monotonic: {gray_steps_alb}",
            )
            require(
                gray_steps_hdr[idx_s][1] > gray_steps_hdr[idx_s - 1][1],
                f"M20 {label} grayscale HDR not strictly monotonic: {gray_steps_hdr}",
            )
        for idx_s in range(1, len(highlight_steps_hdr)):
            require(
                highlight_steps_hdr[idx_s][1] > highlight_steps_hdr[idx_s - 1][1],
                f"M20 {label} highlight HDR not strictly monotonic: {highlight_steps_hdr}",
            )
        require(
            highlight_steps_hdr[-1][1] > 10.0,
            f"M20 {label} peak highlight step expected > 10.0 (16.0 emissive), got {highlight_steps_hdr[-1]}",
        )

        per_exp_summary[str(exp)] = {
            "channel_sum": sum_check,
            "tonemap_parity": tm_check,
            "hdr_stats": hdr_stats,
            "grayscale_strictly_monotonic": True,
            "highlight_ramp_strictly_monotonic": True,
            "highlight_peak_luminance": highlight_steps_hdr[-1][1],
            "patch_count": len(patch_readings),
            "patches": patch_readings,
            "render_path": report.get("path"),
        }

    # Verify pre-exposure HDR invariance across exposures (when >= 2 exposures run)
    invariance: dict[str, Any] = {"skipped": True}
    exposure_rgb_deltas: dict[str, Any] = {}
    if len(hdr_by_exp) >= 2:
        invariance = evaluate_exposure_invariance(hdr_by_exp, width, height)
        require(invariance["passed"], f"M20 pre-exposure HDR varied with exposure: {invariance}")
        exps_sorted = sorted(rgb_by_exp.keys())
        for i in range(len(exps_sorted) - 1):
            e0, e1 = exps_sorted[i], exps_sorted[i + 1]
            diff = image_diff_stats(rgb_by_exp[e0], rgb_by_exp[e1], width, height)
            require(diff["changed_pixels"] > 0, f"M20 RGB unchanged between {e0}x and {e1}x exposure")
            exposure_rgb_deltas[f"{e0}x_vs_{e1}x"] = diff

    result = {
        "passed": True,
        "exposures": list(exposures),
        "hdr_invariance": invariance,
        "exposure_rgb_deltas": exposure_rgb_deltas,
        "runs": per_exp_summary,
    }
    save_json(m20_dir / "m20_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 2: M21 glTF 2.0 Material Pipeline Gate
# ---------------------------------------------------------------------------

def _check_m21_negative_fixtures(m21_dir: Path, mat_ref: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for fix in mat_ref["invalid_fixtures"]:
        rel = fix["file"]
        gltf_path = MAT_DIR / rel
        stem = gltf_path.stem
        w_dir = m21_dir / "negative" / stem
        world_file, _ = write_staged_world(
            w_dir,
            entities=[{"id": f"neg_{stem}", "asset": gltf_path, "position": (0.0, 0.0, 0.0)}],
        )
        val_proc = run_vectis("--json", "validate", "--world", world_file, expect_ok=False)
        bld_proc = run_vectis(
            "--json", "build", "--world", world_file, "--build-dir", w_dir / "build", expect_ok=False
        )
        require(val_proc.returncode != 0, f"negative fixture {rel} unexpectedly passed validate")
        require(bld_proc.returncode != 0, f"negative fixture {rel} unexpectedly passed build")

        combined_val = val_proc.stdout + "\n" + val_proc.stderr
        combined_bld = bld_proc.stdout + "\n" + bld_proc.stderr
        # Assert both filename and key JSON field / category token appear in diagnostics
        for phase_name, output in (("validate", combined_val), ("build", combined_bld)):
            require(
                gltf_path.name in output,
                f"negative fixture {rel} {phase_name} did not name file '{gltf_path.name}': {output[:600]}",
            )
            field_tokens = {
                "unknown_material_extension": ("VECTIS_unsupported_pbr_ext", "extension"),
                "missing_uv0": ("TEXCOORD_0", "texCoord", "baseColorTexture"),
                "missing_uv1": ("TEXCOORD_1", "texCoord", "metallicRoughnessTexture"),
                "unsupported_alpha_blend": ("BLEND", "alphaMode"),
            }[stem]
            require(
                any(tok in output for tok in field_tokens),
                f"negative fixture {rel} {phase_name} missing field detail {field_tokens}: {output[:600]}",
            )

        results.append(
            {
                "file": rel,
                "category": fix["expected_error_category"],
                "validate_rc": val_proc.returncode,
                "build_rc": bld_proc.returncode,
                "validate_excerpt": combined_val.strip()[:300],
            }
        )
    return results


def _check_m21_geometry_reuse_pair(
    work_dir: Path,
    label: str,
    baseline_gltf: Path,
    retextured_gltf: Path,
) -> dict[str, Any]:
    world_dir = work_dir / "world"
    build_dir = work_dir / "build"
    world_file, layer_file = write_staged_world(
        world_dir,
        entities=[{"id": "reuse_target", "asset": baseline_gltf, "position": (0.0, 0.0, 0.0)}],
    )
    b1 = json.loads(
        run_vectis("--json", "build", "--world", world_file, "--build-dir", build_dir).stdout
    )
    require(b1["geometries_written"] > 0, f"{label} baseline build wrote 0 geometries: {b1}")

    def geom_files_map() -> dict[str, str]:
        out_map: dict[str, str] = {}
        for ext in ("*.vgeom", "*.vmesh"):
            for p in build_dir.rglob(ext):
                out_map[p.relative_to(build_dir).as_posix()] = sha256_file(p)
        return out_map

    before_files = geom_files_map()
    before_mtimes = {k: (build_dir / k).stat().st_mtime_ns for k in before_files}

    # Swap ONLY the glTF asset to the retextured twin (identical .bin geometry)
    new_rel = _kdl_rel_path(world_dir, retextured_gltf)
    old_rel = _kdl_rel_path(world_dir, baseline_gltf)
    layer_text = layer_file.read_text(encoding="utf-8")
    require(old_rel in layer_text, f"expected {old_rel} in layer")
    layer_file.write_text(layer_text.replace(old_rel, new_rel), encoding="utf-8")

    b2 = json.loads(
        run_vectis("--json", "build", "--world", world_file, "--build-dir", build_dir).stdout
    )
    after_files = geom_files_map()
    after_mtimes = {k: (build_dir / k).stat().st_mtime_ns for k in after_files}

    require(b2["incremental"], f"{label} re-bake was not incremental: {b2}")
    require(
        b2["geometries_written"] == 0 and b2["shared_meshes_written"] == 0,
        f"{label} rewrote unchanged geometry on texture swap: {b2}",
    )
    require(b2["geometries_reused"] >= 1, f"{label} expected geometries_reused >= 1: {b2}")
    require(b2["materials_written"] >= 1, f"{label} expected materials_written >= 1: {b2}")
    require(b2["world_revision"] != b1["world_revision"], f"{label} revision did not change")
    require(before_files == after_files, f"{label} .vgeom/.vmesh hashes changed!")
    require(before_mtimes == after_mtimes, f"{label} .vgeom/.vmesh mtimes changed (file rewritten)!")

    return {
        "label": label,
        "baseline_revision": b1["world_revision"],
        "retextured_revision": b2["world_revision"],
        "geometries_reused": b2["geometries_reused"],
        "geometries_written": b2["geometries_written"],
        "shared_meshes_written": b2["shared_meshes_written"],
        "materials_written": b2["materials_written"],
        "textures_written": b2["textures_written"],
        "geom_artifact_count": len(before_files),
        "hashes_and_mtimes_identical": True,
    }


def _check_m21_brick_wall(
    m21_dir: Path, mat_ref: dict[str, Any], adapter_args: Sequence[str]
) -> dict[str, Any]:
    bw_dir = m21_dir / "brick_wall"
    w, h = 1024, 1024
    eye = (0.0, 1.0, 3.2)
    target = (0.0, 1.0, 0.0)
    fov = 42.0

    # Capture mirrored_tangent, mirrored_no_tangent, and flat_normal
    normals_by_variant: dict[str, array.array] = {}
    for variant, fname in (
        ("mirrored_tangent", "brick_wall/brick_wall_mirrored_tangent.gltf"),
        ("mirrored_no_tangent", "brick_wall/brick_wall_mirrored_no_tangent.gltf"),
        ("flat_normal", "brick_wall/brick_wall_flat_normal.gltf"),
    ):
        v_dir = bw_dir / variant
        wf, _ = write_staged_world(
            v_dir / "world",
            entities=[{"id": "brick_wall", "asset": MAT_DIR / fname, "position": (0.0, 0.0, 0.0)}],
            sun_azimuth_deg=60.0,
            sun_elevation_deg=35.0,
        )
        print(f"[M21] capture brick_wall/{variant}", flush=True)
        capture_view(
            world=wf,
            out_dir=v_dir / "cap",
            eye=eye,
            target=target,
            fov=fov,
            width=w,
            height=h,
            channels="rgb,entity_id,albedo,normal,depth",
            adapter_args=adapter_args,
            sun=(60.0, 35.0),
            extra_args=["--no-environment"],
        )
        normals_by_variant[variant] = read_f32x4(v_dir / "cap/normal.f32x4", w, h)

    # 1. Flat normal [128,128,255] must recover geometric (0,0,+1) on both halves
    flat_n = normals_by_variant["flat_normal"]
    for side, wx in (("left", -0.5), ("right", 0.5)):
        px, py, _, ok = project_world_to_pixel((wx, 1.0, 0.0), eye, target, fov, w, h)
        require(ok, f"flat_normal probe {side} out of frame")
        nv = sample_patch_median_f32x4(flat_n, w, h, int(round(px)), int(round(py)), radius=2)
        require(
            abs(nv[0]) <= 0.02 and abs(nv[1]) <= 0.02 and abs(nv[2] - 1.0) <= 0.02,
            f"flat_normal {side} expected ~(0,0,1), got {nv}",
        )

    # 2. Mirrored tangent vs no-tangent bevel probes across seam x=0
    bevel_checks = []
    for probe in mat_ref["brick_wall"]["probes"]:
        u, v = probe["uv"]
        # Left half: x in [-1, 0], u in [0, 1] -> x = -1 + u
        # Right half (mirrored): x in [0, 1], u in [1, 0] -> x = 1 - u
        wy = 2.0 * (1.0 - v)
        wx_left = -1.0 + u
        wx_right = 1.0 - u
        px_l, py_l, _, ok_l = project_world_to_pixel((wx_left, wy, 0.0), eye, target, fov, w, h)
        px_r, py_r, _, ok_r = project_world_to_pixel((wx_right, wy, 0.0), eye, target, fov, w, h)
        require(ok_l and ok_r, f"brick probe {probe['label']} out of frame")
        ix_l, iy_l = int(round(px_l)), int(round(py_l))
        ix_r, iy_r = int(round(px_r)), int(round(py_r))
        for variant in ("mirrored_tangent", "mirrored_no_tangent"):
            nb = normals_by_variant[variant]
            nl = pixel_f32x4(nb, w, h, ix_l, iy_l)
            nr = pixel_f32x4(nb, w, h, ix_r, iy_r)
            exp_l = probe["world_normal_left_half"]
            exp_r = probe["world_normal_right_half_mirrored"]
            # Check dot product >= 0.96 (allows bilinear/mip filtering near bevel edges)
            dot_l = vec3_dot(nl[:3], exp_l)
            dot_r = vec3_dot(nr[:3], exp_r)
            require(
                dot_l >= 0.95 and dot_r >= 0.95,
                f"brick {variant} {probe['label']} normal mismatch: L={nl[:3]} vs {exp_l} (dot={dot_l:.3f}), "
                f"R={nr[:3]} vs {exp_r} (dot={dot_r:.3f})",
            )
            bevel_checks.append(
                {
                    "variant": variant,
                    "label": probe["label"],
                    "dot_left": round(dot_l, 4),
                    "dot_right": round(dot_r, 4),
                }
            )

    # 3. Edge cases: degenerate UV, non-uniform scale [2,0.5,1], negative scale [-1,1,1]
    ec_dir = bw_dir / "edge_cases"
    wf_ec, _ = write_staged_world(
        ec_dir / "world",
        entities=[
            {
                "id": "brick_edge_cases",
                "asset": MAT_DIR / "brick_wall/brick_wall_edge_cases.gltf",
                "position": (0.0, 0.0, 0.0),
            }
        ],
    )
    print("[M21] capture brick_wall/edge_cases", flush=True)
    capture_view(
        world=wf_ec,
        out_dir=ec_dir / "cap",
        eye=(0.0, 1.0, 7.5),
        target=(0.0, 1.0, 0.0),
        fov=45.0,
        width=1280,
        height=720,
        channels="rgb,entity_id,normal,hdr",
        adapter_args=adapter_args,
        sun=(90.0, 30.0),
        extra_args=["--no-environment"],
    )
    ec_norm = read_f32x4(ec_dir / "cap/normal.f32x4", 1280, 720)
    ec_hdr = read_f32x4(ec_dir / "cap/hdr.f32x4", 1280, 720)
    ec_eids = read_u32(ec_dir / "cap/entity_id.u32", 1280, 720)
    ec_hdr_stats = evaluate_hdr_stats(ec_hdr, 1280, 720)
    require(ec_hdr_stats["non_finite_pixels"] == 0, f"edge_cases produced NaN/Inf: {ec_hdr_stats}")
    for i in range(1280 * 720):
        if ec_eids[i] != 0:
            o = i * 4
            nx, ny, nz = ec_norm[o], ec_norm[o + 1], ec_norm[o + 2]
            require(
                math.isfinite(nx) and math.isfinite(ny) and math.isfinite(nz),
                f"edge_cases non-finite normal at px {i}",
            )
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            require(0.95 <= ln <= 1.05, f"edge_cases non-unit normal len={ln} at px {i}")

    return {
        "flat_normal_verified": True,
        "mirrored_tangent_and_no_tangent_probes": len(bevel_checks),
        "edge_cases_finite_unit_normals": True,
    }


def _check_m21_orm_and_samplers(
    m21_dir: Path, mat_ref: dict[str, Any], adapter_args: Sequence[str]
) -> dict[str, Any]:
    # 1. ORM packed quad: check AO channel isolation (AO modulates ambient, NOT direct!)
    orm_dir = m21_dir / "orm_quad"
    w, h = 1024, 1024
    eye, target, fov = (0.0, 1.0, 3.2), (0.0, 1.0, 0.0), 42.0
    wf, _ = write_staged_world(
        orm_dir / "world",
        entities=[
            {
                "id": "orm_quad",
                "asset": MAT_DIR / "channel_spheres/orm_channels_quad.gltf",
                "position": (0.0, 0.0, 0.0),
            }
        ],
    )
    print("[M21] capture orm_channels_quad", flush=True)
    capture_view(
        world=wf,
        out_dir=orm_dir / "cap",
        eye=eye,
        target=target,
        fov=fov,
        width=w,
        height=h,
        channels=CLI_FLAGS["m21_channels"],
        adapter_args=adapter_args,
        sun=(90.0, 30.0),
        extra_args=["--no-environment"],
    )
    ao_buf = read_f32(orm_dir / "cap/ao.f32", w, h)
    direct_buf = read_f32x4(orm_dir / "cap/direct.f32x4", w, h)
    ambient_buf = read_f32x4(orm_dir / "cap/ambient.f32x4", w, h)

    # Row 0 of orm_channels_quad sweeps AO (col 0..3) at constant dielectric roughness/metallic!
    row0_blocks = [b for b in mat_ref["channel_spheres"]["orm_packed"]["blocks"] if b["row"] == 0]
    row0_ao: list[float] = []
    row0_amb: list[float] = []
    row0_dir: list[float] = []
    for blk in row0_blocks:
        u, v = blk["center_uv"]
        wx = -1.0 + 2.0 * u
        wy = 2.0 * (1.0 - v)
        px, py, _, ok = project_world_to_pixel((wx, wy, 0.0), eye, target, fov, w, h)
        require(ok, f"ORM block ({blk['row']},{blk['col']}) out of frame")
        ix, iy = int(round(px)), int(round(py))
        ao_val = float(ao_buf[iy * w + ix])
        exp_ao = blk["effective_with_factors"]["ao"]
        require(
            abs(ao_val - exp_ao) <= 0.02,
            f"ORM block ({blk['row']},{blk['col']}) AO {ao_val:.4f} != expected {exp_ao:.4f}",
        )
        d_med = sample_patch_median_f32x4(direct_buf, w, h, ix, iy, radius=2)
        a_med = sample_patch_median_f32x4(ambient_buf, w, h, ix, iy, radius=2)
        row0_ao.append(ao_val)
        row0_amb.append(0.2126 * a_med[0] + 0.7152 * a_med[1] + 0.0722 * a_med[2])
        row0_dir.append(0.2126 * d_med[0] + 0.7152 * d_med[1] + 0.0722 * d_med[2])

    # Ambient MUST strictly increase with AO while direct lighting remains invariant!
    for i in range(1, len(row0_ao)):
        require(row0_amb[i] > row0_amb[i - 1], f"AO did not increase ambient across row 0: {row0_amb}")
    dir_span = (max(row0_dir) - min(row0_dir)) / max(1e-6, max(row0_dir))
    require(dir_span <= 0.02, f"AO leaked into direct light (span={dir_span:.4f}): {row0_dir}")

    # 2. Multi-UV & Independent Sampler Matrix
    uv_dir = m21_dir / "uv_sampler_matrix"
    uw, uh = 1600, 480
    u_eye, u_target, u_fov = (0.0, 0.5, 5.2), (0.0, 0.5, 0.0), 28.0
    wf_uv, _ = write_staged_world(
        uv_dir / "world",
        entities=[
            {
                "id": "uv_matrix",
                "asset": MAT_DIR / "channel_spheres/uv_sampler_matrix.gltf",
                "position": (0.0, 0.0, 0.0),
            }
        ],
    )
    print("[M21] capture uv_sampler_matrix", flush=True)
    capture_view(
        world=wf_uv,
        out_dir=uv_dir / "cap",
        eye=u_eye,
        target=u_target,
        fov=u_fov,
        width=uw,
        height=uh,
        channels="rgb,entity_id,albedo,ao",
        adapter_args=adapter_args,
        sun=(90.0, 30.0),
        extra_args=["--no-environment"],
    )
    uv_alb = read_f32x4(uv_dir / "cap/albedo.f32x4", uw, uh)
    uv_ao = read_f32(uv_dir / "cap/ao.f32", uw, uh)

    quad_x_ranges = [
        ("repeat_nearest", -3.0, -2.0),
        ("clamp_nearest", -1.75, -0.75),
        ("mirrored_linear", -0.5, 0.5),
        ("repeat_trilinear_mip0", 0.75, 1.75),
    ]
    uv_checks = 0
    for sp in mat_ref["channel_spheres"]["uv_sampler_matrix"]["sampler_probes"]:
        u0, v0 = sp["probe_uv0"]
        # uv0 spans [-0.5, 1.5] linearly across each 1m quad
        tu = (u0 - (-0.5)) / 2.0
        tv = (v0 - (-0.5)) / 2.0
        wy = 1.0 - tv
        if "edge_75_25" in sp["label"]:
            # Sub-texel edge probes require magnification (>1 px/texel) to isolate
            # hardware NEAREST vs LINEAR (75%/25% blend) and mip-0 trilinear behavior.
            mw_mag, mh_mag = 256, 256
            for key, x0, x1 in quad_x_ranges:
                wx = x0 + tu * (x1 - x0)
                mag_dir = uv_dir / f"mag_{sp['label']}_{key}"
                capture_view(
                    world=wf_uv,
                    out_dir=mag_dir,
                    eye=(wx, wy, 0.5),
                    target=(wx, wy, 0.0),
                    fov=2.0,
                    width=mw_mag,
                    height=mh_mag,
                    channels="albedo",
                    adapter_args=adapter_args,
                    sun=(90.0, 30.0),
                    extra_args=["--no-environment"],
                )
                mag_alb = read_f32x4(mag_dir / "albedo.f32x4", mw_mag, mh_mag)
                got = pixel_f32x4(mag_alb, mw_mag, mh_mag, mw_mag // 2, mh_mag // 2)
                ref = sp[key]["decoded_linear_rgba"]
                for c in range(3):
                    require(
                        abs(got[c] - ref[c]) <= 0.02,
                        f"uv_sampler magnified {sp['label']} {key}[{c}] {got[c]:.4f} != {ref[c]:.4f}",
                    )
                uv_checks += 1
            continue

        for key, x0, x1 in quad_x_ranges:
            wx = x0 + tu * (x1 - x0)
            px, py, _, ok = project_world_to_pixel((wx, wy, 0.0), u_eye, u_target, u_fov, uw, uh)
            require(ok, f"uv_sampler probe {sp['label']} {key} out of frame")
            ix = min(uw - 1, max(0, int(round(px - 0.5))))
            iy = min(uh - 1, max(0, int(round(py - 0.5))))
            got = pixel_f32x4(uv_alb, uw, uh, ix, iy)
            ref = sp[key]["decoded_linear_rgba"]
            for c in range(3):
                require(
                    abs(got[c] - ref[c]) <= 0.03,
                    f"uv_sampler {sp['label']} {key}[{c}] {got[c]:.4f} != {ref[c]:.4f}",
                )
            uv_checks += 1

    # Quad 4 (x in [2.0, 3.0]): baseColorTexture uses TEXCOORD_1, occlusionTexture uses TEXCOORD_1
    uv1_checks = 0
    for qp in mat_ref["channel_spheres"]["uv_sampler_matrix"]["uv_set_swap_probes_quad4"]:
        u0, v0 = qp["texcoord_0"]
        # (u0, v0) in {0.25, 0.75} sits on the exact 4x4 mosaic cell corner (floor(u1*256), floor(v1*256)).
        # Shift +0.05 inside (u1, v1) = (1 - v0, u0) -> (u0 + 0.05, v0 - 0.05) to land dead center in the cell.
        wx = 2.0 + (u0 + 0.05)
        wy = 1.0 - (v0 - 0.05)
        px, py, _, ok = project_world_to_pixel((wx, wy, 0.0), u_eye, u_target, u_fov, uw, uh)
        require(ok, f"quad4 UV1 probe {qp['label']} out of frame")
        ix = min(uw - 1, max(0, int(round(px - 0.5))))
        iy = min(uh - 1, max(0, int(round(py - 0.5))))
        got_alb = pixel_f32x4(uv_alb, uw, uh, ix, iy)
        ref_alb = qp["baseColorTexture_texCoord1"]["decoded_linear_rgba"]
        wrong_alb = qp["baseColorTexture_if_wrongly_uv0"]["decoded_linear_rgba"]
        err_right = max(abs(got_alb[c] - ref_alb[c]) for c in range(3))
        err_wrong = max(abs(got_alb[c] - wrong_alb[c]) for c in range(3))
        require(
            err_right <= 0.03 and err_right < err_wrong,
            f"quad4 {qp['label']} UV1 baseColor mismatch: got={got_alb[:3]} ref={ref_alb[:3]} wrong_uv0={wrong_alb[:3]}",
        )
        got_ao = float(uv_ao[iy * uw + ix])
        ref_ao = qp["occlusionTexture_texCoord1"]["decoded_linear_rgba"][0]
        require(abs(got_ao - ref_ao) <= 0.03, f"quad4 {qp['label']} UV1 AO {got_ao:.4f} != {ref_ao:.4f}")
        uv1_checks += 1

    return {
        "ao_row0_values": [round(v, 4) for v in row0_ao],
        "ao_modulates_ambient_only": True,
        "direct_relative_span_across_ao_sweep": round(dir_span, 5),
        "sampler_probes_verified": uv_checks,
        "uv1_swap_probes_verified": uv1_checks,
    }


def _check_m21_emissive_and_mask(
    m21_dir: Path, mat_ref: dict[str, Any], adapter_args: Sequence[str]
) -> dict[str, Any]:
    # 1. Emissive HDR sign with sun below horizon (zero direct sunlight)
    em_dir = m21_dir / "emissive_sign_night"
    ew, eh = 1024, 512
    e_eye, e_target, e_fov = (0.0, 0.45, 2.2), (0.0, 0.45, 0.04), 35.0
    wf_em, _ = write_staged_world(
        em_dir / "world",
        entities=[
            {
                "id": "emissive_sign",
                "asset": MAT_DIR / "emissive_and_mask/emissive_sign_hdr.gltf",
                "position": (0.0, 0.0, 0.0),
            }
        ],
        sun_azimuth_deg=90.0,
        sun_elevation_deg=-45.0,
    )
    print("[M21] capture emissive_sign_hdr (sun below horizon)", flush=True)
    capture_view(
        world=wf_em,
        out_dir=em_dir / "cap",
        eye=e_eye,
        target=e_target,
        fov=e_fov,
        width=ew,
        height=eh,
        channels="rgb,entity_id,hdr,direct,emissive",
        adapter_args=adapter_args,
        sun=(90.0, -45.0),
        extra_args=["--no-environment"],
    )
    em_hdr = read_f32x4(em_dir / "cap/hdr.f32x4", ew, eh)
    em_emit = read_f32x4(em_dir / "cap/emissive.f32x4", ew, eh)
    em_dir_buf = read_f32x4(em_dir / "cap/direct.f32x4", ew, eh)

    em_blocks_verified = 0
    for blk in mat_ref["emissive_and_mask"]["emissive_sign"]["calibrated_blocks"]:
        u, v = blk["center_uv"]
        # Panel local bounds: x in [-0.7, 0.7], y in [0.1, 0.8], z = 0.04
        wx = -0.7 + 1.4 * u
        wy = 0.8 - 0.7 * v
        px, py, _, ok = project_world_to_pixel((wx, wy, 0.04), e_eye, e_target, e_fov, ew, eh)
        require(ok, f"emissive block {blk['label']} out of frame")
        ix, iy = int(round(px)), int(round(py))
        got_em = sample_patch_median_f32x4(em_emit, ew, eh, ix, iy, radius=2)
        got_hdr = sample_patch_median_f32x4(em_hdr, ew, eh, ix, iy, radius=2)
        got_dir = sample_patch_median_f32x4(em_dir_buf, ew, eh, ix, iy, radius=2)
        ref_em = blk["expected_emissive_linear_hdr_3x"]
        require(max(got_dir[:3]) <= 1e-4, f"expected zero direct sun on night sign: {got_dir}")
        for c in range(3):
            require(
                abs(got_em[c] - ref_em[c]) <= max(0.02, 0.02 * ref_em[c]),
                f"emissive block {blk['label']}[{c}] {got_em[c]:.4f} != {ref_em[c]:.4f}",
            )
            require(got_hdr[c] >= ref_em[c] - 0.03, f"emissive missing from HDR: {got_hdr} vs {ref_em}")
        em_blocks_verified += 1

    # 2. alphaMode: MASK cutout_fence + cutout_backdrop across Indexed, Mesh Shaders, and DXR
    mk_dir = m21_dir / "cutout_mask"
    mw, mh = 1024, 1024
    # Eye at y=0.7 keeps ray through low exact-threshold strip (y=0.1736 at z=0) hitting backdrop (y>=0 at z=-1).
    m_eye, m_target, m_fov = (0.0, 0.7, 3.2), (0.0, 0.7, 0.0), 48.0
    wf_mk, _ = write_staged_world(
        mk_dir / "world",
        entities=[
            {
                "id": "cutout_fence",
                "asset": MAT_DIR / "emissive_and_mask/cutout_fence.gltf",
                "position": (0.0, 0.0, 0.0),
            },
            {
                "id": "cutout_backdrop",
                "asset": MAT_DIR / "emissive_and_mask/cutout_backdrop.gltf",
                "position": (0.0, 0.0, 0.0),
            },
        ],
        sun_azimuth_deg=90.0,
        sun_elevation_deg=15.0,
    )

    path_configs = [
        ("indexed_csm", ["--shadows", "--no-environment"]),
        ("mesh_shaders_csm", ["--mesh-shaders", "--shadows", "--no-environment"]),
        ("dxr_inline", ["--dxr", "--shadows", "--no-environment"]),
    ]
    cutout_ref = mat_ref["emissive_and_mask"]["cutout_fence"]
    all_probes = cutout_ref["main_lattice_probes"] + cutout_ref["exact_threshold_0_6_probes"]
    path_buffers: dict[str, tuple[array.array, array.array, dict[str, Any]]] = {}
    path_results: dict[str, Any] = {}

    for pname, extra in path_configs:
        cdir = mk_dir / pname
        print(f"[M21] capture cutout_mask/{pname}", flush=True)
        rep = capture_view(
            world=wf_mk,
            out_dir=cdir,
            eye=m_eye,
            target=m_target,
            fov=m_fov,
            width=mw,
            height=mh,
            channels="rgb,entity_id,depth,direct,hdr",
            adapter_args=adapter_args,
            sun=(90.0, 15.0),
            extra_args=extra,
        )
        eids = read_u32(cdir / "entity_id.u32", mw, mh)
        depths = read_f32(cdir / "depth_m.f32", mw, mh)
        direct_b = read_f32x4(cdir / "direct.f32x4", mw, mh)
        # Resolve short_id -> entity_id mapping from report or draws.json
        mapping = rep.get("short_id_to_entity") or {}
        if not mapping and (cdir / "draws.json").is_file():
            mapping = read_json(cdir / "draws.json").get("short_id_to_entity", {})
        inv_map = {v: int(k) for k, v in mapping.items()}
        fence_sid = inv_map.get("cutout_fence")
        back_sid = inv_map.get("cutout_backdrop")
        require(fence_sid and back_sid, f"{pname} missing fence/backdrop short IDs in {mapping}")

        for probe in all_probes:
            wxyz = probe["fence_world_xyz"]
            px, py, _, ok = project_world_to_pixel(wxyz, m_eye, m_target, m_fov, mw, mh)
            require(ok, f"cutout probe {probe['label']} out of frame")
            ix, iy = int(round(px)), int(round(py))
            sid = int(eids[iy * mw + ix])
            d_m = float(depths[iy * mw + ix])
            if probe["expected"] == "keep":
                require(
                    sid == fence_sid and abs(d_m - 3.2) < 0.05,
                    f"{pname} {probe['label']} expected KEEP fence(sid={fence_sid}, d~3.2m), got sid={sid}, d={d_m:.4f}m",
                )
            else:
                require(
                    sid == back_sid and abs(d_m - 4.2) < 0.05,
                    f"{pname} {probe['label']} expected DISCARD->backdrop(sid={back_sid}, d~4.2m), got sid={sid}, d={d_m:.4f}m",
                )

        # Shadow / DXR pass-through check on backdrop:
        # Sun from +Z elev 15° casts fence shadow slightly downward onto backdrop (z=-1).
        # Compare direct radiance on backdrop directly behind an open hole vs behind a solid picket!
        hole_p = next(p for p in cutout_ref["main_lattice_probes"] if p["label"] == "open_hole_center")
        solid_p = next(p for p in cutout_ref["main_lattice_probes"] if p["label"] == "solid_vertical_picket")
        # Offset Y slightly downward along -sun_y/sun_z * 1.0m = -tan(15°) = -0.268m onto backdrop z=-1
        dy_shadow = -math.tan(math.radians(15.0)) * 1.0
        # A backdrop point at (x, y_hole + dy_shadow, -1) has its sun ray pass through (x, y_hole, 0).
        hx, hy, _, _ = project_world_to_pixel(
            (hole_p["fence_world_xyz"][0], hole_p["fence_world_xyz"][1] + dy_shadow, -1.0),
            m_eye, m_target, m_fov, mw, mh,
        )
        d_hole = pixel_f32x4(direct_b, mw, mh, int(math.floor(hx)), int(math.floor(hy)))
        hole_dir_lum = 0.2126 * d_hole[0] + 0.7152 * d_hole[1] + 0.0722 * d_hole[2]
        require(
            hole_dir_lum > 0.01,
            f"{pname} backdrop behind open cutout hole received zero direct light (shadow did not pass through MASK): {d_hole}",
        )

        # Also check DXR path actually active when requested
        if pname == "dxr_inline":
            pinfo = rep.get("path") or {}
            require(pinfo.get("dxr") is True, f"DXR path was not active on dxr_inline run: {pinfo}")
        if pname == "mesh_shaders_csm":
            pinfo = rep.get("path") or {}
            require(pinfo.get("mesh_shaders") is True, f"Mesh Shaders not active: {pinfo}")

        path_buffers[pname] = (eids, depths, rep)
        path_results[pname] = {
            "probes_passed": len(all_probes),
            "hole_backdrop_direct_luminance": round(hole_dir_lum, 5),
            "path": rep.get("path"),
        }

    # Exact Indexed vs Mesh Shader coverage & depth parity on alpha-MASK cutout fence!
    idx_ids, idx_depth, _ = path_buffers["indexed_csm"]
    ms_ids, ms_depth, _ = path_buffers["mesh_shaders_csm"]
    require(idx_ids == ms_ids, "Indexed vs Mesh Shader entity_id parity failed on cutout_fence!")
    max_depth_diff = max(abs(a - b) for a, b in zip(idx_depth, ms_depth))
    require(max_depth_diff <= 1e-5, f"Indexed vs Mesh Shader depth parity failed: max_diff={max_depth_diff}")

    # Dedicated shadow-cast test: angled view of backdrop behind fence verifying BOTH lit (through hole)
    # and shadowed (behind solid picket) regions exist on the backdrop for CSM and DXR!
    shadow_results: dict[str, Any] = {}
    for pname, extra in (("csm_shadow", ["--shadows", "--no-environment"]), ("dxr_shadow", ["--dxr", "--shadows", "--no-environment"])):
        sdir = mk_dir / pname
        # Camera to the side looking directly at the backdrop at z=-1 while sun shines through fence at z=0
        s_eye, s_target, s_fov = (2.1, 1.15, 0.8), (0.0, 0.9, -1.0), 42.0
        rep = capture_view(
            world=wf_mk,
            out_dir=sdir,
            eye=s_eye,
            target=s_target,
            fov=s_fov,
            width=800,
            height=800,
            channels="rgb,entity_id,direct",
            adapter_args=adapter_args,
            sun=(90.0, 15.0),
            extra_args=extra,
        )
        s_dir = read_f32x4(sdir / "direct.f32x4", 800, 800)
        # Project backdrop point lit through open_hole_center (0.002, 1.173 + dy_shadow, -1.0)
        # and backdrop point shadowed by solid_vertical_picket (-0.334, 1.173 + dy_shadow, -1.0)
        lit_pt = (hole_p["fence_world_xyz"][0], hole_p["fence_world_xyz"][1] + dy_shadow, -1.0)
        shd_pt = (solid_p["fence_world_xyz"][0], solid_p["fence_world_xyz"][1] + dy_shadow, -1.0)
        lx, ly, _, ok_l = project_world_to_pixel(lit_pt, s_eye, s_target, s_fov, 800, 800)
        sx, sy, _, ok_s = project_world_to_pixel(shd_pt, s_eye, s_target, s_fov, 800, 800)
        require(ok_l and ok_s, f"{pname} shadow test points out of frame")
        lit_v = sample_patch_median_f32x4(s_dir, 800, 800, int(round(lx)), int(round(ly)), radius=2)
        shd_v = sample_patch_median_f32x4(s_dir, 800, 800, int(round(sx)), int(round(sy)), radius=2)
        lit_lum = 0.2126 * lit_v[0] + 0.7152 * lit_v[1] + 0.0722 * lit_v[2]
        shd_lum = 0.2126 * shd_v[0] + 0.7152 * shd_v[1] + 0.0722 * shd_v[2]
        require(
            lit_lum > shd_lum * 3.0 and lit_lum > 0.02,
            f"{pname} alpha-MASK shadow contrast failed: lit_through_hole={lit_lum:.5f}, shadowed_by_picket={shd_lum:.5f}",
        )
        shadow_results[pname] = {
            "lit_through_hole_direct_lum": round(lit_lum, 5),
            "shadowed_by_picket_direct_lum": round(shd_lum, 5),
            "path": rep.get("path"),
        }

    return {
        "emissive_night_blocks_verified": em_blocks_verified,
        "mask_paths": path_results,
        "indexed_vs_mesh_shader_id_exact": True,
        "indexed_vs_mesh_shader_max_depth_diff": max_depth_diff,
        "mask_shadow_passthrough": shadow_results,
    }


def run_m21_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    """M21: negative fixtures, geometry reuse, mirrored brick, ORM/samplers, emissive + MASK."""
    m21_dir = out / "m21"
    m21_dir.mkdir(parents=True, exist_ok=True)
    mat_ref = read_json(MAT_REF_JSON)

    neg = _check_m21_negative_fixtures(m21_dir, mat_ref)
    reuse_brick = _check_m21_geometry_reuse_pair(
        m21_dir / "reuse_brick",
        "brick_wall",
        MAT_DIR / "brick_wall/brick_wall_mirrored_tangent.gltf",
        MAT_DIR / "brick_wall/brick_wall_retextured.gltf",
    )
    reuse_m23 = _check_m21_geometry_reuse_pair(
        m21_dir / "reuse_m23_panel",
        "m23_matte_panel",
        PROPS_DIR / "prop_m23_matte_panel.gltf",
        PROPS_DIR / "prop_m23_matte_panel_faulty_roughness.gltf",
    )
    brick = _check_m21_brick_wall(m21_dir, mat_ref, adapter_args)
    orm_uv = _check_m21_orm_and_samplers(m21_dir, mat_ref, adapter_args)
    em_mask = _check_m21_emissive_and_mask(m21_dir, mat_ref, adapter_args)

    result = {
        "passed": True,
        "negative_fixtures": neg,
        "geometry_reuse": [reuse_brick, reuse_m23],
        "brick_wall": brick,
        "orm_and_samplers": orm_uv,
        "emissive_and_mask": em_mask,
    }
    save_json(m21_dir / "m21_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 3: M22 Bistro + LookDev & Pure-Texture Sun-Invariance Gate
# ---------------------------------------------------------------------------

def _load_bistro_views() -> tuple[Path, dict[str, dict[str, Any]]]:
    world_file = BISTRO_EXAMPLE_DIR / "world.vworld"
    views_file = BISTRO_EXAMPLE_DIR / "views.json"
    require(world_file.is_file(), f"missing Bistro world: {world_file} (expected from v04-bistro-scene)")
    require(views_file.is_file(), f"missing Bistro views.json: {views_file}")
    raw = read_json(views_file)
    views_by_name: dict[str, dict[str, Any]] = {}
    items = raw if isinstance(raw, list) else raw.get("views", list(raw.values()))
    for item in items:
        if isinstance(item, dict):
            name = item.get("name") or item.get("camera_id") or item.get("view_id")
            if name:
                views_by_name[name] = item
    for req_name in (
        "bistro_overview",
        "bistro_eaves_facade",
        "bistro_street_corner",
        "bistro_lookdev_closeup",
    ):
        require(req_name in views_by_name, f"views.json missing required Bistro camera '{req_name}'")
    return world_file, views_by_name


def _extract_camera_params(view_spec: dict[str, Any]) -> tuple[list[float], list[float], float, int, int]:
    cam = view_spec.get("perspective_camera") or view_spec.get("camera") or view_spec
    eye = cam.get("eye") or cam.get("position")
    if isinstance(eye, dict):
        eye = [eye["x"], eye["y"], eye["z"]]
    target = cam.get("target")
    if isinstance(target, dict):
        target = [target["x"], target["y"], target["z"]]
    fov = float(cam.get("fov_y_deg") or cam.get("vertical_fov_deg") or cam.get("fov") or 50.0)
    width = int(view_spec.get("width", 1920))
    height = int(view_spec.get("height", 1080))
    return list(eye), list(target), fov, width, height


def run_m22_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    """M22: 4 Bistro fixed views + pure-texture 0.0 sun-delta + LookDev exposure/sun/FXAA sweep."""
    m22_dir = out / "m22"
    m22_dir.mkdir(parents=True, exist_ok=True)
    world_file, views_by_name = _load_bistro_views()
    budget_args = [CLI_FLAGS["gpu_budget_flag"], str(CLI_FLAGS["bistro_gpu_budget_bytes"])]

    # 1. Capture all 4 fixed Bistro views in PBR mode
    fixed_views: dict[str, Any] = {}
    for vname in (
        "bistro_overview",
        "bistro_eaves_facade",
        "bistro_street_corner",
        "bistro_lookdev_closeup",
    ):
        eye, target, fov, w, h = _extract_camera_params(views_by_name[vname])
        cap_dir = m22_dir / "views" / vname
        print(f"[M22] capture {vname} ({w}x{h})", flush=True)
        rep = capture_view(
            world=world_file,
            out_dir=cap_dir,
            eye=eye,
            target=target,
            fov=fov,
            width=w,
            height=h,
            channels=CLI_FLAGS["m22_channels"],
            adapter_args=adapter_args,
            sun=(222.0, 58.0),
            extra_args=["--physical-sky", "--shadows", CLI_FLAGS["fxaa_flag"], *budget_args],
            timeout=600,
        )
        hdr = read_f32x4(cap_dir / "hdr.f32x4", w, h)
        stats = evaluate_hdr_stats(hdr, w, h)
        require(
            stats["non_finite_pixels"] == 0 and stats["non_black_fraction"] > 0.25,
            f"M22 {vname} failed non-black/non-NaN check: {stats}",
        )
        fixed_views[vname] = {
            "width": w,
            "height": h,
            "rgb_png": str((cap_dir / "rgb.png").relative_to(out)),
            "rgb_sha256": sha256_file(cap_dir / "rgb.png"),
            "hdr_stats": stats,
            "path": rep.get("path"),
        }

    # 1b. Verify KDL entity rotations are honored by `city capture` on bistro_lookdev_closeup:
    # prop_m23_matte_panel has yaw=-105.5 deg so its front face (+Z rotated -> (-0.964, 0, -0.267))
    # must face the camera at m23_panel_pick (1457, 561), NOT stay unrotated (0, 0, -1).
    bistro_queries = read_json(BISTRO_EXAMPLE_DIR / "queries.json")
    mp = bistro_queries["m23_panel_pick"]
    close_dir = m22_dir / "views/bistro_lookdev_closeup"
    close_norm = read_f32x4(close_dir / "normal.f32x4", mp["width"], mp["height"])
    close_alb = read_f32x4(close_dir / "albedo.f32x4", mp["width"], mp["height"])
    n_panel = sample_patch_median_f32x4(close_norm, mp["width"], mp["height"], int(mp["x"]), int(mp["y"]), radius=2)
    alb_panel = sample_patch_median_f32x4(close_alb, mp["width"], mp["height"], int(mp["x"]), int(mp["y"]), radius=2)
    expected_front_n = (-0.96363, 0.0, -0.26724)
    n_dot = vec3_dot(n_panel[:3], expected_front_n)
    require(
        n_dot >= 0.90,
        f"M22 bistro_lookdev_closeup prop_m23_matte_panel normal {n_panel[:3]} does not face camera "
        f"(expected ~{expected_front_n}, dot={n_dot:.3f}) — check KDL rotation wiring in city capture!",
    )
    # Front calibrated matte face albedo sRGB [156,152,146] -> linear ~[0.332,0.314,0.287], NOT dark back housing (<0.08)
    require(
        alb_panel[0] >= 0.20 and alb_panel[1] >= 0.20,
        f"M22 bistro_lookdev_closeup hit dark back housing instead of front panel face: albedo={alb_panel[:3]}",
    )
    fixed_views["bistro_lookdev_closeup"]["m23_panel_rotation_check"] = {
        "pixel": [int(mp["x"]), int(mp["y"])],
        "normal": [round(v, 4) for v in n_panel[:3]],
        "dot_expected_front": round(n_dot, 4),
        "albedo_linear": [round(v, 4) for v in alb_panel[:3]],
    }

    # 2. Pure-texture sun-invariance check (0.0 pixel delta across 2 sun angles!)
    pt_eye, pt_target, pt_fov, pw, ph = _extract_camera_params(views_by_name["bistro_street_corner"])
    pt_flag = [CLI_FLAGS["shading_mode_flag"], CLI_FLAGS["shading_mode_pure_texture"]]
    pt_a_dir = m22_dir / "pure_texture_sun_a"
    pt_b_dir = m22_dir / "pure_texture_sun_b"
    print("[M22] capture pure_texture sun A (45,45) vs sun B (225,20)", flush=True)
    capture_view(
        world=world_file,
        out_dir=pt_a_dir,
        eye=pt_eye,
        target=pt_target,
        fov=pt_fov,
        width=pw,
        height=ph,
        channels="rgb,entity_id",
        adapter_args=adapter_args,
        sun=(45.0, 45.0),
        extra_args=[*pt_flag, "--no-environment", *budget_args],
        timeout=600,
    )
    capture_view(
        world=world_file,
        out_dir=pt_b_dir,
        eye=pt_eye,
        target=pt_target,
        fov=pt_fov,
        width=pw,
        height=ph,
        channels="rgb,entity_id",
        adapter_args=adapter_args,
        sun=(225.0, 20.0),
        extra_args=[*pt_flag, "--no-environment", *budget_args],
        timeout=600,
    )
    _, _, pt_a_rgba = read_png_rgba8(pt_a_dir / "rgb.png")
    _, _, pt_b_rgba = read_png_rgba8(pt_b_dir / "rgb.png")
    pt_diff = image_diff_stats(pt_a_rgba, pt_b_rgba, pw, ph, diff_png_out=m22_dir / "diff_pure_texture_sun.png")
    require(
        pt_diff["max_abs_delta"] == 0 and pt_diff["changed_pixels"] == 0,
        f"M22 pure-texture mode changed with sun direction! {pt_diff}",
    )

    # 3. LookDev closeup sweep: exposure 0.5x/1x/2x, 2 sun angles, FXAA on vs off
    ld_eye, ld_target, ld_fov, lw, lh = _extract_camera_params(views_by_name["bistro_lookdev_closeup"])
    ld_dir = m22_dir / "lookdev_sweep"
    exposure_sweep: dict[str, Any] = {}
    exp_rgbs: dict[float, bytearray] = {}
    for exp in M20_EXPOSURES:
        tag = f"exp_{exp:.1f}x".replace(".", "_")
        cdir = ld_dir / tag
        print(f"[M22] LookDev closeup {tag}", flush=True)
        capture_view(
            world=world_file,
            out_dir=cdir,
            eye=ld_eye,
            target=ld_target,
            fov=ld_fov,
            width=lw,
            height=lh,
            channels="rgb,hdr",
            adapter_args=adapter_args,
            sun=(222.0, 58.0),
            exposure=exp,
            extra_args=["--physical-sky", "--shadows", *budget_args],
            timeout=600,
        )
        _, _, rgba = read_png_rgba8(cdir / "rgb.png")
        exp_rgbs[exp] = rgba
        mean_luma = sum(
            0.2126 * rgba[i] + 0.7152 * rgba[i + 1] + 0.0722 * rgba[i + 2]
            for i in range(0, len(rgba), 4)
        ) / (lw * lh)
        exposure_sweep[str(exp)] = {
            "mean_srgb_luma": round(mean_luma, 3),
            "rgb_png": str((cdir / "rgb.png").relative_to(out)),
        }
    require(
        exposure_sweep["0.5"]["mean_srgb_luma"]
        < exposure_sweep["1.0"]["mean_srgb_luma"]
        < exposure_sweep["2.0"]["mean_srgb_luma"],
        f"M22 LookDev exposure sweep not monotonic: {exposure_sweep}",
    )

    # Two sun angles (both raycast-verified unshadowed on Bistro LookDev plaza)
    sun_b_dir = ld_dir / "sun_angle_b"
    print("[M22] LookDev closeup sun_angle_b (232,48)", flush=True)
    capture_view(
        world=world_file,
        out_dir=sun_b_dir,
        eye=ld_eye,
        target=ld_target,
        fov=ld_fov,
        width=lw,
        height=lh,
        channels="rgb",
        adapter_args=adapter_args,
        sun=(232.0, 48.0),
        exposure=1.0,
        extra_args=["--physical-sky", "--shadows", *budget_args],
        timeout=600,
    )
    _, _, sun_b_rgba = read_png_rgba8(sun_b_dir / "rgb.png")
    sun_diff = image_diff_stats(exp_rgbs[1.0], sun_b_rgba, lw, lh, diff_png_out=ld_dir / "diff_sun_a_vs_b.png")
    require(sun_diff["changed_pixels"] > (lw * lh) * 0.05, f"M22 sun sweep barely changed LookDev image: {sun_diff}")

    # FXAA on vs off
    fxaa_on_dir = ld_dir / "fxaa_on"
    print("[M22] LookDev closeup fxaa_on", flush=True)
    capture_view(
        world=world_file,
        out_dir=fxaa_on_dir,
        eye=ld_eye,
        target=ld_target,
        fov=ld_fov,
        width=lw,
        height=lh,
        channels="rgb",
        adapter_args=adapter_args,
        sun=(222.0, 58.0),
        exposure=1.0,
        extra_args=["--physical-sky", "--shadows", CLI_FLAGS["fxaa_flag"], *budget_args],
        timeout=600,
    )
    _, _, fxaa_on_rgba = read_png_rgba8(fxaa_on_dir / "rgb.png")
    fxaa_diff = image_diff_stats(exp_rgbs[1.0], fxaa_on_rgba, lw, lh, diff_png_out=ld_dir / "diff_fxaa_off_vs_on.png")
    require(fxaa_diff["changed_pixels"] > 0, "M22 FXAA on vs off produced identical pixels!")

    # Optional HDRI IBL check on LookDev closeup (verifies metal sphere & specular env reflections)
    hdri_diff: dict[str, Any] = {"skipped": True}
    hdri_path = Path(CLI_FLAGS["default_hdri"])
    if hdri_path.is_file():
        hdri_dir = ld_dir / "hdri_ibl"
        print(f"[M22] LookDev closeup hdri_ibl ({hdri_path.name})", flush=True)
        capture_view(
            world=world_file,
            out_dir=hdri_dir,
            eye=ld_eye,
            target=ld_target,
            fov=ld_fov,
            width=lw,
            height=lh,
            channels="rgb,hdr",
            adapter_args=adapter_args,
            sun=(222.0, 58.0),
            exposure=1.0,
            extra_args=["--physical-sky", "--shadows", CLI_FLAGS["fxaa_flag"], CLI_FLAGS["hdri_flag"], str(hdri_path), *budget_args],
            timeout=600,
        )
        _, _, hdri_rgba = read_png_rgba8(hdri_dir / "rgb.png")
        hdri_hdr = read_f32x4(hdri_dir / "hdr.f32x4", lw, lh)
        hdri_stats = evaluate_hdr_stats(hdri_hdr, lw, lh)
        require(hdri_stats["non_finite_pixels"] == 0, f"M22 HDRI IBL produced NaN/Inf: {hdri_stats}")
        hdri_diff = image_diff_stats(fxaa_on_rgba, hdri_rgba, lw, lh, diff_png_out=ld_dir / "diff_hdri_ibl.png")
        hdri_diff["hdri_file"] = hdri_path.name
        hdri_diff["hdr_stats"] = hdri_stats
        require(hdri_diff["changed_pixels"] > 0, "M22 HDRI IBL had zero effect on LookDev closeup!")

    result = {
        "passed": True,
        "fixed_views": fixed_views,
        "pure_texture_sun_invariance": pt_diff,
        "lookdev_exposure_sweep": exposure_sweep,
        "lookdev_sun_sweep_diff": sun_diff,
        "lookdev_fxaa_diff": fxaa_diff,
        "lookdev_hdri_ibl_diff": hdri_diff,
    }
    save_json(m22_dir / "m22_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 4: M23 Agent MCP Pixel-Trace, Fault Repair, Undo & Bistro Perf Gate
# ---------------------------------------------------------------------------

def _stage_mutable_bistro_copy(dest_dir: Path) -> tuple[Path, Path]:
    """Copy examples/bistro_lookdev into dest_dir rewriting KDL asset paths relative to world_dir."""
    require(BISTRO_EXAMPLE_DIR.is_dir(), f"missing {BISTRO_EXAMPLE_DIR}")
    shutil.copytree(BISTRO_EXAMPLE_DIR, dest_dir)
    # KDL asset paths inside layers/*.vlayer resolve relative to world_dir (crates/vectis-world/src/assets.rs)
    layers_dir = dest_dir / "layers"
    for vlayer in layers_dir.glob("*.vlayer"):
        text = vlayer.read_text(encoding="utf-8")
        out_lines = []
        for line in text.splitlines(keepends=True):
            if "asset " in line and '"' in line:
                parts = line.split('"')
                if len(parts) >= 3 and not parts[1].startswith("builtin:"):
                    orig_target = (BISTRO_EXAMPLE_DIR / parts[1]).resolve()
                    require(orig_target.exists(), f"missing asset {orig_target} referenced by {vlayer}")
                    parts[1] = _kdl_rel_path(dest_dir, orig_target)
                    line = '"'.join(parts)
            out_lines.append(line)
        vlayer.write_text("".join(out_lines), encoding="utf-8")
    return dest_dir / "world_m23_fault.vworld", layers_dir / "m23_fault_override.vlayer"


def _run_m23_agent_repair(out: Path, adapter_luid_obj: dict[str, int]) -> dict[str, Any]:
    m23_dir = out / "m23"
    m23_dir.mkdir(parents=True, exist_ok=True)
    world_copy_dir = m23_dir / "editable_bistro"
    fault_world, override_layer = _stage_mutable_bistro_copy(world_copy_dir)
    original_override_text = override_layer.read_text(encoding="utf-8")

    queries = read_json(world_copy_dir / "queries.json")
    views_raw = read_json(world_copy_dir / "views.json")
    views_by_name = {
        (v.get("name") or v.get("camera_id")): v
        for v in (views_raw if isinstance(views_raw, list) else views_raw.get("views", []))
        if isinstance(v, dict)
    }
    build_dir = m23_dir / "build"
    snap_root = m23_dir / "snapshots"
    adapter_obj = {"mode": "luid", "luid": adapter_luid_obj}
    rendering_opts = {"shadows": True, "physical_sky": True}

    def pick_view_req(name: str) -> dict[str, Any]:
        spec = dict(views_by_name[name])
        spec.setdefault("channels", ["rgb", "entity_id", "depth"])
        return spec

    view_list = [pick_view_req("bistro_street_corner"), pick_view_req("bistro_lookdev_closeup")]

    with mcp_session(m23_dir / "mcp_logs", timeout_secs=600.0) as call:
        # Step 1: Faulty baseline validate -> build -> session_run
        print("[M23] Step 1: faulty baseline MCP validate/build/session_run", flush=True)
        val1 = call("world_validate", world_file=str(fault_world))
        require(val1["valid"], f"M23 faulty world invalid: {val1}")
        b1 = call("build", world_file=str(fault_world), build_dir=str(build_dir), full_rebake=False)
        s1 = call(
            "session_run",
            build_dir=str(build_dir),
            world_revision=b1["world_revision"],
            snapshot_root=str(snap_root),
            target_tick=1,
            seed=42,
            mode="replay",
            adapter=adapter_obj,
            rendering=rendering_opts,
            views=view_list,
        )
        snap1 = s1["snapshot"]
        sid1 = snap1["snapshot_id"]
        v_corner_1 = next(v for v in snap1["views"] if v["name"] == "bistro_street_corner")
        v_close_1 = next(v for v in snap1["views"] if v["name"] == "bistro_lookdev_closeup")
        close1_rgb_sha = sha256_file(snap_root / v_close_1["channels"]["rgb"])

        # Step 2: Real MCP pick on Bistro facade AND M23 faulty matte panel
        print("[M23] Step 2: MCP vectis_pick on Bistro facade and faulty panel", flush=True)
        bistro_probe = queries["bistro_facade_pick"]
        panel_probe = queries["m23_panel_pick"]
        pick_bistro = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid1,
            view_id=v_corner_1["view_id"],
            x=int(bistro_probe["x"]),
            y=int(bistro_probe["y"]),
            field_path="asset",
        )
        require(pick_bistro["hit"], f"M23 Bistro facade pick missed: {pick_bistro}")
        b_prov = pick_bistro.get("material_provenance")
        require(
            isinstance(b_prov, dict) and b_prov.get("material_hash") and b_prov.get("textures"),
            f"M23 Bistro pick missing material_provenance: {pick_bistro}",
        )

        pick_faulty = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid1,
            view_id=v_close_1["view_id"],
            x=int(panel_probe["x"]),
            y=int(panel_probe["y"]),
            field_path="asset",
        )
        require(
            pick_faulty["hit"] and pick_faulty.get("entity_id") == "prop_m23_matte_panel",
            f"M23 faulty panel pick failed: {pick_faulty}",
        )
        f_prov = pick_faulty.get("material_provenance")
        require(isinstance(f_prov, dict), f"M23 panel pick missing material_provenance: {pick_faulty}")
        f_mr = _find_mr_slot(f_prov)
        require(
            "prop_m23_panel_orm_faulty_linear.png" in str(f_mr.get("source_uri", "")),
            f"M23 faulty pick did not identify faulty ORM URI: {f_mr}",
        )
        require(
            f_mr["sampled_rgba8"][1] == 20,
            f"M23 faulty pick expected G=20 roughness texel, got {f_mr}",
        )

        # Step 3: Repair (remove fault override), incremental bake (0 geometry rewrites!), verify G=217
        print("[M23] Step 3: apply roughness fix -> incremental bake -> verify G=217", flush=True)
        override_layer.write_text("schema_version 1\n// M23 fault override removed (repaired)\n", encoding="utf-8")
        val2 = call("world_validate", world_file=str(fault_world))
        require(val2["valid"], f"M23 repaired world invalid: {val2}")
        b2 = call("build", world_file=str(fault_world), build_dir=str(build_dir), full_rebake=False)
        require(
            b2["incremental"] and b2["geometries_written"] == 0 and b2["shared_meshes_written"] == 0,
            f"M23 incremental fix rewrote geometry! {b2}",
        )
        s2 = call(
            "session_run",
            build_dir=str(build_dir),
            world_revision=b2["world_revision"],
            snapshot_root=str(snap_root),
            target_tick=1,
            seed=42,
            mode="replay",
            adapter=adapter_obj,
            rendering=rendering_opts,
            views=[pick_view_req("bistro_lookdev_closeup")],
        )
        snap2 = s2["snapshot"]
        sid2 = snap2["snapshot_id"]
        v_close_2 = snap2["views"][0]
        close2_rgb_sha = sha256_file(snap_root / v_close_2["channels"]["rgb"])
        require(close2_rgb_sha != close1_rgb_sha, "M23 repaired closeup RGB did not visually change!")

        pick_fixed = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid2,
            view_id=v_close_2["view_id"],
            x=int(panel_probe["x"]),
            y=int(panel_probe["y"]),
            field_path="asset",
        )
        r_prov = pick_fixed.get("material_provenance")
        require(isinstance(r_prov, dict), f"M23 fixed pick missing material_provenance: {pick_fixed}")
        r_mr = _find_mr_slot(r_prov)
        require(
            "prop_m23_panel_orm_linear.png" in str(r_mr.get("source_uri", "")),
            f"M23 fixed pick did not identify clean ORM URI: {r_mr}",
        )
        require(
            r_mr["sampled_rgba8"][1] == 217,
            f"M23 fixed pick expected G=217 roughness texel, got {r_mr}",
        )

        # Verify old faulty snapshot is STILL queryable after fix!
        pick_old_still_ok = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid1,
            view_id=v_close_1["view_id"],
            x=int(panel_probe["x"]),
            y=int(panel_probe["y"]),
            field_path="asset",
        )
        old_mr = _find_mr_slot(pick_old_still_ok["material_provenance"])
        require(
            pick_old_still_ok["hit"] and old_mr["sampled_rgba8"][1] == 20,
            f"M23 historical snapshot {sid1} corrupted after fix: {pick_old_still_ok}",
        )

        # Step 4: Undo (restore exact original override), incremental bake, verify exact restoration!
        print("[M23] Step 4: undo fix -> verify exact restoration & historical snapshots", flush=True)
        override_layer.write_text(original_override_text, encoding="utf-8")
        b3 = call("build", world_file=str(fault_world), build_dir=str(build_dir), full_rebake=False)
        require(
            b3["world_revision"] == b1["world_revision"]
            and b3["geometries_written"] == 0
            and b3["shared_meshes_written"] == 0,
            f"M23 undo did not restore exact baseline revision without geometry rewrite: {b3}",
        )
        s3 = call(
            "session_run",
            build_dir=str(build_dir),
            world_revision=b3["world_revision"],
            snapshot_root=str(snap_root),
            target_tick=1,
            seed=42,
            mode="replay",
            adapter=adapter_obj,
            rendering=rendering_opts,
            views=[pick_view_req("bistro_lookdev_closeup")],
        )
        snap3 = s3["snapshot"]
        sid3 = snap3["snapshot_id"]
        v_close_3 = snap3["views"][0]
        close3_rgb_sha = sha256_file(snap_root / v_close_3["channels"]["rgb"])
        require(
            close3_rgb_sha == close1_rgb_sha,
            f"M23 undo RGB mismatch vs baseline: {close3_rgb_sha} != {close1_rgb_sha}",
        )
        pick_undone = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid3,
            view_id=v_close_3["view_id"],
            x=int(panel_probe["x"]),
            y=int(panel_probe["y"]),
            field_path="asset",
        )
        u_mr = _find_mr_slot(pick_undone["material_provenance"])
        require(u_mr["sampled_rgba8"][1] == 20, f"M23 undo did not restore G=20: {u_mr}")

        # Verify repaired snapshot sid2 STILL queryable after undo!
        pick_fixed_still_ok = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid2,
            view_id=v_close_2["view_id"],
            x=int(panel_probe["x"]),
            y=int(panel_probe["y"]),
            field_path="asset",
        )
        require(
            _find_mr_slot(pick_fixed_still_ok["material_provenance"])["sampled_rgba8"][1] == 217,
            f"M23 repaired snapshot {sid2} not queryable after undo",
        )

    return {
        "passed": True,
        "bistro_pick": {
            "entity_id": pick_bistro["entity_id"],
            "material_hash": b_prov.get("material_hash"),
            "submesh_index": b_prov.get("submesh_index"),
            "uv0": b_prov.get("uv0"),
            "texture_slots": len(b_prov.get("textures", [])),
        },
        "faulty_snapshot": {"snapshot_id": sid1, "revision": b1["world_revision"], "mr_g_u8": 20, "rgb_sha256": close1_rgb_sha},
        "repaired_snapshot": {
            "snapshot_id": sid2,
            "revision": b2["world_revision"],
            "geometries_written": b2["geometries_written"],
            "shared_meshes_written": b2["shared_meshes_written"],
            "mr_g_u8": 217,
            "rgb_sha256": close2_rgb_sha,
        },
        "undone_snapshot": {
            "snapshot_id": sid3,
            "revision": b3["world_revision"],
            "revision_restored_exact": b3["world_revision"] == b1["world_revision"],
            "rgb_restored_exact": close3_rgb_sha == close1_rgb_sha,
            "mr_g_u8": 20,
        },
        "historical_snapshots_queryable": True,
    }


def _find_mr_slot(prov: dict[str, Any]) -> dict[str, Any]:
    textures = prov.get("textures") or []
    if isinstance(textures, dict):
        for k in ("metallic_roughness", "metallicRoughness", "mr"):
            if k in textures and textures[k]:
                return textures[k]
    elif isinstance(textures, list):
        for entry in textures:
            slot = str(entry.get("slot", "")).lower()
            if "metallic" in slot or "roughness" in slot or slot == "mr":
                return entry
    raise RuntimeError(f"metallic_roughness texture slot missing from material_provenance: {prov}")


def _run_m23_bistro_perf(out: Path, luid: str, frames: int) -> dict[str, Any]:
    """Bistro 1080p & 1440p cold/warm descent trajectory benchmark on RTX 5080."""
    perf_dir = out / "m23" / "bistro_perf"
    perf_dir.mkdir(parents=True, exist_ok=True)
    world_file = BISTRO_EXAMPLE_DIR / "world.vworld"
    track_file = BISTRO_EXAMPLE_DIR / "descent_track.json"
    require(world_file.is_file() and track_file.is_file(), "Bistro world/descent_track.json missing for perf bench")

    results: dict[str, Any] = {}
    for height in (1080, 1440):
        width = height * 16 // 9
        for cache in ("cold", "warm"):
            key = f"bistro-{height}p-{cache}"
            dest = perf_dir / key
            print(f"[M23] perf {key} ({width}x{height}, {frames} frames)", flush=True)
            args = [
                "--no-debug-layer",
                "--adapter-luid",
                luid,
                "city",
                "bench",
                "--world",
                world_file,
                "--out",
                dest,
                "--scenario",
                "high",
                "--cache",
                cache,
                "--width",
                width,
                "--height",
                height,
                "--frames",
                frames,
                CLI_FLAGS["gpu_budget_flag"],
                str(CLI_FLAGS["bistro_gpu_budget_bytes"]),
                "--physical-sky",
                "--shadows",
                CLI_FLAGS["fxaa_flag"],
            ]
            # Pass custom Bistro descent track if supported by CLI (aligned in Phase B)
            if CLI_FLAGS.get("bench_track_flag"):
                args += [CLI_FLAGS["bench_track_flag"], track_file]
            run_vectis(*args, timeout=900)
            rep = read_json(dest / "report.json")
            require(
                not any(rep.get(k) for k in ("gpu_validation", "debug_layer", "sync_capture")),
                f"{key} had debug/sync readback enabled during perf sampling!",
            )
            stats = rep["stats"]
            rows = [json.loads(ln) for ln in (dest / "frames.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
            # Aggregate mean per-stage GPU timings across measured frames
            stage_sums: dict[str, float] = {}
            for r in rows:
                for st, ms_v in (r.get("passes") or {}).items():
                    stage_sums[st] = stage_sums.get(st, 0.0) + float(ms_v)
            stage_means = {k: round(v / max(1, len(rows)), 4) for k, v in sorted(stage_sums.items())}

            results[key] = {
                "width": width,
                "height": height,
                "cache": cache,
                "frames": len(rows),
                "frame_ms": stats["frame_ms"],
                "cpu_ms": stats["cpu_ms"],
                "gpu_ms": stats["gpu_ms"],
                "gpu_stage_mean_ms": stage_means,
                "peak_gpu_bytes": stats.get("gpu_peak"),
                "peak_cpu_bytes": stats.get("cpu_peak"),
                "missing_frames": stats.get("missing_frames"),
                "path": rep.get("path"),
                "rendering_stats": rep.get("rendering_stats"),
            }
    return results


def run_m23_gate(out: Path, luid: str, adapter_luid_obj: dict[str, int], frames: int) -> dict[str, Any]:
    repair = _run_m23_agent_repair(out, adapter_luid_obj)
    perf = _run_m23_bistro_perf(out, luid, frames)
    result = {"passed": True, "agent_repair": repair, "bistro_perf": perf}
    save_json(out / "m23" / "m23_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 5: WARP Software Reference Spot Check
# ---------------------------------------------------------------------------

def run_warp_spot_check(out: Path) -> dict[str, Any]:
    """Spot-check M20 (1.0x) and M21 exact alpha-MASK (152/153/154) on WARP."""
    warp_dir = out / "warp_spot"
    warp_dir.mkdir(parents=True, exist_ok=True)
    warp_args = ["--adapter", "warp"]
    print("[WARP] spot check M20 1.0x", flush=True)
    m20_w = run_m20_gate(warp_dir, warp_args, exposures=(1.0,), width=640, height=360)
    print("[WARP] spot check M21 cutout_fence 152/153/154", flush=True)
    mat_ref = read_json(MAT_REF_JSON)
    # Single indexed capture of cutout_fence on WARP to verify exact 152/153/154 mask parity
    mk_dir = warp_dir / "cutout_mask"
    wf_mk, _ = write_staged_world(
        mk_dir / "world",
        entities=[
            {"id": "cutout_fence", "asset": MAT_DIR / "emissive_and_mask/cutout_fence.gltf", "position": (0.0, 0.0, 0.0)},
            {"id": "cutout_backdrop", "asset": MAT_DIR / "emissive_and_mask/cutout_backdrop.gltf", "position": (0.0, 0.0, 0.0)},
        ],
    )
    mw, mh = 512, 512
    m_eye, m_target, m_fov = (0.0, 0.7, 3.2), (0.0, 0.7, 0.0), 48.0
    rep = capture_view(
        world=wf_mk,
        out_dir=mk_dir / "cap",
        eye=m_eye,
        target=m_target,
        fov=m_fov,
        width=mw,
        height=mh,
        channels="rgb,entity_id,depth",
        adapter_args=warp_args,
        sun=(90.0, 15.0),
        extra_args=["--no-environment"],
        timeout=300,
    )
    eids = read_u32(mk_dir / "cap/entity_id.u32", mw, mh)
    mapping = rep.get("short_id_to_entity") or read_json(mk_dir / "cap/draws.json").get("short_id_to_entity", {})
    inv_map = {v: int(k) for k, v in mapping.items()}
    for probe in mat_ref["emissive_and_mask"]["cutout_fence"]["exact_threshold_0_6_probes"]:
        px, py, _, ok = project_world_to_pixel(probe["fence_world_xyz"], m_eye, m_target, m_fov, mw, mh)
        require(ok, f"WARP cutout probe {probe['label']} out of frame")
        sid = int(eids[int(round(py)) * mw + int(round(px))])
        exp_sid = inv_map["cutout_fence"] if probe["expected"] == "keep" else inv_map["cutout_backdrop"]
        require(sid == exp_sid, f"WARP {probe['label']} got sid={sid}, expected {exp_sid}")

    result = {
        "passed": True,
        "adapter": rep.get("adapter"),
        "m20_1x_passed": m20_w["passed"],
        "cutout_0_6_exact_152_153_154_passed": True,
    }
    save_json(warp_dir / "warp_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 6: V0.2 & Workspace Regression Gate
# ---------------------------------------------------------------------------

def run_regression_gate(out: Path, luid: str) -> dict[str, Any]:
    reg_dir = out / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)

    print("[REG] cargo test --workspace", flush=True)
    cargo_proc = subprocess.run(
        ["cargo", "test", "--workspace"],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )
    (reg_dir / "cargo_test.log").write_text(cargo_proc.stdout + "\n" + cargo_proc.stderr, encoding="utf-8")
    require(
        cargo_proc.returncode == 0,
        f"cargo test --workspace failed (rc={cargo_proc.returncode}):\n{cargo_proc.stdout[-1500:]}\n{cargo_proc.stderr[-1500:]}",
    )

    print("[REG] tools/verify_v02.py --part target", flush=True)
    v02_out = reg_dir / "v02-target"
    v02_proc = subprocess.run(
        [sys.executable, "-B", "tools/verify_v02.py", "--out", str(v02_out), "--part", "target", "--adapter-luid", luid],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )
    (reg_dir / "verify_v02.log").write_text(v02_proc.stdout + "\n" + v02_proc.stderr, encoding="utf-8")
    require(v02_proc.returncode == 0, f"verify_v02.py --part target failed:\n{v02_proc.stdout[-1200:]}\n{v02_proc.stderr[-1200:]}")
    v02_target = read_json(v02_out / "target.json")

    print("[REG] tools/verify_v02_edit.py", flush=True)
    v02e_out = reg_dir / "v02-edit"
    v02e_proc = subprocess.run(
        [sys.executable, "-B", "tools/verify_v02_edit.py", "--out", str(v02e_out)],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=1200,
    )
    (reg_dir / "verify_v02_edit.log").write_text(v02e_proc.stdout + "\n" + v02e_proc.stderr, encoding="utf-8")
    require(v02e_proc.returncode == 0, f"verify_v02_edit.py failed:\n{v02e_proc.stdout[-1200:]}\n{v02e_proc.stderr[-1200:]}")

    result = {
        "passed": True,
        "cargo_test_workspace_passed": True,
        "verify_v02_target": v02_target,
        "verify_v02_edit_passed": True,
    }
    save_json(reg_dir / "regression_report.json", result)
    return result


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vectis V0.4 independent quality-gate & hardware verification suite (M20–M23).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Fresh output directory for captures, diff PNGs, and reports (required for live gates).",
    )
    parser.add_argument(
        "--part",
        choices=["self-test", "m20", "m21", "m22", "m23", "warp", "regression", "all"],
        default="all",
        help="Verification slice to execute (default: all).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Shorthand for --part self-test (runs offline CPU math & reference fixture verification).",
    )
    parser.add_argument(
        "--adapter-luid",
        help="Explicit DXGI hardware adapter LUID (<high_hex>:<low_hex>).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=241,
        help="Measured frames per Bistro cold/warm perf run (120..100000, default: 241).",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Reuse existing target/release/vectis*.exe binaries without running cargo build.",
    )
    parser.add_argument(
        "--skip-regression",
        action="store_true",
        help="Skip V0.2/cargo regression when running --part all.",
    )
    parser.add_argument(
        "--cli-config",
        type=Path,
        help="Optional JSON file overriding CLI_FLAGS keys.",
    )
    opts = parser.parse_args(argv)
    if opts.self_test:
        opts.part = "self-test"
    if not 120 <= opts.frames <= 100000:
        parser.error("--frames must be in 120..100000")
    if opts.part != "self-test" and opts.out is None:
        parser.error("--out is required unless --self-test / --part self-test is selected")
    return opts


def main(argv: Sequence[str] | None = None) -> None:
    opts = parse_args(argv)
    if opts.cli_config:
        CLI_FLAGS.update(read_json(opts.cli_config))

    if opts.part == "self-test":
        st = run_self_test()
        if opts.out is not None:
            out = opts.out.resolve()
            out.mkdir(parents=True, exist_ok=True)
            save_json(out / "self_test.json", st)
        print(json.dumps(st, indent=2, ensure_ascii=False))
        print("V0.4 self-test PASSED", flush=True)
        return

    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    digest = source_digest()

    if not opts.skip_build:
        subprocess.run(
            ["cargo", "build", "--locked", "--release", "--workspace", "--bins"],
            cwd=ROOT,
            check=True,
        )
    require(EXE.is_file(), f"missing release CLI: {EXE}")

    luid, adapter, warp_adapter = pick_hardware_adapter(out, opts.adapter_luid)
    hw_args = ["--adapter-luid", luid]

    summary: dict[str, Any] = {
        "schema_version": 1,
        "source_sha256": digest,
        "cli_sha256": sha256_file(EXE),
        "adapter_luid": luid,
        "adapter": adapter,
        "warp_adapter": warp_adapter,
        "part": opts.part,
        "frames_per_perf_run": opts.frames,
        "results": {},
    }

    summary["results"]["self_test"] = run_self_test()

    if opts.part in ("m20", "all"):
        summary["results"]["m20"] = run_m20_gate(out, hw_args)
    if opts.part in ("m21", "all"):
        summary["results"]["m21"] = run_m21_gate(out, hw_args)
    if opts.part in ("m22", "all"):
        summary["results"]["m22"] = run_m22_gate(out, hw_args)
    if opts.part in ("m23", "all"):
        summary["results"]["m23"] = run_m23_gate(out, luid, adapter["luid"], opts.frames)
    if opts.part in ("warp", "all"):
        summary["results"]["warp"] = run_warp_spot_check(out)
    if opts.part == "regression" or (opts.part == "all" and not opts.skip_regression):
        summary["results"]["regression"] = run_regression_gate(out, luid)

    require(source_digest() == digest, "workspace source files changed during verification")
    save_json(out / "verified_v04.json", summary)
    print(f"Verified V0.4 ({opts.part}) on {adapter['name']} [{luid}] source={digest[:12]}", flush=True)


if __name__ == "__main__":
    main()
