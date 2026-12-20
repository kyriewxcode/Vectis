#!/usr/bin/env python3
"""Vectis V0.6 independent quality-gate & CPU float64 reference suite (M29–M33).

100% Python stdlib — zero third-party dependencies, independent float64 CPU
reference formulas (never copies renderer outputs as baselines).

Covers:
  - M29: Halton(2,3) 16-sample zero-mean jitter, static/pan/orbit/dynamic
         motion vectors (matching Vectis camera-relative reversed-Z rows[4]
         & quatRotate TRS conventions), and unjittered vs jittered picking
         invariance.
  - M30: TAA reference pipeline — reversible RGB <-> YCoCg transform, Karis
         luma weighting anti-firefly clamp, 3x3 neighborhood mean/stddev
         variance clipping, closest-depth 3x3 velocity dilation (reversed-Z
         aware), Catmull-Rom 5-tap bicubic history sampling, disocclusion
         history reset, and synthetic thin-wire/checkerboard pan validation.
  - M31: Hybrid reflections — Hi-Z depth pyramid & screen-space ray-march hit
         test on synthetic depth heightfield, smooth border/facing/thickness/
         roughness confidence falloff, Heitz 2018 GGX VNDF importance sampling
         energy normalization, and exact conservation w_ssr + w_dxr + w_ibl == 1.
  - M32: SVGF temporal + 3-pass A-Trous denoiser — running moments (m1, m2,
         var = max(0, m2 - m1^2)) with history clamping, 3-pass B3-spline
         A-Trous wavelet (step = 1, 2, 4) with normal/depth/luminance
         edge-stopping weights proving >= 8x flat noise variance drop and
         < 2% cross-edge bleed on sharp depth/normal steps.
  - M33: Temporal metrics engine — reusable high-pass temporal flicker energy,
         disocclusion ghosting leakage metric, and Laplacian edge sharpness
         metric operating on PNG and raw F32x4 frame sequences.

Usage:
  # Phase A / offline CPU float64 reference math & unit self-test:
  python -W error -B tools/verify_v06.py --self-test

  # Full V0.6 live gate on RTX 5080 (+ WARP spot check + V0.2/V0.4/V0.5 regression):
  python -B tools/verify_v06.py --out out/v06-verification/run1 --part all

  # Individual milestone gates:
  python -B tools/verify_v06.py --out out/v06-verification/m29 --part m29
  python -B tools/verify_v06.py --out out/v06-verification/m30 --part m30
  python -B tools/verify_v06.py --out out/v06-verification/m31 --part m31
  python -B tools/verify_v06.py --out out/v06-verification/m32 --part m32
  python -B tools/verify_v06.py --out out/v06-verification/m33 --part m33
  python -B tools/verify_v06.py --out out/v06-verification/warp --part warp
  python -B tools/verify_v06.py --out out/v06-verification/reg --part regression
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import sys
import tempfile
import zlib
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from verify_workspace import ROOT, source_digest

# ---------------------------------------------------------------------------
# Paths, Configurable V0.6 CLI Flags & Acceptance Thresholds
# ---------------------------------------------------------------------------

EXE = ROOT / "target/release/vectis.exe"
MCP_EXE = ROOT / "target/release/vectis-mcp.exe"
WORKER_EXE = ROOT / "target/release/vectis-worker.exe"

ES_EXAMPLE_DIR = ROOT / "examples/emerald_square"
BISTRO_EXAMPLE_DIR = ROOT / "examples/bistro_lookdev"

CLI_FLAGS: dict[str, Any] = {
    "gpu_budget_flag": "--gpu-budget",
    "cpu_budget_flag": "--cpu-budget",
    "emerald_gpu_budget_bytes": 10 * (1 << 30),
    "emerald_cpu_budget_bytes": 4 * (1 << 30),
    "bistro_gpu_budget_bytes": 4 * (1 << 30),
    "taa_flag": "--taa",
    "fxaa_flag": "--fxaa",
    "ssr_flag": "--ssr",
    "svgf_flag": "--svgf",
    "taa_frames_flag": "--taa-frames",
    "dxr_flag": "--dxr",
    "mesh_shaders_flag": "--mesh-shaders",
    "bench_track_flag": "--track",
    "v06_channels": "rgb,entity_id,albedo,normal,depth,hdr,reflection,velocity,taa_history,ssr_hit,denoised_reflection",
}

# V0.6 quantitative acceptance thresholds (M29–M33)
M29_HALTON_PERIOD = 16
M29_VELOCITY_ANALYTICAL_TOL_PX = 1e-9
M29_GPU_VELOCITY_TOL_PX = 0.1
M30_YCOCG_ROUNDTRIP_TOL = 1e-12
M30_TAA_FLICKER_REDUCTION_MIN = 5.0
M31_WEIGHT_SUM_TOL = 1e-12
M31_VNDF_PDF_INT_TOL = 5e-3
M31_VNDF_ALBEDO_REL_TOL = 0.015
M32_ATROUS_STEPS = (1, 2, 4)
M32_B3_KERNEL_1D = (1.0 / 16.0, 4.0 / 16.0, 6.0 / 16.0, 4.0 / 16.0, 1.0 / 16.0)
M32_FLAT_VAR_REDUCTION_MIN = 8.0
M32_EDGE_BLEED_MAX = 0.02

PI = math.pi
TWO_PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# Core Helpers & Pure-Stdlib Vector / Quaternion / Image I/O Utilities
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


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def saturate(v: float) -> float:
    return clamp(v, 0.0, 1.0)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 0.0 if x < edge0 else 1.0
    t = saturate((x - edge0) / (edge1 - edge0))
    return t * t * (3.0 - 2.0 * t)


def v3_add(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_scale(a: Sequence[float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


def v3_mul(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[0] * b[0], a[1] * b[1], a[2] * b[2])


def v3_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def v3_cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def v3_len(a: Sequence[float]) -> float:
    return math.sqrt(v3_dot(a, a))


def v3_norm(a: Sequence[float]) -> tuple[float, float, float]:
    ln = v3_len(a)
    require(ln > 1e-12 and math.isfinite(ln), f"degenerate vector {a}")
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def v3_lerp(a: Sequence[float], b: Sequence[float], t: float) -> tuple[float, float, float]:
    return (lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t))


def v3_reflect(incident: Sequence[float], normal: Sequence[float]) -> tuple[float, float, float]:
    """HLSL reflect(i, n) = i - 2 * dot(i, n) * n."""
    d = 2.0 * v3_dot(incident, normal)
    return (incident[0] - d * normal[0], incident[1] - d * normal[1], incident[2] - d * normal[2])


def quat_from_axis_angle_f64(axis: Sequence[float], angle_rad: float) -> tuple[float, float, float, float]:
    """Unit quaternion (x, y, z, w) matching shaders/city.hlsl::quatRotate."""
    ax = v3_norm(axis)
    half = 0.5 * angle_rad
    s = math.sin(half)
    c = math.cos(half)
    return (ax[0] * s, ax[1] * s, ax[2] * s, c)


def quat_rotate_f64(q: Sequence[float], v: Sequence[float]) -> tuple[float, float, float]:
    """Rotate 3D vector v by quaternion q=(x,y,z,w), matching shaders/city.hlsl::quatRotate."""
    qxyz = (q[0], q[1], q[2])
    t = v3_scale(v3_cross(qxyz, v), 2.0)
    return v3_add(v3_add(v, v3_scale(t, q[3])), v3_cross(qxyz, t))


def transform_point_trs_f64(
    local_pt: Sequence[float],
    position: Sequence[float],
    rotation_xyzw: Sequence[float],
    scale: Sequence[float] = (1.0, 1.0, 1.0),
) -> tuple[float, float, float]:
    """Apply Vectis Instance TRS transform: world = position + quatRotate(rot, scale * local)."""
    scaled = v3_mul(local_pt, scale)
    rotated = quat_rotate_f64(rotation_xyzw, scaled)
    return v3_add(position, rotated)


def trs_to_mat4_f64(
    position: Sequence[float],
    rotation_xyzw: Sequence[float],
    scale: Sequence[float] = (1.0, 1.0, 1.0),
) -> tuple[tuple[float, float, float, float], ...]:
    """Build row-major 4x4 affine model matrix matching transform_point_trs_f64."""
    x, y, z, w = rotation_xyzw
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    sx, sy, sz = scale
    return (
        ((1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy - wz)) * sy, (2.0 * (xz + wy)) * sz, float(position[0])),
        ((2.0 * (xy + wz)) * sx, (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz - wx)) * sz, float(position[1])),
        ((2.0 * (xz - wy)) * sx, (2.0 * (yz + wx)) * sy, (1.0 - 2.0 * (xx + yy)) * sz, float(position[2])),
        (0.0, 0.0, 0.0, 1.0),
    )


def mat4_mul_point_f64(
    mat4: Sequence[Sequence[float]],
    pt: Sequence[float],
) -> tuple[float, float, float]:
    """Multiply row-major 4x4 affine matrix by 3D point (w=1)."""
    return (
        mat4[0][0] * pt[0] + mat4[0][1] * pt[1] + mat4[0][2] * pt[2] + mat4[0][3],
        mat4[1][0] * pt[0] + mat4[1][1] * pt[1] + mat4[1][2] * pt[2] + mat4[1][3],
        mat4[2][0] * pt[0] + mat4[2][1] * pt[1] + mat4[2][2] * pt[2] + mat4[2][3],
    )


def luminance_rec709(rgb: Sequence[float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def srgb_to_linear_f64(c: float) -> float:
    if c <= 0.0:
        return 0.0
    if c >= 1.0:
        return 1.0
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def linear_to_srgb_f64(c: float) -> float:
    c = saturate(c)
    if c <= 0.0031308:
        return 12.92 * c
    return 1.055 * (c ** (1.0 / 2.4)) - 0.055


def aces_narkowicz_f64(c: float) -> float:
    x = max(c, 0.0)
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14))


def float16_roundtrip_f64(v: float) -> float:
    """Quantize float64 -> IEEE 754 binary16 (R16G16_FLOAT) -> float64 using stdlib struct."""
    return struct.unpack("<e", struct.pack("<e", float(v)))[0]


# ---------------------------------------------------------------------------
# Pure-Stdlib PNG Reader/Writer & Raw Channel Readers (F32 / F16 / U32)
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
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(">IIBBBBB", payload)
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


def read_f32x2(path: Path, width: int, height: int) -> array.array:
    raw = path.read_bytes()
    expected = width * height * 8
    require(len(raw) == expected, f"{path.name}: expected {expected} bytes, got {len(raw)}")
    arr = array.array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def read_f16x2(path: Path, width: int, height: int) -> list[tuple[float, float]]:
    """Decode raw DXGI_FORMAT_R16G16_FLOAT velocity buffer into float64 (vx, vy) pairs."""
    raw = path.read_bytes()
    expected = width * height * 4
    require(len(raw) == expected, f"{path.name}: expected {expected} bytes, got {len(raw)}")
    vals = struct.unpack(f"<{width * height * 2}e", raw)
    return [(vals[2 * i], vals[2 * i + 1]) for i in range(width * height)]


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


# ---------------------------------------------------------------------------
# M29 Independent Float64 Reference Math: Halton(2,3) Jitter & Motion Vectors
# ---------------------------------------------------------------------------

def halton_radical_inverse_f64(index: int, base: int) -> float:
    """Exact radical inverse in integer base >= 2 for 1-based sequence index >= 1."""
    require(index >= 1 and base >= 2, f"invalid halton args: index={index}, base={base}")
    f = 1.0
    r = 0.0
    i = index
    while i > 0:
        f /= float(base)
        r += f * float(i % base)
        i //= base
    return r


def halton23_sequence_f64(
    period: int = M29_HALTON_PERIOD,
    zero_mean_centered: bool = True,
) -> list[tuple[float, float]]:
    """Deterministic 16-sample Halton(2,3) subpixel jitter offsets in [-0.5, 0.5] px.

    Uses 1-based indices 1..period (never starting at 0). When zero_mean_centered
    is True (default), subtracts the exact sequence mean per axis so that a full
    cycle has exact 0.0 subpixel drift while keeping every offset strictly inside
    [-0.5, 0.5] px.
    """
    require(period >= 1, f"invalid Halton period {period}")
    raw = [(halton_radical_inverse_f64(k + 1, 2), halton_radical_inverse_f64(k + 1, 3)) for k in range(period)]
    if zero_mean_centered:
        mean_x = sum(p[0] for p in raw) / float(period)
        mean_y = sum(p[1] for p in raw) / float(period)
        return [(p[0] - mean_x, p[1] - mean_y) for p in raw]
    return [(p[0] - 0.5, p[1] - 0.5) for p in raw]


_HALTON16_CENTERED = tuple(halton23_sequence_f64(M29_HALTON_PERIOD, zero_mean_centered=True))


def halton23_jitter_px_f64(frame_index: int, period: int = M29_HALTON_PERIOD) -> tuple[float, float]:
    """Return zero-mean Halton(2,3) pixel jitter (jx_px, jy_px) in [-0.5, 0.5] for frame_index."""
    if period == M29_HALTON_PERIOD:
        return _HALTON16_CENTERED[frame_index % M29_HALTON_PERIOD]
    seq = halton23_sequence_f64(period, zero_mean_centered=True)
    return seq[frame_index % period]


def jitter_px_to_ndc_f64(jitter_px: Sequence[float], width: int, height: int) -> tuple[float, float]:
    """Convert pixel jitter (+X right, +Y down) to DX12 NDC offset (+X right, +Y up)."""
    require(width > 0 and height > 0, f"invalid dimensions {width}x{height}")
    return (2.0 * jitter_px[0] / float(width), -2.0 * jitter_px[1] / float(height))


def build_camera_rows_f64(
    eye: Sequence[float],
    target: Sequence[float],
    fov_y_deg: float,
    width: int,
    height: int,
    up: Sequence[float] = (0.0, 1.0, 0.0),
    near: float = 0.25,
    far: float = 8192.0,
    jitter_px: Sequence[float] = (0.0, 0.0),
) -> dict[str, Any]:
    """Build exact camera-relative 4x4 projection rows matching crates/vectis-math/src/camera.rs.

    Vectis convention:
      - World Y up; camera-relative coordinates p_rel = world_pos - eye.
      - Reversed finite clip Z: near -> ndc.z = 1.0, far -> ndc.z = 0.0.
      - Top-left pixel origin: px_x = (0.5 + 0.5*ndc.x)*W, px_y = (0.5 - 0.5*ndc.y)*H.
      - Subpixel jitter shifts row[0] += j_ndc_x * row[3], row[1] += j_ndc_y * row[3].
    """
    require(width > 0 and height > 0 and 0.0 < near < far, "invalid camera frustum parameters")
    fwd = v3_norm(v3_sub(target, eye))
    up_hint = (0.0, 0.0, -1.0) if abs(fwd[1]) > 0.9999 else tuple(up)
    right = v3_norm(v3_cross(fwd, up_hint))
    cam_up = v3_norm(v3_cross(right, fwd))

    aspect = float(width) / float(height)
    sy = 1.0 / math.tan(math.radians(0.5 * fov_y_deg))
    sx = sy / aspect
    zscale = near / (far - near)

    row0 = (right[0] * sx, right[1] * sx, right[2] * sx, 0.0)
    row1 = (cam_up[0] * sy, cam_up[1] * sy, cam_up[2] * sy, 0.0)
    row2 = (-fwd[0] * zscale, -fwd[1] * zscale, -fwd[2] * zscale, zscale * far)
    row3 = (fwd[0], fwd[1], fwd[2], 0.0)
    rows_unjit = (row0, row1, row2, row3)

    j_ndc_x, j_ndc_y = jitter_px_to_ndc_f64(jitter_px, width, height)
    row0_j = tuple(row0[i] + j_ndc_x * row3[i] for i in range(4))
    row1_j = tuple(row1[i] + j_ndc_y * row3[i] for i in range(4))
    rows_jit = (row0_j, row1_j, row2, row3)

    return {
        "eye": tuple(float(c) for c in eye),
        "target": tuple(float(c) for c in target),
        "forward": fwd,
        "right": right,
        "up": cam_up,
        "sx": sx,
        "sy": sy,
        "near": float(near),
        "far": float(far),
        "width": int(width),
        "height": int(height),
        "jitter_px": (float(jitter_px[0]), float(jitter_px[1])),
        "jitter_ndc": (j_ndc_x, j_ndc_y),
        "rows_unjittered": rows_unjit,
        "rows_jittered": rows_jit,
    }


def linear_depth_from_reversed_z_f64(rev_z: float, near: float, far: float) -> float:
    """Invert Vectis reversed-Z (near=1, far=0) to positive forward linear depth (m)."""
    nf = near / far
    return near / max(rev_z * (1.0 - nf) + nf, 1e-12)


def reversed_z_from_linear_depth_f64(depth_m: float, near: float, far: float) -> float:
    """Convert positive forward linear depth (m) to Vectis reversed-Z (near=1, far=0)."""
    return ((far - depth_m) * near) / ((far - near) * max(depth_m, 1e-12))


def project_camera_rel_f64(
    p_rel: Sequence[float],
    rows: Sequence[Sequence[float]],
    width: int,
    height: int,
) -> dict[str, Any]:
    """Project camera-relative 3D point p_rel through 4x4 Vectis rows -> clip/NDC/UV/pixel."""
    clip = tuple(rows[j][0] * p_rel[0] + rows[j][1] * p_rel[1] + rows[j][2] * p_rel[2] + rows[j][3] for j in range(4))
    w = clip[3]
    require(w > 1e-12, f"point behind/on camera plane: clip.w={w}")
    ndc = (clip[0] / w, clip[1] / w, clip[2] / w)
    uv = (0.5 + 0.5 * ndc[0], 0.5 - 0.5 * ndc[1])
    px = (uv[0] * float(width), uv[1] * float(height))
    return {"clip": clip, "ndc": ndc, "uv": uv, "px": px, "depth_m": w}


def compute_motion_vector_f64(
    world_curr: Sequence[float],
    world_prev: Sequence[float],
    cam_curr: dict[str, Any],
    cam_prev: dict[str, Any],
    use_jittered_cancellation: bool = False,
) -> dict[str, Any]:
    """Compute exact screen-space motion vector (curr - prev) in both UV and pixel units.

    Convention (matching standard DX12 TAA reprojection):
      velocity_uv = curr_uv - prev_uv  =>  prev_uv = curr_uv - velocity_uv
      velocity_px = curr_px - prev_px  =>  prev_px = curr_px - velocity_px
    When use_jittered_cancellation=True, evaluates via jittered clip matrices
    (matching shaders/city.hlsl vertex output) and cancels jitter in NDC space.
    """
    w = cam_curr["width"]
    h = cam_curr["height"]
    require(w == cam_prev["width"] and h == cam_prev["height"], "camera resolution mismatch")

    eye_shift = v3_sub(cam_curr["eye"], cam_prev["eye"])
    p_curr_rel = v3_sub(world_curr, cam_curr["eye"])
    # Equivalent to (world_prev - cam_prev.eye), expressed via Vectis eyeShift:
    p_prev_rel = v3_add(v3_sub(world_prev, cam_curr["eye"]), eye_shift)

    if use_jittered_cancellation:
        proj_c = project_camera_rel_f64(p_curr_rel, cam_curr["rows_jittered"], w, h)
        proj_p = project_camera_rel_f64(p_prev_rel, cam_prev["rows_jittered"], w, h)
        c_ndc_x = proj_c["ndc"][0] - cam_curr["jitter_ndc"][0]
        c_ndc_y = proj_c["ndc"][1] - cam_curr["jitter_ndc"][1]
        p_ndc_x = proj_p["ndc"][0] - cam_prev["jitter_ndc"][0]
        p_ndc_y = proj_p["ndc"][1] - cam_prev["jitter_ndc"][1]
        curr_uv = (0.5 + 0.5 * c_ndc_x, 0.5 - 0.5 * c_ndc_y)
        prev_uv = (0.5 + 0.5 * p_ndc_x, 0.5 - 0.5 * p_ndc_y)
        curr_px = (curr_uv[0] * float(w), curr_uv[1] * float(h))
        prev_px = (prev_uv[0] * float(w), prev_uv[1] * float(h))
    else:
        proj_c = project_camera_rel_f64(p_curr_rel, cam_curr["rows_unjittered"], w, h)
        proj_p = project_camera_rel_f64(p_prev_rel, cam_prev["rows_unjittered"], w, h)
        curr_uv = proj_c["uv"]
        prev_uv = proj_p["uv"]
        curr_px = proj_c["px"]
        prev_px = proj_p["px"]

    vel_uv = (curr_uv[0] - prev_uv[0], curr_uv[1] - prev_uv[1])
    vel_px = (curr_px[0] - prev_px[0], curr_px[1] - prev_px[1])
    return {
        "vel_px": vel_px,
        "vel_uv": vel_uv,
        "curr_px": curr_px,
        "prev_px": prev_px,
        "curr_uv": curr_uv,
        "prev_uv": prev_uv,
        "curr_z": proj_c["ndc"][2],
        "prev_z": proj_p["ndc"][2],
    }


def unjitter_pick_ray_f64(
    px_x: float,
    px_y: float,
    cam: dict[str, Any],
    subtract_jitter: bool = True,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Construct world-space pick ray (origin, unit_dir) from screen pixel (px_x, px_y).

    If subtract_jitter=True, removes cam['jitter_px'] so picking under a jittered
    viewport reconstructs the exact unjittered primary ray.
    """
    jx, jy = cam["jitter_px"] if subtract_jitter else (0.0, 0.0)
    eff_x = px_x - jx
    eff_y = px_y - jy
    ndc_x = (eff_x / float(cam["width"])) * 2.0 - 1.0
    ndc_y = 1.0 - (eff_y / float(cam["height"])) * 2.0
    ray_dir = v3_norm(
        v3_add(
            cam["forward"],
            v3_add(
                v3_scale(cam["right"], ndc_x / cam["sx"]),
                v3_scale(cam["up"], ndc_y / cam["sy"]),
            ),
        )
    )
    return cam["eye"], ray_dir


def self_test_m29_motion_vectors_and_jitter() -> dict[str, Any]:
    """Exhaustive M29 unit checks: Halton(2,3), static/pan/orbit/dynamic MVs, picking invariance."""
    w, h = 1920, 1080

    # 1. Exact Halton(2,3) 16-sample sequence (fractions, zero-mean centering, bounds [-0.5, 0.5])
    expected_raw_h2 = (
        1 / 2, 1 / 4, 3 / 4, 1 / 8, 5 / 8, 3 / 8, 7 / 8, 1 / 16,
        9 / 16, 5 / 16, 13 / 16, 3 / 16, 11 / 16, 7 / 16, 15 / 16, 1 / 32,
    )
    expected_raw_h3 = (
        1 / 3, 2 / 3, 1 / 9, 4 / 9, 7 / 9, 2 / 9, 5 / 9, 8 / 9,
        1 / 27, 10 / 27, 19 / 27, 4 / 27, 13 / 27, 22 / 27, 7 / 27, 16 / 27,
    )
    for k in range(M29_HALTON_PERIOD):
        require(abs(halton_radical_inverse_f64(k + 1, 2) - expected_raw_h2[k]) < 1e-15, f"Halton2 mismatch at {k}")
        require(abs(halton_radical_inverse_f64(k + 1, 3) - expected_raw_h3[k]) < 1e-15, f"Halton3 mismatch at {k}")

    seq = halton23_sequence_f64(M29_HALTON_PERIOD, zero_mean_centered=True)
    require(len(seq) == M29_HALTON_PERIOD and len(set(seq)) == M29_HALTON_PERIOD, "Halton16 must have 16 unique samples")
    mean_x = sum(p[0] for p in seq) / float(M29_HALTON_PERIOD)
    mean_y = sum(p[1] for p in seq) / float(M29_HALTON_PERIOD)
    max_abs_x = max(abs(p[0]) for p in seq)
    max_abs_y = max(abs(p[1]) for p in seq)
    require(abs(mean_x) <= 1e-15 and abs(mean_y) <= 1e-15, f"Halton16 not zero-mean: ({mean_x}, {mean_y})")
    require(max_abs_x <= 0.5 and max_abs_y <= 0.5, f"Halton16 exceeds [-0.5, 0.5]: ({max_abs_x}, {max_abs_y})")
    for k in range(M29_HALTON_PERIOD):
        require(halton23_jitter_px_f64(k) == halton23_jitter_px_f64(k + M29_HALTON_PERIOD), "Halton16 not periodic")

    # 2. (a) Static camera + static world across all 16 Halton jitter phases = exact (0, 0) px
    eye0 = (-12.5, 3.2, 18.0)
    tgt0 = (4.0, 1.5, -6.0)
    static_pts = [
        (0.0, 1.0, 0.0),
        (3.5, 4.2, -5.0),
        (-2.0, 0.5, 2.0),
        (12.0, 2.0, -25.0),
        (-8.0, 6.0, -40.0),
        (25.0, -1.0, -120.0),
    ]
    max_static_direct_err = 0.0
    max_static_cancel_err = 0.0
    for f in range(M29_HALTON_PERIOD):
        c_prev = build_camera_rows_f64(eye0, tgt0, 60.0, w, h, jitter_px=halton23_jitter_px_f64(f))
        c_curr = build_camera_rows_f64(eye0, tgt0, 60.0, w, h, jitter_px=halton23_jitter_px_f64(f + 1))
        for pt in static_pts:
            mv_dir = compute_motion_vector_f64(pt, pt, c_curr, c_prev, use_jittered_cancellation=False)
            mv_can = compute_motion_vector_f64(pt, pt, c_curr, c_prev, use_jittered_cancellation=True)
            max_static_direct_err = max(max_static_direct_err, math.hypot(*mv_dir["vel_px"]))
            max_static_cancel_err = max(max_static_cancel_err, math.hypot(*mv_can["vel_px"]))
    require(max_static_direct_err == 0.0, f"static unjittered MV not exact zero: {max_static_direct_err}")
    require(max_static_cancel_err <= M29_VELOCITY_ANALYTICAL_TOL_PX, f"static jitter-canceled MV err: {max_static_cancel_err}")

    # 3. (b) Camera pan + orbit over static world = exact analytical <= 1e-9 px
    # Pure lateral pan closed-form check: camera looking along -Z, shifting +dx along +X
    dx_pan = 0.25
    depth_test = 20.0
    c_pan_prev = build_camera_rows_f64((0.0, 2.0, 0.0), (0.0, 2.0, -10.0), 60.0, w, h, jitter_px=halton23_jitter_px_f64(3))
    c_pan_curr = build_camera_rows_f64((dx_pan, 2.0, 0.0), (dx_pan, 2.0, -10.0), 60.0, w, h, jitter_px=halton23_jitter_px_f64(4))
    pt_pan = (1.5, 2.5, -depth_test)
    mv_pan = compute_motion_vector_f64(pt_pan, pt_pan, c_pan_curr, c_pan_prev, use_jittered_cancellation=True)
    # Camera moves +dx along +right => point moves -dx in camera space => ndc_x shifts -dx*sx/depth
    expected_pan_vx = (-dx_pan * c_pan_curr["sx"] / depth_test) * (0.5 * float(w))
    pan_closed_form_err = math.hypot(mv_pan["vel_px"][0] - expected_pan_vx, mv_pan["vel_px"][1])
    require(pan_closed_form_err <= M29_VELOCITY_ANALYTICAL_TOL_PX, f"pure pan closed-form err: {pan_closed_form_err}")

    # General orbit + dolly over static world
    c_orb_prev = build_camera_rows_f64((-14.0, 4.0, 20.0), (2.0, 1.5, -4.0), 55.0, w, h, jitter_px=halton23_jitter_px_f64(5))
    c_orb_curr = build_camera_rows_f64((-12.8, 4.35, 18.9), (2.6, 1.3, -4.5), 55.0, w, h, jitter_px=halton23_jitter_px_f64(6))
    max_orbit_err = 0.0
    for pt in static_pts:
        mv_shader = compute_motion_vector_f64(pt, pt, c_orb_curr, c_orb_prev, use_jittered_cancellation=True)
        # Independent direct world-to-pixel analytical projection
        p_c = project_camera_rel_f64(v3_sub(pt, c_orb_curr["eye"]), c_orb_curr["rows_unjittered"], w, h)["px"]
        p_p = project_camera_rel_f64(v3_sub(pt, c_orb_prev["eye"]), c_orb_prev["rows_unjittered"], w, h)["px"]
        err = math.hypot(mv_shader["vel_px"][0] - (p_c[0] - p_p[0]), mv_shader["vel_px"][1] - (p_c[1] - p_p[1]))
        max_orbit_err = max(max_orbit_err, err)
    require(max_orbit_err <= M29_VELOCITY_ANALYTICAL_TOL_PX, f"camera orbit MV err: {max_orbit_err}")

    # 4. (c) Moving + rotating + scaling dynamic instance (prev_model vs curr_model) + simultaneous camera orbit
    prev_pos = (1.0, 1.2, -3.5)
    curr_pos = (2.25, 0.9, -2.65)
    prev_rot = quat_from_axis_angle_f64((0.2, 0.95, -0.25), math.radians(22.0))
    curr_rot = quat_from_axis_angle_f64((0.3, 0.90, -0.30), math.radians(36.5))
    prev_scale = (1.0, 1.0, 1.0)
    curr_scale = (1.02, 0.98, 1.01)

    local_verts = [
        (sx * 1.1, sy * 0.8, sz * 1.4)
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
        for sz in (-1.0, 1.0)
    ]
    prev_model = trs_to_mat4_f64(prev_pos, prev_rot, prev_scale)
    curr_model = trs_to_mat4_f64(curr_pos, curr_rot, curr_scale)
    max_dyn_err = 0.0
    dyn_vels: list[tuple[float, float]] = []
    max_fp16_vel_quant_px = 0.0
    for lv in local_verts:
        w_prev = transform_point_trs_f64(lv, prev_pos, prev_rot, prev_scale)
        w_curr = transform_point_trs_f64(lv, curr_pos, curr_rot, curr_scale)
        w_prev_m = mat4_mul_point_f64(prev_model, lv)
        w_curr_m = mat4_mul_point_f64(curr_model, lv)
        require(v3_len(v3_sub(w_prev, w_prev_m)) <= 1e-12 and v3_len(v3_sub(w_curr, w_curr_m)) <= 1e-12, "mat4 vs TRS mismatch")
        mv = compute_motion_vector_f64(w_curr, w_prev, c_orb_curr, c_orb_prev, use_jittered_cancellation=True)
        # Independent analytical reference projection
        p_c = project_camera_rel_f64(v3_sub(w_curr, c_orb_curr["eye"]), c_orb_curr["rows_unjittered"], w, h)["px"]
        p_p = project_camera_rel_f64(v3_sub(w_prev, c_orb_prev["eye"]), c_orb_prev["rows_unjittered"], w, h)["px"]
        err = math.hypot(mv["vel_px"][0] - (p_c[0] - p_p[0]), mv["vel_px"][1] - (p_c[1] - p_p[1]))
        max_dyn_err = max(max_dyn_err, err)
        dyn_vels.append(mv["vel_px"])
        # Verify R16G16_FLOAT UV velocity quantization precision stays well below M29 0.1 px GPU tolerance
        q_uv_x = float16_roundtrip_f64(mv["vel_uv"][0])
        q_uv_y = float16_roundtrip_f64(mv["vel_uv"][1])
        q_err_px = math.hypot(q_uv_x * w - mv["vel_px"][0], q_uv_y * h - mv["vel_px"][1])
        max_fp16_vel_quant_px = max(max_fp16_vel_quant_px, q_err_px)

    require(max_dyn_err <= M29_VELOCITY_ANALYTICAL_TOL_PX, f"dynamic instance MV err: {max_dyn_err}")
    # Verify rotation induces genuine velocity variation across rigid-body corners
    vx_span = max(v[0] for v in dyn_vels) - min(v[0] for v in dyn_vels)
    vy_span = max(v[1] for v in dyn_vels) - min(v[1] for v in dyn_vels)
    require(vx_span > 5.0 and vy_span > 5.0, f"expected rotational velocity spread, got ({vx_span}, {vy_span})")
    require(max_fp16_vel_quant_px < M29_GPU_VELOCITY_TOL_PX, f"FP16 UV velocity quantization {max_fp16_vel_quant_px} >= 0.1 px")

    # 5. (d) Unjittered vs jittered pixel picking invariance
    # Scene: foreground axis-aligned quad entity_id=42 at z=-5.0 (x in [-1.2, 1.2], y in [-0.9, 0.9])
    #        in front of background plane entity_id=7 at z=-12.0.
    pw, ph = 64, 48
    cam_unjit = build_camera_rows_f64((0.0, 0.0, 0.0), (0.0, 0.0, -10.0), 60.0, pw, ph, jitter_px=(0.0, 0.0))

    def trace_entity(ray_o: Sequence[float], ray_d: Sequence[float]) -> tuple[int, tuple[float, float, float]]:
        # Intersect z = -5.0 plane first (quad entity 42)
        t_fg = (-5.0 - ray_o[2]) / ray_d[2]
        hit_fg = v3_add(ray_o, v3_scale(ray_d, t_fg))
        if abs(hit_fg[0]) <= 1.2 and abs(hit_fg[1]) <= 0.9:
            return 42, hit_fg
        t_bg = (-12.0 - ray_o[2]) / ray_d[2]
        return 7, v3_add(ray_o, v3_scale(ray_d, t_bg))

    # Build unjittered baseline entity_id buffer
    base_ids = [[0] * pw for _ in range(ph)]
    base_hits: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * pw for _ in range(ph)]
    for y in range(ph):
        for x in range(pw):
            ro, rd = unjitter_pick_ray_f64(x + 0.5, y + 0.5, cam_unjit, subtract_jitter=False)
            eid, hpt = trace_entity(ro, rd)
            base_ids[y][x] = eid
            base_hits[y][x] = hpt

    # Identify interior pixels (all 4-neighbors share same entity_id, i.e., > 0.5 px from silhouette)
    interior_pixels: list[tuple[int, int]] = []
    for y in range(1, ph - 1):
        for x in range(1, pw - 1):
            c = base_ids[y][x]
            if (
                base_ids[y - 1][x] == c
                and base_ids[y + 1][x] == c
                and base_ids[y][x - 1] == c
                and base_ids[y][x + 1] == c
            ):
                interior_pixels.append((x, y))

    # Check across all 16 Halton jitter phases:
    # (i) Interior pixels pick identical entity_id even from jittered rasterized samples.
    # (ii) Unjittered pick ray (px - jitter) recovers 100% identical entity_id & world hit (<= 1e-12 m) on ALL pixels!
    interior_mismatches = 0
    compensated_mismatches = 0
    max_compensated_hit_err_m = 0.0
    for phase in range(M29_HALTON_PERIOD):
        jx, jy = halton23_jitter_px_f64(phase)
        cam_j = build_camera_rows_f64((0.0, 0.0, 0.0), (0.0, 0.0, -10.0), 60.0, pw, ph, jitter_px=(jx, jy))
        for x, y in interior_pixels:
            # A jittered rasterizer shifts geometry by (+jx, +jy), so pixel center samples (x+0.5-jx, y+0.5-jy)
            ro_s, rd_s = unjitter_pick_ray_f64(x + 0.5 - jx, y + 0.5 - jy, cam_unjit, subtract_jitter=False)
            eid_s, _ = trace_entity(ro_s, rd_s)
            if eid_s != base_ids[y][x]:
                interior_mismatches += 1
        for y in range(ph):
            for x in range(pw):
                # Jitter-compensated picking at jittered pixel coordinate (x+0.5+jx, y+0.5+jy)
                ro_c, rd_c = unjitter_pick_ray_f64(x + 0.5 + jx, y + 0.5 + jy, cam_j, subtract_jitter=True)
                eid_c, hit_c = trace_entity(ro_c, rd_c)
                if eid_c != base_ids[y][x]:
                    compensated_mismatches += 1
                max_compensated_hit_err_m = max(max_compensated_hit_err_m, v3_len(v3_sub(hit_c, base_hits[y][x])))

    require(interior_mismatches == 0, f"jittered interior picking mismatches: {interior_mismatches}")
    require(compensated_mismatches == 0, f"jitter-compensated picking mismatches: {compensated_mismatches}")
    require(max_compensated_hit_err_m <= 1e-12, f"picking world hit error: {max_compensated_hit_err_m}")

    # Verify R16G16_FLOAT binary file reader round-trip
    with tempfile.TemporaryDirectory(prefix="vectis-v06-m29-") as tmp:
        vel_path = Path(tmp) / "velocity.f16"
        vel_samples = [(0.0, 0.0), (0.0125, -0.00625), (-0.05, 0.025), (0.0005, -0.00025)]
        vel_path.write_bytes(b"".join(struct.pack("<2e", vx, vy) for vx, vy in vel_samples))
        decoded = read_f16x2(vel_path, 2, 2)
        for (vx, vy), (dx_f, dy_f) in zip(vel_samples, decoded):
            require(abs(dx_f - float16_roundtrip_f64(vx)) == 0.0 and abs(dy_f - float16_roundtrip_f64(vy)) == 0.0, "read_f16x2 mismatch")

    # Verify reversed-Z linear depth round-trip exactness
    max_z_rt_err = 0.0
    for d in (0.25, 1.0, 10.0, 128.0, 2048.0, 8192.0):
        rz = reversed_z_from_linear_depth_f64(d, 0.25, 8192.0)
        d_back = linear_depth_from_reversed_z_f64(rz, 0.25, 8192.0)
        max_z_rt_err = max(max_z_rt_err, abs(d_back - d) / d)
    require(max_z_rt_err <= 1e-12, f"reversed-Z round-trip rel err {max_z_rt_err}")

    return {
        "passed": True,
        "halton16_mean_px": [mean_x, mean_y],
        "halton16_max_abs_px": [round(max_abs_x, 6), round(max_abs_y, 6)],
        "static_direct_max_err_px": max_static_direct_err,
        "static_jitter_cancel_max_err_px": max_static_cancel_err,
        "pan_closed_form_err_px": pan_closed_form_err,
        "orbit_static_max_err_px": max_orbit_err,
        "dynamic_trs_max_err_px": max_dyn_err,
        "fp16_uv_velocity_max_quant_err_px": round(max_fp16_vel_quant_px, 6),
        "picking_interior_pixels_checked": len(interior_pixels) * M29_HALTON_PERIOD,
        "picking_interior_mismatches": interior_mismatches,
        "picking_compensated_mismatches": compensated_mismatches,
        "picking_compensated_max_hit_err_m": max_compensated_hit_err_m,
    }


# ---------------------------------------------------------------------------
# M30 Independent Float64 Reference Math: TAA Pipeline & Flicker Reduction
# ---------------------------------------------------------------------------

def rgb_to_ycocg_f64(rgb: Sequence[float]) -> tuple[float, float, float]:
    """Reversible RGB -> YCoCg color transform (Karis 2014 TAA neighborhood space)."""
    r, g, b = rgb[0], rgb[1], rgb[2]
    y = 0.25 * r + 0.50 * g + 0.25 * b
    co = 0.50 * r - 0.50 * b
    cg = -0.25 * r + 0.50 * g - 0.25 * b
    return (y, co, cg)


def ycocg_to_rgb_f64(ycocg: Sequence[float]) -> tuple[float, float, float]:
    """Exact inverse YCoCg -> RGB transform."""
    y, co, cg = ycocg[0], ycocg[1], ycocg[2]
    tmp = y - cg
    return (tmp + co, y + cg, tmp - co)


def karis_luma_weight_f64(rgb: Sequence[float]) -> float:
    """Karis anti-firefly luma weight w = 1 / (1 + max(luma, 0))."""
    return 1.0 / (1.0 + max(luminance_rec709(rgb), 0.0))


def karis_tonemap_rgb_f64(rgb: Sequence[float]) -> tuple[float, float, float]:
    """Reversible Karis HDR luma tonemap c / (1 + luma(c)) for firefly-safe TAA resolve."""
    w = karis_luma_weight_f64(rgb)
    return (rgb[0] * w, rgb[1] * w, rgb[2] * w)


def karis_inverse_tonemap_rgb_f64(rgb_tm: Sequence[float]) -> tuple[float, float, float]:
    """Exact inverse of karis_tonemap_rgb_f64: c_tm / max(1 - luma(c_tm), eps)."""
    denom = max(1.0 - luminance_rec709(rgb_tm), 1e-6)
    inv = 1.0 / denom
    return (rgb_tm[0] * inv, rgb_tm[1] * inv, rgb_tm[2] * inv)


def taa_clip_aabb_f64(
    aabb_min: Sequence[float],
    aabb_max: Sequence[float],
    center: Sequence[float],
    history: Sequence[float],
) -> tuple[float, float, float]:
    """Ray-to-AABB clip from history toward neighborhood center (Salvi 2016 / Karis 2014).

    Preserves chromaticity along the line segment from history to center instead
    of collapsing onto AABB corners.
    """
    ext = (
        0.5 * (aabb_max[0] - aabb_min[0]) + 1e-12,
        0.5 * (aabb_max[1] - aabb_min[1]) + 1e-12,
        0.5 * (aabb_max[2] - aabb_min[2]) + 1e-12,
    )
    mid = (
        0.5 * (aabb_max[0] + aabb_min[0]),
        0.5 * (aabb_max[1] + aabb_min[1]),
        0.5 * (aabb_max[2] + aabb_min[2]),
    )
    offset = (history[0] - mid[0], history[1] - mid[1], history[2] - mid[2])
    units = (abs(offset[0]) / ext[0], abs(offset[1]) / ext[1], abs(offset[2]) / ext[2])
    max_unit = max(units[0], units[1], units[2])
    if max_unit <= 1.0:
        return (history[0], history[1], history[2])
    # Clip along ray from history toward center (if center is inside AABB, equivalent to mid)
    v_to_h = (history[0] - center[0], history[1] - center[1], history[2] - center[2])
    t_min = 1.0
    for c in range(3):
        if history[c] > aabb_max[c] and v_to_h[c] > 1e-12:
            t_min = min(t_min, (aabb_max[c] - center[c]) / v_to_h[c])
        elif history[c] < aabb_min[c] and v_to_h[c] < -1e-12:
            t_min = min(t_min, (aabb_min[c] - center[c]) / v_to_h[c])
    t_min = saturate(t_min)
    return (
        clamp(center[0] + t_min * v_to_h[0], aabb_min[0], aabb_max[0]),
        clamp(center[1] + t_min * v_to_h[1], aabb_min[1], aabb_max[1]),
        clamp(center[2] + t_min * v_to_h[2], aabb_min[2], aabb_max[2]),
    )


def taa_variance_clip_ycocg_f64(
    neighborhood_rgb: Sequence[Sequence[float]],
    history_rgb: Sequence[float],
    gamma: float = 1.25,
    use_karis_weights: bool = True,
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """3x3 YCoCg mean/stddev variance clipping (mu +/- gamma*sigma) with optional Karis weighting.

    Returns (clipped_history_rgb, mu_ycocg, sigma_ycocg).
    """
    require(len(neighborhood_rgb) > 0, "empty neighborhood")
    m1 = [0.0, 0.0, 0.0]
    m2 = [0.0, 0.0, 0.0]
    w_sum = 0.0
    for rgb in neighborhood_rgb:
        yc = rgb_to_ycocg_f64(rgb)
        w = karis_luma_weight_f64(rgb) if use_karis_weights else 1.0
        w_sum += w
        for c in range(3):
            m1[c] += w * yc[c]
            m2[c] += w * yc[c] * yc[c]
    inv_w = 1.0 / max(w_sum, 1e-12)
    mu = (m1[0] * inv_w, m1[1] * inv_w, m1[2] * inv_w)
    sigma = tuple(math.sqrt(max(m2[c] * inv_w - mu[c] * mu[c], 0.0)) for c in range(3))
    aabb_min = (mu[0] - gamma * sigma[0], mu[1] - gamma * sigma[1], mu[2] - gamma * sigma[2])
    aabb_max = (mu[0] + gamma * sigma[0], mu[1] + gamma * sigma[1], mu[2] + gamma * sigma[2])

    hist_yc = rgb_to_ycocg_f64(history_rgb)
    clipped_yc = taa_clip_aabb_f64(aabb_min, aabb_max, mu, hist_yc)
    clipped_rgb = ycocg_to_rgb_f64(clipped_yc)
    return (max(clipped_rgb[0], 0.0), max(clipped_rgb[1], 0.0), max(clipped_rgb[2], 0.0)), mu, (sigma[0], sigma[1], sigma[2])


def taa_closest_depth_velocity_f64(
    depth_grid: Sequence[Sequence[float]],
    vel_grid: Sequence[Sequence[tuple[float, float]]],
    x: int,
    y: int,
    reversed_z: bool = True,
) -> tuple[float, float]:
    """3x3 closest-depth velocity dilation (default reversed_z=True: closest = MAX device Z)."""
    h = len(depth_grid)
    w = len(depth_grid[0])
    best_x, best_y = x, y
    best_d = depth_grid[y][x]
    for dy in (-1, 0, 1):
        ny = max(0, min(h - 1, y + dy))
        for dx in (-1, 0, 1):
            nx = max(0, min(w - 1, x + dx))
            d = depth_grid[ny][nx]
            if (d > best_d) if reversed_z else (d < best_d):
                best_d = d
                best_x, best_y = nx, ny
    return vel_grid[best_y][best_x]


def _sample_bilinear_rgb_f64(
    grid: Sequence[Sequence[Sequence[float]]],
    px_x: float,
    px_y: float,
) -> tuple[float, float, float]:
    """Bilinear sample at pixel-coordinate (px_x, px_y) where texel (i,j) center is (i+0.5, j+0.5)."""
    h = len(grid)
    w = len(grid[0])
    fx = clamp(px_x - 0.5, 0.0, float(w - 1))
    fy = clamp(px_y - 0.5, 0.0, float(h - 1))
    x0 = int(math.floor(fx))
    y0 = int(math.floor(fy))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    tx = fx - x0
    ty = fy - y0
    c00, c10 = grid[y0][x0], grid[y0][x1]
    c01, c11 = grid[y1][x0], grid[y1][x1]
    w00 = (1.0 - tx) * (1.0 - ty)
    w10 = tx * (1.0 - ty)
    w01 = (1.0 - tx) * ty
    w11 = tx * ty
    return (
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
    )


def sample_catmull_rom_5tap_f64(
    grid: Sequence[Sequence[Sequence[float]]],
    px_x: float,
    px_y: float,
) -> tuple[float, float, float]:
    """5-tap bicubic Catmull-Rom history filter (Jimenez / Unreal TAA) at pixel (px_x, px_y)."""
    h = len(grid)
    w = len(grid[0])
    sample_pos_x = px_x
    sample_pos_y = px_y
    tc1_x = math.floor(sample_pos_x - 0.5) + 0.5
    tc1_y = math.floor(sample_pos_y - 0.5) + 0.5
    fx = sample_pos_x - tc1_x
    fy = sample_pos_y - tc1_y
    fx2, fy2 = fx * fx, fy * fy
    fx3, fy3 = fx2 * fx, fy2 * fy

    w0_x = fx2 - 0.5 * (fx3 + fx)
    w1_x = 1.5 * fx3 - 2.5 * fx2 + 1.0
    w3_x = 0.5 * (fx3 - fx2)
    w2_x = 1.0 - w0_x - w1_x - w3_x

    w0_y = fy2 - 0.5 * (fy3 + fy)
    w1_y = 1.5 * fy3 - 2.5 * fy2 + 1.0
    w3_y = 0.5 * (fy3 - fy2)
    w2_y = 1.0 - w0_y - w1_y - w3_y

    w12_x = w1_x + w2_x
    w12_y = w1_y + w2_y
    tc0_x = clamp(tc1_x - 1.0, 0.5, float(w) - 0.5)
    tc3_x = clamp(tc1_x + 2.0, 0.5, float(w) - 0.5)
    tc12_x = clamp(tc1_x + w2_x / max(w12_x, 1e-9), 0.5, float(w) - 0.5)

    tc0_y = clamp(tc1_y - 1.0, 0.5, float(h) - 0.5)
    tc3_y = clamp(tc1_y + 2.0, 0.5, float(h) - 0.5)
    tc12_y = clamp(tc1_y + w2_y / max(w12_y, 1e-9), 0.5, float(h) - 0.5)

    taps = (
        (_sample_bilinear_rgb_f64(grid, tc12_x, tc0_y), w12_x * w0_y),
        (_sample_bilinear_rgb_f64(grid, tc0_x, tc12_y), w0_x * w12_y),
        (_sample_bilinear_rgb_f64(grid, tc12_x, tc12_y), w12_x * w12_y),
        (_sample_bilinear_rgb_f64(grid, tc3_x, tc12_y), w3_x * w12_y),
        (_sample_bilinear_rgb_f64(grid, tc12_x, tc3_y), w12_x * w3_y),
    )
    acc = [0.0, 0.0, 0.0]
    w_tot = 0.0
    for rgb, wt in taps:
        w_tot += wt
        acc[0] += rgb[0] * wt
        acc[1] += rgb[1] * wt
        acc[2] += rgb[2] * wt
    inv = 1.0 / max(w_tot, 1e-12)
    return (max(acc[0] * inv, 0.0), max(acc[1] * inv, 0.0), max(acc[2] * inv, 0.0))


def taa_resolve_frame_f64(
    curr_rgb: Sequence[Sequence[tuple[float, float, float]]],
    hist_rgb: Sequence[Sequence[tuple[float, float, float]]] | None,
    vel_px_grid: Sequence[Sequence[tuple[float, float]]],
    depth_curr: Sequence[Sequence[float]],
    depth_prev: Sequence[Sequence[float]] | None = None,
    history_valid: bool = True,
    blend_alpha: float = 0.10,
    gamma: float = 1.25,
    reversed_z: bool = True,
    depth_disocclusion_thresh: float | None = None,
) -> tuple[list[list[tuple[float, float, float]]], dict[str, int]]:
    """Full-frame float64 reference TAA resolve with velocity dilation, Catmull-Rom,
    YCoCg variance clipping, Karis luma weighting, and disocclusion reset."""
    h = len(curr_rgb)
    w = len(curr_rgb[0])
    out: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    resets = 0
    if not history_valid or hist_rgb is None:
        for y in range(h):
            for x in range(w):
                out[y][x] = curr_rgb[y][x]
        return out, {"history_resets": w * h, "total_pixels": w * h}

    for y in range(h):
        for x in range(w):
            vx, vy = taa_closest_depth_velocity_f64(depth_curr, vel_px_grid, x, y, reversed_z=reversed_z)
            prev_x = (x + 0.5) - vx
            prev_y = (y + 0.5) - vy
            # Off-screen disocclusion reset
            if prev_x < 0.0 or prev_x >= float(w) or prev_y < 0.0 or prev_y >= float(h):
                out[y][x] = curr_rgb[y][x]
                resets += 1
                continue
            # Optional depth-jump disocclusion reset
            if depth_disocclusion_thresh is not None and depth_prev is not None:
                px_i = max(0, min(w - 1, int(math.floor(prev_x))))
                py_i = max(0, min(h - 1, int(math.floor(prev_y))))
                dc = depth_curr[y][x]
                dp = depth_prev[py_i][px_i]
                if abs(dc - dp) > depth_disocclusion_thresh * max(abs(dc), 1e-4):
                    out[y][x] = curr_rgb[y][x]
                    resets += 1
                    continue

            neigh = [
                curr_rgb[max(0, min(h - 1, y + dy))][max(0, min(w - 1, x + dx))]
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
            ]
            hist_sample = sample_catmull_rom_5tap_f64(hist_rgb, prev_x, prev_y)
            clipped_hist, _, _ = taa_variance_clip_ycocg_f64(neigh, hist_sample, gamma=gamma, use_karis_weights=True)

            # Karis-weighted HDR temporal resolve (anti-firefly)
            c_tm = karis_tonemap_rgb_f64(curr_rgb[y][x])
            h_tm = karis_tonemap_rgb_f64(clipped_hist)
            blended_tm = v3_lerp(h_tm, c_tm, blend_alpha)
            resolved = karis_inverse_tonemap_rgb_f64(blended_tm)
            out[y][x] = (max(resolved[0], 0.0), max(resolved[1], 0.0), max(resolved[2], 0.0))

    return out, {"history_resets": resets, "total_pixels": w * h}


def self_test_m30_taa_reference() -> dict[str, Any]:
    """Exhaustive M30 unit checks: YCoCg, Karis firefly clamp, variance clip, dilation, reset, >=5x flicker drop."""
    # 1. Reversible RGB <-> YCoCg transform (<= 1e-12 across SDR & HDR values)
    test_colors = [
        (0.0, 0.0, 0.0),
        (1.0, 1.0, 1.0),
        (1.0, 0.0, 0.0),
        (0.0, 1.0, 0.0),
        (0.0, 0.0, 1.0),
        (0.18, 0.42, 0.77),
        (12.5, 0.03, 184.2),
        (1024.0, 512.25, 0.0001),
    ]
    max_ycocg_err = 0.0
    max_karis_rt_err = 0.0
    for rgb in test_colors:
        rt = ycocg_to_rgb_f64(rgb_to_ycocg_f64(rgb))
        max_ycocg_err = max(max_ycocg_err, max(abs(rt[c] - rgb[c]) for c in range(3)))
        kt = karis_inverse_tonemap_rgb_f64(karis_tonemap_rgb_f64(rgb))
        scale = max(1.0, max(rgb))
        max_karis_rt_err = max(max_karis_rt_err, max(abs(kt[c] - rgb[c]) / scale for c in range(3)))
    require(max_ycocg_err <= M30_YCOCG_ROUNDTRIP_TOL, f"YCoCg roundtrip err {max_ycocg_err}")
    require(max_karis_rt_err <= 1e-9, f"Karis tonemap roundtrip rel err {max_karis_rt_err}")

    # 2. Karis luma weighting anti-firefly clamp verification
    base_patch = [(0.2, 0.2, 0.2)] * 8 + [(120.0, 110.0, 95.0)]  # single 110-nit specular firefly
    unweighted_mean_y = sum(luminance_rec709(c) for c in base_patch) / 9.0
    w_sum = sum(karis_luma_weight_f64(c) for c in base_patch)
    karis_mean_y = sum(karis_luma_weight_f64(c) * luminance_rec709(c) for c in base_patch) / w_sum
    firefly_suppression_ratio = unweighted_mean_y / max(karis_mean_y, 1e-12)
    require(
        firefly_suppression_ratio > 25.0 and karis_mean_y < 0.5,
        f"Karis weight failed to suppress firefly: unweighted={unweighted_mean_y:.3f}, karis={karis_mean_y:.3f}",
    )

    # 3. 3x3 variance clipping (mu +/- gamma*sigma) bounds & flat ghost rejection
    neigh = [
        (0.40, 0.50, 0.60), (0.42, 0.51, 0.58), (0.39, 0.49, 0.61),
        (0.41, 0.52, 0.59), (0.40, 0.50, 0.60), (0.43, 0.48, 0.62),
        (0.38, 0.51, 0.57), (0.41, 0.49, 0.60), (0.42, 0.50, 0.59),
    ]
    gamma = 1.25
    # Inside-box history must pass untouched
    clipped_in, mu, sig = taa_variance_clip_ycocg_f64(neigh, (0.405, 0.502, 0.595), gamma=gamma, use_karis_weights=False)
    require(max(abs(clipped_in[c] - (0.405, 0.502, 0.595)[c]) for c in range(3)) < 1e-12, "in-box history modified")
    # Extreme ghost outlier must be pulled strictly inside [mu - gamma*sig, mu + gamma*sig]
    clipped_out, _, _ = taa_variance_clip_ycocg_f64(neigh, (0.95, 0.05, 0.05), gamma=gamma, use_karis_weights=False)
    clipped_yc = rgb_to_ycocg_f64(clipped_out)
    for c in range(3):
        require(
            mu[c] - gamma * sig[c] - 1e-9 <= clipped_yc[c] <= mu[c] + gamma * sig[c] + 1e-9,
            f"variance clip violated bound on ch {c}: {clipped_yc[c]} vs {mu[c]} +/- {gamma * sig[c]}",
        )
    # Flat neighborhood (sigma == 0) must snap stale ghost exactly to constant value
    flat_clipped, _, _ = taa_variance_clip_ycocg_f64([(0.3, 0.6, 0.2)] * 9, (0.9, 0.1, 0.8), gamma=1.25, use_karis_weights=False)
    require(max(abs(flat_clipped[c] - (0.3, 0.6, 0.2)[c]) for c in range(3)) < 1e-12, "flat variance clip failed")

    # 4. Closest-depth 3x3 velocity dilation on foreground silhouette edge (reversed-Z & standard-Z)
    d_rev = [
        [0.15, 0.15, 0.15, 0.15, 0.15],
        [0.15, 0.85, 0.85, 0.15, 0.15],
        [0.15, 0.85, 0.85, 0.15, 0.15],
        [0.15, 0.15, 0.15, 0.15, 0.15],
        [0.15, 0.15, 0.15, 0.15, 0.15],
    ]
    vel_edge = [[(0.0, 0.0) for _ in range(5)] for _ in range(5)]
    for yy in (1, 2):
        for xx in (1, 2):
            vel_edge[yy][xx] = (4.5, -1.25)
    # Pixel (3, 2) is background depth 0.15 immediately adjacent to moving foreground (2, 2) at z=0.85
    dilated_rev = taa_closest_depth_velocity_f64(d_rev, vel_edge, 3, 2, reversed_z=True)
    require(dilated_rev == (4.5, -1.25), f"reversed-Z closest-depth dilation failed: {dilated_rev}")
    # Also verify non-reversed (linear depth) mode where foreground is smaller (closer) depth
    d_lin = [[10.0 if v < 0.5 else 2.0 for v in row] for row in d_rev]
    dilated_lin = taa_closest_depth_velocity_f64(d_lin, vel_edge, 3, 2, reversed_z=False)
    require(dilated_lin == (4.5, -1.25), f"linear-depth closest-depth dilation failed: {dilated_lin}")

    # 5. Disocclusion & camera-cut history reset checks
    tiny_curr = [[(0.2, 0.7, 0.3) for _ in range(8)] for _ in range(8)]
    tiny_hist = [[(0.9, 0.1, 0.1) for _ in range(8)] for _ in range(8)]
    tiny_vel_zero = [[(0.0, 0.0) for _ in range(8)] for _ in range(8)]
    tiny_vel_offscreen = [[(20.0, 0.0) for _ in range(8)] for _ in range(8)]
    tiny_d_curr = [[0.5 for _ in range(8)] for _ in range(8)]
    tiny_d_prev_jump = [[0.1 for _ in range(8)] for _ in range(8)]

    res_cut, st_cut = taa_resolve_frame_f64(tiny_curr, tiny_hist, tiny_vel_zero, tiny_d_curr, history_valid=False)
    require(st_cut["history_resets"] == 64 and res_cut[4][4] == tiny_curr[4][4], "camera cut did not reset history")
    res_off, st_off = taa_resolve_frame_f64(tiny_curr, tiny_hist, tiny_vel_offscreen, tiny_d_curr, history_valid=True)
    require(st_off["history_resets"] == 64 and res_off[4][4] == tiny_curr[4][4], "off-screen reprojection did not reset history")
    res_dep, st_dep = taa_resolve_frame_f64(
        tiny_curr, tiny_hist, tiny_vel_zero, tiny_d_curr, depth_prev=tiny_d_prev_jump,
        history_valid=True, depth_disocclusion_thresh=0.1,
    )
    require(st_dep["history_resets"] == 64 and res_dep[4][4] == tiny_curr[4][4], "depth disocclusion did not reset history")

    # 6. Synthetic thin-wire railing + high-frequency checkerboard pan sequence (>= 5x flicker reduction!)
    sw, sh = 48, 32
    n_frames = 28
    warmup = 12
    vx, vy = 0.37, 0.19  # slow subpixel camera pan per frame

    def eval_thin_wire_checker(u: float, v: float) -> tuple[float, float, float]:
        # Upper half: sub-pixel vertical + diagonal wrought-iron railings (width ~0.36 px)
        # Lower half: near-Nyquist checkerboard (1.35 px period)
        if v < 16.0:
            v_wire = abs(((u % 5.0) + 5.0) % 5.0 - 2.5) < 0.18
            d_wire = abs((((u + 0.65 * v) % 7.0) + 7.0) % 7.0 - 3.5) < 0.17
            val = 0.05 if (v_wire or d_wire) else 0.90
        else:
            cx = int(math.floor(u / 1.35))
            cy = int(math.floor(v / 1.35))
            val = 0.88 if ((cx + cy) & 1) == 0 else 0.10
        return (val, val * 0.98, val * 0.95)

    vel_const = [[(vx, vy) for _ in range(sw)] for _ in range(sh)]
    depth_flat = [[0.5 for _ in range(sw)] for _ in range(sh)]

    unjit_luma_seq: list[list[list[float]]] = []
    taa_luma_seq: list[list[list[float]]] = []
    hist: list[list[tuple[float, float, float]]] | None = None

    for t in range(n_frames):
        jx, jy = halton23_jitter_px_f64(t)
        unjit_frame: list[list[float]] = [[0.0] * sw for _ in range(sh)]
        jit_frame: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * sw for _ in range(sh)]
        for y in range(sh):
            for x in range(sw):
                c_u = eval_thin_wire_checker((x + 0.5) - vx * t, (y + 0.5) - vy * t)
                unjit_frame[y][x] = luminance_rec709(c_u)
                # Jitter shifts projected geometry by (+jx, +jy) -> sample continuous scene at (x+0.5-jx, y+0.5-jy)
                jit_frame[y][x] = eval_thin_wire_checker((x + 0.5 - jx) - vx * t, (y + 0.5 - jy) - vy * t)

        resolved, _ = taa_resolve_frame_f64(
            jit_frame, hist, vel_const, depth_flat,
            history_valid=(t > 0), blend_alpha=0.10, gamma=1.25, reversed_z=True,
        )
        hist = resolved
        if t >= warmup:
            unjit_luma_seq.append(unjit_frame)
            taa_luma_seq.append([[luminance_rec709(resolved[y][x]) for x in range(sw)] for y in range(sh)])

    # Crop interior region away from pan inflow border (top/left edges reset due to off-screen pan inflow)
    roi_mask = [[(6 <= x < sw - 4 and 4 <= y < sh - 4) for x in range(sw)] for y in range(sh)]
    m_unjit = compute_temporal_flicker_energy_f64(unjit_luma_seq, mask=roi_mask)
    m_taa = compute_temporal_flicker_energy_f64(taa_luma_seq, mask=roi_mask)
    flicker_ratio = m_unjit["highpass_flicker_energy"] / max(m_taa["highpass_flicker_energy"], 1e-12)
    diff_var_ratio = m_unjit["frame_diff_var"] / max(m_taa["frame_diff_var"], 1e-12)
    require(
        flicker_ratio >= M30_TAA_FLICKER_REDUCTION_MIN,
        f"TAA high-pass flicker reduction {flicker_ratio:.2f}x < {M30_TAA_FLICKER_REDUCTION_MIN}x "
        f"(unjit={m_unjit['highpass_flicker_energy']:.6f}, taa={m_taa['highpass_flicker_energy']:.6f})",
    )
    require(
        diff_var_ratio >= M30_TAA_FLICKER_REDUCTION_MIN,
        f"TAA frame-diff variance reduction {diff_var_ratio:.2f}x < {M30_TAA_FLICKER_REDUCTION_MIN}x",
    )

    # Anti-blur check: compare final frame against 8x8 supersampled ground truth (TAA must reduce RMSE significantly!)
    t_last = n_frames - 1
    ss_sq_unjit = 0.0
    ss_sq_taa = 0.0
    ss_cnt = 0
    for y in range(4, sh - 4):
        for x in range(6, sw - 4):
            acc = 0.0
            for sy in range(8):
                for sx in range(8):
                    u_s = (x + (sx + 0.5) / 8.0) - vx * t_last
                    v_s = (y + (sy + 0.5) / 8.0) - vy * t_last
                    acc += luminance_rec709(eval_thin_wire_checker(u_s, v_s))
            gt = acc / 64.0
            du = unjit_luma_seq[-1][y][x] - gt
            dt = taa_luma_seq[-1][y][x] - gt
            ss_sq_unjit += du * du
            ss_sq_taa += dt * dt
            ss_cnt += 1
    rmse_unjit = math.sqrt(ss_sq_unjit / float(ss_cnt))
    rmse_taa = math.sqrt(ss_sq_taa / float(ss_cnt))
    require(
        rmse_taa < 0.70 * rmse_unjit,
        f"TAA failed to improve supersampled RMSE: unjit={rmse_unjit:.4f}, taa={rmse_taa:.4f}",
    )

    return {
        "passed": True,
        "ycocg_max_roundtrip_err": max_ycocg_err,
        "karis_tonemap_max_rel_err": max_karis_rt_err,
        "karis_firefly_suppression_ratio": round(firefly_suppression_ratio, 3),
        "closest_depth_dilation_verified": True,
        "disocclusion_reset_cases_verified": 3,
        "unjittered_highpass_flicker": round(m_unjit["highpass_flicker_energy"], 6),
        "taa_highpass_flicker": round(m_taa["highpass_flicker_energy"], 6),
        "taa_flicker_reduction_x": round(flicker_ratio, 3),
        "taa_frame_diff_var_reduction_x": round(diff_var_ratio, 3),
        "unjittered_vs_ss8x8_rmse": round(rmse_unjit, 5),
        "taa_vs_ss8x8_rmse": round(rmse_taa, 5),
    }


# ---------------------------------------------------------------------------
# M31 Independent Float64 Reference Math: Hi-Z SSR, GGX VNDF & Hybrid Blend
# ---------------------------------------------------------------------------

def build_ssr_hiz_min_depth_pyramid_f64(
    linear_depth_grid: Sequence[Sequence[float]],
) -> list[list[list[float]]]:
    """Build conservative closest-surface Hi-Z mip pyramid (min linear depth per 2x2 block).

    Note: Occlusion culling Hi-Z stores farthest depth (min reversed-Z / max linear depth),
    whereas SSR empty-space skipping stores closest depth (max reversed-Z / min linear depth).
    """
    mips: list[list[list[float]]] = [[list(row) for row in linear_depth_grid]]
    while len(mips[-1]) > 1 or len(mips[-1][0]) > 1:
        prev = mips[-1]
        ph, pw = len(prev), len(prev[0])
        nh = max(1, (ph + 1) // 2)
        nw = max(1, (pw + 1) // 2)
        nxt = [[0.0] * nw for _ in range(nh)]
        for y in range(nh):
            y0, y1 = min(2 * y, ph - 1), min(2 * y + 1, ph - 1)
            for x in range(nw):
                x0, x1 = min(2 * x, pw - 1), min(2 * x + 1, pw - 1)
                nxt[y][x] = min(prev[y0][x0], prev[y0][x1], prev[y1][x0], prev[y1][x1])
        mips.append(nxt)
    return mips


def ssr_confidence_f64(
    hit_uv: Sequence[float],
    ray_dir: Sequence[float],
    cam_forward: Sequence[float],
    depth_delta_m: float,
    thickness_m: float,
    roughness: float,
    border_margin: float = 0.10,
    rough_fade_start: float = 0.35,
    rough_fade_end: float = 0.55,
) -> float:
    """Smooth [0, 1] SSR hit confidence combining border, camera-facing, thickness & roughness fades."""
    u, v = hit_uv[0], hit_uv[1]
    if u <= 0.0 or u >= 1.0 or v <= 0.0 or v >= 1.0:
        return 0.0
    if depth_delta_m < 0.0 or depth_delta_m >= thickness_m:
        return 0.0
    edge_dist = min(u, 1.0 - u, v, 1.0 - v)
    border_fade = smoothstep(0.0, border_margin, edge_dist)
    # Rays heading backward toward the camera (dot(ray_dir, cam_forward) < 0) fade smoothly to 0
    fwd_dot = v3_dot(v3_norm(ray_dir), v3_norm(cam_forward))
    facing_fade = smoothstep(-0.35, 0.15, fwd_dot)
    thickness_fade = 1.0 - smoothstep(0.5 * thickness_m, thickness_m, depth_delta_m)
    roughness_fade = 1.0 - smoothstep(rough_fade_start, rough_fade_end, roughness)
    return saturate(border_fade * facing_fade * thickness_fade * roughness_fade)


def ssr_ray_march_heightfield_f64(
    world_origin: Sequence[float],
    ray_dir: Sequence[float],
    cam: dict[str, Any],
    hiz_linear_depth: Sequence[Sequence[Sequence[float]]],
    roughness: float = 0.10,
    max_dist_m: float = 40.0,
    thickness_m: float = 0.35,
    max_steps: int = 128,
    binary_refine_steps: int = 8,
) -> dict[str, Any]:
    """Analytical Hi-Z accelerated screen-space ray march against a linear-depth pyramid.

    Steps hierarchically when ray depth is strictly in front of a coarse mip cell's
    minimum depth, descends to mip 0 near potential intersections, and refines hits
    via binary search.
    """
    r_dir = v3_norm(ray_dir)
    w, h = cam["width"], cam["height"]
    max_mip = len(hiz_linear_depth) - 1
    dt_base = max_dist_m / float(max_steps)

    # Start slightly offset along ray to avoid self-intersection
    t_prev = 0.05
    t_curr = t_prev
    mip = min(2, max_mip)
    steps_taken = 0

    while steps_taken < max_steps and t_curr <= max_dist_m:
        steps_taken += 1
        step_scale = float(1 << mip)
        t_next = min(t_curr + dt_base * step_scale, max_dist_m)
        pt = v3_add(world_origin, v3_scale(r_dir, t_next))
        p_rel = v3_sub(pt, cam["eye"])
        fwd_depth = v3_dot(p_rel, cam["forward"])
        if fwd_depth <= cam["near"] or fwd_depth >= cam["far"]:
            return {"hit": False, "confidence": 0.0, "steps": steps_taken, "reason": "clip_z"}
        proj = project_camera_rel_f64(p_rel, cam["rows_unjittered"], w, h)
        u, v = proj["uv"]
        if u < 0.0 or u >= 1.0 or v < 0.0 or v >= 1.0:
            return {"hit": False, "confidence": 0.0, "steps": steps_taken, "reason": "off_screen"}

        mip_grid = hiz_linear_depth[mip]
        mh, mw = len(mip_grid), len(mip_grid[0])
        mx = max(0, min(mw - 1, int(math.floor(u * mw))))
        my = max(0, min(mh - 1, int(math.floor(v * mh))))
        cell_min_depth = mip_grid[my][mx]

        if fwd_depth < cell_min_depth:
            # Guaranteed empty space in front of cell -> advance & try coarser mip
            t_prev = t_next
            t_curr = t_next
            mip = min(mip + 1, max_mip)
            continue

        if mip > 0:
            # Potential intersection inside coarse tile -> descend mip without advancing past t_curr
            mip -= 1
            continue

        # At mip 0: check thickness window [0, thickness_m]
        delta = fwd_depth - cell_min_depth
        if 0.0 <= delta <= thickness_m:
            # Binary search refinement in [t_prev, t_next]
            lo, hi = t_prev, t_next
            best_t = t_next
            best_uv = (u, v)
            best_delta = delta
            for _ in range(binary_refine_steps):
                mid = 0.5 * (lo + hi)
                pm = v3_add(world_origin, v3_scale(r_dir, mid))
                pm_rel = v3_sub(pm, cam["eye"])
                dm = v3_dot(pm_rel, cam["forward"])
                if dm <= cam["near"]:
                    lo = mid
                    continue
                proj_m = project_camera_rel_f64(pm_rel, cam["rows_unjittered"], w, h)
                um, vm = proj_m["uv"]
                if um < 0.0 or um >= 1.0 or vm < 0.0 or vm >= 1.0:
                    hi = mid
                    continue
                ix = max(0, min(w - 1, int(math.floor(um * w))))
                iy = max(0, min(h - 1, int(math.floor(vm * h))))
                z_scene = hiz_linear_depth[0][iy][ix]
                d_m = dm - z_scene
                if d_m >= 0.0:
                    hi = mid
                    if d_m <= thickness_m:
                        best_t = mid
                        best_uv = (um, vm)
                        best_delta = d_m
                else:
                    lo = mid
            conf = ssr_confidence_f64(best_uv, r_dir, cam["forward"], best_delta, thickness_m, roughness)
            return {
                "hit": conf > 0.0,
                "hit_uv": best_uv,
                "hit_px": (best_uv[0] * w, best_uv[1] * h),
                "ray_t": best_t,
                "depth_delta_m": best_delta,
                "confidence": conf,
                "steps": steps_taken,
                "reason": "hit" if conf > 0.0 else "confidence_zero",
            }
        # Behind a thin foreground occluder (delta > thickness_m): keep marching past it!
        t_prev = t_next
        t_curr = t_next

    return {"hit": False, "confidence": 0.0, "steps": steps_taken, "reason": "miss"}


def ggx_lambda_f64(cos_theta: float, alpha: float) -> float:
    """Smith GGX Lambda(w) for isotropic roughness alpha = roughness^2."""
    c = clamp(cos_theta, 1e-6, 1.0)
    tan2 = max(1.0 - c * c, 0.0) / (c * c)
    return 0.5 * (-1.0 + math.sqrt(1.0 + alpha * alpha * tan2))


def ggx_g1_smith_f64(cos_theta: float, alpha: float) -> float:
    return 1.0 / (1.0 + ggx_lambda_f64(cos_theta, alpha))


def ggx_g2_correlated_f64(ndotv: float, ndotl: float, alpha: float) -> float:
    return 1.0 / (1.0 + ggx_lambda_f64(ndotv, alpha) + ggx_lambda_f64(ndotl, alpha))


def ggx_ndf_d_f64(ndoth: float, alpha: float) -> float:
    a2 = alpha * alpha
    denom = ndoth * ndoth * (a2 - 1.0) + 1.0
    return a2 / (PI * max(denom * denom, 1e-15))


def ggx_vndf_pdf_h_f64(ve: Sequence[float], h_vec: Sequence[float], alpha: float) -> float:
    """Exact Heitz 2018 GGX VNDF density D_V(H) = G1(V) * max(dot(V, H), 0) * D(H) / V.z."""
    vz = max(ve[2], 1e-6)
    vh = max(v3_dot(ve, h_vec), 0.0)
    hz = max(h_vec[2], 0.0)
    if vh <= 0.0 or hz <= 0.0:
        return 0.0
    return ggx_g1_smith_f64(vz, alpha) * vh * ggx_ndf_d_f64(hz, alpha) / vz


def sample_ggx_vndf_heitz_f64(
    ve: Sequence[float],
    alpha: float,
    u1: float,
    u2: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
    """Heitz 2018 exact GGX VNDF importance sampler in tangent space (+Z = macro normal).

    Returns (half_vector_H, reflected_light_L, single_scatter_weight_G2_over_G1).
    """
    a = max(alpha, 1e-4)
    vh = v3_norm((a * ve[0], a * ve[1], ve[2]))
    lensq = vh[0] * vh[0] + vh[1] * vh[1]
    if lensq > 1e-12:
        inv_l = 1.0 / math.sqrt(lensq)
        t1 = (-vh[1] * inv_l, vh[0] * inv_l, 0.0)
    else:
        t1 = (1.0, 0.0, 0.0)
    t2 = v3_cross(vh, t1)

    r = math.sqrt(clamp(u1, 0.0, 0.9999999999))
    phi = TWO_PI * u2
    pt1 = r * math.cos(phi)
    pt2 = r * math.sin(phi)
    s = 0.5 * (1.0 + vh[2])
    pt2 = (1.0 - s) * math.sqrt(max(1.0 - pt1 * pt1, 0.0)) + s * pt2
    nh_z = math.sqrt(max(0.0, 1.0 - pt1 * pt1 - pt2 * pt2))
    nh = v3_add(v3_add(v3_scale(t1, pt1), v3_scale(t2, pt2)), v3_scale(vh, nh_z))
    h_vec = v3_norm((a * nh[0], a * nh[1], max(0.0, nh[2])))

    l_vec = v3_reflect((-ve[0], -ve[1], -ve[2]), h_vec)
    if l_vec[2] <= 0.0:
        return h_vec, l_vec, 0.0
    # Exact VNDF estimator weight (for F=1): G2(V, L) / G1(V) in (0, 1]
    weight = ggx_g2_correlated_f64(ve[2], l_vec[2], a) / max(ggx_g1_smith_f64(ve[2], a), 1e-12)
    return h_vec, l_vec, weight


def hybrid_reflection_weights_f64(
    ssr_confidence: float,
    roughness: float,
    dxr_available: bool = True,
    dxr_hit_confidence: float = 1.0,
    dxr_rough_start: float = 0.55,
    dxr_rough_end: float = 0.85,
) -> tuple[float, float, float]:
    """Compute energy-conserving hybrid reflection weights (w_ssr, w_dxr, w_ibl) summing to 1.0.

    - Screen-space hit takes priority weighted by smooth ssr_confidence in [0, 1].
    - Residual (1 - w_ssr) blends smoothly between inline DXR 1.1 glossy reflections
      (fading out smoothly over high roughness [dxr_rough_start, dxr_rough_end]) and
      V0.5 Split-Sum IBL.
    - When dxr_available=False (non-DXR fallback), w_dxr == 0.0 and w_ssr + w_ibl == 1.0.
    """
    w_ssr = saturate(ssr_confidence)
    residual = 1.0 - w_ssr
    if dxr_available:
        dxr_rough_gate = 1.0 - smoothstep(dxr_rough_start, dxr_rough_end, roughness)
        w_dxr = residual * dxr_rough_gate * saturate(dxr_hit_confidence)
    else:
        w_dxr = 0.0
    w_ibl = max(0.0, 1.0 - w_ssr - w_dxr)
    return (w_ssr, w_dxr, w_ibl)


def self_test_m31_hybrid_reflections() -> dict[str, Any]:
    """Exhaustive M31 unit checks: Hi-Z SSR ray march, confidence fades, GGX VNDF, weight conservation."""
    # 1. Synthetic depth heightfield:
    #    Camera at (0, 2.0, 0) looking along -Z toward a vertical back wall at z = -10.0,
    #    wet floor at y = 0.0, plus a thin floating blocker slab at z = -5.0 (x in [-0.6, 0.6], y in [0.9, 1.5]).
    w, h = 64, 48
    cam = build_camera_rows_f64((0.0, 2.0, 0.0), (0.0, 1.4, -10.0), 60.0, w, h)
    depth_grid = [[cam["far"]] * w for _ in range(h)]

    for y in range(h):
        for x in range(w):
            ro, rd = unjitter_pick_ray_f64(x + 0.5, y + 0.5, cam, subtract_jitter=False)
            best_t = cam["far"]
            # Floor y = 0.0
            if rd[1] < -1e-6:
                t_fl = (0.0 - ro[1]) / rd[1]
                if t_fl > 0.0:
                    p_fl = v3_add(ro, v3_scale(rd, t_fl))
                    if -10.0 <= p_fl[2] <= 0.0:
                        best_t = min(best_t, t_fl)
            # Back wall z = -10.0 (y in [0.0, 4.5], x in [-6.0, 6.0])
            if rd[2] < -1e-6:
                t_wl = (-10.0 - ro[2]) / rd[2]
                if t_wl > 0.0:
                    p_wl = v3_add(ro, v3_scale(rd, t_wl))
                    if 0.0 <= p_wl[1] <= 4.5 and abs(p_wl[0]) <= 6.0:
                        best_t = min(best_t, t_wl)
                # Thin foreground floating slab at z = -5.0 (x in [-0.6, 0.6], y in [0.9, 1.5])
                t_sl = (-5.0 - ro[2]) / rd[2]
                if t_sl > 0.0:
                    p_sl = v3_add(ro, v3_scale(rd, t_sl))
                    if abs(p_sl[0]) <= 0.6 and 0.9 <= p_sl[1] <= 1.5:
                        best_t = min(best_t, t_sl)
            if best_t < cam["far"]:
                hit_p = v3_add(ro, v3_scale(rd, best_t))
                depth_grid[y][x] = v3_dot(v3_sub(hit_p, cam["eye"]), cam["forward"])

    hiz = build_ssr_hiz_min_depth_pyramid_f64(depth_grid)
    require(len(hiz) >= 6 and len(hiz[-1]) == 1 and len(hiz[-1][0]) == 1, "Hi-Z pyramid did not reduce to 1x1")

    # Case A: Clean wet-floor reflection hitting back wall z = -10.0
    p_floor = (1.5, 0.0, -6.0)
    v_to_eye = v3_norm(v3_sub(cam["eye"], p_floor))
    r_wall = v3_reflect((-v_to_eye[0], -v_to_eye[1], -v_to_eye[2]), (0.0, 1.0, 0.0))
    # Analytical intersection with z = -10.0
    t_exact = (-10.0 - p_floor[2]) / r_wall[2]
    hit_exact = v3_add(p_floor, v3_scale(r_wall, t_exact))
    proj_exact = project_camera_rel_f64(v3_sub(hit_exact, cam["eye"]), cam["rows_unjittered"], w, h)
    res_wall = ssr_ray_march_heightfield_f64(p_floor, r_wall, cam, hiz, roughness=0.08, thickness_m=0.45)
    require(res_wall["hit"] and res_wall["confidence"] > 0.75, f"expected clean SSR wall hit, got {res_wall}")
    ssr_t_err_m = abs(res_wall["ray_t"] - t_exact)
    ssr_px_err = math.hypot(res_wall["hit_px"][0] - proj_exact["px"][0], res_wall["hit_px"][1] - proj_exact["px"][1])
    require(ssr_t_err_m < 0.25 and ssr_px_err < 1.5, f"SSR hit inaccurate: t_err={ssr_t_err_m:.4f}m, px_err={ssr_px_err:.3f}px")

    # Case B: Ray shooting behind thin floating slab (depth gap > thickness) must NOT falsely stop at slab
    # Ray from (0.0, 0.0, -7.0) crosses the screen projection of the z=-5.0 slab (gap ~2.8m >> thickness 0.30m)
    # and MUST pass cleanly behind it to hit the back wall at z=-10.0!
    p_behind = (0.0, 0.0, -7.0)
    r_past_slab = v3_norm((0.0, 0.55, -0.835))
    t_wall_behind = (-10.0 - p_behind[2]) / r_past_slab[2]
    res_past_slab = ssr_ray_march_heightfield_f64(p_behind, r_past_slab, cam, hiz, roughness=0.08, thickness_m=0.35)
    require(
        res_past_slab["hit"] and abs(res_past_slab["ray_t"] - t_wall_behind) < 0.35,
        f"SSR falsely collided with thin foreground slab instead of passing behind to back wall: {res_past_slab} (expected t={t_wall_behind:.3f})",
    )

    # Case B2: Ray aiming into sky above back wall (y > 4.5 at z=-10) must cleanly miss (confidence == 0)
    r_sky = v3_norm((0.0, 0.85, -0.52))
    res_sky = ssr_ray_march_heightfield_f64(p_behind, r_sky, cam, hiz, roughness=0.08, thickness_m=0.30)
    require((not res_sky["hit"]) and res_sky["confidence"] == 0.0, f"expected sky/offscreen SSR miss, got {res_sky}")

    # Case C: Ray pointing back toward camera must yield zero / strongly faded confidence
    r_back = v3_norm((0.0, 0.1, 0.995))
    conf_back = ssr_confidence_f64((0.5, 0.5), r_back, cam["forward"], 0.05, 0.35, 0.10)
    require(conf_back == 0.0, f"backward-facing SSR ray should have 0 confidence, got {conf_back}")

    # 2. SSR confidence falloff boundary & monotonicity verification
    require(ssr_confidence_f64((0.5, 0.5), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), 0.0, 0.35, 0.10) == 1.0, "ideal SSR conf != 1")
    require(ssr_confidence_f64((0.0, 0.5), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), 0.0, 0.35, 0.10) == 0.0, "border u=0 conf != 0")
    require(ssr_confidence_f64((0.5, 1.0), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), 0.0, 0.35, 0.10) == 0.0, "border v=1 conf != 0")
    require(ssr_confidence_f64((0.5, 0.5), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), 0.36, 0.35, 0.10) == 0.0, "thickness miss conf != 0")
    require(ssr_confidence_f64((0.5, 0.5), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), 0.0, 0.35, 0.60) == 0.0, "rough surface conf != 0")
    prev_c = 1.01
    for r_val in (0.10, 0.35, 0.40, 0.45, 0.50, 0.55):
        c_val = ssr_confidence_f64((0.5, 0.5), (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), 0.05, 0.35, r_val)
        require(0.0 <= c_val <= prev_c, f"SSR roughness fade non-monotonic at r={r_val}: {c_val} vs {prev_c}")
        prev_c = c_val

    # 3. GGX VNDF PDF normalization (hemisphere quadrature == 1.0) & Monte Carlo albedo parity
    max_pdf_int_err = 0.0
    max_vndf_albedo_err = 0.0
    n_psi, n_phi = 72, 72
    d_psi = (0.5 * PI) / n_psi
    d_phi = TWO_PI / n_phi

    for ndotv, rough in ((0.25, 0.15), (0.25, 0.25), (0.50, 0.45), (0.75, 0.60), (0.95, 0.85), (0.60, 1.00)):
        alpha = rough * rough
        ve = (math.sqrt(max(1.0 - ndotv * ndotv, 0.0)), 0.0, ndotv)
        # (a) Direct numerical quadrature of D_V(H) over upper hemisphere using exact
        #     lobe-adapted substitution tan(theta) = alpha * tan(psi), psi in [0, pi/2],
        #     with Jacobian d(theta)/d(psi) = alpha / (cos^2(psi) + alpha^2 * sin^2(psi)).
        pdf_int = 0.0
        for it in range(n_psi):
            psi = (it + 0.5) * d_psi
            sp, cp = math.sin(psi), math.cos(psi)
            denom_sq = cp * cp + alpha * alpha * sp * sp
            denom = math.sqrt(denom_sq)
            st = (alpha * sp) / denom
            ct = cp / denom
            dth_dpsi = alpha / denom_sq
            weight_theta = st * dth_dpsi * d_psi * d_phi
            for ip in range(n_phi):
                ph = (ip + 0.5) * d_phi
                hv = (st * math.cos(ph), st * math.sin(ph), ct)
                pdf_int += ggx_vndf_pdf_h_f64(ve, hv, alpha) * weight_theta
        pdf_err = abs(pdf_int - 1.0)
        max_pdf_int_err = max(max_pdf_int_err, pdf_err)
        require(pdf_err <= M31_VNDF_PDF_INT_TOL, f"VNDF PDF integral != 1 at nv={ndotv}, r={rough}: {pdf_int:.6f}")

        # (b) Monte Carlo VNDF sampling (1024 Halton samples) vs direct Karis NDF importance sampling
        n_mc = 1024
        vndf_sum = 0.0
        karis_sum = 0.0
        for i in range(n_mc):
            u1 = (i + 0.5) / float(n_mc)
            u2 = halton_radical_inverse_f64(i + 1, 2)
            hv, lv, wt = sample_ggx_vndf_heitz_f64(ve, alpha, u1, u2)
            require(abs(v3_len(hv) - 1.0) < 1e-12 and hv[2] >= -1e-12, "VNDF H not unit upper-hemisphere")
            require(0.0 <= wt <= 1.0 + 1e-12, f"VNDF weight out of [0, 1]: {wt}")
            vndf_sum += wt
            # Independent Karis NDF sample for cross-verification of single-scatter directional albedo
            a2 = alpha * alpha
            phi_k = TWO_PI * u1
            cos_th_k = math.sqrt(max((1.0 - u2) / max(1.0 + (a2 - 1.0) * u2, 1e-9), 0.0))
            sin_th_k = math.sqrt(max(1.0 - cos_th_k * cos_th_k, 0.0))
            hk = (sin_th_k * math.cos(phi_k), sin_th_k * math.sin(phi_k), cos_th_k)
            vh_k = max(v3_dot(ve, hk), 0.0)
            lz_k = 2.0 * vh_k * hk[2] - ve[2]
            if lz_k > 0.0 and hk[2] > 1e-9:
                g2_k = ggx_g2_correlated_f64(ve[2], lz_k, alpha)
                karis_sum += (g2_k * vh_k) / (ve[2] * hk[2])
        ess_vndf = vndf_sum / float(n_mc)
        ess_karis = karis_sum / float(n_mc)
        rel_diff = abs(ess_vndf - ess_karis) / max(ess_karis, 1e-6)
        max_vndf_albedo_err = max(max_vndf_albedo_err, rel_diff)
        require(
            rel_diff <= M31_VNDF_ALBEDO_REL_TOL,
            f"VNDF vs Karis albedo mismatch at nv={ndotv}, r={rough}: {ess_vndf:.5f} vs {ess_karis:.5f} ({rel_diff:.4f})",
        )

    # 4. Exact conservation of blend weights w_ssr + w_dxr + w_ibl == 1.0 across full parameter matrix
    max_weight_err = 0.0
    combos_checked = 0
    for dxr_avail in (True, False):
        for ssr_c in (0.0, 0.15, 0.5, 0.85, 1.0):
            for rough in (0.0, 0.20, 0.55, 0.70, 0.85, 1.0):
                for dxr_c in (0.0, 0.5, 1.0):
                    w_ssr, w_dxr, w_ibl = hybrid_reflection_weights_f64(ssr_c, rough, dxr_avail, dxr_c)
                    require(0.0 <= w_ssr <= 1.0 and 0.0 <= w_dxr <= 1.0 and 0.0 <= w_ibl <= 1.0, "weight out of [0,1]")
                    if not dxr_avail:
                        require(w_dxr == 0.0, f"non-DXR fallback must set w_dxr=0, got {w_dxr}")
                    err = abs((w_ssr + w_dxr + w_ibl) - 1.0)
                    max_weight_err = max(max_weight_err, err)
                    require(err <= M31_WEIGHT_SUM_TOL, f"weight conservation violated: {w_ssr}+{w_dxr}+{w_ibl}")
                    combos_checked += 1

    return {
        "passed": True,
        "ssr_wall_hit_t_err_m": round(ssr_t_err_m, 5),
        "ssr_wall_hit_px_err": round(ssr_px_err, 4),
        "ssr_wall_confidence": round(res_wall["confidence"], 4),
        "ssr_sky_miss_verified": True,
        "vndf_pdf_quadrature_max_err": round(max_pdf_int_err, 6),
        "vndf_vs_karis_albedo_max_rel_err": round(max_vndf_albedo_err, 5),
        "hybrid_weight_combos_checked": combos_checked,
        "hybrid_weight_sum_max_err": max_weight_err,
    }


# ---------------------------------------------------------------------------
# M32 Independent Float64 Reference Math: SVGF Temporal + 3-Pass A-Trous
# ---------------------------------------------------------------------------

def svgf_temporal_update_scalar_f64(
    curr_val: float,
    prev_val: float,
    prev_m1: float,
    prev_m2: float,
    prev_hist_len: int,
    history_valid: bool,
    clamp_min: float | None = None,
    clamp_max: float | None = None,
    min_alpha: float = 0.05,
    min_alpha_moments: float = 0.20,
    max_hist_len: int = 32,
) -> dict[str, Any]:
    """SVGF per-pixel temporal running mean/variance (m1, m2, var = max(0, m2 - m1^2)) with history clamping."""
    if not history_valid or prev_hist_len <= 0:
        return {
            "val": curr_val,
            "m1": curr_val,
            "m2": curr_val * curr_val,
            "var": 0.0,
            "hist_len": 1,
        }
    h_val = prev_val
    if clamp_min is not None and clamp_max is not None:
        h_val = clamp(h_val, clamp_min, clamp_max)
    hist_len = min(prev_hist_len + 1, max_hist_len)
    alpha = max(min_alpha, 1.0 / float(hist_len))
    alpha_m = max(min_alpha_moments, 1.0 / float(hist_len))
    out_val = lerp(h_val, curr_val, alpha)
    m1 = lerp(prev_m1, curr_val, alpha_m)
    m2 = lerp(prev_m2, curr_val * curr_val, alpha_m)
    var = max(0.0, m2 - m1 * m1)
    return {"val": out_val, "m1": m1, "m2": m2, "var": var, "hist_len": hist_len}


def svgf_temporal_update_rgb_f64(
    curr_rgb: Sequence[float],
    prev_rgb: Sequence[float],
    prev_m1: float,
    prev_m2: float,
    prev_hist_len: int,
    history_valid: bool,
    clamp_min_rgb: Sequence[float] | None = None,
    clamp_max_rgb: Sequence[float] | None = None,
    min_alpha: float = 0.05,
    min_alpha_moments: float = 0.20,
    max_hist_len: int = 32,
) -> dict[str, Any]:
    """SVGF per-pixel RGB temporal accumulation with luminance moments (m1, m2, var) for glossy reflections."""
    curr_luma = luminance_rec709(curr_rgb)
    if not history_valid or prev_hist_len <= 0:
        return {
            "rgb": (float(curr_rgb[0]), float(curr_rgb[1]), float(curr_rgb[2])),
            "m1": curr_luma,
            "m2": curr_luma * curr_luma,
            "var": 0.0,
            "hist_len": 1,
        }
    h_rgb = (float(prev_rgb[0]), float(prev_rgb[1]), float(prev_rgb[2]))
    if clamp_min_rgb is not None and clamp_max_rgb is not None:
        h_rgb = (
            clamp(h_rgb[0], clamp_min_rgb[0], clamp_max_rgb[0]),
            clamp(h_rgb[1], clamp_min_rgb[1], clamp_max_rgb[1]),
            clamp(h_rgb[2], clamp_min_rgb[2], clamp_max_rgb[2]),
        )
    hist_len = min(prev_hist_len + 1, max_hist_len)
    alpha = max(min_alpha, 1.0 / float(hist_len))
    alpha_m = max(min_alpha_moments, 1.0 / float(hist_len))
    out_rgb = v3_lerp(h_rgb, curr_rgb, alpha)
    m1 = lerp(prev_m1, curr_luma, alpha_m)
    m2 = lerp(prev_m2, curr_luma * curr_luma, alpha_m)
    var = max(0.0, m2 - m1 * m1)
    return {"rgb": out_rgb, "m1": m1, "m2": m2, "var": var, "hist_len": hist_len}


def svgf_edge_stopping_weight_f64(
    luma_p: float,
    luma_q: float,
    var_p_filtered: float,
    normal_p: Sequence[float],
    normal_q: Sequence[float],
    depth_p: float,
    depth_q: float,
    grad_z_x: float,
    grad_z_y: float,
    dx: int,
    dy: int,
    sigma_n: float = 128.0,
    sigma_z: float = 1.0,
    sigma_l: float = 4.0,
) -> float:
    """SVGF joint bilateral edge-stopping weight w = w_normal * w_depth * w_luma in [0, 1]."""
    nd = max(0.0, v3_dot(normal_p, normal_q))
    w_n = nd ** sigma_n if nd > 0.0 else 0.0
    if w_n <= 1e-12:
        return 0.0

    # One-sided gradient plane tolerance prevents sharp depth steps from bleeding while allowing sloped surfaces
    dz_tol = sigma_z * (abs(grad_z_x * dx) + abs(grad_z_y * dy)) + 1e-3 * max(abs(depth_p), 1.0)
    z_ratio = abs(depth_p - depth_q) / dz_tol
    w_z = math.exp(-min(z_ratio, 80.0))
    if w_z <= 1e-12:
        return 0.0

    l_tol = sigma_l * math.sqrt(max(var_p_filtered, 0.0)) + 1e-4
    l_ratio = abs(luma_p - luma_q) / l_tol
    w_l = math.exp(-min(l_ratio, 80.0))
    return saturate(w_n * w_z * w_l)


def _compute_onesided_depth_grad_f64(depth: Sequence[Sequence[float]]) -> tuple[list[list[float]], list[list[float]]]:
    """One-sided minimum-magnitude depth gradient so cliff-adjacent pixels keep true same-surface slope."""
    h = len(depth)
    w = len(depth[0])
    gx = [[0.0] * w for _ in range(h)]
    gy = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            c = depth[y][x]
            dx_l = abs(c - depth[y][x - 1]) if x > 0 else abs(depth[y][min(w - 1, x + 1)] - c)
            dx_r = abs(depth[y][x + 1] - c) if x + 1 < w else dx_l
            dy_u = abs(c - depth[y - 1][x]) if y > 0 else abs(depth[min(h - 1, y + 1)][x] - c)
            dy_d = abs(depth[y + 1][x] - c) if y + 1 < h else dy_u
            gx[y][x] = min(dx_l, dx_r)
            gy[y][x] = min(dy_u, dy_d)
    return gx, gy


def _filter_variance_3x3_gauss_f64(var_grid: Sequence[Sequence[float]]) -> list[list[float]]:
    """3x3 Gaussian variance pre-filter [1,2,1; 2,4,2; 1,2,1]/16 (SVGF Section 4.3)."""
    h = len(var_grid)
    w = len(var_grid[0])
    k3 = (0.25, 0.50, 0.25)
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            acc = 0.0
            for j, dy in enumerate((-1, 0, 1)):
                ny = max(0, min(h - 1, y + dy))
                wy = k3[j]
                for i, dx in enumerate((-1, 0, 1)):
                    nx = max(0, min(w - 1, x + dx))
                    acc += wy * k3[i] * var_grid[ny][nx]
            out[y][x] = max(acc, 0.0)
    return out


def svgf_atrous_pass_f64(
    signal_rgb: Sequence[Sequence[tuple[float, float, float]]],
    var_grid: Sequence[Sequence[float]],
    normal_grid: Sequence[Sequence[tuple[float, float, float]]],
    depth_grid: Sequence[Sequence[float]],
    step_size: int,
    sigma_n: float = 128.0,
    sigma_z: float = 1.0,
    sigma_l: float = 4.0,
    depth_grad: tuple[list[list[float]], list[list[float]]] | None = None,
) -> tuple[list[list[tuple[float, float, float]]], list[list[float]]]:
    """Single SVGF 5x5 B3-spline A-Trous wavelet pass with variance propagation."""
    h = len(signal_rgb)
    w = len(signal_rgb[0])
    gx, gy = depth_grad if depth_grad is not None else _compute_onesided_depth_grad_f64(depth_grid)
    var_filt = _filter_variance_3x3_gauss_f64(var_grid)

    out_rgb: list[list[tuple[float, float, float]]] = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    out_var: list[list[float]] = [[0.0] * w for _ in range(h)]

    for y in range(h):
        for x in range(w):
            c_p = signal_rgb[y][x]
            l_p = luminance_rec709(c_p)
            n_p = normal_grid[y][x]
            z_p = depth_grid[y][x]
            vf_p = var_filt[y][x]
            gxp, gyp = gx[y][x], gy[y][x]

            w_sum = 0.0
            r_acc = g_acc = b_acc = 0.0
            v_acc = 0.0

            for ky in range(-2, 3):
                dy = ky * step_size
                ny = y + dy
                if ny < 0 or ny >= h:
                    continue
                wk_y = M32_B3_KERNEL_1D[ky + 2]
                for kx in range(-2, 3):
                    dx = kx * step_size
                    nx = x + dx
                    if nx < 0 or nx >= w:
                        continue
                    wk = wk_y * M32_B3_KERNEL_1D[kx + 2]
                    if dx == 0 and dy == 0:
                        wt = wk
                    else:
                        c_q = signal_rgb[ny][nx]
                        w_edge = svgf_edge_stopping_weight_f64(
                            l_p, luminance_rec709(c_q), vf_p,
                            n_p, normal_grid[ny][nx],
                            z_p, depth_grid[ny][nx],
                            gxp, gyp, dx, dy,
                            sigma_n=sigma_n, sigma_z=sigma_z, sigma_l=sigma_l,
                        )
                        wt = wk * w_edge
                    if wt > 0.0:
                        c_q = signal_rgb[ny][nx]
                        w_sum += wt
                        r_acc += wt * c_q[0]
                        g_acc += wt * c_q[1]
                        b_acc += wt * c_q[2]
                        v_acc += (wt * wt) * var_grid[ny][nx]

            inv_w = 1.0 / max(w_sum, 1e-12)
            out_rgb[y][x] = (r_acc * inv_w, g_acc * inv_w, b_acc * inv_w)
            out_var[y][x] = max(0.0, v_acc * inv_w * inv_w)

    return out_rgb, out_var


def svgf_atrous_3pass_f64(
    signal_rgb: Sequence[Sequence[tuple[float, float, float]]],
    var_grid: Sequence[Sequence[float]],
    normal_grid: Sequence[Sequence[tuple[float, float, float]]],
    depth_grid: Sequence[Sequence[float]],
    steps: Sequence[int] = M32_ATROUS_STEPS,
    sigma_n: float = 128.0,
    sigma_z: float = 1.0,
    sigma_l: float = 4.0,
) -> tuple[list[list[tuple[float, float, float]]], list[list[float]]]:
    """Run multi-pass SVGF A-Trous wavelet filter (default 3 passes: step = 1, 2, 4)."""
    grad = _compute_onesided_depth_grad_f64(depth_grid)
    cur_sig = [list(row) for row in signal_rgb]
    cur_var = [list(row) for row in var_grid]
    for step in steps:
        cur_sig, cur_var = svgf_atrous_pass_f64(
            cur_sig, cur_var, normal_grid, depth_grid,
            step_size=step, sigma_n=sigma_n, sigma_z=sigma_z, sigma_l=sigma_l, depth_grad=grad,
        )
    return cur_sig, cur_var


def _grid_mean_var_f64(values: Sequence[float]) -> tuple[float, float]:
    n = len(values)
    require(n > 0, "empty sample set")
    mu = sum(values) / float(n)
    var = sum((v - mu) * (v - mu) for v in values) / float(n)
    return mu, var


def self_test_m32_svgf_denoiser() -> dict[str, Any]:
    """Exhaustive M32 unit checks: temporal moments, >=8x flat noise drop, <2% sharp-edge bleed."""
    # Verify B3-spline 1D & 2D normalization
    require(abs(sum(M32_B3_KERNEL_1D) - 1.0) <= 1e-15, "B3-spline 1D kernel does not sum to 1")
    k2_sum = sum(a * b for a in M32_B3_KERNEL_1D for b in M32_B3_KERNEL_1D)
    require(abs(k2_sum - 1.0) <= 1e-15, "B3-spline 2D kernel does not sum to 1")

    # 1. Temporal running mean/variance (m1, m2, var = max(0, m2 - m1^2)) & history clamping
    rng = random.Random(20260632)
    state = {"val": 0.0, "m1": 0.0, "m2": 0.0, "var": 0.0, "hist_len": 0}
    steady_vals: list[float] = []
    for f in range(40):
        # Stationary 1-spp Bernoulli shadow signal (p=0.5 -> true mean 0.5, true var 0.25)
        sample = 1.0 if rng.random() < 0.5 else 0.0
        state = svgf_temporal_update_scalar_f64(
            sample, state["val"], state["m1"], state["m2"], state["hist_len"],
            history_valid=(f > 0), min_alpha=0.05, min_alpha_moments=0.10,
        )
        require(state["var"] >= 0.0 and math.isfinite(state["var"]), f"invalid temporal var: {state}")
        if f >= 16:
            steady_vals.append(state["val"])
    temp_mean, temp_var = _grid_mean_var_f64(steady_vals)
    require(0.30 <= temp_mean <= 0.70 and temp_var < 0.03, f"temporal accumulation failed to converge: {temp_mean}, {temp_var}")
    require(0.10 <= state["var"] <= 0.35, f"temporal variance moment out of expected range around 0.25: {state['var']}")

    # Sudden occlusion change with history clamping (new local neighborhood is [0.0, 0.05])
    clamped_state = svgf_temporal_update_scalar_f64(
        0.0, state["val"], state["m1"], state["m2"], state["hist_len"],
        history_valid=True, clamp_min=0.0, clamp_max=0.05,
    )
    require(clamped_state["val"] <= 0.05, f"SVGF history clamping failed to reject stale bright shadow: {clamped_state}")

    # 2. (a) Flat noisy 1-spp shadow & reflection: 3-pass A-Trous variance drops by >= 8x
    w, h = 36, 36
    rng_sh = random.Random(32001)
    flat_n = [[(0.0, 1.0, 0.0) for _ in range(w)] for _ in range(h)]
    flat_z = [[10.0 for _ in range(w)] for _ in range(h)]

    shadow_in = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    shadow_var_in = [[0.25] * w for _ in range(h)]
    refl_in = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    refl_var_in = [[0.18] * w for _ in range(h)]

    for y in range(h):
        for x in range(w):
            s = 1.0 if rng_sh.random() < 0.5 else 0.0
            shadow_in[y][x] = (s, s, s)
            # Noisy glossy 1-spp reflection around (0.60, 0.45, 0.35)
            n_val = rng_sh.gauss(0.0, 0.42)
            refl_in[y][x] = (max(0.0, 0.60 + n_val), max(0.0, 0.45 + 0.8 * n_val), max(0.0, 0.35 + 0.6 * n_val))

    shadow_out, _ = svgf_atrous_3pass_f64(shadow_in, shadow_var_in, flat_n, flat_z, sigma_l=4.0)
    refl_out, _ = svgf_atrous_3pass_f64(refl_in, refl_var_in, flat_n, flat_z, sigma_l=4.0)

    in_sh_vals = [shadow_in[y][x][0] for y in range(4, h - 4) for x in range(4, w - 4)]
    out_sh_vals = [shadow_out[y][x][0] for y in range(4, h - 4) for x in range(4, w - 4)]
    sh_mu_in, sh_var_in = _grid_mean_var_f64(in_sh_vals)
    sh_mu_out, sh_var_out = _grid_mean_var_f64(out_sh_vals)
    sh_var_drop = sh_var_in / max(sh_var_out, 1e-12)
    require(sh_var_drop >= M32_FLAT_VAR_REDUCTION_MIN, f"SVGF flat shadow variance drop {sh_var_drop:.2f}x < 8x")
    require(abs(sh_mu_out - sh_mu_in) < 0.03, f"SVGF flat shadow biased mean: {sh_mu_in:.4f} -> {sh_mu_out:.4f}")

    in_rf_vals = [luminance_rec709(refl_in[y][x]) for y in range(4, h - 4) for x in range(4, w - 4)]
    out_rf_vals = [luminance_rec709(refl_out[y][x]) for y in range(4, h - 4) for x in range(4, w - 4)]
    rf_mu_in, rf_var_in = _grid_mean_var_f64(in_rf_vals)
    rf_mu_out, rf_var_out = _grid_mean_var_f64(out_rf_vals)
    rf_var_drop = rf_var_in / max(rf_var_out, 1e-12)
    require(rf_var_drop >= M32_FLAT_VAR_REDUCTION_MIN, f"SVGF flat reflection variance drop {rf_var_drop:.2f}x < 8x")
    require(abs(rf_mu_out - rf_mu_in) < 0.03, f"SVGF flat reflection biased mean: {rf_mu_in:.4f} -> {rf_mu_out:.4f}")

    # 3. (b) Sharp depth step edge & sharp normal step edge stay crisp (< 2% cross-edge bleed!)
    mid_x = w // 2
    step_sig = [[(1.0, 1.0, 1.0) if x < mid_x else (0.0, 0.0, 0.0) for x in range(w)] for _ in range(h)]
    step_var = [[0.25 for _ in range(w)] for _ in range(h)]

    # Case B1: Sharp depth discontinuity (4.0 m vs 12.0 m, identical normals)
    step_z = [[4.0 if x < mid_x else 12.0 for x in range(w)] for _ in range(h)]
    out_depth_edge, _ = svgf_atrous_3pass_f64(step_sig, step_var, flat_n, step_z, sigma_n=128.0, sigma_z=1.0, sigma_l=4.0)
    depth_bleed_left = max(1.0 - out_depth_edge[y][mid_x - 1][0] for y in range(4, h - 4))
    depth_bleed_right = max(out_depth_edge[y][mid_x][0] for y in range(4, h - 4))
    max_depth_bleed = max(depth_bleed_left, depth_bleed_right)
    require(max_depth_bleed < M32_EDGE_BLEED_MAX, f"SVGF depth-edge bleed {max_depth_bleed:.4%} >= 2%")

    # Case B2: Sharp 90-degree normal step (identical depth 6.0 m)
    step_n = [[(0.0, 1.0, 0.0) if x < mid_x else (1.0, 0.0, 0.0) for x in range(w)] for _ in range(h)]
    same_z = [[6.0 for _ in range(w)] for _ in range(h)]
    out_norm_edge, _ = svgf_atrous_3pass_f64(step_sig, step_var, step_n, same_z, sigma_n=128.0, sigma_z=1.0, sigma_l=4.0)
    norm_bleed_left = max(1.0 - out_norm_edge[y][mid_x - 1][0] for y in range(4, h - 4))
    norm_bleed_right = max(out_norm_edge[y][mid_x][0] for y in range(4, h - 4))
    max_norm_bleed = max(norm_bleed_left, norm_bleed_right)
    require(max_norm_bleed < M32_EDGE_BLEED_MAX, f"SVGF normal-edge bleed {max_norm_bleed:.4%} >= 2%")

    # Case B3: Sloped plane denoising (verifies one-sided depth gradient preserves filtering on tilted surfaces!)
    sloped_z = [[6.0 + 0.06 * x + 0.03 * y for x in range(w)] for y in range(h)]
    sloped_out, _ = svgf_atrous_3pass_f64(shadow_in, shadow_var_in, flat_n, sloped_z, sigma_z=2.0, sigma_l=4.0)
    sloped_vals = [sloped_out[y][x][0] for y in range(4, h - 4) for x in range(4, w - 4)]
    _, sloped_var_out = _grid_mean_var_f64(sloped_vals)
    sloped_var_drop = sh_var_in / max(sloped_var_out, 1e-12)
    require(sloped_var_drop >= M32_FLAT_VAR_REDUCTION_MIN, f"SVGF sloped plane var drop {sloped_var_drop:.2f}x < 8x")

    # Case B4: Noisy 1-spp signals on BOTH sides of a sharp depth + normal step (denoise >= 8x AND bleed < 2%)
    rng_edge = random.Random(32099)
    noisy_step = [[(0.0, 0.0, 0.0)] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            v = (0.85 + rng_edge.gauss(0.0, 0.25)) if x < mid_x else (0.15 + rng_edge.gauss(0.0, 0.25))
            v = saturate(v)
            noisy_step[y][x] = (v, v, v)
    out_noisy_edge, _ = svgf_atrous_3pass_f64(noisy_step, step_var, step_n, step_z, sigma_n=128.0, sigma_z=1.0, sigma_l=4.0)
    left_in = [noisy_step[y][x][0] for y in range(4, h - 4) for x in range(4, mid_x)]
    left_out = [out_noisy_edge[y][x][0] for y in range(4, h - 4) for x in range(4, mid_x)]
    right_in = [noisy_step[y][x][0] for y in range(4, h - 4) for x in range(mid_x, w - 4)]
    right_out = [out_noisy_edge[y][x][0] for y in range(4, h - 4) for x in range(mid_x, w - 4)]
    _, l_vin = _grid_mean_var_f64(left_in)
    _, l_vout = _grid_mean_var_f64(left_out)
    _, r_vin = _grid_mean_var_f64(right_in)
    _, r_vout = _grid_mean_var_f64(right_out)
    noisy_edge_var_drop = min(l_vin / max(l_vout, 1e-12), r_vin / max(r_vout, 1e-12))
    # Compare boundary column mean against true side means (0.85 vs 0.15)
    left_edge_mean = sum(out_noisy_edge[y][mid_x - 1][0] for y in range(4, h - 4)) / float(h - 8)
    right_edge_mean = sum(out_noisy_edge[y][mid_x][0] for y in range(4, h - 4)) / float(h - 8)
    require(noisy_edge_var_drop >= M32_FLAT_VAR_REDUCTION_MIN, f"SVGF noisy-step var drop {noisy_edge_var_drop:.2f}x < 8x")
    require(left_edge_mean > 0.78 and right_edge_mean < 0.22, f"SVGF noisy step blurred edge: L={left_edge_mean:.3f}, R={right_edge_mean:.3f}")

    # Verify RGB temporal update helper
    rgb_st = svgf_temporal_update_rgb_f64((0.8, 0.5, 0.2), (0.0, 0.0, 0.0), 0.0, 0.0, 0, history_valid=False)
    rgb_st = svgf_temporal_update_rgb_f64((0.6, 0.4, 0.2), rgb_st["rgb"], rgb_st["m1"], rgb_st["m2"], rgb_st["hist_len"], history_valid=True)
    require(rgb_st["hist_len"] == 2 and rgb_st["var"] >= 0.0, f"RGB temporal update failed: {rgb_st}")

    return {
        "passed": True,
        "temporal_converged_mean": round(temp_mean, 4),
        "temporal_running_var_moment": round(state["var"], 4),
        "flat_shadow_var_reduction_x": round(sh_var_drop, 2),
        "flat_reflection_var_reduction_x": round(rf_var_drop, 2),
        "sloped_plane_var_reduction_x": round(sloped_var_drop, 2),
        "noisy_step_min_side_var_reduction_x": round(noisy_edge_var_drop, 2),
        "depth_step_max_bleed": max_depth_bleed,
        "normal_step_max_bleed": max_norm_bleed,
    }


# ---------------------------------------------------------------------------
# M33 Reusable Temporal Metrics Engine (PNG / F32x4 Sequence Ready)
# ---------------------------------------------------------------------------

def load_luma_grid_from_png_f64(
    path: Path,
    linearize: bool = True,
) -> tuple[int, int, list[list[float]]]:
    """Load an 8-bit PNG into a 2D float64 Rec.709 luminance grid."""
    w, h, rgba = read_png_rgba8(path)
    grid = [[0.0] * w for _ in range(h)]
    for y in range(h):
        row_base = y * w * 4
        row = grid[y]
        for x in range(w):
            off = row_base + x * 4
            r = rgba[off] / 255.0
            g = rgba[off + 1] / 255.0
            b = rgba[off + 2] / 255.0
            if linearize:
                r = srgb_to_linear_f64(r)
                g = srgb_to_linear_f64(g)
                b = srgb_to_linear_f64(b)
            row[x] = luminance_rec709((r, g, b))
    return w, h, grid


def load_luma_grid_from_f32x4_f64(
    path: Path,
    width: int,
    height: int,
    exposure: float = 1.0,
    tonemap: bool = True,
) -> list[list[float]]:
    """Load a Vectis raw R32G32B32A32_FLOAT capture into a 2D float64 luminance grid."""
    arr = read_f32x4(path, width, height)
    grid = [[0.0] * width for _ in range(height)]
    for y in range(height):
        row_base = y * width * 4
        row = grid[y]
        for x in range(width):
            off = row_base + x * 4
            r = max(arr[off] * exposure, 0.0)
            g = max(arr[off + 1] * exposure, 0.0)
            b = max(arr[off + 2] * exposure, 0.0)
            if tonemap:
                r = aces_narkowicz_f64(r)
                g = aces_narkowicz_f64(g)
                b = aces_narkowicz_f64(b)
            row[x] = luminance_rec709((r, g, b))
    return grid


def load_luma_sequence_f64(
    paths: Sequence[Path],
    width: int | None = None,
    height: int | None = None,
    fmt: str = "auto",
    linearize_png: bool = True,
    exposure: float = 1.0,
    tonemap_f32: bool = True,
) -> list[list[list[float]]]:
    """Load a chronological sequence of PNG or raw F32x4 frames into float64 luma grids."""
    require(len(paths) > 0, "empty frame path sequence")
    frames: list[list[list[float]]] = []
    ref_dim: tuple[int, int] | None = None
    for p in paths:
        use_fmt = fmt
        if use_fmt == "auto":
            use_fmt = "png" if p.suffix.lower() == ".png" else "f32x4"
        if use_fmt == "png":
            w, h, g = load_luma_grid_from_png_f64(p, linearize=linearize_png)
        elif use_fmt == "f32x4":
            require(width is not None and height is not None, "width and height required for f32x4 sequence")
            w, h = int(width), int(height)
            g = load_luma_grid_from_f32x4_f64(p, w, h, exposure=exposure, tonemap=tonemap_f32)
        else:
            raise ValueError(f"unsupported frame sequence format: {use_fmt}")
        if ref_dim is None:
            ref_dim = (w, h)
        else:
            require((w, h) == ref_dim, f"frame dimension mismatch in {p}: {(w, h)} vs {ref_dim}")
        frames.append(g)
    return frames


def compute_temporal_flicker_energy_f64(
    luma_frames: Sequence[Sequence[Sequence[float]]],
    mask: Sequence[Sequence[bool]] | None = None,
) -> dict[str, Any]:
    """Compute temporal flicker energy (2nd-order high-pass pixel diff variance) and 1st-order diff stats.

    The normalized 2nd temporal difference hp[t] = (L[t+1] - 2*L[t] + L[t-1]) / sqrt(6)
    vanishes identically on both static regions and smooth linear ramps while isolating
    frame-to-frame alternating shimmer/aliasing energy.
    """
    n_t = len(luma_frames)
    require(n_t >= 3, f"temporal flicker requires >= 3 frames, got {n_t}")
    h = len(luma_frames[0])
    w = len(luma_frames[0][0])

    d1_sum = 0.0
    d1_sq_sum = 0.0
    d1_cnt = 0
    for t in range(1, n_t):
        f_cur = luma_frames[t]
        f_prv = luma_frames[t - 1]
        for y in range(h):
            m_row = mask[y] if mask is not None else None
            c_row = f_cur[y]
            p_row = f_prv[y]
            for x in range(w):
                if m_row is not None and not m_row[x]:
                    continue
                d = c_row[x] - p_row[x]
                d1_sum += d
                d1_sq_sum += d * d
                d1_cnt += 1

    hp_sum = 0.0
    hp_sq_sum = 0.0
    hp_cnt = 0
    inv_sqrt6 = 1.0 / math.sqrt(6.0)
    for t in range(1, n_t - 1):
        f_prv = luma_frames[t - 1]
        f_cur = luma_frames[t]
        f_nxt = luma_frames[t + 1]
        for y in range(h):
            m_row = mask[y] if mask is not None else None
            pr, cr, nr = f_prv[y], f_cur[y], f_nxt[y]
            for x in range(w):
                if m_row is not None and not m_row[x]:
                    continue
                hp = (nr[x] - 2.0 * cr[x] + pr[x]) * inv_sqrt6
                hp_sum += hp
                hp_sq_sum += hp * hp
                hp_cnt += 1

    require(d1_cnt > 0 and hp_cnt > 0, "mask excluded all pixels in temporal flicker metric")
    d1_mean = d1_sum / float(d1_cnt)
    d1_msd = d1_sq_sum / float(d1_cnt)
    d1_var = max(0.0, d1_msd - d1_mean * d1_mean)
    hp_mean = hp_sum / float(hp_cnt)
    hp_energy = hp_sq_sum / float(hp_cnt)
    hp_var = max(0.0, hp_energy - hp_mean * hp_mean)
    return {
        "frame_count": n_t,
        "samples_highpass": hp_cnt,
        "highpass_flicker_energy": hp_energy,
        "highpass_flicker_var": hp_var,
        "highpass_flicker_rms": math.sqrt(hp_energy),
        "frame_diff_msd": d1_msd,
        "frame_diff_var": d1_var,
        "frame_diff_rms": math.sqrt(d1_msd),
    }


def detect_disocclusion_mask_f64(
    depth_curr: Sequence[Sequence[float]],
    depth_prev: Sequence[Sequence[float]],
    vel_px_grid: Sequence[Sequence[tuple[float, float]]],
    rel_depth_thresh: float = 0.10,
    entity_curr: Sequence[Sequence[int]] | None = None,
    entity_prev: Sequence[Sequence[int]] | None = None,
) -> list[list[bool]]:
    """Identify disoccluded pixels via off-screen reprojection, depth discontinuity, or entity_id mismatch."""
    h = len(depth_curr)
    w = len(depth_curr[0])
    mask = [[False] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            vx, vy = vel_px_grid[y][x]
            px = (x + 0.5) - vx
            py = (y + 0.5) - vy
            if px < 0.0 or px >= float(w) or py < 0.0 or py >= float(h):
                mask[y][x] = True
                continue
            ix = max(0, min(w - 1, int(math.floor(px))))
            iy = max(0, min(h - 1, int(math.floor(py))))
            dc = depth_curr[y][x]
            dp = depth_prev[iy][ix]
            if abs(dc - dp) > rel_depth_thresh * max(abs(dc), 1e-4):
                mask[y][x] = True
                continue
            if entity_curr is not None and entity_prev is not None:
                if entity_curr[y][x] != entity_prev[iy][ix]:
                    mask[y][x] = True
    return mask


def compute_disocclusion_ghosting_f64(
    frame_curr: Sequence[Sequence[float]],
    frame_ref: Sequence[Sequence[float]],
    frame_prev: Sequence[Sequence[float]],
    disocclusion_mask: Sequence[Sequence[bool]],
    min_contrast: float = 0.05,
    ghost_leak_thresh: float = 0.15,
) -> dict[str, Any]:
    """Measure disocclusion ghosting error & normalized stale-history leakage in [0, 1].

    On disoccluded pixels with observable contrast |ref - prev| >= min_contrast:
      leak = clamp((curr - ref) * (prev - ref) / (prev - ref)^2, 0.0, 1.0)
    so leak == 0.0 means clean reset (curr == ref) and leak == 0.40 means 40% ghost trail.
    """
    h = len(frame_curr)
    w = len(frame_curr[0])
    abs_errs: list[float] = []
    leaks: list[float] = []
    disocc_total = 0

    for y in range(h):
        for x in range(w):
            if not disocclusion_mask[y][x]:
                continue
            disocc_total += 1
            c = frame_curr[y][x]
            r = frame_ref[y][x]
            p = frame_prev[y][x]
            diff_pr = p - r
            if abs(diff_pr) < min_contrast:
                continue
            abs_errs.append(abs(c - r))
            leak = saturate(((c - r) * diff_pr) / (diff_pr * diff_pr))
            leaks.append(leak)

    if not leaks:
        return {
            "disoccluded_pixels": disocc_total,
            "observable_pixels": 0,
            "ghosting_mean_abs_err": 0.0,
            "ghosting_p95_abs_err": 0.0,
            "ghosting_leak_ratio_mean": 0.0,
            "ghosting_leak_ratio_max": 0.0,
            "ghosted_pixel_rate": 0.0,
        }
    abs_sorted = sorted(abs_errs)
    p95_idx = min(len(abs_sorted) - 1, int(math.floor(0.95 * (len(abs_sorted) - 1))))
    ghosted_cnt = sum(1 for lk in leaks if lk > ghost_leak_thresh)
    return {
        "disoccluded_pixels": disocc_total,
        "observable_pixels": len(leaks),
        "ghosting_mean_abs_err": sum(abs_errs) / float(len(abs_errs)),
        "ghosting_p95_abs_err": abs_sorted[p95_idx],
        "ghosting_leak_ratio_mean": sum(leaks) / float(len(leaks)),
        "ghosting_leak_ratio_max": max(leaks),
        "ghosted_pixel_rate": float(ghosted_cnt) / float(len(leaks)),
    }


def compute_laplacian_sharpness_f64(
    luma_grid: Sequence[Sequence[float]],
    mask: Sequence[Sequence[bool]] | None = None,
) -> dict[str, Any]:
    """Compute discrete 5-point Laplacian edge sharpness (variance, energy, mean |Lap|)."""
    h = len(luma_grid)
    w = len(luma_grid[0])
    require(w >= 3 and h >= 3, f"Laplacian sharpness requires >= 3x3 image, got {w}x{h}")
    l_sum = 0.0
    l_sq = 0.0
    l_abs = 0.0
    cnt = 0
    for y in range(1, h - 1):
        m_row = mask[y] if mask is not None else None
        r_up, r_mid, r_dn = luma_grid[y - 1], luma_grid[y], luma_grid[y + 1]
        for x in range(1, w - 1):
            if m_row is not None and not m_row[x]:
                continue
            lap = r_up[x] + r_dn[x] + r_mid[x - 1] + r_mid[x + 1] - 4.0 * r_mid[x]
            l_sum += lap
            l_sq += lap * lap
            l_abs += abs(lap)
            cnt += 1
    require(cnt > 0, "mask excluded all interior pixels in Laplacian sharpness")
    mean_l = l_sum / float(cnt)
    energy = l_sq / float(cnt)
    var = max(0.0, energy - mean_l * mean_l)
    return {
        "pixels": cnt,
        "laplacian_variance": var,
        "laplacian_energy": energy,
        "laplacian_mean_abs": l_abs / float(cnt),
    }


def _box_blur_grid_f64(grid: Sequence[Sequence[float]], radius: int) -> list[list[float]]:
    h = len(grid)
    w = len(grid[0])
    out = [[0.0] * w for _ in range(h)]
    for y in range(h):
        for x in range(w):
            acc = 0.0
            cnt = 0
            for dy in range(-radius, radius + 1):
                ny = max(0, min(h - 1, y + dy))
                for dx in range(-radius, radius + 1):
                    nx = max(0, min(w - 1, x + dx))
                    acc += grid[ny][nx]
                    cnt += 1
            out[y][x] = acc / float(cnt)
    return out


def self_test_m33_temporal_metrics_engine() -> dict[str, Any]:
    """Exhaustive M33 unit checks: PNG & F32x4 loaders, flicker energy, ghosting, sharpness."""
    w, h = 24, 16

    # 1. Analytical flicker checks: static == 0, linear ramp == 0, alternating oscillation matches closed-form
    static_seq = [[[0.45 for _ in range(w)] for _ in range(h)] for _ in range(6)]
    m_static = compute_temporal_flicker_energy_f64(static_seq)
    require(m_static["highpass_flicker_energy"] == 0.0, f"static flicker non-zero: {m_static}")

    ramp_seq = [[[0.10 + 0.08 * t for _ in range(w)] for _ in range(h)] for t in range(6)]
    m_ramp = compute_temporal_flicker_energy_f64(ramp_seq)
    require(m_ramp["highpass_flicker_energy"] <= 1e-15, f"linear ramp leaked into high-pass flicker: {m_ramp}")
    require(m_ramp["frame_diff_rms"] > 0.07, "linear ramp should have non-zero 1st-order diff")

    amp = 0.25
    osc_seq = [[[0.50 + (amp if (t & 1) == 0 else -amp) for _ in range(w)] for _ in range(h)] for t in range(8)]
    m_osc = compute_temporal_flicker_energy_f64(osc_seq)
    # Closed-form: |L[t+1] - 2*L[t] + L[t-1]| = 4*amp => hp^2 = (4*amp)^2 / 6 = (8/3) * amp^2
    expected_osc_energy = (16.0 * amp * amp) / 6.0
    osc_err = abs(m_osc["highpass_flicker_energy"] - expected_osc_energy)
    require(osc_err <= 1e-12, f"oscillation high-pass energy mismatch: {m_osc['highpass_flicker_energy']} vs {expected_osc_energy}")

    # 2. PNG & raw F32x4 sequence disk round-trip verification inside disposable tempdir
    with tempfile.TemporaryDirectory(prefix="vectis-v06-m33-") as tmp:
        tmp_dir = Path(tmp)
        png_paths: list[Path] = []
        f32_paths: list[Path] = []
        for t in range(5):
            val = 0.50 + (0.20 if (t & 1) == 0 else -0.20)
            u8 = int(round(linear_to_srgb_f64(val) * 255.0))
            rgba = bytes((u8, u8, u8, 255)) * (w * h)
            pp = tmp_dir / f"frame_{t:02d}.png"
            write_png_rgba8(pp, w, h, rgba)
            png_paths.append(pp)

            fp = tmp_dir / f"frame_{t:02d}.f32"
            fp.write_bytes(struct.pack("<4f", val, val, val, 1.0) * (w * h))
            f32_paths.append(fp)

        seq_png = load_luma_sequence_f64(png_paths, fmt="auto", linearize_png=True)
        seq_f32 = load_luma_sequence_f64(f32_paths, width=w, height=h, fmt="auto", tonemap_f32=False)
        m_png = compute_temporal_flicker_energy_f64(seq_png)
        m_f32 = compute_temporal_flicker_energy_f64(seq_f32)
        expected_e = (16.0 * 0.20 * 0.20) / 6.0
        require(abs(m_f32["highpass_flicker_energy"] - expected_e) <= 1e-6, f"F32x4 flicker err: {m_f32}")
        require(abs(m_png["highpass_flicker_energy"] - expected_e) <= 1e-2, f"PNG flicker err: {m_png}")

    # 3. Disocclusion detection & ghosting leakage verification
    # Foreground slab (entity 2, z=2.0) moves right by +4 px, unmasking background (entity 1, z=10.0) at x in [6..9]
    depth_prev = [[2.0 if (6 <= x < 12 and 4 <= y < 12) else 10.0 for x in range(w)] for y in range(h)]
    depth_curr = [[2.0 if (10 <= x < 16 and 4 <= y < 12) else 10.0 for x in range(w)] for y in range(h)]
    ent_prev = [[2 if (6 <= x < 12 and 4 <= y < 12) else 1 for x in range(w)] for y in range(h)]
    ent_curr = [[2 if (10 <= x < 16 and 4 <= y < 12) else 1 for x in range(w)] for y in range(h)]
    vel_scene = [[(4.0, 0.0) if (10 <= x < 16 and 4 <= y < 12) else (0.0, 0.0) for x in range(w)] for y in range(h)]

    disocc_mask = detect_disocclusion_mask_f64(depth_curr, depth_prev, vel_scene, 0.10, ent_curr, ent_prev)
    disocc_count = sum(1 for row in disocc_mask for v in row if v)
    require(disocc_count == 4 * 8, f"expected 32 disoccluded pixels (4x8 strip), got {disocc_count}")

    frame_prev = [[0.90 if ent_prev[y][x] == 2 else 0.15 for x in range(w)] for y in range(h)]
    frame_ref = [[0.90 if ent_curr[y][x] == 2 else 0.15 for x in range(w)] for y in range(h)]
    # Clean frame vs 40% ghosted frame on the disoccluded strip
    frame_clean = [list(row) for row in frame_ref]
    frame_ghost = [
        [lerp(frame_ref[y][x], frame_prev[y][x], 0.40) if disocc_mask[y][x] else frame_ref[y][x] for x in range(w)]
        for y in range(h)
    ]
    g_clean = compute_disocclusion_ghosting_f64(frame_clean, frame_ref, frame_prev, disocc_mask)
    g_ghost = compute_disocclusion_ghosting_f64(frame_ghost, frame_ref, frame_prev, disocc_mask)
    require(g_clean["ghosting_leak_ratio_mean"] == 0.0 and g_clean["ghosted_pixel_rate"] == 0.0, f"clean ghost err: {g_clean}")
    require(abs(g_ghost["ghosting_leak_ratio_mean"] - 0.40) <= 1e-12, f"expected 0.40 ghost leak, got {g_ghost}")
    require(g_ghost["ghosted_pixel_rate"] == 1.0, f"expected 100% ghosted strip, got {g_ghost}")

    # 4. Laplacian edge sharpness monotonicity (sharp > 3x3 blur > 5x5 blur)
    sharp_img = [[0.90 if ((x // 2 + y // 2) & 1) == 0 else 0.10 for x in range(w)] for y in range(h)]
    blur3_img = _box_blur_grid_f64(sharp_img, 1)
    blur5_img = _box_blur_grid_f64(sharp_img, 2)
    s_sharp = compute_laplacian_sharpness_f64(sharp_img)
    s_blur3 = compute_laplacian_sharpness_f64(blur3_img)
    s_blur5 = compute_laplacian_sharpness_f64(blur5_img)
    sharp_vs_blur3 = s_sharp["laplacian_variance"] / max(s_blur3["laplacian_variance"], 1e-12)
    require(
        s_sharp["laplacian_variance"] > s_blur3["laplacian_variance"] > s_blur5["laplacian_variance"],
        f"Laplacian sharpness not strictly decreasing with blur: {s_sharp}, {s_blur3}, {s_blur5}",
    )
    require(sharp_vs_blur3 > 4.0, f"expected sharp/blur3 Laplacian variance ratio > 4x, got {sharp_vs_blur3:.2f}x")

    return {
        "passed": True,
        "static_flicker_energy": m_static["highpass_flicker_energy"],
        "linear_ramp_flicker_energy": m_ramp["highpass_flicker_energy"],
        "oscillation_closed_form_err": osc_err,
        "png_sequence_loader_verified": True,
        "f32x4_sequence_loader_verified": True,
        "disoccluded_pixels_detected": disocc_count,
        "ghosting_clean_leak": g_clean["ghosting_leak_ratio_mean"],
        "ghosting_40pct_measured_leak": round(g_ghost["ghosting_leak_ratio_mean"], 6),
        "laplacian_sharp_to_blur3_ratio": round(sharp_vs_blur3, 3),
    }


def run_self_test() -> dict[str, Any]:
    """Execute complete Phase-A offline V0.6 float64 reference math & unit self-test (M29–M33)."""
    m29 = self_test_m29_motion_vectors_and_jitter()
    m30 = self_test_m30_taa_reference()
    m31 = self_test_m31_hybrid_reflections()
    m32 = self_test_m32_svgf_denoiser()
    m33 = self_test_m33_temporal_metrics_engine()
    return {
        "schema_version": 1,
        "passed": True,
        "milestones_passed": 5,
        "m29_motion_vectors_and_jitter": m29,
        "m30_taa_reference": m30,
        "m31_hybrid_reflections": m31,
        "m32_svgf_denoiser": m32,
        "m33_temporal_metrics_engine": m33,
    }


# ---------------------------------------------------------------------------
# Wave-2 Live GPU Gate Scaffolds (wired once V0.6 Wave-1 renderer/CLI lands)
# ---------------------------------------------------------------------------

def _not_wired_yet(part: str, details: str) -> None:
    raise NotImplementedError(
        f"V0.6 live GPU gate '--part {part}' is scaffolded in Phase A and will be wired in Wave 2 "
        f"once V0.6 renderer/shader/CLI binaries land ({details}). Run '--self-test' for Phase-A offline checks."
    )


def run_m29_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    _not_wired_yet("m29", "R16G16_FLOAT velocity buffer accuracy <=0.1 px on static/pan/dynamic scenes, Halton jitter phase freeze, entity_id picking parity")
    return {}


def run_m30_gate(out: Path, adapter_args: Sequence[str], frames: int) -> dict[str, Any]:
    _not_wired_yet("m30", "Emerald Square railings/foliage & Bistro roof-tile flythrough TAA vs FXAA/off flicker variance reduction, ghosting & sharpness")
    return {}


def run_m31_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    _not_wired_yet("m31", "Hi-Z SSR + inline DXR 1.1 GGX VNDF + Split-Sum IBL wet floor/glass/chrome sphere continuity & non-DXR fallback reporting")
    return {}


def run_m32_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    _not_wired_yet("m32", "SVGF temporal + 3-pass A-Trous denoiser on 1-2 spp DXR soft shadows & glossy reflections vs high-spp offline reference")
    return {}


def run_m33_gate(out: Path, adapter_args: Sequence[str], frames: int) -> dict[str, Any]:
    _not_wired_yet("m33", "Motion quality telemetry (flicker/ghosting/sharpness), new diagnostic channels, MCP temporal inspection & RTX 5080 perf budget")
    return {}


def run_warp_spot_check(out: Path) -> dict[str, Any]:
    _not_wired_yet("warp", "WARP software reference spot check for M29 velocity vectors, M30 TAA resolve, and M32 SVGF A-Trous passes")
    return {}


def run_regression_gate(out: Path, adapter_luid: str) -> dict[str, Any]:
    _not_wired_yet("regression", "cargo test --workspace, V0.2 8/8 <= 8.33 ms, V0.4 Bistro & V0.5 Emerald Square bit-compatible TAA-off regressions")
    return {}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vectis V0.6 independent quality-gate & CPU float64 reference suite (M29–M33).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Fresh output directory for captures, diff PNGs, and reports (required for live gates).",
    )
    parser.add_argument(
        "--part",
        choices=["self-test", "m29", "m30", "m31", "m32", "m33", "warp", "regression", "all"],
        default="all",
        help="Verification slice to execute (default: all).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Shorthand for --part self-test (runs offline float64 M29–M33 reference math verification).",
    )
    parser.add_argument(
        "--adapter-luid",
        help="Explicit DXGI hardware adapter LUID (<high_hex>:<low_hex>).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=241,
        help="Measured frames per dynamic flythrough run (120..100000, default: 241).",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Reuse existing target/release/vectis*.exe binaries without running cargo build.",
    )
    parser.add_argument(
        "--skip-regression",
        action="store_true",
        help="Skip V0.2/V0.4/V0.5/cargo regression when running --part all.",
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
        print("V0.6 self-test PASSED", flush=True)
        return

    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    digest = source_digest()
    hw_args = ["--adapter-luid", opts.adapter_luid] if opts.adapter_luid else []
    luid = opts.adapter_luid or ""

    summary: dict[str, Any] = {
        "schema_version": 1,
        "source_sha256": digest,
        "part": opts.part,
        "results": {"self_test": run_self_test()},
    }
    if opts.part in ("m29", "all"):
        summary["results"]["m29"] = run_m29_gate(out, hw_args)
    if opts.part in ("m30", "all"):
        summary["results"]["m30"] = run_m30_gate(out, hw_args, opts.frames)
    if opts.part in ("m31", "all"):
        summary["results"]["m31"] = run_m31_gate(out, hw_args)
    if opts.part in ("m32", "all"):
        summary["results"]["m32"] = run_m32_gate(out, hw_args)
    if opts.part in ("m33", "all"):
        summary["results"]["m33"] = run_m33_gate(out, hw_args, opts.frames)
    if opts.part in ("warp", "all"):
        summary["results"]["warp"] = run_warp_spot_check(out)
    if opts.part == "regression" or (opts.part == "all" and not opts.skip_regression):
        summary["results"]["regression"] = run_regression_gate(out, luid)

    save_json(out / "verified_v06.json", summary)


if __name__ == "__main__":
    main()
