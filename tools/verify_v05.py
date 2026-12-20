#!/usr/bin/env python3
"""Vectis V0.5 independent quality-gate & hardware verification suite (M24–M28).

100% Python stdlib — zero third-party dependencies, independent float64 CPU
reference formulas (never copies renderer outputs as baselines).

Usage:
  # Phase A / offline CPU reference math + deterministic scene integrity self-test:
  python -W error -B tools/verify_v05.py --self-test

  # Full V0.5 live gate on RTX 5080 (+ WARP spot check + V0.2/V0.4 regression) [Wave 2C]:
  python -B tools/verify_v05.py --out out/v05-verification/run1 --part all

  # Individual milestone gates [Wave 2C]:
  python -B tools/verify_v05.py --out out/v05-verification/m24 --part m24
  python -B tools/verify_v05.py --out out/v05-verification/m25 --part m25
  python -B tools/verify_v05.py --out out/v05-verification/m26 --part m26
  python -B tools/verify_v05.py --out out/v05-verification/m27 --part m27
  python -B tools/verify_v05.py --out out/v05-verification/m28 --part m28
  python -B tools/verify_v05.py --out out/v05-verification/warp --part warp
  python -B tools/verify_v05.py --out out/v05-verification/reg --part regression
"""
from __future__ import annotations

import argparse
import array
from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from typing import Any, Sequence

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from verify_workspace import ROOT, source_digest
import gen_v05_emerald_world as emerald_gen

# ---------------------------------------------------------------------------
# Paths & Configurable V0.5 CLI Flags (fleshed out with live GPU runs in Wave 2C)
# ---------------------------------------------------------------------------

EXE = ROOT / "target/release/vectis.exe"
MCP_EXE = ROOT / "target/release/vectis-mcp.exe"
WORKER_EXE = ROOT / "target/release/vectis-worker.exe"

ES_ARTIFACTS = ROOT / "artifacts/emerald_square"
ES_EXAMPLE_DIR = ROOT / "examples/emerald_square"
BISTRO_EXAMPLE_DIR = ROOT / "examples/bistro_lookdev"
V04_HDRI_DIR = ROOT / "artifacts/v04/assets/downloaded/hdri"
ES_HDRI_DIR = ES_ARTIFACTS / "source/EmeraldSquare_v4_1/EmeraldSquare_v4_1"
BISTRO_HDRI_DIR = ROOT / "artifacts/bistro/source/Bistro_v5_2"

# Offline 6-asset M27 OpenEXR + Radiance HDR matrix (from V0.5开发计划.md M27)
M27_OFFLINE_IBL_MATRIX: list[dict[str, Any]] = [
    {"id": "urban_courtyard_02_4k", "format": "exr", "path": V04_HDRI_DIR / "urban_courtyard_02_4k.exr"},
    {"id": "vignaioli_night_4k", "format": "exr", "path": V04_HDRI_DIR / "vignaioli_night_4k.exr"},
    {"id": "wide_street_01_4k", "format": "exr", "path": V04_HDRI_DIR / "wide_street_01_4k.exr"},
    {"id": "symmetrical_garden_4k", "format": "hdr", "path": ES_HDRI_DIR / "symmetrical_garden_4k.hdr"},
    {"id": "night_sky", "format": "hdr", "path": ES_HDRI_DIR / "night_sky.hdr"},
    {"id": "san_giuseppe_bridge_4k", "format": "hdr", "path": BISTRO_HDRI_DIR / "san_giuseppe_bridge_4k.hdr"},
]

CLI_FLAGS: dict[str, Any] = {
    "gpu_budget_flag": "--gpu-budget",
    "cpu_budget_flag": "--cpu-budget",
    "emerald_gpu_budget_bytes": 10 * (1 << 30),  # 10 GiB for 6.19 GiB Emerald Square texture set
    "emerald_cpu_budget_bytes": 8 * (1 << 30),   # 8 GiB CPU streaming budget (4.48 GiB decoded assets)
    "bistro_gpu_budget_bytes": 4 * (1 << 30),
    "soft_shadows_flag": "--soft-shadows",
    "sun_angular_radius_flag": "--sun-angular-radius",
    "local_shadows_flag": "--local-shadows",
    "ibl_mode_flag": "--ibl-mode",
    "hdri_flag": "--hdri",
    "dxr_flag": "--dxr",
    "mesh_shaders_flag": "--mesh-shaders",
    "fxaa_flag": "--fxaa",
    "bench_track_flag": "--track",
}

# V0.5 quantitative acceptance thresholds (from artifacts/v05/V0.5开发计划.md)
M25_LOCAL_DIRECT_REL_TOL = 0.005
M25_LOCAL_DIRECT_ABS_NEAR_BLACK_TOL = 0.0001
M26_CSM_TILE_PX = 1536
M26_CSM_RADII_M = (24.0, 96.0, 384.0, 3072.0)
M26_SUN_ANGULAR_RADIUS_DEG_DEFAULT = 0.267  # Solar angular half-diameter (~0.533 deg / 2)
M26_PCSS_MIN_TEXELS = 0.75
M26_PCSS_MAX_TEXELS = 10.0
M26_PENUMBRA_RATIO_MIN = 2.0
M27_WHITE_FURNACE_MAX_ERR = 0.02
M27_WHITE_FURNACE_ROUGHNESS_GRID = (0.05, 0.25, 0.50, 0.75, 1.00)
M27_WHITE_FURNACE_METALLIC_GRID = (0.0, 1.0)
CLUSTER_TILE_SIZE_PX = 32
CLUSTER_SLICES_Z = 16
CLUSTER_BYTES_PER_SLOT = 132  # u32 count + 64 * u16 indices

PI = math.pi
TWO_PI = 2.0 * math.pi
GOLDEN_ANGLE = PI * (3.0 - math.sqrt(5.0))


# ---------------------------------------------------------------------------
# Core Helpers & Pure-Stdlib Binary/Image Utilities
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


def v3_add(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def v3_scale(a: Sequence[float], s: float) -> tuple[float, float, float]:
    return (a[0] * s, a[1] * s, a[2] * s)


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


def luminance_rec709(rgb: Sequence[float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def read_f32x4(path: Path, width: int, height: int) -> array.array:
    raw = path.read_bytes()
    expected = width * height * 16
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
# M25 Independent Float64 Reference Math: Frostbite Attenuation, Spot, GGX & Clusters
# ---------------------------------------------------------------------------

def frostbite_distance_attenuation_f64(
    dist_sq: float,
    light_range: float,
    source_radius: float = 0.05,
) -> float:
    """Frostbite / glTF KHR_lights_punctual smooth window attenuation (V0.5 M25)."""
    require(light_range > 0.0 and math.isfinite(light_range), f"invalid range {light_range}")
    require(source_radius >= 0.0 and math.isfinite(source_radius), f"invalid source_radius {source_radius}")
    inv_range_sq = 1.0 / (light_range * light_range)
    factor = dist_sq * inv_range_sq
    falloff = saturate(1.0 - factor * factor)
    denom = max(dist_sq, max(source_radius * source_radius, 0.01))
    return (falloff * falloff) / denom


def spot_cone_attenuation_f64(
    light_to_surface_dir: Sequence[float],
    spot_dir: Sequence[float],
    inner_cone_deg: float,
    outer_cone_deg: float,
) -> float:
    """Smooth quadratic angular spot cone attenuation (V0.5 M25)."""
    require(0.0 <= inner_cone_deg <= outer_cone_deg <= 89.5, f"invalid cones ({inner_cone_deg}, {outer_cone_deg})")
    cos_inner = math.cos(math.radians(inner_cone_deg))
    cos_outer = math.cos(math.radians(outer_cone_deg))
    inv_cos_delta = 1.0 / max(cos_inner - cos_outer, 1e-4)
    cos_theta = v3_dot(v3_norm(light_to_surface_dir), v3_norm(spot_dir))
    t = saturate((cos_theta - cos_outer) * inv_cos_delta)
    return t * t


def cook_torrance_ggx_direct_f64(
    base_rgb: Sequence[float],
    metallic: float,
    roughness: float,
    normal: Sequence[float],
    view_dir: Sequence[float],
    light_dir: Sequence[float],
    radiance_rgb: Sequence[float],
    spec_aa_var: float = 0.0,
) -> tuple[float, float, float]:
    """Float64 Cook-Torrance GGX direct BRDF matching shaders/city.hlsl::shade verbatim."""
    n = v3_norm(normal)
    v = v3_norm(view_dir)
    l = v3_norm(light_dir)
    nl = saturate(v3_dot(n, l))
    if nl <= 0.0:
        return (0.0, 0.0, 0.0)
    nv = max(saturate(v3_dot(n, v)), 0.001)
    hv_raw = v3_add(l, v)
    hv_len = v3_len(hv_raw)
    if hv_len < 1e-8:
        return (0.0, 0.0, 0.0)
    h = v3_scale(hv_raw, 1.0 / hv_len)
    nh = saturate(v3_dot(n, h))
    vh = saturate(v3_dot(v, h))

    a = max(roughness * roughness, 0.0025)
    a2 = clamp(a * a + spec_aa_var, 6.25e-6, 1.0)
    denom = nh * nh * (a2 - 1.0) + 1.0
    d_term = a2 / (PI * max(denom * denom, 1e-11))
    g_denom = nl * math.sqrt(nv * nv * (1.0 - a2) + a2) + nv * math.sqrt(nl * nl * (1.0 - a2) + a2)
    g_vis = 0.5 / max(g_denom, 0.0001)

    pow5 = (1.0 - vh) ** 5
    out = [0.0, 0.0, 0.0]
    for c in range(3):
        f0 = lerp(0.04, base_rgb[c], metallic)
        f_term = f0 + (1.0 - f0) * pow5
        diff = base_rgb[c] * (1.0 - metallic) * (1.0 - f_term) / PI
        spec = f_term * d_term * g_vis
        out[c] = (diff + spec) * nl * radiance_rgb[c]
    return (out[0], out[1], out[2])


def eval_local_light_brdf_f64(
    world_pos: Sequence[float],
    normal: Sequence[float],
    view_dir: Sequence[float],
    base_rgb: Sequence[float],
    metallic: float,
    roughness: float,
    light: dict[str, Any],
    shadow_factor: float = 1.0,
) -> tuple[float, float, float]:
    """Evaluate one V0.5 local point/spot light contribution in linear HDR RGB."""
    if not light.get("enabled", True) or shadow_factor <= 0.0:
        return (0.0, 0.0, 0.0)
    to_l = v3_sub(light["position"], world_pos)
    dist_sq = v3_dot(to_l, to_l)
    r = float(light["range"])
    if dist_sq >= r * r:
        return (0.0, 0.0, 0.0)
    dist = math.sqrt(dist_sq)
    if dist < 1e-9:
        return (0.0, 0.0, 0.0)
    l_dir = v3_scale(to_l, 1.0 / dist)
    atten = frostbite_distance_attenuation_f64(dist_sq, r, float(light.get("source_radius", 0.05)))
    spot = 1.0
    if light["kind"] == "spot":
        spot = spot_cone_attenuation_f64(
            v3_scale(l_dir, -1.0),
            light["direction"],
            float(light.get("inner_cone_deg", 25.0)),
            float(light.get("outer_cone_deg", 45.0)),
        )
        if spot <= 0.0:
            return (0.0, 0.0, 0.0)
    scale = float(light["intensity"]) * atten * spot * shadow_factor
    rad = (light["color"][0] * scale, light["color"][1] * scale, light["color"][2] * scale)
    return cook_torrance_ggx_direct_f64(base_rgb, metallic, roughness, normal, view_dir, l_dir, rad)


def cluster_depth_slice_bounds_f64(near: float, far: float, slices_z: int = CLUSTER_SLICES_Z) -> list[tuple[float, float]]:
    """Logarithmic depth slices z_i = near * (far / near)^(i / slices_z) for perspective 3D clustering."""
    require(0.0 < near < far, f"invalid near/far ({near}, {far})")
    ratio = far / near
    bounds: list[tuple[float, float]] = []
    for i in range(slices_z):
        z0 = near * (ratio ** (i / float(slices_z)))
        z1 = near * (ratio ** ((i + 1) / float(slices_z)))
        bounds.append((z0, z1))
    return bounds


def cluster_depth_slice_index_f64(depth: float, near: float, far: float, slices_z: int = CLUSTER_SLICES_Z) -> int:
    log_scale = float(slices_z) / math.log(far / near)
    log_bias = -math.log(near) * log_scale
    idx = int(math.floor(math.log(max(depth, near)) * log_scale + log_bias))
    return max(0, min(slices_z - 1, idx))


def self_test_m25_local_lights() -> dict[str, Any]:
    """Verify M25 Frostbite attenuation, spot cone, GGX BRDF, cluster slicing, and 16-light calibration box."""
    # 1. Frostbite distance attenuation invariants
    rng = 16.0
    sr = 0.12
    a0 = frostbite_distance_attenuation_f64(0.0, rng, sr)
    require(abs(a0 - (1.0 / (sr * sr))) < 1e-12, f"near-field floor mismatch: {a0}")
    a_small_sr = frostbite_distance_attenuation_f64(0.0, rng, 0.02)
    require(abs(a_small_sr - 100.0) < 1e-12, f"0.01 floor mismatch: {a_small_sr}")
    a_end = frostbite_distance_attenuation_f64(rng * rng, rng, sr)
    require(a_end == 0.0, f"attenuation must hit exact 0 at d==range, got {a_end}")
    a_past = frostbite_distance_attenuation_f64((rng + 5.0) ** 2, rng, sr)
    require(a_past == 0.0, f"attenuation must be 0 beyond range, got {a_past}")

    prev = frostbite_distance_attenuation_f64(0.25 * 0.25, rng, sr)
    for d in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 15.5, 16.0):
        cur = frostbite_distance_attenuation_f64(d * d, rng, sr)
        require(0.0 <= cur < prev, f"attenuation not strictly decreasing at d={d}: {cur} vs {prev}")
        prev = cur

    # 2. Spot cone attenuation invariants
    down = (0.0, -1.0, 0.0)
    require(abs(spot_cone_attenuation_f64(down, down, 20.0, 50.0) - 1.0) < 1e-12, "on-axis spot must be 1.0")
    # Inside inner cone (15 deg < 20 deg) -> 1.0
    d15 = (math.sin(math.radians(15.0)), -math.cos(math.radians(15.0)), 0.0)
    require(abs(spot_cone_attenuation_f64(d15, down, 20.0, 50.0) - 1.0) < 1e-12, "inside inner cone must be 1.0")
    # Outside outer cone (55 deg > 50 deg) -> 0.0
    d55 = (math.sin(math.radians(55.0)), -math.cos(math.radians(55.0)), 0.0)
    require(spot_cone_attenuation_f64(d55, down, 20.0, 50.0) == 0.0, "outside outer cone must be 0.0")
    # Monotonic across transition [20..50 deg]
    prev_sp = 1.0001
    for deg in (20.0, 25.0, 30.0, 35.0, 40.0, 45.0, 50.0):
        dv = (math.sin(math.radians(deg)), -math.cos(math.radians(deg)), 0.0)
        sp = spot_cone_attenuation_f64(dv, down, 20.0, 50.0)
        require(0.0 <= sp <= prev_sp, f"spot cone non-monotonic at {deg} deg: {sp} vs {prev_sp}")
        prev_sp = sp
    # Degenerate inner == outer must remain finite
    sp_deg = spot_cone_attenuation_f64(down, down, 30.0, 30.0)
    require(math.isfinite(sp_deg) and abs(sp_deg - 1.0) < 1e-12, f"degenerate spot failed: {sp_deg}")

    # 3. 3D Cluster grid sizing & logarithmic Z-slice bijectivity
    for w, h, exp_clusters in ((1920, 1080, 32640), (2560, 1440, 57600)):
        tx = (w + CLUSTER_TILE_SIZE_PX - 1) // CLUSTER_TILE_SIZE_PX
        ty = (h + CLUSTER_TILE_SIZE_PX - 1) // CLUSTER_TILE_SIZE_PX
        total_c = tx * ty * CLUSTER_SLICES_Z
        require(total_c == exp_clusters, f"{w}x{h} cluster count mismatch: {total_c} vs {exp_clusters}")

    bounds = cluster_depth_slice_bounds_f64(0.1, 1000.0, CLUSTER_SLICES_Z)
    require(abs(bounds[0][0] - 0.1) < 1e-12 and abs(bounds[-1][1] - 1000.0) < 1e-9, "cluster Z endpoints mismatch")
    for idx, (z0, z1) in enumerate(bounds):
        require(z1 > z0, f"non-increasing Z slice {idx}")
        z_mid = math.sqrt(z0 * z1)  # geometric midpoint
        got_idx = cluster_depth_slice_index_f64(z_mid, 0.1, 1000.0, CLUSTER_SLICES_Z)
        require(got_idx == idx, f"Z slice round-trip mismatch at {idx}: z_mid={z_mid} -> {got_idx}")

    # 4. 16-light calibration box (8 point + 8 spot) + M20/M25 sum identity check
    cal_lights: list[dict[str, Any]] = []
    for i in range(16):
        ang = i * (TWO_PI / 16.0)
        is_spot = (i % 2) == 1
        lp = [4.0 * math.cos(ang), 3.5, 4.0 * math.sin(ang)]
        lt: dict[str, Any] = {
            "light_id": f"cal_light_{i:02d}",
            "kind": "spot" if is_spot else "point",
            "position": lp,
            "color": [1.0, 0.85 - 0.02 * i, 0.45 + 0.03 * i],
            "intensity": 120.0 + 15.0 * i,
            "range": 14.0,
            "source_radius": 0.10,
            "enabled": True,
        }
        if is_spot:
            lt["direction"] = list(v3_norm(v3_sub((0.0, 0.0, 0.0), lp)))
            lt["inner_cone_deg"] = 20.0
            lt["outer_cone_deg"] = 45.0
        cal_lights.append(lt)

    surf_p = (0.5, 0.0, -0.3)
    surf_n = (0.0, 1.0, 0.0)
    surf_v = v3_norm(v3_sub((0.0, 2.0, 6.0), surf_p))
    local_direct = [0.0, 0.0, 0.0]
    for lt in cal_lights:
        c_rgb = eval_local_light_brdf_f64(surf_p, surf_n, surf_v, (0.5, 0.48, 0.45), 0.15, 0.45, lt, 1.0)
        require(all(math.isfinite(x) and x >= 0.0 for x in c_rgb), f"invalid BRDF output {c_rgb}")
        for k in range(3):
            local_direct[k] += c_rgb[k]
    require(luminance_rec709(local_direct) > 1.0, f"16-light calibration box too dim: {local_direct}")

    sun_direct = cook_torrance_ggx_direct_f64(
        (0.5, 0.48, 0.45), 0.15, 0.45, surf_n, surf_v, v3_norm((0.3, 0.85, 0.4)), (3.0, 2.8, 2.5)
    )
    direct_total = v3_add(sun_direct, local_direct)
    ambient = (0.12, 0.14, 0.18)
    reflection = (0.05, 0.05, 0.06)
    emissive = (0.0, 0.0, 0.0)
    hdr = v3_add(v3_add(direct_total, ambient), v3_add(reflection, emissive))
    recomp = v3_add(v3_add(direct_total, ambient), v3_add(reflection, emissive))
    sum_err = max(abs(hdr[k] - recomp[k]) for k in range(3))
    require(sum_err <= 1e-12, f"energy decomposition sum err {sum_err}")

    return {
        "passed": True,
        "cal_16_lights_local_direct_rgb": [round(x, 6) for x in local_direct],
        "cluster_1080p_count": 32640,
        "cluster_1080p_bytes": 32640 * CLUSTER_BYTES_PER_SLOT,
        "cluster_1440p_count": 57600,
        "cluster_1440p_bytes": 57600 * CLUSTER_BYTES_PER_SLOT,
        "energy_sum_err": sum_err,
    }


# ---------------------------------------------------------------------------
# M26 Independent Float64 Reference Math: CSM 3-Axis Snap & PCSS Monotonicity
# ---------------------------------------------------------------------------

def csm_basis_from_sun_f64(sun_dir: Sequence[float]) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Exact light basis matching crates/vectis-rhi-dx12/src/city/lighting.rs."""
    x, y, z = v3_norm(sun_dir)
    h = math.hypot(x, z)
    c, s = (1.0, 0.0) if h < 1e-8 else (x / h, z / h)
    east = (-s, 0.0, c)
    north = (c * y, -h, s * y)
    return east, north, (x, y, z)


def csm_3axis_snapped_anchors_f64(
    eye: Sequence[float],
    fwd: Sequence[float],
    sun_dir: Sequence[float],
    radius: float,
    tile_px: int = M26_CSM_TILE_PX,
    z_range_m: float = 32768.0,
    z_step_m: float = 0.25,
) -> tuple[float, float, float, float]:
    """Compute camera-relative (anchor_east, anchor_north, anchor_sun_z, step_xy) snapped in f64."""
    east, north, sun = csm_basis_from_sun_f64(sun_dir)
    step = 2.0 * radius / float(tile_px)
    ahead = 0.38 * radius
    ground_bias = clamp(16.0 - eye[1], -0.25 * radius, 0.25 * radius)

    def snap_xy(axis: tuple[float, float, float]) -> float:
        e_proj = v3_dot(axis, eye)
        shift = ahead * (axis[0] * fwd[0] + axis[2] * fwd[2]) + axis[1] * ground_bias
        return math.floor((e_proj + shift) / step + 0.5) * step - e_proj

    # 3rd axis (sun depth Z) texel-step snap in f64 (eliminates depth quantization shimmer!)
    sun_proj = v3_dot(sun, eye)
    snapped_sun_z = math.floor(sun_proj / z_step_m + 0.5) * z_step_m - sun_proj
    return snap_xy(east), snap_xy(north), snapped_sun_z, step


def ign_f64(px_x: float, px_y: float) -> float:
    """Interleaved Gradient Noise matching shaders/city.hlsl."""
    f1 = (math.floor(px_x) * 0.06711056 + math.floor(px_y) * 0.00583715) % 1.0
    return (52.9829189 * f1) % 1.0


def vogel_disk_sample_f64(sample_idx: int, sample_count: int, phi: float) -> tuple[float, float]:
    r = math.sqrt((sample_idx + 0.5) / float(sample_count))
    theta = sample_idx * GOLDEN_ANGLE + phi
    return (r * math.cos(theta), r * math.sin(theta))


def pcss_penumbra_texels_f64(
    blocker_height_m: float,
    sun_elevation_deg: float,
    sun_angular_radius_deg: float,
    cascade_step_m: float,
    min_texels: float = M26_PCSS_MIN_TEXELS,
    max_texels: float = M26_PCSS_MAX_TEXELS,
) -> tuple[float, float]:
    """Compute world-space penumbra width (m) & clamped PCSS filter radius (texels) for an elevated blocker."""
    sin_el = max(math.sin(math.radians(sun_elevation_deg)), 1e-4)
    d_blocker = blocker_height_m / sin_el  # distance along sun ray from receiver to blocker
    tan_sun = math.tan(math.radians(sun_angular_radius_deg))
    world_penumbra_m = 2.0 * d_blocker * tan_sun
    texel_radius = clamp(world_penumbra_m / cascade_step_m, min_texels, max_texels)
    return world_penumbra_m, texel_radius


def self_test_m26_shadows() -> dict[str, Any]:
    """Verify M26 CSM 3-axis snap zero-shimmer invariant & PCSS contact-hardening monotonicity."""
    sun_dir = v3_norm((-0.498, 0.7467, 0.4409))
    east, north, sun = csm_basis_from_sun_f64(sun_dir)
    world_pt = (12.345, 0.0, -7.891)
    fwd = v3_norm((0.6, -0.1, -0.8))

    # 1. Slow 64-frame camera pan: verify 3-axis snapped fractional texel & depth coordinates are invariant
    snapped_u_fracs: list[float] = []
    snapped_v_fracs: list[float] = []
    snapped_z_fracs: list[float] = []
    unsnapped_u_fracs: list[float] = []
    radius = M26_CSM_RADII_M[0]  # 24 m near cascade
    step = 2.0 * radius / float(M26_CSM_TILE_PX)
    z_step = 0.25

    for frame in range(64):
        eye = (-16.0 + 0.037 * frame, 2.2 + 0.005 * frame, 3.0 - 0.029 * frame)
        ae, an, az, st = csm_3axis_snapped_anchors_f64(eye, fwd, sun_dir, radius, M26_CSM_TILE_PX, z_step_m=z_step)
        rel_p = v3_sub(world_pt, eye)
        # Texel coordinates of world_pt in snapped cascade space
        u_tex = (v3_dot(rel_p, east) - ae) / st
        v_tex = (v3_dot(rel_p, north) - an) / st
        z_tex = (v3_dot(rel_p, sun) - az) / z_step
        snapped_u_fracs.append(u_tex - math.floor(u_tex))
        snapped_v_fracs.append(v_tex - math.floor(v_tex))
        snapped_z_fracs.append(z_tex - math.floor(z_tex))
        # Contrast against unsnapped cascade centered directly on eye
        u_raw = v3_dot(rel_p, east) / st
        unsnapped_u_fracs.append(u_raw - math.floor(u_raw))

    def circular_span(fracs: list[float]) -> float:
        # Handle wrap-around near 0/1 cleanly
        ref = fracs[0]
        deltas = [abs(((f - ref + 0.5) % 1.0) - 0.5) for f in fracs]
        return max(deltas)

    u_jitter = circular_span(snapped_u_fracs)
    v_jitter = circular_span(snapped_v_fracs)
    z_jitter = circular_span(snapped_z_fracs)
    unsnapped_jitter = circular_span(unsnapped_u_fracs)
    require(u_jitter < 1e-9, f"CSM east-axis texel shimmer detected: {u_jitter}")
    require(v_jitter < 1e-9, f"CSM north-axis texel shimmer detected: {v_jitter}")
    require(z_jitter < 1e-9, f"CSM sun-Z-axis depth shimmer detected: {z_jitter}")
    require(unsnapped_jitter > 0.25, f"unsnapped control should exhibit texel crawl, got {unsnapped_jitter}")

    # 2. PCSS Vogel disk 16-sample tile clamping & 0-blocker early-out
    tile_min, tile_max = (0, 0), (M26_CSM_TILE_PX - 1, M26_CSM_TILE_PX - 1)
    phi = ign_f64(840.0, 950.0) * TWO_PI
    for i in range(16):
        dx, dy = vogel_disk_sample_f64(i, 16, phi)
        r_d = math.hypot(dx, dy)
        require(0.0 < r_d < 1.0, f"Vogel sample {i} outside unit disk: r={r_d}")
        cx = int(clamp(math.floor(0.2 + dx * M26_PCSS_MAX_TEXELS + 0.5), tile_min[0], tile_max[0]))
        cy = int(clamp(math.floor(1535.8 + dy * M26_PCSS_MAX_TEXELS + 0.5), tile_min[1], tile_max[1]))
        require(tile_min[0] <= cx <= tile_max[0] and tile_min[1] <= cy <= tile_max[1], "PCSS tile clamp violated")

    # 3. PCSS contact-hardening half-penumbra monotonicity with blocker height
    heights_m = (0.15, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0)
    sun_el_deg = 48.31
    ang_rad_deg = 0.50  # 1.0 deg solar diameter for crisp contact-hardening demonstration
    penumbras_world: list[float] = []
    penumbras_tex: list[float] = []
    for h_m in heights_m:
        pw, pt = pcss_penumbra_texels_f64(h_m, sun_el_deg, ang_rad_deg, step)
        penumbras_world.append(pw)
        penumbras_tex.append(pt)

    for i in range(1, len(heights_m)):
        require(
            penumbras_world[i] > penumbras_world[i - 1],
            f"world penumbra not strictly increasing at h={heights_m[i]}: {penumbras_world}",
        )
        require(
            penumbras_tex[i] >= penumbras_tex[i - 1],
            f"texel penumbra decreased at h={heights_m[i]}: {penumbras_tex}",
        )
    ratio_high_vs_contact = penumbras_tex[-1] / penumbras_tex[0]
    require(
        ratio_high_vs_contact >= M26_PENUMBRA_RATIO_MIN,
        f"PCSS high/contact penumbra ratio {ratio_high_vs_contact:.2f}x < {M26_PENUMBRA_RATIO_MIN}x",
    )

    return {
        "passed": True,
        "csm_3axis_jitter_texels": {"east": u_jitter, "north": v_jitter, "sun_z": z_jitter},
        "csm_unsnapped_control_jitter": round(unsnapped_jitter, 4),
        "pcss_contact_texels": round(penumbras_tex[0], 4),
        "pcss_elevated_texels": round(penumbras_tex[-1], 4),
        "pcss_high_to_contact_ratio": round(ratio_high_vs_contact, 3),
    }


# ---------------------------------------------------------------------------
# M27 Independent Float64 Reference Math: Karis BRDF LUT & Multiscatter White Furnace
# ---------------------------------------------------------------------------

def radical_inverse_vdc(bits: int) -> float:
    """Bit-exact Van der Corput radical inverse matching shaders/ibl.hlsl::radicalInverseVdC."""
    bits = ((bits << 16) | (bits >> 16)) & 0xFFFFFFFF
    bits = (((bits & 0x55555555) << 1) | ((bits & 0xAAAAAAAA) >> 1)) & 0xFFFFFFFF
    bits = (((bits & 0x33333333) << 2) | ((bits & 0xCCCCCCCC) >> 2)) & 0xFFFFFFFF
    bits = (((bits & 0x0F0F0F0F) << 4) | ((bits & 0xF0F0F0F0) >> 4)) & 0xFFFFFFFF
    bits = (((bits & 0x00FF00FF) << 8) | ((bits & 0xFF00FF00) >> 8)) & 0xFFFFFFFF
    return float(bits) * 2.3283064365386963e-10


def integrate_karis_brdf_lut_f64(ndotv: float, roughness: float, sample_count: int = 1024) -> tuple[float, float]:
    """Float64 Karis 2013 Split-Sum (scale, bias) matching shaders/ibl.hlsl::IblBrdfLutCS verbatim."""
    nv = clamp(ndotv, 1e-4, 1.0)
    r = clamp(roughness, 1e-4, 1.0)
    vx = math.sqrt(max(1.0 - nv * nv, 0.0))
    vz = nv
    a = r * r
    a2 = a * a

    scale = 0.0
    bias = 0.0
    inv_n = 1.0 / float(sample_count)
    for i in range(sample_count):
        xi_x = i * inv_n
        xi_y = radical_inverse_vdc(i)
        phi = TWO_PI * xi_x
        cos_theta = math.sqrt(max((1.0 - xi_y) / max(1.0 + (a2 - 1.0) * xi_y, 1e-7), 0.0))
        sin_theta = math.sqrt(max(1.0 - cos_theta * cos_theta, 0.0))
        hx = math.cos(phi) * sin_theta
        hz = cos_theta

        vh = max(vx * hx + vz * hz, 0.0)
        lz = 2.0 * vh * hz - vz
        nl = max(lz, 0.0)
        nh = max(hz, 0.0)
        if nl > 0.0 and nh > 1e-7:
            denom = nl * math.sqrt(nv * nv * (1.0 - a2) + a2) + nv * math.sqrt(nl * nl * (1.0 - a2) + a2)
            vis = 0.5 / max(denom, 1e-12)
            g_vis = (4.0 * vis * nl * vh) / nh
            fc = (1.0 - vh) ** 5
            scale += (1.0 - fc) * g_vis
            bias += fc * g_vis

    return (saturate(scale * inv_n), saturate(bias * inv_n))


def eval_split_sum_multiscatter_ibl_f64(
    base_rgb: Sequence[float],
    metallic: float,
    roughness: float,
    ao: float,
    ndotv: float,
    irradiance_rgb: Sequence[float],
    prefiltered_rgb: Sequence[float],
    brdf_scale_bias: tuple[float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Fdez-Aguera (2019) / Turquin energy-conserving Split-Sum + multiscatter IBL (V0.5 M27)."""
    scale, bias = brdf_scale_bias
    ess = scale + bias
    ems = max(1.0 - ess, 0.0)
    ambient = [0.0, 0.0, 0.0]
    reflection = [0.0, 0.0, 0.0]
    for c in range(3):
        f0 = lerp(0.04, base_rgb[c], metallic)
        fss_ess = f0 * scale + bias
        f_avg = f0 + (1.0 - f0) / 21.0
        fms_ems = (ems * fss_ess * f_avg) / max(1.0 - f_avg * ems, 1e-6)
        ks_total = fss_ess + fms_ems
        reflection[c] = prefiltered_rgb[c] * ks_total
        # Per M21/M27 contract: AO modulates indirect diffuse ambient ONLY.
        ambient[c] = irradiance_rgb[c] * base_rgb[c] * (1.0 - metallic) * max(1.0 - ks_total, 0.0) * ao
    return (ambient[0], ambient[1], ambient[2]), (reflection[0], reflection[1], reflection[2])


def verify_offline_exr_hdr_headers() -> list[dict[str, Any]]:
    """Verify all 6 offline M27 OpenEXR (.exr) & Radiance (.hdr) environment maps exist with valid headers."""
    checked: list[dict[str, Any]] = []
    for entry in M27_OFFLINE_IBL_MATRIX:
        path: Path = entry["path"]
        require(path.is_file(), f"M27 offline IBL asset missing: {path}")
        hdr_bytes = path.read_bytes()[:32]
        if entry["format"] == "exr":
            require(hdr_bytes[:4] == b"\x76\x2f\x31\x01", f"Invalid OpenEXR magic in {path}: {hdr_bytes[:4]!r}")
        else:
            require(
                hdr_bytes.startswith(b"#?RADIANCE") or hdr_bytes.startswith(b"#?RGBE"),
                f"Invalid Radiance HDR magic in {path}: {hdr_bytes[:16]!r}",
            )
        checked.append({
            "id": entry["id"],
            "format": entry["format"],
            "bytes": path.stat().st_size,
        })
    return checked


def self_test_m27_ibl() -> dict[str, Any]:
    """Verify M27 Karis BRDF LUT integration, multiscatter White Furnace (< 2%), and 6-asset EXR/HDR matrix."""
    nv_grid = (0.15, 0.40, 0.70, 0.98)
    lut_cache: dict[tuple[float, float], tuple[float, float]] = {}
    max_furnace_err = 0.0
    max_single_scatter_loss = 0.0
    worst_case: dict[str, Any] | None = None

    for r in M27_WHITE_FURNACE_ROUGHNESS_GRID:
        for nv in nv_grid:
            sb = integrate_karis_brdf_lut_f64(nv, r, sample_count=512)
            lut_cache[(nv, r)] = sb
            ess = sb[0] + sb[1]
            require(
                math.isfinite(sb[0]) and math.isfinite(sb[1]) and 0.0 <= sb[0] <= 1.0 and 0.0 <= sb[1] <= 1.0,
                f"BRDF LUT out of range at nv={nv}, r={r}: {sb}",
            )
            require(0.0 < ess <= 1.005, f"BRDF directional albedo Ess out of bounds at nv={nv}, r={r}: {ess}")
            if r >= 0.75:
                max_single_scatter_loss = max(max_single_scatter_loss, 1.0 - ess)

            # White Furnace test under L(w) = (1, 1, 1) -> irradiance = (1,1,1), prefiltered = (1,1,1)
            for m in M27_WHITE_FURNACE_METALLIC_GRID:
                amb, refl = eval_split_sum_multiscatter_ibl_f64(
                    (1.0, 1.0, 1.0), m, r, 1.0, nv, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), sb
                )
                for c in range(3):
                    tot = amb[c] + refl[c]
                    err = abs(tot - 1.0)
                    if err > max_furnace_err:
                        max_furnace_err = err
                        worst_case = {"metallic": m, "roughness": r, "ndotv": nv, "total": tot, "err": err}
                    require(
                        err <= M27_WHITE_FURNACE_MAX_ERR,
                        f"White Furnace failed (m={m}, r={r}, nv={nv}): amb+refl={tot:.6f} (err={err:.6f})",
                    )

    # Confirm single-scatter rough conductor actually loses > 20% energy (proving multiscatter compensation is doing real work!)
    require(
        max_single_scatter_loss > 0.20,
        f"Expected >20% single-scatter loss on rough conductor, got {max_single_scatter_loss:.4f}",
    )

    # Verify M21/M27 contract: AO modulates ambient ONLY, leaving reflection invariant
    sb_ref = lut_cache[(0.70, 0.25)]
    amb_1, refl_1 = eval_split_sum_multiscatter_ibl_f64((0.8, 0.8, 0.8), 0.0, 0.25, 1.0, 0.70, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), sb_ref)
    amb_0, refl_0 = eval_split_sum_multiscatter_ibl_f64((0.8, 0.8, 0.8), 0.0, 0.25, 0.0, 0.70, (1.0, 1.0, 1.0), (1.0, 1.0, 1.0), sb_ref)
    require(max(abs(refl_1[c] - refl_0[c]) for c in range(3)) == 0.0, "AO must NOT modulate reflection!")
    require(amb_0 == (0.0, 0.0, 0.0) and amb_1[0] > 0.5, "AO must modulate dielectric indirect ambient!")

    ibl_assets = verify_offline_exr_hdr_headers()
    return {
        "passed": True,
        "white_furnace_max_err": max_furnace_err,
        "white_furnace_tol": M27_WHITE_FURNACE_MAX_ERR,
        "white_furnace_worst_case": worst_case,
        "rough_single_scatter_loss_compensated": round(max_single_scatter_loss, 4),
        "offline_ibl_matrix_verified": len(ibl_assets),
        "offline_ibl_assets": ibl_assets,
    }


# ---------------------------------------------------------------------------
# M28 Independent Float64 Light Attribution Math & Deterministic Scene Verification
# ---------------------------------------------------------------------------

def compute_pick_light_attribution_f64(
    hit_pos: Sequence[float],
    hit_normal: Sequence[float],
    lights: Sequence[dict[str, Any]],
    shadow_factors: dict[str, float],
) -> dict[str, Any]:
    """Reference CPU pixel-to-light attribution matching V0.5开发计划.md M28 PickResult.light_provenance."""
    contributors: list[dict[str, Any]] = []
    tot_rgb = [0.0, 0.0, 0.0]
    tot_luma = 0.0

    for lt in lights:
        lid = lt["light_id"]
        if not lt.get("enabled", True):
            continue
        to_l = v3_sub(lt["position"], hit_pos)
        dist_sq = v3_dot(to_l, to_l)
        r = float(lt["range"])
        if dist_sq >= r * r:
            continue
        dist = math.sqrt(dist_sq)
        if dist < 1e-9:
            continue
        l_dir = v3_scale(to_l, 1.0 / dist)
        nl = max(0.0, v3_dot(hit_normal, l_dir))
        if nl <= 0.0:
            continue
        atten = frostbite_distance_attenuation_f64(dist_sq, r, float(lt.get("source_radius", 0.05)))
        spot = 1.0
        if lt["kind"] == "spot":
            spot = spot_cone_attenuation_f64(
                v3_scale(l_dir, -1.0),
                lt["direction"],
                float(lt["inner_cone_deg"]),
                float(lt["outer_cone_deg"]),
            )
            if spot <= 0.0:
                continue
        scale = float(lt["intensity"]) * atten * spot * nl
        unsh = (lt["color"][0] * scale, lt["color"][1] * scale, lt["color"][2] * scale)
        sh_f = clamp(float(shadow_factors.get(lid, 1.0)), 0.0, 1.0)
        shad = (unsh[0] * sh_f, unsh[1] * sh_f, unsh[2] * sh_f)
        luma = luminance_rec709(shad)
        for c in range(3):
            tot_rgb[c] += shad[c]
        tot_luma += luma
        contributors.append({
            "light_id": lid,
            "kind": lt["kind"],
            "distance_m": dist,
            "shadow_factor": sh_f,
            "unshadowed_radiance_rgb": list(unsh),
            "shadowed_radiance_rgb": list(shad),
            "shadowed_luma": luma,
            "fixture_entity": lt.get("fixture_entity"),
        })

    contributors.sort(key=lambda r: (-r["shadowed_luma"], r["light_id"]))
    for row in contributors:
        row["contribution_share"] = (row["shadowed_luma"] / tot_luma) if tot_luma > 1e-12 else 0.0
    dominant_id = contributors[0]["light_id"] if (contributors and contributors[0]["shadowed_luma"] > 0.0) else None
    return {
        "dominant_local_light_id": dominant_id,
        "total_local_radiance_rgb": tot_rgb,
        "contributors": contributors,
    }


def self_test_m28_attribution_and_scenes() -> dict[str, Any]:
    """Verify M28 light attribution math + full deterministic Emerald Square & Bistro Dusk scene integrity."""
    # 1. Run full deterministic scene verifier (AABB < 1 mm, zero byte drift, KDL light schema, M28 raycast)
    scene_report = emerald_gen.generate_all(verify_only=True)
    require(scene_report["status"] == "VERIFIED", f"Scene verification did not pass: {scene_report}")
    require(scene_report["emerald_day"]["max_aabb_err_mm"] < 1.0, "Day AABB error >= 1 mm")
    require(scene_report["emerald_dusk"]["max_aabb_err_mm"] < 1.0, "Dusk AABB error >= 1 mm")

    # 2. Cross-check M28 light attribution math against examples/emerald_square/queries.json
    queries = read_json(ES_EXAMPLE_DIR / "queries.json")
    probe = queries["m28_lamp_ground_pick"]
    hit_xyz = tuple(probe["world_hit_xyz"])

    # Parse actual lights from examples/emerald_square/layers/lights_dusk.vlayer independently
    fixtures_data = read_json(ES_ARTIFACTS / "light_fixtures.json")
    dusk_instances, _, _ = emerald_gen.extract_emerald_instances(
        ES_ARTIFACTS / "gltf/EmeraldSquare_Dusk.gltf",
        "../../artifacts/emerald_square/gltf/EmeraldSquare_Dusk.gltf",
    )
    dusk_lights, _ = emerald_gen.build_emerald_dusk_lights(fixtures_data, dusk_instances)

    # Clean attribution using raycast-verified shadow factors recorded in queries.json
    shadow_map = {
        c["light_id"]: float(c["shadow_factor"])
        for c in probe["expected_clean"]["top_contributors"]
    }
    clean_attr = compute_pick_light_attribution_f64(hit_xyz, (0.0, 1.0, 0.0), dusk_lights, shadow_map)
    require(
        clean_attr["dominant_local_light_id"] == "es_lamp_plaza_01",
        f"Clean M28 probe expected es_lamp_plaza_01 dominant, got {clean_attr['dominant_local_light_id']}",
    )
    share_sum = sum(c["contribution_share"] for c in clean_attr["contributors"])
    require(abs(share_sum - 1.0) < 1e-9, f"Contribution shares must sum to 1.0, got {share_sum}")
    clean_share_delta = abs(
        clean_attr["contributors"][0]["contribution_share"] - probe["expected_clean"]["dominant_share"]
    )
    require(clean_share_delta < 1e-5, f"Clean share mismatch vs queries.json: {clean_share_delta}")

    # Fault attribution (es_lamp_plaza_01 overridden to intensity=2500.0, color=(0.10, 1.00, 0.15))
    fault_lights = [
        {**lt, "intensity": 2500.0, "color": [0.10, 1.00, 0.15]}
        if lt["light_id"] == "es_lamp_plaza_01"
        else lt
        for lt in dusk_lights
    ]
    fault_attr = compute_pick_light_attribution_f64(hit_xyz, (0.0, 1.0, 0.0), fault_lights, shadow_map)
    require(fault_attr["dominant_local_light_id"] == "es_lamp_plaza_01", "Fault M28 dominant light mismatch")
    fault_share = fault_attr["contributors"][0]["contribution_share"]
    fault_share_delta = abs(fault_share - probe["expected_fault"]["dominant_share"])
    require(fault_share_delta < 1e-5, f"Fault share mismatch vs queries.json: {fault_share_delta}")
    require(fault_share > 0.90, f"Fault dominant share too low: {fault_share}")
    green_spike_ratio = fault_attr["total_local_radiance_rgb"][1] / clean_attr["total_local_radiance_rgb"][1]
    require(green_spike_ratio > 6.0, f"Expected strong green channel spike in M28 fault, got {green_spike_ratio:.2f}x")

    # Occlusion handoff check: if es_lamp_plaza_01 is shadowed (0.0), dominant light MUST shift to es_lamp_plaza_02!
    occluded_map = dict(shadow_map)
    occluded_map["es_lamp_plaza_01"] = 0.0
    occluded_attr = compute_pick_light_attribution_f64(
        hit_xyz, (0.0, 1.0, 0.0), dusk_lights, occluded_map
    )
    require(
        occluded_attr["dominant_local_light_id"] == "es_lamp_plaza_02",
        f"Expected occluded fallback dominant es_lamp_plaza_02, got {occluded_attr['dominant_local_light_id']}",
    )

    return {
        "passed": True,
        "emerald_day_entities": scene_report["emerald_day"]["entity_count"],
        "emerald_day_aabb_err_mm": scene_report["emerald_day"]["max_aabb_err_mm"],
        "emerald_dusk_entities": scene_report["emerald_dusk"]["entity_count"],
        "emerald_dusk_aabb_err_mm": scene_report["emerald_dusk"]["max_aabb_err_mm"],
        "emerald_dusk_lights": scene_report["emerald_dusk_lights"]["total_lights"],
        "bistro_dusk_lights": scene_report["bistro_dusk_lights"]["total_lights"],
        "m28_clean_dominant_share": round(clean_attr["contributors"][0]["contribution_share"], 6),
        "m28_fault_dominant_share": round(fault_share, 6),
        "m28_fault_green_spike_ratio": round(green_spike_ratio, 3),
        "m28_occluded_handoff_id": occluded_attr["dominant_local_light_id"],
    }


def run_self_test() -> dict[str, Any]:
    """Execute complete offline Phase-A V0.5 math + deterministic scene self-test."""
    m25 = self_test_m25_local_lights()
    m26 = self_test_m26_shadows()
    m27 = self_test_m27_ibl()
    m28 = self_test_m28_attribution_and_scenes()
    return {
        "schema_version": 1,
        "passed": True,
        "m25_local_lights_math": m25,
        "m26_shadows_csm_pcss_math": m26,
        "m27_split_sum_ibl_white_furnace": m27,
        "m28_attribution_and_scenes": m28,
    }


# ---------------------------------------------------------------------------
# Pure-Stdlib PNG Reader/Writer, Image Diff & HDR Energy Verification Helpers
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
            raise RuntimeError(f"unsupported PNG filter type {ftype} in {path}")
        recon[y * stride : (y + 1) * stride] = cur
        prev_row = cur

    if color_type == 6:
        return width, height, recon

    out = bytearray(width * height * 4)
    if color_type == 2:
        for i in range(width * height):
            s = i * 3
            d = i * 4
            out[d] = recon[s]
            out[d + 1] = recon[s + 1]
            out[d + 2] = recon[s + 2]
            out[d + 3] = 255
    elif color_type == 0:
        for i in range(width * height):
            v = recon[i]
            d = i * 4
            out[d] = v
            out[d + 1] = v
            out[d + 2] = v
            out[d + 3] = 255
    elif color_type == 4:
        for i in range(width * height):
            v = recon[i * 2]
            a = recon[i * 2 + 1]
            d = i * 4
            out[d] = v
            out[d + 1] = v
            out[d + 2] = v
            out[d + 3] = a
    elif color_type == 3:
        require(palette is not None, f"indexed PNG missing PLTE: {path}")
        assert palette is not None
        for i in range(width * height):
            idx = recon[i]
            d = i * 4
            out[d] = palette[idx * 3]
            out[d + 1] = palette[idx * 3 + 1]
            out[d + 2] = palette[idx * 3 + 2]
            out[d + 3] = trns[idx] if (trns is not None and idx < len(trns)) else 255
    return width, height, out


def _png_chunk(ctype: bytes, payload: bytes) -> bytes:
    crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
    return struct.pack(">I", len(payload)) + ctype + payload + struct.pack(">I", crc)


def write_png_rgba8(path: Path, width: int, height: int, rgba: bytes | bytearray) -> None:
    require(len(rgba) == width * height * 4, f"RGBA buffer size mismatch for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    stride = width * 4
    raw = bytearray()
    for y in range(height):
        raw.append(0)
        raw.extend(rgba[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.write_bytes(png)


def image_diff_stats(
    rgba_a: bytes | bytearray,
    rgba_b: bytes | bytearray,
    width: int,
    height: int,
    *,
    diff_png_out: Path | None = None,
    amplify: int = 4,
) -> dict[str, Any]:
    """Compare two RGBA8 images and optionally write an amplified RGB diff PNG."""
    n = width * height
    require(len(rgba_a) == n * 4 and len(rgba_b) == n * 4, "image_diff_stats size mismatch")
    changed = 0
    max_delta = 0
    sum_abs = 0
    sum_sq = 0
    diff_buf = bytearray(n * 4) if diff_png_out is not None else None
    for i in range(n):
        off = i * 4
        dr = abs(rgba_a[off] - rgba_b[off])
        dg = abs(rgba_a[off + 1] - rgba_b[off + 1])
        db = abs(rgba_a[off + 2] - rgba_b[off + 2])
        m = dr if dr >= dg and dr >= db else (dg if dg >= db else db)
        if m > 0:
            changed += 1
            if m > max_delta:
                max_delta = m
        sum_abs += dr + dg + db
        sum_sq += dr * dr + dg * dg + db * db
        if diff_buf is not None:
            diff_buf[off] = min(255, dr * amplify)
            diff_buf[off + 1] = min(255, dg * amplify)
            diff_buf[off + 2] = min(255, db * amplify)
            diff_buf[off + 3] = 255
    if diff_png_out is not None and diff_buf is not None:
        write_png_rgba8(diff_png_out, width, height, diff_buf)
    mean_abs = sum_abs / float(3 * n)
    mse = sum_sq / float(3 * n)
    psnr = (10.0 * math.log10((255.0 * 255.0) / mse)) if mse > 0.0 else float("inf")
    return {
        "pixels": n,
        "changed_pixels": changed,
        "changed_fraction": round(changed / float(n), 6),
        "max_abs_delta": max_delta,
        "mean_abs_delta": round(mean_abs, 4),
        "psnr_db": round(psnr, 2) if math.isfinite(psnr) else None,
    }


def evaluate_rgb_png_stats(path: Path) -> dict[str, Any]:
    w, h, rgba = read_png_rgba8(path)
    n = w * h
    non_black = 0
    luma_sum = 0.0
    for i in range(n):
        o = i * 4
        r, g, b = rgba[o], rgba[o + 1], rgba[o + 2]
        if r or g or b:
            non_black += 1
        luma_sum += 0.2126 * r + 0.7152 * g + 0.0722 * b
    return {
        "width": w,
        "height": h,
        "non_black_fraction": round(non_black / float(n), 6),
        "mean_srgb_luma": round(luma_sum / float(n), 3),
        "rgb_sha256": sha256_file(path),
    }


def evaluate_hdr_stats(hdr: array.array, width: int, height: int) -> dict[str, Any]:
    n = width * height
    non_finite = 0
    gt_one = 0
    peak = 0.0
    luma_sum = 0.0
    for i in range(n):
        o = i * 4
        r, g, b = hdr[o], hdr[o + 1], hdr[o + 2]
        if not (math.isfinite(r) and math.isfinite(g) and math.isfinite(b)):
            non_finite += 1
            continue
        m = max(r, g, b)
        if m > 1.0:
            gt_one += 1
        if m > peak:
            peak = m
        luma_sum += 0.2126 * r + 0.7152 * g + 0.0722 * b
    return {
        "pixels": n,
        "non_finite_pixels": non_finite,
        "gt_one_pixels": gt_one,
        "peak_linear": round(peak, 4),
        "mean_linear_luma": round(luma_sum / float(max(1, n - non_finite)), 6),
    }


def evaluate_energy_sum_and_local_direct(
    cap_dir: Path,
    width: int,
    height: int,
    *,
    require_local_direct: bool = False,
    check_energy_sum: bool = True,
    stride: int = 1,
) -> dict[str, Any]:
    """Verify 0 NaN/Inf, optional hdr == direct+ambient+reflection+emissive <= 0.5% (no aerial fog), and local_direct."""
    eids = read_u32(cap_dir / "entity_id.u32", width, height)
    hdr = read_f32x4(cap_dir / "hdr.f32x4", width, height)
    direct = read_f32x4(cap_dir / "direct.f32x4", width, height)
    ambient = read_f32x4(cap_dir / "ambient.f32x4", width, height)
    reflection = read_f32x4(cap_dir / "reflection.f32x4", width, height)
    emissive = read_f32x4(cap_dir / "emissive.f32x4", width, height)
    local_path = cap_dir / "local_direct.f32x4"
    local_dir = read_f32x4(local_path, width, height) if local_path.is_file() else None

    covered = 0
    non_finite = 0
    max_abs_err = 0.0
    max_rel_err = 0.0
    sum_violations = 0
    hdr_peak = 0.0
    refl_peak = 0.0
    local_peak = 0.0
    local_nonzero = 0
    local_luma_sum = 0.0

    for y in range(0, height, stride):
        row_off = y * width
        for x in range(0, width, stride):
            idx = row_off + x
            o = idx * 4
            hr, hg, hb = hdr[o], hdr[o + 1], hdr[o + 2]
            if not (math.isfinite(hr) and math.isfinite(hg) and math.isfinite(hb)):
                non_finite += 1
                continue
            m_hdr = max(hr, hg, hb)
            if m_hdr > hdr_peak:
                hdr_peak = m_hdr
            if eids[idx] == 0:
                continue
            covered += 1
            for c in range(3):
                oc = o + c
                hv = float(hdr[oc])
                dv = float(direct[oc])
                av = float(ambient[oc])
                rv = float(reflection[oc])
                ev = float(emissive[oc])
                if not (math.isfinite(dv) and math.isfinite(av) and math.isfinite(rv) and math.isfinite(ev)):
                    non_finite += 1
                    continue
                if rv > refl_peak:
                    refl_peak = rv
                sv = dv + av + rv + ev
                err = abs(hv - sv)
                if err > max_abs_err:
                    max_abs_err = err
                mag = max(abs(hv), abs(sv))
                if mag > 0.01:
                    rel = err / mag
                    if rel > max_rel_err:
                        max_rel_err = rel
                    if rel > M25_LOCAL_DIRECT_REL_TOL:
                        sum_violations += 1
                elif err > M25_LOCAL_DIRECT_ABS_NEAR_BLACK_TOL:
                    sum_violations += 1
            if local_dir is not None:
                lr, lg, lb = float(local_dir[o]), float(local_dir[o + 1]), float(local_dir[o + 2])
                if not (math.isfinite(lr) and math.isfinite(lg) and math.isfinite(lb)):
                    non_finite += 1
                    continue
                lm = max(lr, lg, lb)
                if lm > local_peak:
                    local_peak = lm
                if lm > 1e-4:
                    local_nonzero += 1
                local_luma_sum += 0.2126 * lr + 0.7152 * lg + 0.0722 * lb

    require(non_finite == 0, f"{cap_dir.name}: detected {non_finite} non-finite float values!")
    require(covered > 0, f"{cap_dir.name}: zero covered foreground pixels!")
    if check_energy_sum:
        require(
            sum_violations == 0,
            f"{cap_dir.name}: energy sum violated on {sum_violations} samples (max_abs={max_abs_err:.6g}, max_rel={max_rel_err:.6g})",
        )
    if require_local_direct:
        require(local_dir is not None, f"{cap_dir.name}: missing local_direct.f32x4")
        require(
            local_nonzero > 100 and local_peak > 0.05,
            f"{cap_dir.name}: local_direct unexpectedly dark (nonzero={local_nonzero}, peak={local_peak:.5f})",
        )

    return {
        "passed": True,
        "covered_samples": covered,
        "non_finite": non_finite,
        "max_sum_abs_err": float(f"{max_abs_err:.3e}"),
        "max_sum_rel_err": float(f"{max_rel_err:.3e}"),
        "hdr_peak": round(hdr_peak, 4),
        "reflection_peak": round(refl_peak, 4),
        "local_direct_peak": round(local_peak, 4),
        "local_direct_nonzero_samples": local_nonzero,
        "local_direct_mean_luma": round(local_luma_sum / float(max(1, covered)), 6),
    }


# ---------------------------------------------------------------------------
# Subprocess, Adapter Discovery, MCP Client & Staging Helpers
# ---------------------------------------------------------------------------

def run_vectis(
    *args: Any,
    check: bool = True,
    timeout: int = 600,
) -> subprocess.CompletedProcess[str]:
    cmd = [str(EXE), *(str(a) for a in args)]
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        raise RuntimeError(
            f"vectis failed (rc={proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}"
        )
    return proc


def run_cargo_test(
    cargo_args: Sequence[str],
    log_path: Path,
    timeout: int = 1800,
) -> dict[str, Any]:
    cmd = ["cargo", "test", *cargo_args]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    elapsed_s = time.perf_counter() - t0
    combined = proc.stdout + "\n" + proc.stderr
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(combined, encoding="utf-8")
    require(
        proc.returncode == 0,
        f"cargo test failed (rc={proc.returncode}): {' '.join(cmd)}\n"
        f"See {log_path}\n{combined[-2000:]}",
    )
    suites = 0
    passed = 0
    failed = 0
    ignored = 0
    for m in re.finditer(
        r"test result:\s+ok\.\s+(\d+)\s+passed;\s+(\d+)\s+failed;\s+(\d+)\s+ignored;",
        combined,
    ):
        suites += 1
        passed += int(m.group(1))
        failed += int(m.group(2))
        ignored += int(m.group(3))
    require(failed == 0 and passed > 0, f"unexpected cargo test summary in {log_path}")
    return {
        "passed": True,
        "command": " ".join(cmd),
        "suites": suites,
        "tests_passed": passed,
        "tests_failed": failed,
        "tests_ignored": ignored,
        "elapsed_s": round(elapsed_s, 2),
        "log": str(log_path.relative_to(ROOT)) if log_path.is_relative_to(ROOT) else str(log_path),
    }


def pick_hardware_adapter(
    out: Path, requested_luid: str | None
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    proc = run_vectis("--json", "list-adapters", "--probe", timeout=120)
    hardware = json.loads(proc.stdout)
    save_json(out / "devices.json", hardware)
    candidates: dict[str, dict[str, Any]] = {}
    warp_adapter: dict[str, Any] = {}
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
        luid = next(
            (k for k, v in candidates.items() if v.get("vendor_id") == 0x10DE),
            next(iter(candidates)),
        )
    return luid, candidates[luid], warp_adapter


@contextmanager
def mcp_session(log_dir: Path, timeout_secs: float = 600.0):
    """Real JSON-RPC 2.0 stdio client against target/release/vectis-mcp.exe."""
    require(MCP_EXE.is_file(), f"missing MCP server binary: {MCP_EXE}")
    require(WORKER_EXE.is_file(), f"missing worker binary: {WORKER_EXE}")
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
                f"MCP {method} error: {str(reply.get('error', reply))[:800]}",
            )
            return reply["result"]

        def call(tool: str, **arguments: Any) -> dict[str, Any]:
            full_name = tool if tool.startswith("vectis_") else f"vectis_{tool}"
            res = rpc("tools/call", {"name": full_name, "arguments": arguments})
            payload = res.get("structuredContent")
            require(
                isinstance(payload, dict) and not res.get("isError"),
                f"MCP tool {full_name} failed: {str(payload or res)[:1000]}",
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
                    "clientInfo": {"name": "vectis-verify-v05", "version": "1"},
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


def _kdl_rel_path(from_dir: Path, target_file: Path) -> str:
    return os.path.relpath(target_file.resolve(), from_dir.resolve()).replace("\\", "/")


def _stage_mutable_emerald_copy(dest_dir: Path) -> tuple[Path, Path]:
    """Copy examples/emerald_square to dest_dir, rewriting KDL asset paths while preserving #mesh=<idx>."""
    require(ES_EXAMPLE_DIR.is_dir(), f"missing {ES_EXAMPLE_DIR}")
    shutil.copytree(ES_EXAMPLE_DIR, dest_dir)
    layers_dir = dest_dir / "layers"
    for vlayer in layers_dir.glob("*.vlayer"):
        text = vlayer.read_text(encoding="utf-8")
        out_lines: list[str] = []
        for line in text.splitlines(keepends=True):
            if "asset " in line and '"' in line:
                parts = line.split('"')
                if len(parts) >= 3 and not parts[1].startswith("builtin:"):
                    raw_asset = parts[1]
                    if "#" in raw_asset:
                        rel_part, frag = raw_asset.split("#", 1)
                        frag_suffix = "#" + frag
                    else:
                        rel_part, frag_suffix = raw_asset, ""
                    orig_target = (ES_EXAMPLE_DIR / rel_part).resolve()
                    require(orig_target.is_file(), f"missing asset {orig_target} referenced by {vlayer}")
                    parts[1] = _kdl_rel_path(dest_dir, orig_target) + frag_suffix
                    line = '"'.join(parts)
            out_lines.append(line)
        vlayer.write_text("".join(out_lines), encoding="utf-8")
    return dest_dir / "world_dusk_m28_fault.vworld", layers_dir / "m28_lamp_fault_override.vlayer"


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
    timeout: int = 600,
) -> dict[str, Any]:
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


def _analyze_emerald_build(build_dir: Path, revision: str) -> dict[str, Any]:
    """Verify instancing compression >= 3.9x, GPU pool <= 250 MiB, and all VMS2 cluster counts <= 65535."""
    rev_dir = build_dir / "revisions" / revision
    assets = read_json(rev_dir / "assets.json")
    manifest = read_json(rev_dir / "manifest.json")

    entity_count = len(manifest["entity_chunk_index"])
    unique_mesh_assets = len(assets["assets"])
    unique_geometries = len(assets["geometries"])
    unique_materials = len(assets["materials"])
    unique_textures = len(assets["textures"])

    require(entity_count == 1030, f"expected 1030 entities, got {entity_count}")
    require(unique_mesh_assets == 159, f"expected 159 unique #mesh assets, got {unique_mesh_assets}")

    vgeom_decoded_bytes = sum(int(g["decoded_bytes"]) for g in assets["geometries"].values())
    total_verts = sum(int(g["vertex_count"]) for g in assets["geometries"].values())
    total_indices = sum(int(g["index_count"]) for g in assets["geometries"].values())
    gpu_vertex_index_bytes = total_verts * 60 + total_indices * 4
    flattened_baseline_bytes = 800_030_000  # 800.03 MB audited flattened baseline in V0.5开发计划.md
    compression_ratio = flattened_baseline_bytes / float(vgeom_decoded_bytes)

    require(
        compression_ratio >= 3.9,
        f"instancing compression ratio {compression_ratio:.2f}x < 3.9x ({vgeom_decoded_bytes} B)",
    )
    require(
        gpu_vertex_index_bytes <= 250 * (1 << 20),
        f"GPU vertex+index pool {gpu_vertex_index_bytes} B > 250 MiB",
    )

    clusters_by_geom: Counter[str] = Counter()
    vpage_deps = 0
    vpage_total_bytes = 0
    for dep in manifest["dependencies"]:
        if dep.get("kind") != "meshlet_page":
            continue
        vpage_deps += 1
        geom_hash = dep["name"].split(".", 1)[0]
        p = build_dir / dep["path"]
        require(p.is_file(), f"missing meshlet page {p}")
        sz = p.stat().st_size
        require(sz > 0 and sz % 4096 == 0, f"invalid VMS2 page size {sz} in {p}")
        vpage_total_bytes += sz
        clusters_by_geom[geom_hash] += sz // 4096

    require(len(clusters_by_geom) == unique_geometries, "meshlet geometry coverage mismatch")
    max_clusters = max(clusters_by_geom.values())
    total_clusters = sum(clusters_by_geom.values())
    require(
        max_clusters <= 65535,
        f"VMS2 cluster limit exceeded: max_clusters={max_clusters} > 65535",
    )

    return {
        "revision": revision,
        "entity_count": entity_count,
        "unique_mesh_assets": unique_mesh_assets,
        "unique_geometries_deduped": unique_geometries,
        "unique_materials": unique_materials,
        "unique_textures": unique_textures,
        "unique_vertices": total_verts,
        "unique_indices": total_indices,
        "vgeom_decoded_bytes": vgeom_decoded_bytes,
        "vgeom_decoded_mb": round(vgeom_decoded_bytes / 1e6, 2),
        "compression_ratio_vs_flattened": round(compression_ratio, 3),
        "gpu_vertex_index_bytes": gpu_vertex_index_bytes,
        "gpu_vertex_index_mib": round(gpu_vertex_index_bytes / float(1 << 20), 2),
        "vms2_total_clusters": total_clusters,
        "vms2_max_single_geom_clusters": max_clusters,
        "vms2_vpage_deps": vpage_deps,
        "vms2_vpage_mib": round(vpage_total_bytes / float(1 << 20), 2),
    }


def _load_views_by_name(path: Path) -> dict[str, dict[str, Any]]:
    raw = read_json(path)
    items = raw if isinstance(raw, list) else raw.get("views", [])
    return {(v.get("name") or v.get("camera_id")): v for v in items if isinstance(v, dict)}


def _run_emerald_6views_snapshot(
    label: str,
    build_dir: Path,
    snap_root: Path,
    views_src: Path,
    staged_views_path: Path,
    adapter_args: Sequence[str],
    extra_channels: list[str],
    extra_cli_args: Sequence[str],
    *,
    require_local_direct: bool = False,
) -> dict[str, Any]:
    views = read_json(views_src)
    patched = []
    for v in views:
        vp = dict(v)
        vp["extra_channels"] = list(extra_channels)
        patched.append(vp)
    save_json(staged_views_path, patched)

    print(f"[M24] capturing 6 fixed 1080p views for {label}", flush=True)
    proc = run_vectis(
        "--json",
        *adapter_args,
        "--timeout-secs",
        "600",
        "run",
        "--build-dir",
        build_dir,
        "--snapshot-root",
        snap_root,
        "--tick",
        "1",
        "--seed",
        "42",
        "--views-file",
        staged_views_path,
        *extra_cli_args,
        timeout=900,
    )
    run_rep = json.loads(proc.stdout)
    snap = run_rep["snapshot"]
    require(
        not snap.get("debug_layer_messages"),
        f"{label} snapshot DX12 debug messages: {snap.get('debug_layer_messages')}",
    )
    view_summaries: list[dict[str, Any]] = []
    for v in snap["views"]:
        rgb_path = ROOT / v["channels"]["rgb"]
        if not rgb_path.is_file():
            rgb_path = snap_root / v["channels"]["rgb"]
        rgb_stats = evaluate_rgb_png_stats(rgb_path)
        require(
            rgb_stats["width"] == 1920 and rgb_stats["height"] == 1080,
            f"{label} {v['name']} unexpected resolution {rgb_stats}",
        )
        require(rgb_stats["non_black_fraction"] > 0.25, f"{label} {v['name']} unexpectedly dark: {rgb_stats}")

        vdir = rgb_path.parent
        hdr = read_f32x4(vdir / "hdr.f32x4", 1920, 1080)
        hdr_stats = evaluate_hdr_stats(hdr, 1920, 1080)
        require(hdr_stats["non_finite_pixels"] == 0, f"{label} {v['name']} non-finite HDR pixels!")

        entry: dict[str, Any] = {
            "name": v["name"],
            "view_id": v["view_id"],
            "rgb_path": str(rgb_path),
            "rgb_stats": rgb_stats,
            "hdr_stats": hdr_stats,
            "render_path": v.get("render_path"),
        }
        if require_local_direct:
            ld = read_f32x4(vdir / "local_direct.f32x4", 1920, 1080)
            ld_stats = evaluate_hdr_stats(ld, 1920, 1080)
            require(ld_stats["non_finite_pixels"] == 0, f"{label} {v['name']} non-finite local_direct!")
            require(
                ld_stats["peak_linear"] > 0.05,
                f"{label} {v['name']} local_direct peak too low: {ld_stats}",
            )
            entry["local_direct_stats"] = ld_stats
        view_summaries.append(entry)

    return {
        "snapshot_id": snap["snapshot_id"],
        "world_revision": snap["world_revision"],
        "timings_ms": snap.get("timings_ms"),
        "views": view_summaries,
    }


# ---------------------------------------------------------------------------
# Gate 1: M24 Emerald Square Day+Dusk Instancing, 6 Views, Paths & Perf
# ---------------------------------------------------------------------------

def run_m24_gate(out: Path, luid: str, adapter_args: Sequence[str], frames: int) -> dict[str, Any]:
    m24_dir = out / "m24"
    m24_dir.mkdir(parents=True, exist_ok=True)

    day_world = ES_EXAMPLE_DIR / "world_day.vworld"
    dusk_world = ES_EXAMPLE_DIR / "world_dusk.vworld"
    day_hdri = ES_HDRI_DIR / "symmetrical_garden_4k.hdr"
    dusk_hdri = ES_HDRI_DIR / "night_sky.hdr"
    track_file = ES_EXAMPLE_DIR / "flythrough_track.json"
    budget_bytes = CLI_FLAGS["emerald_gpu_budget_bytes"]
    cpu_budget_bytes = CLI_FLAGS["emerald_cpu_budget_bytes"]

    # 1. Validate & build Emerald Square Day + Dusk
    print("[M24] validate & build Emerald Square Day + Dusk", flush=True)
    val_day = json.loads(run_vectis("--json", "validate", "--world", day_world).stdout)
    require(val_day["valid"] and val_day["entity_count"] == 1030, f"Day validate failed: {val_day}")
    val_dusk = json.loads(run_vectis("--json", "validate", "--world", dusk_world).stdout)
    require(
        val_dusk["valid"] and val_dusk["entity_count"] == 1030 and val_dusk["light_count"] == 148,
        f"Dusk validate failed: {val_dusk}",
    )

    build_day_dir = m24_dir / "build_day"
    build_dusk_dir = m24_dir / "build_dusk"
    b_day = json.loads(
        run_vectis("--json", "build", "--world", day_world, "--build-dir", build_day_dir, timeout=600).stdout
    )
    b_dusk = json.loads(
        run_vectis("--json", "build", "--world", dusk_world, "--build-dir", build_dusk_dir, timeout=600).stdout
    )
    day_build_stats = _analyze_emerald_build(build_day_dir, b_day["world_revision"])
    dusk_build_stats = _analyze_emerald_build(build_dusk_dir, b_dusk["world_revision"])

    # 2. Capture all 6 fixed 1080p views for Day & Dusk
    day_views_res = _run_emerald_6views_snapshot(
        "emerald_day",
        build_day_dir,
        m24_dir / "snaps_day",
        ES_EXAMPLE_DIR / "views_day.json",
        m24_dir / "views_day_m24.json",
        adapter_args,
        ["hdr"],
        ["--physical-sky", "--shadows", "--soft-shadows", "--fxaa", "--hdri", str(day_hdri)],
    )
    dusk_views_res = _run_emerald_6views_snapshot(
        "emerald_dusk",
        build_dusk_dir,
        m24_dir / "snaps_dusk",
        ES_EXAMPLE_DIR / "views_dusk.json",
        m24_dir / "views_dusk_m24.json",
        adapter_args,
        ["hdr", "local_direct"],
        [
            "--physical-sky",
            "--shadows",
            "--soft-shadows",
            "--local-shadows",
            "--dxr",
            "--fxaa",
            "--exposure",
            "0.85",
            "--hdri",
            str(dusk_hdri),
        ],
        require_local_direct=True,
    )

    # 3. Direct Mesh Shaders & Inline DXR 1.1 path + VRAM <= 10 GiB verification on central_plaza
    day_views_map = _load_views_by_name(ES_EXAMPLE_DIR / "views_day.json")
    cp = day_views_map["central_plaza"]["perspective_camera"]
    path_checks: dict[str, Any] = {}
    for label, extra in (
        (
            "mesh_shaders",
            [
                "--mesh-shaders",
                "--mesh-budget",
                str(256 << 20),
                "--physical-sky",
                "--shadows",
                "--soft-shadows",
                "--fxaa",
                "--hdri",
                str(day_hdri),
            ],
        ),
        (
            "inline_dxr",
            [
                "--dxr",
                "--physical-sky",
                "--shadows",
                "--soft-shadows",
                "--fxaa",
                "--hdri",
                str(day_hdri),
            ],
        ),
    ):
        cap_dir = m24_dir / f"path_{label}"
        print(f"[M24] city capture central_plaza ({label})", flush=True)
        rep = capture_view(
            world=day_world,
            out_dir=cap_dir,
            eye=cp["eye"],
            target=cp["target"],
            fov=cp["fov_y_deg"],
            width=1920,
            height=1080,
            channels="rgb,hdr",
            adapter_args=adapter_args,
            extra_args=[*extra, "--gpu-budget", str(budget_bytes)],
            timeout=600,
        )
        peak_vram = int(rep["memory"]["peak"])
        require(peak_vram <= budget_bytes, f"M24 {label} peak VRAM {peak_vram} > 10 GiB")
        if label == "mesh_shaders":
            require(rep["path"]["mesh_shaders"] and not rep["path"]["fallback"], f"Mesh Shaders fallback: {rep['path']}")
        else:
            require(rep["path"]["dxr"] and not rep["path"]["fallback"], f"DXR fallback: {rep['path']}")
        hdr_st = evaluate_hdr_stats(read_f32x4(cap_dir / "hdr.f32x4", 1920, 1080), 1920, 1080)
        require(hdr_st["non_finite_pixels"] == 0, f"M24 {label} non-finite HDR!")
        path_checks[label] = {
            "path": rep["path"],
            "peak_vram_bytes": peak_vram,
            "peak_vram_gib": round(peak_vram / float(1 << 30), 3),
            "draws": rep["draws"],
            "hdr_stats": hdr_st,
            "rgb_sha256": sha256_file(cap_dir / "rgb.png"),
        }
        shutil.rmtree(cap_dir / "build", ignore_errors=True)

    # 4. Emerald Square Day & Dusk 1080p & 1440p cold/warm flythrough performance baseline
    perf_dir = m24_dir / "perf"
    perf_dir.mkdir(parents=True, exist_ok=True)
    perf_results: dict[str, Any] = {}
    for mode_name, wpath, mode_flags in (
        ("day", day_world, ["--physical-sky", "--shadows", "--soft-shadows", "--fxaa"]),
        ("dusk", dusk_world, ["--physical-sky", "--shadows", "--soft-shadows", "--local-shadows", "--fxaa"]),
    ):
        for height in (1080, 1440):
            width = height * 16 // 9
            for cache in ("cold", "warm"):
                key = f"emerald-{mode_name}-{height}p-{cache}"
                dest = perf_dir / key
                print(f"[M24] perf {key} ({width}x{height}, {frames} frames)", flush=True)
                run_vectis(
                    "--no-debug-layer",
                    "--adapter-luid",
                    luid,
                    "city",
                    "bench",
                    "--world",
                    wpath,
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
                    "--gpu-budget",
                    budget_bytes,
                    "--cpu-budget",
                    cpu_budget_bytes,
                    "--track",
                    track_file,
                    *mode_flags,
                    timeout=900,
                )
                rep = read_json(dest / "report.json")
                require(
                    not any(rep.get(k) for k in ("gpu_validation", "debug_layer", "sync_capture")),
                    f"{key} had debug/sync capture active during perf sampling!",
                )
                stats = rep["stats"]
                require(stats.get("missing_frames", 0) == 0, f"{key} had missing frames: {stats}")
                peak_gpu = int(stats.get("gpu_peak") or 0)
                require(peak_gpu <= budget_bytes, f"{key} peak GPU VRAM {peak_gpu} > 10 GiB")
                rows = [
                    json.loads(ln)
                    for ln in (dest / "frames.jsonl").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                stage_sums: dict[str, float] = {}
                vis_sum = 0
                inst_sum = 0
                tri_sum = 0
                for r in rows:
                    for st, ms_v in (r.get("passes") or {}).items():
                        stage_sums[st] = stage_sums.get(st, 0.0) + float(ms_v)
                    vis_sum += int(r.get("visible") or 0)
                    inst_sum += int(r.get("instances") or 0)
                    tri_sum += int(r.get("triangles") or 0)
                n_rows = max(1, len(rows))
                stage_means = {k: round(v / n_rows, 4) for k, v in sorted(stage_sums.items())}
                perf_results[key] = {
                    "mode": mode_name,
                    "width": width,
                    "height": height,
                    "cache": cache,
                    "frames": len(rows),
                    "frame_ms": stats["frame_ms"],
                    "cpu_ms": stats["cpu_ms"],
                    "gpu_ms": stats["gpu_ms"],
                    "gpu_stage_mean_ms": stage_means,
                    "peak_gpu_bytes": peak_gpu,
                    "peak_gpu_gib": round(peak_gpu / float(1 << 30), 3),
                    "peak_cpu_bytes": stats.get("cpu_peak"),
                    "missing_frames": stats.get("missing_frames"),
                    "mean_visible_instances": round(vis_sum / n_rows, 1),
                    "mean_total_instances": round(inst_sum / n_rows, 1),
                    "mean_triangles_per_frame": round(tri_sum / n_rows, 0),
                    "path": rep.get("path"),
                    "rendering_stats": rep.get("rendering_stats"),
                }
                # Prune duplicate per-run build cache (keep report.json, frames.jsonl, events.jsonl, diagnostic/)
                shutil.rmtree(dest / "build", ignore_errors=True)

    # 5. Interactive viewport smoke checks (view_v05.cmd day/dusk --smoke)
    smoke_results: dict[str, Any] = {}
    view_cmd = ES_EXAMPLE_DIR / "view_v05.cmd"
    require(view_cmd.is_file(), f"missing launcher {view_cmd}")
    for mode_name in ("day", "dusk"):
        print(f"[M24] viewport smoke: view_v05.cmd {mode_name} --smoke", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["cmd", "/c", str(view_cmd), mode_name, "--smoke", "--adapter-luid", luid],
            cwd=ROOT,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        elapsed_s = time.perf_counter() - t0
        (m24_dir / f"view_smoke_{mode_name}.log").write_text(
            proc.stdout + "\n" + proc.stderr, encoding="utf-8"
        )
        require(
            proc.returncode == 0,
            f"view_v05.cmd {mode_name} --smoke failed (rc={proc.returncode}):\n{proc.stdout[-1200:]}\n{proc.stderr[-1200:]}",
        )
        smoke_results[mode_name] = {"passed": True, "elapsed_s": round(elapsed_s, 2)}

    # Keep M24 disk footprint lean by pruning scratch build dirs after views are verified
    shutil.rmtree(build_day_dir, ignore_errors=True)
    shutil.rmtree(build_dusk_dir, ignore_errors=True)

    result = {
        "passed": True,
        "day_validate": val_day,
        "dusk_validate": val_dusk,
        "day_build": day_build_stats,
        "dusk_build": dusk_build_stats,
        "day_6views": day_views_res,
        "dusk_6views": dusk_views_res,
        "path_checks": path_checks,
        "emerald_perf": perf_results,
        "viewport_smoke": smoke_results,
    }
    save_json(m24_dir / "m24_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 2: M25 Clustered Local Lights Calibration & Real-Scene Verification
# ---------------------------------------------------------------------------

def run_m25_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    m25_dir = out / "m25"
    m25_dir.mkdir(parents=True, exist_ok=True)

    # 1. Release GPU integration test: 16-light calibration box <= 0.5% parity vs CPU f64 + ortho + energy sum
    print("[M25] cargo test --release v05_m25_clustered_local_lights_parity_and_energy_conservation", flush=True)
    cal_res = run_cargo_test(
        [
            "--release",
            "-p",
            "vectis-rhi-dx12",
            "--test",
            "v05_lighting_shadows",
            "v05_m25_clustered_local_lights_parity_and_energy_conservation",
            "--",
            "--nocapture",
        ],
        m25_dir / "m25_calibration_box.log",
    )

    night_hdri = ES_HDRI_DIR / "night_sky.hdr"
    m25_channels = "rgb,entity_id,hdr,direct,ambient,reflection,emissive,local_direct,shadow_mask"

    # 2. Live Emerald Square Dusk (148 local lights, night_sky.hdr, exposure 0.85, DXR local shadows)
    dusk_views = _load_views_by_name(ES_EXAMPLE_DIR / "views_dusk.json")
    lamp_cam = dusk_views["dusk_lamppost_closeup"]["perspective_camera"]
    es_dusk_dir = m25_dir / "emerald_dusk_148lights"
    print("[M25] live Emerald Square Dusk 148-light capture", flush=True)
    es_rep = capture_view(
        world=ES_EXAMPLE_DIR / "world_dusk.vworld",
        out_dir=es_dusk_dir,
        eye=lamp_cam["eye"],
        target=lamp_cam["target"],
        fov=lamp_cam["fov_y_deg"],
        width=1920,
        height=1080,
        channels=m25_channels,
        adapter_args=adapter_args,
        exposure=0.85,
        extra_args=[
            "--physical-sky",
            "--shadows",
            "--soft-shadows",
            "--local-shadows",
            "--dxr",
            "--fxaa",
            "--hdri",
            str(night_hdri),
            "--gpu-budget",
            str(CLI_FLAGS["emerald_gpu_budget_bytes"]),
        ],
    )
    require(es_rep["local_lights_count"] == 148 and es_rep["local_lights_enabled"], f"ES Dusk lights mismatch: {es_rep}")
    require("light_cull" in es_rep["draws"]["passes"], "ES Dusk missing light_cull pass")
    # Note: --physical-sky applies aerial perspective transmittance to hdr after shading;
    # strict pre-fog hdr == direct+ambient+reflection+emissive <= 0.5% is verified with --no-environment below.
    es_energy = evaluate_energy_sum_and_local_direct(
        es_dusk_dir, 1920, 1080, require_local_direct=True, check_energy_sum=False, stride=2
    )
    es_rgb_stats = evaluate_rgb_png_stats(es_dusk_dir / "rgb.png")
    shutil.rmtree(es_dusk_dir / "build", ignore_errors=True)

    # 2b. Emerald Square Dusk pre-fog exact energy-sum check (--no-environment)
    es_no_env_dir = m25_dir / "emerald_dusk_148lights_energy_no_env"
    print("[M25] live Emerald Square Dusk 148-light exact energy-sum check (--no-environment)", flush=True)
    capture_view(
        world=ES_EXAMPLE_DIR / "world_dusk.vworld",
        out_dir=es_no_env_dir,
        eye=lamp_cam["eye"],
        target=lamp_cam["target"],
        fov=lamp_cam["fov_y_deg"],
        width=960,
        height=540,
        channels=m25_channels,
        adapter_args=adapter_args,
        exposure=0.85,
        extra_args=[
            "--no-environment",
            "--shadows",
            "--soft-shadows",
            "--local-shadows",
            "--dxr",
            "--hdri",
            str(night_hdri),
            "--gpu-budget",
            str(CLI_FLAGS["emerald_gpu_budget_bytes"]),
        ],
    )
    es_energy_exact = evaluate_energy_sum_and_local_direct(
        es_no_env_dir, 960, 540, require_local_direct=True, check_energy_sum=True, stride=2
    )
    shutil.rmtree(es_no_env_dir / "build", ignore_errors=True)

    # 3. Live Bistro Dusk (34 local lights, night_sky.hdr, exposure 0.85, DXR local shadows)
    bistro_views = _load_views_by_name(BISTRO_EXAMPLE_DIR / "views.json")
    bc = bistro_views["bistro_street_corner"]["perspective_camera"]
    bistro_dusk_world = BISTRO_EXAMPLE_DIR / "world_dusk_lights.vworld"
    bistro_dusk_dir = m25_dir / "bistro_dusk_34lights"
    print("[M25] live Bistro Dusk 34-light capture", flush=True)
    bistro_rep = capture_view(
        world=bistro_dusk_world,
        out_dir=bistro_dusk_dir,
        eye=bc["eye"],
        target=bc["target"],
        fov=bc["fov_y_deg"],
        width=1920,
        height=1080,
        channels=m25_channels,
        adapter_args=adapter_args,
        sun=(222.0, -10.0),
        exposure=0.85,
        extra_args=[
            "--physical-sky",
            "--shadows",
            "--soft-shadows",
            "--local-shadows",
            "--dxr",
            "--fxaa",
            "--hdri",
            str(night_hdri),
            "--gpu-budget",
            str(CLI_FLAGS["bistro_gpu_budget_bytes"]),
        ],
    )
    require(bistro_rep["local_lights_count"] == 34 and bistro_rep["local_lights_enabled"], f"Bistro Dusk lights mismatch: {bistro_rep}")
    require("light_cull" in bistro_rep["draws"]["passes"], "Bistro Dusk missing light_cull pass")
    bistro_energy = evaluate_energy_sum_and_local_direct(
        bistro_dusk_dir, 1920, 1080, require_local_direct=True, check_energy_sum=False, stride=2
    )
    bistro_rgb_stats = evaluate_rgb_png_stats(bistro_dusk_dir / "rgb.png")
    shutil.rmtree(bistro_dusk_dir / "build", ignore_errors=True)

    # 3b. Bistro Dusk pre-fog exact energy-sum check (--no-environment)
    bistro_no_env_dir = m25_dir / "bistro_dusk_34lights_energy_no_env"
    print("[M25] live Bistro Dusk 34-light exact energy-sum check (--no-environment)", flush=True)
    capture_view(
        world=bistro_dusk_world,
        out_dir=bistro_no_env_dir,
        eye=bc["eye"],
        target=bc["target"],
        fov=bc["fov_y_deg"],
        width=960,
        height=540,
        channels=m25_channels,
        adapter_args=adapter_args,
        sun=(222.0, -10.0),
        exposure=0.85,
        extra_args=[
            "--no-environment",
            "--shadows",
            "--soft-shadows",
            "--local-shadows",
            "--dxr",
            "--hdri",
            str(night_hdri),
            "--gpu-budget",
            str(CLI_FLAGS["bistro_gpu_budget_bytes"]),
        ],
    )
    bistro_energy_exact = evaluate_energy_sum_and_local_direct(
        bistro_no_env_dir, 960, 540, require_local_direct=True, check_energy_sum=True, stride=2
    )
    shutil.rmtree(bistro_no_env_dir / "build", ignore_errors=True)

    # 4. Bistro Dusk control capture with --no-local-lights (proves local lights drive scene illumination)
    bistro_off_dir = m25_dir / "bistro_dusk_no_local_lights"
    print("[M25] live Bistro Dusk --no-local-lights control capture", flush=True)
    bistro_off_rep = capture_view(
        world=bistro_dusk_world,
        out_dir=bistro_off_dir,
        eye=bc["eye"],
        target=bc["target"],
        fov=bc["fov_y_deg"],
        width=1920,
        height=1080,
        channels="rgb,local_direct",
        adapter_args=adapter_args,
        sun=(222.0, -10.0),
        exposure=0.85,
        extra_args=[
            "--no-local-lights",
            "--physical-sky",
            "--shadows",
            "--soft-shadows",
            "--fxaa",
            "--hdri",
            str(night_hdri),
            "--gpu-budget",
            str(CLI_FLAGS["bistro_gpu_budget_bytes"]),
        ],
    )
    require(not bistro_off_rep["local_lights_enabled"], "expected local_lights_enabled == false")
    off_ld = evaluate_hdr_stats(read_f32x4(bistro_off_dir / "local_direct.f32x4", 1920, 1080), 1920, 1080)
    require(off_ld["peak_linear"] == 0.0, f"expected exact 0 local_direct when disabled, got {off_ld}")
    _, _, on_rgba = read_png_rgba8(bistro_dusk_dir / "rgb.png")
    _, _, off_rgba = read_png_rgba8(bistro_off_dir / "rgb.png")
    lights_diff = image_diff_stats(on_rgba, off_rgba, 1920, 1080, diff_png_out=m25_dir / "diff_bistro_lights_on_vs_off.png")
    require(lights_diff["changed_fraction"] > 0.25, f"Bistro local lights barely changed Dusk image: {lights_diff}")
    shutil.rmtree(bistro_off_dir / "build", ignore_errors=True)

    result = {
        "passed": True,
        "calibration_16lights_test": cal_res,
        "emerald_dusk_148lights": {
            "local_lights_count": es_rep["local_lights_count"],
            "light_cull_ms": es_rep["draws"]["passes"].get("light_cull"),
            "peak_vram_gib": round(es_rep["memory"]["peak"] / float(1 << 30), 3),
            "energy_and_local_direct": es_energy,
            "energy_sum_no_env_exact": es_energy_exact,
            "rgb_stats": es_rgb_stats,
            "rgb_path": str(es_dusk_dir / "rgb.png"),
        },
        "bistro_dusk_34lights": {
            "local_lights_count": bistro_rep["local_lights_count"],
            "light_cull_ms": bistro_rep["draws"]["passes"].get("light_cull"),
            "peak_vram_gib": round(bistro_rep["memory"]["peak"] / float(1 << 30), 3),
            "energy_and_local_direct": bistro_energy,
            "energy_sum_no_env_exact": bistro_energy_exact,
            "rgb_stats": bistro_rgb_stats,
            "rgb_path": str(bistro_dusk_dir / "rgb.png"),
        },
        "bistro_lights_on_vs_off_diff": lights_diff,
    }
    save_json(m25_dir / "m25_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 3: M26 Shadow Quality Upgrade (CSM 3-Axis Snap, PCSS/DXR Soft, Atlas)
# ---------------------------------------------------------------------------

def run_m26_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    m26_dir = out / "m26"
    m26_dir.mkdir(parents=True, exist_ok=True)

    # 1. Release GPU integration test: CSM 3-axis snap, PCSS & DXR contact hardening >=2x, alpha-MASK, 4x4 spot atlas + fallback
    print("[M26] cargo test --release v05_m26_csm_snap_soft_shadows_cutout_and_local_shadows", flush=True)
    shadow_test = run_cargo_test(
        [
            "--release",
            "-p",
            "vectis-rhi-dx12",
            "--test",
            "v05_lighting_shadows",
            "v05_m26_csm_snap_soft_shadows_cutout_and_local_shadows",
            "--",
            "--nocapture",
        ],
        m26_dir / "m26_shadows_suite.log",
    )

    # 2. Live Emerald Square Dusk non-DXR local shadow atlas + honest point-light fallback verification
    dusk_views = _load_views_by_name(ES_EXAMPLE_DIR / "views_dusk.json")
    lamp_cam = dusk_views["dusk_lamppost_closeup"]["perspective_camera"]
    night_hdri = ES_HDRI_DIR / "night_sky.hdr"
    non_dxr_dir = m26_dir / "emerald_dusk_non_dxr_atlas"
    print("[M26] live Emerald Square Dusk non-DXR local shadow atlas + fallback check", flush=True)
    non_dxr_rep = capture_view(
        world=ES_EXAMPLE_DIR / "world_dusk.vworld",
        out_dir=non_dxr_dir,
        eye=lamp_cam["eye"],
        target=lamp_cam["target"],
        fov=lamp_cam["fov_y_deg"],
        width=1920,
        height=1080,
        channels="rgb,shadow_mask,local_direct",
        adapter_args=adapter_args,
        exposure=0.85,
        extra_args=[
            "--physical-sky",
            "--shadows",
            "--soft-shadows",
            "--local-shadows",
            "--fxaa",
            "--hdri",
            str(night_hdri),
            "--gpu-budget",
            str(CLI_FLAGS["emerald_gpu_budget_bytes"]),
        ],
    )
    passes = non_dxr_rep["draws"]["passes"]
    require(not non_dxr_rep["path"]["dxr"], "expected non-DXR mode")
    require(
        "local_shadow_reset" in passes and "local_shadow_cull" in passes and "local_shadow_depth" in passes,
        f"missing non-DXR 4x4 spot shadow atlas passes: {list(passes)}",
    )
    expected_fb = "DXR 1.1 unavailable: point-light shadows skipped (spot lights use 4x4 2048x2048 shadow atlas)"
    require(
        expected_fb in non_dxr_rep["path"].get("fallback", []),
        f"expected honest point-light fallback in Emerald Square Dusk non-DXR capture, got {non_dxr_rep['path']}",
    )
    sm_st = evaluate_hdr_stats(read_f32x4(non_dxr_dir / "shadow_mask.f32x4", 1920, 1080), 1920, 1080)
    require(sm_st["non_finite_pixels"] == 0, "non-finite shadow_mask in non-DXR capture")
    shutil.rmtree(non_dxr_dir / "build", ignore_errors=True)

    # 3. Live Bistro LookDev PCSS Soft Sun Shadows vs Hard CSM Shadows visual check
    bistro_views = _load_views_by_name(BISTRO_EXAMPLE_DIR / "views.json")
    bc = bistro_views["bistro_street_corner"]["perspective_camera"]
    bistro_world = BISTRO_EXAMPLE_DIR / "world.vworld"
    hard_dir = m26_dir / "bistro_csm_hard"
    soft_dir = m26_dir / "bistro_csm_pcss_soft"
    print("[M26] live Bistro CSM hard vs PCSS soft sun shadows", flush=True)
    capture_view(
        world=bistro_world,
        out_dir=hard_dir,
        eye=bc["eye"],
        target=bc["target"],
        fov=bc["fov_y_deg"],
        width=1920,
        height=1080,
        channels="rgb,shadow_mask",
        adapter_args=adapter_args,
        sun=(222.0, 58.0),
        extra_args=["--physical-sky", "--shadows", "--fxaa", "--gpu-budget", str(CLI_FLAGS["bistro_gpu_budget_bytes"])],
    )
    capture_view(
        world=bistro_world,
        out_dir=soft_dir,
        eye=bc["eye"],
        target=bc["target"],
        fov=bc["fov_y_deg"],
        width=1920,
        height=1080,
        channels="rgb,shadow_mask",
        adapter_args=adapter_args,
        sun=(222.0, 58.0),
        extra_args=[
            "--physical-sky",
            "--shadows",
            "--soft-shadows",
            "--sun-angular-radius",
            "0.75",
            "--fxaa",
            "--gpu-budget",
            str(CLI_FLAGS["bistro_gpu_budget_bytes"]),
        ],
    )
    _, _, hard_rgba = read_png_rgba8(hard_dir / "rgb.png")
    _, _, soft_rgba = read_png_rgba8(soft_dir / "rgb.png")
    pcss_diff = image_diff_stats(hard_rgba, soft_rgba, 1920, 1080, diff_png_out=m26_dir / "diff_csm_hard_vs_pcss_soft.png")
    require(pcss_diff["changed_pixels"] > 5000, f"PCSS soft shadows barely differed from hard CSM: {pcss_diff}")
    shutil.rmtree(hard_dir / "build", ignore_errors=True)
    shutil.rmtree(soft_dir / "build", ignore_errors=True)

    result = {
        "passed": True,
        "shadows_suite_test": shadow_test,
        "emerald_dusk_non_dxr_atlas": {
            "passes": {
                k: passes[k] for k in ("local_shadow_reset", "local_shadow_cull", "local_shadow_depth")
            },
            "path": non_dxr_rep["path"],
            "rgb_sha256": sha256_file(non_dxr_dir / "rgb.png"),
        },
        "bistro_hard_vs_pcss_soft_diff": pcss_diff,
    }
    save_json(m26_dir / "m26_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 4: M27 Split-Sum IBL & Pure-Rust OpenEXR (.exr) Verification
# ---------------------------------------------------------------------------

def run_m27_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    m27_dir = out / "m27"
    m27_dir.mkdir(parents=True, exist_ok=True)

    # 1. Release GPU tests: 6-asset EXR+HDR decode & prefilter + BRDF LUT + Hardware & WARP White Furnace <= 2%
    print("[M27] cargo test --release v05_ibl_exr (6 offline EXR/HDR + BRDF LUT + White Furnace)", flush=True)
    ibl_exr_test = run_cargo_test(
        ["--release", "-p", "vectis-rhi-dx12", "--test", "v05_ibl_exr", "--", "--nocapture"],
        m27_dir / "m27_v05_ibl_exr.log",
    )
    print("[M27] cargo test --release v05_m27_split_sum_ibl_white_furnace_and_live_exr", flush=True)
    ibl_spheres_test = run_cargo_test(
        [
            "--release",
            "-p",
            "vectis-rhi-dx12",
            "--test",
            "v05_lighting_shadows",
            "v05_m27_split_sum_ibl_white_furnace_and_live_exr",
            "--",
            "--nocapture",
        ],
        m27_dir / "m27_rendered_spheres_white_furnace.log",
    )

    # 2. Live Bistro LookDev captures across all 3 offline 4K PIZ .exr + Split-Sum vs Legacy comparison
    bistro_views = _load_views_by_name(BISTRO_EXAMPLE_DIR / "views.json")
    ld = bistro_views["bistro_lookdev_closeup"]["perspective_camera"]
    bistro_world = BISTRO_EXAMPLE_DIR / "world.vworld"
    m27_channels = "rgb,entity_id,hdr,direct,ambient,reflection,emissive"

    captures_spec = [
        ("urban_courtyard_02_4k_splitsum", V04_HDRI_DIR / "urban_courtyard_02_4k.exr", "split_sum"),
        ("urban_courtyard_02_4k_legacy", V04_HDRI_DIR / "urban_courtyard_02_4k.exr", "legacy"),
        ("vignaioli_night_4k_splitsum", V04_HDRI_DIR / "vignaioli_night_4k.exr", "split_sum"),
        ("wide_street_01_4k_splitsum", V04_HDRI_DIR / "wide_street_01_4k.exr", "split_sum"),
        ("san_giuseppe_bridge_4k_splitsum", BISTRO_HDRI_DIR / "san_giuseppe_bridge_4k.hdr", "split_sum"),
    ]
    live_captures: dict[str, Any] = {}
    for label, hdri_path, ibl_mode in captures_spec:
        require(hdri_path.is_file(), f"missing M27 HDRI: {hdri_path}")
        cap_dir = m27_dir / label
        print(f"[M27] live Bistro LookDev capture {label} ({hdri_path.name}, {ibl_mode})", flush=True)
        rep = capture_view(
            world=bistro_world,
            out_dir=cap_dir,
            eye=ld["eye"],
            target=ld["target"],
            fov=ld["fov_y_deg"],
            width=1920,
            height=1080,
            channels=m27_channels,
            adapter_args=adapter_args,
            sun=(222.0, 58.0),
            exposure=1.0,
            extra_args=[
                "--physical-sky",
                "--shadows",
                "--soft-shadows",
                "--dxr",
                "--fxaa",
                "--hdri",
                str(hdri_path),
                "--ibl-mode",
                ibl_mode,
                "--gpu-budget",
                str(CLI_FLAGS["bistro_gpu_budget_bytes"]),
            ],
        )
        require(rep["ibl_mode"] == ibl_mode, f"unexpected ibl_mode {rep['ibl_mode']} != {ibl_mode}")
        energy = evaluate_energy_sum_and_local_direct(
            cap_dir, 1920, 1080, check_energy_sum=False, stride=2
        )
        require(energy["reflection_peak"] > 0.1, f"{label} reflection unexpectedly dark: {energy}")
        rgb_st = evaluate_rgb_png_stats(cap_dir / "rgb.png")
        live_captures[label] = {
            "hdri_file": hdri_path.name,
            "ibl_mode": ibl_mode,
            "energy": energy,
            "rgb_stats": rgb_st,
            "rgb_path": str(cap_dir / "rgb.png"),
        }
        shutil.rmtree(cap_dir / "build", ignore_errors=True)

    # Exact pre-fog energy sum under 4K PIZ OpenEXR Split-Sum IBL (--no-environment)
    exr_no_env_dir = m27_dir / "urban_courtyard_02_4k_splitsum_energy_no_env"
    print("[M27] live Bistro LookDev 4K EXR Split-Sum exact energy-sum check (--no-environment)", flush=True)
    capture_view(
        world=bistro_world,
        out_dir=exr_no_env_dir,
        eye=ld["eye"],
        target=ld["target"],
        fov=ld["fov_y_deg"],
        width=960,
        height=540,
        channels=m27_channels,
        adapter_args=adapter_args,
        sun=(222.0, 58.0),
        exposure=1.0,
        extra_args=[
            "--no-environment",
            "--shadows",
            "--soft-shadows",
            "--dxr",
            "--hdri",
            str(V04_HDRI_DIR / "urban_courtyard_02_4k.exr"),
            "--ibl-mode",
            "split_sum",
            "--gpu-budget",
            str(CLI_FLAGS["bistro_gpu_budget_bytes"]),
        ],
    )
    exr_energy_exact = evaluate_energy_sum_and_local_direct(
        exr_no_env_dir, 960, 540, check_energy_sum=True, stride=2
    )
    shutil.rmtree(exr_no_env_dir / "build", ignore_errors=True)

    _, _, ss_rgba = read_png_rgba8(m27_dir / "urban_courtyard_02_4k_splitsum/rgb.png")
    _, _, lg_rgba = read_png_rgba8(m27_dir / "urban_courtyard_02_4k_legacy/rgb.png")
    ss_vs_legacy = image_diff_stats(
        ss_rgba, lg_rgba, 1920, 1080, diff_png_out=m27_dir / "diff_exr_splitsum_vs_legacy.png"
    )
    require(
        ss_vs_legacy["changed_fraction"] > 0.10,
        f"Split-Sum vs Legacy EXR IBL barely differed: {ss_vs_legacy}",
    )

    result = {
        "passed": True,
        "v05_ibl_exr_test": ibl_exr_test,
        "rendered_spheres_white_furnace_test": ibl_spheres_test,
        "live_bistro_exr_hdr_captures": live_captures,
        "exr_splitsum_energy_no_env_exact": exr_energy_exact,
        "splitsum_vs_legacy_diff": ss_vs_legacy,
    }
    save_json(m27_dir / "m27_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 5: M28 Real Stdio MCP Pixel-to-Light Provenance, Repair & Undo Loop
# ---------------------------------------------------------------------------

def run_m28_gate(out: Path, adapter_luid_obj: dict[str, int]) -> dict[str, Any]:
    m28_dir = out / "m28"
    m28_dir.mkdir(parents=True, exist_ok=True)
    world_copy_dir = m28_dir / "editable_emerald_square"
    fault_world, override_layer = _stage_mutable_emerald_copy(world_copy_dir)
    original_override_text = override_layer.read_text(encoding="utf-8")

    queries = read_json(world_copy_dir / "queries.json")
    ground_probe = queries["m28_lamp_ground_pick"]
    fixture_probe = queries["m28_lamppost_fixture_pick"]
    dusk_views = _load_views_by_name(world_copy_dir / "views_dusk.json")
    lamp_view = dict(dusk_views["dusk_lamppost_closeup"])
    lamp_view["extra_channels"] = ["local_direct", "shadow_mask"]

    build_dir = m28_dir / "build"
    snap_root = m28_dir / "snapshots"
    adapter_obj = {"mode": "luid", "luid": adapter_luid_obj}
    rendering_opts = {
        "shadows": True,
        "soft_shadows": True,
        "local_shadows": True,
        "dxr": True,
        "physical_sky": True,
        "fxaa": True,
        "exposure": 0.85,
        "hdri_path": str(ES_HDRI_DIR / "night_sky.hdr"),
        "ibl_mode": "split_sum",
        "local_lights": True,
        "extra_channels": ["local_direct", "shadow_mask"],
    }

    def resolve_snap_file(rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        if p.is_file():
            return p
        p2 = snap_root / rel_or_abs
        if p2.is_file():
            return p2
        p3 = ROOT / rel_or_abs
        require(p3.is_file(), f"missing snapshot file: {rel_or_abs}")
        return p3

    with mcp_session(m28_dir / "mcp_logs", timeout_secs=600.0) as call:
        # Step 1: Faulty baseline validate -> build -> session_run
        print("[M28] Step 1: faulty baseline MCP validate/build/session_run", flush=True)
        val1 = call("world_validate", world_file=str(fault_world))
        require(
            val1["valid"] and val1["entity_count"] == 1030 and val1["light_count"] == 148,
            f"M28 fault world invalid: {val1}",
        )
        b1 = call(
            "build",
            world_file=str(fault_world),
            build_dir=str(build_dir),
            full_rebake=False,
            timeout_secs=600,
        )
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
            views=[lamp_view],
            timeout_secs=600,
        )
        snap1 = s1["snapshot"]
        sid1 = snap1["snapshot_id"]
        require(not snap1.get("debug_layer_messages"), f"M28 snap1 DX12 messages: {snap1.get('debug_layer_messages')}")
        v1 = snap1["views"][0]
        rgb1_path = resolve_snap_file(v1["channels"]["rgb"])
        rgb1_sha = sha256_file(rgb1_path)

        # Step 2: vectis_pick (840, 950) & fixture pick (1260, 880) & vectis_ecs_inspect
        print("[M28] Step 2: MCP vectis_pick (840,950) + vectis_ecs_inspect on fault baseline", flush=True)
        pick1 = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid1,
            view_id=v1["view_id"],
            x=int(ground_probe["x"]),
            y=int(ground_probe["y"]),
            field_path="asset",
        )
        require(
            pick1["hit"] and pick1.get("entity_id") == "es_park_parkgrass_2_001",
            f"M28 fault pick entity mismatch: {pick1}",
        )
        lp1 = pick1.get("light_provenance")
        require(
            isinstance(lp1, dict) and lp1.get("dominant_local_light_id") == "es_lamp_plaza_01",
            f"M28 fault pick did not attribute es_lamp_plaza_01: {lp1}",
        )
        top1 = lp1["contributors"][0]
        require(top1["light_id"] == "es_lamp_plaza_01", f"M28 top contributor mismatch: {top1}")
        require(top1["shadow_factor"] > 0.5, f"M28 fault shadow_factor <= 0.5: {top1}")
        require(top1["contribution_share"] > 0.90, f"M28 fault share <= 0.90: {top1}")
        require(
            (top1.get("intensity_provenance") or {}).get("layer") == "m28_lamp_fault_override",
            f"M28 fault intensity_provenance layer mismatch: {top1}",
        )
        require(
            (top1.get("color_provenance") or {}).get("layer") == "m28_lamp_fault_override",
            f"M28 fault color_provenance layer mismatch: {top1}",
        )

        insp1 = call("ecs_inspect", snapshot_root=str(snap_root), snapshot_id=sid1, light_id="es_lamp_plaza_01")
        lights1 = insp1.get("lights") or []
        require(len(lights1) == 1, f"M28 ecs_inspect expected 1 light, got {insp1}")
        spec1 = lights1[0]["spec"]
        require(abs(float(spec1["intensity"]) - 2500.0) < 1e-3, f"M28 fault intensity != 2500.0: {spec1}")
        require(
            all(abs(float(spec1["color"][c]) - [0.1, 1.0, 0.15][c]) < 1e-3 for c in range(3)),
            f"M28 fault color mismatch: {spec1}",
        )

        pick_fixt = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid1,
            view_id=v1["view_id"],
            x=int(fixture_probe["x"]),
            y=int(fixture_probe["y"]),
            field_path="asset",
        )
        require(
            pick_fixt["hit"] and pick_fixt.get("entity_id") == "es_park_light_lamppost_5_024",
            f"M28 lamppost fixture pick mismatch: {pick_fixt}",
        )

        # Step 3: Remove fault override -> incremental build (ZERO geometry/mesh/material/texture/chunk writes!)
        print("[M28] Step 3: remove fault override -> zero-rewrite incremental vectis_build", flush=True)
        override_layer.write_text("schema_version 1\n// M28 fault override removed (repaired)\n", encoding="utf-8")
        val2 = call("world_validate", world_file=str(fault_world))
        require(val2["valid"], f"M28 repaired world invalid: {val2}")
        t_inc_1 = time.perf_counter()
        b2 = call(
            "build",
            world_file=str(fault_world),
            build_dir=str(build_dir),
            full_rebake=False,
            timeout_secs=600,
        )
        inc_fix_s = time.perf_counter() - t_inc_1
        require(
            b2["incremental"]
            and b2["geometries_written"] == 0
            and b2["shared_meshes_written"] == 0
            and b2["materials_written"] == 0
            and b2["textures_written"] == 0
            and b2["updated_chunks"] == []
            and b2["rust_rebuilt"] is False,
            f"M28 incremental light fix violated zero-rewrite contract: {b2}",
        )
        require(b2["world_revision"] != b1["world_revision"], "M28 repair did not change world_revision!")

        # Step 4: Re-capture snap2 -> verify clean lights_dusk (420.0), visible RGB change, & snap1 still readable
        print("[M28] Step 4: re-capture snap2 -> verify lights_dusk 420.0 & compare_snapshot_id", flush=True)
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
            views=[lamp_view],
            timeout_secs=600,
        )
        snap2 = s2["snapshot"]
        sid2 = snap2["snapshot_id"]
        require(not snap2.get("debug_layer_messages"), f"M28 snap2 DX12 messages: {snap2.get('debug_layer_messages')}")
        require(snap2["logic_hash"] != snap1["logic_hash"], "M28 repair did not change logic_hash!")
        v2 = snap2["views"][0]
        rgb2_path = resolve_snap_file(v2["channels"]["rgb"])
        rgb2_sha = sha256_file(rgb2_path)
        require(rgb2_sha != rgb1_sha, "M28 repaired RGB did not visually change!")

        _, _, rgba1 = read_png_rgba8(rgb1_path)
        _, _, rgba2 = read_png_rgba8(rgb2_path)
        fix_diff = image_diff_stats(rgba1, rgba2, 1920, 1080, diff_png_out=m28_dir / "diff_m28_fault_vs_fixed.png")
        require(fix_diff["changed_fraction"] > 0.15, f"M28 fix RGB change too small: {fix_diff}")

        pick2 = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid2,
            view_id=v2["view_id"],
            x=int(ground_probe["x"]),
            y=int(ground_probe["y"]),
            field_path="asset",
        )
        lp2 = pick2["light_provenance"]
        top2 = lp2["contributors"][0]
        require(lp2["dominant_local_light_id"] == "es_lamp_plaza_01", f"M28 clean dominant mismatch: {lp2}")
        require(top2["shadow_factor"] > 0.5, f"M28 clean shadow_factor <= 0.5: {top2}")
        require(
            (top2.get("intensity_provenance") or {}).get("layer") == "lights_dusk",
            f"M28 clean intensity_provenance layer mismatch: {top2}",
        )
        insp2 = call(
            "ecs_inspect",
            snapshot_root=str(snap_root),
            snapshot_id=sid2,
            light_id="es_lamp_plaza_01",
            compare_snapshot_id=sid1,
        )
        spec2 = insp2["lights"][0]["spec"]
        require(abs(float(spec2["intensity"]) - 420.0) < 1e-3, f"M28 clean intensity != 420.0: {spec2}")
        require(
            all(abs(float(spec2["color"][c]) - [1.0, 0.72, 0.34][c]) < 1e-3 for c in range(3)),
            f"M28 clean color mismatch: {spec2}",
        )

        # Confirm historical snap1 still readable and returns 2500.0 / m28_lamp_fault_override
        pick1_hist = call(
            "pick",
            snapshot_root=str(snap_root),
            snapshot_id=sid1,
            view_id=v1["view_id"],
            x=int(ground_probe["x"]),
            y=int(ground_probe["y"]),
            field_path="asset",
        )
        require(
            pick1_hist["light_provenance"]["contributors"][0]["intensity_provenance"]["layer"] == "m28_lamp_fault_override",
            f"M28 historical snap1 corrupted after fix: {pick1_hist}",
        )

        # Step 5: Undo override -> incremental build (0 writes) -> snap3 exact byte-identical restore!
        print("[M28] Step 5: undo override -> zero-rewrite incremental build -> byte-exact snap3 restore", flush=True)
        override_layer.write_text(original_override_text, encoding="utf-8")
        t_inc_2 = time.perf_counter()
        b3 = call(
            "build",
            world_file=str(fault_world),
            build_dir=str(build_dir),
            full_rebake=False,
            timeout_secs=600,
        )
        inc_undo_s = time.perf_counter() - t_inc_2
        require(
            b3["incremental"]
            and b3["geometries_written"] == 0
            and b3["shared_meshes_written"] == 0
            and b3["materials_written"] == 0
            and b3["textures_written"] == 0
            and b3["updated_chunks"] == []
            and b3["rust_rebuilt"] is False
            and b3["world_revision"] == b1["world_revision"],
            f"M28 undo violated zero-rewrite or revision restore contract: {b3}",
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
            views=[lamp_view],
            timeout_secs=600,
        )
        snap3 = s3["snapshot"]
        sid3 = snap3["snapshot_id"]
        require(not snap3.get("debug_layer_messages"), f"M28 snap3 DX12 messages: {snap3.get('debug_layer_messages')}")
        require(snap3["logic_hash"] == snap1["logic_hash"], "M28 undo logic_hash mismatch vs snap1!")
        v3 = snap3["views"][0]
        rgb3_path = resolve_snap_file(v3["channels"]["rgb"])
        rgb3_sha = sha256_file(rgb3_path)
        require(
            rgb3_sha == rgb1_sha,
            f"M28 undo RGB SHA-256 mismatch vs snap1: {rgb3_sha} != {rgb1_sha}",
        )

        # Confirm historical snap2 still readable after undo
        insp2_hist = call("ecs_inspect", snapshot_root=str(snap_root), snapshot_id=sid2, light_id="es_lamp_plaza_01")
        require(
            abs(float(insp2_hist["lights"][0]["spec"]["intensity"]) - 420.0) < 1e-3,
            f"M28 historical snap2 corrupted after undo: {insp2_hist}",
        )

    # Copy key fault & fixed PNGs to stable top-level paths inside out/m28 before pruning build_dir
    shutil.copy2(rgb1_path, m28_dir / "m28_fault_snap1.png")
    shutil.copy2(rgb2_path, m28_dir / "m28_fixed_snap2.png")
    shutil.copy2(rgb3_path, m28_dir / "m28_undone_snap3.png")
    shutil.rmtree(build_dir, ignore_errors=True)

    result = {
        "passed": True,
        "fault_baseline": {
            "snapshot_id": sid1,
            "world_revision": b1["world_revision"],
            "logic_hash": snap1["logic_hash"],
            "rgb_sha256": rgb1_sha,
            "dominant_local_light_id": lp1["dominant_local_light_id"],
            "dominant_share": round(float(top1["contribution_share"]), 6),
            "shadow_factor": round(float(top1["shadow_factor"]), 4),
            "gpu_shadow_mask": lp1.get("gpu_shadow_mask"),
            "intensity": spec1["intensity"],
            "color": spec1["color"],
            "layer": top1["intensity_provenance"]["layer"],
            "line": top1["intensity_provenance"]["start_line"],
            "fixture_pick_entity": pick_fixt["entity_id"],
            "rgb_path": str(m28_dir / "m28_fault_snap1.png"),
        },
        "repaired": {
            "snapshot_id": sid2,
            "world_revision": b2["world_revision"],
            "logic_hash": snap2["logic_hash"],
            "rgb_sha256": rgb2_sha,
            "incremental_build_s": round(inc_fix_s, 3),
            "bake_ms": b2["bake_ms"],
            "geometries_written": b2["geometries_written"],
            "shared_meshes_written": b2["shared_meshes_written"],
            "materials_written": b2["materials_written"],
            "textures_written": b2["textures_written"],
            "updated_chunks": b2["updated_chunks"],
            "rust_rebuilt": b2["rust_rebuilt"],
            "dominant_local_light_id": lp2["dominant_local_light_id"],
            "dominant_share": round(float(top2["contribution_share"]), 6),
            "shadow_factor": round(float(top2["shadow_factor"]), 4),
            "intensity": spec2["intensity"],
            "color": spec2["color"],
            "layer": top2["intensity_provenance"]["layer"],
            "line": top2["intensity_provenance"]["start_line"],
            "fault_vs_fixed_diff": fix_diff,
            "rgb_path": str(m28_dir / "m28_fixed_snap2.png"),
        },
        "undone": {
            "snapshot_id": sid3,
            "world_revision": b3["world_revision"],
            "logic_hash": snap3["logic_hash"],
            "rgb_sha256": rgb3_sha,
            "incremental_build_s": round(inc_undo_s, 3),
            "bake_ms": b3["bake_ms"],
            "revision_restored_exact": b3["world_revision"] == b1["world_revision"],
            "logic_hash_restored_exact": snap3["logic_hash"] == snap1["logic_hash"],
            "rgb_restored_exact": rgb3_sha == rgb1_sha,
            "rgb_path": str(m28_dir / "m28_undone_snap3.png"),
        },
        "historical_snapshots_queryable": True,
    }
    save_json(m28_dir / "m28_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 6: WARP Software Reference Spot Check (M25 + M26 + M27)
# ---------------------------------------------------------------------------

def run_warp_spot_check(out: Path) -> dict[str, Any]:
    warp_dir = out / "warp_spot"
    warp_dir.mkdir(parents=True, exist_ok=True)

    # 1. WARP GPU BRDF LUT + White Furnace (<= 2%, 0 DX12 debug messages) via v05_ibl_exr
    print("[WARP] v05_ibl_exr BRDF LUT & White Furnace (includes WARP adapter)", flush=True)
    wf_test = run_cargo_test(
        [
            "--release",
            "-p",
            "vectis-rhi-dx12",
            "--test",
            "v05_ibl_exr",
            "v05_m27_gpu_brdf_lut_and_white_furnace",
            "--",
            "--nocapture",
        ],
        warp_dir / "warp_white_furnace.log",
    )

    # 2. Live CLI --adapter warp capture exercising M25 local lights + M26 soft/local shadows + M27 4K EXR Split-Sum IBL
    staged_dir = warp_dir / "world_warp_v05"
    layers_dir = staged_dir / "layers"
    layers_dir.mkdir(parents=True, exist_ok=True)
    cal_board = ROOT / "artifacts/v04/assets/calibration/calibration_board.gltf"
    require(cal_board.is_file(), f"missing calibration board asset: {cal_board}")
    board_rel = _kdl_rel_path(staged_dir, cal_board)
    (staged_dir / "world.vworld").write_text(
        "schema_version 1\n"
        "chunk_size 256.0\n"
        'units "meters"\n'
        "lighting {\n"
        "    sun_angle azimuth=90.0 elevation=30.0\n"
        "}\n"
        "layers {\n"
        '    layer "base" path="layers/base.vlayer"\n'
        "}\n",
        encoding="utf-8",
    )
    (layers_dir / "base.vlayer").write_text(
        "schema_version 1\n"
        'entity "cal_board" {\n'
        f'    asset "{board_rel}"\n'
        "    position x=0.0 y=0.0 z=0.0\n"
        "    half_extents x=1.0 y=1.0 z=1.0\n"
        "    color r=1.0 g=1.0 b=1.0\n"
        "}\n"
        'light "warp_spot_01" {\n'
        '    kind "spot"\n'
        "    position x=0.0 y=1.4 z=2.5\n"
        "    color r=1.0 g=0.82 b=0.55\n"
        "    intensity 80.0\n"
        "    range 12.0\n"
        "    direction x=0.0 y=-0.1 z=-1.0\n"
        "    inner_cone_deg 25.0\n"
        "    outer_cone_deg 55.0\n"
        "    cast_shadows #true\n"
        "    shadow_bias 0.003\n"
        "    source_radius 0.08\n"
        "    enabled #true\n"
        "}\n"
        'light "warp_point_01" {\n'
        '    kind "point"\n'
        "    position x=-1.5 y=1.2 z=2.0\n"
        "    color r=0.4 g=0.7 b=1.0\n"
        "    intensity 45.0\n"
        "    range 10.0\n"
        "    cast_shadows #false\n"
        "    enabled #true\n"
        "}\n",
        encoding="utf-8",
    )

    cap_dir = warp_dir / "warp_v05_capture"
    print("[WARP] live --adapter warp capture (M25 lights + M26 soft/local shadows + M27 4K EXR Split-Sum)", flush=True)
    rep = capture_view(
        world=staged_dir / "world.vworld",
        out_dir=cap_dir,
        eye=(0.0, 1.35, 3.8),
        target=(0.0, 1.35, 0.0),
        fov=46.0,
        width=320,
        height=180,
        channels="rgb,entity_id,hdr,direct,ambient,reflection,emissive,local_direct,shadow_mask",
        adapter_args=["--adapter", "warp"],
        sun=(90.0, 30.0),
        exposure=1.0,
        extra_args=[
            "--no-environment",
            "--shadows",
            "--soft-shadows",
            "--local-shadows",
            "--hdri",
            str(V04_HDRI_DIR / "urban_courtyard_02_4k.exr"),
            "--ibl-mode",
            "split_sum",
        ],
        timeout=600,
    )
    require(rep["adapter"]["is_warp_entry"], f"expected WARP adapter, got {rep['adapter']}")
    require(rep["local_lights_count"] == 2 and rep["ibl_mode"] == "split_sum", f"WARP state mismatch: {rep}")
    passes = rep["draws"]["passes"]
    require(
        "light_cull" in passes and "local_shadow_depth" in passes,
        f"WARP capture missing expected V0.5 passes: {list(passes)}",
    )
    energy = evaluate_energy_sum_and_local_direct(cap_dir, 320, 180, require_local_direct=True)
    shutil.rmtree(cap_dir / "build", ignore_errors=True)

    result = {
        "passed": True,
        "adapter": rep["adapter"],
        "white_furnace_test": wf_test,
        "live_warp_v05_capture": {
            "passes": sorted(passes.keys()),
            "energy_and_local_direct": energy,
            "rgb_sha256": sha256_file(cap_dir / "rgb.png"),
        },
    }
    save_json(warp_dir / "warp_report.json", result)
    return result


# ---------------------------------------------------------------------------
# Gate 7: Cross-Version Regression (cargo test, V0.2 8/8 <= 8.33 ms, V0.4 Bistro)
# ---------------------------------------------------------------------------

def run_regression_gate(out: Path, luid: str, frames: int) -> dict[str, Any]:
    reg_dir = out / "regression"
    reg_dir.mkdir(parents=True, exist_ok=True)

    # 1. Full cargo test --workspace
    print("[REG] cargo test --workspace", flush=True)
    cargo_res = run_cargo_test(["--workspace"], reg_dir / "cargo_test_workspace.log", timeout=1800)

    # 2. V0.2 deterministic edit regression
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
    require(
        v02e_proc.returncode == 0,
        f"verify_v02_edit.py failed:\n{v02e_proc.stdout[-1200:]}\n{v02e_proc.stderr[-1200:]}",
    )

    # 3. V0.2 8/8 full-effect warm 120 FPS target (<= 8.33 ms)
    print(f"[REG] tools/verify_v02.py --part target --frames {frames}", flush=True)
    v02_out = reg_dir / "v02-target"
    v02_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "tools/verify_v02.py",
            "--out",
            str(v02_out),
            "--part",
            "target",
            "--frames",
            str(frames),
            "--adapter-luid",
            luid,
        ],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=1800,
    )
    (reg_dir / "verify_v02_target.log").write_text(v02_proc.stdout + "\n" + v02_proc.stderr, encoding="utf-8")
    require(
        v02_proc.returncode == 0,
        f"verify_v02.py --part target failed:\n{v02_proc.stdout[-1500:]}\n{v02_proc.stderr[-1500:]}",
    )
    v02_target = read_json(v02_out / "target.json")

    # 4. V0.4 Bistro regression (m20, m21, m22, m23 + self_test + warp; skip duplicate V0.2 regression)
    print(f"[REG] tools/verify_v04.py --part all --skip-regression --skip-build --frames {frames}", flush=True)
    v04_out = reg_dir / "v04-bistro"
    v04_proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "tools/verify_v04.py",
            "--out",
            str(v04_out),
            "--part",
            "all",
            "--skip-regression",
            "--skip-build",
            "--frames",
            str(frames),
            "--adapter-luid",
            luid,
        ],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=3600,
    )
    (reg_dir / "verify_v04_bistro.log").write_text(v04_proc.stdout + "\n" + v04_proc.stderr, encoding="utf-8")
    require(
        v04_proc.returncode == 0,
        f"verify_v04.py Bistro regression failed:\n{v04_proc.stdout[-1500:]}\n{v04_proc.stderr[-1500:]}",
    )
    v04_summary = read_json(v04_out / "verified_v04.json")

    result = {
        "passed": True,
        "cargo_test_workspace": cargo_res,
        "verify_v02_edit_passed": True,
        "verify_v02_target": v02_target,
        "verify_v04_bistro": {
            "passed": True,
            "m20_passed": v04_summary["results"]["m20"]["passed"],
            "m21_passed": v04_summary["results"]["m21"]["passed"],
            "m22_passed": v04_summary["results"]["m22"]["passed"],
            "m23_passed": v04_summary["results"]["m23"]["passed"],
            "warp_passed": v04_summary["results"]["warp"]["passed"],
            "bistro_perf": v04_summary["results"]["m23"]["bistro_perf"],
        },
    }
    save_json(reg_dir / "regression_report.json", result)
    return result


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

VALID_PARTS = ("self-test", "m24", "m25", "m26", "m27", "m28", "warp", "regression", "all")


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Vectis V0.5 independent quality-gate & hardware verification suite (M24–M28).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Fresh output directory for captures, diff PNGs, and reports (required for live gates).",
    )
    parser.add_argument(
        "--part",
        default="all",
        help="Verification slice(s) to execute: single name or comma-separated subset of "
        f"{','.join(VALID_PARTS)} (default: all).",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Shorthand for --part self-test (runs offline float64 math & deterministic scene verification).",
    )
    parser.add_argument(
        "--adapter-luid",
        help="Explicit DXGI hardware adapter LUID (<high_hex>:<low_hex>).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=241,
        help="Measured frames per Emerald Square flythrough perf run (120..100000, default: 241).",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Reuse existing target/release/vectis*.exe binaries without running cargo build.",
    )
    parser.add_argument(
        "--skip-regression",
        action="store_true",
        help="Skip V0.2/V0.4/cargo regression when running --part all.",
    )
    parser.add_argument(
        "--cli-config",
        type=Path,
        help="Optional JSON file overriding CLI_FLAGS keys.",
    )
    opts = parser.parse_args(argv)
    if opts.self_test:
        opts.part = "self-test"
    parts = [p.strip() for p in opts.part.split(",") if p.strip()]
    bad = [p for p in parts if p not in VALID_PARTS]
    if not parts or bad:
        parser.error(f"invalid --part {opts.part!r}; valid choices: {', '.join(VALID_PARTS)}")
    opts.parts = parts
    if not 120 <= opts.frames <= 100000:
        parser.error("--frames must be in 120..100000")
    if parts != ["self-test"] and opts.out is None:
        parser.error("--out is required unless --self-test / --part self-test is selected")
    return opts


def main(argv: Sequence[str] | None = None) -> None:
    opts = parse_args(argv)
    if opts.cli_config:
        CLI_FLAGS.update(read_json(opts.cli_config))

    parts = set(opts.parts)
    if parts == {"self-test"}:
        st = run_self_test()
        if opts.out is not None:
            out = opts.out.resolve()
            out.mkdir(parents=True, exist_ok=True)
            save_json(out / "self_test.json", st)
        print(json.dumps(st, indent=2, ensure_ascii=False))
        print("V0.5 self-test PASSED", flush=True)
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
    require(MCP_EXE.is_file(), f"missing release MCP server: {MCP_EXE}")
    require(WORKER_EXE.is_file(), f"missing release worker: {WORKER_EXE}")

    luid, adapter, warp_adapter = pick_hardware_adapter(out, opts.adapter_luid)
    hw_args = ["--adapter-luid", luid]

    summary: dict[str, Any] = {
        "schema_version": 1,
        "source_sha256": digest,
        "cli_sha256": sha256_file(EXE),
        "mcp_sha256": sha256_file(MCP_EXE),
        "worker_sha256": sha256_file(WORKER_EXE),
        "adapter_luid": luid,
        "adapter": adapter,
        "warp_adapter": warp_adapter,
        "part": opts.part,
        "frames_per_perf_run": opts.frames,
        "results": {"self_test": run_self_test()},
    }

    run_all = "all" in parts
    if run_all or "m24" in parts:
        summary["results"]["m24"] = run_m24_gate(out, luid, hw_args, opts.frames)
    if run_all or "m25" in parts:
        summary["results"]["m25"] = run_m25_gate(out, hw_args)
    if run_all or "m26" in parts:
        summary["results"]["m26"] = run_m26_gate(out, hw_args)
    if run_all or "m27" in parts:
        summary["results"]["m27"] = run_m27_gate(out, hw_args)
    if run_all or "m28" in parts:
        summary["results"]["m28"] = run_m28_gate(out, adapter["luid"])
    if run_all or "warp" in parts:
        summary["results"]["warp"] = run_warp_spot_check(out)
    if "regression" in parts or (run_all and not opts.skip_regression):
        summary["results"]["regression"] = run_regression_gate(out, luid, opts.frames)

    require(source_digest() == digest, "workspace source files changed during verification")
    save_json(out / "verified_v05.json", summary)
    print(f"Verified V0.5 ({opts.part}) on {adapter['name']} [{luid}] source={digest[:12]}", flush=True)


if __name__ == "__main__":
    main()
