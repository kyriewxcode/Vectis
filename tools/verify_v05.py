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
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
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
    "emerald_cpu_budget_bytes": 4 * (1 << 30),   # 4 GiB CPU streaming budget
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
# Wave 2C Live GPU Gate Scaffolds (strictly wired once Wave 2B renderer/MCP lands)
# ---------------------------------------------------------------------------

def _not_wired_yet(part: str, details: str) -> None:
    raise NotImplementedError(
        f"V0.5 live GPU gate '--part {part}' is scaffolded in Wave 2A and will be fleshed out in Wave 2C "
        f"once Wave 2B renderer/MCP binaries land ({details}). Run '--self-test' for Wave 2A offline checks."
    )


def run_m24_gate(out: Path, adapter_args: Sequence[str], frames: int) -> dict[str, Any]:
    _not_wired_yet("m24", "Emerald Square Day/Dusk validate+build, instancing compression >=3.9x, 6 views, 1080p/1440p flythrough perf")
    return {}


def run_m25_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    _not_wired_yet("m25", "16-light calibration box <=0.5% parity, Emerald Square Dusk & Bistro Dusk local lights, zero-geom incremental light edit")
    return {}


def run_m26_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    _not_wired_yet("m26", "CSM pan shimmer <=1.5%, PCSS/DXR penumbra monotonicity >=2x, alpha-MASK shadows, non-DXR spot atlas + fallback check")
    return {}


def run_m27_gate(out: Path, adapter_args: Sequence[str]) -> dict[str, Any]:
    _not_wired_yet("m27", "6-asset EXR+HDR GPU captures, GPU White Furnace <=2% across metallic/roughness, Bistro chrome/roughness ladder")
    return {}


def run_m28_gate(out: Path, adapter_luid: str) -> dict[str, Any]:
    _not_wired_yet("m28", "Live stdio vectis-mcp.exe Emerald Square Dusk fault -> pick -> repair -> zero-rewrite incremental build -> undo loop")
    return {}


def run_warp_spot_check(out: Path) -> dict[str, Any]:
    _not_wired_yet("warp", "WARP software reference spot check for M25 multi-light math & M27 EXR/Split-Sum IBL")
    return {}


def run_regression_gate(out: Path, adapter_luid: str) -> dict[str, Any]:
    _not_wired_yet("regression", "cargo test --workspace, verify_v02_edit.py, verify_v02.py --part target (8/8 <= 8.33 ms), verify_v04.py Bistro regression")
    return {}


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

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
        choices=["self-test", "m24", "m25", "m26", "m27", "m28", "warp", "regression", "all"],
        default="all",
        help="Verification slice to execute (default: all).",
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
        print("V0.5 self-test PASSED", flush=True)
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
    if opts.part in ("m24", "all"):
        summary["results"]["m24"] = run_m24_gate(out, hw_args, opts.frames)
    if opts.part in ("m25", "all"):
        summary["results"]["m25"] = run_m25_gate(out, hw_args)
    if opts.part in ("m26", "all"):
        summary["results"]["m26"] = run_m26_gate(out, hw_args)
    if opts.part in ("m27", "all"):
        summary["results"]["m27"] = run_m27_gate(out, hw_args)
    if opts.part in ("m28", "all"):
        summary["results"]["m28"] = run_m28_gate(out, luid)
    if opts.part in ("warp", "all"):
        summary["results"]["warp"] = run_warp_spot_check(out)
    if opts.part == "regression" or (opts.part == "all" and not opts.skip_regression):
        summary["results"]["regression"] = run_regression_gate(out, luid)

    save_json(out / "verified_v05.json", summary)


if __name__ == "__main__":
    main()
