#!/usr/bin/env python3
"""Deterministic pure-stdlib generator & geometric verifier for Vectis V0.5:
  - NVIDIA ORCA Emerald Square (Day + Dusk + M28 Lamp Fault) -> `examples/emerald_square/`
  - Amazon Lumberyard Bistro Dusk local-lights overlay -> `examples/bistro_lookdev/{world_dusk_lights.vworld,layers/lights_bistro.vlayer}`

Reads ONLY read-only source metadata & glTF 2.0 assets on disk:
  - artifacts/emerald_square/gltf/EmeraldSquare_Day.gltf (+ .bin)
  - artifacts/emerald_square/gltf/EmeraldSquare_Dusk.gltf (+ .bin)
  - artifacts/emerald_square/tools/day_inventory.json
  - artifacts/emerald_square/tools/dusk_inventory.json
  - artifacts/emerald_square/light_fixtures.json
  - artifacts/emerald_square/cameras_and_staging.json
  - artifacts/bistro/gltf/BistroExterior_no_blend.gltf
  - artifacts/bistro/cameras_and_staging.json

Never modifies any file under `artifacts/` or V0.4 `examples/bistro_lookdev/{world.vworld,layers/base_bistro.vlayer}`.
Zero external dependencies (Python stdlib only). 100% byte-for-byte deterministic.
"""

from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import re
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ES_ARTIFACTS = REPO_ROOT / "artifacts" / "emerald_square"
ES_GLTF_DIR = ES_ARTIFACTS / "gltf"
ES_TOOLS_DIR = ES_ARTIFACTS / "tools"
ES_EXAMPLE_DIR = REPO_ROOT / "examples" / "emerald_square"
ES_LAYERS_DIR = ES_EXAMPLE_DIR / "layers"

BISTRO_ARTIFACTS = REPO_ROOT / "artifacts" / "bistro"
BISTRO_GLTF_DIR = BISTRO_ARTIFACTS / "gltf"
BISTRO_EXAMPLE_DIR = REPO_ROOT / "examples" / "bistro_lookdev"
BISTRO_LAYERS_DIR = BISTRO_EXAMPLE_DIR / "layers"

# Exact binary metric scale correction for BistroExterior_no_blend.gltf (0.01 / 0.016 = 5/8)
BISTRO_METRIC_SCALE = 0.625

# Day sun angle matching EmeraldSquare_Day.fbx directional light toward-sun [-0.4980, +0.7467, +0.4409]:
#   el = asin(0.7467) = 48.305 deg, az = atan2(0.4409, -0.4980) = 138.48 deg
ES_DAY_SUN_AZ_DEG = 138.48
ES_DAY_SUN_EL_DEG = 48.31
# Dusk sun strictly below horizon (-6 deg civil twilight; shaders/city.hlsl zeroes direct sun for el < -4.6 deg)
ES_DUSK_SUN_AZ_DEG = 138.48
ES_DUSK_SUN_EL_DEG = -6.0
BISTRO_DUSK_SUN_AZ_DEG = 222.0
BISTRO_DUSK_SUN_EL_DEG = -6.0

# Hero M28 lamppost specification (must match V0.5开发计划.md M28 verbatim!)
M28_HERO_LIGHT_ID = "es_lamp_plaza_01"
M28_HERO_NODE_NAME = "Light_Lamppost_5"
M28_CLEAN_INTENSITY = 420.0
M28_CLEAN_COLOR = (1.0, 0.72, 0.34)
M28_CLEAN_RANGE = 18.0
M28_FAULT_INTENSITY = 2500.0
M28_FAULT_COLOR = (0.10, 1.00, 0.15)
M28_PROBE_VIEW = "dusk_lamppost_closeup"
M28_PROBE_PIXEL = (840, 950)

# Warm golden linear colors for Emerald Square dusk fixtures (calibrated against light_fixtures.json)
COLOR_LAMP_WARM_GOLD = (1.0, 0.71, 0.32)
COLOR_SCONCE_WARM = (1.0, 0.68, 0.30)
COLOR_STREET_SODIUM_GOLD = (1.0, 0.74, 0.38)
COLOR_ARCHITECTURAL_WARM = (1.0, 0.78, 0.46)
COLOR_UPLIGHT_EMERALD_WARM = (0.95, 0.84, 0.56)
COLOR_TUBE_WARM_WHITE = (1.0, 0.82, 0.54)
COLOR_TOWER_CROWN = (1.0, 0.86, 0.64)


# ---------------------------------------------------------------------------
# Pure-stdlib 3D math & Vectis quaternion / camera contract
# ---------------------------------------------------------------------------

def v3_add(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def v3_sub(a: tuple[float, float, float], b: tuple[float, float, float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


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
    ln = v3_len(a)
    if ln < 1e-12:
        raise ValueError(f"Zero-length vector: {a}")
    return (a[0] / ln, a[1] / ln, a[2] / ln)


def quat_canonicalize(q: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    """Mirrors crates/vectis-math/src/quat.rs::Quat::canonicalize."""
    x, y, z, w = q
    ln = math.sqrt(x * x + y * y + z * z + w * w)
    if ln < 1e-12:
        raise ValueError(f"Degenerate quaternion: {q}")
    x, y, z, w = x / ln, y / ln, z / ln, w / ln
    clean = lambda v: 0.0 if v == 0.0 else v
    x, y, z, w = clean(x), clean(y), clean(z), clean(w)
    neg = w < 0.0 or (w == 0.0 and (x < 0.0 or (x == 0.0 and (y < 0.0 or (y == 0.0 and z < 0.0)))))
    if neg:
        x, y, z, w = clean(-x), clean(-y), clean(-z), clean(-w)
    return (x, y, z, w)


def quat_is_identity(q: tuple[float, float, float, float], eps: float = 1e-12) -> bool:
    return abs(q[0]) <= eps and abs(q[1]) <= eps and abs(q[2]) <= eps and abs(abs(q[3]) - 1.0) <= eps


def quat_rotate_vec3(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    qx, qy, qz, qw = q
    qv = (qx, qy, qz)
    t = v3_scale(v3_cross(qv, v), 2.0)
    return v3_add(v3_add(v, v3_scale(t, qw)), v3_cross(qv, t))


def mat4_identity() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def mat4_from_trs(
    t: tuple[float, float, float],
    q: tuple[float, float, float, float],
    s: tuple[float, float, float],
) -> list[list[float]]:
    qx, qy, qz, qw = q
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        [(1.0 - 2.0 * (yy + zz)) * s[0], 2.0 * (xy - wz) * s[1], 2.0 * (xz + wy) * s[2], t[0]],
        [2.0 * (xy + wz) * s[0], (1.0 - 2.0 * (xx + zz)) * s[1], 2.0 * (yz - wx) * s[2], t[1]],
        [2.0 * (xz - wy) * s[0], 2.0 * (yz + wx) * s[1], (1.0 - 2.0 * (xx + yy)) * s[2], t[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4_from_gltf_node(node: dict[str, Any]) -> list[list[float]]:
    if "matrix" in node:
        m = node["matrix"]
        return [
            [m[0], m[4], m[8], m[12]],
            [m[1], m[5], m[9], m[13]],
            [m[2], m[6], m[10], m[14]],
            [m[3], m[7], m[11], m[15]],
        ]
    t = tuple(float(c) for c in node.get("translation", [0.0, 0.0, 0.0]))
    q = tuple(float(c) for c in node.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    s = tuple(float(c) for c in node.get("scale", [1.0, 1.0, 1.0]))
    return mat4_from_trs(t, q, s)


def mat4_transform_pt(m: list[list[float]], p: tuple[float, float, float], sc: float = 1.0) -> tuple[float, float, float]:
    x, y, z = p
    return (
        (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]) * sc,
        (m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]) * sc,
        (m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]) * sc,
    )


def transform_vectis_point(
    v_local: tuple[float, float, float],
    pos: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    q: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    """Mirrors shaders/city.hlsl & crates/vectis-world/src/assets.rs transform contract."""
    scaled = (v_local[0] * half_extents[0], v_local[1] * half_extents[1], v_local[2] * half_extents[2])
    return v3_add(pos, quat_rotate_vec3(q, scaled))


def transform_local_bounds_to_world_rotated(
    local_min: tuple[float, float, float],
    local_max: tuple[float, float, float],
    pos: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    q: tuple[float, float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Mirrors crates/vectis-world/src/assets.rs::transform_local_bounds_to_world_rotated."""
    corners = [
        transform_vectis_point((cx, cy, cz), pos, half_extents, q)
        for cx in (local_min[0], local_max[0])
        for cy in (local_min[1], local_max[1])
        for cz in (local_min[2], local_max[2])
    ]
    return (
        (min(c[0] for c in corners), min(c[1] for c in corners), min(c[2] for c in corners)),
        (max(c[0] for c in corners), max(c[1] for c in corners), max(c[2] for c in corners)),
    )


def camera_basis(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up_hint: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    fwd = v3_norm(v3_sub(target, eye))
    right = v3_norm(v3_cross(fwd, up_hint))
    up = v3_norm(v3_cross(right, fwd))
    return fwd, right, up


def project_point_vectis(
    pt: tuple[float, float, float],
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    fov_y_deg: float,
    width: int,
    height: int,
) -> tuple[float, float, float]:
    fwd, right, up = camera_basis(eye, target)
    sy = 1.0 / math.tan(0.5 * math.radians(fov_y_deg))
    sx = sy / (width / height)
    d = v3_sub(pt, eye)
    z = v3_dot(d, fwd)
    ndc_x = (v3_dot(d, right) * sx) / z
    ndc_y = (v3_dot(d, up) * sy) / z
    return ((0.5 + 0.5 * ndc_x) * width, (0.5 - 0.5 * ndc_y) * height, z)


def pixel_ray_vectis(
    px: int,
    py: int,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    fov_y_deg: float,
    width: int,
    height: int,
) -> tuple[float, float, float]:
    fwd, right, up = camera_basis(eye, target)
    sy = 1.0 / math.tan(0.5 * math.radians(fov_y_deg))
    sx = sy / (width / height)
    ndc_x = ((px + 0.5) / width) * 2.0 - 1.0
    ndc_y = 1.0 - ((py + 0.5) / height) * 2.0
    return v3_norm(v3_add(v3_add(fwd, v3_scale(right, ndc_x / sx)), v3_scale(up, ndc_y / sy)))


def ray_aabb(
    orig: tuple[float, float, float],
    inv_dir: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    max_t: float,
) -> bool:
    tmin, tmax = 0.0, max_t
    for k in range(3):
        t1 = (bmin[k] - orig[k]) * inv_dir[k]
        t2 = (bmax[k] - orig[k]) * inv_dir[k]
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
        if tmin > tmax:
            return False
    return True


def ray_tri(
    orig: tuple[float, float, float],
    d: tuple[float, float, float],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
    max_t: float,
) -> float | None:
    e1 = v3_sub(b, a)
    e2 = v3_sub(c, a)
    p = v3_cross(d, e2)
    det = v3_dot(e1, p)
    if abs(det) < 1e-10:
        return None
    inv_d = 1.0 / det
    tvec = v3_sub(orig, a)
    u = v3_dot(tvec, p) * inv_d
    if u < 0.0 or u > 1.0:
        return None
    q = v3_cross(tvec, e1)
    v = v3_dot(d, q) * inv_d
    if v < 0.0 or u + v > 1.0:
        return None
    t = v3_dot(e2, q) * inv_d
    if 1e-4 < t < max_t:
        return t
    return None


def fmt_f64(v: float, decimals: int = 9) -> str:
    """Format finite float deterministically for KDL v2 (always has decimal point, no -0.0)."""
    if not math.isfinite(v):
        raise ValueError(f"Non-finite KDL number: {v}")
    val = round(float(v), decimals)
    if val == 0.0:
        return "0.0"
    s = f"{val:.{decimals}f}".rstrip("0")
    if s.endswith("."):
        s += "0"
    if s == "-0.0":
        return "0.0"
    return s


def fmt_f4(v: float) -> str:
    return fmt_f64(v, 4)


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "mesh"


def frostbite_local_light_irradiance(
    hit_pos: tuple[float, float, float],
    hit_normal: tuple[float, float, float],
    light: dict[str, Any],
) -> tuple[float, float, float]:
    """Float64 Frostbite / KHR_lights_punctual irradiance matching V0.5开发计划.md M25."""
    if not light.get("enabled", True):
        return (0.0, 0.0, 0.0)
    lpos = tuple(light["position"])
    to_l = v3_sub(lpos, hit_pos)
    dist_sq = v3_dot(to_l, to_l)
    r = float(light["range"])
    if dist_sq >= r * r:
        return (0.0, 0.0, 0.0)
    dist = math.sqrt(dist_sq)
    if dist < 1e-9:
        return (0.0, 0.0, 0.0)
    l_dir = v3_scale(to_l, 1.0 / dist)
    nl = max(0.0, v3_dot(hit_normal, l_dir))
    if nl <= 0.0:
        return (0.0, 0.0, 0.0)
    u = dist_sq / (r * r)
    falloff = max(0.0, 1.0 - u * u)
    sr = float(light.get("source_radius", 0.05))
    atten = (falloff * falloff) / max(dist_sq, max(sr * sr, 0.01))
    spot = 1.0
    if light["kind"] == "spot":
        d_spot = v3_norm(tuple(light["direction"]))
        cos_theta = v3_dot(v3_scale(l_dir, -1.0), d_spot)
        cos_in = math.cos(math.radians(float(light["inner_cone_deg"])))
        cos_out = math.cos(math.radians(float(light["outer_cone_deg"])))
        inv_delta = 1.0 / max(cos_in - cos_out, 1e-4)
        s_t = max(0.0, min(1.0, (cos_theta - cos_out) * inv_delta))
        spot = s_t * s_t
    scale = float(light["intensity"]) * atten * spot * nl
    col = light["color"]
    return (col[0] * scale, col[1] * scale, col[2] * scale)


# ---------------------------------------------------------------------------
# Emerald Square glTF Extraction & Exact TRS Composition
# ---------------------------------------------------------------------------

def extract_emerald_instances(gltf_path: Path, asset_rel_prefix: str) -> tuple[list[dict[str, Any]], dict[int, tuple[tuple[float, float, float], tuple[float, float, float]]], dict[str, Any]]:
    """Extract all 1,030 Emerald Square mesh instances with composed parent+child TRS."""
    g = json.loads(gltf_path.read_text(encoding="utf-8"))
    scene0 = g["scenes"][g.get("scene", 0)]

    # Precompute each unique mesh's local-space AABB (across all primitives)
    mesh_local_bounds: dict[int, tuple[tuple[float, float, float], tuple[float, float, float]]] = {}
    for mi, mesh in enumerate(g["meshes"]):
        lo = [1e30, 1e30, 1e30]
        hi = [-1e30, -1e30, -1e30]
        for prim in mesh["primitives"]:
            acc = g["accessors"][prim["attributes"]["POSITION"]]
            alo, ahi = acc["min"], acc["max"]
            for k in range(3):
                lo[k] = min(lo[k], float(alo[k]))
                hi[k] = max(hi[k], float(ahi[k]))
        mesh_local_bounds[mi] = (tuple(lo), tuple(hi))

    raw_records: list[dict[str, Any]] = []
    for root_idx in scene0["nodes"]:
        rn = g["nodes"][root_idx]
        if "matrix" in rn or "mesh" in rn:
            raise RuntimeError(f"Unexpected root node structure in {gltf_path}: {rn}")
        r_t = rn.get("translation", [0.0, 0.0, 0.0])
        r_q = rn.get("rotation", [0.0, 0.0, 0.0, 1.0])
        r_s = rn.get("scale", [1.0, 1.0, 1.0])
        if any(abs(x) > 1e-12 for x in r_t) or not quat_is_identity(tuple(r_q)):
            raise RuntimeError(f"Expected pure uniform-scale root node, got T={r_t} R={r_q}")
        if abs(r_s[0] - r_s[1]) > 1e-12 or abs(r_s[0] - r_s[2]) > 1e-12 or r_s[0] <= 0.0:
            raise RuntimeError(f"Expected positive uniform root scale, got S={r_s}")
        ps = float(r_s[0])
        block_name = rn.get("name", f"root_{root_idx}")
        parent_m = mat4_from_gltf_node(rn)

        for child_idx in rn.get("children", []):
            cn = g["nodes"][child_idx]
            if cn.get("children"):
                raise RuntimeError(f"Unexpected node depth > 1 at node {child_idx} ({cn.get('name')})")
            if "matrix" in cn:
                raise RuntimeError(f"Unexpected matrix node at {child_idx} ({cn.get('name')})")
            if "mesh" not in cn:
                continue
            mi = int(cn["mesh"])
            mesh_name = g["meshes"][mi].get("name", f"mesh_{mi}")
            node_name = cn.get("name", f"node_{child_idx}")
            t_c = tuple(float(c) for c in cn.get("translation", [0.0, 0.0, 0.0]))
            q_c = quat_canonicalize(tuple(float(c) for c in cn.get("rotation", [0.0, 0.0, 0.0, 1.0])))
            s_c = tuple(float(c) for c in cn.get("scale", [1.0, 1.0, 1.0]))
            if any(c <= 0.0 or not math.isfinite(c) for c in s_c):
                raise RuntimeError(f"Non-positive scale on node {child_idx} ({node_name}): {s_c}")

            # Exact composition for uniform positive parent scale ps:
            #   M_parent * M_child * v = (ps * t_c) + quat_rotate(q_c, v * (ps * s_c))
            pos = (t_c[0] * ps, t_c[1] * ps, t_c[2] * ps)
            he = (s_c[0] * ps, s_c[1] * ps, s_c[2] * ps)
            gltf_m = mat4_mul(parent_m, mat4_from_gltf_node(cn))
            raw_records.append({
                "block_name": block_name,
                "block_slug": slugify(block_name),
                "mesh_index": mi,
                "mesh_name": mesh_name,
                "mesh_slug": slugify(mesh_name),
                "node_index": child_idx,
                "node_name": node_name,
                "position": pos,
                "rotation": q_c,
                "half_extents": he,
                "asset": f"{asset_rel_prefix}#mesh={mi}",
                "gltf_matrix": gltf_m,
            })

    # Assign deterministic sorted human-readable IDs: es_<block>_<mesh>_<seq>
    raw_records.sort(key=lambda r: (r["block_slug"], r["mesh_slug"], r["mesh_index"], r["node_name"], r["node_index"]))
    seq_counters: dict[tuple[str, str], int] = {}
    for rec in raw_records:
        key = (rec["block_slug"], rec["mesh_slug"])
        seq_counters[key] = seq_counters.get(key, 0) + 1
        rec["entity_id"] = f"es_{rec['block_slug']}_{rec['mesh_slug']}_{seq_counters[key]:03d}"

    # Verify global entity ID uniqueness
    seen_ids = {r["entity_id"] for r in raw_records}
    if len(seen_ids) != len(raw_records):
        raise RuntimeError("Duplicate generated entity ID detected!")

    return raw_records, mesh_local_bounds, g


def render_base_vlayer(
    label: str,
    gltf_rel: str,
    instances: list[dict[str, Any]],
) -> str:
    lines = [
        f"// Vectis V0.5 M24 NVIDIA ORCA Emerald Square ({label}) — Instanced Base Layer",
        "// Generated deterministically by tools/gen_v05_emerald_world.py.",
        "// Transform contract: v_world = position + rotation.rotate_vec3(v_local * half_extents)",
        f"// {len(instances)} mesh instances referencing 159 unique meshes via {gltf_rel}#mesh=<idx>.",
        "// Parent block root scale [0.01, 0.01, 0.01] (cm->m) is pre-composed into position & half_extents.",
        "schema_version 1",
    ]
    for inst in instances:
        px, py, pz = inst["position"]
        hx, hy, hz = inst["half_extents"]
        qx, qy, qz, qw = inst["rotation"]
        lines.extend([
            "",
            f'entity "{inst["entity_id"]}" {{',
            f'    asset "{inst["asset"]}"',
            f"    position x={fmt_f64(px, 9)} y={fmt_f64(py, 9)} z={fmt_f64(pz, 9)}",
            f"    half_extents x={fmt_f64(hx, 10)} y={fmt_f64(hy, 10)} z={fmt_f64(hz, 10)}",
        ])
        if not quat_is_identity(inst["rotation"]):
            lines.append(
                f"    rotation qx={fmt_f64(qx, 9)} qy={fmt_f64(qy, 9)} qz={fmt_f64(qz, 9)} qw={fmt_f64(qw, 9)}"
            )
        lines.extend([
            "    color r=1.0 g=1.0 b=1.0",
            "}",
        ])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Emerald Square Dusk Physical Local Lights (M25 / M26 / M28)
# ---------------------------------------------------------------------------

def build_emerald_dusk_lights(
    light_fixtures_data: dict[str, Any],
    dusk_instances: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build physically calibrated Emerald Square Dusk local lights from light_fixtures.json."""
    # Map (block_name, node_name) -> entity_id in base_dusk.vlayer
    node_to_eid: dict[tuple[str, str], str] = {}
    for inst in dusk_instances:
        k = (inst["block_name"], inst["node_name"])
        if k in node_to_eid:
            raise RuntimeError(f"Ambiguous (block, node_name) in EmeraldSquare_Dusk.gltf: {k}")
        node_to_eid[k] = inst["entity_id"]

    fixtures_raw = light_fixtures_data["fixtures"]
    filtered_duplicates: list[str] = []
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for f in fixtures_raw:
        if f.get("is_coincident_duplicate"):
            filtered_duplicates.append(f"{f['block']}/{f['node_name']} ({f['id']})")
            continue
        by_kind.setdefault(f["kind"], []).append(f)

    lights: list[dict[str, Any]] = []

    def resolve_eid(f: dict[str, Any]) -> str:
        k = (f["block"], f["node_name"])
        if k not in node_to_eid:
            raise RuntimeError(f"Fixture {f['id']} ({k}) has no matching entity in base_dusk.vlayer!")
        return node_to_eid[k]

    # 1. All 24 park lampposts -> es_lamp_plaza_01..24 ("point", warm golden streetlights)
    #    Order deterministically:
    #      01: Light_Lamppost_5 (M28 hero lamppost visible in dusk_lamppost_closeup!)
    #      02: Light_Lamppost2  (twin north inner-ring lamppost)
    #      03..08: remaining 6 inner-ring plaza lampposts (r < 18 m from Park center (-38.4, 38.4))
    #      09..24: 16 outer Park walkway lampposts sorted by (node_name, id)
    park_lamps = by_kind["park_lamppost"]
    if len(park_lamps) != 24:
        raise RuntimeError(f"Expected 24 park lampposts, got {len(park_lamps)}")

    def lamp_sort_key(f: dict[str, Any]) -> tuple[int, float, str]:
        nn = f["node_name"]
        if nn == M28_HERO_NODE_NAME:
            return (0, 0.0, nn)
        if nn == "Light_Lamppost2":
            return (1, 0.0, nn)
        p = f["recommended_light_position"]
        r_park = math.hypot(p[0] - (-38.4), p[2] - 38.4)
        is_inner = 2 if r_park < 18.0 else 3
        # Extract trailing numeric index for natural deterministic ordering (Lamppost3..Lamppost24)
        m = re.search(r"(\d+)$", nn)
        num = int(m.group(1)) if m else 999
        return (is_inner, float(num), nn)

    park_lamps_sorted = sorted(park_lamps, key=lamp_sort_key)
    for idx, f in enumerate(park_lamps_sorted, start=1):
        lid = f"es_lamp_plaza_{idx:02d}"
        is_hero = lid == M28_HERO_LIGHT_ID
        is_inner_ring = idx <= 8
        lights.append({
            "light_id": lid,
            "kind": "point",
            "position": [float(c) for c in f["recommended_light_position"]],
            "color": list(M28_CLEAN_COLOR if is_hero else COLOR_LAMP_WARM_GOLD),
            "intensity": M28_CLEAN_INTENSITY if is_hero else 350.0,
            "range": M28_CLEAN_RANGE if is_hero else 16.0,
            "cast_shadows": is_inner_ring,
            "shadow_bias": 0.004 if is_inner_ring else 0.002,
            "source_radius": 0.12,
            "enabled": True,
            "fixture_entity": resolve_eid(f),
            "source_fixture_id": f["id"],
            "source_kind": f["kind"],
            "source_node_name": f["node_name"],
        })

    # 2. All 15 wall sconces -> es_sconce_01..15 ("point")
    sconces = sorted(by_kind["wall_sconce"], key=lambda x: (x["block"], x["node_name"], x["id"]))
    if len(sconces) != 15:
        raise RuntimeError(f"Expected 15 wall sconces, got {len(sconces)}")
    for idx, f in enumerate(sconces, start=1):
        lights.append({
            "light_id": f"es_sconce_{idx:02d}",
            "kind": "point",
            "position": [float(c) for c in f["recommended_light_position"]],
            "color": list(COLOR_SCONCE_WARM),
            "intensity": 220.0,
            "range": 12.0,
            "cast_shadows": False,
            "shadow_bias": 0.002,
            "source_radius": 0.08,
            "enabled": True,
            "fixture_entity": resolve_eid(f),
            "source_fixture_id": f["id"],
            "source_kind": f["kind"],
            "source_node_name": f["node_name"],
        })

    # 3. All 32 street lamp poles -> es_streetlamp_01..32 ("spot" downward)
    #    The 8 central N-S avenue canyon poles (|x| < 18 m) cast shadows (fits cleanly in 4x4 spot atlas!)
    street_poles = sorted(by_kind["street_lamp_pole"], key=lambda x: (x["block"], x["node_name"], x["id"]))
    if len(street_poles) != 32:
        raise RuntimeError(f"Expected 32 street lamp poles, got {len(street_poles)}")
    for idx, f in enumerate(street_poles, start=1):
        pos = [float(c) for c in f["recommended_light_position"]]
        aim = v3_norm(tuple(float(c) for c in f["aim_direction"]))
        is_canyon_hero = abs(pos[0]) < 18.0
        lights.append({
            "light_id": f"es_streetlamp_{idx:02d}",
            "kind": "spot",
            "position": pos,
            "color": list(COLOR_STREET_SODIUM_GOLD),
            "intensity": 900.0,
            "range": 22.0,
            "direction": list(aim),
            "inner_cone_deg": 42.0,
            "outer_cone_deg": 68.0,
            "cast_shadows": is_canyon_hero,
            "shadow_bias": 0.004 if is_canyon_hero else 0.002,
            "source_radius": 0.12,
            "enabled": True,
            "fixture_entity": resolve_eid(f),
            "source_fixture_id": f["id"],
            "source_kind": f["kind"],
            "source_node_name": f["node_name"],
        })

    # 4. All 16 traffic signal lamp poles -> es_signal_lamp_01..16 ("spot" downward)
    #    The 4 central intersection signal poles (r < 15 m from origin) cast shadows.
    sig_poles = sorted(by_kind["traffic_signal_lamp_pole"], key=lambda x: (x["block"], x["node_name"], x["id"]))
    if len(sig_poles) != 16:
        raise RuntimeError(f"Expected 16 traffic signal poles, got {len(sig_poles)}")
    for idx, f in enumerate(sig_poles, start=1):
        pos = [float(c) for c in f["recommended_light_position"]]
        aim = v3_norm(tuple(float(c) for c in f["aim_direction"]))
        is_center_intersection = math.hypot(pos[0], pos[2]) < 15.0
        lights.append({
            "light_id": f"es_signal_lamp_{idx:02d}",
            "kind": "spot",
            "position": pos,
            "color": list(COLOR_STREET_SODIUM_GOLD),
            "intensity": 900.0,
            "range": 22.0,
            "direction": list(aim),
            "inner_cone_deg": 42.0,
            "outer_cone_deg": 68.0,
            "cast_shadows": is_center_intersection,
            "shadow_bias": 0.004 if is_center_intersection else 0.002,
            "source_radius": 0.12,
            "enabled": True,
            "fixture_entity": resolve_eid(f),
            "source_fixture_id": f["id"],
            "source_kind": f["kind"],
            "source_node_name": f["node_name"],
        })

    # 5. All 10 building spots -> es_bspot_01..10 ("spot")
    bspots = sorted(by_kind["building_spot"], key=lambda x: (x["block"], x["node_name"], x["id"]))
    if len(bspots) != 10:
        raise RuntimeError(f"Expected 10 building spots, got {len(bspots)}")
    for idx, f in enumerate(bspots, start=1):
        pos = [float(c) for c in f["recommended_light_position"]]
        aim = v3_norm(tuple(float(c) for c in f["aim_direction"]))
        lights.append({
            "light_id": f"es_bspot_{idx:02d}",
            "kind": "spot",
            "position": pos,
            "color": list(COLOR_ARCHITECTURAL_WARM),
            "intensity": 1200.0,
            "range": 28.0,
            "direction": list(aim),
            "inner_cone_deg": 24.0,
            "outer_cone_deg": 44.0,
            "cast_shadows": False,
            "shadow_bias": 0.003,
            "source_radius": 0.10,
            "enabled": True,
            "fixture_entity": resolve_eid(f),
            "source_fixture_id": f["id"],
            "source_kind": f["kind"],
            "source_node_name": f["node_name"],
        })

    # 6. All 4 park White Oak uplights -> es_uplight_01..04 ("spot" upward, cast_shadows #true!)
    #    Total shadow-casting spots = 8 canyon + 4 intersection + 4 uplights = 16 (exact 4x4 atlas fit!)
    uplights = sorted(by_kind["building_uplight"], key=lambda x: (x["block"], x["node_name"], x["id"]))
    if len(uplights) != 4:
        raise RuntimeError(f"Expected 4 building uplights, got {len(uplights)}")
    for idx, f in enumerate(uplights, start=1):
        pos = [float(c) for c in f["recommended_light_position"]]
        aim = v3_norm(tuple(float(c) for c in f["aim_direction"]))
        lights.append({
            "light_id": f"es_uplight_{idx:02d}",
            "kind": "spot",
            "position": pos,
            "color": list(COLOR_UPLIGHT_EMERALD_WARM),
            "intensity": 1000.0,
            "range": 24.0,
            "direction": list(aim),
            "inner_cone_deg": 28.0,
            "outer_cone_deg": 50.0,
            "cast_shadows": True,
            "shadow_bias": 0.004,
            "source_radius": 0.10,
            "enabled": True,
            "fixture_entity": resolve_eid(f),
            "source_fixture_id": f["id"],
            "source_kind": f["kind"],
            "source_node_name": f["node_name"],
        })

    # 7. All 7 building ground spots -> es_gspot_01..07 ("spot")
    gspots = sorted(by_kind["building_ground_spot"], key=lambda x: (x["block"], x["node_name"], x["id"]))
    if len(gspots) != 7:
        raise RuntimeError(f"Expected 7 building ground spots, got {len(gspots)}")
    for idx, f in enumerate(gspots, start=1):
        pos = [float(c) for c in f["recommended_light_position"]]
        aim = v3_norm(tuple(float(c) for c in f["aim_direction"]))
        lights.append({
            "light_id": f"es_gspot_{idx:02d}",
            "kind": "spot",
            "position": pos,
            "color": list(COLOR_ARCHITECTURAL_WARM),
            "intensity": 650.0,
            "range": 20.0,
            "direction": list(aim),
            "inner_cone_deg": 26.0,
            "outer_cone_deg": 48.0,
            "cast_shadows": False,
            "shadow_bias": 0.003,
            "source_radius": 0.08,
            "enabled": True,
            "fixture_entity": resolve_eid(f),
            "source_fixture_id": f["id"],
            "source_kind": f["kind"],
            "source_node_name": f["node_name"],
        })

    # 8. Selected corridor & tower light tubes (avoiding redundant perimeter clustering):
    #    - Include all 32 unique core-block tubes (KwowCoffee: 9, Sheleg: 17 incl. 4 crown tubes @ y=83m, ToyHotel: 6)
    #    - Include 8 spatially declustered EndCap avenue-vista tubes near the 4 avenue termini (|x|<16 or |z|<16),
    #      enforcing >= 10 m separation so corridor light clusters never double-stack.
    all_tubes = by_kind["light_tube"]
    core_tubes = sorted(
        [t for t in all_tubes if t["block"] in ("KwowCoffee", "Sheleg", "ToyHotel")],
        key=lambda x: (x["block"], x["node_name"], x["id"]),
    )
    endcap_candidates = sorted(
        [
            t for t in all_tubes
            if t["block"] == "EndCap"
            and (abs(t["recommended_light_position"][0]) < 16.0 or abs(t["recommended_light_position"][2]) < 16.0)
        ],
        key=lambda x: (
            min(abs(x["recommended_light_position"][0]), abs(x["recommended_light_position"][2])),
            x["node_name"],
        ),
    )
    selected_endcap: list[dict[str, Any]] = []
    for cand in endcap_candidates:
        cp = cand["recommended_light_position"]
        if all(
            v3_len(v3_sub(tuple(cp), tuple(ex["recommended_light_position"]))) >= 10.0
            for ex in selected_endcap
        ):
            selected_endcap.append(cand)
        if len(selected_endcap) == 8:
            break

    selected_tubes = core_tubes + sorted(selected_endcap, key=lambda x: (x["node_name"], x["id"]))
    for idx, f in enumerate(selected_tubes, start=1):
        pos = [float(c) for c in f["recommended_light_position"]]
        is_crown = pos[1] > 50.0  # 4 Sheleg Tower 15.55m crown tubes at y=83.07 m
        lights.append({
            "light_id": f"es_tube_{idx:02d}",
            "kind": "point",
            "position": pos,
            "color": list(COLOR_TOWER_CROWN if is_crown else COLOR_TUBE_WARM_WHITE),
            "intensity": 480.0 if is_crown else 160.0,
            "range": 26.0 if is_crown else 10.0,
            "cast_shadows": False,
            "shadow_bias": 0.002,
            "source_radius": 0.25 if is_crown else 0.12,
            "enabled": True,
            "fixture_entity": resolve_eid(f),
            "source_fixture_id": f["id"],
            "source_kind": f["kind"],
            "source_node_name": f["node_name"],
        })

    # Verify strict ID uniqueness and zero entity collision
    entity_ids = {inst["entity_id"] for inst in dusk_instances}
    light_ids = [lt["light_id"] for lt in lights]
    if len(set(light_ids)) != len(light_ids):
        raise RuntimeError("Duplicate Emerald Square light_id detected!")
    collisions = entity_ids.intersection(light_ids)
    if collisions:
        raise RuntimeError(f"ID_NAMESPACE_COLLISION between entities and lights: {sorted(collisions)[:5]}")

    summary = {
        "total_lights": len(lights),
        "point_lights": sum(1 for lt in lights if lt["kind"] == "point"),
        "spot_lights": sum(1 for lt in lights if lt["kind"] == "spot"),
        "shadow_casting_point_lights": sum(1 for lt in lights if lt["kind"] == "point" and lt["cast_shadows"]),
        "shadow_casting_spot_lights": sum(1 for lt in lights if lt["kind"] == "spot" and lt["cast_shadows"]),
        "filtered_coincident_duplicates": filtered_duplicates,
        "selected_tube_breakdown": {
            "core_blocks": len(core_tubes),
            "endcap_avenue_termini": len(selected_endcap),
        },
    }
    return lights, summary


def render_lights_vlayer(header_lines: list[str], lights: list[dict[str, Any]]) -> str:
    """Emit KDL v2 `light` layer strictly conforming to V0.5开发计划.md M25."""
    lines = list(header_lines)
    lines.append("schema_version 1")
    for lt in lights:
        px, py, pz = lt["position"]
        cr, cg, cb = lt["color"]
        lines.extend([
            "",
            f'light "{lt["light_id"]}" {{',
            f'    kind "{lt["kind"]}"',
            f"    position x={fmt_f4(px)} y={fmt_f4(py)} z={fmt_f4(pz)}",
            f"    color r={fmt_f4(cr)} g={fmt_f4(cg)} b={fmt_f4(cb)}",
            f"    intensity {fmt_f4(lt['intensity'])}",
            f"    range {fmt_f4(lt['range'])}",
        ])
        if lt["kind"] == "spot":
            dx, dy, dz = v3_norm(tuple(lt["direction"]))
            lines.extend([
                f"    direction x={fmt_f64(dx, 6)} y={fmt_f64(dy, 6)} z={fmt_f64(dz, 6)}",
                f"    inner_cone_deg {fmt_f4(lt['inner_cone_deg'])}",
                f"    outer_cone_deg {fmt_f4(lt['outer_cone_deg'])}",
            ])
        cast_tok = "#true" if lt["cast_shadows"] else "#false"
        en_tok = "#true" if lt.get("enabled", True) else "#false"
        lines.extend([
            f"    cast_shadows {cast_tok}",
            f"    shadow_bias {fmt_f4(lt['shadow_bias'])}",
            f"    source_radius {fmt_f4(lt['source_radius'])}",
            f"    enabled {en_tok}",
            f'    fixture_entity "{lt["fixture_entity"]}"',
            "}",
        ])
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Bistro Dusk Real Geometry Local Lights (M25)
# ---------------------------------------------------------------------------

def build_bistro_dusk_lights(bistro_gltf_path: Path, bistro_staging_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract real Parisian streetlamp, canopy lantern, doorway bulb, and eaves spot positions from BistroExterior."""
    g = json.loads(bistro_gltf_path.read_text(encoding="utf-8"))
    staging = json.loads(bistro_staging_path.read_text(encoding="utf-8"))
    plaza_xz = staging["street_corner_plaza"]["staging_center_xz_m"]

    wm: dict[int, list[list[float]]] = {}

    def walk(ni: int, pm: list[list[float]]) -> None:
        m = mat4_mul(pm, mat4_from_gltf_node(g["nodes"][ni]))
        wm[ni] = m
        for ch in g["nodes"][ni].get("children", []):
            walk(ch, m)

    for r in g["scenes"][g.get("scene", 0)]["nodes"]:
        walk(r, mat4_identity())

    def collect_by_mat(mat_name: str, max_span: float = 3.0) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ni, m in sorted(wm.items()):
            node = g["nodes"][ni]
            if "mesh" not in node:
                continue
            for pi, prim in enumerate(g["meshes"][node["mesh"]]["primitives"]):
                mi = prim.get("material", -1)
                if mi < 0 or g["materials"][mi].get("name", "") != mat_name:
                    continue
                acc = g["accessors"][prim["attributes"]["POSITION"]]
                lo, hi = acc["min"], acc["max"]
                cs = [
                    mat4_transform_pt(m, (cx, cy, cz), BISTRO_METRIC_SCALE)
                    for cx in (lo[0], hi[0])
                    for cy in (lo[1], hi[1])
                    for cz in (lo[2], hi[2])
                ]
                bmin = [min(c[k] for c in cs) for k in range(3)]
                bmax = [max(c[k] for c in cs) for k in range(3)]
                span = max(bmax[k] - bmin[k] for k in range(3))
                if span > max_span:
                    continue
                ctr = [0.5 * (bmin[k] + bmax[k]) for k in range(3)]
                d_plaza = math.hypot(ctr[0] - plaza_xz[0], ctr[2] - plaza_xz[1])
                out.append({
                    "node_idx": ni,
                    "node_name": node.get("name", f"node_{ni}"),
                    "ctr": ctr,
                    "bmin": bmin,
                    "bmax": bmax,
                    "d_plaza": d_plaza,
                })
        out.sort(key=lambda r: (round(r["d_plaza"], 4), r["node_idx"]))
        return out

    streetlamps = collect_by_mat("Streetlight_Support_Bulb")[:16]
    lanterns = collect_by_mat("LanternEmissive")
    canopy_bulbs = collect_by_mat("MASTER_Light_Bulb")
    eaves_spots = [
        item for item in collect_by_mat("Spotlight_Glass_Emissive")
        if item["ctr"][1] > 8.0 and item["d_plaza"] < 12.0
    ]

    lights: list[dict[str, Any]] = []

    # 1. 16 closest Parisian streetlamps -> downward warm golden spots (6 closest cast shadows)
    for idx, item in enumerate(streetlamps, start=1):
        cx, _, cz = item["ctr"]
        # Offset 0.22 m below bulb bottom to clear the decorative globe & iron finial
        ly = item["bmin"][1] - 0.22
        is_hero = idx <= 6
        lights.append({
            "light_id": f"bistro_streetlamp_{idx:02d}",
            "kind": "spot",
            "position": [cx, ly, cz],
            "color": [1.0, 0.72, 0.35],
            "intensity": 380.0,
            "range": 18.0,
            "direction": [0.0, -1.0, 0.0],
            "inner_cone_deg": 40.0,
            "outer_cone_deg": 72.0,
            "cast_shadows": is_hero,
            "shadow_bias": 0.004 if is_hero else 0.002,
            "source_radius": 0.12,
            "enabled": True,
            "fixture_entity": "bistro_exterior",
        })

    # 2. 5 hanging Bistro canopy lanterns -> warm amber point lights
    for idx, item in enumerate(lanterns, start=1):
        cx, _, cz = item["ctr"]
        ly = item["bmin"][1] - 0.14
        lights.append({
            "light_id": f"bistro_lantern_{idx:02d}",
            "kind": "point",
            "position": [cx, ly, cz],
            "color": [1.0, 0.64, 0.24],
            "intensity": 110.0,
            "range": 9.0,
            "cast_shadows": False,
            "shadow_bias": 0.002,
            "source_radius": 0.08,
            "enabled": True,
            "fixture_entity": "bistro_exterior",
        })

    # 3. 10 Bistro doorway & cornice recessed bulbs -> warm tungsten downward spots (2 doorway lights cast shadows)
    for idx, item in enumerate(canopy_bulbs, start=1):
        cx, _, cz = item["ctr"]
        ly = item["bmin"][1] - 0.12
        is_doorway = item["ctr"][1] < 3.0
        lights.append({
            "light_id": f"bistro_canopy_spot_{idx:02d}",
            "kind": "spot",
            "position": [cx, ly, cz],
            "color": [1.0, 0.76, 0.42],
            "intensity": 200.0 if is_doorway else 160.0,
            "range": 12.0,
            "direction": [0.0, -1.0, 0.0],
            "inner_cone_deg": 30.0,
            "outer_cone_deg": 58.0,
            "cast_shadows": is_doorway,
            "shadow_bias": 0.003 if is_doorway else 0.002,
            "source_radius": 0.06,
            "enabled": True,
            "fixture_entity": "bistro_exterior",
        })

    # 4. 3 west-facade upper eaves architectural flood spots aimed across the street toward Bistro facade & plaza
    facade_aim_target = (-3.0, 2.5, -1.5)
    for idx, item in enumerate(eaves_spots, start=1):
        cx, cy, cz = item["ctr"]
        aim = v3_norm(v3_sub(facade_aim_target, (cx, cy, cz)))
        pos = v3_add((cx, cy, cz), v3_scale(aim, 0.18))
        lights.append({
            "light_id": f"bistro_eaves_spot_{idx:02d}",
            "kind": "spot",
            "position": list(pos),
            "color": [1.0, 0.80, 0.50],
            "intensity": 450.0,
            "range": 24.0,
            "direction": list(aim),
            "inner_cone_deg": 28.0,
            "outer_cone_deg": 52.0,
            "cast_shadows": False,
            "shadow_bias": 0.003,
            "source_radius": 0.10,
            "enabled": True,
            "fixture_entity": "bistro_exterior",
        })

    summary = {
        "total_lights": len(lights),
        "point_lights": sum(1 for lt in lights if lt["kind"] == "point"),
        "spot_lights": sum(1 for lt in lights if lt["kind"] == "spot"),
        "shadow_casting_lights": sum(1 for lt in lights if lt["cast_shadows"]),
    }
    return lights, summary


# ---------------------------------------------------------------------------
# Ray-Triangle Verification for Emerald Square M28 & Scene Probes
# ---------------------------------------------------------------------------

def verify_emerald_m28_and_queries(
    dusk_gltf: dict[str, Any],
    dusk_bin_path: Path,
    dusk_instances: list[dict[str, Any]],
    dusk_lights: list[dict[str, Any]],
    cameras_data: dict[str, Any],
) -> dict[str, Any]:
    """Ray-triangle verify M28 es_lamp_plaza_01 ground probe & scene probes on real EmeraldSquare_Dusk geometry."""
    buf = dusk_bin_path.read_bytes()
    cams_by_id = {c["id"]: c for c in cameras_data["fixed_cameras"]}
    cam_lamp = cams_by_id[M28_PROBE_VIEW]
    eye = tuple(float(x) for x in cam_lamp["eye"])
    tgt = tuple(float(x) for x in cam_lamp["target"])
    fov = float(cam_lamp["fov_y_deg"])
    w, h = 1920, 1080

    # Locate hero light & verify projection into dusk_lamppost_closeup
    hero_light = next(lt for lt in dusk_lights if lt["light_id"] == M28_HERO_LIGHT_ID)
    hero_pos = tuple(hero_light["position"])
    hero_px_x, hero_px_y, hero_depth_m = project_point_vectis(hero_pos, eye, tgt, fov, w, h)
    if not (0.0 <= hero_px_x < w and 0.0 <= hero_px_y < h and hero_depth_m > 0.1):
        raise RuntimeError(
            f"{M28_HERO_LIGHT_ID} projected out of frame in {M28_PROBE_VIEW}: ({hero_px_x}, {hero_px_y}, z={hero_depth_m})"
        )

    # Collect nearby primitives around dusk_lamppost_closeup for exact ray-triangle testing
    nearby_prims: list[dict[str, Any]] = []
    grass_near_xz: list[tuple[float, float]] = []
    for inst in dusk_instances:
        mi = inst["mesh_index"]
        mesh = dusk_gltf["meshes"][mi]
        pos = inst["position"]
        q = inst["rotation"]
        he = inst["half_extents"]
        if mesh["name"] == "Grass_HighPoly_24":
            # Extract grass vertex XZ inside the Park walkway neighborhood to verify bare sand clearance
            prim = mesh["primitives"][0]
            acc = dusk_gltf["accessors"][prim["attributes"]["POSITION"]]
            bv = dusk_gltf["bufferViews"][acc["bufferView"]]
            off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            arr = array.array("f")
            arr.frombytes(buf[off : off + acc["count"] * 12])
            if sys.byteorder != "little":
                arr.byteswap()
            m = mat4_from_trs(pos, q, he)
            m00, m01, m02, px0 = m[0]
            m20, m21, m22, pz0 = m[2]
            for i in range(0, len(arr), 3):
                vx, vy, vz = arr[i], arr[i + 1], arr[i + 2]
                wx = m00 * vx + m01 * vy + m02 * vz + px0
                if -41.0 <= wx <= -34.0:
                    wz = m20 * vx + m21 * vy + m22 * vz + pz0
                    if 45.0 <= wz <= 54.0:
                        grass_near_xz.append((wx, wz))
            continue

        for pi, prim in enumerate(mesh["primitives"]):
            acc = dusk_gltf["accessors"][prim["attributes"]["POSITION"]]
            bmin, bmax = transform_local_bounds_to_world_rotated(
                tuple(acc["min"]), tuple(acc["max"]), pos, he, q
            )
            if bmax[0] < -52.0 or bmin[0] > -20.0 or bmax[2] < 32.0 or bmin[2] > 66.0:
                continue
            mat_idx = prim["material"]
            nearby_prims.append({
                "entity_id": inst["entity_id"],
                "node_name": inst["node_name"],
                "mesh_name": mesh["name"],
                "prim_idx": pi,
                "mat_name": dusk_gltf["materials"][mat_idx]["name"],
                "pos": pos,
                "q": q,
                "he": he,
                "prim": prim,
                "bmin": bmin,
                "bmax": bmax,
            })

    tri_cache: dict[tuple[str, int], tuple[list[tuple[float, float, float]], tuple[int, ...]]] = {}

    def get_prim_tris(rec: dict[str, Any]) -> tuple[list[tuple[float, float, float]], tuple[int, ...]]:
        key = (rec["entity_id"], rec["prim_idx"])
        cached = tri_cache.get(key)
        if cached is not None:
            return cached
        prim = rec["prim"]
        acc = dusk_gltf["accessors"][prim["attributes"]["POSITION"]]
        bv = dusk_gltf["bufferViews"][acc["bufferView"]]
        stride = bv.get("byteStride", 12)
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        unpack = struct.Struct("<fff").unpack_from
        pos, he, q = rec["pos"], rec["he"], rec["q"]
        verts = [
            transform_vectis_point(unpack(buf, off + i * stride), pos, he, q)
            for i in range(acc["count"])
        ]
        iacc = dusk_gltf["accessors"][prim["indices"]]
        ibv = dusk_gltf["bufferViews"][iacc["bufferView"]]
        ioff = ibv.get("byteOffset", 0) + iacc.get("byteOffset", 0)
        icnt = iacc["count"]
        fmt = {5125: f"<{icnt}I", 5123: f"<{icnt}H"}[iacc["componentType"]]
        inds = struct.unpack_from(fmt, buf, ioff)
        tri_cache[key] = (verts, inds)
        return verts, inds

    def raycast_nearby(
        orig: tuple[float, float, float],
        d: tuple[float, float, float],
        max_t: float = 50.0,
    ) -> dict[str, Any] | None:
        dn = v3_norm(d)
        inv_d = tuple(1.0 / c if abs(c) > 1e-12 else 1e30 for c in dn)
        best_t = max_t
        best: dict[str, Any] | None = None
        for rec in nearby_prims:
            if not ray_aabb(orig, inv_d, rec["bmin"], rec["bmax"], best_t):
                continue
            verts, inds = get_prim_tris(rec)
            for ti in range(len(inds) // 3):
                t = ray_tri(orig, dn, verts[inds[3 * ti]], verts[inds[3 * ti + 1]], verts[inds[3 * ti + 2]], best_t)
                if t is not None:
                    best_t = t
                    best = {
                        "distance_m": t,
                        "hit_xyz": v3_add(orig, v3_scale(dn, t)),
                        "entity_id": rec["entity_id"],
                        "node_name": rec["node_name"],
                        "mesh_name": rec["mesh_name"],
                        "mat_name": rec["mat_name"],
                        "submesh_index": rec["prim_idx"],
                    }
        return best

    # Verify M28 ground probe pixel + 9x9 uniform patch
    px, py = M28_PROBE_PIXEL
    center_dir = pixel_ray_vectis(px, py, eye, tgt, fov, w, h)
    hit0 = raycast_nearby(eye, center_dir, max_t=40.0)
    if hit0 is None or hit0["mat_name"] != "trampled_sand":
        raise RuntimeError(f"M28 probe ({px},{py}) expected trampled_sand ground hit, got {hit0}")
    for dy in (-4, 0, 4):
        for dx in (-4, 0, 4):
            if dx == 0 and dy == 0:
                continue
            rdir = pixel_ray_vectis(px + dx, py + dy, eye, tgt, fov, w, h)
            hh = raycast_nearby(eye, rdir, max_t=40.0)
            if hh is None or hh["entity_id"] != hit0["entity_id"] or hh["mat_name"] != hit0["mat_name"]:
                raise RuntimeError(f"M28 probe ({px},{py}) patch non-uniform at ({px+dx},{py+dy}): {hh}")

    hit_xyz = hit0["hit_xyz"]
    min_grass_clr = min(math.hypot(hit_xyz[0] - gx, hit_xyz[2] - gz) for gx, gz in grass_near_xz)
    if min_grass_clr < 1.0:
        raise RuntimeError(f"M28 probe too close to Grass_HighPoly_24 blades: {min_grass_clr:.3f} m")

    # Verify unobstructed line of sight from hit_xyz to es_lamp_plaza_01 (shadow_factor = 1.0)
    to_hero = v3_sub(hero_pos, hit_xyz)
    dist_hero = v3_len(to_hero)
    occ_hero = raycast_nearby(
        v3_add(hit_xyz, (0.0, 0.02, 0.0)),
        v3_norm(to_hero),
        max_t=dist_hero - hero_light["source_radius"] - hero_light["shadow_bias"],
    )
    if occ_hero is not None:
        raise RuntimeError(f"M28 probe occluded from {M28_HERO_LIGHT_ID}: {occ_hero}")

    # Evaluate float64 local-light irradiance contributions across ALL 148 Dusk lights (clean & fault)
    def rank_lights(lights_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        tot_luma = 0.0
        for lt in lights_list:
            rgb = frostbite_local_light_irradiance(hit_xyz, (0.0, 1.0, 0.0), lt)
            luma = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            if luma <= 1e-9:
                continue
            # Check shadow visibility if shadow-casting
            sh = 1.0
            if lt["cast_shadows"]:
                to_l = v3_sub(tuple(lt["position"]), hit_xyz)
                dl = v3_len(to_l)
                occ = raycast_nearby(
                    v3_add(hit_xyz, (0.0, 0.02, 0.0)),
                    v3_norm(to_l),
                    max_t=max(dl - lt["source_radius"] - lt["shadow_bias"], 0.001),
                )
                sh = 0.0 if occ is not None else 1.0
            eff_rgb = (rgb[0] * sh, rgb[1] * sh, rgb[2] * sh)
            eff_luma = luma * sh
            tot_luma += eff_luma
            rows.append({
                "light_id": lt["light_id"],
                "distance_m": round(v3_len(v3_sub(tuple(lt["position"]), hit_xyz)), 4),
                "shadow_factor": sh,
                "irradiance_rgb": [round(c, 6) for c in eff_rgb],
                "luma": eff_luma,
            })
        rows.sort(key=lambda r: -r["luma"])
        for r in rows:
            r["contribution_share"] = round(r["luma"] / tot_luma, 6) if tot_luma > 0.0 else 0.0
            del r["luma"]
        return rows

    clean_rank = rank_lights(dusk_lights)
    if not clean_rank or clean_rank[0]["light_id"] != M28_HERO_LIGHT_ID:
        raise RuntimeError(f"Expected {M28_HERO_LIGHT_ID} dominant in clean state, got {clean_rank[:3]}")
    if clean_rank[0]["contribution_share"] < 0.65:
        raise RuntimeError(f"{M28_HERO_LIGHT_ID} clean share too low: {clean_rank[0]}")

    fault_lights = [
        {**lt, "intensity": M28_FAULT_INTENSITY, "color": list(M28_FAULT_COLOR)}
        if lt["light_id"] == M28_HERO_LIGHT_ID
        else lt
        for lt in dusk_lights
    ]
    fault_rank = rank_lights(fault_lights)
    if not fault_rank or fault_rank[0]["light_id"] != M28_HERO_LIGHT_ID or fault_rank[0]["contribution_share"] < 0.90:
        raise RuntimeError(f"{M28_HERO_LIGHT_ID} fault dominance check failed: {fault_rank[:3]}")

    # Also verify a direct lamppost pole pick in dusk_lamppost_closeup (px=1260, py=880 hits Light_Lamppost_5)
    pole_px = (1260, 880)
    pole_dir = pixel_ray_vectis(pole_px[0], pole_px[1], eye, tgt, fov, w, h)
    pole_hit = raycast_nearby(eye, pole_dir, max_t=30.0)
    if pole_hit is None or pole_hit["node_name"] != M28_HERO_NODE_NAME:
        raise RuntimeError(f"Expected lamppost body probe {pole_px} to hit {M28_HERO_NODE_NAME}, got {pole_hit}")

    return {
        "schema_version": 1,
        "resolution": [w, h],
        "m28_lamp_ground_pick": {
            "view": M28_PROBE_VIEW,
            "width": w,
            "height": h,
            "x": px,
            "y": py,
            "entity_id": hit0["entity_id"],
            "node_name": hit0["node_name"],
            "expected_material_name": hit0["mat_name"],
            "expected_submesh_index": hit0["submesh_index"],
            "world_hit_xyz": [round(c, 6) for c in hit_xyz],
            "ray_origin": [round(c, 6) for c in eye],
            "ray_direction": [round(c, 6) for c in center_dir],
            "distance_m": round(hit0["distance_m"], 4),
            "uniform_patch_verified_px": 9,
            "grass_highpoly_clearance_m": round(min_grass_clr, 3),
            "dominant_local_light_id": M28_HERO_LIGHT_ID,
            "dominant_fixture_entity": hero_light["fixture_entity"],
            "dominant_light_position": [round(c, 4) for c in hero_pos],
            "dominant_light_screen_px": [round(hero_px_x, 2), round(hero_px_y, 2)],
            "dominant_light_depth_m": round(hero_depth_m, 3),
            "dominant_light_distance_m": round(dist_hero, 4),
            "expected_shadow_factor": 1.0,
            "expected_clean": {
                "layer": "lights_dusk",
                "intensity": M28_CLEAN_INTENSITY,
                "color": list(M28_CLEAN_COLOR),
                "range": M28_CLEAN_RANGE,
                "dominant_share": clean_rank[0]["contribution_share"],
                "top_contributors": clean_rank[:8],
            },
            "expected_fault": {
                "layer": "m28_lamp_fault_override",
                "intensity": M28_FAULT_INTENSITY,
                "color": list(M28_FAULT_COLOR),
                "range": M28_CLEAN_RANGE,
                "dominant_share": fault_rank[0]["contribution_share"],
                "top_contributors": fault_rank[:8],
            },
        },
        "m28_lamppost_fixture_pick": {
            "view": M28_PROBE_VIEW,
            "width": w,
            "height": h,
            "x": pole_px[0],
            "y": pole_px[1],
            "entity_id": pole_hit["entity_id"],
            "node_name": pole_hit["node_name"],
            "expected_material_name": pole_hit["mat_name"],
            "world_hit_xyz": [round(c, 6) for c in pole_hit["hit_xyz"]],
            "distance_m": round(pole_hit["distance_m"], 4),
            "associated_light_id": M28_HERO_LIGHT_ID,
        },
        "spatial_queries": [
            {
                "kind": "region",
                "description": "Park inner plaza surrounding es_lamp_plaza_01 (Light_Lamppost_5) and White_Oak_13",
                "region": {
                    "min": {"x": -46.0, "y": -0.5, "z": 40.0},
                    "max": {"x": -30.0, "y": 6.0, "z": 58.0},
                },
            },
            {
                "kind": "region",
                "description": "Central 4-way intersection & Sheleg Tower base",
                "region": {
                    "min": {"x": -18.0, "y": -1.0, "z": -18.0},
                    "max": {"x": 18.0, "y": 12.0, "z": 18.0},
                },
            },
        ],
    }


# ---------------------------------------------------------------------------
# Cameras, Flythrough Track, Launcher, Docs Renderers
# ---------------------------------------------------------------------------

def build_views_json(cameras_data: dict[str, Any], order: list[str], channels: list[str]) -> list[dict[str, Any]]:
    by_id = {c["id"]: c for c in cameras_data["fixed_cameras"]}
    out: list[dict[str, Any]] = []
    for cid in order:
        c = by_id[cid]
        out.append({
            "name": c["id"],
            "width": 1920,
            "height": 1080,
            "perspective_camera": {
                "eye": [round(float(x), 4) for x in c["eye"]],
                "target": [round(float(x), 4) for x in c["target"]],
                "up": [round(float(x), 4) for x in c["up"]],
                "fov_y_deg": round(float(c["fov_y_deg"]), 4),
                "near": 0.1,
                "far": 1000.0,
            },
            "channels": list(channels),
        })
    return out


def build_flythrough_track(
    cameras_data: dict[str, Any],
    dusk_gltf: dict[str, Any],
    dusk_instances: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build 25-waypoint Emerald Square flythrough track matching descent_track.json & bench.rs::CameraTrack."""
    emb = cameras_data["embedded_flythrough"]
    raw_wps = emb["waypoints"]
    if len(raw_wps) != 25:
        raise RuntimeError(f"Expected 25 embedded flythrough waypoints, got {len(raw_wps)}")

    # Compute building obstacle AABB for Building_Toy_31 to verify waypoint 24 overhang clearance
    toy_aabb: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    for inst in dusk_instances:
        if inst["node_name"] == "Building_Toy_31":
            lo = [1e30, 1e30, 1e30]
            hi = [-1e30, -1e30, -1e30]
            for prim in dusk_gltf["meshes"][inst["mesh_index"]]["primitives"]:
                acc = dusk_gltf["accessors"][prim["attributes"]["POSITION"]]
                b0, b1 = transform_local_bounds_to_world_rotated(
                    tuple(acc["min"]), tuple(acc["max"]), inst["position"], inst["half_extents"], inst["rotation"]
                )
                for k in range(3):
                    lo[k] = min(lo[k], b0[k])
                    hi[k] = max(hi[k], b1[k])
            toy_aabb = (tuple(lo), tuple(hi))
            break
    if toy_aabb is None:
        raise RuntimeError("Building_Toy_31 not found in EmeraldSquare_Dusk.gltf")

    def point_to_aabb_dist(pt: tuple[float, float, float], bmin: tuple[float, float, float], bmax: tuple[float, float, float]) -> float:
        d2 = 0.0
        for k in range(3):
            if pt[k] < bmin[k]:
                d2 += (bmin[k] - pt[k]) ** 2
            elif pt[k] > bmax[k]:
                d2 += (pt[k] - bmax[k]) ** 2
        return math.sqrt(d2)

    fov_y = round(float(emb["native_fov_y_deg"]), 4)
    waypoints: list[dict[str, Any]] = []
    n_wps = len(raw_wps)
    for idx, wp in enumerate(raw_wps):
        eye = [round(float(c), 4) for c in wp["eye"]]
        fwd = tuple(float(c) for c in wp["forward"])
        target = [round(float(c), 4) for c in wp["target_25m"]]
        up = [0.0, 1.0, 0.0]
        min_clr = round(float(wp["min_obstacle_clearance_m"]), 3)
        note = None
        if idx == 24:
            # Gently shift waypoint 24 away from Building_Toy_31 corner overhang (z >= 9.58 m)
            # toward East-West Avenue centerline while preserving look direction.
            eye = [13.5, 1.25, 8.5]
            fn = v3_norm(fwd)
            target = [round(eye[k] + 25.0 * fn[k], 4) for k in range(3)]
            toy_clr = point_to_aabb_dist(tuple(eye), toy_aabb[0], toy_aabb[1])
            if toy_clr < 1.0:
                raise RuntimeError(f"Adjusted waypoint 24 clearance from Building_Toy_31 too small: {toy_clr:.3f} m")
            min_clr = round(toy_clr, 3)
            note = "Gently adjusted from raw FBX [13.7667, 1.1073, 9.9283] to clear Building_Toy_31 corner overhang (+1.075 m)."

        entry: dict[str, Any] = {
            "index": idx,
            "t_norm": round(idx / float(n_wps - 1), 6),
            "eye": eye,
            "target": target,
            "up": up,
            "fov_y_deg": fov_y,
            "near": 0.1,
            "far": 1000.0,
            "min_clearance_m": min_clr,
            "zone": wp["zone"],
        }
        if note is not None:
            entry["adjustment_note"] = note
        waypoints.append(entry)

    return {
        "schema_version": 1,
        "name": "emerald_square_flythrough_track",
        "description": "25-waypoint smooth city flythrough extracted from NVIDIA ORCA EmeraldSquare_Dusk.fbx Take 001 (64.17 s, 238.9 m arc) with waypoint 24 overhang-cleared for 1080p and 1440p cold/warm benchmarks.",
        "interpolation": "catmull_rom_centripetal",
        "source_anim_stack": emb["anim_stack"],
        "benchmark_resolutions": [[1920, 1080], [2560, 1440]],
        "default_frames": 241,
        "waypoints": waypoints,
    }


def render_emerald_vworld(mode: str) -> str:
    if mode == "day":
        return (
            "// Vectis V0.5 M24 NVIDIA ORCA Emerald Square (Day) World\n"
            "// Generated deterministically by tools/gen_v05_emerald_world.py.\n"
            "// 1,030 instanced entities referencing 159 unique meshes via EmeraldSquare_Day.gltf#mesh=<idx>.\n"
            f"// Sun azimuth={ES_DAY_SUN_AZ_DEG} elevation={ES_DAY_SUN_EL_DEG} matches EmeraldSquare_Day.fbx directional light.\n"
            "schema_version 1\n"
            "chunk_size 256.0\n"
            'units "meters"\n'
            "\n"
            "lighting {\n"
            f"    sun_angle azimuth={ES_DAY_SUN_AZ_DEG} elevation={ES_DAY_SUN_EL_DEG}\n"
            "}\n"
            "\n"
            "layers {\n"
            '    layer "base_day" path="layers/base_day.vlayer"\n'
            "}\n"
        )
    if mode == "dusk":
        return (
            "// Vectis V0.5 M24/M25 NVIDIA ORCA Emerald Square (Dusk) World\n"
            "// Generated deterministically by tools/gen_v05_emerald_world.py.\n"
            "// 1,030 instanced entities (KHR_materials_emissive_strength=5.0) + 148 calibrated physical local lights.\n"
            f"// Sun elevation={ES_DUSK_SUN_EL_DEG} zeroes direct daylight so night_sky.hdr IBL + local lights drive the dusk look.\n"
            "schema_version 1\n"
            "chunk_size 256.0\n"
            'units "meters"\n'
            "\n"
            "lighting {\n"
            f"    sun_angle azimuth={ES_DUSK_SUN_AZ_DEG} elevation={ES_DUSK_SUN_EL_DEG}\n"
            "}\n"
            "\n"
            "layers {\n"
            '    layer "base_dusk" path="layers/base_dusk.vlayer"\n'
            '    layer "lights_dusk" path="layers/lights_dusk.vlayer"\n'
            "}\n"
        )
    if mode == "dusk_m28_fault":
        return (
            "// Vectis V0.5 M28 NVIDIA ORCA Emerald Square (Dusk + Pre-seeded Local Light Fault) World\n"
            "// Generated deterministically by tools/gen_v05_emerald_world.py.\n"
            "// Overlays m28_lamp_fault_override.vlayer onto world_dusk.vworld so es_lamp_plaza_01 becomes\n"
            "// harsh overexposed green (intensity=2500.0, color=(0.10, 1.00, 0.15)) in dusk_lamppost_closeup.\n"
            "schema_version 1\n"
            "chunk_size 256.0\n"
            'units "meters"\n'
            "\n"
            "lighting {\n"
            f"    sun_angle azimuth={ES_DUSK_SUN_AZ_DEG} elevation={ES_DUSK_SUN_EL_DEG}\n"
            "}\n"
            "\n"
            "layers {\n"
            '    layer "base_dusk" path="layers/base_dusk.vlayer"\n'
            '    layer "lights_dusk" path="layers/lights_dusk.vlayer"\n'
            '    layer "m28_lamp_fault_override" path="layers/m28_lamp_fault_override.vlayer"\n'
            "}\n"
        )
    raise ValueError(f"Unknown mode: {mode}")


def render_m28_fault_override_vlayer() -> str:
    return (
        "// Vectis V0.5 M28 Pre-seeded Local Light Fault Override Layer\n"
        "// Overrides ONLY es_lamp_plaza_01 (Park Light_Lamppost_5, visible in dusk_lamppost_closeup)\n"
        "// from warm golden 420 cd to harsh overexposed green 2500 cd.\n"
        "// Removing this override restores lights_dusk.vlayer with zero geometry/texture/chunk rewrites.\n"
        "schema_version 1\n"
        "\n"
        f'override "{M28_HERO_LIGHT_ID}" {{\n'
        f"    intensity {M28_FAULT_INTENSITY:.1f}\n"
        f"    color r={M28_FAULT_COLOR[0]:.2f} g={M28_FAULT_COLOR[1]:.2f} b={M28_FAULT_COLOR[2]:.2f}\n"
        "}\n"
    )


def render_bistro_dusk_vworld() -> str:
    return (
        "// Vectis V0.5 M25 Bistro Exterior + Street-Corner LookDev Dusk Local Lights World\n"
        "// Generated deterministically by tools/gen_v05_emerald_world.py.\n"
        "// Reuses untouched V0.4 layers/base_bistro.vlayer and layers 34 real Parisian streetlamps/lanterns on top.\n"
        "schema_version 1\n"
        "chunk_size 256.0\n"
        'units "meters"\n'
        "\n"
        "lighting {\n"
        f"    sun_angle azimuth={BISTRO_DUSK_SUN_AZ_DEG} elevation={BISTRO_DUSK_SUN_EL_DEG}\n"
        "}\n"
        "\n"
        "layers {\n"
        '    layer "base_bistro" path="layers/base_bistro.vlayer"\n'
        '    layer "lights_bistro" path="layers/lights_bistro.vlayer"\n'
        "}\n"
    )


def render_view_v05_cmd() -> str:
    lines = [
        "@echo off",
        "setlocal",
        'pushd "%~dp0..\\.." || exit /b 1',
        'set "PATH=%USERPROFILE%\\.cargo\\bin;%PATH%"',
        'set "VECTIS=target\\release\\vectis.exe"',
        'set "MODE=day"',
        'set "CHECK="',
        'set "EXTRA="',
        "",
        ":parse_args",
        'if "%~1"=="" goto args_done',
        'if /I "%~1"=="day" (',
        '    set "MODE=day"',
        "    shift",
        "    goto parse_args",
        ")",
        'if /I "%~1"=="dusk" (',
        '    set "MODE=dusk"',
        "    shift",
        "    goto parse_args",
        ")",
        'if /I "%~1"=="--smoke" (',
        '    set "CHECK=--hidden --smoke-frames 10"',
        "    shift",
        "    goto parse_args",
        ")",
        'set "EXTRA=%EXTRA% %~1"',
        "shift",
        "goto parse_args",
        "",
        ":args_done",
        'if /I "%MODE%"=="dusk" (',
        '    set "WORLD=examples\\emerald_square\\world_dusk.vworld"',
        '    set "BUILD=out\\v05-emerald-dusk-view-cache"',
        '    set "HDRI=artifacts\\emerald_square\\source\\EmeraldSquare_v4_1\\EmeraldSquare_v4_1\\night_sky.hdr"',
        '    set "EYE=-38.4,2.0,62.0"',
        '    set "TARGET=-35.0,4.5,48.0"',
        '    set "FOV=48.0"',
        f'    set "SUN={ES_DUSK_SUN_AZ_DEG},{ES_DUSK_SUN_EL_DEG}"',
        '    set "V05_FLAGS=--soft-shadows --local-shadows"',
        ") else (",
        '    set "WORLD=examples\\emerald_square\\world_day.vworld"',
        '    set "BUILD=out\\v05-emerald-day-view-cache"',
        '    set "HDRI=artifacts\\emerald_square\\source\\EmeraldSquare_v4_1\\EmeraldSquare_v4_1\\symmetrical_garden_4k.hdr"',
        '    set "EYE=-16.0,2.2,3.0"',
        '    set "TARGET=18.0,10.0,-14.0"',
        '    set "FOV=48.0"',
        f'    set "SUN={ES_DAY_SUN_AZ_DEG},{ES_DAY_SUN_EL_DEG}"',
        '    set "V05_FLAGS=--soft-shadows"',
        ")",
        "",
        'if not exist "%VECTIS%" (',
        "    cargo build --locked --release -p vectis-cli",
        "    if errorlevel 1 goto failed",
        ")",
        "",
        '"%VECTIS%" --no-debug-layer city view --world "%WORLD%" --build-dir "%BUILD%" ^',
        "    --width 1600 --height 900 ^",
        '    --eye %EYE% --target %TARGET% --fov %FOV% --sun %SUN% ^',
        "    --move-scale 0.30 --gpu-budget 10737418240 --cpu-budget 8589934592 ^",
        '    --physical-sky --shadows --fxaa --hdri "%HDRI%" %V05_FLAGS% %CHECK% %EXTRA%',
        "if errorlevel 1 goto failed",
        "popd",
        "exit /b 0",
        "",
        ":failed",
        "echo Vectis V0.5 Emerald Square viewport could not start. Check the messages above.",
        "if not defined CHECK pause",
        "popd",
        "exit /b 1",
    ]
    return "\r\n".join(lines) + "\r\n"


def render_emerald_readme(
    day_count: int,
    dusk_count: int,
    dusk_light_summary: dict[str, Any],
    bistro_light_summary: dict[str, Any],
    aabb_info: dict[str, Any],
    queries: dict[str, Any],
) -> str:
    m28 = queries["m28_lamp_ground_pick"]
    return f"""# Emerald Square · V0.5 千万级实景昼夜与多局部光源演示场景

[Agent 光照追源流程](AGENTS.md) · [资产与校验说明](../../artifacts/emerald_square/README.md) · [物理灯具真值](../../artifacts/emerald_square/light_fixtures.json) · [相机与轨迹真值](../../artifacts/emerald_square/cameras_and_staging.json)

> **场景署名与许可**：NVIDIA ORCA Emerald Square v4.1（Nicholas Hull / Kate Anderson / Nir Benty，植被来自 SpeedTree，HDRI 来自 HDRI Haven，**CC BY-NC-SA 3.0 非商业许可**）。全部 `.vworld` / `.vlayer` / 机位 / 漫游轨迹 / 探针均由 [`tools/gen_v05_emerald_world.py`](../../tools/gen_v05_emerald_world.py) 离线确定性生成并几何复验。

## 1. 引擎原生 `#mesh=<idx>` 实例化与世界尺度

Emerald Square 原始 glTF 场景图包含 `5`（Day）/ `6`（Dusk）个顶层街区根节点（均带 `scale = [0.01, 0.01, 0.01]` 厘米转米缩放）与 `1,030` 个纯 TRS 叶子网格实例（共享 `159` 个唯一网格、`2,695,054` 唯一三角形 → **`10,046,405` 实例三角形**，零负缩放、零 `matrix` 节点）：

- **实体实例化**：[layers/base_day.vlayer](layers/base_day.vlayer)（`{day_count}` 实体）与 [layers/base_dusk.vlayer](layers/base_dusk.vlayer)（`{dusk_count}` 实体）通过 `EmeraldSquare_{{Day,Dusk}}.gltf#mesh=<idx>` 引用 159 个唯一网格，父节点 `0.01` 缩放已预合成进每个实体的 `position` 与 `half_extents`，旋转采用规范化单位四元数 `rotation qx=... qy=... qz=... qw=...`，统一中性染色 `color r=1.0 g=1.0 b=1.0`。
- **世界包围盒精度复核**：
  - Day 实测包围盒误差：**`{aabb_info['day_max_err_mm']:.4f} mm`**（`< 1 mm` 门槛，`[-115.118, -4.928, -115.109]` .. `[115.018, 108.251, 115.059]`）。
  - Dusk 实测包围盒误差：**`{aabb_info['dusk_max_err_mm']:.4f} mm`**（`< 1 mm` 门槛）。
- **显存与预算基线**：336/339 张 RGBA8 贴图含完整 Mip 占约 `6.19 GiB` 显存（CPU 侧解压缩贴图+几何工作集约 `4.48 GiB`），运行与烘焙验证请传递 `--gpu-budget 10737418240 --cpu-budget 8589934592`（`10 GiB` GPU / `8 GiB` CPU）。

## 2. 分层 KDL 局部光源布设（M25 / M26 / M28）

[layers/lights_dusk.vlayer](layers/lights_dusk.vlayer) 从 `artifacts/emerald_square/light_fixtures.json` 精确布设 **`{dusk_light_summary['total_lights']}`** 盏物理局部光源（已过滤重复灯管 `ToyHotel/Light_Tube36`；`{dusk_light_summary['point_lights']}` 盏点光源 + `{dusk_light_summary['spot_lights']}` 盏聚光灯）：

| 光源组 | ID 前缀 | 数量 | 类型 | 投射阴影 | 说明 |
| --- | --- | ---: | --- | ---: | --- |
| 公园路灯 | `es_lamp_plaza_01..24` | 24 | `point` | 8（内环） | 暖金路灯；`es_lamp_plaza_01`（`Light_Lamppost_5`，`420 cd`、`18 m`）为 M28 主灯 |
| 建筑壁灯 | `es_sconce_01..15` | 15 | `point` | 0 | ToyHotel（12）与 KwowCoffee（3）沿街暖色壁灯 |
| 街道悬臂路灯 | `es_streetlamp_01..32` | 32 | `spot` | 8（南北峡谷） | 向下聚光灯（`42°/68°`、`900 cd`、`22 m`） |
| 路口信号路灯 | `es_signal_lamp_01..16` | 16 | `spot` | 4（中心路口） | 向下聚光灯（`42°/68°`、`900 cd`、`22 m`） |
| 建筑与公园射灯 | `es_bspot_01..10` | 10 | `spot` | 0 | 公园四角景观射灯 + Sheleg 46.6 m 退台仰射灯 |
| 古树仰照灯 | `es_uplight_01..04` | 4 | `spot` | 4（全投影） | 环绕中心 `White_Oak_13` 的 4 盏对称向心仰照灯 |
| 地面洗墙射灯 | `es_gspot_01..07` | 7 | `spot` | 0 | KwowCoffee / Sheleg / ToyHotel 街角洗墙射灯 |
| 建筑长廊与塔冠灯管 | `es_tube_01..40` | 40 | `point` | 0 | 32 盏核心街区灯管（含 Sheleg 83 m 塔冠 4 盏）+ 8 盏去重 EndCap 轴线端景灯管 |

> **阴影槽配比**：共 `{dusk_light_summary['shadow_casting_spot_lights']}` 盏投射阴影聚光灯（恰好装满 M26 非 DXR `4×4` 16 槽 Spot 阴影图集）与 `{dusk_light_summary['shadow_casting_point_lights']}` 盏投射阴影内环公园点光源（DXR 1.1 全支持，非 DXR 自动上报点光源降级信息）。同脚本还为 Bistro 街角额外生成 `examples/bistro_lookdev/world_dusk_lights.vworld` 与 `lights_bistro.vlayer`（`{bistro_light_summary['total_lights']}` 盏实景街灯/灯笼，零改动 V0.4 `world.vworld`）。

## 3. 固定机位、漫游轨迹与 M28 故障探针

- 固定机位：[views_day.json](views_day.json) 与 [views_dusk.json](views_dusk.json)（6 个 `1920×1080` 无遮挡机位，`near = 0.1 m`、`far = 1000.0 m`：`overview`、`central_plaza`、`street_canyon`、`dusk_lamppost_closeup`、`park_foliage_architecture`、`sheleg_tower_dusk`）。
- 漫游轨迹：[flythrough_track.json](flythrough_track.json)（25 路点平滑轨迹，兼容 `vectis city bench --track`，24 号终点已微调至 `[13.5, 1.25, 8.5]` 以避开 `Building_Toy_31` 入口挑檐，净空 `1.075 m`）。
- M28 故障探针（[queries.json](queries.json)）：机位 `dusk_lamppost_closeup` 像素 **`({m28['x']}, {m28['y']})`** 命中开阔砂地步道 `trampled_sand`（`{m28['world_hit_xyz']}`，距 `Grass_HighPoly_24` 净空 `{m28['grass_highpoly_clearance_m']} m`），与 `es_lamp_plaza_01`（画面位置 `{m28['dominant_light_screen_px']}`）直视无遮挡（`shadow_factor = 1.0`），正常态贡献占比 **`{m28['expected_clean']['dominant_share']*100:.1f}%`**，故障态（`intensity = 2500.0`、刺眼绿 `color=(0.10, 1.00, 0.15)`）贡献占比 **`{m28['expected_fault']['dominant_share']*100:.1f}%`**。

## 4. 离线校验、启动与复拍命令

```powershell
# 1. 零漂移复验场景生成、世界 AABB (< 1 mm) 与 M28 光照探针
python -W error -B tools/gen_v05_emerald_world.py --verify

# 2. 离线数学与夹具自检
python -W error -B tools/verify_v05.py --self-test

# 3. 交互式视口预览（支持 day / dusk 与 --smoke）
examples\\emerald_square\\view_v05.cmd day
examples\\emerald_square\\view_v05.cmd dusk
examples\\emerald_square\\view_v05.cmd dusk --smoke

# 4. 离线校验与构建（需 Wave 2A Rust 侧 #mesh=<idx> 与 KDL light 就绪后执行）
$v = './target/release/vectis.exe'
& $v validate --world examples/emerald_square/world_day.vworld --json
& $v validate --world examples/emerald_square/world_dusk.vworld --json
& $v build --world examples/emerald_square/world_dusk.vworld --build-dir out/emerald-dusk/build --json
```

## 5. 目录清单

- [world_day.vworld](world_day.vworld) — 日景主世界（`symmetrical_garden_4k.hdr` + FBX 太阳角）
- [world_dusk.vworld](world_dusk.vworld) — 黄昏主世界（`night_sky.hdr` + 148 盏局部光源）
- [world_dusk_m28_fault.vworld](world_dusk_m28_fault.vworld) — M28 故障预设世界（叠加 `m28_lamp_fault_override.vlayer`）
- [layers/base_day.vlayer](layers/base_day.vlayer) / [layers/base_dusk.vlayer](layers/base_dusk.vlayer) — 1,030 实例化实体基础层
- [layers/lights_dusk.vlayer](layers/lights_dusk.vlayer) — 148 盏物理局部光源层
- [layers/m28_lamp_fault_override.vlayer](layers/m28_lamp_fault_override.vlayer) — M28 `es_lamp_plaza_01` 偏绿过曝故障覆写层
- [views_day.json](views_day.json) / [views_dusk.json](views_dusk.json) — 6 机位标准 `CaptureViewRequest`
- [flythrough_track.json](flythrough_track.json) — 25 路点性能漫游轨迹
- [queries.json](queries.json) — M28 光照追源像素探针与空间查询
- [view_v05.cmd](view_v05.cmd) — 一键 Day/Dusk 交互视口启动脚本
"""


def render_emerald_agents_md(queries: dict[str, Any], dusk_light_summary: dict[str, Any]) -> str:
    m28 = queries["m28_lamp_ground_pick"]
    pole = queries["m28_lamppost_fixture_pick"]
    return f"""# Emerald Square 的 V0.5 Agent 光照追源与修复闭环（M28）

适用于 V0.5 千万级实景黄昏广场（Emerald Square Dusk）的端到端离线校验、增量构建、像素级局部光源追源（`vectis_pick` + `vectis_ecs_inspect`）、非破坏性光源覆写修复、**零几何/零贴图/零区块重写**断言与撤销复原。先读 [场景说明](README.md) 与 [V0.5 开发计划](../../artifacts/v05/V0.5开发计划.md)。

> **原则**：始终在 `out/` 下的独立可变工作副本中修改 `layers/m28_lamp_fault_override.vlayer`，保留仓库内 `examples/emerald_square/` 只读干净；增量复验必须复用同一 `build_dir` 与只读冻结历史快照目录。

## 1. 启动 MCP 服务与故障基线构建

启动 `target/release/vectis-mcp.exe`，按 JSON-RPC 2.0 顺序发送 `initialize` → `notifications/initialized` → `tools/list`。

1. 调用 `vectis_world_validate` 校验可编辑副本 `world_dusk_m28_fault.vworld`：确认 `valid == true`、`entity_count == 1030`、局部光源数 `{dusk_light_summary['total_lights']}`。
2. 调用 `vectis_build`（`full_rebake=false`，指定持久化 `build_dir`），记录基线 `world_revision_1` 与 `logic_hash_1`。
3. 调用 `vectis_session_run`（`seed=42`, `target_tick=1`, `mode="replay"`, `views` 传入 [views_dusk.json](views_dusk.json) 中的 `dusk_lamppost_closeup`，开启 `local_shadows` 与 `hdri_path` 指向 `night_sky.hdr`），记录 `snapshot_id_1`、`view_id_1` 与 RGB PNG SHA-256。

## 2. 像素级光照追源（`vectis_pick` + `vectis_ecs_inspect`）

按 [queries.json](queries.json) 点选被异常绿光污染的步道像素与路灯本体：

| 探针键 | 机位 | 像素 `(x, y)` (`1920×1080`) | 命中实体 | 预期故障态关键证据 |
| --- | --- | --- | --- | --- |
| `m28_lamp_ground_pick` | `dusk_lamppost_closeup` | `({m28['x']}, {m28['y']})` | `{m28['entity_id']}` (`trampled_sand`) | `light_provenance.dominant_local_light_id == "{M28_HERO_LIGHT_ID}"`；首位贡献者 `shadow_factor > 0.5`（直视无遮挡 `1.0`）、`contribution_share > 0.90`；`intensity_provenance.layer == "m28_lamp_fault_override"`、`intensity == 2500.0`、`color == [0.10, 1.00, 0.15]` |
| `m28_lamppost_fixture_pick`（可选） | `dusk_lamppost_closeup` | `({pole['x']}, {pole['y']})` | `{pole['entity_id']}` (`Painted_Metal1`) | 直接命中 `Light_Lamppost_5` 物理灯杆，与 `es_lamp_plaza_01.fixture_entity` 一致 |

并调用 `vectis_ecs_inspect`（过滤 `light_id="{M28_HERO_LIGHT_ID}"`）核对光源完整状态与精确 `.vlayer` 源码行列号。

## 3. 覆写修复与零几何/零贴图/零区块重写增量烘焙

1. **移除故障覆写**：编辑副本中 `layers/m28_lamp_fault_override.vlayer`，删除 `override "{M28_HERO_LIGHT_ID}" {{ ... }}` 块（仅保留 `schema_version 1`）。
2. **原目录增量烘焙**：调用 `vectis_world_validate` 与 `vectis_build`（`full_rebake=false`，复用同一 `build_dir`）。
   - **强制断言**：
     - `geometries_written == 0`
     - `shared_meshes_written == 0`
     - `materials_written == 0`
     - `textures_written == 0`
     - `updated_chunks == []`
     - `rust_rebuilt == false`
     - `world_revision_2 != world_revision_1` 且 `logic_hash_2 != logic_hash_1`
3. **同机位复拍 `snapshot_id_2`**：
   - 画面中刺眼绿光消失、恢复暖金广场街灯；
   - 同像素 `({m28['x']}, {m28['y']})` 调用 `vectis_pick` 返回 `dominant_local_light_id == "{M28_HERO_LIGHT_ID}"`、`intensity_provenance.layer == "lights_dusk"`、`intensity == 420.0`、`color == [1.0, 0.72, 0.34]`、`shadow_factor > 0.5`；
   - 调用 `vectis_ecs_inspect` 传入 `compare_snapshot_id=snapshot_id_1` 确认光源差异精准聚焦在 `es_lamp_plaza_01` 的 `intensity` 与 `color` 字段；
   - 历史快照 `snapshot_id_1` 仍可读且继续返回 `2500.0`。

## 4. 撤销修复与逐字节确定性复原

1. **还原覆写层**：将 `layers/m28_lamp_fault_override.vlayer` 精确还原为初始故障内容。
2. **再次增量烘焙**：复用同一 `build_dir` 执行 `vectis_build`，再次满足零几何/零贴图/零区块重写，且 `world_revision_3 == world_revision_1`、`logic_hash_3 == logic_hash_1`。
3. **复拍 `snapshot_id_3` 并终检**：
   - `snapshot_id_3` 的 `dusk_lamppost_closeup` RGB PNG SHA-256 与基线 `snapshot_id_1` 逐字节一致；
   - 历史快照 `snapshot_id_2`（修复态）持续可读且仍返回 `420.0`。
"""


# ---------------------------------------------------------------------------
# Independent KDL Parser-Back & World AABB / Light Invariant Verifier
# ---------------------------------------------------------------------------

def verify_emitted_base_layer(
    label: str,
    kdl_text: str,
    gltf_data: dict[str, Any],
    mesh_local_bounds: dict[int, tuple[tuple[float, float, float], tuple[float, float, float]]],
    inventory_data: dict[str, Any],
    instances: list[dict[str, Any]],
    example_dir: Path,
) -> dict[str, Any]:
    """Parse emitted KDL entities back from text and verify < 1 mm AABB accuracy & matrix parity."""
    inst_by_id = {r["entity_id"]: r for r in instances}
    parsed_ids: list[str] = []
    block_re = re.compile(r'entity\s+"([^"]+)"\s*\{([^}]*)\}', re.MULTILINE)
    num_pat = r"[-+]?\d+(?:\.\d+)?"

    wmin = [1e30, 1e30, 1e30]
    wmax = [-1e30, -1e30, -1e30]
    max_mat_err = 0.0

    for m in block_re.finditer(kdl_text):
        eid = m.group(1)
        body = m.group(2)
        parsed_ids.append(eid)

        am = re.search(r'asset\s+"([^"]+)"', body)
        pm = re.search(rf"position\s+x=({num_pat})\s+y=({num_pat})\s+z=({num_pat})", body)
        hm = re.search(rf"half_extents\s+x=({num_pat})\s+y=({num_pat})\s+z=({num_pat})", body)
        rm = re.search(rf"rotation\s+qx=({num_pat})\s+qy=({num_pat})\s+qz=({num_pat})\s+qw=({num_pat})", body)
        cm = re.search(rf"color\s+r=({num_pat})\s+g=({num_pat})\s+b=({num_pat})", body)
        if not (am and pm and hm and cm):
            raise RuntimeError(f"[{label}] Malformed entity block '{eid}'")

        asset_str = am.group(1)
        if "#mesh=" not in asset_str:
            raise RuntimeError(f"[{label}] Entity '{eid}' missing #mesh=<idx>: {asset_str}")
        rel_path, mesh_frag = asset_str.split("#mesh=", 1)
        mi = int(mesh_frag)
        if not (0 <= mi < len(gltf_data["meshes"])):
            raise RuntimeError(f"[{label}] Entity '{eid}' out-of-range mesh index {mi}")
        if not (example_dir / rel_path).resolve().is_file():
            raise FileNotFoundError(f"[{label}] Missing asset file for '{eid}': {rel_path}")

        pos = (float(pm.group(1)), float(pm.group(2)), float(pm.group(3)))
        he = (float(hm.group(1)), float(hm.group(2)), float(hm.group(3)))
        if any(c <= 0.0 for c in he):
            raise RuntimeError(f"[{label}] Non-positive half_extents on '{eid}': {he}")
        q = (
            quat_canonicalize((float(rm.group(1)), float(rm.group(2)), float(rm.group(3)), float(rm.group(4))))
            if rm
            else (0.0, 0.0, 0.0, 1.0)
        )
        col = (float(cm.group(1)), float(cm.group(2)), float(cm.group(3)))
        if col != (1.0, 1.0, 1.0):
            raise RuntimeError(f"[{label}] Expected neutral white color on '{eid}', got {col}")

        # Verify parsed KDL matrix matches glTF parent*child matrix
        kdl_mat = mat4_from_trs(pos, q, he)
        ref_mat = inst_by_id[eid]["gltf_matrix"]
        for r_i in range(4):
            for c_i in range(4):
                max_mat_err = max(max_mat_err, abs(kdl_mat[r_i][c_i] - ref_mat[r_i][c_i]))

        # Transform local mesh bounds using exact Vectis Rust formula
        lmin, lmax = mesh_local_bounds[mi]
        bmin, bmax = transform_local_bounds_to_world_rotated(lmin, lmax, pos, he, q)
        for k in range(3):
            wmin[k] = min(wmin[k], bmin[k])
            wmax[k] = max(wmax[k], bmax[k])

    if len(parsed_ids) != 1030 or len(set(parsed_ids)) != 1030:
        raise RuntimeError(f"[{label}] Expected 1,030 unique entities, parsed {len(parsed_ids)}")

    inv_min = inventory_data["world_aabb_min_m"]
    inv_max = inventory_data["world_aabb_max_m"]
    max_aabb_err_m = max(
        max(abs(wmin[k] - inv_min[k]) for k in range(3)),
        max(abs(wmax[k] - inv_max[k]) for k in range(3)),
    )
    max_aabb_err_mm = max_aabb_err_m * 1000.0
    if max_aabb_err_mm >= 1.0:
        raise RuntimeError(
            f"[{label}] Reconstructed world AABB error {max_aabb_err_mm:.4f} mm >= 1.0 mm! "
            f"got min={wmin} max={wmax} vs inv min={inv_min} max={inv_max}"
        )
    if max_mat_err >= 1e-6:
        raise RuntimeError(f"[{label}] Max parsed KDL vs glTF matrix error {max_mat_err:.3e} >= 1e-6")

    return {
        "entity_count": len(parsed_ids),
        "world_aabb_min_m": [round(x, 6) for x in wmin],
        "world_aabb_max_m": [round(x, 6) for x in wmax],
        "max_aabb_err_mm": round(max_aabb_err_mm, 6),
        "max_matrix_err": max_mat_err,
    }


def verify_emitted_lights_layer(
    label: str,
    kdl_text: str,
    valid_entity_ids: set[str],
) -> dict[str, Any]:
    """Parse emitted KDL light blocks back from text and enforce all M25 schema invariants."""
    if "schema_version 1" not in kdl_text:
        raise RuntimeError(f"[{label}] Missing schema_version 1")
    block_re = re.compile(r'light\s+"([^"]+)"\s*\{([^}]*)\}', re.MULTILINE)
    num_pat = r"[-+]?\d+(?:\.\d+)?"
    light_ids: list[str] = []
    n_point = 0
    n_spot = 0
    n_shadow_point = 0
    n_shadow_spot = 0

    for m in block_re.finditer(kdl_text):
        lid = m.group(1)
        body = m.group(2)
        light_ids.append(lid)
        if lid in valid_entity_ids:
            raise RuntimeError(f"[{label}] ID_NAMESPACE_COLLISION for '{lid}'")

        km = re.search(r'kind\s+"(point|spot)"', body)
        pm = re.search(rf"position\s+x=({num_pat})\s+y=({num_pat})\s+z=({num_pat})", body)
        cm = re.search(rf"color\s+r=({num_pat})\s+g=({num_pat})\s+b=({num_pat})", body)
        im = re.search(rf"intensity\s+({num_pat})", body)
        rm = re.search(rf"range\s+({num_pat})", body)
        csm = re.search(r"cast_shadows\s+(#true|#false)", body)
        sbm = re.search(rf"shadow_bias\s+({num_pat})", body)
        srm = re.search(rf"source_radius\s+({num_pat})", body)
        enm = re.search(r"enabled\s+(#true|#false)", body)
        fem = re.search(r'fixture_entity\s+"([^"]+)"', body)
        if not (km and pm and cm and im and rm and csm and sbm and srm and enm and fem):
            raise RuntimeError(f"[{label}] Missing required field in light '{lid}'")

        kind = km.group(1)
        col = [float(cm.group(i)) for i in (1, 2, 3)]
        intensity = float(im.group(1))
        rng = float(rm.group(1))
        bias = float(sbm.group(1))
        srad = float(srm.group(1))
        cast_sh = csm.group(1) == "#true"
        feid = fem.group(1)
        if any(c < 0.0 for c in col) or intensity < 0.0 or rng <= 0.0 or bias < 0.0 or srad < 0.0:
            raise RuntimeError(f"[{label}] Invalid numeric bounds on light '{lid}'")
        if feid not in valid_entity_ids:
            raise RuntimeError(f"[{label}] Unknown fixture_entity '{feid}' on light '{lid}'")

        has_dir = "direction " in body
        has_in = "inner_cone_deg " in body
        has_out = "outer_cone_deg " in body
        if kind == "point":
            if has_dir or has_in or has_out:
                raise RuntimeError(f"[{label}] Point light '{lid}' MUST NOT declare direction/cone fields!")
            n_point += 1
            if cast_sh:
                n_shadow_point += 1
        else:
            dm = re.search(rf"direction\s+x=({num_pat})\s+y=({num_pat})\s+z=({num_pat})", body)
            inm = re.search(rf"inner_cone_deg\s+({num_pat})", body)
            outm = re.search(rf"outer_cone_deg\s+({num_pat})", body)
            if not (dm and inm and outm):
                raise RuntimeError(f"[{label}] Spot light '{lid}' missing direction or cone angles")
            dv = (float(dm.group(1)), float(dm.group(2)), float(dm.group(3)))
            if abs(v3_len(dv) - 1.0) > 1e-4:
                raise RuntimeError(f"[{label}] Spot light '{lid}' non-unit direction {dv}")
            c_in, c_out = float(inm.group(1)), float(outm.group(1))
            if not (0.0 <= c_in <= 89.0 and 0.0 < c_out <= 89.5 and c_in <= c_out):
                raise RuntimeError(f"[{label}] Spot light '{lid}' invalid cones ({c_in}, {c_out})")
            n_spot += 1
            if cast_sh:
                n_shadow_spot += 1

    if len(set(light_ids)) != len(light_ids):
        raise RuntimeError(f"[{label}] Duplicate light IDs in emitted KDL!")

    return {
        "total_lights": len(light_ids),
        "point_lights": n_point,
        "spot_lights": n_spot,
        "shadow_casting_point_lights": n_shadow_point,
        "shadow_casting_spot_lights": n_shadow_spot,
    }


# ---------------------------------------------------------------------------
# Main Generation & Verification Pipeline
# ---------------------------------------------------------------------------

def generate_all(verify_only: bool = False) -> dict[str, Any]:
    day_gltf_path = ES_GLTF_DIR / "EmeraldSquare_Day.gltf"
    dusk_gltf_path = ES_GLTF_DIR / "EmeraldSquare_Dusk.gltf"
    dusk_bin_path = ES_GLTF_DIR / "EmeraldSquare_Dusk.bin"
    day_inv_path = ES_TOOLS_DIR / "day_inventory.json"
    dusk_inv_path = ES_TOOLS_DIR / "dusk_inventory.json"
    fixtures_path = ES_ARTIFACTS / "light_fixtures.json"
    cameras_path = ES_ARTIFACTS / "cameras_and_staging.json"
    bistro_gltf_path = BISTRO_GLTF_DIR / "BistroExterior_no_blend.gltf"
    bistro_staging_path = BISTRO_ARTIFACTS / "cameras_and_staging.json"
    bistro_v04_world = BISTRO_EXAMPLE_DIR / "world.vworld"
    bistro_v04_base = BISTRO_LAYERS_DIR / "base_bistro.vlayer"

    for req in (
        day_gltf_path,
        dusk_gltf_path,
        dusk_bin_path,
        day_inv_path,
        dusk_inv_path,
        fixtures_path,
        cameras_path,
        bistro_gltf_path,
        bistro_staging_path,
        bistro_v04_world,
        bistro_v04_base,
    ):
        if not req.is_file():
            raise FileNotFoundError(f"Required input asset missing: {req}")

    day_inv = json.loads(day_inv_path.read_text(encoding="utf-8"))
    dusk_inv = json.loads(dusk_inv_path.read_text(encoding="utf-8"))
    fixtures_data = json.loads(fixtures_path.read_text(encoding="utf-8"))
    cameras_data = json.loads(cameras_path.read_text(encoding="utf-8"))

    # 1. Extract 1,030 Day & 1,030 Dusk instances with composed parent+child TRS
    day_rel = "../../artifacts/emerald_square/gltf/EmeraldSquare_Day.gltf"
    dusk_rel = "../../artifacts/emerald_square/gltf/EmeraldSquare_Dusk.gltf"
    day_instances, day_mesh_bounds, day_gltf = extract_emerald_instances(day_gltf_path, day_rel)
    dusk_instances, dusk_mesh_bounds, dusk_gltf = extract_emerald_instances(dusk_gltf_path, dusk_rel)

    base_day_kdl = render_base_vlayer("Day", day_rel, day_instances)
    base_dusk_kdl = render_base_vlayer("Dusk", dusk_rel, dusk_instances)

    # 2. Verify reconstructed KDL world AABB (< 1 mm) & matrix parity on Day and Dusk
    day_aabb_check = verify_emitted_base_layer(
        "EmeraldSquare_Day", base_day_kdl, day_gltf, day_mesh_bounds, day_inv, day_instances, ES_EXAMPLE_DIR
    )
    dusk_aabb_check = verify_emitted_base_layer(
        "EmeraldSquare_Dusk", base_dusk_kdl, dusk_gltf, dusk_mesh_bounds, dusk_inv, dusk_instances, ES_EXAMPLE_DIR
    )

    # 3. Build Emerald Square Dusk local lights (filtering coincident duplicate ToyHotel/Light_Tube36)
    dusk_lights, dusk_light_summary = build_emerald_dusk_lights(fixtures_data, dusk_instances)
    lights_dusk_kdl = render_lights_vlayer(
        [
            "// Vectis V0.5 M25/M26/M28 NVIDIA ORCA Emerald Square (Dusk) Physical Local Lights Layer",
            "// Generated deterministically by tools/gen_v05_emerald_world.py from artifacts/emerald_square/light_fixtures.json.",
            f"// {dusk_light_summary['total_lights']} local lights ({dusk_light_summary['point_lights']} point, {dusk_light_summary['spot_lights']} spot; "
            f"{dusk_light_summary['shadow_casting_point_lights']} shadow point + {dusk_light_summary['shadow_casting_spot_lights']} shadow spot).",
            "// Filtered coincident duplicate: ToyHotel/Light_Tube36 (is_coincident_duplicate == true).",
        ],
        dusk_lights,
    )
    dusk_entity_ids = {r["entity_id"] for r in dusk_instances}
    dusk_lights_check = verify_emitted_lights_layer("EmeraldSquare_Dusk_Lights", lights_dusk_kdl, dusk_entity_ids)

    # Verify M28 hero light and fault override invariants
    m28_fault_kdl = render_m28_fault_override_vlayer()
    if f'override "{M28_HERO_LIGHT_ID}"' not in m28_fault_kdl:
        raise RuntimeError("m28_lamp_fault_override.vlayer missing es_lamp_plaza_01 override")

    # 4. Build Bistro Dusk local lights (leaving V0.4 world.vworld & base_bistro.vlayer untouched!)
    bistro_lights, bistro_light_summary = build_bistro_dusk_lights(bistro_gltf_path, bistro_staging_path)
    lights_bistro_kdl = render_lights_vlayer(
        [
            "// Vectis V0.5 M25 Amazon Lumberyard Bistro Dusk Local Lights Layer",
            "// Generated deterministically by tools/gen_v05_emerald_world.py from real BistroExterior_no_blend.gltf lamp coordinates (metric scale 0.625).",
            f"// {bistro_light_summary['total_lights']} local lights: 16 Parisian streetlamps, 5 hanging canopy lanterns, 10 facade/doorway spots, 3 upper eaves spots.",
            "// Layered non-destructively over untouched V0.4 layers/base_bistro.vlayer via world_dusk_lights.vworld.",
        ],
        bistro_lights,
    )
    bistro_base_text = bistro_v04_base.read_text(encoding="utf-8")
    bistro_entity_ids = set(re.findall(r'entity\s+"([^"]+)"', bistro_base_text))
    bistro_lights_check = verify_emitted_lights_layer("Bistro_Dusk_Lights", lights_bistro_kdl, bistro_entity_ids)

    # 5. Build views_day.json, views_dusk.json, flythrough_track.json, queries.json
    views_day = build_views_json(
        cameras_data,
        ["overview", "central_plaza", "street_canyon", "park_foliage_architecture", "dusk_lamppost_closeup", "sheleg_tower_dusk"],
        ["rgb", "entity_id", "albedo", "normal", "depth", "wireframe_bounds"],
    )
    views_dusk = build_views_json(
        cameras_data,
        ["dusk_lamppost_closeup", "central_plaza", "street_canyon", "sheleg_tower_dusk", "overview", "park_foliage_architecture"],
        ["rgb", "entity_id", "albedo", "normal", "depth"],
    )
    flythrough_track = build_flythrough_track(cameras_data, dusk_gltf, dusk_instances)
    queries_data = verify_emerald_m28_and_queries(dusk_gltf, dusk_bin_path, dusk_instances, dusk_lights, cameras_data)

    aabb_info = {
        "day_max_err_mm": day_aabb_check["max_aabb_err_mm"],
        "dusk_max_err_mm": dusk_aabb_check["max_aabb_err_mm"],
        "day_max_matrix_err": day_aabb_check["max_matrix_err"],
        "dusk_max_matrix_err": dusk_aabb_check["max_matrix_err"],
    }

    # 6. Collect all 16 exclusive generated files
    files_to_write: list[tuple[Path, str]] = [
        (ES_EXAMPLE_DIR / "world_day.vworld", render_emerald_vworld("day")),
        (ES_EXAMPLE_DIR / "world_dusk.vworld", render_emerald_vworld("dusk")),
        (ES_EXAMPLE_DIR / "world_dusk_m28_fault.vworld", render_emerald_vworld("dusk_m28_fault")),
        (ES_LAYERS_DIR / "base_day.vlayer", base_day_kdl),
        (ES_LAYERS_DIR / "base_dusk.vlayer", base_dusk_kdl),
        (ES_LAYERS_DIR / "lights_dusk.vlayer", lights_dusk_kdl),
        (ES_LAYERS_DIR / "m28_lamp_fault_override.vlayer", m28_fault_kdl),
        (ES_EXAMPLE_DIR / "views_day.json", json.dumps(views_day, indent=2) + "\n"),
        (ES_EXAMPLE_DIR / "views_dusk.json", json.dumps(views_dusk, indent=2) + "\n"),
        (ES_EXAMPLE_DIR / "flythrough_track.json", json.dumps(flythrough_track, indent=2) + "\n"),
        (ES_EXAMPLE_DIR / "queries.json", json.dumps(queries_data, indent=2) + "\n"),
        (ES_EXAMPLE_DIR / "view_v05.cmd", render_view_v05_cmd()),
        (
            ES_EXAMPLE_DIR / "README.md",
            render_emerald_readme(
                len(day_instances),
                len(dusk_instances),
                dusk_light_summary,
                bistro_light_summary,
                aabb_info,
                queries_data,
            ),
        ),
        (ES_EXAMPLE_DIR / "AGENTS.md", render_emerald_agents_md(queries_data, dusk_light_summary)),
        (BISTRO_EXAMPLE_DIR / "world_dusk_lights.vworld", render_bistro_dusk_vworld()),
        (BISTRO_LAYERS_DIR / "lights_bistro.vlayer", lights_bistro_kdl),
    ]

    digests: dict[str, dict[str, Any]] = {}
    if verify_only:
        for path, expected in files_to_write:
            if not path.is_file():
                raise FileNotFoundError(f"Generated file missing on disk: {path}")
            expected_bytes = expected.encode("utf-8")
            actual_bytes = path.read_bytes()
            if actual_bytes != expected_bytes:
                raise RuntimeError(
                    f"Determinism drift detected in {path.relative_to(REPO_ROOT).as_posix()}: "
                    f"expected {len(expected_bytes)} B ({hashlib.sha256(expected_bytes).hexdigest()[:12]}), "
                    f"found {len(actual_bytes)} B ({hashlib.sha256(actual_bytes).hexdigest()[:12]})"
                )
            digests[path.relative_to(REPO_ROOT).as_posix()] = {
                "bytes": len(expected_bytes),
                "sha256": hashlib.sha256(expected_bytes).hexdigest(),
            }
    else:
        for path, content in files_to_write:
            path.parent.mkdir(parents=True, exist_ok=True)
            raw = content.encode("utf-8")
            path.write_bytes(raw)
            digests[path.relative_to(REPO_ROOT).as_posix()] = {
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

    return {
        "status": "VERIFIED" if verify_only else "GENERATED",
        "emerald_day": day_aabb_check,
        "emerald_dusk": dusk_aabb_check,
        "emerald_dusk_lights": {**dusk_light_summary, "parsed_check": dusk_lights_check},
        "bistro_dusk_lights": {**bistro_light_summary, "parsed_check": bistro_lights_check},
        "m28_hero_probe": {
            "view": queries_data["m28_lamp_ground_pick"]["view"],
            "pixel": [queries_data["m28_lamp_ground_pick"]["x"], queries_data["m28_lamp_ground_pick"]["y"]],
            "entity_id": queries_data["m28_lamp_ground_pick"]["entity_id"],
            "material": queries_data["m28_lamp_ground_pick"]["expected_material_name"],
            "dominant_light_id": M28_HERO_LIGHT_ID,
            "dominant_fixture_entity": queries_data["m28_lamp_ground_pick"]["dominant_fixture_entity"],
            "light_screen_px": queries_data["m28_lamp_ground_pick"]["dominant_light_screen_px"],
            "clean_share": queries_data["m28_lamp_ground_pick"]["expected_clean"]["dominant_share"],
            "fault_share": queries_data["m28_lamp_ground_pick"]["expected_fault"]["dominant_share"],
            "grass_clearance_m": queries_data["m28_lamp_ground_pick"]["grass_highpoly_clearance_m"],
        },
        "files_count": len(digests),
        "files": digests,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Deterministic generator & verifier for Vectis V0.5 Emerald Square & Bistro Dusk worlds."
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing files on disk match deterministic output byte-for-byte + AABB/light/probe invariants.",
    )
    args = parser.parse_args(argv)
    report = generate_all(verify_only=args.verify)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
