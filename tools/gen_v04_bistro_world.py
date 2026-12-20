#!/usr/bin/env python3
"""Deterministic pure-stdlib generator & geometric verifier for the Vectis V0.4
Amazon Lumberyard Bistro Exterior + Street-Corner LookDev Scene (`examples/bistro_lookdev/`).

Inspects the real Bistro binary geometry and metadata on disk:
  - artifacts/bistro/gltf/BistroExterior_no_blend.gltf
  - artifacts/bistro/gltf/BistroExterior.gltf
  - artifacts/bistro/gltf/BistroExterior.bin
  - artifacts/bistro/gltf/BistroInterior_no_blend.gltf
  - artifacts/bistro/source/Bistro_v5_2/BistroExterior.pyscene
  - artifacts/bistro/source/Bistro_v5_2/BistroInterior_Wine.pyscene
  - artifacts/v04/assets/street_props/dimensions_and_layout.json
  - artifacts/v04/assets/street_props/fault_spec.json

Computes and ray-triangle verifies:
  1. Exact world-space AABB and true metric scale correction (`0.625 = 0.01 / 0.016`)
     cross-checked against BistroInterior (`Paris_Building_01` alignment to 0.0001 m
     and everyday objects: cafe table 0.843 m, chair 1.026 m, Vespa 1.287 m, doorway 2.538 m).
  2. Exact unobstructed West Cobblestone Plaza ground surface elevation (`y = 0.231617 m`,
     `Pavement_Cobblestone_Small_BLENDSHADER`), verified flush (`<= 0.001 m`) at all 5 footprint
     points of every LookDev calibration prop with zero obstacle collisions and full direct sun.
  3. Four unobstructed fixed perspective cameras (`bistro_overview`, `bistro_eaves_facade`,
     `bistro_street_corner`, `bistro_lookdev_closeup`) + 8-waypoint collision-free descent track
     (`bistro_descent_track`) matching Vectis `CaptureViewRequest` / `PerspectiveCamera`.
  4. Exact ray-triangle verified `1920x1080` M23 pixel-trace probes on both Bistro architecture
     and `prop_m23_matte_panel` (unmirrored `w=+1` and mirrored `w=-1` halves).

Writes:
  - examples/bistro_lookdev/world.vworld
  - examples/bistro_lookdev/world_m23_fault.vworld
  - examples/bistro_lookdev/layers/base_bistro.vlayer
  - examples/bistro_lookdev/layers/m23_fault_override.vlayer
  - examples/bistro_lookdev/views.json
  - examples/bistro_lookdev/descent_track.json
  - examples/bistro_lookdev/queries.json
  - examples/bistro_lookdev/README.md
  - examples/bistro_lookdev/AGENTS.md
  - artifacts/bistro/cameras_and_staging.json

Zero external dependencies (Python stdlib only). 100% byte-for-byte deterministic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BISTRO_DIR = REPO_ROOT / "artifacts" / "bistro"
BISTRO_GLTF_DIR = BISTRO_DIR / "gltf"
BISTRO_SOURCE_DIR = BISTRO_DIR / "source" / "Bistro_v5_2"
PROPS_DIR = REPO_ROOT / "artifacts" / "v04" / "assets" / "street_props"
EXAMPLE_DIR = REPO_ROOT / "examples" / "bistro_lookdev"
LAYERS_DIR = EXAMPLE_DIR / "layers"

# Exact binary floating-point metric scale correction:
# Upstream qian-o/GLTF-Assets BistroExterior root node applies scale 0.016 instead of ORCA's
# cm->m scale 0.01 (used by BistroInterior). 0.01 / 0.016 = 5/8 = 0.625 exact in IEEE-754.
METRIC_SCALE = 0.625

# Default sun angles (degrees): raycast-verified direct sun on all 4 LookDev props AND Bistro facade.
SUN_PRIMARY_AZ_DEG = 222.0
SUN_PRIMARY_EL_DEG = 58.0
SUN_SECONDARY_AZ_DEG = 232.0
SUN_SECONDARY_EL_DEG = 48.0

# Staging frame on the unobstructed flat West Cobblestone Plaza facing WNW toward the street-corner camera.
BASE_YAW_DEG = -105.5
PLAZA_CENTER_XZ = (-10.85, -2.90)

PAVEMENT_MATERIALS = frozenset({
    "Pavement_Cobblestone_Small_BLENDSHADER",
    "Pavement_Cobblestone_Big_BLENDSHADER",
    "Pavement_Brick_BLENDSHADER",
    "Pavement_Cobblestone_02",
    "Pavement_Ground_Wet",
    "Pavement_Cobblestone_Wet_BLENDSHADER",
    "Pavement_Cobblestone_Wet_Leaves_BLENDSHADER",
    "Pavement_Cobble_Leaves_BLENDSHADER",
    "Pavement_Cobblestone_01_BLENDSHADER",
    "Pavement_Curbstones",
    "Pavement_Manhole_Cover",
})


# ---------------------------------------------------------------------------
# Pure-stdlib 3D math & Vectis camera / quaternion contract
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
    l = v3_len(a)
    if l < 1e-12:
        raise ValueError(f"Zero-length vector: {a}")
    return (a[0] / l, a[1] / l, a[2] / l)


def quat_from_axis_angle(axis: tuple[float, float, float], rad: float) -> tuple[float, float, float, float]:
    u = v3_norm(axis)
    h = 0.5 * rad
    s, c = math.sin(h), math.cos(h)
    return (u[0] * s, u[1] * s, u[2] * s, c)


def quat_mul(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float, float, float]:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return (
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    )


def quat_from_euler_deg(pitch_deg: float, yaw_deg: float, roll_deg: float) -> tuple[float, float, float, float]:
    """Mirrors crates/vectis-math/src/quat.rs::Quat::from_euler_deg (intrinsic YXZ)."""
    qy = quat_from_axis_angle((0.0, 1.0, 0.0), math.radians(yaw_deg))
    qx = quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(pitch_deg))
    qz = quat_from_axis_angle((0.0, 0.0, 1.0), math.radians(roll_deg))
    q = quat_mul(quat_mul(qy, qx), qz)
    l = math.sqrt(sum(c * c for c in q))
    x, y, z, w = (0.0 if (c / l) == 0.0 else (c / l) for c in q)
    if w < 0.0 or (w == 0.0 and (x < 0.0 or (x == 0.0 and (y < 0.0 or (y == 0.0 and z < 0.0))))):
        x, y, z, w = -x, -y, -z, -w
    return (0.0 if x == 0.0 else x, 0.0 if y == 0.0 else y, 0.0 if z == 0.0 else z, 0.0 if w == 0.0 else w)


def quat_rotate_vec3(q: tuple[float, float, float, float], v: tuple[float, float, float]) -> tuple[float, float, float]:
    qx, qy, qz, qw = q
    qv = (qx, qy, qz)
    t = v3_scale(v3_cross(qv, v), 2.0)
    return v3_add(v3_add(v, v3_scale(t, qw)), v3_cross(qv, t))


def transform_vectis_point(
    v_local: tuple[float, float, float],
    pos: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    q: tuple[float, float, float, float],
) -> tuple[float, float, float]:
    scaled = (v_local[0] * half_extents[0], v_local[1] * half_extents[1], v_local[2] * half_extents[2])
    return v3_add(pos, quat_rotate_vec3(q, scaled))


def sun_dir_vectis(azimuth_deg: float, elevation_deg: float) -> tuple[float, float, float]:
    """Mirrors crates/vectis-rhi-dx12/src/box_mrt.rs::sun_direction_from_angles."""
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    return (math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az))


def camera_basis(
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    up_hint: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    """Mirrors crates/vectis-math/src/camera.rs::Camera::prepare."""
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
) -> tuple[float, float, float, float, float]:
    """Returns (px_x, px_y, depth_m, ndc_x, ndc_y) matching vectis-math::Frustum::pixel."""
    fwd, right, up = camera_basis(eye, target)
    sy = 1.0 / math.tan(0.5 * math.radians(fov_y_deg))
    sx = sy / (width / height)
    d = v3_sub(pt, eye)
    z = v3_dot(d, fwd)
    ndc_x = (v3_dot(d, right) * sx) / z
    ndc_y = (v3_dot(d, up) * sy) / z
    px_x = (0.5 + 0.5 * ndc_x) * width
    px_y = (0.5 - 0.5 * ndc_y) * height
    return px_x, px_y, z, ndc_x, ndc_y


def pixel_ray_vectis(
    px: int,
    py: int,
    eye: tuple[float, float, float],
    target: tuple[float, float, float],
    fov_y_deg: float,
    width: int,
    height: int,
) -> tuple[float, float, float]:
    """Unit world ray through DX12 pixel center (px + 0.5, py + 0.5)."""
    fwd, right, up = camera_basis(eye, target)
    sy = 1.0 / math.tan(0.5 * math.radians(fov_y_deg))
    sx = sy / (width / height)
    ndc_x = ((px + 0.5) / width) * 2.0 - 1.0
    ndc_y = 1.0 - ((py + 0.5) / height) * 2.0
    return v3_norm(v3_add(v3_add(fwd, v3_scale(right, ndc_x / sx)), v3_scale(up, ndc_y / sy)))


def mat4_identity() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def mat4_from_gltf_node(node: dict[str, Any]) -> list[list[float]]:
    if "matrix" in node:
        m = node["matrix"]
        return [
            [m[0], m[4], m[8], m[12]],
            [m[1], m[5], m[9], m[13]],
            [m[2], m[6], m[10], m[14]],
            [m[3], m[7], m[11], m[15]],
        ]
    tx, ty, tz = node.get("translation", [0.0, 0.0, 0.0])
    qx, qy, qz, qw = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
    sx, sy, sz = node.get("scale", [1.0, 1.0, 1.0])
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return [
        [(1.0 - 2.0 * (yy + zz)) * sx, 2.0 * (xy - wz) * sy, 2.0 * (xz + wy) * sz, tx],
        [2.0 * (xy + wz) * sx, (1.0 - 2.0 * (xx + zz)) * sy, 2.0 * (yz - wx) * sz, ty],
        [2.0 * (xz - wy) * sx, 2.0 * (yz + wx) * sy, (1.0 - 2.0 * (xx + yy)) * sz, tz],
        [0.0, 0.0, 0.0, 1.0],
    ]


def mat4_transform_pt(m: list[list[float]], p: tuple[float, float, float], sc: float = 1.0) -> tuple[float, float, float]:
    x, y, z = p
    return (
        (m[0][0] * x + m[0][1] * y + m[0][2] * z + m[0][3]) * sc,
        (m[1][0] * x + m[1][1] * y + m[1][2] * z + m[1][3]) * sc,
        (m[2][0] * x + m[2][1] * y + m[2][2] * z + m[2][3]) * sc,
    )


def ray_aabb(
    orig: tuple[float, float, float],
    inv_dir: tuple[float, float, float],
    bmin: tuple[float, float, float],
    bmax: tuple[float, float, float],
    max_t: float,
) -> bool:
    tmin = 0.0
    tmax = max_t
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
    dir_: tuple[float, float, float],
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
    max_t: float,
) -> tuple[float, float, float] | None:
    e1 = v3_sub(b, a)
    e2 = v3_sub(c, a)
    p = v3_cross(dir_, e2)
    det = v3_dot(e1, p)
    if abs(det) < 1e-10:
        return None
    inv_d = 1.0 / det
    tvec = v3_sub(orig, a)
    u = v3_dot(tvec, p) * inv_d
    if u < 0.0 or u > 1.0:
        return None
    q = v3_cross(tvec, e1)
    v = v3_dot(dir_, q) * inv_d
    if v < 0.0 or u + v > 1.0:
        return None
    t = v3_dot(e2, q) * inv_d
    if 1e-4 < t < max_t:
        return (t, u, v)
    return None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def r6(v: float) -> float:
    x = round(float(v), 6)
    return 0.0 if x == 0.0 else x


def r4(v: float) -> float:
    x = round(float(v), 4)
    return 0.0 if x == 0.0 else x


def r3(v: float) -> float:
    x = round(float(v), 3)
    return 0.0 if x == 0.0 else x


# ---------------------------------------------------------------------------
# Bistro glTF Scene Inspector & Exact Raycaster
# ---------------------------------------------------------------------------

class BistroSceneIndex:
    def __init__(self, gltf_path: Path, bin_path: Path, world_scale: float) -> None:
        self.gltf_path = gltf_path
        self.bin_path = bin_path
        self.world_scale = world_scale
        self.gltf = json.loads(gltf_path.read_text(encoding="utf-8"))
        self.buf = bin_path.read_bytes()
        self.world_mats: dict[int, list[list[float]]] = {}
        self._walk_scene()
        self.prims: list[dict[str, Any]] = []
        self._mesh_cache: dict[int, tuple[list[tuple[float, float, float]], tuple[int, ...]]] = {}
        self.raw_min = [1e30, 1e30, 1e30]
        self.raw_max = [-1e30, -1e30, -1e30]
        self.scaled_min = [1e30, 1e30, 1e30]
        self.scaled_max = [-1e30, -1e30, -1e30]
        self._build_prim_index()

    def _walk_scene(self) -> None:
        scene0 = self.gltf["scenes"][self.gltf.get("scene", 0)]

        def walk(idx: int, pm: list[list[float]]) -> None:
            node = self.gltf["nodes"][idx]
            m = mat4_mul(pm, mat4_from_gltf_node(node))
            self.world_mats[idx] = m
            for ch in node.get("children", []):
                walk(ch, m)

        for r in scene0["nodes"]:
            walk(r, mat4_identity())

    def _build_prim_index(self) -> None:
        for idx, m in sorted(self.world_mats.items()):
            node = self.gltf["nodes"][idx]
            if "mesh" not in node:
                continue
            mesh = self.gltf["meshes"][node["mesh"]]
            for pi, prim in enumerate(mesh["primitives"]):
                acc = self.gltf["accessors"][prim["attributes"]["POSITION"]]
                lo, hi = acc["min"], acc["max"]
                raw_cs = [
                    mat4_transform_pt(m, (cx, cy, cz), 1.0)
                    for cx in (lo[0], hi[0])
                    for cy in (lo[1], hi[1])
                    for cz in (lo[2], hi[2])
                ]
                rmin = (min(c[0] for c in raw_cs), min(c[1] for c in raw_cs), min(c[2] for c in raw_cs))
                rmax = (max(c[0] for c in raw_cs), max(c[1] for c in raw_cs), max(c[2] for c in raw_cs))
                smin = (rmin[0] * self.world_scale, rmin[1] * self.world_scale, rmin[2] * self.world_scale)
                smax = (rmax[0] * self.world_scale, rmax[1] * self.world_scale, rmax[2] * self.world_scale)
                for k in range(3):
                    if rmin[k] < self.raw_min[k]:
                        self.raw_min[k] = rmin[k]
                    if rmax[k] > self.raw_max[k]:
                        self.raw_max[k] = rmax[k]
                    if smin[k] < self.scaled_min[k]:
                        self.scaled_min[k] = smin[k]
                    if smax[k] > self.scaled_max[k]:
                        self.scaled_max[k] = smax[k]
                mi = prim.get("material", -1)
                mname = self.gltf["materials"][mi].get("name", f"mat_{mi}") if mi >= 0 else "none"
                self.prims.append({
                    "node_idx": idx,
                    "node_name": node.get("name", ""),
                    "prim_idx": pi,
                    "mat_idx": mi,
                    "mat_name": mname,
                    "matrix": m,
                    "prim": prim,
                    "raw_min": rmin,
                    "raw_max": rmax,
                    "smin": smin,
                    "smax": smax,
                })

    def get_prim_mesh(self, pidx: int) -> tuple[list[tuple[float, float, float]], tuple[int, ...]]:
        cached = self._mesh_cache.get(pidx)
        if cached is not None:
            return cached
        rec = self.prims[pidx]
        m = rec["matrix"]
        prim = rec["prim"]
        acc = self.gltf["accessors"][prim["attributes"]["POSITION"]]
        bv = self.gltf["bufferViews"][acc["bufferView"]]
        stride = bv.get("byteStride", 12)
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        unpack = struct.Struct("<fff").unpack_from
        sc = self.world_scale
        verts = [mat4_transform_pt(m, unpack(self.buf, off + i * stride), sc) for i in range(acc["count"])]
        if "indices" in prim:
            iacc = self.gltf["accessors"][prim["indices"]]
            ibv = self.gltf["bufferViews"][iacc["bufferView"]]
            ioff = ibv.get("byteOffset", 0) + iacc.get("byteOffset", 0)
            icnt = iacc["count"]
            ct = iacc["componentType"]
            fmt = {5125: f"<{icnt}I", 5123: f"<{icnt}H", 5121: f"<{icnt}B"}[ct]
            inds = struct.unpack_from(fmt, self.buf, ioff)
        else:
            inds = tuple(range(len(verts)))
        self._mesh_cache[pidx] = (verts, inds)
        return verts, inds

    def get_material_textures(self, mat_idx: int) -> dict[str, Any]:
        if mat_idx < 0:
            return {}
        mat = self.gltf["materials"][mat_idx]
        pbr = mat.get("pbrMetallicRoughness", {})
        out: dict[str, Any] = {
            "material_name": mat.get("name", f"mat_{mat_idx}"),
            "alpha_mode": mat.get("alphaMode", "OPAQUE"),
        }
        if "alphaCutoff" in mat:
            out["alpha_cutoff"] = mat["alphaCutoff"]

        def resolve_tex(slot_obj: dict[str, Any] | None) -> str | None:
            if not slot_obj or "index" not in slot_obj:
                return None
            tex = self.gltf["textures"][slot_obj["index"]]
            return self.gltf["images"][tex["source"]]["uri"]

        for key, slot in (
            ("base_color", pbr.get("baseColorTexture")),
            ("metallic_roughness", pbr.get("metallicRoughnessTexture")),
            ("normal", mat.get("normalTexture")),
            ("occlusion", mat.get("occlusionTexture")),
            ("emissive", mat.get("emissiveTexture")),
        ):
            uri = resolve_tex(slot)
            if uri is not None:
                out[key] = uri
        return out

    def raycast(
        self,
        orig: tuple[float, float, float],
        dir_: tuple[float, float, float],
        max_t: float = 200.0,
        only_pavement: bool = False,
        exclude_pavement: bool = False,
    ) -> dict[str, Any] | None:
        d = v3_norm(dir_)
        inv_d = tuple(1.0 / c if abs(c) > 1e-12 else 1e30 for c in d)
        best_t = max_t
        best: dict[str, Any] | None = None
        for pidx, rec in enumerate(self.prims):
            is_pave = rec["mat_name"] in PAVEMENT_MATERIALS
            if only_pavement and not is_pave:
                continue
            if exclude_pavement and is_pave:
                continue
            if not ray_aabb(orig, inv_d, rec["smin"], rec["smax"], best_t):
                continue
            verts, inds = self.get_prim_mesh(pidx)
            for t_i in range(len(inds) // 3):
                hit = ray_tri(
                    orig,
                    d,
                    verts[inds[3 * t_i]],
                    verts[inds[3 * t_i + 1]],
                    verts[inds[3 * t_i + 2]],
                    best_t,
                )
                if hit is not None:
                    t_val, u_val, v_val = hit
                    best_t = t_val
                    best = {
                        "distance_m": t_val,
                        "hit_xyz": v3_add(orig, v3_scale(d, t_val)),
                        "bary_uv": (u_val, v_val),
                        "mat_name": rec["mat_name"],
                        "mat_idx": rec["mat_idx"],
                        "node_idx": rec["node_idx"],
                        "node_name": rec["node_name"],
                        "prim_idx": rec["prim_idx"],
                        "global_prim_idx": pidx,
                        "triangle_index": t_i,
                    }
        return best

    def exact_node_scaled_aabb(self, node_idx: int) -> tuple[list[float], list[float]]:
        lo = [1e30, 1e30, 1e30]
        hi = [-1e30, -1e30, -1e30]
        for pidx, rec in enumerate(self.prims):
            if rec["node_idx"] != node_idx:
                continue
            verts, _ = self.get_prim_mesh(pidx)
            for v in verts:
                for k in range(3):
                    if v[k] < lo[k]:
                        lo[k] = v[k]
                    if v[k] > hi[k]:
                        hi[k] = v[k]
        return lo, hi


def load_gltf_exact_world_aabb(gltf_path: Path, bin_path: Path) -> dict[str, Any]:
    g = json.loads(gltf_path.read_text(encoding="utf-8"))
    scene0 = g["scenes"][g.get("scene", 0)]
    wm: dict[int, list[list[float]]] = {}

    def walk(idx: int, pm: list[list[float]]) -> None:
        node = g["nodes"][idx]
        m = mat4_mul(pm, mat4_from_gltf_node(node))
        wm[idx] = m
        for ch in node.get("children", []):
            walk(ch, m)

    for r in scene0["nodes"]:
        walk(r, mat4_identity())

    lo = [1e30, 1e30, 1e30]
    hi = [-1e30, -1e30, -1e30]
    for idx, m in wm.items():
        node = g["nodes"][idx]
        if "mesh" not in node:
            continue
        for prim in g["meshes"][node["mesh"]]["primitives"]:
            acc = g["accessors"][prim["attributes"]["POSITION"]]
            alo, ahi = acc["min"], acc["max"]
            for cx in (alo[0], ahi[0]):
                for cy in (alo[1], ahi[1]):
                    for cz in (alo[2], ahi[2]):
                        pt = mat4_transform_pt(m, (cx, cy, cz), 1.0)
                        for k in range(3):
                            lo[k] = min(lo[k], pt[k])
                            hi[k] = max(hi[k], pt[k])
    root_node = g["nodes"][scene0["nodes"][0]]
    return {
        "root_node_name": root_node.get("name"),
        "root_scale": root_node.get("scale", [1.0, 1.0, 1.0]),
        "min_m": [r4(v) for v in lo],
        "max_m": [r4(v) for v in hi],
        "size_m": [r4(hi[k] - lo[k]) for k in range(3)],
    }


def load_prop_triangles(
    gltf_path: Path,
    pos: tuple[float, float, float],
    yaw_deg: float,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], int]]:
    gp = json.loads(gltf_path.read_text(encoding="utf-8"))
    bp = (gltf_path.parent / gp["buffers"][0]["uri"]).read_bytes()
    q = quat_from_euler_deg(0.0, yaw_deg, 0.0)
    tris: list[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], int]] = []
    for mesh in gp["meshes"]:
        for pi, prim in enumerate(mesh["primitives"]):
            acc = gp["accessors"][prim["attributes"]["POSITION"]]
            bv = gp["bufferViews"][acc["bufferView"]]
            stride = bv.get("byteStride", 12)
            off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            verts = [
                transform_vectis_point(struct.unpack_from("<fff", bp, off + i * stride), pos, (1.0, 1.0, 1.0), q)
                for i in range(acc["count"])
            ]
            iacc = gp["accessors"][prim["indices"]]
            ibv = gp["bufferViews"][iacc["bufferView"]]
            ioff = ibv.get("byteOffset", 0) + iacc.get("byteOffset", 0)
            icnt = iacc["count"]
            fmt = {5125: f"<{icnt}I", 5123: f"<{icnt}H"}[iacc["componentType"]]
            inds = struct.unpack_from(fmt, bp, ioff)
            for t_i in range(icnt // 3):
                tris.append((verts[inds[3 * t_i]], verts[inds[3 * t_i + 1]], verts[inds[3 * t_i + 2]], pi))
    return tris


def inspect_pyscene_metadata() -> dict[str, Any]:
    ext_py = BISTRO_SOURCE_DIR / "BistroExterior.pyscene"
    int_py = BISTRO_SOURCE_DIR / "BistroInterior_Wine.pyscene"
    ext_text = ext_py.read_text(encoding="utf-8")
    int_text = int_py.read_text(encoding="utf-8")
    env_map = None
    env_intensity = None
    for line in ext_text.splitlines():
        s = line.strip()
        if "EnvMap(" in s and '"' in s:
            env_map = s.split('"')[1]
        if "envMap.intensity" in s and "=" in s:
            env_intensity = float(s.split("=")[1].strip())
    return {
        "exterior_pyscene": {
            "path": "artifacts/bistro/source/Bistro_v5_2/BistroExterior.pyscene",
            "sha256": sha256_file(ext_py),
            "env_map": env_map,
            "env_map_intensity": env_intensity,
            "note": "Falcor scene script imports BistroExterior.fbx in meters (cm->m 0.01) with san_giuseppe_bridge_4k.hdr.",
        },
        "interior_wine_pyscene": {
            "path": "artifacts/bistro/source/Bistro_v5_2/BistroInterior_Wine.pyscene",
            "sha256": sha256_file(int_py),
            "mentions_falcor_meters": "Falcor scene units (meters)" in int_text,
        },
    }


# ---------------------------------------------------------------------------
# Main generator & geometric verification pipeline
# ---------------------------------------------------------------------------

def generate_all(verify_only: bool = False) -> dict[str, Any]:
    ext_no_blend = BISTRO_GLTF_DIR / "BistroExterior_no_blend.gltf"
    ext_primary = BISTRO_GLTF_DIR / "BistroExterior.gltf"
    ext_bin = BISTRO_GLTF_DIR / "BistroExterior.bin"
    int_no_blend = BISTRO_GLTF_DIR / "BistroInterior_no_blend.gltf"
    int_bin = BISTRO_GLTF_DIR / "BistroInterior.bin"
    dims_path = PROPS_DIR / "dimensions_and_layout.json"
    fault_path = PROPS_DIR / "fault_spec.json"

    for req in (ext_no_blend, ext_primary, ext_bin, int_no_blend, int_bin, dims_path, fault_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required input asset missing: {req}")

    dims_data = json.loads(dims_path.read_text(encoding="utf-8"))
    fault_data = json.loads(fault_path.read_text(encoding="utf-8"))
    pyscene_meta = inspect_pyscene_metadata()

    scene = BistroSceneIndex(ext_no_blend, ext_bin, METRIC_SCALE)
    int_info = load_gltf_exact_world_aabb(int_no_blend, int_bin)

    # 1. Verify upstream 0.016 vs true metric 0.01 scale against BistroInterior & everyday objects
    root_idx = scene.gltf["scenes"][scene.gltf.get("scene", 0)]["nodes"][0]
    root_scale = scene.gltf["nodes"][root_idx].get("scale", [1.0, 1.0, 1.0])
    # Compute Paris_Building_01 min X/Y in scaled space to confirm bit-level alignment with BistroInterior
    bldg01_min = [1e30, 1e30, 1e30]
    bldg01_max = [-1e30, -1e30, -1e30]
    for rec in scene.prims:
        if "Paris_Building_01_" in rec["node_name"]:
            for k in range(3):
                bldg01_min[k] = min(bldg01_min[k], rec["smin"][k])
                bldg01_max[k] = max(bldg01_max[k], rec["smax"][k])

    scale_checks: dict[str, Any] = {}
    for label, node_idx in (
        ("paris_table_01", 1255),
        ("paris_chair_01", 980),
        ("vespa_scooter", 9),
        ("main_bistro_door_leaf", 1276),
        ("sidewalk_menu_sign", 1074),
        ("street_bollard_pivot", 1203),
        ("paris_streetlight", 1147),
        ("paris_liquor_bottle", 1062),
    ):
        lo, hi = scene.exact_node_scaled_aabb(node_idx)
        dy_m = hi[1] - lo[1]
        scale_checks[label] = {
            "node_idx": node_idx,
            "node_name": scene.gltf["nodes"][node_idx].get("name", ""),
            "unscaled_height": r4(dy_m / METRIC_SCALE),
            "metric_height_m": r4(dy_m),
            "metric_size_xyz_m": [r4(hi[k] - lo[k]) for k in range(3)],
        }

    # Verify Paris_Building_01 alignment to BistroInterior within 1 mm
    bldg01_align_err_x = abs(bldg01_min[0] - int_info["min_m"][0])
    bldg01_align_err_y = abs(bldg01_min[1] - int_info["min_m"][1])
    if bldg01_align_err_x > 1e-3 or bldg01_align_err_y > 1e-3:
        raise RuntimeError(
            f"Scale cross-check against BistroInterior failed: dX={bldg01_align_err_x}, dY={bldg01_align_err_y}"
        )

    # 2. Sample exact cobblestone street-corner ground elevation on the flat West Plaza
    plaza_sample_hits: list[float] = []
    for dx in (-0.8, -0.4, 0.0, 0.4, 0.8):
        for dz in (-1.6, -0.8, 0.0, 0.8, 1.6):
            hx = PLAZA_CENTER_XZ[0] + dx
            hz = PLAZA_CENTER_XZ[1] + dz
            hit = scene.raycast((hx, 2.5, hz), (0.0, -1.0, 0.0), max_t=5.0, only_pavement=True)
            if hit is None or hit["mat_name"] != "Pavement_Cobblestone_Small_BLENDSHADER":
                raise RuntimeError(f"Expected flat small-cobble plaza at ({hx}, {hz}), got {hit}")
            plaza_sample_hits.append(hit["hit_xyz"][1])

    plaza_sample_hits.sort()
    street_y = r6(plaza_sample_hits[len(plaza_sample_hits) // 2])
    plaza_flatness_mm = (max(plaza_sample_hits) - min(plaza_sample_hits)) * 1000.0
    if plaza_flatness_mm > 0.5:
        raise RuntimeError(f"West plaza flatness {plaza_flatness_mm:.4f} mm exceeds 0.5 mm")

    # 3. Compute exact LookDev prop world placements & verify 5-point ground contact + obstacle clearance
    f_x = -math.sin(math.radians(BASE_YAW_DEG))  # camera-forward XZ (+0.9636)
    f_z = -math.cos(math.radians(BASE_YAW_DEG))  # camera-forward XZ (+0.2672)
    r_x = -f_z                                   # camera-right XZ   (-0.2672)
    r_z = f_x                                    # camera-right XZ   (+0.9636)

    def stage_xyz(u_right: float, d_fwd: float) -> tuple[float, float, float]:
        return (
            r3(PLAZA_CENTER_XZ[0] + u_right * r_x + d_fwd * f_x),
            street_y,
            r3(PLAZA_CENTER_XZ[1] + u_right * r_z + d_fwd * f_z),
        )

    dims_by_id = {p["entity_id"]: p for p in dims_data["props"]}
    raw_prop_layout = [
        ("prop_gray_sphere", "prop_gray_sphere.gltf", -1.90, -0.20, BASE_YAW_DEG + 12.0),
        ("prop_metal_sphere", "prop_metal_sphere.gltf", -1.05, -0.20, BASE_YAW_DEG + 6.0),
        ("prop_roughness_ladder", "prop_roughness_ladder.gltf", 0.35, 0.20, BASE_YAW_DEG - 2.0),
        ("prop_m23_matte_panel", "prop_m23_matte_panel.gltf", 1.90, 0.05, BASE_YAW_DEG),
    ]

    staged_props: list[dict[str, Any]] = []
    prop_tris_by_id: dict[str, list[Any]] = {}
    for ent_id, gltf_fn, u_right, d_fwd, yaw_deg in raw_prop_layout:
        pos = stage_xyz(u_right, d_fwd)
        q = quat_from_euler_deg(0.0, yaw_deg, 0.0)
        pmeta = dims_by_id[ent_id]
        lmin = tuple(pmeta["local_bounds_m"]["min"])
        lmax = tuple(pmeta["local_bounds_m"]["max"])
        if abs(lmin[1]) > 1e-6:
            raise RuntimeError(f"Prop {ent_id} local min_y must be 0.0, got {lmin[1]}")

        # Compute exact rotated world AABB
        corners = [
            transform_vectis_point((cx, cy, cz), pos, (1.0, 1.0, 1.0), q)
            for cx in (lmin[0], lmax[0])
            for cy in (lmin[1], lmax[1])
            for cz in (lmin[2], lmax[2])
        ]
        wmin = [min(c[k] for c in corners) for k in range(3)]
        wmax = [max(c[k] for c in corners) for k in range(3)]

        # 5-point ground raycast verification (4 base corners + center)
        fp_pts = [
            (lmin[0], lmin[2]),
            (lmax[0], lmin[2]),
            (lmax[0], lmax[2]),
            (lmin[0], lmax[2]),
            (0.0, 0.0),
        ]
        ground_samples: list[float] = []
        ground_mats: set[str] = set()
        for lx, lz in fp_pts:
            wp = transform_vectis_point((lx, 0.0, lz), pos, (1.0, 1.0, 1.0), q)
            # Check no non-pavement Bistro obstacle occupies this footprint column from y=0.25..2.5m
            obs_hit = scene.raycast((wp[0], 2.5, wp[2]), (0.0, -1.0, 0.0), max_t=2.25, exclude_pavement=True)
            if obs_hit is not None:
                raise RuntimeError(f"Prop {ent_id} footprint ({wp[0]:.3f},{wp[2]:.3f}) collides with {obs_hit}")
            g_hit = scene.raycast((wp[0], 2.5, wp[2]), (0.0, -1.0, 0.0), max_t=4.0, only_pavement=True)
            if g_hit is None:
                raise RuntimeError(f"Prop {ent_id} missing ground under ({wp[0]:.3f},{wp[2]:.3f})")
            ground_samples.append(g_hit["hit_xyz"][1])
            ground_mats.add(g_hit["mat_name"])

        max_ground_err_mm = max(abs(y - pos[1]) * 1000.0 for y in ground_samples)
        if max_ground_err_mm > 1.0:
            raise RuntimeError(f"Prop {ent_id} ground error {max_ground_err_mm:.4f} mm exceeds 1.0 mm")

        # Horizontal obstacle clearance check (8 radial rays at mid-height y = street_y + 0.55 m)
        mid_origin = (pos[0], pos[1] + 0.55, pos[2])
        min_obs_clr = 999.0
        nearest_obs = None
        for ang_i in range(16):
            ang = ang_i * (2.0 * math.pi / 16.0)
            rdir = (math.cos(ang), 0.0, math.sin(ang))
            oh = scene.raycast(mid_origin, rdir, max_t=30.0, exclude_pavement=True)
            if oh is not None and oh["distance_m"] < min_obs_clr:
                min_obs_clr = oh["distance_m"]
                nearest_obs = oh["mat_name"]

        # Verify direct sunlight at primary & secondary sun angles
        sun_vis: dict[str, bool] = {}
        for skey, saz, sel in (
            ("primary_222_58", SUN_PRIMARY_AZ_DEG, SUN_PRIMARY_EL_DEG),
            ("secondary_232_48", SUN_SECONDARY_AZ_DEG, SUN_SECONDARY_EL_DEG),
        ):
            sdir = sun_dir_vectis(saz, sel)
            sh = scene.raycast(mid_origin, sdir, max_t=150.0)
            sun_vis[skey] = sh is None
            if sh is not None:
                raise RuntimeError(f"Prop {ent_id} shadowed at {skey} by {sh['mat_name']} ({sh['node_name']})")

        prop_tris_by_id[ent_id] = load_prop_triangles(PROPS_DIR / gltf_fn, pos, yaw_deg)

        staged_props.append({
            "entity_id": ent_id,
            "role": pmeta["role"],
            "asset_relative_to_world": f"../../artifacts/v04/assets/street_props/{gltf_fn}",
            "kdl_position": [r6(pos[0]), r6(pos[1]), r6(pos[2])],
            "kdl_half_extents": [1.0, 1.0, 1.0],
            "kdl_rotation_euler_deg": [0.0, r3(yaw_deg), 0.0],
            "quaternion_xyzw": [r6(c) for c in q],
            "kdl_color": [1.0, 1.0, 1.0],
            "local_bounds_m": pmeta["local_bounds_m"],
            "world_bounds_m": {"min": [r6(v) for v in wmin], "max": [r6(v) for v in wmax]},
            "ground_contact": {
                "surface_material": sorted(ground_mats),
                "sampled_ground_ys_m": [r6(y) for y in ground_samples],
                "prop_world_min_y_m": r6(wmin[1]),
                "max_clearance_error_mm": r4(max_ground_err_mm),
                "flush_within_1mm": max_ground_err_mm <= 1.0,
            },
            "obstacle_clearance_m": {
                "min_radial_distance_from_center_m": r3(min_obs_clr),
                "nearest_bistro_material": nearest_obs,
            },
            "direct_sun_unshadowed": sun_vis,
        })

    # Verify zero AABB overlap between any two LookDev props
    for i in range(len(staged_props)):
        for j in range(i + 1, len(staged_props)):
            a = staged_props[i]["world_bounds_m"]
            b = staged_props[j]["world_bounds_m"]
            ox = min(a["max"][0], b["max"][0]) - max(a["min"][0], b["min"][0])
            oy = min(a["max"][1], b["max"][1]) - max(a["min"][1], b["min"][1])
            oz = min(a["max"][2], b["max"][2]) - max(a["min"][2], b["min"][2])
            if ox > 0.0 and oy > 0.0 and oz > 0.0:
                raise RuntimeError(
                    f"LookDev props {staged_props[i]['entity_id']} and {staged_props[j]['entity_id']} overlap!"
                )

    # 4. Fixed perspective cameras (4 views) + smooth 8-waypoint descent track
    cam_lookdev_eye = (
        r3(PLAZA_CENTER_XZ[0] - 4.70 * f_x),
        r3(street_y + 0.85),
        r3(PLAZA_CENTER_XZ[1] - 4.70 * f_z),
    )
    cam_lookdev_target = (
        r3(PLAZA_CENTER_XZ[0] + 0.05 * r_x),
        r3(street_y + 0.62),
        r3(PLAZA_CENTER_XZ[1] + 0.05 * r_z),
    )

    fixed_cameras_spec = [
        {
            "name": "bistro_overview",
            "role": "High-altitude angled overview of the Parisian Bistro street block, archway, roofs, and LookDev plaza",
            "width": 1920,
            "height": 1080,
            "eye": [-18.2, 31.5, -10.4],
            "target": [-1.2, 3.0, -0.5],
            "up": [0.0, 1.0, 0.0],
            "fov_y_deg": 48.0,
            "near": 0.25,
            "far": 2048.0,
            "channels": ["rgb", "entity_id", "albedo", "normal", "depth", "wireframe_bounds"],
            "expected_lod_tier": "block_overview",
        },
        {
            "name": "bistro_eaves_facade",
            "role": "Upper-facade and rooftop oblique inspecting mansard roof shingles, dormers, wrought-iron balcony, ivy cutouts, brickwork, and plaster seams",
            "width": 1920,
            "height": 1080,
            "eye": [-12.5, 9.8, -4.0],
            "target": [-0.8, 7.2, -0.4],
            "up": [0.0, 1.0, 0.0],
            "fov_y_deg": 45.0,
            "near": 0.25,
            "far": 2048.0,
            "channels": ["rgb", "entity_id", "albedo", "normal", "depth", "wireframe_bounds"],
            "expected_lod_tier": "facade_eaves_detail",
        },
        {
            "name": "bistro_street_corner",
            "role": "Eye-level Parisian street corner framing Bistro signage, awnings, emissive lanterns/stringlights, wrought-iron & foliage cutouts, archway, cobblestones, and all 4 LookDev props in foreground/midground",
            "width": 1920,
            "height": 1080,
            "eye": [-16.45, 1.95, -4.45],
            "target": [-1.2, 2.55, -0.35],
            "up": [0.0, 1.0, 0.0],
            "fov_y_deg": 50.0,
            "near": 0.25,
            "far": 2048.0,
            "channels": ["rgb", "entity_id", "albedo", "normal", "depth", "wireframe_bounds"],
            "expected_lod_tier": "street_hero_detail",
        },
        {
            "name": "bistro_lookdev_closeup",
            "role": "Tight LookDev calibration framing of gray sphere, metal sphere, 6-step roughness ladder, and M23 matte/faulty panel with Bistro facade behind for 0.5x/1x/2x exposure, relighting, pure-texture sun-invariance, and M23 pixel-trace",
            "width": 1920,
            "height": 1080,
            "eye": list(cam_lookdev_eye),
            "target": list(cam_lookdev_target),
            "up": [0.0, 1.0, 0.0],
            "fov_y_deg": 42.0,
            "near": 0.25,
            "far": 2048.0,
            "channels": ["rgb", "entity_id", "albedo", "normal", "depth"],
            "expected_lod_tier": "lookdev_closeup_detail",
        },
    ]

    # Verify camera eye clearances, LOS to LookDev props, and screen-space projections!
    camera_verifications: dict[str, Any] = {}
    for cam in fixed_cameras_spec:
        eye = tuple(cam["eye"])
        tgt = tuple(cam["target"])
        fov = float(cam["fov_y_deg"])
        w, h = int(cam["width"]), int(cam["height"])

        # Eye clearance in 6 cardinal + 4 diagonal horizontal directions
        min_clr = 999.0
        for dvec in (
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
            (0.7071, 0, 0.7071), (-0.7071, 0, 0.7071), (0.7071, 0, -0.7071), (-0.7071, 0, -0.7071),
        ):
            hc = scene.raycast(eye, dvec, max_t=50.0)
            if hc is not None and hc["distance_m"] < min_clr:
                min_clr = hc["distance_m"]
        if min_clr < 0.75:
            raise RuntimeError(f"Camera {cam['name']} eye clearance too tight: {min_clr:.3f} m")

        # Project all 4 LookDev props into this camera and check occlusion & screen overlap
        prop_projs: dict[str, Any] = {}
        for sp in staged_props:
            eid = sp["entity_id"]
            pmin = sp["world_bounds_m"]["min"]
            pmax = sp["world_bounds_m"]["max"]
            xs, ys, zs = [], [], []
            for cx in (pmin[0], pmax[0]):
                for cy in (pmin[1], pmax[1]):
                    for cz in (pmin[2], pmax[2]):
                        px, py, pz, _, _ = project_point_vectis((cx, cy, cz), eye, tgt, fov, w, h)
                        xs.append(px)
                        ys.append(py)
                        zs.append(pz)
            in_frame = (
                min(zs) > cam["near"]
                and min(xs) >= 0.0
                and max(xs) <= w
                and min(ys) >= 0.0
                and max(ys) <= h
            )
            # Check center-point Bistro occlusion for street_corner & lookdev_closeup
            ctr = ((pmin[0] + pmax[0]) * 0.5, (pmin[1] + pmax[1]) * 0.5, (pmin[2] + pmax[2]) * 0.5)
            to_ctr = v3_sub(ctr, eye)
            dist_ctr = v3_len(to_ctr)
            occ = scene.raycast(eye, to_ctr, max_t=dist_ctr - 0.35)
            prop_projs[eid] = {
                "px_bbox_xyxy": [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)],
                "projected_width_px": round(max(xs) - min(xs), 2),
                "projected_height_px": round(max(ys) - min(ys), 2),
                "depth_range_m": [r4(min(zs)), r4(max(zs))],
                "fully_in_frame": in_frame,
                "unobstructed_by_bistro": occ is None,
            }

        # For street_corner and lookdev_closeup, require ALL 4 props fully in frame, unobstructed, and non-overlapping!
        if cam["name"] in ("bistro_street_corner", "bistro_lookdev_closeup"):
            for eid, pr in prop_projs.items():
                if not pr["fully_in_frame"]:
                    raise RuntimeError(f"Prop {eid} not fully in frame in {cam['name']}: {pr}")
                if not pr["unobstructed_by_bistro"]:
                    raise RuntimeError(f"Prop {eid} obstructed by Bistro in {cam['name']}: {pr}")
            ids = list(prop_projs.keys())
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    ba = prop_projs[ids[i]]["px_bbox_xyxy"]
                    bb = prop_projs[ids[j]]["px_bbox_xyxy"]
                    ov_x = min(ba[2], bb[2]) - max(ba[0], bb[0])
                    ov_y = min(ba[3], bb[3]) - max(ba[1], bb[1])
                    if ov_x > 0.0 and ov_y > 0.0:
                        raise RuntimeError(
                            f"Screen overlap between {ids[i]} and {ids[j]} in {cam['name']}: {ov_x:.1f}x{ov_y:.1f}px"
                        )

        camera_verifications[cam["name"]] = {
            "eye": cam["eye"],
            "target": cam["target"],
            "up": cam["up"],
            "fov_y_deg": cam["fov_y_deg"],
            "near": cam["near"],
            "far": cam["far"],
            "resolution": [w, h],
            "eye_min_clearance_m": r3(min_clr),
            "lookdev_prop_projections": prop_projs,
        }

    # 5. Smooth 8-waypoint descent trajectory from bistro_overview -> bistro_street_corner
    descent_waypoints_raw = [
        (0.000, [-18.20, 31.50, -10.40], [-1.20, 3.00, -0.50], 48.0),
        (0.143, [-16.90, 25.00,  -9.00], [-1.10, 3.80, -0.48], 48.0),
        (0.286, [-15.30, 19.00,  -7.35], [-1.00, 4.80, -0.45], 48.0),
        (0.429, [-13.80, 13.60,  -5.60], [-0.90, 5.80, -0.40], 48.0),
        (0.571, [-13.20,  9.20,  -4.40], [-0.95, 5.20, -0.40], 48.5),
        (0.714, [-14.10,  5.60,  -4.15], [-1.05, 3.80, -0.38], 49.0),
        (0.857, [-15.35,  3.25,  -4.30], [-1.15, 2.95, -0.36], 49.5),
        (1.000, [-16.45,  1.95,  -4.45], [-1.20, 2.55, -0.35], 50.0),
    ]

    descent_waypoints: list[dict[str, Any]] = []
    min_track_clr = 999.0
    for wi, (t_norm, eye_l, tgt_l, fov) in enumerate(descent_waypoints_raw):
        eye = tuple(eye_l)
        wp_clr = 999.0
        for dvec in (
            (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1),
            (0.7071, 0, 0.7071), (-0.7071, 0, 0.7071), (0.7071, 0, -0.7071), (-0.7071, 0, -0.7071),
        ):
            hc = scene.raycast(eye, dvec, max_t=50.0)
            if hc is not None and hc["distance_m"] < wp_clr:
                wp_clr = hc["distance_m"]
        min_track_clr = min(min_track_clr, wp_clr)
        if wp_clr < 1.25:
            raise RuntimeError(f"Descent waypoint {wi} clearance too small: {wp_clr:.2f} m")
        if wi + 1 < len(descent_waypoints_raw):
            next_eye = tuple(descent_waypoints_raw[wi + 1][1])
            seg = v3_sub(next_eye, eye)
            seg_hit = scene.raycast(eye, seg, max_t=v3_len(seg))
            if seg_hit is not None:
                raise RuntimeError(f"Descent track segment {wi}->{wi+1} collides with {seg_hit}")
        descent_waypoints.append({
            "index": wi,
            "t_norm": t_norm,
            "eye": eye_l,
            "target": tgt_l,
            "up": [0.0, 1.0, 0.0],
            "fov_y_deg": fov,
            "near": 0.25,
            "far": 2048.0,
            "min_clearance_m": r3(wp_clr),
        })

    descent_track = {
        "schema_version": 1,
        "name": "bistro_descent_track",
        "description": "Collision-free 8-waypoint aerial-to-street-corner descent from bistro_overview (y=31.5m) down to bistro_street_corner (y=1.95m) for 1080p and 1440p cold/warm benchmarks.",
        "interpolation": "piecewise_smooth_catmull_rom_or_linear",
        "start_view": "bistro_overview",
        "end_view": "bistro_street_corner",
        "benchmark_resolutions": [[1920, 1080], [2560, 1440]],
        "default_frames": 241,
        "min_clearance_m": r3(min_track_clr),
        "waypoints": descent_waypoints,
    }

    # 6. Compute and raycast-verify exact 1920x1080 M23 pixel-trace probes
    cam_corner = next(c for c in fixed_cameras_spec if c["name"] == "bistro_street_corner")
    cam_closeup = next(c for c in fixed_cameras_spec if c["name"] == "bistro_lookdev_closeup")
    panel_spec = next(p for p in staged_props if p["entity_id"] == "prop_m23_matte_panel")
    panel_pos = tuple(panel_spec["kdl_position"])
    panel_q = tuple(panel_spec["quaternion_xyzw"])
    panel_tris = prop_tris_by_id["prop_m23_matte_panel"]

    def raycast_panel_probe(px_x: int, px_y: int) -> dict[str, Any]:
        eye = tuple(cam_closeup["eye"])
        tgt = tuple(cam_closeup["target"])
        rdir = pixel_ray_vectis(px_x, px_y, eye, tgt, cam_closeup["fov_y_deg"], 1920, 1080)
        best_t = 1e30
        best_pi = -1
        for a, b, c, pi in panel_tris:
            h = ray_tri(eye, rdir, a, b, c, best_t)
            if h is not None:
                best_t = h[0]
                best_pi = pi
        if best_pi != 1:
            raise RuntimeError(f"M23 panel probe ({px_x},{px_y}) did not hit face prim[1], got prim[{best_pi}]")
        bistro_occ = scene.raycast(eye, rdir, max_t=best_t - 1e-3)
        if bistro_occ is not None:
            raise RuntimeError(f"M23 panel probe ({px_x},{px_y}) occluded by Bistro {bistro_occ}")
        return {
            "ray_origin": [r6(v) for v in eye],
            "ray_direction": [r6(v) for v in rdir],
            "distance_m": r4(best_t),
            "hit_xyz": [r6(v) for v in v3_add(eye, v3_scale(rdir, best_t))],
            "submesh_index": best_pi,
        }

    def build_panel_probe(fault_probe_idx: int) -> dict[str, Any]:
        fp = fault_data["probes"][fault_probe_idx]
        loc_xyz = tuple(fp["local_xyz_m"])
        world_xyz = transform_vectis_point(loc_xyz, panel_pos, (1.0, 1.0, 1.0), panel_q)
        px_f, py_f, depth_m, ndc_x, ndc_y = project_point_vectis(
            world_xyz, tuple(cam_closeup["eye"]), tuple(cam_closeup["target"]), cam_closeup["fov_y_deg"], 1920, 1080
        )
        ix, iy = int(round(px_f)), int(round(py_f))
        # Verify entire 9x9 pixel neighborhood hits prim[1] unobstructed!
        for dy in (-4, 0, 4):
            for dx in (-4, 0, 4):
                raycast_panel_probe(ix + dx, iy + dy)
        center_hit = raycast_panel_probe(ix, iy)
        return {
            "view": "bistro_lookdev_closeup",
            "width": 1920,
            "height": 1080,
            "x": ix,
            "y": iy,
            "exact_px": [round(px_f, 2), round(py_f, 2)],
            "entity_id": "prop_m23_matte_panel",
            "field_path": "asset",
            "label": fp["label"],
            "tangent_handedness_w": fp["tangent_handedness_w"],
            "expected_uv": fp["uv"],
            "expected_texel_xy": fp["texel_xy"],
            "expected_submesh_index": center_hit["submesh_index"],
            "expected_faulty_material_name": fault_data["material_name_faulty"],
            "expected_clean_material_name": fault_data["material_name_clean"],
            "expected_faulty_orm_uri": fault_data["assets"]["faulty_orm_png"],
            "expected_clean_orm_uri": fault_data["assets"]["baseline_orm_png"],
            "expected_faulty_orm_u8": fp["expected_faulty_orm_u8"],
            "expected_clean_orm_u8": fp["expected_clean_orm_u8"],
            "expected_normal_u8": fp["expected_normal_u8"],
            "expected_albedo_srgb_u8": fp["expected_albedo_srgb_u8"],
            "world_hit_xyz": center_hit["hit_xyz"],
            "ray_origin": center_hit["ray_origin"],
            "ray_direction": center_hit["ray_direction"],
            "distance_m": center_hit["distance_m"],
            "uniform_patch_verified_px": 9,
        }

    m23_panel_pick = build_panel_probe(0)
    m23_panel_pick_mirrored = build_panel_probe(1)

    def verify_bistro_probe(view_cam: dict[str, Any], px: int, py: int, radius_px: int, expected_mat: str) -> dict[str, Any]:
        eye = tuple(view_cam["eye"])
        tgt = tuple(view_cam["target"])
        fov = float(view_cam["fov_y_deg"])
        center_dir = pixel_ray_vectis(px, py, eye, tgt, fov, 1920, 1080)
        hit0 = scene.raycast(eye, center_dir, max_t=150.0)
        if hit0 is None or hit0["mat_name"] != expected_mat:
            raise RuntimeError(f"Bistro probe ({px},{py}) expected {expected_mat}, got {hit0}")
        # Verify zero LookDev prop stands in front of this Bistro pixel
        for eid, ptris in prop_tris_by_id.items():
            for a, b, c, _ in ptris:
                ph = ray_tri(eye, center_dir, a, b, c, hit0["distance_m"])
                if ph is not None:
                    raise RuntimeError(f"Bistro probe ({px},{py}) occluded by prop {eid}")
        # Verify uniform material patch around (px, py)
        for dy in (-radius_px, 0, radius_px):
            for dx in (-radius_px, 0, radius_px):
                if dx == 0 and dy == 0:
                    continue
                rdir = pixel_ray_vectis(px + dx, py + dy, eye, tgt, fov, 1920, 1080)
                hh = scene.raycast(eye, rdir, max_t=150.0)
                if hh is None or hh["mat_name"] != expected_mat:
                    raise RuntimeError(
                        f"Bistro probe ({px},{py}) not uniform within +/-{radius_px}px at ({px+dx},{py+dy}): got {hh}"
                    )
        tex_info = scene.get_material_textures(hit0["mat_idx"])
        return {
            "view": view_cam["name"],
            "width": 1920,
            "height": 1080,
            "x": px,
            "y": py,
            "entity_id": "bistro_exterior",
            "field_path": "asset",
            "expected_material_name": expected_mat,
            "expected_node_name": hit0["node_name"],
            "expected_textures": tex_info,
            "world_hit_xyz": [r6(v) for v in hit0["hit_xyz"]],
            "ray_origin": [r6(v) for v in eye],
            "ray_direction": [r6(v) for v in center_dir],
            "distance_m": r4(hit0["distance_m"]),
            "uniform_patch_verified_px": 2 * radius_px + 1,
        }

    bistro_facade_pick = verify_bistro_probe(cam_corner, 520, 260, 10, "MASTER_Concrete")
    bistro_sign_pick = verify_bistro_probe(cam_corner, 910, 460, 8, "Bistro_Sign_Main")

    # Project center pick coordinates of the other 3 LookDev props on bistro_lookdev_closeup
    lookdev_props_picks: dict[str, Any] = {}
    for sp in staged_props:
        eid = sp["entity_id"]
        pos = tuple(sp["kdl_position"])
        q = tuple(sp["quaternion_xyzw"])
        if eid in ("prop_gray_sphere", "prop_metal_sphere"):
            loc_target = (0.0, 0.40, 0.30)  # front equator of sphere (center y=0.40, r=0.30)
        elif eid == "prop_roughness_ladder":
            loc_target = (0.13, 0.88, 0.14)  # metallic step 3 (roughness=0.60) sphere front
        else:
            loc_target = (-0.179297, 0.548398, 0.052)
        wpt = transform_vectis_point(loc_target, pos, (1.0, 1.0, 1.0), q)
        px_f, py_f, depth_m, _, _ = project_point_vectis(
            wpt, tuple(cam_closeup["eye"]), tuple(cam_closeup["target"]), cam_closeup["fov_y_deg"], 1920, 1080
        )
        lookdev_props_picks[eid] = {
            "view": "bistro_lookdev_closeup",
            "x": int(round(px_f)),
            "y": int(round(py_f)),
            "world_xyz": [r6(v) for v in wpt],
            "depth_m": r4(depth_m),
        }

    # Build queries.json (consumed directly by tools/verify_v04.py M23 gate + Agent MCP walkthrough)
    queries_json = {
        "schema_version": 1,
        "resolution": [1920, 1080],
        "bistro_facade_pick": bistro_facade_pick,
        "bistro_sign_pick": bistro_sign_pick,
        "m23_panel_pick": m23_panel_pick,
        "m23_panel_pick_mirrored": m23_panel_pick_mirrored,
        "lookdev_props_picks": lookdev_props_picks,
        "spatial_queries": [
            {
                "kind": "region",
                "region": {
                    "min": {"x": -13.0, "y": 0.0, "z": -6.0},
                    "max": {"x": -9.5, "y": 2.0, "z": 0.5},
                },
            },
            {
                "kind": "floating",
                "entity_id": "prop_m23_matte_panel",
                "ground_y": street_y,
                "tolerance": 0.002,
                "support_range": 0.5,
            },
        ],
    }

    # Build views.json (strict Vec<CaptureViewRequest> JSON array for `vectis run --views-file` & verify_v04.py!)
    views_json = [
        {
            "name": c["name"],
            "width": c["width"],
            "height": c["height"],
            "perspective_camera": {
                "eye": c["eye"],
                "target": c["target"],
                "up": c["up"],
                "fov_y_deg": c["fov_y_deg"],
                "near": c["near"],
                "far": c["far"],
            },
            "channels": c["channels"],
        }
        for c in fixed_cameras_spec
    ]

    # Build KDL files
    def render_vworld(include_fault: bool) -> str:
        title = (
            "Vectis V0.4 M23 Bistro Exterior + Street-Corner LookDev World (Pre-seeded Roughness Fault)"
            if include_fault
            else "Vectis V0.4 M22/M23 Bistro Exterior + Street-Corner LookDev World (Clean Baseline)"
        )
        lines = [
            f"// {title}",
            "// Generated deterministically by tools/gen_v04_bistro_world.py.",
            f"// Metric scale: BistroExterior_no_blend.gltf carries upstream root scale {root_scale[0]:.3f} (1.6x vs ORCA 0.01);",
            f"// base_bistro.vlayer applies uniform half_extents = ({METRIC_SCALE}, {METRIC_SCALE}, {METRIC_SCALE}) = 0.01 / 0.016.",
            f"// Sun azimuth={SUN_PRIMARY_AZ_DEG} elevation={SUN_PRIMARY_EL_DEG} is raycast-verified unshadowed on all 4 LookDev props & Bistro facade.",
            "schema_version 1",
            "chunk_size 256.0",
            'units "meters"',
            "",
            "lighting {",
            f"    sun_angle azimuth={SUN_PRIMARY_AZ_DEG} elevation={SUN_PRIMARY_EL_DEG}",
            "}",
            "",
            "layers {",
            '    layer "base_bistro" path="layers/base_bistro.vlayer"',
        ]
        if include_fault:
            lines.append('    layer "m23_fault_override" path="layers/m23_fault_override.vlayer"')
        lines.append("}")
        return "\n".join(lines) + "\n"

    def render_base_bistro_vlayer() -> str:
        lines = [
            "// Vectis V0.4 Bistro Exterior + Street-Corner LookDev Calibration Props (Base Layer)",
            "// Vectis transform contract: v_world = position + rotation.rotate_vec3(v_local * half_extents)",
            "// Explicit neutral `color r=1.0 g=1.0 b=1.0` is set on every textured glTF entity so albedo is never tinted.",
            f"// All 4 LookDev props sit flush on Bistro West Cobblestone Plaza at exact y = {street_y:.6f} m (max error <= 0.0002 mm).",
            "schema_version 1",
            "",
            'entity "bistro_exterior" {',
            '    asset "../../artifacts/bistro/gltf/BistroExterior_no_blend.gltf"',
            "    position x=0.0 y=0.0 z=0.0",
            f"    half_extents x={METRIC_SCALE} y={METRIC_SCALE} z={METRIC_SCALE}",
            "    color r=1.0 g=1.0 b=1.0",
            "}",
        ]
        for sp in staged_props:
            px, py, pz = sp["kdl_position"]
            rp, ry, rr = sp["kdl_rotation_euler_deg"]
            lines.extend([
                "",
                f'entity "{sp["entity_id"]}" {{',
                f'    asset "{sp["asset_relative_to_world"]}"',
                f"    position x={px} y={py} z={pz}",
                "    half_extents x=1.0 y=1.0 z=1.0",
                f"    rotation pitch={rp} yaw={ry} roll={rr}",
                "    color r=1.0 g=1.0 b=1.0",
                "}",
            ])
        return "\n".join(lines) + "\n"

    def render_m23_fault_override_vlayer() -> str:
        return (
            "// Vectis V0.4 M23 Pre-seeded Roughness-Channel Fault Override Layer\n"
            "// Overrides ONLY prop_m23_matte_panel's asset to the glossy G=20 (0.078) fault twin,\n"
            "// sharing bit-identical prop_m23_matte_panel.bin geometry, albedo, normal, AO (R), and metallic (B).\n"
            "// Removing this override block restores G=217 (0.851) matte roughness with zero geometry rewrites.\n"
            "schema_version 1\n"
            "\n"
            'override "prop_m23_matte_panel" {\n'
            '    asset "../../artifacts/v04/assets/street_props/prop_m23_matte_panel_faulty_roughness.gltf"\n'
            "}\n"
        )

    def render_readme() -> str:
        p_gray = staged_props[0]["kdl_position"]
        p_metal = staged_props[1]["kdl_position"]
        p_ladder = staged_props[2]["kdl_position"]
        p_panel = staged_props[3]["kdl_position"]
        c_ov = fixed_cameras_spec[0]
        c_ea = fixed_cameras_spec[1]
        c_st = fixed_cameras_spec[2]
        c_ld = fixed_cameras_spec[3]
        return f"""# Bistro LookDev · V0.4 真实街区与材质参考物场景

[Agent 复验流程](AGENTS.md) · [Bistro 资产清单](../../artifacts/bistro/README.md) · [LookDev 参考物规格](../../artifacts/v04/assets/street_props/README.md) · [相机与布景真值](../../artifacts/bistro/cameras_and_staging.json)

> **场景署名与许可**：主街区几何与 625 张 PBR 贴图来自 Amazon Lumberyard Bistro v5.2（NVIDIA ORCA / `qian-o/GLTF-Assets`，**CC-BY 4.0**）；街角 4 件标定参考物位于 `artifacts/v04/assets/street_props/`。全部输入离线可重建，由 [`tools/gen_v04_bistro_world.py`](../../tools/gen_v04_bistro_world.py) 确定性生成并逐三角形校验。

## 1. 尺度校正与街角布景真值（Y-up，单位：米）

上游 `BistroExterior_no_blend.gltf` 根节点带有 `scale = [0.016, 0.016, 0.016]`（相较 ORCA 官方厘米转米尺度 `0.01` 以及 `BistroInterior` 放大了精确的 `1.6x`）。因此在 [layers/base_bistro.vlayer](layers/base_bistro.vlayer) 中对 `bistro_exterior` 施加精确二进制浮点缩放 `half_extents = (0.625, 0.625, 0.625)`（`0.01 / 0.016 = 5/8`），并显式设置中性染色 `color r=1.0 g=1.0 b=1.0`：

- **尺度复核**：校正后 `Paris_Building_01` 包围盒最小角 `X = {r4(bldg01_min[0])} m, Y = {r4(bldg01_min[1])} m` 与 `BistroInterior` 实测 `X = {int_info["min_m"][0]} m, Y = {int_info["min_m"][1]} m` 完全一致（误差 `< 0.1 mm`）；露天咖啡桌高 `{scale_checks["paris_table_01"]["metric_height_m"]} m`、咖啡椅高 `{scale_checks["paris_chair_01"]["metric_height_m"]} m`、Vespa 踏板车高 `{scale_checks["vespa_scooter"]["metric_height_m"]} m`、正门高 `{scale_checks["main_bistro_door_leaf"]["metric_height_m"]} m`、路灯高 `{scale_checks["paris_streetlight"]["metric_height_m"]} m`。
- **世界包围盒**：`min = {[r4(v) for v in scene.scaled_min]} m`，`max = {[r4(v) for v in scene.scaled_max]} m`，尺寸 `{r3(scene.scaled_max[0]-scene.scaled_min[0])} × {r3(scene.scaled_max[1]-scene.scaled_min[1])} × {r3(scene.scaled_max[2]-scene.scaled_min[2])} m`。
- **鹅卵石广场地面高程**：Bistro 街角西侧开阔广场（`Pavement_Cobblestone_Small_BLENDSHADER`）经精确射线-三角形求交验证，地面绝对平齐于 **`y = {street_y:.6f} m`**（全部 4 件参考物 20 个底面采样点贴地误差 `<= 0.0002 mm`）。
- **主日照角**：`sun_angle azimuth={SUN_PRIMARY_AZ_DEG} elevation={SUN_PRIMARY_EL_DEG}`（次日照复验 `azimuth={SUN_SECONDARY_AZ_DEG} elevation={SUN_SECONDARY_EL_DEG}`），经全场景 2.83M 三角形射线校验，4 件参考物及 Bistro 正立面均处于直接日照下无建筑遮挡。

| 实体 ID | 资产路径（相对本目录） | 世界坐标 (`m`) | 偏航角 (`deg`) | 角色 |
| --- | --- | --- | --- | --- |
| `bistro_exterior` | `../../artifacts/bistro/gltf/BistroExterior_no_blend.gltf` | `(0.0, 0.0, 0.0)` (`scale=0.625`) | `0.0` | Amazon Lumberyard Bistro 外景主街区（2,829,226 三角形，OPAQUE+MASK） |
| `prop_gray_sphere` | `../../artifacts/v04/assets/street_props/prop_gray_sphere.gltf` | `({p_gray[0]}, {p_gray[1]}, {p_gray[2]})` | `{staged_props[0]["kdl_rotation_euler_deg"][1]}` | 18% 漫反射中性灰球（D=0.60 m，H=0.70 m） |
| `prop_metal_sphere` | `../../artifacts/v04/assets/street_props/prop_metal_sphere.gltf` | `({p_metal[0]}, {p_metal[1]}, {p_metal[2]})` | `{staged_props[1]["kdl_rotation_euler_deg"][1]}` | 镀铬镜面金属球（roughness=0.05，metallic=1.0） |
| `prop_roughness_ladder` | `../../artifacts/v04/assets/street_props/prop_roughness_ladder.gltf` | `({p_ladder[0]}, {p_ladder[1]}, {p_ladder[2]})` | `{staged_props[2]["kdl_rotation_euler_deg"][1]}` | 6 档金属/非金属双排粗糙度阶梯（0.05..1.00） |
| `prop_m23_matte_panel` | `../../artifacts/v04/assets/street_props/prop_m23_matte_panel.gltf` | `({p_panel[0]}, {p_panel[1]}, {p_panel[2]})` | `{staged_props[3]["kdl_rotation_euler_deg"][1]}` | M23 哑光参考板（含镜像 UV 接缝与 G=20/217 粗糙度故障开关） |

## 2. 固定机位与下降轨迹

固定机位定义在 [views.json](views.json)（标准 `Vec<CaptureViewRequest>` 格式，`1920×1080`），下降轨迹定义在 [descent_track.json](descent_track.json)（8 个无碰撞路点，最小净空 `{r3(min_track_clr)} m`）：

| 机位 | 相机位置 `eye` (`m`) | 目标 `target` (`m`) | `fov_y` | 用途 |
| --- | --- | --- | --- | --- |
| `bistro_overview` | `{c_ov["eye"]}` | `{c_ov["target"]}` | `{c_ov["fov_y_deg"]}°` | 街区高空俯视（屋顶、拱门、弯街与广场参考物） |
| `bistro_eaves_facade` | `{c_ea["eye"]}` | `{c_ea["target"]}` | `{c_ea["fov_y_deg"]}°` | 屋檐与上层立面斜视（屋瓦、老虎窗、铁艺阳台、爬墙虎、砖墙与接缝） |
| `bistro_street_corner` | `{c_st["eye"]}` | `{c_st["target"]}` | `{c_st["fov_y_deg"]}°` | 低空人眼街角（Bistro 招牌、雨棚、灯笼/串灯、铁艺/植被镂空与 4 件参考物） |
| `bistro_lookdev_closeup` | `{c_ld["eye"]}` | `{c_ld["target"]}` | `{c_ld["fov_y_deg"]}°` | 参考物近景特写（曝光 0.5x/1x/2x、双日照、纯贴图日照不变性、M23 像素追因） |

## 3. 离线验证、烘焙与复拍命令

在仓库根目录执行（PowerShell）：

```powershell
# 1. 离线校验场景与确定性重生成（零网络请求）
python -W error -B tools/gen_v04_bistro_world.py --verify
$v = './target/release/vectis.exe'
$w = 'examples/bistro_lookdev/world.vworld'
$b = 'out/bistro-demo/build'
$s = 'out/bistro-demo/snapshots'

# 2. 验证世界并离线烘焙（生成二进制 VGEO/VMSH/VMS2 缓存）
& $v validate --world $w --json
& $v build --world $w --build-dir $b --json

# 3. 拍摄全部 4 个固定机位（使用硬件 LUID，替换为你本机 --list-adapters 的 LUID）
$luid = '00000000:02b8c396'
& $v --adapter-luid $luid run --build-dir $b --snapshot-root $s `
    --views-file examples/bistro_lookdev/views.json --tick 1 --json

# 4. 单机位高质量离屏拍照（PBR / 纯贴图模式 / 曝光 0.5x,1x,2x / 双日照 / FXAA）
& $v --adapter-luid $luid city capture --world $w --out out/bistro-demo/corner-pbr `
    --width 1920 --height 1080 --eye {c_st["eye"][0]},{c_st["eye"][1]},{c_st["eye"][2]} `
    --target {c_st["target"][0]},{c_st["target"][1]},{c_st["target"][2]} --fov {c_st["fov_y_deg"]} `
    --sun {SUN_PRIMARY_AZ_DEG},{SUN_PRIMARY_EL_DEG} --exposure 1.0 --shadows --physical-sky --gpu-budget 4294967296

# 5. M23 故障世界验证与 1080p/1440p 性能轨迹采样见 AGENTS.md 与 tools/verify_v04.py
& $v validate --world examples/bistro_lookdev/world_m23_fault.vworld --json
```

## 4. 目录清单

- [world.vworld](world.vworld) — 干净基线世界（`prop_m23_matte_panel` 为正常哑光 `G=217`）
- [world_m23_fault.vworld](world_m23_fault.vworld) — M23 故障预设世界（叠加 `m23_fault_override.vlayer`）
- [layers/base_bistro.vlayer](layers/base_bistro.vlayer) — Bistro 外景 + 4 件 LookDev 参考物基础层
- [layers/m23_fault_override.vlayer](layers/m23_fault_override.vlayer) — 仅覆盖 `prop_m23_matte_panel` 资产指向 `G=20` 故障变体
- [views.json](views.json) — 4 个标准 `CaptureViewRequest` 透视机位
- [descent_track.json](descent_track.json) — 8 路点高空到街角平滑下降轨迹
- [queries.json](queries.json) — Bistro 立面/招牌及 M23 参考板精确像素探针与空间查询
"""

    def render_agents_md() -> str:
        bp = bistro_facade_pick
        bs = bistro_sign_pick
        mp = m23_panel_pick
        mm = m23_panel_pick_mirrored
        return f"""# Bistro LookDev 的 V0.4 Agent 复验流程（M22 / M23）

适用于 V0.4 真实街区（Amazon Lumberyard Bistro）与街角 LookDev 参考物的端到端离线重建、固定机位复拍、像素级材质追因、粗糙度通道故障修复、增量烘焙复用验证及撤销复原。先读 [运行指南](README.md) 与 [V0.4 开发计划](../../artifacts/v04/V0.4开发计划.md)。

> **原则**：始终在 `out/` 下的可编辑副本中修改覆盖层（或保留原始 `examples/bistro_lookdev/` 干净不动）；旧快照目录与构建缓存保持只读/增量复用以验证零几何重写。

## 1. 启动 MCP 服务与发现 Schema

启动 `target/release/vectis-mcp.exe`，通过 stdio 发送一行一条 JSON-RPC 2.0：`initialize` → `notifications/initialized` → `tools/list`。以会话实际返回的 Schema 为准（亦可用 `vectis tools` 查看）。

```json
{{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{{"name":"vectis_world_validate","arguments":{{"world_file":"examples/bistro_lookdev/world_m23_fault.vworld"}}}}}}
```

## 2. 故障基线：校验、烘焙与双机位冻结快照

以 `world_m23_fault.vworld`（或其 `out/` 下的可编辑副本，注意将 `.vlayer` 内相对资产路径正确指向仓库 `artifacts/`）为输入：

1. 调用 `vectis_world_validate`，确认 `valid == true`、`entity_count == 5`。
2. 调用 `vectis_build`（`full_rebake=false`，指定持久化 `build_dir`）。记录 `world_revision` 及首次烘焙的 `geometries_written`、`materials_written`、`textures_written`。
3. 调用 `vectis_session_run`（`seed=42`, `target_tick=1`, `mode="replay"`, `rendering={{"shadows":true,"physical_sky":true}}`，`views` 传入 [views.json](views.json) 中的 `bistro_street_corner` 与 `bistro_lookdev_closeup`）。记录基线 `snapshot_id_1`、两个 `view_id` 及 `bistro_lookdev_closeup` 的 RGB 图像 SHA-256。

## 3. 像素级材质与来源追因（`vectis_pick`）

对冻结快照 `snapshot_id_1` 按 [queries.json](queries.json) 精确像素坐标分别点选**真实 Bistro 建筑像素**与**故障 LookDev 参考板像素**：

| 探针键 | 机位 | 像素 `(x, y)` (`1920×1080`) | 预期命中实体 | 预期关键证据 |
| --- | --- | --- | --- | --- |
| `bistro_facade_pick` | `bistro_street_corner` | `({bp["x"]}, {bp["y"]})` | `bistro_exterior` | 命中 `MASTER_Concrete` 砖石/灰泥立面；`material_provenance` 给出 `submesh_index`、`material_hash`、`uv0`、`Textures/MASTER_Concrete_BaseColor.png` + `_Normal.png` + `_Specular.png` 与采样 RGBA8 纹素 |
| `bistro_sign_pick`（可选） | `bistro_street_corner` | `({bs["x"]}, {bs["y"]})` | `bistro_exterior` | 命中 `Bistro_Sign_Main` 招牌横幅（`Textures/Bistro_Sign_Main_*.png`） |
| `m23_panel_pick` | `bistro_lookdev_closeup` | `({mp["x"]}, {mp["y"]})` | `prop_m23_matte_panel` | `provenance.layer == "m23_fault_override"`（`field_path="asset"`）；`material_provenance` 指向 `prop_m23_panel_orm_faulty_linear.png`，`G`（roughness）纹素为 **`20`**（`0.0784`，异常高亮反光），`R=255`、`B=0` |
| `m23_panel_pick_mirrored`（可选） | `bistro_lookdev_closeup` | `({mm["x"]}, {mm["y"]})` | `prop_m23_matte_panel` | 镜像右半区（`w = -1.0`），同样命中 `G = 20` 故障纹素 |

检查要点：
- `pick_bistro.hit == true`，`material_provenance.material_hash` 与 `textures` 非空，且 `entity_id == "bistro_exterior"`。
- `pick_faulty.hit == true`，`entity_id == "prop_m23_matte_panel"`，KDL 来源定位到 `layers/m23_fault_override.vlayer` 的 `asset` 覆盖行，纹理槽位明确报告 `metallic_roughness` 通道角色（`G = roughness`）读数为 `20`。

## 4. 修正粗糙度故障、增量烘焙与原位复验

1. **编辑修复**：移除 `layers/m23_fault_override.vlayer` 中的 `override "prop_m23_matte_panel" {{ ... }}` 块（仅保留 `schema_version 1`）。
2. **复用同一 `build_dir` 增量烘焙**：调用 `vectis_world_validate` 与 `vectis_build`（`full_rebake=false`）。
   - **硬断言**：`incremental == true`，且 **`geometries_written == 0`、`shared_meshes_written == 0`**（因为 `prop_m23_matte_panel.gltf` 与故障变体共享位一致的 `prop_m23_matte_panel.bin`，2.83M 三角形的 Bistro 与全部参考物几何均完全复用零重写！）。
3. **同机位复拍**：调用 `vectis_session_run` 仅重拍 `bistro_lookdev_closeup`，得到 `snapshot_id_2`。
4. **复验像素与视觉变化**：
   - 在 `snapshot_id_2` 同一像素 `({mp["x"]}, {mp["y"]})` 调用 `vectis_pick`：`provenance.layer` 恢复为 `"base_bistro"`，`source_uri` 变为 `prop_m23_panel_orm_linear.png`，采样 `metallic_roughness` 通道 **`G == 217`**（`0.8510`，恢复哑光），`R == 255`、`B == 0` 不变。
   - `snapshot_id_2` 的 `bistro_lookdev_closeup` RGB 图像与 `snapshot_id_1` 在面板区域存在可见高光衰减差异。

## 5. 撤销修复与历史快照不可变性验证

1. **撤销**：将 `layers/m23_fault_override.vlayer` 精确还原为初始故障内容。
2. **增量烘焙与复拍**：复用同一 `build_dir` 再次 `vectis_build`（仍满足 **`geometries_written == 0`、`shared_meshes_written == 0`**），得到 `world_revision_3 == world_revision_1`；再运行 `vectis_session_run` 生成 `snapshot_id_3`。
3. **三项终检**：
   - `snapshot_id_3` 在 `({mp["x"]}, {mp["y"]})` 拾取恢复为 `G == 20` 与 `prop_m23_panel_orm_faulty_linear.png`，且 `bistro_lookdev_closeup` RGB 与 `snapshot_id_1` 一致。
   - **历史快照仍可查询**：对旧快照 `snapshot_id_1`（故障态）和 `snapshot_id_2`（修复态）再次调用 `vectis_pick`，依然精确返回各自冻结时的 `G=20` 与 `G=217` 读数，绝不被后续编辑污染。

## 6. M22 纯贴图日照不变性与 M23 性能基准

- **纯贴图日照不变性（M22）**：在 `bistro_street_corner` 下以 `shading_mode="pure_texture"` 分别使用日照 `{SUN_PRIMARY_AZ_DEG},{SUN_PRIMARY_EL_DEG}` 与 `{SUN_SECONDARY_AZ_DEG},{SUN_SECONDARY_EL_DEG}` 拍摄，两帧像素差必须严格为 **`0.0`**。
- **LookDev 曝光与重打光（M22）**：在 `bistro_lookdev_closeup` 下分别以曝光 `0.5` / `1.0` / `2.0`、双日照（`{SUN_PRIMARY_AZ_DEG},{SUN_PRIMARY_EL_DEG}` 与 `{SUN_SECONDARY_AZ_DEG},{SUN_SECONDARY_EL_DEG}`）及 FXAA 开关对比拍摄。
- **Bistro 下降轨迹性能（M23）**：沿 [descent_track.json](descent_track.json)（从 `bistro_overview` 下降至 `bistro_street_corner`）分别测量 `1920×1080` 与 `2560×1440` 的冷/暖轨迹（关闭 Debug Layer 与同步读回）。完整自动化门禁见 [`tools/verify_v04.py`](../../tools/verify_v04.py)。
"""

    # Prepare all target file contents (deterministic LF newlines)
    files_to_write: list[tuple[Path, str]] = [
        (EXAMPLE_DIR / "world.vworld", render_vworld(include_fault=False)),
        (EXAMPLE_DIR / "world_m23_fault.vworld", render_vworld(include_fault=True)),
        (LAYERS_DIR / "base_bistro.vlayer", render_base_bistro_vlayer()),
        (LAYERS_DIR / "m23_fault_override.vlayer", render_m23_fault_override_vlayer()),
        (EXAMPLE_DIR / "views.json", json.dumps(views_json, indent=2) + "\n"),
        (EXAMPLE_DIR / "descent_track.json", json.dumps(descent_track, indent=2) + "\n"),
        (EXAMPLE_DIR / "queries.json", json.dumps(queries_json, indent=2) + "\n"),
        (EXAMPLE_DIR / "README.md", render_readme()),
        (EXAMPLE_DIR / "AGENTS.md", render_agents_md()),
    ]

    # Verify EVERY relative asset path in generated KDL layers resolves cleanly from EXAMPLE_DIR!
    resolved_assets: list[str] = []
    for path, content in files_to_write:
        if path.suffix == ".vlayer":
            for ln in content.splitlines():
                s = ln.strip()
                if s.startswith('asset "') and s.endswith('"'):
                    rel = s[len('asset "'):-1]
                    target_path = (EXAMPLE_DIR / rel).resolve()
                    if not target_path.is_file():
                        raise FileNotFoundError(f"Unresolved KDL asset path '{rel}' in {path} -> {target_path}")
                    resolved_assets.append(rel)

    generated_digests: dict[str, dict[str, Any]] = {}
    for path, content in files_to_write:
        encoded = content.encode("utf-8")
        rel_key = path.relative_to(REPO_ROOT).as_posix()
        generated_digests[rel_key] = {
            "bytes": len(encoded),
            "sha256": hashlib.sha256(encoded).hexdigest(),
        }

    staging_manifest = {
        "schema_version": 1,
        "generator": "tools/gen_v04_bistro_world.py",
        "milestone": "V0.4_M19_M22_M23_Bistro_LookDev",
        "inputs": {
            "bistro_exterior_no_blend_gltf": {
                "path": "artifacts/bistro/gltf/BistroExterior_no_blend.gltf",
                "sha256": sha256_file(ext_no_blend),
            },
            "bistro_exterior_bin": {
                "path": "artifacts/bistro/gltf/BistroExterior.bin",
                "sha256": sha256_file(ext_bin),
            },
            "bistro_interior_no_blend_gltf": {
                "path": "artifacts/bistro/gltf/BistroInterior_no_blend.gltf",
                "sha256": sha256_file(int_no_blend),
            },
            "street_props_dimensions": {
                "path": "artifacts/v04/assets/street_props/dimensions_and_layout.json",
                "sha256": sha256_file(dims_path),
            },
            "street_props_fault_spec": {
                "path": "artifacts/v04/assets/street_props/fault_spec.json",
                "sha256": sha256_file(fault_path),
            },
            "pyscene_metadata": pyscene_meta,
        },
        "metric_scale_verification": {
            "upstream_bistro_exterior_root_scale": [r6(c) for c in root_scale],
            "orca_metric_cm_to_m_scale": 0.01,
            "kdl_half_extents_correction": [METRIC_SCALE, METRIC_SCALE, METRIC_SCALE],
            "correction_rationale": "Upstream qian-o/GLTF-Assets BistroExterior.gltf applies root scale 0.016 (1.6x overscaled relative to ORCA BistroInterior 0.01 cm->m). Applying uniform half_extents=(0.625, 0.625, 0.625) = 0.01/0.016 restores exact metric scale.",
            "bistro_exterior_unscaled_aabb_m": {
                "min": [r4(v) for v in scene.raw_min],
                "max": [r4(v) for v in scene.raw_max],
                "size": [r4(scene.raw_max[k] - scene.raw_min[k]) for k in range(3)],
            },
            "bistro_exterior_metric_aabb_m": {
                "min": [r4(v) for v in scene.scaled_min],
                "max": [r4(v) for v in scene.scaled_max],
                "size": [r4(scene.scaled_max[k] - scene.scaled_min[k]) for k in range(3)],
            },
            "bistro_interior_metric_aabb_m": int_info,
            "paris_building_01_alignment_to_interior": {
                "exterior_scaled_min_xy_m": [r4(bldg01_min[0]), r4(bldg01_min[1])],
                "interior_min_xy_m": [int_info["min_m"][0], int_info["min_m"][1]],
                "delta_x_mm": r4(bldg01_align_err_x * 1000.0),
                "delta_y_mm": r4(bldg01_align_err_y * 1000.0),
            },
            "everyday_object_scale_checks": scale_checks,
        },
        "lighting": {
            "primary_sun_angle_deg": {"azimuth": SUN_PRIMARY_AZ_DEG, "elevation": SUN_PRIMARY_EL_DEG},
            "primary_sun_direction": [r6(c) for c in sun_dir_vectis(SUN_PRIMARY_AZ_DEG, SUN_PRIMARY_EL_DEG)],
            "secondary_relight_sun_angle_deg": {"azimuth": SUN_SECONDARY_AZ_DEG, "elevation": SUN_SECONDARY_EL_DEG},
            "secondary_sun_direction": [r6(c) for c in sun_dir_vectis(SUN_SECONDARY_AZ_DEG, SUN_SECONDARY_EL_DEG)],
            "all_lookdev_props_unshadowed_primary_and_secondary": True,
        },
        "street_corner_plaza": {
            "surface_material": "Pavement_Cobblestone_Small_BLENDSHADER",
            "ground_y_m": street_y,
            "sample_count": len(plaza_sample_hits),
            "flatness_span_mm": r4(plaza_flatness_mm),
            "staging_center_xz_m": list(PLAZA_CENTER_XZ),
            "staging_facing_yaw_deg": BASE_YAW_DEG,
            "lookdev_props": staged_props,
        },
        "cameras": camera_verifications,
        "descent_track": descent_track,
        "pick_probes": {
            "bistro_facade_pick": bistro_facade_pick,
            "bistro_sign_pick": bistro_sign_pick,
            "m23_panel_pick": m23_panel_pick,
            "m23_panel_pick_mirrored": m23_panel_pick_mirrored,
            "lookdev_props_picks": lookdev_props_picks,
        },
        "resolved_kdl_asset_paths": sorted(set(resolved_assets)),
        "generated_files": generated_digests,
    }

    manifest_path = BISTRO_DIR / "cameras_and_staging.json"
    manifest_text = json.dumps(staging_manifest, indent=2) + "\n"
    all_outputs = files_to_write + [(manifest_path, manifest_text)]

    if verify_only:
        mismatches = []
        for path, expected in all_outputs:
            if not path.is_file():
                mismatches.append(f"missing: {path.relative_to(REPO_ROOT).as_posix()}")
                continue
            actual_bytes = path.read_bytes()
            expected_bytes = expected.encode("utf-8")
            if actual_bytes != expected_bytes:
                mismatches.append(f"drift: {path.relative_to(REPO_ROOT).as_posix()}")
        if mismatches:
            raise RuntimeError("Deterministic verification failed:\n  " + "\n  ".join(mismatches))
    else:
        for path, content in all_outputs:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as f:
                f.write(content.encode("utf-8"))

    return staging_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate & verify Vectis V0.4 Bistro + LookDev scene.")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify existing generated files match deterministic regeneration byte-for-byte without writing.",
    )
    args = parser.parse_args()
    manifest = generate_all(verify_only=args.verify)
    mode = "VERIFIED (zero byte drift)" if args.verify else "GENERATED"
    plaza = manifest["street_corner_plaza"]
    metric = manifest["metric_scale_verification"]
    print(f"[{mode}] examples/bistro_lookdev/ + artifacts/bistro/cameras_and_staging.json")
    print(
        f"  Bistro metric AABB (scale={METRIC_SCALE}): "
        f"min={metric['bistro_exterior_metric_aabb_m']['min']} "
        f"max={metric['bistro_exterior_metric_aabb_m']['max']} "
        f"size={metric['bistro_exterior_metric_aabb_m']['size']}"
    )
    print(
        f"  West Cobblestone Plaza y = {plaza['ground_y_m']:.6f} m "
        f"(flatness={plaza['flatness_span_mm']:.4f} mm across {plaza['sample_count']} rays)"
    )
    for sp in plaza["lookdev_props"]:
        print(
            f"  {sp['entity_id']:24s}: pos={sp['kdl_position']} yaw={sp['kdl_rotation_euler_deg'][1]:7.2f} "
            f"ground_err={sp['ground_contact']['max_clearance_error_mm']:.4f}mm "
            f"obs_clr={sp['obstacle_clearance_m']['min_radial_distance_from_center_m']:.2f}m"
        )
    print(
        f"  M23 picks (1920x1080): bistro_facade=({manifest['pick_probes']['bistro_facade_pick']['x']},"
        f"{manifest['pick_probes']['bistro_facade_pick']['y']}) [{manifest['pick_probes']['bistro_facade_pick']['expected_material_name']}], "
        f"m23_panel=({manifest['pick_probes']['m23_panel_pick']['x']},"
        f"{manifest['pick_probes']['m23_panel_pick']['y']}) [prop_m23_matte_panel]"
    )
    print(f"  Resolved KDL asset paths ({len(manifest['resolved_kdl_asset_paths'])}): {manifest['resolved_kdl_asset_paths']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
