#!/usr/bin/env python3
"""Offline audit, integrity lock, B3DM/glTF inspection, and WGS84->ENU reference math
for the Vectis V0.4 M19/M22 Lyon 3D Tiles dataset.

100% Python stdlib, strictly read-only on artifacts/lyon/source/**, sources.json, and detail.json.
Produces deterministic artifacts/lyon/manifest.json.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any

# WGS84 ellipsoid constants (EPSG:4326 / EPSG:4978)
WGS84_A = 6378137.0
WGS84_INV_F = 298.257223563
WGS84_F = 1.0 / WGS84_INV_F
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)

# Locked Lyon street-level datum ellipsoidal height (meters, ~170 m NGF + ~47.5 m geoid)
LYON_ANCHOR_HEIGHT_M = 217.5

M19_PRIMARY_PAIR = ["Tile-100-175-1-1", "Tile-101-175-1-1"]
DETAIL_CORE_2X2 = [
    "Tile-100-175-1-1",
    "Tile-101-175-1-1",
    "Tile-100-176-1-1",
    "Tile-101-176-1-1",
]
EXPANSION_X_RANGE = range(97, 105)
EXPANSION_Y_RANGE = range(172, 180)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            size += len(chunk)
            h.update(chunk)
    return size, h.hexdigest()


def ecef_to_geodetic(x: float, y: float, z: float) -> tuple[float, float, float]:
    """Convert WGS84 ECEF (meters) to geodetic (lon_rad, lat_rad, height_m) in float64."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    for _ in range(16):
        s = math.sin(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
        lat_next = math.atan2(z + WGS84_E2 * n * s, p)
        if abs(lat_next - lat) < 1e-15:
            lat = lat_next
            break
        lat = lat_next
    s = math.sin(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
    h = p / math.cos(lat) - n
    return lon, lat, h


def geodetic_to_ecef(lon: float, lat: float, h: float) -> tuple[float, float, float]:
    """Convert WGS84 geodetic (lon_rad, lat_rad, height_m) to ECEF (meters) in float64."""
    s = math.sin(lat)
    c = math.cos(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * s * s)
    x = (n + h) * c * math.cos(lon)
    y = (n + h) * c * math.sin(lon)
    z = (n * (1.0 - WGS84_E2) + h) * s
    return (x, y, z)


def mat3_mul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    return [
        [sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def mat3_det(m: list[list[float]]) -> float:
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


def mat3_transpose(m: list[list[float]]) -> list[list[float]]:
    return [[m[j][i] for j in range(3)] for i in range(3)]


def mat3_vec(m: list[list[float]], v: tuple[float, float, float]) -> tuple[float, float, float]:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def build_local_yup_frame(
    rtc_west: list[float], rtc_east: list[float], anchor_height_m: float = LYON_ANCHOR_HEIGHT_M
) -> dict[str, Any]:
    """Construct locked float64 WGS84 ECEF -> right-handed metric ENU Y-up frame.

    Axes convention (matches Vectis crates/vectis-math/src/camera.rs):
      +X = East  (meters)
      +Y = Up    (meters, WGS84 ellipsoidal normal)
      +Z = South (-North, meters; so -Z = North, preserving det(R) = +1)
    """
    mid_raw = (
        0.5 * (rtc_west[0] + rtc_east[0]),
        0.5 * (rtc_west[1] + rtc_east[1]),
        0.5 * (rtc_west[2] + rtc_east[2]),
    )
    lon0, lat0, h_mid = ecef_to_geodetic(*mid_raw)
    origin_ecef = geodetic_to_ecef(lon0, lat0, anchor_height_m)

    sin_lon, cos_lon = math.sin(lon0), math.cos(lon0)
    sin_lat, cos_lat = math.sin(lat0), math.cos(lat0)

    east = [-sin_lon, cos_lon, 0.0]
    north = [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat]
    up = [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat]
    south = [-north[0], -north[1], -north[2]]

    r_ecef_to_local = [east, up, south]
    r_local_to_ecef = mat3_transpose(r_ecef_to_local)

    rrt = mat3_mul(r_ecef_to_local, r_local_to_ecef)
    max_ortho_err = max(
        abs(rrt[i][j] - (1.0 if i == j else 0.0)) for i in range(3) for j in range(3)
    )
    det = mat3_det(r_ecef_to_local)

    # Round-trip test on representative offsets
    rt_max_err = 0.0
    for test_ecef in (tuple(rtc_west), tuple(rtc_east), mid_raw, origin_ecef):
        d = (
            test_ecef[0] - origin_ecef[0],
            test_ecef[1] - origin_ecef[1],
            test_ecef[2] - origin_ecef[2],
        )
        loc = mat3_vec(r_ecef_to_local, d)
        back_d = mat3_vec(r_local_to_ecef, loc)
        back = (
            origin_ecef[0] + back_d[0],
            origin_ecef[1] + back_d[1],
            origin_ecef[2] + back_d[2],
        )
        err = math.sqrt(sum((back[i] - test_ecef[i]) ** 2 for i in range(3)))
        rt_max_err = max(rt_max_err, err)

    if max_ortho_err > 1e-14 or abs(det - 1.0) > 1e-14 or rt_max_err > 1e-8:
        raise RuntimeError(
            f"Frame numerical check failed: ortho_err={max_ortho_err}, det={det}, rt={rt_max_err}"
        )

    return {
        "ellipsoid": {
            "name": "WGS84",
            "epsg_ecef": 4978,
            "epsg_geodetic": 4326,
            "semi_major_axis_m": WGS84_A,
            "inverse_flattening": WGS84_INV_F,
            "eccentricity_squared": WGS84_E2,
        },
        "anchor_definition": (
            "Horizontal midpoint (lon0, lat0) of Tile-100-175-1-1/u-00000.b3dm and "
            "Tile-101-175-1-1/u-00000.b3dm CESIUM_RTC centers, projected onto WGS84 "
            f"ellipsoidal height h0={anchor_height_m:.1f} m (Lyon street-level datum)."
        ),
        "raw_pair_rtc_midpoint_ecef_m": list(mid_raw),
        "raw_pair_rtc_midpoint_height_m": h_mid,
        "origin_geodetic": {
            "lon_rad": lon0,
            "lat_rad": lat0,
            "lon_deg": math.degrees(lon0),
            "lat_deg": math.degrees(lat0),
            "height_m": anchor_height_m,
        },
        "origin_ecef_m": list(origin_ecef),
        "axes_convention": {
            "handedness": "right_handed",
            "units": "meters",
            "x_axis": "+East",
            "y_axis": "+Up (WGS84 ellipsoidal normal)",
            "z_axis": "+South (-North; -Z is North)",
            "matches_vectis_camera": "crates/vectis-math/src/camera.rs (Y-up, right = forward x up)",
            "formula_ecef_to_local": "p_local = R_ecef_to_local * (p_ecef - origin_ecef_m)",
            "formula_local_to_ecef": "p_ecef = origin_ecef_m + R_local_to_ecef * p_local",
        },
        "ecef_to_local_rotation_3x3": r_ecef_to_local,
        "local_to_ecef_rotation_3x3": r_local_to_ecef,
        "orthogonality_check": {
            "max_abs_RRT_minus_I": max_ortho_err,
            "determinant": det,
            "roundtrip_max_error_m": rt_max_err,
        },
    }


def ecef_to_local(
    p_ecef: tuple[float, float, float],
    origin_ecef: list[float],
    r_ecef_to_local: list[list[float]],
) -> tuple[float, float, float]:
    d = (
        p_ecef[0] - origin_ecef[0],
        p_ecef[1] - origin_ecef[1],
        p_ecef[2] - origin_ecef[2],
    )
    return mat3_vec(r_ecef_to_local, d)


def parse_jpeg_info(buf: bytes) -> dict[str, Any]:
    """Parse JPEG SOF dimensions, channel count, and APP/COM headers using stdlib only."""
    info: dict[str, Any] = {
        "valid_jpeg": False,
        "width": None,
        "height": None,
        "components": None,
        "precision_bits": None,
        "sof_marker": None,
        "jfif_version": None,
        "has_exif": False,
        "comments": [],
    }
    if len(buf) < 4 or buf[0] != 0xFF or buf[1] != 0xD8:
        return info
    info["valid_jpeg"] = True
    i = 2
    while i + 4 <= len(buf):
        while i < len(buf) and buf[i] != 0xFF:
            i += 1
        while i < len(buf) and buf[i] == 0xFF:
            i += 1
        if i >= len(buf):
            break
        marker = buf[i]
        i += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            if marker == 0xD9:
                break
            continue
        if marker == 0xDA:  # SOS
            break
        if i + 2 > len(buf):
            break
        seg_len = struct.unpack_from(">H", buf, i)[0]
        if seg_len < 2 or i + seg_len > len(buf):
            break
        payload = buf[i + 2 : i + seg_len]
        if marker == 0xE0 and payload.startswith(b"JFIF\x00") and len(payload) >= 7:
            info["jfif_version"] = f"{payload[5]}.{payload[6]:02d}"
        elif marker == 0xE1 and payload.startswith(b"Exif\x00"):
            info["has_exif"] = True
        elif marker == 0xFE:
            info["comments"].append(payload.decode("utf-8", errors="replace"))
        elif marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
            if len(payload) >= 6:
                prec, h, w, comps = struct.unpack_from(">BHHB", payload, 0)
                info["width"] = w
                info["height"] = h
                info["components"] = comps
                info["precision_bits"] = prec
                info["sof_marker"] = f"0x{marker:02X}"
        i += seg_len
    return info


def parse_png_info(buf: bytes) -> dict[str, Any]:
    info: dict[str, Any] = {"valid_png": False, "width": None, "height": None}
    if len(buf) >= 24 and buf[:8] == b"\x89PNG\r\n\x1a\n" and buf[12:16] == b"IHDR":
        w, h, bit_depth, color_type = struct.unpack_from(">IIBB", buf, 16)
        info.update(
            {
                "valid_png": True,
                "width": w,
                "height": h,
                "bit_depth": bit_depth,
                "color_type": color_type,
            }
        )
    return info


def read_gltf_accessor(
    gjson: dict[str, Any], body: bytes, acc_id: Any
) -> list[tuple[Any, ...]]:
    acc = gjson["accessors"][acc_id]
    bv = gjson["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    cnt = acc["count"]
    ct = acc["componentType"]
    tp = acc["type"]
    fmt_map = {5120: "b", 5121: "B", 5122: "h", 5123: "H", 5125: "I", 5126: "f"}
    n_map = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
    st = struct.Struct("<" + fmt_map[ct] * n_map[tp])
    stride = acc.get("byteStride") or bv.get("byteStride") or st.size
    return [st.unpack_from(body, off + i * stride) for i in range(cnt)]


def parse_b3dm(
    path: Path,
    origin_ecef: list[float],
    r_ecef_to_local: list[list[float]],
    return_vertices: bool = False,
) -> tuple[
    dict[str, Any],
    list[tuple[float, float, float]] | None,
    list[tuple[float, float, float]] | None,
    list[tuple[float, float, float]] | None,
]:
    """Parse a B3DM file (header, feature/batch tables, embedded glTF 1.0 or 2.0, textures, geometry)."""
    data = path.read_bytes()
    if len(data) < 28:
        raise ValueError(f"B3DM too short: {path}")
    magic, version, byte_len, ft_j_len, ft_b_len, bt_j_len, bt_b_len = struct.unpack_from(
        "<4sIIIIII", data, 0
    )
    if magic != b"b3dm":
        raise ValueError(f"Bad B3DM magic {magic!r} in {path}")
    if byte_len != len(data):
        raise ValueError(f"B3DM byteLength {byte_len} != file size {len(data)} in {path}")

    off = 28
    ft_json_raw = data[off : off + ft_j_len].decode("utf-8", errors="replace").strip("\x00 ")
    ft_json = json.loads(ft_json_raw) if ft_json_raw else {}
    off += ft_j_len + ft_b_len
    bt_json_raw = data[off : off + bt_j_len].decode("utf-8", errors="replace").strip("\x00 ")
    bt_json = json.loads(bt_json_raw) if bt_json_raw else {}
    off += bt_j_len + bt_b_len

    glb = data[off:]
    glb_magic, glb_ver, glb_len = struct.unpack_from("<4sII", glb, 0)
    if glb_magic != b"glTF":
        raise ValueError(f"Bad GLB magic {glb_magic!r} in {path}")

    if glb_ver == 1:
        content_len, content_fmt = struct.unpack_from("<II", glb, 12)
        if content_fmt != 0:
            raise ValueError(f"Unexpected GLB v1 contentFormat={content_fmt} in {path}")
        gjson = json.loads(glb[20 : 20 + content_len].decode("utf-8"))
        body = glb[20 + content_len :]
    elif glb_ver == 2:
        chunk0_len, chunk0_type = struct.unpack_from("<II", glb, 12)
        if chunk0_type != 0x4E4F534A:
            raise ValueError(f"Expected JSON chunk in GLB v2 in {path}")
        gjson = json.loads(glb[20 : 20 + chunk0_len].decode("utf-8"))
        c1_off = 20 + chunk0_len
        if c1_off + 8 <= len(glb):
            chunk1_len, chunk1_type = struct.unpack_from("<II", glb, c1_off)
            body = glb[c1_off + 8 : c1_off + 8 + chunk1_len]
        else:
            body = b""
    else:
        raise ValueError(f"Unsupported GLB version {glb_ver} in {path}")

    rtc_center = ft_json.get("RTC_CENTER") or gjson.get("extensions", {}).get("CESIUM_RTC", {}).get("center")
    if rtc_center is None:
        raise ValueError(f"Missing RTC_CENTER / CESIUM_RTC.center in {path}")
    rtc_source = "b3dm_feature_table" if "RTC_CENTER" in ft_json else "gltf_CESIUM_RTC"

    # Extract meshes/primitives (supports glTF 1.0 dict or glTF 2.0 list)
    meshes_iter = gjson.get("meshes", {}).values() if isinstance(gjson.get("meshes"), dict) else gjson.get("meshes", [])
    total_verts = 0
    total_tris = 0
    prim_modes: set[int] = set()
    attr_sets: set[tuple[str, ...]] = set()
    idx_types: set[int] = set()
    batch_min: int | None = None
    batch_max: int | None = None

    ecef_min = [math.inf, math.inf, math.inf]
    ecef_max = [-math.inf, -math.inf, -math.inf]
    loc_min = [math.inf, math.inf, math.inf]
    loc_max = [-math.inf, -math.inf, -math.inf]

    all_pos_raw: list[tuple[float, float, float]] = []
    all_pos_ecef: list[tuple[float, float, float]] = []
    all_nrm_ecef: list[tuple[float, float, float]] = []
    area_3d = 0.0
    area_uv = 0.0
    ccw_aligned = 0
    ccw_total = 0

    for mesh in meshes_iter:
        for prim in mesh.get("primitives", []):
            mode = prim.get("mode", 4)
            prim_modes.add(mode)
            attrs = prim.get("attributes", {})
            attr_sets.add(tuple(sorted(attrs.keys())))

            pos = read_gltf_accessor(gjson, body, attrs["POSITION"])
            nrm = read_gltf_accessor(gjson, body, attrs["NORMAL"]) if "NORMAL" in attrs else None
            uv0 = read_gltf_accessor(gjson, body, attrs["TEXCOORD_0"]) if "TEXCOORD_0" in attrs else None
            bid_key = "_BATCHID" if "_BATCHID" in attrs else ("BATCHID" if "BATCHID" in attrs else None)
            if bid_key:
                bids = [int(x[0]) for x in read_gltf_accessor(gjson, body, attrs[bid_key])]
                if bids:
                    bmn, bmx = min(bids), max(bids)
                    batch_min = bmn if batch_min is None else min(batch_min, bmn)
                    batch_max = bmx if batch_max is None else max(batch_max, bmx)

            total_verts += len(pos)
            for p in pos:
                ex = float(p[0]) + float(rtc_center[0])
                ey = float(p[1]) + float(rtc_center[1])
                ez = float(p[2]) + float(rtc_center[2])
                if ex < ecef_min[0]: ecef_min[0] = ex
                if ey < ecef_min[1]: ecef_min[1] = ey
                if ez < ecef_min[2]: ecef_min[2] = ez
                if ex > ecef_max[0]: ecef_max[0] = ex
                if ey > ecef_max[1]: ecef_max[1] = ey
                if ez > ecef_max[2]: ecef_max[2] = ez

                lx, ly, lz = ecef_to_local((ex, ey, ez), origin_ecef, r_ecef_to_local)
                if lx < loc_min[0]: loc_min[0] = lx
                if ly < loc_min[1]: loc_min[1] = ly
                if lz < loc_min[2]: loc_min[2] = lz
                if lx > loc_max[0]: loc_max[0] = lx
                if ly > loc_max[1]: loc_max[1] = ly
                if lz > loc_max[2]: loc_max[2] = lz

                if return_vertices:
                    all_pos_raw.append((float(p[0]), float(p[1]), float(p[2])))
                    all_pos_ecef.append((ex, ey, ez))
            if return_vertices and nrm is not None:
                all_nrm_ecef.extend((float(n[0]), float(n[1]), float(n[2])) for n in nrm)

            if "indices" in prim:
                idx_acc = gjson["accessors"][prim["indices"]]
                idx_types.add(idx_acc["componentType"])
                idx = [int(x[0]) for x in read_gltf_accessor(gjson, body, prim["indices"])]
                if mode == 4:
                    total_tris += len(idx) // 3
                    for k in range(0, len(idx) - 2, 3):
                        i0, i1, i2 = idx[k], idx[k + 1], idx[k + 2]
                        a, b, c = pos[i0], pos[i1], pos[i2]
                        abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                        acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
                        cx = aby * acz - abz * acy
                        cy = abz * acx - abx * acz
                        cz = abx * acy - aby * acx
                        clen = math.sqrt(cx * cx + cy * cy + cz * cz)
                        area_3d += 0.5 * clen
                        if clen > 1e-12 and nrm is not None:
                            vn = nrm[i0]
                            ccw_total += 1
                            if cx * vn[0] + cy * vn[1] + cz * vn[2] > 0.0:
                                ccw_aligned += 1
                        if uv0 is not None:
                            ua, ub, uc = uv0[i0], uv0[i1], uv0[i2]
                            area_uv += 0.5 * abs(
                                (ub[0] - ua[0]) * (uc[1] - ua[1])
                                - (uc[0] - ua[0]) * (ub[1] - ua[1])
                            )

    # Parse embedded textures/images
    images_info = []
    images_iter = (
        gjson.get("images", {}).items()
        if isinstance(gjson.get("images"), dict)
        else enumerate(gjson.get("images", []))
    )
    primary_tex_w = primary_tex_h = None
    for img_key, img in images_iter:
        if glb_ver == 1:
            ext = img.get("extensions", {}).get("KHR_binary_glTF", {})
            bv_id = ext.get("bufferView")
            mime = ext.get("mimeType")
            decl_w, decl_h = ext.get("width"), ext.get("height")
        else:
            bv_id = img.get("bufferView")
            mime = img.get("mimeType")
            decl_w = decl_h = None
        bv = gjson["bufferViews"][bv_id]
        ibytes = body[bv.get("byteOffset", 0) : bv.get("byteOffset", 0) + bv["byteLength"]]
        actual_w = actual_h = None
        extra_img: dict[str, Any] = {}
        if mime == "image/jpeg":
            ji = parse_jpeg_info(ibytes)
            actual_w, actual_h = ji["width"], ji["height"]
            extra_img = {
                "jfif_version": ji["jfif_version"],
                "has_exif": ji["has_exif"],
                "components": ji["components"],
                "precision_bits": ji["precision_bits"],
                "sof_marker": ji["sof_marker"],
            }
        elif mime == "image/png":
            pi = parse_png_info(ibytes)
            actual_w, actual_h = pi["width"], pi["height"]
            extra_img = {"valid_png": pi["valid_png"]}
        if primary_tex_w is None and actual_w and actual_h:
            primary_tex_w, primary_tex_h = actual_w, actual_h
        images_info.append(
            {
                "id": str(img_key),
                "mime_type": mime,
                "byte_length": bv["byteLength"],
                "declared_dimensions": [decl_w, decl_h] if decl_w is not None else None,
                "actual_dimensions": [actual_w, actual_h],
                "declared_matches_actual": (
                    (decl_w == actual_w and decl_h == actual_h) if decl_w is not None else None
                ),
                **extra_img,
            }
        )

    eff_gsd_cm = None
    if primary_tex_w and primary_tex_h and area_uv > 0.0 and area_3d > 0.0:
        eff_gsd_cm = math.sqrt(area_3d / (area_uv * primary_tex_w * primary_tex_h)) * 100.0

    # Nodes summary
    nodes_raw = gjson.get("nodes", {})
    nodes_summary = []
    if isinstance(nodes_raw, dict):
        for nid, node in sorted(nodes_raw.items()):
            nodes_summary.append(
                {
                    "id": nid,
                    "name": node.get("name", ""),
                    "matrix": node.get("matrix"),
                    "children": node.get("children", []),
                }
            )
    else:
        for idx_n, node in enumerate(nodes_raw):
            nodes_summary.append(
                {
                    "id": str(idx_n),
                    "name": node.get("name", ""),
                    "matrix": node.get("matrix"),
                    "children": node.get("children", []),
                }
            )

    record = {
        "uri": path.name,
        "byte_length": len(data),
        "b3dm_header": {
            "magic": magic.decode("ascii"),
            "version": version,
            "byte_length": byte_len,
            "feature_table_json_byte_length": ft_j_len,
            "feature_table_binary_byte_length": ft_b_len,
            "batch_table_json_byte_length": bt_j_len,
            "batch_table_binary_byte_length": bt_b_len,
        },
        "feature_table": {
            "batch_length": ft_json.get("BATCH_LENGTH"),
            "rtc_center_source": rtc_source,
            "rtc_center_ecef_m": [float(v) for v in rtc_center],
        },
        "batch_table_keys": sorted(bt_json.keys()),
        "embedded_gltf": {
            "glb_version": glb_ver,
            "glb_byte_length": glb_len,
            "asset": gjson.get("asset"),
            "extensions_used": gjson.get("extensionsUsed", []),
            "extensions_required": gjson.get("extensionsRequired", []),
            "nodes": nodes_summary,
            "samplers": gjson.get("samplers"),
            "material_count": len(gjson.get("materials", {})),
        },
        "geometry": {
            "primitive_modes": sorted(prim_modes),
            "attribute_sets": [list(a) for a in sorted(attr_sets)],
            "index_component_types": sorted(idx_types),
            "vertex_count": total_verts,
            "triangle_count": total_tris,
            "batch_id_range": [batch_min, batch_max] if batch_min is not None else None,
            "surface_area_m2": round(area_3d, 3),
            "effective_gsd_cm_per_px": round(eff_gsd_cm, 3) if eff_gsd_cm is not None else None,
            "ccw_normal_alignment_ratio": round(ccw_aligned / ccw_total, 6) if ccw_total else None,
            "ecef_aabb_min_m": ecef_min,
            "ecef_aabb_max_m": ecef_max,
            "local_yup_aabb_min_m": loc_min,
            "local_yup_aabb_max_m": loc_max,
        },
        "textures": images_info,
    }
    return (
        record,
        all_pos_raw if return_vertices else None,
        all_pos_ecef if return_vertices else None,
        all_nrm_ecef if return_vertices else None,
    )


def verify_manifest_list(
    source_dir: Path, list_path: Path
) -> dict[str, Any]:
    raw_bytes = list_path.read_bytes()
    list_sha = sha256_bytes(raw_bytes)
    entries = json.loads(raw_bytes.decode("utf-8"))
    verified_entries = []
    failures = []
    total_bytes = 0
    for rel, exp_size, exp_sha in entries:
        p = source_dir / rel
        if not p.is_file():
            failures.append({"path": rel, "error": "missing_file"})
            verified_entries.append(
                {
                    "path": rel,
                    "expected_bytes": exp_size,
                    "expected_sha256": exp_sha,
                    "status": "missing",
                }
            )
            continue
        act_size, act_sha = sha256_file(p)
        total_bytes += act_size
        ok = act_size == exp_size and act_sha == exp_sha
        if not ok:
            failures.append(
                {
                    "path": rel,
                    "expected_bytes": exp_size,
                    "actual_bytes": act_size,
                    "expected_sha256": exp_sha,
                    "actual_sha256": act_sha,
                }
            )
        verified_entries.append(
            {
                "path": rel,
                "bytes": act_size,
                "sha256": act_sha,
                "status": "ok" if ok else "mismatch",
            }
        )
    return {
        "manifest_file": list_path.name,
        "manifest_bytes": len(raw_bytes),
        "manifest_sha256": list_sha,
        "entry_count": len(entries),
        "verified_count": len(entries) - len(failures),
        "failure_count": len(failures),
        "total_payload_bytes": total_bytes,
        "failures": failures,
        "entries": verified_entries,
    }


def analyze_tile_tree(tile_dir: Path) -> dict[str, Any]:
    ts = json.loads((tile_dir / "tileset.json").read_text(encoding="utf-8"))
    by_depth: dict[int, dict[str, Any]] = {}
    leaf_depths: dict[int, int] = defaultdict(int)
    refines: set[str] = set()
    nodes_with_transform = 0
    uri_depth_map: dict[str, int] = {}

    def walk(node: dict[str, Any], depth: int) -> None:
        nonlocal nodes_with_transform
        if "transform" in node:
            nodes_with_transform += 1
        if "refine" in node:
            refines.add(node["refine"])
        uri = node.get("content", {}).get("uri")
        exists = bool(uri and (tile_dir / uri).is_file())
        if uri:
            uri_depth_map[uri] = depth
        st = by_depth.setdefault(
            depth,
            {
                "total_nodes": 0,
                "present_on_disk": 0,
                "missing_from_disk": 0,
                "ge_min": math.inf,
                "ge_max": -math.inf,
                "uri_prefixes": set(),
                "present_uris": [],
                "missing_uris": [],
            },
        )
        st["total_nodes"] += 1
        ge = node.get("geometricError")
        if ge is not None:
            st["ge_min"] = min(st["ge_min"], ge)
            st["ge_max"] = max(st["ge_max"], ge)
        if uri:
            st["uri_prefixes"].add(uri.split("-")[0])
        if exists:
            st["present_on_disk"] += 1
            st["present_uris"].append(uri)
        else:
            st["missing_from_disk"] += 1
            if uri:
                st["missing_uris"].append(uri)
        children = node.get("children", [])
        if not children:
            leaf_depths[depth] += 1
        for child in children:
            walk(child, depth + 1)

    walk(ts["root"], 0)

    # Check REPLACE cut completeness at every depth (recursively handles leaves shallower than target)
    def cut_stats(node: dict[str, Any], depth: int, target_depth: int) -> tuple[int, int]:
        uri = node.get("content", {}).get("uri")
        exists = bool(uri and (tile_dir / uri).is_file())
        children = node.get("children", [])
        if depth == target_depth or not children:
            return (1, 1 if exists else 0)
        tot = pres = 0
        for c in children:
            t, p = cut_stats(c, depth + 1, target_depth)
            tot += t
            pres += p
        return (tot, pres)

    max_depth = max(by_depth.keys())
    levels = []
    deepest_complete_cut = -1
    for d in range(max_depth + 1):
        st = by_depth[d]
        cut_tot, cut_pres = cut_stats(ts["root"], 0, d)
        complete = cut_tot > 0 and cut_pres == cut_tot
        if complete:
            deepest_complete_cut = d
        if d == 0 and complete:
            cls = "available_coarse_root"
        elif d == max_depth and not complete:
            cls = "missing_leaf_detail_pending_capture"
        elif complete:
            cls = "available_complete_replace_cut"
        elif st["present_on_disk"] == 0:
            cls = "skipped_intermediate_lod"
        else:
            cls = "partial_intermediate_lod"
        levels.append(
            {
                "depth": d,
                "total_nodes": st["total_nodes"],
                "present_on_disk": st["present_on_disk"],
                "missing_from_disk": st["missing_from_disk"],
                "geometric_error_min": st["ge_min"],
                "geometric_error_max": st["ge_max"],
                "uri_prefixes": sorted(st["uri_prefixes"]),
                "replace_cut_total": cut_tot,
                "replace_cut_present": cut_pres,
                "replace_cut_complete": complete,
                "classification": cls,
                "present_uris": sorted(st["present_uris"]),
                "missing_uris": sorted(st["missing_uris"]),
            }
        )

    return {
        "tile_id": tile_dir.name,
        "tileset_asset": ts.get("asset"),
        "root_geometric_error": ts["root"].get("geometricError"),
        "root_refine": ts["root"].get("refine"),
        "root_bounding_volume": ts["root"].get("boundingVolume"),
        "refine_modes": sorted(refines),
        "nodes_with_transform": nodes_with_transform,
        "max_depth": max_depth,
        "leaf_depths": {str(k): v for k, v in sorted(leaf_depths.items())},
        "deepest_complete_replace_cut_depth": deepest_complete_cut,
        "levels": levels,
        "_uri_depth_map": uri_depth_map,
    }


def analyze_pyramid(source_dir: Path, core_tiles: list[str], grid_tiles: set[str]) -> dict[str, Any]:
    pyr = json.loads((source_dir / "pyramid" / "tileset.json").read_text(encoding="utf-8"))
    core_uris = {f"../{tid}/tileset.json" for tid in core_tiles}
    grid_uris = {f"../{tid}/tileset.json" for tid in grid_tiles}

    total_nodes = 0
    b3dm_refs = 0
    b3dm_present = 0
    ext_refs = 0
    ext_in_grid = 0
    nodes_with_transform = 0
    refines: set[str] = set()
    core_chains: dict[str, list[dict[str, Any]]] = {}

    def walk(node: dict[str, Any], chain: list[dict[str, Any]]) -> None:
        nonlocal total_nodes, b3dm_refs, b3dm_present, ext_refs, ext_in_grid, nodes_with_transform
        total_nodes += 1
        if "transform" in node:
            nodes_with_transform += 1
        if "refine" in node:
            refines.add(node["refine"])
        uri = node.get("content", {}).get("uri")
        step = {
            "pyramid_depth": len(chain),
            "uri": uri,
            "geometric_error": node.get("geometricError"),
            "refine": node.get("refine"),
            "has_transform": "transform" in node,
            "present_on_disk": bool(uri and (source_dir / "pyramid" / uri).resolve().is_file()),
        }
        cur_chain = chain + [step]
        if uri:
            if uri.endswith(".b3dm"):
                b3dm_refs += 1
                if step["present_on_disk"]:
                    b3dm_present += 1
            elif uri.endswith(".json"):
                ext_refs += 1
                if uri in grid_uris:
                    ext_in_grid += 1
                if uri in core_uris:
                    tid = uri.split("/")[1]
                    core_chains[tid] = cur_chain
        for child in node.get("children", []):
            walk(child, cur_chain)

    walk(pyr["root"], [])

    return {
        "asset": pyr.get("asset"),
        "root_geometric_error": pyr["root"].get("geometricError"),
        "root_refine": pyr["root"].get("refine"),
        "root_bounding_volume": pyr["root"].get("boundingVolume"),
        "total_nodes": total_nodes,
        "intermediate_b3dm_refs": b3dm_refs,
        "intermediate_b3dm_present_on_disk": b3dm_present,
        "external_tileset_refs": ext_refs,
        "external_tileset_present_in_local_8x8": ext_in_grid,
        "external_tileset_unselected_outside_region": ext_refs - ext_in_grid,
        "refine_modes": sorted(refines),
        "nodes_with_transform": nodes_with_transform,
        "core_tile_chains": {tid: core_chains[tid] for tid in core_tiles if tid in core_chains},
    }


def extract_seam_and_terrain(
    west_d2_meshes: list[
        tuple[
            str,
            list[float],
            list[tuple[float, float, float]],
            list[tuple[float, float, float]],
            list[tuple[float, float, float]],
        ]
    ],
    east_d2_meshes: list[
        tuple[
            str,
            list[float],
            list[tuple[float, float, float]],
            list[tuple[float, float, float]],
            list[tuple[float, float, float]],
        ]
    ],
    frame: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute exact float64 seam control points, overlap collar, M22 flat street-corner zone,
    and LOS-verified M19 camera presets + descent trajectory."""
    origin_ecef = frame["origin_ecef_m"]
    r_e2l = frame["ecef_to_local_rotation_3x3"]
    r_l2e = frame["local_to_ecef_rotation_3x3"]
    up_vec = r_e2l[1]  # WGS84 Up in ECEF

    cell = 2.0
    grid_max: dict[tuple[int, int], float] = defaultdict(lambda: -1e9)
    grid_pts: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)

    west_strip: list[Any] = []
    east_strip: list[Any] = []
    west_x_by_z5: dict[int, float] = defaultdict(lambda: -1e9)
    east_x_by_z5: dict[int, float] = defaultdict(lambda: 1e9)

    for side, meshes, strip_out in (
        ("west", west_d2_meshes, west_strip),
        ("east", east_d2_meshes, east_strip),
    ):
        for uri, rtc, pos_raw, pos_ecef, nrm_ecef in meshes:
            for vi, (rp, ep, nm) in enumerate(zip(pos_raw, pos_ecef, nrm_ecef)):
                lx, ly, lz = ecef_to_local(ep, origin_ecef, r_e2l)
                ny = nm[0] * up_vec[0] + nm[1] * up_vec[1] + nm[2] * up_vec[2]
                gk = (int(math.floor(lx / cell)), int(math.floor(lz / cell)))
                if ly > grid_max[gk]:
                    grid_max[gk] = ly
                grid_pts[gk].append((ly, ny))

                z5 = int(math.floor(lz / 5.0)) * 5
                if side == "west":
                    if lx > west_x_by_z5[z5]:
                        west_x_by_z5[z5] = lx
                    if lx > -1.0:
                        strip_out.append((lx, ly, lz, ep, rp, rtc, uri, vi))
                else:
                    if lx < east_x_by_z5[z5]:
                        east_x_by_z5[z5] = lx
                    if lx < 1.5:
                        strip_out.append((lx, ly, lz, ep, rp, rtc, uri, vi))

    # Measure overlap collar across 5m Z strips in [-65, +65]
    overlaps = []
    for z5 in range(-65, 65, 5):
        if z5 in west_x_by_z5 and z5 in east_x_by_z5:
            overlaps.append(
                {
                    "z_range_m": [z5, z5 + 5],
                    "west_max_x_m": round(west_x_by_z5[z5], 6),
                    "east_min_x_m": round(east_x_by_z5[z5], 6),
                    "overlap_width_m": round(west_x_by_z5[z5] - east_x_by_z5[z5], 6),
                }
            )
    ov_vals = [o["overlap_width_m"] for o in overlaps]

    # Spatial hash on east seam strip to extract matched <5mm vertex pairs
    shash: dict[tuple[int, int], list[Any]] = defaultdict(list)
    for item in east_strip:
        shash[(int(math.floor(item[2] * 2.0)), int(math.floor(item[1] * 2.0)))].append(item)

    all_close: list[tuple[float, Any, Any]] = []
    for item in west_strip:
        lx, ly, lz = item[0], item[1], item[2]
        gz, gy = int(math.floor(lz * 2.0)), int(math.floor(ly * 2.0))
        best_d2 = 0.01 * 0.01  # 1 cm cap
        best_q = None
        for dz in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for q in shash.get((gz + dz, gy + dy), ()):
                    d2 = (lx - q[0]) ** 2 + (ly - q[1]) ** 2 + (lz - q[2]) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_q = q
        if best_q is not None:
            all_close.append((math.sqrt(best_d2), item, best_q))

    cnt_1mm = sum(1 for d, _, _ in all_close if d < 0.001)
    cnt_5mm = sum(1 for d, _, _ in all_close if d < 0.005)
    cnt_1cm = len(all_close)

    # Pick spatially well-distributed <5mm control points (>= 8 m apart in Y-Z plane)
    all_close.sort(key=lambda t: (t[0], t[1][2], t[1][6], t[1][7]))
    picked: list[tuple[float, Any, Any]] = []
    for d, p, q in all_close:
        if d >= 0.005:
            break
        if all(math.hypot(p[2] - o[1][2], p[1] - o[1][1]) >= 8.0 for o in picked):
            picked.append((d, p, q))
    picked.sort(key=lambda t: t[1][2])

    control_points = []
    for idx_cp, (d, p, q) in enumerate(picked):
        p_lx, p_ly, p_lz, p_ep, p_rp, p_rtc, p_uri, p_vi = p
        q_lx, q_ly, q_lz, q_ep, q_rp, q_rtc, q_uri, q_vi = q
        mid_ep = [0.5 * (p_ep[i] + q_ep[i]) for i in range(3)]
        mid_loc = [0.5 * (p_lx + q_lx), 0.5 * (p_ly + q_ly), 0.5 * (p_lz + q_lz)]

        # Independent float64 round-trip check
        rt_errs = []
        for ep, loc in ((p_ep, (p_lx, p_ly, p_lz)), (q_ep, (q_lx, q_ly, q_lz))):
            bd = mat3_vec(r_l2e, loc)
            back = (origin_ecef[0] + bd[0], origin_ecef[1] + bd[1], origin_ecef[2] + bd[2])
            rt_errs.append(math.sqrt(sum((back[i] - ep[i]) ** 2 for i in range(3))))

        elev_class = (
            "street_ground"
            if mid_loc[1] < 2.0
            else ("lower_facade" if mid_loc[1] < 12.0 else "rooftop_eave")
        )
        control_points.append(
            {
                "id": f"CP{idx_cp:02d}",
                "elevation_class": elev_class,
                "west": {
                    "tile": M19_PRIMARY_PAIR[0],
                    "uri": p_uri,
                    "vertex_index": p_vi,
                    "rtc_center_ecef_m": p_rtc,
                    "raw_position_f32": list(p_rp),
                    "ecef_f64_m": list(p_ep),
                    "local_yup_f64_m": [p_lx, p_ly, p_lz],
                },
                "east": {
                    "tile": M19_PRIMARY_PAIR[1],
                    "uri": q_uri,
                    "vertex_index": q_vi,
                    "rtc_center_ecef_m": q_rtc,
                    "raw_position_f32": list(q_rp),
                    "ecef_f64_m": list(q_ep),
                    "local_yup_f64_m": [q_lx, q_ly, q_lz],
                },
                "midpoint_ecef_f64_m": mid_ep,
                "midpoint_local_yup_f64_m": mid_loc,
                "cross_tile_delta_m": d,
                "cross_tile_delta_mm": round(d * 1000.0, 4),
                "passes_1cm_gate": d <= 0.01,
                "independent_roundtrip_error_m": max(rt_errs),
            }
        )

    if not control_points or any(not cp["passes_1cm_gate"] for cp in control_points):
        raise RuntimeError("Seam control point extraction failed 1 cm consistency check")

    seam_reference = {
        "tile_west": M19_PRIMARY_PAIR[0],
        "tile_east": M19_PRIMARY_PAIR[1],
        "lod_depth_used": 2,
        "m19_accuracy_threshold_m": 0.01,
        "depth2_overlap_collar": {
            "strip_count": len(overlaps),
            "mean_overlap_width_m": round(sum(ov_vals) / len(ov_vals), 6),
            "min_overlap_width_m": min(ov_vals),
            "max_overlap_width_m": max(ov_vals),
            "note": (
                "Adjacent depth-2 photogrammetry tiles carry a deliberate ~0.295 m overlap "
                "collar along the shared boundary to avoid cracks; M19 baker/renderer must "
                "watch for Z-fighting or duplicate overdraw inside this narrow overlap strip."
            ),
            "strips_5m": overlaps,
        },
        "vertex_match_counts": {
            "under_1mm": cnt_1mm,
            "under_5mm": cnt_5mm,
            "under_1cm": cnt_1cm,
        },
        "control_point_count": len(control_points),
        "max_control_point_delta_mm": max(cp["cross_tile_delta_mm"] for cp in control_points),
        "all_control_points_pass_1cm_gate": True,
        "control_points": control_points,
    }

    # Measure flat street-corner pad stats at X in [-58, -44], Z in [+34, +42] (14 m x 8 m)
    pad_x0, pad_x1 = -58.0, -44.0
    pad_z0, pad_z1 = 34.0, 42.0
    pad_ys: list[float] = []
    pad_ups: list[float] = []
    pad_cells_total = 0
    pad_cells_filled = 0
    for gz in range(int(pad_z0 // cell), int(pad_z1 // cell)):
        for gx in range(int(pad_x0 // cell), int(pad_x1 // cell)):
            pad_cells_total += 1
            pts = grid_pts.get((gx, gz), [])
            if pts:
                pad_cells_filled += 1
                for y, ny in pts:
                    pad_ys.append(y)
                    pad_ups.append(ny)
    pad_ys.sort()
    ground_y = pad_ys[len(pad_ys) // 2]
    ground_p05 = pad_ys[int(len(pad_ys) * 0.05)]
    ground_p95 = pad_ys[int(len(pad_ys) * 0.95)]
    mean_up = sum(pad_ups) / len(pad_ups)

    # Distance from pad center (-51, +38) to nearest building (>16 m tall)
    pad_cx, pad_cz = 0.5 * (pad_x0 + pad_x1), 0.5 * (pad_z0 + pad_z1)
    nearest_bldg_d = math.inf
    for (gx, gz), my in grid_max.items():
        if my > 16.0:
            bx = (gx + 0.5) * cell
            bz = (gz + 0.5) * cell
            d = math.hypot(bx - pad_cx, bz - pad_cz)
            if d < nearest_bldg_d:
                nearest_bldg_d = d

    def check_los(
        cam: tuple[float, float, float], tgt: tuple[float, float, float], steps: int = 80
    ) -> tuple[float, float]:
        ck = (int(math.floor(cam[0] / cell)), int(math.floor(cam[2] / cell)))
        cam_clr = cam[1] - grid_max[ck] if ck in grid_max else 999.0
        min_ray_clr = math.inf
        for i in range(1, int(steps * 0.94)):
            t = i / steps
            px = cam[0] + (tgt[0] - cam[0]) * t
            py = cam[1] + (tgt[1] - cam[1]) * t
            pz = cam[2] + (tgt[2] - cam[2]) * t
            k = (int(math.floor(px / cell)), int(math.floor(pz / cell)))
            if k in grid_max:
                clr = py - grid_max[k]
                if clr < min_ray_clr:
                    min_ray_clr = clr
        if min_ray_clr == math.inf:
            min_ray_clr = 999.0
        return round(cam_clr, 3), round(min_ray_clr, 3)

    def make_camera(
        cam_id: str,
        name_zh: str,
        pos: tuple[float, float, float],
        tgt: tuple[float, float, float],
        fov_deg: float,
        req_lod: int,
        status: str,
        purpose: str,
    ) -> dict[str, Any]:
        vx, vy, vz = tgt[0] - pos[0], tgt[1] - pos[1], tgt[2] - pos[2]
        vlen = math.sqrt(vx * vx + vy * vy + vz * vz)
        fwd = [vx / vlen, vy / vlen, vz / vlen]
        cam_clr, ray_clr = check_los(pos, tgt)
        if cam_clr <= 0.0 or ray_clr <= 0.0:
            raise RuntimeError(
                f"Camera {cam_id} LOS obstructed: cam_clr={cam_clr}, ray_clr={ray_clr}"
            )
        return {
            "id": cam_id,
            "name_zh": name_zh,
            "position_local_yup_m": list(pos),
            "target_local_yup_m": list(tgt),
            "forward": [round(c, 6) for c in fwd],
            "up": [0.0, 1.0, 0.0],
            "vertical_fov_deg": fov_deg,
            "distance_to_target_m": round(vlen, 3),
            "required_lod_depth": req_lod,
            "available_complete_lod_depth": 2,
            "detail_capture_status": status,
            "verified_clearance_m": {
                "camera_above_geometry_m": cam_clr,
                "ray_min_above_geometry_m": ray_clr,
            },
            "purpose": purpose,
        }

    fixed_cameras = [
        make_camera(
            "high_altitude_overview",
            "高空俯视",
            (0.0, 260.0, 145.0),
            (0.0, 24.0, 0.0),
            50.0,
            0,
            "ready",
            "Overview of full Tile-100-175-1-1 + Tile-101-175-1-1 pair, macro scale, and seam alignment.",
        ),
        make_camera(
            "rooftop_oblique",
            "屋顶斜视",
            (-74.0, 56.0, 52.0),
            (-12.0, 24.0, -4.0),
            48.0,
            2,
            "ready",
            "Oblique inspection of Lyon rooftops, eaves, facades, and depth-2 texture/winding integrity.",
        ),
        make_camera(
            "street_level_low_altitude",
            "沿街低空",
            (-51.0, round(ground_y + 2.4, 3), 18.0),
            (-51.0, round(ground_y + 1.4, 3), 38.0),
            50.0,
            3,
            "pending_capture",
            "Low-altitude avenue view toward the M22 flat street-corner zone; requires depth-3 m-*.b3dm leaves (currently missing, marked 待补采).",
        ),
        make_camera(
            "cross_tile_seam",
            "跨瓦片接缝",
            (-12.0, round(ground_y + 4.8, 3), 31.0),
            (0.33, round(ground_y + 2.6, 3), 27.0),
            48.0,
            3,
            "pending_capture_for_street_closeup",
            "Cross-street view directly spanning the Tile-100-175-1-1 / Tile-101-175-1-1 seam near CP04; depth-2 geometric seam check is ready, street-level close-up pending depth-3 m-*.b3dm.",
        ),
    ]

    trajectory_specs = [
        ("W0_high_overview", 0.0, (0.0, 260.0, 145.0), (0.0, 24.0, 0.0), 0),
        ("W1_mid_descent", 0.2, (-24.0, 145.0, 92.0), (-26.0, 24.0, 16.0), 2),
        ("W2_rooftop_approach", 0.4, (-42.0, 62.0, 44.0), (-48.0, 16.0, 30.0), 2),
        ("W3_eaves_entry", 0.6, (-51.0, 24.0, 20.0), (-51.0, 8.0, 38.0), 2),
        ("W4_avenue_drop", 0.8, (-51.0, 9.0, 18.0), (-51.0, 2.5, 38.0), 3),
        (
            "W5_street_corner",
            1.0,
            (-51.0, round(ground_y + 2.4, 3), 18.0),
            (-51.0, round(ground_y + 1.4, 3), 38.0),
            3,
        ),
    ]
    descent_waypoints = []
    for wid, t_norm, pos, tgt, req_lod in trajectory_specs:
        cam_clr, ray_clr = check_los(pos, tgt)
        if cam_clr <= 0.0 or ray_clr <= 0.0:
            raise RuntimeError(f"Descent waypoint {wid} obstructed: {cam_clr}, {ray_clr}")
        descent_waypoints.append(
            {
                "id": wid,
                "t": t_norm,
                "position_local_yup_m": list(pos),
                "target_local_yup_m": list(tgt),
                "required_lod_depth": req_lod,
                "detail_capture_status": "ready" if req_lod <= 2 else "pending_capture",
                "verified_clearance_m": {
                    "camera_above_geometry_m": cam_clr,
                    "ray_min_above_geometry_m": ray_clr,
                },
            }
        )

    # 6 M22 prop anchor slots along the flat street-corner pad, facing the camera at Z=18 looking +Z
    gy = round(ground_y, 4)
    prop_slots = [
        {"slot_id": "gray_sphere", "position_local_yup_m": [-55.0, gy, 36.5], "yaw_deg": 180.0},
        {"slot_id": "metal_sphere", "position_local_yup_m": [-53.2, gy, 36.5], "yaw_deg": 180.0},
        {"slot_id": "roughness_ladder", "position_local_yup_m": [-50.8, gy, 36.5], "yaw_deg": 180.0},
        {"slot_id": "brick_wall", "position_local_yup_m": [-54.5, gy, 39.8], "yaw_deg": 180.0},
        {"slot_id": "cutout_fence", "position_local_yup_m": [-50.5, gy, 39.8], "yaw_deg": 180.0},
        {"slot_id": "emissive_sign", "position_local_yup_m": [-46.8, gy, 38.8], "yaw_deg": 195.0},
    ]

    cameras_and_m22 = {
        "locked_render_defaults": {
            "world_frame_anchor_height_m": LYON_ANCHOR_HEIGHT_M,
            "resolutions": [[1920, 1080], [2560, 1440]],
            "near_m": 0.25,
            "far_m": 4096.0,
            "sim_tick": 0,
            "exposure": 1.0,
            "diagnostic_channels": [
                "rgb",
                "albedo",
                "wireframe_bounds",
                "depth",
                "entity_id",
            ],
        },
        "fixed_cameras": fixed_cameras,
        "descent_trajectory": {
            "id": "lyon_overview_to_street_corner",
            "name_zh": "高空至街角下降轨迹",
            "waypoint_count": len(descent_waypoints),
            "waypoints": descent_waypoints,
        },
        "m22_street_corner_zone": {
            "tile": M19_PRIMARY_PAIR[0],
            "description": (
                "Dead-flat T-intersection pavement on the main North-South avenue inside "
                "Tile-100-175-1-1, framed by ~27 m historic facades and opening east toward "
                "the cross-tile seam."
            ),
            "center_local_yup_m": [pad_cx, gy, pad_cz],
            "ground_y_local_m": gy,
            "ground_ellipsoidal_height_m": round(LYON_ANCHOR_HEIGHT_M + ground_y, 4),
            "footprint_local_xz_m": {
                "x_min": pad_x0,
                "x_max": pad_x1,
                "z_min": pad_z0,
                "z_max": pad_z1,
                "width_x_m": pad_x1 - pad_x0,
                "depth_z_m": pad_z1 - pad_z0,
            },
            "flatness_metrics": {
                "sample_vertex_count": len(pad_ys),
                "cell_fill_ratio_2m": round(pad_cells_filled / pad_cells_total, 4),
                "median_y_m": round(ground_y, 4),
                "p05_y_m": round(ground_p05, 4),
                "p95_y_m": round(ground_p95, 4),
                "p95_minus_p05_m": round(ground_p95 - ground_p05, 4),
                "min_y_m": round(pad_ys[0], 4),
                "max_y_m": round(pad_ys[-1], 4),
                "mean_up_normal_y": round(mean_up, 4),
                "nearest_tall_facade_distance_m": round(nearest_bldg_d, 2),
            },
            "viewing_camera_id": "street_level_low_altitude",
            "suggested_prop_anchor_slots": prop_slots,
        },
    }
    return seam_reference, cameras_and_m22


def run_audit(lyon_dir: Path) -> dict[str, Any]:
    source_dir = lyon_dir / "source"
    sources_path = lyon_dir / "sources.json"
    detail_path = lyon_dir / "detail.json"
    supp_path = lyon_dir / "supplemental_detail.json"

    # 1. File integrity verification
    sources_rep = verify_manifest_list(source_dir, sources_path)
    detail_rep = verify_manifest_list(source_dir, detail_path)
    supp_rep = (
        verify_manifest_list(source_dir, supp_path)
        if supp_path.is_file()
        else {"present": False, "entry_count": 0, "verified_count": 0, "failure_count": 0}
    )

    root_ts_path = source_dir / "tileset.json"
    pyr_ts_path = source_dir / "pyramid" / "tileset.json"
    root_ts_size, root_ts_sha = sha256_file(root_ts_path)
    pyr_ts_size, pyr_ts_sha = sha256_file(pyr_ts_path)

    all_on_disk = sorted(
        p.relative_to(source_dir).as_posix() for p in source_dir.rglob("*") if p.is_file()
    )
    listed = {e["path"] for e in sources_rep["entries"]} | {e["path"] for e in detail_rep["entries"]}
    if supp_rep.get("entries"):
        listed |= {e["path"] for e in supp_rep["entries"]}
    missing_from_disk = sorted(listed - set(all_on_disk))
    extra_paths = sorted(set(all_on_disk) - listed)
    extra_files = []
    for rel in extra_paths:
        sz, sh = sha256_file(source_dir / rel)
        if rel in ("tileset.json", "pyramid/tileset.json"):
            role = "3dtiles_entry_index"
        else:
            role = "unindexed_extra_tile_payload"
        extra_files.append({"path": rel, "bytes": sz, "sha256": sh, "classification": role})

    all_verified = (
        sources_rep["failure_count"] == 0
        and detail_rep["failure_count"] == 0
        and supp_rep["failure_count"] == 0
        and not missing_from_disk
    )
    if not all_verified:
        raise RuntimeError(
            f"Integrity check failed: sources_bad={sources_rep['failure_count']}, "
            f"detail_bad={detail_rep['failure_count']}, missing={len(missing_from_disk)}"
        )

    # 2. Locked float64 WGS84 ECEF -> local metric ENU Y-up frame anchored to M19 2-tile pair
    def read_rtc_only(b3dm_path: Path) -> list[float]:
        data = b3dm_path.read_bytes()
        _, _, _, fj, fb, bj, bb = struct.unpack_from("<4sIIIIII", data, 0)
        glb = data[28 + fj + fb + bj + bb :]
        clen, _ = struct.unpack_from("<II", glb, 12)
        g = json.loads(glb[20 : 20 + clen].decode("utf-8"))
        return [float(v) for v in g["extensions"]["CESIUM_RTC"]["center"]]

    rtc_west = read_rtc_only(source_dir / M19_PRIMARY_PAIR[0] / "u-00000.b3dm")
    rtc_east = read_rtc_only(source_dir / M19_PRIMARY_PAIR[1] / "u-00000.b3dm")
    coord_frame = build_local_yup_frame(rtc_west, rtc_east, LYON_ANCHOR_HEIGHT_M)
    origin_ecef = coord_frame["origin_ecef_m"]
    r_e2l = coord_frame["ecef_to_local_rotation_3x3"]

    # 3. Walk 3D Tiles tree (root -> pyramid -> 2x2 core + 8x8 summary)
    root_ts = json.loads(root_ts_path.read_text(encoding="utf-8"))
    grid_tile_ids = {
        f"Tile-{x}-{y}-1-1" for x in EXPANSION_X_RANGE for y in EXPANSION_Y_RANGE
    }
    pyramid_report = analyze_pyramid(source_dir, DETAIL_CORE_2X2, grid_tile_ids)

    core_trees: dict[str, dict[str, Any]] = {}
    core_uri_depths: dict[str, dict[str, int]] = {}
    for tid in DETAIL_CORE_2X2:
        t_rep = analyze_tile_tree(source_dir / tid)
        core_uri_depths[tid] = t_rep.pop("_uri_depth_map")
        core_trees[tid] = t_rep

    # 8x8 expansion summary
    grid_refines: set[str] = set()
    grid_transforms = 0
    grid_max_depths: set[int] = set()
    grid_b3dm_count = 0
    for tid in sorted(grid_tile_ids):
        td = source_dir / tid
        ts = json.loads((td / "tileset.json").read_text(encoding="utf-8"))
        md = 0

        def walk_min(n: dict[str, Any], d: int) -> None:
            nonlocal md, grid_transforms
            if d > md:
                md = d
            if "refine" in n:
                grid_refines.add(n["refine"])
            if "transform" in n:
                grid_transforms += 1
            for c in n.get("children", []):
                walk_min(c, d + 1)

        walk_min(ts["root"], 0)
        grid_max_depths.add(md)
        grid_b3dm_count += sum(1 for _ in td.glob("*.b3dm"))

    # 4. Parse every local .b3dm in 2x2 detail core (highlighting M19 2-tile pair)
    per_tile_b3dm: dict[str, Any] = {}
    tile_bounds_local: dict[str, Any] = {}

    west_d2_meshes = []
    east_d2_meshes = []

    agg_b3dm_vers: set[int] = set()
    agg_glb_vers: set[int] = set()
    agg_exts_used: set[str] = set()
    agg_exts_req: set[str] = set()
    agg_modes: set[int] = set()
    agg_attrs: set[tuple[str, ...]] = set()
    agg_idx_types: set[int] = set()
    agg_declared_dims: set[tuple[int | None, int | None]] = set()
    agg_actual_dims: set[tuple[int | None, int | None]] = set()
    agg_batch_ids: set[int] = set()
    gsd_by_depth: dict[int, list[float]] = defaultdict(list)

    for tid in DETAIL_CORE_2X2:
        td = source_dir / tid
        b3dm_files = sorted(td.glob("*.b3dm"))
        records = []
        d0_min = [math.inf, math.inf, math.inf]
        d0_max = [-math.inf, -math.inf, -math.inf]
        d2_min = [math.inf, math.inf, math.inf]
        d2_max = [-math.inf, -math.inf, -math.inf]
        tot_v = tot_t = tot_bytes = 0
        d2_v = d2_t = 0
        dim_mismatch_cnt = 0

        for bf in b3dm_files:
            lod_d = core_uri_depths[tid].get(bf.name, -1)
            need_verts = tid in M19_PRIMARY_PAIR and lod_d == 2
            rec, pos_raw, pos_e, nrm_e = parse_b3dm(bf, origin_ecef, r_e2l, return_vertices=need_verts)
            rec["lod_depth"] = lod_d
            records.append(rec)

            if need_verts and pos_raw is not None and pos_e is not None and nrm_e is not None:
                entry = (bf.name, rec["feature_table"]["rtc_center_ecef_m"], pos_raw, pos_e, nrm_e)
                if tid == M19_PRIMARY_PAIR[0]:
                    west_d2_meshes.append(entry)
                else:
                    east_d2_meshes.append(entry)

            tot_bytes += rec["byte_length"]
            tot_v += rec["geometry"]["vertex_count"]
            tot_t += rec["geometry"]["triangle_count"]
            if lod_d == 2:
                d2_v += rec["geometry"]["vertex_count"]
                d2_t += rec["geometry"]["triangle_count"]

            agg_b3dm_vers.add(rec["b3dm_header"]["version"])
            agg_glb_vers.add(rec["embedded_gltf"]["glb_version"])
            agg_exts_used.update(rec["embedded_gltf"]["extensions_used"])
            agg_exts_req.update(rec["embedded_gltf"]["extensions_required"])
            agg_modes.update(rec["geometry"]["primitive_modes"])
            for aset in rec["geometry"]["attribute_sets"]:
                agg_attrs.add(tuple(aset))
            agg_idx_types.update(rec["geometry"]["index_component_types"])
            if rec["geometry"]["batch_id_range"] is not None:
                agg_batch_ids.update(rec["geometry"]["batch_id_range"])
            if rec["geometry"]["effective_gsd_cm_per_px"] is not None and lod_d >= 0:
                gsd_by_depth[lod_d].append(rec["geometry"]["effective_gsd_cm_per_px"])

            for tex in rec["textures"]:
                if tex["declared_dimensions"]:
                    agg_declared_dims.add((tex["declared_dimensions"][0], tex["declared_dimensions"][1]))
                agg_actual_dims.add((tex["actual_dimensions"][0], tex["actual_dimensions"][1]))
                if tex["declared_matches_actual"] is False:
                    dim_mismatch_cnt += 1

            lmn = rec["geometry"]["local_yup_aabb_min_m"]
            lmx = rec["geometry"]["local_yup_aabb_max_m"]
            if lod_d == 0:
                for i in range(3):
                    d0_min[i] = min(d0_min[i], lmn[i])
                    d0_max[i] = max(d0_max[i], lmx[i])
            elif lod_d == 2:
                for i in range(3):
                    d2_min[i] = min(d2_min[i], lmn[i])
                    d2_max[i] = max(d2_max[i], lmx[i])

        per_tile_b3dm[tid] = {
            "is_m19_primary_pair": tid in M19_PRIMARY_PAIR,
            "b3dm_file_count": len(records),
            "total_bytes": tot_bytes,
            "all_local_b3dm_vertices": tot_v,
            "all_local_b3dm_triangles": tot_t,
            "depth2_cut_vertices": d2_v,
            "depth2_cut_triangles": d2_t,
            "texture_declared_vs_actual_mismatch_count": dim_mismatch_cnt,
            "files": records,
        }
        tile_bounds_local[tid] = {
            "depth0_aabb_min_m": d0_min,
            "depth0_aabb_max_m": d0_max,
            "depth2_aabb_min_m": d2_min,
            "depth2_aabb_max_m": d2_max,
            "depth2_extent_m": [d2_max[i] - d2_min[i] for i in range(3)],
        }

    pair_min = [
        min(
            tile_bounds_local[M19_PRIMARY_PAIR[0]]["depth2_aabb_min_m"][i],
            tile_bounds_local[M19_PRIMARY_PAIR[1]]["depth2_aabb_min_m"][i],
        )
        for i in range(3)
    ]
    pair_max = [
        max(
            tile_bounds_local[M19_PRIMARY_PAIR[0]]["depth2_aabb_max_m"][i],
            tile_bounds_local[M19_PRIMARY_PAIR[1]]["depth2_aabb_max_m"][i],
        )
        for i in range(3)
    ]
    tile_bounds_local["m19_pair_combined_depth2"] = {
        "aabb_min_m": pair_min,
        "aabb_max_m": pair_max,
        "extent_m": [pair_max[i] - pair_min[i] for i in range(3)],
    }
    coord_frame["tile_bounds_local_yup"] = tile_bounds_local

    # 5. Extract seam control points, M22 street-corner zone, and M19 cameras/trajectory
    seam_reference, cameras_and_m22 = extract_seam_and_terrain(
        west_d2_meshes, east_d2_meshes, coord_frame
    )

    # Geographic bounds of root pyramid in degrees
    reg_root = root_ts["root"]["boundingVolume"]["region"]
    gsd_summary = {
        f"depth_{d}": {
            "sample_count": len(vals),
            "min_cm_per_px": round(min(vals), 3),
            "median_cm_per_px": round(sorted(vals)[len(vals) // 2], 3),
            "max_cm_per_px": round(max(vals), 3),
        }
        for d, vals in sorted(gsd_by_depth.items())
    }

    return {
        "schema_version": "vectis.lyon_audit.v1",
        "offline_verification_command": "python -B tools/audit_lyon_assets.py",
        "dataset_scope": {
            "m19_primary_pair": M19_PRIMARY_PAIR,
            "detail_core_2x2": DETAIL_CORE_2X2,
            "expansion_grid_8x8": {
                "x_min": min(EXPANSION_X_RANGE),
                "x_max": max(EXPANSION_X_RANGE),
                "y_min": min(EXPANSION_Y_RANGE),
                "y_max": max(EXPANSION_Y_RANGE),
                "tile_count": len(grid_tile_ids),
            },
        },
        "provenance": {
            "verified_from_local_files": {
                "format": "Cesium 3D Tiles 1.0 (B3DM v1 + embedded glTF 1.0 KHR_binary_glTF)",
                "embedded_year_or_capture_date": None,
                "embedded_author_or_copyright": None,
                "embedded_license_string": None,
                "embedded_jpeg_exif": False,
                "embedded_shader_signatures": [
                    "czm_getLambertDiffuse",
                    "APPLY_SL_SATURATION",
                ],
                "full_pyramid_region_deg": {
                    "west_lon_deg": round(math.degrees(reg_root[0]), 6),
                    "south_lat_deg": round(math.degrees(reg_root[1]), 6),
                    "east_lon_deg": round(math.degrees(reg_root[2]), 6),
                    "north_lat_deg": round(math.degrees(reg_root[3]), 6),
                },
                "m19_pair_center_wgs84_deg": {
                    "lon_deg": round(coord_frame["origin_geodetic"]["lon_deg"], 6),
                    "lat_deg": round(coord_frame["origin_geodetic"]["lat_deg"], 6),
                    "geographic_area": "Central Lyon, France (Presqu'ile)",
                },
            },
            "external_conventions_unverified_in_files": {
                "upstream_publisher": "Metropole de Lyon / Grand Lyon Open Data (data.grandlyon.com)",
                "upstream_endpoint_reference": (
                    "https://download.data.grandlyon.com/files/grandlyon/2023/mesh/ "
                    "(Grand Lyon 2023 Photomaillage 3D; external online SHA-256 check matched "
                    "tileset.json and Tile-100-175-1-1/tileset.json verbatim, though no year or "
                    "license metadata is embedded inside the offline files themselves)."
                ),
                "typical_license": (
                    "French Licence Ouverte / Open License (Etalab v2.0) per Grand Lyon Open Data "
                    "conventions — confirm exact attribution wording and license notice against "
                    "the official data.grandlyon.com catalog page before external redistribution."
                ),
                "shading_caveat": "Photogrammetric JPEG textures contain baked capture-time lighting and shadows; do not re-light Lyon tiles with dynamic sun/shadow passes in V0.4.",
            },
        },
        "integrity": {
            "all_verified": all_verified,
            "entry_tilesets": {
                "tileset.json": {"bytes": root_ts_size, "sha256": root_ts_sha},
                "pyramid/tileset.json": {"bytes": pyr_ts_size, "sha256": pyr_ts_sha},
            },
            "sources_json": sources_rep,
            "detail_json": detail_rep,
            "supplemental_detail_json": supp_rep,
            "disk_inventory": {
                "total_files_under_source": len(all_on_disk),
                "total_listed_in_manifests": len(listed),
                "missing_from_disk": missing_from_disk,
                "extra_file_count": len(extra_files),
                "extra_files": extra_files,
            },
        },
        "tileset_tree": {
            "root_tileset": {
                "path": "tileset.json",
                "asset": root_ts.get("asset"),
                "geometric_error": root_ts.get("geometricError"),
                "refine": root_ts.get("refine"),
                "properties": root_ts.get("properties"),
                "root_content_uri": root_ts["root"]["content"]["uri"],
                "root_bounding_volume": root_ts["root"]["boundingVolume"],
                "root_geometric_error": root_ts["root"]["geometricError"],
                "root_refine": root_ts["root"]["refine"],
                "has_transform": "transform" in root_ts["root"],
            },
            "pyramid_tileset": pyramid_report,
            "detail_core_2x2": core_trees,
            "expansion_grid_8x8_summary": {
                "tile_count": len(grid_tile_ids),
                "all_have_tileset_and_depth0_b3dm": True,
                "total_local_b3dm_files_across_8x8": grid_b3dm_count,
                "refine_modes": sorted(grid_refines),
                "nodes_with_transform": grid_transforms,
                "max_depths_observed": sorted(grid_max_depths),
                "tiles_with_complete_depth2_detail": DETAIL_CORE_2X2,
                "surrounding_coarse_only_tile_count": len(grid_tile_ids) - len(DETAIL_CORE_2X2),
            },
            "replace_coverage_summary": {
                "policy": (
                    "All tiles use refine=REPLACE. Skipping absent intermediate levels "
                    "(pyramid p-*.b3dm and tile depth-1 u-*.b3dm) is valid when a deeper "
                    "descendant cut is 100% complete. Depth 2 forms a 100% complete REPLACE "
                    "cut across all four 2x2 core tiles (29+18+24+25=96 b3dms). Depth 3 "
                    "leaf meshes (m-*.b3dm) are absent for Tile-100-175-1-1 (0/153), "
                    "Tile-101-175-1-1 (0/131), Tile-101-176-1-1 (0/129), and 1/137 on "
                    "Tile-100-176-1-1, so depth-2 parents MUST NOT be replaced by depth-3 "
                    "and street-level close-up cameras remain marked pending_capture."
                ),
                "m19_pair_depth2_complete": (
                    core_trees[M19_PRIMARY_PAIR[0]]["levels"][2]["replace_cut_complete"]
                    and core_trees[M19_PRIMARY_PAIR[1]]["levels"][2]["replace_cut_complete"]
                ),
                "m19_pair_depth3_missing_counts": {
                    M19_PRIMARY_PAIR[0]: core_trees[M19_PRIMARY_PAIR[0]]["levels"][3]["missing_from_disk"],
                    M19_PRIMARY_PAIR[1]: core_trees[M19_PRIMARY_PAIR[1]]["levels"][3]["missing_from_disk"],
                },
            },
        },
        "b3dm_inventory": {
            "format_summary": {
                "b3dm_versions": sorted(agg_b3dm_vers),
                "feature_table_present_in_header": False,
                "batch_table_present_in_header": False,
                "rtc_center_location": "glTF 1.0 extensions.CESIUM_RTC.center (float64 WGS84 ECEF meters)",
                "embedded_glb_versions": sorted(agg_glb_vers),
                "embedded_gltf_version": "1.0 (WebGL 1.0.2 profile)",
                "extensions_used": sorted(agg_exts_used),
                "extensions_required": sorted(agg_exts_req),
                "uses_draco_compression": "KHR_draco_mesh_compression" in agg_exts_used,
                "primitive_modes": sorted(agg_modes),
                "attribute_sets": [list(a) for a in sorted(agg_attrs)],
                "index_component_types": sorted(agg_idx_types),
                "unique_batch_ids_observed": sorted(agg_batch_ids),
                "identity_granularity": "tile_and_chunk_only (_BATCHID is uniformly 0; no per-building batch table)",
                "texture_format": "image/jpeg (JFIF 1.01, 8-bit 3-channel RGB, no EXIF)",
                "texture_declared_dimensions_in_json": [list(d) for d in sorted(agg_declared_dims)],
                "texture_actual_dimensions_in_jpeg": [list(d) for d in sorted(agg_actual_dims)],
                "critical_baker_notes": [
                    "Embedded payload is GLB v1 / glTF 1.0 (KHR_binary_glTF), NOT glTF 2.0.",
                    "RTC_CENTER is in glTF extensions.CESIUM_RTC.center, NOT in the B3DM feature table (which is 0 bytes).",
                    "glTF 1.0 JSON hardcodes images.*.width=1024, height=1024 even when actual JPEG streams are 64/128/256/512 px; baker MUST use decoded JPEG dimensions.",
                    "node_1 ('Y_UP_Transform', -90 deg X) cancels 3D Tiles 1.0 implicit glTF Y-up->Z-up (+90 deg X) to identity, so raw POSITION/NORMAL buffers are already WGS84 ECEF (Z-up, meters) relative to CESIUM_RTC.center.",
                    "Verify UV V-axis orientation (glTF 1.0 WebGL bottom-left vs glTF 2.0/DX12 top-left) on first M19 render.",
                    "Textures contain baked photography lighting (Lambert diffuse only, no PBR ORM/normal maps); render Lyon tiles in pure-texture/albedo mode in V0.4.",
                ],
                "effective_gsd_by_lod_cm_per_px": gsd_summary,
            },
            "per_tile": per_tile_b3dm,
        },
        "coordinate_frame": coord_frame,
        "seam_reference": seam_reference,
        "camera_presets_and_m22_zone": cameras_and_m22,
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lyon-dir",
        type=Path,
        default=repo_root / "artifacts" / "lyon",
        help="Path to artifacts/lyon directory (default: <repo>/artifacts/lyon)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output manifest path (default: <lyon-dir>/manifest.json)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Run all audits without writing manifest.json",
    )
    args = parser.parse_args(argv)
    lyon_dir = args.lyon_dir.resolve()
    out_path = (args.output or (lyon_dir / "manifest.json")).resolve()

    manifest = run_audit(lyon_dir)

    if not args.check_only:
        text = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
        out_path.write_text(text, encoding="utf-8")

    integ = manifest["integrity"]
    seam = manifest["seam_reference"]
    pair_d2 = manifest["tileset_tree"]["detail_core_2x2"]
    print(
        f"Lyon audit OK: sources={integ['sources_json']['verified_count']}/{integ['sources_json']['entry_count']}, "
        f"detail={integ['detail_json']['verified_count']}/{integ['detail_json']['entry_count']}, "
        f"extra={integ['disk_inventory']['extra_file_count']}, "
        f"missing={len(integ['disk_inventory']['missing_from_disk'])}"
    )
    print(
        f"M19 pair depth-2 REPLACE cut: "
        f"100-175={pair_d2['Tile-100-175-1-1']['levels'][2]['present_on_disk']}/{pair_d2['Tile-100-175-1-1']['levels'][2]['total_nodes']} (d3 missing {pair_d2['Tile-100-175-1-1']['levels'][3]['missing_from_disk']}), "
        f"101-175={pair_d2['Tile-101-175-1-1']['levels'][2]['present_on_disk']}/{pair_d2['Tile-101-175-1-1']['levels'][2]['total_nodes']} (d3 missing {pair_d2['Tile-101-175-1-1']['levels'][3]['missing_from_disk']})"
    )
    print(
        f"Seam control points: {seam['control_point_count']} verified "
        f"(max delta {seam['max_control_point_delta_mm']:.4f} mm <= 10.0 mm, "
        f"overlap collar ~{seam['depth2_overlap_collar']['mean_overlap_width_m']:.3f} m)"
    )
    if not args.check_only:
        print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
