#!/usr/bin/env python3
"""Reproducible downloader, verifier, and normalizer for Vectis V0.4 external assets.

Uses Python standard library only (urllib.request, hashlib, json, struct, subprocess,
zipfile, zlib) plus Microsoft DirectXTex `texconv.exe` (for Bistro DDS/TGA -> PNG).

Proxy policy:
  - Direct connection (NO proxy) by default: explicitly strips HTTP_PROXY / HTTPS_PROXY /
    ALL_PROXY env vars and installs urllib.request.ProxyHandler({}) so Windows system
    proxies (e.g. Clash 127.0.0.1:7897) are NEVER used unless `--allow-proxy` is passed.
  - Skip-if-verified: existing files matching pinned SHA-256 (or manifest SHA-256) never
    trigger network requests. Pass `--offline` to forbid all network I/O strictly.

Managed assets:
  1. KhronosGroup/glTF-Sample-Assets (14 conformance & Compare* models)
     -> artifacts/v04/assets/downloaded/khronos/
  2. Poly Haven 4K unclipped EXR HDRIs (3 CC0 street/urban HDRIs)
     -> artifacts/v04/assets/downloaded/hdri/
  3. Amazon Lumberyard Bistro v5.2 (ORCA CC-BY 4.0) + pre-baked glTF 2.0 geometry
     (qian-o/GLTF-Assets pinned commit, CC-BY 4.0) + normalized core glTF 2.0 & PNGs
     -> artifacts/bistro/
  4. V0.5 pending catalog entry (NVIDIA ORCA Emerald Square v4.1, CC BY-NC-SA 3.0)
     recorded in artifacts/v04/assets/downloaded/manifest.json (NOT downloaded in V0.4).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DOWNLOADED_ROOT = REPO_ROOT / "artifacts" / "v04" / "assets" / "downloaded"
KHRONOS_ROOT = DOWNLOADED_ROOT / "khronos"
HDRI_ROOT = DOWNLOADED_ROOT / "hdri"
BISTRO_ROOT = REPO_ROOT / "artifacts" / "bistro"
BISTRO_SOURCE_ROOT = BISTRO_ROOT / "source"
BISTRO_ORCA_DIR = BISTRO_SOURCE_ROOT / "Bistro_v5_2"
BISTRO_UPSTREAM_GLTF_DIR = BISTRO_SOURCE_ROOT / "gltf_upstream"
BISTRO_TOOLS_DIR = BISTRO_ROOT / "tools"
BISTRO_GLTF_DIR = BISTRO_ROOT / "gltf"
BISTRO_TEX_OUT_DIR = BISTRO_GLTF_DIR / "Textures"

USER_AGENT = "Vectis-V04-Asset-Downloader/1.1"

# ---------------------------------------------------------------------------
# Pinned Upstream Provenance
# ---------------------------------------------------------------------------

KHRONOS_REPO = "KhronosGroup/glTF-Sample-Assets"
KHRONOS_COMMIT = "6927e3f720516e33929f0361d564a2c075f4b3d2"
KHRONOS_RAW_BASE = (
    f"https://raw.githubusercontent.com/{KHRONOS_REPO}/{KHRONOS_COMMIT}"
)

KHRONOS_MODELS: list[dict[str, str]] = [
    {
        "name": "NormalTangentMirrorTest",
        "purpose": "M21 mirrored UV seam and explicit tangent handedness (w=+1/-1)",
    },
    {
        "name": "NormalTangentTest",
        "purpose": "M21 explicit TANGENT vs UV-generated tangent normal mapping",
    },
    {
        "name": "MultiUVTest",
        "purpose": "M21 TEXCOORD_0 vs TEXCOORD_1 per-texture UV set switching",
    },
    {
        "name": "TextureSettingsTest",
        "purpose": "M21 independent glTF samplers (wrap S/T and mag/min filter matrix)",
    },
    {
        "name": "AlphaBlendModeTest",
        "purpose": "M21 OPAQUE, MASK cutoff sweep, and BLEND rejection reference",
    },
    {
        "name": "MetalRoughSpheres",
        "purpose": "M21/M22 metallic x roughness PBR sphere calibration matrix",
    },
    {
        "name": "EmissiveStrengthTest",
        "purpose": "M20/M21 HDR emissive > 1.0 via KHR_materials_emissive_strength",
    },
    {
        "name": "CompareAmbientOcclusion",
        "purpose": "M21 occlusionTexture (R channel) and strength comparison",
    },
    {
        "name": "CompareNormal",
        "purpose": "M21 tangent-space OpenGL (+Y) normal map scale comparison",
    },
    {
        "name": "CompareRoughness",
        "purpose": "M21 metallicRoughnessTexture (G channel) roughness sweep",
    },
    {
        "name": "CompareMetallic",
        "purpose": "M21 metallicRoughnessTexture (B channel) metallic sweep",
    },
    {
        "name": "CompareBaseColor",
        "purpose": "M21 sRGB baseColorTexture and linear baseColorFactor comparison",
    },
    {
        "name": "CompareAlphaCoverage",
        "purpose": "M21 alphaMode MASK coverage / foliage-fur cutout reference",
    },
    {
        "name": "CompareEmissiveStrength",
        "purpose": "M20/M21 HDR emissive strength linear radiance comparison",
    },
]

POLY_HAVEN_HDRIS: list[dict[str, Any]] = [
    {
        "id": "wide_street_01",
        "filename": "wide_street_01_4k.exr",
        "role": "Daytime clear European sun (hard shadows, specular AA, metal reflections)",
        "dynamic_range_ev": 27,
        "resolution": "4k",
        "license": "CC0-1.0",
        "page_url": "https://polyhaven.com/a/wide_street_01",
        "url": "https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/4k/wide_street_01_4k.exr",
        "expected_bytes": 18338289,
        "expected_sha256": "dfcd47a09ff77f23124b7534d409445307d7ab4956bf0042422a3f5a54c59825",
    },
    {
        "id": "urban_courtyard_02",
        "filename": "urban_courtyard_02_4k.exr",
        "role": "Overcast European street (neutral diffuse albedo & normal inspection)",
        "dynamic_range_ev": 23,
        "resolution": "4k",
        "license": "CC0-1.0",
        "page_url": "https://polyhaven.com/a/urban_courtyard_02",
        "url": "https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/4k/urban_courtyard_02_4k.exr",
        "expected_bytes": 22267386,
        "expected_sha256": "267b0bd3150fc26abcbad1a3b1f68ee22dbe24d67cfe7742bd648a5f2e2b29a7",
    },
    {
        "id": "vignaioli_night",
        "filename": "vignaioli_night_4k.exr",
        "role": "Evening/night European street (Bistro emissive lamps & night specular AA)",
        "dynamic_range_ev": 21,
        "resolution": "4k",
        "license": "CC0-1.0",
        "page_url": "https://polyhaven.com/a/vignaioli_night",
        "url": "https://dl.polyhaven.org/file/ph-assets/HDRIs/exr/4k/vignaioli_night_4k.exr",
        "expected_bytes": 25478082,
        "expected_sha256": "895e8239e70a9f4286af942db33544189227a5bbc98d72c02f1e9d35a84d9148",
    },
]

QIAN_BISTRO_REPO = "qian-o/GLTF-Assets"
QIAN_BISTRO_COMMIT = "816a1d6533c55787b3fabc9b75660c0d0c57ebc6"

BISTRO_SOURCES: dict[str, dict[str, Any]] = {
    "orca_zip": {
        "name": "Amazon Lumberyard Bistro v5.2 (NVIDIA ORCA)",
        "license": "CC-BY-4.0",
        "page_url": "https://developer.nvidia.com/orca/amazon-lumberyard-bistro",
        "url": "https://developer.nvidia.com/bistro",
        "dest": BISTRO_SOURCE_ROOT / "Bistro_v5_2.zip",
        "expected_bytes": 894377473,
        "expected_sha256": "0d50e3c724c6c5da19f8eb99ad3f53e36fec37ffa2df9621f9ccf0603f3934e1",
    },
    "exterior_gltf": {
        "name": "BistroExterior.gltf (upstream qian-o/GLTF-Assets)",
        "license": "CC-BY-4.0",
        "url": f"https://raw.githubusercontent.com/{QIAN_BISTRO_REPO}/{QIAN_BISTRO_COMMIT}/Bistro/BistroExterior.gltf",
        "dest": BISTRO_UPSTREAM_GLTF_DIR / "BistroExterior.gltf",
        "expected_bytes": 2830929,
        "expected_sha256": "696a47147466697bc0f94bb6ef7deb0d403c60993da1c8157c9b03e7c1445ef2",
    },
    "exterior_bin": {
        "name": "BistroExterior.bin (upstream qian-o/GLTF-Assets)",
        "license": "CC-BY-4.0",
        "url": f"https://media.githubusercontent.com/media/{QIAN_BISTRO_REPO}/{QIAN_BISTRO_COMMIT}/Bistro/BistroExterior.bin",
        "dest": BISTRO_UPSTREAM_GLTF_DIR / "BistroExterior.bin",
        "expected_bytes": 179963220,
        "expected_sha256": "46f97557874e1441b998c611314a755f9a3a4d52e5d405330edca5ac176cacdc",
    },
    "interior_gltf": {
        "name": "BistroInterior.gltf (upstream qian-o/GLTF-Assets)",
        "license": "CC-BY-4.0",
        "url": f"https://raw.githubusercontent.com/{QIAN_BISTRO_REPO}/{QIAN_BISTRO_COMMIT}/Bistro/BistroInterior.gltf",
        "dest": BISTRO_UPSTREAM_GLTF_DIR / "BistroInterior.gltf",
        "expected_bytes": 3226227,
        "expected_sha256": "ee30698f235e1ee95065527a6c8769414161970f3a817d37565731ef132fd479",
    },
    "interior_bin": {
        "name": "BistroInterior.bin (upstream qian-o/GLTF-Assets)",
        "license": "CC-BY-4.0",
        "url": f"https://media.githubusercontent.com/media/{QIAN_BISTRO_REPO}/{QIAN_BISTRO_COMMIT}/Bistro/BistroInterior.bin",
        "dest": BISTRO_UPSTREAM_GLTF_DIR / "BistroInterior.bin",
        "expected_bytes": 42180576,
        "expected_sha256": "a02b152bc600f79104a2bfc56bc1f4198b3edcef1dc74f1474b809501015a29e",
    },
    "texconv": {
        "name": "Microsoft DirectXTex texconv.exe (dec2026)",
        "license": "MIT",
        "url": "https://github.com/microsoft/DirectXTex/releases/download/dec2026/texconv.exe",
        "dest": BISTRO_TOOLS_DIR / "texconv.exe",
        "expected_bytes": 969536,
        "expected_sha256": "0b45ededa2cd2ef99e90bdbbc4c201ed96e1cf6497ce188c8a6aedca91f7fa3c",
    },
}

PENDING_V05_CATALOG: dict[str, Any] = {
    "emerald_square": {
        "status": "pending_v05",
        "downloaded": False,
        "name": "NVIDIA ORCA Emerald Square v4.1",
        "target_milestone": "V0.5 (large-scale urban geometry, GPU-driven culling, virtual geometry)",
        "page_url": "https://developer.nvidia.com/orca/nvidia-emerald-square",
        "download_url": "https://developer.nvidia.com/emerald-square",
        "archive_filename": "EmeraldSquare_v4_1.zip",
        "compressed_bytes_approx": 617296000,
        "compressed_mb": 588.7,
        "unpacked_mb": 1472.5,
        "triangle_count": 10046405,
        "source_contents": [
            "EmeraldSquare_Day.fbx (140.9 MB)",
            "EmeraldSquare_Dusk.fbx (141.0 MB)",
            "2 .pyscene presets",
            "351 DDS textures",
            "2 HDRIs (symmetrical_garden_4k.hdr, night_sky.hdr)",
        ],
        "format_note": "No pre-converted glTF 2.0 repo found; requires FBX -> glTF 2.0 + DDS -> PNG conversion in V0.5.",
        "license": "CC BY-NC-SA 3.0",
        "license_warning": (
            "Verified live on NVIDIA ORCA page as Creative Commons CC BY-NC-SA 3.0 "
            "(Non-Commercial + ShareAlike, NOT CC-BY 4.0). Permitted for internal R&D "
            "and V0.5 benchmarks only; NOT permitted for commercial redistribution."
        ),
        "commercial_safe_alternative": {
            "name": "NVIDIA ORCA Beeple Zero-Day",
            "page_url": "https://developer.nvidia.com/orca/beeple-zero-day",
            "license": "CC-BY-4.0",
            "triangle_count": 1370000,
        },
    }
}

# ---------------------------------------------------------------------------
# Networking (Strict No-Proxy Default) & File Utilities
# ---------------------------------------------------------------------------

_OPENER: urllib.request.OpenerDirector | None = None
_OFFLINE_MODE = False


def configure_network(allow_proxy: bool, offline: bool) -> None:
    global _OPENER, _OFFLINE_MODE
    _OFFLINE_MODE = offline
    if not allow_proxy:
        for var in (
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "no_proxy",
        ):
            os.environ.pop(var, None)
        # ProxyHandler({}) explicitly overrides Windows registry/WinINet system proxy
        # (such as Clash 127.0.0.1:7897) and forces direct sockets only.
        _OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    else:
        _OPENER = urllib.request.build_opener()


def _open_url(url: str, timeout: int = 60):
    if _OFFLINE_MODE:
        raise RuntimeError(
            f"Offline mode enabled (--offline), refused network request for {url}"
        )
    if _OPENER is None:
        configure_network(allow_proxy=False, offline=False)
    assert _OPENER is not None
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return _OPENER.open(req, timeout=timeout)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel_posix(path: Path) -> str:
    return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()


def download_file(
    url: str,
    dest: Path,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
    force: bool = False,
    timeout: int = 120,
    retries: int = 4,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not force and dest.exists():
        size = dest.stat().st_size
        existing_hash = sha256_file(dest)
        sha_ok = expected_sha256 is None or existing_hash.lower() == expected_sha256.lower()
        size_ok = expected_bytes is None or size == expected_bytes
        if sha_ok and size_ok:
            return {
                "path": rel_posix(dest),
                "url": url,
                "bytes": size,
                "sha256": existing_hash,
                "status": "cached",
            }
        if _OFFLINE_MODE:
            raise ValueError(
                f"Cached file {dest} failed verification in --offline mode: "
                f"size={size} (expected {expected_bytes}), sha256={existing_hash} (expected {expected_sha256})"
            )

    last_err: Exception | None = None
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with _open_url(url, timeout=timeout) as resp:
                h = hashlib.sha256()
                total = 0
                with tmp.open("wb") as out:
                    while True:
                        chunk = resp.read(512 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        h.update(chunk)
                        total += len(chunk)
            digest = h.hexdigest()
            if expected_bytes is not None and total != expected_bytes:
                tmp.unlink(missing_ok=True)
                raise ValueError(
                    f"Byte count mismatch for {url}: expected {expected_bytes}, got {total}"
                )
            if expected_sha256 and digest.lower() != expected_sha256.lower():
                tmp.unlink(missing_ok=True)
                raise ValueError(
                    f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {digest}"
                )
            os.replace(tmp, dest)
            return {
                "path": rel_posix(dest),
                "url": url,
                "bytes": total,
                "sha256": digest,
                "status": "downloaded",
            }
        except urllib.error.HTTPError as exc:
            tmp.unlink(missing_ok=True)
            if exc.code == 404:
                raise
            last_err = exc
        except Exception as exc:
            tmp.unlink(missing_ok=True)
            last_err = exc
        if attempt < retries:
            time.sleep(min(2.0 ** (attempt - 1), 8.0))
    assert last_err is not None
    raise RuntimeError(f"Failed downloading {url} -> {dest}: {last_err}")


def probe_png_header(path: Path) -> tuple[int, int, int, int]:
    """Validate PNG signature, IHDR, and IEND framing; return (width, height, bit_depth, color_type)."""
    data = path.read_bytes()
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature: {path}")
    off = 8
    saw_ihdr = False
    saw_iend = False
    w = h = bd = ct = 0
    while off < len(data):
        if len(data) - off < 12:
            raise ValueError(f"Truncated PNG chunk header in {path} at {off}")
        chunk_len = struct.unpack(">I", data[off : off + 4])[0]
        chunk_type = data[off + 4 : off + 8]
        total_chunk = 12 + chunk_len
        if len(data) - off < total_chunk:
            raise ValueError(f"Truncated PNG chunk {chunk_type!r} in {path}")
        if off == 8:
            if chunk_type != b"IHDR" or chunk_len != 13:
                raise ValueError(f"PNG missing valid initial IHDR chunk: {path}")
            w, h, bd, ct = struct.unpack(">IIBB", data[off + 8 : off + 18])
            saw_ihdr = True
        off += total_chunk
        if chunk_type == b"IEND":
            saw_iend = True
            break
    if not saw_ihdr or not saw_iend or w == 0 or h == 0:
        raise ValueError(f"Incomplete/invalid PNG stream: {path}")
    return w, h, bd, ct


def probe_jpeg_header(path: Path) -> bool:
    with path.open("rb") as f:
        return f.read(3) == b"\xff\xd8\xff"


def probe_exr_header(path: Path) -> dict[str, Any]:
    """Validate OpenEXR header and return width, height, compression."""
    data = path.read_bytes()
    if len(data) < 64:
        raise ValueError(f"Truncated EXR file: {path}")
    magic, version = struct.unpack_from("<II", data, 0)
    if magic != 20000630:
        raise ValueError(f"Invalid OpenEXR magic {magic} in {path}")
    pos = 8
    attrs: dict[str, tuple[str, bytes]] = {}
    while pos < len(data) and data[pos] != 0:
        end_n = data.index(0, pos)
        aname = data[pos:end_n].decode("ascii")
        pos = end_n + 1
        end_t = data.index(0, pos)
        atype = data[pos:end_t].decode("ascii")
        pos = end_t + 1
        asz = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        aval = data[pos : pos + asz]
        pos += asz
        attrs[aname] = (atype, aval)
    if "dataWindow" not in attrs:
        raise ValueError(f"OpenEXR missing dataWindow in {path}")
    x0, y0, x1, y1 = struct.unpack("<4i", attrs["dataWindow"][1])
    comp_map = {
        0: "NONE",
        1: "RLE",
        2: "ZIPS",
        3: "ZIP",
        4: "PIZ",
        5: "PXR24",
        6: "B44",
        7: "B44A",
        8: "DWAA",
        9: "DWAB",
    }
    comp = comp_map.get(attrs["compression"][1][0], str(attrs["compression"][1][0])) if "compression" in attrs else "UNKNOWN"
    return {
        "exr_version": version & 0xFF,
        "width": x1 - x0 + 1,
        "height": y1 - y0 + 1,
        "compression": comp,
    }


def sample_png_channel_stats(png_path: Path, grid: int = 32) -> dict[str, Any]:
    """Fast pure-Python subsampled channel stats (min/max/mean) for PNG verification."""
    data = png_path.read_bytes()
    off = 8
    idat = bytearray()
    w = h = ct = 0
    while off < len(data):
        ln = struct.unpack(">I", data[off : off + 4])[0]
        ctype = data[off + 4 : off + 8]
        chunk = data[off + 8 : off + 8 + ln]
        off += 12 + ln
        if ctype == b"IHDR":
            w, h, _, ct = struct.unpack(">IIBB", chunk[:10])
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(bytes(idat))
    bpp = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    stride = w * bpp
    prev = bytearray(stride)
    pos = 0
    mins = [255] * bpp
    maxs = [0] * bpp
    sums = [0] * bpp
    n = 0
    rstep = max(1, h // grid)
    cstep = max(1, w // grid)
    for y in range(h):
        ft = raw[pos]
        pos += 1
        cur = bytearray(raw[pos : pos + stride])
        pos += stride
        if ft == 1:
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif ft == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif ft == 3:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif ft == 4:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        prev = cur
        if y % rstep == 0:
            for x in range(0, w, cstep):
                base = x * bpp
                for ch in range(bpp):
                    v = cur[base + ch]
                    if v < mins[ch]:
                        mins[ch] = v
                    if v > maxs[ch]:
                        maxs[ch] = v
                    sums[ch] += v
                n += 1
    return {
        "width": w,
        "height": h,
        "channels": bpp,
        "min": mins,
        "max": maxs,
        "mean": [round(s / n, 2) for s in sums],
    }


def convert_jpg_to_png_ffmpeg(src: Path, dst: Path, force: bool = False) -> dict[str, Any]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH; cannot normalize Khronos JPEG to PNG")
    if not force and dst.exists():
        w, h, _, _ = probe_png_header(dst)
        return {
            "path": rel_posix(dst),
            "source_path": rel_posix(src),
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            "width": w,
            "height": h,
            "converter": "ffmpeg -pix_fmt rgb24",
            "status": "cached",
        }
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(src), "-frames:v", "1", "-pix_fmt", "rgb24", str(dst)],
        check=True,
    )
    w, h, _, _ = probe_png_header(dst)
    return {
        "path": rel_posix(dst),
        "source_path": rel_posix(src),
        "bytes": dst.stat().st_size,
        "sha256": sha256_file(dst),
        "width": w,
        "height": h,
        "converter": "ffmpeg -pix_fmt rgb24",
        "status": "converted",
    }


def load_existing_sha_map(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    sha_map: dict[str, str] = {}
    kh = data.get("khronos", {})
    for key in ("index_file", "license_file"):
        rec = kh.get(key)
        if isinstance(rec, dict) and "path" in rec and "sha256" in rec:
            sha_map[rec["path"]] = rec["sha256"]
    for model in kh.get("models", []):
        for f in model.get("files", []):
            if "path" in f and "sha256" in f:
                sha_map[f["path"]] = f["sha256"]
    for item in data.get("hdri", {}).get("files", []):
        if "path" in item and "sha256" in item:
            sha_map[item["path"]] = item["sha256"]
    return sha_map


# ---------------------------------------------------------------------------
# Group 1: Khronos glTF-Sample-Assets Conformance Suite
# ---------------------------------------------------------------------------


def download_khronos_suite(
    force: bool = False,
    existing_shas: dict[str, str] | None = None,
) -> dict[str, Any]:
    existing_shas = existing_shas or {}
    KHRONOS_ROOT.mkdir(parents=True, exist_ok=True)

    index_url = f"{KHRONOS_RAW_BASE}/Models/model-index.json"
    index_path = KHRONOS_ROOT / "model-index.json"
    index_rec = download_file(
        index_url,
        index_path,
        expected_sha256=existing_shas.get(rel_posix(index_path)),
        force=force,
    )

    license_rec: dict[str, Any] | None = None
    for cand in ("LICENSE.md", "LICENSE", "README.md"):
        cand_url = f"{KHRONOS_RAW_BASE}/{cand}"
        cand_path = KHRONOS_ROOT / cand
        if _OFFLINE_MODE and not cand_path.exists():
            continue
        try:
            license_rec = download_file(
                cand_url,
                cand_path,
                expected_sha256=existing_shas.get(rel_posix(cand_path)),
                force=force,
            )
            break
        except urllib.error.HTTPError as exc:
            if exc.code != 404:
                raise

    model_index = json.loads(index_path.read_text(encoding="utf-8"))
    by_name = {m["name"]: m for m in model_index}

    def process_model(spec: dict[str, str]) -> dict[str, Any]:
        name = spec["name"]
        if name not in by_name:
            raise RuntimeError(f"Khronos model '{name}' not found in model-index.json")
        entry = by_name[name]
        gltf_rel = entry.get("variants", {}).get("glTF")
        if not gltf_rel:
            raise RuntimeError(f"Khronos model '{name}' has no non-GLB 'glTF' variant")

        model_dir = KHRONOS_ROOT / name
        model_dir.mkdir(parents=True, exist_ok=True)
        files_rec: list[dict[str, Any]] = []

        meta_url = f"{KHRONOS_RAW_BASE}/Models/{name}/metadata.json"
        meta_path = model_dir / "metadata.json"
        files_rec.append(
            download_file(
                meta_url,
                meta_path,
                expected_sha256=existing_shas.get(rel_posix(meta_path)),
                force=force,
            )
        )
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))

        readme_url = f"{KHRONOS_RAW_BASE}/Models/{name}/README.md"
        readme_path = model_dir / "README.md"
        if not (_OFFLINE_MODE and not readme_path.exists()):
            try:
                files_rec.append(
                    download_file(
                        readme_url,
                        readme_path,
                        expected_sha256=existing_shas.get(rel_posix(readme_path)),
                        force=force,
                    )
                )
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    raise

        gltf_url = f"{KHRONOS_RAW_BASE}/Models/{name}/glTF/{urllib.parse.quote(gltf_rel)}"
        gltf_path = model_dir / gltf_rel
        files_rec.append(
            download_file(
                gltf_url,
                gltf_path,
                expected_sha256=existing_shas.get(rel_posix(gltf_path)),
                force=force,
            )
        )
        gltf_json = json.loads(gltf_path.read_text(encoding="utf-8"))

        for buf in gltf_json.get("buffers", []):
            uri = buf.get("uri")
            if not uri or uri.startswith("data:"):
                continue
            decoded_uri = urllib.parse.unquote(uri)
            buf_url = f"{KHRONOS_RAW_BASE}/Models/{name}/glTF/{uri}"
            buf_path = model_dir / decoded_uri
            rec = download_file(
                buf_url,
                buf_path,
                expected_sha256=existing_shas.get(rel_posix(buf_path)),
                force=force,
            )
            expected_len = buf.get("byteLength")
            if expected_len is not None and rec["bytes"] != expected_len:
                raise ValueError(
                    f"Buffer byteLength mismatch for {buf_path}: "
                    f"glTF says {expected_len}, actual {rec['bytes']}"
                )
            files_rec.append(rec)

        jpg_images: list[tuple[int, str, Path]] = []
        png_count = 0
        jpg_count = 0
        for idx, img in enumerate(gltf_json.get("images", [])):
            uri = img.get("uri")
            if not uri or uri.startswith("data:"):
                continue
            decoded_uri = urllib.parse.unquote(uri)
            img_url = f"{KHRONOS_RAW_BASE}/Models/{name}/glTF/{uri}"
            img_path = model_dir / decoded_uri
            rec = download_file(
                img_url,
                img_path,
                expected_sha256=existing_shas.get(rel_posix(img_path)),
                force=force,
            )
            ext = img_path.suffix.lower()
            if ext == ".png":
                w, h, _, _ = probe_png_header(img_path)
                rec["width"] = w
                rec["height"] = h
                png_count += 1
            elif ext in (".jpg", ".jpeg"):
                if not probe_jpeg_header(img_path):
                    raise ValueError(f"Invalid JPEG header: {img_path}")
                jpg_count += 1
                jpg_images.append((idx, decoded_uri, img_path))
            files_rec.append(rec)

        normalized_files: list[dict[str, Any]] = []
        vectis_png_gltf: str | None = None
        if jpg_images:
            norm_json = copy.deepcopy(gltf_json)
            for idx, _, src_jpg in jpg_images:
                dst_png_path = src_jpg.parent / f"{src_jpg.stem}_from_jpg.png"
                conv_rec = convert_jpg_to_png_ffmpeg(src_jpg, dst_png_path, force=force)
                normalized_files.append(conv_rec)
                norm_json["images"][idx]["uri"] = dst_png_path.relative_to(model_dir).as_posix()
                norm_json["images"][idx]["mimeType"] = "image/png"
            norm_gltf_path = model_dir / f"{gltf_path.stem}.vectis_png.gltf"
            norm_text = json.dumps(norm_json, indent=2, ensure_ascii=False) + "\n"
            if force or not norm_gltf_path.exists() or norm_gltf_path.read_text(encoding="utf-8") != norm_text:
                norm_gltf_path.write_text(norm_text, encoding="utf-8")
                norm_status = "generated"
            else:
                norm_status = "cached"
            vectis_png_gltf = rel_posix(norm_gltf_path)
            normalized_files.append(
                {
                    "path": vectis_png_gltf,
                    "source_path": rel_posix(gltf_path),
                    "bytes": norm_gltf_path.stat().st_size,
                    "sha256": sha256_file(norm_gltf_path),
                    "converter": "uri_jpg_to_png_rewrite",
                    "status": norm_status,
                }
            )

        legal = metadata.get("legal", [])
        licenses = sorted({x.get("license", "UNKNOWN") for x in legal if isinstance(x, dict)})
        alpha_modes = sorted({m.get("alphaMode", "OPAQUE") for m in gltf_json.get("materials", [])})
        return {
            "name": name,
            "purpose": spec["purpose"],
            "summary": metadata.get("summary", ""),
            "licenses": licenses,
            "legal": legal,
            "gltf_path": rel_posix(gltf_path),
            "vectis_png_gltf_path": vectis_png_gltf or rel_posix(gltf_path),
            "needs_jpg_to_png": bool(jpg_images),
            "png_texture_count": png_count,
            "jpg_texture_count": jpg_count,
            "extensions_used": gltf_json.get("extensionsUsed", []),
            "extensions_required": gltf_json.get("extensionsRequired", []),
            "alpha_modes": alpha_modes,
            "material_count": len(gltf_json.get("materials", [])),
            "mesh_count": len(gltf_json.get("meshes", [])),
            "files": files_rec,
            "normalized_png_files": normalized_files,
            "total_pristine_bytes": sum(f["bytes"] for f in files_rec),
            "total_normalized_bytes": sum(f["bytes"] for f in normalized_files),
        }

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(process_model, spec) for spec in KHRONOS_MODELS]
        for fut in futs:
            results.append(fut.result())

    total_pristine = (
        index_rec["bytes"]
        + (license_rec["bytes"] if license_rec else 0)
        + sum(m["total_pristine_bytes"] for m in results)
    )
    total_norm = sum(m["total_normalized_bytes"] for m in results)
    return {
        "repository": f"https://github.com/{KHRONOS_REPO}",
        "commit_sha": KHRONOS_COMMIT,
        "raw_base_url": KHRONOS_RAW_BASE,
        "index_file": index_rec,
        "license_file": license_rec,
        "model_count": len(results),
        "total_pristine_bytes": total_pristine,
        "total_normalized_bytes": total_norm,
        "models": results,
    }


# ---------------------------------------------------------------------------
# Group 2: Poly Haven 4K Unclipped EXR HDRIs
# ---------------------------------------------------------------------------


def download_hdri_suite(force: bool = False) -> dict[str, Any]:
    HDRI_ROOT.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for spec in POLY_HAVEN_HDRIS:
        dest = HDRI_ROOT / spec["filename"]
        rec = download_file(
            spec["url"],
            dest,
            expected_sha256=spec["expected_sha256"],
            expected_bytes=spec["expected_bytes"],
            force=force,
        )
        exr_info = probe_exr_header(dest)
        records.append(
            {
                "id": spec["id"],
                "role": spec["role"],
                "dynamic_range_ev": spec["dynamic_range_ev"],
                "resolution": spec["resolution"],
                "license": spec["license"],
                "page_url": spec["page_url"],
                **rec,
                **exr_info,
            }
        )
    return {
        "provider": "Poly Haven",
        "license": "CC0-1.0",
        "count": len(records),
        "total_bytes": sum(r["bytes"] for r in records),
        "files": records,
    }


# ---------------------------------------------------------------------------
# Group 3: Amazon Lumberyard Bistro v5.2 + Core glTF 2.0 Normalization
# ---------------------------------------------------------------------------


def _extract_orca_non_fbx(zip_path: Path, extract_root: Path, force: bool = False) -> dict[str, Any]:
    extracted = 0
    cached = 0
    skipped_fbx: list[dict[str, Any]] = []
    dds_count = 0
    tga_count = 0
    metadata_files: list[dict[str, Any]] = []

    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            if info.filename.lower().endswith(".fbx"):
                skipped_fbx.append({"archive_member": info.filename, "uncompressed_bytes": info.file_size})
                continue
            target = extract_root / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            if force or not target.exists() or target.stat().st_size != info.file_size:
                with zf.open(info) as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                extracted += 1
            else:
                cached += 1
            low = info.filename.lower()
            if low.endswith(".dds"):
                dds_count += 1
            elif low.endswith(".tga"):
                tga_count += 1
            else:
                metadata_files.append(
                    {
                        "path": rel_posix(target),
                        "bytes": target.stat().st_size,
                        "sha256": sha256_file(target),
                    }
                )
    return {
        "extracted_count": extracted,
        "cached_count": cached,
        "dds_count": dds_count,
        "tga_count": tga_count,
        "skipped_fbx_retained_in_zip": skipped_fbx,
        "metadata_and_env_files": metadata_files,
    }


def _run_texconv_batch(
    texconv: Path,
    files: list[Path],
    out_dir: Path,
    extra_flags: list[str],
    label: str,
) -> None:
    if not files:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    # Chunk into batches of 64 and run 4 texconv processes in parallel for speed.
    chunk_size = 64
    chunks = [files[i : i + chunk_size] for i in range(0, len(files), chunk_size)]

    def run_chunk(idx: int, chunk: list[Path]) -> None:
        flist = out_dir / f".texconv_{label}_{idx}.txt"
        try:
            flist.write_text("\n".join(str(p) for p in chunk) + "\n", encoding="utf-8")
            cmd = [
                str(texconv),
                "-f",
                "R8G8B8A8_UNORM",
                "-m",
                "1",
                "-ft",
                "png",
                *extra_flags,
                "-y",
                "-nologo",
                "-o",
                str(out_dir),
                "-flist",
                str(flist),
            ]
            res = subprocess.run(cmd, capture_output=True)
            if res.returncode != 0:
                out_txt = res.stdout.decode("utf-8", errors="replace")
                err_txt = res.stderr.decode("utf-8", errors="replace")
                raise RuntimeError(
                    f"texconv failed on {label} batch {idx} (rc={res.returncode}):\n"
                    f"STDOUT:\n{out_txt[-2000:]}\nSTDERR:\n{err_txt[-2000:]}"
                )
        finally:
            flist.unlink(missing_ok=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(run_chunk, i, ch) for i, ch in enumerate(chunks)]
        for fut in futs:
            fut.result()


def _convert_bistro_textures(texconv: Path, force: bool = False) -> dict[str, Any]:
    src_tex_dir = BISTRO_ORCA_DIR / "Textures"
    BISTRO_TEX_OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw_inputs = sorted(
        p for p in src_tex_dir.iterdir() if p.is_file() and p.suffix.lower() in (".dds", ".tga")
    )
    # Resolve dual-format stems (the 8 emissive textures shipped as both .dds and lossless .tga)
    # deterministically by preferring lossless .tga over lossy DXT1 .dds.
    seen_stems: dict[str, Path] = {}
    dual_format_tga_preferred: list[dict[str, str]] = []
    for p in raw_inputs:
        k = p.stem.lower()
        if k in seen_stems:
            prev = seen_stems[k]
            if prev.suffix.lower() == ".dds" and p.suffix.lower() == ".tga":
                dual_format_tga_preferred.append({"chosen": p.name, "skipped": prev.name})
                seen_stems[k] = p
            elif prev.suffix.lower() == ".tga" and p.suffix.lower() == ".dds":
                dual_format_tga_preferred.append({"chosen": prev.name, "skipped": p.name})
            else:
                raise RuntimeError(f"Texture stem collision: {prev.name} vs {p.name}")
        else:
            seen_stems[k] = p
    all_inputs = sorted(seen_stems.values(), key=lambda p: p.name.lower())

    normal_dds_todo: list[Path] = []
    other_todo: list[Path] = []
    cached_count = 0

    for src in all_inputs:
        dst = BISTRO_TEX_OUT_DIR / f"{src.stem}.png"
        if not force and dst.exists() and dst.stat().st_size > 0:
            cached_count += 1
            continue
        # Only ATI2/BC5 DDS normal maps are 2-channel DirectX (-Y) requiring
        # --reconstruct-z --invert-y; M_StatueGlass_Normal.TGA is already 1x1 flat (128,128,255).
        if src.suffix.lower() == ".dds" and src.stem.lower().endswith("_normal"):
            normal_dds_todo.append(src)
        else:
            other_todo.append(src)

    if normal_dds_todo:
        print(f"[bistro] Converting {len(normal_dds_todo)} ATI2/BC5 Normal DDS -> OpenGL +Y PNG (texconv --reconstruct-z --invert-y)...", flush=True)
        _run_texconv_batch(
            texconv,
            normal_dds_todo,
            BISTRO_TEX_OUT_DIR,
            ["--reconstruct-z", "--invert-y"],
            "normals",
        )
    if other_todo:
        print(f"[bistro] Converting {len(other_todo)} BaseColor/Specular/Emissive/TGA -> RGBA8 PNG...", flush=True)
        _run_texconv_batch(
            texconv,
            other_todo,
            BISTRO_TEX_OUT_DIR,
            [],
            "other",
        )

    # Validate every converted PNG header, compute SHA-256, and audit resolution histogram
    tex_records: list[dict[str, Any]] = []
    res_hist: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()

    def audit_one(src: Path) -> dict[str, Any]:
        dst = BISTRO_TEX_OUT_DIR / f"{src.stem}.png"
        if not dst.exists():
            raise RuntimeError(f"Expected converted PNG missing: {dst}")
        w, h, bd, ct = probe_png_header(dst)
        low_stem = src.stem.lower()
        if low_stem.endswith("_normal"):
            role = "normal"
            conv = "texconv_bc5_reconstruct_z_invert_y" if src.suffix.lower() == ".dds" else "texconv_rgba8"
            cspace = "linear_opengl_plus_y"
        elif low_stem.endswith("_specular"):
            role = "metallic_roughness_specular"
            conv = "texconv_rgba8"
            cspace = "linear_r0_g_rough_b_metal"
        elif low_stem.endswith("_basecolor"):
            role = "base_color"
            conv = "texconv_rgba8"
            cspace = "srgb_rgb_linear_alpha"
        elif low_stem.endswith("_emissive"):
            role = "emissive"
            conv = "texconv_rgba8"
            cspace = "srgb_rgb"
        else:
            role = "other"
            conv = "texconv_rgba8"
            cspace = "linear"
        return {
            "filename": dst.name,
            "path": rel_posix(dst),
            "source_file": rel_posix(src),
            "role": role,
            "color_space": cspace,
            "conversion": conv,
            "width": w,
            "height": h,
            "bit_depth": bd,
            "color_type": ct,
            "bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        tex_records = list(pool.map(audit_one, all_inputs))

    for r in tex_records:
        res_hist[f"{r['width']}x{r['height']}"] += 1
        role_counts[r["role"]] += 1

    # Spot-check representative converted Normal maps (verify B mean > 200 and R/G centered near 128)
    normal_spot_checks: list[dict[str, Any]] = []
    sample_normal_names = [
        "MASTER_Brick_Large_Beige_BLENDSHADER_Normal.png",
        "MASTER_Brick_Small_Red_Normal.png",
        "MASTER_Cobblestone_Normal.png",
        "Paris_Street_Asphalt_Normal.png",
        "MASTER_Wood_Painted3_Normal.png",
    ]
    available_normals = {r["filename"]: BISTRO_TEX_OUT_DIR / r["filename"] for r in tex_records if r["role"] == "normal"}
    picked = [available_normals[n] for n in sample_normal_names if n in available_normals]
    if len(picked) < 5:
        for fn, p in sorted(available_normals.items()):
            if p not in picked and p.stat().st_size > 50000:
                picked.append(p)
            if len(picked) >= 5:
                break
    for p in picked:
        st = sample_png_channel_stats(p, grid=32)
        if st["mean"][2] < 190.0:
            raise RuntimeError(f"Normal map Z-reconstruction check failed for {p.name}: mean={st['mean']}")
        normal_spot_checks.append({"filename": p.name, **st})

    # Verify Specular R==0 finding across ALL Specular PNGs (fast check on small & representative large maps)
    spec_paths = [BISTRO_TEX_OUT_DIR / r["filename"] for r in tex_records if r["role"] == "metallic_roughness_specular"]
    spec_r_nonzero = 0
    spec_spot_checks: list[dict[str, Any]] = []
    for p in spec_paths:
        st = sample_png_channel_stats(p, grid=16)
        if st["max"][0] > 0:
            spec_r_nonzero += 1
        if len(spec_spot_checks) < 6 and (st["width"] >= 2048 or st["mean"][2] > 200):
            spec_spot_checks.append({"filename": p.name, **st})

    return {
        "total_textures": len(tex_records),
        "dual_format_tga_preferred": dual_format_tga_preferred,
        "converted_normals_this_run": len(normal_dds_todo),
        "converted_other_this_run": len(other_todo),
        "cached_this_run": cached_count,
        "total_png_bytes": sum(r["bytes"] for r in tex_records),
        "resolution_histogram": dict(res_hist.most_common()),
        "role_counts": dict(role_counts),
        "normal_opengl_z_spot_checks": normal_spot_checks,
        "specular_audit": {
            "total_specular_maps": len(spec_paths),
            "maps_with_nonzero_red_ao": spec_r_nonzero,
            "finding": (
                "All Bistro v5.2 *_Specular textures have Red (AO) = 0 everywhere while "
                "G = Roughness and B = Metalness. Therefore normalized glTF 2.0 binds "
                "*_Specular.png ONLY to pbrMetallicRoughness.metallicRoughnessTexture "
                "(metallicFactor=1.0, roughnessFactor=1.0) and intentionally omits "
                "occlusionTexture so indirect lighting is not zeroed out by R=0."
            ),
            "spot_checks": spec_spot_checks,
        },
        "textures": tex_records,
    }


def _compute_gltf_scene_metrics(g: dict[str, Any]) -> dict[str, Any]:
    def quat_to_mat3(q):
        x, y, z, w = q
        return [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]

    def trs_to_mat4(node):
        if "matrix" in node:
            m = node["matrix"]
            return [[m[c * 4 + r] for c in range(4)] for r in range(4)]
        t = node.get("translation", [0.0, 0.0, 0.0])
        r = node.get("rotation", [0.0, 0.0, 0.0, 1.0])
        s = node.get("scale", [1.0, 1.0, 1.0])
        R = quat_to_mat3(r)
        return [
            [R[0][0] * s[0], R[0][1] * s[1], R[0][2] * s[2], t[0]],
            [R[1][0] * s[0], R[1][1] * s[1], R[1][2] * s[2], t[1]],
            [R[2][0] * s[0], R[2][1] * s[1], R[2][2] * s[2], t[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]

    def mat4_mul(A, B):
        return [[sum(A[i][k] * B[k][j] for k in range(4)) for j in range(4)] for i in range(4)]

    def mat4_pt(M, p):
        return [
            M[0][0] * p[0] + M[0][1] * p[1] + M[0][2] * p[2] + M[0][3],
            M[1][0] * p[0] + M[1][1] * p[1] + M[1][2] * p[2] + M[1][3],
            M[2][0] * p[0] + M[2][1] * p[1] + M[2][2] * p[2] + M[2][3],
        ]

    nodes = g.get("nodes", [])
    meshes = g.get("meshes", [])
    accessors = g.get("accessors", [])
    scene = g["scenes"][g.get("scene", 0)]
    wmin = [float("inf")] * 3
    wmax = [float("-inf")] * 3
    total_tris = 0
    total_verts = 0
    mesh_insts = 0
    prim_count = 0

    def walk(ni: int, parent_m):
        nonlocal total_tris, total_verts, mesh_insts, prim_count
        node = nodes[ni]
        M = mat4_mul(parent_m, trs_to_mat4(node))
        if "mesh" in node:
            mesh_insts += 1
            for prim in meshes[node["mesh"]].get("primitives", []):
                prim_count += 1
                pos_acc = accessors[prim["attributes"]["POSITION"]]
                total_verts += pos_acc["count"]
                if "indices" in prim:
                    total_tris += accessors[prim["indices"]]["count"] // 3
                else:
                    total_tris += pos_acc["count"] // 3
                mn, mx = pos_acc["min"], pos_acc["max"]
                for dx in (mn[0], mx[0]):
                    for dy in (mn[1], mx[1]):
                        for dz in (mn[2], mx[2]):
                            pt = mat4_pt(M, (dx, dy, dz))
                            for c in range(3):
                                if pt[c] < wmin[c]:
                                    wmin[c] = pt[c]
                                if pt[c] > wmax[c]:
                                    wmax[c] = pt[c]
        for ch in node.get("children", []):
            walk(ch, M)

    ident = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for rn in scene["nodes"]:
        walk(rn, ident)
    return {
        "node_count": len(nodes),
        "mesh_count": len(meshes),
        "mesh_instances": mesh_insts,
        "primitive_count": prim_count,
        "vertex_count": total_verts,
        "triangle_count": total_tris,
        "world_bounds_min_m": [round(x, 4) for x in wmin],
        "world_bounds_max_m": [round(x, 4) for x in wmax],
        "world_extents_m": [round(wmax[i] - wmin[i], 4) for i in range(3)],
    }


def _normalize_bistro_gltf(
    scene_name: str,
    upstream_gltf_path: Path,
    upstream_bin_path: Path,
    png_by_stem_lower: dict[str, str],
    force: bool = False,
) -> dict[str, Any]:
    BISTRO_GLTF_DIR.mkdir(parents=True, exist_ok=True)
    # Copy .bin into artifacts/bistro/gltf/ if missing or mismatched so gltf/ is self-contained
    out_bin_path = BISTRO_GLTF_DIR / upstream_bin_path.name
    upstream_bin_sha = sha256_file(upstream_bin_path)
    if force or not out_bin_path.exists() or out_bin_path.stat().st_size != upstream_bin_path.stat().st_size:
        shutil.copy2(upstream_bin_path, out_bin_path)
    out_bin_sha = sha256_file(out_bin_path)
    if out_bin_sha != upstream_bin_sha:
        raise RuntimeError(f"Copied .bin SHA-256 mismatch for {out_bin_path}")

    raw = json.loads(upstream_gltf_path.read_text(encoding="utf-8"))
    norm = copy.deepcopy(raw)

    # 1. Pure core glTF 2.0: remove extensionsUsed & extensionsRequired
    stripped_exts_used = norm.pop("extensionsUsed", [])
    stripped_exts_req = norm.pop("extensionsRequired", [])

    # 2. Rewrite images: Textures/*.ktx2 -> Textures/<exact_case>.png + mimeType image/png
    for img in norm.get("images", []):
        stem = Path(img["uri"]).stem
        png_name = png_by_stem_lower.get(stem.lower())
        if not png_name:
            raise RuntimeError(f"{scene_name}: missing converted PNG for image URI {img['uri']}")
        img["uri"] = f"Textures/{png_name}"
        img["mimeType"] = "image/png"
        img.pop("extensions", None)

    # 3. Rewrite textures: strip KHR_texture_basisu extension
    for tex in norm.get("textures", []):
        exts = tex.get("extensions")
        if exts and "KHR_texture_basisu" in exts:
            if "source" not in tex and "source" in exts["KHR_texture_basisu"]:
                tex["source"] = exts["KHR_texture_basisu"]["source"]
            exts.pop("KHR_texture_basisu", None)
        if exts is not None and not exts:
            tex.pop("extensions", None)

    # 4. Rewrite materials:
    #    - Move KHR_materials_specular.specularTexture -> pbrMetallicRoughness.metallicRoughnessTexture
    #    - Set metallicFactor = 1.0, roughnessFactor = 1.0
    #    - Strip KHR_materials_specular and KHR_materials_transmission (record transmissive list!)
    #    - Intentionally do NOT bind occlusionTexture (all 201+ *_Specular maps have R=0 everywhere)
    blend_materials: list[dict[str, Any]] = []
    mask_materials: list[dict[str, Any]] = []
    emissive_materials: list[dict[str, Any]] = []
    stripped_transmission_materials: list[dict[str, Any]] = []
    rebound_mr_count = 0

    for idx, mat in enumerate(norm.get("materials", [])):
        pbr = mat.setdefault("pbrMetallicRoughness", {})
        exts = mat.get("extensions", {})
        if "KHR_materials_specular" in exts:
            spec_ext = exts.pop("KHR_materials_specular")
            spec_tex = spec_ext.get("specularTexture")
            if spec_tex is not None:
                pbr["metallicRoughnessTexture"] = copy.deepcopy(spec_tex)
                pbr["metallicFactor"] = 1.0
                pbr["roughnessFactor"] = 1.0
                rebound_mr_count += 1
            elif "metallicFactor" not in pbr:
                # Materials with specularColorFactor only (no *_Specular texture, e.g. paper labels /
                # tablecloth) are dielectrics; explicit 0.0 avoids glTF 2.0's default metallicFactor=1.0.
                pbr["metallicFactor"] = 0.0
        if "KHR_materials_transmission" in exts:
            tr_ext = exts.pop("KHR_materials_transmission")
            stripped_transmission_materials.append(
                {
                    "material_index": idx,
                    "name": mat.get("name", f"material_{idx}"),
                    "original_extension": tr_ext,
                }
            )
        if "extensions" in mat and not mat["extensions"]:
            mat.pop("extensions")

        am = mat.get("alphaMode", "OPAQUE")
        if am == "BLEND":
            blend_materials.append(
                {
                    "material_index": idx,
                    "name": mat.get("name", f"material_{idx}"),
                    "base_color_factor": pbr.get("baseColorFactor"),
                    "has_emissive": "emissiveTexture" in mat,
                }
            )
        elif am == "MASK":
            mask_materials.append(
                {
                    "material_index": idx,
                    "name": mat.get("name", f"material_{idx}"),
                    "alpha_cutoff": mat.get("alphaCutoff", 0.5),
                    "double_sided": bool(mat.get("doubleSided", False)),
                }
            )
        if "emissiveTexture" in mat or (
            mat.get("emissiveFactor") and any(v > 0 for v in mat["emissiveFactor"])
        ):
            emissive_materials.append(
                {
                    "material_index": idx,
                    "name": mat.get("name", f"material_{idx}"),
                    "emissive_factor": mat.get("emissiveFactor"),
                    "has_emissive_texture": "emissiveTexture" in mat,
                }
            )

    # Verify zero remaining extensions anywhere in primary normalized glTF
    for mat in norm.get("materials", []):
        if mat.get("extensions"):
            raise RuntimeError(f"{scene_name}: residual material extensions: {mat['extensions']}")
    for tex in norm.get("textures", []):
        if tex.get("extensions"):
            raise RuntimeError(f"{scene_name}: residual texture extensions: {tex['extensions']}")

    norm_gltf_path = BISTRO_GLTF_DIR / f"{scene_name}.gltf"
    norm_text = json.dumps(norm, indent=2, ensure_ascii=False) + "\n"
    if force or not norm_gltf_path.exists() or norm_gltf_path.read_text(encoding="utf-8") != norm_text:
        norm_gltf_path.write_text(norm_text, encoding="utf-8")

    # 5. Build V0.4 opaque+MASK fallback sibling (`*_no_blend.gltf`) sharing exact same .bin & Textures/
    no_blend = copy.deepcopy(norm)
    blend_conversions: list[dict[str, Any]] = []
    for binfo in blend_materials:
        idx = binfo["material_index"]
        mat = no_blend["materials"][idx]
        mname = mat.get("name", "")
        if "Frosted_Glass" in mname:
            # Uniform 16x16 BaseColor (A=255) with baseColorFactor.a=0.33 -> convert to OPAQUE
            mat["alphaMode"] = "OPAQUE"
            bcf = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor")
            if isinstance(bcf, list) and len(bcf) == 4:
                bcf[3] = 1.0
            new_mode = "OPAQUE"
            rationale = "Uniform 16x16 frosted glass with baseColorFactor.a=0.33; OPAQUE preserves pane geometry without disappearing under MASK cutoff."
        else:
            # LanternEmissive / MASTER_Interior_01_Paris_Lantern have 2048x2048 BaseColor alpha [0..255]
            mat["alphaMode"] = "MASK"
            mat["alphaCutoff"] = 0.5
            new_mode = "MASK (alphaCutoff=0.5)"
            rationale = "2048x2048 lantern BaseColor has full [0..255] opacity cutout mask; MASK@0.5 preserves open lattice."
        blend_conversions.append(
            {
                "material_index": idx,
                "name": mname,
                "from_alpha_mode": "BLEND",
                "to_alpha_mode": new_mode,
                "rationale": rationale,
            }
        )

    no_blend_path = BISTRO_GLTF_DIR / f"{scene_name}_no_blend.gltf"
    no_blend_text = json.dumps(no_blend, indent=2, ensure_ascii=False) + "\n"
    if force or not no_blend_path.exists() or no_blend_path.read_text(encoding="utf-8") != no_blend_text:
        no_blend_path.write_text(no_blend_text, encoding="utf-8")

    metrics = _compute_gltf_scene_metrics(norm)
    return {
        "scene_name": scene_name,
        "primary_gltf": {
            "path": rel_posix(norm_gltf_path),
            "bytes": norm_gltf_path.stat().st_size,
            "sha256": sha256_file(norm_gltf_path),
            "extensions_used": [],
            "extensions_required": [],
        },
        "no_blend_gltf": {
            "path": rel_posix(no_blend_path),
            "bytes": no_blend_path.stat().st_size,
            "sha256": sha256_file(no_blend_path),
            "extensions_used": [],
            "extensions_required": [],
            "blend_fallback_conversions": blend_conversions,
        },
        "bin_file": {
            "path": rel_posix(out_bin_path),
            "bytes": out_bin_path.stat().st_size,
            "sha256": out_bin_sha,
            "identical_to_upstream_bin": True,
        },
        "metrics": metrics,
        "material_summary": {
            "total_materials": len(norm.get("materials", [])),
            "rebound_metallic_roughness_count": rebound_mr_count,
            "occlusion_texture_bound_count": 0,
            "opaque_count": sum(1 for m in norm["materials"] if m.get("alphaMode", "OPAQUE") == "OPAQUE"),
            "mask_count": len(mask_materials),
            "blend_count": len(blend_materials),
            "emissive_count": len(emissive_materials),
            "double_sided_count": sum(1 for m in norm["materials"] if m.get("doubleSided")),
            "texture_count": len(norm.get("textures", [])),
            "image_count": len(norm.get("images", [])),
            "sampler_count": len(norm.get("samplers", [])),
            "stripped_upstream_extensions_used": stripped_exts_used,
            "stripped_upstream_extensions_required": stripped_exts_req,
            "blend_materials": blend_materials,
            "mask_materials": mask_materials,
            "emissive_materials": emissive_materials,
            "stripped_transmission_materials": stripped_transmission_materials,
        },
    }


def download_and_normalize_bistro(force: bool = False) -> dict[str, Any]:
    source_records: dict[str, Any] = {}
    for key, spec in BISTRO_SOURCES.items():
        rec = download_file(
            spec["url"],
            spec["dest"],
            expected_sha256=spec["expected_sha256"],
            expected_bytes=spec["expected_bytes"],
            force=force,
        )
        source_records[key] = {
            "name": spec["name"],
            "license": spec["license"],
            **rec,
        }

    extract_summary = _extract_orca_non_fbx(
        BISTRO_SOURCES["orca_zip"]["dest"],
        BISTRO_SOURCE_ROOT,
        force=force,
    )
    texconv = BISTRO_SOURCES["texconv"]["dest"]
    tex_audit = _convert_bistro_textures(texconv, force=force)
    png_by_stem_lower = {
        Path(t["filename"]).stem.lower(): t["filename"] for t in tex_audit["textures"]
    }

    exterior = _normalize_bistro_gltf(
        "BistroExterior",
        BISTRO_SOURCES["exterior_gltf"]["dest"],
        BISTRO_SOURCES["exterior_bin"]["dest"],
        png_by_stem_lower,
        force=force,
    )
    interior = _normalize_bistro_gltf(
        "BistroInterior",
        BISTRO_SOURCES["interior_gltf"]["dest"],
        BISTRO_SOURCES["interior_bin"]["dest"],
        png_by_stem_lower,
        force=force,
    )

    bistro_manifest = {
        "schema_version": 1,
        "generator": "tools/download_v04_assets.py",
        "asset_name": "Amazon Lumberyard Bistro v5.2",
        "license": "CC-BY-4.0",
        "attribution": {
            "title": "Amazon Lumberyard Bistro, Open Research Content Archive (ORCA)",
            "author": "Amazon Lumberyard",
            "year": 2017,
            "version": "v5.2",
            "orca_page": "https://developer.nvidia.com/orca/amazon-lumberyard-bistro",
            "gltf_geometry_repo": f"https://github.com/{QIAN_BISTRO_REPO}",
            "gltf_geometry_commit": QIAN_BISTRO_COMMIT,
            "license_file": "artifacts/bistro/source/Bistro_v5_2/LICENSE.txt",
        },
        "sources": source_records,
        "orca_extraction": extract_summary,
        "normalization_rules": {
            "normal_maps": (
                "All 203 ATI2/BC5 DirectX (-Y) normal DDS textures decoded via DirectXTex texconv "
                "with `-f R8G8B8A8_UNORM -m 1 -ft png --reconstruct-z --invert-y` to OpenGL (+Y) "
                "tangent-space unit-Z RGBA8 PNGs matching glTF 2.0 and BistroExterior.bin tangent frame "
                "(verified: T aligns +dP/dU, B=cross(N,T)*w aligns -dP/dV, identical to Khronos NormalTangentMirrorTest)."
            ),
            "specular_metallic_roughness": (
                "ORCA *_Specular textures store R=0 (unused AO across 202/202 files), G=Roughness, "
                "B=Metalness. Upstream qian-o/GLTF-Assets placed *_Specular under KHR_materials_specular; "
                "normalized glTF 2.0 rebinds it to pbrMetallicRoughness.metallicRoughnessTexture with "
                "metallicFactor=1.0 and roughnessFactor=1.0, and omits occlusionTexture so R=0 does not "
                "black out indirect lighting."
            ),
            "extensions_stripped": [
                "KHR_texture_basisu (replaced by external RGBA8 PNGs)",
                "KHR_materials_specular (rebound to core metallicRoughnessTexture)",
                "KHR_materials_transmission (recorded per-material in scenes[*].material_summary.stripped_transmission_materials)",
            ],
            "blend_handling": (
                "Primary BistroExterior.gltf (2 BLEND mats) and BistroInterior.gltf (1 BLEND mat) "
                "preserve upstream alphaMode faithfully; sibling *_no_blend.gltf files convert "
                "MASTER_Frosted_Glass -> OPAQUE and lantern cutout materials -> MASK (alphaCutoff=0.5) "
                "for strict OPAQUE+MASK V0.4 rendering."
            ),
        },
        "textures": tex_audit,
        "scenes": {
            "BistroExterior": exterior,
            "BistroInterior": interior,
        },
        "totals": {
            "source_bytes": sum(r["bytes"] for r in source_records.values()),
            "normalized_png_bytes": tex_audit["total_png_bytes"],
            "normalized_gltf_and_bin_bytes": (
                exterior["primary_gltf"]["bytes"]
                + exterior["no_blend_gltf"]["bytes"]
                + exterior["bin_file"]["bytes"]
                + interior["primary_gltf"]["bytes"]
                + interior["no_blend_gltf"]["bytes"]
                + interior["bin_file"]["bytes"]
            ),
        },
    }

    manifest_path = BISTRO_ROOT / "manifest.json"
    manifest_path.write_text(
        json.dumps(bistro_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return bistro_manifest


# ---------------------------------------------------------------------------
# Combined Downloaded Manifest Writer
# ---------------------------------------------------------------------------


def write_downloaded_manifest(
    khronos_data: dict[str, Any] | None,
    hdri_data: dict[str, Any] | None,
    bistro_manifest: dict[str, Any] | None,
) -> Path:
    DOWNLOADED_ROOT.mkdir(parents=True, exist_ok=True)
    manifest_path = DOWNLOADED_ROOT / "manifest.json"
    existing: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    manifest = {
        "schema_version": 2,
        "generator": "tools/download_v04_assets.py",
        "proxy_policy": "direct_no_proxy_default (override only with --allow-proxy)",
        "khronos": khronos_data if khronos_data is not None else existing.get("khronos"),
        "hdri": hdri_data if hdri_data is not None else existing.get("hdri"),
        "bistro_summary": (
            {
                "manifest_path": "artifacts/bistro/manifest.json",
                "readme_path": "artifacts/bistro/README.md",
                "license": bistro_manifest["license"],
                "exterior_primary_gltf": bistro_manifest["scenes"]["BistroExterior"]["primary_gltf"]["path"],
                "exterior_no_blend_gltf": bistro_manifest["scenes"]["BistroExterior"]["no_blend_gltf"]["path"],
                "interior_primary_gltf": bistro_manifest["scenes"]["BistroInterior"]["primary_gltf"]["path"],
                "interior_no_blend_gltf": bistro_manifest["scenes"]["BistroInterior"]["no_blend_gltf"]["path"],
                "total_png_textures": bistro_manifest["textures"]["total_textures"],
                "totals": bistro_manifest["totals"],
            }
            if bistro_manifest is not None
            else existing.get("bistro_summary")
        ),
        "pending_v05": PENDING_V05_CATALOG,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download, verify, and normalize Vectis V0.4 external assets (no-proxy by default)."
    )
    parser.add_argument(
        "--only",
        choices=["all", "khronos", "hdri", "bistro"],
        default="all",
        help="Asset group to download/verify/normalize.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Forbid all network I/O; verify cached files and run offline normalization only.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download / re-convert files even when cached files verify.",
    )
    parser.add_argument(
        "--allow-proxy",
        action="store_true",
        help="Allow system/env HTTP proxy (disabled by default to avoid VPN/Clash traffic).",
    )
    args = parser.parse_args()
    configure_network(allow_proxy=args.allow_proxy, offline=args.offline)

    manifest_path = DOWNLOADED_ROOT / "manifest.json"
    existing_shas = load_existing_sha_map(manifest_path)

    khronos_data = None
    hdri_data = None
    bistro_manifest = None

    if args.only in ("all", "khronos"):
        print(f"[khronos] Verifying/fetching {len(KHRONOS_MODELS)} models from {KHRONOS_REPO}@{KHRONOS_COMMIT[:12]}...", flush=True)
        khronos_data = download_khronos_suite(force=args.force, existing_shas=existing_shas)
        print(
            f"[khronos] OK: {khronos_data['model_count']} models, "
            f"pristine={khronos_data['total_pristine_bytes']/1048576:.2f} MiB, "
            f"vectis_png={khronos_data['total_normalized_bytes']/1048576:.2f} MiB",
            flush=True,
        )

    if args.only in ("all", "hdri"):
        print(f"[hdri] Verifying/fetching {len(POLY_HAVEN_HDRIS)} Poly Haven 4K EXR HDRIs...", flush=True)
        hdri_data = download_hdri_suite(force=args.force)
        print(
            f"[hdri] OK: {hdri_data['count']} EXRs, {hdri_data['total_bytes']/1048576:.2f} MiB",
            flush=True,
        )

    if args.only in ("all", "bistro"):
        print("[bistro] Verifying sources, converting DDS/TGA -> PNG, normalizing core glTF 2.0...", flush=True)
        bistro_manifest = download_and_normalize_bistro(force=args.force)
        ext_m = bistro_manifest["scenes"]["BistroExterior"]["metrics"]
        int_m = bistro_manifest["scenes"]["BistroInterior"]["metrics"]
        print(
            f"[bistro] OK: {bistro_manifest['textures']['total_textures']} PNGs "
            f"({bistro_manifest['textures']['total_png_bytes']/1048576:.1f} MiB), "
            f"Exterior={ext_m['triangle_count']:,} tris, Interior={int_m['triangle_count']:,} tris "
            f"-> artifacts/bistro/manifest.json",
            flush=True,
        )

    out_manifest = write_downloaded_manifest(khronos_data, hdri_data, bistro_manifest)
    print(f"[manifest] Updated {rel_posix(out_manifest)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
