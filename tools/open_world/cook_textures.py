#!/usr/bin/env python3
"""BC7 virtual texture cooker for the Vectis Unified Open-World Streaming Engine.

Pure Python standard library + DirectXTex texconv.exe (no third-party packages).

Supports all three unified input modes (docs/open_world_streaming.md §2):
  1. Single/merged glTF (e.g. UE5 CitySample_BigCity_glTF):
       python cook_textures.py [--mode gltf] <input.gltf> <output_dir> [options]
  2. Multi-tile world_tiles.json (e.g. GTA6 250-tile fullmap):
       python cook_textures.py --mode tiles <world_tiles.json> <output_dir> [options]
  3. Cooker manifest texture_inputs.json ([index, source_abs_path, srgb]):
       python cook_textures.py --from-manifest <texture_inputs.json> <output_dir> [options]

Supports zero-copy NTFS hardlink cache reuse (regular files, REPARSE_POINT == 0):
  --reuse-dds-dir <dir>   Reuse validated DX10 BC7 DDS by stem in {srgb,linear}/ (offset=148)
  --reuse-bc7-dir <dir>   Reuse validated raw BC7 files:
                            - v1-<sha256>.bc7 matched by source image SHA-256 (offset=0)
                            - legacy %05d.bc7 matched via sibling textures.json + source glTF
                              with verified identical source image bytes (offset=0)

Every output texture is strictly validated against Vectis's DX12 VT contract
(crates/vectis-rhi-dx12/src/city/vt_source.rs + mips.rs):
  - Power-of-two dimensions in [4, 16384] (any <4 or non-POT resized cleanly, e.g. 1x1 -> 4x4)
  - Full mip chain down to 1x1, exact byte length == offset + mip_bytes(w, h)
  - For .dds (offset=148): 148-byte DX10 header, DXGI_FORMAT_BC7_UNORM_SRGB (99) for srgb=1
    with --ignore-srgb -srgbi (no double-gamma) and DXGI_FORMAT_BC7_UNORM (98) for srgb=0
    with --ignore-srgb (no gamma shift)
  - For .bc7 (offset=0): raw full-mip BC7 payload with exact mip_bytes(w, h) length
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlsplit


DDS_HEADER_BYTES = 148
DXGI_FORMAT_BC7_UNORM = 98
DXGI_FORMAT_BC7_UNORM_SRGB = 99
MAX_TEXTURES = 200_000
DEFAULT_TEXCONV = Path(__file__).resolve().parents[2] / "artifacts" / "bistro" / "tools" / "texconv.exe"

# Windows file attribute for reparse points (matches vt_source.rs)
FILE_ATTRIBUTE_REPARSE_POINT = 0x400


@dataclass(frozen=True)
class TextureJob:
    index: int            # Global compacted texture ID 0..K-1
    file_id: int          # ID used in output filename t{file_id:05d}.{dds|bc7}
    srgb: int             # 1 = BC7_UNORM_SRGB, 0 = BC7_UNORM
    src_path: Path        # Resolved source image path (.jpg / .png / etc.)
    rel_dds_path: str     # "bc7/srgb/t00000.dds" or "bc7/linear/t00000.dds"
    rel_bc7_path: str     # "bc7/srgb/t00000.bc7" or "bc7/linear/t00000.bc7"
    src_w: int
    src_h: int
    dst_w: int
    dst_h: int

    @property
    def needs_resize(self) -> bool:
        return (self.src_w, self.src_h) != (self.dst_w, self.dst_h)

    @property
    def payload_bytes(self) -> int:
        return mip_bytes(self.dst_w, self.dst_h)


def mip_bytes(w: int, h: int) -> int:
    if w < 4 or h < 4 or w > 16384 or h > 16384 or (w & (w - 1)) != 0 or (h & (h - 1)) != 0:
        raise ValueError(f"unsupported virtual texture dimensions {w}x{h}")
    return sum(
        max(1, w >> (k + 2)) * max(1, h >> (k + 2)) * 16
        for k in range(max(w, h).bit_length())
    )


def nearest_pow2_clamped(n: int) -> int:
    if n <= 4:
        return 4
    if n >= 16384:
        return 16384
    if (n & (n - 1)) == 0:
        return n
    low = 1 << (n.bit_length() - 1)
    high = low << 1
    return high if (high - n) <= (n - low) else low


def read_image_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from PNG, JPEG, BMP, TGA, or DDS without third-party libs."""
    with path.open("rb") as f:
        head = f.read(32)
        if len(head) < 18:
            raise ValueError(f"file too small to read image header: {path}")

        # PNG
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            if len(head) < 24 or head[12:16] != b"IHDR":
                raise ValueError(f"invalid PNG IHDR: {path}")
            w, h = struct.unpack(">II", head[16:24])
            if w <= 0 or h <= 0:
                raise ValueError(f"invalid PNG dimensions {w}x{h}: {path}")
            return w, h

        # JPEG
        if head[:2] == b"\xff\xd8":
            f.seek(2)
            while True:
                b = f.read(1)
                if not b:
                    break
                while b != b"\xff":
                    b = f.read(1)
                    if not b:
                        break
                while b == b"\xff":
                    b = f.read(1)
                    if not b:
                        break
                if not b:
                    break
                marker = b[0]
                if marker in (0xD9, 0xDA):
                    break
                if 0xD0 <= marker <= 0xD7 or marker == 0x01:
                    continue
                seg_len_b = f.read(2)
                if len(seg_len_b) < 2:
                    break
                seg_len = struct.unpack(">H", seg_len_b)[0]
                if seg_len < 2:
                    raise ValueError(f"corrupt JPEG segment length in {path}")
                if marker in (
                    0xC0, 0xC1, 0xC2, 0xC3,
                    0xC5, 0xC6, 0xC7,
                    0xC9, 0xCA, 0xCB,
                    0xCD, 0xCE, 0xCF,
                ):
                    sof = f.read(seg_len - 2)
                    if len(sof) < 5:
                        raise ValueError(f"truncated JPEG SOF in {path}")
                    h, w = struct.unpack(">HH", sof[1:5])
                    if w <= 0 or h <= 0:
                        raise ValueError(f"invalid JPEG dimensions {w}x{h}: {path}")
                    return w, h
                f.seek(seg_len - 2, os.SEEK_CUR)
            raise ValueError(f"no SOF marker found in JPEG: {path}")

        # BMP
        if head[:2] == b"BM" and len(head) >= 26:
            w, h = struct.unpack("<ii", head[18:26])
            w, h = abs(w), abs(h)
            if w > 0 and h > 0:
                return w, h

        # DDS
        if head[:4] == b"DDS " and len(head) >= 20:
            h, w = struct.unpack("<II", head[12:20])
            if w > 0 and h > 0:
                return w, h

        # TGA (fallback by extension)
        if path.suffix.lower() == ".tga":
            w, h = struct.unpack("<HH", head[12:16])
            if w > 0 and h > 0:
                return w, h

    raise ValueError(f"unsupported or unreadable image format: {path}")


def validate_dds(
    path: Path,
    srgb: int,
    expected_w: int | None = None,
    expected_h: int | None = None,
) -> tuple[bool, int, int, int, str]:
    """Validate a DDS file against vectis-rhi-dx12 mips.rs::bc7_header and vt_source.rs."""
    try:
        st = path.lstat()
    except OSError as exc:
        return False, 0, 0, 0, f"missing: {exc}"

    if not stat.S_ISREG(st.st_mode):
        return False, 0, 0, 0, "not a regular file"

    file_attrs = getattr(st, "st_file_attributes", 0)
    if file_attrs & FILE_ATTRIBUTE_REPARSE_POINT:
        return False, 0, 0, 0, "reparse point / symlink rejected by vt_source.rs"

    file_size = st.st_size
    if file_size < DDS_HEADER_BYTES:
        return False, 0, 0, 0, f"truncated header ({file_size} bytes)"

    try:
        with path.open("rb") as f:
            header = f.read(DDS_HEADER_BYTES)
    except OSError as exc:
        return False, 0, 0, 0, f"read failed: {exc}"

    if len(header) != DDS_HEADER_BYTES:
        return False, 0, 0, 0, "short header read"

    words = struct.unpack("<37I", header)
    if header[:4] != b"DDS " or words[1] != 124 or words[19] != 32 or (words[20] & 4) == 0 or header[84:88] != b"DX10":
        return False, 0, 0, 0, "invalid DDS DX10 header"

    if words[6] > 1 or (words[28] & (0x200 | 0x200000)) != 0 or words[33] != 3 or (words[34] & 4) != 0 or words[35] != 1:
        return False, 0, 0, 0, "not a single 2D DDS texture"

    expected_fmt = DXGI_FORMAT_BC7_UNORM_SRGB if srgb else DXGI_FORMAT_BC7_UNORM
    if words[32] != expected_fmt:
        return False, 0, 0, 0, f"DXGI format mismatch: got {words[32]}, expected {expected_fmt}"

    h, w, mips = words[3], words[4], words[7]
    if w < 4 or h < 4 or w > 16384 or h > 16384 or (w & (w - 1)) != 0 or (h & (h - 1)) != 0:
        return False, w, h, 0, f"invalid dimensions {w}x{h}"

    if expected_w is not None and w != expected_w:
        return False, w, h, 0, f"width mismatch: got {w}, expected {expected_w}"
    if expected_h is not None and h != expected_h:
        return False, w, h, 0, f"height mismatch: got {h}, expected {expected_h}"

    expected_mips = max(w, h).bit_length()
    if mips != expected_mips:
        return False, w, h, 0, f"incomplete mip chain: got {mips}, expected {expected_mips}"

    payload = mip_bytes(w, h)
    expected_size = DDS_HEADER_BYTES + payload
    if file_size != expected_size:
        return False, w, h, payload, f"file size mismatch: got {file_size}, expected {expected_size}"

    return True, w, h, payload, ""


def validate_raw_bc7(
    path: Path,
    expected_w: int,
    expected_h: int,
) -> tuple[bool, int, str]:
    """Validate a raw .bc7 file (offset=0) against vt_source.rs."""
    try:
        st = path.lstat()
    except OSError as exc:
        return False, 0, f"missing: {exc}"

    if not stat.S_ISREG(st.st_mode):
        return False, 0, "not a regular file"

    file_attrs = getattr(st, "st_file_attributes", 0)
    if file_attrs & FILE_ATTRIBUTE_REPARSE_POINT:
        return False, 0, "reparse point / symlink rejected by vt_source.rs"

    expected_payload = mip_bytes(expected_w, expected_h)
    if st.st_size != expected_payload:
        return False, st.st_size, f"raw BC7 size mismatch: got {st.st_size}, expected {expected_payload}"

    return True, expected_payload, ""


def _decode_json_array_at_key(
    buf: bytes, key: bytes, start_pos: int = 0, required: bool = True
) -> tuple[list, int]:
    """Find `,"<key>":[` (or `"<key>":[`) in bytes and decode only that JSON array."""
    direct = b',"' + key + b'":['
    if buf.startswith(direct, start_pos):
        found = start_pos
        marker_len = len(direct)
    else:
        markers = (b'],"' + key + b'":[', direct, b'"' + key + b'":[')
        found = -1
        marker_len = 0
        for m in markers:
            idx = buf.find(m, start_pos)
            if idx != -1:
                found = idx
                marker_len = len(m)
                break
        if found == -1 and start_pos > 0:
            return _decode_json_array_at_key(buf, key, 0, required=required)
        if found == -1:
            if not required:
                return [], start_pos
            raise ValueError(f'could not locate top-level JSON array "{key.decode()}"')
    arr_start = found + marker_len - 1  # points to '['

    decoder = json.JSONDecoder()
    remaining = len(buf) - arr_start
    win = min(remaining, 4 * 1024 * 1024)
    while True:
        end_byte = arr_start + win
        if end_byte < len(buf):
            while end_byte > arr_start and (buf[end_byte] & 0xC0) == 0x80:
                end_byte -= 1
        text = buf[arr_start:end_byte].decode("utf-8")
        try:
            obj, consumed_chars = decoder.raw_decode(text)
            if not isinstance(obj, list):
                raise ValueError(f'expected list for "{key.decode()}"')
            consumed_bytes = len(text[:consumed_chars].encode("utf-8"))
            return obj, arr_start + consumed_bytes
        except json.JSONDecodeError:
            if win >= remaining:
                raise
            win = min(remaining, win * 2)


def extract_gltf_texture_sections(gltf_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    """Extract (materials, textures, images) without json.loads() on multi-GB glTFs."""
    file_size = gltf_path.stat().st_size
    if file_size <= 128 * 1024 * 1024:
        buf = gltf_path.read_bytes()
        pos_m = buf.find(b'],"materials":[')
        if pos_m != -1:
            try:
                materials, pos = _decode_json_array_at_key(buf, b"materials", pos_m)
                textures, pos = _decode_json_array_at_key(buf, b"textures", pos)
                images, _ = _decode_json_array_at_key(buf, b"images", pos)
                return materials, textures, images
            except (ValueError, json.JSONDecodeError):
                pass
        data = json.loads(buf.decode("utf-8"))
        return data.get("materials", []), data.get("textures", []), data.get("images", [])

    # Multi-GB glTF (e.g. 2.23 GB Big_City_LVL.gltf): byte-slice tail starting at ],"meshes":[
    with gltf_path.open("rb") as f:
        tail_len = min(file_size, 64 * 1024 * 1024)
        while True:
            f.seek(file_size - tail_len)
            tail = f.read(tail_len)
            pos_meshes = tail.rfind(b'],"meshes":[')
            if pos_meshes != -1:
                section = tail[pos_meshes:]
                try:
                    materials, pos = _decode_json_array_at_key(section, b"materials", 0)
                    textures, pos = _decode_json_array_at_key(section, b"textures", pos)
                    images, _ = _decode_json_array_at_key(section, b"images", pos)
                    return materials, textures, images
                except (ValueError, json.JSONDecodeError):
                    pass
            if tail_len >= file_size:
                raise ValueError(f'failed to locate materials/textures/images sections in {gltf_path}')
            tail_len = min(file_size, tail_len * 2)


def _scan_one_tile_gltf(args: tuple[str, str]) -> set[tuple[str, int]]:
    """Worker function for ProcessPoolExecutor scanning one tile's pbr_gltf."""
    gltf_str, root_str = args
    gltf_path = Path(gltf_str)
    buf = gltf_path.read_bytes()
    pos_m = buf.find(b'],"materials":[')
    if pos_m != -1:
        materials, pos = _decode_json_array_at_key(buf, b"materials", pos_m, required=False)
        textures, pos = _decode_json_array_at_key(buf, b"textures", pos, required=False)
        images, _ = _decode_json_array_at_key(buf, b"images", pos, required=False)
    else:
        data = json.loads(buf.decode("utf-8"))
        materials = data.get("materials", [])
        textures = data.get("textures", [])
        images = data.get("images", [])
    if not materials or not textures or not images:
        return set()

    pairs: set[tuple[str, int]] = set()
    p_dir = str(gltf_path.parent)
    # Cache resolved canonical path per image index inside this tile
    img_canon: dict[int, str] = {}
    for mat in materials:
        pbr = mat.get("pbrMetallicRoughness") or {}
        slots = (
            (pbr.get("baseColorTexture"), 1),
            (pbr.get("metallicRoughnessTexture"), 0),
            (mat.get("normalTexture"), 0),
            (mat.get("occlusionTexture"), 0),
            (mat.get("emissiveTexture"), 1),
        )
        for slot, srgb in slots:
            if slot is None:
                continue
            tex_idx = slot["index"]
            img_idx = textures[tex_idx]["source"]
            canon = img_canon.get(img_idx)
            if canon is None:
                uri = images[img_idx]["uri"]
                parsed = urlsplit(uri)
                if parsed.scheme or parsed.netloc:
                    raise ValueError(f"unsupported non-relative URI in {gltf_path}: {uri}")
                rel_uri = unquote(parsed.path)
                abs_p = os.path.normpath(os.path.join(p_dir, rel_uri))
                canon = os.path.relpath(abs_p, root_str).replace("\\", "/").lower()
                img_canon[img_idx] = canon
            pairs.add((canon, srgb))
    return pairs


def _read_dims_batch(paths: list[Path], workers: int) -> dict[Path, tuple[int, int]]:
    def _one(p: Path) -> tuple[Path, tuple[int, int]]:
        return p, read_image_dimensions(p)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(4, min(16, workers * 2))) as pool:
        return dict(pool.map(_one, paths))


def build_jobs_from_gltf(gltf_path: Path, workers: int) -> list[TextureJob]:
    """Mode A: Single/merged glTF (e.g. Big_City_LVL.gltf)."""
    gltf_path = gltf_path.resolve(strict=True)
    gltf_dir = gltf_path.parent
    materials, textures, images = extract_gltf_texture_sections(gltf_path)

    pairs: set[tuple[int, int]] = set()
    for mat in materials:
        pbr = mat.get("pbrMetallicRoughness") or {}
        slots = (
            (pbr.get("baseColorTexture"), 1),
            (pbr.get("metallicRoughnessTexture"), 0),
            (mat.get("normalTexture"), 0),
            (mat.get("occlusionTexture"), 0),
            (mat.get("emissiveTexture"), 1),
        )
        for slot, srgb in slots:
            if slot is None:
                continue
            tex_idx = slot["index"]
            if type(tex_idx) is not int or not (0 <= tex_idx < len(textures)):
                raise ValueError(f"invalid texture index {tex_idx}")
            img_idx = textures[tex_idx]["source"]
            if type(img_idx) is not int or not (0 <= img_idx < len(images)):
                raise ValueError(f"invalid image source index {img_idx} for texture {tex_idx}")
            pairs.add((img_idx, srgb))

    sorted_pairs = sorted(pairs)
    if not (1 <= len(sorted_pairs) <= MAX_TEXTURES):
        raise ValueError(f"unexpected compacted texture count: {len(sorted_pairs)}")

    img_paths: dict[int, Path] = {}
    for img_idx, _ in sorted_pairs:
        if img_idx in img_paths:
            continue
        uri = images[img_idx].get("uri")
        if not uri:
            raise ValueError(f"image {img_idx} has no external uri")
        parsed = urlsplit(uri)
        if parsed.scheme or parsed.netloc:
            raise ValueError(f"unsupported non-relative URI for image {img_idx}: {uri}")
        rel_uri = Path(unquote(parsed.path))
        img_paths[img_idx] = (gltf_dir / rel_uri).resolve(strict=True)

    dim_map = _read_dims_batch(list(set(img_paths.values())), workers)

    jobs: list[TextureJob] = []
    for compacted_idx, (img_idx, srgb) in enumerate(sorted_pairs):
        src_path = img_paths[img_idx]
        src_w, src_h = dim_map[src_path]
        dst_w = nearest_pow2_clamped(src_w)
        dst_h = nearest_pow2_clamped(src_h)
        space_dir = "srgb" if srgb else "linear"
        jobs.append(
            TextureJob(
                index=compacted_idx,
                file_id=img_idx,
                srgb=srgb,
                src_path=src_path,
                rel_dds_path=f"bc7/{space_dir}/t{img_idx:05d}.dds",
                rel_bc7_path=f"bc7/{space_dir}/t{img_idx:05d}.bc7",
                src_w=src_w,
                src_h=src_h,
                dst_w=dst_w,
                dst_h=dst_h,
            )
        )
    return jobs


def build_jobs_from_tiles(world_tiles_path: Path, workers: int) -> list[TextureJob]:
    """Mode C (--mode tiles): Scan all tiles' pbr_gltf in world_tiles.json."""
    world_tiles_path = world_tiles_path.resolve(strict=True)
    root_dir = world_tiles_path.parent
    root_str = str(root_dir)
    wt = json.loads(world_tiles_path.read_text(encoding="utf-8"))
    tiles = wt["tiles"]
    tile_args = [(str((root_dir / t["pbr_gltf"]).resolve(strict=True)), root_str) for t in tiles]

    all_pairs: set[tuple[str, int]] = set()
    scan_workers = max(1, min(os.cpu_count() or 8, 12, len(tile_args)))
    if len(tile_args) <= 4:
        for arg in tile_args:
            all_pairs.update(_scan_one_tile_gltf(arg))
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=scan_workers) as pool:
            for tile_pairs in pool.map(_scan_one_tile_gltf, tile_args, chunksize=4):
                all_pairs.update(tile_pairs)

    sorted_pairs = sorted(all_pairs)
    if not (1 <= len(sorted_pairs) <= MAX_TEXTURES):
        raise ValueError(f"unexpected compacted tile texture count: {len(sorted_pairs)}")

    # Map canonical_rel_path -> resolved Path (verified exists)
    canon_to_path: dict[str, Path] = {}
    for canon, _ in sorted_pairs:
        if canon not in canon_to_path:
            p = (root_dir / canon).resolve(strict=True)
            canon_to_path[canon] = p

    dim_map = _read_dims_batch(list(canon_to_path.values()), workers)

    jobs: list[TextureJob] = []
    for idx, (canon, srgb) in enumerate(sorted_pairs):
        src_path = canon_to_path[canon]
        src_w, src_h = dim_map[src_path]
        dst_w = nearest_pow2_clamped(src_w)
        dst_h = nearest_pow2_clamped(src_h)
        space_dir = "srgb" if srgb else "linear"
        jobs.append(
            TextureJob(
                index=idx,
                file_id=idx,
                srgb=srgb,
                src_path=src_path,
                rel_dds_path=f"bc7/{space_dir}/t{idx:05d}.dds",
                rel_bc7_path=f"bc7/{space_dir}/t{idx:05d}.bc7",
                src_w=src_w,
                src_h=src_h,
                dst_w=dst_w,
                dst_h=dst_h,
            )
        )
    return jobs


def build_jobs_from_manifest(manifest_path: Path, workers: int) -> list[TextureJob]:
    """Mode B (--from-manifest): Read cooker's texture_inputs.json ([index, source_abs_path, srgb])."""
    manifest_path = manifest_path.resolve(strict=True)
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not (1 <= len(rows) <= MAX_TEXTURES):
        raise ValueError(f"invalid texture_inputs.json count: {len(rows) if isinstance(rows, list) else type(rows)}")

    parsed_rows: list[tuple[int, Path, int]] = []
    unique_paths: set[Path] = set()
    for expected_idx, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError(f"invalid manifest row {expected_idx}: {row!r}")
        idx, src_str, srgb = row
        if type(idx) is not int or idx != expected_idx:
            raise ValueError(f"manifest index mismatch at row {expected_idx}: got {idx!r}")
        if type(srgb) is not int or srgb not in (0, 1):
            raise ValueError(f"invalid srgb flag at row {expected_idx}: {srgb!r}")
        src_path = Path(src_str)
        if not src_path.is_absolute():
            src_path = (manifest_path.parent / src_path).resolve(strict=True)
        else:
            src_path = src_path.resolve(strict=True)
        parsed_rows.append((idx, src_path, srgb))
        unique_paths.add(src_path)

    dim_map = _read_dims_batch(list(unique_paths), workers)

    jobs: list[TextureJob] = []
    for idx, src_path, srgb in parsed_rows:
        src_w, src_h = dim_map[src_path]
        dst_w = nearest_pow2_clamped(src_w)
        dst_h = nearest_pow2_clamped(src_h)
        space_dir = "srgb" if srgb else "linear"
        jobs.append(
            TextureJob(
                index=idx,
                file_id=idx,
                srgb=srgb,
                src_path=src_path,
                rel_dds_path=f"bc7/{space_dir}/t{idx:05d}.dds",
                rel_bc7_path=f"bc7/{space_dir}/t{idx:05d}.bc7",
                src_w=src_w,
                src_h=src_h,
                dst_w=dst_w,
                dst_h=dst_h,
            )
        )
    return jobs


def _hardlink_or_copy(src: Path, dst: Path, tag: str) -> None:
    tmp = dst.parent / f".reuse_{tag}_{os.getpid()}_{threading.get_ident()}.tmp"
    try:
        tmp.unlink(missing_ok=True)
        try:
            # NTFS hardlink is a regular file (REPARSE_POINT == 0) -> passes vt_source.rs!
            os.link(src, tmp)
        except OSError:
            shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    finally:
        tmp.unlink(missing_ok=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 18), b""):
            h.update(chunk)
    return h.hexdigest()


class ReuseCache:
    """Pre-indexed zero-copy BC7 cache supporting DDS (by stem) and raw .bc7 (SHA-256 + legacy index)."""

    def __init__(
        self,
        reuse_dds_dir: Path | None,
        reuse_bc7_dir: Path | None,
        reuse_bc7_gltf: Path | None,
        unique_stems: set[str],
    ) -> None:
        self.unique_stems = unique_stems
        # (srgb, stem_lower) -> Path to DDS
        self.dds_by_key: dict[tuple[int, str], Path] = {}
        # sha256_hex_lower -> Path to v1-<sha256>.bc7
        self.bc7_by_sha256: dict[str, Path] = {}
        # (srgb, stem_lower) -> (bc7_path, old_src_png_path, w, h, expected_size)
        self.legacy_bc7_by_key: dict[tuple[int, str], tuple[Path, Path, int, int, int]] = {}

        if reuse_dds_dir is not None:
            for space_name, srgb_val in (("srgb", 1), ("linear", 0)):
                for cand_dir in (reuse_dds_dir / space_name, reuse_dds_dir / "bc7" / space_name):
                    if not cand_dir.is_dir():
                        continue
                    with os.scandir(cand_dir) as it:
                        for entry in it:
                            if entry.is_file(follow_symlinks=False) and entry.name.lower().endswith(".dds"):
                                stem = Path(entry.name).stem.lower()
                                self.dds_by_key.setdefault((srgb_val, stem), Path(entry.path))

        if reuse_bc7_dir is not None:
            has_legacy_indexed = False
            with os.scandir(reuse_bc7_dir) as it:
                for entry in it:
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    lname = entry.name.lower()
                    if lname.startswith("v1-") and lname.endswith(".bc7") and len(lname) == 3 + 64 + 4:
                        self.bc7_by_sha256[lname[3:-4]] = Path(entry.path)
                    elif lname.endswith(".bc7") and lname[:-4].isdigit():
                        has_legacy_indexed = True

            if has_legacy_indexed:
                self._load_legacy_indexed_bc7(reuse_bc7_dir, reuse_bc7_gltf)

    def _load_legacy_indexed_bc7(self, reuse_bc7_dir: Path, gltf_hint: Path | None) -> None:
        sibling_json = reuse_bc7_dir.parent / "textures.json"
        if not sibling_json.is_file():
            return
        gltf_path = gltf_hint
        if gltf_path is None:
            # Auto-detect sibling vice_city_core.gltf if it lives in the standard lionfish workspace
            cand = Path(r"C:\Users\wangx\orca\workspaces\Vectis\lionfish\out\gta6_city_gltf\vice_city_core.gltf")
            if cand.is_file():
                gltf_path = cand
        if gltf_path is None or not gltf_path.is_file():
            return

        rows = json.loads(sibling_json.read_text(encoding="utf-8"))
        _, textures, images = extract_gltf_texture_sections(gltf_path)
        if len(rows) != len(textures):
            return

        # Strict sanity verification: every DDS row in sibling textures.json must match glTF stem
        gltf_dir = gltf_path.parent
        for row in rows:
            idx, path_str, w, h, off, sz, sr = row
            uri = images[textures[idx]["source"]]["uri"]
            stem = Path(unquote(urlsplit(uri).path)).stem.lower()
            if off == DDS_HEADER_BYTES:
                if Path(path_str).stem.lower() != stem:
                    return

        for row in rows:
            idx, path_str, w, h, off, sz, sr = row
            if off != 0:
                continue
            bc7_p = reuse_bc7_dir / Path(path_str).name
            if not bc7_p.is_file():
                continue
            uri = images[textures[idx]["source"]]["uri"]
            old_src = (gltf_dir / unquote(urlsplit(uri).path)).resolve()
            if not old_src.is_file():
                continue
            stem = old_src.stem.lower()
            self.legacy_bc7_by_key[(int(sr), stem)] = (bc7_p, old_src, int(w), int(h), int(sz))

    def try_reuse(self, job: TextureJob, out_dir: Path) -> str | None:
        """Attempt zero-copy reuse into out_dir. Returns 'dds', 'bc7_sha', 'bc7_legacy', or None."""
        stem = job.src_path.stem.lower()

        # 1. Try DX10 BC7 DDS cache by unique stem + matching srgb
        if stem in self.unique_stems:
            dds_cand = self.dds_by_key.get((job.srgb, stem))
            if dds_cand is not None:
                ok, _, _, _, _ = validate_dds(dds_cand, job.srgb, job.dst_w, job.dst_h)
                if ok:
                    dst = out_dir / job.rel_dds_path
                    _hardlink_or_copy(dds_cand, dst, f"dds_{job.index}")
                    return "dds"

        # 2. Try raw BC7 cache (only valid when source didn't require resize)
        if not job.needs_resize:
            # 2a. Legacy indexed %05d.bc7 matched by (srgb, stem) + verified identical source PNG bytes
            if stem in self.unique_stems:
                legacy = self.legacy_bc7_by_key.get((job.srgb, stem))
                if legacy is not None:
                    bc7_p, old_src, lw, lh, lsz = legacy
                    if lw == job.dst_w and lh == job.dst_h and lsz == job.payload_bytes:
                        same_content = False
                        try:
                            if os.path.samefile(old_src, job.src_path):
                                same_content = True
                            elif old_src.stat().st_size == job.src_path.stat().st_size:
                                same_content = (_sha256_file(old_src) == _sha256_file(job.src_path))
                        except OSError:
                            same_content = False
                        if same_content:
                            ok, _, _ = validate_raw_bc7(bc7_p, job.dst_w, job.dst_h)
                            if ok:
                                dst = out_dir / job.rel_bc7_path
                                _hardlink_or_copy(bc7_p, dst, f"bc7l_{job.index}")
                                return "bc7_legacy"

            # 2b. Content-addressed v1-<sha256>.bc7
            if self.bc7_by_sha256:
                digest = _sha256_file(job.src_path)
                bc7_cand = self.bc7_by_sha256.get(digest)
                if bc7_cand is not None:
                    ok, _, _ = validate_raw_bc7(bc7_cand, job.dst_w, job.dst_h)
                    if ok:
                        dst = out_dir / job.rel_bc7_path
                        _hardlink_or_copy(bc7_cand, dst, f"bc7s_{job.index}")
                        return "bc7_sha"

        return None


def build_texconv_cmd(
    texconv: Path,
    srgb: int,
    resize: tuple[int, int] | None,
    stage_dir: Path,
    gpu: int | None,
    quality: str,
    img_filter: str | None,
    single_proc: bool,
    input_args: list[str],
) -> list[str]:
    cmd = [str(texconv), "-nologo", "-y", "-dx10", "--ignore-srgb", "-m", "0"]
    if gpu is not None:
        cmd.extend(["-gpu", str(gpu)])
    else:
        cmd.append("-nogpu")
    if quality == "quick":
        cmd.extend(["-bc", "q"])
    if img_filter:
        cmd.extend(["-if", img_filter])
    if single_proc:
        cmd.append("--single-proc")
    if srgb:
        cmd.extend(["-srgbi", "-f", "BC7_UNORM_SRGB"])
    else:
        cmd.extend(["-f", "BC7_UNORM"])
    if resize is not None:
        cmd.extend(["-w", str(resize[0]), "-h", str(resize[1])])
    cmd.extend(["-o", str(stage_dir)])
    cmd.extend(input_args)
    return cmd


def make_batches(jobs: list[TextureJob], batch_size: int) -> list[tuple[int, tuple[int, int] | None, list[TextureJob]]]:
    """Group jobs by (srgb, resize_dims) with collision-free stems per batch (LPT scheduled)."""
    groups: dict[tuple[int, tuple[int, int] | None, int], list[TextureJob]] = {}
    for job in jobs:
        resize = (job.dst_w, job.dst_h) if job.needs_resize else None
        max_dim = max(job.dst_w, job.dst_h)
        tier = 2 if max_dim >= 4096 else (1 if max_dim >= 2048 else 0)
        groups.setdefault((job.srgb, resize, tier), []).append(job)

    batches: list[tuple[int, int, tuple[int, int] | None, list[TextureJob]]] = []
    for (srgb, resize, tier), group_jobs in groups.items():
        group_jobs.sort(key=lambda j: (-(j.dst_w * j.dst_h), j.index))
        limit = 1 if tier == 2 else (8 if tier == 1 else batch_size)
        cur: list[TextureJob] = []
        seen_stems: set[str] = set()
        for job in group_jobs:
            stem_key = job.src_path.stem.lower()
            if len(cur) >= limit or stem_key in seen_stems:
                batches.append((tier, srgb, resize, cur))
                cur = []
                seen_stems = set()
            cur.append(job)
            seen_stems.add(stem_key)
        if cur:
            batches.append((tier, srgb, resize, cur))

    batches.sort(key=lambda b: (-b[0], -len(b[3])))
    return [(srgb, resize, chunk) for _, srgb, resize, chunk in batches]


def run_single_job_fallback(
    texconv: Path,
    job: TextureJob,
    out_dir: Path,
    stage_root: Path,
    gpu: int | None,
    quality: str,
    img_filter: str | None,
    single_proc: bool,
) -> None:
    """Encode a single texture into its own staging directory (with CPU fallback if GPU fails)."""
    resize = (job.dst_w, job.dst_h) if job.needs_resize else None
    dst_path = out_dir / job.rel_dds_path
    attempts = [gpu, None] if gpu is not None else [None]
    last_err = ""
    for attempt_gpu in attempts:
        stage_dir = stage_root / f"single_{job.index}_{os.getpid()}_{threading.get_ident()}"
        shutil.rmtree(stage_dir, ignore_errors=True)
        stage_dir.mkdir(parents=True, exist_ok=True)
        try:
            cmd = build_texconv_cmd(
                texconv, job.srgb, resize, stage_dir, attempt_gpu, quality,
                img_filter, single_proc, [str(job.src_path)],
            )
            res = subprocess.run(cmd, capture_output=True)
            staged = stage_dir / f"{job.src_path.stem}.dds"
            if res.returncode == 0 and staged.is_file():
                ok, _, _, _, reason = validate_dds(staged, job.srgb, job.dst_w, job.dst_h)
                if ok:
                    os.replace(staged, dst_path)
                    return
                last_err = f"validation failed ({reason})"
            else:
                out_txt = res.stdout.decode("utf-8", errors="replace")[-1000:]
                err_txt = res.stderr.decode("utf-8", errors="replace")[-1000:]
                last_err = f"rc={res.returncode} stdout={out_txt!r} stderr={err_txt!r}"
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)
    raise RuntimeError(
        f"failed to encode texture idx={job.index} file_id={job.file_id} src={job.src_path}: {last_err}"
    )


def run_batch(
    batch_id: int,
    texconv: Path,
    srgb: int,
    resize: tuple[int, int] | None,
    chunk: list[TextureJob],
    out_dir: Path,
    stage_root: Path,
    gpu: int | None,
    quality: str,
    img_filter: str | None,
    single_proc: bool,
) -> int:
    stage_dir = stage_root / f"b_{batch_id:05d}"
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True, exist_ok=True)
    flist = stage_dir / "_flist.txt"
    try:
        flist.write_text("\n".join(str(j.src_path) for j in chunk) + "\n", encoding="utf-8")
        cmd = build_texconv_cmd(
            texconv, srgb, resize, stage_dir, gpu, quality,
            img_filter, single_proc, ["-flist", str(flist)],
        )
        res = subprocess.run(cmd, capture_output=True)
        failed_jobs: list[TextureJob] = []
        if res.returncode != 0:
            failed_jobs = list(chunk)
        else:
            for job in chunk:
                staged = stage_dir / f"{job.src_path.stem}.dds"
                ok, _, _, _, _ = validate_dds(staged, job.srgb, job.dst_w, job.dst_h)
                if ok:
                    os.replace(staged, out_dir / job.rel_dds_path)
                else:
                    failed_jobs.append(job)
    finally:
        shutil.rmtree(stage_dir, ignore_errors=True)

    for job in failed_jobs:
        run_single_job_fallback(
            texconv, job, out_dir, stage_root, gpu, quality, img_filter, single_proc
        )

    return len(chunk)


def atomic_write_json(path: Path, payload: object) -> None:
    tmp = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=".textures_", suffix=".tmp", delete=False
    )
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def verify_all_outputs(jobs: list[TextureJob], out_dir: Path, workers: int) -> tuple[list[list], int, int, int]:
    """Strictly verify 100% of output DDS/BC7 files and construct textures.json rows."""
    def check_one(job: TextureJob) -> tuple[list, int, bool]:
        p_dds = out_dir / job.rel_dds_path
        if p_dds.is_file():
            ok, w, h, payload, reason = validate_dds(p_dds, job.srgb, job.dst_w, job.dst_h)
            if not ok:
                raise RuntimeError(
                    f"DDS verification failed for idx={job.index} ({job.rel_dds_path}): {reason}"
                )
            return [job.index, job.rel_dds_path, w, h, DDS_HEADER_BYTES, payload, job.srgb], DDS_HEADER_BYTES + payload, True

        p_bc7 = out_dir / job.rel_bc7_path
        if p_bc7.is_file():
            ok, payload, reason = validate_raw_bc7(p_bc7, job.dst_w, job.dst_h)
            if not ok:
                raise RuntimeError(
                    f"BC7 verification failed for idx={job.index} ({job.rel_bc7_path}): {reason}"
                )
            return [job.index, job.rel_bc7_path, job.dst_w, job.dst_h, 0, payload, job.srgb], payload, False

        raise RuntimeError(
            f"missing cooked output for idx={job.index}: neither {job.rel_dds_path} nor {job.rel_bc7_path} exists"
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(4, min(workers * 2, 16))) as pool:
        results = list(pool.map(check_one, jobs))

    rows = [r[0] for r in results]
    total_bytes = sum(r[1] for r in results)
    dds_count = sum(1 for r in results if r[2])
    bc7_count = len(results) - dds_count
    return rows, total_bytes, dds_count, bc7_count


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cook compacted BC7 virtual textures + textures.json for Vectis Open-World Streaming."
    )
    parser.add_argument(
        "positional",
        nargs="*",
        help="Default/--mode gltf: <input.gltf> <output_dir> | --mode tiles: <world_tiles.json> <output_dir> | --from-manifest: <output_dir>",
    )
    parser.add_argument(
        "--mode",
        choices=("gltf", "tiles", "manifest"),
        default=None,
        help="Input discovery mode: 'gltf' (single/merged glTF), 'tiles' (world_tiles.json), or 'manifest' (texture_inputs.json).",
    )
    parser.add_argument(
        "--from-manifest",
        type=Path,
        default=None,
        help="Path to texture_inputs.json ([index, source_abs_path, srgb]). Implies --mode manifest.",
    )
    parser.add_argument(
        "--reuse-dds-dir",
        type=Path,
        default=None,
        help="Existing BC7 DDS cache directory (e.g. out/vice_preview/hd_bc) to hardlink/copy validated DDS files from.",
    )
    parser.add_argument(
        "--reuse-bc7-dir",
        type=Path,
        default=None,
        help="Existing raw BC7 cache directory (e.g. out/vice_preview/city/bc) for v1-<sha256>.bc7 or legacy indexed .bc7 reuse.",
    )
    parser.add_argument(
        "--reuse-bc7-gltf",
        type=Path,
        default=None,
        help="Optional source glTF mapping legacy indexed %05d.bc7 files inside --reuse-bc7-dir.",
    )
    parser.add_argument(
        "--texconv",
        type=Path,
        default=DEFAULT_TEXCONV,
        help=f"Path to DirectXTex texconv.exe (default: {DEFAULT_TEXCONV}).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent texconv worker processes (default: 8).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=48,
        help="Textures per texconv -flist batch for <=1K textures (default: 48).",
    )
    parser.add_argument(
        "--gpu",
        type=int,
        default=0,
        help="DirectCompute GPU adapter index for texconv -gpu (default: 0). Use -1 for CPU (-nogpu).",
    )
    parser.add_argument(
        "--quality",
        choices=("quick", "normal"),
        default="quick",
        help="BC7 GPU compression mode: 'quick' (-bc q, ~3.5x faster) or 'normal' (default: quick).",
    )
    parser.add_argument(
        "--filter",
        dest="img_filter",
        default="BOX",
        help="texconv mipmap filter (-if), e.g. BOX or FANT (default: BOX; pass '' for texconv default).",
    )
    parser.add_argument(
        "--single-proc",
        action="store_true",
        default=True,
        help="Pass --single-proc to texconv to avoid CPU thread oversubscription across parallel workers (default: True).",
    )
    parser.add_argument(
        "--no-single-proc",
        dest="single_proc",
        action="store_false",
        help="Disable --single-proc on texconv.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip encoding and only verify existing DDS/BC7 files + regenerate textures.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-encode even if a valid DDS/BC7 already exists on disk.",
    )
    args = parser.parse_args(argv)

    if args.from_manifest is not None:
        args.mode = "manifest"
        if len(args.positional) != 1:
            parser.error("With --from-manifest, provide exactly one positional argument: <output_dir>")
        args.input_path = args.from_manifest
        args.output_dir = Path(args.positional[0])
    else:
        if args.mode is None:
            args.mode = "gltf"
        if len(args.positional) != 2:
            parser.error("Provide <input_path> <output_dir>, or use --from-manifest <manifest.json> <output_dir>")
        args.input_path = Path(args.positional[0])
        args.output_dir = Path(args.positional[1])

    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.img_filter == "":
        args.img_filter = None
    return args


def main(argv: list[str] | None = None) -> int:
    t_start = time.perf_counter()
    args = parse_args(argv)

    texconv = args.texconv.resolve()
    if not args.verify_only and not texconv.is_file():
        raise FileNotFoundError(f"texconv.exe not found: {texconv}")

    out_dir = args.output_dir.resolve()
    srgb_dir = out_dir / "bc7" / "srgb"
    linear_dir = out_dir / "bc7" / "linear"
    stage_root = out_dir / "bc7" / ".staging"
    srgb_dir.mkdir(parents=True, exist_ok=True)
    linear_dir.mkdir(parents=True, exist_ok=True)

    # 1. Discover compacted texture list
    t_scan = time.perf_counter()
    if args.mode == "manifest":
        print(f"[tex-baker] Reading manifest: {args.input_path}", flush=True)
        jobs = build_jobs_from_manifest(args.input_path, args.workers)
    elif args.mode == "tiles":
        print(f"[tex-baker] Scanning multi-tile world_tiles.json: {args.input_path}", flush=True)
        jobs = build_jobs_from_tiles(args.input_path, args.workers)
    else:
        print(f"[tex-baker] Scanning glTF texture sections: {args.input_path}", flush=True)
        jobs = build_jobs_from_gltf(args.input_path, args.workers)

    srgb_count = sum(1 for j in jobs if j.srgb == 1)
    linear_count = len(jobs) - srgb_count
    resized_count = sum(1 for j in jobs if j.needs_resize)
    print(
        f"[tex-baker] Discovered {len(jobs)} compacted textures "
        f"(srgb={srgb_count}, linear={linear_count}, resized={resized_count}) "
        f"in {time.perf_counter() - t_scan:.2f}s",
        flush=True,
    )

    # 2. Check existing valid DDS/BC7 outputs (resumable) and optional reuse caches
    skipped = 0
    reused_dds = 0
    reused_bc7_sha = 0
    reused_bc7_legacy = 0
    todo: list[TextureJob] = []

    reuse_dds_dir = args.reuse_dds_dir.resolve() if args.reuse_dds_dir else None
    reuse_bc7_dir = args.reuse_bc7_dir.resolve() if args.reuse_bc7_dir else None
    reuse_bc7_gltf = args.reuse_bc7_gltf.resolve() if args.reuse_bc7_gltf else None
    if reuse_dds_dir is not None and not reuse_dds_dir.is_dir():
        raise FileNotFoundError(f"--reuse-dds-dir is not a directory: {reuse_dds_dir}")
    if reuse_bc7_dir is not None and not reuse_bc7_dir.is_dir():
        raise FileNotFoundError(f"--reuse-bc7-dir is not a directory: {reuse_bc7_dir}")

    if not args.verify_only:
        if args.force:
            todo = list(jobs)
        else:
            t_plan = time.perf_counter()
            stem_to_paths: dict[str, set[Path]] = {}
            for job in jobs:
                stem_to_paths.setdefault(job.src_path.stem.lower(), set()).add(job.src_path)
            unique_stems = {s for s, ps in stem_to_paths.items() if len(ps) == 1}

            cache = ReuseCache(reuse_dds_dir, reuse_bc7_dir, reuse_bc7_gltf, unique_stems)
            if reuse_dds_dir or reuse_bc7_dir:
                print(
                    f"[tex-baker] Reuse cache indexed: dds={len(cache.dds_by_key)}, "
                    f"bc7_sha256={len(cache.bc7_by_sha256)}, bc7_legacy={len(cache.legacy_bc7_by_key)}",
                    flush=True,
                )

            def check_existing(job: TextureJob) -> tuple[TextureJob, str]:
                p_dds = out_dir / job.rel_dds_path
                if p_dds.is_file():
                    ok, _, _, _, _ = validate_dds(p_dds, job.srgb, job.dst_w, job.dst_h)
                    if ok:
                        return job, "skip"
                p_bc7 = out_dir / job.rel_bc7_path
                if p_bc7.is_file():
                    ok, _, _ = validate_raw_bc7(p_bc7, job.dst_w, job.dst_h)
                    if ok:
                        return job, "skip"
                reused_kind = cache.try_reuse(job, out_dir)
                if reused_kind is not None:
                    return job, reused_kind
                return job, "encode"

            with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, max(4, args.workers * 2))) as pool:
                for job, action in pool.map(check_existing, jobs):
                    if action == "skip":
                        skipped += 1
                    elif action == "dds":
                        reused_dds += 1
                    elif action == "bc7_sha":
                        reused_bc7_sha += 1
                    elif action == "bc7_legacy":
                        reused_bc7_legacy += 1
                    else:
                        todo.append(job)

            print(
                f"[tex-baker] Plan ({time.perf_counter() - t_plan:.2f}s): "
                f"encode={len(todo)}, skipped_valid={skipped}, "
                f"reused_dds={reused_dds}, reused_bc7_sha={reused_bc7_sha}, reused_bc7_legacy={reused_bc7_legacy} "
                f"(workers={args.workers}, batch={args.batch_size}, gpu={args.gpu}, "
                f"quality={args.quality}, filter={args.img_filter}, single_proc={args.single_proc})",
                flush=True,
            )

        # 3. Encode remaining textures in parallel batches
        if todo:
            gpu = None if args.gpu < 0 else args.gpu
            batches = make_batches(todo, args.batch_size)
            stage_root.mkdir(parents=True, exist_ok=True)
            t_enc = time.perf_counter()
            done = 0
            report_step = 1000 if len(todo) >= 10000 else max(100, min(500, len(todo) // 10 or 1))
            next_report = report_step
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = [
                        pool.submit(
                            run_batch,
                            bid,
                            texconv,
                            srgb,
                            resize,
                            chunk,
                            out_dir,
                            stage_root,
                            gpu,
                            args.quality,
                            args.img_filter,
                            args.single_proc,
                        )
                        for bid, (srgb, resize, chunk) in enumerate(batches)
                    ]
                    for fut in concurrent.futures.as_completed(futs):
                        done += fut.result()
                        if done >= next_report or done == len(todo):
                            dt = time.perf_counter() - t_enc
                            rate = done / max(dt, 1e-6)
                            eta = (len(todo) - done) / max(rate, 1e-6)
                            print(
                                f"[tex-baker] Encoded {done}/{len(todo)} "
                                f"({100.0 * done / len(todo):.1f}%) | "
                                f"{rate:.1f} tex/s | elapsed {dt:.1f}s | ETA {eta:.1f}s",
                                flush=True,
                            )
                            next_report = done + report_step
            finally:
                shutil.rmtree(stage_root, ignore_errors=True)

    # 4. Final 100% strict verification + atomic textures.json write
    t_ver = time.perf_counter()
    rows, total_bytes, dds_count, bc7_count = verify_all_outputs(jobs, out_dir, args.workers)
    textures_json_path = out_dir / "textures.json"
    atomic_write_json(textures_json_path, rows)
    ver_dt = time.perf_counter() - t_ver
    total_dt = time.perf_counter() - t_start
    total_gib = total_bytes / (1024 ** 3)
    reused_total = reused_dds + reused_bc7_sha + reused_bc7_legacy

    print(
        f"[tex-baker] VERIFIED 100% ({len(rows)}/{len(jobs)}: dds={dds_count}, raw_bc7={bc7_count}) "
        f"in {ver_dt:.2f}s -> {textures_json_path}\n"
        f"[tex-baker] SUMMARY: total={len(rows)}, srgb={srgb_count}, linear={linear_count}, "
        f"resized={resized_count}, encoded={len(todo)}, skipped={skipped}, "
        f"reused={reused_total} (dds={reused_dds}, bc7_sha={reused_bc7_sha}, bc7_legacy={reused_bc7_legacy}), "
        f"total_size={total_gib:.3f} GiB ({total_bytes} bytes), elapsed={total_dt:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[tex-baker] Interrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"[tex-baker] ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
