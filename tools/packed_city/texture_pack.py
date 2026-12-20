#!/usr/bin/env python3
"""Build BC7 mip chains for the packed scene's static glTF 2.0 material slots.

External PNGs only. Install Pillow and ispc_texcomp for uncached images.
Optional DDS inputs live in DDS_DIR/{srgb,linear}/<PNG stem>.dds.
"""

import argparse
import hashlib
import json
import struct
import tempfile
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple
from urllib.parse import unquote, urlsplit


DDS_BYTES = 148
MAX_TEXTURES = 200_000


class Texture(NamedTuple):
    """One textures.json row. Relative file names start at the output directory."""

    index: int
    path: str
    width: int
    height: int
    offset: int
    size: int
    srgb: int


@contextmanager
def atomic_output(path):
    """Keep the last complete file on errors, including an interrupted pack."""
    tmp = tempfile.NamedTemporaryFile(dir=path.parent, delete=False, buffering=4 << 20)
    name = Path(tmp.name)
    try:
        with tmp:
            yield tmp
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def mip_bytes(w, h):
    if any(not 4 <= n <= 16384 or n & (n - 1) for n in (w, h)):
        raise ValueError(f"expected power-of-two dimensions in [4, 16384], got {w}x{h}")
    return sum(
        max(1, w >> (k + 2)) * max(1, h >> (k + 2)) * 16
        for k in range(max(w, h).bit_length())
    )


def check_dds(stream, w, h, srgb):
    header = stream.read(DDS_BYTES)
    if len(header) != DDS_BYTES:
        raise ValueError(f"truncated DDS header: {stream.name}")
    words = struct.unpack("<37I", header)
    if not (
        header[:4] == b"DDS " and words[1] == 124
        and words[19] == 32 and words[20] & 4 and header[84:88] == b"DX10"
        and words[3:5] == (h, w) and words[6] <= 1
        and words[7] == max(w, h).bit_length()
        and not words[28] & (0x200 | 0x200000)
        and words[32] == (99 if srgb else 98)
        and words[33] == 3 and not words[34] & 4 and words[35] == 1
    ):
        raise ValueError(f"expected matching 2D BC7 DDS with full mips: {stream.name}")


def texture_jobs(src, output, dds_dir):
    if src.suffix.lower() != ".gltf":
        raise ValueError("expected a .gltf input")
    gltf = json.loads(src.read_bytes())
    unsupported = ("skins", "animations", "extensionsUsed", "extensionsRequired")
    if gltf["asset"]["version"] != "2.0" or any(gltf.get(key) for key in unsupported):
        raise ValueError("expected a static glTF 2.0 scene without extensions")
    textures = gltf["textures"]
    if not 1 <= len(textures) <= MAX_TEXTURES:
        raise ValueError("invalid packed texture count")
    spaces = {}
    for mat in gltf["materials"]:
        for slots in (mat, mat.get("pbrMetallicRoughness", {})):
            for key, slot in slots.items():
                if not key.endswith("Texture"):
                    continue
                if key not in ("baseColorTexture", "emissiveTexture", "metallicRoughnessTexture",
                               "normalTexture", "occlusionTexture"):
                    raise ValueError(f"unsupported texture slot {key}")
                index = slot["index"]
                if type(index) is not int or not 0 <= index < len(textures):
                    raise ValueError(f"invalid {key} index {index}")
                srgb = int(key in ("baseColorTexture", "emissiveTexture"))
                if spaces.setdefault(index, srgb) != srgb:
                    raise ValueError(f"texture {index} is used as both linear and sRGB")

    jobs = []
    matched = {}
    for i, texture in enumerate(textures):
        if i not in spaces:
            raise ValueError(f"texture {i} is not bound to a supported material slot")
        source = texture["source"]
        if type(source) is not int or not 0 <= source < len(gltf["images"]):
            raise ValueError(f"invalid image index for texture {i}")
        uri = urlsplit(gltf["images"][source]["uri"])
        relative = Path(unquote(uri.path))
        if uri.scheme or uri.netloc or uri.query or uri.fragment or relative.anchor:
            raise ValueError(f"expected a relative PNG URI for texture {i}")
        png = (src.parent / relative).resolve(strict=True)
        if not png.is_relative_to(src.parent) or png.suffix.lower() != ".png":
            raise ValueError(f"expected an external PNG within the glTF directory: {png}")
        srgb = spaces[i]
        cached = None
        if dds_dir:
            path = dds_dir / ("srgb" if srgb else "linear") / (png.stem + ".dds")
            if path.is_file():
                if matched.setdefault(path, png) != png:
                    raise ValueError(f"two different PNGs map to {path}")
                cached = path
        jobs.append((i, png, srgb, cached, output))
    return jobs


def compress(png, w, h):
    import ispc_texcomp as bc
    from PIL import Image

    with Image.open(png) as image:
        if image.size != (w, h) or image.format != "PNG" or image.is_animated:
            raise ValueError(f"expected a static PNG: {png}")
        img = image.convert("RGBA")
    profile = "ultrafast" if img.getextrema()[3][0] == 255 else "alpha_ultrafast"
    settings = bc.BC7EncSettings.from_profile(profile)
    raw = bytearray()
    while True:
        x, y = img.size
        # The final levels still occupy a full 4x4 block.
        padded = img if min(x, y) >= 4 else img.resize(
            (max(x, 4), max(y, 4)), Image.Resampling.NEAREST
        )
        rgba = padded.tobytes()
        surface = bc.RGBASurface(rgba, *padded.size)
        raw.extend(bc.compress_blocks_bc7(surface, settings))
        if x == y == 1:
            return raw
        img = img.reduce((2 if x > 1 else 1, 2 if y > 1 else 1))


def encode(job):
    i, png, srgb, cached, output = job
    with png.open("rb") as stream:
        header = stream.read(24)
        if len(header) != 24 or header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise ValueError(f"invalid PNG header: {png}")
        w, h = struct.unpack(">II", header[16:])
        size = mip_bytes(w, h)
        if cached:
            with cached.open("rb") as dds:
                check_dds(dds, w, h, srgb)
            if cached.stat().st_size != size + DDS_BYTES:
                raise ValueError(f"invalid DDS payload length: {cached}")
            return Texture(i, str(cached), w, h, DDS_BYTES, size, srgb)
        # Include the source content so reordering a scene cannot reuse a stale
        # texture with the same index and dimensions.
        stream.seek(0)
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    relative = Path("bc") / f"v1-{digest}.bc7"
    path = output / relative
    if not path.is_file() or path.stat().st_size != size:
        raw = compress(png, w, h)
        if len(raw) != size:
            raise ValueError(f"incorrect BC7 mip length for texture {i}: {png}")
        with atomic_output(path) as stream:
            stream.write(raw)
    return Texture(i, relative.as_posix(), w, h, 0, size, srgb)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_gltf", metavar="INPUT_GLTF", type=Path)
    parser.add_argument("output_dir", metavar="OUTPUT_DIR", type=Path)
    parser.add_argument("--dds-dir", metavar="EXISTING", type=Path,
                        help="Reuse BC7 DDS files from this glTF's srgb and linear cache folders.")
    parser.add_argument("--workers", type=int, default=6, help="Parallel compressors (default 6).")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.dds_dir and not args.dds_dir.is_dir():
        parser.error("--dds-dir must be an existing directory")
    output = args.output_dir.resolve()
    jobs = texture_jobs(args.input_gltf.resolve(), output,
                        args.dds_dir.resolve() if args.dds_dir else None)
    (output / "bc").mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        for row in pool.map(encode, jobs, chunksize=10):
            rows.append(row)
            if len(rows) % 500 == 0:
                print(f"Textures {len(rows)} / {len(jobs)}", flush=True)
    with atomic_output(output / "textures.json") as stream:
        stream.write(json.dumps(rows).encode("utf-8"))
    print(f"Packed {len(rows)} textures, {sum(row.size for row in rows)} BC7 bytes")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        raise SystemExit(f"texture_pack: {error}") from error
