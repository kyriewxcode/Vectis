#!/usr/bin/env python3
"""Select BC7 mip chains within the texture budget and write textures.bin.

Run geometry.py and texture_pack.py on the same glTF first. The budget is
for estimated texture allocations only, excluding geometry and staging.
"""

import argparse
import heapq
import json
import math
import struct
from pathlib import Path
from typing import NamedTuple

if __package__:
    from .texture_pack import DDS_BYTES, MAX_TEXTURES, Texture, atomic_output, check_dds, mip_bytes
else:
    from texture_pack import DDS_BYTES, MAX_TEXTURES, Texture, atomic_output, check_dds, mip_bytes


ALIGNMENT = 64 << 10
MAX_RECORD_BYTES = 1 << 27  # read_city_textures in the DX12 packed scene loader


class Level(NamedTuple):
    width: int
    height: int
    offset: int
    size: int

    @property
    def allocation(self):
        return (self.size + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


def load_inputs(directory):
    rows = json.loads((directory / "textures.json").read_bytes())
    if not 1 <= len(rows) <= MAX_TEXTURES:
        raise ValueError("invalid texture count")
    geometry = directory / "geometry.json"
    if geometry.exists() and json.loads(geometry.read_bytes())["textures"] != len(rows):
        raise ValueError("geometry and texture counts disagree")
    data = (directory / "priority.bin").read_bytes()
    if len(data) != 8 * len(rows):
        raise ValueError("expected one little-endian f64 priority per texture")
    distances = struct.unpack(f"<{len(rows)}d", data)
    if any(not math.isfinite(d) or d < 0 for d in distances):
        raise ValueError("texture priorities must be finite, nonnegative distances")
    textures = []
    for index, row in enumerate(rows):
        entry = Texture(*row)
        if (
            any(type(n) is not int for n in (row[0], *row[2:]))
            or entry.index != index or entry.srgb not in (0, 1)
            or entry.offset not in (0, DDS_BYTES)
            or entry.size != mip_bytes(entry.width, entry.height)
        ):
            raise ValueError(f"invalid texture record {index}")
        textures.append(entry)
    return textures, distances


def mip_options(entry):
    w, h, offset, size = entry.width, entry.height, entry.offset, entry.size
    options = []
    while min(w, h) >= 4:
        options.append(Level(w, h, offset, size))
        # At these power-of-two extents the first BC7 level is exactly w*h bytes.
        length = w * h
        offset += length
        size -= length
        w //= 2
        h //= 2
    return options


def select_levels(textures, distances, budget):
    tiers = [mip_options(entry) for entry in textures]
    choices = []
    heap = []
    used = 0

    def queue_upgrade(i, k):
        if not k:
            return
        level = tiers[i][k - 1]
        if level.size <= MAX_RECORD_BYTES:
            # Match the preview's distance bias and preference for color maps.
            score = max(level.width, level.height) * (distances[i] + 65)
            heapq.heappush(heap, (score / (1.6 if textures[i].srgb else 1), i))

    for i, options in enumerate(tiers):
        # Start each texture at a small resolution within one allocation.
        k = len(options) - 1
        while k and options[k - 1].allocation <= ALIGNMENT and max(options[k - 1][:2]) <= 256:
            k -= 1
        used += options[k].allocation
        choices.append(k)
        queue_upgrade(i, k)
    if used > budget:
        raise ValueError(f"texture budget is {budget} bytes, minimum required is {used}")

    while heap:
        _, i = heapq.heappop(heap)
        k = choices[i]
        extra = tiers[i][k - 1].allocation - tiers[i][k].allocation
        if used + extra <= budget:
            used += extra
            choices[i] = k - 1
            queue_upgrade(i, k - 1)
    return [options[k] for options, k in zip(tiers, choices)], used


def write_pack(directory, textures, levels):
    with atomic_output(directory / "textures.bin") as output:
        for entry, level in zip(textures, levels, strict=True):
            path = directory / entry.path
            if path.stat().st_size != entry.offset + entry.size:
                raise ValueError(f"invalid cached payload size for texture {entry.index}: {path}")
            with path.open("rb") as source:
                if entry.offset == DDS_BYTES:
                    check_dds(source, entry.width, entry.height, entry.srgb)
                source.seek(level.offset)
                data = source.read(level.size)
                if len(data) != level.size:
                    raise ValueError(f"short read for texture {entry.index}: {path}")
            output.write(struct.pack("<4I", level.width, level.height, entry.srgb, level.size))
            output.write(data)
            if (entry.index + 1) % 4000 == 0:
                print(f"Textures {entry.index + 1} / {len(textures)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", metavar="OUTPUT_DIR", type=Path)
    parser.add_argument("--budget-mib", type=int, default=2510,
                        help="Texture allocation budget in MiB (default 2510).")
    args = parser.parse_args()
    if args.budget_mib <= 0:
        parser.error("--budget-mib must be positive")
    textures, distances = load_inputs(args.output_dir)
    levels, used = select_levels(textures, distances, args.budget_mib << 20)
    write_pack(args.output_dir, textures, levels)
    full = sum(level.offset == entry.offset for entry, level in zip(textures, levels))
    print(f"Estimated allocation {used} bytes, {full} / {len(levels)} full resolution")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"resident: {error}") from error
