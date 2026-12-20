"""Check core_city F9 captures and a preset-4 --lod-walk. Python stdlib only.

The first result is measured after GPU culling. The second is a geometric
cross-check before occlusion, never inferred from changing histogram totals.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import struct


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dimensions(path):
    with path.open("rb") as source:
        header = source.read(24)
    require(header[:8] == b"\x89PNG\r\n\x1a\n", f"{path}: expected PNG")
    return struct.unpack_from(">II", header, 16)


def compare(zero, auto):
    result = {}
    for view in ("sky", "street", "palm", "center", "map"):
        dirs = [p / view for p in (zero, auto)]
        a, b = [load(d / "telemetry.json") for d in dirs]
        require(all(dimensions(d / "lod.png") == (1920, 1080) for d in dirs), view)
        require(a["position"] == b["position"] and a["instances"] == b["instances"],
                f"{view}: camera or instance count differs")
        for m in (a["mesh"], b["mesh"]):
            require(m["streaming"] and not m["missing_pages"] and not m["fallback_groups"],
                    f"{view}: incomplete geometry or streaming disabled")
        ref, selected = a["mesh"], b["mesh"]
        require(not any(ref["lod_histogram"][1:]), f"{view}: reference not locked")
        coarse = sum(selected["lod_histogram"][1:])
        live = selected["meshlets"] - selected["culled"]
        fixed = live - sum(selected["lod_histogram"])
        require(fixed >= 0 and coarse > 0 and 0 < selected["triangles"] < ref["triangles"],
                f"{view}: invalid cut or no reduction")
        result[view] = dict(original=ref["triangles"], triangles=selected["triangles"],
                            saved_percent=round(100 * (1 - selected["triangles"] / ref["triangles"]), 2),
                            fixed=fixed, coarse=coarse, live=live, pages=selected["requested_pages"])
    return result


def parent_nodes(table, directory, key):
    # A multi-meshlet parent is referenced by its first sibling only.
    first, count = struct.unpack_from("<II", directory, 8 * key)
    table.seek((first - 1) * 4)
    start, = struct.unpack("<I", table.read(4))
    if not start:
        return []
    table.seek(start * 4)
    nodes = list(struct.iter_unpack("<5fII", table.read(count * 28)))
    require(len(nodes) == count, "truncated node table")
    ids = {n[5] for n in nodes if n[5] != 0xffffffff}
    return [(nodes[i], nodes[nodes[i][5]] if nodes[i][5] != 0xffffffff else None) for i in ids]


def rotated_axes(q, scale):
    x, y, z, w = q
    return [(a * scale[j], b * scale[j], c * scale[j]) for j, (a, b, c) in enumerate((
        (1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y)),
        (2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)),
        (2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y))))]


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def crossings(pack, walk):
    trace = load(walk / "lod.json")
    require(len(trace) == 201 and all(t["step"] == i for i, t in enumerate(trace)), "bad walk")
    require(all(a["pose"] == b["pose"] for a, b in zip(trace, reversed(trace))),
            "walk did not retrace the camera path")
    a, b = trace[0]["pose"], trace[100]["pose"]
    origin = [a["position"][axis] for axis in "xyz"]
    require(origin == [235, 240, 330] and a["yaw"] == b["yaw"] and a["pitch"] == b["pitch"],
            "expected core_city --preset 4")
    width, height = dimensions(walk / "lod-000.png")
    error = trace[0]["lod_error"]
    require(error > 0 and all(t["lod_error"] == error for t in trace), "variable or locked error")
    cp, sp = math.cos(a["pitch"]), math.sin(a["pitch"])
    cy, sy = math.cos(a["yaw"]), math.sin(a["yaw"])
    axes = [(cy, 0, -sy), (-sp*sy, cp, -sp*cy), (cp*sy, sp, cp*cy)]
    delta = [b["position"][axis] - p for axis, p in zip("xyz", origin)]
    dx, dy, dz = [dot(axis, delta) for axis in axes]
    ty = math.tan(math.radians(55 / 2))
    tx = ty * width / height
    factor = 0.5 * height / (ty * error)
    instances = defaultdict(list)
    for row in struct.iter_unpack("<3fI3fI3fI16I4f", (pack / "instances.bin").read_bytes()):
        instances[row[11]].append((row[:3], row[4:7], row[-4:]))
    changes = 0
    affected = 0
    with (pack / "cluster-lod.bin").open("rb") as table:
        directory = table.read(8 * load(pack / "geometry.json")["bindings"])
        for key, copies in instances.items():
            parents = parent_nodes(table, directory, key)
            if not parents:
                continue
            for position, scale, q in copies:
                cols = rotated_axes(q, scale)
                rel = [x-y for x, y in zip(position, origin)]
                ox, oy, oz = [dot(axis, rel) for axis in axes]
                vx, vy, vz = [[dot(axis, col) for col in cols] for axis in axes]
                size = max(map(abs, scale))
                before = changes
                for node, parent in parents:
                    z = oz + dot(vz, node)
                    # Same nearest sphere depth and projected error as lodFits.
                    limit = size * node[3] + max(0.25, factor * size * node[4])
                    if not (limit + 1e-4 < z < limit + dz - 1e-4):
                        continue
                    if parent and oz + dot(vz, parent) >= size * parent[3] + max(0.25, factor * size * parent[4]):
                        continue
                    x, y = ox + dot(vx, node), oy + dot(vy, node)
                    if (z < 8192 and z-dz > 0.25 and abs(x) < z*tx and abs(y) < z*ty
                            and abs(x-dx) < (z-dz)*tx and abs(y-dy) < (z-dz)*ty):
                        changes += 1
                affected += int(changes != before)
    require(changes > 0, "no persistent group crossed a refinement threshold")
    return dict(frames=len(trace), first_levels=trace[0]["levels"], last_levels=trace[-1]["levels"],
                predicted_refinements_before_occlusion=changes, affected_instances=affected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "zero", "auto", "walk"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(gpu=compare(args.zero, args.auto), walk=crossings(args.pack, args.walk)), indent=2))
