"""Validate and compare two core_city dense LOD caches. Python stdlib only.

Run: python -B tools/packed_city/compare_lod.py OLD NEW [--pack CITY]

Counts precede all culling. The original cut contains every leaf, the coarsest
cut contains every root, and their intersection is the fixed geometry. Level
histograms count stored clusters, not simultaneous GPU submissions.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct


ROOT = 0xFFFFFFFF
INSTANCE = struct.Struct("<44xI12xI16xIIiI32x")  # binding, has_far, draws[0]
DIRECTORY = struct.Struct("<II")
WORD = struct.Struct("<I")
NODE = struct.Struct("<5fII")  # center.xyz, radius, error, parent, level
COUNTS = struct.Struct("<12xI12xI")  # vertex/triangle counts in the record AABB


def instances(pack):
    path = pack / "instances.bin" if pack.is_dir() else pack
    copies, draws = Counter(), {}
    for key, far, count, first, base, reserved in INSTANCE.iter_unpack(path.read_bytes()):
        draw = count, first, base, reserved
        if far or base < 0 or not count or count % 3 or draws.setdefault(key, draw) != draw:
            raise ValueError(f"{path}: invalid or conflicting draw at binding {key}")
        copies[key] += 1
    if not draws:
        raise ValueError(f"{path}: no instances")
    return copies, draws


def hierarchy(nodes):
    """Check every edge, including those on branches outside the coarsest cut."""
    child_levels = {}
    for i, (x, y, z, radius, error, parent, level) in enumerate(nodes):
        if not all(map(math.isfinite, (x, y, z, radius, error))) or radius < 0:
            raise ValueError(f"node {i}: invalid sphere or error")
        if error < 0 or (level == 0) != (error == 0):
            raise ValueError(f"node {i}: invalid level/error pair {level}/{error}")
        if parent == ROOT:
            continue
        if parent >= len(nodes):
            raise ValueError(f"node {i}: missing parent {parent}")
        px, py, pz, pr, pe, _, pl = nodes[parent]
        # In a finite table, strictly increasing levels on every edge prove
        # that each chain terminates at a root and cannot contain a cycle.
        if pl <= level or pe <= error:
            raise ValueError(f"node {i} -> {parent}: cycle or non-increasing level/error")
        d = math.dist((x, y, z), (px, py, pz))
        if d + radius > pr + 1e-6 * max(1.0, pr):
            raise ValueError(f"node {i} -> {parent}: child sphere exceeds parent")
        child_levels[parent] = max(level, child_levels.get(parent, 0))

    # The dense format omits group IDs. Only the first cluster of a contiguous
    # replacement group receives child pointers. Siblings share all seven words.
    for i, node in enumerate(nodes):
        if i in child_levels:
            if node[6] != child_levels[i] + 1:
                raise ValueError(f"node {i}: incorrect level for child group")
        elif node[6] and (i == 0 or node != nodes[i - 1]):
            raise ValueError(f"node {i}: internal cluster has no children or representative")


def read_mesh(data, first, count, expected):
    """Return the next mesh's word offset and this mesh's per-level counts."""
    if not 1 <= count <= 65535 * 32 or first != expected + 1:
        raise ValueError("missing or invalid mesh entry")
    start, = WORD.unpack_from(data, 4 * expected)
    cursor = first + count
    if start:
        if start != cursor or 4 * start + count * NODE.size > len(data):
            raise ValueError("invalid node table")
        nodes = list(NODE.iter_unpack(data[4 * start:4 * start + count * NODE.size]))
        hierarchy(nodes)
        cursor += count * NODE.size // 4
    # columns: clusters, triangles, root clusters, root triangles
    levels = defaultdict(lambda: [0, 0, 0, 0])
    offsets = struct.unpack_from(f"<{count}I", data, 4 * first)
    for i, offset in enumerate(offsets):
        if offset != cursor:
            raise ValueError(f"cluster {i}: missing, overlapping or non-dense record")
        nv, nt = COUNTS.unpack_from(data, 4 * offset)
        if not (1 <= nv <= 64 and 1 <= nt <= 64):
            raise ValueError(f"cluster {i}: bad vertex/triangle count {nv}/{nt}")
        cursor += 8 + nv + nt
        level = nodes[i][6] if start else 0
        row = levels[level]
        row[0] += 1
        row[1] += nt
        if not start or nodes[i][5] == ROOT:
            row[2] += 1
            row[3] += nt
    if 0 not in levels or (start and levels[0][0] == levels[0][2]):
        raise ValueError("missing leaves or tree has no adaptive leaves")
    return cursor, levels


def scan(data, copies, draws):
    # The first dense mesh starts directly after two words per binding.
    # This works with cache snapshots that do not include bindings.bin.
    first, _ = DIRECTORY.unpack_from(data, 8 * min(draws))
    cursor = first - 1
    if cursor % 2 or cursor < 2 * (max(draws) + 1) or 4 * cursor > len(data):
        raise ValueError("invalid binding directory size")
    slots = cursor // 2
    stats = Counter(meshes=len(draws), instances=sum(copies.values()))
    levels = defaultdict(Counter)
    for key in range(slots):
        first, count = DIRECTORY.unpack_from(data, 8 * key)
        if key not in draws:
            if first or count:
                raise ValueError(f"binding {key}: no instance for mesh")
            continue
        try:
            cursor, rows = read_mesh(data, first, count, cursor)
        except (ValueError, struct.error) as exc:
            raise ValueError(f"binding {key}: {exc}") from exc
        n = copies[key]
        leaves, triangles, fixed, fixed_triangles = rows[0]
        coarse = sum(row[3] for row in rows.values())
        if triangles * 3 != draws[key][0] or not fixed_triangles <= coarse <= triangles:
            raise ValueError(f"binding {key}: cut disagrees with original draw "
                             f"(original={draws[key][0] // 3}, leaves={triangles}, roots={coarse})")
        if fixed < leaves:
            stats["adaptive_meshes"] += 1
            stats["adaptive_instances"] += n
        stats.update(nodes=count, leaves=leaves, triangles=triangles,
                     adaptive_leaves=leaves - fixed, root_triangles=coarse,
                     instanced_leaves=n * leaves, instanced_adaptive=n * (leaves - fixed))
        levels[max(rows)]["instances_at_max_level"] += n
        for level, (clusters, tris, roots, root_tris) in rows.items():
            levels[level].update(clusters=n * clusters, triangles=n * tris,
                                 root_clusters=n * roots, root_triangles=n * root_tris)
    if cursor * 4 != len(data):
        raise ValueError("trailing or truncated cluster payload")
    stats["max_level"] = max(levels)
    return stats, dict(sorted(levels.items()))


def audit(cache, layout):
    meta = json.loads((cache / "cluster-lod.json").read_text(encoding="utf-8"))
    path = cache / "cluster-lod.bin"
    with path.open("rb") as src, mmap.mmap(src.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if len(data) != meta["bytes"] or hashlib.sha256(data).hexdigest() != meta["checksum"]:
            raise ValueError(f"{path}: length or SHA-256 mismatch")
        try:
            stats, levels = scan(data, *layout)
        except (ValueError, struct.error) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    recorded = meta["stats"]
    for field, value in recorded.items():
        if field == "protected_leaves":
            if not 0 <= value <= stats["leaves"] - stats["adaptive_leaves"]:
                raise ValueError(f"{path}: protected leaf count exceeds fixed leaf count")
        elif field in stats or field in ("adaptive_meshes", "adaptive_instances"):
            if value != stats[field]:
                raise ValueError(f"{path}: {field}={stats[field]}, manifest says {value}")

    original = levels[0]["triangles"]
    coarse = sum(row["root_triangles"] for row in levels.values())
    fixed = levels[0]["root_triangles"]
    return dict(meshes=stats["meshes"], instances=stats["instances"],
                max_level=stats["max_level"], adaptive_instances=stats["adaptive_instances"],
                original_clusters=levels[0]["clusters"], original_triangles=original,
                coarsest_clusters=sum(row["root_clusters"] for row in levels.values()),
                coarsest_triangles=coarse, fixed_clusters=levels[0]["root_clusters"],
                fixed_triangles=fixed, coarsest_pct_original=round(100 * coarse / original, 3),
                fixed_pct_original=round(100 * fixed / original, 3),
                levels=levels, checksum=meta["checksum"])


def compare(before, after, pack=None):
    base = instances(pack or before)
    if pack is None and before != after and base != instances(after):
        raise ValueError("instance multiplicities or original draw ranges differ")
    a = audit(before, base)
    b = a if before.resolve() == after.resolve() else audit(after, base)
    if a["original_triangles"] != b["original_triangles"]:
        raise ValueError("original triangle count changed")
    delta = {key: b[key] - a[key] for key in (
        "original_triangles", "coarsest_triangles", "fixed_triangles",
        "coarsest_clusters", "fixed_clusters", "adaptive_instances", "max_level")}
    return dict(before=a, after=b, delta=delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--pack", type=Path, help="shared pack directory or path to instances.bin")
    args = parser.parse_args()
    try:
        print(json.dumps(compare(args.before, args.after, args.pack), indent=2))
    except (OSError, KeyError, TypeError, ValueError, struct.error) as error:
        parser.error(str(error))
