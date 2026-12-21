"""Audit the actual packed vertex UVs and VT source index without touching the pack."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from texture_pack import DDS_BYTES, atomic_output, check_dds, mip_bytes

NONE = 0xffffffff
# Columns in the per-material area accumulator. Counts include instancing.
FIELDS = ("area_m2", "collapsed_m2", "red_m2", "amber_m2", "stretch_m2", "alternate_m2")


def mapped(pack, name, rows, words):
    path = pack / (name + ".bin")
    if path.stat().st_size != rows * words * 4:
        raise ValueError(f"Wrong size for {path}")
    return np.memmap(path, "<u4", "r", shape=(rows, words))


def textures(index, count):
    records = json.loads(index.read_bytes())
    if len(records) != count:
        raise ValueError("Texture count mismatch")
    sizes = np.zeros((count, 2), dtype=np.float64)
    errors = {}
    for i, (key, file, w, h, offset, length, srgb) in enumerate(records):
        if key != i or srgb not in (0, 1) or w <= 0 or h <= 0:
            raise ValueError(f"Bad texture index record {i}")
        sizes[i] = w, h
        path = index.parent / file
        try:
            if length != mip_bytes(w, h) or path.stat().st_size != offset + length:
                raise ValueError("BC7 mip chain length mismatch")
            if path.suffix.lower() == ".dds" and offset == DDS_BYTES:
                with path.open("rb") as f:
                    check_dds(f, w, h, srgb)
            elif path.suffix.lower() != ".bc7" or offset != 0:
                raise ValueError("Unknown BC7 container")
        except (ValueError, OSError) as err:
            errors[i] = str(err)
    return sizes, errors


def selectors(materials, profile):
    uv = (materials[:, 22] & 3).copy()
    if np.any(uv > 1):
        raise ValueError("Unsupported base color UV set")
    q = materials[:, 22] >> 16
    scales = np.where(q != 0, q.astype(np.float64) / 16.0, 1.0)
    for binding in profile:
        i = binding["material"]
        if not 0 <= i < len(materials) or (materials[i, 12], materials[i, 16]) != (
                binding["base"], binding["normal"]) or binding["base"] == NONE:
            raise ValueError(f"Detail profile does not match material {i}")
        if "uv0_scale" in binding and binding["uv0_scale"] is not None:
            s = float(binding["uv0_scale"])
            if not (0.0625 <= s <= 4095.9375):
                raise ValueError(f"Invalid uv0_scale {s} for material {i}")
            scales[i] = round(s * 16.0) / 16.0
        else:
            if binding["normal"] == NONE:
                raise ValueError(f"Detail profile missing normal for material {i}")
            uv[i] = 1
    return uv, scales


def measure(pos, uv, size, selected):
    """Return world area, current and alternate density, and anisotropy > 8:1."""
    e, f = pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0]
    area2 = np.linalg.norm(np.cross(e, f), axis=1)
    delta = (uv[:, 1:] - uv[:, :1]) * size[:, None, None, :]
    a, b = delta[:, 0], delta[:, 1]
    det = np.abs(a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0])
    row = np.arange(len(pos))
    current = det[row, selected]
    other = det[row, 1 - selected]
    # The squared Frobenius norm divided by the absolute determinant of the
    # world-to-texel Jacobian equals r + 1/r for singular value ratio r >= 1.
    u, v = a[row, selected], b[row, selected]
    def dot(x, y):
        return np.einsum("ij,ij->i", x, y)
    trace = dot(u, u)*dot(f, f) + dot(v, v)*dot(e, e) - 2*dot(u, v)*dot(e, f)
    stretch = (current > 0) & (trace > (8 + 1/8) * current * area2)
    denom = np.maximum(area2, 1e-20)
    return area2 * .5, np.sqrt(current / denom), np.sqrt(other / denom), stretch


def world_point(instance, point):
    # Point already includes the positive instance scale.
    xyz, w = instance[28:31], instance[31]
    return instance[:3] + point + 2*np.cross(xyz, np.cross(xyz, point) + w*point)


def scan(pack, counts, base, sizes, selectors, uv0_scales, excluded=None):
    instances = mapped(pack, "instances", counts["instances"], 32)
    if excluded:
        if excluded["instances"] != counts["instances"]:
            raise ValueError("Exclude instance count mismatch")
        skip = set(excluded["excluded"])
        keep = np.array([int(x) not in skip for x in instances[:, 7]], dtype=bool)
        if len(skip) != int((~keep).sum()):
            raise ValueError("Exclude list contains unknown instance IDs")
        instances = instances[keep]
    bindings = mapped(pack, "bindings", counts["bindings"], 1).ravel()
    verts = mapped(pack, "vertices", counts["vertices"], 8)
    indices = mapped(pack, "indices", counts["triangles"], 3)
    positions = verts.view("<f4")[:, :3]
    coords = verts[:, 5:7].view("<f2").reshape(-1, 2, 2)
    totals = np.zeros((len(base), len(FIELDS)))
    examples, scores = {}, np.full((6, len(base)), -1.)
    if bindings.max() >= len(base):
        raise ValueError("Material binding out of range")
    # Translation and rotation preserve areas. Reuse all identically scaled copies.
    _, first, copies = np.unique(instances[:, [11, 20, 21, 22, 4, 5, 6]], axis=0,
                                 return_index=True, return_counts=True)
    triangles = 0
    for step, (i, mult) in enumerate(zip(first, copies)):
        if step % 1000 == 0:
            print(f"Geometry {step}/{len(first)}", flush=True)
        inst = instances[i]
        transform = inst.view("<f4").astype(float)
        count, start, origin = map(int, inst[20:23])
        if start % 3 or count % 3 or start + count > indices.size:
            raise ValueError(f"Invalid draw {i}")
        triangles += count // 3 * int(mult)
        for k in range(start // 3, (start + count) // 3, 65536):
            tri = indices[k:min(k + 65536, (start + count) // 3)].astype(np.int64) + origin
            slots = verts[tri, 4] >> 20
            if np.any(slots != slots[:, :1]):
                raise ValueError(f"Mixed segment triangle in instance {i}")
            mid = bindings[inst[11] + slots[:, 0]]
            pos = positions[tri] * transform[4:7]
            uv = coords[tri].astype(float)
            uv[:, :, 0, :] *= uv0_scales[mid][:, None, None]
            if not (np.isfinite(pos).all() and np.isfinite(uv).all()):
                raise ValueError(f"Invalid positions or UVs in instance {i}")
            tex = base[mid]
            size = sizes[np.where(tex == NONE, 0, tex)]
            area, density, other, stretched = measure(pos, uv, size, selectors[mid])
            valid = (area > 1e-10) & (tex != NONE)
            zero = valid & (density == 0)
            red = valid & (density > 0) & (density < 32)
            amber = valid & (density >= 32) & (density < 64)
            long = valid & stretched
            candidate = (red | amber) & (other >= 128) & (other >= 4*density)
            for col, mask in enumerate((area > 1e-10, zero, red, amber, long, candidate)):
                np.add.at(totals[:, col], mid[mask], area[mask] * mult)
            # Keep the largest actual triangle for each signal. The final
            # classification depends on totals across ALL meshes and copies.
            kind = np.select([candidate, red, amber, zero, long], [5, 4, 3, 2, 1])
            better = area > scores[kind, mid]
            np.maximum.at(scores, (kind, mid), area)
            for j in np.flatnonzero(better & (area == scores[kind, mid]) & (area > 1e-10)):
                key = int(mid[j]), int(kind[j])
                point = world_point(transform, pos[j].mean(axis=0))
                a, b, c = pos[j]
                normal = world_point(transform, np.cross(b-a, c-a)) - transform[:3]
                normal /= np.linalg.norm(normal)
                if normal[1] < -.75:
                    normal = -normal
                # Slightly oblique view on horizontal faces avoids a vertical look-at.
                if normal[1] > .95:
                    normal[2] += .42
                eye = point + normal * np.clip(np.sqrt(area[j]) * 1.25, 1.5, 6.)
                examples[key] = dict(node=int(inst[7]), xyz=" ".join(f"{x:.2f}" for x in point),
                                     camera=np.r_[eye, point].round(5).tolist(),
                                     density=round(float(density[j]), 2) if valid[j] else None,
                                     alternate=round(float(other[j]), 2) if valid[j] else None)
    if not excluded and triangles != counts["drawn"]:
        raise ValueError("Instanced triangle count mismatch")
    return totals, examples

def report(pack, index, profile, excluded=None):
    counts = json.loads((pack / "geometry.json").read_bytes())
    materials = mapped(pack, "materials", counts["materials"], 24)
    uv, uv0_scales = selectors(materials, profile)
    sizes, errors = textures(index, counts["textures"])
    ids = materials[:, 12:22:2]
    if np.any((ids != NONE) & (ids >= len(sizes))):
        raise ValueError("Out-of-range material texture reference")
    rows = []
    totals, examples = scan(pack, counts, ids[:, 0], sizes, uv, uv0_scales, excluded)
    for i, (base, mr, normal, occ, emissive) in enumerate(ids):
        area, zero, red, amber, stretch, candidate = totals[i]
        bad = [int(t) for t in ids[i] if t in errors]
        if bad:
            status = "文件异常"
        elif not area:
            status = "无有效面积"
        elif base == NONE:
            status = "无底色贴图"
        elif candidate >= 1 and candidate >= .1 * area:
            status = "优先复拍"
        elif red + amber >= 1:
            status = "低密度"
        elif zero >= 1:
            status = "UV 退化"
        elif stretch >= 1:
            status = "拉伸"
        elif red + amber + zero + stretch > 0:
            status = "局部信号"
        else:
            status = "未触发"
        row = dict(material=i, status=status, base=int(base) if base != NONE else None,
                   size="x".join(str(int(x)) for x in sizes[base]) if base != NONE else "",
                   uv=int(uv[i]) if base != NONE else None,
                   normal=int(normal) if normal != NONE else None, bad=" ".join(map(str, bad)))
        row.update(zip(FIELDS, totals[i].round(5).tolist()))
        priority = {"UV 退化": [2], "拉伸": [1]}.get(status, [5, 4, 3, 2, 1, 0])
        empty = dict(node=None, xyz="", camera=None, density=None, alternate=None)
        row.update(next((examples[i, k] for k in priority if (i, k) in examples), empty))
        rows.append(row)
    rows.sort(key=lambda r: (r["status"] == "文件异常", r["status"] == "优先复拍",
                             r["alternate_m2"], r["red_m2"] + r["amber_m2"]), reverse=True)
    return dict(counts=counts, profile=profile, issues=errors,
                summary=Counter(r["status"] for r in rows), materials=rows)


def write_report(data, output):
    output.mkdir(exist_ok=True, parents=True)
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False)
    with atomic_output(output / "audit.json") as f:
        f.write(payload.encode())
    template = Path(__file__).with_name("material_report.html").read_text(encoding="utf-8")
    with atomic_output(output / "index.html") as f:
        f.write(template.replace("__AUDIT__", payload.replace("<", r"\u003c")).encode())
    with (output / "materials.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data["materials"][0]))
        writer.writeheader()
        writer.writerows(data["materials"])
    print(f'Texture errors: {len(data["issues"])}  Materials: {len(data["materials"])}  '
          f'Priority samples: {data["summary"].get("优先复拍", 0)}', flush=True)
    print(output / "index.html")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pack", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--index", type=Path)
    cli.add_argument("--profile", type=Path)
    cli.add_argument("--exclude", type=Path)
    args = cli.parse_args()
    data = report(args.pack, args.index or args.pack / "textures.json",
                  json.loads(args.profile.read_bytes()) if args.profile else [],
                  json.loads(args.exclude.read_bytes()) if args.exclude else None)
    write_report(data, args.output)


if __name__ == "__main__":
    main()
