#!/usr/bin/env python3
"""Compare two core_city --capture directories offline (requires NumPy and Pillow).

    python tools/packed_city/compare_vg.py INDEXED VG --views street map --require-streaming
    python tools/packed_city/compare_vg.py OLD_VG NEW_VG --streaming-baseline

The RGB check uses the maximum channel difference per pixel. Changes of at least
64/255 trigger review over 5% of the frame or half of any sampled 32x32 tile.
Lighting and VT can also trigger review. RGB alone cannot prove full coverage.
Exit 0 for no alerts, 1 for review, 2 for invalid or incomparable inputs.
"""

import argparse
import json
import math
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:
    raise SystemExit("compare_vg requires numpy and Pillow in the active Python environment") from exc


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def views(root):
    return {p.parent.name: p.parent for p in root.glob("*/channels.json")}


def metadata(folder):
    info = read(folder / "channels.json")
    camera = info["camera"]
    # The folder label is not sufficient to establish a matched camera.
    projection = camera["projection"]["perspective"]
    values = [camera["near"], camera["far"], projection["aspect"], projection["vertical_fov_deg"]]
    for field in ("position", "forward", "up"):
        values.extend(camera[field][axis] for axis in "xyz")
    if not all(map(math.isfinite, values)) or info["channels"]["rgb"] != "rgb.png":
        raise ValueError(f"{folder}: invalid camera or missing RGB capture")
    return {key: info[key] for key in ("camera", "width", "height", "exposure", "shading_mode")}


def telemetry(folder):
    data = read(folder / "telemetry.json")
    # Match vectis-cli/bench.rs. Top-level triangles are only frustum candidates
    # when mesh shaders or occlusion are in use.
    mesh = data.get("mesh")
    if mesh is not None:
        path = "stream" if mesh.get("streaming") else "mesh"
        tris = mesh["triangles"]
    else:
        path = "indexed"
        tris = (data.get("occlusion") or data)["triangles"]
    if not data["passes"] or data["gpu_ms"] <= 0 or any(
        not math.isfinite(x) or x < 0
        for x in (tris, data["gpu_ms"], data["dropped"], data["visible"], *data["passes"].values())
    ):
        raise ValueError(f"{folder}: invalid telemetry")
    return path, tris, data


def rgb(folder, size):
    with Image.open(folder / "rgb.png") as image:
        if image.size != size:
            raise ValueError(f"{folder}: PNG size {image.size} differs from metadata {size}")
        return np.asarray(image.convert("RGB"), dtype=np.int16)


def screen(a, b):
    diff = np.abs(a - b)
    worst = diff.max(axis=2)
    # Count high-contrast changes in overlapping 32x32 windows, stride 16.
    # Pad the edges with unchanged pixels so tiny border slivers cannot dominate.
    step = 16
    mask = np.pad(worst >= 64, [(0, (-n) % step + step) for n in worst.shape])
    cells = mask.reshape(mask.shape[0] // step, step, -1, step).sum(axis=(1, 3))
    pairs = cells[:-1] + cells[1:]
    windows = pairs[:, :-1] + pairs[:, 1:]
    y, x = np.unravel_index(windows.argmax(), windows.shape)
    peak = windows[y, x] / (2 * step) ** 2
    fraction = float((worst >= 64).mean())
    summary = (
        f"RGB MAE {diff.mean():.3f}/255  p99 {np.percentile(worst, 99):.0f}  "
        f">=64 {fraction:.3%}  peak32 {peak:.1%}"
    )
    if peak:
        summary += f" at ({x * step},{y * step})"
    return summary, peak >= 0.5 or fraction >= 0.05


def gpu_passes(a, b, verbose):
    def ms(t):
        return "-" if t is None else f"{t:.3f}"

    names = sorted(a.keys() | b.keys(), key=lambda k: -max(a.get(k, 0), b.get(k, 0)))
    return "  ".join(
        f"{name} {ms(a.get(name))}->{ms(b.get(name))}"
        for name in names
        if verbose or name in ("opaque", "diag_depth", "sun_depth")
        or max(a.get(name, 0), b.get(name, 0)) >= 0.05
    )


def raster_stats(mesh):
    # Older captures predate one or both mutually exclusive rejection counters.
    backs = mesh.get("backfaces", 0)
    tiny = mesh.get("subpixel", 0)
    remaining = mesh["triangles"] - backs - tiny
    if any(type(x) is not int or x < 0 for x in (backs, tiny, remaining)):
        raise ValueError("invalid mesh primitive rejection counts")
    return remaining, backs, tiny


def compare(indexed, candidate, args):
    info = metadata(indexed)
    other = metadata(candidate)
    mismatch = [key for key in info if info[key] != other[key]]
    if mismatch:
        raise ValueError(f"{candidate.name}: mismatched {', '.join(mismatch)}")
    before, n, a = telemetry(indexed)
    after, m, b = telemetry(candidate)
    expected = "stream" if args.streaming_baseline else "mesh" if args.resident_baseline else "indexed"
    if before != expected or n == 0:
        raise ValueError(f"{indexed}: expected a nonempty {expected} baseline")
    if (args.require_streaming or args.streaming_baseline) and after != "stream":
        raise ValueError(f"{candidate}: expected mesh.streaming=true, got {after}")
    size = (info["width"], info["height"])
    summary, risky = screen(rgb(indexed, size), rgb(candidate, size))
    alerts = []
    if risky:
        alerts.append("large RGB change")
    if args.resident_baseline and after == "stream":
        if b["mesh"]["missing_pages"]:
            alerts.append("incomplete mesh cut")
        elif n != m or a["mesh"]["lod_histogram"] != b["mesh"]["lod_histogram"]:
            alerts.append("different cluster selection")
    if args.streaming_baseline:
        # Cache revisions may deliberately change the cut and its histogram.
        if a["mesh"]["missing_pages"] or b["mesh"]["missing_pages"]:
            alerts.append("incomplete mesh cut")
    if not m or b["visible"] < a["visible"]:
        alerts.append(f"check coverage (visible {a['visible']}->{b['visible']})")
    if a["dropped"] or b["dropped"]:
        alerts.append(f"dropped commands {a['dropped']}->{b['dropped']}")
    for folder, label in ((indexed, "baseline"), (candidate, "candidate")):
        if (folder / "vt.json").exists():
            vt = read(folder / "vt.json")
            if vt["missing"] or vt["pending"]:
                alerts.append(f"{label} VT not settled")
    print(
        f"{candidate.name} [{before}->{after}]  tris {n:,}->{m:,} ({(m - n) / n:+.1%})  "
        f"GPU {a['gpu_ms']:.3f}->{b['gpu_ms']:.3f} ms  {summary}"
    )
    print("  ms  " + gpu_passes(a["passes"], b["passes"], args.all_passes))
    if before != "indexed" and after != "indexed":
        old, new = a["mesh"], b["mesh"]
        r0, backs0, tiny0 = raster_stats(old)
        r1, backs1, tiny1 = raster_stats(new)
        delta = f" ({(r1 - r0) / r0:+.1%})" if r0 else ""
        print(
            f"  raster tris {r0:,}->{r1:,}{delta}  backfaces {backs0:,}->{backs1:,}  "
            f"subpixel {tiny0:,}->{tiny1:,}"
        )
        print(f"  meshlets LOD 0/1/2/3/4/5+ {old['lod_histogram']} -> {new['lod_histogram']}")
    if after == "stream":
        mesh = b["mesh"]
        print(
            f"  refinement pages {mesh['requested_pages']} requested, "
            f"{mesh['missing_pages']} missing, {mesh['resident_bytes'] / (1 << 20):.2f} MiB cached"
        )
    if alerts:
        print("  REVIEW  " + ", ".join(alerts))
    return bool(alerts)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("indexed", type=Path, metavar="baseline")
    parser.add_argument("vg", type=Path)
    parser.add_argument("--views", nargs="+", help="preset names, default all common views")
    parser.add_argument("--require-streaming", action="store_true", help="reject fallback and resident-only paths")
    baseline = parser.add_mutually_exclusive_group()
    baseline.add_argument("--resident-baseline", action="store_true", help="compare against --resident-lod and verify the settled cut")
    baseline.add_argument("--streaming-baseline", action="store_true", help="compare two streaming cache versions and report LOD changes")
    parser.add_argument("--all-passes", action="store_true", help="include GPU passes below 0.05 ms")
    args = parser.parse_args()
    try:
        a, b = views(args.indexed), views(args.vg)
        common = a.keys() & b.keys()
        selected = set(args.views) if args.views else common
        if not selected or not selected <= common:
            parser.error(f"missing matching captures, common views: {', '.join(sorted(common)) or 'none'}")
        if not args.views and a.keys() != b.keys():
            print("Unpaired views skipped: " + ", ".join(sorted(a.keys() ^ b.keys())))
        count = sum(compare(a[name], b[name], args) for name in sorted(selected))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(f"{len(selected)} matched cameras, {count} for review. RGB alerts flag risk only.")
    return int(count > 0)


if __name__ == "__main__":
    raise SystemExit(main())
