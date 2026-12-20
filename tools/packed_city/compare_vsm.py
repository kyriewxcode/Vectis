#!/usr/bin/env python3
"""Compare core_city CSM/VSM RGB captures and optional warm GPU and walk traces.

    python -B tools/packed_city/compare_vsm.py CSM VSM --profile profile.stdout --walk WALK

Print JSON. Exit 0 for no alerts, 1 for regression review, 2 for invalid inputs.
Pixel checks flag large changes for review. Identical RGB is acceptable. RGB
alone cannot prove that all shadow casters were drawn or all pages are fresh.
"""
import argparse
import json
import math
from pathlib import Path
import sys

# Same local packages as examples/vice_city/audit_materials.cmd.
deps = Path(__file__).resolve().parents[2] / "out" / "ue_city" / "deps"
if deps.is_dir():
    sys.path.append(str(deps))
try:
    import numpy as np
    from PIL import Image
except ImportError as exc:
    raise SystemExit("compare_vsm requires NumPy and Pillow") from exc


COUNTERS = ("requested", "updated", "evicted", "resident", "rects", "draws", "triangles")
WORK = ("updated", "rects", "draws", "triangles")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def load(path):
    return json.loads(path.read_bytes())


def stats(data, label):
    v = data.get("vsm")
    require(isinstance(v, dict), f"{label} missing VSM telemetry")
    for k in COUNTERS:
        require(type(v.get(k)) is int and v[k] >= 0, f"{label} invalid vsm.{k}")
    return {k: v[k] for k in COUNTERS}


def check_pages(v, label, alerts):
    if not 0 < v["requested"] <= v["resident"] <= 1024 or v["updated"] > v["requested"]:
        alerts.append(f"{label} incomplete or inactive shadow cache")
    if v["evicted"] > v["updated"] or v["rects"] > v["updated"]:
        alerts.append(f"{label} more evictions or regions than updated pages")
    if bool(v["updated"]) != bool(v["rects"]) or bool(v["draws"]) != bool(v["triangles"]):
        alerts.append(f"{label} inconsistent shadow work counters")
    if not v["updated"] and v["draws"]:
        alerts.append(f"{label} shadow geometry drawn without an update")


def sun_ms(frame, label):
    ms = frame.get("passes", {}).get("sun_depth")
    require(number(ms) and ms >= 0, f"{label} missing or invalid sun_depth timing")
    return ms


def capture(folder):
    info = load(folder / "channels.json")
    camera = info["camera"]
    proj = camera["projection"]["perspective"]
    numbers = [camera["near"], camera["far"], proj["aspect"], proj["vertical_fov_deg"], info["exposure"]]
    for k in ("position", "forward", "up"):
        numbers.extend(camera[k][axis] for axis in "xyz")
    require(all(map(number, numbers)) and info["shading_mode"] == "pbr"
            and info["channels"]["rgb"] == "rgb.png", f"{folder} invalid PBR camera or channel")
    size = info["width"], info["height"]
    require(all(type(n) is int and n > 0 for n in size), f"{folder} invalid resolution")
    with Image.open(folder / "rgb.png") as image:
        require(image.format == "PNG" and image.mode in ("RGB", "RGBA") and image.size == size,
                f"{folder} expected {size} RGB or RGBA PNG")
        if image.mode == "RGBA":
            require(image.getchannel("A").getextrema() == (255, 255), f"{folder} non-opaque RGB capture")
        pixels = np.asarray(image.convert("RGB"), dtype=np.int16)
    t = load(folder / "telemetry.json")
    # Top-level triangles are frustum candidates. Compare the selected geometry too.
    geometry = {key: t[key] for key in ("instances", "visible", "triangles")}
    geometry["selected_triangles"] = (t.get("mesh") or t.get("occlusion") or t)["triangles"]
    require(all(type(n) is int and n > 0 for n in geometry.values()), f"{folder} invalid geometry")
    require(t["dropped"] == 0 and not (t.get("mesh") or {}).get("missing_pages", 0),
            f"{folder} dropped draws or incomplete geometry")
    return (camera, size, info["exposure"]), geometry, pixels, t


def pixels(a, b, label, alerts):
    delta = b - a
    absolute = np.abs(delta)
    worst = absolute.max(axis=2)
    mean_change = delta.mean(axis=2)
    brighter = float((mean_change >= 24).mean())
    darker = float((mean_change <= -24).mean())
    changed = float((worst >= 64).mean())

    # Search overlapping windows with half-window stride, including image edges.
    step = min(32, max(1, min(worst.shape) // 2))
    pad = [(0, (-n) % step + step) for n in worst.shape]
    cells = np.pad(worst >= 96, pad).reshape((worst.shape[0] - 1) // step + 2, step, -1, step)
    cells = cells.sum(axis=(1, 3))
    rows = cells[1:] + cells[:-1]
    tiles = rows[:, 1:] + rows[:, :-1]
    y, x = np.unravel_index(tiles.argmax(), tiles.shape)
    peak = float(tiles[y, x] / (2 * step) ** 2)
    mae = float(absolute.mean())
    if any(not np.any(rgb != rgb[0, 0]) for rgb in (a, b)):
        alerts.append(f"{label} constant frame")
    if mae > 0.25 or changed > 0.001 or peak >= 0.10:
        alerts.append(f"{label} large global or localized RGB difference")
    if max(brighter, darker) > 0.10 and max(brighter, darker) > 8 * min(brighter, darker):
        alerts.append(f"{label} strongly one-sided brightness change, check shadow coverage")
    return dict(mae=mae, p99_max_channel=float(np.percentile(worst, 99)), max=int(worst.max()),
                fraction_ge64=changed, brighter_ge24=brighter, darker_ge24=darker,
                peak_tile_ge96=dict(x=int(x * step), y=int(y * step), side=2 * step, fraction=peak))


def compare(a, b, alerts):
    name = a.name
    camera, before, original, csm = capture(a)
    other, after, candidate, vsm = capture(b)
    require(camera == other, f"{name} camera, resolution or exposure mismatch")
    require(before == after, f"{name} geometry changed {before} -> {after}")
    require(not (csm.get("vsm") or {}).get("requested"), f"{name} reference has VSM enabled")
    v = stats(vsm, name)
    check_pages(v, name, alerts)
    return dict(resolution=camera[1], geometry=before, vsm=v,
                sun_depth_ms=dict(csm=sun_ms(csm, str(a)), vsm=sun_ms(vsm, str(b))),
                rgb_255=pixels(original, candidate, name, alerts))


def profile(path, alerts):
    raw = path.read_bytes()
    text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig")
    rows = []
    for line, content in enumerate(text.splitlines(), 1):
        if not content.strip():
            continue
        row = json.loads(content)
        label = f"profile line {line} {row['preset']}"
        last = row["last"]
        v = stats(last, label)
        check_pages(v, label, alerts)
        if any(v[k] for k in WORK) or row.get("warm_vsm_updates", 0):
            alerts.append(f"{label} warm frame refreshed or drew shadow pages")
        if "entry" in row:
            entry = stats(row["entry"], label)
            check_pages(entry, label, alerts)
            if not rows and entry["updated"] != entry["requested"]:
                alerts.append(f"{label} first camera did not initialize its page table")
        rows.append(dict(preset=row["preset"], frames=row["frames"], vsm=v,
                         sun_depth_ms=sun_ms(last, label), gpu_median_ms=row["gpu_median_ms"]))
    require(rows, f"{path} empty profile")
    return rows


def walk(folder, alerts):
    trace = load(folder / "lod.json")
    require(isinstance(trace, list) and trace, f"{folder} empty or invalid walk")
    pages = []
    for i, frame in enumerate(trace):
        require(frame["step"] == i, f"{folder} missing or out-of-order step {i}")
        v = stats(frame, f"step {i}")
        check_pages(v, f"step {i}", alerts)
        pages.append(v)
    hot = [i for i, v in enumerate(pages) if v["requested"] and not any(v[k] for k in WORK)]
    updates = [i for i, v in enumerate(pages) if v["updated"]]
    partial = [i for i in updates if pages[i]["updated"] < pages[i]["requested"]]
    if not hot:
        alerts.append("walk has no fully cached frame")
    if not any(i > 0 for i in partial):
        alerts.append("walk has no partial page update after step 0")
    totals = {k: sum(v[k] for v in pages) for k in (*WORK, "requested", "evicted")}
    if not totals["triangles"]:
        alerts.append("walk never drew shadow geometry")
    return dict(frames=len(trace), hot_steps=hot, updated_steps=updates,
                partial_reuse_steps=partial, totals=totals,
                reused_pages=totals["requested"] - totals["updated"],
                peak={k: max(v[k] for v in pages) for k in (*WORK, "resident")})


def walk_pair(csm, vsm, alerts):
    a, b = [load(d / "lod.json") for d in (csm, vsm)]
    require(len(a) == len(b) == 201, "expected two complete 201 frame walks")
    for i, (x, y) in enumerate(zip(a, b)):
        require(x["step"] == y["step"] == i and x["pose"] == y["pose"]
                and x["lod_error"] == y["lod_error"], f"mismatched camera or LOD at step {i}")
        require(x["rgb"] and y["rgb"] and not x.get("vsm"), f"expected CSM/RGB at step {i}")

    def timings(trace):
        result = {}
        for key in ("gpu_ms", "sun_depth_ms"):
            values = [frame[key] for frame in trace]
            require(all(number(x) and x >= 0 for x in values), f"invalid {key}")
            result[key] = dict(zip(("median", "p95", "max"), map(float, np.percentile(values, [50,95,100]))))
        return result

    def read(d, i):
        with Image.open(d / f"lod-{i:03}.png") as image:
            return np.asarray(image.convert("RGB"), dtype=np.int16)

    shots = {}
    for i in range(0, 201, 50):
        x, y = read(csm, i), read(vsm, i)
        require(x.shape == y.shape, f"walk resolution mismatch at step {i}")
        shots[i] = pixels(x, y, f"walk step {i}", alerts)
    require(b[0]["pose"] == b[-1]["pose"], "walk does not return to the initial camera")
    return dict(csm=timings(a), vsm=timings(b), rgb_255=shots,
                roundtrip=pixels(read(vsm, 0), read(vsm, 200), "return to start", alerts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csm", type=Path)
    parser.add_argument("vsm", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--walk", type=Path)
    parser.add_argument("--csm-walk", type=Path, help="compare two --walk-rgb runs at matching poses")
    args = parser.parse_args()
    alerts = []
    try:
        def views(root):
            return {p.parent.name for pattern in ("*/channels.json", "*/rgb.png", "*/telemetry.json")
                    for p in root.glob(pattern)}
        a, b = views(args.csm), views(args.vsm)
        require(a and a == b, f"missing or unmatched captures CSM={sorted(a)}, VSM={sorted(b)}")
        report = {"views": {n: compare(args.csm / n, args.vsm / n, alerts) for n in sorted(a)}}
        if args.profile:
            report["profile"] = profile(args.profile, alerts)
        if args.walk:
            report["walk"] = walk(args.walk, alerts)
        if args.csm_walk:
            require(args.walk, "--csm-walk requires --walk")
            report["motion"] = walk_pair(args.csm_walk, args.walk, alerts)
        report.update(ok=not alerts, alerts=alerts)
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    return int(bool(alerts))


if __name__ == "__main__":
    raise SystemExit(main())
