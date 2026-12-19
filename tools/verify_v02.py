"""M11 hardware checks. Run from a locked release build. Uses new output paths."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from verify_workspace import ROOT, source_digest

EXE = ROOT / "target/release/vectis.exe"
FULL = ["--virtual-geometry", "--dxr", "--clouds", "--hi-z", "--physical-sky", "--shadows"]
SINGLE = ["--mesh-shaders", "--virtual-geometry", "--dxr", "--clouds"]


def require(value, message):
    if not value:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def call(*args):
    proc = subprocess.run([EXE, *map(str, args)], cwd=ROOT, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=300)
    require(proc.returncode == 0, f"{args}: {proc.stdout[-900:]} {proc.stderr[-1800:]}")
    return proc.stdout


def check_path(r, flags):
    path = r["path"]
    expected = dict(mesh_shaders="--mesh-shaders" in flags or "--virtual-geometry" in flags,
                    virtual_geometry="--virtual-geometry" in flags, dxr="--dxr" in flags,
                    clouds="--clouds" in flags)
    require(not path["fallback"] and all(path[k] == v for k, v in expected.items()),
            f"unexpected device path {path} for {flags}")


def measure(out, world, adapter, mode, scenario, height, cache, frames):
    name = f"{world.parent.name}-{mode}-{scenario}-{height}-{cache}"
    dest = out / name
    flags = {"base": [], "full": FULL}.get(mode, ["--" + mode])
    args = ["city", "bench", "--world", world, "--out", dest, "--adapter-luid", adapter,
            "--scenario", scenario, "--height", height, "--width", height*16//9,
            "--cache", cache, "--frames", frames, "--no-debug-layer", *flags]
    if scenario == "low" and "--virtual-geometry" in flags:
        args += ["--mesh-budget", 2 << 20]
    print(name, flush=True)
    call(*args)
    r = read(dest / "report.json")
    check_path(r, flags)
    require((r["scenario"], r["height"], r["width"], r["cache"]) ==
            (scenario, height, height*16//9, cache), name)
    require(all(r["quality"][key] == (mode == "full")
                for key in ("hi_z", "cascaded_shadows", "physical_sky")), name)
    for key, filename in (("shader", "city.hlsl"), ("mesh", "mesh.hlsli"),
                          ("weather", "weather.hlsli"), ("raytracing", "raytracing.hlsli")):
        require(r["build"][key] == hashlib.sha256((ROOT / "shaders" / filename).read_bytes()).hexdigest(),
                f"stale shader {filename}")
    require(not any(r[k] for k in ("gpu_validation", "debug_layer", "sync_capture")), name)
    require(r["diagnostic"]["id_match"] and r["diagnostic"]["max_rgb_error"] <= 1, name)
    require(r["warmup_frames"] == (frames if cache == "warm" else 0), name)
    require(r["build"]["profile"] == "release" and not r["adapter"]["is_software"], name)
    require(r["cpu_final"] == r["mesh_final"] == r["dxr_final"] == 0, name)
    rows = [json.loads(line) for line in (dest / "frames.jsonl").read_bytes().splitlines()]
    require(len(rows) == frames == r["sample_count"], name)
    for idx, f in enumerate(rows):
        require(("occlusion" in f) == (mode == "full"), name)
        for stage in ("cloud_lattice", "cloud_integrate"):
            require((stage in f["passes"]) == r["path"]["clouds"], f"{stage} mismatch in {name}")
        require(f["frame"] == idx + rows[0]["frame"] and f["frequency"] > 0, name)
        require(f["cpu_bytes"] <= r["cpu_budget"] and f["gpu_bytes"] <= r["gpu_budget"], name)
        if r["path"]["mesh_shaders"]:
            m = f["mesh"]
            require(m["culled"] <= m["meshlets"] and m["resident_bytes"] <= m["budget"], name)
        if r["path"]["dxr"]:
            require(f["dxr"]["instances"] == f["instances"] and f["dxr"]["resident_bytes"] > 0, name)
    stats = r["stats"]
    require(r["target_ms"] == 8.33 and r["target_met"] == (stats["frame_ms"]["p99"] <= 8.33),
            f"inconsistent frame budget in {name}")
    triangles = sum(f.get("mesh", f.get("occlusion", f))["triangles"] for f in rows)
    require(triangles == r["rendering_stats"]["rendered_triangles"] > 0, name)
    for field in ("cpu_ms", "gpu_ms", "frame_ms"):
        xs = sorted(f[field] for f in rows)
        for p in (50, 95, 99):
            require(xs[math.ceil(frames*p/100)-1] == stats[field][f"p{p}"], name)
    if scenario == "low":
        require(r["start_texture_reloaded"] and max(f["chunks"] for f in rows) <= 16, name)
        with (dest / "events.jsonl").open(encoding="utf-8") as events:
            ops = (e["op"] for e in map(json.loads, events)
                   if e.get("asset") == r["start_texture_reloaded"]
                   and rows[0]["tick"] <= e["tick"] <= rows[-1]["tick"])
            require(all(op in ops for op in ("release", "read", "upload")),
                    f"No start texture reload during sampled flight {name}")
        if world.parent.name == "arcade" and "--virtual-geometry" in flags:
            require(all(r["rendering_stats"][k] > 0 for k in
                        ("page_evictions", "page_reuploads", "page_read_bytes", "fallback_frames")), name)
    else:
        require(max(f["visible"] for f in rows) == r["instances"] == 10000, name)
    return dict(frame_p99=stats["frame_ms"]["p99"], gpu_p50=stats["gpu_ms"]["p50"],
                cpu_p99=stats["cpu_ms"]["p99"], gpu_p99=stats["gpu_ms"]["p99"],
                missing=stats["missing_frames"], wait_max=stats["max_wait_ms"],
                slow=stats["slow_frames"], revision=r["revision"], **r["rendering_stats"])


def matrix(out, worlds, luid, frames, target_only=False):
    data = {}
    errors = {}
    for scene, world in worlds.items():
        for height in (1080, 1440):
            for scenario in ("high", "low"):
                for cache in ("cold", "warm"):
                    if target_only and cache != "warm":
                        continue
                    modes = ["full"] if target_only else ["base", "full"]
                    if not target_only and scene == "arcade" and cache == "warm" and height == 1080:
                        modes.extend(f[2:] for f in SINGLE)
                    for mode in modes:
                        key = f"{scene}-{mode}-{scenario}-{height}-{cache}"
                        try:
                            data[key] = measure(out, world, luid, mode, scenario, height, cache, frames)
                        except (RuntimeError, subprocess.TimeoutExpired) as exc:
                            errors[key] = str(exc)
                            save(out / "errors.json", errors)
                            print(exc, flush=True)
                        save(out / "measurements.json", data)
    require(not errors, f"{len(errors)} measurements failed, see {out / 'errors.json'}")
    for scene in worlds:
        require(len({r["revision"] for k, r in data.items() if k.startswith(scene+"-")}) == 1,
                f"world changed across {scene} runs")
    return data


def check_target(out, data, enforce):
    names = [f"{scene}-full-{scenario}-{height}-warm"
             for scene in ("standard", "arcade") for height in (1080, 1440)
             for scenario in ("high", "low")]
    results = {name: data[name]["frame_p99"] for name in names}
    missed = [name for name, ms in results.items() if ms > 8.33]
    summary = dict(target_ms=8.33, frame_p99_ms=results, missed=missed, passed=not missed)
    save(out / "target.json", summary)
    print(f"Full warm P99 <= 8.33 ms: {len(names)-len(missed)}/{len(names)} "
          f"(worst {max(results.values()):.4f} ms)", flush=True)
    if enforce:
        require(not missed, f"120 FPS target missed by {missed}, see {out / 'target.json'}")
    return summary


def gallery(out, world, luid):
    cameras = read(world.parent / "tracks/arcade.json")
    cameras["clouds"] = dict(eye=[1129, 63, 752], target=[1075, 145, 1090], fov=68)
    cameras["dawn"] = dict(eye=[1500, 111, 769], target=[1047, 84, 1032], fov=36)
    data = {}
    for label, c in cameras.items():
        dest = out / label
        sun = {"clouds": "215,26", "dawn": "146,4", "facade": "235,32"}.get(label, "130,28")
        def vector(key):
            return ",".join(map(str, c[key]))
        args = ["city", "capture", "--world", world, "--adapter-luid", luid, "--eye", vector("eye"),
                "--target", vector("target"), "--fov", c["fov"], "--sun", sun, "--lod-pixels", 20,
                "--cloud-coverage", 0.42 if label == "dawn" else 0.54,
                "--width", 1920, "--height", 1080, "--channels", "all"]
        print(label, flush=True)
        call(*args, "--out", dest, *FULL)
        report = read(dest / "report.json")
        check_path(report, FULL)
        require(not report["debug_messages"] and len(report["channels"]) == 7, label)
        require(report["draws"]["mesh"]["fallback_instances"] == 0, label)
        image = (dest / "rgb.png").read_bytes()
        data[label] = dict(draws=report["draws"], rgb=hashlib.sha256(image).hexdigest())
        if label in ("street", "facade", "district"):
            other = out / (label + "-indexed")
            call(*args, "--out", other, "--reference", "--physical-sky", "--shadows")
            for buf in ("entity_id.u32", "depth_m.f32", "normal.f32x4"):
                require((dest / buf).read_bytes() == (other / buf).read_bytes(), f"{label} {buf}")
            # Filtered linear texels can vary slightly with quad derivatives.
            # Keep coverage exact and bound RGB error to 1/16 of a UNORM8 step.
            a, b = [(p / "albedo.f32x4").read_bytes() for p in (dest, other)]
            require(len(a) == len(b) == 1920 * 1080 * 16, label)
            changed, peak = 0, 0.
            if a != b:
                for i, (x, y) in enumerate(zip(memoryview(a).cast("f"), memoryview(b).cast("f"))):
                    if x != y:
                        require(i % 4 != 3 and abs(x-y) <= 1 / (16 * 255), f"{label} albedo[{i}] {x} {y}")
                        changed += 1
                        peak = max(peak, abs(x-y))
            require(image != (other / "rgb.png").read_bytes(), f"{label} lighting did not change")
            data[label].update(id_depth_normal_equal=True, albedo_changed_components=changed,
                               albedo_max_abs_error=peak)
    return data


def viewport(out, world, luid):
    track = out / "flight.json"
    args = ["city", "view", "--world", world, "--adapter-luid", luid, "--hidden",
            "--build-dir", out / "view-cache", "--smoke-frames", 60, *FULL,
            "--cloud-coverage", 0.2, "--cloud-target", 0.8, "--cloud-ticks", 120]
    runs = []
    for action in ("record", "play"):
        result = json.loads(call(*args, "--" + action, track, "--screenshot", out / f"{action}.png"))
        save(out / f"{action}.json", result)
        check_path(result, FULL)
        require(not result["debug_messages"] and len(result["channels"]) == 7, action)
        require(len(result["sizes"]) > 1 and result["frames"] == 60, action)
        runs.append(result)
    for field in ("weather", "pose", "tick", "channels", "sizes"):
        require(runs[0][field] == runs[1][field], field)
    return runs[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--frames", type=int, default=241)
    parser.add_argument("--part", choices=["gallery", "bench", "target", "viewport", "all"], default="all",
                        help="target runs all eight full-quality warm flights and enforces 8.33 ms P99")
    parser.add_argument("--adapter-luid")
    opts = parser.parse_args()
    if not 120 <= opts.frames <= 100000:
        parser.error("--frames must be in 120..100000")
    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    digest = source_digest()
    subprocess.run(["cargo", "build", "--locked", "--release", "--workspace", "--bins"],
                   cwd=ROOT, check=True)
    hardware = json.loads(call("--list-adapters", "--probe", "--json"))
    save(out / "devices.json", hardware)
    candidates = {}
    for adapter in hardware["adapters"]:
        caps = adapter["capabilities"]
        if not adapter["is_software"] and caps["supports_mesh_shaders"] and caps["supports_dxr_1_1"]:
            uid = adapter["luid"]
            candidates[f"{uid['high'] & 0xffffffff:08x}:{uid['low']:08x}"] = adapter
    require(candidates, "requires hardware supporting mesh shaders and inline DXR")
    luid = opts.adapter_luid.lower() if opts.adapter_luid else next(iter(candidates))
    require(luid in candidates, f"Expected a hardware LUID from {list(candidates)}")
    results = {"source_sha256": digest, "adapter": candidates[luid], "frames_per_run": opts.frames,
               "cli_sha256": hashlib.sha256(EXE.read_bytes()).hexdigest()}
    worlds = {}
    for name, flags in (("standard", []), ("arcade", ["--arcade"])):
        call("city", "generate", "--instances", 10000, "--out", out / name, *flags)
        worlds[name] = out / name / "world.vworld"
    if opts.part in ("gallery", "all"):
        results["gallery"] = gallery(out, worlds["arcade"], luid)
    if opts.part in ("viewport", "all"):
        results["viewport"] = viewport(out, worlds["arcade"], luid)
    if opts.part in ("bench", "target", "all"):
        target_only = opts.part == "target"
        results["bench"] = matrix(out, worlds, luid, opts.frames, target_only)
        results["target"] = check_target(out, results["bench"], target_only)
    require(source_digest() == digest, "build inputs changed during measurements")
    save(out / "verified.json", results)
    print("Verified", opts.part, digest, flush=True)


if __name__ == "__main__":
    main()
