"""Vectis V0.3 hardware verification orchestrator (M15 + M16 + M17 + M18).

Runs from a locked release build into a fresh output directory (default
`out/v03-verification/<tag>`):
  - `demo`: `vectis demo-v03` (clean-launch M15+M16+M13 chain, 3x determinism, RTX screenshots, pixel pick)
  - `viewport`: `vectis drive --hidden --smoke-frames 60` (real swapchain + 120 FPS interpolation + HUD proof)
  - `bench`: `vectis bench-drive` at 1080p & 1440p with `--physics off` vs `--physics on` for both `light` and V0.2-parity `full` effect profiles
  - `m17`: optional `vectis-storage-eval` check if the binary is built
  - `all`: runs `demo`, `viewport`, `bench`, and optional `m17` summary
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from verify_workspace import ROOT, source_digest

EXE = ROOT / "target/release/vectis.exe"
STORAGE_EVAL_EXE = ROOT / "target/release/vectis-storage-eval.exe"
DRIVING_WORLD = ROOT / "examples/driving_city/world.vworld"
BENCH_LIGHT_FLAGS = ["--physical-sky", "--shadows", "--hi-z"]
BENCH_FULL_FLAGS = [
    "--virtual-geometry",
    "--dxr",
    "--clouds",
    "--hi-z",
    "--physical-sky",
    "--shadows",
]
BENCH_PROFILES = (
    ("light", "", BENCH_LIGHT_FLAGS),
    ("full", "full-", BENCH_FULL_FLAGS),
)


def require(value, message: str) -> None:
    if not value:
        raise RuntimeError(message)


def read_json(path: Path):
    return json.loads(path.read_bytes())


def save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def call_vectis(*args, timeout: int = 300) -> str:
    proc = subprocess.run(
        [EXE, *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    require(
        proc.returncode == 0,
        f"vectis {args} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout[-1200:]}\nSTDERR:\n{proc.stderr[-1800:]}",
    )
    return proc.stdout


def pick_adapter(out: Path, requested_luid: str | None) -> tuple[str, dict]:
    hardware = json.loads(call_vectis("--list-adapters", "--probe", "--json"))
    save_json(out / "devices.json", hardware)
    candidates: dict[str, dict] = {}
    for adapter in hardware["adapters"]:
        caps = adapter.get("capabilities") or {}
        if not adapter["is_software"] and caps.get("device_created") and caps.get("supports_sm_6_6"):
            uid = adapter["luid"]
            luid_str = f"{uid['high'] & 0xffffffff:08x}:{uid['low']:08x}"
            candidates[luid_str] = adapter
    require(candidates, "requires hardware DX12 SM 6.6 adapter")
    luid = requested_luid.lower() if requested_luid else next(iter(candidates))
    require(luid in candidates, f"requested --adapter-luid {luid} not in hardware candidates {list(candidates)}")
    return luid, candidates[luid]


def run_demo(out: Path, luid: str) -> dict:
    dest = out / "demo-v03"
    print("demo-v03", flush=True)
    call_vectis(
        "--adapter-luid", luid,
        "demo-v03",
        "--world", DRIVING_WORLD,
        "--out", dest,
        "--width", 1280,
        "--height", 720,
        "--physical-sky",
        "--shadows",
    )
    report = read_json(dest / "report.json")
    require(report["all_checks_passed"], "demo-v03 did not pass all checks")
    require(report["determinism_3x"]["exact_match"] and report["determinism_3x"]["diffs"] == 0,
            f"demo-v03 determinism failed: {report['determinism_3x']}")
    require(not report["debug_messages"], f"demo-v03 DX12 debug messages: {report['debug_messages']}")
    require(report["sedan_pixel_pick"]["entity_id"] == "sedan_01" and report["sedan_pixel_pick"]["pixel_count"] > 0,
            f"sedan_01 pixel pick failed: {report['sedan_pixel_pick']}")
    summary = report["summary"]
    require(summary["climbed_0_15m_curb"] and summary["climbed_0_30m_plaza_stair"],
            "character curb/plaza climb assertion failed")
    require(summary["crossed_x256"] and summary["crossed_z256"] and summary["touched_ground_chunk_1_0"],
            "cross-chunk driving assertion failed")
    require(summary["stopped_speed_mps"] <= 0.01, f"braking stop speed too high: {summary['stopped_speed_mps']}")
    require(summary["ragdoll_adjacent_self_collisions"] == 0 and summary["final_constraints"] == 0,
            "ragdoll isolation/cleanup failed")
    require(len(report["milestones"]) >= 4, "expected >= 4 driving/ragdoll milestone captures")
    return {
        "revision": report["revision"],
        "summary": summary,
        "determinism_3x": report["determinism_3x"],
        "sedan_pixel_pick": report["sedan_pixel_pick"],
        "milestones": [m["label"] for m in report["milestones"]],
        "m13_ramp_captured": report.get("m13_ramp_capture") is not None,
    }


def run_viewport_smoke(out: Path, luid: str) -> dict:
    dest = out / "drive-viewport-smoke"
    dest.mkdir(parents=True, exist_ok=True)
    shot = dest / "drive_hud.png"
    print("drive-viewport-smoke", flush=True)
    raw = call_vectis(
        "--adapter-luid", luid,
        "drive",
        "--world", DRIVING_WORLD,
        "--build-dir", dest / "cache",
        "--width", 1280,
        "--height", 720,
        "--smoke-frames", 60,
        "--hidden",
        "--screenshot", shot,
        *BENCH_LIGHT_FLAGS,
    )
    result = json.loads(raw)
    save_json(dest / "smoke.json", result)
    require(not result["debug_messages"], f"drive viewport DX12 messages: {result['debug_messages']}")
    require(result["frames"] == 60 and result["physics_ticks"] == 30,
            f"expected 60 frames @ 120 FPS = 30 physics ticks @ 60 Hz, got {result}")
    require(result["hud_vertices"] > 0 and shot.exists() and shot.stat().st_size > 1024,
            "viewport HUD or screenshot missing")
    return {
        "frames": result["frames"],
        "physics_ticks": result["physics_ticks"],
        "channels": result["channels"],
        "screenshot": str(shot.relative_to(out)),
    }


def run_bench_matrix(out: Path, luid: str, frames: int, enforce_target: bool) -> dict:
    results = {}
    for quality, prefix, flags in BENCH_PROFILES:
        for height in (1080, 1440):
            width = height * 16 // 9
            for physics in ("off", "on"):
                label = f"drive-{prefix}{height}p-physics-{physics}"
                dest = out / label
                print(label, flush=True)
                call_vectis(
                    "--no-debug-layer",
                    "--adapter-luid", luid,
                    "bench-drive",
                    "--world", DRIVING_WORLD,
                    "--out", dest,
                    "--width", width,
                    "--height", height,
                    "--frames", frames,
                    "--physics", physics,
                    *flags,
                )
                r = read_json(dest / "summary.json")
                require(not r["debug_messages"], f"{label} DX12 messages: {r['debug_messages']}")
                require(r["frames"] == frames, f"{label} frame count mismatch")
                require(r["diagnostic"]["id_match"] and r["diagnostic"]["max_rgb_error"] <= 1,
                        f"{label} diagnostic parity failed: {r['diagnostic']}")
                require((dest / "frames.csv").exists() and (dest / "frames.jsonl").exists(),
                        f"{label} raw CSV/JSONL missing")
                if physics == "on":
                    require(r["active_collider_count"] > 0 and r["physics_step_ms"]["p50"] > 0.0,
                            f"{label} physics did not execute")
                else:
                    require(r["active_collider_count"] == 0 and r["physics_step_ms"]["max"] == 0.0,
                            f"{label} physics-off recorded physics work")

                path = r["path"]
                appearance = r["appearance"]
                if quality == "full":
                    # On RTX hardware supporting DXR 1.1, DXR and volumetric clouds must be active.
                    # Virtual geometry / mesh shaders may legitimately fall back on builtin:box worlds
                    # (driving_city has no baked meshlet pages); record fallback reasons honestly.
                    caps = (r.get("adapter") or {}).get("capabilities") or {}
                    if caps.get("supports_dxr_1_1"):
                        require(path["dxr"], f"{label} expected active DXR on DXR 1.1 hardware: {path}")
                    require(path["clouds"], f"{label} expected active volumetric clouds: {path}")
                else:
                    require(
                        not path["dxr"] and not path["clouds"]
                        and not path["mesh_shaders"] and not path["virtual_geometry"],
                        f"{label} unexpected full-effect path active in light profile: {path}",
                    )

                if enforce_target:
                    require(r["target_met"], f"{label} missed 8.33 ms P99 target: {r['whole_frame_ms']['p99']:.3f} ms")

                results[label] = {
                    "quality": quality,
                    "requested_flags": list(flags),
                    "requested_effects": {
                        "physical_sky": appearance["physical_sky"],
                        "shadows": appearance["shadows"],
                        "hi_z": appearance["hi_z"],
                        "dxr": appearance["dxr"],
                        "clouds": appearance["clouds"],
                        "mesh_shaders": appearance["mesh_shaders"] or appearance["virtual_geometry"],
                        "virtual_geometry": appearance["virtual_geometry"],
                    },
                    "active_effects": {
                        "physical_sky": appearance["physical_sky"],
                        "shadows": appearance["shadows"],
                        "hi_z": appearance["hi_z"],
                        "dxr": path["dxr"],
                        "clouds": path["clouds"],
                        "mesh_shaders": path["mesh_shaders"],
                        "virtual_geometry": path["virtual_geometry"],
                    },
                    "fallback": list(path["fallback"]),
                    "path": path,
                    "width": width,
                    "height": height,
                    "physics": physics,
                    "whole_frame_p50_ms": r["whole_frame_ms"]["p50"],
                    "whole_frame_p95_ms": r["whole_frame_ms"]["p95"],
                    "whole_frame_p99_ms": r["whole_frame_ms"]["p99"],
                    "whole_frame_max_ms": r["whole_frame_ms"]["max"],
                    "frames_over_8_33_ms": r["frames_over_8_33_ms"],
                    "frames_over_16_67_ms": r["frames_over_16_67_ms"],
                    "cpu_p99_ms": r["cpu_frame_ms"]["p99"],
                    "gpu_p99_ms": r["gpu_frame_ms"]["p99"],
                    "physics_step_p50_ms": r["physics_step_ms"]["p50"],
                    "physics_step_p99_ms": r["physics_step_ms"]["p99"],
                    "physics_step_max_ms": r["physics_step_ms"]["max"],
                    "catchup_substeps_total": r["catchup_substeps_total"],
                    "missing_chunk_stalls": r["missing_chunk_stalls"],
                    "active_collider_count": r["active_collider_count"],
                    "peak_cpu_bytes": r["peak_cpu_bytes"],
                    "peak_gpu_bytes": r["peak_gpu_bytes"],
                    "target_met": r["target_met"],
                    "diagnostic": {
                        "id_match": r["diagnostic"]["id_match"],
                        "max_rgb_error": r["diagnostic"]["max_rgb_error"],
                        "sedan_picked": r["diagnostic"]["sedan_picked"],
                    },
                }
    return results


def check_m17_artifacts() -> dict:
    m17_dir = ROOT / "out/v03-m17-storage"
    doc_path = ROOT / "docs/M17存储评估.md"
    return {
        "storage_eval_bin_present": STORAGE_EVAL_EXE.exists(),
        "m17_doc_present": doc_path.exists(),
        "m17_out_present": m17_dir.exists(),
        "m17_out_files": sorted(p.name for p in m17_dir.glob("*.json")) if m17_dir.exists() else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="Fresh output directory under out/v03-verification/")
    parser.add_argument("--frames", type=int, default=1001)
    parser.add_argument("--part", choices=["demo", "viewport", "bench", "m17", "all"], default="all")
    parser.add_argument("--adapter-luid", help="Explicit DXGI adapter LUID (e.g. 00000000:02b8c556)")
    parser.add_argument("--enforce-target", action="store_true", help="Fail if any bench-drive P99 > 8.33 ms")
    parser.add_argument("--skip-build", action="store_true", help="Reuse existing target/release/vectis.exe")
    opts = parser.parse_args()

    if not 120 <= opts.frames <= 100000:
        parser.error("--frames must be in 120..100000")

    out = opts.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    digest = source_digest()

    if not opts.skip_build:
        subprocess.run(
            ["cargo", "build", "--locked", "--release", "-p", "vectis-cli", "-p", "vectis-app", "--bins"],
            cwd=ROOT,
            check=True,
        )
    require(EXE.exists(), f"missing {EXE}")

    luid, adapter = pick_adapter(out, opts.adapter_luid)
    summary: dict = {
        "source_sha256": digest,
        "cli_sha256": hashlib.sha256(EXE.read_bytes()).hexdigest(),
        "adapter_luid": luid,
        "adapter": adapter,
        "frames_per_bench": opts.frames,
    }

    if opts.part in ("demo", "all"):
        summary["demo_v03"] = run_demo(out, luid)
    if opts.part in ("viewport", "all"):
        summary["viewport_smoke"] = run_viewport_smoke(out, luid)
    if opts.part in ("bench", "all"):
        summary["bench_drive"] = run_bench_matrix(out, luid, opts.frames, opts.enforce_target)
    if opts.part in ("m17", "all"):
        summary["m17"] = check_m17_artifacts()

    require(source_digest() == digest, "workspace build inputs changed during verification")
    save_json(out / "verified_v03.json", summary)
    print("Verified V0.3", opts.part, luid, digest[:12], flush=True)


if __name__ == "__main__":
    main()
