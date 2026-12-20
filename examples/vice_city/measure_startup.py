"""Measure view.cmd launch through the first DX12 Present, including cmd.exe."""

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time


def launch():
    root = Path(__file__).resolve().parents[2]
    command = [
        "cmd.exe", "/d", "/c", r"examples\vice_city\view.cmd",
        "--hidden", "--smoke-frames", "1", "--debug-view", "1",
    ]
    # Keep the final JSON report separate. Only stderr carries progress markers.
    start = time.perf_counter()
    with subprocess.Popen(
        command, cwd=root, stderr=subprocess.PIPE, stdout=subprocess.PIPE,
        creationflags=subprocess.CREATE_NO_WINDOW,
    ) as proc:
        elapsed = None
        log = []
        for line in proc.stderr:
            log.append(line)
            if b"First frame presented" in line:
                elapsed = (time.perf_counter() - start) * 1000
                break
        report, rest = proc.communicate()
        if proc.returncode or elapsed is None:
            sys.stderr.buffer.write(b"".join(log) + rest + report)
            raise SystemExit("No successful first frame")
    data = json.loads(report)
    if (
        data["frames"] != 1
        or data["debug_messages"]
        or not data["path"]["virtual_geometry"]
        or data["display_modes"] != ["Rgb"]
        or data["sizes"] != [[1920, 1080]]
        or not data["hud_vertices"]
        or not (data.get("vt") or {}).get("paged_textures")
    ):
        raise SystemExit("Expected a 1080p RGB frame with virtual geometry, VT and HUD")
    return {
        "launch_ms": round(elapsed, 3),
        "viewport_ms": data["first_present_ms"],
        "vt_textures": data["vt"]["textures"],
        "adapter": data["adapter"]["name"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--limit-ms", type=float, default=2000)
    args = parser.parse_args()
    if args.runs < 1 or args.limit_ms <= 0:
        parser.error("runs and limit-ms must be positive")
    samples = []
    for i in range(args.runs):
        sample = launch()
        samples.append(sample)
        print(f"{i+1}/{args.runs}  {sample['launch_ms']:.1f} ms", file=sys.stderr)
    times = [s["launch_ms"] for s in samples]
    passed = sum(t < args.limit_ms for t in times)
    print(json.dumps({
        "vt_mib": os.environ.get("VECTIS_VT_MIB") or "256",
        "limit_ms": args.limit_ms, "passed": passed, "runs": args.runs,
        "median_ms": statistics.median(times), "max_ms": max(times),
        "samples": samples,
    }, indent=2))
    return int(passed != args.runs)


if __name__ == "__main__":
    sys.exit(main())
