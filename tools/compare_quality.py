"""Measure independent quality options on one explicit adapter. Keep program reports intact."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from verify_workspace import ROOT, source_digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--world", type=Path, required=True)
    p.add_argument("--adapter-luid", required=True, help="DXGI high:low hex")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", type=int, default=1001)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    exe = ROOT / "target/release/vectis.exe"
    modes = {
        "base": [], "occlusion": ["--hi-z"], "shadows": ["--shadows"],
        "sky": ["--physical-sky"], "all": ["--shadows", "--physical-sky", "--hi-z"],
    }
    source = source_digest()
    series = []
    identity = None
    for scenario in ("high", "low"):
        for key, switches in modes.items():
            name = f"{scenario}-{key}"
            with tempfile.TemporaryDirectory(prefix="vectis-sample-") as temp:
                path = Path(temp) / name
                cmd = [str(exe), "city", "bench", "--world", str(args.world.resolve()),
                       "--out", str(path), "--no-debug-layer", "--adapter-luid", args.adapter_luid,
                       "--scenario", scenario, "--width", "1920", "--height", "1080",
                       "--cache", "warm", "--frames", str(args.frames), *switches]
                subprocess.run(cmd, cwd=ROOT, check=True, timeout=900)
                r = json.loads((path / "report.json").read_text(encoding="utf-8"))
                actual = [r[k] for k in ("revision", "build", "instances", "adapter", "meshes", "texture_bytes")]
                if identity is None:
                    identity = actual
                if (actual != identity or r["sample_count"] != args.frames or not r["diagnostic"]["id_match"]
                        or r["diagnostic"]["max_rgb_error"] > 1 or r["gpu_validation"] or r["sync_capture"]):
                    raise RuntimeError(f"inconsistent or incomplete benchmark {name}")
                quality = r["quality"]
                for option, flag in (("hi_z", "--hi-z"), ("cascaded_shadows", "--shadows"),
                                     ("physical_sky", "--physical-sky")):
                    if quality[option] != (flag in switches):
                        raise RuntimeError(f"{name} option mismatch {flag}")
                total, passes = 0, {}
                with (path / "frames.jsonl").open(encoding="utf-8") as stream:
                    for line in stream:
                        frame = json.loads(line)
                        total += frame["visible"]
                        for k, t in frame["passes"].items():
                            passes.setdefault(k, []).append(t)
                        if quality["hi_z"]:
                            h = frame["occlusion"]
                            if (h["submitted"] + h["culled"] != frame["visible"] or
                                    h["recovered"] + h["culled"] != h["candidates"]):
                                raise RuntimeError(f"{name} frame {frame['frame']} invalid occlusion counters")
                expected = {"hiz_retest": "hi_z", "sun_depth": "cascaded_shadows", "atmosphere": "physical_sky"}
                if any((k in passes) != quality[option] for k, option in expected.items()):
                    raise RuntimeError(f"{name} timestamp profile disagrees with settings")
                if not passes or any(len(x) != args.frames for x in passes.values()):
                    raise RuntimeError(f"{name} incomplete timestamps")
                median = {k: sorted(x)[(len(x)-1)//2] for k, x in passes.items()}
                series.append(dict(name=name, args=switches, samples=args.frames, frustum=total,
                                   occlusion=r["occlusion"], stats=r["stats"], pass_p50_ms=median))
                shutil.copytree(path, args.out / name, ignore=shutil.ignore_patterns("build"))
    if source != source_digest():
        raise RuntimeError("build inputs changed")
    data = dict(source_sha256=source, revision=identity[0], adapter=identity[3], samples=series)
    (args.out / "comparison.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
