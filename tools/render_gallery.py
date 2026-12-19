"""Recreate the four showcase cameras and the seven-channel RTX comparison in a fresh directory."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PRESETS = {
    "inspection": (1280, 720,
        "--eye 1395,74,880 --target 1220,19,1050 --sun 35,55 --fov 35 --exposure 0.95 --lod-pixels 32 --channels all"),
    "gallery/avenue": (1920, 1080,
        "--eye 332,7,258 --target 672,40,256 --fov 54 --sun 20,25 --exposure 1.03 --lod-pixels 24"),
    "gallery/daybreak": (2560, 1440,
        "--eye 1500,111,769 --target 1047,84,1032 --fov 36 --sun 146,4 --exposure 1.05 --lod-pixels 23"),
    "gallery/center": (1920, 1080,
        "--eye 1129,63,752 --target 1075,80,1090 --fov 54 --sun 215,26 --exposure 0.95 --lod-pixels 20"),
    "gallery/panorama": (1920, 1080,
        "--eye 590,401,472 --target 1040,10,980 --sun 150,25 --fov 34 --exposure 0.79 --lod-pixels 22"),
}
BUFFERS = ("rgb.png", "entity_id.u32", "albedo.png", "albedo.f32x4", "normal.png",
           "normal.f32x4", "depth.png", "depth_m.f32", "wireframe_bounds.png",
           "overdraw_lod.png", "fragments.u32")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument("--adapter-luid", help="Exact DXGI high:low hex, defaults to high-performance")
    args = p.parse_args()
    exe = ROOT / "target/release/vectis.exe"
    if not exe.is_file():
        p.error("Run cargo build --release --locked --workspace --bins first")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    world = out / "skyline"
    subprocess.run([exe, "city", "generate", "--out", world, "--instances", "10000", "--skyline"],
                   cwd=ROOT, check=True)
    adapter = ["--adapter-luid", args.adapter_luid] if args.adapter_luid else ["--adapter", "high-performance"]
    seen = set()
    with tempfile.TemporaryDirectory(prefix="vectis-gallery-") as temp:
        jobs = dict(PRESETS)
        jobs["gallery/gbv"] = (896, 504, PRESETS["gallery/avenue"][2])
        jobs["inspection-check"] = PRESETS["inspection"]
        for name, (width, height, flags) in jobs.items():
            work = Path(temp) / name
            work.parent.mkdir(parents=True, exist_ok=True)
            reference = name == "inspection-check"
            switches = ["--reference"] if reference else ["--hi-z"]
            if reference or name == "gallery/gbv":
                switches.append("--gbv")
            subprocess.run([exe, "city", "capture", "--world", world / "world.vworld",
                            "--out", work, *adapter, "--width", str(width), "--height", str(height),
                            "--shadows", "--physical-sky", *switches, *flags.split()],
                           cwd=ROOT, check=True)
            report = json.loads((work / "report.json").read_text(encoding="utf-8"))
            seen.add((report["revision"], json.dumps(report["adapter"]["luid"], sort_keys=True)))
            if len(seen) != 1 or report["debug_messages"] or report["draws"]["dropped"]:
                raise RuntimeError(f"{name} inconsistent device, revision or rendering diagnostics")
            dest = out / name
            dest.mkdir(parents=True)
            for src in work.iterdir():
                if src.is_file() and (not reference or src.suffix == ".json"):
                    shutil.copyfile(src, dest / src.name)
            if name == "inspection":
                provenance = work / "build/revisions" / report["revision"] / "provenance.json"
                shutil.copyfile(provenance, dest / "provenance.json")
        comparison = {}
        for name in BUFFERS:
            a = digest(out / "inspection" / name)
            b = digest(Path(temp) / "inspection-check" / name)
            comparison[name] = {"indirect": a, "reference": b, "same": a == b}
        (out / "inspection/compare.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
        mismatches = [k for k, row in comparison.items() if not row["same"]]
        if mismatches:
            raise RuntimeError(f"Non-identical buffers on this adapter: {mismatches}")
    print(f"{out}: {len(comparison)} matching buffers, four gallery images and GBV capture")


if __name__ == "__main__":
    main()
