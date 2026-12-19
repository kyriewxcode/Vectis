"""Run the unmodified M0/M1 review and M2 BVH checks on disposable sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def source_digest() -> str:
    """Fingerprint actual build inputs including uncommitted files."""
    files = [ROOT / f for f in ("Cargo.toml", "Cargo.lock", "rustfmt.toml")]
    for subtree in ("crates", "shaders", "examples/cross_chunk_edit", "verification"):
        files.extend(p for p in (ROOT / subtree).rglob("*") if p.is_file()
                     and not set(p.parts).intersection(("target", "__pycache__", ".git")))
    h = hashlib.sha256()
    for p in sorted(files):
        h.update(p.relative_to(ROOT).as_posix().encode() + b"\0")
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def run(args, dest, cwd=ROOT, **env):
    print("+", *args, flush=True)
    with dest.open("xb") as log:
        result = subprocess.run(args, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, **env), timeout=3600)
    out = dest.read_text(encoding="utf-8", errors="replace")
    if result.returncode:
        print(out[-2400:], file=sys.stderr)
        result.check_returncode()
    return out


def passed(output):
    return re.findall(r"^test (\S+) \.\.\. ok$", output, re.M)


def spatial(dest):
    with tempfile.TemporaryDirectory(prefix="vectis-bvh-") as tmp:
        work = Path(tmp) / "src"
        work.mkdir()
        for path in ("Cargo.toml", "Cargo.lock", "rustfmt.toml"):
            shutil.copy2(ROOT / path, work)
        for path in ("crates", "shaders", "examples"):
            shutil.copytree(ROOT / path, work / path, ignore=shutil.ignore_patterns("target", ".git"))
        test = work / "crates/vectis-spatial/tests/external_bvh.rs"
        test.parent.mkdir(exist_ok=True)
        with test.open("xb") as f:
            f.write((ROOT / "verification/m2_spatial.rs").read_bytes())
        out = run(["cargo", "test", "--offline", "--locked", "-p", "vectis-spatial",
                   "--test", "external_bvh", "--", "--format", "pretty"], dest, work,
                  CARGO_TARGET_DIR=str(Path(tmp) / "target"), CARGO_TERM_COLOR="never")
        names = passed(out)
        if set(names) != {"m2_overlap_all", "m2_region_entity", "m2_raycast"}:
            raise RuntimeError("missing independent BVH checks")
        return names


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="New report directory")
    archive = p.parse_args().out.resolve()
    archive.mkdir(parents=True, exist_ok=False)
    revision = source_digest()
    external = spatial(archive / "bvh.log")
    output = run([sys.executable, "-B", "-u", "verification/review.py", str(ROOT)],
                 archive / "review.log", PYTHONUTF8="1", CARGO_NET_OFFLINE="true")
    if "ALL GROUPS PASSED" not in output or revision != source_digest():
        raise RuntimeError("review did not pass or build inputs changed during verification")
    local, marker, additional = output.partition("[PASS] repository tests")
    if not marker or not passed(local) or not passed(additional):
        raise RuntimeError("missing test groups")
    detail = dict(source_sha256=revision, workspace=passed(local),
                  independent=passed(additional), bvh=external,
                  groups=re.findall(r"^\[PASS\] (.*)$", output, re.M))
    (archive / "results.json").write_text(json.dumps(detail, indent=2), encoding="utf-8")
    print("Workspace", len(detail["workspace"]), "External", len(detail["independent"]),
          "BVH", len(external), "All groups passed", flush=True)


if __name__ == "__main__":
    main()
