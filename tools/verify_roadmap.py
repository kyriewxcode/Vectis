"""Run the supplied gates unchanged, retaining measurements in the developer's checkout.

The upstream verifier requires evidence to be produced outside the source tree. Its raw
reports, captures, logs and sample worlds are copied verbatim. The scratch build caches
are excluded. The origin is recorded so historical paths can be resolved after cleanup.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

from verify_workspace import source_digest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verification"))
from roadmap_accept import verify  # noqa: E402


def agent_callback(folder: Path):
    def decide(observation):
        phase = observation["phase"]
        dest = folder / f"{phase}-observation.json"
        dest.write_text(json.dumps(observation, ensure_ascii=False, indent=2), encoding="utf-8")
        response = folder / f"{phase}-decision.json"
        print(f"Awaiting an independent decision in {response}", flush=True)
        end = time.monotonic() + 1800
        while time.monotonic() < end:
            if response.is_file():
                try:
                    return json.loads(response.read_text(encoding="utf-8-sig"))
                except (json.JSONDecodeError, PermissionError):
                    pass  # An editor may still be flushing the decision.
            time.sleep(0.25)
        raise TimeoutError(f"No agent decision for {phase}")
    return decide


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("milestone", choices=("M2", "M3", "M4", "M5"))
    p.add_argument("--out", type=Path, required=True, help="New archival directory")
    p.add_argument("--agent", action="store_true", help="Require three live decisions for M5")
    opts = p.parse_args()
    if opts.agent and opts.milestone != "M5":
        p.error("--agent applies to M5 only")
    archive = opts.out.resolve()
    archive.mkdir(parents=True, exist_ok=False)
    revision = source_digest()
    with tempfile.TemporaryDirectory(prefix="vectis-gate-") as scratch:
        job = Path(scratch).resolve()
        agent = agent_callback(archive) if opts.agent else None
        try:
            summary = verify(ROOT, job, opts.milestone, agent=agent)
            if revision != source_digest():
                raise RuntimeError("build inputs changed during verification")
            print(summary, flush=True)
        finally:
            if (job / "evidence").is_dir():
                # These are verifier-controlled paths, never a user checkout.
                # Preserve snapshot render packages, including their own nested caches.
                excluded = {"cache", "incremental", "full-build", "gpu/build",
                            "rust-mcp/cache", "rust-mcp/full-build"}
                excluded.update(f"{scene}-{height}p-{cache}/build"
                                for scene in ("high", "low") for height in (1080, 1440)
                                for cache in ("cold", "warm"))

                def scratch_only(folder, entries):
                    path = Path(folder).relative_to(job / "evidence")
                    return [s for s in entries if (path / s).as_posix() in excluded]

                shutil.copytree(job / "evidence", archive / "evidence", ignore=scratch_only)
                (archive / "origin.json").write_text(
                    json.dumps({"original": str(job / "evidence"), "archive": "evidence",
                                "source_sha256": revision, "unchanged": revision == source_digest(),
                                "excluded_build_caches": sorted(k for k in excluded
                                                                 if (job / "evidence" / k).exists())}, indent=2),
                    encoding="utf-8")


if __name__ == "__main__":
    main()
