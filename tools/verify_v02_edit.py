"""Repeat the M5 edit on the detailed district with the V0.2 hardware paths."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verify_roadmap import agent_callback
from verify_workspace import ROOT, source_digest
from roadmap_accept import _Gate, _city_session, _mcp


def require(value, detail):
    if not value:
        raise RuntimeError(detail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--agent", action="store_true", help="Wait for independent layout, repair and review")
    opts = parser.parse_args()
    dest = opts.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    digest = source_digest()
    g = _Gate(ROOT, dest, ROOT / "target")
    g.cli("generate", "city", "generate", "--out", dest / "arcade", "--instances", 10000, "--arcade")
    world = dest / "arcade/world.vworld"
    layer = dest / "arcade/layers/props_override.vlayer"
    initial = layer.read_text(encoding="utf-8")
    decide = agent_callback(dest) if opts.agent else None
    settings = dict(virtual_geometry=True, dxr=True, physical_sky=True, shadows=True, hi_z=True)
    weather = dict(enabled=True, coverage=0.25, transition=dict(target=0.75, ticks=600),
                   seed=42, time_seconds=12)
    images = {}
    with _mcp(g) as call:
        def hardware(tool, **args):
            if tool != "session_run":
                return call(tool, **args)
            # Exercise a separate V0.2 hardware session, retaining the original
            # WARP gate and all of its edit, provenance and completeness checks.
            args.update(adapter={"mode": "high_performance"}, rendering=settings, weather=weather)
            report = call(tool, **args)
            snapshot = report["snapshot"]
            state = snapshot["weather"]
            require(state["coverage"] == 0.5 and state["time_seconds"] == 17, state)
            view = snapshot["views"][0]
            path = view["render_path"]
            require(all(path[k] for k in ("mesh_shaders", "virtual_geometry", "dxr", "clouds"))
                    and not path["fallback"], path)
            images[snapshot["snapshot_id"]] = {
                k: hashlib.sha256((dest / "snapshots" / v).read_bytes()).hexdigest()
                for k, v in view["channels"].items()
            }
            return report

        before = _city_session(g, hardware, world, "base")
        edit = dict(entity_id="city_A", axis="position.x", value=260, sun=[65, 42])
        if decide:
            require(decide(dict(phase="layout", before=before, requested=edit)) == edit,
                    "Unexpected layout decision")
        sunlight = '\nlighting {\n    sun_angle azimuth=65.0 elevation=42.0\n}\n'
        layer.write_text(initial + sunlight + '\noverride "city_A" {\n    position x=260.0\n}\n', encoding="utf-8")
        layout = _city_session(g, hardware, world, "layout", moved=True)
        require(layout["overlap"] == 0.5, "Expected a half-metre overlap")
        if decide:
            repair = decide(dict(phase="repair", layout=layout, before=before))
            require(repair == dict(entity_id="city_A", action="remove_override"), repair)
        layer.write_text(initial + sunlight, encoding="utf-8")
        repaired = _city_session(g, hardware, world, "repair")
        full = _city_session(g, hardware, world, "full", full=True)
        require(len(images) == 4, "Each stage must publish an independent snapshot")
        require(repaired["logic"] == full["logic"] and repaired["revision"] == full["revision"]
                and images[repaired["snapshot_id"]] == images[full["snapshot_id"]],
                "Incremental and full results differ")
        decision = None
        if decide:
            decision = decide(dict(phase="verify", repaired=repaired, full=full, channels=images))
            require(decision.get("verdict") == "PASS" and decision.get("reason"), decision)
    require(digest == source_digest(), "Build inputs changed")
    proof = dict(source_sha256=digest, settings=settings, weather=weather, before=before,
                 layout=layout, repair=repaired, full=full, channels=images, agent=decision)
    (dest / "verified.json").write_text(json.dumps(proof, ensure_ascii=False, indent=2), encoding="utf-8")
    print("V0.2 edit verified", digest)


if __name__ == "__main__":
    main()
