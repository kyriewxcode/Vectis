"""Read-only cross-check of local V0.1 evidence. Run after the independent gates."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

from render_gallery import BUFFERS, PRESETS
from verify_workspace import ROOT, source_digest

DATA = ROOT / "artifacts/v01"


def load(path):
    return json.loads((DATA / path).read_text(encoding="utf-8-sig"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def cases():
    suite = load("suite/results.json")
    sha = source_digest()
    require(suite["source_sha256"] == sha, "Source changed since workspace tests")
    passed = {case.split("::")[-1] for case in suite["workspace"]}
    board = (ROOT / "docs/roadmap/index.html").read_text(encoding="utf-8")
    tasks = json.loads(re.search(r'<script id="project-data"[^>]*>(.*?)</script>', board, re.S)[1])["tasks"]
    require({t["id"] for t in tasks} == set(range(1, 37)), "Incomplete roadmap")
    selected = {name for task in tasks for name in task["tests"]}
    require(len(selected) == 87 and selected <= passed, f"Missing tests {selected - passed}")
    for t in tasks:
        require(t["passed"] == t["tests"] and t["status"] == "done", f"Task {t['id']}")
    for stage in ("M2", "M3", "M4", "M5"):
        origin = load(f"{stage}/origin.json")
        result = load(f"{stage}/evidence/verified.json")
        require(origin["source_sha256"] == sha and origin["unchanged"], f"Source mismatch for {stage}")
        require(result["milestone"] == stage and result["summary"], f"Gate mismatch for {stage}")
        if stage == "M5":
            require(result["agent_callback"], "Missing independent agent")
    print(f"{len(tasks)} goals, {len(selected)} targets, {len(suite['workspace'])} workspace tests, {sha}")
    return sha


def frames(archive="M4"):
    base = DATA / archive
    summary = load(base / "evidence/bench-summary.json")
    total = 0
    for scene in ("high", "low"):
        for h in (1080, 1440):
            for cache in ("cold", "warm"):
                name = f"{scene}-{h}p-{cache}"
                folder = base / "evidence" / name
                r = load(folder / "report.json")
                require([r["scenario"], r["height"], r["cache"]] == [scene, h, cache], name)
                require(not any(r[k] for k in ("debug_layer", "gpu_validation", "sync_capture")), name)
                require(not r["adapter"]["is_software"] and r["build"]["profile"] == "release", name)
                require(r["diagnostic"]["id_match"] and r["diagnostic"]["max_rgb_error"] <= 1, name)
                with (folder / "frames.jsonl").open(encoding="utf-8") as stream:
                    rows = [json.loads(line) for line in stream]
                n = len(rows)
                require(n == r["sample_count"] and n >= 120, name)
                require(r["warmup_frames"] == (n if cache == "warm" else 0), name)
                total += n
                for i, row in enumerate(rows):
                    require(row["frame"] == rows[0]["frame"] + i and row["frequency"] > 0, name)
                    require(row["cpu_bytes"] <= r["cpu_budget"] and row["gpu_bytes"] <= r["gpu_budget"], name)
                    if scene == "low":
                        require(row["chunks"] <= 16, name)
                stats = r["stats"]
                for key in ("frame_ms", "cpu_ms", "gpu_ms"):
                    values = sorted(row[key] for row in rows)
                    for quantile in (50, 95, 99, 100):
                        k = f"p{quantile}" if quantile < 100 else "max"
                        expected = values[math.ceil(n * quantile / 100) - 1]
                        require(math.isclose(stats[key][k], expected), f"{name} {key} {k}")
                require(stats["missing_frames"] == sum(x["missing"] > 0 for x in rows), name)
                require(stats["slow_frames"] == sum(x["frame_ms"] > 16.67 for x in rows), name)
                require(stats["frame_ms"]["p99"] == summary[name]["p99_ms"], name)
                require(r["cpu_final"] == r["after_drain"]["pending"] == r["after_drain"]["uploading"] == 0, name)
                if scene == "high":
                    require(max(x["visible"] for x in rows) == r["instances"] == 10000, name)
                else:
                    asset = r["start_texture_reloaded"]
                    with (folder / "events.jsonl").open(encoding="utf-8") as stream:
                        events = [e for e in map(json.loads, stream) if e.get("asset") == asset]
                    ops = iter(e["op"] for e in events)
                    require(all(op in ops for op in ("read", "upload", "release", "read", "upload")), name)
                    require(all(e["completed"] >= e["fence"] for e in events if e["op"] == "release"), name)
    print(f"{archive}: 8 frame series, {total} real samples, timing distributions and reloads verified")


def snapshots():
    archive = DATA / "M5/evidence"
    summary = load(archive / "m5-summary.json")
    require(summary["driver"] == "agent_callback" and summary["verdict"] == "PASS", "Agent review")
    ids, proofs = set(), []
    for step in ("base", "layout", "repair", "full"):
        r = load(archive / f"{step}.json")
        moved = step == "layout"
        sid, view, pick = r["snapshot_id"], r["view"]["view_id"], r["pick"]
        ids.add(sid)
        require(pick["entity_id"] == "city_A" and not r["background"]["hit"], step)
        require(pick["effective_value"] == (260 if moved else 252), step)
        require(r["z"]["provenance"]["layer"] == "base_city", step)
        require(r["sun_angle_deg"] == ([35, 55] if step == "base" else [65, 42]), step)
        hits = r["overlap"]["hits"]
        require(r["overlap"]["complete"] and len(hits) == int(moved), step)
        if moved:
            require(hits[0]["overlap_extents"]["x"] == 0.5, step)
        folder = archive / "snapshots" / sid / "views" / view
        signature = [hashlib.sha256((folder / f).read_bytes()).digest()
                     for f in ("rgb.png", "entity_id.u32", "wireframe_bounds.png")]
        proofs.append((r["build"]["world_revision"], r["logic_hash"], signature))
    require(len(ids) == 4 and proofs[2] == proofs[3], "Replay differs from full rebuild")
    print("4 unique snapshots, edit and repair confirmed, full and incremental outputs identical")


def pictures(sha):
    quality = load("quality/comparison.json")
    require(quality["source_sha256"] == sha and len(quality["samples"]) == 10, "Quality comparison")
    comparison = load("inspection/compare.json")
    for name in BUFFERS:
        signature = hashlib.sha256((DATA / "inspection" / name).read_bytes()).hexdigest().upper()
        record = comparison[name]
        require(signature == record["indirect"] == record["reference"] and record["same"], name)
    for folder, (width, height, _) in PRESETS.items():
        r = load(f"{folder}/report.json")
        c = load(f"{folder}/channels.json")
        require((width, height) == (c["width"], c["height"]) and not r["debug_messages"], folder)
        require((DATA / folder / "rgb.png").is_file() and not r["draws"]["dropped"], folder)
    record, replay = load("viewport/check.json"), load("viewport/play.json")
    for key in ("frames", "tick", "channels", "sizes", "pose", "debug_messages"):
        require(record[key] == replay[key], f"Camera playback {key}")
    require(not replay["debug_messages"] and len(replay["channels"]) == 7, "DXGI")
    print(f"10 quality runs, {len(BUFFERS)} matching buffers, {replay['frames']} DXGI playback frames")


if __name__ == "__main__":
    source = cases()
    frames()
    if (DATA / "quality/parallel").is_dir():
        require(load("quality/parallel/origin.json")["source_sha256"] == source, "Second benchmark source")
        frames("quality/parallel")
    snapshots()
    pictures(source)
