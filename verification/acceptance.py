"""Independent checks for the Vectis M0 shader and M1 MCP contract. Run through review.py."""
from pathlib import Path
import itertools
import json
import shutil
import subprocess
import threading


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def triangle(exe, root, tmp):
    """Use only disposable shader copies and PNGs."""
    source = root / "shaders/m0"
    trial = tmp / "shaders"
    shutil.copytree(source, trial)
    shader = trial / "triangle.hlsl"
    old = shader.read_text(encoding="utf-8")
    png = tmp / "triangle.png"

    def render(*flags):
        proc = subprocess.run(
            [exe, "--json", "--adapter", "warp", *flags, "render-triangle",
             "--width", "128", "--height", "128", "--shader-dir", trial, "--output", png],
            cwd=root, capture_output=True, encoding="utf-8", errors="replace", timeout=80)
        return proc.returncode, proc.stdout, proc.stderr

    rc, out, err = render()
    require(rc == 0 and json.loads(out)["all_checks_passed"] and png.exists(), err or out)
    good = png.read_bytes()
    errors = []
    for name, needle, replacement in [
        ("flip", "float4(v.position_ndc, 0.5, 1.0)",
         "float4(v.position_ndc.x, -v.position_ndc.y, 0.5, 1.0)"),
        ("green", "return albedo.Sample(samp, input.uv);",
         "return float4(0.0, 1.0, 0.0, 1.0);"),
    ]:
        require(old.count(needle) == 1, f"{name}: shader changed, update the mutation explicitly")
        shader.write_text(old.replace(needle, replacement), encoding="utf-8")
        png.write_bytes(good)
        rc, out, err = render()
        if not rc or "VERIFICATION_FAILED" not in err + out:
            errors.append(f"{name}: expected VERIFICATION_FAILED, exit={rc}, {err[:200]}")
        if not png.exists() or png.read_bytes() != good:
            errors.append(f"{name}: previous good PNG was lost or overwritten")
    shader.write_text(old, encoding="utf-8")
    rc, out, err = render("--no-debug-layer", "--gbv")
    if not rc or not any(x in err + out for x in ("INVALID_ARGUMENT", "--gbv", "--no-debug-layer")):
        errors.append(f"conflicting validation options: expected explicit rejection, exit={rc}")
    require(not errors, " / ".join(errors))


def mcp(exe, root, tmp):
    """Exercise an actual persistent MCP process with only a copy of cross_chunk_edit."""
    example = tmp / "city"
    shutil.copytree(root / "examples/cross_chunk_edit", example)
    build = str(tmp / "baked")
    snapshots = str(tmp / "snapshots")
    edit = example / "layers/props_override.vlayer"
    original = edit.read_bytes()
    proc = subprocess.Popen([exe], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, encoding="utf-8")
    timer = threading.Timer(120, proc.kill)
    timer.start()
    seq = itertools.count(1)

    def rpc(method, params, notify=False):
        data = {"jsonrpc": "2.0", "method": method, "params": params}
        if not notify:
            data["id"] = next(seq)
        proc.stdin.write(json.dumps(data) + "\n")
        proc.stdin.flush()
        if notify:
            return None
        response = json.loads(proc.stdout.readline())
        require(response.get("id") == data["id"] and "result" in response, str(response)[:500])
        return response["result"]

    def call(tool, **kwargs):
        r = rpc("tools/call", {"name": tool, "arguments": kwargs})
        require(not r.get("isError"), str(r)[:600])
        return r["structuredContent"]

    camera = {"position": {"x": 256, "y": 50, "z": 128},
              "forward": {"x": 0, "y": -1, "z": 0}, "up": {"x": 0, "y": 0, "z": -1},
              "ortho_width": 24, "ortho_height": 24, "near_plane": 1, "far_plane": 100}
    try:
        rpc("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                           "clientInfo": {"name": "vectis-review", "version": "1"}})
        rpc("notifications/initialized", {}, True)
        tools = {x["name"] for x in rpc("tools/list", {})["tools"]}
        require({"vectis_build", "vectis_session_run", "vectis_pick"} <= tools, "missing MCP tools")
        hashes = []
        for phase in ("base", "move", "undo"):
            if phase == "move":
                edit.write_bytes(original + b'\noverride "building_a" {\n    position x=260.0\n}\n')
            if phase == "undo":
                edit.write_bytes(original)
            revision = call("vectis_build", world_file=str(example / "world.vworld"), build_dir=build)
            result = call("vectis_session_run", build_dir=build, snapshot_root=snapshots,
                          world_revision=revision["world_revision"], seed=42, target_tick=300,
                          mode="replay", adapter={"mode": "warp"},
                          spatial_query={"kind": "overlap_all"},
                          views=[{"name": "top", "width": 512, "height": 512,
                                  "camera": camera, "channels": ["rgb", "entity_id"]}])
            snap, query = result["snapshot"], result["spatial_result"]
            require(snap["tick"] == 300 and snap["world_revision"] == revision["world_revision"],
                    f"{phase}: stale run")
            require(query["complete"] and query["snapshot_id"] == snap["snapshot_id"],
                    f"{phase}: incomplete or unrelated query")
            hits = query["hits"]
            if phase == "move":
                require(len(hits) == 1 and hits[0]["overlap_extents"]["x"] == 0.5, str(hits))
            else:
                require(not hits, str(hits))
            hashes.append(snap["logic_hash"])
            for x in [170, 341]:
                pick = call("vectis_pick", snapshot_root=snapshots, snapshot_id=snap["snapshot_id"],
                            view_id=snap["views"][0]["view_id"], x=x, y=256, field_path="position.x")
                want = x == (341 if phase == "move" else 170)
                require(pick["hit"] == want, f"{phase}: pixel x={x}, hit={pick['hit']}")
                if want:
                    layer = "props_override" if phase == "move" else "base_city"
                    require(pick["entity_id"] == "building_a" and
                            pick["provenance"]["layer"] == layer and
                            pick["effective_value"] == (260 if phase == "move" else 252)
                            and not pick["source_stale"], f"{phase}: wrong identity or provenance")
            print(f"MCP {phase}: tick=300, Q/P OK, overlap pairs={len(hits)}, hash={hashes[-1][:12]}")
        require(hashes[0] == hashes[2] and hashes[0] != hashes[1], "logic did not revert correctly")
    finally:
        timer.cancel()
        proc.stdin.close()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        proc.stdout.close()
