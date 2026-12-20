#!/usr/bin/env python3
"""Compare two single-view Vectis captures without rendering or third-party packages.

Usage: python tools/verify_v055.py BASELINE CANDIDATE [--strict-lighting]
The baseline may have no occlusion. The candidate must show varying surface AO.
"""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path


def read_channel(view, name, expected_bytes):
    path = view / name
    data = path.read_bytes()
    if len(data) != expected_bytes:
        raise ValueError(f"{path} has {len(data)} bytes, expected {expected_bytes}")
    return data


def ao_stats(view, ids, pixels):
    raw = read_channel(view, "ao.f32", pixels * 4)
    covered = occluded = below_099 = below_090 = 0
    low, high, total = 1.0, 0.0, 0.0
    # entity_id == 0 marks uncovered pixels. Their zero AO is not a shadow.
    samples = zip(struct.iter_unpack("<I", ids), struct.iter_unpack("<f", raw))
    for index, ((entity,), (ao,)) in enumerate(samples):
        if not 0.0 <= ao <= 1.0 or (entity == 0 and ao != 0.0):
            raise ValueError(f"{view} invalid AO {ao} at pixel {index}, entity {entity}")
        if not entity:
            continue
        covered += 1
        total += ao
        if ao < low:
            low = ao
        if ao > high:
            high = ao
        occluded += ao < 1.0
        below_099 += ao < 0.99
        below_090 += ao < 0.90
    if not covered:
        raise ValueError(f"{view} has no covered pixels")
    return {
        "covered": covered, "min": low, "mean": total / covered, "max": high,
        "occluded_lt_1": occluded, "lt_0.99": below_099, "lt_0.90": below_090,
    }


def inspect(root):
    matches = [p for p in root.rglob("rgb.png") if p.is_file()]
    if len(matches) != 1:
        raise ValueError(f"{root} expected exactly one rgb.png, found {len(matches)}")
    view = matches[0].parent
    snapshot = json.loads((view.parent.parent / "snapshot.json").read_bytes())
    channels = json.loads((view / "channels.json").read_bytes())
    draws = json.loads((view / "draws.json").read_bytes())
    records = snapshot["views"]
    if len(records) != 1 or records[0]["view_id"] != view.name:
        raise ValueError(f"{view} does not match a single snapshot view")
    record = records[0]
    if snapshot["debug_layer_messages"] != []:
        raise ValueError(f"{view} DX12 debug messages: {snapshot['debug_layer_messages']}")
    if record["render_path"]["dxr"] is not True:
        raise ValueError(f"{view} DXR inactive: {record['render_path']}")
    instances = draws["telemetry"]["dxr"]["instances"]
    if type(instances) is not int or instances <= 0:
        raise ValueError(f"{view} no DXR instances")
    size = (channels["width"], channels["height"])
    if any(type(n) is not int or n <= 0 for n in size) or size != (record["width"], record["height"]):
        raise ValueError(f"{view} invalid or inconsistent dimensions {size}")
    camera = channels["camera"]
    if not isinstance(camera, dict) or not camera:
        raise ValueError(f"{view} missing camera")
    pixels = size[0] * size[1]
    ids = read_channel(view, "entity_id.u32", pixels * 4)
    direct = read_channel(view, "direct.f32x4", pixels * 16)
    return {
        "view": str(view), "size": size, "camera": camera,
        "source_camera": record.get("perspective_camera") or record["camera"],
        "dxr_instances": instances, "debug_messages": 0,
        "rtao_radius": draws.get("rtao_radius"), "ibl_intensity": draws.get("ibl_intensity", 1.0),
        "ao": ao_stats(view, ids, pixels),
        "direct_sha256": hashlib.sha256(direct).hexdigest(),
        "entity_id_sha256": hashlib.sha256(ids).hexdigest(),
    }


def compare(baseline, candidate, strict):
    errors = []
    if any(baseline[k] != candidate[k] for k in ("size", "camera", "source_camera")):
        errors.append("camera or resolution mismatch")
    ao = candidate["ao"]
    if not ao["occluded_lt_1"] or ao["min"] == ao["max"]:
        errors.append("candidate lacks varying surface occlusion")
    same = {}
    for name in ("direct", "entity_id"):
        key = name + "_sha256"
        same[name] = baseline[key] == candidate[key]
        if strict and not same[name]:
            errors.append(f"{name} SHA256 changed")
    return {
        "baseline": baseline, "candidate": candidate, "strict_lighting": strict,
        "same_sha256": same, "errors": errors, "passed": not errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--strict-lighting", action="store_true",
                        help="fail if raw direct lighting or entity IDs changed")
    args = parser.parse_args()
    try:
        result = compare(inspect(args.baseline), inspect(args.candidate), args.strict_lighting)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"verify_v055 failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
