"""Rebuild the V0.55 street lookdev scene, keeping ORCA source data read-only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "out/v055"
ASSETS = OUT / "assets"
EXAMPLE = ROOT / "examples/emerald_square"
DAY = ROOT / "artifacts/emerald_square/gltf/EmeraldSquare_Day.gltf"
# Poly Haven, CC0. https://polyhaven.com/a/asphalt_02 (Rob Tuytel)
# https://polyhaven.com/a/pretville_street (Dimitrios Savva, Jarod Guest)
FILES = {
    "Textures/png/4k/asphalt_02/asphalt_02_diff_4k.png": "4ae49860c0323b7dc123b3e4e63d1d63b4bcd812ea70720f578e18f996556860",
    "Textures/png/4k/asphalt_02/asphalt_02_nor_gl_4k.png": "ab7e53a881eed0fb97fd8b7940fb5e3d5396e76623f823c054710b2701de63ae",
    "Textures/png/4k/asphalt_02/asphalt_02_arm_4k.png": "967cddfeaa065e6a2599fe28990052dc2418ed91cbd536f384c413ec980ac417",
    "HDRIs/hdr/4k/pretville_street_4k.hdr": "044bc4c7ccd63ce7e0c29ef7c45b8204eba43babccc24e738ee8134156dc64c3",
}


def fetch():
    ASSETS.mkdir(parents=True, exist_ok=True)
    for key, digest in FILES.items():
        dest = ASSETS / Path(key).name
        if not dest.exists():
            req = urllib.request.Request("https://dl.polyhaven.org/file/ph-assets/" + key,
                                         headers={"User-Agent": "Vectis/0.55 (street lookdev)"})
            tmp = dest.with_suffix(".part")
            with urllib.request.urlopen(req, timeout=90) as response, tmp.open("wb") as f:
                shutil.copyfileobj(response, f)
            if hashlib.sha256(tmp.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Unexpected Poly Haven download: {key}")
            tmp.replace(dest)
        elif hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid local asset: {dest}")


def relative(path):
    return Path(os.path.relpath(path, OUT)).as_posix()


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2), encoding="utf-8")


def road_materials(source):
    data = json.loads(source.read_text(encoding="utf-8"))
    channels = {"Road_BaseColor.png": "diff", "Road_Normal.png": "nor_gl",
                "Road_Specular.png": "arm"}
    for item in data["buffers"] + data["images"]:
        name = Path(item["uri"]).name
        item["uri"] = (f"assets/road_{channels[name]}.png" if name in channels
                       else relative(source.parent / item["uri"]))
    count = 0
    for m in data["materials"]:
        if re.fullmatch("Road[0-9]*", m["name"]):
            arm = m["pbrMetallicRoughness"]["metallicRoughnessTexture"]["index"]
            if data["images"][data["textures"][arm]["source"]]["uri"] != "assets/road_arm.png":
                raise ValueError("Unexpected road material layout")
            m["occlusionTexture"] = {"index": arm}
            count += 1
    if count != 6:
        raise ValueError(f"Expected six Emerald Square Day road bindings, got {count}")
    save("street.gltf", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-atlas", action="store_true")
    args = parser.parse_args()
    if not DAY.exists():
        raise FileNotFoundError(f"Prepare the V0.5 Emerald Square source first: {DAY}")
    fetch()
    if not args.reuse_atlas:
        subprocess.run(["cargo", "run", "--locked", "--release", "-p", "vectis-baker",
                        "--example", "v055_road"], cwd=ROOT, check=True)
    road_materials(DAY)
    layer = (EXAMPLE / "layers/base_day.vlayer").read_text(encoding="utf-8")
    layer = layer.replace("../../artifacts/emerald_square/gltf/EmeraldSquare_Day.gltf", "street.gltf")
    (OUT / "street.vlayer").write_text(layer, encoding="utf-8")
    world = (EXAMPLE / "world_day.vworld").read_text(encoding="utf-8")
    world = world.replace("layers/base_day.vlayer", "street.vlayer")
    (OUT / "street.vworld").write_text(world, encoding="utf-8")
    views = json.loads((EXAMPLE / "views_day.json").read_text(encoding="utf-8"))
    view = next(v for v in views if v["name"] == "central_plaza")
    view.update(channels=["rgb", "entity_id"], extra_channels=[
        "ao", "ambient", "direct", "reflection", "shadow_mask"])
    save("views.json", [view])


if __name__ == "__main__":
    main()
