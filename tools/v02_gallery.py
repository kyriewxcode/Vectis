"""Package the recorded DX12 output without re-encoding or resampling it."""
from __future__ import annotations
import argparse
import base64
import hashlib
import json
from pathlib import Path

VIEWS = [
    ("district", "中心街区", "远处屋顶与密集街区的轮廓"),
    ("facade", "玻璃幕墙", "窗面倒影和遮挡物投下的阴影"),
    ("street", "街道视角", "立柱、阳台与路口的明暗变化"),
    ("clouds", "云层", "城市上空的体积云与日照"),
    ("dawn", "晨光", "低角度日光下的城市天际线"),
]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    report = json.loads((opts.folder / "verified.json").read_bytes())
    images = []
    for key, title, description in VIEWS:
        evidence = report["gallery"][key]
        frame = evidence["draws"]
        folder = opts.folder / key
        raw = (folder / "rgb.png").read_bytes()
        if hashlib.sha256(raw).hexdigest() != evidence["rgb"]:
            raise ValueError(f"Image changed after verification: {key}")
        meta = json.loads((folder / "report.json").read_bytes())
        mesh = frame["mesh"]
        item = dict(title=title, description=description, sun=meta["sun"],
                    count=mesh["meshlets"], culled=mesh["culled"], triangles=mesh["triangles"],
                    rgb=base64.b64encode(raw).decode("ascii"))
        if evidence.get("id_depth_normal_equal"):
            reference = opts.folder / (key + "-indexed") / "rgb.png"
            item["reference"] = base64.b64encode(reference.read_bytes()).decode("ascii")
        images.append(item)
    data = json.dumps(dict(views=images, gpu=report["adapter"]["name"]),
                      ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    template = Path(__file__).with_name("v02_gallery.html").read_text(encoding="utf-8")
    with opts.out.open("x", encoding="utf-8") as f:
        f.write(template.replace("/*CAPTURES*/", data))


if __name__ == "__main__":
    main()
