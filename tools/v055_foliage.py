"""Local look development for Emerald Square Day's pale street tree canopies."""

import re


_LEAF = re.compile(r"(JapaneseMapleLeaf_[12]|EuropeanLindenLeaf(?:_2)?)\.DoubleSided[0-9]*")


def _image_name(data, slot):
    texture = data["textures"][slot["index"]]
    uri = data["images"][texture["source"]].get("uri", "")
    return uri.replace("\\", "/").rsplit("/", 1)[-1]


def apply(data: dict) -> int:
    """Adjust stock leaf bindings in place and return the number changed."""
    changed = 0
    for material in data.get("materials", []):
        match = _LEAF.fullmatch(material.get("name", ""))
        if not match or material.get("alphaMode") != "MASK" or not material.get("doubleSided"):
            continue
        pbr = material.get("pbrMetallicRoughness", {})
        color = pbr.get("baseColorTexture")
        mr = pbr.get("metallicRoughnessTexture")
        if not color or not mr or pbr.get("baseColorFactor", [1] * 4) != [1] * 4:
            continue
        if pbr.get("roughnessFactor", 1) != 1 or pbr.get("metallicFactor", 1) != 1:
            continue
        stem = match[1]
        if (_image_name(data, color) != f"{stem}_BaseColor.png"
                or _image_name(data, mr) != f"{stem}_Specular.png"):
            continue

        # These four 16x16 MR maps are constant (G=189, B=0). A roughness
        # multiplier cannot raise 189/255 to 0.90, so use equivalent scalar
        # metalness and a rougher surface without editing shared textures.
        del pbr["metallicRoughnessTexture"]
        pbr["metallicFactor"] = 0.0
        pbr["roughnessFactor"] = 0.90
        # Linear tint for the yellow-green albedo. Keep mask coverage intact.
        pbr["baseColorFactor"] = [0.64, 0.86, 0.68, 1.0]
        changed += 1
    return changed
