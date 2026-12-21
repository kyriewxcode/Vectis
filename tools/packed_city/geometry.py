#!/usr/bin/env python3
"""Pack an indexed, static glTF 2.0 city for Vectis. Requires NumPy.

The scene must contain one translation-only root with a flat list of mesh
instances. Geometry uses external local buffers and metallic-roughness materials.
Texture compression and residency selection run separately.
"""

import argparse
import json
import math
import struct
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote

try:
    import numpy as np
except ImportError:
    np = None  # Keep command-line help available before dependencies are installed.


INSTANCE = struct.Struct("<3fI3fI3fI3fI3fIIIiI4I4f")
MATERIAL = struct.Struct("<12f12I")
NO_TEXTURE = 0xFFFFFFFF
OUTPUTS = (
    "vertices.bin", "indices.bin", "bindings.bin", "instances.bin",
    "materials.bin", "priority.bin", "geometry.json",
)
ATTRIBUTES = {"POSITION", "NORMAL", "TANGENT", "TEXCOORD_0", "TEXCOORD_1", "COLOR_0"}
IGNORED_ATTRIBUTES = {f"TEXCOORD_{i}" for i in range(2, 8)}
TYPES = {5121: "u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def index(value, size, label):
    check(type(value) is int and 0 <= value < size, f"invalid {label} index {value!r}")
    return value


def vector(values, length, label):
    data = np.asarray(values, dtype=np.float64)
    check(data.shape == (length,) and np.isfinite(data).all(), f"invalid {label}")
    return data


class Accessors:
    """Keep large source buffers mapped read-only. Only unpack one primitive at a time."""

    def __init__(self, doc, source, output):
        self.accessors = doc["accessors"]
        self.views = doc["bufferViews"]
        self.buffers = []
        targets = {(output / name).resolve() for name in OUTPUTS}
        for entry in doc["buffers"]:
            uri = unquote(entry["uri"])
            check(":" not in uri and not Path(uri).is_absolute(), "expected a local buffer URI")
            path = (source.parent / uri).resolve()
            check(path.is_relative_to(source.parent) and path not in targets,
                  f"buffer outside source directory or overlaps output: {uri}")
            length = entry["byteLength"]
            check(type(length) is int and 0 < length <= path.stat().st_size,
                  f"invalid buffer length: {uri}")
            self.buffers.append(np.memmap(path, mode="r", dtype="u1", shape=(length,)))

    def read(self, number, kind, components=(5126,), normalized=False):
        a = self.accessors[index(number, len(self.accessors), "accessor")]
        label = f"accessors[{number}]"
        component = a["componentType"]
        check(a["type"] == kind and component in components and "sparse" not in a
              and a.get("normalized", False) is normalized, f"{label}: unsupported format")
        view = self.views[index(a["bufferView"], len(self.views), "bufferView")]
        buf = self.buffers[index(view["buffer"], len(self.buffers), "buffer")]
        dtype = np.dtype(TYPES[component])
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[kind]
        row = dtype.itemsize * width
        start, size = view.get("byteOffset", 0), view["byteLength"]
        offset, count = a.get("byteOffset", 0), a["count"]
        stride = view.get("byteStride", row)
        check(all(type(v) is int and v >= 0 for v in (start, size, offset, count, stride))
              and count > 0 and start + size <= buf.size
              and (start + offset) % dtype.itemsize == 0
              and offset + (count - 1) * stride + row <= size, f"{label}: invalid byte range")
        if "byteStride" in view:
            check(kind != "SCALAR" and row <= stride <= 252 and stride % 4 == 0,
                  f"{label}: invalid byteStride")
        data = np.ndarray((count, width), dtype=dtype, buffer=buf, offset=start + offset,
                          strides=(stride, dtype.itemsize))
        if component == 5126:
            check(np.isfinite(data).all(), f"{label}: non-finite attribute")
        return data


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)


def oct10(v):
    """Two 10-bit octahedral coordinates, decoded in shaders/packed_vertex.hlsli."""
    xy = v[:, :2] / np.maximum(np.abs(v).sum(1)[:, None], 1e-8)
    xy = np.where(v[:, 2:3] < 0, (1 - np.abs(xy[:, ::-1])) * np.where(xy >= 0, 1, -1), xy)
    bits = np.rint((xy + 1) * 511.5).clip(0, 1023).astype("<u4")
    return bits[:, 0] | (bits[:, 1] << 10)


def pack_uv(uv):
    return np.ascontiguousarray(np.clip(uv, -65000, 65000), dtype="<f2").view("<u4").ravel()


def sum_by_vertex(tri, count, values):
    return np.stack([
        np.bincount(tri.ravel(), weights=np.repeat(axis, 3), minlength=count)
        for axis in values.T
    ], axis=1).astype("<f4")


def tangent_frame(p, tri, uv, normal, tangent):
    """Repair missing normals, reconstruct tangents and retain mirrored UV handedness."""
    bad = (normal * normal).sum(1) < 1e-12
    if bad.any() or tangent is None:
        a, b, c = p[tri].transpose(1, 0, 2)
        e1, e2 = b - a, c - a
    if bad.any():
        normal = normal.copy()
        normal[bad] = sum_by_vertex(tri, len(p), np.cross(e1, e2))[bad]
        normal[(normal * normal).sum(1) < 1e-15] = [0, 1, 0]
    normal = unit(normal)
    if tangent is not None:
        t, negative = tangent[:, :3], tangent[:, 3] < 0
    else:
        a, b, c = uv[tri].transpose(1, 0, 2)
        u, v = b - a, c - a
        hand = np.sign(u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1])[:, None]
        t = sum_by_vertex(tri, len(p), unit((e1 * v[:, 1:] - e2 * u[:, 1:]) * hand))
        bt = sum_by_vertex(tri, len(p), unit((e2 * u[:, :1] - e1 * v[:, :1]) * hand))
        negative = np.sum(np.cross(normal, t) * bt, axis=1) < 0
    t = t - normal * (t * normal).sum(1)[:, None]
    bad = (t * t).sum(1) < 1e-14
    if bad.any():
        axis = np.where(np.abs(normal[bad, 1:2]) < 0.95, [0, 1, 0], [1, 0, 0])
        t[bad] = np.cross(normal[bad], axis)
    return normal, t, negative


def pack_primitive(reader, primitive, segment, uv1_required, uv0_scale):
    attrs = primitive["attributes"]
    check(primitive.get("mode", 4) == 4 and not primitive.get("targets")
          and not primitive.get("extensions"), "expected static indexed triangles")
    extra = {a for a in attrs if a not in ATTRIBUTES and a not in IGNORED_ATTRIBUTES and not a.startswith("_")}
    check(not extra, f"unsupported attributes: {extra}")
    p = reader.read(attrs["POSITION"], "VEC3")
    ids = reader.read(primitive["indices"], "SCALAR", (5121, 5123, 5125))
    check(ids.size % 3 == 0 and ids.max() < len(p), "invalid triangle indices")
    tri = ids.reshape(-1, 3)

    def attribute(name, kind):
        values = reader.read(attrs[name], kind)
        check(len(values) == len(p), f"{name} count differs from POSITION")
        return values

    uv1 = attribute("TEXCOORD_1", "VEC2") if "TEXCOORD_1" in attrs else None
    check(uv1 is not None or not uv1_required, "missing required TEXCOORD_1")
    # Some static exports only provide TEXCOORD_1. Mirror it into the primary UV slot.
    uv = attribute("TEXCOORD_0", "VEC2") if "TEXCOORD_0" in attrs else uv1
    check(uv is not None, "expected TEXCOORD_0 or TEXCOORD_1")
    if uv0_scale is not None:
        uv = uv * uv0_scale
    n = attribute("NORMAL", "VEC3") if "NORMAL" in attrs else np.zeros_like(p)
    t = attribute("TANGENT", "VEC4") if "TANGENT" in attrs else None
    normal, tangent, negative = tangent_frame(p, tri, uv, n, t)
    records = np.empty((len(p), 8), "<u4")
    records[:, :3] = p.view("<u4")
    records[:, 3] = oct10(normal) | (negative.astype("<u4") << 20)
    records[:, 4] = oct10(tangent) | np.uint32(segment << 20)
    records[:, 5] = pack_uv(uv)
    records[:, 6] = pack_uv(uv1) if uv1 is not None else 0
    if "COLOR_0" in attrs:
        color = reader.read(attrs["COLOR_0"], "VEC4", (5121,), normalized=True)
        check(len(color) == len(p), "COLOR_0 count differs from POSITION")
        records[:, 7] = color.view("<u4").ravel()
    else:
        records[:, 7] = 0xFFFFFFFF
    acc = reader.accessors[attrs["POSITION"]]
    lo = vector(acc["min"], 3, "POSITION.min")
    hi = vector(acc["max"], 3, "POSITION.max")
    check((lo <= hi).all(), "invalid POSITION bounds")
    return records, tri, lo, hi


def pack_materials(doc, output):
    """Match the five texture/sampler pairs and bit flags of the DX12 Material struct."""
    usage = []
    with (output / "materials.bin").open("wb") as stream:
        for m in doc["materials"]:
            pbr = m.get("pbrMetallicRoughness", {})
            textures = [pbr.get("baseColorTexture"), pbr.get("metallicRoughnessTexture"),
                        m.get("normalTexture"), m.get("occlusionTexture"), m.get("emissiveTexture")]
            slots, uv_bits, references = [], 0, []
            for slot, tex in enumerate(textures):
                texture = NO_TEXTURE
                if tex is not None:
                    texture = index(tex["index"], len(doc["textures"]), "texture")
                    coord = index(tex.get("texCoord", 0), 2, "texCoord")
                    uv_bits |= coord << (slot * 2)
                    references.append((texture, 0 if slot == 0 else 38))
                slots.extend([texture, 0])
            flags = {"OPAQUE": 0, "MASK": 1, "BLEND": 4}[m.get("alphaMode", "OPAQUE")]
            if m.get("doubleSided"):
                flags |= 2
            emissive_strength = (
                m.get("extensions", {})
                .get("KHR_materials_emissive_strength", {})
                .get("emissiveStrength", 1.0)
            )
            check(
                isinstance(emissive_strength, (int, float))
                and math.isfinite(emissive_strength)
                and emissive_strength >= 0,
                "invalid emissiveStrength",
            )
            factors = [
                *vector(pbr.get("baseColorFactor", [1] * 4), 4, "baseColorFactor"),
                *(vector(m.get("emissiveFactor", [0] * 3), 3, "emissiveFactor") * emissive_strength),
                m.get("alphaCutoff", 0.5), pbr.get("metallicFactor", 1), pbr.get("roughnessFactor", 1),
                m.get("normalTexture", {}).get("scale", 1), m.get("occlusionTexture", {}).get("strength", 1),
            ]
            stream.write(MATERIAL.pack(*vector(factors, 12, "material factors"), *slots, uv_bits, flags))
            usage.append((uv_bits != 0, references))
    return usage


def pack_meshes(doc, reader, usage, output, scales):
    vertices = indices = 0
    bindings, draws, bounds = [], [], []
    with (output / "vertices.bin").open("wb", buffering=4 << 20) as vf, \
            (output / "indices.bin").open("wb", buffering=4 << 20) as ix:
        for mesh_id, mesh in enumerate(doc["meshes"]):
            base, first, offset = vertices, indices, len(bindings)
            lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
            check(1 <= len(mesh["primitives"]) <= 4096, f"mesh {mesh_id}: invalid primitive count")
            for segment, pr in enumerate(mesh["primitives"]):
                try:
                    material = index(pr["material"], len(usage), "material")
                    records, tri, low, high = pack_primitive(
                        reader, pr, segment, usage[material][0], scales.get(material))
                except (ValueError, KeyError, TypeError) as exc:
                    raise ValueError(f"mesh {mesh_id}, primitive {segment}: {exc}") from exc
                check((vertices + len(records)) * 32 <= 0xFFFFFFFF
                      and (indices + tri.size) * 4 <= 0xFFFFFFFF, "geometry exceeds DX12 buffer size")
                lo, hi = np.minimum(lo, low), np.maximum(hi, high)
                vf.write(records)
                ix.write(tri.astype("<u4") + (vertices - base))
                bindings.append(material)
                vertices += len(records)
                indices += tri.size
            draws.append((indices - first, first, base, offset))
            bounds.append((lo, hi))
            if (mesh_id + 1) % 500 == 0:
                print(f"Packed {mesh_id + 1} meshes, {vertices} vertices", flush=True)
    check(len(bindings) <= 4_000_000, "too many material bindings")
    np.asarray(bindings, dtype="<u4").tofile(output / "bindings.bin")
    return vertices, indices, bindings, draws, np.asarray(bounds)


def scene_instances(doc):
    check(doc["asset"]["version"] == "2.0", "expected glTF 2.0")
    for key in ("animations", "skins", "extensionsRequired"):
        check(not doc.get(key), f"{key} not supported in a packed static scene")
    check(len(doc["scenes"]) == 1 and doc.get("scene", 0) == 0
          and doc["scenes"][0]["nodes"] == [0], "expected one scene rooted at node 0")
    nodes = doc["nodes"]
    root = nodes[0]
    check(not ({"mesh", "matrix", "skin", "weights"} & root.keys())
          and root.get("rotation", [0, 0, 0, 1]) == [0, 0, 0, 1]
          and root.get("scale", [1, 1, 1]) == [1, 1, 1], "root must be translation-only")
    ids = root["children"]
    check(1 <= len(ids) <= 500_000 and len(ids) == len(nodes) - 1
          and all(type(i) is int and 0 < i < len(nodes) for i in ids)
          and len(set(ids)) == len(ids), "expected a flat list of unique mesh instances")
    for key in ("textures", "materials"):
        check(1 <= len(doc[key]) <= 200_000, f"invalid {key} count")
    meshes = []
    for i in ids:
        node = nodes[i]
        check(not ({"children", "matrix", "skin", "weights"} & node.keys()),
              f"node {i}: expected static mesh with translation, rotation and scale")
        meshes.append(index(node["mesh"], len(doc["meshes"]), "mesh"))

    def transforms(key, default):
        values = np.asarray([nodes[i].get(key, default) for i in ids], dtype=np.float64)
        check(values.shape == (len(ids), len(default)) and np.isfinite(values).all(),
              f"invalid {key} data")
        return values

    pos = transforms("translation", [0, 0, 0]) + vector(root.get("translation", [0] * 3), 3, "root")
    scale = transforms("scale", [1, 1, 1])
    q = transforms("rotation", [0, 0, 0, 1])
    lengths = np.linalg.norm(q, axis=1, keepdims=True)
    check((lengths > 1e-12).all() and (scale > 0).all(), "zero-length quaternion or nonpositive scale")
    q /= lengths
    x, y, z, w = q.T
    rotation = np.stack([
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ], axis=1).reshape(-1, 3, 3)
    return ids, np.asarray(meshes), pos, scale, q, rotation * scale[:, None, :]


def pack_instances(output, instances, bounds, draws, focus):
    ids, meshes, pos, scale, q, transform = instances
    lo, hi = bounds[meshes].transpose(1, 0, 2)
    center = pos + np.einsum("ijk,ik->ij", transform, (lo + hi) / 2)
    ext = np.einsum("ijk,ik->ij", np.abs(transform), (hi - lo) / 2)
    with (output / "instances.bin").open("wb") as stream:
        for i, mesh_id in enumerate(meshes):
            count, first, base, offset = draws[mesh_id]
            stream.write(INSTANCE.pack(
                *pos[i], 0, *scale[i], ids[i], *center[i], offset, *ext[i], 0,
                1, 1, 1, 0, count, first, base, 0, 0, 0, 0, 0, *q[i],
            ))
    if not focus:
        focus = [((center - ext).min(0) + (center + ext).max(0)) / 2]
    distances = np.full(len(draws), 1e10)
    for point in focus:
        delta = np.abs(center - vector(point, 3, "focus")) - ext
        np.minimum.at(distances, meshes, np.linalg.norm(np.maximum(0, delta), axis=1))
    return distances


def pack(source, output, focus=None, uv0_scales=None):
    source, output = source.resolve(), output.resolve()
    check(all(math.isfinite(c) for xyz in focus or () for c in xyz), "focus coordinates must be finite")
    check(source.suffix.lower() == ".gltf", "expected a .gltf input")
    doc = json.loads(source.read_bytes())
    instances = scene_instances(doc)
    for tex in doc["textures"]:
        if "sampler" in tex:
            samplers = doc.get("samplers", [])
            sampler = samplers[index(tex["sampler"], len(samplers), "sampler")]
            check(sampler.get("magFilter", 9729) == 9729 and sampler.get("minFilter", 9987) == 9987
                  and sampler.get("wrapS", 10497) == sampler.get("wrapT", 10497) == 10497,
                  "packed textures require linear trilinear filtering and repeat wrapping")
    scales = {}
    for material, u, v in uv0_scales or ():
        mid = index(int(material), len(doc["materials"]), "material")
        scale = vector([u, v], 2, "UV0 scale")
        check(mid not in scales and (scale > 0).all(), "expected one positive UV0 scale per material")
        scales[mid] = scale.astype("<f4")
    reader = Accessors(doc, source, output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".geometry-") as tmp:
        stage = Path(tmp)
        usage = pack_materials(doc, stage)
        vertices, indices, bindings, draws, bounds = pack_meshes(doc, reader, usage, stage, scales)
        distances = pack_instances(stage, instances, bounds, draws, focus)
        priority = np.full(len(doc["textures"]), 1e10, dtype="<f8")
        for i, mesh in enumerate(doc["meshes"]):
            for pr in mesh["primitives"]:
                for texture, penalty in usage[pr["material"]][1]:
                    priority[texture] = min(priority[texture], distances[i] + penalty)
        priority.tofile(stage / "priority.bin")
        ids, meshes = instances[:2]
        report = {
            "meshes": len(draws), "vertices": vertices, "triangles": indices // 3,
            "instances": len(ids), "drawn": sum(draws[i][0] // 3 for i in meshes),
            "textures": len(priority), "materials": len(usage), "bindings": len(bindings),
        }
        (stage / "geometry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        for name in OUTPUTS:  # Publish counts last, after all payloads have been validated.
            (stage / name).replace(output / name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_gltf", metavar="INPUT_GLTF", type=Path)
    parser.add_argument("output_dir", metavar="OUTPUT_DIR", type=Path)
    parser.add_argument("--focus", metavar=("X", "Y", "Z"), nargs=3, action="append", type=float,
                        help="Prioritize textures near a world point. Repeat for multiple points. "
                             "Defaults to the center of the scene bounds.")
    parser.add_argument("--uv0-scale", metavar=("MATERIAL", "U", "V"), nargs=3, action="append",
                        help="Optional primary UV repeat multipliers by material index. Repeatable.")
    args = parser.parse_args()
    if np is None:
        parser.error("geometry.py requires NumPy (python -m pip install numpy)")
    try:
        with np.errstate(over="raise", invalid="raise"):
            report = pack(args.input_gltf, args.output_dir, args.focus, args.uv0_scale)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError,
            ArithmeticError, struct.error) as exc:
        parser.error(str(exc))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
