import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import audit_materials as audit


class AuditTests(unittest.TestCase):
    def test_rectangular_texture_and_stretch(self):
        pos = np.array([[[0, 0, 0], [4, 0, 0], [0, 0, 1]]], dtype=float)
        uv = np.array([[[[0, 0], [0, 0]], [[1, 0], [0, 0]], [[0, 1], [0, 0]]]])
        area, current, other, stretch = audit.measure(
            pos, uv, np.array([[128, 512]]), np.array([0]))
        self.assertEqual((area[0], current[0], other[0], stretch[0]), (2, 128, 0, True))
        _, current, other, stretch = audit.measure(
            pos, uv, np.array([[128, 512]]), np.array([1]))
        self.assertEqual((current[0], other[0], stretch[0]), (0, 128, False))

    def test_two_scaled_instances_and_detail_profile(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            counts = dict(materials=1, instances=2, bindings=1, triangles=1,
                          vertices=3, textures=2, drawn=2)
            (root / "geometry.json").write_text(json.dumps(counts))
            vertices = np.zeros((3, 8), dtype="<u4")
            vertices.view("<f4")[1, 0] = 4
            vertices.view("<f4")[2, 1] = 4
            uv = vertices[:, 5:7].view("<f2")
            uv[1, [0, 2]] = 1/16, 1
            uv[2, [1, 3]] = 1/16, 1
            vertices.tofile(root / "vertices.bin")
            np.array([0, 1, 2], "<u4").tofile(root / "indices.bin")
            np.array([0], "<u4").tofile(root / "bindings.bin")
            mat = np.zeros(24, "<u4")
            mat[16] = 1
            mat.tofile(root / "materials.bin")
            inst = np.zeros((2, 32), "<u4")
            inst[:, 7] = [10, 20]
            inst[:, 20] = 3
            inst.view("<f4")[:, 31] = 1
            inst.view("<f4")[:, 4:7] = [[1, 1, 1], [2, 2, 2]]
            inst.tofile(root / "instances.bin")
            length = audit.mip_bytes(1024, 1024)
            texture = root / "test.bc7"
            texture.write_bytes(bytes(length))
            index = root / "textures.json"
            index.write_text(json.dumps([[i, texture.name, 1024, 1024, 0, length, 1-i]
                                         for i in range(2)]))
            row = audit.report(root, index, [])["materials"][0]
            self.assertEqual((row["red_m2"], row["alternate_m2"]), (40, 40))
            self.assertEqual((row["density"], row["alternate"]), (8, 128))
            profile = [dict(material=0, base=0, normal=1)]
            row = audit.report(root, index, profile)["materials"][0]
            self.assertEqual((row["red_m2"], row["uv"], row["area_m2"]), (0, 1, 40))
            scaled = [dict(material=0, base=0, normal=1, uv0_scale=16)]
            row = audit.report(root, index, scaled, dict(instances=2, excluded=[20]))["materials"][0]
            self.assertEqual((row["red_m2"], row["uv"], row["area_m2"]), (0, 0, 8))
            with self.assertRaises(ValueError):
                audit.report(root, index, [dict(material=0, base=1, normal=0)])
            texture.write_bytes(b"short")
            self.assertEqual(len(audit.report(root, index, [])["issues"]), 2)


if __name__ == "__main__":
    unittest.main()
