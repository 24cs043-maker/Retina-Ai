import json, unittest
from pathlib import Path
import numpy as np
from PIL import Image
from utils.grading31 import load, score, heads, sha, MANIFEST, OPTIONS31
from utils.blend31 import CONFIG, KEYS, OPTIONS
from utils.encoder31 import WEB, DIR
from utils.imaging import screen
from utils.verify31 import select, limit


class Release31(unittest.TestCase):
    def test_bind(self):
        with self.assertRaises(ValueError):
            load("changed")
        d, w = load(sha(MANIFEST))
        self.assertEqual(d["train"], 6933)
        self.assertEqual(d["val"], 1357)
        self.assertEqual(set(d["rules"]), set(OPTIONS31))
        a = heads(np.zeros((2, 3439)), w)
        self.assertEqual(a.shape, (2, 10, 5))
        for r in d["rules"].values():
            np.testing.assert_allclose(score(a, r).sum(1), 1.0)

    def test_cross(self):
        d = json.loads(CONFIG.read_text())
        self.assertEqual(d["new"], sha(MANIFEST))
        self.assertEqual(d["keys"], KEYS)
        for rule in d["rules"].values():
            self.assertAlmostEqual(sum(rule["mix"]), 1)
            self.assertTrue(all(v > 0 for v in rule["mix"]))

    def test_reject(self):
        for m in [*OPTIONS31, *OPTIONS]:
            case = screen({"Right": Image.new("RGB", (350, 350))}, study=m)
            self.assertIsNone(case["eyes"]["Right"]["grade"])

    def test_budget(self):
        lab = np.array([[1, 0, 2, 0, 3, 0, 4]], dtype="int32")
        f = np.zeros((4, 5))
        s = np.array([0.9, 0.6, 0.5, 0.4])
        self.assertEqual(select(lab, f, s, [0, 0, 0]).sum(), 4)
        self.assertEqual(limit(lab, f, s, [0, 0, 0], None, 1).sum(), 3)

    def test_inputs(self):
        d = json.loads((WEB / "weights/manifest.json").read_text())
        for k, v in d.items():
            path = WEB.parent / "browser-models" / (k + ".onnx")
            self.assertEqual(path.stat().st_size, v["bytes"])
            self.assertEqual(sha(path), v["sha256"])

    def test_counts(self):
        a = json.loads((DIR / "cross.json").read_text())["test"]
        for key in OPTIONS:
            matrix = sum(np.array(r[key]["cm"]) for k, r in a.items() if k != "all")
            self.assertEqual(matrix.sum(), 5242)
            np.testing.assert_array_equal(matrix, a["all"][key]["cm"])

    def test_public(self):
        self.assertFalse(
            any(
                p.suffix in [".onnx", ".keras", ".npz", ".key", ".db", ".ubj"]
                for p in WEB.rglob("*")
            )
        )
        rows = json.loads((WEB / "bench.json").read_text())
        self.assertEqual(rows["lesions"][1][-1], 3079)
        self.assertEqual(len(rows["grading"]), 8)
