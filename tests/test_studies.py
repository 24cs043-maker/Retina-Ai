import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
from utils import studies
from utils.imaging import digest, cached_model
from utils.coordination import room_link
from utils.district import staffing
from utils.language import STRINGS
from utils.reports_v2 import LANG
from tools.fetch_public import fetch, MANIFEST
from tools.bridge import inspect_image


class Studies(unittest.TestCase):
    def test_navigation_languages(self):
        for row in STRINGS.values():
            self.assertEqual(set(row), set(LANG))
            self.assertTrue(all(row.values()))

    def test_district_load(self):
        self.assertEqual(
            staffing(120000, 250, 8, 4, 0.08, 0.85), dict(stations=11, doctors=5)
        )
        with self.assertRaises(ValueError):
            staffing(200, 5, 3, 4, 0.1, 0)

    def test_video_service(self):
        code = "a" * 32
        self.assertEqual(
            room_link("https://example.invalid/rooms/", code),
            "https://example.invalid/rooms/" + code,
        )
        for url in (
            "http://example.invalid",
            "javascript:example",
            "https://user@example.invalid",
        ):
            with self.assertRaises(ValueError):
                room_link(url, code)

    def test_bridge(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "invalid fundus image.png"
            Image.new("RGB", (240, 240)).save(p)
            r = json.loads(inspect_image(p, "Right"))
            self.assertIsNone(r["eyes"]["Right"]["grade"])
            self.assertNotIn("layers", r["eyes"]["Right"])
            with self.assertRaises(ValueError):
                inspect_image(p, "Both")

    def test_offline_source_integrity(self):
        self.assertEqual(len(json.loads(MANIFEST.read_text())), 103)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "file"
            item = dict(name="file", bytes=1, sha256=hashlib.sha256(b"x").hexdigest())
            p.write_bytes(b"x")
            fetch(Path(d), item, True)
            p.write_bytes(b"y")
            with self.assertRaises(ValueError):
                fetch(Path(d), item, True)

    def test_segmenters(self):
        for task in ["vessels", "lesions", "disc"]:
            masks, card = studies.predict_mask(Image.new("RGB", (252, 243)), task)
            self.assertEqual(list(masks), card["channels"])
            self.assertTrue(all(m.shape == (243, 252) for m in masks.values()))
            ids = sum(card["split"].values(), [])
            self.assertEqual(len(ids), len(set(ids)))
            self.assertFalse(card["validated"])

    def test_uci_baseline(self):
        from tools.tabular import predict

        data = json.loads((studies.ROOT / "uci.json").read_text())
        self.assertAlmostEqual(
            float(predict([data["mean"]])[0]), 1 / (1 + np.exp(-data["bias"]))
        )
        with self.assertRaises(ValueError):
            predict([[np.nan] * 19])

    def test_graders(self):
        for path in [studies.GRADER, studies.MIXED]:
            meta = json.loads(path.with_name("grader_metadata.json").read_text())
            self.assertFalse(meta["clinical_validation"])
            self.assertEqual(digest(path), meta["sha256"])
            model = cached_model(path, meta["sha256"])
            y = model(np.zeros((1, 224, 224, 3), np.float32), training=False).numpy()
            self.assertEqual(y.shape, (1, 5))
            self.assertAlmostEqual(y.sum(), 1.0, places=5)

    def test_recorded_counts(self):
        data = json.loads((studies.MIXED.parent / "comparison.json").read_text())
        for group, n in (("retina", 400), ("idrid", 102)):
            for record in data[group].values():
                cm = np.array(record["confusion_matrix"])
                self.assertEqual(cm.sum(), n)
                self.assertAlmostEqual(cm.trace() / n, record["accuracy"])
        self.assertEqual(
            np.array(data["idrid"]["mixed"]["confusion_matrix"])[:, 1].sum(), 0
        )
