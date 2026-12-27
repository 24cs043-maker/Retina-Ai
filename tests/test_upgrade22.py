import json
import unittest
import numpy as np
from PIL import Image
from tools.objects22 import matches
from utils.red_lesions import filter_regions, CHANNELS
from utils.imaging import mirror_prediction, digest, cached_model
from utils.studies import ROOT, MULTI, SPATIAL, detail_masks, card
from utils.benchmarks22 import load_tables


class StudyTests(unittest.TestCase):
    def test_overlap_matching(self):
        y = np.zeros((20, 20), bool)
        y[1:4, 1:4] = True
        y[1:4, 10:13] = True
        p = np.zeros_like(y)
        p[1:4, 1:13] = True
        np.testing.assert_array_equal(matches(p, y), [1, 0, 1])
        np.testing.assert_array_equal(matches(y, p), [1, 1, 0])
        np.testing.assert_array_equal(matches(y, y), [2, 0, 0])

    def test_filter_boundaries(self):
        p = np.zeros((20, 20), bool)
        p[2:4, 1:4] = True
        p[12:17, 10] = True
        self.assertEqual(int(filter_regions(p, 6).sum()), 6)
        self.assertEqual(int(filter_regions(p, 7).sum()), 0)

    def test_detail(self):
        masks, meta, raw = detail_masks(Image.new("RGB", (1024, 768)), (480, 370))
        self.assertEqual(list(masks), CHANNELS)
        for k, x in masks.items():
            self.assertEqual(x.shape, (370, 480))
            self.assertFalse(np.any(x & ~raw[k]))
        self.assertFalse(meta["clinical_validation"])

    def test_no_lesion_split_overlap(self):
        base = card("lesions")["split"]
        improved = card("detail")["split"]
        self.assertEqual(base["val"], improved["val"])
        self.assertEqual(base["test"], improved["test"])
        ids = sum(improved.values(), [])
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(len(improved["train"]), 72)

    def test_mirrored_classification(self):
        image = Image.fromarray(
            np.random.default_rng(28).integers(0, 256, (224, 224, 3), dtype="uint8")
        )
        for path in [MULTI, SPATIAL]:
            meta = json.loads(path.with_name("grader_metadata.json").read_text())
            self.assertEqual(digest(path), meta["sha256"])
            self.assertTrue(meta["mirror_logit_average"])
            model = cached_model(path, meta["sha256"])

            def pred(im):
                return mirror_prediction(model, im, meta["calibration_temperature"])[
                    "probabilities"
                ]

            a = pred(image)
            b = pred(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
            self.assertAlmostEqual(float(a.sum()), 1, places=5)
            np.testing.assert_allclose(a, b, atol=1e-5)

    def test_study_counts(self):
        for k, models in load_tables().items():
            self.assertEqual(set(models), {"spatial", "multi", "mixed"})
            for row in models.values():
                m = np.asarray(row["confusion_matrix"])
                self.assertEqual(
                    m.sum(), {"retina": 400, "idrid": 102, "aptos": 328, "fdr": 2999}[k]
                )
                self.assertAlmostEqual(m.trace() / m.sum(), row["accuracy"])

    def test_validation_filter(self):
        doc = json.loads((ROOT / "detail/filter.json").read_text())
        for k, rows in doc["val"].items():
            valid = [
                key
                for key, r in rows.items()
                if r["pixel_dice"] >= 0.98 * rows["1"]["pixel_dice"]
            ]
            self.assertEqual(
                int(max(valid, key=lambda key: rows[key]["f1"])), doc["minimum_area"][k]
            )
