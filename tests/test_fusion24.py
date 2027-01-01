"""Validate the local combination and the separation between grades and overlays."""

import json
import unittest
from unittest.mock import patch

from PIL import Image
import numpy as np

from config import MODEL_PATH
from utils.benchmarks24 import load, MODELS
from utils.fusion import (
    FOLDER,
    FUSION,
    checked_params,
    predict_image,
    predict_batch,
    sha,
)
from utils.imaging import screen
from utils.lesion_fusion import views
from utils.red_lesions import WIDTH, HEIGHT, project


class CombinedTests(unittest.TestCase):
    def test_pooled_counts_and_external_separation(self):
        scores = load()
        parts = dict(ddr=3690, eye=3442, aptos=328, retina=400, idrid=102)
        for name in MODELS:
            pooled = np.array(scores["pooled"][name]["confusion_matrix"])
            totals = sum(np.asarray(scores[k][name]["confusion_matrix"]) for k in parts)
            np.testing.assert_array_equal(pooled, totals)
            for key, n in {
                **parts,
                "fdr": 2999,
                "ddr_filtered": 3682,
                "pooled": 7962,
            }.items():
                r = scores[key][name]
                matrix = np.array(r["confusion_matrix"])
                if name != "combined":
                    self.assertEqual(
                        r["correct"]
                        + r["corrected_by_combination"]
                        - r["lost_by_combination"],
                        scores[key]["combined"]["correct"],
                    )
                self.assertEqual(matrix.sum(), n)
                self.assertEqual(matrix.trace(), r["correct"])
                self.assertAlmostEqual(matrix.trace() / n, r["accuracy"])
                self.assertEqual(matrix[1, 1], r["mild_correct"])
                self.assertEqual(matrix[1].sum(), r["mild_total"])

    def test_combination_and_mirror(self):
        img = Image.fromarray(
            np.random.default_rng(52).integers(256, size=(224, 224, 3), dtype="uint8")
        )
        version = sha(FUSION)
        pred, members, disagreement, params, engine, batch = predict_image(img, version)
        flipped = predict_image(
            img.transpose(Image.Transpose.FLIP_LEFT_RIGHT), version
        )[0]
        self.assertEqual(len(members), 3)
        self.assertAlmostEqual(pred["probabilities"].sum(), 1.0)
        np.testing.assert_allclose(
            pred["probabilities"], flipped["probabilities"], atol=1e-5
        )
        self.assertFalse(params["clinical_validation"])
        if disagreement:
            self.assertFalse(pred["reliability"]["reliable"])
        with self.assertRaises(ValueError):
            checked_params(FUSION, "0" * 64)
        with self.assertRaises(ValueError):
            predict_batch(np.full((1, 495), np.nan), params)

    @patch("utils.imaging.summarize")
    @patch("utils.imaging.analyze_eye")
    def test_opt_in(self, analyze, summarize):
        images = {"Right": Image.new("RGB", (320, 320))}
        screen(images)
        self.assertEqual(analyze.call_args.args[1], MODEL_PATH)
        screen(images, study="fusion", study_masks="fusion")
        self.assertEqual(analyze.call_args.args[1], FUSION)
        self.assertEqual(analyze.call_args.args[5], "fusion")
        self.assertIn("Combined Fusion", summarize.call_args.args[1])
        with self.assertRaises(ValueError):
            screen(images, lite=True, study="fusion")

    def test_four_view_alignment(self):
        image = np.zeros((HEIGHT, WIDTH, 3), "uint8")
        image[22, 37, 0] = 255
        image[-3, 10, 1] = 255

        def detect(net, x):
            return x[:, :, :2].astype("float32") / 255

        raw = detect(None, image)
        with patch("utils.lesion_fusion.infer", side_effect=detect) as run:
            mean, peak = views(None, image, raw)
        self.assertEqual(run.call_count, 3)
        np.testing.assert_allclose(mean, project(raw))
        self.assertEqual(peak[11, 12, 0], 1.0)
        self.assertEqual(peak[-2, 3, 1], 1.0)
        self.assertEqual(peak.sum(), 2.0)

    def test_lesion_comparison(self):
        old = json.loads((FOLDER.parent / "detail/peak_review.json").read_text())
        new = json.loads((FOLDER / "lesions.json").read_text())
        for k, row in new.items():
            for part in ("val", "test"):
                a, b = old[k][part]["selected"], row[part]
                self.assertEqual(a["tiny_total"], b["tiny_total"])
                self.assertEqual(a["matched"] + a["missed"], b["matched"] + b["missed"])
                self.assertAlmostEqual(
                    b["precision"], b["matched"] / (b["matched"] + b["extra"])
                )
