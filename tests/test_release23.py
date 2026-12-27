"""Regression checks for the frozen DDR pilot."""

import json, unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from config import DR_CLASSES, MODEL_PATH
from utils.imaging import digest, cached_model, mirror_prediction, screen
from utils.studies import PILOT
from utils.benchmarks23 import comparisons


class ReleaseTests(unittest.TestCase):
    def test_cpu_weights(self):
        meta = json.loads(PILOT.with_name("grader_metadata.json").read_text())
        self.assertTrue(meta["pilot"])
        self.assertFalse(meta["clinical_validation"])
        self.assertTrue(meta["mirror_logit_average"])
        self.assertEqual(meta["classes"], DR_CLASSES)
        self.assertEqual(digest(PILOT), meta["sha256"])
        net = cached_model(PILOT, meta["sha256"])
        image = Image.fromarray(
            np.random.default_rng(77).integers(256, size=(240, 320, 3), dtype="uint8")
        )
        p, q = [
            mirror_prediction(net, im, meta["calibration_temperature"])["probabilities"]
            for im in (image, image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
        ]
        self.assertAlmostEqual(p.sum(), 1, places=5)
        np.testing.assert_allclose(p, q, atol=1e-5)
        reports = json.loads(PILOT.with_name("report.json").read_text())
        self.assertTrue(reports["pilot"])
        self.assertEqual(reports["accelerator"], "CPU")
        self.assertEqual(reports["counts"]["ddr"]["train"], 1536)
        self.assertEqual(reports["counts"]["ddr"]["val"], 384)

    def test_cohorts(self):
        for result in comparisons():
            for key, n in dict(
                ddr=3690,
                ddr_filtered=3682,
                eye=3442,
                aptos=328,
                idrid=102,
                retina=400,
                fdr=2999,
            ).items():
                matrix = np.asarray(result[key]["confusion_matrix"])
                self.assertEqual(matrix.sum(), n)
                self.assertAlmostEqual(matrix.trace() / n, result[key]["accuracy"])
            self.assertTrue(
                np.all(
                    np.array(result["ddr_filtered"]["confusion_matrix"])
                    <= np.array(result["ddr"]["confusion_matrix"])
                )
            )

    @patch("utils.imaging.summarize")
    @patch("utils.imaging.analyze_eye")
    def test_separate_model(self, grade, summarize):
        images = {"Right": Image.new("RGB", (280, 280))}
        screen(images)
        self.assertEqual(grade.call_args.args[1], MODEL_PATH)
        screen(images, study="pilot")
        self.assertEqual(grade.call_args.args[1], PILOT)
        self.assertIn("CPU pilot", summarize.call_args.args[1])
        with self.assertRaises(ValueError):
            screen(images, lite=True, study="pilot")

    def test_peak(self):
        from utils.red_lesions import peak_regions

        probs = np.zeros((14, 14), dtype="float32")
        probs[0, 0] = 0.95
        probs[8:10, 8:10] = 0.55
        probs[0, 13] = 0.50
        mask = peak_regions(probs, 0.4, 4, 0.85)
        self.assertEqual(int(mask.sum()), 5)
        self.assertFalse(mask[0, 13])
        self.assertTrue(mask[0, 0])
        self.assertFalse(peak_regions(np.zeros_like(probs), 0.4, 4, 0.85).any())

    def test_lesion_accounting(self):
        from utils.studies import ROOT

        data = json.loads((ROOT / "detail/peak_review.json").read_text())
        for layer in data.values():
            self.assertLessEqual(
                layer["val"]["selected"]["extra"], layer["val"]["previous"]["extra"]
            )
            for cohort in ["val", "test"]:
                a, b = layer[cohort].values()
                self.assertEqual(a["tiny_total"], b["tiny_total"])
                self.assertEqual(a["matched"] + a["missed"], b["matched"] + b["missed"])
