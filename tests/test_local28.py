"""Regression and evidence checks for the 2.5–2.8 research modes."""

import unittest, json
from unittest.mock import patch
import numpy as np
from PIL import Image
from utils.imaging import screen
from utils.local28 import OUT, LOCAL, OPTIONS, sha, read_params, predict_all, inputs
from utils.benchmarks28 import load, MODELS, regions
from utils.benchmarks24 import load as prior
from utils.retinal28 import retinal
from utils.candidates28 import proposals, mask


class LocalResearch(unittest.TestCase):
    def test_weights_and_class_order(self):
        d = read_params(sha(LOCAL))
        self.assertEqual(sum(d["labels"]), 21153)
        self.assertEqual(d["labels"][1], 2593)
        self.assertFalse(d["clinical_validation"])
        self.assertEqual(set(d["modes"]), set(OPTIONS))
        with self.assertRaises(ValueError):
            read_params("0" * 64)
        with self.assertRaises(ValueError):
            inputs(np.zeros((1, 495)), np.zeros((1, 40)))

    def test_retinal_and_grade(self):
        images = [np.full((224, 224, 3), i, "uint8") for i in [0, 60, 255]]
        r = np.stack([retinal(a) for a in images])
        self.assertEqual(r.shape, (3, 41))
        self.assertTrue(np.isfinite(r).all())
        x = np.random.default_rng(28).normal(size=(3, 495))
        d = read_params(sha(LOCAL))
        modes, parts = predict_all(x, r, d)
        for v in [*modes.values(), *parts.values()]:
            self.assertEqual(v.shape, (3, 5))
            self.assertTrue((v >= 0).all())
            np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
        q, _ = predict_all(x[:1], r[:1], d)
        for k in modes:
            np.testing.assert_allclose(q[k][0], modes[k][0], atol=1e-6)

    @patch("utils.imaging.summarize")
    @patch("utils.imaging.analyze_eye")
    def test_separate_modes(self, analyze, summarize):
        for k, title in OPTIONS.items():
            screen(
                {"Left": Image.new("RGB", (400, 300))}, study=k, study_masks="regions"
            )
            self.assertEqual(analyze.call_args.args[1], LOCAL)
            self.assertEqual(analyze.call_args.kwargs["local_mode"], k)
            self.assertIn(title, summarize.call_args.args[1])

    def test_grading_counts(self):
        scores = load()
        previous = prior()
        for k, row in scores.items():
            self.assertEqual(
                row["fusion"]["confusion_matrix"],
                previous[k]["combined"]["confusion_matrix"],
            )
            for name in MODELS:
                d = row[name]
                m = np.asarray(d["confusion_matrix"])
                self.assertEqual(m.sum(), d["n"])
                self.assertEqual(m.trace(), d["correct"])
                self.assertEqual(m[0, 1], d["normal_to_mild"])
                self.assertEqual(m[1, 0], d["mild_to_normal"])
                self.assertEqual(m[1, 1], d["mild_correct"])
                self.assertEqual(m[:, 1].sum(), d["mild_predictions"])
                np.testing.assert_array_equal(
                    m.sum(1), np.array(row["fusion"]["confusion_matrix"]).sum(1)
                )
        for name in MODELS:
            matrix = sum(
                np.array(scores[k][name]["confusion_matrix"])
                for k in ["eye", "ddr", "aptos", "idrid", "retina"]
            )
            np.testing.assert_array_equal(
                matrix, scores["pooled"][name]["confusion_matrix"]
            )
            self.assertEqual(matrix.sum(), 7962)
            self.assertEqual(matrix[1].sum(), 533)
            self.assertEqual(scores["fdr"][name]["n"], 2999)

    def test_empty_and_tiny_regions(self):
        x = np.zeros((1024, 1536, 3), "uint8")
        z = np.zeros((512, 512, 2), "float32")
        rule = dict(area=4, small=0.24, large=0.3)
        labels, features = proposals(x, z, z, 0)
        self.assertFalse(mask(labels, features, np.array([]), rule).any())
        z[55, 32, 0] = 1
        lab, a = proposals(x, z, z, 0)
        self.assertEqual(a.shape, (1, 24))
        self.assertEqual(mask(lab, a, np.array([0.25]), rule).sum(), 1)
        self.assertEqual(mask(lab, a, np.array([0.23]), rule).sum(), 0)

    def test_lesion_cohorts(self):
        extra = json.loads((OUT / "ddr_regions.json").read_text())
        self.assertGreater(extra["n"], 0)
        for cohort in [regions(), extra["scores"]]:
            for row in cohort.values():
                a, b = row["2.4"], row["2.6"]
                self.assertEqual(a["tiny_total"], b["tiny_total"])
                self.assertEqual(a["matched"] + a["missed"], b["matched"] + b["missed"])
                self.assertLessEqual(b["tiny_hits"], b["tiny_total"])
                self.assertAlmostEqual(
                    b["f1"],
                    2 * b["matched"] / (2 * b["matched"] + b["extra"] + b["missed"]),
                )
        p, q = [
            {
                r["sha256"]
                for r in json.loads((OUT / k).read_text())
                if r["name"].endswith("jpg")
            }
            for k in ["sources.json", "region_test.json"]
        ]
        self.assertFalse(p & q)
        self.assertEqual(len(p), 45)
        self.assertEqual(len(q), extra["n"])
