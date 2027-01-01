"""Invariants for the two Patch grade modes and research-only patch overlays."""

import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from utils import grading30 as g
from utils.regions30 import HERE, REGIONS, propose, supplement, infer_candidates
from utils.tiny_he30 import add
from utils.patch30 import sites, summarize
from utils.benchmarks30 import read, NAMES
from utils.red_lesions import CHANNELS
from utils.imaging import screen
from utils.workflow import validate_case


class Grading(unittest.TestCase):
    def test_files_and_rules(self):
        cfg = g.checked(g.sha(g.GRADING))
        self.assertEqual(cfg["train"], sum(map(sum, cfg["train_counts"].values())))
        for name, rule in cfg["rules"].items():
            self.assertIn(name, g.OPTIONS30)
            self.assertAlmostEqual(sum(rule["mix"]), 1.0)
            self.assertGreater(rule["temp"], 0.0)
        with self.assertRaises(ValueError):
            g.checked("wrong")

    def test_both_student_heads_and_specialists(self):
        cfg = g.checked(g.sha(g.GRADING))
        x = g.inputs(np.zeros((3, 495)), np.zeros((3, 41)), np.zeros((3, 10)))
        legacy = {k: np.full((3, 5), 0.2) for k in ["local28", "early28"]}
        for inc, label in [(True, "full"), (False, "plain")]:
            out = g.outputs(x, legacy, cfg["files"], inc)
            for key in g.OPTIONS30:
                rule = cfg["development"][label][key][1]
                p = g.combine(out, rule)
                np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
                self.assertTrue(np.all((p >= 0) & (p <= 1)))
        self.assertTrue((legacy["local28"] == 0.2).all())

    def test_fail_on_bad_feature_vectors(self):
        with self.assertRaises(ValueError):
            g.inputs(np.full((1, 495), np.nan), np.zeros((1, 41)), np.zeros((1, 10)))
        with self.assertRaises(ValueError):
            g.inputs(np.zeros((1, 495)), np.zeros((1, 41)), np.zeros((1, 9)))

    def test_quality_gate_still_applies(self):
        for mode in g.OPTIONS30:
            with patch("utils.grading30.predict_image", side_effect=AssertionError):
                e = screen(
                    {"Right": Image.new("RGB", (320, 300))},
                    study=mode,
                    study_masks="regions30",
                )["eyes"]["Right"]
            self.assertIsNone(e["grade"])
            self.assertNotIn("patch_counts", e)

    def test_scores_cover_all_images(self):
        report = read("scores.json")
        for m in NAMES:
            cm = sum(
                np.array(r[m]["confusion_matrix"])
                for k, r in report.items()
                if k != "pooled"
            )
            np.testing.assert_array_equal(cm, report["pooled"][m]["confusion_matrix"])
            self.assertEqual(cm.sum(), 5242)
            self.assertEqual(cm[1].sum(), 335)
            self.assertEqual(cm[1, 1], report["pooled"][m]["mild_correct"])
            self.assertEqual(read("external.json")["fdr"][m]["n"], 2999)
        self.assertEqual(report["pooled"]["focus30"]["correct"], 3610)

    def test_missing_spots(self):
        z = sites(np.zeros((224, 224, 3), np.uint8))[0]
        self.assertEqual(z.shape, (0, 25))
        self.assertTrue((summarize([]) == 0).all())


class Lesions(unittest.TestCase):
    def test_partition_separation_and_integrity(self):
        cfg = read("regions.json")
        self.assertEqual(g.sha(REGIONS), read("tiny.json")["model"])
        self.assertEqual(g.sha(HERE / "tiny_he.txt"), read("tiny_he.json")["sha256"])
        names = sum(cfg["split"].values(), [])
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(cfg["split"]["train"]), 171)
        new = {
            "DDR_" + a["name"][:-4]
            for a in read("holdout.json")
            if a["name"].endswith(".jpg")
        }
        self.assertTrue(new.isdisjoint(names))
        self.assertEqual(len(new), 30)

    def test_supplement_never_removes_or_merges(self):
        old = np.zeros((12, 12), bool)
        old[4, 4] = 1
        labels = np.zeros(old.shape, np.int32)
        labels[4, 5] = 1
        labels[9, 9] = 2
        updated = supplement(
            old, labels, np.zeros((2, 37)), np.ones(2), dict(size=6, minimum=0.4)
        )
        self.assertEqual(updated.sum(), 2)
        self.assertTrue(updated[4, 4] and updated[9, 9] and not updated[4, 5])

    def test_haemorrhage_budget(self):
        mask = np.zeros((30, 30), bool)
        mask[5, 5] = True
        pts = np.array([6, 11, 17, 23])
        val = add(mask, pts, pts, np.array([0.99, 0.9, 0.8, 0.1]), 1, 0.2)
        self.assertTrue(val[5, 5] and val[11, 11] and not val[17, 17])
        self.assertEqual(val.sum(), 10)
        self.assertEqual(mask.sum(), 1)

    def test_empty_high_resolution_image(self):
        x = np.full((1024, 1536, 3), 128, np.uint8)
        a = np.zeros((512, 512, 2), np.float32)
        for i in range(2):
            labels, features, tiles = propose(x, a, a, i)
            self.assertEqual(features.shape, (0, 37))
            self.assertEqual(tiles.shape, (0, 24, 24, 3))
        extra = {}
        masks, points = infer_candidates(
            x,
            a,
            a,
            supplemental=extra,
            baseline={k: np.zeros(a.shape[:2], bool) for k in CHANNELS},
        )
        for k in CHANNELS:
            self.assertFalse(masks[k].any() or extra[k].any() or points[k])

    def test_invalid_patch_point_is_rejected(self):
        r = screen({"Left": Image.new("RGB", (260, 265))})
        eye = r["eyes"]["Left"]
        eye["patch_counts"] = {CHANNELS[0]: dict(total=1, tiny=1)}
        point = dict(x=10, y=20, pixels=3, score=0.7)
        eye["patch_points"] = {CHANNELS[0]: [point]}
        validate_case(r)
        for key, value in [
            ("score", 1.4),
            ("pixels", -2),
            ("x", 512),
            ("y", float("nan")),
        ]:
            with patch.dict(point, {key: value}):
                with self.assertRaises(ValueError):
                    validate_case(r)

    def test_label_denominators(self):
        for k, group in {
            **read("tiny_scores.json"),
            **read("holdout_scores.json"),
        }.items():
            for rows in group.values():
                self.assertEqual(len({row["tiny_total"] for row in rows.values()}), 1)
                self.assertEqual(
                    len({row["missed"] + row["matched"] for row in rows.values()}), 1
                )
                self.assertGreaterEqual(rows["tiny"]["matched"], rows["v29"]["matched"])
