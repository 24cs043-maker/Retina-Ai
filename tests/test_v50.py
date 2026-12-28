"""V5 research surface and archived result isolation."""

import json, unittest
import numpy as np
from PIL import Image
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
import private_inference as ai
import test_v37


class ReleaseChecks(unittest.TestCase):
    def test_thresholds(self):
        im = Image.new("RGB", (1536, 1024), (150, 100, 50))
        y = np.zeros((320, 320, 2), np.float32)
        y[32, 32, 0] = 0.26
        y[32, 33, 1] = 0.73
        with patch.object(ai, "predict", return_value=y):
            standard = ai.spots(None, im)
            extra = ai.tiny_preview(None, im)
        self.assertEqual(standard.getpixel((0, 0)), (150, 100, 50))
        self.assertEqual(standard.getpixel((1, 0)), (255, 196, 10))
        self.assertEqual(extra.getpixel((0, 0)), (0, 255, 253))
        self.assertEqual(extra.getpixel((1, 0)), (150, 100, 50))

    def test_benchmarks(self):
        t = AppTest.from_file(str(ai.ROOT / "app.py"), default_timeout=35).run()
        t._page_hash = t.session_state["routes32"]["Analytics"]._script_hash
        t.run()
        self.assertFalse(t.exception)
        selector = next(b for b in t.selectbox if b.label == "Comparison dataset")
        selector.select("IDRiD").run()
        self.assertFalse(t.exception)
        self.assertTrue(
            any(
                x.label == "Download research comparison"
                for x in t.get("download_button")
            )
        )

    def test_comparison(self):
        doc = json.loads((ai.ROOT / "docs/research50.json").read_text())
        self.assertEqual(len(doc["spots"]), 6)
        for rows in doc["grading"].values():
            for j in range(1, 5):
                self.assertEqual(
                    len(set(r[j].split("/")[1].split()[0] for r in rows)), 1
                )

    @unittest.skipUnless(
        all((ai.CACHE / n).is_file() for n in ai.SIZES), "Private model pack required"
    )
    def test_v5_report_unchanged(self):
        flow = test_v37.WebTests()
        t = flow.upload()
        flow.click("Analyze image")
        original = t.session_state["db"]["rows"][0]["pdf"]
        flow.click("Explore tiny spots · V5")
        self.assertTrue(any(r.value == "Tiny spots · V5" for r in t.radio))
        self.assertEqual(t.session_state["db"]["rows"][0]["pdf"], original)
        flow.click("Retake photographs")
        self.assertNotIn("tiny50", t.session_state)


if __name__ == "__main__":
    unittest.main()
