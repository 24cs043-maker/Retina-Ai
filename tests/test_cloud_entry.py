"""Run on a source checkout without desktop model files."""

import unittest
from pathlib import Path
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf((ROOT / "model/final_model.keras").is_file(), "Desktop mode")
class PublicEntryTest(unittest.TestCase):
    def test_no_admin_or_model_prompt(self):
        t = AppTest.from_file(str(ROOT / "app.py"), default_timeout=25).run()
        self.assertFalse(t.exception)
        self.assertFalse(t.text_input)
        self.assertFalse(t.file_uploader)
        self.assertEqual(t.button[0].label, "Analyze image")
        t.button[0].click().run()
        self.assertFalse(t.exception)
        self.assertFalse(t.file_uploader)
        t.checkbox[0].check().run()
        self.assertEqual(len(t.file_uploader), 1)
        self.assertNotIn("onnx", str(t.file_uploader[0].proto).lower())
