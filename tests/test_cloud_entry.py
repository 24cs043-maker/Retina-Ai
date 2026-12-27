"""Exercise the source-only deployment even on a fully provisioned workstation."""

import shutil
import tempfile
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class PublicEntryTest(unittest.TestCase):
    def test_no_desktop_pack(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as folder:
            entry = Path(folder) / "app.py"
            shutil.copyfile(root / "app.py", entry)
            app = AppTest.from_file(str(entry)).run(timeout=15)
            self.assertFalse(app.exception)
            self.assertFalse(app.text_input)
            self.assertFalse(app.file_uploader)
            frames = app.get("iframe")
            self.assertEqual(len(frames), 1)
            self.assertEqual(frames[0].proto.src, "https://24cs043-maker.github.io/Retina-Ai/")
            self.assertIn(frames[0].proto.src, app.caption[0].value)
