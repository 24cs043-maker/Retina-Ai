"""Regression coverage for the shared hosted/offline language picker."""

from pathlib import Path
import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
import pandas as pd

import ui_language as ui
import patient_language as language

ROOT = Path(__file__).resolve().parents[1]


class TranslationTests(unittest.TestCase):
    def test_catalog_and_grades(self):
        for key, values in ui.CATALOG.items():
            self.assertEqual(len(values), 4, key)
            self.assertTrue(all(isinstance(t, str) and t.strip() for t in values), key)
        for loc in ui.LANGUAGES[1:]:
            for key in (
                "Home",
                "Patients",
                "Screening",
                "History",
                "Analytics",
                "Models",
                "About",
                "Download report",
                "Privacy policy",
                "Choose a start date on or before the end date.",
                "Any sudden vision loss, new flashes, many new floaters or a curtain-like shadow?",
            ):
                self.assertNotEqual(ui.tr(key, loc), key)
            for index in range(5):
                self.assertEqual(
                    ui.tr(language.grade("English", index), loc),
                    language.grade(loc, index),
                )
            self.assertEqual(
                ui.tr("Possible mild DR · Low confidence", loc),
                language.local(loc, "possible_mild"),
            )
            self.assertIn("87.2%", ui.tr("Consensus · Moderate DR 87.2%", loc))

    def test_do_not_translate_records_or_links(self):
        source = pd.DataFrame(
            [
                {
                    "Patient": "Home",
                    "Image": "Right.jpg",
                    "Eye": "Right",
                    "AI result": "Moderate DR",
                }
            ]
        )
        for loc in ui.LANGUAGES[1:]:
            with patch.object(ui, "locale", return_value=loc):
                table = ui.table(source)
                self.assertEqual(table.iloc[0, 0], "Home")
                self.assertEqual(table.iloc[0, 1], "Right.jpg")
                self.assertNotEqual(table.iloc[0, 2], "Right")
                self.assertEqual(source.iloc[0, 2], "Right")
                url = "https://example.org/Report?name=Home"
                self.assertIn(url, ui.tr("[Home](" + url + ")"))
                self.assertEqual(ui.tr("SCR-00001A"), "SCR-00001A")

    def test_language_switch_preserves_visit(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=40).run()
        self.assertFalse(app.exception)
        app.selectbox(key="home_demo52").select("DEMO-2").run()
        next(x for x in app.button if x.label == "Try a demo photo").click().run()
        self.assertFalse(app.exception)
        original = [r.value for r in app.radio]
        self.assertEqual(original[0], "Right")
        app.text_area[1].set_value("History Home Grade").run()
        for loc in (*ui.LANGUAGES[1:], "English"):
            app.selectbox(key="picklanguage33").select(loc).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["locale33"], loc)
            self.assertEqual(app.selectbox(key="patient32").value, "DEMO-2")
            self.assertEqual([r.value for r in app.radio], original)
            self.assertEqual(app.text_area[1].value, "History Home Grade")
            self.assertIn(
                ui.tr("Continue to images", loc), [x.label for x in app.button]
            )


if __name__ == "__main__":
    unittest.main()
