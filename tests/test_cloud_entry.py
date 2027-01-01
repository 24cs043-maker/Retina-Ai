"""Verify screening order and reports in the same web entry point used in production."""

import base64, io, unittest, zipfile
from pathlib import Path
from streamlit.testing.v1 import AppTest
from PIL import Image, ImageOps
import private_inference as ai
import cloud_records as records
from screening_pdf import flags, guidance

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def test_uncertain_and_emergency(self):
        v = dict(
            scores=[0.25, 0.31, 0.18, 0.21, 0.05], review=[0.85, 0.05, 0.04, 0.04, 0.02]
        )
        self.assertIn("disagree", flags(v))
        self.assertIn("low top score", flags(v))
        r = dict(v, eye="Right", details={})
        self.assertIn("inconclusive", guidance(r)[-1])
        r["details"]["Sudden vision changes"] = "Yes"
        self.assertEqual(guidance(r)[0], "Immediate")

    def test_guidance_uses_both_models_and_eyes(self):
        def grade(i):
            return [float(j == i) for j in range(5)]

        r = {"eyes": {"Left": {"scores": grade(0), "review": grade(0)}}, "details": {}}
        self.assertIn("optometrist", guidance(r)[1])
        r["details"]["Other vision symptoms"] = "Yes"
        self.assertIn("Prompt", guidance(r)[0])
        r["details"]["Other vision symptoms"] = "No"
        r["eyes"]["Right"] = {"scores": grade(1), "review": grade(1)}
        self.assertIn("Mild DR", guidance(r)[-1])
        for i in (2, 3, 4):
            for key in ("scores", "review"):
                right = r["eyes"]["Right"] = {"scores": grade(0), "review": grade(0)}
                right[key] = grade(i)
                urgency, doctor, action, reason = guidance(r)
                self.assertIn("Prompt", urgency)
                self.assertIn("dilated eye exam", action)
                self.assertIn("Retina specialist", doctor)
                self.assertIn("right eye", reason)
                self.assertIn("inconclusive", reason)
                self.assertIn(ai.NAMES[i], reason)
        r["details"]["Sudden vision changes"] = "Yes"
        self.assertEqual(guidance(r)[0], "Immediate")

    def test_patient_snapshot(self):
        v = dict(scores=[1, 0, 0, 0, 0], review=[1, 0, 0, 0, 0], file="study.png")
        img = Image.new("RGB", (300, 300))
        row = dict(
            v,
            patient="P0123456789",
            eye="Right",
            date="2026-01-01",
            demo=False,
            id="a0123456789b",
            eyes={"Right": v},
            details={"Examination notes": "long note " * 24},
        )
        raw = records.report(
            row,
            {"Right": img},
            {"Right": img},
            {"name": "Test name", "medical": "x" * 500, "eyes": "y" * 500},
        )
        self.assertIn(b"/Count 7", raw)
        self.assertIn(b"/AcroForm", raw)
        for field in (
            "medication",
            "dosage",
            "findings",
            "reviewer",
            "diagnosis",
            "followup",
            "plan",
            "credentials",
            "review_date",
        ):
            self.assertIn(("(" + field + ")").encode(), raw)
        row["pdf"] = base64.b64encode(raw).decode()
        with zipfile.ZipFile(io.BytesIO(records.patient_zip({}, [row]))) as archive:
            self.assertEqual(raw, archive.read(row["id"] + ".pdf"))


@unittest.skipIf((ROOT / "model/final_model.keras").is_file(), "Desktop mode")
class PublicEntryTest(unittest.TestCase):
    def go(self, label):
        next(b for b in self.t.button if b.label == label).click().run()
        self.assertFalse(self.t.exception)

    def setUp(self):
        t = self.t = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        self.assertFalse(t.exception)
        self.assertFalse(t.text_input)
        self.assertFalse(t.file_uploader)
        self.go("Start screening")
        self.assertIsNone(t.selectbox(key="patient32").value)
        self.assertFalse(t.radio)
        self.assertFalse(t.file_uploader)

    def register(self):
        t = self.t
        self.go("Register a new patient")
        t.text_input[0].set_value("Test Alpha")
        t.number_input[0].set_value(55)
        t.checkbox[0].check()
        t.checkbox[1].check()
        self.go("Register patient")
        self.go("Start screening for Test Alpha")
        self.assertFalse(t.file_uploader)
        self.go("Continue to images")
        self.assertFalse(t.file_uploader)
        t.radio[0].set_value("Both")
        for a in t.radio[1:]:
            a.set_value("No")
        self.assertFalse(t.text_input)
        t.text_area[0].set_value("Sample diabetes history")
        self.go("Continue to images")
        self.assertFalse(t.file_uploader)
        t.checkbox[0].check()
        self.go("Continue to images")
        self.assertEqual(len(t.file_uploader), 2)
        self.assertNotIn("onnx", str(t.file_uploader[0].proto).lower())

    def test_top_bar_and_privacy(self):
        t = self.t
        self.assertEqual(
            [link.proto.label for link in t.get("page_link")],
            [
                "Home",
                "Patients",
                "Screening",
                "History",
                "Analytics",
                "Models",
                "About",
            ],
        )
        self.assertFalse(t.sidebar.children)
        self.assertIn("Privacy policy", [b.label for b in t.button])

    def test_edit_and_patient_change(self):
        self.register()
        t = self.t
        self.go("Edit examination")
        self.assertEqual(t.text_area[0].value, "Sample diabetes history")
        self.assertFalse(t.file_uploader)
        t.selectbox(key="patient32").select("DEMO").run()
        self.assertEqual(t.text_area[0].value, "")
        self.assertFalse(t.file_uploader)

    @unittest.skipUnless(
        all(
            (ai.CACHE / n).is_file() or (ROOT / "browser-models" / n).is_file()
            for n in ai.SIZES
        ),
        "Requires private Refined release",
    )
    def test_both_eyes(self):
        from skimage import data

        self.register()
        t = self.t

        def jpeg(pic):
            buf = io.BytesIO()
            pic.save(buf, format="JPEG")
            return buf.getvalue()

        pic = Image.fromarray(data.retina())
        t.file_uploader[0].upload("right.jpg", jpeg(pic), "image/jpeg").run()
        t.file_uploader[1].upload("left.jpg", jpeg(pic), "image/jpeg").run()
        self.assertIn("twice", t.warning[0].value)
        self.assertFalse(t.session_state["db"]["rows"])
        t.file_uploader[1].clear().run()
        t.file_uploader[1].upload(
            "left.jpg", jpeg(ImageOps.mirror(pic)), "image/jpeg"
        ).run()
        self.assertIn("twice", t.warning[0].value)
        t.file_uploader[1].clear().run()
        # Synthetic spatial variation for testing the two processing branches only.
        t.file_uploader[1].upload("left.jpg", jpeg(pic.rotate(27)), "image/jpeg").run()
        self.assertIn("twice", t.warning[0].value)
        self.assertFalse(any(b.label == "Analyze images" for b in t.button))
        # Only one public fixture is bundled. Exercise the two-eye UI after the
        # real duplicate detector has rejected all three transformed copies.
        from unittest.mock import patch

        with patch.object(ai, "similar", return_value=False):
            t.file_uploader[1].clear().run()
            t.file_uploader[1].upload(
                "synthetic.jpg", jpeg(pic.rotate(40)), "image/jpeg"
            ).run()
        next(c for c in t.checkbox if c.label.startswith("I checked")).check().run()
        self.go("Analyze images")
        rows = t.session_state["db"]["rows"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(t.get("download_button")[0].proto.label, "Download report")
        self.assertIn(guidance(rows[0])[1], [h.value for h in t.subheader])
        self.assertFalse(any("provider" in key.lower() for key in rows[0]["details"]))
        self.assertEqual(len(rows[0]["eyes"]), 2)
        self.assertEqual(len(records.history_csv(rows).splitlines()), 3)
        self.assertIn(b"/Count 7", base64.b64decode(rows[0]["pdf"]))
        next(x for x in t.radio if x.label == "Explore eye").set_value("Left").run()
        t._page_hash = t.session_state["routes32"]["Dashboard"]._script_hash
        t.run()
        self.go("View latest result")
        selected = next(x for x in t.radio if x.label == "Explore eye").value
        for state, view in (("map32", "explanation"), ("overlay32", "overlay")):
            expected = Image.open(
                io.BytesIO(base64.b64decode(rows[0]["eyes"][selected][view]))
            )
            self.assertEqual(t.session_state[state].tobytes(), expected.tobytes())
        t.selectbox(key="patient32").select("DEMO").run()
        self.assertFalse(t.file_uploader)
        self.assertFalse(t.get("download_button"))
