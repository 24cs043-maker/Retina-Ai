"""End-user regressions using fictional data and the bundled CC0 photograph."""

import io, unittest, secrets, copy, json
from pathlib import Path
from PIL import Image, ImageOps
from skimage import data
from streamlit.testing.v1 import AppTest
import casework
import cloud_records as rec
import experience
import private_inference as ai
import screening_pdf as pdf
import visit_flow as visit
from test_v37 import workspace, pic


class Checks(unittest.TestCase):
    def test_copies(self):
        im = Image.fromarray(data.retina())
        for transformed in [ImageOps.crop(im, 16), im.rotate(2), im.rotate(28)]:
            self.assertTrue(ai.similar(im, transformed))
        for bad in [im.crop((0, 0, 750, 1411)), im.resize((128, 128)).resize(im.size)]:
            with self.assertRaises(ValueError):
                ai.check_photo(bad)

    def test_exact_patient(self):
        one, two = workspace(), workspace(2)
        a, b = one["rows"][0], two["rows"][0]
        b["eyes"]["Left"]["file"] = a["patient"] + ".jpg"
        for token in (a["patient"].lower(), "SCR-" + a["id"], a["id"]):
            self.assertEqual(visit.exact([b, a], token), ([a], ""))

    def test_undo_age(self):
        db = workspace()
        r = db["rows"].pop()
        db["patients"][r["patient"]]["dob"] = "2026-03-01"
        with self.assertRaises(ValueError):
            visit.restore_screening(db, r, [])
        self.assertEqual(db["rows"], [])
        db["patients"][r["patient"]]["dob"] = "1980-02-02"
        db = visit.restore_screening(db, r, [])
        pw = secrets.token_hex(15)
        self.assertEqual(rec.restore(rec.backup(db, pw), pw), db)

    def test_review_order(self):
        db = workspace()
        old = copy.deepcopy(db)
        cfg = dict(key=secrets.token_hex(32))
        for dt, which, decision in [
            ("2026-01-01", old, "Referred"),
            ("2026-04-01", db, "Follow-up complete"),
        ]:
            row = which["rows"][0]
            entry = dict(id=row["id"], decision=decision, at=dt)
            entry["receipt"] = casework.seal(row, entry, cfg)
            which.update(reviews=[entry], events=[dict(event=decision, at=dt)])
        joined = visit.merge(db, old)
        self.assertEqual(len(joined["events"]), 2)
        joined["reviews"].reverse()
        latest = casework.latest_reviews(joined, cfg)
        self.assertEqual(latest[row["id"]]["decision"], "Follow-up complete")

    def test_long_and_encrypted_pdf(self):
        from pypdf import PdfReader

        r = workspace()["rows"][0]
        orig = Image.fromarray(data.retina()).resize((512, 512))
        details = {
            "Blood pressure": "120/80",
            "HbA1c (%)": "7.2",
            "Previous DR": "No",
            "Pregnancy": "No",
            "Last eye exam": "2025-02-02",
            "Eye surgery": "Yes",
            "HbA1c date": "2025-02-01",
            "Other eye conditions": "Sample " * 14,
            "Examination notes": "W" * 240,
            "Diabetes history": "W" * 240,
        }
        r["details"] = details
        raw = pdf.report(
            r,
            {"Left": orig},
            {"Left": orig},
            dict(name="Fictional", medical="W" * 500, eyes="W" * 500),
        )
        pw = secrets.token_hex(14)
        reader = PdfReader(io.BytesIO(experience.protected(raw, pw)))
        self.assertTrue(reader.is_encrypted)
        self.assertTrue(reader.decrypt(pw))
        self.assertEqual(len(reader.pages), 7)
        self.assertEqual(len(reader.get_fields()), 9)

    def test_public_aggregates(self):
        m = json.loads(
            (Path(__file__).parents[1] / "docs/portable-metrics.json").read_text()
        )
        for dataset, n, scores in zip(
            m.values(), [5242, 2999], [(68.01, 65.57), (24.27, 23.14)]
        ):
            for cm, score in zip(dataset.values(), scores):
                self.assertEqual(sum(map(sum, cm)), n)
                self.assertEqual(
                    round(sum(cm[i][i] for i in range(5)) / n * 100, 2), score
                )


class Flow(unittest.TestCase):
    def setUp(self):
        self.t = AppTest.from_file(str(ai.ROOT / "app.py"), default_timeout=30)
        self.t.session_state["db"] = workspace()
        self.t.run()

    def click(self, name):
        next(b for b in self.t.button if b.label == name).click().run()
        self.assertFalse(self.t.exception)

    def move(self, dest):
        self.t._page_hash = self.t.session_state["routes32"][dest]._script_hash
        self.t.run()
        self.assertFalse(self.t.exception)

    def test_registration_and_pause(self):
        t = self.t
        self.move("Patients")
        t.text_input[0].set_value("Draft alias")
        t.number_input[0].set_value(43).run()
        self.move("History")
        self.move("Patients")
        self.assertEqual(t.text_input[0].value, "Draft alias")
        self.assertEqual(t.number_input[0].value, 43)
        self.move("Dashboard")
        self.click("Try a demo photo")
        t.text_area[1].set_value("Keep this note").run()
        t.radio[1].set_value("Unsure").run()
        self.assertTrue(t.error)
        self.move("Dashboard")
        self.click("View urgent guidance")
        t.radio[1].set_value("No").run()
        self.assertEqual(t.text_area[1].value, "Keep this note")

    def test_keep_photo_after_notes(self):
        t = self.t
        self.click("Start screening")
        t.selectbox(key="patient32").select("P0000000001").run()
        t.radio[0].set_value("Right")
        for x in t.radio[1:]:
            x.set_value("No")
        t.checkbox[0].check()
        self.click("Continue to images")
        t.file_uploader[0].upload("photo.jpg", pic(), "image/jpeg").run()
        self.click("Edit examination")
        t.text_area[0].set_value("Updated history")
        t.checkbox[0].check()
        self.click("Continue to images")
        self.assertIn("Right", t.session_state["photos37"])
        self.assertTrue(any(x.label.startswith("I checked") for x in t.checkbox))
        self.move("Patients")
        self.click("Screen selected patient")
        self.assertIn("Right", t.session_state["photos37"])
        self.assertTrue(t.file_uploader)

    def test_filtered_reminder(self):
        cfg = dict(key=secrets.token_hex(32))
        t = self.t
        r = t.session_state["db"]["rows"][0]
        e = dict(
            id=r["id"],
            decision="Referred",
            at="2026-01-01",
            due="2026-02-02",
            findings="Sample",
            plan="Sample",
            reviewer="Sample",
        )
        e["receipt"] = casework.seal(r, e, cfg)
        t.secrets["workspace"] = cfg
        t.session_state["db"]["reviews"] = [e]
        self.move("History")
        self.assertTrue(t.warning)
        t.text_input[0].set_value("nothing matches").run()
        self.assertFalse(t.warning)
        self.assertTrue(t.info)


class EvaluationTests(unittest.TestCase):
    def test_tiny_regions(self):
        import numpy as np
        from tools.evaluate42 import lesion_counts

        mask = np.zeros((32, 32), bool)
        mask[0, 0] = mask[0, 4] = True
        pred = mask.copy()
        pred[0, :5] = True
        pred[12, 12] = True
        self.assertEqual(list(lesion_counts(mask, pred)), [2, 1, 1, 2, 1])
        self.assertEqual(list(lesion_counts(mask, pred * False)), [2, 0, 0, 2, 0])

    def test_recovered_answers(self):
        db = workspace()
        pw = secrets.token_hex(12)
        pid = next(iter(db["patients"]))
        db["questionnaire"] = dict(
            pid=pid,
            eye="Left",
            day="2026-01-01",
            permission=True,
            details={"Examination notes": "Keep me", "Sudden vision changes": "No"},
        )
        out = rec.restore(rec.backup(db, pw), pw)
        self.assertFalse(out["questionnaire"]["permission"])
        self.assertEqual(
            out["questionnaire"]["details"]["Examination notes"], "Keep me"
        )
        db["questionnaire"]["details"]["unsupported"] = "bad"
        with self.assertRaises(ValueError):
            rec.restore(rec.backup(db, pw), pw)

    def test_recover_flow(self):
        db = workspace()
        pw = secrets.token_hex(13)
        pid = next(iter(db["patients"]))
        db["questionnaire"] = dict(
            pid=pid,
            eye="Right",
            day="2026-01-01",
            permission=True,
            details={"Examination notes": "Recovered", "Sudden vision changes": "No"},
        )
        t = AppTest.from_file(str(ai.ROOT / "app.py")).run()

        def click(name):
            next(b for b in t.button if b.label == name).click().run()

        click("Restore a backup")
        next(
            x for x in t.text_input if x.label.startswith("Backup passphrase")
        ).set_value(pw).run()
        t.file_uploader[0].upload(
            "backup.rvault", rec.backup(db, pw), "application/octet-stream"
        ).run()
        click("Restore records")
        t._page_hash = t.session_state["routes32"]["Predict"]._script_hash
        t.run()
        self.assertFalse(t.exception)
        self.assertEqual(t.text_area[1].value, "Recovered")
        self.assertFalse(t.checkbox[0].value)
