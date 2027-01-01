"""research acceptance cases. No patient data, remote services or training required."""

import base64, io, secrets, time, tempfile, unittest
from pathlib import Path
from datetime import date, timedelta
from unittest.mock import patch
from PIL import Image
from skimage import data
from streamlit.testing.v1 import AppTest
import private_inference as ai
import patient_language as language
import cloud_records as rec
import visit_flow as visit
import casework as staff


def workspace(n=1):
    pid = f"P{n:010x}"
    person = dict(
        name="Case " + str(n),
        age="38",
        diabetes="Unknown",
        consent="ok",
        email="",
        phone="",
    )
    values = dict(scores=[1, 0, 0, 0, 0], review=[1, 0, 0, 0, 0], file="study.jpg")
    row = dict(
        values,
        id=f"{n:012x}",
        patient=pid,
        eye="Left",
        date="2026-01-01",
        details={},
        eyes={"Left": values},
        demo=False,
        pdf=base64.b64encode(b"%PDF-1.4").decode(),
    )
    return dict(patients={pid: person}, rows=[row])


def pic():
    b = io.BytesIO()
    Image.fromarray(data.retina()).save(b, "JPEG", quality=90)
    return b.getvalue()


class RecordTests(unittest.TestCase):
    def test_import_union(self):
        a, b = workspace(), workspace(2)
        merged = visit.merge(a, b)
        self.assertEqual(len(merged["rows"]), 2)
        self.assertEqual(len(a["patients"]), 1)
        with self.assertRaises(ValueError):
            visit.merge(merged, b)
        self.assertEqual(
            len(
                list(
                    rec.filtered(merged["rows"], "CASE 2", patients=merged["patients"])
                )
            ),
            1,
        )

    def test_conflicts_are_atomic(self):
        a = workspace()
        for mode in ("permission", "pdf", "alias"):
            b = workspace(2 if mode == "alias" else 1)
            if mode == "permission":
                next(iter(b["patients"].values()))["consent"] = ""
            elif mode == "pdf":
                b["rows"][0]["pdf"] = "changed"
            else:
                next(iter(b["patients"].values()))["name"] = "Case 1"
            with self.assertRaises(ValueError):
                visit.merge(a, b)
            self.assertEqual(a, workspace())

    def test_undo_patient_with_notes(self):
        db = workspace()
        row = db["rows"][0]
        pid = row["patient"]
        notes = [dict(id=row["id"], findings="Example")]
        restored = visit.restore_patient(
            workspace(2), (pid, db["patients"][pid], db["rows"], notes)
        )
        self.assertEqual(restored["reviews"], notes)
        self.assertEqual(len(restored["rows"]), 2)
        with self.assertRaises(ValueError):
            visit.restore_patient(
                restored, (pid, db["patients"][pid], db["rows"], notes)
            )

    def test_reject_invalid_previews(self):
        pw = secrets.token_hex(16)
        for key, value in [
            ("quality", "not a mapping"),
            ("overlay", "YWJj"),
            ("preview", "a"),
            ("scores", [True, 0, 0, 0, 0]),
        ]:
            d = workspace()
            d["rows"][0]["eyes"]["Left"][key] = value
            with self.assertRaises(ValueError):
                rec.restore(rec.backup(d, pw), pw)

    def test_role_partition(self):
        self.assertNotEqual(staff.partition("one", {}), staff.partition("two", {}))
        self.assertEqual(
            staff.partition("one", {"team": "lab"}),
            staff.partition("two", {"team": "lab"}),
        )
        with self.assertRaises(ValueError):
            staff.partition("one", {"team": "?"})

    def test_one_page_summaries(self):
        r = workspace()["rows"][0]
        for locale in language.LANG:
            for priority in [
                "Immediate",
                "Prompt specialist review",
                "Prompt professional review",
                "Professional follow-up required",
                "Professional review required",
            ]:
                self.assertTrue(language.next_step(locale, priority))
            self.assertIn(b"/Count 1", rec.report(r, {}, {}, summary_language=locale))

    def test_addendum(self):
        r = workspace()["rows"][0]
        before = rec.digest(r)
        entry = dict(
            decision="Referred",
            at=rec.now(),
            reviewer="Test",
            findings="Example",
            plan="Plan",
            due="",
            referral="Study site",
        )
        doc = rec.report(r, {}, {}, review_entry=entry)
        self.assertIn(b"/Count 1", doc)
        self.assertNotIn(b"/AcroForm", doc)
        self.assertEqual(rec.digest(r), before)


@unittest.skipIf((ai.ROOT / "model/final_model.keras").is_file(), "Web entry only")
class WebTests(unittest.TestCase):
    def fresh(self, db=None):
        self.t = AppTest.from_file(str(ai.ROOT / "app.py"), default_timeout=40)
        if db is not None:
            self.t.session_state["db"] = db
        self.t.run()
        self.assertFalse(self.t.exception)
        return self.t

    def click(self, label):
        next(b for b in self.t.button if b.label == label).click().run()
        self.assertFalse(self.t.exception)

    def active(self):
        db = workspace()
        db["rows"] = []
        t = self.fresh(db)
        self.click("Start screening")
        t.selectbox(key="patient32").select(next(iter(db["patients"]))).run()
        t.radio[0].set_value("Left")
        for r in t.radio[1:]:
            r.set_value("No")
        t.checkbox[0].check()
        self.click("Continue to images")
        return t

    def upload(self):
        t = self.active()
        t.file_uploader[0].upload("left.jpg", pic(), "image/jpeg").run()
        next(c for c in t.checkbox if c.label.startswith("I checked")).check().run()
        return t

    def test_remove_and_change_source(self):
        t = self.upload()
        self.click("Remove left photo")
        self.assertFalse(t.session_state["photos37"])
        self.assertFalse(any(b.label == "Analyze image" for b in t.button))
        t.file_uploader[0].upload("again.jpg", pic(), "image/jpeg").run()
        self.assertFalse(t.checkbox[0].value)
        t.radio[0].set_value("Camera").run()
        self.assertFalse(t.session_state["photos37"])
        self.assertFalse(t.file_uploader)

    def test_corrupt_and_recover(self):
        t = self.active()
        t.file_uploader[0].upload("broken.jpg", b"abc", "image/jpeg").run()
        self.assertTrue(t.warning)
        self.assertFalse(t.checkbox)
        t.file_uploader[0].clear().run()
        t.file_uploader[0].upload("valid.jpg", pic(), "image/jpeg").run()
        self.assertTrue(t.checkbox)
        self.assertFalse(t.exception)

    def test_changing_patient_discards_files(self):
        t = self.upload()
        t.selectbox(key="patient32").select("DEMO").run()
        self.assertFalse(
            "photos37" in t.session_state and bool(t.session_state["photos37"])
        )
        self.assertFalse(t.file_uploader)
        self.assertFalse(t.get("download_button"))

    def test_wrong_dates_and_missing_fields(self):
        t = self.active()
        self.click("Edit examination")
        t.radio[0].set_value(None)
        self.click("Continue to images")
        self.assertTrue(t.warning)
        t.radio[0].set_value("Left")
        t.date_input[0].set_value(date.today() - timedelta(days=4))
        next(d for d in t.date_input if d.label == "Last eye exam").set_value(
            date.today()
        )
        self.click("Continue to images")
        self.assertIn("cannot follow", t.warning[0].value)
        self.assertFalse(t.file_uploader)

    def test_failure_preserves_inputs(self):
        t = self.upload()
        with (
            patch("web32.runtime", return_value=(None, None)),
            patch.object(ai, "grade", side_effect=ai.Unavailable()),
        ):
            self.click("Analyze image")
        self.assertTrue(t.error)
        self.assertFalse(t.session_state["db"]["rows"])
        self.assertTrue(t.session_state["photos37"]["Left"])

    def test_retake_and_history(self):
        t = self.upload()
        with (
            patch("web32.runtime", return_value=(None, None)),
            patch.object(
                ai,
                "grade",
                return_value=dict(
                    scores=[1, 0, 0, 0, 0], review=[1, 0, 0, 0, 0], fundus=1
                ),
            ),
            patch.object(ai, "spots", side_effect=ai.Unavailable()),
        ):
            self.click("Analyze image")
        original = t.session_state["db"]["rows"][0]
        self.assertTrue(t.warning)
        self.assertTrue(original["eyes"]["Left"]["preview_warning"])
        self.assertFalse(t.file_uploader)
        self.click("Retake photographs")
        self.assertFalse(t.get("download_button"))
        self.assertTrue(t.file_uploader)
        self.assertFalse(
            "photos37" in t.session_state and bool(t.session_state["photos37"])
        )
        self.assertEqual(t.session_state["db"]["rows"], [original])

    def test_merge_preview_and_commit(self):
        t = self.fresh(workspace())
        self.click("Back up or restore records")
        pw = secrets.token_hex(15)
        next(
            v for v in t.text_input if v.label.startswith("Backup passphrase")
        ).set_value(pw).run()
        t.file_uploader[0].upload(
            "more.rvault", rec.backup(workspace(2), pw), "application/octet-stream"
        ).run()
        self.click("Check backup")
        self.assertEqual(len(t.session_state["db"]["rows"]), 1)
        self.click("Add records to workspace")
        self.assertEqual(len(t.session_state["db"]["rows"]), 2)
        self.assertNotIn("pending37", t.session_state)

    def test_stale_shared_account_refresh(self):
        with tempfile.TemporaryDirectory() as folder:
            t = self.t = AppTest.from_file(str(ai.ROOT / "app.py"), default_timeout=30)
            cfg = dict(
                database=str(Path(folder) / "lab.db"),
                key=secrets.token_hex(32),
                staff={"dev": dict(role="Clinician", team="lab", verifier="test")},
            )
            t.secrets["workspace"] = cfg
            t.session_state["staff33"] = "dev"
            t.session_state["stamp33"] = "test"
            t.session_state["expires33"] = time.time() + 600
            t.run()
            staff.vault(cfg, "team:lab", workspace(), 0)
            t.run()
            self.assertTrue(t.warning)
            self.click("Refresh workspace")
            self.assertEqual(t.session_state["db"]["rows"], workspace()["rows"])
