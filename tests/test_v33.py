"""RetinaAI web regression cases. Only generated records and the public demonstration image."""

import base64, io, itertools, secrets, tempfile, time, unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter
from skimage import data
from streamlit.testing.v1 import AppTest
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
import casework as staff
import cloud_records as rec
import private_inference as ai
import patient_language
from screening_pdf import guidance
from tools.evaluate33 import evaluate


def eye(a, b):
    return dict(
        scores=[int(i == a) for i in range(5)],
        review=[int(i == b) for i in range(5)],
        file="image.jpg",
    )


def record():
    return dict(
        eye(0, 0),
        id="a0123456789b",
        patient="P0011223344",
        eye="Both",
        eyes={"Left": eye(0, 0), "Right": eye(1, 3)},
        details={},
        demo=False,
        date="2026-01-01",
        pdf=base64.b64encode(b"%PDF-1.4").decode(),
    )


def fixture():
    r = record()
    return {
        "patients": {
            r["patient"]: dict(
                name="Sample alias",
                consent="yes",
                phone="",
                email="",
                diabetes="Unknown",
            )
        },
        "rows": [r],
    }


class Checks(unittest.TestCase):
    def test_urgency_matrix(self):
        n = 0
        for i, j, k, l in itertools.product(range(5), repeat=4):
            eyes = {"Right": eye(i, j), "Left": eye(k, l)}
            for a, b, c in itertools.product(["Yes", "No", "Unsure"], repeat=3):
                details = {
                    "Sudden vision changes": a,
                    "Other vision symptoms": b,
                    "Prior retinal treatment": c,
                }
                priority = guidance(dict(eyes=eyes, details=details))[0]
                if a != "No":
                    self.assertEqual(priority, "Immediate")
                elif max(i, j, k, l) >= 2:
                    self.assertEqual(priority, "Prompt specialist review")
                else:
                    self.assertNotEqual(priority, "Immediate")
                n += 1
        self.assertEqual(n, 16875)

    def test_duplicate_profiles(self):
        people = {
            "P": {
                "name": "Dr Example",
                "email": "test@example.org",
                "phone": "+91 12345-67890",
            }
        }
        for name, phone, email in [
            ("DR  EXAMPLE", "", ""),
            ("Someone", "1234567890", ""),
            ("Someone", "", "Test@example.org"),
        ]:
            self.assertTrue(rec.duplicate(people, name, phone, email))
            self.assertFalse(rec.duplicate(people, name, phone, email, "P"))
        for args in [
            ("", "", None, None),
            ("abc1234567", "", None, 40),
            ("", "bad@email", None, 40),
            ("", "", "2000-01-01", 40),
        ]:
            self.assertTrue(rec.valid_profile("Study", *args))

    def test_quality_and_duplicates(self):
        pic = Image.fromarray(data.retina())
        self.assertTrue(ai.check_photo(pic))
        buf = io.BytesIO()
        pic.save(buf, "JPEG", quality=80)
        for sample in (ai.decode(buf.getvalue()), ImageOps.mirror(pic), pic.rotate(90)):
            self.assertTrue(ai.similar(pic, sample))
        for sample in (
            pic.filter(ImageFilter.GaussianBlur(80)),
            pic.resize((8, 8)).resize(pic.size),
            pic.resize((450, 450)),
            pic.convert("L").convert("RGB"),
        ):
            with self.assertRaises(ValueError):
                ai.check_photo(sample)

    def test_filters_and_csv(self):
        r = record()
        rows = list(rec.filtered([r], query="SCR-" + r["id"].upper(), side="Left"))
        self.assertEqual(list(rows[0]["eyes"]), ["Left"])
        self.assertIn(b"Prompt specialist review", rec.history_csv(rows))
        self.assertEqual(len(rec.history_csv(rows).splitlines()), 2)
        self.assertFalse(list(rec.filtered([r], side="Left", status="Inconclusive")))

    def test_summary_languages(self):
        for language in patient_language.LANG:
            self.assertIn(
                b"/Count 1", rec.report(record(), {}, {}, summary_language=language)
            )

    def test_consent_restore_and_invalid_data(self):
        d = fixture()
        d["patients"]["P0011223344"].update(consent="", withdrawn=rec.now())
        password = secrets.token_hex(16)
        self.assertEqual(d, rec.restore(rec.backup(d, password), password))
        d["rows"][0]["eyes"]["Left"]["scores"][0] = float("nan")
        with self.assertRaises(ValueError):
            rec.restore(rec.backup(d, password), password)

    def test_storage_isolation_and_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "test.db"
            cfg = dict(database=str(f), key=secrets.token_hex(32))
            data = fixture()
            self.assertEqual(staff.vault(cfg, "a", data, 0), 1)
            self.assertNotIn(b"Sample alias", f.read_bytes())
            self.assertEqual(staff.vault(cfg, "b")[0], 0)
            self.assertEqual(staff.vault(cfg, "a"), (1, data))
            with self.assertRaises(ValueError):
                staff.vault(cfg, "a", data, 0)
            with self.assertRaises(InvalidTag):
                staff.vault(dict(cfg, key=secrets.token_hex(32)), "a")

    def test_staff_receipt(self):
        cfg = dict(key=secrets.token_hex(32))
        r = record()
        e = dict(id=r["id"], reviewer="example", decision="Reviewed")
        e["receipt"] = staff.seal(r, e, cfg)
        self.assertTrue(staff.approved(r, e, cfg))
        self.assertFalse(staff.approved(r, dict(e, decision="Referred"), cfg))
        self.assertFalse(staff.approved(dict(r, pdf="YWJj"), e, cfg))
        self.assertFalse(staff.approved(r, dict(e, receipt="☀"), cfg))

    def test_measurements(self):
        m = evaluate([(0, eye(1, 1)), (1, eye(0, 0)), (4, None), (2, eye(0, 2))])
        self.assertEqual(m["accepted_fraction"], 0.75)
        self.assertEqual(m["clear_fraction_of_all"], 0.5)
        self.assertEqual(m["results"]["consensus"]["mild_as_no_dr"], 1)
        self.assertEqual(m["results"]["highest_signal"]["sensitivity_2_plus"], 1)
        self.assertEqual(m["results"]["consensus"]["sensitivity_2_plus"], 0)

    @unittest.skipUnless(
        all((ai.CACHE / n).is_file() for n in ai.SIZES), "Requires verified model cache"
    )
    def test_recovery_and_parallel_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            for n in ai.SIZES:
                (Path(tmp) / n).write_bytes(b"damaged")
            model, _ = ai.load({}, [Path(tmp), ai.CACHE])
            pic = Image.fromarray(data.retina())
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(lambda x: ai.grade(model, x), [pic] * 4))
            self.assertEqual(results, [results[0]] * 4)


@unittest.skipIf((ai.ROOT / "model/final_model.keras").is_file(), "Desktop mode")
class Flow(unittest.TestCase):
    def click(self, label):
        next(b for b in self.t.button if b.label == label).click().run()
        self.assertFalse(self.t.exception)

    def test_stale_registration_and_emergency_pause(self):
        t = self.t = AppTest.from_file(
            str(ai.ROOT / "app.py"), default_timeout=25
        ).run()
        self.click("Start screening")
        self.click("Register a new patient")
        t.text_input[0].set_value("Example")
        t.number_input[0].set_value(40)
        t.text_area[0].set_value("Remove me")
        t.checkbox[0].check()
        t.checkbox[1].check()
        self.click("Register patient")
        self.assertFalse(t.text_area[0].value)
        self.assertFalse(any(c.value for c in t.checkbox[:2]))
        t.text_input[0].set_value("Example Two")
        self.click("Register patient")
        self.assertEqual(len(t.session_state["db"]["patients"]), 1)
        self.click("Start screening for Example")
        for answer in ("Yes", "Unsure"):
            t.radio[1].set_value(answer).run()
            self.assertTrue(t.error)
            self.assertFalse(t.file_uploader)
            self.assertFalse(any(b.label == "Continue to images" for b in t.button))
            self.assertEqual(
                t.session_state["draft33"]["details"]["Sudden vision changes"], answer
            )

    def test_review_and_calendar(self):
        import datetime

        secret = secrets.token_hex(32)
        t = self.t = AppTest.from_string("import web32;web32.history()")
        t.secrets["workspace"] = dict(
            key=secret, staff={"dev": dict(role="Clinician", verifier="test")}
        )
        t.session_state["db"] = fixture()
        t.session_state["staff33"] = "dev"
        t.session_state["stamp33"] = "test"
        t.session_state["expires33"] = time.time() + 600
        t.run()
        self.assertFalse(t.exception)
        next(b for b in t.selectbox if b.label == "Review decision").select("Referred")
        t.text_area[0].set_value("Test finding")
        t.text_area[1].set_value("Sample plan")
        next(b for b in t.date_input if b.label == "Follow-up").set_value(
            datetime.date.today()
        )
        t.checkbox[0].check()
        self.click("Record review")
        names = [d.proto.label for d in t.get("download_button")]
        self.assertIn("Save calendar reminder", names)
        self.assertIn("Download review record", names)
        self.assertEqual(len(t.session_state["db"]["reviews"]), 1)
        t.secrets["workspace"] = dict(
            key=secret, staff={"dev": dict(role="Operator", verifier="test")}
        )
        t.run()
        self.assertFalse(any(b.label == "Record review" for b in t.button))

    def test_staff_login_expiry(self):
        with tempfile.TemporaryDirectory() as folder:
            secret = secrets.token_hex(16)
            salt = secrets.token_bytes(16)
            v = (
                salt.hex()
                + "."
                + Scrypt(salt=salt, length=32, n=2**15, r=8, p=1)
                .derive(secret.encode())
                .hex()
            )
            self.assertFalse(staff.verify_password("wrong", v))
            cfg = dict(
                database=str(Path(folder) / "test.db"),
                key=secrets.token_hex(32),
                staff={"test": dict(role="Clinician", verifier=v)},
            )
            staff.vault(cfg, "test", fixture(), 0)
            t = self.t = AppTest.from_file(str(ai.ROOT / "app.py"), default_timeout=25)
            t.secrets["workspace"] = cfg
            t.run()
            t.text_input[0].set_value("test")
            t.text_input[1].set_value(secret)
            self.click("Sign in")
            self.assertEqual(t.session_state["db"]["rows"][0]["id"], record()["id"])
            t.session_state["expires33"] = time.time() - 50
            t.run()
            self.assertFalse(t.exception)
            self.assertFalse(t.session_state["db"]["rows"])

    def test_restore_and_history_lifecycle(self):
        db = fixture()
        password = secrets.token_hex(16)
        t = self.t = AppTest.from_file(
            str(ai.ROOT / "app.py"), default_timeout=25
        ).run()
        self.click("Start screening")
        self.click("Register a new patient")
        next(
            v for v in t.text_input if v.label.startswith("Backup passphrase")
        ).set_value(password).run()
        t.file_uploader[0].upload(
            "test.rvault", rec.backup(db, password), "application/octet-stream"
        ).run()
        self.click("Restore records")
        data = t.session_state["db"]
        self.assertEqual(data["patients"], db["patients"])
        self.assertEqual(data["rows"], db["rows"])
        self.assertEqual(data["events"][-1]["event"], "Backup restored")
        self.assertTrue(
            next(
                b for b in t.button if b.label == "Delete patient and history"
            ).disabled
        )
        t = self.t = AppTest.from_string(
            "import streamlit as st; import web32; st.session_state.routes32={'Predict':st.Page(web32.predict,title='Predict')};st.navigation(list(st.session_state.routes32.values()));web32.history()"
        )
        t.session_state["db"] = data
        t.run()
        self.assertFalse(t.exception)
        self.assertTrue(t.checkbox[0].disabled)
        t.file_uploader[0].upload(
            "test.pdf", base64.b64decode(record()["pdf"]), "application/pdf"
        ).run()
        self.assertTrue(t.success)
        t.session_state["downloaded33"] = rec.digest(record())
        t.run()
        t.checkbox[0].check().run()
        self.click("Delete screening")
        self.assertFalse(t.session_state["db"]["rows"])
        self.click("Undo last screening deletion")
        self.assertEqual(t.session_state["db"]["rows"], db["rows"])

    def test_edit_and_consent(self):
        t = self.t = AppTest.from_file(str(ai.ROOT / "app.py"), default_timeout=25)
        t.session_state["db"] = fixture()
        t.run()
        self.click("Start screening")
        self.click("Register a new patient")
        next(c for c in t.checkbox if c.label.startswith("Pause future")).check().run()
        self.click("Withdraw permission")
        self.assertFalse(t.session_state["db"]["patients"]["P0011223344"]["consent"])
        next(v for v in t.text_input if v.label == "Study alias").set_value("Updated")
        next(c for c in t.checkbox if c.label.startswith("Current processing")).check()
        next(v for v in t.number_input if v.label.startswith("Age only")).set_value(50)
        self.click("Save changes")
        person = t.session_state["db"]["patients"]["P0011223344"]
        self.assertTrue(person["consent"])
        self.assertEqual(person["name"], "Updated")
        self.assertEqual(t.session_state["db"]["rows"][0]["pdf"], record()["pdf"])
