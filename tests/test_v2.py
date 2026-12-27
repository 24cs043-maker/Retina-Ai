import hashlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile
import numpy as np
from PIL import Image
from config import PROJECT_DIR
from tools.migrate import migrate
from utils import workflow as wf
from utils.district import simulate
from utils.imaging import screen, summarize, digest
from utils.patient_manager import (
    register_patient,
    get_patient,
    update_patient,
    build_patient_export,
    delete_patient,
)
from utils.reports_v2 import LANG, issue
from utils.storage import connect
from utils.validation import evaluate


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        for ctx in [
            patch("utils.patient_manager.PATIENT_DB_PATH", self.path / "test.db"),
            patch("utils.history_manager.HISTORY_DB_PATH", self.path / "history.db"),
            patch.dict(os.environ, {"RETINAAI_DB_KEY": "a" * 64}),
        ]:
            ctx.start()
            self.addCleanup(ctx.stop)
        wf.init()
        wf.add_user(None, "admin", "local development", "Admin")
        self.patient = register_patient(
            "Example Patient",
            age_years=55,
            consent_data_storage=True,
            consent_image_processing=True,
        )
        self.pid = self.patient["patient_id"]
        self.res = screen(
            {
                "Right": Image.new("RGB", (225, 230)),
                "Left": Image.new("RGB", (225, 230), "white"),
            }
        )
        self.sid = wf.save(
            "admin", self.pid, {"screening_date": "2026-12-26"}, self.res
        )

    def test_auth(self):
        self.assertEqual(wf.login("admin", "local development"), "Admin")
        self.assertIsNone(wf.login("admin", "wrong"))
        with self.assertRaises(PermissionError):
            wf.add_user(None, "second", "local development", "Admin")
        wf.add_user("admin", "analyst", "only aggregates", "Analyst")
        with self.assertRaises(PermissionError):
            wf.save("analyst", self.pid, {}, self.res)
        wf.toggle("admin", "analyst")
        self.assertIsNone(wf.login("analyst", "only aggregates"))

    def test_consent_recheck(self):
        update_patient(self.pid, {"consent_image_processing": False})
        with self.assertRaises(ValueError):
            wf.save("admin", self.pid, {}, self.res)
        with self.assertRaises(ValueError):
            wf.outbound("admin", self.sid, "long confidential pass", True)

    def test_double_review_is_rejected(self):
        with self.assertRaises(PermissionError):
            wf.review("admin", self.sid, "Reviewed", "test", "test", "")
        wf.add_user("admin", "reviewer", "local development", "Clinician")
        wf.review(
            "reviewer", self.sid, "Referred", "test", "test", "plan", "2027-01-10"
        )
        self.assertEqual(len(wf.cases(True)), 0)
        self.assertEqual(len(wf.rows("select * from referrals")), 1)
        self.assertEqual(len(wf.rows("select * from followups")), 1)
        with self.assertRaises(ValueError):
            wf.review("reviewer", self.sid, "Reviewed", "test", "test", "")

    def test_reports(self):
        case = wf.cases()[0]
        for lang in (None, *LANG.keys()):
            pdf = issue("admin", self.patient, case, self.res, lang)
            self.assertTrue(pdf.startswith(b"%PDF"))
            self.assertEqual(
                wf.rows(
                    "SELECT id FROM receipts WHERE digest=?",
                    (hashlib.sha256(pdf).hexdigest(),),
                )[0]["id"],
                self.sid,
            )

    def test_encryption_export_delete(self):
        raw = (self.path / "test.db").read_bytes()
        self.assertNotIn(b"Example Patient", raw)
        self.assertFalse(raw.startswith(b"SQLite format"))
        export, missing, token = build_patient_export(self.pid)
        self.assertFalse(missing)
        self.assertEqual(build_patient_export(self.pid)[2], token)
        with ZipFile(io.BytesIO(export)) as z:
            self.assertIn("assessments/" + self.sid + ".json", z.namelist())
            self.assertIn("reports/" + self.sid + "-clinical.pdf", z.namelist())
        delete_patient(self.pid)
        self.assertFalse(wf.rows("SELECT * FROM exams"))
        self.assertIsNone(get_patient(self.pid))

    def test_encrypted_exchange(self):
        password = "long confidential pass"
        packet = wf.outbound("admin", self.sid, password, True)
        with self.assertRaises(ValueError):
            wf.unpack(packet, "wrong but long password")
        data = wf.unpack(packet, password)
        self.assertNotIn(self.pid, str(data))
        self.assertEqual(list(data["result"]["eyes"]["Right"]["layers"]), ["Original"])
        obj = wf.unpack(
            wf.seal(dict(kind="reply", token=data["token"], note="review"), password),
            password,
        )
        self.assertEqual(wf.receive("admin", obj), self.sid)
        with self.assertRaises(ValueError):
            wf.receive("admin", obj)

    def test_migrate_legacy_db(self):
        origin = self.path / "plain.db"
        copy = self.path / "encrypted.db"
        db = sqlite3.connect(origin)
        db.execute("create table patients(name text)")
        db.execute("insert into patients values('Legacy')")
        db.commit()
        db.close()
        migrate(origin, copy)
        target = connect(copy)
        self.assertEqual(
            target.execute("select * from patients").fetchone()[0], "Legacy"
        )
        target.close()
        self.assertNotIn(b"Legacy", copy.read_bytes())
        with self.assertRaises(ValueError):
            migrate(origin, copy)

    def test_password_rotation(self):
        stamp = wf.session_stamp("admin")
        with self.assertRaises(ValueError):
            wf.change_password("admin", "wrong", "valid test password")
        wf.change_password("admin", "local development", "valid test password")
        self.assertNotEqual(stamp, wf.session_stamp("admin"))
        self.assertIsNone(wf.login("admin", "local development"))
        self.assertEqual(wf.login("admin", "valid test password"), "Admin")

    def test_review_grades(self):
        wf.add_user("admin", "doctor", "local development", "Clinician")

        def save(grades):
            wf.review(
                "doctor", self.sid, "Reviewed", "test", "test", "test", grades=grades
            )

        with self.assertRaises(ValueError):
            save({"Both": "No DR"})
        with self.assertRaises(ValueError):
            save({"Left": "invalid"})
        save({"Left": "Ungradable", "Right": "Mild DR"})
        row = wf.rows("SELECT * FROM clinician_reviews")[0]
        self.assertIn("Right = Mild DR", row["diagnosis"])
        self.assertEqual(wf.review_counts()[0]["recorded"], 2)
        self.assertEqual(wf.review_counts()[0]["comparable"], 0)
        self.assertIsNone(wf.result_for(self.sid)["eyes"]["Right"]["grade"])
        self.assertTrue(
            issue("admin", self.patient, wf.cases()[0], self.res, None).startswith(
                b"%PDF"
            )
        )

    def test_atomic_sync(self):
        from utils.coordination import publish, pull

        secret = "private exchange sandbox"
        data = wf.unpack(wf.outbound("admin", self.sid, secret, False), secret)
        packet = wf.seal(dict(kind="reply", token=data["token"], note="sample"), secret)
        dest = publish(self.path, packet)
        self.assertEqual(dest, publish(self.path, packet))
        self.assertEqual(pull("admin", self.path, secret)["Imported"], 1)
        self.assertFalse(any(pull("admin", self.path, secret).values()))
        self.assertEqual(
            wf.rows("SELECT response FROM consults")[0]["response"], "sample"
        )
        with self.assertRaises(ValueError):
            publish(self.path, b"plaintext")

    def test_reject_invalid_case(self):
        from copy import deepcopy

        wf.validate_case(self.res)
        bad = deepcopy(self.res)
        bad["eyes"]["<data>"] = bad["eyes"].pop("Left")
        with self.assertRaises(ValueError):
            wf.validate_case(bad)
        bad = deepcopy(self.res)
        bad["eyes"]["Right"]["layers"]["Original"] = "abcd"
        with self.assertRaises(ValueError):
            wf.validate_case(bad)

    def test_consent_and_delivery(self):
        from datetime import date
        from utils.patient_manager import schedule_followup
        from utils.coordination import calendar
        from tools.reminders import due, deliver

        day = date.today()
        update_patient(self.pid, {"email": "staff@example.invalid"})
        item = schedule_followup(self.pid, self.sid, day, reminder_consent=False)
        with self.assertRaises(ValueError):
            calendar(item)
        self.assertFalse(due(day))
        item = schedule_followup(self.pid, self.sid, day, reminder_consent=True)
        ics = calendar(item)
        self.assertIn("BEGIN:VALARM", ics)
        self.assertNotIn(self.pid, ics)
        ready = due(day)[0]
        with patch("tools.reminders.requests.post") as post:
            post.return_value.status_code = 202
            with self.assertRaises(ValueError):
                deliver(ready, "email", "http://example.invalid", "secret")
            send = lambda: deliver(ready, "email", "https://example.invalid", "secret")
            self.assertEqual(send(), "accepted")
            self.assertEqual(send(), "skipped")
            post.assert_called_once()
        self.assertFalse(due(day))

    def test_revoked_reminder(self):
        from datetime import date
        from utils.patient_manager import schedule_followup
        from tools.reminders import due, deliver

        update_patient(self.pid, {"email": "staff@example.invalid"})
        schedule_followup(self.pid, self.sid, date.today(), reminder_consent=True)
        ready = due(date.today())[0]
        update_patient(self.pid, {"consent_data_storage": False})
        with patch("tools.reminders.requests.post") as post:
            self.assertEqual(
                deliver(ready, "email", "https://example.invalid", "test"), "skipped"
            )
            post.assert_not_called()


class AnalysisTests(unittest.TestCase):
    def test_unknown_eyes(self):
        with self.assertRaises(ValueError):
            summarize({}, "x")
        image = Image.new("RGB", (300, 300))
        with self.assertRaises(ValueError):
            screen({"Left": image, "Right": image})

    def test_ungraded_eye(self):
        s = summarize(
            {
                "Right": {"grade": None},
                "Left": {"grade": "Severe DR", "uncertain": True},
            },
            "x",
        )
        self.assertEqual(s["status"], "Retake required")
        self.assertIn("prompt", s["action"])
        self.assertIn("Repeat", s["action"])

    def test_disagreement(self):
        with (
            patch("utils.imaging.fundus_scores", return_value=[1.0, 1.0, 0.2]),
            patch("utils.imaging.cached_model") as m,
        ):
            res = screen({"Right": Image.effect_noise((320, 320), 52).convert("RGB")})
            self.assertIsNone(res["eyes"]["Right"]["grade"])
            m.assert_not_called()

    def test_evaluation(self):
        m = evaluate([0, 1, 2, 3, 4], np.eye(5))
        for k in ("sensitivity", "specificity", "roc_auc", "quadratic_kappa"):
            self.assertEqual(m[k], 1)
        with self.assertRaises(ValueError):
            evaluate([0, 1], np.eye(5)[:2])

    def test_queue(self):
        s, df = simulate()
        self.assertEqual(s["completed"] + s["backlog"], 120000)
        self.assertEqual(
            df.iloc[-1]["Waiting for capture"] + df.iloc[-1]["Waiting for review"],
            s["backlog"],
        )
        self.assertGreater(simulate(doctors=1)[0]["backlog"], s["backlog"])

    def test_registry(self):
        for item in json.loads((PROJECT_DIR / "model/registry.json").read_text()):
            self.assertEqual(digest(PROJECT_DIR / item["file"]), item["sha256"])


class ReferenceTests(unittest.TestCase):
    def test_ood_profile(self):
        from tools.domain import check_domain

        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "profile.npz"
            np.savez(
                file,
                center=np.zeros(2),
                projection=np.eye(2),
                mean=np.zeros(2),
                precision=np.eye(2),
                threshold=1,
                sha256="known",
            )
            with patch("tools.domain.embedding", return_value=np.array([1, 2])):
                self.assertFalse(check_domain(file, None, None, "known")["accepted"])
                with self.assertRaises(ValueError):
                    check_domain(file, None, None, "other")

    def test_profile_manifest_overlap(self):
        from tools.study import check_groups

        with self.assertRaises(ValueError):
            check_groups([{"group_id": "a"}], [{"group_id": "a"}])
