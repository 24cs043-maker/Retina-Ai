"""Release regressions with a disposable encrypted store and synthetic captures."""

import io
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from PIL import Image
from utils import patient_manager as pm
from utils import workflow as wf
from utils.imaging import screen
from utils.reports_v2 import LANG, clinician_grades, issue, make_pdf

CONSENTS = {"consent_image_processing": True, "consent_data_storage": True}
SECRET = "temporary test passphrase"


def pdf_text(raw):
    return " ".join(
        subprocess.check_output(["pdftotext", "-", "-"], input=raw).decode().split()
    )


class Release29(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)
        for ctx in (
            patch("utils.patient_manager.PATIENT_DB_PATH", self.path / "local.db"),
            patch("utils.history_manager.HISTORY_DB_PATH", self.path / "other.db"),
            patch.dict(os.environ, {"RETINAAI_DB_KEY": "9" * 64}),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)
        wf.init()
        wf.add_user(None, "admin", SECRET, "Admin")
        wf.add_user("admin", "doctor", SECRET, "Clinician")
        self.pt = pm.register_patient("Test Person", age_years=42, **CONSENTS)
        self.pid = self.pt["patient_id"]
        self.res = screen(
            {
                "Right": Image.new("RGB", (230, 230)),
                "Left": Image.new("RGB", (230, 230), "white"),
            }
        )
        self.sid = wf.save(
            "admin", self.pid, {"screening_date": "2026-01-01"}, self.res
        )
        self.snapshot = wf.cases()[0]

    def review(self):
        wf.review(
            "doctor",
            self.sid,
            "Referred",
            "Check",
            "QA",
            "Plan A",
            "2027-05-01",
            grades={"Right": "Mild DR", "Left": "Ungradable"},
        )

    def test_age_only_duplicate_and_override(self):
        with self.assertRaisesRegex(ValueError, "possible duplicate"):
            pm.register_patient("  test    PERSON ", age_years=42, **CONSENTS)
        self.assertNotEqual(
            self.pid,
            pm.register_patient(
                "Test Person", age_years=42, allow_duplicate=True, **CONSENTS
            )["patient_id"],
        )
        pm.register_patient("Test Person", age_years=43, **CONSENTS)

    def test_birth_date_and_age_consistency(self):
        year = date.today().year - 42
        for day in (1, 2):
            pm.register_patient(
                "Same Name", date_of_birth=date(year, 1, day), **CONSENTS
            )
        with self.assertRaisesRegex(ValueError, "possible duplicate"):
            pm.register_patient("Same Name", age_years=42, **CONSENTS)
        pm.register_patient("Infant Test", age_years=0, **CONSENTS)
        with self.assertRaisesRegex(ValueError, "possible duplicate"):
            pm.register_patient("Infant Test", age_years=0, **CONSENTS)

    def test_revoke_then_restore_never_revives_packet(self):
        for field in CONSENTS:
            packet = wf.outbound("doctor", self.sid, SECRET, True)
            self.assertEqual(wf.release_case("doctor", self.sid, packet), packet)
            pm.update_patient(self.pid, {field: False})
            with self.assertRaises(PermissionError):
                wf.release_case("doctor", self.sid, packet, folder=self.path)
            self.assertFalse(list(self.path.glob("*.rai")))
            pm.update_patient(self.pid, {field: True})
            with self.assertRaises(PermissionError):
                wf.release_case("doctor", self.sid, packet)

    def test_wrong_actor_case_or_packet_and_expiry(self):
        packet = wf.outbound("doctor", self.sid, SECRET, False)
        for args in [
            ("admin", self.sid, packet),
            ("doctor", "unknown", packet),
            ("doctor", self.sid, packet + b"!"),
        ]:
            with self.assertRaises(PermissionError):
                wf.release_case(*args)
        with patch("utils.workflow.time.time", return_value=time.time() + 1201):
            with self.assertRaises(PermissionError):
                wf.release_case("doctor", self.sid, packet)
        wf.release_case("doctor", self.sid, packet, folder=self.path)
        self.assertEqual(next(self.path.glob("*.rai")).read_bytes(), packet)

    def test_disable_and_password_rotation(self):
        packet = wf.outbound("doctor", self.sid, SECRET, False)
        wf.toggle("admin", "doctor")
        wf.toggle("admin", "doctor")
        with self.assertRaises(PermissionError):
            wf.release_case("doctor", self.sid, packet)
        packet = wf.outbound("doctor", self.sid, SECRET, True)
        wf.change_password("doctor", SECRET, SECRET + "2")
        with self.assertRaises(PermissionError):
            wf.release_case("doctor", self.sid, packet)

    def test_patient_deletion_invalidates_pending_files(self):
        packet = wf.outbound("doctor", self.sid, SECRET, True)
        pm.delete_patient(self.pid)
        self.assertFalse(wf.rows("SELECT * FROM case_grants"))
        with self.assertRaises(PermissionError):
            wf.release_case("doctor", self.sid, packet)
        with self.assertRaises(ValueError):
            issue("doctor", self.pt, self.snapshot, self.res)

    def test_calendar_rechecks_live_visit(self):
        from utils.coordination import current_calendar

        visit = pm.schedule_followup(
            self.pid, self.sid, "2027-05-10", reminder_consent=True
        )
        fid = visit["followup_id"]
        self.assertIn("20270510", current_calendar("doctor", fid))
        wf.change_status("admin", "followups", fid, "Cancelled")
        with self.assertRaises(ValueError):
            current_calendar("doctor", fid)

    def test_unapproved_and_legacy_grades(self):
        self.assertEqual(
            clinician_grades({"approved": 0, "diagnosis": "Right = Mild DR"}), {}
        )
        self.assertEqual(
            clinician_grades(
                {
                    "approved": 1,
                    "diagnosis": "free text | Other = Mild DR | Left = invalid",
                }
            ),
            {},
        )

    @unittest.skipUnless(shutil.which("pdftotext"), "Poppler text extraction required")
    def test_each_patient_language_refreshes_after_approval(self):
        self.assertIn(
            "Needs review",
            pdf_text(issue("admin", self.pt, self.snapshot, self.res, "English")),
        )
        self.review()
        for language in LANG:
            text = pdf_text(issue("admin", self.pt, self.snapshot, self.res, language))
            for item in ("Mild DR", "Ungradable", "Plan A", "2027-05-01", "Referred"):
                self.assertIn(item, text)
        self.assertEqual(wf.result_for(self.sid), self.res)

    @unittest.skipUnless(shutil.which("pdftotext"), "Poppler text extraction required")
    def test_no_closed_visits_in_reports_or_archive(self):
        self.review()
        fid = wf.rows("SELECT followup_id FROM followups")[0]["followup_id"]
        rid = wf.rows("SELECT referral_id FROM referrals")[0]["referral_id"]
        wf.change_status(
            "admin",
            "referrals",
            rid,
            "Booked",
            referral_details=("Test", "ClinicX", "2027-05-02", "Routine"),
        )
        for lang in (None, "English"):
            self.assertIn(
                "ClinicX",
                pdf_text(issue("admin", self.pt, self.snapshot, self.res, lang)),
            )
        for status in ("Completed", "Cancelled"):
            wf.change_status("admin", "followups", fid, status)
            wf.change_status("admin", "referrals", rid, status)
            for lang in (None, "English"):
                text = pdf_text(issue("admin", self.pt, self.snapshot, self.res, lang))
                self.assertNotIn("2027-05-01", text)
                self.assertNotIn("ClinicX", text)
        for day in ("2027-04-20", "2027-04-12"):
            pm.schedule_followup(self.pid, self.sid, day, reminder_consent=False)
        archive = pm.build_patient_export(self.pid)[0]
        with ZipFile(io.BytesIO(archive)) as z:
            text = pdf_text(z.read("reports/" + self.sid + "-clinical.pdf"))
        self.assertIn("2027-04-12", text)
        self.assertNotIn("ClinicX", text)

    @unittest.skipUnless(shutil.which("pdftotext"), "Poppler text extraction required")
    def test_counts_and_selected_maps(self):
        eye = self.res["eyes"]["Right"]
        eye["region_counts"] = {
            "Microaneurysms": {"total": 5, "tiny": 2},
            "Haemorrhages": {"total": 0, "tiny": 0},
        }
        eye["layers"]["Microaneurysms · Region candidates"] = eye["layers"]["Original"]
        eye["mode_grades"] = {"local28": "No DR", "early28": "Mild DR"}
        text = pdf_text(make_pdf(self.pt, self.snapshot, self.res, None, []))
        for value in (
            "5 regions, including 2 tiny",
            "0 regions, including 0 tiny",
            "Region candidates",
            "Modes disagree",
        ):
            self.assertIn(value, text)
        self.assertNotIn(
            "Region candidates",
            pdf_text(make_pdf(self.pt, self.snapshot, self.res, None, [], "English")),
        )

    def test_reject_inconsistent_imported_evidence(self):
        eye = self.res["eyes"]["Right"]
        eye["region_counts"] = {"Microaneurysms": {"total": 1, "tiny": 2}}
        with self.assertRaises(ValueError):
            wf.validate_case(self.res)
        del eye["region_counts"]
        eye["mode_grades"] = {"early28": "Unknown"}
        with self.assertRaises(ValueError):
            wf.validate_case(self.res)


class Validation29(unittest.TestCase):
    def test_mild_misses_and_false_alarms(self):
        import numpy as np
        from utils.validation import evaluate

        result = evaluate([0, 1, 1, 1, 2], np.eye(5)[[1, 0, 1, 1, 2]])
        self.assertEqual((result["mild_correct"], result["mild_total"]), (2, 3))
        self.assertEqual(result["mild_to_normal"], 1)
        self.assertEqual(result["normal_to_mild"], 1)
        self.assertAlmostEqual(result["grade_recall"][1], 2 / 3)
        self.assertAlmostEqual(result["grade_precision"][1], 2 / 3)
        self.assertIsNone(result["grade_recall"][3])

    def test_absent_mild_cases_are_unavailable(self):
        import numpy as np
        from utils.validation import evaluate

        result = evaluate([0, 2], np.eye(5)[[0, 2]])
        self.assertIsNone(result["grade_recall"][1])
        self.assertIsNone(result["grade_precision"][1])
