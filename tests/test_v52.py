"""Recorded examples are separate from live predictions and private records."""

import base64
import csv
import io
import unittest
from unittest.mock import patch, MagicMock

from pypdf import PdfReader
from streamlit.testing.v1 import AppTest
import cloud_records as records
import demo_cases as demos
import private_inference as ai
import screening_pdf as pdf
import visit_flow as visit


class Examples(unittest.TestCase):
    def test_readings_and_scopes(self):
        state = {"db": {"patients": {"P1": {}}, "rows": [{"id": "sample"}]}}
        rows = demos.rows(state, "Demo only")
        self.assertEqual([0, 1, 2, 3, 4], [r["reference_grade"] for r in rows])
        self.assertEqual(len(set(r["id"] for r in rows)), 5)
        self.assertEqual(len(demos.people(state)), 6)
        self.assertEqual(len(demos.rows(state, "My records")), 1)
        for r in rows:
            found, _ = visit.exact(rows, r["patient"])
            self.assertEqual(found, [r])
            self.assertTrue(r["recorded"])
        self.assertTrue(pdf.flags(rows[1]))
        self.assertEqual(rows[1]["dataset"], "APTOS")
        self.assertEqual(pdf.top(rows[1]["scores"]), 1)
        self.assertEqual(pdf.top(rows[1]["review"]), 1)
        exported = list(
            csv.DictReader(io.StringIO(records.history_csv(rows).decode("utf-8-sig")))
        )
        self.assertEqual([i["Reference grade"] for i in exported], ai.NAMES)
        self.assertTrue(all(i["Demo"] == "True" for i in exported))
        self.assertEqual(len(state["db"]["rows"]), 1)

    def test_tentative_mild_requires_agreement_and_clear_leads(self):
        mild = [0.2, 0.5, 0.2, 0.05, 0.05]
        clear = [0.1, 0.6, 0.2, 0.05, 0.05]
        narrow = [0.37, 0.41, 0.2, 0.01, 0.01]
        normal = [0.75, 0.2, 0.03, 0.01, 0.01]
        for a, b in [(mild, clear), (clear, mild), (mild, mild)]:
            v = dict(scores=a, review=b)
            self.assertTrue(pdf.flags(v))
            self.assertTrue(pdf.possible_mild(v))
            self.assertEqual(pdf.estimate(v), "Possible mild DR · Low confidence")
        for a, b in [
            (narrow, clear),
            (mild, normal),
            (normal, mild),
            (normal, normal),
            (clear, clear),
        ]:
            v = dict(scores=a, review=b)
            self.assertFalse(pdf.possible_mild(v))
            self.assertEqual(
                pdf.estimate(v),
                "Inconclusive" if pdf.flags(v) else ai.NAMES[pdf.top(a)],
            )

    def test_tentative_mild_priority_and_history(self):
        r = demos.examples()[1]
        self.assertEqual(
            pdf.guidance(r)[:2], ("Prompt professional review", "Ophthalmologist")
        )
        self.assertEqual(len(list(records.filtered([r], status="Low confidence"))), 1)
        for status in ["Models agree, clear lead", "Inconclusive"]:
            self.assertFalse(list(records.filtered([r], status=status)))
        csvrow = next(
            csv.DictReader(io.StringIO(records.history_csv([r]).decode("utf-8-sig")))
        )
        self.assertEqual(csvrow["Result"], pdf.estimate(r))
        self.assertIn("46.2%", csvrow["Review reason"])
        r["eyes"]["Left"] = dict(scores=[0, 0, 0, 1, 0], review=[0, 0, 0, 1, 0])
        self.assertEqual(pdf.guidance(r)[0], "Prompt specialist review")
        r["details"]["Sudden vision changes"] = "Yes"
        self.assertEqual(pdf.guidance(r)[0], "Immediate")

    def test_low_confidence_patient_summaries(self):
        r = demos.examples()[1]
        for locale in pdf.language.LANG:
            phrase = pdf.patient_estimate(r, locale)
            self.assertIn("DR", phrase)
            self.assertLess(pdf.language.width(phrase, 12), 345)
            doc = PdfReader(
                io.BytesIO(
                    pdf.report(
                        r, {}, {}, demos.PROFILES[r["patient"]], summary_language=locale
                    )
                )
            )
            self.assertEqual(len(doc.pages), 1)
            if locale == "English":
                self.assertIn("Possible mild DR", doc.pages[0].extract_text())

    def test_demo_grades_keep_the_screening_rules(self):
        for i, r in enumerate(demos.examples()):
            self.assertEqual(pdf.top(r["scores"]), i)
            self.assertEqual(pdf.top(r["review"]), i)
            if i == 1:
                self.assertTrue(pdf.flags(r))
                self.assertIn("46.2%", pdf.flags(r))
                self.assertNotIn("disagree", pdf.flags(r))
                self.assertNotIn("narrow lead", pdf.flags(r))
                self.assertIn("Mild DR", pdf.agreement(r))
            else:
                self.assertFalse(pdf.flags(r))

        old_severe = dict(
            scores=[0.01, 0.01, 0.105, 0.53, 0.345],
            review=[0.01, 0.01, 0.071, 0.727, 0.182],
        )
        self.assertTrue(pdf.flags(old_severe))

    def test_no_photo_substitution_after_demo_change(self):
        old = demos.examples()[3]
        old.update(id="oldvisit", file="IDRiD_327.jpg", dataset="IDRiD")
        state = {"db": {"rows": []}, "demo_examples52": [old], "demo_runs52": [old]}
        self.assertEqual(len(demos.rows(state)), 6)
        self.assertEqual(demos.rows(state)[0]["id"], "oldvisit")
        with self.assertRaises(ai.Unavailable):
            demos.record_photo(old)

    def test_direct_download_bounded_and_checked(self):
        import hashlib
        from pathlib import Path
        from tempfile import TemporaryDirectory

        demos.photo_bytes.cache_clear()
        self.addCleanup(demos.photo_bytes.cache_clear)
        raw = b"sample"
        item = dict(
            demos.EXAMPLES[3], size=len(raw), sha=hashlib.sha256(raw).hexdigest()
        )
        with (
            TemporaryDirectory() as tmp,
            patch.object(ai, "ROOT", Path(tmp)),
            patch.object(ai, "CACHE", Path(tmp)),
            patch.object(demos, "EXAMPLES", [None] * 3 + [item]),
            patch.object(demos.requests, "get") as get,
        ):
            response = get.return_value.__enter__.return_value
            response.status_code = 200
            response.raw.read.return_value = b"broken"
            with self.assertRaises(ai.Unavailable):
                demos.photo_bytes("DEMO-3")
            response.raw.read.return_value = raw
            self.assertEqual(demos.photo_bytes("DEMO-3"), raw)
            self.assertEqual(
                get.call_args.args[0], demos.DDR_ROOT + "test/" + item["name"] + ".jpg"
            )
            response.raw.read.assert_called_with(len(raw) + 1)

    def test_no_cross_session_writes_and_bounded_runs(self):
        a, b = ({}, {})
        for state in (a, b):
            state["db"] = {"patients": {}, "rows": []}
        for n in range(23):
            demos.save(a, dict(id=n))
        demos.save(a, dict(id=22))
        self.assertEqual(len(demos.rows(a)), 25)
        self.assertEqual(len(demos.rows(b)), 5)
        demos.rows(a)[-1]["eyes"]["Left"]["scores"][0] = 123
        self.assertLess(demos.rows(b)[-1]["eyes"]["Left"]["scores"][0], 1)
        self.assertEqual(a["db"], b["db"])

    def test_aptos_pinned_lookup(self):
        import json

        item = demos.EXAMPLES[1]
        path = "data/train_images/0123456789ab.png"
        good = {"path": path, "size": item["size"], "lfs": {"oid": item["sha"]}}
        with patch.object(demos.requests, "get") as get:
            res = get.return_value.__enter__.return_value
            res.status_code = 200
            res.raw.read.return_value = json.dumps([good]).encode()
            self.assertTrue(demos._aptos_source(item).endswith("/" + path))
            for bad in [
                dict(good, path="../unknown.png"),
                dict(good, lfs={"oid": "mismatch"}),
                dict(good, size=0),
            ]:
                res.raw.read.return_value = json.dumps([bad]).encode()
                res.links = {"next": {"url": "https://example.org/"}}
                with self.assertRaises(ai.Unavailable):
                    demos._aptos_source(item)
            self.assertEqual(get.call_count, 4)
            res.links = {
                "next": {
                    "url": demos._APTOS_TREE.replace(
                        "data/train_images", "data%2Ftrain_images"
                    )
                    + "?cursor=page2"
                }
            }
            res.raw.read.side_effect = [b"[]", json.dumps([good]).encode()]
            self.assertTrue(demos._aptos_source(item).endswith("/" + path))
            self.assertEqual(get.call_count, 6)

    def test_recorded_report_matches_across_sessions(self):
        first = demos.ensure_report(demos.examples()[1])
        reopened = demos.ensure_report(demos.examples()[1])
        self.assertEqual(first["id"], reopened["id"])
        self.assertEqual(records.digest(first), records.digest(reopened))

    def test_public_download_names(self):
        with (ai.ROOT / "docs/scores.csv").open(encoding="utf-8-sig") as stream:
            names = {row["mode"] for row in csv.DictReader(stream)}
        self.assertTrue({"Fusion", "Mild specialist", "Ordinal"} <= names)
        for name in names:
            self.assertNotRegex(name, r"(?i)\b(?:v[2-9]\b|[a-z]+[2-5]\d\b|[2-5]\.\d)")

    def test_scores_only_recorded_report(self):
        with patch.object(demos, "photo", side_effect=AssertionError):
            r = demos.ensure_report(demos.examples()[1])
        doc = PdfReader(io.BytesIO(base64.b64decode(r["pdf"])))
        self.assertFalse(any(page.images for page in doc.pages))
        self.assertTrue(pdf.flags(r))
        old = demos.examples()[1]
        old.update(file="IDRiD_256.jpg", dataset="IDRiD")
        with self.assertRaises(ai.Unavailable):
            demos.record_photo(old)

    def test_untrusted_photo_fails_closed(self):
        demos.photo_bytes.cache_clear()
        ctx = MagicMock()
        with (
            patch.object(demos, "verified", return_value=False),
            patch.object(demos.requests, "get", return_value=ctx),
        ):
            for status in (206, 200, 404):
                ctx.__enter__.return_value.status_code = status
                with self.assertRaises(ai.Unavailable):
                    demos.photo_bytes("DEMO")
        self.assertEqual(demos.photo_bytes.cache_info().currsize, 0)

    @unittest.skipUnless(
        all((ai.CACHE / n).exists() for n in ai.SIZES)
        and all(
            (ai.CACHE / "demo-photos" / demos.filename(e)).exists()
            for e in demos.EXAMPLES
        ),
        "Requires private models and locally verified examples",
    )
    def test_all_five_live_visits_and_reports(self):
        t = AppTest.from_file(str(ai.ROOT / "app.py"), default_timeout=75).run()

        def click(label):
            next(b for b in t.button if b.label == label).click().run()
            self.assertFalse(t.exception)

        def move(route):
            t._page_hash = t.session_state["routes32"][route]._script_hash
            t.run()
            self.assertFalse(t.exception)

        for i, r in enumerate(demos.examples()):
            with self.subTest(grade=i):
                move("Dashboard")
                t.selectbox(key="home_demo52").select(r["patient"]).run()
                click("Try a demo photo")
                self.assertEqual(t.selectbox(key="patient32").value, r["patient"])
                click("Continue to images")
                click("Analyze image")
                row = t.session_state["current32"]
                self.assertEqual(row["reference_grade"], i)
                self.assertNotIn("recorded", row)
                for key in ("scores", "review"):
                    for left, right in zip(row[key], r[key]):
                        self.assertAlmostEqual(left, right, places=5)
                if i == 1:
                    self.assertIn(
                        "Both models rank Mild DR first.", [e.value for e in t.markdown]
                    )
                    self.assertFalse(
                        set(row["eyes"]["Right"])
                        & {"overlay", "explanation", "preview"}
                    )
                    self.assertFalse(t.get("imgs"))
                    self.assertTrue(
                        any(
                            "Possible mild DR" in x.value
                            and "Low confidence" in x.value
                            and "eye doctor" in x.value
                            for x in t.warning
                        )
                    )
                for record in (demos.ensure_report(r), row):
                    doc = PdfReader(io.BytesIO(base64.b64decode(record["pdf"])))
                    self.assertEqual(len(doc.pages), 7)
                    for page in doc.pages:
                        self.assertIn("RetinaAI V1.0", page.extract_text())
                    if i == 1:
                        self.assertFalse(any(page.images for page in doc.pages))
                        self.assertIn("Possible mild DR", doc.pages[0].extract_text())
                        self.assertIn("Low confidence", doc.pages[0].extract_text())
                        self.assertIn("Ophthalmologist", doc.pages[0].extract_text())
                        self.assertNotIn("Inconclusive", doc.pages[0].extract_text())
                        self.assertIn(
                            "Both models rank Mild DR first.",
                            doc.pages[2].extract_text(),
                        )
                        self.assertIn("46.2%", doc.pages[2].extract_text())
                    self.assertIn(
                        r["dataset"] + " reference " + str(i),
                        doc.pages[0].extract_text(),
                    )
                click("Open this visit in History")
                self.assertTrue(
                    any(b.label == "Download report" for b in t.get("download_button"))
                )
                self.assertEqual(t.text_input[0].value, row["id"])
                self.assertEqual(len(t.session_state["demo_runs52"]), i + 1)
                self.assertFalse(t.session_state["db"]["rows"])
        move("Analytics")
        self.assertEqual(t.metric[0].value, "10")
        t.radio(key="stats52").set_value("My records").run()
        self.assertEqual(t.metric[0].value, "0")
        move("History")
        t.radio[0].set_value("Demo only").run()
        self.assertFalse(t.exception)
