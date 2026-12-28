import base64, io, tempfile, unittest, zipfile
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from streamlit.testing.v1 import AppTest
import cloud_records as cr
import private_inference as ai


class TestBackend(unittest.TestCase):
    def test_model_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            for payload in (b"", b"x" * sum(ai.SIZES.values())):
                with self.assertRaises(ai.Unavailable):
                    ai.install(payload, Path(d))
            self.assertFalse(list(Path(d).iterdir()))
            with self.assertRaises(ai.Unavailable):
                ai.load({}, [Path(d)])

    def test_reject(self):
        for bad in [b"abc", b"", b"1" * 13000000]:
            with self.assertRaises(ValueError):
                ai.decode(bad)
        with self.assertRaises(ValueError):
            ai.grade(None, Image.new("RGB", (300, 300), "red"))

    def test_history(self):
        pic = Image.new("RGB", (300, 300), "red")
        r = dict(
            id="a123456789ab",
            file="=unsafe",
            patient="P1123456789",
            eye="Left",
            date="2026-12-01",
            scores=[1, 0, 0, 0, 0],
            review=[0, 1, 0, 0, 0],
            details={},
            demo=False,
        )
        r["pdf"] = base64.b64encode(cr.report(r, pic, pic)).decode()
        self.assertIn(b"'=unsafe", cr.history_csv([r]))
        person = dict(
            name="Demo", phone="", email="", diabetes="Unknown", consent="yes"
        )
        rec = dict(rows=[r], patients={r["patient"]: person})
        out = cr.backup(rec, "test-only-12345")
        self.assertEqual(cr.restore(out, "test-only-12345"), rec)
        with self.assertRaises(Exception):
            cr.restore(out, "incorrect-12345")
        with self.assertRaises(Exception):
            cr.restore(out[:-1] + bytes([out[-1] ^ 1]), "test-only-12345")
        with zipfile.ZipFile(io.BytesIO(cr.patient_zip(person, [r]))) as z:
            self.assertTrue(z.read(r["id"] + ".pdf").startswith(b"%PDF"))
            self.assertIn("history.csv", z.namelist())

    @unittest.skipUnless(
        all(
            (ai.CACHE / n).is_file() or (ai.ROOT / "browser-models" / n).is_file()
            for n in ai.SIZES
        ),
        "Private models absent",
    )
    def test_real_models(self):
        from skimage import data

        a, b = ai.load({})
        pic = Image.fromarray(data.retina())
        result = ai.grade(a, pic)
        self.assertGreater(result["fundus"], 0.7)
        self.assertEqual(len(result["scores"]), 5)
        self.assertEqual(ai.spots(b, pic).size, (1536, 1536))
        self.assertEqual(ai.explain(a, pic, 0, result["scores"][0]).size, (224, 224))
        with self.assertRaises(ValueError):
            ai.grade(a, Image.open(ai.ROOT / "docs/retina.png").convert("RGB"))

    def test_fetch(self):
        with patch.object(ai.requests, "get") as req:
            req.return_value.__enter__.return_value.status_code = 403
            with self.assertRaises(ai.Unavailable):
                ai.fetch("grade.onnx", {"token": "fixture", "repository": "owner/mock"})
            self.assertFalse(req.call_args.kwargs["allow_redirects"])

    @unittest.skipIf((ai.ROOT / "model/final_model.keras").is_file(), "Desktop mode")
    def test_isolation(self):
        def fresh():
            return AppTest.from_file(str(ai.ROOT / "app.py"), default_timeout=25).run()

        a = fresh()
        a.session_state["db"]["patients"]["P0"] = {"name": "Fixture"}
        self.assertFalse(fresh().session_state["db"]["patients"])
