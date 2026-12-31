"""Exercise the cold and warm paths without a credential or network."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import private_inference as ai


def response(status, raw=b""):
    ctx = MagicMock()
    ctx.__enter__.return_value.status_code = status
    ctx.__enter__.return_value.raw.read.return_value = raw
    return ctx


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.cache = root / "cache"
        self.config = dict(repository="owner/private", token="test-only")
        self.files = {"grade.onnx": b"grade", "detail.onnx": b"detail"}
        self.enterContext(patch.multiple(
            ai, ROOT=root, CACHE=self.cache,
            SIZES={k: len(v) for k, v in self.files.items()},
            CHECKS={"browser-models/" + k: hashlib.sha256(v).hexdigest()
                    for k, v in self.files.items()},
        ))
        self.engine = self.enterContext(patch.object(ai, "engine", side_effect=lambda b: b))
        self.get = self.enterContext(patch.object(ai.requests, "get"))
        self.enterContext(patch.object(ai.time, "sleep"))

    def test_rebuild_corruption_and_warm_restart(self):
        pair = tuple(self.files.values())
        self.get.side_effect = [response(200, b) for b in pair * 2]
        self.assertEqual(ai.load(self.config), pair)
        self.assertEqual(ai.load({}), pair)
        self.assertEqual(self.get.call_count, 2)
        (self.cache / "grade.onnx").write_bytes(b"wrong")
        self.assertEqual(ai.load(self.config), pair)
        self.assertEqual(self.get.call_count, 4)
        self.assertEqual(ai.load({}), pair)

    def test_transient_errors_and_read_only_cache(self):
        self.get.side_effect = [
            response(503), ai.requests.Timeout(), response(200, b"grade"),
            response(200, b"det"), response(200, b"detail"),
        ]
        with patch.object(ai, "install", side_effect=PermissionError):
            self.assertEqual(ai.load(self.config), tuple(self.files.values()))
        self.assertEqual(self.get.call_count, 5)

    def test_damaged_second_file_never_starts_sessions(self):
        self.get.side_effect = [response(200, b"grade"), response(200, b"damage")]
        with self.assertRaises(ai.Unavailable):
            ai.load(self.config)
        self.engine.assert_not_called()
        self.assertFalse(self.cache.exists())

    def test_no_redirects_auth_retries_or_secret_logging(self):
        for status in (302, 401, 403, 404):
            self.get.return_value = response(status)
            with self.assertLogs(ai.LOG) as logs, self.assertRaises(ai.Unavailable):
                ai.load(self.config)
            self.assertNotIn(self.config["token"], str(logs.output))
            self.assertFalse(self.get.call_args.kwargs["allow_redirects"])
        self.assertEqual(self.get.call_count, 4)

    def test_no_config_or_network(self):
        with self.assertRaises(ai.Unavailable):
            ai.load({})
        self.get.assert_not_called()
        self.get.side_effect = ai.requests.Timeout("test-only")
        with self.assertLogs(ai.LOG) as logs, self.assertRaises(ai.Unavailable):
            ai.load(self.config)
        self.assertNotIn("test-only", str(logs.output))
        self.assertEqual(self.get.call_count, 3)
