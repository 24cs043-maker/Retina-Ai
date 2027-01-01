"""Verify private desktop files locally before starting the app."""

from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]


def verify():
    manifest = json.loads((ROOT / "private-checksums.json").read_text())
    for name, digest in manifest.items():
        if not name.startswith("model/"):
            continue
        path = (ROOT / name).resolve()
        if not path.is_relative_to(ROOT / "model") or not path.is_file():
            raise SystemExit(
                "Unpack RetinaAI-V1.0-Private-Models.zip beside app.py first. Missing "
                + name
            )
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise SystemExit(
                    "Private pack mismatch. Restore the release copy of " + name
                )


if __name__ == "__main__":
    verify()
