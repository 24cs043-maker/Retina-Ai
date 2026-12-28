"""Maintainer-only fixed release builder. No uploads or network access."""

import hashlib, json, sys, os
from pathlib import Path

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    pins = json.loads(
        (Path(__file__).resolve().parents[1] / "private-checksums.json").read_text()
    )
    parts = []
    for name in ["grade.onnx", "detail.onnx"]:
        data = (folder / name).read_bytes()
        if hashlib.sha256(data).hexdigest() != pins["browser-models/" + name]:
            raise SystemExit("Private release mismatch")
        parts.append(data)
    out = Path.home() / "retina-release.r32"
    with os.fdopen(
        os.open(out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
    ) as f:
        f.write(b"".join(parts))
    print("Keep this release private.", out)
