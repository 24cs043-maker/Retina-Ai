"""Rebuild the research input directory. See STUDIES.md for attribution and scope."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import requests

MANIFEST = Path(__file__).with_name("public_sources.json")


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == entry["sha256"]


def fetch(root, entry, check=False):
    dest = root / entry["name"]
    if not check:
        dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if verify(dest, entry):
            return
        raise ValueError(f"Different file at {dest}. Move it aside before retrying.")
    if check:
        raise FileNotFoundError(dest)
    for address in entry["urls"]:
        temp = None
        try:
            with requests.get(address, timeout=(15, 120), stream=True) as resp:
                resp.raise_for_status()
                with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
                    temp = Path(f.name)
                    for chunk in resp.iter_content(262144):
                        f.write(chunk)
                        if f.tell() > entry["bytes"]:
                            raise ValueError("Unexpected size")
            if not verify(temp, entry):
                raise ValueError("Source content changed")
            temp.replace(dest)
            return
        except (requests.RequestException, ValueError) as exc:
            print("Unavailable or changed", address, type(exc).__name__)
        finally:
            if temp:
                temp.unlink(missing_ok=True)
    raise ValueError(f"No verified download for {dest.name}")


def main():
    files = json.loads(MANIFEST.read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument("--only", nargs="+", choices=sorted({row["group"] for row in files}))
    p.add_argument(
        "--check", action="store_true", help="Verify already downloaded sources offline"
    )
    a = p.parse_args()
    a.destination.mkdir(exist_ok=True, parents=True)
    failures = []
    for row in files:
        if a.only and row["group"] not in a.only:
            continue
        try:
            fetch(a.destination, row, a.check)
            print("Verified", row["name"], flush=True)
        except (OSError, ValueError) as exc:
            failures.append(str(exc))
    if failures:
        raise SystemExit("\n".join(failures))


if __name__ == "__main__":
    main()
