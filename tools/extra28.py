"""Fetch only the additional annotated DDR inputs listed in this release."""

import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tools.fetch_public import fetch
from utils.local28 import OUT
import argparse


def get(dest, check):
    for part, name in [("new", "sources.json"), ("ddrtest", "region_test.json")]:
        rows = json.loads((OUT / name).read_text())

        def download(item):
            row = dict(item, name=Path(item["name"]).name)
            fetch(dest / part, row, check)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(download, rows))
        print(part, len(rows), "files verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    get(a.dest, a.check)
