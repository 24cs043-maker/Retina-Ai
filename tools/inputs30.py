"""Fetch or check only the fixed public inputs for the local Patch experiments."""

from pathlib import Path
import argparse
import json
import numpy as np
import cv2
from config import PROJECT_DIR
from tools.fetch_public import fetch
from utils.regions30 import HERE
from utils.local28 import OUT


def entries(group):
    records = json.loads((PROJECT_DIR / "gpu/sources.json").read_text())
    original = json.loads((PROJECT_DIR / "tools/public_sources.json").read_text())
    legacy = [r for r in original if r["group"] in ("ddr", "lesions")]
    if group == "grades":
        return records[:7] + records[-4:]
    if group == "external":
        return [r for r in original if r["group"] == "fdr"]
    if group == "base":
        return legacy
    if group == "other":
        return [
            dict(r, name=Path(r["name"]).name)
            for filename in ["sources.json", "region_test.json"]
            for r in json.loads((OUT / filename).read_text())
        ]
    return json.loads((HERE / (group + ".json")).read_text())


def holdout(root):
    from tools.candidates28 import additional
    from utils.lesion_fusion import views
    from utils.fusion import ROOT, sha
    from utils.model_pipeline import load_model

    model = ROOT / "detail/network.keras"
    if sha(model) != json.loads((HERE / "regions.json").read_text())["base"]:
        raise ValueError("Backbone changed")
    net = load_model(model)
    for r in entries("holdout"):
        image = root / r["name"]
        if image.suffix == ".jpg":
            x, y = additional(image)
            mean, peak = views(net, x)
            np.savez(root / (image.stem + ".npz"), x=x, y=y, mean=mean, peak=peak)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "group", choices=["grades", "external", "base", "other", "extra", "holdout"]
    )
    p.add_argument("--check", action="store_true")
    p.add_argument(
        "--prepare", action="store_true", help="Build the additional lesion test cache"
    )
    a = p.parse_args()
    for r in entries(a.group):
        fetch(a.destination, r, check=a.check)
    if a.prepare:
        if a.group != "holdout":
            p.error("--prepare requires holdout")
        holdout(a.destination)
