"""Prepare the high-resolution four-view response cache and keep the folds separate."""

import argparse, json
from pathlib import Path
import numpy as np
import cv2
from utils.fusion import ROOT, sha
from utils.lesion_fusion import views
from utils.model_pipeline import load_model
from tools.candidates28 import additional
from tools.fetch_public import verify
from utils.local28 import OUT


def prepare(root, other, extra, cache):
    cache.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    model = ROOT / "detail/network.keras"
    meta = json.loads((ROOT / "detail/metrics.json").read_text())
    if (
        sha(model) != meta["sha256"]
        or json.loads((root / "split.json").read_text()) != meta["split"]
    ):
        raise ValueError("Unexpected lesion model or split")
    net = load_model(model)
    registry = {}
    seen = set()

    def add(k, group, read):
        if k in registry:
            raise ValueError(k)
        loc = cache / (k + ".npz")
        if not loc.exists():
            x, y = read()
            mean, peak = views(net, x)
            np.savez(loc, x=x, y=y, mean=mean, peak=peak)
        with np.load(loc) as d:
            from hashlib import sha256

            sig = sha256(d["x"].tobytes()).hexdigest()
        if sig in seen:
            raise ValueError("Duplicate image " + k)
        seen.add(sig)
        registry[k] = group
        (cache / "split.json").write_text(json.dumps(registry, indent=2))
        print(len(registry), group, k, flush=True)

    def old(k):
        with np.load(root / (k + ".npz")) as data:
            return data["x"], data["common"] > 0

    for part in ["train", "val", "test"]:
        for k in meta["split"][part]:
            add(k, part, lambda: old(k))
    for group, tag in [("sources", "train"), ("region_test", "ddr_test")]:
        items = json.loads((OUT / (group + ".json")).read_text())
        entries = {Path(a["name"]).name: a for a in items}
        for name in sorted(entries):
            if not name.endswith(".jpg"):
                continue
            path = other / name
            if all(
                verify(other / f, entries[f])
                for f in [name, path.stem + "_MA.tif", path.stem + "_HE.tif"]
            ):
                add("DDR_" + path.stem, tag, lambda: additional(path))
    for path in sorted(extra.glob("*.jpg")):
        if all(path.with_name(path.stem + s).exists() for s in ["_MA.tif", "_HE.tif"]):
            add("DDR_" + path.stem, "extra", lambda: additional(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["root", "other", "extra", "cache"]:
        p.add_argument(k, type=Path)
    prepare(**vars(p.parse_args()))
