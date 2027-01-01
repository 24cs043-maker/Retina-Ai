"""Prepare frozen Ensemble teacher outputs. Raw inputs and caches stay outside the archive."""

import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from config import PROJECT_DIR
from gpu.replay import sources
from utils.fusion import Trio, sha
from utils.local28 import LOCAL, read_params, predict_all
from utils.retinal28 import retinal
from tools.fetch_public import verify


def extract(root, dest):
    cv2.setNumThreads(1)
    dest.mkdir(exist_ok=True, parents=True)
    for entry in json.loads((PROJECT_DIR / "gpu/sources.json").read_text()):
        if entry["name"] in (
            "retina224.npz",
            "aptos.parquet",
            "ind_train.parquet",
            "ind_test.parquet",
        ):
            if not verify(root / entry["name"], entry):
                raise ValueError(entry["name"])
    engine = Trio()
    par = read_params(sha(LOCAL))
    for name, part, x, y in sources(root):
        key = name + "_" + part
        target = dest / (key + ".npz")
        if target.exists():
            continue
        print(key, len(y), flush=True)
        np.save(dest / (key + ".npy"), x)
        features = []
        for i in range(0, len(x), 24):
            rows = x[i : i + 24]
            features.append(engine.extract(rows))
            if i % 240 == 0:
                print(i, flush=True)
        f = np.vstack(features)
        r = np.stack([retinal(a) for a in x])
        p, _ = predict_all(f, r, par)
        np.savez(target, y=y, f=f, r=r, **p)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dest", type=Path)
    a = parser.parse_args()
    extract(a.root, a.dest)
