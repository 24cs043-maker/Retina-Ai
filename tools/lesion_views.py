"""Cache aggregate scores only for validation and testing, never for distribution."""

import json, sys
from pathlib import Path
import numpy as np
from utils.lesion_fusion import views
from utils.red_lesions import project, infer
from utils.studies import ROOT
from utils.model_pipeline import load_model
from utils.imaging import digest


def run(source, dest):
    meta = json.loads((ROOT / "detail/metrics.json").read_text())
    path = ROOT / "detail/network.keras"
    if digest(path) != meta["sha256"]:
        raise ValueError("Model mismatch")
    net = load_model(path)
    dest.mkdir(exist_ok=True)
    for split in ["val", "test"]:
        for name in meta["split"][split]:
            with np.load(source / (name + ".npz")) as f:
                x = f["x"]
                truth = f["common"] > 0
            native = infer(net, x)
            mean, peak = views(net, x, native)
            np.savez(
                dest / (name + ".npz"),
                mean=mean,
                peak=peak,
                raw=project(native),
                y=truth,
            )
            print(split, name, flush=True)


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
