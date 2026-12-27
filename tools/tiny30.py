"""Evaluate an optional higher sensitivity policy. Fit thresholds only on development masks."""

import argparse, json
from pathlib import Path
import cv2
import numpy as np
from utils.fusion import sha
from utils.local28 import OUT, load_tree
from utils.candidates28 import verified
from utils.red_lesions import CHANNELS
from utils.regions30 import (
    HERE,
    REGIONS,
    propose,
    patch_scores,
    patch_net,
    supplement,
    infer_candidates,
)
from tools.lesion_review import counts
from tools.select_views import metrics


def fit(folder, config):
    baseline = OUT / "regions.json"
    settings = dict(model=sha(REGIONS), baseline=sha(baseline))
    old = json.loads(baseline.read_text())
    for i, k in enumerate(CHANNELS):
        samples = []
        spec = config[k]
        tree = load_tree(HERE / f"patch{i}.txt", spec["tree"])
        cnn = patch_net(HERE / f"patch{i}.keras", spec["cnn"])
        for name in config["split"]["val"]:
            with np.load(folder / (name + ".npz")) as d:
                x, m, p, y = d["x"], d["mean"], d["peak"], d["y"][:, :, i]
            previous = verified(x, m, p, OUT, old)[k]
            lab, f, tiles = propose(x, m, p, i)
            a = tree.predict(f, num_threads=1) if len(f) else np.empty(0)
            mix = spec["rule"]["mix"]
            pred = (1 - mix) * a + mix * patch_scores(cnn, tiles)
            samples.append((previous, lab, f, pred, y))
        before = metrics([counts(row[0], row[-1]) for row in samples])
        # An additional error-analysis layer. Reward tiny hits but cap extra marks.
        budget = 1.6 * before["extra"] + len(samples)
        choices = []
        for size in [6, 12, 24]:
            for minimum in [
                0.035,
                0.05,
                0.07,
                0.09,
                0.11,
                0.13,
                0.15,
                0.18,
                0.2,
                0.23,
                0.26,
                0.29,
                0.32,
                0.35,
                0.4,
                0.45,
                0.5,
                0.55,
                0.65,
                0.8,
                1.0,
            ]:
                rule = dict(size=size, minimum=minimum)
                out = metrics(
                    [counts(supplement(*row[:-1], rule), row[-1]) for row in samples]
                )
                if out["extra"] <= budget:
                    choices.append((out["tiny_recall"] + 0.12 * out["f1"], rule, out))
        _, rule, v = max(choices, key=lambda item: item[0])
        settings[k] = dict(rule=rule, previous=before, validation=v)
        print(k, rule, v, flush=True)
    (HERE / "tiny.json").write_text(json.dumps(settings, indent=2))


def evaluate(folder, config, new=False):
    old = json.loads((OUT / "regions.json").read_text())
    groups = (
        {
            "additional": [
                Path(r["name"]).stem
                for r in json.loads((HERE / "holdout.json").read_text())
                if r["name"].endswith(".jpg")
            ]
        }
        if new
        else {p: config["split"][p] for p in ("test", "ddr_test")}
    )
    results = {}
    for group, keys in groups.items():
        rows = {label: {"v29": [], "patch": [], "tiny": []} for label in CHANNELS}
        for k in keys:
            with np.load(folder / (k + ".npz")) as d:
                x, m, p, y = d["x"], d["mean"], d["peak"], d["y"]
            before = verified(x, m, p, OUT, old)
            extra = {}
            learned, _ = infer_candidates(x, m, p, supplemental=extra, baseline=before)
            for i, label in enumerate(CHANNELS):
                for mode, v in [("v29", before), ("patch", learned), ("tiny", extra)]:
                    rows[label][mode].append(counts(v[label], y[:, :, i]))
        results[group] = {
            k: {mode: metrics(v) for mode, v in table.items()}
            for k, table in rows.items()
        }
        print(group, results[group], flush=True)
    (HERE / ("holdout_scores.json" if new else "tiny_scores.json")).write_text(
        json.dumps(results, indent=2)
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", choices=["fit", "test", "additional"], default="fit")
    args = parser.parse_args()
    cfg = json.loads(REGIONS.read_text())
    if args.mode == "fit":
        fit(args.folder, cfg)
    else:
        evaluate(args.folder, cfg, args.mode == "additional")
