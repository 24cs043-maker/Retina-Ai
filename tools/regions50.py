"""Train and test an offline red-region reranker on cached, aligned 512px maps."""

from pathlib import Path
import argparse, json, sys
import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate42 import lesion_counts, summary


def component_features(q, g):
    # Both probability maps are max-pooled over each 2x3 cell.
    mask = (q[:, :, 0] > 0.15) | (q[:, :, 1] > 0.3)
    n, lab, stats, centroid = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    areas = stats[1:, 4]
    ys, xs = np.where(mask)
    ix = lab[ys, xs] - 1
    width, height = stats[1:, 2:4].T
    features = [
        np.log1p(areas),
        areas / (width * height),
        np.minimum(width / height, height / width),
        np.linalg.norm(centroid[1:] - 256, axis=1),
        np.full(n - 1, np.log(n)),
    ]
    gray = g.astype("f")
    for im in (
        q[:, :, 0],
        q[:, :, 1],
        gray,
        cv2.GaussianBlur(gray, (0, 0), 2) - gray,
        cv2.GaussianBlur(gray, (0, 0), 8) - gray,
    ):
        a = im[ys, xs]
        maximum = np.full(n - 1, -np.inf)
        np.maximum.at(maximum, ix, a)
        features.extend((maximum, np.bincount(ix, weights=a, minlength=n - 1) / areas))
    return np.column_stack(features), lab


def read(p):
    with np.load(p) as d:
        q, g, m = d["q"], d["gray"], d["m"]
    if q.shape != (512, 512, 2) or g.shape != m.shape or m.shape != (512, 512):
        raise ValueError("Expected aligned 512 pixel maps")
    x, lab = component_features(q, g)
    y = np.bincount(lab[m], minlength=len(x) + 1)[1:] > 0
    return x, y, lab.astype(np.uint16), m, (q[:, :, 0] > 0.43) | (q[:, :, 1] > 0.64)


def evaluate(rows, model, cutoffs):
    counts = np.zeros((1 + len(cutoffs), 5), dtype=int)
    for x, _, lab, m, base in rows:
        scores = model.predict_proba(x)[:, 1] if len(x) else np.empty(0)
        counts[0] += lesion_counts(m, base)
        for j, t in enumerate(cutoffs, 1):
            counts[j] += lesion_counts(m, np.r_[False, scores >= t][lab])
    return counts


def run(root):
    keys = ["train", "val", "test"]
    data = {k: sorted((root / k).glob("*.npz")) for k in keys}
    if len(set(p.stem for paths in data.values() for p in paths)) != sum(
        map(len, data.values())
    ):
        raise ValueError("Repeated image ID")
    samples = [read(p)[:2] for p in data["train"]]
    x, y = map(np.concatenate, zip(*samples))
    model = ExtraTreesClassifier(
        n_estimators=120,
        max_features=0.65,
        min_samples_leaf=12,
        n_jobs=3,
        random_state=50,
    ).fit(x, y)
    model.n_jobs = 1
    cutoffs = np.arange(0.05, 0.81, 0.025)
    values = evaluate(map(read, data["val"]), model, cutoffs)
    valid = [i for i, r in enumerate(values[1:]) if r[2] <= values[0, 2]]
    choice = max(valid, key=lambda i: values[i + 1, 4] + 0.2 * values[i + 1, 1])
    cutoff = float(cutoffs[choice])
    joblib.dump((model, cutoff), root / "regions50.joblib", compress=3)
    result = dict(train=len(samples), components=len(y), cutoff=cutoff)
    for name, paths in [
        ("validation", data["val"]),
        ("DDR", [p for p in data["test"] if not p.stem.startswith("IDRiD")]),
        ("IDRiD", [p for p in data["test"] if p.stem.startswith("IDRiD")]),
    ]:
        a, b = evaluate(map(read, paths), model, [cutoff])
        result[name] = {
            "images": len(paths),
            "Standard": summary(a),
            "Experimental": summary(b),
        }
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(run(cli.parse_args().root), indent=2))
