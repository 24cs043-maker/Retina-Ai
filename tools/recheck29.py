"""Replay existing test splits on CPU with local data only. No training or downloads."""

import argparse
import json
from pathlib import Path

import numpy as np

from config import PROJECT_DIR
from tools.fetch_public import verify
from utils.benchmarks28 import load
from utils.fusion import ROOT, Trio, sha
from utils.local28 import OUT, LOCAL, predict_all, read_params
from utils.retinal28 import retinal


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def grades(root):
    from gpu.replay import sources

    entries = {a["name"]: a for a in read(PROJECT_DIR / "gpu/sources.json")}
    for name in (
        "retina224.npz",
        "aptos.parquet",
        "ind_train.parquet",
        "ind_test.parquet",
    ):
        if not verify(root / name, entries[name]):
            raise ValueError(f"Missing or different input file {name}")
    engine = Trio()
    params = read_params(sha(LOCAL))
    saved = load()
    sets = {}
    for name, split, images, labels in sources(root):
        if split != "test":
            continue
        features = np.vstack(
            [engine.extract(images[i : i + 24]) for i in range(0, len(images), 24)]
        )
        measurements = np.stack([retinal(im) for im in images])
        scores, _ = predict_all(features, measurements, params)
        sets[name] = {}
        for key, values in scores.items():
            cm = np.zeros((5, 5), int)
            np.add.at(cm, (labels.astype(int), values.argmax(1)), 1)
            if not np.array_equal(cm, saved[name][key]["confusion_matrix"]):
                raise ValueError(f"Confusion matrix differs for {name} / {key}")
            sets[name][key] = {
                "images": len(images),
                "correct": int(cm.trace()),
                "mild_correct": int(cm[1, 1]),
                "mild_total": int(cm[1].sum()),
                "confusion_matrix": cm.tolist(),
            }
    if set(sets) != {"retina", "aptos", "idrid"}:
        raise ValueError("Incomplete grading splits")
    return sets


def regions(root):
    from utils.red_lesions import CHANNELS
    from utils.candidates28 import verified
    from utils.lesion_fusion import views
    from utils.model_pipeline import load_model
    from tools.select_views import metrics
    from tools.lesion_review import counts

    meta = read(ROOT / "detail/metrics.json")
    files = meta["split"]["test"]
    network = ROOT / "detail/network.keras"
    if files != read(root / "split.json")["test"] or sha(network) != meta["sha256"]:
        raise ValueError("Unexpected lesion split or weights")
    cfg = read(OUT / "regions.json")
    net = load_model(network)
    rows = {k: [] for k in CHANNELS}
    for name in files:
        with np.load(root / (name + ".npz"), allow_pickle=False) as data:
            x, y = data["x"], data["common"] > 0
        mean, peak = views(net, x)
        accepted = verified(x, mean, peak, OUT, cfg)
        for i, k in enumerate(CHANNELS):
            rows[k].append(counts(accepted[k], y[:, :, i]))
    result = {k: metrics(values) for k, values in rows.items()}
    for k, row in result.items():
        if row != cfg[k]["test"]:
            raise ValueError(f"Candidate results differ for {k}")
    return {"images": len(files), "metrics": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--grades",
        type=Path,
        help="Directory containing the four original grading files",
    )
    parser.add_argument(
        "--regions",
        type=Path,
        help="Prepared IDRiD patches directory including split.json",
    )
    args = parser.parse_args()
    if not args.grades and not args.regions:
        parser.error("Supply --grades, --regions or both")
    results = {}
    if args.grades:
        results["grades"] = grades(args.grades)
    if args.regions:
        results["regions"] = regions(args.regions)
    print(json.dumps(results, indent=2))
