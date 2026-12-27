"""Locked test evaluation. No changes to the fitted combiner are made here."""

import sys, json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from utils.fusion import FUSION, FOLDER, NAMES, checked_params, sha, predict_batch
from utils.validation import evaluate
from gpu.compare_frozen import FLAGGED


def report(y, p):
    d = evaluate(y, p)
    m = np.asarray(d["confusion_matrix"])
    recall = m.diagonal() / m.sum(axis=1)
    return dict(
        **d,
        balanced_accuracy=float(recall.mean()),
        mild_recall=float(recall[1]),
        mild_correct=int(m[1, 1]),
        mild_total=int(m[1].sum()),
        correct=int(m.trace()),
    )


def compare(x, y, s, g, params, external=False):
    candidates = {
        name: softmax(x[:, j * 5 : j * 5 + 5], axis=1) for j, name in enumerate(NAMES)
    }
    candidates["combined"] = predict_batch(x, params)
    scores = {}
    partitions = {k: np.flatnonzero(s == k) for k in np.unique(s)}
    if not external:
        partitions["pooled"] = np.arange(len(s))
        partitions["ddr_filtered"] = np.delete(partitions["ddr"], FLAGGED)
    for k, idx in partitions.items():
        r = {name: report(y[idx], p[idx]) for name, p in candidates.items()}
        hits = {name: p[idx].argmax(axis=1) == y[idx] for name, p in candidates.items()}
        for name in NAMES:
            r[name]["corrected_by_combination"] = int(
                (~hits[name] & hits["combined"]).sum()
            )
            r[name]["lost_by_combination"] = int((hits[name] & ~hits["combined"]).sum())
        print(
            k,
            [
                (name, round(v["accuracy"] * 100, 2), v["mild_correct"])
                for name, v in r.items()
            ],
            flush=True,
        )
        scores[k] = r
    return scores


def run(cache):
    version = sha(FUSION)
    params = checked_params(FUSION, version)
    result = {}
    groups = set()
    for part in ["val", "test", "external"]:
        with np.load(cache / (part + ".npz")) as data:
            x, y, s, g = [data[k] for k in ("x", "y", "s", "g")]
            assert params["models"] == json.loads(str(data["hashes"]))
            if part == "val":
                groups = set(g[s == "eye"])
                continue
            if part == "test":
                assert not groups.intersection(g[s == "eye"])
                assert {k: int((s == k).sum()) for k in np.unique(s)} == dict(
                    ddr=3690, eye=3442, retina=400, idrid=102, aptos=328
                )
            else:
                assert len(y) == 2999 and set(s) == {"fdr"}
            result.update(compare(x, y, s, g, params, part == "external"))
    (FOLDER / "results.json").write_text(
        json.dumps(dict(checksum=version, scores=result), indent=2)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
