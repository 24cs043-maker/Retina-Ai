"""Fit lesion recheck on training masks and set a validation false-mark budget."""

import json, argparse
import numpy as np, cv2, lightgbm as lgb
from pathlib import Path
from utils.verify31 import DIR, proposals, select, CHANNELS, sha
from utils.regions30 import HERE, REGIONS, infer_candidates
from utils.candidates28 import verified
from utils.local28 import OUT
from tools.lesion_review import counts
from tools.select_views import metrics


def prepare(folder, cache, keys):
    cache.mkdir(parents=True, exist_ok=True)
    old = json.loads((OUT / "regions.json").read_text())
    for j, k in enumerate(keys):
        dest = cache / (k + ".npz")
        if dest.exists():
            continue
        with np.load(folder / (k + ".npz")) as z:
            x, m, p, y = z["x"], z["mean"], z["peak"], z["y"]
        base = verified(x, m, p, OUT, old)
        orig = {}
        infer_candidates(x, m, p, supplemental=orig, baseline=base)
        obj = dict(y=y)
        for i, name in enumerate(CHANNELS):
            lab, f = proposals(x, m, p, i, orig[name])
            obj.update({f"f{i}": f, f"l{i}": lab, f"b{i}": orig[name]})
        np.savez_compressed(dest, **obj)
        if j % 20 == 0:
            print("prepared", j, flush=True)


def samples(cache, keys, i):
    for k in keys:
        with np.load(cache / (k + ".npz")) as z:
            yield z[f"l{i}"], z[f"f{i}"], z["y"][:, :, i].astype(bool), z[f"b{i}"]


def train(rows, i):
    features = []
    labels = []
    weights = []
    for lab, f, y, base in rows:
        _, tags, st, _ = cv2.connectedComponentsWithStats(y.astype("uint8"))
        tiny = y & (st[:, 4][tags] <= 6)
        label = np.bincount(lab[y], minlength=len(f) + 1)[1:] > 0
        rare = np.bincount(lab[tiny], minlength=len(f) + 1)[1:] > 0
        features.append(f)
        labels.append(label)
        weights.append(np.where(rare, 4.0, np.where(label, 1.3, 1.0)))
    a = np.vstack(features)
    b = np.concatenate(labels)
    model = lgb.train(
        dict(
            objective="binary",
            seed=310 + i,
            learning_rate=0.05,
            verbosity=-1,
            num_leaves=13,
            feature_fraction=0.65,
            bagging_fraction=0.85,
            bagging_freq=1,
            lambda_l2=2,
            min_data_in_leaf=25,
            num_threads=2,
        ),
        lgb.Dataset(a, label=b.astype(int), weight=np.concatenate(weights)),
        num_boost_round=105,
    )
    path = DIR / f"check{i}.txt"
    model.save_model(str(path))
    return model, dict(sha256=sha(path), n=len(a), positives=int(sum(b)))


def score(rows, model, rule=None):
    before = metrics([counts(b, y) for _, _, y, b in rows])
    pred = [
        (l, f, model.predict(f, num_threads=1) if len(f) else np.empty(0), y)
        for l, f, y, b in rows
    ]

    def evaluate(r):
        return metrics([counts(select(l, f, s, r), y) for l, f, s, y in pred])

    if rule is None:
        best = -1
        for small in [0.06, 0.10, 0.14, 0.18, 0.24, 0.30, 0.4, 0.55, 0.7, 1.1]:
            for large in [0.12, 0.3, 0.5, 0.66, 0.8, 1.1]:
                for more in [0.15, 0.28, 0.44, 0.6, 0.8, 1.1]:
                    r = [small, large, more]
                    v = evaluate(r)
                    utility = v["tiny_recall"] + 0.30 * v["f1"] + 0.12 * v["recall"]
                    if utility > best and v["extra"] <= 0.85 * before["extra"]:
                        rule = r
                        best = utility
    return dict(before=before, after=evaluate(rule), rule=rule)


def run(folder, additional, cache):
    cv2.setNumThreads(1)
    split = json.loads(REGIONS.read_text())["split"]
    split["additional"] = [
        Path(r["name"]).stem
        for r in json.loads((HERE / "holdout.json").read_text())
        if r["name"].endswith(".jpg")
    ]
    for k in ("train", "val"):
        prepare(folder, cache, split[k])
    d = {}
    trees = []
    for i, label in enumerate(CHANNELS):
        tree, d[label] = train(samples(cache, split["train"], i), i)
        trees.append(tree)
        d[label].update(score(list(samples(cache, split["val"], i)), tree))
        print(label, d[label], flush=True)
    (DIR / "review.json").write_text(json.dumps(d, indent=2))
    result = {}
    for k in ("test", "ddr_test", "additional"):
        prepare(additional if k == "additional" else folder, cache, split[k])
        result[k] = {
            name: score(list(samples(cache, split[k], i)), trees[i], d[name]["rule"])
            for i, name in enumerate(CHANNELS)
        }
        print(k, result[k], flush=True)
    (DIR / "lesions.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "additional", "cache"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
