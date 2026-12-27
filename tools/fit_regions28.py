"""Fit a candidate verifier on training photos. Choose region cutoffs on 11 validation photos only."""

import json, sys
from pathlib import Path
import cv2, numpy as np
import lightgbm as lgb
from utils.fusion import ROOT, sha
from utils.red_lesions import CHANNELS
from utils.candidates28 import mask
from tools.lesion_review import counts
from tools.select_views import metrics

cv2.setNumThreads(1)
OUT = ROOT / "local28"


def fit(cache):
    split = json.loads((cache / "split.json").read_text())
    assert len(set(sum(split.values(), []))) == sum(map(len, split.values()))
    out = {}
    old = json.loads((ROOT / "fusion/lesions.json").read_text())
    for i, k in enumerate(CHANNELS):

        def read(part, names):
            data = []
            for n in split[part]:
                with np.load(cache / (n + ".npz")) as d:
                    data.append(tuple(d[key + str(i)] for key in names))
            return data

        pairs = read("train", ["x", "y"]) + read("new", ["x", "y"])
        x, y = map(np.concatenate, zip(*pairs))
        hp = dict(
            objective="binary",
            num_leaves=10,
            min_data_in_leaf=38,
            learning_rate=0.055,
            feature_fraction=0.84,
            seed=28,
            verbosity=-1,
            num_threads=2,
            force_col_wise=True,
            deterministic=True,
        )
        base = lgb.train(hp, lgb.Dataset(x, label=y.astype(int)), num_boost_round=52)
        hard = (~y) & (base.predict(x, num_threads=1) > 0.32)
        w = np.where(hard, 1.6, 1.0)
        tree = lgb.train(
            hp, lgb.Dataset(x, label=y.astype(int), weight=w), num_boost_round=88
        )
        path = OUT / f"region{i}.txt"
        tree.save_model(str(path))

        def predictions(part):
            return [
                (
                    lab,
                    a,
                    tree.predict(a, num_threads=1) if len(a) else np.array([]),
                    ref,
                )
                for lab, a, ref in read(part, ["lab", "x", "ref"])
            ]

        def assess(rows, rule):
            return metrics(
                [counts(mask(lab, a, p, rule), ref) for lab, a, p, ref in rows]
            )

        val = predictions("val")
        prior = old[k]["val"]
        grid = []
        for area in [4, 10, 20] if i == 0 else [10, 35, 70]:
            for tiny in [0.10, 0.16, 0.22, 0.28, 0.34, 0.40, 0.48, 0.56, 0.65, 0.75]:
                for large in [0.14, 0.23, 0.32, 0.41, 0.50, 0.59, 0.68, 0.77]:
                    rule = dict(small=tiny, large=large, area=area)
                    v = assess(val, rule)
                    # Mixture of region F1, tiny recall and total recall. Penalize excess marks.
                    score = (
                        v["f1"]
                        + 0.37 * v["tiny_recall"]
                        + 0.30 * v["recall"]
                        + 0.12 * v["pixel_dice"]
                        - 0.4 * max(0.0, v["extra"] / max(1, prior["extra"]) - 1.14)
                    )
                    grid.append((score, rule, v))
        _, rule, v = max(grid, key=lambda row: row[0])
        out[k] = dict(
            file=path.name,
            sha256=sha(path),
            rule=rule,
            val=v,
            candidates=len(x),
            hard_negatives=int(hard.sum()),
            positive=int(y.sum()),
            photos=len(pairs),
            new_ddr=len(split["new"]),
            settings=len(grid),
        )
        print(k, out[k], flush=True)
    # Both sets of rules are locked before testing.
    for i, k in enumerate(CHANNELS):
        tree = lgb.Booster(model_file=str(OUT / out[k]["file"]))
        out[k]["test"] = assess(predictions("test"), out[k]["rule"])
        print(k, out[k]["test"], flush=True)
    (OUT / "regions.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
