"""Second, exploratory tiny haemorrhage experiment. Never fit on test masks."""

import argparse, json
from pathlib import Path
import cv2
import numpy as np
import lightgbm as lgb
from utils.fusion import sha
from utils.regions30 import HERE, REGIONS, infer_candidates
from utils.local28 import OUT
from utils.candidates28 import verified
from utils.tiny_he30 import proposals, add
from tools.lesion_review import counts
from tools.select_views import metrics


def train(folder):
    cv2.setNumThreads(1)
    groups = json.loads(REGIONS.read_text())["split"]
    train = []
    val = []
    base = json.loads((OUT / "regions.json").read_text())
    for part in ["train", "val"]:
        for k in groups[part]:
            with np.load(folder / (k + ".npz")) as d:
                x, mean, peak, truth = d["x"], d["mean"], d["peak"], d["y"][:, :, 1]
            a, y, z = proposals(x, mean, peak)
            if part == "train":
                _, cc, st, _ = cv2.connectedComponentsWithStats(
                    truth.astype("uint8"), connectivity=8
                )
                tiny = np.r_[False, st[1:, 4] <= 6][cc]
                label = cv2.dilate(tiny.astype("uint8"), np.ones((3, 3), "uint8"))[y, z]
                train.append((a, label))
            else:
                old = verified(x, mean, peak, OUT, base)
                extra = {}
                infer_candidates(
                    x, mean, peak, supplemental=extra, baseline=old, use_he=False
                )
                val.append((extra["Haemorrhages"], a, y, z, truth))
    a, t = np.vstack([r[0] for r in train]), np.concatenate([r[1] for r in train])
    print("Specialist positives", int(t.sum()), len(t), flush=True)
    model = lgb.train(
        dict(
            objective="binary",
            num_threads=2,
            learning_rate=0.065,
            num_leaves=9,
            min_data_in_leaf=24,
            scale_pos_weight=30,
            feature_fraction=0.8,
            lambda_l2=2,
            seed=30,
            verbosity=-1,
        ),
        lgb.Dataset(a, label=t),
        num_boost_round=65,
    )
    fn = HERE / "tiny_he.txt"
    model.save_model(str(fn))
    rows = [
        (m, model.predict(f, num_threads=1) if len(f) else np.empty(0), y, x, b)
        for m, f, y, x, b in val
    ]
    origin = metrics([counts(m, b) for m, p, y, x, b in rows])
    choices = []
    for limit in range(1, 4):
        for cut in [0.01, 0.03, 0.05, 0.08, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65]:
            v = metrics(
                [counts(add(m, y, x, p, limit, cut), b) for m, p, y, x, b in rows]
            )
            choices.append((v["tiny_recall"] + 0.2 * v["f1"], limit, cut, v))
    _, limit, cut, v = max(choices, key=lambda r: r[0])
    active = v["tiny_hits"] > origin["tiny_hits"]
    spec = dict(
        limit=limit if active else 0,
        cut=cut,
        before=origin,
        validation=v,
        sha256=sha(fn),
        positive=int(t.sum()),
        candidates=len(t),
    )
    print(spec)
    (HERE / "tiny_he.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    train(p.parse_args().folder)
