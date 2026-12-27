"""Train two red-lesion patch classifiers. Select thresholds using development masks only."""

import argparse, json
from pathlib import Path
import numpy as np
import cv2
from utils.regions30 import HERE, propose, patch_scores, mask
from utils.fusion import ROOT, sha
from utils.red_lesions import CHANNELS
from utils.local28 import OUT
from utils.candidates28 import verified
from tools.lesion_review import counts
from tools.select_views import metrics

cv2.setNumThreads(1)


def data(folder, k, i):
    with np.load(folder / (k + ".npz")) as d:
        x, mean, peak, y = d["x"], d["mean"], d["peak"], d["y"][:, :, i]
    lab, f, p = propose(x, mean, peak, i)
    assert lab.max() == len(f)
    hits = np.bincount(lab[y], minlength=len(f) + 1)[1:] > 0
    _, cc, st, _ = cv2.connectedComponentsWithStats(y.astype("uint8"), connectivity=8)
    tiny = np.r_[False, st[1:, 4] <= 6][cc]
    rare = np.bincount(lab[tiny], minlength=len(f) + 1)[1:] > 0
    return lab, f, p, hits, rare, y


def training(folder, keys, i):
    import tensorflow as tf
    import lightgbm as lgb

    tf.keras.utils.set_random_seed(303 + i)
    rng = np.random.default_rng(303 + i)
    x = []
    patches = []
    targets = []
    rare = []
    for k in keys:
        _, a, b, y, t, _ = data(folder, k, i)
        x.append(a)
        patches.append(b)
        targets.append(y)
        rare.append(t)
    a, b, y, t = (
        np.vstack(x),
        np.vstack(patches),
        np.concatenate(targets),
        np.concatenate(rare),
    )
    print(CHANNELS[i], len(keys), a.shape, y.sum(), t.sum(), flush=True)
    weights = 1.0 + t * 1.8
    opts = dict(
        objective="binary",
        num_threads=2,
        seed=314,
        verbosity=-1,
        learning_rate=0.05,
        num_leaves=13,
        min_data_in_leaf=30,
        feature_fraction=0.78,
        lambda_l2=1.0,
    )

    def tree(w):
        return lgb.train(
            opts, lgb.Dataset(a, label=y.astype(int), weight=w), num_boost_round=92
        )

    first = tree(weights)
    hard = (first.predict(a, num_threads=1) > 0.21) & ~y
    weights[hard] *= 1.55
    model = tree(weights)
    model.save_model(str(HERE / f"patch{i}.txt"))
    L = tf.keras.layers
    net = tf.keras.Sequential(
        [L.Input((24, 24, 3)), L.Rescaling(1 / 36, offset=-128 / 36)]
    )
    for width in (8, 16, 24):
        net.add(L.Conv2D(width, 3, padding="same", activation="relu"))
        net.add(L.MaxPool2D())
    net.add(L.Flatten())
    net.add(L.Dense(24, activation="relu"))
    net.add(L.Dropout(0.16))
    net.add(L.Dense(1, activation="sigmoid"))
    optimizer = tf.keras.optimizers.Adam(0.002)

    @tf.function
    def step(batch, truth, sw):
        with tf.GradientTape() as tape:
            p = tf.clip_by_value(net(batch, training=True)[:, 0], 1e-6, 1 - 1e-6)
            pt = tf.where(truth, p, 1 - p)
            loss = -tf.reduce_mean(sw * tf.pow(1 - pt, 1.25) * tf.math.log(pt))
        optimizer.apply_gradients(
            zip(tape.gradient(loss, net.trainable_variables), net.trainable_variables)
        )
        return loss

    pos = np.where(y)[0]
    neg = np.where(~y)[0]
    difficult = np.where(hard)[0]
    if not len(difficult):
        difficult = neg
    for turn in range(480):
        if turn == 350:
            optimizer.learning_rate.assign(0.0005)
        idx = np.r_[rng.choice(pos, 36), rng.choice(neg, 76), rng.choice(difficult, 16)]
        tiles = b[idx].astype("float32")
        if rng.random() < 0.5:
            tiles = tiles[:, :, ::-1]
        tiles = np.rot90(tiles, int(rng.integers(4)), axes=(1, 2))
        tiles = (tiles - 128) * rng.uniform(0.85, 1.15) + 128
        loss = step(
            tiles.astype("float32"), y[idx], (1.0 + 0.5 * t[idx]).astype("float32")
        )
        if turn % 120 == 0:
            print("step", turn, float(loss), flush=True)
    net.save(HERE / f"patch{i}.keras")
    return (
        model,
        net,
        dict(
            cnn=sha(HERE / f"patch{i}.keras"),
            tree=sha(HERE / f"patch{i}.txt"),
            training_candidates=len(y),
            positive=int(y.sum()),
            tiny=int(t.sum()),
            hard_negatives=int(hard.sum()),
        ),
    )


def samples(folder, keys, i, model, net):
    rows = []
    for k in keys:
        lab, f, p, _, _, y = data(folder, k, i)
        a = model.predict(f, num_threads=1) if len(f) else np.empty(0)
        b = patch_scores(net, p)
        rows.append((lab, f, a, b, y))
    return rows


def evaluate(rows, rule):
    return metrics(
        [
            counts(mask(lab, f, (1 - rule["mix"]) * a + rule["mix"] * b, rule), y)
            for lab, f, a, b, y in rows
        ]
    )


def search(rows, i):
    scores = []
    # Candidate-level screen, then verify shortlisted policies with one-to-one masks.
    for mix in [0, 0.12, 0.27, 0.45]:
        for area in [6, 15]:
            for small in [0.06, 0.10, 0.14, 0.18, 0.22, 0.27, 0.33, 0.4, 0.48, 0.55]:
                for large in [0.23, 0.34, 0.45, 0.56, 0.65]:
                    rule = dict(mix=mix, area=area, small=small, large=large)
                    scores.append(rule)
    # Coordinate search limits repeated connected-component work.
    rules = [r for r in scores if r["area"] == 6 and r["large"] == 0.34]

    def choose(options):
        quality = []
        for r in options:
            v = evaluate(rows, r)
            target = v["f1"] + 0.24 * v["tiny_recall"] + 0.06 * v["precision"]
            quality.append((target, v, r))
        return max(quality, key=lambda v: v[0])

    first = choose(rules)[2]
    options = [
        r for r in scores if r["mix"] == first["mix"] and r["small"] == first["small"]
    ]
    second = choose(options)[2]
    final = choose(
        [
            r
            for r in scores
            if r["mix"] == second["mix"]
            and r["area"] == second["area"]
            and r["large"] == second["large"]
        ]
    )
    return final[2], final[1]


def fit(folder, out):
    registry = json.loads((folder / "split.json").read_text())
    parts = {
        p: sorted(k for k, v in registry.items() if v == p)
        for p in ["train", "val", "test", "extra", "ddr_test"]
    }
    extra = parts.pop("extra")
    if (
        len(extra) < 30
        or len(parts["val"]) != 11
        or len(parts["test"]) != 27
        or len(parts["ddr_test"]) != 30
    ):
        raise ValueError("Verify data completeness")
    import random

    random.Random(30).shuffle(extra)
    parts["val"] += extra[:16]
    parts["train"] += extra[16:]
    assert len(set(sum(parts.values(), []))) == len(registry)
    config = dict(base=sha(ROOT / "detail/network.keras"), split=parts)
    for i, k in enumerate(CHANNELS):
        model, net, spec = training(folder, parts["train"], i)
        val = samples(folder, parts["val"], i, model, net)
        spec["rule"], spec["validation"] = search(val, i)
        config[k] = spec
        print(k, spec, flush=True)
    out.write_text(json.dumps(config, indent=2))
    return config


def test(folder, out):
    from utils.regions30 import infer_candidates

    config = json.loads(out.read_text())
    old = json.loads((OUT / "regions.json").read_text())
    results = {}
    for part in ["test", "ddr_test"]:
        values = {k: {"v29": [], "v30": []} for k in CHANNELS}
        for name in config["split"][part]:
            with np.load(folder / (name + ".npz")) as d:
                x, mean, peak, y = d["x"], d["mean"], d["peak"], d["y"]
            baseline = verified(x, mean, peak, OUT, old)
            masks, _ = infer_candidates(x, mean, peak)
            for i, k in enumerate(CHANNELS):
                for v, r in [("v29", baseline), ("v30", masks)]:
                    values[k][v].append(counts(r[k], y[:, :, i]))
        result = {
            k: {version: metrics(v) for version, v in row.items()}
            for k, row in values.items()
        }
        print(part, result, flush=True)
        results[part] = result
    (HERE / "region_scores.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    (test if a.test else fit)(a.folder, HERE / "regions.json")
