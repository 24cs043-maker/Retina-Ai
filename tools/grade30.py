"""Fit CPU transfer heads and compare global grade features with and without lesion cues."""

import argparse, json
from pathlib import Path
import numpy as np
from config import DR_CLASSES
from utils.grading30 import inputs, outputs, combine, GRADING, OPTIONS30
from utils.regions30 import HERE
from utils.local28 import LOCAL
from utils.fusion import sha
from tools.audit30 import SITES
from utils.validation import evaluate


def data(root, part, sites=SITES):
    drop = json.loads((HERE / "audit.json").read_text())["drop"]
    rows = []
    for site in sites:
        key = site + "_" + part
        with np.load(root / (key + ".npz")) as d:
            x = inputs(d["f"], d["r"], np.load(root / (key + ".spots.npy")))
            y = d["y"].astype(int)
            keep = np.ones(len(y), bool)
            keep[drop.get(key, [])] = False
            rows.append(
                (
                    x[keep],
                    y[keep],
                    d["local28"][keep],
                    d["early28"][keep],
                    np.repeat(site, keep.sum()),
                )
            )
    x, y, p, q, s = [np.concatenate(r) for r in zip(*rows)]
    return x, y, dict(local28=p, early28=q), s


def train_student(x, y, p, w, path):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(301)
    mean = x.mean(0)
    scale = np.maximum(0.001, x.std(0))
    a = np.clip((x - mean) / scale, -5, 5)
    rng = np.random.default_rng(301)
    l = tf.keras.layers
    model = tf.keras.Sequential(
        [
            l.Input((x.shape[1],)),
            l.Dropout(0.12),
            l.Dense(
                80,
                activation="relu",
                kernel_regularizer=tf.keras.regularizers.l2(0.0001),
            ),
            l.Dropout(0.3),
            l.Dense(9),
        ]
    )
    opt = tf.keras.optimizers.Adam(0.0015)

    @tf.function
    def update(features, truth, teacher, weights):
        with tf.GradientTape() as tape:
            logits = model(features, training=True)
            q = tf.nn.softmax(logits[:, :5])
            soft = 0.82 * truth + 0.18 * teacher
            focal = -tf.reduce_sum(
                soft * (1 - q) * tf.math.log(tf.maximum(1e-7, q)), axis=1
            )
            threshold = 1.0 - tf.cumsum(truth, axis=1)[:, :4]
            ordinal = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(
                    labels=threshold, logits=logits[:, 5:]
                ),
                axis=1,
            )
            loss = tf.reduce_mean(weights * (focal + 0.84 * ordinal)) + tf.add_n(
                model.losses
            )
        opt.apply_gradients(
            zip(
                tape.gradient(loss, model.trainable_variables),
                model.trainable_variables,
            )
        )

    for epoch in range(15):
        if epoch == 10:
            opt.learning_rate.assign(0.0005)
        order = rng.permutation(len(y))
        for idx in np.array_split(order, max(1, len(order) // 128)):
            update(
                a[idx],
                np.eye(5, dtype="float32")[y[idx]],
                p[idx].astype("float32"),
                w[idx].astype("float32"),
            )
    w0, b0, w1, b1 = model.get_weights()
    np.savez(path, mean=mean, scale=scale, w0=w0, b0=b0, w1=w1, b1=b1)


def train(x, y, legacy, s, suffix):
    import lightgbm as lgb

    weights = np.ones(len(y))
    # Restore some of the true prevalence after minority enrichment.
    for name in ("eye", "ddr"):
        sub = s == name
        counts = np.bincount(y[sub], minlength=5)
        population = np.array(
            [20682, 1952, 4245, 682, 548]
            if name == "eye"
            else [3044, 315, 2238, 118, 456]
        )
        weights[sub] = (population / population.sum() / (counts / counts.sum()))[
            y[sub]
        ] ** 0.65
    train_student(
        x,
        y,
        legacy["local28"],
        weights * (len(y) / np.bincount(y)[y]) ** 0.20,
        HERE / (suffix + ".npz"),
    )
    for task, target in [("all", None), ("mild", 1), ("moderate", 2)]:
        pick = (y >= 0) if target is None else ((y == 0) | (y == target))
        labels = y[pick] if target is None else (y[pick] == target).astype(int)
        w = weights[pick].copy()
        if target:
            c = np.bincount(labels, weights=w)
            w[labels == 1] *= (c[0] / c[1]) ** 0.82
            # Increase the cost of training errors from the older teacher.
            w *= 1.0 + 0.55 * (legacy["local28"][pick].argmax(1) != y[pick])
        params = dict(
            objective="multiclass" if target is None else "binary",
            num_threads=3,
            verbosity=-1,
            seed=301,
            learning_rate=0.055,
            feature_fraction=0.5,
            bagging_fraction=0.86,
            bagging_freq=1,
            min_data_in_leaf=25,
            num_leaves=14,
            lambda_l2=2.0,
        )
        if target is None:
            params["num_class"] = 5
        net = lgb.train(
            params, lgb.Dataset(x[pick], label=labels, weight=w), num_boost_round=88
        )
        net.save_model(str(HERE / (suffix + "_" + task + ".txt")))
        print(suffix, task, len(labels), flush=True)


def summary(p, y, s):
    a = p.argmax(1)
    cm = np.bincount(5 * y + a, minlength=25).reshape(5, 5)
    correct = a == y
    macro = float(np.mean(np.diag(cm) / np.maximum(1, cm.sum(1))))
    mild = float(cm[1, 1] / max(1, cm[1].sum()))
    f1 = float(2 * cm[1, 1] / max(1, cm[1].sum() + cm[:, 1].sum()))
    return dict(
        accuracy=float(correct.mean()),
        macro=macro,
        mild=mild,
        mild_f1=f1,
        normal_to_mild=int(cm[0, 1]),
        moderate_to_normal=int(cm[2, 0]),
        site_mean=float(np.mean([correct[s == k].mean() for k in SITES])),
    )


def tune(pool, y, s, include):
    rng = np.random.default_rng(309)
    best = {m: (-10, None, None) for m in OPTIONS30}
    for j in range(2200):
        rule = dict(
            lesions=include,
            mix=rng.dirichlet([2, 1, 1.45, 1.45]).tolist(),
            mild=float(rng.uniform(0, 0.8)),
            moderate=float(rng.uniform(0, 0.66)),
            mild_weight=float(rng.uniform(0.95, 2.5)),
            moderate_weight=float(rng.uniform(0.9, 1.55)),
            advanced=float(rng.uniform(0.85, 1.6)),
        )
        p = combine(pool, rule)
        v = summary(p, y, s)
        acc = v["accuracy"]
        avg = v["site_mean"]
        ma = v["macro"]
        mild = v["mild"]
        f1 = v["mild_f1"]
        scores = dict(
            focus30=0.67 * acc
            + 0.13 * avg
            + 0.15 * ma
            + 0.05 * f1
            - 0.035 * v["moderate_to_normal"] / len(y),
            mild30=0.46 * acc
            + 0.09 * avg
            + 0.14 * ma
            + 0.21 * f1
            + 0.10 * mild
            - 0.15 * v["normal_to_mild"] / len(y),
        )
        for mode, score in scores.items():
            if score > best[mode][0]:
                best[mode] = (score, rule, v)
    for _, rule, _v in best.values():

        def cost(t):
            p = combine(pool, dict(rule, temp=float(t)))
            return -np.log(np.maximum(p[np.arange(len(y)), y], 1e-10)).mean()

        rule["temp"] = float(min(np.linspace(0.65, 2.25, 33), key=cost))
    return best


def fit(folder):
    x, y, legacy, s = data(folder, "train")
    a, b, dev, sets = data(folder, "val")
    print("fit", len(y), np.bincount(y), "dev", len(b), np.bincount(b), flush=True)
    experiments = {}
    files = {"spots.txt": sha(HERE / "spots.txt")}
    for suffix in ["plain", "full"]:
        inc = suffix == "full"
        train(x if inc else x[:, :-10], y, legacy, s, suffix)
        for p in HERE.glob(suffix + "*"):
            files[p.name] = sha(p)
        pool = outputs(a, dev, files, inc)
        experiments[suffix] = tune(pool, b, sets, inc)
        print(suffix, experiments[suffix], flush=True)
    rules = {}
    for m in OPTIONS30:
        # Require development support before activating the lesion branch.
        use = experiments["full"][m][0] > experiments["plain"][m][0]
        rules[m] = experiments["full" if use else "plain"][m][1]
    d = dict(
        classes=DR_CLASSES,
        clinical_validation=False,
        teacher=sha(LOCAL),
        rules=rules,
        files=files,
        development=experiments,
        train=len(y),
        development_n=len(b),
        train_counts={k: np.bincount(y[s == k], minlength=5).tolist() for k in SITES},
        trials_per_variant=2200,
    )
    GRADING.write_text(json.dumps(d, indent=2))


def test(folder, external):
    from utils.grading30 import checked

    cfg = checked(sha(GRADING))
    x, y, prior, s = data(folder, "test", ("fdr",) if external else SITES)
    pool = {i: outputs(x, prior, cfg["files"], i) for i in (True, False)}
    preds = dict(prior)
    for k, r in cfg["rules"].items():
        preds[k] = combine(pool[r["lesions"]], r)
        for suffix, inc in [("plain", False), ("full", True)]:
            preds[k + "_" + suffix] = combine(
                pool[inc], cfg["development"][suffix][k][1]
            )
    result = {}
    for name in ["fdr"] if external else ["pooled", *SITES]:
        sel = (s == name) if name != "pooled" else y >= 0
        result[name] = {}
        for key, p in preds.items():
            metrics = evaluate(y[sel], p[sel])
            cm = np.array(metrics["confusion_matrix"])
            metrics.update(
                balanced=float(np.mean(metrics["grade_recall"])),
                correct=int(cm.trace()),
                moderate_to_normal=int(cm[2, 0]),
            )
            result[name][key] = metrics
            if key in ("local28", "early28", "focus30", "mild30"):
                print(
                    name,
                    key,
                    metrics["n"],
                    metrics["correct"],
                    metrics["mild_correct"],
                    metrics["mild_total"],
                    metrics["normal_to_mild"],
                    metrics["moderate_to_normal"],
                )
    (HERE / ("external.json" if external else "scores.json")).write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", choices=["fit", "test", "external"], default="fit")
    a = parser.parse_args()
    if a.mode == "fit":
        fit(a.folder)
    else:
        test(a.folder, a.mode == "external")
