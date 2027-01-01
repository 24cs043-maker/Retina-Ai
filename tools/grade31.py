"""CPU transfer with regularized readouts and a prespecified validation search."""

import argparse, json
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from utils.grading31 import DIR, MANIFEST, heads, score, DR_CLASSES, sha, identities
from utils.grading30 import GRADING, outputs, combine
from utils.fusion import predict_batch, FUSION
from tools.grade30 import HERE, data, SITES
from utils.local28 import read_params, LOCAL, predict_all
from threadpoolctl import threadpool_limits


def get(root, views, part, external=False):
    sites = ("fdr",) if external else SITES
    drop = json.loads((HERE / "audit.json").read_text())["drop"]
    rows = []
    for site in sites:
        key = site + "_" + part
        rows.append(
            np.delete(np.load(views / (key + ".npy")), drop.get(key, []), axis=0)
        )
    f = np.vstack(rows)
    x, y, p, s = data(root, part, sites)
    np.testing.assert_allclose(f[:, :495], x[:, :495], atol=0.001, rtol=0.0001)
    return f, x, y, s


def fit(f, y, s):
    d = {"mean": f.mean(0), "std": np.maximum(0.0005, f.std(0))}
    v = np.clip((f - d["mean"]) / d["std"], -5, 5)
    weights = np.ones(len(y))
    for k, counts in [
        ("eye", [20682, 1952, 4245, 682, 548]),
        ("ddr", [3044, 315, 2238, 118, 456]),
    ]:
        which = s == k
        weights[which] = (
            np.asarray(counts) / sum(counts) * sum(which) / np.bincount(y[which])
        )[y[which]]
    names = ["Spatial", "DDR pilot", "Spatial Multi"]
    d["width"] = []
    for j, (width, c, kind) in enumerate(
        [
            (495, 0.003, 0),
            (1775, 0.0006, 0),
            (3439, 0.00015, 0),
            (3439, 0.001, 1),
            (3439, 0.0004, 2),
            (495, 0.01, 2),
            (1775, 0.003, 1),
        ]
    ):
        w = weights ** [1, 0.4, 0.85][kind]
        if kind == 2:
            w = w * np.array([1, 2.7, 1.1, 1.3, 1.1])[y]
        model = LogisticRegression(C=c, solver="lbfgs", max_iter=250, tol=2.0e-5).fit(
            v[:, :width], y, sample_weight=w
        )
        d["w" + str(j)] = model.coef_.T.astype("float32")
        d["b" + str(j)] = model.intercept_.astype("float32")
        d["width"].append(width)
        names.append("Readout " + str(j + 1))
        print(j, model.n_iter_, flush=True)
    np.savez(DIR / "heads.npz", **d)
    return d, names


def tune(a, y, s):
    rng = np.random.default_rng(310)
    thresholds = {"focus31": -100, "mild31": -100}
    best = {}
    weight = np.zeros(len(y))
    for name in SITES:
        weight[s == name] = 1 / (len(SITES) * sum(s == name))
    # Use the same mix and offsets on all sites. Never pass the source to inference.
    for j in range(4800):
        mix = rng.dirichlet([0.32, 0.32, 0.32, 0.65, 0.65, 0.7, 0.8, 0.65, 0.35, 0.65])
        if j < 10:
            mix = np.eye(10)[j]
        if j < 10:
            bias = np.ones(5)
        else:
            bias = np.exp(
                [
                    0,
                    rng.uniform(-0.35, 1.4),
                    rng.uniform(-0.4, 0.42),
                    rng.uniform(-0.6, 0.5),
                    rng.uniform(-0.45, 0.45),
                ]
            )
        z = np.einsum("bmc,m->bc", a, mix) * bias
        pred = z.argmax(1)
        cm = np.bincount(5 * y + pred, minlength=25).reshape(5, 5)
        acc = (y == pred).mean()
        avg = weight @ (pred == y)
        macro = np.mean(np.diag(cm) / cm.sum(1))
        f1 = 2 * cm[1, 1] / max(1, cm[1].sum() + cm[:, 1].sum())
        recall = cm[1, 1] / cm[1].sum()
        false = cm[0, 1] / cm[0].sum()
        fp = cm[0, 1:].sum() / cm[0].sum()
        for k, obj in [
            (
                "focus31",
                0.75 * acc + 0.12 * avg + 0.09 * macro + 0.04 * f1 - 0.055 * fp,
            ),
            (
                "mild31",
                0.43 * acc
                + 0.1 * avg
                + 0.11 * macro
                + 0.22 * f1
                + 0.14 * recall
                - 0.27 * false
                - 0.055 * fp,
            ),
        ]:
            if obj > thresholds[k]:
                thresholds[k] = obj
                best[k] = dict(
                    mix=mix.tolist(),
                    adjust=bias.tolist(),
                    temp=1.0,
                    val_cm=cm.tolist(),
                    val_accuracy=float(acc),
                )
    for r in best.values():

        def cost(t):
            return -np.log(
                np.maximum(score(a, dict(r, temp=t))[np.arange(len(y)), y], 1.0e-9)
            ).mean()

        r["temp"] = float(min(np.arange(0.6, 1.71, 0.025), key=cost))
    return best


def compare(f, x, y, s, w, meta):
    a = heads(f, w)
    previous, _ = predict_all(x[:, :495], x[:, 495:536], read_params(sha(LOCAL)))
    old = json.loads(GRADING.read_text())
    pool = outputs(x, previous, old["files"], True)
    pred = {name: a[:, i] for i, name in enumerate(meta["names"])}
    pred["fusion24"] = predict_batch(x[:, :495], json.loads(FUSION.read_text()))
    pred.update(previous)
    pred.update({k: combine(pool, r) for k, r in old["rules"].items()})
    pred.update({k: score(a, r) for k, r in meta["rules"].items()})
    out = {}
    for key in ["all", *np.unique(s)]:
        keep = (s == key) if key != "all" else y >= 0
        out[key] = {}
        for k, p in pred.items():
            grades = p[keep].argmax(1)
            cm = np.bincount(5 * y[keep] + grades, minlength=25).reshape(5, 5)
            out[key][k] = dict(
                n=int(keep.sum()),
                correct=int(cm.trace()),
                accuracy=float(cm.trace() / keep.sum()),
                cm=cm.tolist(),
                balanced=float(np.mean(np.diag(cm) / np.maximum(1, cm.sum(1)))),
                normal_as_dr=int(cm[0, 1:].sum()),
                normal_as_mild=int(cm[0, 1]),
                mild_correct=int(cm[1, 1]),
                mild_total=int(cm[1].sum()),
                mild_precision=float(cm[1, 1] / max(1, cm[:, 1].sum())),
            )
            if key == "all":
                print(
                    k,
                    round(100 * cm.trace() / keep.sum(), 2),
                    cm[1, 1],
                    cm[0, 1],
                    cm[0, 1:].sum(),
                    flush=True,
                )
    return out


def run(root, views, mode):
    if mode == "fit":
        f, x, y, s = get(root, views, "train")
        w, names = fit(f, y, s)
        a, b, c, e = get(root, views, "val")
        rules = tune(heads(a, w), c, e)
        meta = dict(
            models=identities(),
            head=sha(DIR / "heads.npz"),
            classes=DR_CLASSES,
            clinical_validation=False,
            train=len(y),
            val=len(c),
            names=names,
            rules=rules,
        )
        MANIFEST.write_text(json.dumps(meta, indent=2))
        results = compare(a, b, c, e, w, meta)
    else:
        meta = json.loads(MANIFEST.read_text())
        with np.load(DIR / "heads.npz") as z:
            w = dict(z)
        results = compare(*get(root, views, "test", mode == "external"), w, meta)
    (DIR / (mode + ".json")).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("mode", choices=["fit", "test", "external"])
    with threadpool_limits(2):
        run(**vars(p.parse_args()))
