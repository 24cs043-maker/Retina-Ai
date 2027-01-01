"""CPU-only research grading. No training or tuning on held-out images."""

from pathlib import Path
import json, argparse
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib


def read(root, n):
    with np.load(root / (n + ".npz"), allow_pickle=False) as d:
        raw = d["f"].reshape(len(d["id"]), 2, -1).mean(axis=1)
        p = d["p"]
        y = np.load(root / (n + ".npy"), allow_pickle=False)
        if (
            len(y) != len(p)
            or not np.isin(y, np.arange(5)).all()
            or not np.isfinite(raw).all()
        ):
            raise ValueError("Invalid input")
        return np.c_[raw, p[:, :10]], y, d["sha"], d["sig"], d["id"]


def independent(sha, features):
    # Remove every member of an exact or very similar pair, including conflicting labels.
    from collections import Counter

    counts = Counter(sha)
    f = features[:, :-10].astype(np.float64)
    f -= f.mean(axis=0)
    f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1.0e-12)
    keep = np.array([counts[i] == 1 for i in sha])
    for start in range(0, len(f), 256):
        sim = f[start : start + 256] @ f.T
        sim[np.arange(len(sim)), np.arange(len(sim)) + start] = 0
        keep[start : start + 256] &= sim.max(axis=1) < 0.99995
    return keep


def score(y, p):
    cm = confusion_matrix(y, p.argmax(1), labels=np.arange(5))
    return dict(
        n=len(y),
        matrix=cm.tolist(),
        correct=int(cm.trace()),
        mild=int(cm[1, 1]),
        mild_total=int(cm[1].sum()),
        normal_fp=int(cm[0, 1:].sum()),
        normal=int(cm[0].sum()),
        missed_higher=int(cm[2:, :2].sum()),
        higher=int(cm[2:].sum()),
        log_loss=round(
            float(
                log_loss(
                    y,
                    p.astype(float) / p.astype(float).sum(1, keepdims=True),
                    labels=range(5),
                )
            ),
            5,
        ),
    )


def predict(models, X):
    linear, forest, special = models
    a = linear.predict_proba(X)
    b = forest.predict_proba(X)
    mild = special.predict_proba(X)[:, 1]
    return a, b, mild


def mix(outputs, base, w, s, temperature):
    a, b, mild = outputs
    p = (w * a + (1 - w) * b) * 0.95 + 0.05 * base
    q = p.copy()
    q[:, 1] = (1 - s) * p[:, 1] + s * mild
    q[:, [0, 2, 3, 4]] *= ((1 - q[:, 1]) / np.maximum(1 - p[:, 1], 1.0e-8))[:, None]
    return softmax(np.log(np.maximum(q, 1.0e-8)) / temperature, axis=1)


def fit(X, y, train, val):
    def head(c, weight=None):
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=c, class_weight=weight, max_iter=500)
        )

    models = [
        head(0.0008),
        ExtraTreesClassifier(
            n_estimators=360,
            max_features=96,
            min_samples_leaf=2,
            random_state=50,
            n_jobs=4,
        ),
        head(0.001, "balanced"),
    ]
    for i, model in enumerate(models):
        model.fit(X[train], (y[train] == 1) if i == 2 else y[train])
    pred = predict(models, X[val])
    target = y[val]
    best = None
    for w in [0, 0.25, 0.5, 0.75, 1]:
        for s in [0.05, 0.15, 0.25, 0.35, 0.45, 0.55]:
            p = mix(pred, X[val, -10:-5], w, s, 1)
            cm = confusion_matrix(target, p.argmax(1), labels=range(5))
            value = (
                cm.trace() / len(val)
                + 0.22 * cm[1, 1] / cm[1].sum()
                - 0.25 * cm[0, 1:].sum() / cm[0].sum()
                - 0.15 * cm[2:, :2].sum() / cm[2:].sum()
            )
            if best is None or value > best[0]:
                best = value, w, s
    _, w, s = best
    temp = min(
        np.linspace(0.5, 2.5, 41),
        key=lambda t: log_loss(
            target, mix(pred, X[val, -10:-5], w, s, t), labels=range(5)
        ),
    )
    calibrated = mix(pred, X[val, -10:-5], w, s, temp)
    # Constrain normal false positives on validation only.
    cap = np.count_nonzero((target == 0) & (X[val, -10:-5].argmax(1) > 0))
    normal_weight = next(
        k
        for k in np.geomspace(1, 1e6, 301)
        if np.count_nonzero((target == 0) & (conservative(calibrated, k).argmax(1) > 0))
        <= cap
    )
    return models, (w, s, float(temp), float(normal_weight))


def conservative(p, factor):
    out = p.copy()
    out[:, 0] *= factor
    return out / out.sum(1, keepdims=True)


def evaluate(X, y, models, params):
    p = mix(predict(models, X), X[:, -10:-5], *params[:3])
    return {
        "Standard": score(y, X[:, -10:-5]),
        "Mild review": score(y, X[:, -5:]),
        "Experimental": score(y, p),
        "Conservative": score(y, conservative(p, params[3])),
    }


def run(root):
    names = ["mess0", "mess1", "mess2", "mess3", "idr", "mess"]
    parts = [read(root, n) for n in names]
    X, y, sha, sig, ids = map(np.concatenate, zip(*parts))
    cohort = np.concatenate([np.repeat(n, len(v[1])) for n, v in zip(names, parts)])
    keep = independent(sha, X)
    hold = cohort == "mess"
    idtest = (cohort == "idr") & np.char.startswith(ids, "test")
    dev = np.flatnonzero(keep & ~hold & ~idtest)
    train, val = train_test_split(dev, test_size=0.20, random_state=50, stratify=y[dev])
    models, params = fit(X, y, train, val)
    report = dict(
        train=len(train),
        validation_count=len(val),
        removed=int((~keep).sum()),
        params=params,
    )
    joblib.dump((models, params), root / "heads50.joblib", compress=3)
    np.savez(root / "exclusions.npz", sha=sha[dev], features=X[dev])
    for name, ix in [
        ("validation", val),
        ("Messidor-2", hold & keep),
        ("IDRiD", idtest & keep),
    ]:
        report[name] = evaluate(X[ix], y[ix], models, params)
    if (root / "fdr.npz").exists():
        f, labels, hashes, _, _ = read(root, "fdr")
        # Exclude duplicate development inputs and repeats in the external set.
        combined = independent(np.r_[sha[dev], hashes], np.vstack((X[dev], f)))
        mask = combined[len(dev) :]
        report["FDR26 all"] = evaluate(f, labels, models, params)
        report["FDR26 filtered"] = evaluate(f[mask], labels[mask], models, params)
        report["external_removed"] = int((~mask).sum())
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    print(json.dumps(run(cli.parse_args().root), indent=2))
