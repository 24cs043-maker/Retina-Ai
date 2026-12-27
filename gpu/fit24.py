"""Fit on validation partitions. Test and external folds never enter this program."""

from pathlib import Path
import sys, json
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import log_loss
from utils.fusion import design, predict_batch, identities, FOLDER, DR_CLASSES
from threadpoolctl import threadpool_limits


def stats(y, s, p):
    hit = p.argmax(1) == y
    src = np.mean([hit[s == k].mean() for k in np.unique(s)])
    rec = np.mean([hit[y == k].mean() for k in range(5)])
    mild = hit[y == 1].mean()
    loss = log_loss(y, p)
    score = 0.5 * src + 0.5 * hit.mean() + 0.15 * rec + 0.05 * mild - 0.025 * loss
    return {
        k: float(v)
        for k, v in dict(
            accuracy=hit.mean(),
            source_mean=src,
            balanced=rec,
            mild=mild,
            loss=loss,
            score=score,
        ).items()
    }


def fit(a, y, s, c, weight):
    mu = a.mean(0)
    sd = np.maximum(a.std(0), 0.02)
    if len(sd) > 30:
        sd[:30] /= 3
    source, count = np.unique(s, return_counts=True)
    scale = {k: (len(s) / len(count) / v) ** 0.5 for k, v in zip(source, count)}
    sw = np.array([scale[k] for k in s])
    counts = np.bincount(y, weights=sw, minlength=5)
    sw *= (len(y) / (5 * counts[y])) ** weight
    sw /= sw.mean()
    m = LogisticRegression(C=c, max_iter=450, tol=1e-5).fit(
        (a - mu) / sd, y, sample_weight=sw
    )
    assert np.array_equal(m.classes_, np.arange(5))
    w = m.coef_ / sd
    return w, m.intercept_ - w @ mu


def run(cache):
    with np.load(cache / "val.npz") as d:
        x, y, s, g = (d[k] for k in ["x", "y", "s", "g"])
        assert json.loads(str(d["hashes"])) == identities() and len(y) == 6436
    # Fit only on the validation folds of the original models.
    folds = list(StratifiedGroupKFold(4, shuffle=True, random_state=243).split(x, y, g))
    for i, j in folds:
        assert not set(g[i]) & set(g[j])
    rows = []
    for mode, grid in [("outputs", [0.03, 0.3]), ("features", [0.0006, 0.003, 0.015])]:
        a = design(x, mode)
        for c in grid:
            for weight in [0, 0.35, 0.62]:
                z = np.zeros((len(y), 5))
                for i, j in folds:
                    w, b = fit(a[i], y[i], s[i], c, weight)
                    z[j] = a[j] @ w.T + b
                temp = float(
                    min(
                        np.geomspace(0.6, 1.8, 41),
                        key=lambda t: log_loss(y, softmax(z / t, axis=1)),
                    )
                )
                row = dict(
                    mode=mode,
                    C=c,
                    weight=weight,
                    temperature=temp,
                    **stats(y, s, softmax(z / temp, axis=1)),
                )
                rows.append(row)
                print(
                    mode,
                    c,
                    weight,
                    {k: round(row[k], 4) for k in ("accuracy", "mild", "score")},
                    flush=True,
                )
    chosen = max(rows, key=lambda r: r["score"])
    mode = chosen["mode"]
    w, b = fit(design(x, mode), y, s, chosen["C"], chosen["weight"])
    params = dict(
        mode=mode,
        coef=w.tolist(),
        bias=b.tolist(),
        temperature=chosen["temperature"],
        classes=DR_CLASSES,
        models=identities(),
        clinical_validation=False,
    )
    assert predict_batch(x, params).shape == (len(y), 5)
    FOLDER.mkdir(exist_ok=True)
    (FOLDER / "combiner.json").write_text(json.dumps(params, indent=2))
    (FOLDER / "selection.json").write_text(
        json.dumps(dict(selected=chosen, choices=rows, n=len(y), folds=4), indent=2)
    )
    print("selected", chosen)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(Path(sys.argv[1]))
