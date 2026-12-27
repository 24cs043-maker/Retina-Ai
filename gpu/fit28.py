"""Train CPU models using only training and former validation folds. No test imports."""

from pathlib import Path
import json, sys
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
from utils.fusion import sha, identities
from utils.local28 import OUT, LOCAL, DR_CLASSES, inputs, components, blend, adjust
from gpu.fit24 import fit


def data(part, prior, cache):
    with (
        np.load((cache if part == "train" else prior) / (part + ".npz")) as a,
        np.load(cache / ("r_" + part + ".npz")) as b,
    ):
        assert json.loads(str(a["hashes"])) == identities()
        for key in ["s", "y", "g"]:
            assert np.array_equal(a[key], b[key])
        return a["x"], b["r"], a["y"], a["s"], a["g"]


def train(x, r, y, s, added):
    import lightgbm as lgb
    import xgboost as xgb

    a = inputs(x, r)
    d = dict(
        models=identities(), classes=DR_CLASSES, clinical_validation=False, files={}
    )
    w, b = fit(a[:, :510].astype("float64"), y, s, 0.0012, 0.12)
    d["base"] = dict(w=w.tolist(), b=b.tolist())
    # Correct different training sample fractions in EyePACS.
    prior = np.array([20682 / 4600, 1, 4245 / 2300, 1, 1])
    weights = np.ones(len(a))
    ix = added & (s == "eye")
    weights[ix] = prior[y[ix]] / 2.15
    weights[(s == "aptos") | (s == "retina") | (s == "idrid")] *= 2.4
    weights[added] *= 0.84

    def boost(name, mask, target, classes=2, mild=False):
        z = a[mask, :510] if mild else a[mask]
        t = target[mask]
        sw = weights[mask].copy()
        if mild:
            count = np.bincount(t, weights=sw)
            sw *= np.where(t == 1, (count[0] / count[1]) ** 0.77, 1.0)
        hp = dict(
            objective="binary" if classes == 2 else "multiclass",
            verbosity=-1,
            learning_rate=0.075,
            num_leaves=14,
            feature_fraction=0.48,
            bagging_fraction=0.85,
            bagging_freq=1,
            min_data_in_leaf=48,
            lambda_l2=3.0,
            max_bin=63,
            seed=289,
            deterministic=True,
            force_col_wise=True,
            num_threads=3,
        )
        if classes != 2:
            hp["num_class"] = classes
        rounds = 95 if classes == 2 else 75
        tree = lgb.train(hp, lgb.Dataset(z, label=t, weight=sw), num_boost_round=rounds)
        if mild:
            # Mine training-only errors. Upweight both missed mild cases and hard normal negatives.
            pred = tree.predict(z, num_threads=2)
            hard = ((t == 0) & (pred > 0.38)) | ((t == 1) & (pred < 0.32))
            sw[hard] *= 1.45
            d["hard_samples"] = int(hard.sum())
            tree = lgb.train(
                hp, lgb.Dataset(z, label=t, weight=sw), num_boost_round=rounds
            )
        path = OUT / (name + ".txt")
        tree.save_model(str(path))
        d["files"][path.name] = sha(path)
        print(name, len(t), flush=True)

    all_rows = np.ones(len(y), bool)
    boost("specialist", y < 2, y, mild=True)
    for k in range(4):
        boost("threshold" + str(k), all_rows, (y > k).astype(int))
    boost("severity", y > 0, y - 1, 4)
    boost("multi", all_rows, y, 5)
    matrix = xgb.DMatrix(a, label=y, weight=weights, nthread=3)
    model = xgb.train(
        dict(
            max_depth=4,
            eta=0.095,
            min_child_weight=6,
            objective="multi:softprob",
            num_class=5,
            max_bin=64,
            tree_method="hist",
            subsample=0.84,
            colsample_bytree=0.48,
            seed=280,
            nthread=3,
            device="cpu",
        ),
        matrix,
        num_boost_round=88,
    )
    path = OUT / "multiclass.ubj"
    model.save_model(path)
    d["files"][path.name] = sha(path)
    return d


def tune(parts, y, s):
    trials = []
    for family in ["mild25", "ordinal27", "local28"]:
        families = (
            [(None, 0)]
            if family != "local28"
            else [
                (w, g)
                for w in [
                    [1, 1, 2, 4],
                    [1, 2, 1, 2],
                    [1, 1, 5, 1],
                    [3, 1, 2, 2],
                    [1, 1, 1, 7],
                    [2, 2, 3, 3],
                ]
                for g in [0.45, 1.4]
            ]
        )
        for w, g in families:
            rule = dict(family=family, weights=w, gate=g)
            raw = blend(parts, rule)
            for adv in [1.0, 1.32]:
                for boost in [
                    1,
                    1.25,
                    1.5,
                    1.75,
                    2,
                    2.4,
                    2.8,
                    3.2,
                    3.8,
                    4.6,
                    5.5,
                    6.5,
                    8,
                    10,
                ]:
                    rr = dict(rule, temperature=1.0, mild=boost, advanced=adv)
                    p = adjust(raw, rr)
                    z = p.argmax(1)
                    m = np.bincount(y * 5 + z, minlength=25).reshape(5, 5)
                    recalls = m.diagonal() / m.sum(1)
                    acc = (z == y).mean()
                    balanced = recalls.mean()
                    mild = recalls[1]
                    precision = m[1, 1] / max(1, m[:, 1].sum())
                    f1 = 2 * precision * mild / max(1e-9, precision + mild)
                    mean = np.mean(
                        [(z[s == k] == y[s == k]).mean() for k in np.unique(s)]
                    )
                    trials.append(
                        dict(
                            rule=rr,
                            accuracy=float(acc),
                            source_mean=float(mean),
                            balanced=float(balanced),
                            mild=float(mild),
                            mild_precision=float(precision),
                            mild_f1=float(f1),
                        )
                    )
    chosen = {}
    for mode in ["mild25", "ordinal27", "local28", "early28"]:
        family = "local28" if mode == "early28" else mode
        options = [t for t in trials if t["rule"]["family"] == family]
        floor = (
            max(t["accuracy"] for t in options)
            - dict(mild25=0.045, ordinal27=0.018, local28=0.009, early28=0.04)[mode]
        )

        def objective(row):
            return (
                row["accuracy"]
                + 0.14 * row["source_mean"]
                + 0.16 * row["balanced"]
                + (0.25 if mode in ("mild25", "early28") else 0.07) * row["mild_f1"]
                + (0.45 if mode in ("mild25", "early28") else 0.065) * row["mild"]
            )

        best = max([t for t in options if t["accuracy"] >= floor], key=objective)
        config = best["rule"].copy()
        raw = blend(parts, config)
        # Scale after class adjustments without moving decision boundaries.
        q = adjust(raw, config)

        def postloss(t):
            v = q ** (1 / t)
            v /= v.sum(1, keepdims=True)
            return -np.log(v[np.arange(len(y)), y] + 1e-15).mean()

        config["post_temp"] = float(min(np.linspace(0.72, 1.8, 28), key=postloss))
        chosen[mode] = config
        print(mode, best, flush=True)
    return chosen, trials


def run(prior, cache):
    trainset = data("train", prior, cache)
    val = data("val", prior, cache)
    a, b = trainset, val
    assert not set(a[4][a[3] == "eye"]) & set(b[4][b[3] == "eye"])
    idx, dev = next(
        StratifiedGroupKFold(4, shuffle=True, random_state=2808).split(b[0], b[2], b[4])
    )
    assert not set(b[4][idx]) & set(b[4][dev])

    def join(ix):
        return [np.concatenate([u, v[ix]]) for u, v in zip(a[:4], b[:4])]

    def build(ix):
        x, r, y, s = join(ix)
        return train(x, r, y, s, np.arange(len(x)) < len(a[0]))

    d = build(idx)
    parts = components(b[0][dev], b[1][dev], d)
    choices, trace = tune(parts, b[2][dev], b[3][dev])
    (OUT / "selection.json").write_text(
        json.dumps(
            dict(development=len(dev), settings=trace, selected=choices), indent=2
        )
    )
    d = build(np.arange(len(b[0])))
    y = np.r_[a[2], b[2]]
    d.update(
        modes=choices,
        training_images=len(y),
        additional=len(a[2]),
        labels=np.bincount(y).tolist(),
        seed=2808,
    )
    LOCAL.write_text(json.dumps(d, indent=2))
    print("Final fit", len(y), d["labels"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        run(*map(Path, sys.argv[1:]))
