"""Constrain validation search to cross-release voting with a minimum contribution from each generation."""

import json, argparse
import numpy as np
from pathlib import Path
from utils.blend31 import CONFIG, GRADING, MANIFEST, sha, load, KEYS, members, score
from tools.grade31 import get


def tune(a, y):
    rng = np.random.default_rng(311)
    obj = {"blend31": -1, "early31": -1}
    rules = {}
    for _ in range(4000):
        mix = rng.dirichlet([0.7, 1, 2, 1, 1, 0.6, 0.6]) * 0.6 + [
            0,
            0.05,
            0.2,
            0,
            0.1,
            0.05,
            0,
        ]
        bias = [
            1.0,
            rng.uniform(0.85, 2.3),
            rng.uniform(0.92, 1.24),
            rng.uniform(0.83, 1.25),
            rng.uniform(0.9, 1.25),
        ]
        z = np.einsum("bmc,m->bc", a, mix) * bias
        cm = np.bincount(y * 5 + z.argmax(1), minlength=25).reshape(5, 5)
        accuracy = cm.trace() / len(y)
        macro = np.mean(np.diag(cm) / cm.sum(1))
        f1 = 2 * cm[1, 1] / (cm[1].sum() + cm[:, 1].sum())
        rec = cm[1, 1] / cm[1].sum()
        fp = cm[0, 1:].sum() / cm[0].sum()
        goals = dict(
            blend31=0.74 * accuracy + 0.16 * macro + 0.1 * f1 - 0.08 * fp,
            early31=0.45 * accuracy + 0.1 * macro + 0.22 * f1 + 0.23 * rec - 0.22 * fp,
        )
        for key, val in goals.items():
            if key == "early31" and cm[0, 1] > 35:
                continue
            if val > obj[key]:
                rules[key] = dict(
                    mix=mix.tolist(), adjust=bias, temp=1.0, val_cm=cm.tolist()
                )
                obj[key] = val
    for r in rules.values():
        r["temp"] = float(
            min(
                np.arange(0.65, 1.5, 0.025),
                key=lambda t: (
                    -np.log(score(a, dict(r, temp=t))[np.arange(len(y)), y]).mean()
                ),
            )
        )
    return rules


def run(root, views):
    d, w = load(sha(MANIFEST))
    out = {}
    for mode in ["val", "test", "external"]:
        f, x, y, s = get(
            root, views, "val" if mode == "val" else "test", mode == "external"
        )
        a = members(f, x, w, d)
        if mode == "val":
            rules = tune(a, y)
            CONFIG.write_text(
                json.dumps(
                    dict(new=sha(MANIFEST), old=sha(GRADING), keys=KEYS, rules=rules),
                    indent=2,
                )
            )
        out[mode] = {}
        for key, r in rules.items():
            p = score(a, r).argmax(1)
            for name in ("all", *np.unique(s)):
                pick = (s == name) if name != "all" else y >= 0
                cm = np.bincount(y[pick] * 5 + p[pick], minlength=25).reshape(5, 5)
                out[mode].setdefault(name, {})[key] = dict(
                    cm=cm.tolist(),
                    accuracy=cm.trace() / cm.sum(),
                    n=int(cm.sum()),
                    mild_correct=int(cm[1, 1]),
                    mild_total=int(cm[1].sum()),
                    normal_as_mild=int(cm[0, 1]),
                    normal_as_dr=int(cm[0, 1:].sum()),
                    correct=int(cm.trace()),
                    balanced=float(np.mean(np.diag(cm) / np.maximum(1, cm.sum(1)))),
                    mild_precision=float(cm[1, 1] / max(1, cm[:, 1].sum())),
                )
                if name == "all":
                    print(
                        mode,
                        key,
                        cm.trace() / cm.sum(),
                        cm[1, 1],
                        cm[0, 1],
                        cm[0, 1:].sum(),
                        flush=True,
                    )
    (CONFIG.parent / "cross.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "views"):
        p.add_argument(arg, type=Path)
    run(**vars(p.parse_args()))
