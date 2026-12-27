"""One matched test evaluation with the frozen settings. Keep external data separate."""

from pathlib import Path
import json, sys
import numpy as np
from utils.fusion import sha, FUSION, checked_params, predict_batch
from utils.local28 import OUT, LOCAL, read_params, predict_all
from gpu.fit28 import data
from gpu.evaluate24 import report
from gpu.compare_frozen import FLAGGED


def run(prior, cache):
    params = read_params(sha(LOCAL))
    baseline = checked_params(FUSION, sha(FUSION))
    seen = set()
    for part in ["val", "train"]:
        with np.load((cache if part == "train" else prior) / (part + ".npz")) as d:
            seen.update(d["g"][d["s"] == "eye"])
    result = {}
    for part, n in [("test", 7962), ("external", 2999)]:
        x, r, y, s, g = data(part, prior, cache)
        assert len(y) == n and not seen.intersection(g[s == "eye"])
        output, _ = predict_all(x, r, params)
        output = {"fusion": predict_batch(x, baseline), **output}
        groups = {k: np.flatnonzero(s == k) for k in np.unique(s)}
        if part == "test":
            groups["pooled"] = np.arange(n)
            groups["ddr_filtered"] = np.delete(groups["ddr"], FLAGGED)
        for k, idx in groups.items():
            result[k] = {}
            for name, p in output.items():
                d = report(y[idx], p[idx])
                m = np.array(d["confusion_matrix"])
                d.update(
                    normal_to_mild=int(m[0, 1]),
                    mild_to_normal=int(m[1, 0]),
                    mild_predictions=int(m[:, 1].sum()),
                    mild_precision=float(m[1, 1] / max(1, m[:, 1].sum())),
                    mild_f1=float(2 * m[1, 1] / max(1, m[1].sum() + m[:, 1].sum())),
                )
                result[k][name] = d
            print(
                k,
                {
                    name: [
                        round(r["accuracy"] * 100, 2),
                        r["mild_correct"],
                        r["normal_to_mild"],
                    ]
                    for name, r in result[k].items()
                },
                flush=True,
            )
    saved = json.loads((FUSION.parent / "results.json").read_text())["scores"]
    for k, d in result.items():
        assert (
            saved[k]["combined"]["confusion_matrix"] == d["fusion"]["confusion_matrix"]
        )
    (OUT / "results.json").write_text(
        json.dumps(
            dict(checksum=sha(LOCAL), baseline=sha(FUSION), scores=result), indent=2
        )
    )


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
