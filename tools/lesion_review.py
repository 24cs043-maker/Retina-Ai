"""Select a small-lesion component rule on the original validation split only."""

import sys, json, cv2
import numpy as np
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from utils.red_lesions import CHANNELS, project, infer, peak_regions
from utils.model_pipeline import load_model
from utils.studies import ROOT

cv2.setNumThreads(1)


def counts(mask, truth):
    n, p = cv2.connectedComponents(mask.astype("uint8"), connectivity=8)
    m, t, stats, _ = cv2.connectedComponentsWithStats(
        truth.astype("uint8"), connectivity=8
    )
    small = stats[1:, cv2.CC_STAT_AREA] <= 6
    valid = (p > 0) & (t > 0)
    hit = np.zeros(m - 1, dtype=bool)
    if valid.any():
        adj = csr_matrix(
            (np.ones(valid.sum()), (p[valid] - 1, t[valid] - 1)), shape=(n - 1, m - 1)
        )
        hit = maximum_bipartite_matching(adj, perm_type="row") >= 0
    return np.array(
        [
            hit.sum(),
            n - 1 - hit.sum(),
            m - 1 - hit.sum(),
            (hit & small).sum(),
            small.sum(),
            (mask & truth).sum(),
            mask.sum() + truth.sum(),
        ]
    )


def measure(samples, rule):
    a, b, c, d, e, f, g = map(
        int, sum(counts(peak_regions(x, **rule), y) for x, y in samples)
    )
    return dict(
        matched=a,
        extra=b,
        missed=c,
        precision=a / max(a + b, 1),
        recall=a / max(a + c, 1),
        f1=2 * a / max(2 * a + b + c, 1),
        tiny_hits=d,
        tiny_total=e,
        tiny_recall=d / max(e, 1),
        pixel_dice=2 * f / max(g, 1),
    )


def run(cache):
    folder = ROOT / "detail"
    meta = json.loads((folder / "metrics.json").read_text())
    old = json.loads((folder / "filter.json").read_text())
    net = load_model(folder / "network.keras")

    def data(split):
        for name in meta["split"][split]:
            with np.load(cache / (name + ".npz")) as d:
                yield project(infer(net, d["x"])), d["common"] > 0

    report = {label: {} for label in CHANNELS}
    for split in ["val", "test"]:
        pairs = list(data(split))
        for j, label in enumerate(CHANNELS):
            samples = [(a[:, :, j], y[:, :, j]) for a, y in pairs]
            r = report[label]
            prior = dict(
                threshold=meta["test"][label]["threshold"],
                minimum=old["minimum_area"][label],
                peak=1.1,
            )
            base = measure(samples, prior)
            if split == "val":

                def score(v):
                    return v["f1"] + 0.45 * v["tiny_recall"] + 0.15 * v["pixel_dice"]

                best, rule, selected = score(base), prior, base
                for threshold in [
                    prior["threshold"],
                    *(
                        [0.30, 0.40, 0.45, 0.50, 0.55]
                        if j == 0
                        else [0.65, 0.75, 0.80, 0.85]
                    ),
                ]:
                    for minimum in (
                        [2, 3, 4, 5, 6, 8, 10] if j == 0 else [4, 8, 12, 16, 24, 32]
                    ):
                        for peak in [0.55, 0.65, 0.75, 0.85, 0.9, 0.95, 1.1]:
                            if peak <= threshold:
                                continue
                            candidate = dict(
                                threshold=threshold, minimum=minimum, peak=peak
                            )
                            result = measure(samples, candidate)
                            if (
                                result["extra"] <= base["extra"]
                                and result["f1"] >= base["f1"] - 0.01
                                and result["pixel_dice"] >= base["pixel_dice"] * 0.95
                                and score(result) > best
                            ):
                                best, rule, selected = score(result), candidate, result
                r.update(rule=rule, previous_rule=prior)
            else:
                selected = measure(samples, r["rule"])
                assert (
                    base["matched"] == old["test"][label]["matched"]
                    and base["extra"] == old["test"][label]["extra"]
                )
            r[split] = dict(previous=base, selected=selected)
            print(label, split, r["rule"], r[split], flush=True)
        (folder / "peak_review.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
