"""Select the fusion rule with validation only, then score once on 27 test cases."""

import sys, json, cv2
from pathlib import Path
import numpy as np
from utils.studies import ROOT
from utils.red_lesions import CHANNELS, peak_regions
from utils.lesion_fusion import combine, fuse
from tools.lesion_review import counts

cv2.setNumThreads(1)


def metrics(values):
    a, b, c, d, e, f, g = map(int, np.sum(values, axis=0))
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


def optimize(rows, prior, review, label):
    ma = label == CHANNELS[0]
    ref = metrics([counts(peak_regions(m, **review), y) for m, peak, y in rows])
    grid = (
        [0.32, 0.36, 0.4, 0.44, 0.48, 0.52, 0.56]
        if ma
        else [0.62, 0.68, 0.72, 0.76, 0.8, 0.84]
    )
    sizes = [1, 2, 3, 4, 5, 6, 8] if ma else [3, 6, 10, 16, 24, 32]
    candidates = []
    for mix, bonus in [(0.0, 0.06), (0.35, 0.06), (0.7, 0.08)]:
        imgs = [
            (combine(m, p, prior, review, dict(mix=mix, bonus=bonus)), y)
            for m, p, y in rows
        ]
        for threshold in grid:
            for minimum in sizes:
                for peak in [0.68, 0.82, 1.2] if ma else [0.9, 1.0, 1.2]:
                    q = dict(threshold=threshold, minimum=minimum, peak=peak)
                    if minimum == 1 and peak != 1.2:
                        continue
                    score = metrics([counts(peak_regions(x, **q), y) for x, y in imgs])
                    if (
                        score["extra"] <= max(ref["extra"], 1) * 1.05
                        and score["pixel_dice"] >= ref["pixel_dice"] * 0.93
                    ):
                        criterion = (
                            score["f1"]
                            + 0.2 * score["pixel_dice"]
                            + 0.45 * score["tiny_recall"]
                        )
                        candidates.append(
                            (criterion, dict(mix=mix, bonus=bonus, **q), score)
                        )
    if not candidates:
        raise ValueError("No feasible validation candidate")
    return max(candidates, key=lambda r: r[0])[1]


def run(cache):
    d = ROOT / "detail"
    info = json.loads((d / "metrics.json").read_text())
    previous = json.loads((d / "peak_review.json").read_text())
    result = {}
    for split in ["val", "test"]:
        data = []
        for k in info["split"][split]:
            with np.load(cache / (k + ".npz")) as r:
                data.append((r["mean"], r["peak"], r["y"]))
        for i, label in enumerate(CHANNELS):
            old, review = previous[label]["previous_rule"], previous[label]["rule"]
            rows = [
                (m[:, :, i].copy(), p[:, :, i].copy(), y[:, :, i].copy())
                for m, p, y in data
            ]
            if split == "val":
                result[label] = {"rule": optimize(rows, old, review, label)}
            item = result[label]
            item[split] = metrics(
                [counts(fuse(m, p, old, review, item["rule"]), y) for m, p, y in rows]
            )
            print(label, split, item, flush=True)
        (ROOT / "fusion/lesions.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
