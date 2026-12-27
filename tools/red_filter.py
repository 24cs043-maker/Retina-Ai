"""Validation-only selection of minimum component area for the detail maps."""

import argparse, json
from pathlib import Path
import numpy as np
from utils.red_lesions import CHANNELS, infer, project, filter_regions
from utils.model_pipeline import load_model
from tools.objects22 import matches


def run(cache, out):
    info = json.loads((out / "metrics.json").read_text())
    net = load_model(out / "network.keras")
    selected = {}
    record = {}
    for split in ["val", "test"]:
        counts = {}
        for name in info["split"][split]:
            with np.load(cache / (name + ".npz")) as row:
                y = row["common"] > 0
                raw = project(infer(net, row["x"]))
            for j, k in enumerate(CHANNELS):
                mask = raw[:, :, j] >= info["test"][k]["threshold"]
                t = y[:, :, j]
                for size in (
                    [1, 2, 3, 4, 6, 9, 12, 16, 24, 32, 48, 64]
                    if split == "val"
                    else [selected[k]]
                ):
                    p = filter_regions(mask, size)
                    arr = counts.setdefault(k, {}).setdefault(
                        size, np.zeros(6, dtype="int64")
                    )
                    arr[:3] += matches(p, t)
                    arr[3:] += [(p & t).sum(), (p & ~t).sum(), (~p & t).sum()]
        for k, rows in counts.items():
            for area, values in rows.items():
                a, b, c, t, f, n = map(int, values)
                rows[area] = dict(
                    matched=a,
                    extra=b,
                    missed=c,
                    precision=a / max(1, a + b),
                    recall=a / (a + c),
                    f1=2 * a / max(1, 2 * a + b + c),
                    pixel_dice=2 * t / (2 * t + f + n),
                )
            if split == "val":
                valid = [
                    size
                    for size, r in rows.items()
                    if r["pixel_dice"] >= 0.98 * rows[1]["pixel_dice"]
                ]
                selected[k] = max(valid, key=lambda size: rows[size]["f1"])
            print(split, k, selected[k], rows[selected[k]], flush=True)
        record[split] = (
            counts if split == "val" else {k: r[selected[k]] for k, r in counts.items()}
        )
    record["minimum_area"] = selected
    (out / "filter.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    run(a.cache, a.out)
