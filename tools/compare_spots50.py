"""Recreate the validation grid and the two paired spot-view comparisons."""

from pathlib import Path
import sys, json, argparse
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import private_inference as ai
from tools.evaluate42 import lesion_counts, summary


def measure(files, settings):
    counts = np.zeros((len(settings), 5), dtype=int)
    for path in files:
        with np.load(path) as d:
            q, m = d["q"], d["m"]
        for i, (a, b) in enumerate(settings):
            counts[i] += lesion_counts(m, (q[:, :, 0] > a) | (q[:, :, 1] > b))
    return counts


def run(root):
    grid = [
        (a, b)
        for a in (0.15, 0.25, 0.3, 0.35, 0.4, 0.43, 0.5, 0.6, 0.7)
        for b in (0.25, 0.4, 0.5, 0.55, 0.6, 0.64, 0.7, 0.8, 0.9)
    ]
    rows = measure(sorted((root / "val").glob("*.npz")), grid)
    base = rows[grid.index(ai.STANDARD_LIMITS)]
    choices = [i for i, r in enumerate(rows) if r[2] <= base[2]]
    best = max(choices, key=lambda i: (rows[i, 4], rows[i, 1], -rows[i, 2]))
    out = {"selected": grid[best], "validation": summary(rows[best])}
    for dataset in ["DDR", "IDRiD"]:
        ps = [
            p
            for p in (root / "test").glob("*.npz")
            if p.stem.startswith("IDRiD") == (dataset == "IDRiD")
        ]
        if not ps:
            raise ValueError("Missing test images")
        x, y = measure(ps, [ai.STANDARD_LIMITS, ai.TINY_LIMITS])
        out[dataset] = {"images": len(ps), "Standard": summary(x), "Tiny spots": summary(y)}
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(run(parser.parse_args().root), indent=2))
