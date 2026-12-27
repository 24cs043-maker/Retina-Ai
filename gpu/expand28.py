"""Additional grading data, restricted to earlier training partitions."""

import sys, json, random
from pathlib import Path
from gpu.data import collect, choose
from gpu.compare_frozen import samples
from gpu.extract24 import extract
from utils.fusion import Trio


def extra(rows, root):
    # Exclude the CPU pilot's training photos, and sample from official training folds only.
    pilot = {r[3] for r in choose(collect(root, False)[0], True)}
    keep = [r for r in rows if r[1] == "train" and r[3] not in pilot]
    rng = random.Random(2808)
    result = [r for r in keep if r[0] == "ddr"]
    for label, n in enumerate([4600, 2000, 2300, 750, 600]):
        pool = [r for r in keep if r[0] == "eye" and r[2] == label]
        result.extend(rng.sample(pool, min(n, len(pool))))
    assert not {r[3] for r in result}.intersection(
        r[3] for r in rows if r[1] != "train"
    )
    return result


def records(root):
    rows, audit = collect(root)
    assert audit == json.loads(Path("gpu/audit.json").read_text())
    return rows


if __name__ == "__main__":
    root, cache = map(Path, sys.argv[1:])
    cache.mkdir(exist_ok=True, parents=True)
    rows = extra(records(root), root)
    print("additional images", len(rows), flush=True)
    extract(samples(root, rows), cache / "train.npz", Trio(), len(rows))
