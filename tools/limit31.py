"""Secondary check with a per-image budget and local boundary correction."""

import argparse, json, cv2, numpy as np
from pathlib import Path
from utils.verify31 import DIR, CHANNELS, limit, load_tree
from utils.regions30 import HERE, REGIONS
from tools.check31 import samples, counts, metrics


def run(folder, additional, cache):
    cv2.setNumThreads(1)
    d = json.loads((DIR / "review.json").read_text())
    groups = json.loads(REGIONS.read_text())["split"]
    groups["additional"] = [
        Path(r["name"]).stem
        for r in json.loads((HERE / "holdout.json").read_text())
        if r["name"].endswith(".jpg")
    ]
    report = {}
    for group in ["val", "test", "ddr_test", "additional"]:
        keys = groups[group]
        report[group] = {}
        for i, name in enumerate(CHANNELS):
            tree = load_tree(DIR / f"check{i}.txt", d[name]["sha256"])
            res = []
            for key, (lab, f, y, b) in zip(keys, samples(cache, keys, i)):
                with np.load(
                    (additional if group == "additional" else folder) / (key + ".npz")
                ) as z:
                    peak = z["peak"]
                s = tree.predict(f, num_threads=1) if len(f) else np.empty(0)
                res.append(counts(limit(lab, f, s, d[name]["rule"], peak, i), y))
            v = report[group][name] = metrics(res)
            print(
                group,
                name,
                v["tiny_hits"],
                v["extra"],
                round(v["pixel_dice"], 4),
                flush=True,
            )
    (DIR / "limited.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "additional", "cache"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
