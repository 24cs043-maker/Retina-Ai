"""Exclude duplicate or perceptually similar development and fit examples. Keep the test denominator fixed."""

import json, argparse, hashlib
from pathlib import Path
import cv2
import numpy as np
from utils.regions30 import HERE

SITES = ("aptos", "retina", "idrid", "eye", "ddr")


def audit(root):
    cv2.setNumThreads(2)
    maps = {}
    truth = {}
    hashes = []
    parts = []
    ids = []
    exact = {}
    flags = set()
    for part in ("train", "val", "test"):
        for site in SITES:
            key = site + "_" + part
            maps[key] = np.load(root / (key + ".npy"), mmap_mode="r")
            truth[key] = np.load(root / (key + ".npz"))["y"]
            for i, rgb in enumerate(maps[key]):
                dig = hashlib.sha256(rgb.tobytes()).digest()
                if dig in exact:
                    flags.update([exact[dig], len(ids)])
                exact[dig] = len(ids)
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                v = cv2.dct(
                    cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(
                        "float32"
                    )
                )[:8, :8].reshape(-1)[1:]
                hashes.append(np.packbits(v > np.median(v)))
                parts.append(part)
                ids.append((key, i))
    h = np.stack(hashes)
    m = cv2.BFMatcher(cv2.NORM_HAMMING)
    excluded = set(flags)
    cross = set()
    conflicts = set()
    suspects = set()
    from functools import lru_cache

    @lru_cache(maxsize=4500)
    def details(i):
        key, row = ids[i]
        g = maps[key][row, 52:172, 52:172, 1].astype("float32")
        hp = g - cv2.GaussianBlur(g, (13, 13), 3)
        v = cv2.resize(hp, (60, 60), interpolation=cv2.INTER_AREA).reshape(-1)
        return v / max(0.0001, np.linalg.norm(v))

    for start in range(0, len(h), 300):
        for pair in m.knnMatch(h[start : start + 300], h, k=8):
            for edge in pair:
                i, j = start + edge.queryIdx, edge.trainIdx
                if i != j and edge.distance <= 4:
                    suspects.add(tuple(sorted([i, j])))
                    if details(i) @ details(j) < 0.90:
                        continue
                    if truth[ids[i][0]][ids[i][1]] != truth[ids[j][0]][ids[j][1]]:
                        conflicts.add(tuple(sorted([i, j])))
                    excluded.update([i, j])
                    if parts[i] != parts[j]:
                        cross.add(tuple(sorted((i, j))))
    result = {
        "method": "RGB SHA-256 and 63-bit perceptual hash, distance <=4, eight closest neighbours followed by >=0.90 high-pass central detail similarity",
        "candidates": len(suspects),
        "conflicting_pairs": len(conflicts),
        "rows": len(ids),
        "exact_occurrences": len(flags),
        "cross_split_pairs": len(cross),
        "flagged_test_kept": sum(parts[i] == "test" for i in excluded),
        "drop": {},
    }
    for i in sorted(excluded):
        key, j = ids[i]
        if parts[i] != "test":
            result["drop"].setdefault(key, []).append(j)
    (HERE / "audit.json").write_text(json.dumps(result, indent=2))
    print(
        {
            k: v if k != "drop" else {a: len(b) for a, b in v.items()}
            for k, v in result.items()
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    audit(p.parse_args().root)
