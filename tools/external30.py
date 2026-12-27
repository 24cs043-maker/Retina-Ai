"""Evaluate a frozen pair of graders on the separate FDR26 protocol."""

from pathlib import Path
import argparse, cv2
import numpy as np
from gpu.compare_frozen import decode, external
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from utils.fusion import Trio, sha
from utils.local28 import LOCAL, read_params, predict_all, load_tree
from utils.regions30 import HERE
from utils.retinal28 import retinal
from utils.patch30 import evidence


def prepare(root, dest):
    cv2.setNumThreads(1)
    engine = Trio()
    par = read_params(sha(LOCAL))
    inputs = external(root)
    tree = load_tree(HERE / "spots.txt", sha(HERE / "spots.txt"))
    features = []
    ret = []
    labels = []
    cues = []
    with ThreadPoolExecutor(2) as pool:
        while rows := list(islice(inputs, 24)):
            x = np.stack(list(pool.map(decode, rows))).astype("uint8")
            labels.extend(r[0][2] for r in rows)
            features.append(engine.extract(x))
            ret.extend(retinal(a) for a in x)
            cues.append(evidence(x, tree))
            if len(labels) % 240 == 0:
                print("external", len(labels), flush=True)
    f = np.vstack(features)
    r = np.stack(ret)
    scores, _ = predict_all(f, r, par)
    np.savez(dest / "fdr_test.npz", f=f, r=r, y=labels, **scores)
    np.save(dest / "fdr_test.spots.npy", np.vstack(cues))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    prepare(**vars(p.parse_args()))
