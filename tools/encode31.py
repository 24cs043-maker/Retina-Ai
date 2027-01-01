"""Extract extra transfer features from the audited Patch image order."""

import argparse
from pathlib import Path
import numpy as np
from tools.audit30 import SITES
from utils.encoder31 import encoder


def batches(path, key, external):
    if key.startswith("fdr"):
        from gpu.compare_frozen import external as read, decode
        from itertools import islice
        from concurrent.futures import ThreadPoolExecutor

        inputs = read(external)
        with ThreadPoolExecutor(3) as pool:
            while rows := list(islice(inputs, 24)):
                yield np.stack(list(pool.map(decode, rows))).astype("uint8")
    else:
        x = np.load(path / (key + ".npy"), mmap_mode="r")
        for j in range(0, len(x), 24):
            yield x[j : j + 24]


def run(path, dest, external):
    model = encoder()
    dest.mkdir(exist_ok=True, parents=True)
    for part in ("train", "val", "test"):
        for site in (*SITES, *(("fdr",) if part == "test" and external else ())):
            key = site + "_" + part
            out = dest / (key + ".npy")
            if out.exists():
                continue
            print(key, flush=True)
            f = np.vstack(
                [
                    model(x.astype("float32")).numpy()
                    for x in batches(path, key, external)
                ]
            )
            with np.load(path / (key + ".npz")) as a:
                print(f.shape, np.max(abs(f[:, :495] - a["f"])), flush=True)
                np.testing.assert_allclose(f[:, :495], a["f"], atol=0.001, rtol=0.0001)
            np.save(out, f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--external", type=Path)
    run(**vars(p.parse_args()))
