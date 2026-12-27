import sys, numpy as np, cv2
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from itertools import islice
from gpu.expand28 import extra, records
from gpu.extract24 import all_rows, pixels
from gpu.compare_frozen import samples, external
from utils.retinal28 import retinal

cv2.setNumThreads(1)


def feature(pair):
    return retinal(pixels(pair))


def cache(stream, out):
    x = []
    y = []
    names = []
    groups = []
    with ThreadPoolExecutor(3) as pool:
        while rows := list(islice(stream, 64)):
            x.extend(pool.map(feature, rows))
            for row, _ in rows:
                names.append(row[0])
                y.append(row[2])
                groups.append(
                    "eye" + row[-1] if row[0] == "eye" else "photo" + str(len(y))
                )
            if len(x) % 1024 == 0:
                print(out.name, len(x), flush=True)
    np.savez(out, r=np.stack(x), s=names, y=y, g=groups)
    print("Done", out, len(x), flush=True)


if __name__ == "__main__":
    root, ext, dest = map(Path, sys.argv[1:])
    rows = records(root)
    for part in ["val", "train", "test", "external"]:
        stream = (
            samples(root, extra(rows, root))
            if part == "train"
            else external(ext)
            if part == "external"
            else all_rows(root, rows, part)
        )
        cache(stream, dest / ("r_" + part + ".npz"))
