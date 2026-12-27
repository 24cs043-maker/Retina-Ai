"""Local feature extraction only. Cache is private and not a release artifact."""

from pathlib import Path
import json, sys
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import numpy as np
from gpu.compare_frozen import samples, decode, external
from gpu.data import collect
from gpu.replay import sources
from utils.fusion import Trio
from tools.fetch_public import verify


def all_rows(root, records, split):
    for name, part, x, y in sources(root):
        if part == split:
            for i, label in enumerate(y):
                yield (name, part, int(label)), x[i]
    yield from samples(root, [r for r in records if r[1] == split])


def pixels(pair):
    return pair[1] if isinstance(pair[1], np.ndarray) else decode(pair).astype("uint8")


def extract(stream, path, engine, n):
    feats = []
    labels = []
    names = []
    group = []
    with ThreadPoolExecutor(3) as pool:

        def read():
            rows = list(islice(stream, 32))
            return rows, pool.map(pixels, rows)

        rows, prepared = read()
        while rows:
            images = np.stack(list(prepared))
            for r, _ in rows:
                labels.append(r[2])
                names.append(r[0])
                group.append(
                    "eye" + r[-1] if r[0] == "eye" else "photo" + str(len(labels))
                )
            rows, prepared = read()
            feats.append(engine.extract(images))
            if len(names) % 512 == 0:
                print(path.name, len(names), flush=True)
    assert len(names) == n
    np.savez(
        path,
        x=np.concatenate(feats),
        y=labels,
        s=names,
        g=group,
        hashes=json.dumps(engine.hashes),
    )
    print("Done", path, n, flush=True)


if __name__ == "__main__":
    root, ext, dest = map(Path, sys.argv[1:])
    dest.mkdir(exist_ok=True)
    engine = Trio()
    print("Verified all three shared model outputs", flush=True)
    for row in json.loads(Path("gpu/sources.json").read_text()):
        if not verify(root / row["name"], row):
            raise ValueError(row["name"])
    records, audit = collect(root)
    assert audit == json.loads(Path("gpu/audit.json").read_text())
    for split, n in [("val", 6436), ("test", 7962)]:
        extract(all_rows(root, records, split), dest / (split + ".npz"), engine, n)
    extract(external(ext), dest / "external.npz", engine, 2999)
