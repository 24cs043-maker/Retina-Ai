"""Use the original patient buckets on the first three verified EyePACS shards and official DDR splits."""

import argparse, json, random, re, zipfile
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pyarrow.parquet as pq
from config import PROJECT_DIR
from gpu.data import collect, sha
from tools.fetch_public import verify
from utils.fusion import Trio
from utils.local28 import LOCAL, read_params, predict_all
from utils.fusion import sha as checksum
from utils.retinal28 import retinal


def eye_records(root):
    rows = []
    for idx in range(3):
        name = f"eye{idx:02}.parquet"
        n = 0
        for batch in pq.ParquetFile(root / name).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                im = row["image"]
                group = re.fullmatch(r"(\d+)_(left|right)\.jpe?g", im["path"], re.I)[1]
                bucket = int(sha(("retina23:" + group).encode())[:8], 16) % 100
                part = "train" if bucket < 80 else "val" if bucket < 90 else "test"
                rows.append(
                    (
                        "eye",
                        part,
                        int(row["label_code"]),
                        sha(im["bytes"]),
                        name,
                        n,
                        group,
                    )
                )
                n += 1
    freq = Counter(r[3] for r in rows)
    return [r for r in rows if freq[r[3]] == 1]


def extract(root, dest, name):
    from gpu.compare_frozen import decode
    from concurrent.futures import ThreadPoolExecutor
    from itertools import islice

    cv2.setNumThreads(1)
    for row in json.loads((PROJECT_DIR / "gpu/sources.json").read_text())[
        slice(4, 7) if name == "eye" else slice(0, 4)
    ]:
        if not verify(root / row["name"], row):
            raise ValueError(row["name"])
    rows = eye_records(root) if name == "eye" else collect(root, False)[0]
    print(name, Counter(r[1] for r in rows))
    rng = random.Random(303)
    tasks = []
    for part in ["train", "val", "test"]:
        sub = [r for r in rows if r[1] == part]
        if part == "train":
            quotas = (
                [710, 490, 625, 180, 155]
                if name == "eye"
                else [620, 315, 655, 118, 190]
            )
            sub = [
                r
                for i, cap in enumerate(quotas)
                for r in rng.sample(
                    [r for r in sub if r[2] == i], min(cap, sum(r[2] == i for r in sub))
                )
            ]
        elif part == "val":
            sub = rng.sample(sub, min(480, len(sub)))
        tasks.extend(sub)
    if name == "eye":
        assert len({r[6] for r in tasks}) == sum(
            len({r[6] for r in tasks if r[1] == a}) for a in ["train", "val", "test"]
        )

    def stream(sub):
        if name == "ddr":
            with zipfile.ZipFile(root / "ddr.zip") as z:
                for r in sub:
                    yield r, z.read(r[4])
        else:
            for f in sorted({r[4] for r in sub}):
                lookup = {r[5]: r for r in sub if r[4] == f}
                n = 0
                for batch in pq.ParquetFile(root / f).iter_batches(batch_size=64):
                    for row in batch.to_pylist():
                        if n in lookup:
                            yield lookup.pop(n), row["image"]["bytes"]
                        n += 1
                if lookup:
                    raise ValueError("Missing rows")

    engine = Trio()
    par = read_params(checksum(LOCAL))
    for part in ["train", "val", "test"]:
        key = name + "_" + part
        if (dest / (key + ".npz")).exists():
            continue
        sub = [r for r in tasks if r[1] == part]
        data = stream(sub)
        out = np.lib.format.open_memmap(
            dest / (key + ".npy"),
            mode="w+",
            dtype=np.uint8,
            shape=(len(sub), 224, 224, 3),
        )
        labels = []
        F = []
        R = []
        ids = []
        with ThreadPoolExecutor(2) as pool:
            for i in range(0, len(sub), 24):
                pairs = list(islice(data, 24))
                x = np.stack(list(pool.map(decode, pairs)))
                out[i : i + len(x)] = x
                F.append(engine.extract(x))
                R.extend(retinal(a) for a in x)
                labels.extend(r[2] for r, _ in pairs)
                ids.extend(r[3] for r, _ in pairs)
                if i % 240 == 0:
                    print(key, i, len(sub), flush=True)
        out.flush()
        del out
        f, r = np.vstack(F), np.stack(R)
        preds, _ = predict_all(f, r, par)
        np.savez(dest / (key + ".npz"), f=f, r=r, y=labels, signature=ids, **preds)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("name", choices=["eye", "ddr"])
    extract(**vars(p.parse_args()))
