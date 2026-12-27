"""Prepare independently split sources and cache local EfficientNet features."""

import argparse
from pathlib import Path
from io import BytesIO
import cv2, numpy as np, pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import train_test_split
from tools.grade_study import load, extract
from tools.combined import prepare
from utils.studies import GRADER

cv2.setNumThreads(1)


def split_images(x, y):
    a, b = train_test_split(
        np.arange(len(y)), test_size=0.25, stratify=y, random_state=246
    )
    v, t = train_test_split(b, test_size=0.6, stratify=y[b], random_state=247)
    return {k: (x[i], y[i]) for k, i in zip(["train", "val", "test"], [a, v, t])}


def perceptual(image):
    gray = cv2.cvtColor(image.astype("uint8"), cv2.COLOR_RGB2GRAY)
    return cv2.dct(
        cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype("float32")
    )[:8, :8].reshape(-1)[1:]


def unique(x, y):
    # Conservative exclusion of both occurrences, including near matches.
    h = np.array([perceptual(v) for v in x])
    b = np.packbits(h > np.median(h, 1, keepdims=True), axis=1)
    near = set()
    for pair in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(b, b, k=2):
        a = pair[1]
        if a.distance <= 4:
            near.update([a.queryIdx, a.trainIdx])
    keep = [i for i in range(len(x)) if i not in near]
    print("Excluded pHash neighbours", len(near), flush=True)
    return np.array(x)[keep], np.array(y)[keep]


def aptos(root):
    x, y = [], []
    for batch in pq.ParquetFile(root / "aptos.parquet").iter_batches(batch_size=32):
        for row in batch.to_pylist():
            with Image.open(BytesIO(row["image"]["bytes"])) as im:
                assert im.size == (224, 224)
                x.append(np.asarray(im.convert("RGB")))
            y.append(row["label_code"])
    return split_images(*unique(x, y))


def old_idrid(root):
    src = prepare(root)
    x, y = src["train"]
    a, b = train_test_split(
        np.arange(len(y)), test_size=0.18, random_state=42, stratify=y
    )
    return dict(train=(x[a], y[a]), val=(x[b], y[b]), test=src["test"])


def backbone():
    from tensorflow.keras.models import load_model

    net = load_model(GRADER, compile=False)
    base = next(m for m in net.layers if "efficientnet" in m.name)
    return base


def cache_sets(name, sets, cache, base):
    cache.mkdir(parents=True, exist_ok=True)
    for k, (x, y) in sets.items():
        outfile = cache / f"{name}_{k}.npz"
        if outfile.exists():
            continue
        print(name, k, x.shape, np.bincount(y), flush=True)
        data = {"y": y, "features": extract(base, x)}
        np.savez(outfile, **data)
    for k, (x, y) in sets.items():
        outfile = cache / f"{name}_{k}_flip.npy"
        if not outfile.exists():
            print(name, k, "mirror", flush=True)
            np.save(outfile, extract(base, x[:, :, ::-1, :].copy()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("sources", nargs="+", choices=["aptos", "idrid", "retina"])
    a = p.parse_args()
    base = backbone()
    for name in a.sources:
        sets = {
            "aptos": aptos,
            "idrid": old_idrid,
            "retina": lambda root: load(root / "retina224.npz"),
        }[name](a.data)
        cache_sets(name, sets, a.cache, base)
        del sets
