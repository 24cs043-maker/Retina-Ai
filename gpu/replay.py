"""Rebuild the original RetinaAI V1.0 folds from row numbers with verified input bytes."""

from pathlib import Path
import json, numpy as np, pyarrow.parquet as pq
from PIL import Image
import io


def sources(root):
    metadata = json.loads(Path(__file__).with_name("replay.json").read_text())
    with np.load(root / "retina224.npz") as d:
        for part in ("train", "val", "test"):
            yield "retina", part, d[part + "_images"], d[part + "_labels"].reshape(-1)
    for name, files in [
        ("aptos", ["aptos.parquet"]),
        ("idrid", ["ind_train.parquet", "ind_test.parquet"]),
    ]:
        import tensorflow as tf

        rows = metadata[name]
        lookup = {
            idx: (part, i)
            for part, indices in rows.items()
            for i, idx in enumerate(indices)
        }
        x = {
            s: np.empty((len(v), 224, 224, 3), dtype=np.uint8) for s, v in rows.items()
        }
        y = {s: np.empty(len(v), dtype=np.int32) for s, v in rows.items()}
        idx = -1
        for f in files:
            for b in pq.ParquetFile(root / f).iter_batches(batch_size=16):
                for r in b.to_pylist():
                    idx += 1
                    if idx not in lookup:
                        continue
                    part, i = lookup.pop(idx)
                    with Image.open(io.BytesIO(r["image"]["bytes"])) as im:
                        a = np.asarray(im.convert("RGB"))
                        if a.shape != (224, 224, 3):
                            a = tf.image.resize_with_pad(a, 224, 224).numpy()
                        x[part][i] = a
                    y[part][i] = r["label_code" if name == "aptos" else "label"]
        if lookup:
            raise ValueError("Missing source rows")
        for part in rows:
            yield name, part, x[part], y[part]
