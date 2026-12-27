"""Lesion-level overlap count, separate from the pixel Dice experiment."""

from pathlib import Path
import argparse, json, cv2, numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from utils.red_lesions import CHANNELS, infer, project
from utils.studies import card, ROOT
from utils.model_pipeline import load_model
import pyarrow.parquet as pq
from PIL import Image
from io import BytesIO

cv2.setNumThreads(1)


def matches(binary, truth):
    n, p = cv2.connectedComponents(binary.astype("uint8"), connectivity=8)
    m, t = cv2.connectedComponents(truth.astype("uint8"), connectivity=8)
    valid = (p > 0) & (t > 0)
    tp = 0
    if valid.any():
        a = p[valid] - 1
        b = t[valid] - 1
        edges = csr_matrix((np.ones(len(a)), (a, b)), shape=(n - 1, m - 1))
        tp = int(np.sum(maximum_bipartite_matching(edges, perm_type="column") >= 0))
    return np.array([tp, n - 1 - tp, m - 1 - tp])


def run(root, cache, out):
    old = load_model(ROOT / "lesions/network.keras")
    new = load_model(out / "network.keras")
    cut_new = json.loads((out / "metrics.json").read_text())["test"]
    cut_old = card("lesions")["test"]
    totals = np.zeros((2, 2, 3), dtype=int)
    pixels = np.zeros((2, 2, 3), dtype=int)
    count = 0
    for path in sorted(root.glob("ID_test*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1):
            row = batch.to_pylist()[0]
            with Image.open(BytesIO(row["image"]["bytes"])) as im:
                x = cv2.resize(
                    np.asarray(im.convert("RGB")),
                    (512, 512),
                    interpolation=cv2.INTER_AREA,
                )
            with np.load(cache / (row["image_id"] + ".npz")) as data:
                target = data["common"] > 0
                outputs = [
                    old(x[None], training=False).numpy()[0],
                    project(infer(new, data["x"])),
                ]
            for i, (raw, cut) in enumerate(zip(outputs, [cut_old, cut_new])):
                for j, label in enumerate(CHANNELS):
                    p = raw[:, :, j] >= cut[label]["threshold"]
                    y = target[:, :, j]
                    totals[i, j] += matches(p, y)
                    pixels[i, j] += [(p & y).sum(), (p & ~y).sum(), (~p & y).sum()]
            count += 1
            print(count, flush=True)
    assert count == 27
    results = {}
    for i, name in enumerate(["legacy", "detail"]):
        results[name] = {}
        for j, label in enumerate(CHANNELS):
            tp, fp, fn = map(int, totals[i, j])
            a, b, c = map(int, pixels[i, j])
            dice = 2 * a / (2 * a + b + c)
            assert abs(dice - [cut_old, cut_new][i][label]["dice"]) < 0.0001
            results[name][label] = dict(
                matched=tp,
                extra=fp,
                missed=fn,
                precision=tp / (tp + fp),
                recall=tp / (tp + fn),
                f1=2 * tp / (2 * tp + fp + fn),
                pixel_dice=dice,
            )
    (out / "components.json").write_text(json.dumps(results, indent=2))
    print(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["data", "cache", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    run(a.data, a.cache, a.out)
