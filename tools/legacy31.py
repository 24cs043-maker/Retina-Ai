"""Replay retained single-view baselines on the same 224-pixel image cache."""

from pathlib import Path
import csv, sys
import numpy as np
import tensorflow as tf
from config import MODEL_PATH
from utils.imaging import LITE
from utils.studies import MIXED, GRADER
from tools.audit30 import SITES
from utils.encoder31 import WEB


def evaluate(folder, path, name, writer):
    model = tf.keras.models.load_model(path, compile=False)

    @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
    def infer(z):
        return model(
            tf.image.resize_with_pad(z, *model.input_shape[1:3]), training=False
        )

    total = np.zeros((5, 5), int)
    for site in SITES:
        key = site + "_test"
        x = np.load(folder / (key + ".npy"), mmap_mode="r")
        y = np.load(folder / (key + ".npz"))["y"].astype(int)
        a = np.vstack(
            [
                infer(x[i : i + 32].astype("float32")).numpy()
                for i in range(0, len(x), 32)
            ]
        )
        assert a.shape == (len(y), 5) and np.allclose(a.sum(1), 1, atol=0.001)
        cm = np.bincount(y * 5 + a.argmax(1), minlength=25).reshape(5, 5)
        total += cm
        writer.writerow(
            [
                name,
                site,
                len(y),
                cm.trace(),
                cm.trace() / len(y),
                cm[1, 1],
                cm[1].sum(),
                cm[0, 1],
                cm[0, 1:].sum(),
            ]
        )
    print(name, total.trace(), total.sum(), total[1, 1], flush=True)
    writer.writerow(
        [
            name,
            "all",
            total.sum(),
            total.trace(),
            total.trace() / total.sum(),
            total[1, 1],
            total[1].sum(),
            total[0, 1],
            total[0, 1:].sum(),
        ]
    )


if __name__ == "__main__":
    with (WEB / "legacy.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "model",
                "cohort",
                "n",
                "correct",
                "accuracy",
                "mild_correct",
                "mild_total",
                "normal_as_mild",
                "normal_as_dr",
            ]
        )
        for name, path in [
            ("Lite 160", LITE),
            ("Original 224", MODEL_PATH),
            ("Baseline Mixed", MIXED),
            ("Baseline RetinaMNIST", GRADER),
        ]:
            evaluate(Path(sys.argv[1]), path, name, writer)
            f.flush()
