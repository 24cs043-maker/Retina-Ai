"""Exploratory second training run after observing transfer loss. Never tune on test images."""

from collections import Counter, defaultdict
from pathlib import Path
from io import BytesIO
import argparse, hashlib, json
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from utils.model_pipeline import (
    calibrate_predictions,
    apply_temperature_calibration,
    load_model,
    save_model,
)
from utils.validation import evaluate
from utils.studies import GRADER
from utils.imaging import digest
from tools.grade_study import load
from config import DR_CLASSES, MODEL_DIR


def records(path):
    for chunk in pq.ParquetFile(path).iter_batches(batch_size=8):
        for row in chunk.to_pylist():
            buf = row["image"]["bytes"]
            yield hashlib.sha256(buf).hexdigest(), int(row["label"]), buf


def prepare(data):
    import tensorflow as tf

    keys = defaultdict(list)
    for p in ["train", "test"]:
        for h, k, _ in records(data / f"ind_{p}.parquet"):
            keys[h].append((p, k))
    counts = Counter(len(g) for g in keys.values())
    print("Duplicate groups", counts)
    # Exclude every occurrence of repeated bytes, including the original of each pair.
    sets = {}
    for part in ["train", "test"]:
        x, y = [], []
        for h, k, buf in records(data / f"ind_{part}.parquet"):
            if len(keys[h]) != 1:
                continue
            with Image.open(BytesIO(buf)) as im:
                x.append(
                    tf.image.resize_with_pad(
                        np.asarray(im.convert("RGB")), 224, 224
                    ).numpy()
                )
                y.append(k)
        sets[part] = np.stack(x), np.array(y)
        print(part, len(y), np.bincount(y))
    return sets


def run(data, cache, out):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(42)
    old = load(data / "retina224.npz")
    source = prepare(data)
    x, y = source["train"]
    train, val = train_test_split(
        np.arange(len(y)), test_size=0.18, random_state=42, stratify=y
    )
    net = tf.keras.applications.EfficientNetB0(
        weights="imagenet", include_top=False, input_shape=(224, 224, 3)
    )
    net.trainable = False

    def embeddings(z):
        import tensorflow as tf

        @tf.function(reduce_retracing=True)
        def call(a):
            return tf.reduce_mean(net(a, training=False), axis=(1, 2))

        return np.concatenate(
            [call(z[i : i + 16]).numpy() for i in range(0, len(z), 16)]
        )

    def cached(s):
        return np.load(cache / f"retina224_imagenet_b0_{s}.npy")

    original, flip = embeddings(x), embeddings(x[train, :, ::-1, :].copy())
    train_x = np.vstack([cached("train"), cached("flip"), original[train], flip])
    train_y = np.concatenate([old["train"][1], old["train"][1], y[train], y[train]])
    clf = LogisticRegression(C=0.03, max_iter=2400, tol=1e-6).fit(
        train_x.astype("float64"), train_y
    )
    val_x = np.vstack([cached("val"), original[val]])
    val_y = np.concatenate([old["val"][1], y[val]])
    temp = calibrate_predictions(clf.predict_proba(val_x), val_y)
    inp = tf.keras.Input((224, 224, 3))
    final = tf.keras.layers.Dense(5, activation="softmax")
    model = tf.keras.Model(
        inp, final(tf.keras.layers.GlobalAveragePooling2D()(net(inp, training=False)))
    )
    final.set_weights([clf.coef_.T.astype("float32"), clf.intercept_.astype("float32")])
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        version="Baseline-mixed",
        classes=DR_CLASSES,
        dataset="RetinaMNIST+ and IDRiD",
        training_images=len(train_y) // 2,
        validation_images=len(val_y),
        seed=42,
        calibration_temperature=temp,
        clinical_validation=False,
        caveat="Exploratory after first test comparison. External clinical performance is unknown.",
        train_source_sha256=digest(data / "ind_train.parquet"),
        idrid_training=len(train),
        idrid_validation=len(val),
        idrid_test=len(source["test"][1]),
    )
    save_model(model, out / "grader.keras", meta)
    print(meta)

    def predict(m, z, t=1.0):
        r = np.concatenate(
            [m(z[i : i + 16], training=False).numpy() for i in range(0, len(z), 16)]
        )
        return [apply_temperature_calibration(v, t) for v in r]

    ix, iy = source["test"]
    temp_a = json.loads((GRADER.with_name("grader_metadata.json")).read_text())[
        "calibration_temperature"
    ]
    output = {
        "retina": {
            "mixed": evaluate(old["test"][1], predict(model, old["test"][0], temp))
        },
        "idrid": {
            "mixed": evaluate(iy, predict(model, ix, temp)),
            "original": evaluate(
                iy, predict(load_model(MODEL_DIR / "final_model.keras"), ix)
            ),
            "research": evaluate(iy, predict(load_model(GRADER), ix, temp_a)),
        },
    }
    (out / "comparison.json").write_text(json.dumps(output, indent=2))
    print(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.data, args.cache, args.output)
