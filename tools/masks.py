"""Train a research U-Net on patient-separated, annotated multi-label masks."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from PIL import Image
from utils.imaging import LABELS, digest


def dataset(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = [name for name in reader.fieldnames if name in LABELS]
        if not names:
            raise ValueError("Include at least one supported mask column.")
        groups = {}
        seen = set()
        records = {"train": [], "validation": [], "test": []}
        for row in reader:
            pid = row["patient_id"].strip()
            part = row["split"].strip()
            if not pid or part not in records or groups.setdefault(pid, part) != part:
                raise ValueError("Invalid split or overlapping patient.")
            im = file.parent / row["image_path"]
            sha = digest(im)
            if sha in seen:
                raise ValueError("Repeated photograph.")
            seen.add(sha)
            masks = [file.parent / row[n] for n in names]
            with Image.open(im) as src:
                for path in masks:
                    with Image.open(path) as mask:
                        if mask.size != src.size:
                            raise ValueError("A mask is not aligned with its source.")
            records[part].append((im, masks))
        if not all(records.values()):
            raise ValueError("Supply training, validation and test samples.")
        return names, records


def sample(record):
    im, masks = record
    with Image.open(im) as f:
        x = np.asarray(f.convert("RGB").resize((256, 256)), np.float32) / 255.0
    ys = []
    for path in masks:
        with Image.open(path) as f:
            ys.append(
                np.asarray(f.convert("L").resize((256, 256), Image.Resampling.NEAREST))
                > 0
            )
    return x, np.stack(ys, -1).astype(np.float32)


def main():
    import tensorflow as tf

    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--epochs", type=int, default=30)
    a = p.parse_args()
    names, records = dataset(a.manifest)
    tf.keras.utils.set_random_seed(42)

    def batches(part):
        ds = tf.data.Dataset.from_generator(
            lambda: (sample(r) for r in records[part]),
            output_signature=(
                tf.TensorSpec((256, 256, 3), tf.float32),
                tf.TensorSpec((256, 256, len(names)), tf.float32),
            ),
        )
        if part == "train":
            ds = ds.shuffle(min(64, len(records[part])))
        return ds.batch(4).prefetch(1)

    L = tf.keras.layers
    inputs = L.Input((256, 256, 3))
    x = inputs

    def conv(x, n):
        for _ in range(2):
            x = L.Conv2D(n, 3, padding="same", activation="relu")(x)
        return x

    skips = []
    for n in (16, 32, 64):
        x = conv(x, n)
        skips.append(x)
        x = L.MaxPool2D()(x)
    x = conv(x, 128)
    for n, skip in zip((64, 32, 16), reversed(skips)):
        x = L.Concatenate()([L.UpSampling2D()(x), skip])
        x = conv(x, n)
    model = tf.keras.Model(inputs, L.Conv2D(len(names), 1, activation="sigmoid")(x))

    def loss(y, z):
        tp = tf.reduce_sum(y * z, axis=(1, 2))
        dice = (2 * tp + 1) / (tf.reduce_sum(y + z, axis=(1, 2)) + 1)
        return (
            tf.reduce_mean(tf.keras.losses.binary_crossentropy(y, z))
            + 1
            - tf.reduce_mean(dice)
        )

    model.compile(optimizer="adam", loss=loss)
    a.output.mkdir(parents=True, exist_ok=False)
    model.fit(
        batches("train"),
        validation_data=batches("validation"),
        epochs=a.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
        ],
    )
    # Export an inference graph without custom optimizer or loss objects.
    net = tf.keras.Model(model.inputs[0], model.outputs[0])
    file = a.output / "unet.keras"
    net.save(file)
    tp = np.zeros(len(names))
    union = tp.copy()
    denom = tp.copy()
    for im, y in batches("test"):
        z = net(im, training=False).numpy() >= 0.5
        y = y.numpy() > 0
        tp += (y & z).sum((0, 1, 2))
        union += (y | z).sum((0, 1, 2))
        denom += y.sum((0, 1, 2)) + z.sum((0, 1, 2))
    metrics = {
        k: {
            "dice": 2 * tp[i] / denom[i] if denom[i] else None,
            "iou": tp[i] / union[i] if union[i] else None,
        }
        for i, k in enumerate(names)
    }
    meta = dict(
        channels=names,
        input="rgb01",
        sha256=digest(file),
        test=metrics,
        validated=False,
    )
    (a.output / "unet_metadata.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
