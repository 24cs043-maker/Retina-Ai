"""Small, reproducible research segmentation runs. No patient data is copied to the release."""

from pathlib import Path
from io import BytesIO
import hashlib, json, zipfile, argparse
import numpy as np
import cv2
from PIL import Image
import pyarrow.parquet as pq
from utils.imaging import digest

cv2.setNumThreads(1)
SCHEMA = {
    "vessels": ("CHASE_DB1", ["Vessels"], 384),
    "disc": ("HRF-Seg+ (centred crops)", ["Optic disc", "Optic cup"], 160),
    "lesions": (
        "IDRiD",
        [
            "Microaneurysms",
            "Haemorrhages",
            "Hard exudates",
            "Soft exudates",
            "Optic disc",
        ],
        512,
    ),
}


def data(root, task):
    dataset, labels, size = SCHEMA[task]
    result = {s: [] for s in ("train", "val", "test")}
    seen = set()

    def add(split, name, x, channels):
        h = hashlib.sha256(x.tobytes()).hexdigest()
        if h in seen:
            raise ValueError("Duplicate photograph " + name)
        seen.add(h)
        x = cv2.resize(x, (size, size), interpolation=cv2.INTER_AREA)
        masks = []
        for i, y in enumerate(channels):
            if y is None:
                masks.append(np.full((size, size), -1, np.int8))
                continue
            v = cv2.resize(
                y.astype("uint8") * 255, (size, size), interpolation=cv2.INTER_AREA
            )
            # Preserve small MA targets at the reduced resolution.
            threshold = (
                16
                if task == "lesions" and i == 0
                else (64 if task == "lesions" else 128)
            )
            masks.append((v >= threshold).astype("int8"))
        result[split].append((name, x, np.stack(masks, -1)))

    if task == "disc":
        with zipfile.ZipFile(root / "hrf.zip") as z:
            entries = {
                (int(p.split("Folder_")[1][0]), Path(p).stem.lower()): p
                for p in z.namelist()
                if "Folder_" in p and not p.endswith("/")
            }
            for idx, name in sorted(entries):
                if idx != 6:
                    continue
                n = int(name.split("_")[0])
                split = (
                    "test" if n in (3, 8, 13) else ("val" if n in (5, 10) else "train")
                )

                def read(i):
                    return Image.open(BytesIO(z.read(entries[i, name])))

                ch = [
                    np.asarray(read(i).convert("RGBA"))[:, :, 3] >= 128 for i in (1, 2)
                ]
                add(
                    split,
                    name,
                    np.asarray(read(6).convert("RGB")),
                    [c if c.any() else None for c in ch],
                )
    else:
        files = sorted(
            root.glob("chase_*.parquet" if task == "vessels" else "ID_*.parquet")
        )
        for file in files:
            for batch in pq.ParquetFile(file).iter_batches(batch_size=1):
                row = batch.to_pylist()[0]
                name = row["image_id"]
                split = "test" if "test" in file.name else "train"
                if task == "vessels":
                    if row["subject_id"] in ("09", "10"):
                        split = "val"
                    fields = ["mask"]
                else:
                    if int(name.split("_")[1]) in (
                        3,
                        8,
                        13,
                        18,
                        23,
                        28,
                        33,
                        38,
                        43,
                        48,
                        53,
                    ):
                        split = "val"
                    fields = ["mask_" + k for k in ("MA", "HE", "EX", "SE", "OD")]

                def read(field):
                    return Image.open(BytesIO(row[field]["bytes"]))

                x = np.asarray(read("image").convert("RGB"))
                ch = [np.asarray(read(k).convert("L")) > 0 for k in fields]
                add(split, name, x, ch)
    expect = {"disc": [30, 6, 9], "vessels": [16, 4, 8], "lesions": [43, 11, 27]}
    assert [len(r) for r in result.values()] == expect[task]
    return result


def train(root, out, task, epochs, seed=42):
    import tensorflow as tf
    from tensorflow.keras import layers as L

    tf.keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    dataset, labels, size = SCHEMA[task]
    splits = data(root, task)
    names = {s: [r[0] for r in rows] for s, rows in splits.items()}
    print(task, {s: len(v) for s, v in names.items()}, flush=True)

    def arrays(rows):
        return np.stack([r[1] for r in rows]), np.stack([r[2] for r in rows])

    x, y = arrays(splits["train"])
    vx, vy = arrays(splits["val"])
    inputs = L.Input((None, None, 3))

    def conv(z, n):
        for i in range(2):
            z = L.Conv2D(
                n, 3, padding="same", use_bias=False, kernel_initializer="he_normal"
            )(z)
            z = L.BatchNormalization(momentum=0.90)(z)
            z = L.Activation("relu")(z)
        return z

    z = L.Rescaling(1 / 127.5, offset=-1)(inputs)
    skips = []
    for f in (8, 16, 32):
        z = conv(z, f)
        skips.append(z)
        z = L.MaxPool2D()(z)
    z = conv(z, 48)
    for f, skip in zip((32, 16, 8), skips[::-1]):
        z = conv(L.Concatenate()([L.UpSampling2D()(z), skip]), f)
    z = L.Conv2D(
        len(labels),
        1,
        activation="sigmoid",
        bias_initializer=tf.keras.initializers.Constant(-2.0),
    )(z)
    net = tf.keras.Model(inputs, z)
    prevalence = (y > 0).sum((0, 1, 2)) / np.maximum(1, (y >= 0).sum((0, 1, 2)))
    weights = tf.constant(
        np.clip(np.sqrt(1 / np.maximum(0.0001, prevalence)), 1, 20), tf.float32
    )
    print("Training prevalence", prevalence, flush=True)

    def loss(a, b):
        m = tf.cast(a >= 0, tf.float32)
        a = tf.maximum(a, 0.0)
        b = tf.clip_by_value(b, 1e-6, 1.0 - 1e-6)
        axis = (0, 1, 2)
        d = (2 * tf.reduce_sum(m * a * b, axis) + 1) / (
            tf.reduce_sum(m * (a + b), axis) + 1
        )
        bce = -tf.reduce_mean(
            m * (weights * a * tf.math.log(b) + (1 - a) * tf.math.log(1 - b))
        )
        return bce + 1 - tf.reduce_mean(d)

    net.compile(optimizer=tf.keras.optimizers.Adam(0.002), loss=loss)
    patch = 160 if task == "disc" else 128

    def augment():
        batch = []
        for _ in range(6):
            idx = rng.integers(len(x))
            r, c = rng.integers(0, size - patch + 1, 2)
            if task == "lesions" and rng.random() < 0.8:
                points = np.argwhere(y[idx, ..., rng.integers(len(labels))] > 0)
                if len(points):
                    r, c = np.clip(
                        points[rng.integers(len(points))]
                        - rng.integers(20, patch - 20, 2),
                        0,
                        size - patch,
                    )
            u = x[idx, r : r + patch, c : c + patch]
            v = y[idx, r : r + patch, c : c + patch]
            if rng.random() < 0.5:
                u, v = u[:, ::-1], v[:, ::-1]
            if rng.random() < 0.5:
                u, v = u[::-1], v[::-1]
            if task != "disc" and rng.random() < 0.5:
                u, v = u.transpose(1, 0, 2), v.transpose(1, 0, 2)
            batch.append(
                (np.clip(u.astype("float32") * rng.uniform(0.92, 1.08), 0, 255), v)
            )
        return tuple(np.stack(a).astype("float32") for a in zip(*batch))

    def predict(x):
        return np.concatenate([net(u[None], training=False).numpy() for u in x])

    def score(y, p, t):
        a = y > 0
        b = (p >= np.array(t)) & (y >= 0)
        common = (a & b).sum((0, 1, 2))
        denom = a.sum((0, 1, 2)) + b.sum((0, 1, 2))
        return 2 * common / np.maximum(denom, 1), common / np.maximum(denom - common, 1)

    def tune(p):
        thresholds = np.array(
            [
                0.05,
                0.10,
                0.15,
                0.20,
                0.25,
                0.30,
                0.35,
                0.40,
                0.45,
                0.50,
                0.55,
                0.60,
                0.65,
                0.70,
                0.75,
                0.80,
                0.85,
                0.90,
            ]
        )
        scores = np.stack([score(vy, p, t)[0] for t in thresholds])
        return float(scores.max(0).mean()), thresholds[scores.argmax(0)]

    best = -1.0
    log = []
    for e in range(epochs):
        if e == int(epochs * 0.7):
            net.optimizer.learning_rate.assign(0.00055)
        net.reset_metrics()
        for _ in range({"disc": 8, "vessels": 15, "lesions": 32}[task]):
            last = net.train_on_batch(*augment())
        val, thresholds = tune(predict(vx))
        log.append(dict(epoch=e + 1, loss=float(last), validation_macro_dice=val))
        if val > best:
            best, t, best_epoch, parameters = val, thresholds, e + 1, net.get_weights()
        print(task, e + 1, round(float(last), 4), round(val, 4), flush=True)
    net.set_weights(parameters)
    tx, ty = arrays(splits["test"])
    d, i = score(ty, predict(tx), t)
    metrics = {
        k: dict(
            dice=float(d[j]),
            iou=float(i[j]),
            threshold=float(t[j]),
            annotated_test_images=int((ty[..., j] >= 0).any((1, 2)).sum()),
        )
        for j, k in enumerate(labels)
    }
    print(metrics, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    saved = tf.keras.Model(inputs, z)
    saved.save(out / "network.keras")
    card = dict(
        dataset=dataset,
        channels=labels,
        size=size,
        input="rgb255",
        sha256=digest(out / "network.keras"),
        seed=seed,
        split=names,
        best_epoch=best_epoch,
        validation_macro_dice=best,
        test=metrics,
        history=log,
        validated=False,
    )
    (out / "metrics.json").write_text(json.dumps(card, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=list(SCHEMA))
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--epochs", type=int, default=20)
    a = p.parse_args()
    train(a.data, a.out, a.task, a.epochs)
