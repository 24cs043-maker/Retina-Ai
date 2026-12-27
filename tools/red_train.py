"""Small red lesion research, validation-selected on the original IDRiD grid."""

from pathlib import Path
import argparse, json, time
import cv2, numpy as np
from utils.red_lesions import CHANNELS, project, infer
from utils.imaging import digest

cv2.setNumThreads(1)


def build():
    import tensorflow as tf

    L = tf.keras.layers
    inp = L.Input((None, None, 3))
    z = L.Rescaling(1 / 36.0, offset=-128 / 36.0)(inp)

    def block(z, n):
        for i in range(2):
            z = L.Conv2D(
                n, 3, padding="same", use_bias=False, kernel_initializer="he_normal"
            )(z)
            z = L.BatchNormalization(momentum=0.94)(z)
            z = L.Activation("relu")(z)
        return z

    skips = []
    for n in (8, 16, 24):
        z = block(z, n)
        skips.append(z)
        z = L.MaxPool2D()(z)
    z = block(z, 40)
    for n, skip in zip((24, 16, 8), skips[::-1]):
        z = block(L.Concatenate()([L.UpSampling2D()(z), skip]), n)
    out = L.Conv2D(
        2,
        1,
        activation="sigmoid",
        bias_initializer=tf.keras.initializers.Constant(-3.0),
    )(z)
    return tf.keras.Model(inp, out, name="red_detail")


def sample_set(root, names):
    data = []
    for name in names:
        with np.load(root / (name + ".npz")) as d:
            x, y = d["x"], d["y"]
        points = []
        for i in range(2):
            _, _, _, centres = cv2.connectedComponentsWithStats(y[:, :, i])
            points.append(centres[1:, ::-1].astype(int))
        data.append((x, y, points))
    return data


def batch(data, rng):
    xs, ys = [], []
    for _ in range(8):
        x, y, points = data[rng.integers(len(data))]
        z = rng.random()
        pts = points[int(z > 0.54)]
        size = 96
        limits = np.array(x.shape[:2]) - size
        if z < 0.82 and len(pts):
            r, c = np.clip(
                pts[rng.integers(len(pts))] - rng.integers(16, size - 16, 2), 0, limits
            )
        else:
            r, c = rng.integers(0, limits + 1)
        tile = np.concatenate(
            [x[r : r + size, c : c + size], y[r : r + size, c : c + size]], -1
        )
        tile = np.rot90(tile, rng.integers(4))
        if rng.random() < 0.5:
            tile = tile[:, ::-1]
        xs.append(
            (tile[:, :, :3].astype("float32") - 128) * rng.uniform(0.8, 1.2) + 128
        )
        ys.append(tile[:, :, 3:])
    return np.stack(xs), np.stack(ys).astype("float32")


def metrics(net, root, names, cutoffs=None):
    hist = np.zeros((2, 2, 101), dtype="int64")
    for name in names:
        with np.load(root / (name + ".npz")) as d:
            raw = project(infer(net, d["x"]))
            truth = d["common"]
        for i in range(2):
            q = np.floor(raw[:, :, i] * 100).clip(0, 100).astype(int)
            hist[i, 0] += np.bincount(q[truth[:, :, i] == 0], minlength=101)
            hist[i, 1] += np.bincount(q[truth[:, :, i] == 1], minlength=101)
    res = {}
    for i, key in enumerate(CHANNELS):
        fp, tp = np.cumsum(hist[i, :, ::-1], axis=1)[:, ::-1]
        pos = int(tp[0])
        dice = 2 * tp / (pos + tp + fp)
        ix = (
            int(np.argmax(dice[1:]) + 1)
            if cutoffs is None
            else round(cutoffs[key]["threshold"] * 100)
        )
        res[key] = dict(
            threshold=ix / 100,
            dice=float(dice[ix]),
            precision=float(tp[ix] / max(1, tp[ix] + fp[ix])),
            recall=float(tp[ix] / pos),
            tp=int(tp[ix]),
            fp=int(fp[ix]),
            fn=int(pos - tp[ix]),
        )
    return res


def train(root, out, steps):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(123)
    rng = np.random.default_rng(123)
    split = json.loads((root / "split.json").read_text())
    data = sample_set(root, split["train"])
    out.mkdir(exist_ok=False, parents=True)

    def loss(y, p):
        axes = (0, 1, 2)
        p = tf.clip_by_value(p, 1e-6, 1 - 1e-6)
        dice = (2 * tf.reduce_sum(p * y, axes) + 1) / (tf.reduce_sum(p + y, axes) + 1)
        return (
            1
            - tf.reduce_mean(dice)
            - tf.reduce_mean(5 * y * tf.math.log(p) + (1 - y) * tf.math.log(1 - p))
        )

    net = build()
    predictor = tf.keras.Model(net.input, net.output)
    net.compile(optimizer=tf.keras.optimizers.Adam(0.002), loss=loss)
    best = -1
    history = []
    start = time.time()
    for step in range(1, steps + 1):
        if step == int(steps * 0.7):
            net.optimizer.learning_rate.assign(0.0005)
        val = net.train_on_batch(*batch(data, rng))
        if step % 100 == 0:
            print(step, float(val), int(time.time() - start), flush=True)
        if step % 300 == 0 or step == steps:
            scores = metrics(net, root, split["val"])
            print("validation", scores, flush=True)
            history.append(dict(step=step, val=scores))
            mean = np.mean([r["dice"] for r in scores.values()])
            if mean > best:
                best = mean
                best_val = scores
                epoch = step
                predictor.save(out / "network.keras")
            (out / "progress.json").write_text(json.dumps(history))
    net = tf.keras.models.load_model(out / "network.keras", compile=False)
    test = metrics(net, root, split["test"], best_val)
    card = dict(
        channels=CHANNELS,
        sha256=digest(out / "network.keras"),
        split=split,
        steps=steps,
        selected=epoch,
        history=history,
        test=test,
        clinical_validation=False,
    )
    (out / "metrics.json").write_text(json.dumps(card, indent=2))
    (out / "progress.json").unlink()
    print(test)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--steps", type=int, default=2100)
    a = p.parse_args()
    train(a.cache, a.out, a.steps)
