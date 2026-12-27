"""Extract two-view evidence from three frozen 224-pixel graders."""

import json, hashlib
import numpy as np
from config import DR_CLASSES, MODEL_DIR
from scipy.special import softmax

ROOT = MODEL_DIR / "studies"
NAMES = ("spatial", "pilot", "multi")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def identities():
    return {k: sha(ROOT / k / "grader.keras") for k in NAMES}


class Trio:
    def __init__(self):
        import tensorflow as tf

        self.models = []
        self.hashes = identities()
        self.temperature = []
        for name in NAMES:
            folder = ROOT / name
            meta = json.loads((folder / "grader_metadata.json").read_text())
            if (
                meta["sha256"] != self.hashes[name]
                or meta["classes"] != DR_CLASSES
                or not meta.get("mirror_logit_average")
            ):
                raise ValueError("Unexpected model file or class order")
            self.temperature.append(meta["calibration_temperature"])
            self.models.append(
                tf.keras.models.load_model(folder / "grader.keras", compile=False)
            )
        enc = [m.layers[1] for m in self.models]
        trunk = tf.keras.Model(enc[0].input, enc[0].get_layer("block6c_add").output)
        tails = [
            tf.keras.Model(e.get_layer("block6c_add").output, e.output) for e in enc
        ]
        heads = [tf.keras.Sequential(m.layers[2:-1]) for m in self.models]

        @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
        def forward(x):
            f = trunk(tf.concat([x, tf.reverse(x, [2])], 0), training=False)
            outputs = []
            for t, h, m in zip(tails, heads, self.models):
                z = t(f, training=False)
                v = h(z, training=False)
                outputs.append((m.layers[-1](v), v))
            return outputs

        self.forward = forward
        probe = tf.random.stateless_uniform(
            (2, 224, 224, 3), seed=(12, 55), maxval=255.0
        )
        for (p, v), m in zip(forward(probe), self.models):
            np.testing.assert_allclose(p[:2], m(probe, training=False), atol=3e-5)

    def extract(self, x):
        parts = []
        activations = []
        for (p, v), t in zip(
            self.forward(np.asarray(x, dtype="float32")), self.temperature
        ):
            parts.append(
                np.mean(np.split(np.log(np.maximum(1e-15, p.numpy())), 2), axis=0) / t
            )
            activations.append(np.mean(np.split(v.numpy(), 2), axis=0))
        return np.concatenate([*parts, *activations], axis=1)


FOLDER = ROOT / "fusion"
FUSION = FOLDER / "combiner.json"


def design(x, mode):
    if x.ndim != 2 or x.shape[1] != 495 or not np.isfinite(x).all():
        raise ValueError("Invalid feature vector")
    z = x[:, :15].astype("float64").reshape(-1, 3, 5)
    centered = (z - z.mean(2, keepdims=True)).reshape(len(x), 15)
    simple = np.column_stack([centered, softmax(z, axis=2).reshape(len(x), 15)])
    if mode == "outputs":
        return simple
    if mode == "features":
        return np.column_stack([simple, x[:, 15:]])
    raise ValueError("Invalid combiner type")


def predict_batch(x, params):
    features = design(x, params["mode"])
    w = np.asarray(params["coef"])
    b = np.asarray(params["bias"])
    t = params["temperature"]
    if w.shape != (5, features.shape[1]) or b.shape != (5,) or not 0 < t < 100:
        raise ValueError("Invalid fusion parameters")
    p = softmax((features @ w.T + b) / t, axis=1)
    if not np.isfinite(p).all():
        raise ValueError("Non-finite model output")
    return p


from functools import lru_cache
from utils.model_pipeline import check_prediction_reliability


def checked_params(path, version):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != version:
        raise ValueError("Changed combination parameters")
    d = json.loads(raw)
    if (
        d["models"] != identities()
        or d["classes"] != DR_CLASSES
        or d.get("clinical_validation") is not False
    ):
        raise ValueError("Combined grader requires the matching research models")
    return d


@lru_cache(maxsize=1)
def cached_engine(version):
    engine = Trio()
    if engine.hashes != dict(version):
        raise ValueError("Model changed during loading")
    return engine


def predict_image(img, version):
    import tensorflow as tf
    from utils.gradcam import _image_batch

    d = checked_params(FUSION, version)
    engine = cached_engine(tuple(sorted(d["models"].items())))
    batch = tf.floor(_image_batch(img, (None, 224, 224, 3), tf))
    x = engine.extract(batch.numpy())
    scores = predict_batch(x, d)[0]
    idx = int(scores.argmax())
    members = softmax(x[0, :15].reshape(3, 5), axis=1)
    votes = members.argmax(1)
    details = [
        dict(grader=name, grade=DR_CLASSES[i], confidence=float(row[i]))
        for name, i, row in zip(
            ["2.2 Spatial", "2.3 DDR pilot", "2.2 Three-source"], votes, members
        )
    ]
    mismatch = bool(
        np.ptp(np.append(votes, idx)) >= 2 or np.any((votes >= 2) != (idx >= 2))
    )
    check = check_prediction_reliability(scores)
    if mismatch:
        check["reliable"] = False
    result = dict(
        predicted_index=idx,
        predicted_grade=DR_CLASSES[idx],
        probabilities=scores,
        confidence=float(scores[idx]),
        reliability=check,
    )
    return result, details, mismatch, d, engine, batch


def explain(engine, params, batch, idx, view, integrated=False):
    """Grad-CAM on the actual combined class logit across both image orientations."""
    import tensorflow as tf
    from utils.imaging import jpeg, overlay, unpad

    def run(images):
        pair = tf.concat([images, tf.reverse(images, [2])], axis=0)
        maps = []
        logits = []
        embeds = []
        for net, t in zip(engine.models, engine.temperature):
            v = pair
            for layer in net.layers[1:-1]:
                if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
                    maps.append(v)
                v = layer(v, training=False)
            embeds.append(tf.reduce_mean(v, 0))
            probs = net.layers[-1](v, training=False)
            logits.append(tf.reduce_mean(tf.math.log(tf.maximum(probs, 1e-15)), 0) / t)
        z = tf.stack(logits)
        features = [
            tf.reshape(z - tf.reduce_mean(z, 1, keepdims=True), [-1]),
            tf.reshape(tf.nn.softmax(z), [-1]),
        ]
        if params["mode"] == "features":
            features += embeds
        f = tf.concat(features, axis=0)
        return (
            tf.linalg.matvec(tf.constant(params["coef"], tf.float32), f)
            + tf.constant(params["bias"], tf.float32)
        ) / params["temperature"], maps

    with tf.GradientTape() as tape:
        tape.watch(batch)
        z, maps = run(batch)
        score = z[idx]
    grads = tape.gradient(score, maps)
    raw = tf.add_n(
        [
            tf.reduce_sum(tf.reduce_mean(grad, (1, 2), keepdims=True) * m, axis=3)
            for grad, m in zip(grads, maps)
        ]
    )
    cam = tf.nn.relu(raw[0] + tf.reverse(raw[1], [1])).numpy()
    layers = {}

    def add(name, heat):
        if np.isfinite(heat).all() and heat.max() > 0:
            layers[name] = jpeg(
                overlay(view, unpad(heat / heat.max(), view, 224), (255, 189, 30))
            )

    add("Grad-CAM", cam)
    if integrated:
        total = tf.zeros_like(batch)
        for i in range(17):
            a = batch * (i / 16)
            with tf.GradientTape() as tape:
                tape.watch(a)
                p = tf.nn.softmax(run(a)[0])[idx]
            total += tape.gradient(p, a) * (0.5 if i in (0, 16) else 1.0)
        add(
            "Integrated gradients",
            tf.reduce_sum(tf.abs(total * batch / 16), axis=-1)[0].numpy(),
        )
    return layers
