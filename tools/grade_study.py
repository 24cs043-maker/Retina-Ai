"""Train a frozen ImageNet feature extractor and a five-class head on RetinaMNIST+."""

import argparse, json, hashlib
from pathlib import Path
import numpy as np
from config import DR_CLASSES
from utils.validation import evaluate
from utils.model_pipeline import (
    apply_temperature_calibration,
    calibrate_predictions,
    save_model,
)
from utils.imaging import digest


def load(path):
    if hashlib.md5(path.read_bytes()).hexdigest() != "eae7e3b6f3fcbda4ae613ebdcbe35348":
        raise ValueError("Use the official 224 pixel RetinaMNIST+ release.")
    data = np.load(path, allow_pickle=False)
    sets = {}
    fingerprints = set()
    for part in ("train", "val", "test"):
        x = data[part + "_images"]
        y = data[part + "_labels"].ravel()
        hashes = {hashlib.sha256(a.tobytes()).digest() for a in x}
        if hashes & fingerprints:
            raise ValueError("Cross-split image overlap.")
        fingerprints.update(hashes)
        print(part, x.shape, len(hashes), np.bincount(y), flush=True)
        sets[part] = (x, y)
    return sets


def extract(base, x):
    import tensorflow as tf

    @tf.function(reduce_retracing=True)
    def f(a):
        return tf.reduce_mean(base(tf.cast(a, tf.float32), training=False), axis=(1, 2))

    return np.concatenate([f(x[i : i + 24]).numpy() for i in range(0, len(x), 24)])


def run():
    import tensorflow as tf

    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    sets = load(a.data)
    a.cache.mkdir(exist_ok=True, parents=True)
    tf.keras.utils.set_random_seed(42)
    net = tf.keras.applications.EfficientNetB0(
        input_shape=(224, 224, 3), weights="imagenet", include_top=False
    )
    net.trainable = False
    feats = {}
    for part in ["train", "flip", "val", "test"]:
        x = sets["train"][0][:, :, ::-1, :].copy() if part == "flip" else sets[part][0]
        f = a.cache / ("retina224_imagenet_b0_" + part + ".npy")
        if not f.exists():
            np.save(f, extract(net, x))
        feats[part] = np.load(f, allow_pickle=False)
        print(part, feats[part].shape, flush=True)
    fit(sets, feats, net, a.out, a.data)


def fit(sets, feats, net, out, path):
    import tensorflow as tf
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    x = np.vstack((feats["train"], feats["flip"])).astype("float64")
    y = np.tile(sets["train"][1], 2)
    val = sets["val"][1]
    # Fit multinomial heads using only the training images. Select via validation NLL.
    trials = []
    for c in (0.003, 0.01, 0.03, 0.10, 0.30, 1.0):
        head = LogisticRegression(C=c, max_iter=1000, solver="lbfgs", tol=1e-6).fit(
            x, y
        )
        scores = head.predict_proba(feats["val"])
        loss = float(log_loss(val, scores))
        trials.append((loss, c, head))
        print("C", c, "validation loss", loss, flush=True)
    loss, c, head = min(trials, key=lambda t: t[0])
    temp = calibrate_predictions(head.predict_proba(feats["val"]), val)
    inp = tf.keras.Input((224, 224, 3))
    z = tf.keras.layers.GlobalAveragePooling2D()(net(inp, training=False))
    final = tf.keras.layers.Dense(5, activation="softmax", name="grade")
    model = tf.keras.Model(inp, final(z), name="RetinaAI_RetinaMNIST_Research")
    final.set_weights(
        [head.coef_.T.astype("float32"), head.intercept_.astype("float32")]
    )
    raw = head.predict_proba(feats["test"])
    calibrated = np.array([apply_temperature_calibration(r, temp) for r in raw])
    truth = sets["test"][1]
    np.testing.assert_allclose(
        model(sets["test"][0][:4], training=False).numpy(), raw[:4], atol=0.0001
    )
    out.mkdir(parents=True, exist_ok=False)
    metadata = dict(
        version="Baseline-retinamnist",
        classes=DR_CLASSES,
        dataset="RetinaMNIST+ 224",
        training_images=1080,
        validation_images=120,
        test_images=400,
        calibration_temperature=temp,
        backbone="ImageNet EfficientNetB0, frozen",
        augmentation="horizontal reflection, training only",
        selected_C=c,
        validation_trials=[dict(C=v, log_loss=l) for l, v, _ in trials],
        source_sha256=digest(path),
        clinical_validation=False,
        patient_independence="not verified, no patient identifiers in NPZ",
    )
    save_model(model, out / "grader.keras", metadata)
    results = {"raw": evaluate(truth, raw), "scaled": evaluate(truth, calibrated)}
    (out / "evaluation.json").write_text(json.dumps(results, indent=2))
    print(results, flush=True)


if __name__ == "__main__":
    run()
