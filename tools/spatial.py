"""Additional validation experiment on intermediate spatial representations."""

from pathlib import Path
import argparse, json
import numpy as np
import tensorflow as tf
from tools.grade_data import backbone, aptos, old_idrid, load
from utils.model_pipeline import save_model, calibrate_predictions
from utils.validation import evaluate
from config import DR_CLASSES
from scipy.special import softmax
from sklearn.metrics import log_loss
from tools.multi_grade import SOURCES

L = tf.keras.layers


def construct():
    b = backbone()
    b = tf.keras.Model(
        b.input, b.get_layer("block6d_add").output, name="spatial_encoder"
    )
    b.trainable = False
    return b


def prepare(root, cache):
    cache.mkdir(exist_ok=True, parents=True)
    b = construct()

    @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
    def extract(x):
        return b(x, training=False)

    for s, loader in zip(
        SOURCES, [lambda p: load(p / "retina224.npz"), old_idrid, aptos]
    ):
        data = loader(root)
        for part, (x, y) in data.items():
            p = cache / f"{s}_{part}.npz"
            if p.exists():
                continue
            print("Extracting", s, part, len(y), flush=True)
            f = []
            for i in range(0, len(y), 24):
                a = tf.cast(x[i : i + 24], tf.float32)
                f.append(
                    np.stack(
                        np.split(
                            extract(tf.concat([a, tf.reverse(a, [2])], 0)).numpy(), 2
                        )
                    )
                )
            np.savez(p, features=np.concatenate(f, axis=1), y=y)
        del data


def head():
    inp = L.Input((7, 7, 192))
    z = L.BatchNormalization()(inp)
    z = L.SpatialDropout2D(0.22)(z)
    z = L.Conv2D(128, 1, use_bias=False)(z)
    z = L.BatchNormalization()(z)
    z = L.Activation("relu")(z)
    z = L.Conv2D(80, 3, padding="same", use_bias=False)(z)
    z = L.BatchNormalization()(z)
    z = L.Activation("relu")(z)
    z = L.GlobalAveragePooling2D()(z)
    z = L.Dropout(0.35)(z)
    z = L.Dense(5, activation="softmax")(z)
    return tf.keras.Model(inp, z)


def scores(model, x):
    return np.mean(
        [
            np.log(
                np.maximum(
                    1e-15,
                    np.concatenate(
                        [
                            model(v[i : i + 64], training=False).numpy()
                            for i in range(0, len(v), 64)
                        ]
                    ),
                )
            )
            for v in x
        ],
        0,
    )


def train(cache, out):
    tf.keras.utils.set_random_seed(1903)
    out.mkdir(exist_ok=False, parents=True)

    def get(s, part):
        with np.load(cache / f"{s}_{part}.npz") as j:
            return j["features"], j["y"]

    training = [get(s, "train") for s in SOURCES]
    x = np.concatenate([a for a, b in training], 1)
    y = np.concatenate([b for a, b in training])
    del training
    val = [get(s, "val") for s in SOURCES]
    model = head()
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(0.002),
        loss="sparse_categorical_crossentropy",
    )
    rng = np.random.default_rng(1903)
    best = -1e9
    history = []
    for epoch in range(1, 25):
        if epoch in [13, 19]:
            model.optimizer.learning_rate.assign(
                float(model.optimizer.learning_rate.numpy()) * 0.3
            )
        order = rng.permutation(len(y))
        for i in range(0, len(y), 64):
            idx = order[i : i + 64]
            z = x[rng.integers(0, 2, len(idx)), idx]
            model.train_on_batch(z, y[idx])
        if epoch % 2:
            continue
        logits = [scores(model, v) for v, t in val]
        acc = [float(np.mean(m.argmax(1) == t)) for m, (v, t) in zip(logits, val)]
        loss = float(
            np.mean([log_loss(t, softmax(m, axis=1)) for m, (v, t) in zip(logits, val)])
        )
        score = np.mean(acc) - 0.025 * loss
        history.append(
            dict(epoch=epoch, accuracy=acc, loss=loss, selection=float(score))
        )
        print(history[-1], flush=True)
        if score > best:
            best = score
            weights = model.get_weights()
            selected = history[-1]
            temp = calibrate_predictions(
                softmax(np.concatenate(logits), axis=1),
                np.concatenate([t for v, t in val]),
            )
    model.set_weights(weights)
    inp = L.Input((224, 224, 3))
    z = construct()(inp, training=False)
    for layer in model.layers[1:]:
        z = layer(z, training=False)
    merged = tf.keras.Model(inp, z, name="spatial_grader")
    meta = dict(
        classes=DR_CLASSES,
        version="Spatial-spatial",
        training_images=len(y),
        validation_images=sum(len(t) for _, t in val),
        sources=SOURCES,
        mirror_logit_average=True,
        calibration_temperature=temp,
        clinical_validation=False,
        selected=selected,
        history=history,
    )
    save_model(merged, out / "grader.keras", meta)
    tests = {}
    for s in SOURCES:
        a, b = get(s, "test")
        tests[s] = evaluate(b, softmax(scores(model, a) / temp, axis=1))
    (out / "comparison.json").write_text(json.dumps(tests, indent=2))
    print({k: r["accuracy"] for k, r in tests.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["data", "cache", "out"]:
        p.add_argument(k, type=Path)
    a = p.parse_args()
    prepare(a.data, a.cache)
    train(a.cache, a.out)
