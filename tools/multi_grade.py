"""Select a head ensemble on validation data, then evaluate the frozen candidates."""

from pathlib import Path
import argparse, json
import numpy as np
import tensorflow as tf
from scipy.special import softmax
from sklearn.metrics import log_loss
from utils.model_pipeline import calibrate_predictions, save_model, load_model
from utils.studies import MIXED
from utils.validation import evaluate
from tools.grade_data import backbone
from config import DR_CLASSES

SOURCES = ["retina", "idrid", "aptos"]


def read(root, source, part):
    p = root / f"{source}_{part}"
    with np.load(p.with_suffix(".npz")) as d:
        return d["features"], np.load(str(p) + "_flip.npy"), d["y"]


def predict(features, weights):
    w, b, v, c = weights
    return np.maximum(features @ w + b, 0) @ v + c


def stack(heads):
    w, b, v, c = zip(*heads)
    return [np.hstack(w), np.hstack(b), np.vstack(v) / len(heads), np.mean(c, axis=0)]


def summarize(heads, vals):
    w = stack(heads)
    acc, loss = [], []
    for x, r, y in vals:
        z = (predict(x, w) + predict(r, w)) * 0.5
        acc.append(float(np.mean(z.argmax(1) == y)))
        loss.append(log_loss(y, softmax(z, axis=1)))
    return dict(
        accuracy=acc, avg_accuracy=float(np.mean(acc)), loss=float(np.mean(loss))
    )


def train(cache, out):
    out.mkdir(exist_ok=False, parents=True)
    L = tf.keras.layers
    trains = [read(cache, s, "train") for s in SOURCES]
    vals = [read(cache, s, "val") for s in SOURCES]
    x = np.concatenate([v for a, b, y in trains for v in (a, b)])
    y = np.concatenate([t for a, b, t in trains for _ in range(2)])
    source = np.concatenate(
        [np.full(len(t) * 2, i) for i, (_, _, t) in enumerate(trains)]
    )
    bets = []
    for i, (drop, weight) in enumerate(
        [(0.25, 1.0), (0.4, 2.0), (0.25, 3.0), (0.4, 1.0)]
    ):
        tf.keras.utils.set_random_seed(717 + i)
        rng = np.random.default_rng(717 + i)
        model = tf.keras.Sequential(
            [
                L.Input((1280,)),
                L.Dropout(drop),
                L.Dense(160, activation="relu"),
                L.Dropout(0.35),
                L.Dense(5),
            ]
        )
        model.compile(
            optimizer=tf.keras.optimizers.AdamW(0.0015, weight_decay=0.01),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        )
        sw = np.where(source == 1, weight, 1.0).astype("float32")
        for epoch in range(1, 19):
            if epoch == 12:
                model.optimizer.learning_rate.assign(0.0005)
            ii = rng.permutation(len(y))
            for j in range(0, len(y), 128):
                idx = ii[j : j + 128]
                model.train_on_batch(x[idx], y[idx], sample_weight=sw[idx])
            if epoch in (4, 8, 12, 18):
                weights = model.get_weights()
                bets.append((i, epoch, weights))
                print(i, epoch, summarize([weights], vals), flush=True)
    candidates = []
    for e in (4, 8, 12, 18):
        for group in [[0, 1, 2, 3], [1, 2], [0, 3]]:
            heads = [w for i, k, w in bets if k == e and i in group]
            score = summarize(heads, vals)
            candidates.append((dict(epoch=e, group=group, **score), heads))
    winner, heads = max(
        candidates, key=lambda pair: pair[0]["avg_accuracy"] - 0.025 * pair[0]["loss"]
    )
    print("Selected", winner, flush=True)
    params = stack(heads)
    val_scores = np.concatenate(
        [
            softmax((predict(a, params) + predict(b, params)) * 0.5, axis=1)
            for a, b, y in vals
        ]
    )
    temp = calibrate_predictions(val_scores, np.concatenate([y for _, _, y in vals]))
    inp = L.Input((224, 224, 3))
    base = backbone()
    base.trainable = False
    h = L.Dense(params[0].shape[1], activation="relu")
    f = L.Dense(5, activation="softmax")
    model = tf.keras.Model(
        inp,
        f(h(L.GlobalAveragePooling2D()(base(inp, training=False)))),
        name="RetinaAI_three_source",
    )
    h.set_weights(params[:2])
    f.set_weights(params[2:])
    meta = dict(
        classes=DR_CLASSES,
        version="Spatial",
        clinical_validation=False,
        sources=SOURCES,
        training_images=len(x) // 2,
        validation_images=len(val_scores),
        calibration_temperature=temp,
        mirror_logit_average=True,
        selected=winner,
        validation=[m for m, _ in candidates],
    )
    save_model(model, out / "grader.keras", meta)
    old = load_model(MIXED)
    for a, b in zip(base.get_weights(), old.layers[1].get_weights()):
        np.testing.assert_array_equal(a, b)
    comparison = {}
    for s in SOURCES:
        comparison[s] = compare(s, cache, out)
    print({s: [r["accuracy"] for r in row.values()] for s, row in comparison.items()})
    (out / "comparison.json").write_text(json.dumps(comparison, indent=2))


def compare(source, cache, out):
    a, b, y = read(cache, source, "test")
    net = load_model(out / "grader.keras")
    params = net.layers[-2].get_weights() + net.layers[-1].get_weights()
    temp = json.loads((out / "grader_metadata.json").read_text())[
        "calibration_temperature"
    ]
    old = load_model(MIXED)
    orig_t = json.loads(MIXED.with_name("grader_metadata.json").read_text())[
        "calibration_temperature"
    ]
    u, v = old.layers[-1].get_weights()
    return {
        "mixed": evaluate(y, softmax((a @ u + v) / orig_t, axis=1)),
        "multi": evaluate(
            y, softmax((predict(a, params) + predict(b, params)) / (2 * temp), axis=1)
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    train(a.cache, a.out)
