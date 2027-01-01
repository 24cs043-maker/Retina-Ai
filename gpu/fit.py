"""Fine-tuning with separate calibration and held-out reporting. CPU pilot skips the new test folds."""

import json, hashlib
import tensorflow as tf, numpy as np
from scipy.special import softmax
from sklearn.metrics import log_loss
from utils.validation import evaluate


def read_model(base, deep):
    net = tf.keras.models.load_model(base, compile=False)
    encoder = net.get_layer("spatial_encoder")
    encoder.trainable = True
    for layer in encoder.layers:
        layer.trainable = layer.name.startswith(
            ("block6", "block5") if deep else "block6d"
        ) and not isinstance(layer, tf.keras.layers.BatchNormalization)
    for layer in net.layers[2:]:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
    changed = encoder.get_layer("block6d_project_conv")
    assert changed.trainable and len(encoder.trainable_weights) > 0
    return net, changed


def metrics(y, z, t=1):
    p = softmax(z / t, axis=1)
    result = evaluate(y, p)
    result["loss"] = float(log_loss(y, p, labels=range(5)))
    return result


def run(data, base, out, pilot=False, epochs=8, batch=32):
    gpu = tf.config.list_physical_devices("GPU")
    if not gpu and not pilot:
        raise RuntimeError("No GPU. Select a Colab GPU runtime before the full run.")
    tf.keras.utils.set_random_seed(107)
    rng = np.random.default_rng(107)
    out.mkdir(exist_ok=True, parents=True)
    x = np.load(data / "photos.npy", mmap_mode="r")
    with np.load(data / "splits.npz") as records:
        y, meta = records["y"], records["meta"]
    sources = sorted(set(meta[:, 0]))

    def group(which, source=None):
        return np.flatnonzero(
            (meta[:, 1] == which) & ((meta[:, 0] == source) if source else True)
        )

    train = group("train")
    val = group("val")
    print("Devices", gpu, "training", len(train), "validation", len(val), flush=True)
    net, check = read_model(base, not pilot)
    weights0 = check.get_weights()[0].copy()

    @tf.function(reduce_retracing=True)
    def forward(a):
        return tf.math.log(tf.maximum(net(a, training=False), 1e-15))

    def logits(ix):
        result = []
        for i in range(0, len(ix), batch):
            a = tf.cast(x[ix[i : i + batch]], tf.float32)
            result.append(((forward(a) + forward(tf.reverse(a, [2]))) * 0.5).numpy())
        return np.concatenate(result)

    def report(ix, z, temp=1):
        return {
            s: metrics(y[ix][meta[ix, 0] == s], z[meta[ix, 0] == s], temp)
            for s in sources
        }

    def score(summary):
        return float(
            np.mean([m["accuracy"] - 0.025 * m["loss"] for m in summary.values()])
        )

    start = report(val, logits(val))
    print(
        "Original validation",
        [(s, m["accuracy"]) for s, m in start.items()],
        flush=True,
    )
    best = -np.inf
    history = []
    freq = np.bincount(y[train], minlength=5)
    balance = (len(train) / np.maximum(1, 5 * freq)) ** 0.33
    balance /= np.mean(balance[y[train]])
    if not pilot:
        # Moderate the influence of the largest source without dropping any training images.
        scale = {
            s: (len(train) / len(sources) / len(group("train", s))) ** 0.5
            for s in sources
        }
        source_weight = np.array([scale[r] for r in meta[:, 0]])
        source_weight /= source_weight[train].mean()
    else:
        source_weight = np.ones(len(y))
    lr = 0.00012 if pilot else 0.000035
    optimizer = tf.keras.optimizers.AdamW(
        learning_rate=lr, weight_decay=1e-4, global_clipnorm=1.0
    )
    net.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        jit_compile=False,
    )
    for epoch in range(1, epochs + 1):
        net.reset_metrics()
        net.optimizer.learning_rate.assign(
            lr * (0.2 + 0.8 * (0.5 + 0.5 * np.cos(np.pi * (epoch - 1) / epochs)))
        )
        order = rng.permutation(train)
        for i in range(0, len(order), batch):
            idx = order[i : i + batch]
            a = x[idx].astype("float32")
            rev = rng.random(len(idx)) < 0.5
            a[rev] = a[rev, :, ::-1, :]
            a = np.clip(
                a * rng.uniform(0.9, 1.1, (len(a), 1, 1, 1)).astype("float32"), 0, 255
            )
            loss = net.train_on_batch(
                a,
                y[idx],
                sample_weight=(balance[y[idx]] * source_weight[idx]).astype("float32"),
            )
            if not np.isfinite(loss):
                raise ValueError("Invalid loss")
            if i % (batch * 100) == 0:
                print(
                    "epoch", epoch, "step", i // batch, "loss", float(loss), flush=True
                )
        pv = logits(val)
        summary = report(val, pv)
        selection = score(summary)
        change = float(np.linalg.norm(check.get_weights()[0] - weights0))
        if not change > 0:
            raise RuntimeError("Backbone did not update")
        history.append(
            dict(
                epoch=epoch,
                validation=summary,
                criterion=selection,
                block6d_delta=change,
            )
        )
        print(
            "Validation",
            epoch,
            [(s, m["accuracy"]) for s, m in summary.items()],
            "block6d change",
            change,
            flush=True,
        )
        if selection > best:
            best = selection
            chosen = epoch
            best_scores = pv
            net.save_weights(out / "best.weights.h5")
        (out / "history.json").write_text(json.dumps(history, indent=2))
    net.load_weights(out / "best.weights.h5")
    temps = np.geomspace(0.3, 5, 121)
    temp = float(
        min(
            temps,
            key=lambda t: log_loss(
                y[val], softmax(best_scores / t, axis=1), labels=range(5)
            ),
        )
    )
    result = dict(
        pilot=pilot,
        accelerator=str(gpu) if gpu else "CPU",
        epochs=epochs,
        best_epoch=chosen,
        baseline_validation=start,
        improved_validation=bool(best > score(start)),
        calibration_temperature=temp,
        validation=report(val, best_scores, temp),
        counts={
            s: {part: len(group(part, s)) for part in ["train", "val", "test"]}
            for s in sources
        },
    )
    # Save inference-only weights in the exact original Spatial inference architecture.
    original = tf.keras.models.load_model(base, compile=False)
    original.set_weights(net.get_weights())
    path = out / "grader.keras"
    original.save(path)
    restored = tf.keras.models.load_model(path, compile=False)
    a = x[val[:3]].astype("float32")
    np.testing.assert_allclose(
        restored(a, training=False).numpy(), net(a, training=False).numpy(), atol=2e-5
    )
    with path.open("rb") as handle:
        checksum = hashlib.file_digest(handle, "sha256").hexdigest()
    metadata = dict(
        sha256=checksum,
        classes=["No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"],
        calibration_temperature=temp,
        mirror_logit_average=True,
        clinical_validation=False,
        pilot=pilot,
        version="CPU pilot" if pilot else "Colab research",
    )
    (out / "grader_metadata.json").write_text(json.dumps(metadata, indent=2))
    if not pilot:
        test = group("test")
        result["test"] = report(test, logits(test), temp)
        print(
            "Held-out accuracy", {s: r["accuracy"] for s, r in result["test"].items()}
        )
    (out / "report.json").write_text(json.dumps(result, indent=2))
    print("Complete", out, flush=True)
    return result
