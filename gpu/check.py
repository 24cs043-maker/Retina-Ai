"""Compare the selected model on existing Spatial reference sets after selection."""

from pathlib import Path
import json
import numpy as np
import tensorflow as tf
from scipy.special import softmax
from tools.grade_data import old_idrid, aptos, load
from utils.validation import evaluate


def check(root, model_dir):
    model = tf.keras.models.load_model(model_dir / "grader.keras", compile=False)
    t = json.loads((model_dir / "grader_metadata.json").read_text())[
        "calibration_temperature"
    ]

    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32)])
    def call(a):
        return tf.math.log(tf.maximum(model(a, training=False), 1e-15))

    results = {}
    for source, fn in [
        ("retina", lambda path: load(path / "retina224.npz")),
        ("idrid", old_idrid),
        ("aptos", aptos),
    ]:
        x, y = fn(root)["test"]
        scores = []
        for i in range(0, len(x), 24):
            a = tf.cast(x[i : i + 24], tf.float32)
            scores.append(((call(a) + call(tf.reverse(a, [2]))) * 0.5).numpy())
        results[source] = evaluate(y, softmax(np.concatenate(scores) / t, axis=1))
        print(source, results[source]["accuracy"], flush=True)
    (model_dir / "reference_sets.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    import sys

    check(Path(sys.argv[1]), Path(sys.argv[2]))
