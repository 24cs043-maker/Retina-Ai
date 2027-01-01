"""Export matched Refined browser research scores. Requires tf2onnx, onnx and onnxruntime."""

import argparse, json
from pathlib import Path
import tensorflow as tf, numpy as np, tf2onnx, onnxruntime as ort

ort.disable_telemetry_events()
from utils.encoder31 import WEB, encoder
from utils.grading31 import load, MANIFEST, sha
from utils.fundus_detector import FUNDUS_MODEL_DIR
from utils.fusion import ROOT


def export(dest):
    dest.mkdir(parents=True, exist_ok=True)
    d, w = load(sha(MANIFEST))
    extract = encoder()
    gate = tf.keras.models.load_model(
        FUNDUS_MODEL_DIR / "best_fundus_model.keras", compile=False
    )

    @tf.function(
        input_signature=[tf.TensorSpec([1, 224, 224, 3], tf.float32, name="pixels")]
    )
    def compute(x):
        f = extract(x)
        z = tf.clip_by_value((f - w["mean"]) / w["std"], -5, 5)
        outs = [tf.nn.softmax(f[:, j : j + 5]) for j in range(0, 15, 5)]
        for j, n in enumerate(w["width"]):
            outs.append(
                tf.nn.softmax(z[:, : int(n)] @ w["w" + str(j)] + w["b" + str(j)])
            )
        table = tf.stack(outs, axis=1)
        rows = []
        for key in ("focus31", "mild31"):
            r = d["rules"][key]
            p = tf.reduce_sum(table * tf.constant(r["mix"])[None, :, None], axis=1)
            rows.append(
                tf.nn.softmax(
                    (
                        tf.math.log(tf.maximum(p, 1.0e-9))
                        + tf.math.log(tf.constant(r["adjust"]))
                    )
                    / r["temp"]
                )
            )
        return tf.concat(
            [*rows, tf.reshape(gate(x / 255.0, training=False), [1, 1])], 1
        )

    net = tf.keras.models.load_model(ROOT / "detail/network.keras", compile=False)

    @tf.function(
        input_signature=[tf.TensorSpec([1, 320, 320, 3], tf.float32, name="pixels")]
    )
    def detail(x):
        return net(x, training=False)

    result = {}
    for name, func, size in [("grade", compute, 224), ("detail", detail, 320)]:
        path = dest / (name + ".onnx")
        probe = (
            np.random.default_rng(31)
            .integers(0, 256, (1, size, size, 3))
            .astype("float32")
        )
        expected = func(probe).numpy()
        print(name, expected.shape, flush=True)
        tf2onnx.convert.from_function(
            func, input_signature=func.input_signature, opset=17, output_path=str(path)
        )
        # Keras may leave unused normalization captures in the exported signature.
        import onnx

        graph = onnx.load(path)
        for item in list(graph.graph.input):
            if (
                item.name != "pixels"
                and graph.SerializeToString().count(item.name.encode()) == 1
            ):
                graph.graph.input.remove(item)
        onnx.checker.check_model(graph)
        onnx.save(graph, path)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        session = ort.InferenceSession(
            str(path), opts, providers=["CPUExecutionProvider"]
        )
        actual = session.run(None, {"pixels": probe})[0]
        np.testing.assert_allclose(expected, actual, atol=2.0e-4, rtol=0.0001)
        print(name, path.stat().st_size, np.max(abs(actual - expected)), flush=True)
        result[name] = {"sha256": sha(path), "bytes": path.stat().st_size}
    (WEB / "weights" / "manifest.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path, nargs="?", default=WEB.parent / "browser-models")
    export(p.parse_args().dest)
