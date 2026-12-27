"""Shared inference graph for a portable, two-view transfer classifier."""

from functools import lru_cache
from utils.fusion import ROOT, Trio
from config import PROJECT_DIR

DIR = ROOT / "v31"
WEB = PROJECT_DIR / "docs"


@lru_cache(maxsize=1)
def encoder():
    import tensorflow as tf

    trio = Trio()
    models = trio.models
    enc = [m.layers[1] for m in models]
    trunk = tf.keras.Model(enc[0].input, enc[0].get_layer("block6c_add").output)
    tails = [tf.keras.Model(e.get_layer("block6c_add").output, e.output) for e in enc]
    heads = [tf.keras.Sequential(m.layers[2:-1]) for m in models]

    @tf.function(
        input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32, name="pixels")]
    )
    def compute(pixels):
        a = trunk(tf.concat([pixels, tf.reverse(pixels, [2])], 0), training=False)
        parts = []
        vectors = []
        extra = []
        for t, h, m, temp in zip(tails, heads, models, trio.temperature):
            z = t(a, training=False)
            v = h(z, training=False)
            parts.append(tf.math.log(tf.maximum(m.layers[-1](v), 1.0e-15)) / temp)
            vectors.append(v)
        extra = [
            tf.reduce_mean(z, [1, 2]),
            tf.reduce_max(z, [1, 2]),
            tf.reduce_mean(a, [1, 2]),
            tf.reduce_max(a, [1, 2]),
        ]
        u, v = tf.split(tf.concat([*parts, *vectors, *extra], 1), 2, axis=0)
        return (u + v) * 0.5

    return compute
