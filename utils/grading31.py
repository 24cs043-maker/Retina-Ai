"""The same Refined scoring equations run in Python and in the exported browser graph."""

import json
import numpy as np
from scipy.special import softmax
from utils.encoder31 import DIR, encoder
from utils.fusion import sha, identities
from config import DR_CLASSES

MANIFEST = DIR / "grading.json"
OPTIONS31 = {"focus31": "Consensus", "mild31": "Mild review"}


def heads(f, d):
    v = np.clip((f - d["mean"]) / d["std"], -5, 5)
    values = [softmax(f[:, j : j + 5], axis=1) for j in range(0, 15, 5)]
    for j in range(len(d["width"])):
        a = v[:, : int(d["width"][j])]
        values.append(softmax(a @ d["w" + str(j)] + d["b" + str(j)], axis=1))
    return np.stack(values, axis=1)


def score(pool, rule):
    z = np.einsum("bmc,m->bc", pool, rule["mix"])
    return softmax(
        (np.log(np.maximum(z, 1e-9)) + np.log(rule["adjust"])) / rule["temp"], axis=1
    )


def load(version):
    if sha(MANIFEST) != version:
        raise ValueError("Refined manifest changed")
    d = json.loads(MANIFEST.read_text())
    path = DIR / "heads.npz"
    if (
        d["models"] != identities()
        or d["head"] != sha(path)
        or d["classes"] != DR_CLASSES
        or d["clinical_validation"] is not False
    ):
        raise ValueError("Invalid Refined model or weights")
    with np.load(path, allow_pickle=False) as z:
        return d, dict(z)


def batch(rgb, d, w):
    f = encoder()(np.asarray(rgb, dtype="float32")).numpy()
    pool = heads(f, w)
    return pool, {k: score(pool, r) for k, r in d["rules"].items()}


def predict_image(im, version, mode):
    import tensorflow as tf
    from utils.gradcam import _image_batch
    from utils.model_pipeline import check_prediction_reliability
    from utils.blend31 import OPTIONS, predict

    rgb = tf.floor(_image_batch(im, (None, 224, 224, 3), tf)).numpy().astype("uint8")
    if mode in OPTIONS:
        pred, pool, rule = predict(rgb, version, mode)
        p = pred[0]
        d = dict(
            names=[
                "Ensemble",
                "Ensemble Mild review",
                "Balanced",
                "Balanced mild review",
                "Consensus",
                "Mild review",
                "Ordinal Hierarchical",
            ],
            rules={mode: rule},
        )
    else:
        d, w = load(version)
        pool, pair = batch(rgb, d, w)
        p = pair[mode][0]
    if p.shape != (5,) or not np.isfinite(p).all() or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid scores")
    idx = int(p.argmax())
    reliability = check_prediction_reliability(p)
    reliability["reliable"] = False
    members = []
    votes = [idx]
    for name, q, mix in zip(d["names"], pool[0], d["rules"][mode]["mix"]):
        if mix < 0.01:
            continue
        j = int(q.argmax())
        votes.append(j)
        members.append(
            dict(grader=name, grade=DR_CLASSES[j], confidence=float(q.max()))
        )
    disagree = bool(np.ptp(votes) >= 2 or any((j >= 2) != (idx >= 2) for j in votes))
    return (
        dict(
            predicted_index=idx,
            predicted_grade=DR_CLASSES[idx],
            probabilities=p,
            confidence=float(p[idx]),
            reliability=reliability,
        ),
        members,
        disagree,
        d["rules"][mode],
    )
