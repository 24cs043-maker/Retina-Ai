"""Offline Patch graders. Two-view transfer, an ordinal student and targeted early-grade heads."""

import json
from functools import lru_cache
import numpy as np
from scipy.special import softmax, expit
from config import DR_CLASSES
from utils.fusion import sha, cached_engine
from utils.local28 import LOCAL, read_params, predict_all, load_tree
from utils.patch30 import evidence
from utils.regions30 import HERE
from utils.retinal28 import retinal

GRADING = HERE / "grading.json"
OPTIONS30 = {"focus30": "Balanced", "mild30": "Balanced mild review"}


def inputs(f, r, spots):
    x = np.column_stack([f, r, spots])
    if x.shape[1] != 546 or not np.isfinite(x).all():
        raise ValueError("Unexpected feature matrix")
    return x.astype("float32")


def student(x, w):
    v = np.clip((x[:, : len(w["mean"])] - w["mean"]) / w["scale"], -5, 5)
    z = np.maximum(0, v @ w["w0"] + w["b0"]) @ w["w1"] + w["b1"]
    cumulative = np.minimum.accumulate(expit(z[:, 5:]), axis=1)
    ordinal = -np.diff(cumulative, axis=1, prepend=1.0, append=0.0)
    return 0.62 * softmax(z[:, :5], axis=1) + 0.38 * ordinal


@lru_cache(maxsize=6)
def weights(file, version):
    if sha(file) != version:
        raise ValueError("Student weights changed")
    with np.load(file, allow_pickle=False) as d:
        return dict(d)


def outputs(x, legacy, files, include=True):
    suffix = "full" if include else "plain"
    student_file = suffix + ".npz"
    pr = student(x, weights(HERE / student_file, files[student_file]))
    data = x if include else x[:, :-10]

    def branch(task):
        name = suffix + "_" + task + ".txt"
        return load_tree(HERE / name, files[name]).predict(data, num_threads=1)

    base = legacy["local28"]
    return {
        "base": base,
        "early": legacy["early28"],
        "student": pr,
        "boosted": branch("all"),
        "mild": branch("mild"),
        "moderate": branch("moderate"),
    }


def combine(out, rule):
    p = sum(
        float(w) * out[k]
        for w, k in zip(rule["mix"], ["base", "early", "student", "boosted"])
    )
    for i, task in enumerate(["mild", "moderate"], 1):
        # Redistribute only the two classes compared by this specialist.
        g = rule[task]
        mass = p[:, 0] + p[:, i]
        shift = g * (mass * out[task] - p[:, i])
        p[:, 0] -= shift
        p[:, i] += shift
    p *= np.array(
        [
            1.0,
            rule["mild_weight"],
            rule["moderate_weight"],
            rule["advanced"],
            rule["advanced"],
        ]
    )
    return softmax(np.log(np.maximum(p, 1e-10)) / rule.get("temp", 1.0), axis=1)


def checked(version):
    if sha(GRADING) != version:
        raise ValueError("Grade manifest mismatch")
    d = json.loads(GRADING.read_text())
    if (
        d["classes"] != DR_CLASSES
        or d["clinical_validation"] is not False
        or d["teacher"] != sha(LOCAL)
        or set(d["rules"]) != set(OPTIONS30)
    ):
        raise ValueError("Unexpected Patch grading configuration")
    if any(sha(HERE / name) != sig for name, sig in d["files"].items()):
        raise ValueError("Unexpected Patch model file")
    return d


def predict_image(im, version, mode):
    import tensorflow as tf
    from utils.gradcam import _image_batch
    from utils.model_pipeline import check_prediction_reliability

    d = checked(version)
    rule = d["rules"][mode]
    par = read_params(d["teacher"])
    engine = cached_engine(tuple(sorted(par["models"].items())))
    rgb = tf.floor(_image_batch(im, (None, 224, 224, 3), tf)).numpy().astype("uint8")
    f = engine.extract(rgb)
    r = retinal(rgb[0])[None]
    legacy, _ = predict_all(f, r, par)
    spots = (
        evidence(rgb, load_tree(HERE / "spots.txt", d["files"]["spots.txt"]))
        if rule["lesions"]
        else np.zeros((1, 10))
    )
    out = outputs(inputs(f, r, spots), legacy, d["files"], rule["lesions"])
    p = combine(out, rule)[0]
    if p.shape != (5,) or not np.isfinite(p).all() or not np.isclose(p.sum(), 1):
        raise ValueError("Invalid Patch score")
    idx = int(p.argmax())
    flags = check_prediction_reliability(p)
    flags["reliable"] = False
    members = []
    for k, label in [
        ("base", "Ensemble"),
        ("early", "Ensemble Mild review"),
        ("student", "Patch Ordinal student"),
        ("boosted", "Patch Boosted classifier"),
    ]:
        q = out[k][0]
        members.append(
            dict(
                grader=label,
                grade=DR_CLASSES[int(q.argmax())],
                confidence=float(q.max()),
            )
        )
    votes = [
        int(out[k][0].argmax()) for k in ("base", "early", "student", "boosted")
    ] + [idx]
    mismatch = bool(np.ptp(votes) >= 2 or any((a >= 2) != (idx >= 2) for a in votes))
    return (
        dict(
            predicted_index=idx,
            predicted_grade=DR_CLASSES[idx],
            probabilities=p,
            confidence=float(p[idx]),
            reliability=flags,
            mode_grades={
                k: DR_CLASSES[int(legacy[k][0].argmax())]
                for k in ["local28", "early28"]
            },
        ),
        members,
        mismatch,
        rule,
    )
