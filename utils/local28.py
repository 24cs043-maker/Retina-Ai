"""CPU research models. All members receive the same image and no source identifier."""

from functools import lru_cache
import json
import numpy as np
from scipy.special import softmax
from utils.fusion import ROOT, sha, identities, design, cached_engine
from config import DR_CLASSES

OUT = ROOT / "local28"
LOCAL = OUT / "grading.json"
OPTIONS = {
    "mild25": "Mild specialist",
    "ordinal27": "Ordinal Hierarchical",
    "local28": "Ensemble",
    "early28": "Ensemble Mild review",
}


def check(path, version):
    if version != sha(path):
        raise ValueError("Research model checksum mismatch")


@lru_cache(maxsize=18)
def load_tree(path, version):
    from lightgbm import Booster

    check(path, version)
    return Booster(model_file=str(path))


@lru_cache(maxsize=2)
def xgb_tree(path, version):
    import xgboost as xgb

    check(path, version)
    tree = xgb.Booster(params={"nthread": 2, "device": "cpu"})
    tree.load_model(path)
    tree.set_param({"nthread": 2, "device": "cpu"})
    return tree


def read_params(version):
    check(LOCAL, version)
    d = json.loads(LOCAL.read_text())
    if (
        d["models"] != identities()
        or d["classes"] != DR_CLASSES
        or d["clinical_validation"] is not False
        or set(d["modes"]) != set(OPTIONS)
    ):
        raise ValueError("Grading model or class order changed")
    for name, v in d["files"].items():
        if "/" in name or "\\" in name:
            raise ValueError("Invalid model filename")
        check(OUT / name, v)
    return d


def inputs(x, r):
    if r.shape != (len(x), 41) or not np.isfinite(r).all():
        raise ValueError("Invalid retinal features")
    # 510 features from the three graders followed by 41 image measurements.
    return np.column_stack([design(x, "features"), r]).astype("float32")


def normal(p):
    q = np.maximum(p, 1e-12)
    return q / q.sum(1, keepdims=True)


def components(x, r, d):
    a = inputs(x, r)

    def predict(name, data=a):
        path = OUT / (name + ".txt")
        return load_tree(path, d["files"][path.name]).predict(data, num_threads=1)

    def linear(name):
        model = d[name]
        return softmax(
            a[:, :510] @ np.asarray(model["w"]).T + np.asarray(model["b"]), axis=1
        )

    baseline = linear("base")
    spec = predict("specialist", a[:, :510])
    early = baseline.copy()
    early[:, :2] = baseline[:, :2].sum(1, keepdims=True) * np.column_stack(
        [1 - spec, spec]
    )
    specialist = normal(0.62 * baseline + 0.38 * early)
    cumulative = np.stack([predict("threshold" + str(i)) for i in range(4)], axis=1)
    # Convert the four monotone exceedance estimates to five disjoint categories.
    cumulative = np.minimum.accumulate(cumulative, axis=1)
    ordinal = -np.diff(cumulative, axis=1, prepend=1.0, append=0.0)
    any_dr = cumulative[:, 0]
    dr_classes = predict("severity")
    hierarchy = np.column_stack([1 - any_dr, any_dr[:, None] * dr_classes])
    hierarchical = normal(0.45 * ordinal + 0.55 * hierarchy)
    name = "multiclass.ubj"
    boosted = xgb_tree(OUT / name, d["files"][name]).inplace_predict(a)
    forest = predict("multi")
    trees = normal(0.5 * forest + 0.5 * boosted)
    return dict(
        base=baseline,
        specialist=specialist,
        hierarchical=hierarchical,
        trees=trees,
        ordinal=ordinal,
        conditional=hierarchy,
    )


def blend(parts, rule):
    if rule["family"] == "mild25":
        return parts["specialist"]
    if rule["family"] == "ordinal27":
        return parts["hierarchical"]
    # Reduce the influence of an uncertain member on a per-image basis.
    v = np.stack(
        [parts[k] for k in ("base", "specialist", "hierarchical", "trees")], axis=1
    )
    weights = (
        np.array(rule["weights"])[None, :] * (0.25 + v.max(axis=2)) ** rule["gate"]
    )
    return normal(np.einsum("ni,nij->nj", weights, v))


def adjust(p, rule):
    scores = softmax(np.log(np.maximum(p, 1e-12)) / rule["temperature"], axis=1)
    scores[:, 1] *= rule["mild"]
    scores[:, 3:] *= rule["advanced"]
    return normal(scores ** (1.0 / rule.get("post_temp", 1.0)))


def predict_all(x, r, d):
    parts = components(x, r, d)
    return {
        k: adjust(blend(parts, rule), rule) for k, rule in d["modes"].items()
    }, parts


def predict_image(im, version, mode):
    import tensorflow as tf
    from utils.gradcam import _image_batch
    from utils.retinal28 import retinal
    from utils.model_pipeline import check_prediction_reliability

    params = read_params(version)
    engine = cached_engine(tuple(sorted(params["models"].items())))
    batch = tf.floor(_image_batch(im, (None, 224, 224, 3), tf))
    x = engine.extract(batch.numpy())
    r = retinal(batch.numpy()[0].astype("uint8"))[None]
    modes, parts = predict_all(x, r, params)
    scores = modes[mode][0]
    if (
        scores.shape != (5,)
        or not np.isfinite(scores).all()
        or not np.isclose(scores.sum(), 1)
    ):
        raise ValueError("Invalid ensemble score")
    idx = int(scores.argmax())
    votes = [idx]
    members = []
    used = {
        "mild25": [("base", "Linear"), ("specialist", "Mild specialist")],
        "ordinal27": [
            ("ordinal", "Ordered grades"),
            ("conditional", "Conditional grades"),
        ],
    }.get(
        mode,
        [
            ("base", "Linear"),
            ("specialist", "Mild specialist"),
            ("hierarchical", "Hierarchical"),
            ("trees", "Boosted trees"),
        ],
    )
    for k, title in used:
        z = parts[k][0]
        i = int(z.argmax())
        votes.append(i)
        members.append(dict(grader=title, grade=DR_CLASSES[i], confidence=float(z[i])))
    mismatch = bool(np.ptp(votes) >= 2 or any((t >= 2) != (idx >= 2) for t in votes))
    flags = check_prediction_reliability(scores)
    # The new weighted scores remain research-only, including high scores.
    flags["reliable"] = False
    return (
        dict(
            predicted_index=idx,
            predicted_grade=DR_CLASSES[idx],
            probabilities=scores,
            confidence=float(scores[idx]),
            reliability=flags,
            mode_grades={
                key: DR_CLASSES[int(modes[key][0].argmax())]
                for key in ("local28", "early28")
            },
        ),
        members,
        mismatch,
        params["modes"][mode],
    )


def occlusion(im, view, version, mode, idx, original):
    """Positive score change under block occlusion for the entire nonlinear model."""
    import tensorflow as tf
    from utils.gradcam import _image_batch
    from utils.imaging import jpeg, overlay, unpad
    from utils.retinal28 import retinal

    from utils.grading30 import OPTIONS30, checked, outputs, combine, inputs as inputs30

    rgb = _image_batch(im, (None, 224, 224, 3), tf).numpy()[0].astype("uint8")
    images = []
    fill = np.median(rgb.reshape((-1, 3)), axis=0)
    for i in range(4):
        for j in range(4):
            q = rgb.copy()
            q[i * 56 : i * 56 + 56, j * 56 : j * 56 + 56] = fill
            images.append(q)
    from utils.grading31 import OPTIONS31, load, batch
    from utils.blend31 import OPTIONS as CROSS, predict

    if mode in CROSS:
        p = {mode: predict(np.stack(images), version, mode)[0]}
    elif mode in OPTIONS31:
        _, p = batch(np.stack(images), *load(version))
    else:
        cfg = checked(version) if mode in OPTIONS30 else None
        params = read_params(cfg["teacher"] if cfg else version)
        engine = cached_engine(tuple(sorted(params["models"].items())))
        x = engine.extract(np.stack(images))
        r = np.stack([retinal(z) for z in images])
        p, _ = predict_all(x, r, params)
        if cfg:
            from utils.patch30 import evidence
            from utils.regions30 import HERE

            rule = cfg["rules"][mode]
            spots = (
                evidence(
                    images, load_tree(HERE / "spots.txt", cfg["files"]["spots.txt"])
                )
                if rule["lesions"]
                else np.zeros((len(images), 10))
            )
            p[mode] = combine(
                outputs(inputs30(x, r, spots), p, cfg["files"], rule["lesions"]), rule
            )
    heat = np.maximum(original - p[mode][:, idx], 0).reshape(4, 4)
    if heat.max() <= 0:
        return {}
    return {
        "Occlusion · score drop": jpeg(
            overlay(
                view,
                unpad((heat / heat.max()).astype("float32"), view, 224),
                (250, 160, 40),
            )
        )
    }
