"""High-resolution learned patch verification. Each output is a research candidate."""

import json
from functools import lru_cache
import cv2
import numpy as np
from utils.fusion import ROOT, sha
from utils.red_lesions import CHANNELS, project
from utils.local28 import load_tree

HERE = ROOT / "v30"
REGIONS = HERE / "regions.json"


def propose(x, mean, peak, i):
    """Retain strong cores and disconnected weaker proposals for the second stage."""
    score = 0.55 * mean[:, :, i] + 0.45 * peak[:, :, i]
    strong = score >= (0.21, 0.49)[i]
    weak = score >= (0.075, 0.15)[i]
    if i == 1:
        weak |= (peak[:, :, 0] > 0.46) & (peak[:, :, 1] > 0.055)
    n, labels, st, centers = cv2.connectedComponentsWithStats(
        strong.astype("uint8"), connectivity=8
    )
    n2, low, st2, c2 = cv2.connectedComponentsWithStats(
        weak.astype("uint8"), connectivity=8
    )
    new = np.ones(n2, bool)
    new[0] = False
    new[low[strong]] = False
    labels += np.where(new, np.cumsum(new) + n - 1, 0).astype("int32")[low]
    st = np.concatenate([st, st2[new]])
    centers = np.concatenate([centers, c2[new]])
    if len(st) == 1:
        return labels, np.empty((0, 37), np.float32), np.empty((0, 24, 24, 3), np.uint8)
    ys, xs = np.nonzero(labels)
    ids = labels[ys, xs]
    w, h, area = st[1:, 2:].astype(float).T
    cx, cy = centers[1:].T
    feats = [
        np.log1p(area),
        area / (w * h),
        np.maximum(w / h, h / w),
        np.hypot(cx - 256, cy - 256) / 256,
        (np.arange(len(w)) < n - 1).astype(float),
    ]
    contrast = project((128 - x.astype("float32")) / 36)
    g = contrast[:, :, 0]
    # Structure tensor distinguishes elongated vessel edges from compact spots.
    gx = cv2.Sobel(g, -1, 1, 0)
    gy = cv2.Sobel(g, -1, 0, 1)
    a, b, c = [cv2.blur(m, (7, 7)) for m in (gx * gx, gy * gy, gx * gy)]
    linearity = np.hypot(a - b, 2 * c) / (a + b + 1e-5)
    glare = np.maximum(-contrast[:, :, 1], 0)
    for m in [
        mean[:, :, i],
        peak[:, :, i],
        mean[:, :, 1 - i],
        peak[:, :, 1 - i],
        *cv2.split(contrast),
        linearity,
    ]:
        v = m[ys, xs]
        tops = np.full(len(st), -np.inf)
        np.maximum.at(tops, ids, v)
        feats.extend(
            [np.bincount(ids, weights=v, minlength=len(st))[1:] / area, tops[1:]]
        )
    ix = np.rint(cx).astype(int)
    iy = np.rint(cy).astype(int)
    for m in (g, contrast[:, :, 1], score, glare):
        for k in (3, 7, 15, 31):
            feats.append(cv2.blur(m, (k, k))[iy, ix])
    # At the native 1536 x 1024 input resolution use both fine contrast and wider context.
    padded = cv2.copyMakeBorder(x, 12, 12, 12, 12, cv2.BORDER_REFLECT)
    patches = np.stack(
        [padded[y : y + 24, z : z + 24] for y, z in zip(2 * iy + 1, 3 * ix + 1)]
    )
    return labels, np.column_stack(feats).astype("float32"), patches


def mask(labels, features, scores, rule):
    small = features[:, 0] <= np.log1p(rule["area"]) + 1e-6
    keep = scores >= np.where(small, rule["small"], rule["large"])
    return np.r_[False, keep][labels]


def patch_scores(net, patches):
    if not len(patches):
        return np.empty(0)
    import tensorflow as tf

    out = []
    for i in range(0, len(patches), 512):
        x = patches[i : i + 512]
        pair = np.concatenate([x, x[:, :, ::-1, :]])
        z = (
            net(tf.convert_to_tensor(pair, dtype=tf.float32), training=False)
            .numpy()
            .reshape(2, len(x))
            .mean(0)
        )
        out.append(z)
    return np.concatenate(out)


@lru_cache(maxsize=2)
def patch_net(path, digest):
    from utils.model_pipeline import load_model

    if sha(path) != digest:
        raise ValueError("Patch network checksum mismatch")
    return load_model(path)


def supplement(baseline, lab, features, scores, rule):
    """Add only small, separate regions. Never merge an older mark with a new one."""
    near = cv2.dilate(baseline.astype("uint8"), np.ones((3, 3), "uint8")) > 0
    accept = (features[:, 0] <= np.log1p(rule["size"]) + 1e-6) & (
        scores >= rule["minimum"]
    )
    keep = np.r_[False, accept]
    keep[lab[near]] = False
    return baseline | keep[lab]


def infer_candidates(x, mean, peak, *, supplemental=None, baseline=None, use_he=True):

    data = json.loads(REGIONS.read_text())
    if data["base"] != sha(ROOT / "detail/network.keras"):
        raise ValueError("Unexpected segmentation model")
    out = {}
    points = {}
    for i, label in enumerate(CHANNELS):
        spec = data[label]
        lab, feat, patches = propose(x, mean, peak, i)
        model = patch_net(HERE / f"patch{i}.keras", spec["cnn"])
        tree = load_tree(HERE / f"patch{i}.txt", spec["tree"])
        a = tree.predict(feat, num_threads=1) if len(feat) else np.empty(0)
        b = patch_scores(model, patches)
        rule = spec["rule"]
        scores = a * (1 - rule["mix"]) + b * rule["mix"]
        if not np.isfinite(scores).all():
            raise ValueError("Invalid region score")
        accepted = mask(lab, feat, scores, rule)
        out[label] = accepted
        if supplemental is not None:
            settings = json.loads((HERE / "tiny.json").read_text())
            if settings["model"] != sha(REGIONS) or settings["baseline"] != sha(
                ROOT / "local28/regions.json"
            ):
                raise ValueError("Tiny candidate policy mismatch")
            supplemental[label] = supplement(
                baseline[label], lab, feat, scores, settings[label]["rule"]
            )
            if i == 1 and use_he:
                from utils.tiny_he30 import proposals, add

                cfg = json.loads((HERE / "tiny_he.json").read_text())
                if cfg["limit"]:
                    tree = load_tree(HERE / "tiny_he.txt", cfg["sha256"])
                    matrix, y, z = proposals(x, mean, peak)
                    probs = (
                        tree.predict(matrix, num_threads=1)
                        if len(matrix)
                        else np.empty(0)
                    )
                    supplemental[label] = add(
                        supplemental[label], y, z, probs, cfg["limit"], cfg["cut"]
                    )
        n, objects, stats, centers = cv2.connectedComponentsWithStats(
            accepted.astype("uint8"), connectivity=8
        )
        high = np.zeros(n)
        np.maximum.at(high, objects[accepted], scores[lab[accepted] - 1])
        points[label] = [
            dict(
                x=round(float(centers[j, 0]), 2),
                y=round(float(centers[j, 1]), 2),
                pixels=int(stats[j, 4]),
                score=round(float(high[j]), 5),
            )
            for j in np.argsort(-high)
            if j
        ][:100]
    return out, points
