"""Region verification over registered, overlapping high-resolution tiles."""

import cv2
import numpy as np
from utils.red_lesions import CHANNELS, project


def proposals(x, mean, peak, i):
    # Low thresholds deliberately over-propose. Fit a second stage to suppress false marks.
    response = 0.55 * mean[:, :, i] + 0.45 * peak[:, :, i]
    n, labels, st, centers = cv2.connectedComponentsWithStats(
        (response >= (0.21, 0.49)[i]).astype("uint8"), connectivity=8
    )
    if n == 1:
        return labels, np.empty((0, 24), dtype="float32")
    y, xs = np.nonzero(labels)
    idx = labels[y, xs]
    w, h, a = st[1:, 2:].T.astype(float)
    cx, cy = centers[1:].T
    radial = np.hypot(cx - 256, cy - 256) / 256
    feats = [np.log1p(a), a / (w * h), np.maximum(w / h, h / w), radial]
    # Candidate color and local context at two radii plus both lesion channels.
    norm = project((128 - x.astype("float32")) / 36)
    for m in (
        mean[:, :, i],
        peak[:, :, i],
        mean[:, :, 1 - i],
        norm[:, :, 0],
        norm[:, :, 1],
        norm[:, :, 2],
    ):
        v = m[y, xs]
        maxes = np.full(n, -np.inf)
        np.maximum.at(maxes, idx, v)
        avg = np.bincount(idx, weights=v, minlength=n)[1:] / a
        feats.extend([avg, maxes[1:]])
    for m in (response, norm[:, :, 0], norm[:, :, 1], mean[:, :, 1 - i]):
        for radius in [9, 23]:
            v = cv2.blur(m, (radius, radius))[y, xs]
            feats.append(np.bincount(idx, weights=v, minlength=n)[1:] / a)
    return labels, np.column_stack(feats).astype("float32")


def mask(labels, stats, p, rule):
    small = stats[:, 0] <= np.log1p(rule["area"]) + 1e-6
    keep = p >= np.where(small, rule["small"], rule["large"])
    return np.r_[False, keep][labels]


def verified(x, mean, peak, folder, params):
    from utils.local28 import load_tree

    output = {}
    for i, k in enumerate(CHANNELS):
        labels, features = proposals(x, mean, peak, i)
        row = params[k]
        tree = load_tree(folder / row["file"], row["sha256"])
        p = tree.predict(features, num_threads=1) if len(features) else np.array([])
        output[k] = mask(labels, features, p, row["rule"])
    return output
