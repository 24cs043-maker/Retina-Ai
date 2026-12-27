"""A low-resolution lesion evidence branch, independent of the detailed overlay."""

import cv2
import numpy as np


def sites(rgb):
    """Find local dark spots at three scales on the grading grid. Cap cost per capture."""
    green = rgb[:, :, 1].astype("float32")
    roi = cv2.erode(
        ((green > 10) & (rgb[:, :, 0] > 23)).astype("uint8"), np.ones((9, 9), "uint8")
    )
    mu = cv2.blur(green, (21, 21))
    deviation = np.sqrt(np.maximum(cv2.blur(green * green, (21, 21)) - mu * mu, 0) + 16)
    _, _, _, disc = cv2.minMaxLoc(mu, mask=roi)
    dark = (mu - green) / deviation
    score = (cv2.blur(green, (7, 7)) - green) / deviation + 0.5 * dark
    valid = (
        (roi != 0)
        & (score > 0.26)
        & (score == cv2.dilate(score, np.ones((5, 5), "uint8")))
    )
    y, x = np.nonzero(valid)
    indices = np.argsort(-score[y, x], kind="stable")[:112]
    y, x = y[indices], x[indices]
    feat = [
        dark[y, x],
        score[y, x],
        np.hypot(x - 112, y - 112) / 112,
        np.hypot(x - disc[0], y - disc[1]) / 224,
    ]
    for m in [green, rgb[:, :, 0].astype("float32"), rgb[:, :, 2].astype("float32")]:
        for k in (3, 7, 15):
            feat.append((cv2.blur(m, (k, k))[y, x] - m[y, x]) / deviation[y, x])
    padded = cv2.copyMakeBorder(dark, 8, 8, 8, 8, cv2.BORDER_REFLECT)
    for r in (2, 4, 7):
        v = np.stack(
            [
                padded[y + 8 + dy, x + 8 + dx]
                for dy, dx in (
                    (0, r),
                    (0, -r),
                    (r, 0),
                    (-r, 0),
                    (r, r),
                    (r, -r),
                    (-r, r),
                    (-r, -r),
                )
            ],
            axis=1,
        )
        feat.extend([v.mean(1), v.std(1), v.max(1), v.min(1)])
    return np.column_stack(feat).astype("float32"), y, x


def summarize(p):
    if len(p) == 0:
        return np.zeros(10, np.float32)
    v = np.sort(p)[::-1]
    return np.asarray(
        [
            v[0],
            v[:3].mean(),
            v[:10].mean(),
            v.mean(),
            v.std(),
            *[(v > cut).sum() for cut in (0.05, 0.1, 0.2, 0.4, 0.65)],
        ],
        dtype="float32",
    )


def evidence(batch, tree):
    rows = [sites(x)[0] for x in batch]
    lengths = list(map(len, rows))
    probs = (
        tree.predict(np.vstack(rows), num_threads=1) if sum(lengths) else np.empty(0)
    )
    return np.stack([summarize(p) for p in np.split(probs, np.cumsum(lengths)[:-1])])
