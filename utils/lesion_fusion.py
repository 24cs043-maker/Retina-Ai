"""Four aligned views of the existing high-resolution lesion model."""

import numpy as np
from utils.red_lesions import project, infer, peak_regions, HEIGHT, WIDTH


def views(net, x, raw=None):
    if x.shape != (HEIGHT, WIDTH, 3):
        raise ValueError("Unexpected contrast image size")
    accum = np.zeros((HEIGHT, WIDTH, 2), np.float32)
    for dy, dx in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        pred = (
            raw
            if (dy, dx) == (1, 1) and raw is not None
            else infer(net, x[::dy, ::dx].copy())
        )
        accum += pred[::dy, ::dx] * 0.25
    if not np.isfinite(accum).all():
        raise ValueError("Invalid score maps")
    maxima = accum.reshape(512, 2, 512, 3, 2).max(axis=(1, 3))
    return project(accum), maxima


def combine(mean, peak, old, review, rule):
    # Both original filters vote on the same aligned image. Preserve continuous scores.
    support = (
        peak_regions(mean, **old).astype("float32")
        + peak_regions(mean, **review).astype("float32")
    ) * 0.5
    return (1 - rule["mix"]) * mean + rule["mix"] * peak + rule["bonus"] * support


def fuse(mean, peak, old, review, rule):
    return peak_regions(
        combine(mean, peak, old, review, rule),
        rule["threshold"],
        rule["minimum"],
        rule["peak"],
    )
