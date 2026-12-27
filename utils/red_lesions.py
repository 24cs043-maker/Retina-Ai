"""Dedicated research branch for small red lesions. Uses the original capture."""

import cv2
import numpy as np

WIDTH, HEIGHT = 1536, 1024
CHANNELS = ["Microaneurysms", "Haemorrhages"]


def red_input(rgb):
    """Local contrast at two scales preserves dark spots in the green channel."""
    a = cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA).astype(
        np.float32
    )
    g = a[:, :, 1].copy()
    valid = (a[:, :, 0] > 28) & (g > 7)

    # Background and local contrast, using fast area filters.
    def mean(x, k):
        return cv2.boxFilter(x, -1, (k, k))

    mu = mean(g, 53)
    sd = np.sqrt(np.maximum(0, mean(g * g, 53) - mu**2) + 16)
    fine = (g - mean(g, 13)) / sd
    dark = (g - mu) / sd
    red = (a[:, :, 0] - mean(a[:, :, 0], 53)) / sd
    data = np.stack([fine, dark, red], axis=2)
    data[~valid] = 0
    return np.clip(data * 36 + 128, 0, 255).astype("uint8")


def infer(net, x):
    # Two overlapping halves, preserving context at the seam.
    h = HEIGHT // 2
    out = []
    for i, j in [(0, h), (h, HEIGHT)]:
        s = max(0, i - 64)
        z = net(x[None, s : j + 64], training=False).numpy()[0]
        out.append(z[i - s : j - s])
    return np.concatenate(out)


def project(raw):
    return cv2.resize(raw, (512, 512), interpolation=cv2.INTER_AREA)


def filter_regions(mask, minimum):
    if minimum <= 1:
        return mask
    _, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype("uint8"), connectivity=8
    )
    keep = stats[:, cv2.CC_STAT_AREA] >= minimum
    keep[0] = False
    return keep[labels]


def peak_regions(scores, threshold, minimum, peak):
    """Accept a small component when it has a sufficiently strong local peak."""
    mask = scores >= threshold
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype("uint8"), connectivity=8
    )
    peaks = np.zeros(n, dtype="float32")
    np.maximum.at(peaks, labels[mask], scores[mask])
    keep = (stats[:, cv2.CC_STAT_AREA] >= minimum) | (peaks >= peak)
    keep[0] = False
    return keep[labels]
