"""Symmetric multiscale morphology for grading. These are image features, not lesion labels."""

import cv2
import numpy as np


def retinal(rgb):
    if rgb.shape != (224, 224, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a 224-pixel RGB array")
    green = rgb[:, :, 1].copy()
    roi = cv2.erode(
        ((green > 10) & (rgb[:, :, 0] > 26)).astype("uint8"), np.ones((11, 11), "uint8")
    )
    field = max(1, int(roi.sum()))
    smooth = cv2.blur(green, (21, 21))
    _, _, _, pt = cv2.minMaxLoc(smooth, mask=roi)
    # Suppress a small estimated disc zone. Counts remain proposals.
    cv2.circle(roi, pt, 14, 0, -1)
    valid = roi > 0
    g = (
        cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        .apply(green)
        .astype(np.float32)
    )
    a = cv2.blur(g, (13, 13))
    normal = (a - g) / np.sqrt(np.maximum(cv2.blur(g * g, (13, 13)) - a * a, 0) + 64)
    out = [field / 50176]
    for x in [*cv2.split(rgb), g, normal]:
        values = x[valid]
        out.extend([values.mean(), values.std()] if values.size else [0.0, 0.0])
    for scale in (3, 7, 13):
        # LoG-like center-surround responses. Suppress elongated components.
        z = cv2.blur(g, (scale, scale)) - g
        for sign in [1, -1]:
            hits = valid & (z * sign > scale + 6) & (normal * sign > 1.25)
            _, _, stats, _ = cv2.connectedComponentsWithStats(
                hits.astype("uint8"), connectivity=8
            )
            w, h, s = stats[1:, 2:].T
            keep = (
                (s <= 75)
                & (np.maximum(w, h) <= np.minimum(w, h) * 2.2)
                & (s >= w * h * 0.35)
            )
            out.extend(
                (
                    np.log1p(len(s)),
                    np.log1p(keep.sum()),
                    np.log1p(s[keep].sum()),
                    np.log1p((keep & (s <= 4)).sum()),
                    float(np.max(z[valid] * sign, initial=0)),
                )
            )
    return np.asarray(out, dtype="float32")
