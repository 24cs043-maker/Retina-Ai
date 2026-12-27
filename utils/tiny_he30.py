"""Rank small red spots missed by the main haemorrhage proposal threshold."""

import cv2
import numpy as np
from utils.red_lesions import project


def proposals(x, mean, peak):
    norm = project((128.0 - x.astype("float32")) / 36)
    g = norm[:, :, 0]
    # Include low-contrast local maxima in both red-lesion channels.
    score = peak[:, :, 1] + 0.25 * peak[:, :, 0] + 0.035 * np.maximum(g, 0)
    keep = (score == cv2.dilate(score, np.ones((5, 5), "uint8"))) & (score > 0.06)
    y, z = np.where(keep)
    order = np.argsort(-score[y, z], kind="stable")[:450]
    y, z = y[order], z[order]
    vals = [np.hypot(y - 256, z - 256)]
    for field in [*cv2.split(mean), *cv2.split(peak), *cv2.split(norm)]:
        vals.append(field[y, z])
        for k in [3, 7, 15, 37]:
            vals.append(cv2.blur(field, (k, k))[y, z])
    return np.column_stack(vals).astype("float32"), y, z


def add(mask, y, x, p, limit, cut):
    m = mask.astype("uint8")
    # No touching the original map. Each additional square is one separate proposal.
    forbidden = cv2.dilate(m, np.ones((5, 5), "uint8"))
    taken = 0
    for i in np.argsort(-p):
        if taken >= limit or p[i] < cut:
            break
        r, c = y[i], x[i]
        if forbidden[r, c]:
            continue
        m[max(r - 1, 0) : r + 2, max(c - 1, 0) : c + 2] = 1
        forbidden[max(r - 3, 0) : r + 4, max(c - 3, 0) : c + 4] = 1
        taken += 1
    return m.astype(bool)
