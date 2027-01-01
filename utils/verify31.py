"""Refined recheck of small lesion candidates. Every mark is a research proposal."""

import cv2, numpy as np, json
from utils.encoder31 import DIR
from utils.red_lesions import project, CHANNELS
from utils.local28 import load_tree
from utils.tiny_he30 import add


def proposals(x, m, p, i, base):
    # Include faint local maxima missed by the older thresholds. Don't join existing marks.
    a = project((128.0 - x.astype("float32")) / 36.0)
    sal = (
        p[:, :, i]
        + (0.08 if i == 0 else 0.28) * p[:, :, 1 - i]
        + 0.04 * np.maximum(a[:, :, 0], 0)
    )
    r, c = np.where((sal == cv2.dilate(sal, np.ones((5, 5), "uint8"))) & (sal > 0.06))
    idx = np.argsort(-sal[r, c], kind="stable")[:250]
    r, c = r[idx], c[idx]
    mask = add(base, r, c, sal[r, c], 110, 0.06)
    n, lab, st, centers = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    yy, xx = np.where(mask)
    ids = lab[yy, xx]
    w, h, size = st[1:, 2:].astype(float).T
    u, v = np.rint(centers[1:]).astype(int).T
    initial = np.bincount(lab[base], minlength=n)[1:] > 0
    g = a[:, :, 0]
    dx = cv2.Sobel(g, -1, 1, 0)
    dy = cv2.Sobel(g, -1, 0, 1)
    vals = [
        np.log1p(size),
        size / (w * h),
        np.maximum(w / h, h / w),
        np.hypot(u - 256, v - 256),
        initial,
    ]
    for k in (5, 11, 21):
        l, b, t = [cv2.blur(s, (k, k)) for s in (dx**2, dy**2, dx * dy)]
        vals.append((np.hypot(l - b, 2 * t) / (l + b + 1e-6))[v, u])
    for field in [*cv2.split(a), *cv2.split(m), *cv2.split(p), sal]:
        z = field[yy, xx]
        high = np.full(n, -np.inf)
        np.maximum.at(high, ids, z)
        vals.extend([high[1:], np.bincount(ids, weights=z, minlength=n)[1:] / size])
        for k in (3, 7, 13, 31):
            vals.append(cv2.blur(field, (k, k))[v, u])
        vals.append(np.full(len(size), field.mean()))
    return lab, np.column_stack(vals).astype("float32")


def select(lab, f, s, rule):
    low, high, extra = rule
    cuts = np.where(f[:, 4] < 0.5, extra, np.where(f[:, 0] <= np.log(17), low, high))
    return np.r_[False, s >= cuts][lab]


def limit(lab, f, s, rule, peak, i):
    keep = select(lab, f, s, rule)
    # Rank isolated additions independently from the Patch detector.
    if i == 1:
        ids = np.flatnonzero((f[:, 4] < 0.5) & (s >= rule[2]))
        reject = np.zeros(len(f) + 1, bool)
        reject[ids[np.argsort(-s[ids], kind="stable")[3:]] + 1] = True
        return keep & ~reject[lab]
    # Recover one border pixel only at weakly supported edges of small components.
    # Do not join separate marks or cross a competing proposal.
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    core = np.r_[False, f[:, 0] <= np.log(17)][lab] & keep
    adjacent = cv2.dilate(core.astype("uint8"), kernel) > 0
    high = cv2.dilate(lab.astype("float32"), np.ones((5, 5), "uint8"))
    low = cv2.erode(
        np.where(lab, lab, len(f) + 1).astype("float32"), np.ones((5, 5), "uint8")
    )
    return keep | (adjacent & (peak[:, :, 0] >= 0.13) & (low == high) & (lab == 0))


def review(x, m, p, original, extended=None):
    d = json.loads((DIR / "review.json").read_text())
    out = {}
    for i, label in enumerate(CHANNELS):
        tree = load_tree(DIR / f"check{i}.txt", d[label]["sha256"])
        lab, f = proposals(x, m, p, i, original[label])
        s = tree.predict(f, num_threads=1) if len(f) else np.empty(0)
        if i == 1 and extended is not None:
            extended[label] = select(lab, f, s, d[label]["rule"])
        out[label] = limit(lab, f, s, d[label]["rule"], p, i)
    return out
