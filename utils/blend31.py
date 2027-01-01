"""Cross-release ensemble for the local workstation."""

import json
import numpy as np
from utils.local28 import read_params, predict_all, load_tree
from utils.grading30 import GRADING, checked, combine, outputs, inputs
from utils.grading31 import DIR, sha, load, score, heads
from utils.regions30 import HERE
from utils.encoder31 import encoder
from utils.retinal28 import retinal
from utils.patch30 import evidence

CONFIG = DIR / "blend.json"
OPTIONS = {"blend31": "Combined ensemble", "early31": "Early review"}
KEYS = ["local28", "early28", "focus30", "mild30", "focus31", "mild31", "ordinal27"]


def members(f, x, w, d):
    old = checked(sha(GRADING))
    prior, _ = predict_all(x[:, :495], x[:, 495:536], read_params(old["teacher"]))
    pool = outputs(x, prior, old["files"])
    pred = {**prior, **{k: combine(pool, r) for k, r in old["rules"].items()}}
    a = heads(f, w)
    pred.update({k: score(a, r) for k, r in d["rules"].items()})
    return np.stack([pred[k] for k in KEYS], axis=1)


def predict(rgb, version, mode):
    if sha(CONFIG) != version:
        raise ValueError("Refined settings changed")
    cfg = json.loads(CONFIG.read_text())
    if cfg["old"] != sha(GRADING) or cfg["keys"] != KEYS:
        raise ValueError("Model version mismatch")
    d, w = load(cfg["new"])
    old = checked(cfg["old"])
    f = encoder()(np.asarray(rgb, dtype="float32")).numpy()
    spots = evidence(rgb, load_tree(HERE / "spots.txt", old["files"]["spots.txt"]))
    x = inputs(f[:, :495], np.stack([retinal(z) for z in rgb]), spots)
    a = members(f, x, w, d)
    rule = cfg["rules"][mode]
    return score(a, rule), a, rule
