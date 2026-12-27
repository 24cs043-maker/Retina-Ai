"""Learn a compact lesion cue from paired DDR masks and photos. Exclude every grading holdout."""

import json, argparse
from pathlib import Path
import numpy as np
import cv2
import lightgbm as lgb
from utils.patch30 import sites, evidence
from utils.fusion import sha
from utils.regions30 import HERE
from utils.local28 import OUT


def resize(image):
    h, w = image.shape[:2]
    s = 224 / max(h, w)
    hh, ww = max(1, int(h * s)), max(1, int(w * s))
    target = np.zeros((224, 224, *image.shape[2:]), np.uint8)
    y, x = (224 - hh) // 2, (224 - ww) // 2
    target[y : y + hh, x : x + ww] = cv2.resize(
        image, (ww, hh), interpolation=cv2.INTER_AREA
    )
    return target


def fit(official, folders):
    approved = set(
        s.split()[0] for s in (official / "train.txt").read_text().splitlines()
    )
    test = {
        Path(a["name"]).name for a in json.loads((OUT / "region_test.json").read_text())
    }
    pairs = []
    files = {}
    for folder in folders:
        for image in sorted(folder.glob("*.jpg")):
            if image.name not in approved or image.name in test or image.name in files:
                continue
            labels = [
                image.with_name(image.stem + "_" + k + ".tif") for k in ["MA", "HE"]
            ]
            if not all(p.exists() for p in labels):
                continue
            raw = cv2.imread(str(image))[:, :, ::-1]
            mask = np.maximum(*[cv2.imread(str(p), 0) for p in labels])
            if raw.shape[:2] != mask.shape:
                raise ValueError("Mask dimension mismatch")
            feat, y, x = sites(resize(raw))
            target = (
                cv2.dilate(
                    resize((mask > 0).astype("uint8") * 255), np.ones((3, 3), "uint8")
                )
                > 0
            )
            pairs.append((feat, target[y, x]))
            files[image.name] = [sha(p) for p in [image, *labels]]
    a = np.vstack([i for i, j in pairs])
    b = np.concatenate([j for i, j in pairs])
    print("Training lesion cue", len(files), a.shape, b.sum(), flush=True)
    params = dict(
        objective="binary",
        verbosity=-1,
        num_threads=2,
        learning_rate=0.06,
        num_leaves=10,
        min_data_in_leaf=20,
        seed=30,
        scale_pos_weight=3,
    )
    model = lgb.train(params, lgb.Dataset(a, label=b.astype(int)), num_boost_round=72)
    model.save_model(str(HERE / "spots.txt"))
    (HERE / "spot_inputs.json").write_text(
        json.dumps(dict(files=files, sites=len(b), positive=int(b.sum())), indent=2)
    )
    return model


def cache(model, folder):
    for path in sorted(folder.glob("*_*.npz")):
        if path.stem.split("_")[-1] not in ("train", "val", "test"):
            continue
        target = path.with_suffix(".spots.npy")
        if target.exists():
            continue
        x = np.load(path.with_suffix(".npy"), mmap_mode="r")
        out = np.vstack([evidence(x[i : i + 64], model) for i in range(0, len(x), 64)])
        np.save(target, out)
        print(path.name, len(out), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--official", type=Path)
    p.add_argument("--folders", type=Path, nargs="+")
    a = p.parse_args()
    model = (
        fit(a.official, a.folders)
        if a.official
        else lgb.Booster(model_file=str(HERE / "spots.txt"))
    )
    cache(model, a.cache)
