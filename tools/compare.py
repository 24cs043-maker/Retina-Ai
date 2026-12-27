"""Fixed benchmark of shipped grades and acceptance filters on the same 400 images."""

import argparse, json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from utils.model_pipeline import load_model, apply_temperature_calibration
from utils.imaging import assessment, digest
from utils.fundus_detector import load_fundus_ensemble
from tools.domain import distance
from tools.grade_study import load
from utils.validation import evaluate
from config import MODEL_DIR


def run(source, cache, root):
    x, y = load(source)["test"]

    def cached(part):
        return np.load(cache / f"retina224_imagenet_b0_{part}.npy")

    train = cached("train")
    pca = PCA(n_components=32, random_state=42).fit(train)
    cov = LedoitWolf().fit(pca.transform(train))
    params = dict(
        center=pca.mean_,
        projection=pca.components_,
        mean=cov.location_,
        precision=cov.precision_,
    )
    t = np.quantile(distance(cached("val"), **params), 0.99)
    np.savez_compressed(
        root / "reference.npz",
        **params,
        threshold=t,
        sha256=digest(root / "grader.keras"),
    )

    def predict(m, x):
        return np.concatenate(
            [m(x[i : i + 16], training=False).numpy() for i in range(0, len(x), 16)]
        )

    raw = predict(load_model(root / "grader.keras"), x)
    temp = json.loads((root / "grader_metadata.json").read_text())[
        "calibration_temperature"
    ]
    new = np.stack([apply_temperature_calibration(r, temp) for r in raw])
    old = predict(load_model(MODEL_DIR / "final_model.keras"), x)
    quality = np.array([assessment(Image.fromarray(i))["valid"] for i in x])
    dom = distance(cached("test"), **params) <= t
    scores = np.column_stack(
        [
            predict(net, x.astype("float32") / 255)[:, 0]
            for net in load_fundus_ensemble()[0]
        ]
    )
    fundus = (scores.mean(1) >= 0.7) & (np.ptp(scores, axis=1) <= 0.55)
    passed = quality & fundus
    res = {
        "original": evaluate(y, old),
        "research": evaluate(y, new),
        "quality_pass": int(quality.sum()),
        "fundus_pass": int(fundus.sum()),
        "both_pass": int(passed.sum()),
        "domain_pass_alone": int(dom.sum()),
        "all_three_pass": int((passed & dom).sum()),
        "original_after_common_filters": evaluate(y[passed], old[passed])
        if len(set(y[passed] >= 2)) > 1
        else None,
        "research_after_common_filters": evaluate(y[passed], new[passed])
        if len(set(y[passed] >= 2)) > 1
        else None,
        "research_with_reference": evaluate(y[passed & dom], new[passed & dom])
        if len(set(y[passed & dom] >= 2)) > 1
        else None,
    }
    print(res)
    (root / "comparison.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument(
        "--study", type=Path, required=True, help="Retina study output directory"
    )
    a = p.parse_args()
    run(a.data, a.cache, a.study)
