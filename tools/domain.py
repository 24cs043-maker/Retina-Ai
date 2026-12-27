"""Fit a reference-distance screen on a disjoint, known-domain cohort."""

import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from config import MODEL_PATH
from utils.gradcam import _image_batch
from utils.model_pipeline import load_dataset, load_model
from utils.imaging import digest
from tools.study import check_groups


def embedding(model, image):
    import tensorflow as tf

    batch = _image_batch(image, model.input_shape, tf)
    x = batch
    for layer in model.layers[1:]:
        x = layer(x, training=False)
        if isinstance(layer, tf.keras.layers.GlobalAveragePooling2D):
            return x.numpy().reshape(-1)
    raise ValueError("A global pooling layer is required.")


def distance(x, center, projection, mean, precision):
    z = (x - center) @ projection.T - mean
    return np.einsum("...j,jk,...k->...", z, precision, z)


def check_domain(file, model, image, version):
    with np.load(file, allow_pickle=False) as ref:
        if str(ref["sha256"]) != version:
            raise ValueError("The reference profile does not match this grader.")
        value = float(
            distance(
                embedding(model, image),
                ref["center"],
                ref["projection"],
                ref["mean"],
                ref["precision"],
            )
        )
        threshold = float(ref["threshold"])
        if not np.isfinite([value, threshold]).all() or threshold < 0:
            raise ValueError("Invalid reference profile.")
        return {
            "distance": value,
            "threshold": threshold,
            "accepted": value <= threshold,
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reference")
    p.add_argument("holdout")
    p.add_argument("output", type=Path)
    p.add_argument("--model", type=Path, default=MODEL_PATH)
    a = p.parse_args()
    train, test = load_dataset(a.reference), load_dataset(a.holdout)
    check_groups(train, test)
    if min(len(train), len(test)) < 100:
        raise ValueError("Use at least 100 known-domain samples per partition.")
    model = load_model(a.model)

    def samples(rows):
        for row in rows:
            with Image.open(row["image_path"]) as im:
                yield embedding(model, im)

    x = np.array(list(samples(train)))
    pcs = PCA(n_components=min(32, x.shape[1]), random_state=42).fit(x)
    ref = LedoitWolf().fit(pcs.transform(x))
    params = dict(
        center=pcs.mean_,
        projection=pcs.components_,
        mean=ref.location_,
        precision=ref.precision_,
    )
    d = distance(np.array(list(samples(test))), **params)
    with a.output.open("xb") as f:
        np.savez_compressed(
            f, **params, threshold=np.quantile(d, 0.99), sha256=digest(a.model)
        )


if __name__ == "__main__":
    main()
