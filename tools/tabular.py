"""Predict from ordered UCI Debrecen numeric features only. For research replication."""

import argparse, json
import numpy as np
from config import MODEL_DIR


def predict(features):
    data = json.loads((MODEL_DIR / "studies/uci.json").read_text())
    values = np.asarray(features, dtype=float)
    if (
        values.ndim != 2
        or values.shape[1] != len(data["mean"])
        or not np.isfinite(values).all()
    ):
        raise ValueError(
            "Provide one row per example with all 19 finite input features, no label."
        )
    z = (values - np.array(data["mean"])) / np.array(data["scale"])
    logits = z @ np.array(data["weights"]) + data["bias"]
    return np.exp(-np.logaddexp(0, -logits))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "csv", help="Numeric comma-separated features in original order, no header"
    )
    rows = np.loadtxt(p.parse_args().csv, delimiter=",", ndmin=2)
    for value in predict(rows):
        print(float(value))
