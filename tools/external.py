"""Evaluate pre-frozen image models on IDRiD. Standalone UCI feature baseline."""

from pathlib import Path
from io import BytesIO, StringIO
import argparse, json, zipfile
import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from utils.imaging import digest
from utils.validation import evaluate
from utils.model_pipeline import load_model, apply_temperature_calibration
from config import MODEL_DIR
from utils.studies import GRADER


def uci(path, out):
    with zipfile.ZipFile(path) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".arff"))
        a = np.loadtxt(
            StringIO(archive.read(member).decode().split("@data")[-1]), delimiter=","
        )
    a = np.unique(a, axis=0)
    x, u, y, v = train_test_split(
        a[:, :-1], a[:, -1], test_size=0.2, random_state=42, stratify=a[:, -1]
    )
    norm = StandardScaler().fit(x)
    m = LogisticRegression(max_iter=1000).fit(norm.transform(x), y)
    pred = m.predict_proba(norm.transform(u))[:, 1]
    obj = dict(
        dataset="UCI Debrecen",
        scope="Binary tabular research only. Not for use with photographs.",
        train=len(y),
        test=len(v),
        accuracy=float(accuracy_score(v, pred >= 0.5)),
        roc_auc=float(roc_auc_score(v, pred)),
        mean=norm.mean_.tolist(),
        scale=norm.scale_.tolist(),
        weights=m.coef_[0].tolist(),
        bias=float(m.intercept_[0]),
        sha256=digest(path),
    )
    (out / "uci.json").write_text(json.dumps(obj, indent=2))


def run(root, out, study):
    import tensorflow as tf

    models = [
        load_model(MODEL_DIR / "final_model.keras"),
        load_model(study / "grader.keras"),
    ]
    temp = json.loads((study / "grader_metadata.json").read_text())[
        "calibration_temperature"
    ]
    results = {}
    hashes = set()
    for part in ("test",):
        path = root / ("ind_" + part + ".parquet")
        truth, first, second = [], [], []
        for batch in pq.ParquetFile(path).iter_batches(batch_size=12):
            images = []
            for row in batch.to_pylist():
                image = row["image"]["bytes"]
                import hashlib

                sig = hashlib.sha256(image).hexdigest()
                if sig in hashes:
                    raise ValueError("Repeated image")
                hashes.add(sig)
                with Image.open(BytesIO(image)) as im:
                    images.append(
                        tf.image.resize_with_pad(
                            np.asarray(im.convert("RGB")), 224, 224
                        )
                    )
                truth.append(row["label"])
            x = tf.stack(images)
            first.extend(models[0](x, training=False).numpy())
            second.extend(
                [
                    apply_temperature_calibration(s, temp)
                    for s in models[1](x, training=False).numpy()
                ]
            )
        results[part] = dict(
            sha256=digest(path),
            n=len(truth),
            original=evaluate(truth, first),
            research=evaluate(truth, second),
        )
        print(part, len(truth), results[part], flush=True)
        (out / "idrid_grading.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--study", type=Path, default=GRADER.parent)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    uci(a.data / "db.zip", a.out)
    run(a.data, a.out, a.study)
