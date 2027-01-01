"""Evaluate the frozen Baseline and Spatial graders on matched FDR26 photos."""

import argparse, hashlib, json, zipfile
from pathlib import Path
import numpy as np, cv2, pandas as pd, tensorflow as tf
from tools.grade_data import backbone
from tools.multi_grade import compare

cv2.setNumThreads(1)


def verify(p, expected):
    with p.open("rb") as f:
        if hashlib.file_digest(f, "md5").hexdigest() != expected:
            raise ValueError("Wrong source file: " + p.name)


def run(root, cache, out, spatial=False):
    verify(root / "fdr.xlsx", "128b725a17177d38e419993c423ad4b9")
    verify(root / "fdr.zip", "be97fb330cb06cadf3926de2ff8be7c9")
    table = pd.read_excel(root / "fdr.xlsx", usecols=["image_id", "classe"])
    names = table.image_id.tolist()
    assert len(set(names)) == len(names) == 3000
    if spatial:
        from tools.spatial import construct

        net = construct()
        cache = cache / "fdr_spatial"
    else:
        net = backbone()

    @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)])
    def extract(x):
        z = net(x, training=False)
        return z if spatial else tf.reduce_mean(z, axis=(1, 2))

    cache.mkdir(exist_ok=True, parents=True)
    with zipfile.ZipFile(root / "fdr.zip") as z:
        members = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".jpg")}
        if set(names) - set(members) != {"2T2SALA702"} or set(members) - set(names) != {
            "2F993EP902(2)"
        }:
            raise ValueError("Unrecognized source revision")
        table = table[table.image_id.isin(members)]
        names = table.image_id.tolist()
        feats = []
        for start in range(0, len(names), 24):
            p = cache / f"fdr_{start}.npy"
            if not p.exists():
                x = []
                for name in names[start : start + 24]:
                    data = z.read(members[name])
                    im = cv2.imdecode(
                        np.frombuffer(data, dtype=np.uint8),
                        cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
                    )
                    x.append(tf.image.resize_with_pad(im[:, :, ::-1].copy(), 224, 224))
                a = tf.stack(x)
                f = extract(tf.concat([a, tf.reverse(a, [2])], 0)).numpy()
                np.save(p, np.stack(np.split(f, 2)))
            feats.append(np.load(p))
            if start % 240 == 0:
                print(start, flush=True)
    if spatial:
        from tools.spatial import scores
        from utils.validation import evaluate
        from scipy.special import softmax

        base = tf.keras.models.load_model(out / "grader.keras", compile=False)
        head = tf.keras.Sequential(base.layers[2:])
        temp = json.loads((out / "grader_metadata.json").read_text())[
            "calibration_temperature"
        ]
        preds = np.concatenate([scores(head, pair) for pair in feats])
        metrics = evaluate(table.classe.to_numpy(), softmax(preds / temp, axis=1))
        (out / "external.json").write_text(json.dumps(metrics, indent=2))
        print(metrics)
        return
    a, b = np.concatenate(feats, axis=1)
    np.savez(cache / "fdr_test.npz", features=a, y=table.classe.to_numpy())
    np.save(cache / "fdr_test_flip.npy", b)
    result = compare("fdr", cache, out)
    print(result)
    (out / "external.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["data", "cache", "out"]:
        p.add_argument(k, type=Path)
    p.add_argument("--spatial", action="store_true")
    a = p.parse_args()
    run(a.data, a.cache, a.out, a.spatial)
