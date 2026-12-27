"""Re-evaluate both frozen graders. Requires the verified research input directory."""

from pathlib import Path
import sys, json, zipfile
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
import numpy as np, pyarrow.parquet as pq, cv2, tensorflow as tf
from scipy.special import softmax
from gpu.data import collect, resized, sha
from utils.validation import evaluate
from tools.fetch_public import verify

STUDIES = Path("model/studies")
# Positions flagged by the prior central green-channel detail check, after removing repeated files.
FLAGGED = [485, 486, 489, 490, 492, 1836, 1947, 2294]


def samples(root, rec):
    with zipfile.ZipFile(root / "ddr.zip") as z:
        for row in rec:
            if row[0] == "ddr":
                yield row, z.read(row[4])
    for f in sorted({r[4] for r in rec if r[0] == "eye"}):
        subset = {r[5]: r for r in rec if r[4] == f}
        i = 0
        for b in pq.ParquetFile(root / f).iter_batches(batch_size=32):
            for v in b.to_pylist():
                if i in subset:
                    yield subset.pop(i), v["image"]["bytes"]
                i += 1
        if subset:
            raise ValueError("Missing EyePACS rows")


def external(root):
    import pandas as pd

    for row in json.loads(Path("tools/public_sources.json").read_text()):
        if row["group"] == "fdr" and not verify(root / row["name"], row):
            raise ValueError(row["name"])
    table = pd.read_excel(root / "fdr.xlsx", usecols=["image_id", "classe"])
    with zipfile.ZipFile(root / "fdr.zip") as z:
        files = {Path(n).stem: n for n in z.namelist() if n.lower().endswith(".jpg")}
        if set(table.image_id) - set(files) != {"2T2SALA702"} or set(files) - set(
            table.image_id
        ) != {"2F993EP902(2)"}:
            raise ValueError("FDR26 changed")
        for r in table.itertuples():
            if r.image_id in files:
                yield ("fdr", "test", int(r.classe), None), z.read(files[r.image_id])


def decode(pair):
    r, raw = pair
    if r[0] == "fdr":
        image = cv2.imdecode(
            np.frombuffer(raw, np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        return tf.image.resize_with_pad(image[:, :, ::-1].copy(), 224, 224).numpy()
    if sha(raw) != r[3]:
        raise ValueError("Changed input")
    return tf.image.resize_with_pad(resized(raw), 224, 224).numpy().astype("uint8")


def main():
    root = Path(sys.argv[1])
    external_only = sys.argv[2] == "external"
    if external_only:
        stream = external(root)
    else:
        for row in json.loads(Path("gpu/sources.json").read_text())[:18]:
            if not verify(root / row["name"], row):
                raise ValueError(row["name"])
        rec, audit = collect(root)
        if audit != json.loads(Path("gpu/audit.json").read_text()):
            raise ValueError("Split mismatch")
        stream = samples(root, [r for r in rec if r[1] == "test"])
    names = ["pilot"] if external_only else ["spatial", "pilot"]
    nets = []
    temps = []
    for name in names:
        folder = STUDIES / name
        meta = json.loads((folder / "grader_metadata.json").read_text())
        if sha((folder / "grader.keras").read_bytes()) != meta["sha256"]:
            raise ValueError("Checksum")
        nets.append(tf.keras.models.load_model(folder / "grader.keras", compile=False))
        temps.append(meta["calibration_temperature"])
    enc = [net.get_layer("spatial_encoder") for net in nets]
    trunk = tf.keras.Model(enc[0].input, enc[0].get_layer("block6c_add").output)
    tails = [tf.keras.Model(e.get_layer("block6c_add").output, e.output) for e in enc]
    heads = [tf.keras.Sequential(m.layers[2:]) for m in nets]

    @tf.function(input_signature=[tf.TensorSpec((None, 224, 224, 3), tf.float32)])
    def score(x):
        feats = trunk(tf.concat([x, tf.reverse(x, [2])], 0), training=False)
        return [
            h(t(feats, training=False), training=False) for t, h in zip(tails, heads)
        ]

    probe = tf.random.uniform((2, 224, 224, 3), 0, 255, seed=91)
    for output, m in zip(score(probe), nets):
        np.testing.assert_allclose(output[:2], m(probe, training=False), atol=2e-5)
    print("Verified inference", flush=True)
    outputs = [[] for _ in nets]
    source = []
    labels = []
    with ThreadPoolExecutor(3) as pool:

        def read():
            rows = list(islice(stream, 24))
            return rows, pool.map(decode, rows)

        rows, arrays = read()
        while rows:
            x = np.asarray(list(arrays), dtype=np.float32)
            for r, _ in rows:
                labels.append(r[2])
                source.append(r[0])
            rows, arrays = read()
            for dst, p, t in zip(outputs, score(x), temps):
                z = np.mean(np.split(np.log(np.maximum(p.numpy(), 1e-15)), 2), axis=0)
                dst.append(softmax(z / t, axis=1))
            if len(labels) % 480 == 0:
                print(len(labels), flush=True)
    y = np.array(labels)
    s = np.array(source)
    report = {}
    for name, out in zip(names, outputs):
        probs = np.concatenate(out)
        report[name] = {}
        for src in sorted(set(source)):
            idx = np.flatnonzero(s == src)
            assert len(idx) == {"eye": 3442, "ddr": 3690, "fdr": 2999}[src]
            report[name][src] = evaluate(y[idx], probs[idx])
            if src == "ddr":
                ids = np.delete(idx, FLAGGED)
                report[name]["ddr_filtered"] = evaluate(y[ids], probs[ids])
        print(name, [(k, v["accuracy"]) for k, v in report[name].items()], flush=True)
    dest = STUDIES / "pilot" / ("external.json" if external_only else "heldout.json")
    dest.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
