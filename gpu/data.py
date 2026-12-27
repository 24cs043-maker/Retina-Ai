"""Public research inputs. No clinic database or live app configuration is read."""

from pathlib import Path
from collections import Counter
import json, hashlib, zipfile, csv, io, re, random
import cv2, numpy as np

cv2.setNumThreads(1)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def collect(root, eye=True):
    import pyarrow.parquet as pq

    records = []
    with zipfile.ZipFile(root / "ddr.zip") as z:
        table = {
            r["id_code"]: int(r["diagnosis"])
            for r in csv.DictReader(io.StringIO(z.read("DR_grading.csv").decode()))
        }
        if len(table) != 12522:
            raise ValueError("Unexpected DDR revision")
        images = {Path(n).name: n for n in z.namelist() if n.endswith(".jpg")}
        seen = set()
        for src, split in [("train", "train"), ("valid", "val"), ("test", "test")]:
            for line in (root / (src + ".txt")).read_text().splitlines():
                name, label = line.split()
                label = int(label)
                if label == 5:
                    continue
                if name in seen or table.get(name) != label or label not in range(5):
                    raise ValueError("DDR label mismatch")
                seen.add(name)
                loc = images[name]
                records.append(("ddr", split, label, sha(z.read(loc)), loc, 0, ""))
        if set(table) != seen:
            raise ValueError("DDR coverage mismatch")
    if eye:
        for i in range(14):
            f = f"eye{i:02}.parquet"
            count = 0
            for batch in pq.ParquetFile(root / f).iter_batches(batch_size=32):
                for row in batch.to_pylist():
                    im = row["image"]
                    match = re.fullmatch(r"(\d+)_(left|right)\.jpe?g", im["path"], re.I)
                    if not match:
                        raise ValueError("Missing EyePACS grouping key")
                    patient = match[1]
                    bucket = int(sha(("retina23:" + patient).encode())[:8], 16) % 100
                    part = "train" if bucket < 80 else "val" if bucket < 90 else "test"
                    y = int(row["label_code"])
                    if y not in range(5):
                        raise ValueError("Invalid grade")
                    records.append(
                        ("eye", part, y, sha(im["bytes"]), f, count, patient)
                    )
                    count += 1
            print("Read", f, count, flush=True)
        if len(records) != 12522 + 35108:
            raise ValueError("EyePACS coverage mismatch")
    hashes = Counter(row[3] for row in records)
    unique = [r for r in records if hashes[r[3]] == 1]
    summary = {
        "raw": len(records),
        "duplicate_occurrences_excluded": len(records) - len(unique),
    }
    for src in ["ddr", "eye"] if eye else ["ddr"]:
        summary[src] = {}
        for part in ["train", "val", "test"]:
            rows = [r for r in unique if r[:2] == (src, part)]
            summary[src][part] = {
                "n": len(rows),
                "grades": np.bincount([r[2] for r in rows], minlength=5).tolist(),
            }
            if src == "eye":
                summary[src][part]["groups"] = len({r[-1] for r in rows})
    print(json.dumps(summary, indent=2), flush=True)
    return unique, summary


def choose(records, small=False):
    if not small:
        return records
    rng = random.Random(718)
    rows = []
    for group, n in [("train", 1536), ("val", 384)]:
        pool = [r for r in records if r[1] == group and r[0] == "ddr"]
        rows.extend(rng.sample(pool, n))
    return rows


def resized(raw):
    a = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError("Invalid JPEG")
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB)


def materialize(root, records, dest, replay=False):
    """Write 224-pixel padded RGB arrays in mapped files, preserving image/label alignment."""
    import pyarrow.parquet as pq
    import tensorflow as tf

    dest.mkdir(parents=True, exist_ok=True)
    total = len(records) + (4287 if replay else 0)
    x = np.lib.format.open_memmap(
        dest / "photos.npy", mode="w+", dtype=np.uint8, shape=(total, 224, 224, 3)
    )
    y = np.array([r[2] for r in records], dtype="int32")
    meta = np.array([r[:2] for r in records])

    def write(idx, raw):
        if sha(raw) != records[idx][3]:
            raise ValueError("Source changed during preparation")
        image = resized(raw)
        x[idx] = tf.cast(tf.image.resize_with_pad(image, 224, 224), tf.uint8).numpy()

    indices = {}
    with zipfile.ZipFile(root / "ddr.zip") as z:
        for i, r in enumerate(records):
            if r[0] == "ddr":
                write(i, z.read(r[4]))
            else:
                indices.setdefault(r[4], {})[r[5]] = i
    for name, lookup in indices.items():
        index = 0
        for batch in pq.ParquetFile(root / name).iter_batches(batch_size=32):
            for row in batch.to_pylist():
                if index in lookup:
                    write(lookup[index], row["image"]["bytes"])
                index += 1
        if index <= max(lookup):
            raise ValueError("Missing rows")
        print("Decoded", name, flush=True)
    if replay:
        from gpu.replay import sources

        offset = len(records)
        for name, part, images, labels in sources(root):
            end = offset + len(labels)
            x[offset:end] = images
            meta = np.concatenate([meta, np.array([(name, part)] * len(labels))])
            y = np.concatenate([y, labels])
            offset = end
        if offset != total:
            raise ValueError("Incorrect number of replay examples")
    x.flush()
    np.savez(dest / "splits.npz", y=y, meta=meta)
