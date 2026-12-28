"""Local research cache builder. Run only on vetted image archives outside the repo."""

import argparse, csv
import cv2, openpyxl
import sys, os, io, hashlib, zipfile, time
from pathlib import Path
import onnx, numpy as np, onnxruntime as ort, pyarrow.parquet as pq
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor

ort.disable_telemetry_events()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import private_inference as ai

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("root", type=Path)
cli.add_argument("--models", type=Path, default=ai.CACHE)
args = cli.parse_args()
root = args.root
m = onnx.load_from_string(
    ai.verify("grade.onnx", (args.models / "grade.onnx").read_bytes())
)
m.graph.output.append(
    onnx.helper.make_tensor_value_info(
        "StatefulPartitionedCall/concat_1:0", onnx.TensorProto.FLOAT, None
    )
)
opt = ort.SessionOptions()
opt.intra_op_num_threads = 1
sess = ort.InferenceSession(
    m.SerializeToString(), sess_options=opt, providers=["CPUExecutionProvider"]
)


def run(row):
    key, raw = row
    with Image.open(io.BytesIO(raw)) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        x = ImageOps.pad(im, (224, 224), method=Image.Resampling.LANCZOS, color="black")
        sha = hashlib.sha256(x.tobytes()).hexdigest()
        a = np.asarray(x, dtype=np.float32)
        b = np.asarray(x.convert("L").resize((16, 16)))
        sig = np.packbits(b > b.mean()).tobytes().hex()
        p, f = sess.run(None, {"pixels": a[None]})
        return key, sha, sig, p.ravel(), f.ravel()


def extract(n):
    p = root / (n + ".npz")
    if p.exists():
        return

    def rows():
        if n == "fdr":
            with zipfile.ZipFile(root / "Fundus_FDR26.zip") as z:
                for k in z.namelist():
                    if k.lower().endswith(
                        (".jpg", ".png", ".jpeg")
                    ) and not k.startswith("__"):
                        yield Path(k).stem, z.read(k)
        elif n == "idr":
            with zipfile.ZipFile(root / "grading.zip") as z:
                for k in z.namelist():
                    if k.lower().endswith(".jpg") and not k.startswith("__"):
                        yield ("train" if "Training" in k else "test") + Path(
                            k
                        ).stem, z.read(k)
        else:
            for batch in pq.ParquetFile(root / (n + ".parquet")).iter_batches(
                batch_size=15
            ):
                for v in batch.to_pylist():
                    yield v.get("image_id", v.get("image_hash")), v["image"]["bytes"]

    data = []
    start = time.time()
    from itertools import islice

    it = rows()
    with ThreadPoolExecutor(5) as ex:
        while group := list(islice(it, 50)):
            data.extend(ex.map(run, group))
            if len(data) % 250 == 0 or len(data) == 50:
                print(
                    n,
                    len(data),
                    data[0][-1].shape,
                    round(time.time() - start, 2),
                    flush=True,
                )
    np.savez(p, **dict(zip(["id", "sha", "sig", "p", "f"], map(np.array, zip(*data)))))


def labels(n):
    if n == "idr":
        y = {}
        with zipfile.ZipFile(root / "grading.zip") as z:
            for name in z.namelist():
                if name.endswith(".csv"):
                    reader = csv.reader(io.TextIOWrapper(z.open(name)))
                    for row in reader:
                        if row and row[0].startswith("IDRiD_"):
                            y[("train" if "Training" in name else "test") + row[0]] = (
                                int(row[1])
                            )
    elif n == "fdr":
        book = openpyxl.load_workbook(
            root / "metadata_classification_DR.xlsx", read_only=True
        )
        y = {str(r[0]): int(r[1]) for r in list(book.active.values)[1:] if r[0]}
        book.close()
    else:
        y = {
            r["image_hash"]: "ABCDE".index(r["answer"][0])
            for r in pq.read_table(
                root / (n + ".parquet"), columns=["image_hash", "answer"]
            ).to_pylist()
        }
    with np.load(root / (n + ".npz")) as d:
        keep = np.array([i in y for i in d["id"]])
        if not keep.all() and (n != "fdr" or sum(~keep) != 1):
            raise ValueError("Unexpected missing grade")
        cleaned = {k: d[k][keep] for k in d.files}
    if not keep.all():
        np.savez(root / (n + ".npz"), **cleaned)
    np.save(root / (n + ".npy"), np.array([y[i] for i in cleaned["id"]]))


def region_cache(p, session):
    a = Image.open(p).convert("RGB")
    maps = ai._tiles(session, a, False, raw_maps=True)
    m = np.zeros((512, 512), bool)
    for kind in ("MA", "HE"):
        path = p.with_name(p.stem + "_" + kind + ".tif")
        if not path.exists() and p.stem.startswith("IDRiD_") and kind == "HE":
            continue
        z = cv2.imread(str(path), 0)
        if z is None or z.shape != a.size[::-1]:
            raise ValueError("Missing or unaligned mask")
        m |= (
            cv2.resize((z > 0).astype("f"), (512, 512), interpolation=cv2.INTER_AREA)
            > 0
        )
    q = maps.reshape(512, 2, 512, 3, 2).max((1, 3))
    gray = np.asarray(a.resize((512, 512)))[:, :, 1]
    np.savez_compressed(p.with_suffix(".npz"), q=q, gray=gray, m=m)


for name in ("mess0", "mess1", "mess2", "mess3", "mess", "idr", "fdr"):
    extract(name)
    labels(name)
detail = ai.engine(ai.verify("detail.onnx", (args.models / "detail.onnx").read_bytes()))
for split in ("train", "val", "test"):
    for p in sorted((root / split).glob("*.jpg")):
        region_cache(p, detail)
