"""Prepare aligned IDRiD and DDR photographs, native masks and Baseline comparison labels."""

from pathlib import Path
from io import BytesIO
import json
import cv2, numpy as np, pyarrow.parquet as pq
from PIL import Image
from utils.red_lesions import WIDTH, HEIGHT, red_input
from utils.studies import card

cv2.setNumThreads(1)


def prepare(source, cache):
    cache.mkdir(parents=True, exist_ok=True)
    parts = card("lesions")["split"]
    index = {k: [] for k in parts}

    def add(name, group, im, ms):
        path = cache / (name + ".npz")
        if path.exists():
            raise FileExistsError("Use a fresh cache")
        assert all(im.shape[:2] == m.shape for m in ms)

        def mask(m, size, cutoff):
            return (
                cv2.resize(
                    (m > 0).astype("uint8") * 255, size, interpolation=cv2.INTER_AREA
                )
                >= cutoff
            )

        label = np.stack(
            [mask(m, (WIDTH, HEIGHT), t) for m, t in zip(ms, [64, 100])], axis=-1
        ).astype("uint8")
        common = np.stack(
            [mask(m, (512, 512), t) for m, t in zip(ms, [16, 64])], axis=-1
        ).astype("uint8")
        np.savez(path, x=red_input(im), y=label, common=common)
        index[group].append(name)

    for f in sorted(source.glob("ID_*.parquet")):
        for b in pq.ParquetFile(f).iter_batches(batch_size=1):
            row = b.to_pylist()[0]
            name = row["image_id"]
            group = next(k for k, v in parts.items() if name in v)

            def read(field, mode):
                with Image.open(BytesIO(row[field]["bytes"])) as im:
                    return np.asarray(im.convert(mode))

            add(
                name,
                group,
                read("image", "RGB"),
                [read("mask_" + key, "L") for key in ["MA", "HE"]],
            )
        print(f.name, flush=True)
    assert index == parts
    for img in sorted((source / "ddr").glob("*.jpg")):
        m = [img.with_name(img.stem + "_" + k + ".tif") for k in ["MA", "HE"]]
        if all(p.exists() for p in m):
            add(
                "DDR_" + img.stem,
                "train",
                cv2.imread(str(img))[:, :, ::-1],
                [cv2.imread(str(p), 0) for p in m],
            )
    print({k: len(v) for k, v in index.items()}, flush=True)
    (cache / "split.json").write_text(json.dumps(index, indent=2))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    prepare(args.source, args.cache)
