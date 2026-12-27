"""Build a private candidate cache from existing patch data and new DDR training masks."""

import cv2, numpy as np, sys, json
from pathlib import Path
from utils.red_lesions import red_input, CHANNELS
from utils.studies import ROOT
from utils.fusion import sha
from utils.candidates28 import proposals
from utils.lesion_fusion import views
from utils.model_pipeline import load_model
from tools.fetch_public import verify

cv2.setNumThreads(1)


def additional(path):
    im = cv2.imread(str(path))[:, :, ::-1]
    maps = []
    for tag, cut in [("MA", 16), ("HE", 64)]:
        m = cv2.imread(str(path.with_name(path.stem + "_" + tag + ".tif")), 0)
        assert im.shape[:2] == m.shape
        maps.append(
            cv2.resize(
                (m > 0).astype("uint8") * 255, (512, 512), interpolation=cv2.INTER_AREA
            )
            >= cut
        )
    return red_input(im), np.stack(maps, axis=-1)


def build(base, previous, extra, dest):
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ROOT / "detail/metrics.json").read_text())
    network = ROOT / "detail/network.keras"
    assert sha(network) == meta["sha256"]
    net = load_model(network)
    split = meta["split"]
    for part in ["val", "test", "train", "new"]:
        if part == "new":
            files = json.loads((ROOT / "local28/sources.json").read_text())
            for item in files:
                assert verify(extra / Path(item["name"]).name, item)
            split[part] = [
                "DDR_" + Path(item["name"]).stem
                for item in files
                if item["name"].endswith(".jpg")
            ]
            assert not set(split["new"]) & set(split["train"])
        for k in split[part]:
            target = dest / (k + ".npz")
            if target.exists():
                continue
            if part == "new":
                x, y = additional(extra / (k[4:] + ".jpg"))
            else:
                with np.load(base / (k + ".npz")) as d:
                    x, y = d["x"], d["common"] > 0
            if part in ("val", "test"):
                with np.load(previous / (k + ".npz")) as d:
                    mean, peak = d["mean"], d["peak"]
                    assert np.array_equal(y, d["y"])
            else:
                mean, peak = views(net, x)
            features = {}
            for i, tag in enumerate(CHANNELS):
                lab, feat = proposals(x, mean, peak, i)
                truth = y[:, :, i]
                hit = np.bincount(lab[truth], minlength=len(feat) + 1)[1:] > 0
                features["x" + str(i)] = feat
                features["y" + str(i)] = hit
                if part in ("val", "test"):
                    features["lab" + str(i)] = lab
                    features["ref" + str(i)] = truth
            np.savez_compressed(target, **features)
            print(part, k, flush=True)
    (dest / "split.json").write_text(json.dumps(split))


if __name__ == "__main__":
    build(*map(Path, sys.argv[1:]))
