"""Score frozen red-lesion methods on separate DDR test photographs."""

from pathlib import Path
import sys, json, cv2
from utils.fusion import ROOT, sha
from utils.local28 import OUT
from utils.candidates28 import verified
from utils.lesion_fusion import views, fuse
from utils.model_pipeline import load_model
from utils.red_lesions import CHANNELS
from tools.candidates28 import additional
from tools.select_views import metrics
from tools.lesion_review import counts
from tools.fetch_public import verify


def run(root):
    def read(p):
        return json.loads(p.read_text())

    files = read(OUT / "region_test.json")
    train = read(OUT / "sources.json") + read(Path("tools/public_sources.json"))
    hashes = {row["sha256"] for row in train}
    paths = []
    for item in files:
        path = root / Path(item["name"]).name
        assert verify(path, item)
        if path.suffix == ".jpg":
            assert item["sha256"] not in hashes
            hashes.add(item["sha256"])
            paths.append(path)
    assert paths
    netpath = ROOT / "detail/network.keras"
    assert sha(netpath) == read(ROOT / "detail/metrics.json")["sha256"]
    net = load_model(netpath)
    previous = read(ROOT / "detail/peak_review.json")
    fusion = read(ROOT / "fusion/lesions.json")
    cfg = read(OUT / "regions.json")
    scores = {k: {"Fusion": [], "Region": []} for k in CHANNELS}
    for j, path in enumerate(paths):
        x, y = additional(path)
        mean, peak = views(net, x)
        accepted = verified(x, mean, peak, OUT, cfg)
        for i, k in enumerate(CHANNELS):
            old = fuse(
                mean[:, :, i],
                peak[:, :, i],
                previous[k]["previous_rule"],
                previous[k]["rule"],
                fusion[k]["rule"],
            )
            for ver, z in [("Fusion", old), ("Region", accepted[k])]:
                scores[k][ver].append(counts(z, y[:, :, i]))
        print(j + 1, len(paths), flush=True)
    result = {k: {m: metrics(v) for m, v in rows.items()} for k, rows in scores.items()}
    print(result)
    (OUT / "ddr_regions.json").write_text(
        json.dumps(dict(n=len(paths), scores=result), indent=2)
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    run(Path(sys.argv[1]))
