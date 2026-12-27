"""Fine-tune RetinaAI Spatial. Run from the extracted kit root."""

import argparse, json, zipfile, shutil
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from gpu.data import collect, choose, materialize
from gpu.fit import run
from tools.fetch_public import fetch
import tensorflow as tf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=Path("runs"))
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch", type=int)
    p.add_argument("--source", type=Path)
    a = p.parse_args()
    if not a.pilot and not tf.config.list_physical_devices("GPU"):
        raise SystemExit(
            "GPU required. Choose Runtime > Change runtime type > GPU and reconnect."
        )
    if a.work.exists() and (a.work / "trained/report.json").exists():
        raise SystemExit("Use a new work directory to preserve the completed run.")
    a.work.mkdir(parents=True, exist_ok=True)
    src = a.source or a.work / "sources"
    src.mkdir(exist_ok=True, parents=True)
    if not a.pilot and shutil.disk_usage(a.work).free < 21_000_000_000 and not a.source:
        raise SystemExit(
            "The complete preparation needs about 21 GB of free runtime space."
        )
    entries = json.loads(Path("gpu/sources.json").read_text())
    if a.pilot:
        entries = entries[:4]

    def get(r):
        fetch(src, r)
        print("Verified", r["name"], flush=True)

    with ThreadPoolExecutor(3) as executor:
        list(executor.map(get, entries))
    records, audit = collect(src, not a.pilot)
    expected = json.loads(Path("gpu/audit.json").read_text())
    if a.pilot:
        if audit["ddr"] != expected["ddr"]:
            raise ValueError("DDR split changed")
    elif audit != expected:
        raise ValueError("Input split changed")
    dest = a.work / "arrays"
    materialize(src, choose(records, a.pilot), dest, replay=not a.pilot)
    out = a.work / "trained"
    result = run(
        dest,
        Path("model/studies/spatial/grader.keras"),
        out,
        pilot=a.pilot,
        epochs=a.epochs or (2 if a.pilot else 8),
        batch=a.batch or (24 if a.pilot else 32),
    )
    (out / "input_audit.json").write_text(json.dumps(audit, indent=2))
    archive = a.work / "RetinaAI-trained.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in out.iterdir():
            if path.suffix in {".json", ".keras"}:
                z.write(path, path.name)
        z.write("gpu/sources.json", "sources.json")
        z.write("gpu/CREDITS.md", "CREDITS.md")
    print("Research outputs", archive)
    if not result["improved_validation"]:
        print(
            "Selection score did not improve over the original. Keep the original weights."
        )


if __name__ == "__main__":
    main()
