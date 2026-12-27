"""Run from the project root with python -m tools.study."""

import argparse
import json
from pathlib import Path
import pandas as pd
from utils.model_pipeline import (
    load_dataset,
    train_dr_model,
    load_model,
    _make_dataset,
    _collect_dataset_predictions,
    calibrate_predictions,
    apply_temperature_calibration,
)
from utils.validation import evaluate
from utils.imaging import digest
from config import MODEL_PATH, DR_CLASSES


def check_groups(a, b):
    if {r["group_id"] for r in a} & {r["group_id"] for r in b}:
        raise ValueError("Overlapping patient groups across partitions.")
    if {digest(r["image_path"]) for r in a} & {digest(r["image_path"]) for r in b}:
        raise ValueError("Identical files across partitions.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["train", "evaluate"])
    p.add_argument("manifest")
    p.add_argument("--model", type=Path, default=MODEL_PATH)
    p.add_argument("--training-manifest")
    p.add_argument("--calibration")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=20)
    a = p.parse_args()
    records = load_dataset(a.manifest)
    if len({digest(r["image_path"]) for r in records}) != len(records):
        raise ValueError("Remove repeated images before running this study.")
    if a.mode == "train":
        a.output.mkdir(parents=True, exist_ok=False)
        print(
            train_dr_model(a.manifest, epochs=a.epochs, output_dir=a.output)[
                "model_path"
            ]
        )
        return
    train = load_dataset(a.training_manifest) if a.training_manifest else []
    if train:
        check_groups(train, records)
    cal = load_dataset(a.calibration) if a.calibration else []
    if cal:
        check_groups(cal, records)
        if train:
            check_groups(train, cal)
    model = load_model(a.model)
    if tuple(model.input_shape[1:]) != (224, 224, 3):
        raise ValueError("Study runner supports 224x224 RGB graders only.")

    def infer(items):
        return _collect_dataset_predictions(model, _make_dataset(items, 8, False))

    t = calibrate_predictions(*infer(cal)) if cal else 1.0
    probabilities, y = infer(records)
    values = [apply_temperature_calibration(row, t) for row in probabilities]
    result = evaluate(y, values)
    result.update(
        model_sha256=digest(a.model),
        test_manifest_sha256=digest(a.manifest),
        independent_of_training_checked=bool(train),
        calibration_temperature=t if cal else None,
    )
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "evaluation.json").write_text(json.dumps(result, indent=2))
    frame = pd.DataFrame(values, columns=["p" + str(i) for i in range(5)])
    frame.insert(0, "label", y)
    frame.to_csv(a.output / "scores.csv", index=False)
    if cal:
        (a.output / "calibrated_metadata.json").write_text(
            json.dumps(
                dict(
                    sha256=digest(a.model),
                    classes=DR_CLASSES,
                    calibration_temperature=t,
                    calibration_manifest_sha256=digest(a.calibration),
                ),
                indent=2,
            )
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
