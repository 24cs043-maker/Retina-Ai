"""Evaluate frozen models on an authorized, independent holdout. No network, no image export."""

import argparse, csv, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import private_inference as ai
from screening_pdf import flags, top


def ratio(n, d):
    return round(n / d, 6) if d else None


def metrics(m):
    totals = list(map(sum, m))
    hit = sum(m[i][i] for i in range(5))
    missed = sum(sum(r[:2]) for r in m[2:])
    fp = sum(sum(r[2:]) for r in m[:2])
    return dict(
        matrix_true_by_predicted=m,
        accuracy=ratio(hit, sum(totals)),
        recall_by_grade=[ratio(m[i][i], totals[i]) for i in range(5)],
        mild_as_no_dr=m[1][0],
        no_dr_as_disease=sum(m[0][1:]),
        missed_grade_2_or_higher=missed,
        false_positive_grade_2_or_higher=fp,
        sensitivity_2_plus=ratio(sum(totals[2:]) - missed, sum(totals[2:])),
        specificity_2_plus=ratio(sum(totals[:2]) - fp, sum(totals[:2])),
    )


def evaluate(samples):
    matrices = {
        name: [[0] * 5 for _ in range(5)]
        for name in (
            "consensus",
            "mild_review",
            "highest_signal",
            "clear_agreement_only",
        )
    }
    rejected = [0] * 5
    uncertain = [0] * 5
    total = 0
    for actual, result in samples:
        total += 1
        if result is None:
            rejected[actual] += 1
            continue
        a, b = top(result["scores"]), top(result["review"])
        for name, predicted in zip(matrices, (a, b, max(a, b))):
            matrices[name][actual][predicted] += 1
        if flags(result):
            uncertain[actual] += 1
        else:
            matrices["clear_agreement_only"][actual][a] += 1
    if not total:
        raise ValueError("No cases in manifest")
    accepted = total - sum(rejected)
    return dict(
        submitted=total,
        accepted=accepted,
        technical_rejections_by_grade=rejected,
        inconclusive_by_grade=uncertain,
        accepted_fraction=ratio(accepted, total),
        clear_fraction_of_all=ratio(accepted - sum(uncertain), total),
        results={name: metrics(m) for name, m in matrices.items()},
    )


def samples(csv_file, model):
    seen = set()
    with csv_file.open(encoding="utf-8-sig", newline="") as f:
        for line, row in enumerate(csv.DictReader(f), 2):
            gt = int(row["grade"])
            file = (csv_file.parent / row["image"]).resolve()
            if (
                gt not in range(5)
                or not file.is_relative_to(csv_file.parent)
                or not file.is_file()
            ):
                raise ValueError(f"Invalid case on row {line}")
            if file.stat().st_size > 12 * 1024**2:
                yield gt, None
                continue
            raw = file.read_bytes()
            digest = hashlib.sha256(raw).digest()
            if digest in seen:
                raise ValueError(f"Repeated image on row {line}")
            seen.add(digest)
            try:
                result = ai.grade(model, ai.decode(raw))
            except ValueError:
                result = None
            yield gt, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest",
        type=Path,
        help="CSV with image,grade. Images beneath CSV directory. Grades 0 to 4.",
    )
    args = parser.parse_args()
    model, _ = ai.load({})
    print(json.dumps(evaluate(samples(args.manifest.resolve(), model)), indent=2))
