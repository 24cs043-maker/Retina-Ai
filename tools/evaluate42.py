"""CPU evaluation of frozen web models on private, independently labelled images."""

import argparse, csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import label
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import private_inference as ai
from tools.evaluate33 import evaluate, ratio


def lesion_counts(reference, candidates):
    """Score connected regions once each, using one-to-one overlap on 512 x 512."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    r, n = label(reference, np.ones((3, 3)))
    p, m = label(candidates, np.ones((3, 3)))
    valid = (p > 0) & (r > 0)
    graph = csr_matrix(
        (np.ones(valid.sum()), (r[valid] - 1, p[valid] - 1)), shape=(n, m)
    )
    pairs = (
        maximum_bipartite_matching(graph, perm_type="column")
        if n and m
        else np.full(n, -1)
    )
    tiny = np.bincount(r.ravel())[1:] <= 6
    matched = int((pairs >= 0).sum())
    return np.array(
        [n, matched, m - matched, int(tiny.sum()), int(((pairs >= 0) & tiny).sum())]
    )


def local(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(
            "Manifest entries must be local files under the manifest directory"
        )
    return path


def summary(counts):
    true, hit, extra, tiny, tiny_hit = map(int, counts)
    return dict(
        annotations=true,
        matched=hit,
        unmatched_candidates=extra,
        precision=ratio(hit, hit + extra),
        recall=ratio(hit, true),
        tiny_annotated=tiny,
        tiny_matched=tiny_hit,
        tiny_recall=ratio(tiny_hit, tiny),
    )


def run(manifest, exclude=None):
    model, detail = ai.load({})
    root = manifest.parent
    blocked = set(exclude.read_text().splitlines()) if exclude else set()
    patients = set()
    seen = set()
    samples = []
    counts = np.zeros(5, dtype=np.int64)
    annotated = used = 0
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for line, item in enumerate(csv.DictReader(f), 2):
            actual = int(item["grade"])
            person = item["patient_id"].strip()
            if not person or person in blocked or actual not in range(5):
                raise ValueError(
                    f"Missing or overlapping participant or invalid grade on row {line}"
                )
            patients.add(person)
            path = local(root, item["image"])
            mask_path = item.get("red_mask", "").strip()
            if mask_path:
                annotated += 1
            if path.stat().st_size > 12 * 1024**2:
                samples.append((actual, None))
                continue
            raw = path.read_bytes()
            try:
                im = ai.decode(raw)
                digest = hashlib.sha256(im.tobytes()).digest()
                result = ai.grade(model, im)
            except ValueError:
                digest = hashlib.sha256(raw).digest()
                result = None
            if digest in seen:
                raise ValueError(f"Duplicate image on row {line}")
            seen.add(digest)
            samples.append((actual, result))
            if result and mask_path and min(im.size) >= 768:
                with Image.open(local(root, mask_path), formats=["PNG"]) as mask:
                    if mask.size != (512, 512) or mask.mode not in ("1", "L"):
                        raise ValueError(
                            f"Expected aligned 512 x 512 grayscale mask on row {line}"
                        )
                    reference = np.asarray(mask) > 0
                candidates = ai.candidate_masks(detail, im).any(axis=2)
                # Any foreground pixel in a 2x3 cell preserves a tiny candidate.
                candidates = candidates.reshape(512, 2, 512, 3).any(axis=(1, 3))
                counts += lesion_counts(reference, candidates)
                used += 1
    report = evaluate(samples)
    report.update(
        participants=len(patients),
        development_ids_checked=bool(exclude),
        mask_rows=annotated,
        mask_rows_evaluated=used,
        red_spot_union=summary(counts),
    )
    for row in report["results"].values():
        m = row["matrix_true_by_predicted"]
        row["exact_hits_per_submission"] = ratio(
            sum(m[i][i] for i in range(5)), len(samples)
        )
        row["mild_precision"] = ratio(m[1][1], sum(r[1] for r in m))
        row["normal_false_positive_rate"] = ratio(sum(m[0][1:]), sum(m[0]))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--development-ids",
        type=Path,
        required=True,
        help="One pseudonymous train/validation participant ID per line",
    )
    args = parser.parse_args()
    if not args.development_ids.read_text().strip():
        parser.error("A nonempty exclusion list is required")
    print(json.dumps(run(args.manifest.resolve(), args.development_ids), indent=2))
