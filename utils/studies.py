"""Load checksum-verified training artifacts for explicitly selected research modes."""

from utils.language import tr
import json
import numpy as np
import cv2
from config import MODEL_DIR
from utils.imaging import digest, cached_model, overlay, jpeg

ROOT = MODEL_DIR / "studies"
GRADER = ROOT / "retina/grader.keras"
MIXED = ROOT / "mixed/grader.keras"
MULTI = ROOT / "multi/grader.keras"
PILOT = ROOT / "pilot/grader.keras"
SPATIAL = ROOT / "spatial/grader.keras"
COLORS = {
    "Vessels": (35, 240, 202),
    "Microaneurysms": (255, 95, 210),
    "Haemorrhages": (255, 75, 87),
    "Hard exudates": (255, 205, 60),
    "Soft exudates": (100, 158, 255),
    "Optic disc": (60, 230, 255),
    "Optic cup": (255, 202, 40),
}


def card(name):
    return json.loads((ROOT / name / "metrics.json").read_text())


def predict_mask(im, task):
    data = card(task)
    path = ROOT / task / "network.keras"
    if digest(path) != data["sha256"]:
        raise ValueError("Unexpected segmentation weights.")
    net = cached_model(path, data["sha256"])
    dim = data["size"]
    x = cv2.resize(
        np.asarray(im.convert("RGB")), (dim, dim), interpolation=cv2.INTER_AREA
    )
    raw = net(x[None].astype("float32"), training=False).numpy()[0]
    if raw.shape != (dim, dim, len(data["channels"])) or not np.isfinite(raw).all():
        raise ValueError("Invalid study network response.")
    masks = {}
    for i, name in enumerate(data["channels"]):
        cutoff = data["test"][name]["threshold"]
        masks[name] = cv2.resize(
            (raw[:, :, i] >= cutoff).astype("uint8"),
            im.size,
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
    return masks, data


def detail_masks(source, size, review=None, fused=None, regions=None, patch=None):
    from utils.red_lesions import red_input, infer, project, CHANNELS

    meta = card("detail")
    path = ROOT / "detail/network.keras"
    if digest(path) != meta["sha256"] or meta["channels"] != CHANNELS:
        raise ValueError("Unexpected detail model or label order.")
    x = red_input(np.asarray(source.convert("RGB")))
    net = cached_model(path, meta["sha256"])
    native = infer(net, x)
    scores = project(native)
    if fused is not None or regions is not None:
        from utils.lesion_fusion import views, fuse

        combined = json.loads((ROOT / "fusion/lesions.json").read_text())
        mean, peak = views(net, x, native)
        if regions is not None:
            from utils.candidates28 import verified

            folder = ROOT / "local28"
            cfg = json.loads((folder / "regions.json").read_text())
            regions.update(verified(x, mean, peak, folder, cfg))
            if patch is not None:
                from utils.regions30 import infer_candidates

                patch["extra"] = {}
                patch["masks"], patch["points"] = infer_candidates(
                    x, mean, peak, supplemental=patch["extra"], baseline=regions
                )
                from utils.verify31 import review as recheck

                patch["extended"] = {}
                patch["checked"] = recheck(
                    x, mean, peak, patch["extra"], patch["extended"]
                )
    if scores.shape != (512, 512, 2) or not np.isfinite(scores).all():
        raise ValueError("Invalid red lesion map.")
    from utils.red_lesions import filter_regions, peak_regions

    if review is not None or fused is not None:
        rules = json.loads((ROOT / "detail/peak_review.json").read_text())

    sizes = json.loads((ROOT / "detail/filter.json").read_text())["minimum_area"]
    masks = {}
    unfiltered = {}
    for i, label in enumerate(CHANNELS):
        selected = scores[:, :, i] >= meta["test"][label]["threshold"]
        unfiltered[label] = cv2.resize(
            selected.astype("uint8"), size, interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        if review is not None and rules[label]["rule"] != rules[label]["previous_rule"]:
            alternate = peak_regions(scores[:, :, i], **rules[label]["rule"])
            review[label] = cv2.resize(
                alternate.astype("uint8"), size, interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        if fused is not None:
            mask = fuse(
                mean[:, :, i],
                peak[:, :, i],
                rules[label]["previous_rule"],
                rules[label]["rule"],
                combined[label]["rule"],
            )
            fused[label] = cv2.resize(
                mask.astype("uint8"), size, interpolation=cv2.INTER_NEAREST
            ).astype(bool)
        selected = filter_regions(selected, sizes[label])
        masks[label] = cv2.resize(
            selected.astype("uint8"), size, interpolation=cv2.INTER_NEAREST
        ).astype(bool)
    return masks, meta, unfiltered


def render_study(view, result, source=None, fusion=False, verify=False, patch30=False):
    merged = view.copy()
    result.update(areas={}, named=True, cutoffs={}, study_models={})
    from utils.red_lesions import CHANNELS

    tasks = ["vessels", "lesions"]
    if source is not None and min(source.size) >= 768:
        tasks.append("detail")
    else:
        result["warnings"].append(
            "Red lesion maps skipped. The shorter side must be at least 768 pixels for this research mode."
        )
    for task in tasks:
        if task == "detail":
            review = {}
            fused = {} if fusion else None
            regions = {} if verify else None
            patch = {}
            masks, meta, unfiltered = detail_masks(
                source,
                view.size,
                review,
                fused,
                regions,
                **({"patch": patch} if patch30 else {}),
            )
            if patch:
                result["recheck_counts"] = {}
                checked = view.copy()
                for name, z in patch.get("checked", {}).items():
                    n, _, st, _ = cv2.connectedComponentsWithStats(
                        z.astype("uint8"), connectivity=8
                    )
                    result["recheck_counts"][name] = dict(
                        total=int(n - 1), tiny=int((st[1:, 4] <= 6).sum())
                    )
                    up = cv2.resize(
                        z.astype("uint8"), view.size, interpolation=cv2.INTER_NEAREST
                    )
                    checked = overlay(checked, up, COLORS[name])
                    result["layers"][name + " · Refined recheck"] = jpeg(
                        overlay(view, up, COLORS[name])
                    )
                for name, z in patch.get("extended", {}).items():
                    up = cv2.resize(
                        z.astype("uint8"), view.size, interpolation=cv2.INTER_NEAREST
                    )
                    result["layers"][name + " · Refined Extended"] = jpeg(
                        overlay(view, up, COLORS[name])
                    )
                if result["recheck_counts"]:
                    result["layers"]["Refined recheck"] = jpeg(checked)
                    result["study_models"]["Refined recheck"] = digest(
                        ROOT / "v31/review.json"
                    )[:12]
                result["patch_points"] = patch["points"]
                result["patch_counts"] = {}
                result["tiny_review"] = {}
                review_image = view.copy()
                for name, z in patch["extra"].items():
                    n, _, st, _ = cv2.connectedComponentsWithStats(
                        z.astype("uint8"), connectivity=8
                    )
                    result["tiny_review"][name] = dict(
                        total=int(n - 1), tiny=int((st[1:, 4] <= 6).sum())
                    )
                    up = cv2.resize(
                        z.astype("uint8"), view.size, interpolation=cv2.INTER_NEAREST
                    )
                    result["layers"][name + " · Patch Tiny review"] = jpeg(
                        overlay(view, up, COLORS[name])
                    )
                    review_image = overlay(review_image, up, COLORS[name])
                result["layers"]["Patch Tiny review"] = jpeg(review_image)
                result["study_models"]["Tiny review"] = digest(ROOT / "v30/tiny.json")[
                    :12
                ]
                both30 = view.copy()
                for name, z in patch["masks"].items():
                    n, _, st, _ = cv2.connectedComponentsWithStats(
                        z.astype("uint8"), connectivity=8
                    )
                    result["patch_counts"][name] = dict(
                        total=int(n - 1), tiny=int((st[1:, 4] <= 6).sum())
                    )
                    up = cv2.resize(
                        z.astype("uint8"), view.size, interpolation=cv2.INTER_NEAREST
                    )
                    result["layers"][name + " · Local patches"] = jpeg(
                        overlay(view, up, COLORS[name])
                    )
                    both30 = overlay(both30, up, COLORS[name])
                result["layers"]["Red patches"] = jpeg(both30)
                result["study_models"]["Local patches"] = digest(
                    ROOT / "v30/regions.json"
                )[:12]
                result["warnings"].append(
                    "Patch candidate maps contain false marks and misses. Scores rank marks within the model and are not probabilities of disease."
                )
            if regions:
                both = view.copy()
                counts = {}
                for label, mask in regions.items():
                    n, _, stats, _ = cv2.connectedComponentsWithStats(
                        mask.astype("uint8"), connectivity=8
                    )
                    counts[label] = {
                        "total": int(n - 1),
                        "tiny": int((stats[1:, 4] <= 6).sum()),
                    }
                    enlarged = cv2.resize(
                        mask.astype("uint8"), view.size, interpolation=cv2.INTER_NEAREST
                    )
                    result["layers"][label + " · Region candidates"] = jpeg(
                        overlay(view, enlarged, COLORS[label])
                    )
                    both = overlay(both, enlarged, COLORS[label])
                result["region_counts"] = counts
                result["layers"]["Region red lesion candidates"] = jpeg(both)
                result["study_models"]["candidate verifier"] = digest(
                    ROOT / "local28/regions.json"
                )[:12]
                result["warnings"].append(
                    "Region shows unconfirmed regions. Their counts are separate from grading and from the Spatial area table. Check for both missed lesions and false marks."
                )
            if fused:
                both = view.copy()
                for label, m in fused.items():
                    result["layers"][label + " · Fusion four views"] = jpeg(
                        overlay(view, m, COLORS[label])
                    )
                    both = overlay(both, m, COLORS[label])
                result["layers"]["Fusion red lesions · four views"] = jpeg(both)
                result["study_models"]["four views"] = digest(
                    ROOT / "fusion/lesions.json"
                )[:12]
                result["warnings"].append(
                    "Four-view maps are separate. They produced fewer false marks but missed more lesions overall on the 27-image research test. The standard Combined layer and area table retain the original Spatial masks."
                )
            for label, m in review.items():
                result["layers"][label + " · Pilot small-region review"] = jpeg(
                    overlay(view, m, COLORS[label])
                )
            if review:
                result["warnings"].append(
                    "Small-region review uses an alternative threshold and peak filter. These experimental layers are separate from the combined mask and grade. False marks and misses are possible."
                )
            result["warnings"].append(
                "Combined and area values use size-filtered red lesion masks. Select an unfiltered layer to see smaller marks, including more false positives."
            )
            for label, m in unfiltered.items():
                result["layers"][label + " · unfiltered"] = jpeg(
                    overlay(view, m, COLORS[label])
                )
        else:
            masks, meta = predict_mask(view, task)
        if task == "lesions":
            for label in CHANNELS:
                masks.pop(label, None)
        result["study_models"][task] = meta["sha256"][:12]
        for label, m in masks.items():
            result["areas"][label] = float(m.mean())
            result["cutoffs"][label] = meta["test"][label]["threshold"]
            result["layers"][label + " · research"] = jpeg(
                overlay(view, m, COLORS[label])
            )
            merged = overlay(merged, m, COLORS[label])
    result["seg_version"] = " / ".join(result["study_models"].values())
    result["layers"]["Combined"] = jpeg(merged)
    result["warnings"].append(
        "Red lesion detection can miss lesions and mark healthy pixels. Use only for error analysis. Area fractions are pixel coverage only. Do not infer absence or severity from them."
    )


def studies_page():
    import pandas as pd
    import streamlit as st
    from utils.ui import user
    from utils.workflow import audit
    from utils.imaging import decode

    st.title(tr("Training results"))
    st.caption("RetinaAI V1.0   /   Public research benchmarks")
    from utils.benchmarks30 import results_page as release30

    release30()
    from utils.benchmarks22 import results_page

    from utils.benchmarks23 import results_page as pilot_results

    from utils.benchmarks24 import results_page as combined_results

    from utils.benchmarks28 import results_page as cpu_results

    cpu_results()
    combined_results()
    pilot_results()
    results_page()
    st.divider()
    st.subheader("Archived Baseline studies")
    res = json.loads((ROOT / "retina/comparison.json").read_text())
    meta = json.loads((ROOT / "retina/grader_metadata.json").read_text())
    a, b, c = st.columns(3)
    a.metric("RetinaMNIST+ training", "1,080")
    b.metric("Validation images", "120")
    c.metric("Test images", "400")
    st.subheader("Five-grade comparison")
    st.write(
        "Both classifiers saw the same 400 RetinaMNIST+ test images. The original model's training provenance is unknown. Patient-level separation cannot be verified from this archive."
    )
    selected = st.radio(
        "Population", ["All images", "Passed both common filters"], horizontal=True
    )
    keys = (
        ["original", "research"]
        if selected == "All images"
        else ["original_after_common_filters", "research_after_common_filters"]
    )
    subset = [res[k] for k in keys]
    metrics = {
        "n": "Images",
        "accuracy": "Five-grade accuracy",
        "sensitivity": "Sensitivity, grades 2–4",
        "specificity": "Specificity, grades 0–1",
        "roc_auc": "ROC AUC",
        "quadratic_kappa": "Quadratic kappa",
        "ece": "Calibration error",
        "brier": "Brier score",
    }
    st.table(
        pd.DataFrame(
            {
                name: {
                    label: str(r[k]) if k == "n" else f"{r[k]:.3f}"
                    for k, label in metrics.items()
                }
                for name, r in zip(["Original", "New research model"], subset)
            }
        )
    )
    st.caption(
        "The binary comparison uses a combined grade 2–4 score ≥ 0.50. Grade labels use the largest individual class score. The research classifier uses an ImageNet EfficientNetB0 backbone and a newly trained five-class head."
    )
    from config import DR_CLASSES

    st.write(
        "**New model confusion matrix** · rows are reference labels and columns are top predictions."
    )
    st.dataframe(
        pd.DataFrame(
            subset[1]["confusion_matrix"], index=DR_CLASSES, columns=DR_CLASSES
        )
    )
    st.warning(
        "Independent clinical validation is pending. The new model missed 42 of 180 grade 2–4 test images at the binary threshold. The original classifier remains the default."
    )
    st.caption(
        f"Of 400 test images, {res['both_pass']} passed quality and fundus checks. {res['all_three_pass']} also passed the optional reference-distance check."
    )
    with st.expander("Model selection and calibration"):
        st.json(meta)
        st.json(res)
    st.subheader("Transfer to IDRiD")
    both = json.loads((ROOT / "mixed/comparison.json").read_text())
    table = []
    per_grade = []
    for group, cohort in [
        (
            "RetinaMNIST+ · 400",
            dict(
                original=res["original"],
                research=res["research"],
                mixed=both["retina"]["mixed"],
            ),
        ),
        ("IDRiD · 102", both["idrid"]),
    ]:
        for key, model_name in [
            ("original", "Original"),
            ("research", "Retina only"),
            ("mixed", "Mixed"),
        ]:
            d = cohort[key]
            matrix = np.asarray(d["confusion_matrix"])
            for i, grade in enumerate(DR_CLASSES):
                n = int(matrix[i].sum())
                per_grade.append(
                    dict(
                        Benchmark=group,
                        Model=model_name,
                        Grade=grade,
                        Images=n,
                        Predicted=int(matrix[:, i].sum()),
                        Correct=int(matrix[i, i]),
                        Recall=float(matrix[i, i] / n) if n else None,
                    )
                )
            table.append(
                {
                    "Benchmark": group,
                    "Model": model_name,
                    "Accuracy": d["accuracy"],
                    "Sensitivity": d["sensitivity"],
                    "Specificity": d["specificity"],
                    "AUC": d["roc_auc"],
                    "Kappa": d["quadratic_kappa"],
                }
            )
    st.dataframe(pd.DataFrame(table).round(4), hide_index=True)
    with st.expander("Errors by grade"):
        frame = pd.DataFrame(per_grade)
        st.caption(
            "Images counts reference labels. Predicted counts all assignments to that grade. Recall is the fraction of reference labels correctly graded."
        )
        st.dataframe(frame.round(4), hide_index=True)
        st.download_button(
            "Download grade counts", frame.to_csv(index=False), "grade_comparison.csv"
        )
    st.caption(
        "The combined model used 1,409 images for training and 193 for validation."
    )
    st.caption(
        "Grader-only comparison. All 12 occurrences from six duplicate image pairs were removed from IDRiD. The mixed model was developed after seeing the first model’s poor transfer results. These exploratory scores require replication on untouched data."
    )
    st.warning(
        "The mixed model assigned no IDRiD test image to grade 1. The Retina-only classifier performed poorly on IDRiD. Neither classifier is suitable for clinical decisions."
    )
    with st.expander("Separate tabular benchmark"):
        row = json.loads((ROOT / "uci.json").read_text())
        st.write(
            f"UCI Debrecen · {row['train']} training rows and {row['test']} held-out rows. AUC {row['roc_auc']:.3f}. These are numerical features, separate from the photograph classifiers."
        )
    st.subheader("Segmentation studies")
    st.caption(
        "Micro-averaged pixel overlap across the held-out images at the training resolution. Thresholds were selected only on validation images. Disc and cup results apply to centred crops."
    )
    for name in ["vessels", "lesions", "disc"]:
        item = card(name)
        with st.expander(
            item["dataset"] + " · " + str(len(item["split"]["test"])) + " test images"
        ):
            st.table(pd.DataFrame(item["test"]).T.round(3))
            st.line_chart(
                pd.DataFrame(item["history"]), x="epoch", y="validation_macro_dice"
            )
            st.caption(
                "Training / validation / test counts   "
                + " / ".join(str(len(v)) for v in item["split"].values())
            )
    st.warning(
        "Microaneurysm and haemorrhage masks had very low overlap with annotations. Use these layers only for error analysis."
    )
    if st.session_state.role != "Analyst":
        st.subheader("Optic disc and cup inspection")
        st.caption(
            "Use only an authorized, de-identified square crop centred on the optic disc at a scale similar to HRF-Seg+. No clinical measurements are inferred. This tool does not save a patient record."
        )
        f = st.file_uploader(
            "Centred disc crop", type=["png", "jpg", "jpeg"], max_upload_size=20
        )
        if f and st.button("Inspect crop"):
            im = decode(f.getvalue(), f.name)
            if max(im.size) / min(im.size) > 1.15:
                st.error("Use a square, disc-centred crop.")
                return
            im.thumbnail((720, 720))
            masks, _ = predict_mask(im, "disc")
            cols = st.columns(3)
            cols[0].image(im, caption="Input crop")
            for col, (label, m) in zip(cols[1:], masks.items()):
                col.image(overlay(im, m, COLORS[label]), caption=label + " · candidate")
            audit(user(), "Inspected research crop")
