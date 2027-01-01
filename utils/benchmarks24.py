"""Grading and lesion results use separate tasks and denominators."""

import json
from utils.fusion import FOLDER, FUSION, sha
from config import DR_CLASSES

NAMES = {
    "pooled": "All five test sets",
    "ddr": "DDR",
    "eye": "EyePACS",
    "retina": "RetinaMNIST+",
    "aptos": "APTOS filtered",
    "idrid": "IDRiD cleaned",
    "fdr": "FDR26 · external",
}
MODELS = {
    "spatial": "Spatial",
    "multi": "Spatial Three-source",
    "pilot": "DDR pilot",
    "combined": "Fusion",
}


def load():
    doc = json.loads((FOLDER / "results.json").read_text())
    if doc["checksum"] != sha(FUSION):
        raise ValueError("The saved evaluation belongs to another combination.")
    return doc["scores"]


def results_page():
    import streamlit as st
    import pandas as pd

    scores = load()
    st.subheader("Combined grading · Fusion")
    st.caption(
        "Three frozen networks contribute to the final grade. The combination was fitted on 6,436 validation images. Every grader below sees the same test photos."
    )
    group = scores["pooled"]
    result = group["combined"]
    best = max(
        (k for k in group if k != "combined"), key=lambda k: group[k]["accuracy"]
    )
    a, b, c = st.columns(3)
    a.metric(
        "Five-grade accuracy",
        f"{result['accuracy']:.2%}",
        f"{(result['accuracy'] - group[best]['accuracy']) * 100:+.2f} pp vs {MODELS[best]}",
    )
    b.metric("Correct grades", f"{result['correct']:,} / {result['n']:,}")
    c.metric(
        "Mild cases graded correctly",
        f"{result['mild_correct']} / {result['mild_total']}",
    )
    baseline = group[best]
    st.caption(
        f"Compared with {MODELS[best]}, the combination corrected {baseline['corrected_by_combination']:,} grades and missed {baseline['lost_by_combination']:,} that this model got right."
    )
    rows = []
    for key, name in NAMES.items():
        r = scores[key]
        rows.append(
            {
                "Dataset": name,
                "Images": r["combined"]["n"],
                **{title: f"{r[k]['accuracy']:.2%}" for k, title in MODELS.items()},
            }
        )
    st.table(pd.DataFrame(rows).set_index("Dataset"))
    st.caption(
        "The first row pools the five internal test sets by image count. FDR26 is a separate transfer test. The score is exact five-grade agreement before image quality checks. pp means percentage points."
    )
    st.warning(
        "Research only. The combined grader can miss mild disease. These benchmarks have been examined before and do not establish clinical safety."
    )
    with st.expander("Compare grades and errors · Fusion"):
        reportset = {
            **NAMES,
            "ddr_filtered": "DDR · eight possible near-matches excluded",
        }
        k = st.selectbox(
            "Test cohort", list(reportset), format_func=reportset.get, key="cohort24"
        )
        name = st.radio(
            "Grading model",
            list(MODELS),
            format_func=MODELS.get,
            index=3,
            horizontal=True,
            key="model24",
        )
        selected = scores[k][name]
        st.write(
            f"Balanced accuracy {selected['balanced_accuracy']:.2%} · Quadratic kappa {selected['quadratic_kappa']:.3f} · Grade 1 recall {selected['mild_recall']:.2%}"
        )
        st.caption("Reference grade in rows, predicted grade in columns.")
        st.dataframe(
            pd.DataFrame(
                selected["confusion_matrix"], index=DR_CLASSES, columns=DR_CLASSES
            )
        )
        st.caption("Grade 2–4 threshold metrics are separate from exact grading.")
        st.write(
            f"Sensitivity {selected['sensitivity']:.2%} · Specificity {selected['specificity']:.2%} · ROC AUC {selected['roc_auc']:.3f}"
        )
        st.download_button(
            "Download Fusion grading comparisons",
            json.dumps(scores, indent=2),
            "retinaai24_grading.json",
        )
    st.subheader("Four-view red lesion review")
    old = json.loads((FOLDER.parent / "detail/peak_review.json").read_text())
    new = json.loads((FOLDER / "lesions.json").read_text())
    rows = []
    for k, row in new.items():
        for title, d in [
            ("Spatial", old[k]["test"]["previous"]),
            ("Pilot", old[k]["test"]["selected"]),
            ("Fusion", row["test"]),
        ]:
            rows.append(
                {
                    "Layer": k,
                    "Filter": title,
                    "Tiny matches": f"{d['tiny_hits']} / {d['tiny_total']}",
                    "Extra marks": d["extra"],
                    "Misses": d["missed"],
                    "Precision": f"{d['precision']:.1%}",
                    "Recall": f"{d['recall']:.1%}",
                    "F1": f"{d['f1']:.1%}",
                }
            )
    st.table(pd.DataFrame(rows))
    st.caption(
        "The same 27 IDRiD test images were used throughout. Tiny regions contain 1–6 reference pixels at 512 × 512. Each region can match once. Four views reduced false detections but missed more lesions overall. No filter found the seven tiny haemorrhages."
    )
    st.divider()
