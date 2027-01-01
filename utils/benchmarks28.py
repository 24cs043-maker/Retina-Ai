"""Present test results for the local grading and lesion experiments."""

import json
from utils.fusion import sha, FUSION
from utils.local28 import OUT, LOCAL, OPTIONS
from utils.benchmarks24 import NAMES
from config import DR_CLASSES

MODELS = {"fusion": "Fusion", **OPTIONS}
SETS = {**NAMES, "ddr_filtered": "DDR · 8 flagged images excluded"}


def load():
    doc = json.loads((OUT / "results.json").read_text())
    if doc["checksum"] != sha(LOCAL) or doc["baseline"] != sha(FUSION):
        raise ValueError("The evaluation and model files differ.")
    return doc["scores"]


def regions():
    old = json.loads((FUSION.parent / "lesions.json").read_text())
    new = json.loads((OUT / "regions.json").read_text())
    return {k: {"Fusion": old[k]["test"], "Region": row["test"]} for k, row in new.items()}


def ddr_results():
    # Accept the original keys in signed experiment files without modifying them.
    doc = json.loads((OUT / "ddr_regions.json").read_text())
    labels = {"2.4": "Fusion", "2.6": "Region"}
    doc["scores"] = {
        lesion: {labels.get(k, k): v for k, v in row.items()}
        for lesion, row in doc["scores"].items()
    }
    return doc


def results_page():
    import streamlit as st
    import pandas as pd

    scores = load()
    st.subheader("Local model comparison · Fusion to Ensemble")
    st.caption(
        "Grading and lesion detection use different test sets. The Region overlay is independent of the image grade. The new modes require independent review."
    )
    key = st.selectbox("Compare on", list(SETS), format_func=SETS.get, key="data28")
    group = scores[key]
    mode = st.radio(
        "View model",
        list(MODELS),
        format_func=MODELS.get,
        index=3,
        horizontal=True,
        key="model28",
    )
    p = group[mode]
    a, b, c = st.columns(3)
    a.metric(
        "Exact grade",
        f"{p['accuracy']:.2%}",
        f"{100 * (p['accuracy'] - group['fusion']['accuracy']):+.2f} pp vs Fusion",
    )
    b.metric("Mild graded correctly", f"{p['mild_correct']} / {p['mild_total']}")
    c.metric(
        "Normal graded mild",
        f"{p['normal_to_mild']} / {sum(p['confusion_matrix'][0]):,}",
    )
    st.table(
        pd.DataFrame(
            [
                {
                    "Grader": label,
                    "Accuracy": f"{r['accuracy']:.2%}",
                    "Balanced accuracy": f"{r['balanced_accuracy']:.2%}",
                    "Mild recall": f"{r['mild_recall']:.2%}",
                    "Mild precision": f"{r['mild_precision']:.2%}"
                    if r["mild_predictions"]
                    else "No mild calls",
                    "Mild graded normal": r["mild_to_normal"],
                }
                for m, label in MODELS.items()
                for r in [group[m]]
            ]
        ).set_index("Grader")
    )
    st.caption(
        f"All {p['n']:,} images count, including uncertain predictions, before technical screening. Mild recall measures how many reference mild cases received grade 1. Mild precision measures how often a grade 1 prediction was correct."
    )
    st.warning(
        "Research only. Some mild cases are labeled normal. Check false alarms, missed cases and the separate FDR26 results before interpreting a change in accuracy."
    )
    with st.expander("Inspect errors and all datasets"):
        st.write("Reference grades in rows, predicted grades in columns.")
        st.dataframe(
            pd.DataFrame(p["confusion_matrix"], index=DR_CLASSES, columns=DR_CLASSES)
        )
        st.write(
            f"Grade 2–4 threshold sensitivity {p['sensitivity']:.2%} · Specificity {p['specificity']:.2%} · Quadratic kappa {p['quadratic_kappa']:.3f}"
        )
        st.table(
            pd.DataFrame(
                [
                    {
                        "Cohort": label,
                        "Images": scores[k][mode]["n"],
                        **{
                            title: f"{scores[k][m]['accuracy']:.2%}"
                            for m, title in MODELS.items()
                        },
                    }
                    for k, label in SETS.items()
                ]
            ).set_index("Cohort")
        )
        st.caption(
            "The first row pools five internal sets. FDR26 is separate. Filtered DDR overlaps the main DDR row."
        )
    st.subheader("Small red lesion candidates · Region")
    external = ddr_results()
    cohort = st.radio(
        "Lesion test photos",
        ["IDRiD (27)", f"DDR ({external['n']})"],
        horizontal=True,
        key="lesion28",
    )
    masks = regions() if cohort.startswith("IDRiD") else external["scores"]
    st.table(
        pd.DataFrame(
            [
                {
                    "Lesion": k,
                    "Filter": model,
                    "Tiny hits": f"{row['tiny_hits']} / {row['tiny_total']}",
                    "Extra marks": row["extra"],
                    "Missed": row["missed"],
                    "Recall": f"{row['recall']:.2%}",
                    "Precision": f"{row['precision']:.2%}",
                    "F1": f"{row['f1']:.2%}",
                }
                for k, rows in masks.items()
                for model, row in rows.items()
            ]
        )
    )
    st.caption(
        "The two test sets are scored separately. Each reference region can match once by any overlap. Tiny means 1–6 pixels in the 512 × 512 mask. Changes of a few regions may reflect sampling variation."
    )
    st.download_button(
        "Download grading and lesion comparisons",
        json.dumps(
            dict(grading=scores, lesions=dict(idrid=regions(), ddr=external)), indent=2
        ),
        "RetinaAI-V1.0-results.json",
        key="download28",
    )
    st.divider()
