"""Matched, pre-quality-gate benchmark views. Do not conflate grading with lesion overlap."""

import json
from utils.regions30 import HERE

NAMES = {
    "local28": "Ensemble",
    "focus30": "Patch · Balanced",
    "early28": "Ensemble · Mild review",
    "mild30": "Patch · Mild review",
}
SITES = {
    "pooled": "All internal images",
    "ddr": "DDR",
    "eye": "EyePACS · three shards",
    "aptos": "APTOS",
    "retina": "RetinaMNIST+",
    "idrid": "IDRiD",
    "fdr": "FDR26 · separate external protocol",
}


def read(name):
    return json.loads((HERE / name).read_text())


def results_page():
    import streamlit as st
    import pandas as pd
    from config import DR_CLASSES

    st.subheader("Refined · Research comparison")
    root = HERE.parent / "v31"
    group = {
        **json.loads((root / "test.json").read_text())["all"],
        **json.loads((root / "cross.json").read_text())["test"]["all"],
    }
    rows = []
    for mode, name in [
        ("focus30", "Balanced"),
        ("blend31", "Combined ensemble"),
        ("mild30", "Balanced mild review"),
        ("early31", "Early review"),
        ("focus31", "Consensus"),
        ("mild31", "Mild review"),
    ]:
        v = group[mode]
        rows.append(
            {
                "Model": name,
                "Exact grade": f"{v['accuracy']:.2%}",
                "Mild correct": v["mild_correct"],
                "Normal called DR": v["normal_as_dr"],
                "Normal called mild": v["normal_as_mild"],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "5,242 test photos including 335 mild examples. External combined agreement was 26.88%. The 90% target remains unmet. On 87 annotated photos the Refined recheck reduced unmatched marks while missing more tiny regions. The separate Extended layer found 79 of 550 tiny haemorrhages with 1,461 unmatched haemorrhage marks."
    )
    st.subheader("Ensemble versus Patch")
    st.caption(
        "The same 5,242 internal photos were scored by each grader. All estimates count, including uncertain grades. FDR26 has a different protocol and is kept separate."
    )
    site = st.selectbox(
        "Grading cohort", list(SITES), format_func=SITES.get, key="site30"
    )
    group = read("external.json" if site == "fdr" else "scores.json")[site]
    table = []
    for key, mode in NAMES.items():
        r = group[key]
        table.append(
            {
                "Grader": mode,
                "Exact grade": f"{r['accuracy']:.2%}",
                "Balanced accuracy": f"{r['balanced']:.2%}",
                "Mild correct": f"{r['mild_correct']} / {r['mild_total']}",
                "Normal called mild": r["normal_to_mild"],
                "Moderate called normal": r["moderate_to_normal"],
            }
        )
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption(
        "The 90% goal remains unmet. Accuracy varies considerably by source. The older 7,962-image score uses a different cohort."
    )
    with st.expander("Inspect errors and referral measures"):
        key = st.selectbox(
            "Grader to inspect",
            list(NAMES),
            index=1,
            format_func=NAMES.get,
            key="grader30",
        )
        r = group[key]
        st.caption("Reference grades in rows, predicted grades in columns")
        st.table(
            pd.DataFrame(r["confusion_matrix"], index=DR_CLASSES, columns=DR_CLASSES)
        )
        st.write(
            f"Referral sensitivity {r['sensitivity']:.1%} · Specificity {r['specificity']:.1%} · Quadratic kappa {r['quadratic_kappa']:.3f}"
        )
        st.caption(
            "Reference grades 2–4. The positive cutoff is a summed score of 0.50 for those grades."
        )
    st.subheader("Tiny red regions")
    labels = {
        "test": "IDRiD · 27 images",
        "ddr_test": "DDR · 30 images",
        "additional": "Additional DDR · 30 images",
    }
    cohort = st.radio(
        "Mask cohort",
        list(labels),
        horizontal=True,
        format_func=labels.get,
        key="masks30",
    )
    results = read(
        "holdout_scores.json" if cohort == "additional" else "tiny_scores.json"
    )[cohort]
    table = []
    for label, group in results.items():
        for k, title in [
            ("v29", "Ensemble baseline"),
            ("patch", "Patch check"),
            ("tiny", "Patch Tiny review"),
        ]:
            m = group[k]
            table.append(
                {
                    "Region": label,
                    "Method": title,
                    "Tiny hits": f"{m['tiny_hits']} / {m['tiny_total']}",
                    "All hits": m["matched"],
                    "Missed": m["missed"],
                    "False marks": m["extra"],
                    "Precision": f"{m['precision']:.1%}",
                    "F1": f"{m['f1']:.1%}",
                }
            )
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.caption(
        "Tiny means 1–6 reference pixels on a 512 × 512 mask. Tiny review adds marks and may increase false alarms. The patch check is separate. Neither overlay confirms a lesion."
    )
    st.divider()
