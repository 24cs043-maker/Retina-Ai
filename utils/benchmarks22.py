"""Dashboard for the measured, exploratory Spatial studies."""

import json
from config import DR_CLASSES
from utils.studies import ROOT, card


def load_tables():
    def read(path):
        return json.loads((ROOT / path).read_text())

    cohorts = read("multi/comparison.json")
    spatial = read("spatial/comparison.json")
    for name, entry in cohorts.items():
        entry["spatial"] = spatial[name]
    cohorts["fdr"] = read("multi/external.json")
    cohorts["fdr"]["spatial"] = read("spatial/external.json")
    return cohorts


def results_page():
    import streamlit as st
    import pandas as pd
    import numpy as np

    cohorts = load_tables()
    models = {
        "mixed": "Baseline Mixed",
        "multi": "Spatial Three-source",
        "spatial": "Spatial",
    }
    names = {
        "retina": "RetinaMNIST+",
        "idrid": "IDRiD cleaned",
        "aptos": "APTOS subset",
        "fdr": "FDR26 external",
    }
    st.subheader("Exact five-grade accuracy")
    st.caption(
        "Each column uses the same photographs across models. The graders were tested before the image quality checks. The 90% target applies to exact agreement with the reference grade."
    )
    rows = []
    for code, model in models.items():
        rows.append(
            {
                "Grader": model,
                **{
                    f"{name} ({cohorts[key][code]['n']:,})": f"{cohorts[key][code]['accuracy']:.2%}"
                    for key, name in names.items()
                },
            }
        )
    st.table(pd.DataFrame(rows).set_index("Grader"))
    st.warning(
        "Research only. The new graders still miss mild disease. Results vary by source and have not demonstrated reliable clinical performance."
    )
    st.caption(
        "The Spatial graders used 3,046 training and 411 validation photographs. APTOS excludes close visual matches before splitting. All 2,999 matched FDR26 images were reserved for transfer testing. Patient independence is unverified."
    )
    with st.expander("Errors by grade and dataset"):
        l, r = st.columns(2)
        k = l.selectbox("Evaluation data", list(names), format_func=names.get)
        m = r.selectbox("Grader", list(models), format_func=models.get, index=1)
        entry = cohorts[k][m]
        cm = np.asarray(entry["confusion_matrix"])
        st.caption("Rows show reference grades. Columns show predicted grades.")
        st.dataframe(pd.DataFrame(cm, index=DR_CLASSES, columns=DR_CLASSES))
        st.caption(
            "The binary comparison uses a combined grade 2–4 score of at least 0.50. It is separate from exact five-grade accuracy."
        )
        st.write(
            f"Sensitivity {entry['sensitivity']:.1%} · Specificity {entry['specificity']:.1%} · ROC AUC {entry['roc_auc']:.3f}"
        )
        st.download_button(
            "Download all grading results",
            json.dumps(cohorts, indent=2),
            "grade_studies_22.json",
        )
    st.subheader("Small red lesions")
    results = json.loads((ROOT / "detail/components.json").read_text())
    filtered = json.loads((ROOT / "detail/filter.json").read_text())
    show_raw = st.checkbox("Show unfiltered Spatial region counts")
    if not show_raw:
        results["detail"] = filtered["test"]
    st.caption(
        "Size filtering removes many false marks and can also hide true lesions. Combined overlays use the filtered version."
    )
    summary = []
    for label, row in results["detail"].items():
        summary.append(
            {
                "Layer": label,
                "Baseline Dice": f"{results['legacy'][label]['pixel_dice']:.2%}",
                "Spatial Dice": f"{row['pixel_dice']:.2%}",
                "Region precision": f"{row['precision']:.1%}",
                "Region recall": f"{row['recall']:.1%}",
                "Extra regions": row["extra"],
                "Missed regions": row["missed"],
            }
        )
    st.table(pd.DataFrame(summary).set_index("Layer"))
    st.caption(
        "Same 27 IDRiD images and 512 × 512 reference masks. Dice measures pixel overlap. Region counts use one-to-one matching with any pixel overlap. Even a small overlap counts, and nearby lesions can merge during resizing."
    )
    st.warning(
        "Many marked regions are false positives. Inspect the original image. These overlays cannot confirm or exclude a lesion."
    )
    with st.expander("How the detailed masks were trained"):
        item = card("detail")
        st.write(
            "The model samples 96 × 96 patches from 1,536 × 1,024 contrast maps. It used 43 IDRiD and 29 DDR training images. Eleven separate IDRiD images determined the cutoffs and checkpoint."
        )
        st.line_chart(
            pd.DataFrame(
                [
                    {
                        "Step": step["step"],
                        **{k: v["dice"] for k, v in step["val"].items()},
                    }
                    for step in item["history"]
                ]
            ),
            x="Step",
        )
        st.caption(
            f"Selected training step {item['selected']:,}. Curves show validation Dice."
        )
        st.download_button(
            "Download region counts",
            json.dumps(results, indent=2),
            "red_lesion_counts.json",
        )
