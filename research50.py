"""Display aggregate research results. Candidate model files stay offline."""

import json
from ui_language import st
import pandas as pd


def comparison(docs):
    report = json.loads((docs / "comparison.json").read_text())
    st.subheader("Tiny spot comparison")
    st.write(
        "Try Explore tiny spots in the image explorer after analysis. This optional layer changes the highlights only. Your grade and PDF still use the original models."
    )
    st.caption(
        "92 annotated photographs from DDR and IDRiD. Tiny means 1–6 pixels at 512 × 512. Matching requires overlap, with each region counted at most once. Both settings miss spots and highlight unrelated structures."
    )
    st.dataframe(
        pd.DataFrame(report["spots"], columns=report["spot_columns"]), hide_index=True
    )
    st.subheader("Grading experiments")
    st.warning(
        "The new classifiers remain offline. Better mild detection came with more false alarms on Messidor-2. No tested model achieved 90% exact grading."
    )
    st.caption(
        "FDR26 all includes 2,999 label matches. FDR26 filtered excludes 324 potential duplicates from the same collection."
    )
    dataset = st.selectbox("Comparison dataset", list(report["grading"]))
    st.dataframe(
        pd.DataFrame(report["grading"][dataset], columns=report["grade_columns"]),
        hide_index=True,
    )
    st.caption(
        "Each row uses the same photographs within a dataset before upload checks. Normal flagged means grade 0 called any DR. Higher missed means grade 2–4 called 0–1. These are image-level research comparisons. Patient separation and independence from older training data cannot be guaranteed."
    )
    st.download_button(
        "Download research comparison",
        (docs / "comparison.csv").read_bytes(),
        "RetinaAI-V1.0-comparison.csv",
        "text/csv",
        on_click="ignore",
    )
