"""Prior and fine-tuned model comparison on frozen test cohorts."""

import json
import numpy as np
from config import DR_CLASSES
from utils.studies import ROOT

NAMES = {
    "ddr": "DDR",
    "eye": "EyePACS",
    "retina": "RetinaMNIST+",
    "idrid": "IDRiD cleaned",
    "aptos": "APTOS filtered",
    "fdr": "FDR26 external",
}


def comparisons():
    def read(folder, stem):
        return json.loads((ROOT / folder / (stem + ".json")).read_text())

    new = read("pilot", "heldout")
    start = {
        **read("spatial", "comparison"),
        **new["spatial"],
        "fdr": read("spatial", "external"),
    }
    end = {
        **read("pilot", "reference_sets"),
        **new["pilot"],
        **read("pilot", "external")["pilot"],
    }
    for key in [*NAMES, "ddr_filtered"]:
        a, b = [np.asarray(x[key]["confusion_matrix"]) for x in (start, end)]
        if (
            a.shape != (5, 5)
            or b.shape != (5, 5)
            or not np.array_equal(a.sum(1), b.sum(1))
        ):
            raise ValueError("The reference cohorts differ")
        for item, counts in zip([start[key], end[key]], [a, b]):
            if item["n"] != counts.sum() or not np.isclose(
                item["accuracy"], counts.trace() / counts.sum()
            ):
                raise ValueError("Inconsistent grading results")
    return start, end


def results_page():
    import pandas as pd
    import streamlit as st

    start, end = comparisons()
    st.subheader("DDR fine-tuning · frozen model comparison")
    st.caption(
        "Both graders saw the same test images in each row. Accuracy means an exact match across five grades, before image quality checks. Change is measured in percentage points."
    )
    st.info(
        "The CPU pilot updated the last EfficientNet block and the grading layers using 1,536 DDR training images. It used 384 separate images for validation. The interrupted Colab experiment has no verified export here."
    )
    rows = []
    for k, name in NAMES.items():
        a, b = start[k], end[k]
        mild = b["confusion_matrix"][1]
        rows.append(
            {
                "Dataset": name,
                "Test images": b["n"],
                "Spatial": f"{a['accuracy']:.2%}",
                "DDR pilot": f"{b['accuracy']:.2%}",
                "Change": f"{(b['accuracy'] - a['accuracy']) * 100:+.2f} pp",
                "Mild correct · pilot": f"{mild[1]} / {sum(mild)}",
            }
        )
    st.table(pd.DataFrame(rows).set_index("Dataset"))
    st.caption(
        "Eight DDR test photos resembled training images in a wider five-source audit. Excluding those photos leaves 3,682. Spatial scored "
        + f"{start['ddr_filtered']['accuracy']:.2%} and the pilot scored {end['ddr_filtered']['accuracy']:.2%}. Similarity alone cannot establish identity."
    )
    st.warning(
        "Research only. The pilot misses mild cases and performance varies by dataset. These results do not establish clinical safety. The separate Spatial lesion model is unchanged."
    )
    with st.expander("Review errors by severity"):
        k = st.selectbox(
            "Test photographs", list(NAMES), format_func=NAMES.get, key="cohort23"
        )
        detail = []
        for i, grade in enumerate(DR_CLASSES):
            row = {"Reference grade": grade}
            for label, result in [("Spatial", start), ("Pilot", end)]:
                counts = result[k]["confusion_matrix"][i]
                row[label + " correct"] = f"{counts[i]} / {sum(counts)}"
                row[label + " recall"] = (
                    f"{counts[i] / sum(counts):.1%}" if sum(counts) else "—"
                )
            detail.append(row)
        st.table(pd.DataFrame(detail).set_index("Reference grade"))
        compare = st.radio(
            "Show confusion matrix",
            ["DDR pilot", "Spatial"],
            horizontal=True,
            key="model23",
        )
        m = (end if compare == "DDR pilot" else start)[k]
        st.caption(
            "Rows show the reference grade. Columns show the model's prediction."
        )
        st.dataframe(
            pd.DataFrame(m["confusion_matrix"], index=DR_CLASSES, columns=DR_CLASSES)
        )
        st.caption(
            f"Quadratic kappa {m['quadratic_kappa']:.3f}. At a combined grade 2–4 score of 0.50, sensitivity was {m['sensitivity']:.1%} and specificity was {m['specificity']:.1%}."
        )
        st.download_button(
            "Download the comparison",
            json.dumps({"spatial": start, "pilot": end}, indent=2),
            "retinaai23_comparison.json",
        )
    with st.expander("Small red lesions · compare region filters"):
        rows = []
        detail = json.loads((ROOT / "detail/peak_review.json").read_text())
        for label, item in detail.items():
            for key, name in [("previous", "Spatial"), ("selected", "Pilot review")]:
                d = item["test"][key]
                rows.append(
                    {
                        "Candidate": label,
                        "Filter": name,
                        "Tiny matches": f"{d['tiny_hits']} / {d['tiny_total']}",
                        "Tiny recall": f"{d['tiny_recall']:.1%}",
                        "All sizes · recall": f"{d['recall']:.1%}",
                        "Precision": f"{d['precision']:.1%}",
                        "Extra marks": d["extra"],
                    }
                )
        st.table(pd.DataFrame(rows))
        st.caption(
            "Tiny means 1–6 connected reference pixels on a 512 × 512 mask. One pixel of overlap counts and matching is one-to-one. The filter was selected on 11 validation images. The results use the same 27 IDRiD test images as the earlier analysis."
        )
        st.caption(
            "Only changed filters produce separate review layers. The original combined mask, grade and area calculations are unchanged."
        )
    st.divider()
