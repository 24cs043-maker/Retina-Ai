from utils.language import tr
import importlib.metadata
import json
import sys
import shutil
import pandas as pd
import streamlit as st
from config import PROJECT_DIR, MODEL_DIR, MODEL_PATH, DR_CLASSES
from utils.imaging import digest
from utils import workflow as wf
from utils.validation import evaluate, TARGETS
from utils.district import simulate, staffing
from utils.ui import user
from utils.model_artifacts import (
    load_evaluation_metrics,
    load_training_history,
    load_confusion_matrix,
    load_model_metadata,
)


def analytics():
    st.title("Screening analytics")
    daily = wf.rows(
        "SELECT screening_date AS day, count(*) AS visits, sum(overall_status='Awaiting review') AS pending FROM screening_sessions GROUP BY screening_date ORDER BY screening_date"
    )
    if daily:
        st.bar_chart(pd.DataFrame(daily), x="day", y=["visits", "pending"], stack=False)
        st.dataframe(
            wf.rows(
                "SELECT model_version AS model,quality_status AS quality,count(*) AS visits FROM screening_sessions GROUP BY model_version,quality_status"
            )
        )
        st.dataframe(
            wf.rows(
                "SELECT referral_status AS status, referral_urgency AS priority,count(*) AS referrals FROM referrals GROUP BY referral_status,referral_urgency"
            )
        )
        st.download_button(
            "Export daily totals", pd.DataFrame(daily).to_csv(index=False), "daily.csv"
        )
    else:
        st.info("Local summaries will appear after the first screening.")
    st.subheader("Local review agreement")
    comparisons = wf.review_counts()
    if comparisons:
        st.dataframe(comparisons, hide_index=True)
        st.caption(
            "Comparable eyes have both a staff grade and an AI grade. Reviews can be influenced by the AI. These counts cannot establish accuracy."
        )
    else:
        st.caption(
            "Record per-eye clinician grades to compare them with stored model outputs."
        )
    st.subheader("Model evidence")
    st.caption(
        "Separate files represent separate experiments. The unversioned metrics have no confirmed link to the active classifier."
    )
    st.json(load_evaluation_metrics() or {}, expanded=False)
    cm = load_confusion_matrix(MODEL_DIR / "grading/confusion_matrix.csv")
    if cm:
        st.write(
            "**Archived grading experiment** · rows are actual classes and columns are predictions."
        )
        frame = pd.DataFrame(cm, columns=DR_CLASSES, index=DR_CLASSES)
        st.dataframe(frame)
        st.metric(
            "Grade ≥2 recall by top class",
            f"{frame.iloc[2:, 2:].values.sum() / frame.iloc[2:].values.sum():.1%}",
        )
        st.caption(
            "This calculation uses the archived hard labels. It cannot establish the active model’s performance."
        )
    hist = load_training_history(MODEL_DIR / "grading/training_log.csv")
    if hist:
        st.line_chart(pd.DataFrame(hist["head_training"]))
    with st.expander("Fundus and segmentation experiments"):
        st.dataframe(
            pd.read_csv(MODEL_DIR / "fundus/FINAL_FUNDUS_VALIDATION_REPORT.csv")
        )
        st.caption("research lesion evaluation is separate from the bundled U-Net weights.")
        st.dataframe(
            pd.read_csv(MODEL_DIR / "segmentation/lesion_segmentation_v2_test.csv")
            .groupby("Lesion")[["Dice", "IoU"]]
            .mean()
        )


def registry():
    st.title(tr("Model registry"))
    st.caption(
        "Bundled model checksums and architecture names. The custom voting archive is preserved. Inference averages the three individual CNN outputs."
    )
    index = json.loads((MODEL_DIR / "registry.json").read_text())
    for entry in index:
        path = PROJECT_DIR / entry["file"]
        entry["integrity"] = (
            "Matched"
            if path.exists() and digest(path) == entry["sha256"]
            else "Check file"
        )
    st.dataframe(index, hide_index=True)
    st.write("**Default grader**", MODEL_PATH.name)
    st.json(
        load_model_metadata()
        or {
            "calibration": "No temperature supplied",
            "clinical_validation": "Unverified",
        }
    )
    st.caption(
        "The default grade order is assumed from the original application. Lite and segmentation layers are experimental."
    )
    st.download_button(
        "Download registry", json.dumps(index, indent=2), "registry.json"
    )


def validation():
    st.title(tr("Validation"))
    st.caption(
        "Evaluate a held-out group. Use one row per image with label, p0, p1, p2, p3, p4 and optionally site. Exclude identifiers. Never fit temperature on these rows."
    )
    st.download_button("CSV template", "label,p0,p1,p2,p3,p4,site\n", "validation.csv")
    f = st.file_uploader("Held-out predictions", type="csv")
    if not f:
        st.table(pd.DataFrame({"Research target": TARGETS}))
        return
    try:
        df = pd.read_csv(f)
    except (UnicodeError, pd.errors.EmptyDataError, pd.errors.ParserError):
        st.error("Use a UTF-8 CSV with a header and one row per image.")
        return
    cols = ["p" + str(i) for i in range(5)]
    if not set(["label", *cols]) <= set(df.columns):
        st.error("CSV columns do not match the template.")
        return
    st.caption(
        "Referable label ≥ 2. Positive score is p2 + p3 + p4 ≥ 0.5. Targets apply to the study group only."
    )
    out = evaluate(df.label, df[cols])
    st.subheader("Five-grade results")
    a, b, c, d = st.columns(4)
    a.metric("Exact grade", f"{out['accuracy']:.2%}")
    b.metric(
        "Mild correct",
        f"{out['mild_correct']} / {out['mild_total']}"
        if out["mild_total"]
        else "No mild cases",
    )
    c.metric("Mild called normal", out["mild_to_normal"])
    d.metric("Normal called mild", out["normal_to_mild"])

    def pct(rate):
        return "—" if rate is None else f"{rate:.1%}"

    st.table(
        pd.DataFrame(
            {
                "Reference grade": DR_CLASSES,
                "Images": [sum(row) for row in out["confusion_matrix"]],
                "Recall": [pct(v) for v in out["grade_recall"]],
                "Precision": [pct(v) for v in out["grade_precision"]],
            }
        )
    )
    st.caption(
        "A dash means there were no reference images or predictions for that rate. Image grades do not measure lesion detection."
    )
    st.subheader("Referral and agreement metrics")
    st.table(
        pd.DataFrame({"Target": TARGETS, "Measured": {k: out[k] for k in TARGETS}})
    )
    if "site" in df:
        out["sites"] = {}
        for name, g in df.groupby("site"):
            try:
                out["sites"][str(name)] = evaluate(g.label, g[cols])
            except ValueError:
                out["sites"][str(name)] = "Both referral classes required."
    st.json(out)
    st.download_button(
        "Export evaluation", json.dumps(out, indent=2), "validation.json"
    )


def twin():
    st.title("District digital twin")
    st.caption(
        "Capacity planning experiment · synthetic arrivals over eight-hour workdays. No real district data is assumed."
    )
    with st.form("twin"):
        a, b, c = st.columns(3)
        volume = a.number_input("Annual patients", 100, 500000, 120000, 100)
        days = b.number_input("Operating days", 1, 365, 250)
        seed = c.number_input("Random seed", 0, 100000, 42)
        stations = a.number_input("Imaging stations", 1, 500, 12)
        doctors = b.number_input("Reviewers", 1, 500, 6)
        capture = c.number_input("Minutes per capture", 1, 120, 8)
        review = a.number_input("Minutes per review", 1, 120, 4)
        repeat = b.slider("Repeat capture %", 0, 100, 8)
        referral = c.slider("Referral %", 0, 100, 15)
        st.form_submit_button("Run scenario", type="primary")
    args = dict(
        volume=volume,
        days=days,
        stations=stations,
        doctors=doctors,
        capture=capture,
        review=review,
        retake=repeat / 100,
        referral=referral / 100,
        seed=seed,
    )
    stats, df = simulate(**args)
    for c, k in zip(st.columns(3), ["completed", "backlog", "referrals"]):
        c.metric(k.title(), f"{stats[k]:,}")
    st.line_chart(
        df, x="Day", y=["Waiting for capture", "Waiting for review"], height=270
    )
    st.write(
        f"Median wait {stats['median_wait_min']:,.1f} working minutes · 95th percentile {stats['p95_wait_min']:,.1f} minutes"
    )
    st.caption(
        "Waiting time includes work carried over past year-end. Backlog includes patients still in service. Offered load above 100% indicates insufficient capacity."
    )
    st.write(
        f"Capture load {stats['capture_load']:.1%} · Review load {stats['review_load']:.1%}"
    )
    with st.expander("Estimate staffing and compare queues"):
        target = st.slider("Target average utilization (%)", 50, 100, 85)
        plan = staffing(volume, days, capture, review, repeat / 100, target / 100)
        st.write(
            f"Estimated minimum by workload · {plan['stations']} imaging stations and {plan['doctors']} reviewers"
        )
        st.caption(
            "Assumes 480 working minutes per day. Random peaks can still cause queues. The comparison uses the same arrivals and service times."
        )
        if st.button("Compare estimated capacity"):
            candidate, _ = simulate(**{**args, **plan})
            st.table(pd.DataFrame({"Current": stats, "Estimated capacity": candidate}))
            st.download_button(
                "Export capacity scenario",
                json.dumps({**args, **plan}, indent=2),
                "capacity.json",
            )
    if "baseline" in st.session_state:
        st.table(
            pd.DataFrame({"Baseline": st.session_state.baseline, "Current": stats})
        )
    if st.button("Save as comparison baseline"):
        st.session_state.baseline = stats
        st.rerun()
    st.download_button("Daily results", df.to_csv(index=False), "district.csv")
    st.download_button(
        "Scenario for MATLAB", json.dumps(args, indent=2), "scenario.json"
    )
    with st.expander("MATLAB and Simulink"):
        st.code(
            "cd matlab\nrunDistrict('scenario.json')\nbuildDistrict('scenario.json')",
            language="matlab",
        )
        st.caption(
            "The Simulink model uses daily capacity equations. MATLAB generates the SLX locally. Compare trends, since the Python simulator models individual queues."
        )
        f = st.file_uploader("MATLAB daily results", type="csv")
        if f:
            frame = pd.read_csv(f)
            if {"Day", "Backlog"} <= set(frame):
                st.line_chart(frame, x="Day", y="Backlog")
            else:
                st.warning("Expected Day and Backlog columns.")


def checks():
    st.title(tr("System checks"))
    st.write("Python", sys.version.split()[0])
    st.table(
        [
            {"Package": k, "Installed": importlib.metadata.version(k)}
            for k in (
                "tensorflow",
                "keras",
                "streamlit",
                "sqlcipher3",
                "reportlab",
                "opencv-python-headless",
            )
        ]
    )
    st.write("SQLCipher", wf.rows("PRAGMA cipher_version"))
    st.write("MATLAB executable", shutil.which("matlab") or "Not found on PATH")
    if st.button("Run CPU smoke test"):
        from PIL import Image
        from utils.imaging import cached_model, segmentation
        from utils.fundus_detector import fundus_scores
        from utils.model_pipeline import predict_dr

        with st.spinner("Checking model shapes using generated noise…"):
            image = Image.effect_noise((256, 256), 45).convert("RGB")
            model = cached_model(MODEL_PATH, digest(MODEL_PATH))
            st.write("Fundus outputs", len(fundus_scores(image)))
            st.write("DR outputs", len(predict_dr(model, image)["probabilities"]))
            st.write("Segmentation channels", len(segmentation(image)[0]))
            st.caption(
                "Synthetic inputs only. This test does not measure predictive accuracy."
            )


def staff():
    st.title(tr("Team access"))
    st.caption(
        "Only clinicians can approve a review. Use separate named accounts. Analysts see aggregate and research tools."
    )
    with st.form("account", clear_on_submit=True):
        name = st.text_input("Username")
        password = st.text_input("Initial password (12+ characters)", type="password")
        role = st.selectbox("Role", ["Clinician", "Operator", "Analyst", "Admin"])
        if st.form_submit_button("Create account"):
            wf.add_user(user(), name, password, role)
            st.success("Account created.")
    for item in wf.rows("SELECT name,role,enabled FROM staff"):
        a, b = st.columns([3, 1])
        a.write(item["name"] + " · " + item["role"])
        if item["name"] != user() and b.button(
            "Disable" if item["enabled"] else "Enable", key=item["name"] + "_toggle"
        ):
            wf.toggle(user(), item["name"])
            st.rerun()


def log():
    st.title(tr("Audit trail"))
    rows = wf.rows("SELECT * FROM events ORDER BY rowid DESC LIMIT 1000")
    st.caption("Latest 1,000 local events · UTC")
    st.dataframe(rows, hide_index=True)
    st.download_button(
        "Export audit CSV", pd.DataFrame(rows).to_csv(index=False), "events.csv"
    )


def about():
    st.title("About RetinaAI")
    st.write(
        "RetinaAI is a Streamlit research project for studying diabetic retinopathy screening workflows. It cannot establish or rule out disease."
    )
    st.table(pd.DataFrame({"Grade": range(5), "Model class": DR_CLASSES}))
    st.write(
        "Three CNNs screen image type. Technical checks and detector disagreement can block grading. The classifier receives the original RGB image resized with padding. Enhancement is for inspection."
    )
    st.write(
        "Heatmaps reflect the model. Vessel and landmark candidates use image processing. U-Net channels have no verified clinical meaning in the supplied archive."
    )
    st.write(
        "See Training results for public benchmarks. Clinical validation is pending. Use synthetic or authorized de-identified data only. Follow the setup, privacy and validation notes in README.md."
    )
