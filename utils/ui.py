from utils.language import tr
import base64
import json
import pandas as pd
import streamlit as st
from config import PROJECT_DIR, DR_CLASSES
from utils import workflow as wf
from utils.patient_manager import search_patients

ASSETS = PROJECT_DIR / "assets"


def hero():
    if st.session_state.get("compact"):
        st.title("Retinal screening")
    else:
        st.iframe(
            (ASSETS / "hero.html")
            .read_text(encoding="utf8")
            .replace(
                "IMAGE", base64.b64encode((ASSETS / "retina.png").read_bytes()).decode()
            ),
            height=270,
            alt="RetinaAI screening workspace",
        )


def user():
    return st.session_state.actor


def pick_patient():
    q = st.text_input(
        tr("Find a patient"), placeholder="Name, phone, email or patient ID"
    )
    ps = search_patients(q)
    if not ps:
        st.info("No matching patient. Register a patient in Patients before screening.")
        st.stop()
    return st.selectbox(
        tr("Patient"),
        ps,
        format_func=lambda p: p["full_name"] + " · " + p["patient_id"],
        index=None,
        placeholder=tr("Choose a patient"),
    )


def pick_case(pending=False):
    options = wf.cases(pending)
    if not options:
        st.info("The review queue is empty." if pending else "No screenings yet.")
        st.stop()
    sid = st.session_state.get("active")
    choice = st.selectbox(
        tr("Screening"),
        options,
        format_func=lambda r: "  ·  ".join(
            [
                r["full_name"],
                r["screening_date"],
                r["screening_id"],
                r["overall_status"],
            ]
        ),
        index=next((i for i, r in enumerate(options) if r["screening_id"] == sid), 0),
    )
    sid = choice["screening_id"]
    st.session_state.active = sid
    return choice, wf.result_for(sid)


def display(res):
    st.caption("Research output   /   " + res["model"] + "   /   " + res["status"])
    st.warning(res["action"])
    for col, (side, e) in zip(st.columns(len(res["eyes"])), res["eyes"].items()):
        with col:
            st.subheader(side + " eye")
            if e["grade"]:
                st.metric(
                    e["grade"]
                    + (" · Uncertain" if e["uncertain"] else " · Review required"),
                    f"{e['confidence']:.1%}",
                )
                st.caption(
                    ("Temperature scaled" if e["temperature"] else "Uncalibrated score")
                    + f"  ·  Margin {e['margin']:.1%}  ·  Entropy {e['entropy']:.2f}"
                )
            else:
                st.error(e["reason"])
            payload = (
                json.dumps(e["layers"])
                .replace("<", r"\u003c")
                .replace(">", r"\u003e")
                .replace("&", r"\u0026")
            )
            template = (ASSETS / "viewer.html").read_text(encoding="utf8")
            marks = (
                e.get("patch_points", {}) if "Red patches" in e["layers"] else {}
            )
            points = (
                json.dumps(marks, allow_nan=False)
                .replace("<", r"\u003c")
                .replace(">", r"\u003e")
                .replace("&", r"\u0026")
            )
            st.iframe(
                template.replace("EYE", side.upper())
                .replace("JUMPS", points)
                .replace("LAYERS", payload),
                height=500 if marks else 446,
                alt=side + " eye layers",
            )
            with st.expander("Quality and class scores"):
                q = e["quality"]
                st.write(
                    {
                        k: q[k]
                        for k in [
                            "width",
                            "height",
                            "brightness",
                            "contrast",
                            "sharpness",
                            "glare",
                        ]
                    }
                )
                if "domain" in e:
                    st.write("Reference distance", e["domain"])
                if "fundus" in e:
                    st.caption(
                        "Fundus ensemble   "
                        + "  /  ".join(f"{s:.1%}" for s in e["fundus"])
                    )
                if e["grade"]:
                    for name, val in zip(DR_CLASSES, e["probabilities"]):
                        st.progress(min(1.0, float(val)), text=f"{name}    {val:.1%}")
            if "spot_fusion" in e:
                st.caption(
                    "Patch grade features · "
                    + (
                        "Two-view model and learned red-spot cues."
                        if e["spot_fusion"]
                        else "Two-view model. Lesion evidence disabled by validation."
                    )
                )
            if e.get("mode_grades"):
                pair = e["mode_grades"]
                st.markdown("**Research comparison**")
                st.write("Ensemble · " + pair["local28"])
                st.write("Ensemble Mild review · " + pair["early28"])
                if pair["local28"] != pair["early28"]:
                    st.warning(
                        "These modes disagree. Review the original image independently."
                    )
                st.caption(
                    "The selected grade is unchanged. Both modes use the same underlying models."
                )
            if e.get("members"):
                with st.expander(
                    "Compare model components"
                    if e.get("local_mode")
                    else "Compare the three research graders",
                    expanded=e["disagreement"],
                ):
                    for member in e["members"]:
                        st.write(
                            f"{member['grader']} · {member['grade']} ({member['confidence']:.1%})"
                        )
                    st.caption(
                        "A fitted combination produces the final score. The individual percentages show each model’s leading class."
                    )
            if e.get("recheck_counts"):
                st.markdown("**Refined recheck**")
                for label, values in e["recheck_counts"].items():
                    st.write(f"{label} · {values['total']} marks, including {values['tiny']} tiny")
                st.caption("Recheck reduces unmatched marks but misses more tiny lesions. The separate Haemorrhages · Refined Extended layer finds more tiny regions and produces more false marks. An empty map cannot rule out disease.")
            if e.get("tiny_review"):
                st.markdown("**Patch Tiny review**")
                for label, values in e["tiny_review"].items():
                    st.write(
                        f"{label} · {values['total']} regions, including {values['tiny']} tiny"
                    )
                st.caption(
                    "Tiny review keeps the earlier Region marks and adds small candidates. Expect more false alarms. The patch check below is a separate option. Do not add these counts together."
                )
            if e.get("patch_counts"):
                st.markdown("**Patch high-resolution candidates**")
                for name, v in e["patch_counts"].items():
                    st.write(
                        f"{name} · {v['total']} regions, including {v['tiny']} tiny"
                    )
                st.caption(
                    "Zoom in using the Patch layers. Tiny means 1–6 pixels on the 512 × 512 mask. A zero count cannot exclude disease."
                )
                if e.get("patch_points"):
                    with st.expander("Inspect candidate locations"):
                        st.caption(
                            "Up to 100 top marks per type. X and Y are mask coordinates from the top left. Scores rank candidates only."
                        )
                        for name, rows in e["patch_points"].items():
                            if rows:
                                st.write(name)
                                st.dataframe(pd.DataFrame(rows), hide_index=True)
            if e.get("region_counts"):
                st.markdown("**Region candidate counts**")
                for label, values in e["region_counts"].items():
                    st.write(
                        f"{label} · {values['total']} regions, including {values['tiny']} tiny"
                    )
                st.caption(
                    "Tiny means 1–6 pixels on the 512 × 512 mask. Counts are unconfirmed and are independent of the grade."
                )
            for warning in e["warnings"]:
                st.caption(warning)
            if e.get("areas"):
                with st.expander("Experimental masks"):
                    st.write(
                        "Portion of the preview above the validation-selected thresholds"
                        if e.get("cutoffs")
                        else "Portion of the image above a 0.5 mask response"
                    )
                    st.table(
                        pd.DataFrame(
                            {
                                "Layer": list(e["areas"]),
                                "Area": [f"{v:.3%}" for v in e["areas"].values()],
                                "Threshold": [
                                    e.get("cutoffs", {}).get(k, 0.5) for k in e["areas"]
                                ],
                            }
                        )
                    )
                    if not e["named"]:
                        st.warning(
                            "Channel meanings are unverified. Do not assign lesion types."
                        )
    st.caption(
        "Drag to pan after zooming. Opacity blends each layer with the original preview. Use the named layer to interpret each colour. All layers are exploratory. No lesion or landmark is confirmed."
    )
    if len(res["eyes"]) == 1:
        st.caption("Only one eye was imaged. The other eye is unassessed.")
    if len(res["eyes"]) == 2 and all(e["grade"] for e in res["eyes"].values()):
        st.bar_chart(
            pd.DataFrame(
                {s: e["probabilities"] for s, e in res["eyes"].items()},
                index=DR_CLASSES,
            ),
            stack=False,
            horizontal=True,
            height=230,
        )
