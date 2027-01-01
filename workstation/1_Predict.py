from utils.language import tr
from utils.local28 import OPTIONS as LEGACY
from utils.grading30 import OPTIONS30

from utils.grading31 import OPTIONS31
from utils.blend31 import OPTIONS as CROSS

OPTIONS = {
    **LEGACY,
    **dict(reversed(list(OPTIONS30.items()))),
    **OPTIONS31,
    **dict(reversed(list(CROSS.items()))),
}
from datetime import date
import streamlit as st
from utils.imaging import decode, screen
from utils.ui import pick_patient, display, user
from utils import workflow as wf
from utils.reports_v2 import LANG

st.title(tr("New screening"))
patient = pick_patient()
if not patient:
    st.stop()
pid = patient["patient_id"]
if not patient["consent_image_processing"] or not patient["consent_data_storage"]:
    st.error("Consent is incomplete.")
    st.stop()
st.caption("Image processing and local storage consent recorded.")
lang = LANG[st.session_state.language]
with st.expander(tr("Examination details"), expanded=True):
    a, b = st.columns(2)
    exam = dict(
        screening_date=a.date_input(
            tr("Date"), max_value=date.today(), key="date" + pid
        ).isoformat(),
        screening_centre=b.text_input(tr("Screening centre"), key="site" + pid),
        referring_provider=a.text_input("Referring provider", key="ref" + pid),
        diabetes_history=b.text_input("Diabetes history", key="hx" + pid),
        examination_notes=st.text_area(tr("Notes"), key="notes" + pid, max_chars=800),
    )
side = st.radio(
    tr("Eyes to examine"), ["Both", "Right", "Left"], format_func=tr, horizontal=True
)
sides = ["Right", "Left"] if side == "Both" else [side]
source = st.radio(
    tr("Image source"), ["Upload", "Camera"], format_func=tr, horizontal=True
)
if source == "Camera":
    st.info(
        "Use a fundus camera or suitable retinal imaging adapter. Ordinary eye photos are unsuitable."
    )
files = {}
for col, s in zip(st.columns(len(sides)), sides):
    label = lang[2 if s == "Right" else 3] + (
        "  /  " + s if st.session_state.language != "English" else ""
    )
    files[s] = (
        col.file_uploader(
            label,
            type=["jpg", "jpeg", "png"],
            key="upload" + pid + s,
            max_upload_size=20,
        )
        if source == "Upload"
        else col.camera_input(label, key="camera" + pid + s)
    )
    if files[s] and source == "Upload":
        try:
            preview = decode(files[s].getvalue(), files[s].name)
            preview.thumbnail((300, 300))
            col.image(preview, width=220)
        except (OSError, ValueError) as error:
            col.error(str(error))
            files[s] = None
with st.expander("Model and explanations", expanded=True):
    model_name = st.radio(
        "DR classifier",
        [
            "Original 224",
            *reversed(list(OPTIONS.values())),
            "Combined 224 · Fusion research",
            "DDR pilot 224 · CPU research",
            "Three-source 224 · research",
            "Spatial 224 · research",
            "Mixed 224 · research",
            "RetinaMNIST 224 · research",
            "Lite 160",
        ],
        horizontal=True,
    )
    lite = model_name.startswith("Lite")
    study = model_name.startswith("RetinaMNIST")
    reference = False
    if model_name in OPTIONS.values():
        study = next(k for k, v in OPTIONS.items() if v == model_name)
        st.warning(
            "Research only. The new models can confuse normal and mild images. All scores require independent review. See Training results for exact errors."
        )
        if study in CROSS or study in OPTIONS31:
            st.info(
                "Refined research only. Combined combines older and new models. Early review prioritizes mild grades. Consensus and Mild review are the portable models available on GitHub Pages."
            )
        if study in OPTIONS30:
            st.info(
                "Patch research mode. Compare the new grade with both previous modes below. See Training results for errors and false alarms."
            )
        if study in ("mild25", "early28", "mild30", "mild31", "early31"):
            st.caption(
                "This mode gives mild cases more weight and can produce more false alarms."
            )
    elif model_name.startswith("Combined"):
        study = "fusion"
        st.warning(
            "Research only. Combines Spatial, Three-source and the DDR pilot. The combination graded only 19 of 533 mild cases correctly and scored 26.41% on the external FDR26 set. Do not use for patient care."
        )
    elif model_name.startswith("DDR pilot"):
        study = "pilot"
        st.warning(
            "Research only. Fine-tuned on 1,536 DDR images. The pilot can miss mild disease and scored lower on several other datasets. See Training results for the full comparison."
        )
    elif model_name.startswith(("Three-source", "Spatial")):
        study = "multi" if model_name.startswith("Three-source") else "spatial"
        st.warning(
            "Spatial research grader. Two orientations are combined. Accuracy varies by dataset. See Training results for errors by grade."
        )
    elif model_name.startswith("Mixed"):
        study = "mixed"
        st.warning(
            "Research only. The combined model missed all five mild cases in the IDRiD test subset. See Training results."
        )
    elif study:
        st.warning(
            "Research only. Missed 42 of 180 grade 2–4 test images at a 0.50 combined score threshold."
        )
        reference = st.checkbox("Apply RetinaMNIST reference-distance filter")
    study_masks = st.checkbox(
        "Show research vessel and lesion candidates",
        disabled=st.session_state.compact,
    )
    if study_masks and not st.session_state.compact:
        if st.checkbox(
            "Combine four views for red lesions · Fusion",
            value=study == "fusion" or study in OPTIONS,
        ):
            study_masks = "fusion"
            if st.checkbox(
                "Check and count lesion candidates · Region", value=study in OPTIONS
            ):
                study_masks = "regions"
                if st.checkbox(
                    "Compare high-resolution patch candidates · Patch and Refined",
                    value=study in OPTIONS30 or study in CROSS or study in OPTIONS31,
                ):
                    study_masks = "regions30"
            st.caption(
                "Slower on CPU. The Fusion overlays are separate from the standard combined mask and never change the grade."
            )
        st.caption(
            "Use for error analysis only. Detailed microaneurysm and haemorrhage maps require at least 768 pixels on the shorter side. Missed lesions and false positives are common."
        )
    if lite:
        st.warning(
            "Lite is a research comparison. Its class order is assumed. The grading archive has low recall and unverified version linkage."
        )
    detail = st.checkbox(
        "Show occlusion map (slower on CPU)"
        if study in OPTIONS
        else "Compute Integrated Gradients (slower on CPU)"
    )
    st.caption(
        "Occlusion hides one image block at a time and measures the effect on the full score."
        if study in OPTIONS
        else "Grad-CAM combines both orientations and all three graders. Compact mode skips lesion maps."
        if study == "fusion"
        else "Grad-CAM and Grad-CAM++ run for accepted images. Compact mode skips U-Net layers."
    )
if st.button(tr("Analyse and save"), type="primary", disabled=not all(files.values())):
    try:
        with st.spinner("Checking each capture and computing model outputs…"):
            images = {
                s: decode(f.getvalue(), f.name if source == "Upload" else "camera.jpg")
                for s, f in files.items()
            }
            res = screen(
                images,
                lite,
                detail,
                st.session_state.compact,
                study,
                study_masks,
                reference,
            )
            sid = wf.save(user(), pid, exam, res)
        st.session_state.active = sid
        st.session_state.last_screen = sid
    except (ValueError, OSError, RuntimeError) as err:
        st.error(str(err))
        st.stop()
    except Exception:
        st.error(
            "Screening failed. Check model compatibility and local storage in System checks."
        )
        st.stop()
sid = st.session_state.get("last_screen")
if sid and wf.rows(
    "SELECT id FROM exams JOIN screening_sessions ON id=screening_id WHERE id=? AND patient_id=?",
    (sid, pid),
):
    st.divider()
    st.subheader("Last saved screening · " + sid)
    st.caption("Changes above apply to the next screening.")
    display(wf.result_for(sid))
    if st.button(tr("Open reports")):
        st.session_state.active = sid
        st.switch_page(st.session_state.routes["Reports"])
