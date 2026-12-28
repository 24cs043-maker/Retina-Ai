"""RetinaAI web workspace. Cache only public assets and verified inference sessions."""

import base64, uuid, hashlib, json, io
import casework
import visit_flow as visit
import patient_language as language
from datetime import date, datetime, timezone
import streamlit as st
import pandas as pd
from PIL import Image, ImageOps
import private_inference as ai
import cloud_records as records
from cloud_records import score_index
from screening_pdf import URGENT, flags, guidance, views
from private_inference import NAMES, ROOT

DOCS = ROOT / "docs"
S = st.session_state
REPO = "https://github.com/24cs043-maker/Retina-Ai"


@st.cache_resource(show_spinner=False)
def models():
    try:
        settings = dict(st.secrets.get("models", {}))
    except FileNotFoundError:
        settings = {}
    return ai.load(settings)


def runtime():
    try:
        with st.spinner("Preparing private analysis…"):
            return models()
    except Exception:
        st.error(
            "Analysis is temporarily unavailable. No prediction has been made. Please try again later."
        )
        st.stop()


@st.cache_data(show_spinner=False)
def artwork():
    # Embed only the existing project artwork. Never put an uploaded image in the shared cache.
    css = (DOCS / "style.css").read_text()
    css = css[css.index("*{box-sizing") :]
    css = css.replace("url(retina.png) 70%", "none 70%")
    art = base64.b64encode((DOCS / "retina.png").read_bytes()).decode()
    return (
        (ROOT / "lens.html")
        .read_text()
        .replace(
            "__CSS__",
            css.replace("url(retina.png)", "url(data:image/png;base64," + art + ")"),
        )
    )


def title(section, name, description):
    st.html('<div class="eyebrow">' + section + "</div>")
    st.title(name, anchor=False)
    st.caption(description)


def information_access():
    with st.expander("Reading options and help"):
        st.selectbox(
            "Patient summary language",
            list(language.LANG),
            index=list(language.LANG).index(S.get("locale33", "English")),
            key="picklanguage33",
        )
        S.locale33 = S.picklanguage33
        S.big33 = st.toggle(
            "Larger text and stronger contrast",
            value=S.get("big33", False),
            key="read33",
        )
        st.write(
            "Use a colour fundus photograph from a retinal camera. A phone selfie, scan of a report or ordinary eye photo is unsuitable. Use a retinal adapter for camera capture."
        )
        st.caption(
            "Take both eyes separately. Check left and right labels before continuing. The app cannot confirm laterality. Keep the original images for professional review."
        )
        st.caption(
            "Use the top navigation to keep your current answers and photographs. Changing patients, starting over or ending the session clears them. Backups include saved visits, not drafts or original photographs."
        )
    if S.get("big33"):
        st.html(
            "<style>.stMain p,.stMain label,.stMain li{font-size:1.12rem!important;color:#102e3a}.stMain button[kind=primary] p{color:white}.stMain .st-key-navlinks p{font-size:14px!important}.stApp{background:#f7fcfb}</style>"
        )


def thumbnail(pic):
    buf = io.BytesIO()
    ImageOps.contain(pic.convert("RGB"), (520, 520)).save(
        buf, "JPEG", quality=85, optimize=True
    )
    return base64.b64encode(buf.getvalue()).decode()


def summary_download(r):
    if "eyes" not in r:
        return
    locale = S.get("locale33", "English")
    person = {"name": r.get("alias", "Study participant")}
    try:
        memo = (r["id"], locale, records.digest(r))
        if S.get("summary_key37") != memo:
            S.summary_pdf37 = records.report(r, {}, {}, person, summary_language=locale)
            S.summary_key37 = memo
        quick = S.summary_pdf37
    except (ValueError, OSError):
        st.warning(
            "This summary language is unavailable on the host. The original PDF is still available."
        )
        return
    with st.expander("Patient summary · " + locale):
        labels = language.LANG[locale]
        st.write(labels[1])
        for side, v in views(r).items():
            st.write(
                labels[2 if side == "Right" else 3]
                + " · "
                + (
                    labels[12]
                    if flags(v)
                    else labels[5] + " · " + NAMES[score_index(v["scores"])]
                )
            )
        if r["eye"] in ("Right", "Left"):
            st.write(labels[3 if r["eye"] == "Right" else 2] + " · " + labels[13])
        st.write(language.next_step(locale, guidance(r)[0]))
        for msg in labels[6:9]:
            st.write(msg)
        st.download_button(
            "Download summary",
            quick,
            r["id"] + "-summary.pdf",
            "application/pdf",
            key="quick" + r["id"],
            on_click="ignore",
        )
        st.caption(
            "Keep the PDF private. The full report and the technical terms are in English."
        )
    with st.expander("Image quality and candidate locations"):
        for side, v in views(r).items():
            st.write(side + " eye")
            if v.get("quality"):
                q = v["quality"]
                st.caption(
                    f"{q.get('width', '–')} × {q.get('height', '–')} px · Colour coverage {q.get('coverage', '–')}% · Brightness {q.get('brightness', '–')} / 255 · Fine edges {q.get('edge_percent', '–')}%"
                )
            if v.get("overlay"):
                st.image(base64.b64decode(v["overlay"]), width=310)
                st.caption(
                    "Cyan and amber are research candidates. Coordinates are percentages from the top left. Area is measured on the 1536 × 1024 map. No confirmed lesion counts."
                )
                for name, group in v["regions"].items():
                    st.write(
                        name.title()
                        + " · "
                        + str(group.get("regions", 0))
                        + " highlighted regions"
                    )
                    if group.get("largest"):
                        st.dataframe(
                            pd.DataFrame(group["largest"]).rename(
                                columns={
                                    "x_pct": "Across (%)",
                                    "y_pct": "Down (%)",
                                    "map_pixels": "Area (px)",
                                }
                            ),
                            hide_index=True,
                            height="auto",
                            width="stretch",
                        )
            if v.get("explanation"):
                st.image(
                    base64.b64decode(v["explanation"]),
                    caption="Teal · sensitivity to masking",
                    width=240,
                )


def edit_profile(pid, person, rows):
    with st.expander("Update details and permissions"):
        st.caption(
            "Changes apply to future visits. Existing PDFs keep the original entries."
        )
        with st.form("edit_profile" + pid + str(S.get("editgeneration", 0))):
            name = st.text_input("Study alias", person["name"], max_chars=70).strip()
            phone = st.text_input(
                "Phone", person.get("phone", ""), max_chars=25
            ).strip()
            email = st.text_input(
                "Email address", person.get("email", ""), max_chars=90
            ).strip()
            dob = st.date_input(
                "Birth date",
                date.fromisoformat(person["dob"]) if person.get("dob") else None,
                min_value=date(1900, 1, 1),
                max_value=date.today(),
            )
            age = st.number_input(
                "Age only if birth date unavailable",
                0,
                130,
                value=int(person["age"])
                if person.get("age") and not person.get("dob")
                else None,
            )
            updates = {}
            for key, label, limit in [
                ("address", "Address or study site", 120),
                ("gender", "Gender on record", 40),
                ("diabetes", "Diabetes type on record", 40),
                ("duration", "Duration", 50),
            ]:
                updates[key] = st.text_input(
                    label, person.get(key, ""), max_chars=limit
                ).strip()
            updates["medical"] = st.text_area(
                "Updated medical history", person.get("medical", ""), max_chars=500
            )
            updates["eyes"] = st.text_area(
                "Updated eye history", person.get("eyes", ""), max_chars=500
            )
            ok = st.checkbox("Current processing and storage permissions confirmed")
            if st.form_submit_button("Save changes"):
                error = records.valid_profile(name, phone, email, dob, age)
                if error:
                    st.error(error)
                elif dob and any(str(dob) > r["date"] for r in rows):
                    st.error("Birth date conflicts with a saved visit.")
                elif not ok:
                    st.warning("Confirm both permissions first.")
                elif records.duplicate(S.db["patients"], name, phone, email, pid) and (
                    name,
                    phone,
                    email,
                ) != (person["name"], person["phone"], person["email"]):
                    st.warning("Possible duplicate. Review matching records.")
                else:
                    person.update(
                        updates,
                        name=name,
                        phone=phone,
                        email=email,
                        dob=str(dob or ""),
                        age="" if age is None else str(age),
                        consent=records.now(),
                    )
                    person.pop("withdrawn", None)
                    records.audit(
                        S.db, "Profile updated", pid, S.get("staff33", "Session")
                    )
                    S.notice37 = "Changes saved. Earlier reports are unchanged."
                    S.editgeneration = S.get("editgeneration", 0) + 1
                    if (visit.active() or {}).get("pid") == pid:
                        reset_exam()
                    casework.sync()
                    st.rerun()
        if person.get("consent"):
            if st.checkbox(
                "Pause future processing. Existing records remain until deleted.",
                key="withdraw" + pid,
            ) and st.button("Withdraw permission", key="pause" + pid):
                person["withdrawn"] = records.now()
                person["consent"] = ""
                records.audit(
                    S.db, "Permission withdrawn", pid, S.get("staff33", "Session")
                )
                S.notice37 = "Processing paused for this patient."
                if (visit.active() or {}).get("pid") == pid:
                    reset_exam()
                casework.sync()
                st.rerun()
        else:
            st.warning("Processing paused. Save updated permissions to resume.")


def visit_compare(rows):
    if len(rows) < 2:
        return
    with st.expander("Compare visits"):
        visits = sorted(rows, key=lambda r: (r["date"], r.get("created", "")))
        available = [
            side for side in ("Left", "Right") if any(side in views(r) for r in visits)
        ]
        if not available:
            st.info("This archived report has no eye labels.")
            return
        eye = st.selectbox("Compare eye", available)
        timeline = []
        for r in visits:
            v = views(r).get(eye)
            if v:
                timeline.append(
                    {
                        "Date": r["date"],
                        "Report": r["id"],
                        "Consensus": NAMES[score_index(v["scores"])],
                        "Mild review": NAMES[score_index(v["review"])],
                        "Status": "Inconclusive" if flags(v) else "Review required",
                    }
                )
        if timeline:
            st.dataframe(timeline, hide_index=True)
        else:
            st.info("No images of this eye.")
        st.caption(
            "Scores can change with image quality. These are model comparisons only."
        )
        options = [r for r in visits if eye in views(r)]
        if len(options) > 1:
            first = None
            for i, col in enumerate(st.columns(2)):
                with col:
                    choices = [j for j in range(len(options)) if not i or j != first]
                    pick = st.selectbox(
                        "Visit " + str(i + 1),
                        choices,
                        index=0 if not i else len(choices) - 1,
                        format_func=lambda j: (
                            options[j]["date"] + " · " + options[j]["id"]
                        ),
                        key="visit"
                        + str(i)
                        + options[-1]["id"]
                        + eye
                        + ("" if not i else str(first)),
                    )
                    if not i:
                        first = pick
                    v = views(options[pick])[eye]
                    if v.get("preview"):
                        st.image(base64.b64decode(v["preview"]), width="stretch")
                    st.write(
                        "Inconclusive" if flags(v) else NAMES[score_index(v["scores"])]
                    )


def extra_questions(flow):
    info = {}
    with st.expander("Optional health details"):
        st.caption(
            "For professional review. The image classifiers do not use these measurements."
        )
        a, b = st.columns(2)
        for col, key in [(a, "Previous DR"), (b, "Eye surgery"), (a, "Pregnancy")]:
            val = col.selectbox(
                key,
                ["Not recorded", "Yes", "No", "Unsure", "Not applicable"],
                key=flow + key,
            )
            if val != "Not recorded":
                info[key] = val
        last = b.date_input(
            "Last eye exam", None, max_value=date.today(), key=flow + "Last eye exam"
        )
        if last:
            info["Last eye exam"] = str(last)
        test = a.number_input(
            "HbA1c (%)",
            min_value=0.1,
            max_value=30.0,
            step=0.1,
            value=None,
            key=flow + "HbA1c (%)",
        )
        if test:
            info["HbA1c (%)"] = str(test)
        day = b.date_input(
            "HbA1c date", None, max_value=date.today(), key=flow + "HbA1c date"
        )
        if day:
            info["HbA1c date"] = str(day)
        bp = a.text_area("Blood pressure", max_chars=42, key=flow + "Blood pressure")
        if bp:
            info["Blood pressure"] = bp
        note = b.text_area(
            "Other eye conditions", max_chars=100, key=flow + "Other eye conditions"
        )
        if note:
            info["Other eye conditions"] = note
    return info


def dashboard():
    left, right = st.columns([1.04, 1], vertical_alignment="center")
    with left:
        st.html("""<div class="eyebrow">Retinal imaging lab &nbsp; / &nbsp; V3.7</div>
        <h1 class="main-title">Retinal screening,<br><em>in focus.</em></h1>
        <p class="intro">Choose a patient, answer a few questions and add a retinal photograph. Review the findings and download your report.</p>""")
        active = visit.resume()
        if active and not S.get("current32"):
            st.caption("Starting over or choosing the demo replaces the current draft.")
        if st.button(
            "Start another screening" if active else "Start screening",
            type="secondary" if active else "primary",
            icon=":material/arrow_forward:",
            icon_position="right",
            width="stretch",
        ):
            start_visit()
            st.switch_page(S.routes32["Predict"])
        if st.button(
            "Try a demo photo", icon=":material/photo_library:", width="stretch"
        ):
            S.demo_next = True
            st.switch_page(S.routes32["Predict"])
        st.caption("Research only · Use de-identified images")
        if st.button(
            "Back up or restore records" if S.db["patients"] else "Restore a backup",
            type="tertiary",
            icon=":material/restore:",
        ):
            visit.navigate("Patients", tab37="Backup & restore")
        if S.db["patients"] and "revision33" not in S:
            st.caption(
                "Session only · Download an encrypted backup before closing this tab."
            )
    with right:
        st.iframe(
            artwork(),
            height=420,
            alt="Interactive retina. Move across the image to magnify.",
        )
    st.subheader("Your workspace", anchor=False)
    for col, (slug, label, icon, info) in zip(
        st.columns(3),
        [
            (
                "Patients",
                "Patients",
                "groups",
                f"{len(S.db['patients'])} registered in this session",
            ),
            (
                "History",
                "Prediction history",
                "history",
                f"{len(S.db['rows'])} saved screenings",
            ),
            ("Analytics", "Analytics", "monitoring", "Review grades and benchmarks"),
        ],
    ):
        with col.container(border=True):
            st.page_link(S.routes32[slug], label=label, icon=f":material/{icon}:")
            st.caption(info)
    if S.db["rows"]:
        st.subheader("Latest screenings")
        st.dataframe(summary(S.db["rows"][:4]), hide_index=True, width="stretch")
        if st.button("Open latest report"):
            visit.open_report(S.db["rows"][0])


def summary(rows):
    return [
        {
            "Date": r["date"],
            "Image": v["file"],
            "Patient": r["patient"] or "Anonymous",
            "Eye": side,
            "Grade": "Inconclusive" if flags(v) else NAMES[score_index(v["scores"])],
            "Top score": f"{max(v['scores']):.1%}",
        }
        for r in rows
        for side, v in views(r).items()
    ]


def scores(r):
    st.caption(
        "SCR-"
        + r["id"].upper()
        + " · "
        + r["date"]
        + " · "
        + (r.get("patient") or "Anonymous")
    )
    for side, v in views(r).items():
        result = (
            "Inconclusive · a clinician needs to check this image"
            if flags(v)
            else "Model estimate · " + NAMES[score_index(v["scores"])]
        )
        st.write("**" + side + " eye**  ·  " + result)
    if r["eye"] in ("Left", "Right"):
        st.caption(
            ("Right" if r["eye"] == "Left" else "Left") + " eye was not assessed."
        )
    urgency, specialist, action, reason = guidance(r)
    with st.container(border=True, key="recommendation"):
        st.html('<div class="eyebrow">Suggested eye care</div>')
        st.subheader(specialist, anchor=False)
        if urgency == "Immediate":
            st.error(action)
        else:
            st.write(f"**{urgency}** · {action}")
        st.write(reason)
        st.caption(
            "Based on the screening scores and reported symptoms. A clinician must confirm the findings and decide on treatment."
        )
    if "eyes" not in r:
        st.caption(
            "Archived report in its original format. Earlier visits lack the new questionnaire."
        )
    c, d = st.columns(2)
    c.download_button(
        "Download report",
        base64.b64decode(r["pdf"]),
        "RetinaAI_Prediction_Report_" + r["id"] + ".pdf",
        "application/pdf",
        key="pdf" + r["id"],
        type="primary",
        on_click=lambda: S.update(downloaded33=records.digest(r)),
        icon=":material/picture_as_pdf:",
    )
    d.download_button(
        "Download scores",
        records.as_text(
            {
                "id": r["id"],
                "demo": r["demo"],
                "classes": NAMES,
                "model": "3.1 portable",
                "eyes": {
                    side: {
                        k: v[k]
                        for k in ("scores", "review", "quality", "regions")
                        if k in v
                    }
                    for side, v in views(r).items()
                },
            }
        ),
        r["id"] + ".json",
        "application/json",
        key="json" + r["id"],
        on_click="ignore",
    )

    summary_download(r)
    with st.expander("Detailed scores by eye"):
        st.caption(
            "These percentages are model scores. They cannot confirm a diagnosis or exclude disease."
        )
        score_details(r)


def score_details(r):
    for side, v in views(r).items():
        st.subheader(side + " eye", anchor=False)
        if flags(v):
            st.warning("Inconclusive · " + flags(v))
        a, b = st.columns(2)
        for col, k, name in [(a, "scores", "Consensus"), (b, "review", "Mild review")]:
            with col.container(border=True):
                st.caption(name + " · top model grade")
                st.subheader(NAMES[score_index(v[k])], anchor=False)
                for label, x in zip(NAMES, v[k]):
                    st.progress(float(x), text=f"{label}   ·   {x:.2%}")


def clear_result():
    for k in [
        "current32",
        "overlay32",
        "map32",
        "bound32",
        "summary_key37",
        "summary_pdf37",
    ]:
        S.pop(k, None)


def reset_exam():
    visit.clear_files()
    clear_result()
    S.pop("draft33", None)
    S.pop("exam32", None)
    S.pop("edit32", None)
    S.flow32 = uuid.uuid4().hex[:12]


def start_visit(pid=None):
    reset_exam()
    S.next_patient32 = pid


def predict():
    title(
        "Screening",
        "Image prediction",
        "1  Select patient    /    2  Basic questions    /    3  Retinal photographs    /    4  Report",
    )
    st.caption(
        "Use fictional patient records and authorized, de-identified photographs only. The server processes images for research."
    )
    patients = S.db["patients"]
    if S.pop("demo_next", False):
        start_visit("DEMO")
    if "next_patient32" in S:
        S.patient32 = S.pop("next_patient32")
    elif "patient32" not in S:
        saved = S.get("exam32") or S.get("draft33")
        if saved:
            S.patient32 = saved["pid"]
            if "exam32" not in S:
                S.edit32 = saved
    if "flow32" not in S:
        reset_exam()
    visit.progress()
    if not S.get("patient32"):
        st.subheader("1 · Select patient", anchor=False)
    else:
        st.caption(
            "Changing the patient clears this visit's active answers and photos. Saved reports stay in History."
        )
    if S.get("patient32") not in [None, "DEMO", *patients]:
        S.patient32 = None
        reset_exam()
    pid = st.selectbox(
        "Patient",
        [*patients, "DEMO"],
        index=None,
        placeholder="Select a registered patient or the demo case",
        format_func=lambda k: (
            "Demo patient · sample photo only"
            if k == "DEMO"
            else patients[k]["name"] + " · " + k
        ),
        key="patient32",
        on_change=reset_exam,
    )
    if not pid and st.button(
        "Register a new patient", icon=":material/person_add:", type="primary"
    ):
        visit.navigate("Patients", tab37="Register patient", fromscreen37=True)
    if not pid:
        st.info(
            "Choose an existing patient above, register a new one or select Demo patient to try the full process."
        )
        if st.button("Restore a backup"):
            visit.navigate("Patients", tab37="Backup & restore")
        return
    demo = pid == "DEMO"
    person = (
        {
            "name": "Demo patient",
            "age": "50",
            "gender": "Not specified",
            "diabetes": "Unknown",
        }
        if demo
        else patients[pid]
    )
    if not demo and not person.get("consent"):
        st.error(
            "Permission is paused. Confirm the updated permissions in the patient record to continue."
        )
        if st.button("Open patient record"):
            visit.navigate("Patients", tab37="Search patients", pick37=pid)
        return
    st.text(
        person["name"]
        + "   /   "
        + pid
        + "   /   Diabetes: "
        + person.get("diabetes", "Unknown")
    )
    if demo:
        st.caption(
            "Fictional demo. The public CC0 left-eye photograph by Mikael Häggström is provided by scikit-image. No history entry is created."
        )
    if "exam32" not in S:
        st.subheader("2 · Basic questions and examination", anchor=False)
    flow = S.flow32
    if S.get("exam32", {}).get("pid", pid) != pid:
        reset_exam()
        st.rerun()
    if "exam32" not in S:
        edit = S.pop("edit32", None)
        if edit and edit["pid"] == pid:
            if edit["day"]:
                S[flow + "day"] = date.fromisoformat(edit["day"])
            if not demo:
                S[flow + "eye"] = edit["eye"]
            if not demo:
                S[flow + "permission"] = edit.get("permission", False)
            fields = {
                "Sudden vision changes": "urgent",
                "Other vision symptoms": "symptoms",
                "Prior retinal treatment": "prior",
                "Diabetes history": "diabetes",
                "Examination notes": "notes",
            }
            for k, v in edit["details"].items():
                if k in ("Last eye exam", "HbA1c date"):
                    v = date.fromisoformat(v)
                if k == "HbA1c (%)":
                    v = float(v)
                S[flow + fields.get(k, k)] = v

        def ask(q, label, options, default=None):
            if default is not None and flow + q not in S:
                S[flow + q] = options[default]
            return st.radio(label, options, index=None, horizontal=True, key=flow + q)

        with st.container(border=True):
            a, b = st.columns(2)
            day = a.date_input(
                "Screening date", max_value=date.today(), key=flow + "day"
            )
            eye = b.radio(
                "Eye examined",
                ["Right", "Left", "Both"],
                index=1 if demo else None,
                horizontal=True,
                disabled=demo,
                key=flow + "eye",
            )
            options = ["Yes", "No", "Unsure"]
            sudden = ask(
                "urgent",
                "Any sudden vision loss, new flashes, many new floaters or a curtain-like shadow?",
                options,
                1 if demo else None,
            )
            if sudden in ("Yes", "Unsure"):
                S.draft33 = {
                    "pid": pid,
                    "day": str(day or ""),
                    "eye": eye,
                    "details": {"Sudden vision changes": sudden},
                }
                st.error(URGENT)
                st.warning(
                    "Screening paused. If you are unsure whether symptoms are sudden, seek immediate advice from an eye care service. No upload or prediction is needed."
                )
                return
            else:
                st.caption(
                    "For sudden vision changes, seek emergency eye care immediately. Do not wait for this screening."
                )
            symptoms = ask(
                "symptoms",
                "Any other vision problems, such as persistent blurred vision?",
                options,
                1 if demo else None,
            )
            prior = ask(
                "prior",
                "Has the patient had retinal treatment before?",
                options,
                2 if demo else None,
            )
            details = {
                "Sudden vision changes": sudden,
                "Other vision symptoms": symptoms,
                "Prior retinal treatment": prior,
            }
            a, b = st.columns(2)
            details["Diabetes history"] = a.text_area(
                "Diabetes history", max_chars=240, key=flow + "diabetes"
            )
            details["Examination notes"] = b.text_area(
                "Examination notes", max_chars=240, key=flow + "notes"
            )
            details.update(extra_questions(flow))
            S.draft33 = {
                "pid": pid,
                "day": str(day or ""),
                "eye": eye,
                "details": details,
            }
            st.caption(
                "Answers saved in this session. Finish the questions before uploading."
            )
            consent = demo or st.checkbox(
                "I have permission to process this patient's de-identified photograph and save this report.",
                key=flow + "permission",
            )
            S.draft33["permission"] = consent
            if st.button(
                "Continue to images",
                type="primary",
                icon=":material/arrow_forward:",
                icon_position="right",
            ):
                if not all([eye, sudden, symptoms, prior, day]):
                    st.warning(
                        "Please complete the following fields — "
                        + visit.missing(eye, day, sudden, symptoms, prior)
                        + "."
                    )
                elif str(day) > str(date.today()) or (
                    person.get("dob") and str(day) < person["dob"]
                ):
                    st.warning(
                        "The screening date must be on or after the date of birth."
                    )
                elif person.get("dob") and any(
                    details.get(key) and details[key] < person["dob"]
                    for key in ("Last eye exam", "HbA1c date")
                ):
                    st.warning("Recorded health dates cannot precede birth.")
                elif any(
                    details.get(key, "") > str(day)
                    for key in ("Last eye exam", "HbA1c date")
                ):
                    st.warning(
                        "Recorded health dates cannot follow the screening date."
                    )
                elif details.get("HbA1c date") and not details.get("HbA1c (%)"):
                    st.warning("Enter the HbA1c result or clear its date.")
                elif not consent:
                    st.warning("Confirm processing permission before continuing.")
                else:
                    clear_result()
                    S.exam32 = {
                        "pid": pid,
                        "day": str(day),
                        "eye": eye,
                        "details": details,
                        "visit": uuid.uuid4().hex[:12],
                    }
                    st.rerun()
        return
    exam = S.exam32
    details = exam["details"]
    eye = exam["eye"]
    day = exam["day"]
    if details["Sudden vision changes"] in ("Yes", "Unsure"):
        st.error(URGENT)
        if st.button("Return to questions"):
            reset_exam()
            st.rerun()
        return
    st.caption(
        day
        + " · "
        + eye
        + " eye"
        + ("s" if eye == "Both" else "")
        + " · Questions completed"
    )
    with st.expander("Review answers"):
        for name, value in details.items():
            if value:
                st.text(name + ": " + value)
    if st.button(
        "Edit examination",
        help="Changing the examination clears the active photographs. Saved reports are unchanged.",
    ):
        S.pop("exam32")
        visit.clear_files()
        S.edit32 = exam
        S.draft33 = exam
        clear_result()
        st.rerun()
    sides = ["Right", "Left"] if eye == "Both" else [eye]
    if S.get("current32"):
        result_panel(exam, sides, demo)
        return
    st.subheader("3 · Retinal photographs", anchor=False)
    st.caption(
        "Use an original colour fundus image, at least 512 pixels per side. A phone needs a retinal adapter. Verify left and right. Photos stay in this active visit while you use the top navigation. Each file must be 12 MB or less."
    )
    photos = {}
    inputs = {}
    if demo:
        from skimage import data

        photos["Left"] = Image.fromarray(data.retina())
        inputs["Left"] = ("Demo retina.png", "demo")
    else:
        photos, inputs = visit.photos(exam, sides)
        if not photos:
            return
    binding = (exam["visit"], tuple(inputs.items()))
    if S.get("bound32") != binding:
        clear_result()
        S.bound32 = binding
    small = {}
    better = {}
    for side, im in photos.items():
        try:
            q = ai.check_photo(im) if demo else S.photos37[side]["quality"]
        except ValueError as error:
            st.warning(side + " eye · " + str(error))
            st.info(
                "Ungradable input. No grade will be saved. Obtain a better image or an in-person examination."
            )
            return
        contrast, colour = q["contrast"], q["coverage"]
        small[side] = ImageOps.contain(im, (820, 820))
        better[side] = ImageOps.autocontrast(small[side], cutoff=1)
        a, b = st.columns(2)
        a.image(small[side], caption=side + " · Original", width="stretch")
        b.image(better[side], caption=side + " · Enhanced preview", width="stretch")
        st.caption(
            f"{im.width} × {im.height} px   ·   Green channel contrast {contrast}   ·   Retinal colour coverage {colour}%"
        )
        st.caption(
            f"Fine edges {q['edge_percent']}% · Brightness {q['brightness']} / 255 · Technical checks only"
        )
    if len(photos) != len(sides):
        return
    if not demo:
        st.text(
            "Confirm · "
            + person["name"]
            + " · "
            + pid
            + " · "
            + day
            + " · "
            + ("Both eyes" if eye == "Both" else eye + " eye")
        )
    if (
        not demo
        and "current32" not in S
        and not st.checkbox(
            "I checked the patient and eye labels against the original photographs.",
            key="checked" + hashlib.sha256(repr(binding).encode()).hexdigest(),
        )
    ):
        return
    if "current32" not in S and st.button(
        "Analyze images" if eye == "Both" else "Analyze image",
        type="primary",
        icon=":material/document_scanner:",
        width="stretch",
    ):
        if not demo and len(S.db["rows"]) >= 40:
            st.warning(
                "Session full. Back up your records before clearing this session."
            )
            return
        model, detail_model = runtime()
        progress = st.progress(0.1, text="Checking retinal photographs…")
        results = {}
        for side, im in photos.items():
            try:
                results[side] = dict(
                    ai.grade(model, im),
                    file=inputs[side][0],
                    preview=thumbnail(small[side]),
                )
                v = results[side]
                progress.progress(
                    0.2 + 0.3 * sides.index(side),
                    text=side + " eye · Reviewing detail and score sensitivity…",
                )
                try:
                    if min(im.size) >= 768:
                        overlay, v["regions"] = ai.spots(detail_model, im, True)
                        v["overlay"] = thumbnail(overlay)
                    v["explanation"] = thumbnail(
                        ai.explain(
                            model, im, score_index(v["scores"]), max(v["scores"])
                        )
                    )
                except Exception:
                    v["preview_warning"] = True
            except ValueError as error:
                st.warning(side + " eye · " + str(error))
                return
            except Exception:
                st.error("Analysis could not finish. No report was saved.")
                return
        r = {
            **{k: results[sides[0]][k] for k in ("scores", "review", "fundus")},
            "created": records.now(),
            "version": "3.7",
            "eyes": results,
            "id": uuid.uuid4().hex[:12],
            "file": " / ".join(x[0] for x in inputs.values()),
            "patient": pid,
            "eye": eye,
            "date": day,
            "details": details.copy(),
            "demo": demo,
        }
        r["priority"] = guidance(r)[0]
        progress.progress(0.88, text="Preparing report…")
        try:
            r["pdf"] = base64.b64encode(
                records.report(r, small, better, person)
            ).decode()
        except ValueError as e:
            st.warning(str(e))
            return
        except Exception:
            st.error(
                "Could not prepare the PDF. No visit was saved. Retry or check the input."
            )
            return
        if not demo:
            if len(records.as_text(S.db)) + len(records.as_text(r)) > 30 * 1024**2:
                st.warning(
                    "Save a backup before starting a new session. Adding this visit would exceed the backup size limit."
                )
                return
            S.db["rows"].insert(0, r)
            records.audit(S.db, "Screening saved", r["id"], S.get("staff33", "Session"))
            casework.sync()
        progress.empty()
        S.current32 = r
        st.rerun()


def result_panel(exam, sides, demo):
    r = S.current32
    if (
        r["patient"] != exam["pid"]
        or r["eye"] != exam["eye"]
        or r["date"] != exam["day"]
    ):
        reset_exam()
        st.rerun()
    st.subheader("4 · Results and report", anchor=False)
    if S.get("sync_error37"):
        st.warning("The report is in this session only. Download a copy now.")
    else:
        st.success(
            "Fundus check passed · "
            + ("Demo only" if demo else "Saved to prediction history")
        )
    if any(v.get("preview_warning") for v in views(r).values()):
        st.warning(
            "An optional image layer was unavailable. The grades and available views are in the report."
        )
    scores(r)
    if demo:
        st.caption(
            "Demo reports are not stored in History. Download a copy before leaving."
        )
    else:
        if st.button("Open this visit in History"):
            visit.open_report(r)
        if "revision33" not in S:
            st.caption(
                "Your report is saved for this session. Back it up before leaving."
            )
            if st.button("Back up records"):
                visit.navigate("Patients", tab37="Backup & restore")
    if st.button("Start new screening"):
        start_visit()
        st.rerun()
    if not demo:
        st.caption(
            "Retaking creates a new visit with the same answers. It keeps the existing report."
        )
    if not demo and st.button("Retake photographs"):
        visit.clear_files()
        clear_result()
        S.exam32 = dict(exam, visit=uuid.uuid4().hex[:12])
        st.rerun()
    side = (
        st.radio(
            "Explore eye",
            sides,
            horizontal=True,
            on_change=lambda: (S.pop("overlay32", None), S.pop("map32", None)),
        )
        if len(sides) > 1
        else sides[0]
    )
    if demo:
        from skimage import data

        im = Image.fromarray(data.retina())
    else:
        item = S.get("photos37", {}).get(side)
        if not item or item["visit"] != exam["visit"]:
            return
        im = ai.decode(item["raw"])
    r = r["eyes"][side]
    st.subheader("Image explorer")
    st.caption(
        "These views are exploratory. Highlighted areas do not establish the presence of a lesion."
    )
    if "overlay" in r and "overlay32" not in S:
        S.overlay32 = Image.open(io.BytesIO(base64.b64decode(r["overlay"]))).copy()
    if "explanation" in r and "map32" not in S:
        S.map32 = Image.open(io.BytesIO(base64.b64decode(r["explanation"]))).copy()
    detail = min(im.size) >= 768
    a, b = st.columns(2)
    if a.button("Inspect tiny regions", disabled=not detail, icon=":material/zoom_in:"):
        with st.spinner("Checking 24 overlapping regions…"):
            try:
                S.overlay32 = ai.spots(runtime()[1], im)
                S["layer" + exam["visit"] + side] = "Red spot candidates"
            except Exception:
                st.warning(
                    "Cannot refresh this layer. The original report remains available."
                )
    if not detail:
        st.caption("The tiny region view requires at least 768 pixels per side.")
    if b.button("Explain prediction", icon=":material/grid_view:"):
        with st.spinner("Checking the effect of hiding image regions…"):
            try:
                S.map32 = ai.explain(
                    runtime()[0], im, score_index(r["scores"]), max(r["scores"])
                )
                S["layer" + exam["visit"] + side] = "Score sensitivity"
            except Exception:
                st.warning(
                    "Cannot refresh this layer. The original report remains available."
                )
    choices = {
        "Original": im,
        "Enhanced green": ImageOps.autocontrast(im.getchannel("G")),
    }
    if "overlay32" in S:
        choices["Red spot candidates"] = S.overlay32
    if "map32" in S:
        choices["Score sensitivity"] = S.map32
    if len(choices) > 2:
        if "overlay32" in S:
            st.caption(
                "Cyan and amber mark two red spot candidate channels. False alarms and missed spots are common."
            )
        if "map32" in S:
            st.caption(
                "Teal highlights regions where masking reduced the top score. This uses a 5 × 5 occlusion test."
            )
    layer = st.radio(
        "View",
        list(choices),
        key="layer" + exam["visit"] + side,
        index=2 if len(choices) > 2 else 0,
        horizontal=True,
    )
    zoom = st.slider("Magnification", 1, 5, 1)
    view = choices[layer]
    if zoom > 1:
        x, y = st.columns(2)
        width, height = view.width // zoom, view.height // zoom
        l = int(
            x.slider("Horizontal position", 0, 100, 50) * (view.width - width) / 100
        )
        top = int(
            y.slider("Vertical position", 0, 100, 50) * (view.height - height) / 100
        )
        view = view.crop((l, top, l + width, top + height))
    st.image(ImageOps.contain(view, (1400, 1400)), width="stretch")


def patients():
    title(
        "Records",
        "Patients",
        "Use fictional details only. Public sessions are temporary. Save an encrypted backup to reopen them later.",
    )
    people = S.db["patients"]
    if S.get("fromscreen37") and st.button(
        "Return to screening", icon=":material/arrow_back:"
    ):
        S.pop("fromscreen37", None)
        visit.navigate("Predict")
    if "tab37" in S:
        S.patient_tab37 = S.pop("tab37")
    if "pick37" in S:
        S.patient_search37 = ""
        S.patient_record37 = S.pop("pick37")
    if S.get("trashed_patient37") and st.button("Undo patient deletion"):
        try:
            S.db = visit.restore_patient(S.db, S.trashed_patient37)
        except ValueError as exc:
            st.warning(str(exc))
        else:
            pid = S.pop("trashed_patient37")[0]
            records.audit(S.db, "Patient restored", pid)
            S.pick37 = pid
            S.tab37 = "Search patients"
            casework.sync()
            st.rerun()
    reg, search, store = st.tabs(
        ["Register patient", "Search patients", "Backup & restore"],
        key="patient_tab37",
        on_change="rerun",
    )
    with reg:
        new_pid = S.get("last_registered32")
        if S.pop("just_registered33", False) and new_pid in people:
            st.success(
                "Registered " + new_pid + ". Continue to the screening questions."
            )
        if (
            new_pid in people
            and people[new_pid].get("consent")
            and st.button(
                "Start screening for " + people[new_pid]["name"],
                key="screen_registered" + new_pid,
                icon=":material/add_a_photo:",
                type="primary",
            )
        ):
            S.pop("fromscreen37", None)
            start_visit(new_pid)
            st.switch_page(S.routes32["Predict"])
        st.caption(
            "Enter a name or study alias and either age or birth date. Contact and medical details are optional."
        )
    with (
        reg,
        st.form("register32" + str(S.get("generation33", 0)), clear_on_submit=False),
    ):
        name = st.text_input("Full name or study alias", max_chars=70).strip()
        a, b = st.columns(2)
        dob = a.date_input(
            "Date of birth", None, min_value=date(1900, 1, 1), max_value=date.today()
        )
        age = b.number_input("Age if date unavailable", 0, 130, value=None)
        gender = a.selectbox(
            "Gender", ["Prefer not to say", "Female", "Male", "Intersex", "Other"]
        )
        phone = b.text_input("Contact number", max_chars=25)
        email = a.text_input("Email", max_chars=90)
        address = b.text_input("Address", max_chars=120)
        diabetes = a.selectbox(
            "Diabetes type", ["Unknown", "Type 1", "Type 2", "Gestational", "Other"]
        )
        duration = b.text_input("Diabetes duration", max_chars=50)
        medical = a.text_area("Medical history", max_chars=500)
        eyes = b.text_area("Eye history", max_chars=500)
        process = st.checkbox("Permission for image processing has been recorded.")
        storage = st.checkbox(
            "Permission for persistent storage and record export has been recorded."
            if casework.user() and casework.settings().get("database")
            else "Permission for session storage and record export has been recorded."
        )
        override = st.checkbox("Allow a duplicate after reviewing a match.")
        if st.form_submit_button("Register patient", type="primary"):
            phone, email = phone.strip(), email.strip()
            error = records.valid_profile(name, phone, email, dob, age)
            duplicate = records.duplicate(people, name, phone, email)
            if error:
                st.error(error)
            elif not process or not storage:
                st.error("Confirm both permissions separately for this patient.")
            elif duplicate and not override:
                st.warning(
                    "A name, email or phone number matches another record. Review the existing record first."
                )
            elif len(people) >= 200:
                st.error("Session full. Save a backup first.")
            else:
                pid = "P" + uuid.uuid4().hex[:10]
                people[pid] = dict(
                    name=name,
                    phone=phone,
                    dob=str(dob or ""),
                    age=str(age if age is not None else ""),
                    gender=gender,
                    email=email,
                    address=address,
                    diabetes=diabetes,
                    duration=duration,
                    medical=medical,
                    eyes=eyes,
                    consent=datetime.now(timezone.utc).isoformat(),
                )
                S.last_registered32 = pid
                records.audit(S.db, "Registered", pid, S.get("staff33", "Session"))
                S.generation33 = S.get("generation33", 0) + 1
                S.just_registered33 = True
                casework.sync()
                st.rerun()
    with search:
        query = (
            st.text_input("Search by ID, name, phone or email", key="patient_search37")
            .lower()
            .strip()
        )
        matches = [
            k
            for k, p in people.items()
            if query in " ".join([k, p["name"], p["phone"], p["email"]]).lower()
        ]
        if not matches:
            st.info("No matching records. Check your search or use Register patient.")
        else:
            if S.get("patient_record37") not in matches:
                S.patient_record37 = matches[0]
            pid = st.selectbox(
                "Patient record",
                matches,
                format_func=lambda k: k + " · " + people[k]["name"],
                key="patient_record37",
            )
            if st.button(
                "Screen selected patient",
                icon=":material/add_a_photo:",
                disabled=not people[pid].get("consent"),
            ):
                start_visit(pid)
                st.switch_page(S.routes32["Predict"])
            person = people[pid]
            with st.expander("Patient details"):
                st.text(person["name"] + " · " + pid)
                for label, field in [
                    ("Date of birth", "dob"),
                    ("Recorded age", "age"),
                    ("Phone", "phone"),
                    ("Email", "email"),
                    ("Address", "address"),
                    ("Gender", "gender"),
                    ("Diabetes", "diabetes"),
                    ("Duration", "duration"),
                    ("Medical history", "medical"),
                    ("Eye history", "eyes"),
                ]:
                    if person.get(field):
                        st.text(label + " · " + person[field])
                st.caption(
                    "Permission recorded"
                    if person.get("consent")
                    else "Permission withdrawn"
                )
            rows = [r for r in S.db["rows"] if r["patient"] == pid]
            edit_profile(pid, people[pid], rows)
            visit_compare(rows)
            st.write(f"{len(rows)} linked screenings")
            if rows:
                st.dataframe(summary(rows), hide_index=True)
                if st.button("View patient history"):
                    visit.navigate("History", open37=pid)
            notes = [
                e for e in S.db.get("reviews", []) if e["id"] in {r["id"] for r in rows}
            ]

            def archive():
                return records.patient_zip(person, rows, notes)

            stamp = hashlib.sha256(
                records.as_text([people[pid], rows, notes])
            ).hexdigest()

            def exported():
                S.exported32 = stamp

            st.caption(
                "The ZIP contains the full record, examination notes and reports. Keep it private."
            )
            st.download_button(
                "Download patient ZIP",
                archive,
                pid + ".zip",
                "application/zip",
                on_click=exported,
                key="export" + pid,
            )
            with st.expander("Encrypted copy of this patient only"):
                secret = st.text_input(
                    "Patient backup passphrase (12+ characters)",
                    type="password",
                    max_chars=256,
                    key="pass" + pid,
                )
                if len(secret) >= 12:
                    subset = dict(patients={pid: people[pid]}, rows=rows, reviews=notes)
                    st.download_button(
                        "Download encrypted patient backup",
                        lambda: records.backup(subset, secret),
                        pid + ".rvault",
                        key="private" + pid,
                        on_click=exported,
                    )
            ok = S.get("exported32") == stamp
            st.caption(
                "Download the latest patient ZIP or encrypted patient copy to enable deletion. You can undo the most recent deletion in this session."
            )
            sure = st.checkbox(
                "I saved the latest export and want to delete this patient and linked screenings.",
                disabled=not ok,
                key="confirm" + stamp,
            )
            if st.button("Delete patient and history", disabled=not (ok and sure)):
                S.trashed_patient37 = (pid, people[pid], rows, notes)
                S.pop("summary_pdf37", None)
                S.pop("summary_key37", None)
                del people[pid]
                S.db["rows"] = [r for r in S.db["rows"] if r["patient"] != pid]
                S.db["reviews"] = [
                    e
                    for e in S.db.get("reviews", [])
                    if e.get("id") not in {r["id"] for r in rows}
                ]
                S.pop("trash33", None)
                S.pop("trashnotes33", None)
                records.audit(S.db, "Patient deleted", pid, S.get("staff33", "Session"))
                S.notice37 = "Patient removed. You can undo this on the Patients page."
                if (visit.active() or {}).get("pid") == pid:
                    reset_exam()
                casework.sync()
                st.rerun()
    with store:
        st.caption(
            f"{len(S.db['rows'])} of 40 screenings · {len(records.as_text(S.db)) / 1024**2:.1f} MiB used · 30 MiB screening limit"
        )
        if S.db.get("events"):
            with st.expander("Session activity"):
                st.dataframe(S.db["events"][::-1], hide_index=True)
        st.write(
            "Backups contain saved patient records, reports and review notes. Keep the file and passphrase separately. They cannot be recovered for you."
        )
        existing = bool(people or S.db["rows"])
        nonce = str(S.get("vaultgen37", 0))
        pw = st.text_input(
            "Backup passphrase (12+ characters)",
            type="password",
            max_chars=256,
            key="vaultpw" + nonce,
        )
        if len(pw) < 12:
            st.caption(
                "Enter at least 12 characters and press Enter to enable downloads or restoration."
            )
        if existing:
            if len(pw) >= 12:
                st.download_button(
                    "Save encrypted backup",
                    lambda db=S.db, secret=pw: records.backup(db, secret),
                    "RetinaAI.rvault",
                    on_click="ignore",
                    key="fullvault" + nonce,
                )
            st.caption(
                "You can also add records from an existing backup. Conflicting records are never overwritten."
            )
        upload = st.file_uploader(
            "Restore your encrypted backup",
            type="rvault",
            max_upload_size=32,
            key="vaultsource" + nonce,
        )
        if st.button(
            "Check backup" if existing else "Restore records",
            disabled=not upload or len(pw) < 12,
        ):
            S.pop("pending37", None)
            try:
                db = records.restore(upload.getvalue(), pw)
            except Exception:
                st.error(
                    "Cannot open backup. Check the file and passphrase. No changes were made."
                )
            else:
                if existing:
                    try:
                        visit.merge(S.db, db)
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        S.pending37 = (hashlib.sha256(upload.getvalue()).digest(), db)
                else:
                    apply_import(db)
        if S.get("pending37"):
            digest, incoming = S.pending37
            if not upload or hashlib.sha256(upload.getvalue()).digest() != digest:
                S.pop("pending37")
            else:
                st.info(
                    f"Backup contains {len(incoming['patients'])} patients and {len(incoming['rows'])} reports. Identical records will be skipped. Existing reports and permissions stay unchanged."
                )
                if st.button("Add records to workspace", type="primary"):
                    try:
                        combined = visit.merge(S.db, incoming)
                    except ValueError as exc:
                        st.error(str(exc))
                    else:
                        apply_import(combined)
                if st.button("Cancel import"):
                    S.pop("pending37")
                    S.vaultgen37 = S.get("vaultgen37", 0) + 1
                    st.rerun()


def apply_import(db):
    S.db = db
    for k in (
        "trash33",
        "trashnotes33",
        "pending37",
        "trashed_patient37",
        "downloaded33",
        "exported32",
        "last_registered32",
    ):
        S.pop(k, None)
    S.vaultgen37 = S.get("vaultgen37", 0) + 1
    S.tab37 = "Search patients"
    S.notice37 = f"Workspace updated · {len(db['patients'])} patients and {len(db['rows'])} screenings."
    records.audit(S.db, "Backup restored", "Workspace", S.get("staff33", "Session"))
    casework.sync()
    st.rerun()


def history():
    title(
        "Records",
        "Prediction history",
        "Search the current session. Demo results are never added.",
    )
    if "open37" in S:
        S.filter_epoch37 = S.get("filter_epoch37", 0) + 1
        S.history_query37 = S.pop("open37")
        S.pop("queue37", None)
    suffix = str(S.get("filter_epoch37", 0))
    a, b, c = st.columns(3)
    query = (
        a.text_input(
            "Name, image, patient ID or report ID",
            key="filterq" + suffix,
            value=S.get("history_query37", ""),
        )
        .casefold()
        .strip()
    )
    S.history_query37 = query
    label = b.selectbox(
        "Consensus grade", ["All grades", *NAMES], key="filterlabel" + suffix
    )
    when = c.date_input("Screening date", value=None, key="filterdate" + suffix)
    d, e = st.columns(2)
    side = d.selectbox("Eye", ["Either", "Right", "Left"], key="filterside" + suffix)
    status = e.selectbox(
        "Model status",
        ["All results", "Inconclusive", "Models agree, clear lead"],
        key="filterstatus" + suffix,
    )
    if st.button("Clear filters", type="tertiary"):
        S.open37 = ""
        st.rerun()
    if S.get("trash33") and st.button("Undo last screening deletion"):
        old = S.trash33
        if (
            len(S.db.get("reviews", [])) + len(S.get("trashnotes33", [])) <= 500
            and old["patient"] in S.db["patients"]
            and len(S.db["rows"]) < 40
            and len(records.as_text(S.db))
            + len(records.as_text([old, S.get("trashnotes33", [])]))
            < 31 * 1024**2
        ):
            S.db["rows"].insert(0, S.pop("trash33"))
            S.db.setdefault("reviews", []).extend(S.pop("trashnotes33", []))
            records.audit(S.db, "Screening restored", old["id"])
            casework.sync()
            st.rerun()
        else:
            st.warning("Patient missing or workspace full.")
    pool = casework.reminders()
    rows = list(
        records.filtered(pool, query, label, when, side, status, S.db["patients"])
    )
    if not rows:
        st.info("No matching screenings.")
        st.page_link(
            S.routes32["Predict"],
            label="Analyze an image",
            icon=":material/add_a_photo:",
        )
        return
    st.dataframe(summary(rows), hide_index=True, width="stretch")
    st.download_button(
        "Export filtered CSV",
        records.history_csv(rows),
        "history.csv",
        "text/csv",
        on_click="ignore",
    )
    r = rows[
        st.selectbox(
            "Open screening",
            range(len(rows)),
            format_func=lambda i: (
                rows[i]["date"] + " · " + rows[i]["file"] + " · " + rows[i]["id"]
            ),
        )
    ]
    r = next(r0 for r0 in S.db["rows"] if r0["id"] == r["id"])
    st.caption(
        "The table and CSV show matching eyes only. Opened reports retain the full visit."
    )
    with st.expander("Verify report"):
        st.code("SCR-" + r["id"].upper())
        st.caption(
            "Scan the QR to find the report ID. Check exact file equality against this stored copy. This cannot verify a clinician signature."
        )
        candidate = st.file_uploader(
            "Original report PDF",
            type=["pdf"],
            max_upload_size=12,
            key="verify" + r["id"],
        )
        if candidate:
            if hashlib.sha256(candidate.getvalue()).hexdigest() == records.digest(r):
                st.success("Exact stored PDF match")
            else:
                st.warning("Different file or an edited version.")
    patient = S.db["patients"].get(r["patient"])
    if patient:
        st.text(patient["name"] + " · " + r["patient"])
        if st.button("Open patient record"):
            visit.navigate("Patients", tab37="Search patients", pick37=r["patient"])
        if patient.get("consent") and st.button("Start follow-up screening"):
            start_visit(r["patient"])
            st.switch_page(S.routes32["Predict"])
    if r["details"]:
        with st.expander("Examination details"):
            for name, value in r["details"].items():
                if value:
                    st.text(name + " · " + str(value))
    scores(r)
    casework.review_panel(r)
    downloaded = S.get("downloaded33") == records.digest(r)
    st.caption(
        "Download the original PDF before deleting. Only the most recent removal can be undone in this session."
    )
    if (
        st.checkbox(
            "I saved this PDF and want to remove this screening",
            key="delete" + r["id"],
            disabled=not downloaded,
        )
        and downloaded
        and st.button("Delete screening")
    ):
        S.trash33 = r
        S.pop("summary_key37", None)
        S.pop("summary_pdf37", None)
        S.trashnotes33 = [i for i in S.db.get("reviews", []) if i["id"] == r["id"]]
        S.db["reviews"] = [i for i in S.db.get("reviews", []) if i["id"] != r["id"]]
        records.audit(S.db, "Screening removed", r["id"])
        S.db["rows"].remove(r)
        casework.sync()
        if S.get("current32", {}).get("id") == r["id"]:
            reset_exam()
        S.open37 = ""
        st.rerun()


def analytics():
    title(
        "Research",
        "Analytics",
        "Session results are separate from historical test datasets.",
    )
    mine, bench, past = st.tabs(["Your session", "Benchmarks", "Training history"])
    with mine:
        rows = S.db["rows"]
        a, b, c = st.columns(3)
        a.metric("Screenings", len(rows))
        b.metric("Patients", len(S.db["patients"]))
        c.metric(
            "Grade disagreements",
            sum(
                score_index(v["scores"]) != score_index(v["review"])
                for r in rows
                for v in views(r).values()
            ),
        )
        if rows:
            all_eyes = [v for row in rows for v in views(row).values()]
            st.caption(
                f"{sum(bool(flags(v)) for v in all_eyes)} of {len(all_eyes)} eyes inconclusive. Chart counts top consensus grades including uncertain outputs."
            )
            st.bar_chart(
                pd.DataFrame(
                    {
                        "Grade": NAMES,
                        "Count": [
                            sum(
                                score_index(v["scores"]) == i
                                for r in rows
                                for v in views(r).values()
                            )
                            for i in range(5)
                        ],
                    }
                ),
                x="Grade",
                y="Count",
                color="#00776d",
            )
        else:
            st.info(
                "Analyze an authorized photograph to see your grade distribution. Demo photos are excluded."
            )
    with bench:
        data = json.loads((DOCS / "bench.json").read_text())
        st.subheader("Five-grade results")
        st.caption(
            "5,242 internal images, including 335 mild cases. External agreement uses 2,999 FDR26 images. Historical results do not validate this deployment."
        )
        st.dataframe(
            pd.DataFrame(
                data["grading"],
                columns=[
                    "Model",
                    "Accuracy",
                    "Mild correct",
                    "Normal as mild",
                    "Normal as DR",
                    "External",
                ],
            ),
            hide_index=True,
        )
        with st.expander("Missed grades and false positives"):
            st.caption(
                "Historical image counts before the new quality checks. Each row describes one classifier independently. Reference grades 2–4 are grouped for this analysis."
            )
            st.dataframe(
                pd.DataFrame(
                    [
                        [
                            "Internal · Consensus",
                            "225 / 335",
                            "889 / 2215",
                            "131 / 2692",
                        ],
                        [
                            "Internal · Mild review",
                            "237 / 335",
                            "1150 / 2215",
                            "43 / 2692",
                        ],
                        ["External · Consensus", "641 / 701", "872 / 1794", "8 / 504"],
                        [
                            "External · Mild review",
                            "646 / 701",
                            "1038 / 1794",
                            "1 / 504",
                        ],
                    ],
                    columns=[
                        "Dataset and classifier",
                        "Mild called No DR",
                        "Grade 2–4 called 0–1",
                        "No DR called 2–4",
                    ],
                ),
                hide_index=True,
            )
            st.caption(
                "The two models can agree and still miss disease. No current validation supports clinical use."
            )
        st.subheader("Tiny lesions · desktop only")
        st.dataframe(
            pd.DataFrame(
                data["lesions"],
                columns=[
                    "Layer",
                    "Microaneurysms",
                    "Haemorrhages",
                    "Unmatched regions",
                ],
            ),
            hide_index=True,
        )
        st.caption(
            "87 images. The web detail preview uses a different model configuration."
        )
        st.download_button(
            "Download comparison CSV",
            (DOCS / "scores.csv").read_bytes(),
            "scores.csv",
            "text/csv",
            on_click="ignore",
        )
    with past:
        st.caption(
            "Archived V1 grading run. These charts do not describe the current portable models."
        )
        log = pd.read_csv(DOCS / "legacy-training.csv").set_index("epoch")
        st.line_chart(log[["accuracy", "val_accuracy"]])
        st.line_chart(log[["loss", "val_loss"]])
        mat = pd.read_csv(DOCS / "legacy-matrix.csv", index_col=0)
        st.subheader("Confusion matrix")
        st.caption("Rows show labelled grades. Columns show predicted grades.")
        st.dataframe(mat)
        st.dataframe(
            pd.DataFrame(
                {
                    "Precision": mat.values.diagonal() / mat.sum(axis=0),
                    "Recall": mat.values.diagonal() / mat.sum(axis=1),
                }
            )
        )


def information():
    title(
        "Research",
        "Model information",
        "V3.7 uses the verified 3.1 portable models on the server. This is a software upgrade with no new training.",
    )
    a, b = st.columns(2)
    for col, name, accuracy, mild, external in [
        (a, "Consensus", "68.01%", "23", "24.27%"),
        (b, "Mild review", "65.57%", "55", "23.14%"),
    ]:
        with col.container(border=True):
            st.subheader(name)
            st.metric("Internal exact grading", accuracy)
            st.write(
                mild
                + " of 335 mild cases correctly graded. External agreement "
                + external
                + "."
            )
    st.write(
        "Both score distributions use a padded 224 × 224 image. The fundus check can still accept unsuitable images. Both classifiers miss many mild cases."
    )
    st.write(
        "The detail model processes 24 overlapping tiles from a 1536 × 1024 preview. Highlighted regions can be false positives. Occlusion sensitivity shows changes in a score when part of the input is covered."
    )
    st.write("Grade labels in order · " + " · ".join(NAMES))
    st.link_button("Methods and limitations", REPO + "/blob/main/RELEASE31.md")
    if st.button("Check analysis service"):
        model, detail = runtime()
        st.success("Both verified models are loaded on this server.")
        try:
            from PIL import features

            for family in ("", "Devanagari", "Kannada", "Telugu", "Tamil"):
                language.font(family, 40)
            if features.check("raqm"):
                st.success(
                    "All five summary fonts and complex text support are available."
                )
            else:
                st.warning(
                    "Complex text support unavailable. The host requires FriBidi and a Pillow build with libraqm."
                )
        except OSError:
            st.warning("Some bundled fonts are unavailable on this host.")


def about():
    title(
        "RetinaAI 3.7",
        "About the project",
        "A non-commercial student research project for exploring diabetic retinopathy grading.",
    )
    st.write(
        "Compare image scores, review small regions and download a screening report. This tool is experimental and cannot replace a professional examination."
    )
    st.subheader("Data and privacy")
    st.write(
        "Use only permitted, de-identified images and fictional records. Uploads go to the Streamlit server. Public records stay in session memory. Staff records can persist in configured encrypted storage. Save an encrypted backup before reloading or leaving. PDF, CSV and ZIP exports are unencrypted."
    )
    st.write(
        "The demo is the public CC0 fundus photograph by Mikael Häggström supplied with scikit-image. The interactive background is an illustration."
    )
    st.markdown(
        f"[Documentation]({REPO}#readme) · [Source code]({REPO}) · [Project issues]({REPO}/issues) · [Data credits]({REPO}/blob/main/gpu/CREDITS.md)"
    )
    if casework.user():
        st.info(
            "Use Sign out to close the staff session. Configured encrypted storage survives sign-out."
        )
        return
    if st.checkbox("I saved any records I need and want to clear this session."):
        if st.button("Clear session"):
            S.clear()
            st.rerun()


@st.dialog("Privacy policy", icon=":material/shield:")
def privacy():
    st.write(
        "RetinaAI is a student research demo. Use fictional records and authorized, "
        "de-identified images. Remove identifying details from filenames and photographs."
    )
    st.markdown("**What the app processes**")
    st.write(
        "Patient entries, answers and photographs go to the Streamlit server to run "
        "the models, display results and prepare reports. The app does not send your "
        "report to a doctor, book visits or use your uploads for training."
    )
    st.markdown("**Your session and downloads**")
    st.write(
        "Public demo records are held in server session memory. Configured staff accounts can use separate encrypted storage. A reload or a lost "
        "connection may clear them. Use About → Clear session to remove session records. "
        "The demo case stays out of history."
    )
    st.write(
        "PDF, CSV, JSON and ZIP exports are unencrypted. Keep them private. "
        "Clearing the session does not delete downloads. For an encrypted backup, "
        "use Patients → Backup & restore."
    )
    st.markdown(
        "The host may process connection information under its "
        "[privacy notice](https://www.snowflake.com/en/legal/privacy/privacy-policy/)."
    )


def top_bar(routes, current):
    links = [
        ("Dashboard", "Home"),
        ("Patients", "Patients"),
        ("Predict", "Screening"),
        ("History", "History"),
        ("Analytics", "Analytics"),
        ("Model_Info", "Models"),
        ("About", "About"),
    ]
    active = next(
        i
        for i, (slug, _) in enumerate(links, 1)
        if routes[slug].url_path == current.url_path
    )
    icon = base64.b64encode((DOCS / "icon.svg").read_bytes()).decode()
    st.html(
        f"<style>.st-key-navlinks > div:nth-child({active}) a"
        "{background:#d2f2ea;color:#005e57;box-shadow:inset 0 -2px #008475}"
        "</style>"
    )
    with st.container(
        key="topbar", horizontal=True, vertical_alignment="center", gap=None
    ):
        st.html(
            f'<div class="wordmark"><img alt="" src="data:image/svg+xml;base64,{icon}">'
            + "<span>Retina<b>AI</b></span></div>",
            width="content",
        )
        with st.container(
            key="navlinks",
            horizontal=True,
            gap=None,
            width="content",
            horizontal_alignment="center",
            vertical_alignment="center",
        ):
            for slug, name in links:
                st.page_link(routes[slug], label=name, width="content")


@st.fragment
def footer():
    with st.container(
        key="footbar", horizontal=True, vertical_alignment="center", gap="small"
    ):
        st.html(
            f'<div class="credits">© {date.today().year} RetinaAI &nbsp;·&nbsp; Research use only</div>',
            width="content",
        )
        if st.button("Privacy policy", type="tertiary", key="privacy_notice"):
            privacy()
        st.markdown(
            f"[Documentation]({REPO}#readme) &nbsp; · &nbsp; [GitHub]({REPO}) "
            f"&nbsp; · &nbsp; [Report an issue]({REPO}/issues)",
            width="content",
        )


def run():
    st.set_page_config(
        page_title="RetinaAI · Screening workspace",
        page_icon=":material/visibility:",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.html("<style>" + (ROOT / "web32.css").read_text() + "</style>")
    S.setdefault("db", {"patients": {}, "rows": []})
    routes = {}
    for slug, fn, name, icon in [
        ("Dashboard", dashboard, "Dashboard", "space_dashboard"),
        ("Predict", predict, "Image prediction", "add_a_photo"),
        ("Patients", patients, "Patients", "groups"),
        ("History", history, "Prediction history", "history"),
        ("Analytics", analytics, "Analytics", "monitoring"),
        ("Model_Info", information, "Model information", "neurology"),
        ("About", about, "About project", "info"),
    ]:
        routes[slug] = st.Page(
            fn,
            title=name,
            icon=f":material/{icon}:",
            url_path=slug,
            default=slug == "Dashboard",
        )
    S.routes32 = routes
    page = st.navigation(list(routes.values()), position="hidden")
    if st.query_params.get("service") == "provision":
        provision()
        return
    if page.title != "Patients":
        S.pop("pending37", None)
    top_bar(routes, page)
    casework.access()
    casework.sync(load=True)
    if casework.user() and casework.settings().get("database"):
        st.caption(
            "Encrypted staff storage · "
            + (
                "Shared with your configured team"
                if casework.user().get("team")
                else "Private to this account"
            )
            + " · Saved records persist after sign-out."
        )
    information_access()
    if S.get("notice37") and not S.get("sync_error37"):
        st.success(S.pop("notice37"))
    page.run()
    casework.sync()
    footer()


def provision():
    """Deployment maintenance. Can only install the exact approved byte sequence, never read it back."""
    st.title("Server provisioning")
    if all((ai.CACHE / n).exists() for n in ai.SIZES):
        try:
            for n in ai.SIZES:
                ai.verify(n, (ai.CACHE / n).read_bytes())
        except (ai.Unavailable, OSError):
            st.warning(
                "Local model verification failed. Supply the verified deployment bundle."
            )
        else:
            runtime()
            st.success("Verified private runtime installed.")
            return
    package = st.file_uploader("Deployment bundle", type=["r32"], max_upload_size=24)
    if package and st.button("Install verified release"):
        try:
            ai.install(package.getvalue())
        except (ai.Unavailable, OSError):
            st.error("Release could not be verified or installed.")
            return
        runtime()
        st.success("Verified private runtime installed.")
