"""RetinaAI web workspace. Cache only public assets and verified inference sessions."""

import base64, uuid, hashlib, json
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


def dashboard():
    left, right = st.columns([1.04, 1], vertical_alignment="center")
    with left:
        st.html("""<div class="eyebrow">Retinal imaging lab &nbsp; / &nbsp; V3.2.2</div>
        <h1 class="main-title">Retinal screening,<br><em>in focus.</em></h1>
        <p class="intro">Explore a fundus photograph, compare two experimental grades and inspect small regions in detail.</p>""")
        if st.button(
            "Start screening",
            type="primary",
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
        on_click="ignore",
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
                    side: {k: v[k] for k in ("scores", "review")}
                    for side, v in views(r).items()
                },
            }
        ),
        r["id"] + ".json",
        "application/json",
        key="json" + r["id"],
        on_click="ignore",
    )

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
    for k in ["current32", "overlay32", "map32", "bound32"]:
        S.pop(k, None)


def reset_exam():
    clear_result()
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
    if "flow32" not in S:
        reset_exam()
    st.subheader("1 · Select patient", anchor=False)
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
    if st.button("Register a new patient", icon=":material/person_add:"):
        reset_exam()
        st.switch_page(S.routes32["Patients"])
    if not pid:
        st.info(
            "Register a patient first or choose the demo patient to try the full workflow."
        )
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
        st.error("This record requires processing and storage permission.")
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
    st.subheader("2 · Basic questions and examination", anchor=False)
    flow = S.flow32
    if S.get("exam32", {}).get("pid", pid) != pid:
        reset_exam()
        st.rerun()
    if "exam32" not in S:
        edit = S.pop("edit32", None)
        if edit and edit["pid"] == pid:
            S[flow + "day"] = date.fromisoformat(edit["day"])
            if not demo:
                S[flow + "eye"] = edit["eye"]
            fields = {
                "Sudden vision changes": "urgent",
                "Other vision symptoms": "symptoms",
                "Prior retinal treatment": "prior",
                "Diabetes history": "diabetes",
                "Examination notes": "notes",
            }
            for k, v in edit["details"].items():
                if k in fields:
                    S[flow + fields[k]] = v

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
            if sudden == "Yes":
                st.error(URGENT)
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
            consent = demo or st.checkbox(
                "I have permission to process this patient's de-identified photograph and save the report in this session.",
                key=flow + "permission",
            )
            if st.button(
                "Continue to images",
                type="primary",
                icon=":material/arrow_forward:",
                icon_position="right",
            ):
                if not all([eye, sudden, symptoms, prior, day]):
                    st.warning(
                        "Choose the eye, screening date and an answer to all three questions."
                    )
                elif person.get("dob") and str(day) < person["dob"]:
                    st.warning(
                        "The screening date must be on or after the date of birth."
                    )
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
    if details["Sudden vision changes"] == "Yes":
        st.error(URGENT)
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
        S.edit32 = exam
        clear_result()
        st.rerun()
    st.subheader("3 · Retinal photographs", anchor=False)
    sides = ["Right", "Left"] if eye == "Both" else [eye]
    photos = {}
    inputs = {}
    if demo:
        from skimage import data

        photos["Left"] = Image.fromarray(data.retina())
        inputs["Left"] = ("Demo retina.png", "demo")
    else:
        for side in sides:
            suffix = exam["visit"] + side
            source = st.radio(
                side + " eye source",
                ["Upload image", "Camera"],
                key=suffix + "src",
                horizontal=True,
                on_change=clear_result,
            )
            photo = (
                st.camera_input(
                    "Capture the " + side.lower() + " fundus photograph",
                    key=suffix + "cam",
                    on_change=clear_result,
                )
                if source == "Camera"
                else st.file_uploader(
                    side + " eye · JPEG or PNG",
                    type=["jpg", "jpeg", "png"],
                    max_upload_size=12,
                    key=suffix + "file",
                    on_change=clear_result,
                )
            )
            if photo:
                try:
                    photos[side] = ai.decode(photo.getvalue())
                except ValueError as error:
                    st.error(str(error))
                    return
                inputs[side] = (
                    photo.name[:100] if source != "Camera" else side + "-camera.jpg",
                    hashlib.sha256(photos[side].tobytes()).hexdigest(),
                )
        if len(photos) != len(sides):
            return
        if len(sides) == 2 and inputs["Right"][1] == inputs["Left"][1]:
            st.warning(
                "The same photograph was supplied twice. Use one distinct image per eye."
            )
            return
    binding = (exam["visit"], tuple(inputs.items()))
    if S.get("bound32") != binding:
        clear_result()
        S.bound32 = binding
    small = {}
    better = {}
    for side, im in photos.items():
        ok, contrast, colour = ai.quality(im)
        small[side] = ImageOps.contain(im, (820, 820))
        better[side] = ImageOps.autocontrast(small[side], cutoff=1)
        a, b = st.columns(2)
        a.image(small[side], caption=side + " · Original", width="stretch")
        b.image(better[side], caption=side + " · Enhanced preview", width="stretch")
        st.caption(
            f"{im.width} × {im.height} px   ·   Green channel contrast {contrast}   ·   Retinal colour coverage {colour}%"
        )
        if not ok:
            st.warning(
                side
                + " eye lacks sufficient retinal colour or contrast. Replace it before continuing."
            )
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
        model, _ = runtime()
        results = {}
        for side, im in photos.items():
            try:
                results[side] = dict(ai.grade(model, im), file=inputs[side][0])
            except ValueError as error:
                st.warning(side + " eye · " + str(error))
                return
            except Exception:
                st.error("Analysis could not finish. No report was saved.")
                return
        r = {
            **results[sides[0]],
            "eyes": results,
            "id": uuid.uuid4().hex[:12],
            "file": " / ".join(x[0] for x in inputs.values()),
            "patient": pid,
            "eye": eye,
            "date": day,
            "details": details.copy(),
            "demo": demo,
        }
        try:
            r["pdf"] = base64.b64encode(
                records.report(r, small, better, person)
            ).decode()
        except ValueError as e:
            st.warning(str(e))
            return
        if not demo:
            if len(records.as_text(S.db)) + len(records.as_text(r)) > 30 * 1024**2:
                st.warning(
                    "Save a backup before starting a new session. Adding this visit would exceed the backup size limit."
                )
                return
            S.db["rows"].insert(0, r)
        S.current32 = r
    if "current32" not in S:
        return
    r = S.current32
    st.subheader("4 · Results and report", anchor=False)
    st.success(
        "Fundus check passed · "
        + ("Demo only" if demo else "Saved to prediction history")
    )
    scores(r)
    if st.button("Start new screening"):
        start_visit()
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
    im = photos[side]
    r = r["eyes"][side]
    st.subheader("Image explorer")
    st.caption(
        "These views are exploratory. Highlighted areas do not establish the presence of a lesion."
    )
    detail = min(im.size) >= 768
    a, b = st.columns(2)
    if a.button("Inspect tiny regions", disabled=not detail, icon=":material/zoom_in:"):
        with st.spinner("Checking 24 overlapping regions…"):
            S.overlay32 = ai.spots(runtime()[1], im)
    if not detail:
        st.caption("The tiny region view requires at least 768 pixels per side.")
    if b.button("Explain prediction", icon=":material/grid_view:"):
        with st.spinner("Checking the effect of hiding image regions…"):
            S.map32 = ai.explain(
                runtime()[0], im, score_index(r["scores"]), max(r["scores"])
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
        index=len(choices) - 1 if len(choices) > 2 else 0,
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
        "Use fictional details only. Records stay in this server session until you clear it or it expires. Save an encrypted backup to reopen them later.",
    )
    people = S.db["patients"]
    reg, search, store = st.tabs(
        ["Register patient", "Search patients", "Backup & restore"]
    )
    with reg, st.form("register32", clear_on_submit=False):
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
            "Permission for session storage and record export has been recorded."
        )
        override = st.checkbox("Allow a duplicate after reviewing a match.")
        if st.form_submit_button("Register patient", type="primary"):
            duplicate = any(
                p["name"].casefold() == name.casefold() or phone and p["phone"] == phone
                for p in people.values()
            )
            if not name or (not dob and age is None) or not process or not storage:
                st.error("Enter a name, date of birth or age, and both permissions.")
            elif duplicate and not override:
                st.warning(
                    "A name or phone number matches another record. Review the existing record first."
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
                st.success(
                    "Registered " + pid + ". Continue to the screening questions."
                )
    with reg:
        new_pid = S.get("last_registered32")
        if new_pid in people and st.button(
            "Start screening for " + people[new_pid]["name"],
            key="screen_registered",
            icon=":material/add_a_photo:",
        ):
            start_visit(new_pid)
            st.switch_page(S.routes32["Predict"])
    with search:
        query = st.text_input("Search by ID, name, phone or email").lower().strip()
        matches = [
            k
            for k, p in people.items()
            if query in " ".join([k, p["name"], p["phone"], p["email"]]).lower()
        ]
        if not matches:
            st.info("No matching records in this session.")
        else:
            pid = st.selectbox(
                "Patient record",
                matches,
                format_func=lambda k: k + " · " + people[k]["name"],
            )
            if st.button("Screen selected patient", icon=":material/add_a_photo:"):
                start_visit(pid)
                st.switch_page(S.routes32["Predict"])
            st.json(people[pid])
            rows = [r for r in S.db["rows"] if r["patient"] == pid]
            st.write(f"{len(rows)} linked screenings")
            if rows:
                st.dataframe(summary(rows), hide_index=True)
            archive = records.patient_zip(people[pid], rows)
            stamp = hashlib.sha256(records.as_text([people[pid], rows])).hexdigest()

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
            ok = S.get("exported32") == stamp
            sure = st.checkbox(
                "I saved the latest export and want to delete this patient and linked screenings.",
                disabled=not ok,
                key="confirm" + stamp,
            )
            if st.button("Delete patient and history", disabled=not (ok and sure)):
                del people[pid]
                S.db["rows"] = [r for r in S.db["rows"] if r["patient"] != pid]
                clear_result()
                st.rerun()
    with store:
        st.write(
            "A backup includes every session record and PDF. Your passphrase is required to restore it. Use a new session to import."
        )
        pw = st.text_input(
            "Backup passphrase (12+ characters)", type="password", max_chars=256
        )
        if len(pw) >= 12 and (people or S.db["rows"]):
            st.download_button(
                "Save encrypted backup",
                records.backup(S.db, pw),
                "RetinaAI.rvault",
                on_click="ignore",
            )
        if not people and not S.db["rows"]:
            upload = st.file_uploader(
                "Restore your encrypted backup", type="rvault", max_upload_size=32
            )
            if st.button("Restore records", disabled=not upload or len(pw) < 12):
                try:
                    db = records.restore(upload.getvalue(), pw)
                except Exception:
                    st.error("Cannot open backup. Check the file and passphrase.")
                else:
                    S.db = db
                    st.rerun()


def history():
    title(
        "Records",
        "Prediction history",
        "Search the current session. Demo results are never added.",
    )
    a, b, c = st.columns(3)
    query = a.text_input("Image name or patient ID").casefold()
    label = b.selectbox("Consensus grade", ["All grades", *NAMES])
    when = c.date_input("Screening date", value=None)
    rows = [
        r
        for r in S.db["rows"]
        if query in (r["file"] + " " + r["patient"]).casefold()
        and (
            label == "All grades"
            or any(label == NAMES[score_index(v["scores"])] for v in views(r).values())
        )
        and (not when or str(when) == r["date"])
    ]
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
    if r["details"]:
        with st.expander("Examination details"):
            st.json(r["details"])
    scores(r)
    if st.checkbox(
        "Remove this screening and its PDF", key="delete" + r["id"]
    ) and st.button("Delete screening"):
        S.db["rows"].remove(r)
        clear_result()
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
        "V3.2 uses the verified 3.1 portable models on the server. This is a software upgrade with no new training.",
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


def about():
    title(
        "RetinaAI 3.2",
        "About the project",
        "A non-commercial student research project for exploring diabetic retinopathy grading.",
    )
    st.write(
        "Compare image scores, review small regions and download a screening report. This tool is experimental and cannot replace a professional examination."
    )
    st.subheader("Data and privacy")
    st.write(
        "Use only permitted, de-identified images and fictional records. Uploads go to the Streamlit server. Records are kept in session memory. Save an encrypted backup before reloading or leaving. PDF, CSV and ZIP exports are unencrypted."
    )
    st.write(
        "The demo is the public CC0 fundus photograph by Mikael Häggström supplied with scikit-image. The interactive background is an illustration."
    )
    st.markdown(
        f"[Documentation]({REPO}#readme) · [Source code]({REPO}) · [Project issues]({REPO}/issues) · [Data credits]({REPO}/blob/main/gpu/CREDITS.md)"
    )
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
        "Records and reports are held in server session memory. A reload or a lost "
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
    top_bar(routes, page)
    page.run()
    footer()


def provision():
    """Deployment maintenance. Can only install the exact approved byte sequence, never read it back."""
    st.title("Server provisioning")
    if all((ai.CACHE / n).exists() for n in ai.SIZES):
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
