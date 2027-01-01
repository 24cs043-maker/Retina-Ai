from functools import partial
from utils.language import tr
import base64
import hashlib
import os
import time
from utils.coordination import publish
from datetime import date
import pandas as pd
import streamlit as st
from config import DR_CLASSES
from utils import workflow as wf
from utils.patient_manager import get_patient, schedule_followup
from utils.referral_manager import create_referral
from utils.reports_v2 import LANG, issue
from utils.ui import user, pick_case, display, pick_patient


def history():
    st.title("Screening history")
    data = wf.cases()
    if data:
        q = st.text_input("Find by patient name, ID or screening ID").lower()
        frame = pd.DataFrame(
            [
                {
                    k: r[k]
                    for k in (
                        "screening_date",
                        "screening_id",
                        "patient_id",
                        "full_name",
                        "right_grade",
                        "left_grade",
                        "quality_status",
                        "overall_status",
                        "model_version",
                    )
                }
                for r in data
                if q in (r["full_name"] + r["patient_id"] + r["screening_id"]).lower()
            ]
        )
        st.dataframe(frame, hide_index=True)
        if not frame.empty:
            if st.session_state.role in ("Admin", "Clinician"):
                st.download_button(
                    "Export filtered table",
                    frame.map(
                        lambda x: (
                            "'" + x
                            if isinstance(x, str)
                            and x.lstrip().startswith(("=", "+", "-", "@"))
                            else x
                        )
                    )
                    .to_csv(index=False)
                    .encode("utf-8-sig"),
                    "screenings.csv",
                )
            sid = st.selectbox("Open saved examination", frame.screening_id)
            st.session_state.active = sid
            display(wf.result_for(sid))
    else:
        st.info("No screenings recorded.")
    if st.session_state.role == "Admin":
        from utils.history_manager import get_screening_history, read_screening_report

        with st.expander("Imported history"):
            old = get_screening_history("local")
            if old:
                st.dataframe(old)
                for row in old:
                    if row["report_path"]:
                        try:
                            st.download_button(
                                "PDF · " + row["screening_id"],
                                read_screening_report("local", row["screening_id"]),
                                row["screening_id"] + ".pdf",
                            )
                        except (ValueError, KeyError, OSError):
                            st.caption("Legacy PDF unavailable.")
            else:
                st.caption("No imported records.")


def progression():
    st.title(tr("Progression"))
    patient = pick_patient()
    if not patient:
        return
    records = wf.cases(pid=patient["patient_id"])
    if not records:
        st.info("No saved screenings.")
        return
    st.caption(
        "Model grades over time, from 0 to 4. A missing grade has no numeric value. Compare image quality and model versions before interpreting changes."
    )
    chart = []
    for r in reversed(records):
        for side in ("Right", "Left"):
            g = r[side.lower() + "_grade"]
            if g in DR_CLASSES:
                chart.append(
                    {
                        "Visit": r["screening_date"] + " · " + r["screening_id"][-4:],
                        "Eye": side,
                        "Grade": DR_CLASSES.index(g),
                    }
                )
    if chart:
        import plotly.express as px

        fig = px.line(
            pd.DataFrame(chart),
            x="Visit",
            y="Grade",
            color="Eye",
            markers=True,
            range_y=[-0.2, 4.2],
        )
        fig.update_yaxes(tickvals=list(range(5)), ticktext=DR_CLASSES)
        st.plotly_chart(fig)
    eye = st.radio("Compare images", ["Right", "Left"], horizontal=True)
    for i, col in enumerate(st.columns(min(2, len(records)))):
        visit = col.selectbox(
            "Visit " + str(i + 1),
            records,
            index=len(records) - 1 if i == 0 else 0,
            key="visit" + str(i),
            format_func=lambda r: r["screening_date"] + " / " + r["screening_id"],
        )
        e = wf.result_for(visit["screening_id"])["eyes"].get(eye)
        col.caption(visit["model_version"])
        if e:
            col.image(
                base64.b64decode(e["layers"]["Original"]),
                caption=e.get("grade") or "No grade",
            )
        else:
            col.info("Eye not imaged.")


def review():
    st.title(tr("Clinician review"))
    st.caption(
        "The queue puts higher grades, retakes and uncertain outputs ahead of lower grades. Confirm the patient and eye labels."
    )
    case, res = pick_case(True)
    sid = case["screening_id"]
    st.text(
        "  ·  ".join(
            str(case.get(k) or "—")
            for k in (
                "patient_id",
                "screening_centre",
                "referring_provider",
                "diabetes_history",
                "examination_notes",
            )
        )
    )
    hide = st.toggle(
        "Hide model output and external opinions for this review", key="hide_" + sid
    )
    for reply in (
        []
        if hide
        else wf.rows(
            "SELECT response FROM consults WHERE id=? AND received IS NOT NULL", (sid,)
        )
    ):
        st.caption("External opinion · verify the sender independently")
        st.text(reply["response"])
    with st.container(key=sid):
        if hide:
            for col, (label, eye) in zip(
                st.columns(len(res["eyes"])), res["eyes"].items()
            ):
                col.image(
                    base64.b64decode(eye["layers"]["Original"]), caption=label + " eye"
                )
        else:
            display(res)
        with st.form("review" + sid):
            assessed = {}
            for col, label in zip(st.columns(len(res["eyes"])), res["eyes"]):
                grade = col.selectbox(
                    label + " eye · clinician grade",
                    ["Not recorded", *DR_CLASSES, "Ungradable"],
                    key="grade" + sid + label,
                )
                if grade != "Not recorded":
                    assessed[label] = grade
            decision = st.radio(
                tr("Decision"),
                ["Reviewed", "Repeat imaging", "Referred"],
                horizontal=True,
            )
            findings = st.text_input(
                "Clinician findings or corrected grades", max_chars=98
            )
            plan = st.text_input(tr("Plan"), max_chars=98)
            a, b = st.columns(2)
            due = a.date_input(tr("Follow-up date"), None, min_value=date.today())
            creds = b.text_input("Professional credentials", max_chars=50)
            confirm = st.checkbox(
                "I checked these images and approve this review under my account."
            )
            if st.form_submit_button(tr("Save review"), type="primary"):
                if not confirm:
                    st.warning("Confirm review before saving.")
                else:
                    wf.review(
                        user(),
                        sid,
                        decision,
                        findings,
                        creds,
                        plan,
                        due.isoformat() if due else None,
                        grades=assessed,
                    )
                    st.session_state.notice = "Review saved · " + sid
                    st.rerun()


def reports():
    st.title(tr("Reports"))
    case, res = pick_case()
    sid = case["screening_id"]
    patient = get_patient(case["patient_id"])
    st.caption(case["overall_status"] + "   /   " + case["model_version"])
    st.write(res["action"])
    rev = wf.rows("SELECT * FROM clinician_reviews WHERE screening_id=?", (sid,))
    if rev:
        st.text(
            "Review by "
            + rev[0]["reviewer_name"]
            + " · "
            + str(rev[0]["confirmed_findings"])
        )
        if rev[0].get("diagnosis"):
            st.text("Clinician grades · " + rev[0]["diagnosis"])
        st.text("Plan · " + str(rev[0]["treatment_plan"] or "—"))
    else:
        st.info("Awaiting clinician review. Copies will show this status.")
    lang = st.selectbox(
        "Patient language",
        list(LANG),
        index=list(LANG).index(st.session_state.language),
    )
    for col, label, locale in zip(
        st.columns(2), ["Clinical report", "Patient copy"], [None, lang]
    ):
        with col.container(border=True):
            st.subheader(tr(label))
            st.caption(
                "Model scores, images, referral and review"
                if not locale
                else LANG[locale][8]
            )
            key = "pdf" + sid + str(locale) + case["overall_status"]
            if st.button("Prepare " + label.lower(), key="prep" + key):
                st.session_state[key] = True
            if key in st.session_state:
                st.download_button(
                    tr("Download PDF"),
                    partial(issue, user(), patient, case, res, locale),
                    on_click="ignore",
                    file_name=sid + "_" + label.replace(" ", "_") + ".pdf",
                    mime="application/pdf",
                    key="dl" + key,
                )
                st.caption(
                    "The latest review and active visits are loaded at download. Keep copies private."
                )
    with st.expander("Screening details"):
        display(res)


def verify():
    st.title("Verify a report")
    f = st.file_uploader("Original PDF", type=["pdf"])
    code = (
        st.text_input("Or enter the reference from the QR code")
        .upper()
        .removeprefix("RAI2-")
        .strip()
    )
    fingerprint = (
        st.text_input("Or paste a SHA-256 fingerprint from the Android companion")
        .strip()
        .lower()
    )
    if f:
        fingerprint = hashlib.sha256(f.getvalue()).hexdigest()
        st.code(fingerprint)
    if f or code or fingerprint:
        hits = wf.rows(
            "SELECT id,created FROM receipts WHERE digest=?"
            if fingerprint
            else "SELECT id,created FROM receipts WHERE code=?",
            (fingerprint or code,),
        )
        if hits:
            st.success(
                (
                    "Exact file match"
                    if fingerprint
                    else "Reference found. Upload the PDF to check its contents."
                )
                + " · "
                + hits[0]["id"]
                + " · "
                + hits[0]["created"]
            )
        else:
            st.warning("No match in this local installation.")
    st.caption(
        "A match identifies an issued copy. It does not establish clinical accuracy or the latest review status."
    )


def referrals():
    st.title("Referrals and follow-up")
    for table, key, field, states in (
        (
            "referrals",
            "referral_id",
            "referral_status",
            ["Pending", "Booked", "Completed", "Cancelled"],
        ),
        ("followups", "followup_id", "status", ["Pending", "Completed", "Cancelled"]),
    ):
        st.subheader(tr("Referrals") if table == "referrals" else "Follow-up schedule")
        items = wf.rows(
            "SELECT * FROM "
            + table
            + " ORDER BY "
            + ("created_at DESC" if table == "referrals" else "followup_date")
        )
        if not items:
            st.caption("No entries.")
            continue
        st.dataframe(items, hide_index=True)
        selected = st.selectbox(
            "Update " + table,
            items,
            format_func=lambda r, k=key: r["patient_id"] + " / " + r[k],
        )
        with st.form("status" + selected[key]):
            status = st.selectbox("Status", states, index=states.index(selected[field]))
            if table == "referrals":
                provider = st.text_input(
                    "Provider", selected["provider_name"] or "", max_chars=48
                )
                clinic = st.text_input(
                    "Clinic", selected["provider_clinic"] or "", max_chars=48
                )
                appt = st.text_input(
                    "Appointment", selected["appointment_at"] or "", max_chars=30
                )
                urgency = st.selectbox(
                    "Priority",
                    ["Routine", "Prompt", "Urgent"],
                    index=["Routine", "Prompt", "Urgent"].index(
                        selected["referral_urgency"]
                    ),
                )
            if st.form_submit_button("Save status"):
                details = (
                    (provider, clinic, appt, urgency) if table == "referrals" else None
                )
                wf.change_status(
                    user(), table, selected[key], status, referral_details=details
                )
                st.rerun()
    st.subheader("Schedule a visit")
    case, _ = pick_case()
    with st.form("follow" + case["screening_id"]):
        kind = st.radio(
            "Visit", ["In person", "Teleconsultation", "Follow-up"], horizontal=True
        )
        day = st.date_input("Appointment date", min_value=date.today())
        clinic = st.text_input("Clinic or provider", max_chars=48)
        urgency = st.selectbox("Referral priority", ["Routine", "Prompt", "Urgent"])
        note = st.text_input(tr("Notes"))
        consent = st.checkbox("Consent recorded for follow-up reminders")
        if st.form_submit_button("Schedule", type="primary"):
            pid, sid = case["patient_id"], case["screening_id"]
            if kind == "Follow-up":
                schedule_followup(pid, sid, day, reminder_consent=consent, notes=note)
            else:
                create_referral(
                    pid,
                    sid,
                    urgency,
                    provider_clinic=clinic,
                    appointment_at=day.isoformat(),
                    notes=kind + " · " + note,
                )
            wf.audit(user(), "Scheduled " + kind, sid)
            st.rerun()
    st.caption(
        "Scheduling is local. Visit Reminders for upcoming appointments and video links."
    )


def exchange():
    st.title("Offline consultation")
    st.caption(
        "Exchange encrypted case files with another RetinaAI installation. Send the passphrase separately, verify recipient identity and check for text embedded in the images."
    )
    mode = st.radio("Transfer", ["Prepare case", "Open file"], horizontal=True)
    shared = bool(
        os.getenv("RETINAAI_SITE_SECRET") and os.getenv("RETINAAI_OUTBOX")
    ) and st.checkbox("Use configured clinic exchange folder")
    if mode == "Prepare case":
        case, _ = pick_case()
        sid = case["screening_id"]
        with st.form("send" + sid, clear_on_submit=True):
            confirm = st.checkbox("I have permission to share these retinal images.")
            password = (
                os.getenv("RETINAAI_SITE_SECRET")
                if shared
                else st.text_input(
                    "Unique passphrase · 16+ characters", type="password"
                )
            )
            if st.form_submit_button("Prepare encrypted file") and confirm:
                st.session_state["out" + sid] = wf.outbound(
                    user(), sid, password, st.session_state.compact
                )
                if shared:
                    wf.release_case(
                        user(),
                        sid,
                        st.session_state.pop("out" + sid),
                        folder=os.environ["RETINAAI_OUTBOX"],
                    )
                    st.success("Encrypted case queued in the clinic folder.")
        if "out" + sid in st.session_state:
            packet = st.session_state["out" + sid]
            if wf.rows(
                "SELECT 1 FROM case_grants WHERE digest=? AND actor=? AND expires>?",
                (hashlib.sha256(packet).hexdigest(), user(), time.time()),
            ):
                st.download_button(
                    "Download case",
                    partial(wf.release_case, user(), sid, packet),
                    "consult.rai",
                    mime="application/octet-stream",
                    on_click="ignore",
                )
                st.caption(
                    "Consent is checked at download. If the file cannot be generated, check consent and prepare again. Expires 20 minutes after preparation."
                )
            else:
                st.session_state.pop("out" + sid, None)
                st.warning(
                    "Download expired or permission withdrawn. Check consent before preparing again."
                )
        st.dataframe(
            wf.rows("SELECT sent,received,response FROM consults WHERE id=?", (sid,))
        )
    else:
        f = st.file_uploader("Encrypted consultation or reply", type=["rai"])
        password = (
            os.getenv("RETINAAI_SITE_SECRET")
            if shared
            else st.text_input("Passphrase", type="password")
        )
        if f and password:
            data = wf.unpack(f.getvalue(), password)
            if data["kind"] == "reply":
                st.text(data["note"])
                if st.button("Import opinion"):
                    st.success("Added to " + wf.receive(user(), data))
            elif st.session_state.role == "Clinician":
                st.caption("External case · verify the source before review")
                display(data["result"])
                note = st.text_area(
                    "Opinion for originating clinic", max_chars=2800, key=data["token"]
                )
                if note.strip():
                    reply = wf.seal(
                        dict(
                            kind="reply",
                            token=data["token"],
                            note=user() + " · " + note,
                        ),
                        password,
                    )
                    st.download_button("Download encrypted reply", reply, "opinion.rai")
                    if shared and st.button("Queue encrypted reply"):
                        publish(os.environ["RETINAAI_OUTBOX"], reply)
                        st.success("Queued in the configured outbox.")
            else:
                st.warning("A clinician account is required to open external cases.")
