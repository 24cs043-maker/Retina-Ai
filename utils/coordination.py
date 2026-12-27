"""Optional local hand-off between approved installations. No background network calls."""

import hashlib
import os
import re
import secrets
from datetime import datetime, date, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit
from utils import workflow as wf


def calendar(entry):
    if not entry["reminder_consent"] or entry["status"] != "Pending":
        raise ValueError("Pending follow-up with reminder consent required.")
    day = date.fromisoformat(entry["followup_date"])
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    uid = hashlib.sha256(entry["followup_id"].encode()).hexdigest()[:24]
    return "\r\n".join(
        [
            "BEGIN:VCALENDAR",
            "VERSION:2.0",
            "PRODID:-//RetinaAI//Recall//EN",
            "BEGIN:VEVENT",
            "UID:" + uid + "@retinaai.local",
            "DTSTAMP:" + stamp,
            "DTSTART;VALUE=DATE:" + day.strftime("%Y%m%d"),
            "DTEND;VALUE=DATE:" + (day + timedelta(days=1)).strftime("%Y%m%d"),
            "SUMMARY:Follow-up appointment",
            "CLASS:PRIVATE",
            "BEGIN:VALARM",
            "TRIGGER:-P1D",
            "ACTION:DISPLAY",
            "DESCRIPTION:Appointment tomorrow",
            "END:VALARM",
            "END:VEVENT",
            "END:VCALENDAR",
            "",
        ]
    )


def current_calendar(actor, followup_id):
    """Resolve active appointment and reminder permission again on download."""
    with wf._database() as db:
        wf.require(db, actor, "Admin", "Operator", "Clinician")
        item = db.execute(
            "SELECT * FROM followups WHERE followup_id=?", (followup_id,)
        ).fetchone()
        if not item:
            raise ValueError("Visit no longer available.")
        return calendar(item)


def room_link(base, code):
    parsed = urlsplit(base)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
        or not re.fullmatch("[A-Za-z0-9_-]{16,96}", code)
    ):
        raise ValueError("Set a trusted HTTPS meeting base and a random room code.")
    return base.rstrip("/") + "/" + code


def publish(folder, packet):
    """Publish an immutable encrypted object via an atomic rename on the same volume."""
    folder = Path(folder)
    if (
        not folder.is_dir()
        or not packet.startswith(b"RAI2")
        or len(packet) > 40 * 1024**2
    ):
        raise ValueError("Check the configured folder and encrypted package size.")
    dest = folder / (hashlib.sha256(packet).hexdigest() + ".rai")
    if dest.exists():
        if dest.is_symlink() or dest.read_bytes() != packet:
            raise ValueError("Conflicting file in exchange directory.")
        return dest
    tmp = dest.with_suffix("." + secrets.token_hex(6) + ".part")
    try:
        with tmp.open("xb") as f:
            f.write(packet)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def pull(actor, folder, secret):
    folder = Path(folder)
    if not folder.is_dir() or len(secret) < 16:
        raise ValueError("Configure the shared clinic folder and secret first.")
    with wf._database() as db:
        wf.require(db, actor, "Clinician", "Operator", "Admin")
        db.execute(
            "CREATE TABLE IF NOT EXISTS sync_log (hash TEXT PRIMARY KEY, state TEXT, at TEXT)"
        )
    counts = {"Imported": 0, "Unmatched or duplicate": 0, "Unreadable": 0}
    for item in sorted(folder.glob("*.rai")):
        if (
            item.is_symlink()
            or not item.is_file()
            or item.stat().st_size > 40 * 1024**2
        ):
            continue
        if re.fullmatch("[0-9a-f]{64}", item.stem) and wf.rows(
            "SELECT 1 FROM sync_log WHERE hash=?", (item.stem,)
        ):
            continue
        packet = item.read_bytes()
        h = hashlib.sha256(packet).hexdigest()
        if wf.rows("SELECT 1 FROM sync_log WHERE hash=?", (h,)):
            continue
        try:
            obj = wf.unpack(packet, secret)
        except ValueError:
            counts["Unreadable"] += 1
            continue
        if obj["kind"] != "reply":
            continue
        try:
            wf.receive(actor, obj)
            state = "Imported"
        except ValueError:
            state = "Unmatched or duplicate"
        counts[state] += 1
        with wf._database() as db:
            db.execute(
                "INSERT OR IGNORE INTO sync_log VALUES (?,?,?)", (h, state, wf.now())
            )
    return counts


def reminders():
    import streamlit as st
    from functools import partial
    from utils.ui import user

    st.title("Follow-up reminders")
    until = date.today() + timedelta(days=7)
    due = wf.rows(
        """SELECT followup_id,patient_id,screening_id,followup_date,status,reminder_consent
        FROM followups WHERE status='Pending' AND followup_date<=? ORDER BY followup_date""",
        (until.isoformat(),),
    )
    late = sum(item["followup_date"] < date.today().isoformat() for item in due)
    for col, label, value in zip(
        st.columns(3),
        ["Overdue", "Today and next 7 days", "Reminder consent"],
        [late, len(due) - late, sum(i["reminder_consent"] for i in due)],
    ):
        col.metric(label, value)
    st.caption(
        "Add a private calendar alarm one day before a scheduled appointment. No name, diagnosis or phone number is included."
    )
    for item in due:
        a, b = st.columns([3, 1])
        a.text(
            item["followup_date"]
            + "  ·  "
            + item["patient_id"]
            + "  ·  "
            + str(item["screening_id"] or "")
        )
        if item["reminder_consent"]:
            b.download_button(
                "Calendar file",
                partial(current_calendar, user(), item["followup_id"]),
                "appointment.ics",
                on_click="ignore",
                mime="text/calendar",
                key="cal" + item["followup_id"],
            )
        else:
            b.caption("No reminder consent")
    st.subheader("Video consultation")
    base = os.getenv("RETINAAI_MEETING_BASE", "")
    if base:
        code = st.text_input(
            "Shared room code",
            help="Use a random code, never a patient identifier.",
            key="meeting",
        )

        def rotate():
            st.session_state.meeting = secrets.token_urlsafe(24)

        st.button("Create private room code", on_click=rotate)
        if code:
            st.link_button("Open configured video service", room_link(base, code))
            st.caption(
                "Share the code through an approved channel. Confirm participant identity before sharing clinical details."
            )
    else:
        st.caption(
            "An administrator can configure an approved video provider using RETINAAI_MEETING_BASE."
        )
    st.subheader("Encrypted reply synchronization")
    folder = os.environ.get("RETINAAI_INBOX")
    secret = os.environ.get("RETINAAI_SITE_SECRET")
    if not folder or not secret:
        st.caption(
            "Manual consultations work without configuration. For automatic reply import set RETINAAI_INBOX and RETINAAI_SITE_SECRET."
        )
        return
    st.caption(
        "Only matching pending consultation replies are imported. Conflicts are logged without changing approved reviews."
    )
    auto = st.toggle("Poll this workstation's inbox every minute while open")

    @st.fragment(run_every=60 if auto else None)
    def sync():
        import time

        if time.time() - st.session_state.seen > 1200 or wf.session_stamp(
            user()
        ) != st.session_state.get("stamp"):
            st.rerun()
        if auto or st.button("Check inbox"):
            try:
                st.write(pull(user(), folder, secret))
            except OSError:
                st.error("The approved inbox is unavailable.")
            st.dataframe(
                wf.rows("SELECT at,state FROM sync_log ORDER BY rowid DESC LIMIT 30")
            )

    sync()
