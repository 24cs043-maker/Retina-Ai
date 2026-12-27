"""Optional single-run sender. Dry-run by default. Schedule locally only after clinic authorization."""

import argparse, os
from datetime import date, timedelta
from urllib.parse import urlsplit
import requests
from utils import workflow as wf


def due(day):
    wf.init()
    with wf._database() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS deliveries(
          fid TEXT PRIMARY KEY REFERENCES followups(followup_id) ON DELETE CASCADE,
          state TEXT, stamp TEXT)""")
    return wf.rows(
        """SELECT f.followup_id,f.followup_date,p.contact_number,p.email FROM followups f
         JOIN patients p ON p.patient_id=f.patient_id
         LEFT JOIN deliveries d ON d.fid=f.followup_id
         WHERE f.status='Pending' AND f.reminder_consent AND p.consent_data_storage
         AND f.followup_date=? AND d.fid IS NULL""",
        (day.isoformat(),),
    )


def deliver(item, channel, endpoint, token):
    # A single approved gateway must enforce opt-outs and channel consent.
    dest = item["email" if channel == "email" else "contact_number"]
    u = urlsplit(endpoint)
    if (
        not token
        or not u.hostname
        or u.scheme != "https"
        or u.username
        or u.password
        or u.query
        or u.fragment
    ):
        raise ValueError(
            "Configure an approved HTTPS gateway and private bearer token."
        )
    if not dest:
        return "missing destination"
    fid = item["followup_id"]
    with wf._database() as db:
        ok = db.execute(
            """INSERT OR IGNORE INTO deliveries SELECT f.followup_id,'reserved',?
             FROM followups f JOIN patients p ON p.patient_id=f.patient_id
             WHERE f.followup_id=? AND f.status='Pending' AND f.reminder_consent AND p.consent_data_storage
             AND f.followup_date=? AND (CASE WHEN ?='email' THEN p.email ELSE p.contact_number END)=?""",
            (wf.now(), fid, item["followup_date"], channel, dest),
        ).rowcount
    if ok != 1:
        return "skipped"
    try:
        r = requests.post(
            endpoint,
            headers={"Authorization": "Bearer " + token, "Idempotency-Key": fid},
            json=dict(
                channel=channel,
                destination=dest,
                message="Appointment reminder for "
                + item["followup_date"]
                + ". Contact the clinic to reschedule.",
            ),
            timeout=15,
            allow_redirects=False,
        )
        state = "accepted" if 200 <= r.status_code < 300 else "review"
    except requests.RequestException:
        state = "review"
    with wf._database() as db:
        db.execute(
            "UPDATE deliveries SET state=?,stamp=? WHERE fid=?", (state, wf.now(), fid)
        )
        wf.event(db, "scheduler", "Reminder " + state, fid)
    return state


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--send", action="store_true")
    p.add_argument("--channel", choices=["email", "sms", "whatsapp"], default="email")
    a = p.parse_args()
    items = due(date.today() + timedelta(days=1))
    print("Eligible appointments", len(items))
    if a.send:
        for item in items:
            print(
                deliver(
                    item,
                    a.channel,
                    os.getenv("RETINAAI_REMINDER_URL", ""),
                    os.getenv("RETINAAI_REMINDER_TOKEN", ""),
                )
            )
