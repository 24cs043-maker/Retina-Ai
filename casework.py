"""Optional staff review and opt-in per-account encrypted storage for trusted installations."""

import hashlib, hmac, json, os, time, sqlite3
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
import streamlit as st
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
import cloud_records as rec


S = st.session_state


def settings():
    try:
        return dict(st.secrets.get("workspace", {}))
    except FileNotFoundError:
        return {}


def user():
    cfg = settings()
    name = S.get("staff33", "")
    account = cfg.get("staff", {}).get(name, {})
    if (
        not name
        or S.get("expires33", 0) <= time.time()
        or S.get("stamp33") != account.get("verifier")
    ):
        return None
    return account


def verify_password(password, verifier):
    import re

    if not isinstance(verifier, str) or not re.fullmatch(
        r"[0-9a-f]{32}\.[0-9a-f]{64}", verifier
    ):
        return False
    salt, expected = verifier.split(".")
    check = Scrypt(salt=bytes.fromhex(salt), length=32, n=2**15, r=8, p=1).derive(
        password.encode()
    )
    return hmac.compare_digest(check, bytes.fromhex(expected))


def access():
    cfg = settings()
    if S.get("staff33") and not user():
        S.clear()
        S.expired33 = True
        st.rerun()
    if S.pop("expired33", False):
        st.warning("Staff session expired. Sign in again.")
    if not cfg.get("staff"):
        return
    try:
        key(cfg)
    except (ValueError, TypeError, KeyError):
        st.error("Staff access unavailable. Check private storage settings.")
        st.stop()
    if not user():
        with st.expander("Staff sign in"):
            st.caption(
                "A staff workspace opens in a fresh session. Export current work before continuing."
            )
            with st.form("staff33login", clear_on_submit=True):
                name = st.text_input("Staff account", max_chars=64)
                password = st.text_input(
                    "Staff password", type="password", max_chars=256
                )
                if st.form_submit_button("Sign in"):
                    if S.get("db", {}).get("patients") or S.get("db", {}).get("rows"):
                        st.warning("Back up and clear this session in About first.")
                        return
                    account = cfg["staff"].get(name, {})
                    if time.monotonic() < S.get("retry33", 0):
                        st.error("Please wait before retrying.")
                        return
                    if (
                        account
                        and account.get("role") in ("Operator", "Clinician")
                        and verify_password(password, account.get("verifier", ""))
                    ):
                        S.clear()
                        S.staff33 = name
                        S.stamp33 = account["verifier"]
                        S.expires33 = time.time() + 1200
                        st.rerun()
                    S.retry33 = time.monotonic() + 5
                    st.error("Unable to sign in.")
        return
    S.expires33 = time.time() + 1200
    with st.container(horizontal=True):
        st.caption("Staff · " + S.staff33 + " · " + user()["role"])
        if st.button("Sign out"):
            S.clear()
            st.rerun()


def key(cfg):
    k = bytes.fromhex(cfg["key"])
    if len(k) != 32:
        raise ValueError("Invalid storage configuration")
    return k


def connect(cfg):
    path = Path(cfg["database"])
    if not path.is_absolute():
        raise ValueError("Use an absolute path for the private database")
    db = sqlite3.connect(path, timeout=5)
    db.execute(
        "CREATE TABLE IF NOT EXISTS vaults (owner TEXT PRIMARY KEY, revision INTEGER, data BLOB)"
    )
    return db


def vault(cfg, owner, db=None, revision=None):
    # Optimistic updates prevent silent replacement by a stale session.
    conn = connect(cfg)
    try:
        with conn:
            k = AESGCM(key(cfg))
            aad = ("RetinaAI33:" + owner).encode()
            if db is None:
                row = conn.execute(
                    "SELECT revision,data FROM vaults WHERE owner=?", (owner,)
                ).fetchone()
                if not row:
                    return 0, {"patients": {}, "rows": []}
                n, raw = row
                return n, json.loads(k.decrypt(raw[:12], raw[12:], aad))
            nonce = os.urandom(12)
            payload = nonce + k.encrypt(nonce, rec.as_text(db), aad)
            if revision == 0:
                cur = conn.execute(
                    "INSERT OR IGNORE INTO vaults VALUES(?,1,?)", (owner, payload)
                )
            else:
                cur = conn.execute(
                    "UPDATE vaults SET revision=revision+1,data=? WHERE owner=? AND revision=?",
                    (payload, owner, revision),
                )
            if cur.rowcount != 1:
                raise ValueError("Conflicting session")
            return revision + 1
    finally:
        conn.close()


def sync(load=False):
    cfg = settings()
    if not user() or not cfg.get("database"):
        return
    try:
        if load:
            if "revision33" not in S:
                S.revision33, S.db = vault(cfg, S.staff33)
                S.saved33 = hashlib.sha256(rec.as_text(S.db)).digest()
            return
        digest = hashlib.sha256(rec.as_text(S.db)).digest()
        if digest != S.saved33:
            S.revision33 = vault(cfg, S.staff33, S.db, S.revision33)
            S.saved33 = digest
    except (ValueError, KeyError, sqlite3.Error, InvalidTag, OSError):
        st.error(
            "Private storage unavailable or changed in another session. No overwrite was made. Export a backup before signing out."
        )
        if load:
            st.stop()


def seal(row, entry, cfg):
    data = json.dumps([row["id"], rec.digest(row), entry], sort_keys=True).encode()
    return hmac.digest(key(cfg), b"review33" + data, "sha256").hex()


def approved(row, entry, cfg):
    unsigned = {k: v for k, v in entry.items() if k != "receipt"}
    return bool(cfg.get("key")) and hmac.compare_digest(
        entry.get("receipt", "").encode(), seal(row, unsigned, cfg).encode()
    )


def review_panel(r):
    cfg = settings()
    matches = [i for i in S.db.get("reviews", []) if i.get("id") == r["id"]]
    for index, item in enumerate(matches):
        valid = approved(r, item, cfg)
        st.caption(
            "Verified staff review"
            if valid
            else "Imported note · staff approval unverified"
        )
        st.json({k: v for k, v in item.items() if k != "receipt"})
        if valid:
            st.download_button(
                "Download review record",
                rec.as_text({"report_sha256": rec.digest(r), "entry": item}),
                f"{r['id']}-review-{index + 1}.json",
                "application/json",
                key=f"reviewexport{r['id']}{index}",
                on_click="ignore",
            )
            st.caption(
                "This receipt checks the entry against the configured workspace key. It is not a digital doctor signature."
            )
    if not user() or user().get("role") != "Clinician" or not cfg.get("key"):
        return
    if not S.db["patients"].get(r["patient"], {}).get("consent"):
        st.warning("Review paused. Processing permission is missing.")
        return
    with st.expander("Clinician review and referral"):
        st.caption(
            "Check the source images and the original PDF independently. No prescription or booking is issued here."
        )
        with st.form("review" + r["id"], clear_on_submit=True):
            decision = st.selectbox(
                "Review decision",
                ["Repeat imaging", "Referred", "Reviewed", "Follow-up complete"],
                index=None,
            )
            findings = st.text_area("Independent findings", max_chars=600)
            plan = st.text_area("Plan and referral notes", max_chars=600)
            due = st.date_input("Follow-up", None, min_value=date.today())
            attested = st.checkbox(
                "I checked the original images and confirm this entry."
            )
            if st.form_submit_button("Record review"):
                if not (decision and findings.strip() and plan.strip() and attested):
                    st.error("Complete the decision, findings, plan and confirmation.")
                elif (
                    len(S.db.get("reviews", [])) >= 500
                    or len(rec.as_text(S.db)) > 31 * 1024**2
                ):
                    st.error("Workspace full. Export a backup.")
                else:
                    entry = dict(
                        id=r["id"],
                        reviewer=S.staff33,
                        at=rec.now(),
                        decision=decision,
                        findings=findings,
                        plan=plan,
                        due=str(due or ""),
                    )
                    entry["receipt"] = seal(r, entry, cfg)
                    S.db.setdefault("reviews", []).append(entry)
                    rec.audit(S.db, decision, r["id"], S.staff33)
                    sync()
                    st.rerun()


def reminders():
    cfg = settings()
    rows = {r["id"]: r for r in S.db["rows"]}
    latest = {}
    for e in S.db.get("reviews", []):
        if e.get("id") in rows and approved(rows[e["id"]], e, cfg):
            latest[e["id"]] = e
    if user():
        st.caption(f"{len(rows) - len(latest)} screenings awaiting a verified review")
        queue = st.selectbox(
            "Review queue",
            [
                "All screenings",
                "Awaiting review",
                "Referred",
                "Follow-up pending",
                "Follow-up complete",
            ],
        )

        def include(sid):
            e = latest.get(sid, {})
            if queue == "Awaiting review":
                return not e
            if queue == "Follow-up pending":
                return e.get("due") and e["decision"] != "Follow-up complete"
            return queue == "All screenings" or e.get("decision") == queue

        rows = {k: v for k, v in rows.items() if include(k)}
    for sid, e in latest.items():
        if sid not in rows or e["decision"] == "Follow-up complete" or not e.get("due"):
            continue
        day = date.fromisoformat(e["due"])
        msg = f"{day} · {sid} · {e['decision']}"
        if day <= date.today() + timedelta(days=7):
            st.warning(msg)
        else:
            st.caption(msg)
        cal = "\r\n".join(
            [
                "BEGIN:VCALENDAR",
                "VERSION:2.0",
                "PRODID:-//RetinaAI//Follow-up//EN",
                "BEGIN:VEVENT",
                "UID:" + sid + "@retinaai",
                "DTSTAMP:" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
                "DTSTART;VALUE=DATE:" + day.strftime("%Y%m%d"),
                "SUMMARY:Private follow-up",
                "END:VEVENT",
                "END:VCALENDAR",
                "",
            ]
        )
        st.download_button(
            "Save calendar reminder",
            cal,
            "followup.ics",
            "text/calendar",
            key="cal" + sid,
            on_click="ignore",
        )

    return list(rows.values())
