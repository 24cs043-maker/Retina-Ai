"""Optional staff review and opt-in per-account encrypted storage for trusted installations."""

import hashlib, hmac, json, os, time, sqlite3
from pathlib import Path
from datetime import date, datetime, timedelta, timezone
import ui_language as ui
from ui_language import st
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.exceptions import InvalidTag
import cloud_records as rec
import screening_pdf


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
        account.get("role") not in ("Operator", "Clinician")
        or not name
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


@st.fragment(run_every=30)
def lock_idle():
    if S.get("staff33") and time.time() >= S.get("expires33", 0):
        ui.clear_session()
        S.expired33 = True
        st.rerun(scope="app")


def access():
    cfg = settings()
    if S.get("staff33") and not user():
        ui.clear_session()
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
                        ui.clear_session()
                        S.staff33 = name
                        S.stamp33 = account["verifier"]
                        S.expires33 = time.time() + 1200
                        st.rerun()
                    S.retry33 = time.monotonic() + 5
                    st.error("Unable to sign in.")
        return
    S.expires33 = time.time() + 1200
    lock_idle()
    with st.container(horizontal=True):
        st.caption("Staff · " + S.staff33 + " · " + user()["role"])
        if st.button("Sign out", disabled=bool(S.get("sync_error37"))):
            ui.clear_session()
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


def partition(name, account):
    import re

    team = account.get("team")
    if team is None:
        return name
    if not isinstance(team, str) or not re.fullmatch("[a-zA-Z0-9_-]{1,48}", team):
        raise ValueError("Invalid team")
    return "team:" + team


def recover():
    st.error(
        "Storage has changed or is unavailable. No new changes will be written until you reopen the workspace."
    )
    pw = st.text_input(
        "Recovery backup passphrase (12+ characters)", type="password", max_chars=256
    )
    if len(pw) >= 12:
        st.download_button(
            "Save local recovery copy",
            rec.backup(S.db, pw),
            "recovery.rvault",
            on_click="ignore",
        )
    if st.checkbox(
        "I saved any local changes I need. Discard this session and sign out."
    ):
        if st.button("Discard session and sign out"):
            ui.clear_session()
            st.rerun()
    st.stop()


def sync(load=False):
    cfg = settings()
    if not user() or not cfg.get("database"):
        return
    if S.get("sync_error37"):
        recover()
    try:
        owner = partition(S.staff33, user())
        if load:
            if "revision33" not in S:
                S.revision33, S.db = vault(cfg, owner)
                S.saved33 = hashlib.sha256(rec.as_text(S.db)).digest()
                S.owner37 = owner
            else:
                if S.get("owner37") != owner:
                    raise ValueError("Workspace changed")
                conn = connect(cfg)
                try:
                    row = conn.execute(
                        "SELECT revision FROM vaults WHERE owner=?", (owner,)
                    ).fetchone()
                finally:
                    conn.close()
                if (row[0] if row else 0) != S.revision33:
                    if S.saved33 != hashlib.sha256(rec.as_text(S.db)).digest():
                        raise ValueError("Conflict")
                    st.warning(
                        "Another session saved a change. Refresh to load the latest records. Changes on the current form and active photos will be cleared."
                    )
                    if S.get("draft33") and not S.get("current32"):
                        import experience

                        with st.expander(
                            "Recover the active questionnaire before refreshing"
                        ):
                            st.caption(
                                "Download a private copy for a separate empty workspace. Original photos and unsaved form fields are excluded."
                            )
                            password = st.text_input(
                                "Recovery passphrase (12+ characters)",
                                type="password",
                                max_chars=256,
                            )
                            if len(password) >= 12:
                                try:
                                    snapshot = experience.backup_payload(S.db, True)
                                    st.download_button(
                                        "Download recovery backup",
                                        rec.backup(snapshot, password),
                                        "recovery.rvault",
                                        on_click="ignore",
                                    )
                                except (KeyError, ValueError):
                                    st.warning(
                                        "This draft cannot be exported. Keep the original notes separately."
                                    )
                    if st.button("Refresh workspace"):
                        identity = {
                            k: S[k] for k in ("staff33", "stamp33", "expires33")
                        }
                        ui.clear_session()
                        S.update(identity)
                        st.rerun()
                    st.stop()
            return
        if S.get("owner37") != owner:
            raise ValueError("Workspace changed")
        digest = hashlib.sha256(rec.as_text(S.db)).digest()
        if digest != S.saved33:
            S.revision33 = vault(cfg, owner, S.db, S.revision33)
            S.saved33 = digest
    except (ValueError, KeyError, sqlite3.Error, InvalidTag, OSError):
        if load and "saved33" not in S:
            st.error(
                "Private storage unavailable. Check the private database and encryption key."
            )
            st.stop()
        S.sync_error37 = True
        st.rerun()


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
    matches = [
        i
        for i in S.db.get("reviews", [])
        if i.get("id") == r["id"] and i.get("kind") != "evaluation"
    ]
    for index, item in enumerate(sorted(matches, key=lambda e: e["at"], reverse=True)):
        valid = approved(r, item, cfg)
        st.caption(
            "Verified staff review"
            if valid
            else "Imported note · staff approval unverified"
        )
        st.text(item["at"] + " · " + item["reviewer"] + " · " + item["decision"])
        for name, keyname in [
            ("Findings", "findings"),
            ("Plan", "plan"),
            ("Referral", "referral"),
            ("Follow-up", "due"),
        ]:
            if item.get(keyname):
                st.text(name + " · " + item[keyname])
        if valid:
            try:
                letter = screening_pdf.report(r, {}, {}, review_entry=item)
            except (ValueError, OSError):
                st.warning(
                    "Review text does not fit the printable copy. Download the review record for the full text."
                )
            else:
                st.download_button(
                    "Download clinician review",
                    letter,
                    f"{r['id']}-review-{index + 1}.pdf",
                    "application/pdf",
                    key=f"letter{r['id']}{index}",
                    on_click="ignore",
                )
                if index == 0:
                    import io, zipfile, base64

                    package = io.BytesIO()
                    with zipfile.ZipFile(package, "w", zipfile.ZIP_DEFLATED) as z:
                        z.writestr("screening.pdf", base64.b64decode(r["pdf"]))
                        z.writestr("clinician-review.pdf", letter)
                    st.download_button(
                        "Report and latest review (ZIP)",
                        package.getvalue(),
                        r["id"] + "-review.zip",
                        "application/zip",
                        on_click="ignore",
                    )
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
        with st.form("review" + r["id"] + str(len(matches)), clear_on_submit=False):
            decision = st.selectbox(
                "Review decision",
                ["Repeat imaging", "Referred", "Reviewed", "Follow-up complete"],
                index=None,
            )
            findings = st.text_area("Independent findings", max_chars=600)
            plan = st.text_area("Plan and referral notes", max_chars=600)
            referral = st.text_input(
                "Referral destination or service (optional)", max_chars=90
            )
            due = st.date_input("Follow-up", None, min_value=date.today())
            attested = st.checkbox(
                "I checked the original images and confirm this entry."
            )
            if st.form_submit_button("Record review"):
                if not (decision and findings.strip() and plan.strip() and attested):
                    st.error("Complete the decision, findings, plan and confirmation.")
                elif decision == "Follow-up complete" and due:
                    st.error("Clear the future reminder before completing follow-up.")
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
                        referral=referral.strip(),
                    )
                    entry["receipt"] = seal(r, entry, cfg)
                    S.db.setdefault("reviews", []).append(entry)
                    rec.audit(S.db, decision, r["id"], S.staff33)
                    S.notice37 = "Review saved. The original report remains unchanged."
                    sync()
                    st.rerun()


def latest_reviews(db, cfg):
    rows = {r["id"]: r for r in db["rows"]}
    latest = {}
    for e in db.get("reviews", []):
        sid = e["id"]
        if (
            e.get("kind") != "evaluation"
            and sid in rows
            and approved(rows[sid], e, cfg)
            and e["at"] >= latest.get(sid, {}).get("at", "")
        ):
            latest[sid] = e
    return latest


def reminders(eligible=None):
    cfg = settings()
    rows = {r["id"]: r for r in S.db["rows"]}
    if eligible is not None:
        rows = {k: v for k, v in rows.items() if k in eligible}
    latest = {k: v for k, v in latest_reviews(S.db, cfg).items() if k in rows}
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
                "Repeat imaging",
                "Reviewed",
                "Overdue",
            ],
            key="queue37",
        )

        def include(sid):
            e = latest.get(sid, {})
            if queue == "Awaiting review":
                return not e
            if queue == "Overdue":
                return (
                    e.get("due")
                    and e["decision"] != "Follow-up complete"
                    and date.fromisoformat(e["due"]) < date.today()
                )
            if queue == "Follow-up pending":
                return e.get("due") and e["decision"] != "Follow-up complete"
            return queue == "All screenings" or e.get("decision") == queue

        rows = {k: v for k, v in rows.items() if include(k)}
    for sid, e in latest.items():
        if sid not in rows or e["decision"] == "Follow-up complete" or not e.get("due"):
            continue
        day = date.fromisoformat(e["due"])
        msg = (
            "Overdue · "
            if day < date.today()
            else "Due today · "
            if day == date.today()
            else "Follow-up · "
        ) + f"{day} · {sid} · {e['decision']}"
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
            sid + "-followup.ics",
            "text/calendar",
            key="cal" + sid,
            on_click="ignore",
        )

    return list(rows.values())


def may_manage():
    account = user()
    return (
        not account
        or account.get("manage_records", account.get("role") == "Clinician") is True
    )
