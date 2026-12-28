"""Site-local accounts, case storage, review and offline exchange."""

import base64
import hashlib
import json
import os
import re
import time
import uuid
from datetime import date, datetime, timezone
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from cryptography.fernet import Fernet, InvalidToken
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from utils.patient_manager import _database

ROLES = ("Admin", "Clinician", "Operator", "Analyst")
HASH = PasswordHasher()


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def init():
    with _database() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS staff (
            name TEXT PRIMARY KEY, password TEXT, role TEXT, enabled INTEGER DEFAULT 1,
            failures INTEGER DEFAULT 0, retry REAL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS events (
            at TEXT, actor TEXT, action TEXT, subject TEXT);
        CREATE TABLE IF NOT EXISTS exams (
            id TEXT PRIMARY KEY REFERENCES screening_sessions(screening_id) ON DELETE CASCADE,
            data BLOB NOT NULL, priority INTEGER NOT NULL, digest TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS receipts (
            digest TEXT PRIMARY KEY, code TEXT, id TEXT REFERENCES exams(id) ON DELETE CASCADE,
            created TEXT);
        CREATE TABLE IF NOT EXISTS consults (
            id TEXT REFERENCES exams(id) ON DELETE CASCADE, token TEXT PRIMARY KEY,
            sent TEXT, response TEXT, received TEXT);
        CREATE TABLE IF NOT EXISTS case_grants (
            digest TEXT PRIMARY KEY, token TEXT NOT NULL REFERENCES consults(token) ON DELETE CASCADE,
            actor TEXT NOT NULL REFERENCES staff(name) ON DELETE CASCADE, expires REAL NOT NULL);
        CREATE TRIGGER IF NOT EXISTS revoke_case_consent
        AFTER UPDATE OF consent_image_processing, consent_data_storage ON patients
        WHEN NOT NEW.consent_image_processing OR NOT NEW.consent_data_storage
        BEGIN
            DELETE FROM case_grants WHERE token IN (
                SELECT c.token FROM consults c JOIN screening_sessions s ON c.id=s.screening_id
                WHERE s.patient_id=NEW.patient_id);
        END;
        CREATE TRIGGER IF NOT EXISTS revoke_case_account
        AFTER UPDATE OF password, enabled, role ON staff
        BEGIN
            DELETE FROM case_grants WHERE actor=OLD.name;
        END;
        CREATE INDEX IF NOT EXISTS exam_review ON clinician_reviews(screening_id);
        CREATE INDEX IF NOT EXISTS exam_status ON screening_sessions(overall_status);
        """)


def rows(query, args=()):
    with _database() as db:
        return [dict(r) for r in db.execute(query, args)]


def event(db, name, action, subject=""):
    db.execute("INSERT INTO events VALUES(?,?,?,?)", (now(), name, action, subject))


def audit(name, action, subject=""):
    with _database() as db:
        event(db, name, action, subject)


def require(db, name, *roles):
    staff = db.execute(
        "SELECT role FROM staff WHERE name=? AND enabled=1", (name,)
    ).fetchone()
    if not staff or staff[0] not in roles:
        raise PermissionError("This account cannot perform this action.")


def add_user(actor, name, password, role):
    if (
        role not in ROLES
        or not re.fullmatch(r"[A-Za-z0-9._-]{3,48}", name)
        or not 12 <= len(password) <= 256
    ):
        raise ValueError(
            "Use a 3–48 character username (letters, numbers, dot, dash or _) and a 12–256 character password."
        )
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        if db.execute("SELECT COUNT(*) FROM staff").fetchone()[0]:
            require(db, actor, "Admin")
        elif actor is not None or role != "Admin":
            raise PermissionError("First account must be the local administrator.")
        if db.execute("SELECT 1 FROM staff WHERE name=?", (name,)).fetchone():
            raise ValueError("Username already exists.")
        db.execute(
            "INSERT INTO staff(name,password,role) VALUES(?,?,?)",
            (name, HASH.hash(password), role),
        )
        event(db, actor or name, "Created " + role, name)


def toggle(actor, name):
    with _database() as db:
        require(db, actor, "Admin")
        if name == actor:
            raise ValueError("Cannot disable the current account.")
        db.execute("UPDATE staff SET enabled=1-enabled WHERE name=?", (name,))
        event(db, actor, "Changed staff access", name)


def login(name, password):
    with _database() as db:
        user = db.execute(
            "SELECT * FROM staff WHERE name=? AND enabled=1", (name,)
        ).fetchone()
        if not user or user["retry"] > time.time():
            return None
        try:
            HASH.verify(user["password"], password)
        except VerificationError:
            db.execute(
                "UPDATE staff SET failures=failures+1,retry=? WHERE name=?",
                (time.time() + 60 if user["failures"] >= 4 else 0, name),
            )
            event(db, name, "Failed sign-in")
            return None
        db.execute("UPDATE staff SET failures=0, retry=0 WHERE name=?", (name,))
        event(db, name, "Signed in")
        return user["role"]


def session_stamp(actor):
    users = rows("SELECT password FROM staff WHERE name=? AND enabled=1", (actor,))
    return hashlib.sha256(users[0]["password"].encode()).hexdigest() if users else None


def change_password(actor, current, new):
    if not 12 <= len(new) <= 256 or current == new:
        raise ValueError("Choose a different password of 12–256 characters.")
    stamp = session_stamp(actor)
    if not login(actor, current):
        raise ValueError("Current password could not be confirmed.")
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        require(db, actor, *ROLES)
        previous = db.execute(
            "SELECT password FROM staff WHERE name=?", (actor,)
        ).fetchone()[0]
        if hashlib.sha256(previous.encode()).hexdigest() != stamp:
            raise ValueError("Account changed. Sign in again.")
        db.execute("UPDATE staff SET password=? WHERE name=?", (HASH.hash(new), actor))
        event(db, actor, "Changed password")


def save(actor, patient_id, exam, result):
    sid = "SCR-" + uuid.uuid4().hex[:14].upper()
    raw = json.dumps(result, allow_nan=False, separators=(",", ":")).encode()
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        require(db, actor, "Operator", "Admin", "Clinician")
        patient = db.execute(
            "SELECT date_of_birth FROM patients WHERE patient_id=? AND consent_image_processing AND consent_data_storage",
            (patient_id,),
        ).fetchone()
        if not patient:
            raise ValueError("Both consents are required.")
        day = date.fromisoformat(exam.get("screening_date") or date.today().isoformat())
        if day > date.today() or (patient[0] and day < date.fromisoformat(patient[0])):
            raise ValueError("Screening date must fall between birth and today.")
        exam = {**exam, "screening_date": day.isoformat()}
        record = dict(
            screening_id=sid,
            patient_id=patient_id,
            created_by=actor,
            screening_operator=actor,
            created_at=now(),
            model_version=result["model"],
            overall_status="Awaiting review",
            quality_status=result["status"],
            eye_examined="Both"
            if len(result["eyes"]) == 2
            else next(iter(result["eyes"])),
        )
        for field in (
            "screening_date",
            "screening_centre",
            "examination_notes",
            "referring_provider",
            "diabetes_history",
        ):
            record[field] = exam.get(field, "")
        for eye, data in result["eyes"].items():
            side = eye.lower()
            if side not in ("left", "right"):
                raise ValueError("Invalid eye")
            record[side + "_grade"] = data.get("grade")
            record[side + "_confidence"] = data.get("confidence")
            record[side + "_probabilities_json"] = json.dumps(data.get("probabilities"))
        db.execute(
            "INSERT INTO screening_sessions ("
            + ",".join(record)
            + ") VALUES ("
            + ",".join("?" for _ in record)
            + ")",
            tuple(record.values()),
        )
        db.execute(
            "INSERT INTO exams VALUES (?,?,?,?)",
            (sid, raw, result["priority"], hashlib.sha256(raw).hexdigest()),
        )
        event(db, actor, "Screened", sid)
    return sid


def cases(pending=False, pid=None):
    return rows(
        """SELECT s.*, e.priority, p.full_name FROM screening_sessions s
        JOIN exams e ON s.screening_id=e.id JOIN patients p ON p.patient_id=s.patient_id
        WHERE (?=0 OR overall_status='Awaiting review') AND (? IS NULL OR s.patient_id=?)
        ORDER BY """
        + (
            "e.priority DESC,s.created_at ASC"
            if pending
            else "s.screening_date DESC,s.created_at DESC"
        ),
        (int(pending), pid, pid),
    )


def result_for(sid):
    return json.loads(rows("SELECT data FROM exams WHERE id=?", (sid,))[0]["data"])


def review(actor, sid, decision, findings, credentials, plan, due=None, grades=None):
    if (
        decision not in ("Reviewed", "Repeat imaging", "Referred")
        or not findings.strip()
        or not credentials.strip()
    ):
        raise ValueError("Record a review decision, findings and credentials.")
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        require(db, actor, "Clinician")
        record = db.execute(
            "SELECT patient_id,overall_status FROM screening_sessions WHERE screening_id=?",
            (sid,),
        ).fetchone()
        if not record or record[1] != "Awaiting review":
            raise ValueError("Case already reviewed or no longer available.")
        pid = record[0]
        from config import DR_CLASSES

        grades = grades or {}
        if grades:
            eyes = json.loads(
                db.execute("SELECT data FROM exams WHERE id=?", (sid,)).fetchone()[0]
            )["eyes"]
            if not isinstance(grades, dict) or any(
                k not in eyes or v not in [*DR_CLASSES, "Ungradable"]
                for k, v in grades.items()
            ):
                raise ValueError("Invalid clinician grade or eye.")
        annotated = " | ".join(k + " = " + v for k, v in grades.items()) or None
        stamp = now()
        db.execute(
            """INSERT INTO clinician_reviews(review_id,screening_id,patient_id,confirmed_findings,
            treatment_plan,followup_date,reviewer_name,reviewer_credentials,review_date,signature,approved,created_at,diagnosis)
            VALUES (?,?,?,?,?,?,?,?,?,?,1,?,?)""",
            (
                uuid.uuid4().hex,
                sid,
                pid,
                findings,
                plan,
                due,
                actor,
                credentials,
                stamp,
                actor,
                stamp,
                annotated,
            ),
        )
        db.execute(
            "UPDATE screening_sessions SET overall_status=? WHERE screening_id=?",
            (decision, sid),
        )
        if due:
            db.execute(
                "INSERT INTO followups(followup_id,patient_id,screening_id,followup_date,created_at) VALUES(?,?,?,?,?)",
                (uuid.uuid4().hex, pid, sid, due, stamp),
            )
        if decision == "Referred":
            db.execute(
                """INSERT INTO referrals(referral_id,screening_id,patient_id,referral_urgency,created_at,notes)
                      VALUES(?,?,?,?,?,?)""",
                ("REF-" + uuid.uuid4().hex[:12], sid, pid, "Prompt", stamp, plan),
            )
        event(db, actor, decision, sid)


def review_counts():
    from config import DR_CLASSES

    records = rows("""SELECT s.model_version,s.right_grade,s.left_grade,c.diagnosis
    FROM clinician_reviews c JOIN screening_sessions s ON c.screening_id=s.screening_id
    WHERE c.approved=1 AND c.diagnosis IS NOT NULL""")
    counts = {}
    for row in records:
        for field in row["diagnosis"].split(" | "):
            eye, _, grade = field.partition(" = ")
            if eye not in ("Right", "Left") or grade not in [*DR_CLASSES, "Ungradable"]:
                continue
            model = row["model_version"]
            group = counts.setdefault(
                model,
                dict(model=model, recorded=0, comparable=0, agreed=0, disagreed=0),
            )
            group["recorded"] += 1
            prediction = row[eye.lower() + "_grade"]
            if prediction in DR_CLASSES and grade in DR_CLASSES:
                group["comparable"] += 1
                group["agreed" if grade == prediction else "disagreed"] += 1
    return list(counts.values())


def change_status(actor, table, rid, status, *, referral_details=None):
    key, field, options = {
        "referrals": (
            "referral_id",
            "referral_status",
            ("Pending", "Booked", "Completed", "Cancelled"),
        ),
        "followups": ("followup_id", "status", ("Pending", "Completed", "Cancelled")),
    }[table]
    if status not in options:
        raise ValueError("Unknown status.")
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        require(db, actor, "Clinician", "Admin", "Operator")
        if referral_details is not None:
            if (
                table != "referrals"
                or len(referral_details) != 4
                or referral_details[3] not in ("Routine", "Prompt", "Urgent")
            ):
                raise ValueError("Invalid referral details.")
            db.execute(
                "UPDATE referrals SET provider_name=?,provider_clinic=?,appointment_at=?,referral_urgency=? WHERE referral_id=?",
                (*referral_details, rid),
            )
        if not db.execute(
            f"UPDATE {table} SET {field}=? WHERE {key}=?", (status, rid)
        ).rowcount:
            raise ValueError("Visit no longer available.")
        event(db, actor, table + " " + status, rid)


def transfer_key(password, salt):
    if len(password) < 16:
        raise ValueError("Use a unique passphrase of at least 16 characters.")
    return Fernet(
        base64.urlsafe_b64encode(
            Scrypt(salt=salt, length=32, n=32768, r=8, p=1).derive(password.encode())
        )
    )


def seal(obj, password):
    salt = os.urandom(16)
    return (
        b"RAI2"
        + salt
        + transfer_key(password, salt).encrypt(
            json.dumps(obj, allow_nan=False).encode()
        )
    )


def unpack(data, password):
    if not data.startswith(b"RAI2") or len(data) > 40 * 1024**2:
        raise ValueError("Unsupported package.")
    try:
        obj = json.loads(transfer_key(password, data[4:20]).decrypt(data[20:]))
    except (InvalidToken, ValueError) as err:
        raise ValueError("Invalid package or passphrase.") from err
    if (
        not isinstance(obj, dict)
        or obj.get("kind") not in ("case", "reply")
        or not isinstance(obj.get("token"), str)
        or not re.fullmatch("[a-f0-9]{32}", obj["token"])
    ):
        raise ValueError("Invalid package format.")
    if obj["kind"] == "case":
        validate_case(obj.get("result"))
    elif not isinstance(obj.get("note"), str) or not 1 <= len(obj["note"]) <= 3000:
        raise ValueError("Invalid reply.")
    return obj


def validate_case(result):
    from config import DR_CLASSES
    from io import BytesIO
    from PIL import Image
    import math

    def check(test):
        if not test:
            raise ValueError("Invalid consultation data.")

    def score(x):
        return type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1

    try:
        check(isinstance(result, dict))
        for key in ["model", "status", "action"]:
            check(isinstance(result[key], str) and len(result[key]) < 1024)
        eyes = result["eyes"]
        check(
            isinstance(eyes, dict)
            and 1 <= len(eyes) <= 2
            and set(eyes) <= {"Right", "Left"}
        )
        for e in eyes.values():
            check(isinstance(e, dict) and e["grade"] in [None, *DR_CLASSES])
            check(
                isinstance(e["warnings"], list)
                and all(isinstance(w, str) for w in e["warnings"])
            )
            check(
                isinstance(e["quality"], dict)
                and all(
                    k in e["quality"]
                    for k in [
                        "width",
                        "height",
                        "brightness",
                        "contrast",
                        "sharpness",
                        "glare",
                    ]
                )
            )
            if e["grade"]:
                check(all(score(e[k]) for k in ["confidence", "margin", "entropy"]))
                check("temperature" in e and type(e["uncertain"]) is bool)
                check(
                    isinstance(e["probabilities"], list)
                    and len(e["probabilities"]) == 5
                    and all(score(v) for v in e["probabilities"])
                )
            else:
                check(isinstance(e["reason"], str))
            if "fundus" in e:
                check(
                    isinstance(e["fundus"], list) and all(score(v) for v in e["fundus"])
                )
            if e.get("areas"):
                check(
                    "named" in e
                    and isinstance(e["areas"], dict)
                    and all(score(v) for v in e["areas"].values())
                    and isinstance(e.get("cutoffs", {}), dict)
                )
            if "mode_grades" in e:
                pair = e["mode_grades"]
                check(
                    isinstance(pair, dict)
                    and set(pair) == {"local28", "early28"}
                    and all(g in DR_CLASSES for g in pair.values())
                )
            if "spot_fusion" in e:
                check(type(e["spot_fusion"]) is bool)
            for field in ("region_counts", "patch_counts", "tiny_review", "recheck_counts"):
                if field not in e:
                    continue
                counts = e[field]
                check(
                    isinstance(counts, dict)
                    and set(counts) <= {"Microaneurysms", "Haemorrhages"}
                )
                for entry in counts.values():
                    check(
                        isinstance(entry, dict)
                        and type(entry["total"]) is int
                        and type(entry["tiny"]) is int
                        and 0 <= entry["tiny"] <= entry["total"] <= 512 * 512
                    )
            if "patch_points" in e:
                points = e["patch_points"]
                check(
                    isinstance(points, dict) and set(points) == set(e["patch_counts"])
                )
                for name, rows in points.items():
                    check(
                        isinstance(rows, list)
                        and len(rows) <= min(100, e["patch_counts"][name]["total"])
                    )
                    for point in rows:
                        check(
                            isinstance(point, dict)
                            and set(point) == {"x", "y", "pixels", "score"}
                            and score(point["score"])
                            and type(point["pixels"]) is int
                            and 1 <= point["pixels"] <= 512 * 512
                            and all(
                                type(point[k]) in (int, float) and 0 <= point[k] < 512
                                for k in ("x", "y")
                            )
                        )
            layers = e["layers"]
            check(
                isinstance(layers, dict) and "Original" in layers and len(layers) <= 36
            )
            for name, value in layers.items():
                check(
                    len(name) <= 80 and isinstance(value, str) and len(value) <= 6000000
                )
                with Image.open(
                    BytesIO(base64.b64decode(value, validate=True)), formats=["JPEG"]
                ) as im:
                    check(max(im.size) <= 1200)
                    im.verify()
    except (
        AttributeError,
        KeyError,
        TypeError,
        OverflowError,
        OSError,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError("Malformed consultation.") from exc


def outbound(actor, sid, password, compact):
    token = uuid.uuid4().hex
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        require(db, actor, "Admin", "Clinician", "Operator")
        active = db.execute(
            "SELECT data FROM exams JOIN screening_sessions s ON id=s.screening_id JOIN patients p ON s.patient_id=p.patient_id WHERE id=? AND p.consent_image_processing AND p.consent_data_storage",
            (sid,),
        ).fetchone()
        if not active:
            raise ValueError("Consent is incomplete.")
        raw = active[0]
        obj = json.loads(raw)
        for data in obj["eyes"].values():
            if compact:
                data["layers"] = {
                    k: v for k, v in data["layers"].items() if k == "Original"
                }
        package = seal(dict(kind="case", token=token, result=obj), password)
        db.execute(
            "INSERT INTO consults(id,token,sent) VALUES(?,?,?)", (sid, token, now())
        )
        db.execute("DELETE FROM case_grants WHERE expires<=?", (time.time(),))
        db.execute(
            "INSERT INTO case_grants VALUES(?,?,?,?)",
            (hashlib.sha256(package).hexdigest(), token, actor, time.time() + 1200),
        )
        event(db, actor, "Prepared external review", sid)
        return package


def release_case(actor, sid, packet, folder=None):
    """Check a short-lived, packet-specific grant at the point of release."""
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        require(db, actor, "Admin", "Clinician", "Operator")
        active = db.execute(
            """SELECT 1 FROM case_grants g JOIN consults c ON c.token=g.token
               JOIN screening_sessions s ON s.screening_id=c.id
               JOIN patients p ON p.patient_id=s.patient_id
               WHERE g.digest=? AND g.actor=? AND c.id=? AND g.expires>?
               AND p.consent_image_processing=1 AND p.consent_data_storage=1""",
            (hashlib.sha256(packet).hexdigest(), actor, sid, time.time()),
        ).fetchone()
        if not active:
            raise PermissionError(
                "Case expired or permission withdrawn. Check consent and prepare again."
            )
        if folder is not None:
            from utils.coordination import publish

            publish(folder, packet)
        event(
            db, actor, "Published case" if folder is not None else "Released case", sid
        )
        return packet


def receive(actor, obj):
    if (
        obj["kind"] != "reply"
        or not isinstance(obj.get("note"), str)
        or not 1 <= len(obj["note"]) <= 3000
    ):
        raise ValueError("Expected a review reply.")
    with _database() as db:
        require(db, actor, "Admin", "Clinician", "Operator")
        row = db.execute(
            "SELECT id FROM consults WHERE token=? AND response IS NULL",
            (obj["token"],),
        ).fetchone()
        if not row:
            raise ValueError("Unknown or previously imported reply.")
        if (
            db.execute(
                "UPDATE consults SET received=?,response=? WHERE token=? AND response IS NULL",
                (now(), obj["note"], obj["token"]),
            ).rowcount
            != 1
        ):
            raise ValueError("Already imported.")
        event(db, actor, "Received external opinion", row[0])
        return row[0]
