"""Screening records. Optional, portable passphrase-protected backups."""

import base64, csv, json, io, os, zipfile
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from private_inference import NAMES
from screening_pdf import (
    report as report,
    views,
    flags,
    guidance,
    estimate,
    possible_mild,
)
import re, hashlib, unicodedata
from datetime import datetime, timezone


def as_text(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2).encode()


def score_index(values):
    return values.index(max(values))


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def audit(db, event, subject, actor="Session"):
    events = db.setdefault("events", [])
    events.append({"at": now(), "event": event, "record": subject, "actor": actor})
    del events[:-500]


def valid_profile(name, phone, email, dob, age):
    if len(name.strip()) < 2 or not any(c.isalpha() for c in name):
        return "Enter a name or study alias of at least two characters."
    if not dob and age is None:
        return "Enter either the date of birth or age."
    if dob and age is not None:
        return "Use the date of birth alone to calculate age automatically."
    if phone and (
        not re.fullmatch(r"\+?[0-9 ()-]+", phone)
        or not 7 <= len(re.sub(r"\D", "", phone)) <= 15
    ):
        return "Enter a valid phone number with 7 to 15 digits, or leave it blank."
    if email and not re.fullmatch(r"[^\s@]+@[^\s@.]+(?:\.[^\s@.]+)+", email):
        return "Enter a valid email address or leave it blank."


def duplicate(people, name, phone, email, skip=None):
    def normalized(s):
        return "".join(unicodedata.normalize("NFKC", s).casefold().split())

    for pid, p in people.items():
        if pid == skip:
            continue
        if (
            normalized(p["name"]) == normalized(name)
            or phone
            and re.sub(r"\D", "", phone)[-10:] == re.sub(r"\D", "", p["phone"])[-10:]
            or email
            and email.casefold() == p["email"].casefold()
        ):
            return True
    return False


def filtered(
    rows,
    query="",
    label="All grades",
    day=None,
    side="Either",
    status="All results",
    patients=None,
):
    for r in rows:
        alias = (patients or {}).get(r["patient"], {}).get("name", "")
        if day and str(day) != r["date"]:
            continue
        matches = {}
        for eye, v in views(r).items():
            if side not in ("Either", eye):
                continue
            if (
                query.strip().casefold()
                not in (
                    v["file"] + " " + r["patient"] + " SCR-" + r["id"] + " " + alias
                ).casefold()
            ):
                continue
            if label not in ("All grades", NAMES[score_index(v["scores"])]):
                continue
            if status == "Low confidence" and not possible_mild(v):
                continue
            if status == "Inconclusive" and (not flags(v) or possible_mild(v)):
                continue
            if status == "Models agree, clear lead" and flags(v):
                continue
            matches[eye] = v
        if matches:
            yield dict(r, eyes=matches, priority=r.get("priority") or guidance(r)[0])


def digest(r):
    return hashlib.sha256(base64.b64decode(r["pdf"])).hexdigest()


def history_csv(rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["ID", "Date", "Image", "Patient ID", "Eye", "Consensus", "Mild review", "Demo"]
        + ["Result", "Review reason", "Visit priority"]
        + ["Consensus " + i for i in NAMES]
        + ["Mild review " + i for i in NAMES]
        + ["Reference grade", "Reading source"]
    )
    for record in rows:
        for side, v in views(record).items():
            r = {**record, **v, "eye": side}
            name = r["file"]
            if name.lstrip().startswith(("=", "+", "-", "@")):
                name = "'" + name
            writer.writerow(
                [
                    r["id"],
                    r["date"],
                    name,
                    r["patient"],
                    r["eye"],
                    NAMES[score_index(r["scores"])],
                    NAMES[score_index(r["review"])],
                    r["demo"],
                    estimate(v),
                    flags(v),
                    record.get("priority") or guidance(record)[0],
                    *r["scores"],
                    *r["review"],
                    NAMES[r["reference_grade"]]
                    if r.get("demo") and "reference_grade" in r
                    else "",
                    "Recorded demo"
                    if r.get("recorded")
                    else "Live demo"
                    if r["demo"]
                    else "Screening",
                ]
            )
    return buf.getvalue().encode("utf-8-sig")


def patient_zip(patient, rows, reviews=()):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("patient.json", as_text(patient))
        if reviews:
            z.writestr("reviews.json", as_text(reviews))
        z.writestr("history.csv", history_csv(rows))
        for r in rows:
            z.writestr(
                r["id"] + ".json", as_text({k: v for k, v in r.items() if k != "pdf"})
            )
            z.writestr(r["id"] + ".pdf", base64.b64decode(r["pdf"]))
    return buf.getvalue()


def cipher(password, salt):
    if len(password) < 12:
        raise ValueError()
    return AESGCM(
        Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(password.encode())
    )


def backup(records, password):
    salt = os.urandom(16)
    nonce = os.urandom(12)
    return (
        salt
        + nonce
        + cipher(password, salt).encrypt(nonce, as_text(records), b"RetinaAI32")
    )


def restore(blob, password):
    import re, math

    if not 44 < len(blob) <= 32 * 1024**2:
        raise ValueError()
    records = json.loads(
        cipher(password, blob[:16]).decrypt(blob[16:28], blob[28:], b"RetinaAI32")
    )
    patients, rows = records["patients"], records["rows"]
    if (
        not isinstance(patients, dict)
        or not isinstance(rows, list)
        or len(patients) > 200
        or len(rows) > 40
    ):
        raise ValueError()
    from datetime import date

    for k, v in patients.items():
        if (
            not re.fullmatch("P[0-9a-f]{10}", k)
            or not v["name"]
            or not (v.get("consent") or v.get("withdrawn"))
            or not all(isinstance(i, str) for i in v.values())
        ):
            raise ValueError()
        if v.get("dob"):
            if not date(1900, 1, 1) <= date.fromisoformat(v["dob"]) <= date.today():
                raise ValueError()
        if v.get("age_at") and date.fromisoformat(v["age_at"]) > date.today():
            raise ValueError()
        if v.get("age") and not (v["age"].isdecimal() and 0 <= int(v["age"]) <= 130):
            raise ValueError()
        if not {"name", "phone", "email", "diabetes", "consent"} <= v.keys():
            raise ValueError()
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError()
    for r in rows:
        if not re.fullmatch("[0-9a-f]{12}", r["id"]) or (
            r["patient"] and r["patient"] not in patients
        ):
            raise ValueError()
        if not all(
            isinstance(r[k], str)
            for k in ("date", "eye", "file", "patient", "id", "pdf")
        ) or not isinstance(r["demo"], bool):
            raise ValueError()
        if not isinstance(r["details"], dict) or not base64.b64decode(
            r["pdf"], validate=True
        ).startswith(b"%PDF-"):
            raise ValueError()
        if (
            r["demo"]
            or r["eye"]
            not in ("Right", "Left", "Both", "Unknown", "Not specified", "Unspecified")
            or not isinstance(r.get("created", ""), str)
        ):
            raise ValueError()
        if r["eye"] == "Both" and "eyes" not in r:
            raise ValueError()
        if "eyes" in r:
            expected = {"Right", "Left"} if r["eye"] == "Both" else {r["eye"]}
            if not expected <= {"Right", "Left"} or set(r["eyes"]) != expected:
                raise ValueError()
        for v in [r, *r.get("eyes", {}).values()]:
            if not isinstance(v["file"], str):
                raise ValueError()
            for k in ("scores", "review"):
                a = v[k]
                if (
                    not isinstance(a, list)
                    or len(a) != 5
                    or not all(
                        type(v) in (float, int) and math.isfinite(v) and 0 <= v <= 1
                        for v in a
                    )
                    or abs(sum(a) - 1) > 0.005
                ):
                    raise ValueError()
        if r.get("priority") and r["priority"] != guidance(r)[0]:
            raise ValueError()
        if r.get("priority") and r["priority"] not in (
            "Immediate",
            "Prompt specialist review",
            "Prompt professional review",
            "Professional follow-up required",
            "Professional review required",
        ):
            raise ValueError()
        if (
            date.fromisoformat(r["date"]) > date.today()
            or patients.get(r["patient"], {}).get("dob", "") > r["date"]
        ):
            raise ValueError()
        if r["eye"] not in ("Left", "Right", "Both") and "eyes" in r:
            raise ValueError()
        for key, value in r["details"].items():
            if not isinstance(value, (str, type(None))):
                raise ValueError()
        for v in views(r).values():
            if "quality" in v and not isinstance(v["quality"], dict):
                raise ValueError()
            if v.get("overlay"):
                if not isinstance(v.get("regions"), dict):
                    raise ValueError()
                for name, group in v["regions"].items():
                    if (
                        name not in ("cyan", "amber")
                        or not isinstance(group, dict)
                        or type(group.get("regions")) is not int
                    ):
                        raise ValueError()
                    largest = group.get("largest", [])
                    if not isinstance(largest, list) or len(largest) > 20:
                        raise ValueError()
                    for mark in largest:
                        if (
                            not 0 <= mark["x_pct"] <= 100
                            or not 0 <= mark["y_pct"] <= 100
                            or not 0 < mark["map_pixels"] <= 1536 * 1024
                        ):
                            raise ValueError()
            for key in ("overlay", "explanation", "preview"):
                if key in v:
                    from PIL import Image

                    raw = base64.b64decode(v[key], validate=True)
                    with Image.open(io.BytesIO(raw), formats=("JPEG",)) as im:
                        if max(im.size) > 1536:
                            raise ValueError()
                        im.load()
    result = dict(patients=patients, rows=rows)
    for name in ("events", "reviews"):
        if name in records:
            if (
                not isinstance(records[name], list)
                or len(records[name]) > 500
                or any(
                    not isinstance(i, dict)
                    or not all(isinstance(v, str) for v in i.values())
                    for i in records[name]
                )
            ):
                raise ValueError()
            if name == "reviews":
                for item in records[name]:
                    if item.get("id") not in {r["id"] for r in rows}:
                        raise ValueError()
                    if item.get("due"):
                        date.fromisoformat(item["due"])
                    if (
                        not {"at", "decision", "findings", "plan", "reviewer"}
                        <= item.keys()
                    ):
                        raise ValueError()
            result[name] = records[name]
    if records.get("questionnaire"):
        result["questionnaire"] = checked_draft(records["questionnaire"], patients)
    return result


def checked_draft(draft, patients):
    """Restore the answers only. Never restore permission, uploaded bytes or widget IDs."""
    import datetime as dt

    pid = draft["pid"]
    person = patients[pid]
    if not person.get("consent"):
        raise ValueError("Processing is paused")
    day = draft.get("day") or ""
    if day and (
        dt.date.fromisoformat(day) > dt.date.today() or day < person.get("dob", "")
    ):
        raise ValueError()
    eye = draft.get("eye")
    if eye not in (None, "Left", "Right", "Both"):
        raise ValueError()
    details = {}
    for field, val in draft["details"].items():
        if val in ("", None):
            continue
        if not isinstance(val, str):
            raise ValueError()
        if field in ("Last eye exam", "HbA1c date"):
            if dt.date.fromisoformat(val) > dt.date.today():
                raise ValueError()
        elif field == "HbA1c (%)":
            if not 0.1 <= float(val) <= 30:
                raise ValueError()
        elif field in (
            "Sudden vision changes",
            "Other vision symptoms",
            "Prior retinal treatment",
        ):
            if val not in ("Yes", "No", "Unsure"):
                raise ValueError()
        elif field in ("Previous DR", "Eye surgery", "Pregnancy"):
            if val not in ("Yes", "No", "Unsure", "Not applicable"):
                raise ValueError()
        elif field not in (
            "Blood pressure",
            "Other eye conditions",
            "Diabetes history",
            "Examination notes",
        ) or len(val) > {"Blood pressure": 42, "Other eye conditions": 100}.get(
            field, 240
        ):
            raise ValueError()
        details[field] = val
    return dict(pid=pid, eye=eye, day=day, details=details, permission=False)
