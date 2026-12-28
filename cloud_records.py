"""Session-only records. Optional, portable passphrase-protected backups."""

import base64, csv, json, io, os, zipfile
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from private_inference import NAMES
from screening_pdf import report as report, views


def as_text(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2).encode()


def score_index(values):
    return values.index(max(values))


def history_csv(rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["ID", "Date", "Image", "Patient ID", "Eye", "Consensus", "Mild review", "Demo"]
        + NAMES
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
                    *r["scores"],
                ]
            )
    return buf.getvalue().encode("utf-8-sig")


def patient_zip(patient, rows):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("patient.json", as_text(patient))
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
    for k, v in patients.items():
        if (
            not re.fullmatch("P[0-9a-f]{10}", k)
            or not v["name"]
            or not v["consent"]
            or not all(isinstance(i, str) for i in v.values())
        ):
            raise ValueError()
        if v.get("dob"):
            from datetime import date

            date.fromisoformat(v["dob"])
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
                    len(a) != 5
                    or not all(math.isfinite(v) and 0 <= v <= 1 for v in a)
                    or abs(sum(a) - 1) > 0.005
                ):
                    raise ValueError()
    return dict(patients=patients, rows=rows)
