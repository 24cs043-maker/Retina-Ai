"""Session-only records. Optional, portable passphrase-protected backups."""

import base64, csv, json, io, os, zipfile
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from private_inference import NAMES
from textwrap import wrap


def as_text(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2).encode()


def score_index(values):
    return values.index(max(values))


def action(r):
    if score_index(r["scores"]) != score_index(r["review"]):
        return "Grades disagree. Ask a qualified eye care professional to review the original photo."
    return "Independent review by an eye care professional is required. This result cannot confirm or rule out disease."


def report(r, original, enhanced):
    f = io.BytesIO()
    c = Canvas(f, pagesize=(595, 842))
    c.setTitle("RetinaAI | Research report")

    def line(text, y, size=11, x=42, bold=False, color="#122F3B"):
        c.setFillColor(color)
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, y, str(text).encode("latin1", "replace").decode("latin1"))

    c.setFillColor("#E2F4F1")
    c.rect(0, 730, 595, 112, fill=1, stroke=0)
    line(
        "RetinaAI    /    3.2                                     RESEARCH ONLY",
        794,
        14,
        bold=True,
        color="#006F68",
    )
    line("Retinal image analysis", 752, 25, bold=True)
    line(
        f"{r['date']}    /    Eye: {r['eye']}    /    Record: {r['id']}    /    Patient ID: {r['patient'] or 'Anonymous'}",
        706,
        10,
    )
    line("DEMO PHOTO   /   " + r["file"] if r["demo"] else r["file"][:70], 686, 10)
    for x, im, title in (
        (42, original, "Original"),
        (306, enhanced, "Contrast preview"),
    ):
        c.drawImage(ImageReader(im), x, 487, 247, 180, preserveAspectRatio=True)
        line(title, 472, 10, x)
    line("Consensus   /   " + NAMES[score_index(r["scores"])], 430, 18, bold=True)
    line("Grade", 394, bold=True)
    line("Consensus", 394, x=290, bold=True)
    line("Mild review", 394, x=430, bold=True)
    for i, name in enumerate(NAMES):
        y = 368 - i * 24
        line(name, y)
        for x, key in ((290, "scores"), (430, "review")):
            line(f"{r[key][i]:.2%}", y, x=x)
    line(
        "Fundus check passed    /    3.1 portable models    /    Scores are experimental",
        236,
        10,
    )
    for i, t in enumerate(wrap(action(r), 77)):
        line(t, 200 - i * 16)
    line(
        "Review pending. Do not use this report for diagnosis or treatment.",
        133,
        11,
        bold=True,
        color="#006F68",
    )
    line(
        "Full examination notes are available separately in the patient export.", 94, 10
    )
    line(
        "RetinaAI   /   Non-commercial research                                               1 of 1",
        44,
        10,
    )
    c.save()
    return f.getvalue()


def history_csv(rows):
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["ID", "Date", "Image", "Patient ID", "Eye", "Consensus", "Mild review", "Demo"]
        + NAMES
    )
    for r in rows:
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
        for k in ("scores", "review"):
            a = r[k]
            if (
                len(a) != 5
                or not all(math.isfinite(v) and 0 <= v <= 1 for v in a)
                or abs(sum(a) - 1) > 0.005
            ):
                raise ValueError()
    return dict(patients=patients, rows=rows)
