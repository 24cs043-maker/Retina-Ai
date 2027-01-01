"""Seven-page research summary. Clinician fields are empty, editable PDF fields."""

from datetime import date
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from private_inference import NAMES
import patient_language as language
from reportlab.graphics.barcode import createBarcodeDrawing
from reportlab.graphics import renderPDF
from PIL import Image
import base64


URGENT = "Sudden loss of vision, new flashes, many new floaters or a curtain-like shadow require immediate assessment by an eye doctor or emergency department. Do not wait for an AI result."


def views(r):
    return r.get("eyes") or {r["eye"]: r}


def top(v):
    return v.index(max(v))


MIN_SCORE = 0.60
MIN_LEAD = 0.15


def scores_only(record):
    return bool(record.get("demo") and record.get("dataset") == "APTOS")


def agreement(result):
    """Describe model rankings without using the dataset label or changing triage."""
    if top(result["scores"]) != top(result["review"]):
        return "The two models rank different grades first."
    return "Both models rank " + NAMES[top(result["scores"])] + " first."


def flags(result):
    reasons = []
    if top(result["scores"]) != top(result["review"]):
        reasons.append("The two models disagree on the top grade.")
    for key, label in [("scores", "Consensus"), ("review", "Mild review")]:
        first, second = sorted(result[key], reverse=True)[:2]
        if first < MIN_SCORE:
            reasons.append(
                f"{label} has a low top score ({first:.1%}, minimum {MIN_SCORE:.0%})."
            )
        if first - second < MIN_LEAD:
            reasons.append(
                f"{label} has a narrow lead ({100 * (first - second):.1f} points, minimum {100 * MIN_LEAD:.0f})."
            )
    return " ".join(reasons)


def possible_mild(v):
    """Display only. Never substitute this for flags in triage or evaluation."""
    heads = (v["scores"], v["review"])
    return all(top(x) == 1 and x[1] - sorted(x)[-2] >= MIN_LEAD for x in heads) and any(
        x[1] < MIN_SCORE for x in heads
    )


def estimate(v):
    if possible_mild(v):
        return language.local("English", "possible_mild")
    return "Inconclusive" if flags(v) else NAMES[top(v["scores"])]


def patient_estimate(v, locale):
    if possible_mild(v):
        return language.local(locale, "possible_mild")
    labels = language.LANG[locale]
    if flags(v):
        return labels[12]
    return labels[5] + " · " + language.grade(locale, top(v["scores"]))


def guidance(r):
    d = r.get("details", {})
    values = list(views(r).values())
    if d.get("Sudden vision changes") == "Yes":
        return (
            "Immediate",
            "Emergency eye service or emergency department",
            "Seek emergency eye care now. Do not wait for screening or a routine appointment.",
            "Sudden visual symptoms were reported. These take priority over the model.",
        )
    if d.get("Sudden vision changes") == "Unsure":
        return (
            "Immediate",
            "Urgent eye care service",
            "Get immediate advice about possible sudden vision changes. Do not wait for screening.",
            "Sudden warning signs could not be ruled out.",
        )
    # Escalate on the highest grade from either classifier and either eye.
    # An inconclusive result must never downgrade a potentially serious finding.
    highest = max(top(v[k]) for v in values for k in ("scores", "review"))
    uncertain = any(flags(v) for v in values)
    eyes = [
        side.lower()
        for side, v in views(r).items()
        if highest in (top(v["scores"]), top(v["review"]))
    ]
    where = (
        "both eyes"
        if len(eyes) > 1
        else (
            "the " + eyes[0] + " eye"
            if eyes[0] in ("left", "right")
            else "the photograph"
        )
    )
    reason = f"At least one model ranked {NAMES[highest]} highest for {where}."
    if (
        uncertain
        and all(not flags(v) or possible_mild(v) for v in values)
        and highest == 1
    ):
        reason = "Both models suggest mild DR, but confidence is low. An eye doctor needs to check the finding."
    elif uncertain:
        reason += " The screening is inconclusive and needs professional review."
    if highest >= 2:
        return (
            "Prompt specialist review",
            "Retina specialist or ophthalmologist experienced in diabetic eye disease",
            "Contact a specialist promptly for a dilated eye exam. Bring the original photographs for review.",
            reason,
        )
    if uncertain or d.get("Other vision symptoms") == "Yes":
        return (
            "Prompt professional review",
            "Ophthalmologist",
            "Arrange an eye exam promptly. Ask whether you need another photograph or further tests.",
            (
                "You reported vision problems. "
                if d.get("Other vision symptoms") == "Yes"
                else ""
            )
            + (
                reason
                if highest
                else "The model output is inconclusive."
                if uncertain
                else "The screening cannot rule out other causes."
            ),
        )
    if d.get("Other vision symptoms") == "Unsure":
        return (
            "Prompt professional review",
            "Ophthalmologist",
            "Discuss the unclear symptoms promptly with an eye doctor.",
            reason + " Symptoms were marked unsure.",
        )
    if d.get("Prior retinal treatment") == "Yes" or d.get("Previous DR") == "Yes":
        return (
            "Professional follow-up required",
            "Treating ophthalmologist or retina specialist",
            "Contact the treating eye care team and keep the existing follow-up plan.",
            reason + " Previous treatment or retinopathy was reported.",
        )
    if highest == 1:
        return (
            "Professional review required",
            "Ophthalmologist experienced in diabetic eye care",
            "Arrange a dilated eye exam to check for early changes and discuss when to return.",
            reason + " A clinician needs to confirm these possible early changes.",
        )
    return (
        "Professional review required",
        "Ophthalmologist or optometrist experienced in diabetic eye care",
        "Arrange a dilated eye exam and keep any scheduled follow-up visits.",
        "Both models ranked No DR highest. They can still miss disease, especially mild changes.",
    )


def patient_age(p, day):
    if p.get("dob"):
        born = date.fromisoformat(p["dob"])
        at = date.fromisoformat(day)
        return str(at.year - born.year - ((at.month, at.day) < (born.month, born.day)))
    if p.get("age") and p.get("age_at"):
        ref = date.fromisoformat(p["age_at"])
        at = date.fromisoformat(day)
        if at < ref:
            return p["age"] + " recorded on " + str(ref)
        return (
            str(
                int(p["age"])
                + at.year
                - ref.year
                - ((at.month, at.day) < (ref.month, ref.day))
            )
            + " (approx.)"
        )
    return p.get("age") or "Not recorded"


def clean(val):
    return " ".join(str(val if val is not None else "").split()) or "Not recorded"


def measure(s, font, size):
    return (
        language.width(s, size)
        if any(ord(ch) > 255 for ch in s)
        else stringWidth(s, font, size)
    )


def compressed(img):
    buf = BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=86, optimize=True)
    buf.seek(0)
    return ImageReader(buf)


def wrap(val, width, size, font="Helvetica"):
    lines = []
    for word in clean(val).split():
        if lines and measure(lines[-1] + " " + word, font, size) <= width:
            lines[-1] += " " + word
            continue
        if measure(word, font, size) <= width:
            lines.append(word)
            continue
        lines.append("")
        for ch in word:
            if measure(lines[-1] + ch, font, size) > width:
                lines.append("")
            lines[-1] += ch
    return lines


def examination_rows(p, r):
    d = r.get("details", {})
    return [
        ("Medical history", p.get("medical")),
        ("Eye history", p.get("eyes")),
        ("Diabetes type", p.get("diabetes")),
        ("Diabetes duration", p.get("duration")),
        ("Diabetes history", d.get("Diabetes history")),
        ("Sudden vision changes", d.get("Sudden vision changes")),
        ("Other vision symptoms", d.get("Other vision symptoms")),
        ("Prior retinal treatment", d.get("Prior retinal treatment")),
        *[
            (key, d[key])
            for key in (
                "Previous DR",
                "Last eye exam",
                "HbA1c (%)",
                "HbA1c date",
                "Blood pressure",
                "Eye surgery",
                "Pregnancy",
                "Other eye conditions",
            )
            if d.get(key)
        ],
        ("Examination date", r["date"]),
        ("Eye examined", r["eye"]),
        ("Examination notes", d.get("Examination notes")),
        (
            "Image quality",
            "Basic colour, contrast and fundus checks passed. Clinical gradability is unconfirmed.",
        ),
        (
            "Processing permission",
            "Server-only demo image"
            if scores_only(r)
            else "Public demo image"
            if r["demo"]
            else "Confirmed for this submission",
        ),
    ]


def layout_rows(rows, y, minheight):
    # Spend space on notes first. Use the label column for short answers only.
    for size, padding, leading, width in [
        (10, 12, 3, 330),
        (9, 10, 2, 330),
        (8, 7, 2, 350),
        (8, 5, 1.5, 362),
        (7, 4, 1, 365),
        (7, 3, 1, 380),
    ]:
        layout = [(name, wrap(value, width, size)) for name, value in rows]
        heights = [
            max(
                minheight - (10 - size) * 5 - (12 - padding),
                padding + len(lines) * (size + leading),
            )
            for _, lines in layout
        ]
        if sum(heights) <= y - 65:
            return size, padding, leading, 545 - width, layout, heights
    raise ValueError(
        "These entries will not fit on page 2. Shorten the longest history or examination notes before adding photos."
    )


def report(
    r, original, enhanced, patient=None, *, summary_language=None, review_entry=None
):
    """Keep IDs, answers, pixels and per-eye scores from the same submitted examination."""
    p = patient or {}
    d = r.get("details", {})
    by_eye = views(r)
    urgency, specialist, action, reason = guidance(r)
    number = "SCR-" + r["id"].upper()
    label = (
        "DEMO  /  FICTIONAL RECORD" if r["demo"] else "RESEARCH  /  STATUS AT SCREENING"
    )
    if r.get("demo") and "reference_grade" in r:
        i = r["reference_grade"]
        kind = "RECORDED" if r.get("recorded") else "LIVE"
        source = (
            "APTOS"
            if scores_only(r)
            else "DDR"
            if r.get("dataset") == "DDR"
            else "IDRiD"
        )
        label = f"DEMO  /  {kind}  /  {source} reference {i} - {NAMES[i]}"
    buf = BytesIO()
    # Built-in examples retain their ID across sessions. Their exact PDF must
    # also be reproducible for History > Verify report. Live visits keep the
    # actual generation timestamp and their originally saved report bytes.
    recorded = bool(r.get("demo") and r.get("recorded"))
    c = Canvas(buf, pagesize=A4, pageCompression=1, invariant=1 if recorded else None)
    if recorded:
        c.setDateFormatter(lambda *_: "D:" + r["date"].replace("-", ""))
    c.setTitle("RetinaAI V1.0 Screening Report - " + number)
    c.setAuthor("RetinaAI")
    ink = "#102F42"
    teal = "#006C68"
    gray = "#466474"
    pale = "#E9F6F3"
    rule = "#D4E5E6"

    def box(x, y, w, h, color, radius=0):
        c.setFillColor(HexColor(color))
        c.roundRect(x, y, w, h, radius, fill=1, stroke=0)

    def text(x, y, value, size=10, color=ink, bold=False):
        if any(ord(ch) > 255 for ch in str(value)):
            return language.shaped(c, x, y, str(value), size, color)
        c.setFillColor(HexColor(color))
        c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        c.drawString(x, y, str(value))

    def body(y, val, width=499, size=11, color=gray, x=45):
        for ln in wrap(val, width, size):
            text(x, y, ln, size, color)
            y -= size * 1.4
        return y

    def page(n, title):
        if n != 1:
            c.showPage()
        box(0, 783, 596, 60, ink)
        text(40, 805, "RetinaAI V1.0", 17, "#FFFFFF", True)
        text(185, 807, "DIABETIC RETINOPATHY SCREENING", 9, "#CCE5E7", True)
        text(
            512,
            806,
            "01 / 01" if summary_language or review_entry else f"0{n} / 07",
            10,
            "#FFFFFF",
            True,
        )
        text(41, 750, label, 9, teal, True)
        text(391, 750, number, 10, gray, True)
        text(40, 707, title, 24, ink, True)
        if r.get("demo") and "reference_grade" in r:
            text(
                40,
                21,
                "APTOS 2019 - Aravind Eye Hospital - Academic demonstration - Source photograph withheld - Fictional profile and eye label"
                if source == "APTOS"
                else "OIA-DDR - T. Li et al., Information Sciences (2019) - doi.org/10.1016/j.ins.2019.06.011 - CC BY-NC-SA 4.0 - adapted views, fictional profile"
                if source == "DDR"
                else "IDRiD - P. Porwal, S. Pachade & M. Kokare - doi.org/10.21227/H25W98 - CC BY 4.0 - resized views - fictional profile and eye label",
                7,
                gray,
            )
            c.linkURL(
                "https://www.kaggle.com/c/aptos2019-blindness-detection/rules"
                if source == "APTOS"
                else "https://creativecommons.org/licenses/by-nc-sa/4.0/"
                if source == "DDR"
                else "https://creativecommons.org/licenses/by/4.0/",
                (40, 16, 550, 29),
                relative=0,
            )
        box(40, 57, 515, 1, teal)
        text(40, 37, "RetinaAI V1.0   /   " + number + "     ·     " + r["date"], 9, gray)
        text(
            485,
            37,
            "Review"
            if review_entry
            else "Summary"
            if summary_language
            else f"Page {n} of 7",
            9,
            gray,
            True,
        )

    def table(y, rows, minheight=29):
        size, pad, leading, left, layout, heights = layout_rows(rows, y, minheight)
        for (name, lines), height in zip(layout, heights):
            box(40, y - height, left - 50, height, "#EFF6F6")
            box(40, y - height, 515, 0.6, rule)
            baseline = y - size - pad / 2
            text(49, baseline, name, min(size, 9.5), gray, True)
            for i, line in enumerate(lines):
                text(left, baseline - i * (size + leading), line, size)
            y -= height
        return y

    def section(y, t):
        text(41, y, t, 14, teal, True)
        return y - 15

    def field(x, top_y, w, h, name, desc):
        text(x, top_y, desc, 9, gray, True)
        c.acroForm.textfield(
            name=name,
            tooltip=desc,
            x=x,
            y=top_y - h - 7,
            width=w,
            height=h,
            fontName="Helvetica",
            fontSize=10,
            textColor=HexColor(ink),
            fillColor=HexColor("#F5FAFA"),
            borderColor=HexColor(rule),
            borderWidth=1,
            forceBorder=True,
            fieldFlags="multiline" if h > 32 else "",
            maxlen=220 if h > 32 else max(10, int(w / 8)),
        )

    if review_entry:
        label = "STAFF REVIEW  /  RESEARCH RECORD"
        page(1, "Clinician review and referral")
        e = review_entry
        y = table(
            664,
            [
                ("Patient ID", r["patient"]),
                ("Visit", r["date"] + " / " + r["eye"]),
                ("Reviewer account", e["reviewer"]),
                ("Recorded", e["at"]),
                ("Decision", e["decision"]),
                ("Independent findings", e["findings"]),
                ("Plan and referral notes", e["plan"]),
                ("Destination", e.get("referral")),
                ("Follow-up", e.get("due")),
            ],
            30,
        )
        if y < 128:
            raise ValueError("Text exceeds the available space")
        body(
            y - 22,
            "Keep this addendum with the original screening report. No appointment was booked or prescription issued. The workspace receipt does not replace a clinician signature.",
            size=9,
        )
        c.save()
        return buf.getvalue()
    if summary_language:
        labels = language.LANG[summary_language]
        tr = lambda key: language.local(summary_language, key)
        page(1, labels[1])
        y = table(
            657,
            [
                (tr("date"), r["date"]),
                (tr("patient"), r.get("patient") or "DEMO"),
                (
                    tr("specialist"),
                    specialist
                    if summary_language == "English"
                    else language.specialist(summary_language, urgency),
                ),
                (
                    tr("priority"),
                    urgency
                    if summary_language == "English"
                    else language.next_step(summary_language, urgency),
                ),
            ],
            35,
        )
        for side, v in by_eye.items():
            y -= 42
            text(45, y, labels[2 if side == "Right" else 3], 14, teal)
            text(
                205,
                y,
                patient_estimate(v, summary_language),
                12,
            )
        if len(by_eye) == 1 and r["eye"] in ("Right", "Left"):
            y -= 32
            text(45, y, labels[3 if r["eye"] == "Right" else 2], 12, gray)
            text(205, y, labels[13], 11, gray)
        if summary_language != "English":
            y = body(
                y - 30,
                language.next_step(summary_language, urgency),
                size=12,
                color=teal,
            )
        y = body(y - 24, action, size=11, color=ink)
        y = body(y - 10, reason, size=10)
        for line in labels[6:9]:
            y = body(y - 12, line, size=12, color=teal)
        body(y - 22, URGENT if summary_language == "English" else tr("urgent"), size=10)
        c.save()
        return buf.getvalue()

    page(1, "Screening report")
    text(42, 677, "Patient and visit", 14, teal, True)
    y = table(
        660,
        [
            ("Report number", "RetinaAI/" + number),
            (
                "Patient ID",
                r.get("patient") or ("DEMO" if r["demo"] else "Not recorded"),
            ),
            ("Patient name", p.get("name")),
            (
                "Age and gender",
                patient_age(p, r["date"]) + " / " + clean(p.get("gender")),
            ),
            ("Screening date", r["date"]),
            ("Eye examined", r["eye"]),
            ("Suggested specialist", specialist),
            ("Overall status", "AI screening output - clinician review pending"),
        ],
        32,
    )
    y = section(y - 35, "Key result summary")
    for side, v in by_eye.items():
        conclusion = (
            estimate(v)
            if possible_mild(v)
            else "Inconclusive - review required"
            if flags(v)
            else "Top model grade: " + NAMES[top(v["scores"])]
        )
        box(40, y - 37, 515, 36, pale, 5)
        text(52, y - 23, side + " eye", 11, teal, True)
        text(170, y - 23, conclusion, 11, ink, True)
        y -= 44
    y = body(y - 14, action)
    body(
        y - 14,
        "This report contains experimental results. A clinician must review the original images. No diagnosis or prescription has been issued by RetinaAI.",
        size=10,
    )
    if r.get("created") or r.get("recorded"):
        text(
            44,
            94,
            "Recorded teaching example"
            if r.get("recorded")
            else "Generated " + r["created"],
            9,
            gray,
        )
        text(
            44,
            77,
            "Demo report. Verify the original PDF in session History."
            if r["demo"]
            else "QR contains the report ID only. Verify the original PDF in History.",
            8,
            teal,
        )
        qr = createBarcodeDrawing("QR", value=number, width=64, height=64)
        renderPDF.draw(qr, c, 490, 64)
    page(2, "Patient and examination details")
    table(
        677,
        examination_rows(p, r),
        30,
    )
    page(3, "Reading the model scores" if scores_only(r) else "Retinal image analysis")
    if not isinstance(original, dict):
        original = {r["eye"]: original}
        enhanced = {r["eye"]: enhanced}
    y = 671
    for side, v in by_eye.items():
        text(42, y, side + " eye", 14, teal, True)
        if scores_only(r):
            y = body(
                y - 27,
                "This academic demo keeps the APTOS photograph and image layers on the server. The scores below come from the same grading models used for uploads.",
                size=11,
            )
            y = section(y - 34, "Model agreement")
            y = body(y - 7, agreement(v), size=11)
            rows = []
            for key, title in [("scores", "Consensus"), ("review", "Mild review")]:
                values = v[key]
                first, second = sorted(values, reverse=True)[:2]
                rows.append(
                    (
                        title,
                        f"{NAMES[top(values)]} at {first:.1%}. Lead over the next grade is {100 * (first - second):.1f} points.",
                    )
                )
            y = table(y - 12, rows, 35)
            y = section(y - 34, "Screening status")
            y = body(
                y - 7,
                "Low confidence. "
                + flags(v)
                + " An eye doctor should review the result."
                if possible_mild(v)
                else "Inconclusive. " + flags(v)
                if flags(v)
                else "Model estimate requires clinician review.",
                size=11,
            )
            y = body(
                y - 10,
                f"The two models must agree. Each must score at least {MIN_SCORE:.0%} and lead the next grade by at least {100 * MIN_LEAD:.0f} percentage points.",
                size=10,
            )
            q = v["quality"]
            y = (
                table(
                    y - 24,
                    [
                        ("Input dimensions", f"{q['width']} x {q['height']} pixels"),
                        (
                            "Technical checks",
                            f"Colour coverage {q['coverage']}%  /  Contrast {q['contrast']}  /  Fine edges {q['edge_percent']}%",
                        ),
                    ],
                )
                - 24
            )
            continue
        tiles = [
            ("Original photo", original[side]),
            ("Contrast preview", enhanced[side]),
        ]
        for key, caption in (
            ("overlay", "Spot candidates"),
            ("explanation", "Score sensitivity"),
        ):
            if key in v:
                tiles.append((caption, Image.open(BytesIO(base64.b64decode(v[key])))))
        count = len(tiles) if len(by_eye) > 1 else 2
        gap = 7
        w = (514 - gap * (count - 1)) / count
        h = 150 if len(by_eye) == 2 else 165
        for j, (caption, img) in enumerate(tiles):
            if j == count:
                y -= h + 43
            x = 41 + (w + gap) * (j % count)
            box(x, y - h - 14, w, h, ink, 6)
            c.drawImage(
                compressed(img),
                x + 2,
                y - h - 12,
                w - 4,
                h - 4,
                preserveAspectRatio=True,
                anchor="c",
            )
            text(x, y - h - 29, caption, 9, gray, True)
        y -= h + 50
        q = v.get("quality")
        if q:
            text(
                42,
                y,
                f"{q['width']} x {q['height']} px   /   Colour coverage {q['coverage']}%   /   Contrast {q['contrast']}   /   Fine edges {q['edge_percent']}%   /   Brightness {q['brightness']}",
                9,
            )
            y -= 15
        candidates = v.get("regions")
        if candidates:
            text(
                42,
                y,
                f"Exploratory regions: {candidates['cyan']['regions']} cyan, {candidates['amber']['regions']} amber. These are not confirmed lesions.",
                9,
                teal,
            )
        else:
            text(
                42,
                y,
                "Spot map unavailable. A missing overlay does not exclude small lesions.",
                9,
                gray,
            )
        y -= 46
    if len(by_eye) == 1:
        other = "Left" if r["eye"] == "Right" else "Right"
        y = (
            table(
                y,
                [
                    (
                        other + " eye",
                        "Not assessed. No image was submitted for this eye.",
                    ),
                    (
                        "Image quality",
                        "Technical checks passed. Clinical gradability is unconfirmed.",
                    ),
                ],
            )
            - 26
        )
    body(
        min(y, 310),
        "See page 4 for every score. The dataset label is shown for teaching. It plays no role in the model calculation."
        if scores_only(r)
        else "Cyan and amber show red spot candidates. Teal shows sensitivity to masking parts of the image. The previews do not change either grade. Review original photographs independently.",
        size=10,
    )
    page(4, "Detailed AI assessment")
    y = 673
    for side, v in by_eye.items():
        text(41, y, side + " eye", 14, teal, True)
        text(
            167,
            y,
            (
                "Low confidence"
                if possible_mild(v)
                else "Inconclusive"
                if flags(v)
                else "Review pending"
            ),
            10,
            gray,
        )
        box(40, y - 46, 515, 30, ink, 4)
        for x, col in [(50, "DR grade"), (253, "Consensus"), (428, "Mild review")]:
            text(x, y - 35, col, 10, "#FFFFFF", True)
        for i, grade in enumerate(NAMES):
            z = y - 66 - 29 * i
            text(50, z, grade, 10)
            for x, k in [(253, "scores"), (428, "review")]:
                text(x, z, f"{v[k][i]:.2%}", 10, teal, top(v[k]) == i)
                box(x + 56, z + 1, 60, 5, rule, 2)
                if v[k][i] > 0.001:
                    box(x + 56, z + 1, 60 * v[k][i], 5, teal, 0)
        text(50, y - 211, "Top grades", 10, gray, True)
        for x, k in [(253, "scores"), (428, "review")]:
            text(x, y - 211, NAMES[top(v[k])], 10, ink, True)
        y -= 250
    body(
        y - 4,
        "RetinaAI V1.0   /   Consensus and Mild review. Scores are model outputs, not the probability of a clinical diagnosis. Unsubmitted eyes have no grades.",
        size=10,
    )
    page(5, "Result interpretation")
    y = 671
    for side, v in by_eye.items():
        y = section(y, side + " eye")
        y = (
            table(
                y,
                [
                    (
                        "Screening findings",
                        flags(v)
                        or "The models agree on the highest scoring grade. This does not confirm the result.",
                    ),
                    (
                        "Severity interpretation",
                        "Possible mild DR. Confidence is low. An ophthalmologist should review the original image."
                        if possible_mild(v)
                        else "Inconclusive. Review the original image."
                        if flags(v)
                        else NAMES[top(v["scores"])]
                        + " ranked highest. Severity has not been confirmed by a clinician.",
                    ),
                    ("Review status", "Professional review required"),
                ],
            )
            - 34
        )
    y = section(y, "How to read the scores")
    y = body(
        y - 7,
        "The report flags disagreement, a highest score below 60%, or a gap below 15 percentage points between the two highest scores. These are research checks, not clinically validated cutoffs.",
    )
    y = body(
        y - 13,
        "Both models can miss mild disease or flag an unaffected eye. A single photograph can miss changes outside the photographed area. An eye without an image is unassessed.",
    )
    body(y - 17, URGENT, color=ink)
    page(6, "Recommendations and referral")
    y = section(671, "Suggested next steps")
    y = table(
        y,
        [
            ("Recommended next action", action),
            ("Suggested specialist", specialist),
            ("Referral urgency", urgency),
            ("Reason", reason),
            (
                "Follow-up status",
                "Professional review required. No appointment was booked by RetinaAI.",
            ),
        ],
        33,
    )
    y = section(y - 34, "What informed this suggestion")
    rows = []
    for side, v in by_eye.items():
        result = (
            "Consensus: "
            + NAMES[top(v["scores"])]
            + ". Mild review: "
            + NAMES[top(v["review"])]
            + "."
        )
        if flags(v):
            result += (
                " Low confidence. " if possible_mild(v) else " Inconclusive. "
            ) + flags(v)
        rows.append((side + " eye", result))
    rows.extend(
        [
            ("Sudden vision changes", d.get("Sudden vision changes")),
            ("Other vision symptoms", d.get("Other vision symptoms")),
        ]
    )
    y = table(y, rows, 30)
    y = body(
        y - 22,
        "Sudden warning signs take priority. Otherwise, the suggestion considers the highest grade from either model across all submitted eyes, uncertainty and reported symptoms. Only an eye care professional can confirm a diagnosis.",
        size=10,
    )
    y = body(y - 12, URGENT, size=10, color=ink)
    for name, url in [
        (
            "National Eye Institute - Retinal detachment warning signs",
            "https://www.nei.nih.gov/eye-health-information/eye-conditions-and-diseases/retinal-detachment",
        ),
        (
            "American Diabetes Association - Eye care and referral guidance, section 12",
            "https://doi.org/10.2337/dc26-S012",
        ),
    ]:
        y -= 16
        text(44, y, name, 9, teal)
        c.linkURL(url, (41, y - 3, 44 + stringWidth(name, "Helvetica", 9), y + 10))
    page(7, "Clinician review and prescription")
    y = body(
        674,
        "Unsigned worksheet for a licensed clinician. No clinician prescription recorded at generation. This screening report is not a prescription.",
        size=11,
        color=ink,
    )
    field(41, 616, 513, 53, "findings", "Clinician-confirmed findings")
    field(41, 533, 513, 36, "diagnosis", "Clinician diagnosis")
    field(41, 468, 513, 51, "plan", "Treatment plan and doctor suggestions")
    field(41, 386, 247, 42, "medication", "Medication, if prescribed")
    field(304, 386, 250, 42, "dosage", "Dosage, frequency and duration")
    field(41, 311, 247, 27, "followup", "Follow-up date")
    field(304, 311, 250, 27, "review_date", "Review date")
    field(41, 252, 247, 27, "reviewer", "Reviewer")
    field(304, 252, 250, 27, "credentials", "Credentials and registration number")
    text(41, 186, "Clinician signature", 10, gray, True)
    box(41, 136, 255, 1, gray)
    body(
        113,
        "Report status at generation: pending clinician review. Typed entries are not verified signatures. Treatment requires a separate authorized prescription.",
        size=9,
    )
    c.save()
    return buf.getvalue()
