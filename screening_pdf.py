"""Seven-page research summary. Clinician fields are empty, editable PDF fields."""

from datetime import date
from io import BytesIO
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas
from private_inference import NAMES

URGENT = "Sudden loss of vision, new flashes, many new floaters or a curtain-like shadow require immediate assessment by an eye doctor or emergency department. Do not wait for an AI result."


def views(r):
    return r.get("eyes") or {r["eye"]: r}


def top(v):
    return v.index(max(v))


def flags(result):
    reasons = []
    if top(result["scores"]) != top(result["review"]):
        reasons.append("The two models disagree on the top grade.")
    for key, label in [("scores", "Consensus"), ("review", "Mild review")]:
        first, second = sorted(result[key], reverse=True)[:2]
        if first < 0.60 or first - second < 0.15:
            reasons.append(label + " has a low top score or a narrow lead.")
    return " ".join(reasons)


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
    if uncertain:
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
    return p.get("age") or "Not recorded"


def clean(val):
    return " ".join(str(val if val is not None else "").split()) or "Not recorded"


def wrap(val, width, size, font="Helvetica"):
    lines = []
    for word in clean(val).split():
        if lines and stringWidth(lines[-1] + " " + word, font, size) <= width:
            lines[-1] += " " + word
            continue
        lines.append("")
        for ch in word:
            if stringWidth(lines[-1] + ch, font, size) > width:
                lines.append("")
            lines[-1] += ch
    return lines


def report(r, original, enhanced, patient=None):
    """Keep IDs, answers, pixels and per-eye scores from the same submitted examination."""
    p = patient or {}
    d = r.get("details", {})
    by_eye = views(r)
    urgency, specialist, action, reason = guidance(r)
    number = "SCR-" + r["id"].upper()
    label = "DEMO  /  FICTIONAL RECORD" if r["demo"] else "RESEARCH  /  REVIEW PENDING"
    buf = BytesIO()
    c = Canvas(buf, pagesize=A4, pageCompression=1)
    c.setTitle("RetinaAI Screening Report - " + number)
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
        text(40, 805, "RetinaAI", 19, "#FFFFFF", True)
        text(142, 807, "DIABETIC RETINOPATHY SCREENING", 9, "#CCE5E7", True)
        text(512, 806, f"0{n} / 07", 10, "#FFFFFF", True)
        text(41, 750, label, 9, teal, True)
        text(391, 750, number, 10, gray, True)
        text(40, 707, title, 24, ink, True)
        box(40, 57, 515, 1, teal)
        text(40, 37, "RetinaAI   /   " + number + "     ·     " + r["date"], 9, gray)
        text(485, 37, f"Page {n} of 7", 9, gray, True)

    def table(y, rows, minheight=29):
        for size in (10, 9, 8, 7):
            layout = [(name, wrap(value, 330, size)) for name, value in rows]
            ht = [
                max(minheight - 2 * (10 - size), 12 + len(lines) * (size + 3))
                for _, lines in layout
            ]
            if sum(ht) < y - 73:
                break
        if sum(ht) > y - 63:
            raise ValueError(
                "Examination notes exceed the report page. Please shorten them."
            )
        for (name, lines), height in zip(layout, ht):
            box(40, y - height, 165, height, "#EFF6F6")
            box(40, y - height, 515, 0.6, rule)
            text(49, y - size - 6, name, min(size, 9.5), gray, True)
            for i, line in enumerate(lines):
                text(215, y - size - 6 - i * (size + 3), line, size)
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
            "Inconclusive - review required"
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
    page(2, "Patient and examination details")
    table(
        677,
        [
            ("Medical history", p.get("medical")),
            ("Eye history", p.get("eyes")),
            ("Diabetes type", p.get("diabetes")),
            ("Diabetes duration", p.get("duration")),
            ("Diabetes history", d.get("Diabetes history")),
            ("Sudden vision changes", d.get("Sudden vision changes")),
            ("Other vision symptoms", d.get("Other vision symptoms")),
            ("Prior retinal treatment", d.get("Prior retinal treatment")),
            ("Examination date", r["date"]),
            ("Eye examined", r["eye"]),
            ("Examination notes", d.get("Examination notes")),
            (
                "Image quality",
                "Basic colour, contrast and fundus checks passed. Clinical gradability is unconfirmed.",
            ),
            (
                "Processing permission",
                "Public demo image" if r["demo"] else "Confirmed for this submission",
            ),
        ],
        30,
    )
    page(3, "Retinal image analysis")
    y = 671
    if not isinstance(original, dict):
        original = {r["eye"]: original}
        enhanced = {r["eye"]: enhanced}
    for side, v in by_eye.items():
        text(42, y, side + " eye", 14, teal, True)
        for x, img, caption in [
            (40, original[side], "Original photograph"),
            (305, enhanced[side], "Enhanced preview"),
        ]:
            box(x, y - 222, 250, 205, ink, 7)
            c.drawImage(
                ImageReader(img),
                x + 2,
                y - 220,
                246,
                201,
                preserveAspectRatio=True,
                anchor="c",
            )
            text(x, y - 239, caption, 10, gray, True)
        y -= 269
    if len(by_eye) == 1:
        other = "Left" if r["eye"] == "Right" else "Right"
        table(
            y,
            [
                (other + " eye", "Not assessed. No image was submitted for this eye."),
                ("Image quality", "Basic technical checks passed"),
                (
                    "Technical observations",
                    "The enhanced preview adjusts contrast for display. Grading uses the original photograph.",
                ),
                (
                    "Limitations",
                    "No validated anatomical findings or lesion counts are available.",
                ),
            ],
        )
    else:
        body(
            116,
            "Both eyes passed the technical checks. Contrast enhancement is for display only. No anatomical findings have been confirmed.",
            size=10,
        )
    page(4, "Detailed AI assessment")
    y = 673
    for side, v in by_eye.items():
        text(41, y, side + " eye", 14, teal, True)
        text(167, y, ("Inconclusive" if flags(v) else "Review pending"), 10, gray)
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
        "Model version 3.1 portable   /   RetinaAI web 3.2.2. Scores are model outputs, not the probability of a clinical diagnosis. Unsubmitted eyes have no grades.",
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
                        "Inconclusive. Review the original image."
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
            result += " Inconclusive. " + flags(v)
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
