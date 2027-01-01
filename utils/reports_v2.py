"""Offline A4 clinical and patient copies with opaque local verification receipts."""

import io
import json
import base64
import secrets
import hashlib
import threading
import qrcode
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import ImageReader
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from config import PROJECT_DIR, DR_CLASSES
from utils.workflow import now, event, require, _database

LANG = {
    "English": (
        "",
        "Your retinal screening",
        "Right eye",
        "Left eye",
        "Image needs repeating",
        "AI estimate",
        "An eye doctor must check this result.",
        "This screening cannot confirm or exclude disease.",
        "Take this report to your eye doctor.",
        "Follow-up",
        "Needs review",
        "Reviewed",
        "Uncertain",
        "Not imaged",
    ),
    "ಕನ್ನಡ": (
        "Kannada",
        "ನಿಮ್ಮ ಕಣ್ಣಿನ ತಪಾಸಣೆ",
        "ಬಲ ಕಣ್ಣು",
        "ಎಡ ಕಣ್ಣು",
        "ಮತ್ತೆ ಚಿತ್ರ ತೆಗೆಯಬೇಕು",
        "ಕಂಪ್ಯೂಟರ್ ಅಂದಾಜು",
        "ಕಣ್ಣಿನ ವೈದ್ಯರು ಈ ಫಲಿತಾಂಶವನ್ನು ಪರಿಶೀಲಿಸಬೇಕು.",
        "ಈ ತಪಾಸಣೆಯಿಂದ ರೋಗ ಇದೆಯೇ ಎಂದು ಖಚಿತವಾಗಿ ಹೇಳಲಾಗುವುದಿಲ್ಲ.",
        "ಈ ವರದಿಯನ್ನು ಕಣ್ಣಿನ ವೈದ್ಯರಿಗೆ ತೋರಿಸಿ.",
        "ಮುಂದಿನ ಭೇಟಿ",
        "ಪರಿಶೀಲನೆ ಬಾಕಿ",
        "ಪರಿಶೀಲಿಸಲಾಗಿದೆ",
        "ಅನಿಶ್ಚಿತ",
        "ಚಿತ್ರ ತೆಗೆದಿಲ್ಲ",
    ),
    "हिन्दी": (
        "Devanagari",
        "आपकी आँखों की जाँच",
        "दायीं आँख",
        "बायीं आँख",
        "दोबारा तस्वीर लें",
        "कंप्यूटर का अनुमान",
        "आँखों के डॉक्टर को इस नतीजे की जाँच करनी चाहिए।",
        "इस जाँच से बीमारी की पुष्टि या उसका खंडन नहीं हो सकता।",
        "यह रिपोर्ट आँखों के डॉक्टर को दिखाएँ।",
        "अगली मुलाकात",
        "समीक्षा बाकी है",
        "समीक्षा हुई",
        "अनिश्चित",
        "तस्वीर नहीं ली गई",
    ),
    "తెలుగు": (
        "Telugu",
        "మీ కంటి పరీక్ష",
        "కుడి కన్ను",
        "ఎడమ కన్ను",
        "మళ్లీ ఫోటో తీయాలి",
        "కంప్యూటర్ అంచనా",
        "ఈ ఫలితాన్ని కంటి వైద్యుడు పరిశీలించాలి.",
        "ఈ పరీక్షతో వ్యాధి ఉందో లేదో ఖచ్చితంగా చెప్పలేము.",
        "ఈ నివేదికను కంటి వైద్యుడికి చూపించండి.",
        "తదుపరి సందర్శన",
        "సమీక్ష అవసరం",
        "సమీక్షించారు",
        "అనిశ్చితం",
        "ఫోటో తీయలేదు",
    ),
    "தமிழ்": (
        "Tamil",
        "உங்கள் கண் பரிசோதனை",
        "வலது கண்",
        "இடது கண்",
        "மீண்டும் படம் எடுக்கவும்",
        "கணினி மதிப்பீடு",
        "கண் மருத்துவர் இந்த முடிவைச் சரிபார்க்க வேண்டும்.",
        "இந்தப் பரிசோதனையால் நோய் உள்ளதா என உறுதியாகச் சொல்ல முடியாது.",
        "இந்த அறிக்கையைக் கண் மருத்துவரிடம் காட்டுங்கள்.",
        "அடுத்த வருகை",
        "மதிப்பாய்வு தேவை",
        "மதிப்பாய்வு முடிந்தது",
        "உறுதியற்றது",
        "படம் எடுக்கவில்லை",
    ),
}
REVIEW_LABELS = {
    "English": (
        "Clinician grade",
        "Grade not recorded",
        "Plan",
        "Clinician",
        "Active referral",
    ),
    "ಕನ್ನಡ": ("ವೈದ್ಯರ ಮೌಲ್ಯಮಾಪನ", "ದರ್ಜೆ ದಾಖಲಾಗಿಲ್ಲ", "ಮುಂದಿನ ಕ್ರಮ", "ವೈದ್ಯರು", "ಸಕ್ರಿಯ ರೆಫರಲ್"),
    "हिन्दी": ("चिकित्सक का आकलन", "ग्रेड दर्ज नहीं है", "योजना", "चिकित्सक", "सक्रिय रेफ़रल"),
    "తెలుగు": ("వైద్యుని అంచనా", "గ్రేడ్ నమోదు కాలేదు", "ప్రణాళిక", "వైద్యుడు", "క్రియాశీల రెఫరల్"),
    "தமிழ்": (
        "மருத்துவரின் மதிப்பீடு",
        "தரம் பதிவு செய்யப்படவில்லை",
        "திட்டம்",
        "மருத்துவர்",
        "செயலில் உள்ள பரிந்துரை",
    ),
}


def clinician_grades(review):
    if not review or review.get("approved") != 1:
        return {}
    grades = {}
    for field in (review.get("diagnosis") or "").split("|"):
        side, _, grade = field.strip().partition("=")
        if side.strip() in ("Right", "Left") and grade.strip() in (
            *DR_CLASSES,
            "Ungradable",
        ):
            grades[side.strip()] = grade.strip()
    return grades


LOCK = threading.RLock()
INK = "#12303b"
TEAL = "#006e72"
GRAY = "#48626b"


def make_pdf(patient, case, result, review, refs, language=None, code=None):
    with LOCK:
        return _render(patient, case, result, review, refs, language, code)


def _render(patient, case, result, review, refs, language, code):
    b = io.BytesIO()
    c = Canvas(b, pagesize=(595, 842), invariant=1)
    c.setTitle("RetinaAI V1.0 | Screening " + case["screening_id"])
    labels = LANG[language or "English"]
    for script in {v[0] for v in LANG.values()}:
        name = "NotoSans" + script
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(
                TTFont(
                    name, str(PROJECT_DIR / "assets/fonts" / (name + "-Regular.ttf"))
                )
            )
    native = "NotoSans" + labels[0]

    def text(x, y, s, size=10, color=INK, bold=False, font=None, w=505):
        s = " ".join(str(s or "—").split())
        f = font or ("Helvetica-Bold" if bold else "NotoSans")
        if not font:
            for script, a, z in (
                ("Kannada", 0xC80, 0xCFF),
                ("Telugu", 0xC00, 0xC7F),
                ("Tamil", 0xB80, 0xBFF),
                ("Devanagari", 0x900, 0x97F),
            ):
                if any(a <= ord(ch) <= z for ch in s):
                    f = "NotoSans" + script
                    break
        size = min(size, w / max(1, pdfmetrics.stringWidth(s, f, 1)))
        c.setFillColor(HexColor(color))
        c.setFont(f, size)
        c.drawString(x, y, s, shaping=f.startswith("Noto"))

    def line(y):
        c.setStrokeColor(HexColor("#d4e1df"))
        c.line(38, y, 557, y)

    def header(title):
        c.setFillColor(HexColor(TEAL))
        c.rect(0, 833, 595, 9, fill=1, stroke=0)
        text(38, 790, "RetinaAI V1.0", 17, TEAL, True)
        text(183, 793, "RESEARCH   /   RETINAL SCREENING", 9, GRAY, True)
        text(418, 793, case["screening_date"], 11, GRAY)
        text(38, 744, title, 22, INK, not language, native if language else None, w=440)
        text(38, 713, patient["full_name"], 14, w=265)
        text(
            319,
            713,
            patient["patient_id"] + "    /    " + case["screening_id"],
            10,
            GRAY,
            w=233,
        )
        line(696)
        line(82)
        text(
            38,
            60,
            "Research prototype   /   Clinical validity has not been established.",
            9,
            GRAY,
        )
        text(
            38,
            42,
            "Local verification   "
            + (code or "Preview")
            + "    /    Page "
            + str(c.getPageNumber()),
            8,
            TEAL,
        )
        if code:
            qr = (
                qrcode.make("RAI2-" + code, box_size=5, border=2)
                .get_image()
                .convert("RGB")
            )
            c.drawImage(ImageReader(qr), 495, 15, 60, 60)

    def photo(layer, x, y, w, h):
        c.setFillColor(HexColor("#071922"))
        c.roundRect(x, y, w, h, 6, fill=1, stroke=0)
        c.drawImage(
            ImageReader(io.BytesIO(base64.b64decode(layer))),
            x,
            y,
            w,
            h,
            preserveAspectRatio=True,
            anchor="c",
        )

    refs = sorted(
        (r for r in refs if r.get("referral_status") in ("Booked", "Pending")),
        key=lambda r: (not r.get("appointment_at"), r.get("appointment_at") or ""),
    )
    if language:
        header(labels[1])
        review = review if review and review.get("approved") == 1 else {}
        grades = clinician_grades(review)
        clinician, missing, plan, reviewer, referral = REVIEW_LABELS[language]
        for i, side in enumerate(("Right", "Left")):
            x = 38 + i * 266
            text(x, 656, labels[i + 2], 16, TEAL, font=native, w=244)
            eye = result["eyes"].get(side)
            if not eye:
                text(x, 550, labels[13], 14, GRAY, font=native, w=242)
                continue
            photo(eye["layers"]["Original"], x, 469, 249, 164)
            text(x, 445, clinician, 12, TEAL, font=native, w=242)
            if side in grades:
                text(x, 421, grades[side], 16, INK, True, w=242)
            else:
                text(
                    x,
                    421,
                    missing if review else labels[10],
                    12,
                    GRAY,
                    font=native,
                    w=242,
                )
            text(x, 394, labels[5], 11, GRAY, font=native, w=242)
            if eye["grade"]:
                text(
                    x,
                    372,
                    str(DR_CLASSES.index(eye["grade"])) + " / 4   ·   " + eye["grade"],
                    12,
                    w=242,
                )
                if eye["uncertain"]:
                    text(x, 352, labels[12], 11, "#9c431d", font=native, w=242)
            else:
                text(x, 372, labels[4], 11, "#9c431d", font=native, w=242)
        line(337)
        text(38, 313, labels[11 if review else 10], 13, TEAL, font=native, w=252)
        if review:
            text(304, 313, case["overall_status"], 12, TEAL, True, w=244)
        for i, key in enumerate((6, 7, 8)):
            text(38, 287 - i * 22, labels[key], 11, font=native)
        line(226)
        for y, title, value in (
            (205, reviewer, review.get("reviewer_name")),
            (180, plan, review.get("treatment_plan")),
            (149, labels[9], case.get("scheduled")),
        ):
            text(38, y, title, 11, TEAL, font=native, w=148)
            text(195, y, value, 11, w=360)
        if refs:
            text(38, 116, referral, 11, TEAL, font=native, w=148)
            text(
                195,
                116,
                " / ".join(
                    str(refs[0].get(k) or "—")
                    for k in (
                        "referral_status",
                        "referral_urgency",
                        "provider_clinic",
                        "appointment_at",
                    )
                ),
                11,
                w=360,
            )
            if len(refs) > 1:
                text(
                    195,
                    96,
                    f"+ {len(refs) - 1} more active. Ask the clinic for details.",
                    9,
                    GRAY,
                )
        c.showPage()
    else:
        header("Diabetic retinopathy screening")
        text(38, 672, "01   /   EXAMINATION", 10, TEAL, True)
        text(
            38,
            648,
            "Age or DOB   "
            + str(
                patient.get("date_of_birth")
                or (
                    patient["age_years"]
                    if patient.get("age_years") is not None
                    else "—"
                )
            )
            + "     ·     "
            + str(patient.get("gender") or "—")
            + "     ·     "
            + str(patient.get("diabetes_type") or "—"),
        )
        text(
            38,
            627,
            "Centre   "
            + str(case.get("screening_centre") or "—")
            + "     /     Operator   "
            + case["created_by"],
        )
        text(
            38,
            606,
            "Referring provider   " + str(case.get("referring_provider") or "—"),
        )
        line(591)
        text(38, 564, "02   /   MODEL OUTPUT", 10, TEAL, True)
        for i, side in enumerate(("Right", "Left")):
            y = 536 - 26 * i
            eye = result["eyes"].get(side)
            text(38, y, side, 11, bold=True)
            text(116, y, ("Not imaged" if not eye else eye["grade"] or "No grade"), 11)
            if eye:
                text(
                    282,
                    y,
                    "Retake"
                    if not eye["grade"]
                    else f"{eye['confidence']:.1%}   /   "
                    + ("Uncertain" if eye["uncertain"] else "Review required"),
                    11,
                )
        text(38, 479, result["action"], 10, w=516)
        text(
            38,
            459,
            "Model   " + result["model"] + "     /     " + result["status"],
            9,
            GRAY,
        )
        line(440)
        text(38, 414, "03   /   CLINICIAN REVIEW", 10, TEAL, True)
        text(38, 388, case["overall_status"], 14, INK, True)
        review = review or {}
        text(
            38,
            366,
            "Reviewer   "
            + "   ".join(
                str(review.get(k) or "—")
                for k in ("reviewer_name", "reviewer_credentials", "review_date")
            ),
        )
        text(38, 338, "Findings", 10, GRAY)
        if review.get("diagnosis"):
            text(120, 338, "Clinician   " + str(review["diagnosis"]), 9, TEAL, w=430)
        text(38, 319, review.get("confirmed_findings"), 11)
        text(38, 295, "Plan", 10, GRAY)
        text(38, 276, review.get("treatment_plan"), 11)
        line(257)
        text(38, 229, "04   /   REFERRAL AND FOLLOW-UP", 10, TEAL, True)
        text(
            38,
            203,
            "Follow-up   " + str(case.get("scheduled") or "Not scheduled"),
        )
        for i, ref in enumerate(refs[:3]):
            text(
                38,
                180 - 18 * i,
                "  /  ".join(
                    str(ref.get(k) or "—")
                    for k in (
                        "referral_urgency",
                        "referral_status",
                        "provider_name",
                        "provider_clinic",
                        "appointment_at",
                    )
                ),
            )
        if len(refs) > 3:
            text(
                38,
                126,
                f"+ {len(refs) - 3} more active. See the referral list.",
                9,
                GRAY,
            )
        if not refs:
            text(38, 180, "No active referral.")
        text(
            38,
            106,
            "AI scores can be wrong. A missing or rejected image cannot exclude retinal disease.",
            9,
            GRAY,
        )
        c.showPage()
        for side, e in result["eyes"].items():
            header(side + " eye   /   Image assessment")
            keys = [
                k
                for k in ("Original", "Enhanced", "Grad-CAM++", "Combined")
                if k in e["layers"]
            ]
            for i, k in enumerate(keys):
                x, y = 38 + 266 * (i % 2), 524 - 177 * (i // 2)
                photo(e["layers"][k], x, y, 249, 147)
                text(x, y - 15, k, 9, GRAY)
            q = e["quality"]
            text(
                38,
                304,
                f"Sharpness  {q['sharpness']}     ·     Brightness  {q['brightness']}     ·     Contrast  {q['contrast']}     ·     Glare  {q['glare']:.1%}",
            )
            if e["grade"]:
                text(
                    38,
                    276,
                    " / ".join(
                        f"{k}  {p:.1%}" for k, p in zip(DR_CLASSES, e["probabilities"])
                    ),
                    10,
                )
                text(
                    38,
                    251,
                    (
                        "Temperature scaled, T = %.3f" % e["temperature"]
                        if e["temperature"]
                        else "Uncalibrated"
                    )
                    + "    /    Normalized entropy %.3f" % e["entropy"],
                )
                text(
                    38,
                    214,
                    "RESEARCH OVERLAYS   /   Red lesions size-filtered"
                    if "detail" in e.get("study_models", {})
                    else "RESEARCH OVERLAYS",
                    10,
                    TEAL,
                    True,
                )
                text(
                    38,
                    190,
                    "U-Net "
                    + e.get("seg_version", "unavailable")
                    + "   /   "
                    + (
                        "Candidate masks only"
                        if e.get("named")
                        else "Lesion types unverified. No lesion diagnosis."
                    ),
                )
                if e.get("areas"):
                    text(
                        38,
                        167,
                        "   ".join(f"{k}  {v:.1%}" for k, v in e["areas"].items()),
                        9,
                    )
                    text(
                        38,
                        145,
                        "Pixel coverage at validation thresholds. No diagnosis. Small lesion detection is unreliable."
                        if e.get("cutoffs")
                        else "Fractions of the full image above mask threshold 0.5. Combined shows vessel and U-Net responses.",
                        9,
                        GRAY,
                    )
                text(
                    38,
                    116,
                    "Attention and candidate masks do not establish a lesion or anatomical finding.",
                    9,
                    GRAY,
                )
            else:
                text(38, 276, e["reason"], 11)
                text(38, 245, "Grading was withheld.", 11, TEAL)
            c.showPage()
            counts = e.get("patch_counts") or e.get("region_counts") or {}
            pair = e.get("mode_grades")
            layers = e["layers"]
            maps = [
                k
                for k in layers
                if any(
                    tag in k
                    for tag in (
                        "Region",
                        "Fusion",
                        "Pilot",
                        "Local patches",
                        "Red patches",
                        "Refined recheck",
                        "Patch Tiny review",
                        "Occlusion",
                        "Integrated gradients",
                        "Grad-CAM",
                        " · research",
                    )
                )
                and k not in keys
            ]
            maps.sort(
                key=lambda k: next(
                    i
                    for i, tag in enumerate(
                        (
                            "Local patches",
                            "Refined recheck",
                            "Patch Tiny review",
                            "Occlusion",
                            "Red patches",
                            "Region candidates",
                            "Region",
                            "Occlusion",
                            "Fusion red",
                            "Integrated",
                            "",
                        )
                    )
                    if tag in k
                )
            )
            if counts or pair or maps:
                header(side + " eye   /   Research evidence")
                text(
                    38,
                    668,
                    "UNCONFIRMED CANDIDATES   /   "
                    + (
                        "Refined"
                        if e.get("recheck_counts")
                        else "Patch"
                        if e.get("patch_counts")
                        else "Region"
                    ),
                    10,
                    TEAL,
                    True,
                )
                if counts:
                    for i, (label, values) in enumerate(counts.items()):
                        text(
                            38,
                            646 - 18 * i,
                            f"{label}   {values['total']} regions, including {values['tiny']} tiny"
                            + (
                                f"    /    Tiny review   {e['tiny_review'][label]['total']} regions"
                                if label in e.get("tiny_review", {})
                                else ""
                            ),
                            11,
                        )
                    text(
                        38,
                        607,
                        "Tiny regions cover 1–6 pixels on the 512 × 512 mask. Zero candidates cannot rule out disease.",
                        9,
                        GRAY,
                    )
                else:
                    text(
                        38, 638, "Candidate counts unavailable for this screening.", 11
                    )
                if pair:
                    text(
                        38,
                        583,
                        "Ensemble   "
                        + pair["local28"]
                        + "     /     Ensemble Mild review   "
                        + pair["early28"],
                        11,
                        TEAL,
                        True,
                    )
                    text(
                        38,
                        566,
                        (
                            "Modes disagree. "
                            if pair["local28"] != pair["early28"]
                            else ""
                        )
                        + "Both use shared models. The selected result is unchanged.",
                        9,
                        GRAY,
                    )
                line(552)
                for j, k in enumerate(maps[:6]):
                    x, y = 38 + 266 * (j % 2), 421 - 143 * (j // 2)
                    photo(layers[k], x, y, 249, 122)
                    text(x, y - 13, k, 9, GRAY, w=245)
                text(
                    38,
                    95,
                    "Selected maps only. False marks and misses are possible. Review the original image and all layers in the app.",
                    9,
                    GRAY,
                )
                c.showPage()
    c.save()
    return b.getvalue()


def issue(actor, patient, case, result, language=None):
    sid = case["screening_id"]
    # A browser tab may have been open since before review or scheduling.
    # Use one current snapshot and bind the receipt to the exact bytes issued.
    with _database() as db:
        db.execute("BEGIN IMMEDIATE")
        require(db, actor, "Clinician", "Operator", "Admin")
        record = db.execute(
            "SELECT * FROM screening_sessions WHERE screening_id=? AND patient_id=?",
            (sid, patient["patient_id"]),
        ).fetchone()
        raw = db.execute("SELECT data FROM exams WHERE id=?", (sid,)).fetchone()
        if not record or not raw:
            raise ValueError("Screening unavailable for this patient.")
        case = dict(record)
        patient = dict(
            db.execute(
                "SELECT * FROM patients WHERE patient_id=?", (case["patient_id"],)
            ).fetchone()
        )
        result = json.loads(raw[0])
        rev = db.execute(
            "SELECT * FROM clinician_reviews WHERE screening_id=? AND approved=1 ORDER BY created_at DESC LIMIT 1",
            (sid,),
        ).fetchone()
        refs = [
            dict(r)
            for r in db.execute(
                "SELECT * FROM referrals WHERE screening_id=? ORDER BY created_at DESC",
                (sid,),
            )
        ]
        case["scheduled"] = db.execute(
            "SELECT MIN(followup_date) FROM followups WHERE screening_id=? AND status='Pending'",
            (sid,),
        ).fetchone()[0]
        code = secrets.token_hex(10).upper()
        pdf = make_pdf(
            patient, case, result, dict(rev) if rev else None, refs, language, code
        )
        db.execute(
            "INSERT INTO receipts VALUES(?,?,?,?)",
            (hashlib.sha256(pdf).hexdigest(), code, sid, now()),
        )
        event(db, actor, "Issued " + (language or "clinical") + " PDF", sid)
    return pdf
