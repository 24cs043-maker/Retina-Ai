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

# Preserve the original workstation patient language set without importing its database.
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.utils import ImageReader


def script(ch):
    for start, name in [
        (0x900, "Devanagari"),
        (0xB80, "Tamil"),
        (0xC00, "Telugu"),
        (0xC80, "Kannada"),
    ]:
        if start <= ord(ch) < start + 128:
            return name
    return ""


@lru_cache(maxsize=32)
def font(name, px):
    path = (
        Path(__file__).resolve().parent
        / "assets"
        / "fonts"
        / ("NotoSans" + name + "-Regular.ttf")
    )
    return ImageFont.truetype(str(path), px)


def runs(value, size):
    for lang, chars in groupby(value, script):
        word = "".join(chars)
        face = font(lang, round(size * 4))
        yield word, face, face.getlength(word)


def width(value, size):
    return sum(w for _, _, w in runs(value, size)) / 4


def shaped(canvas, x, y, value, size, color):
    # Pillow wheels with libraqm use HarfBuzz. Rasterize only non-Latin lines at 288 dpi.
    if not ImageFont.core.HAVE_RAQM:
        raise ValueError(
            "Complex script rendering is unavailable on this host. Use a Pillow build with libraqm."
        )
    spans = list(runs(value, size))
    w = int(sum(item[2] for item in spans) + 10)
    baseline = int(size * 6)
    im = Image.new("RGB", (w, baseline + int(size * 4)), "white")
    draw = ImageDraw.Draw(im)
    dx = 4
    for word, face, advance in spans:
        draw.text((dx, baseline), word, font=face, anchor="ls", fill=color)
        dx += advance
    # Carry searchable Unicode alongside the shaped image for compatible PDF readers.
    actual = ("FEFF" + value.encode("utf-16-be").hex()).upper()
    canvas.addLiteral("/Span << /ActualText <" + actual + "> >> BDC")
    canvas.drawImage(
        ImageReader(im),
        x - 1,
        y - (im.height - baseline) / 4,
        w / 4,
        im.height / 4,
        mask=[255] * 6,
    )
    canvas.addLiteral("EMC")


# Plain-language equivalents of the existing review paths, with technical details retained.
NEXT_STEPS = {
    "English": (
        "Get immediate eye care. Do not wait for this result.",
        "Contact an eye specialist promptly.",
        "Contact your eye doctor promptly.",
        "Keep your follow-up with the treating eye doctor.",
        "Arrange an eye examination.",
    ),
    "ಕನ್ನಡ": (
        "ತಕ್ಷಣ ಕಣ್ಣಿನ ತುರ್ತು ಚಿಕಿತ್ಸೆ ಪಡೆಯಿರಿ. ಈ ಫಲಿತಾಂಶಕ್ಕಾಗಿ ಕಾಯಬೇಡಿ.",
        "ಶೀಘ್ರವಾಗಿ ಕಣ್ಣಿನ ತಜ್ಞರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "ಶೀಘ್ರವಾಗಿ ಕಣ್ಣಿನ ವೈದ್ಯರನ್ನು ಸಂಪರ್ಕಿಸಿ.",
        "ನಿಮ್ಮ ಕಣ್ಣಿನ ವೈದ್ಯರ ಸಲಹೆಯಂತೆ ಮುಂದಿನ ತಪಾಸಣೆಗೆ ಹೋಗಿ.",
        "ಕಣ್ಣಿನ ತಪಾಸಣೆಗೆ ಸಮಯ ನಿಗದಿಪಡಿಸಿ.",
    ),
    "हिन्दी": (
        "तुरंत आँखों की आपातकालीन देखभाल लें। इस परिणाम की प्रतीक्षा न करें।",
        "जल्द से जल्द नेत्र विशेषज्ञ से संपर्क करें।",
        "जल्द से जल्द आँखों के डॉक्टर से संपर्क करें।",
        "अपने डॉक्टर की सलाह के अनुसार अगली जाँच कराएँ।",
        "आँखों की जाँच का समय लें।",
    ),
    "తెలుగు": (
        "వెంటనే అత్యవసర కంటి వైద్యం పొందండి. ఈ ఫలితం కోసం వేచి ఉండకండి.",
        "త్వరగా కంటి నిపుణుడిని సంప్రదించండి.",
        "త్వరగా కంటి వైద్యుడిని సంప్రదించండి.",
        "మీ కంటి వైద్యుడి సూచన మేరకు తదుపరి పరీక్షకు వెళ్లండి.",
        "కంటి పరీక్షకు సమయం నిర్ణయించుకోండి.",
    ),
    "தமிழ்": (
        "உடனடியாக அவசர கண் சிகிச்சை பெறுங்கள். இந்த முடிவுக்காகக் காத்திருக்க வேண்டாம்.",
        "விரைவில் கண் நிபுணரைத் தொடர்பு கொள்ளுங்கள்.",
        "விரைவில் கண் மருத்துவரைத் தொடர்பு கொள்ளுங்கள்.",
        "உங்கள் மருத்துவர் கூறியபடி அடுத்த கண் பரிசோதனைக்குச் செல்லுங்கள்.",
        "கண் பரிசோதனைக்கு நேரம் பெறுங்கள்.",
    ),
}


def next_step(locale, priority):
    priorities = (
        "Immediate",
        "Prompt specialist review",
        "Prompt professional review",
        "Professional follow-up required",
        "Professional review required",
    )
    return NEXT_STEPS[locale][priorities.index(priority)]


# Patient-facing reading aid. Keep the English original for review.
COPY = {
    "possible_mild": (
        "Possible mild DR · Low confidence",
        "ಸೌಮ್ಯ DR ಸಾಧ್ಯತೆ · ಕಡಿಮೆ ವಿಶ್ವಾಸ",
        "हल्के DR की संभावना · कम भरोसा",
        "తేలికపాటి DR ఉండవచ్చు · తక్కువ నమ్మకం",
        "லேசான DR இருக்கலாம் · குறைந்த நம்பிக்கை",
    ),
    "date": (
        "Screening date",
        "ತಪಾಸಣೆ ದಿನಾಂಕ",
        "जाँच की तारीख",
        "పరీక్ష తేదీ",
        "பரிசோதனை தேதி",
    ),
    "patient": ("Patient ID", "ರೋಗಿಯ ಸಂಖ್ಯೆ", "रोगी की आईडी", "రోగి సంఖ్య", "நோயாளி எண்"),
    "specialist": (
        "Suggested specialist",
        "ಸೂಚಿಸಿದ ತಜ್ಞರು",
        "सुझाए गए विशेषज्ञ",
        "సూచించిన నిపుణులు",
        "பரிந்துரைத்த நிபுணர்",
    ),
    "priority": ("Priority", "ಮುಂದಿನ ಕ್ರಮ", "अगला कदम", "తదుపరి చర్య", "அடுத்த படி"),
    "eye": (
        "Which eye was photographed?",
        "ಯಾವ ಕಣ್ಣಿನ ಚಿತ್ರ ತೆಗೆದಿದ್ದಾರೆ?",
        "किस आँख की तस्वीर ली गई?",
        "ఏ కన్ను ఫోటో తీశారు?",
        "எந்தக் கண்ணைப் படம் எடுத்தீர்கள்?",
    ),
    "sudden": (
        "Sudden symptoms",
        "ಹಠಾತ್ ದೃಷ್ಟಿ ನಷ್ಟ, ಹೊಸ ಬೆಳಕಿನ ಹೊಳಪು, ಅನೇಕ ಹೊಸ ತೇಲುವ ಚುಕ್ಕೆಗಳು ಅಥವಾ ಪರದೆಯಂತಹ ನೆರಳು ಇದೆಯೇ?",
        "क्या अचानक दृष्टि गई है, नई चमक, कई नए तैरते धब्बे या पर्दे जैसी छाया दिखी है?",
        "అకస్మాత్తుగా చూపు పోవడం, కొత్త వెలుగులు, చాలా కొత్త తేలే మచ్చలు లేదా తెరలాంటి నీడ కనిపించిందా?",
        "திடீர் பார்வை இழப்பு, புதிய ஒளி மின்னல்கள், பல புதிய மிதக்கும் புள்ளிகள் அல்லது திரை போன்ற நிழல் உள்ளதா?",
    ),
    "other": (
        "Other symptoms",
        "ನಿರಂತರ ಮಸುಕಾದ ದೃಷ್ಟಿಯಂತಹ ಬೇರೆ ತೊಂದರೆ ಇದೆಯೇ?",
        "लगातार धुंधला दिखने जैसी कोई और समस्या है?",
        "నిరంతరం మసక చూపు వంటి ఇతర సమస్యలు ఉన్నాయా?",
        "தொடர்ந்து மங்கலான பார்வை போன்ற பிற பிரச்சினைகள் உள்ளனவா?",
    ),
    "prior": (
        "Previous treatment",
        "ಹಿಂದೆ ರೆಟಿನಾ ಚಿಕಿತ್ಸೆ ಪಡೆದಿದ್ದೀರಾ?",
        "पहले रेटिना का इलाज हुआ है?",
        "గతంలో రెటీనా చికిత్స జరిగిందా?",
        "முன்பு விழித்திரை சிகிச்சை பெற்றீர்களா?",
    ),
    "options": (
        "Yes / No / Unsure",
        "ಹೌದು / ಇಲ್ಲ / ಖಚಿತವಿಲ್ಲ",
        "हाँ / नहीं / पता नहीं",
        "అవును / కాదు / తెలియదు",
        "ஆம் / இல்லை / தெரியவில்லை",
    ),
    "sides": (
        "Right / Left / Both",
        "ಬಲ / ಎಡ / ಎರಡೂ",
        "दायाँ / बायाँ / दोनों",
        "కుడి / ఎడమ / రెండూ",
        "வலது / இடது / இரண்டும்",
    ),
    "upload": (
        "Use a retinal camera image",
        "ರೆಟಿನಾ ಕ್ಯಾಮೆರಾ ಚಿತ್ರ ಬಳಸಿ. ಸೆಲ್ಫಿ ಬೇಡ. ಕಣ್ಣಿನ ಬದಿ ಪರಿಶೀಲಿಸಿ.",
        "रेटिना कैमरे की फोटो लगाएँ। सेल्फी नहीं। आँख का पक्ष जाँचें।",
        "రెటీనా కెమెరా ఫోటో వాడండి. సెల్ఫీ వద్దు. కంటి వైపు తనిఖీ చేయండి.",
        "விழித்திரை கேமரா படம் தேவை. செல்ஃபி வேண்டாம். கண்ணின் பக்கத்தைச் சரிபார்க்கவும்.",
    ),
    "urgent": (
        "Urgent symptoms",
        "ಹಠಾತ್ ದೃಷ್ಟಿ ಬದಲಾವಣೆ, ಮಿಂಚು, ಅನೇಕ ಹೊಸ ತೇಲುವ ಚುಕ್ಕೆಗಳು ಅಥವಾ ಪರದೆಯಂತಹ ನೆರಳು ಇದ್ದರೆ ತಕ್ಷಣ ತುರ್ತು ಕಣ್ಣಿನ ಚಿಕಿತ್ಸೆ ಪಡೆಯಿರಿ. ಕಾಯಬೇಡಿ.",
        "अचानक दृष्टि बदले, चमक, कई नए तैरते धब्बे या पर्दे जैसी छाया दिखे तो तुरंत आपातकालीन नेत्र सेवा लें। प्रतीक्षा न करें।",
        "అకస్మాత్తుగా చూపు మారినా, మెరుపులు, చాలా కొత్త తేలే మచ్చలు లేదా తెరలాంటి నీడ కనిపించినా వెంటనే అత్యవసర కంటి వైద్యం పొందండి. వేచి ఉండకండి.",
        "திடீர் பார்வை மாற்றம், மின்னல், பல புதிய மிதக்கும் புள்ளிகள் அல்லது திரை போன்ற நிழல் இருந்தால் உடனே அவசர கண் சிகிச்சை பெறுங்கள். காத்திருக்க வேண்டாம்.",
    ),
    "doctor": ("Eye doctor", "ಕಣ್ಣಿನ ವೈದ್ಯರು", "नेत्र चिकित्सक", "కంటి వైద్యులు", "கண் மருத்துவர்"),
    "retina": (
        "Retina specialist",
        "ರೆಟಿನಾ ತಜ್ಞರು",
        "रेटिना विशेषज्ञ",
        "రెటీనా నిపుణులు",
        "விழித்திரை நிபுணர்",
    ),
    "emergency": (
        "Emergency eye service",
        "ತುರ್ತು ಕಣ್ಣಿನ ಚಿಕಿತ್ಸೆ",
        "आपातकालीन नेत्र सेवा",
        "అత్యవసర కంటి చికిత్స",
        "அவசர கண் சிகிச்சை",
    ),
}


def local(locale, key):
    return COPY[key][list(LANG).index(locale)]


def specialist(locale, priority):
    return local(
        locale,
        "emergency"
        if priority == "Immediate"
        else "retina"
        if priority == "Prompt specialist review"
        else "doctor",
    )


def grade(locale, index):
    values = [
        ("No DR", "Mild DR", "Moderate DR", "Severe DR", "Proliferative DR"),
        ("DR ಕಂಡಿಲ್ಲ", "ಸೌಮ್ಯ DR", "ಮಧ್ಯಮ DR", "ತೀವ್ರ DR", "ಪ್ರೊಲಿಫರೇಟಿವ್ DR"),
        ("DR नहीं दिखा", "हल्का DR", "मध्यम DR", "गंभीर DR", "प्रोलिफेरेटिव DR"),
        ("DR కనిపించలేదు", "తేలికపాటి DR", "మధ్యస్థ DR", "తీవ్ర DR", "ప్రొలిఫరేటివ్ DR"),
        ("DR தெரியவில்லை", "லேசான DR", "மிதமான DR", "கடுமையான DR", "பெருக்க நிலை DR"),
    ]
    return values[list(LANG).index(locale)][index]
