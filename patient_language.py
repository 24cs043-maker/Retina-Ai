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
    canvas.drawImage(
        ImageReader(im),
        x - 1,
        y - (im.height - baseline) / 4,
        w / 4,
        im.height / 4,
        mask=[255] * 6,
    )
