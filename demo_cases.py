"""Five fictional profiles with public IDRiD training examples. No patient store access."""

import base64
import hashlib
import json
from copy import deepcopy
from functools import lru_cache

import requests
from PIL import ImageOps
from urllib3.exceptions import HTTPError

import private_inference as ai
import screening_pdf as pdf

ARCHIVE = (
    "https://huggingface.co/datasets/MahsaTorki/IDRiD_Dataset/resolve/"
    "7c955d60f474265ecd3730df309826089c4444f2/B.Disease_Grading.zip"
)
CREDIT = (
    "IDRiD · P. Porwal, S. Pachade and M. Kokare · "
    "[source](https://doi.org/10.21227/H25W98) · "
    "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)"
)
EXAMPLES = json.loads((ai.ROOT / "demo_readings.json").read_text())
PROFILES = {}
for index, (name, age, side) in enumerate(
    [
        ("Asha", 42, "Right"),
        ("Kiran", 49, "Right"),
        ("Meera", 55, "Right"),
        ("Ravi", 61, "Right"),
        ("Tara", 64, "Left"),
    ]
):
    # Names, side, dates, ages and questionnaire answers are demonstration details.
    pid = f"DEMO-{index}" if index else "DEMO"
    PROFILES[pid] = dict(
        name=name,
        age=str(age),
        gender="Not specified",
        diabetes="Type 2",
        phone="",
        email="",
        grade=index,
        side=side,
    )


def label(pid):
    p = PROFILES[pid]
    i = p["grade"]
    return f"Demo · {p['name']} · {i} · {ai.NAMES[i]}"


def reference(r):
    if r.get("demo") and "reference_grade" in r:
        i = r["reference_grade"]
        return f"{i} · {ai.NAMES[i]}"
    return ""


def examples():
    """Session-owned copies of real ONNX readings. The report is rendered on demand."""
    rows = []
    for key, p in PROFILES.items():
        i = p["grade"]
        entry = EXAMPLES[i]
        v = dict(deepcopy(entry["reading"]), file=entry["name"] + ".jpg")
        r = dict(
            id=entry["sha"][:12],
            patient=key,
            alias=p["name"],
            demo=True,
            reference_grade=i,
            recorded=True,
            date="2026-12-31",
            file=v["file"],
            eye=p["side"],
            eyes={p["side"]: v},
            details={
                "Sudden vision changes": "No",
                "Other vision symptoms": "No",
                "Prior retinal treatment": "Unsure",
            },
            scores=v["scores"],
            review=v["review"],
            fundus=v["fundus"],
            version="5.2",
        )
        r["priority"] = pdf.guidance(r)[0]
        rows.append(r)
    return rows


def verified(raw, entry):
    return len(raw) == entry["size"] and hashlib.sha256(raw).hexdigest() == entry["sha"]


@lru_cache(maxsize=5)
def photo_bytes(pid):
    # Only immutable public examples may enter this cache. No credential or visitor data.
    item = EXAMPLES[PROFILES[pid]["grade"]]
    filename = item["name"] + ".jpg"
    for root in (ai.ROOT / "demo-photos", ai.CACHE / "demo-photos"):
        try:
            with (root / filename).open("rb") as stream:
                raw = stream.read(item["size"] + 1)
            if verified(raw, item):
                return raw
        except OSError:
            continue
    # ZIP_STORED members at a fixed revision. A proxy ignoring Range must never
    # trigger a 200 MB download or substitute a different teaching photograph.
    headers = {
        "Range": f"bytes={item['start']}-{item['stop']}",
        "Accept-Encoding": "identity",
    }
    try:
        with requests.get(ARCHIVE, headers=headers, stream=True, timeout=(4, 12)) as r:
            if r.status_code == 206:
                raw = r.raw.read(item["size"] + 1)
                if verified(raw, item):
                    return raw
    except (requests.RequestException, OSError, HTTPError):
        pass
    raise ai.Unavailable("The verified IDRiD demonstration photo is unavailable.")


def photo(pid):
    return ai.decode(photo_bytes(pid))


def ensure_report(r):
    if "pdf" not in r:
        if not r.get("recorded") or not r.get("demo"):
            raise ValueError("Missing screening report")
        p = PROFILES[r["patient"]]
        im = ImageOps.contain(photo(r["patient"]), (820, 820))
        data = pdf.report(r, im, ImageOps.autocontrast(im, cutoff=1), p)
        r["pdf"] = base64.b64encode(data).decode()
    return r


def save(state, row):
    # Demo work stays out of clinical backups, signed reviews and validation metrics.
    entries = state.setdefault("demo_runs52", [])
    entries[:] = [row] + [r for r in entries if r["id"] != row["id"]][:19]


def rows(state, scope="All"):
    if "demo_examples52" not in state:
        state["demo_examples52"] = examples()
    own = state["db"]["rows"]
    demo = state.get("demo_runs52", []) + state["demo_examples52"]
    if scope == "Demo only":
        return demo
    if scope == "My records":
        return own
    return list(own) + demo


def people(state, scope="All"):
    own = state["db"]["patients"]
    if scope == "Demo only":
        return PROFILES
    return own if scope == "My records" else {**own, **PROFILES}
