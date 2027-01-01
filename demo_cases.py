"""Five fictional profiles with selected public fundus photographs. No patient store access."""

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
DDR_ROOT = (
    "https://huggingface.co/datasets/ctmedtech/DDR-dataset/resolve/"
    "50541319cfcdc963e3edc8b15508bc822d6b3ab5/DR_grading/"
)
DDR_CREDIT = (
    "[OIA-DDR](https://github.com/nkicsl/DDR-dataset) · "
    "[T. Li et al., Information Sciences (2019)](https://doi.org/10.1016/j.ins.2019.06.011) · "
    "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · "
    "Noncommercial teaching use. Resized and enhanced views share the same license."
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


def credit(entry):
    return DDR_CREDIT if entry.get("dataset") == "DDR" else CREDIT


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
            dataset=entry.get("dataset", "IDRiD"),
            recorded=True,
            date="2027-01-01",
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
            version="5.2.1",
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
    # Only source-controlled paths are used. Read exactly one bounded public photo.
    headers = {"Accept-Encoding": "identity"}
    if item.get("dataset") == "DDR":
        url = DDR_ROOT + item["partition"] + "/" + filename
        status = 200
    else:
        # These IDRiD members are stored without compression. Reject a whole archive.
        url = ARCHIVE
        headers["Range"] = f"bytes={item['start']}-{item['stop']}"
        status = 206
    try:
        with requests.get(url, headers=headers, stream=True, timeout=(5, 18)) as r:
            if r.status_code == status:
                raw = r.raw.read(item["size"] + 1)
                if verified(raw, item):
                    return raw
    except (requests.RequestException, OSError, HTTPError):
        pass
    raise ai.Unavailable("The verified demonstration photo is unavailable.")


def photo(pid):
    return ai.decode(photo_bytes(pid))


def record_photo(r):
    item = EXAMPLES[PROFILES[r["patient"]]["grade"]]
    if r.get("file") != item["name"] + ".jpg":
        raise ai.Unavailable("The demo photograph has changed.")
    return photo(r["patient"])


def ensure_report(r):
    if "pdf" not in r:
        if not r.get("recorded") or not r.get("demo"):
            raise ValueError("Missing screening report")
        p = PROFILES[r["patient"]]
        im = ImageOps.contain(record_photo(r), (820, 820))
        data = pdf.report(r, im, ImageOps.autocontrast(im, cutoff=1), p)
        r["pdf"] = base64.b64encode(data).decode()
    return r


def save(state, row):
    # Demo work stays out of clinical backups, signed reviews and validation metrics.
    entries = state.setdefault("demo_runs52", [])
    entries[:] = [row] + [r for r in entries if r["id"] != row["id"]][:19]


def rows(state, scope="All"):
    if [r["id"] for r in state.get("demo_examples52", [])] != [
        e["sha"][:12] for e in EXAMPLES
    ]:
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
