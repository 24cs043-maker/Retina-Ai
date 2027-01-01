"""Five fictional profiles with selected research examples. No patient store access."""

import base64
import hashlib
import json
from copy import deepcopy
from functools import lru_cache

import re
import requests
from PIL import ImageOps
from urllib3.exceptions import HTTPError

import private_inference as ai
import screening_pdf as pdf

APTOS_CREDIT = (
    "[APTOS 2019](https://www.kaggle.com/c/aptos2019-blindness-detection/rules) · "
    "Aravind Eye Hospital and Asia Pacific Tele-Ophthalmology Society · "
    "Academic use. The source photo stays on the server."
)
_APTOS_REPO = "Tejaswini628/aptos-fundus-images"
_APTOS_REV = "c9ec2efb9c9c1f1af47f53cf7f7eaa7dd9baefc7"
_APTOS_TREE = f"https://huggingface.co/api/datasets/{_APTOS_REPO}/tree/{_APTOS_REV}/data/train_images"


def filename(item):
    return item["name"] + (".png" if item.get("dataset") == "APTOS" else ".jpg")


def _aptos_source(item):
    """Resolve the pinned research input by checksum. Never return this URL to a visitor."""
    url = _APTOS_TREE
    for _ in range(4):
        with requests.get(
            url,
            stream=True,
            timeout=(5, 12),
            allow_redirects=False,
            headers={"Accept-Encoding": "identity"},
        ) as res:
            if res.status_code != 200:
                break
            data = res.raw.read(1_000_001)
            if len(data) > 1_000_000:
                break
            listing = json.loads(data)
            if not isinstance(listing, list):
                break
            for row in listing:
                if not isinstance(row, dict) or row.get("size") != item["size"]:
                    continue
                lfs = row.get("lfs")
                path = row.get("path")
                if (
                    isinstance(lfs, dict)
                    and lfs.get("oid") == item["sha"]
                    and isinstance(path, str)
                    and re.fullmatch(r"data/train_images/[a-f0-9]{12}\.png", path)
                ):
                    return f"https://huggingface.co/datasets/{_APTOS_REPO}/resolve/{_APTOS_REV}/{path}"
            url = res.links.get("next", {}).get("url", "")
            if url.partition("?")[0].replace("%2F", "/") != _APTOS_TREE:
                break
    raise ai.Unavailable("Research input unavailable.")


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
    if entry.get("dataset") == "APTOS":
        return APTOS_CREDIT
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
        v = dict(deepcopy(entry["reading"]), file=filename(entry))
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
            version="5.2.3",
        )
        r["priority"] = pdf.guidance(r)[0]
        rows.append(r)
    return rows


def verified(raw, entry):
    return len(raw) == entry["size"] and hashlib.sha256(raw).hexdigest() == entry["sha"]


@lru_cache(maxsize=5)
def photo_bytes(pid):
    # Only immutable research examples may enter this cache. No credential or visitor data.
    item = EXAMPLES[PROFILES[pid]["grade"]]
    photo_name = filename(item)
    for root in (ai.ROOT / "demo-photos", ai.CACHE / "demo-photos"):
        try:
            with (root / photo_name).open("rb") as stream:
                raw = stream.read(item["size"] + 1)
            if verified(raw, item):
                return raw
        except OSError:
            continue
    # Only source-controlled paths are used. Read exactly one bounded photo.
    headers = {"Accept-Encoding": "identity"}
    if item.get("dataset") == "APTOS":
        try:
            url = _aptos_source(item)
        except (
            requests.RequestException,
            OSError,
            HTTPError,
            ValueError,
            ai.Unavailable,
        ):
            raise ai.Unavailable("Research input unavailable.") from None
        status = 200
    elif item.get("dataset") == "DDR":
        url = DDR_ROOT + item["partition"] + "/" + photo_name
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
    if r.get("file") != filename(item):
        raise ai.Unavailable("The demo photograph has changed.")
    return photo(r["patient"])


def ensure_report(r):
    if "pdf" not in r:
        if not r.get("recorded") or not r.get("demo"):
            raise ValueError("Missing screening report")
        p = PROFILES[r["patient"]]
        if pdf.scores_only(r):
            data = pdf.report(r, {}, {}, p)
        else:
            im = ImageOps.contain(record_photo(r), (820, 820))
            data = pdf.report(r, im, ImageOps.autocontrast(im, cutoff=1), p)
        r["pdf"] = base64.b64encode(data).decode()
    return r


def save(state, row):
    # Demo work stays out of clinical backups, signed reviews and validation metrics.
    entries = state.setdefault("demo_runs52", [])
    entries[:] = [row] + [r for r in entries if r["id"] != row["id"]][:19]


def rows(state, scope="All"):
    if [(r["id"], r.get("version")) for r in state.get("demo_examples52", [])] != [
        (e["sha"][:12], "5.2.3") for e in EXAMPLES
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
