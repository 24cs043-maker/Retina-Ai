"""Session-only screening navigation and non-destructive record import."""

from datetime import date
import hashlib
import ui_language as ui
from ui_language import st, tr
import cloud_records as records
import demo_cases as demos
import private_inference as ai

S = st.session_state
STEPS = (
    "Select patient",
    "Basic questions",
    "Retinal photographs",
    "Results and report",
)


def navigate(slug, **context):
    S.update(context)
    st.switch_page(S.routes32[slug])


def progress():
    stage = (
        4
        if S.get("current32")
        else 3
        if S.get("exam32")
        else 2
        if S.get("patient32")
        else 1
    )
    st.progress(stage / 4, text=f"Step {stage}/4 · {STEPS[stage - 1]}" if ui.locale() != "English" else f"Step {stage} of 4 · {STEPS[stage - 1]}")
    if stage > 1:
        st.caption(" · ".join("✓ " + s for s in STEPS[: stage - 1]))


def active():
    return S.get("exam32") or S.get("draft33")


def resume():
    saved = active()
    if not saved:
        return False
    demo = saved["pid"] in demos.PROFILES
    p = S.db["patients"].get(saved["pid"])
    if not demo and (not p or not p.get("consent")):
        return False
    name = demos.label(saved["pid"]) if demo else p["name"] + " · " + saved["pid"]
    completed = S.get("current32")
    if completed:
        step = "Report ready"
    elif saved["details"].get("Sudden vision changes") in ("Yes", "Unsure"):
        step = "Paused for urgent symptoms"
    elif S.get("exam32"):
        step = "Photographs"
    else:
        step = "Questions"
    st.text((tr(name) if demo else name) + " · " + tr(step))
    paused = step == "Paused for urgent symptoms"
    if paused:
        st.warning(
            "Screening paused. Follow the urgent guidance now. Do not wait for a prediction."
        )
    if st.button(
        "View latest result"
        if completed
        else "View urgent guidance"
        if paused
        else "Resume screening",
        type="primary",
        icon=":material/arrow_forward:",
        width="stretch",
    ):
        navigate("Predict")
    return True


def clear_files():
    for key in ("photos37", "sources37", "filekeys37", "checked37", "pair42"):
        S.pop(key, None)


def invalidate(visit, side):
    if S.get("exam32", {}).get("visit") != visit:
        return
    S.get("photos37", {}).pop(side, None)
    S.pop("checked37", None)
    S.pop("bound32", None)


def remove(visit, side):
    invalidate(visit, side)
    versions = S.setdefault("filekeys37", {})
    versions[side] = versions.get(side, 0) + 1


def photos(exam, sides):
    """One active visit per session. Uploaded bytes never enter a process-wide cache."""
    visit = exam["visit"]
    saved = S.setdefault("photos37", {})
    sources = S.setdefault("sources37", {})
    import casework

    source_choices = ["Upload image", "Camera"] + (
        ["Compare photos"] if casework.user() else []
    )
    problems = False
    if len(sides) == 2 and all(saved.get(i) for i in sides):
        if st.button("Swap left and right photos", icon=":material/swap_horiz:"):
            for d in (saved, sources):
                d["Left"], d["Right"] = d["Right"], d["Left"]
            for side in sides:
                S.pop(visit + side + "src", None)
                versions = S.setdefault("filekeys37", {})
                versions[side] = versions.get(side, 0) + 1
            S.pop("bound32", None)
            S["confirm_epoch42"] = S.get("confirm_epoch42", 0) + 1
            st.rerun()
    for side in sides:
        prefix = visit + side
        version = S.get("filekeys37", {}).get(side, 0)
        if prefix + "src" not in S and side in sources:
            S[prefix + "src"] = sources[side]
        source = st.radio(
            side + " eye source",
            source_choices,
            key=prefix + "src",
            horizontal=True,
            on_change=remove,
            args=(visit, side),
        )
        sources[side] = source
        slot = prefix + str(version)
        if source == "Camera":
            st.caption(
                "Use a fundus adapter. If the camera is blocked, allow camera access or select Upload image."
            )
            photo = st.camera_input(
                "Capture the " + side.lower() + " fundus photograph",
                key=slot + "cam",
                on_change=invalidate,
                args=(visit, side),
            )
        elif source == "Compare photos":
            photo = review_batch(slot, side, visit)
        else:
            photo = st.file_uploader(
                side + " eye · JPEG or PNG",
                type=["jpg", "jpeg", "png"],
                max_upload_size=12,
                key=slot + "file",
                on_change=invalidate,
                args=(visit, side),
            )
        if photo is not None:
            raw = photo.getvalue()
            digest = hashlib.sha256(raw).hexdigest()
            if saved.get(side, {}).get("digest") != digest:
                invalidate(visit, side)
                try:
                    image = ai.decode(raw)
                    q = ai.check_photo(image)
                except (ValueError, OSError) as exc:
                    record_rejection(str(exc), digest)
                    st.warning(side + " eye · " + str(exc))
                    st.info(
                        "Remove or replace this photograph. Nothing has been graded or saved."
                    )
                    problems = True
                    continue
                saved[side] = dict(
                    visit=visit,
                    source=source,
                    digest=digest,
                    pixels42=hashlib.sha256(image.tobytes()).hexdigest(),
                    raw=raw,
                    quality=q,
                    name=photo.name[:100]
                    if source != "Camera"
                    else side + "-camera.jpg",
                )
                del image
        item = saved.get(side)
        if item and item["visit"] == visit and item["source"] == source:
            st.text(tr(side + " eye") + " · " + item["name"] + " · " + tr("Technical checks passed"))
            st.button(
                "Remove " + side.lower() + " photo",
                key=slot + "remove",
                on_click=remove,
                args=(visit, side),
            )
    photos = {}
    inputs = {}
    for side in sides:
        item = saved.get(side)
        if not item or item["visit"] != visit or sources.get(side) != item["source"]:
            continue
        photos[side] = ai.decode(item["raw"])
        if "pixels42" not in item:
            item["pixels42"] = hashlib.sha256(photos[side].tobytes()).hexdigest()
        inputs[side] = (item["name"], item["digest"])
    if len(photos) == 2:
        pair = tuple(inputs[k][1] for k in sides)
        if S.get("pair42", (None,))[0] != pair:
            S.pair42 = (
                pair,
                pair[0] == pair[1] or ai.similar(photos["Right"], photos["Left"]),
            )
    if len(photos) == 2 and S.pair42[1]:
        record_rejection("Possible duplicate eye photograph", pair)
        st.warning(
            "These look like the same photograph supplied twice, including a possible copy or reflection. Check the labels and replace one photo."
        )
        return {}, {}
    if not problems and len(photos) != len(sides):
        missing = " and ".join(s.lower() for s in sides if s not in photos)
        st.caption(
            f"{len(photos)}/{len(sides)} · " + tr("Add a retinal photograph") + " · " + " / ".join(tr(side) for side in sides if side not in photos) if ui.locale() != "English" else f"{len(photos)} of {len(sides)} ready · Add the {missing} eye photograph to continue."
        )
    return photos, inputs


def missing(eye, day, sudden, symptoms, prior):
    prompts = [
        (eye, "which eye was photographed"),
        (day, "screening date"),
        (sudden, "sudden changes"),
        (symptoms, "other vision problems"),
        (prior, "previous treatment"),
    ]
    return ", ".join(label for value, label in prompts if not value)


def open_report(r):
    navigate("History", open37=r["id"])


def merge(existing, incoming, *, undo=False):
    """Produce a separate candidate. Reject any conflict without modifying either input."""
    people = dict(existing["patients"])
    rows = {r["id"]: r for r in existing["rows"]}
    reviews = list(existing.get("reviews", []))
    count = len(people) + len(rows) + len(reviews)
    for pid, p in incoming["patients"].items():
        if pid in people and people[pid] != p:
            raise ValueError(
                "A patient with this ID has different details or permissions. Open the backup in a separate workspace."
            )
        if (
            not undo
            and pid not in people
            and records.duplicate(
                existing["patients"], p["name"], p["phone"], p["email"]
            )
        ):
            raise ValueError(
                "A name or contact matches another patient. Review the backup separately to avoid duplicate records."
            )
        people[pid] = p
    for r in incoming["rows"]:
        if r["id"] in rows and r != rows[r["id"]]:
            raise ValueError(
                "The same report ID has different content. No record was replaced."
            )
        rows[r["id"]] = r
    for entry in incoming.get("reviews", []):
        if entry not in reviews:
            reviews.append(entry)
    if count == len(people) + len(rows) + len(reviews):
        raise ValueError("These records are already in the workspace.")
    for r in rows.values():
        check_dates(people.get(r["patient"], {}), r)
    reviews.sort(key=lambda e: e.get("at", ""))
    combined = dict(
        patients=people,
        rows=sorted(
            rows.values(), key=lambda r: (r["date"], r.get("created", "")), reverse=True
        ),
        reviews=reviews,
        events=sorted(
            list(existing.get("events", []))
            + [
                e
                for e in incoming.get("events", [])
                if e not in existing.get("events", [])
            ],
            key=lambda e: e.get("at", ""),
        )[-500:],
    )
    if (
        len(people) > 200
        or len(rows) > 40
        or len(reviews) > 500
        or len(records.as_text(combined)) > 31 * 1024**2
    ):
        raise ValueError(
            "This would exceed the workspace limit. Open the backup in a separate session."
        )
    return combined


def restore_patient(db, trash):
    pid, person, visits, notes = trash
    if pid in db["patients"] or any(
        r["id"] == v["id"] for r in db["rows"] for v in visits
    ):
        raise ValueError("That record already exists.")
    if person.get("dob") and date.fromisoformat(person["dob"]) > date.today():
        raise ValueError("Invalid date of birth.")
    return merge(
        db, dict(patients={pid: person}, rows=visits, reviews=notes), undo=True
    )


def check_dates(person, r):
    if person.get("dob", "") > r["date"]:
        raise ValueError(
            "This screening predates the current birth date. Correct the patient record before restoring."
        )
    for k in ("Last eye exam", "HbA1c date"):
        day = r.get("details", {}).get(k)
        if day and not person.get("dob", "") <= day <= r["date"]:
            raise ValueError("An examination date conflicts with the patient record.")


def record_rejection(reason, token):
    key = hashlib.sha256(str((reason, token)).encode()).hexdigest()
    stats = S.setdefault("rejections42", {})
    if len(stats) < 500:
        stats[key] = reason


def exact(rows, term):
    import re

    q = term.strip().casefold()
    if q.upper() in demos.PROFILES or re.fullmatch(r"p[0-9a-f]{10}", q):
        return [r for r in rows if r["patient"].casefold() == q], ""
    if re.fullmatch(r"(scr-)?[0-9a-f]{12}", q):
        return [r for r in rows if r["id"].casefold() == q.removeprefix("scr-")], ""
    return rows, term


def restore_screening(db, r, notes):
    if r["patient"] not in db["patients"]:
        raise ValueError("Restore the patient first.")
    check_dates(db["patients"][r["patient"]], r)
    if any(i["id"] == r["id"] for i in db["rows"]):
        raise ValueError("This report is already present.")
    return merge(db, dict(patients={}, rows=[r], reviews=notes), undo=True)


def review_batch(slot, side, visit):
    st.caption(
        "One eye and one patient only. Check up to five candidate photographs. Choose one to grade and keep the originals separately."
    )
    group = st.file_uploader(
        side + " eye · quality check",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        max_upload_size=12,
        key=slot + "batch",
        on_change=invalidate,
        args=(visit, side),
    )
    if not group:
        return
    if len(group) > 5 or sum(f.size for f in group) > 24 * 1024**2:
        st.warning("Limit the set to five images and 24 MB combined.")
        return
    options = []
    key = hashlib.sha256()
    for pos, file in enumerate(group):
        raw = file.getvalue()
        digest = hashlib.sha256(raw).hexdigest()
        key.update(digest.encode())
        try:
            q = ai.check_photo(ai.decode(raw))
        except (ValueError, OSError) as exc:
            record_rejection(str(exc), digest)
            st.text(f"{pos + 1}. {file.name} · {exc}")
        else:
            options.append(pos)
            st.text(
                f"{pos + 1}. {file.name} · {q['width']} × {q['height']} · Technical check passed"
            )
    if options:
        chosen = st.selectbox(
            "Select one " + side.lower() + " eye image",
            options,
            index=None,
            key=slot + key.hexdigest(),
            format_func=lambda i: f"{i + 1}. {group[i].name}",
            on_change=invalidate,
            args=(visit, side),
        )
        if chosen is not None:
            return group[chosen]
