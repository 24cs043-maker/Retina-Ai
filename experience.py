"""V4.2 public and private workspace components. Only demo artwork is globally cached."""

from datetime import date
from collections import Counter
import base64, io, secrets
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter
import pandas as pd
import streamlit as st
import cloud_records as records
import casework
import patient_language as language
from screening_pdf import views, flags, top
from private_inference import NAMES

S = st.session_state


def locale():
    return S.get("locale33", "English")


def hint(*keys):
    if locale() != "English":
        st.caption(" · ".join(language.local(locale(), k) for k in keys))


@st.cache_data(show_spinner=False)
def backdrop():
    path = Path(__file__).parent / "docs" / "retina.png"
    im = Image.open(path).convert("RGB")
    im.thumbnail((960, 580))
    b = io.BytesIO()
    im.save(b, "WEBP", quality=78)
    return base64.b64encode(b.getvalue()).decode()


def background():
    st.html(
        "<style>.stApp{--retina:url(data:image/webp;base64," + backdrop() + ")}</style>"
    )


@st.cache_data(show_spinner=False)
def examples():
    from skimage import data

    im = Image.fromarray(data.retina()).resize((220, 220))
    return [
        im,
        im.filter(ImageFilter.GaussianBlur(6)),
        im.crop((4, 50, 146, 192)).resize((220, 220)),
    ]


def photo_help():
    with st.expander("What does a suitable photo look like?"):
        for col, pic, caption in zip(
            st.columns(3),
            examples(),
            ["Use · centred fundus", "Retake · out of focus", "Retake · field cut off"],
        ):
            col.image(pic, caption=caption, width="stretch")
        st.write(
            "Use separate colour retinal camera images. Ordinary selfies, screenshots and printed reports are unsuitable. A phone requires a fundus adapter."
        )
        st.caption(
            "JPEG or PNG · 12 MB and 24 MP maximum · 512 px per side for grading · 768 px for spot review. Examples use the public demo photo."
        )
        st.caption(
            "Remove names and IDs from the photograph and filename before upload. Check for text burned into the image. The app cannot certify anonymization or identify the eye."
        )
        hint("upload")


def workspace_bar():
    staff = casework.user()
    persistent = bool(staff and casework.settings().get("database"))
    n = len(S.db["rows"])
    size = len(records.as_text(S.db)) / 1024**2
    if not persistent:
        st.caption(
            f"{n}/40 personal visits · {5 + len(S.get('demo_runs52', []))} demo visits"
        )
    if n >= 36 or size >= 26:
        st.warning(
            f"Storage · {n}/40 visits and {size:.1f}/30 MiB. Export an encrypted backup before continuing."
        )
    if not staff:
        with st.popover("Session options", icon=":material/tune:"):
            st.caption(
                "Backups contain saved records and reports. Include a questionnaire separately if needed. Original photos are excluded."
            )
            if st.button("Backup & restore", key="goto_backup42"):
                import visit_flow

                visit_flow.navigate("Patients", tab37="Backup & restore")
            if st.button("End session…"):
                S.ending42 = True
    if S.get("ending42"):
        st.warning(
            "Ending this session clears local drafts, photos, records and the recycle bin. Save your backup first."
        )
        a, b = st.columns(2)
        if a.button("Keep working"):
            S.pop("ending42", None)
            st.rerun()
        if b.button("Clear and end session"):
            S.clear()
            st.rerun()
        st.stop()


def activity(db, pid):
    ids = {r["id"] for r in db["rows"] if r["patient"] == pid} | {pid}
    events = [e for e in db.get("events", []) if e.get("record") in ids]
    if events:
        with st.expander("Patient timeline"):
            st.dataframe(events[::-1], hide_index=True, width="stretch")


def report_name(r):
    return f"RetinaAI_{r['patient'] or 'research'}_{r['date']}_SCR-{r['id'].upper()}"


def protected(data, password):
    from pypdf import PdfWriter

    writer = PdfWriter(clone_from=io.BytesIO(data))
    writer.encrypt(
        password, owner_password=secrets.token_urlsafe(32), algorithm="AES-256"
    )
    out = io.BytesIO()
    writer.write(out)
    return out.getvalue()


def report_tools(r):
    key = r["id"]
    filename = report_name(r)
    with st.expander("Preview, print or protect your report"):
        st.caption(
            "The original PDF and scores are unencrypted. Store them privately. Open the PDF in a viewer to print or complete the clinician worksheet. Edits stay in that copy."
        )
        if st.button("Preview report", key="preview" + key):
            S.preview42 = key
        if S.get("preview42") == key:
            try:
                st.pdf(
                    base64.b64decode(r["pdf"]),
                    height=610,
                    key="viewer" + key,
                    alt="Screening report preview",
                )
            except Exception:
                st.info(
                    "Preview unavailable. Open the downloaded report in a PDF viewer."
                )
            if st.button("Close preview", key="close" + key):
                S.pop("preview42", None)
                st.rerun()
        with st.form("protect" + key):
            pw = st.text_input(
                "PDF passphrase (12+ characters)", type="password", max_chars=128
            )
            confirm = st.text_input(
                "Confirm PDF passphrase", type="password", max_chars=128
            )
            requested = st.form_submit_button("Protect PDF")
        if requested:
            if pw != confirm or len(pw) < 12:
                st.warning("Use the same passphrase of at least 12 characters twice.")
            else:
                try:
                    blob = protected(base64.b64decode(r["pdf"]), pw)
                except Exception:
                    st.warning(
                        "Could not protect this report. No unprotected copy was substituted."
                    )
                else:
                    st.download_button(
                        "Download protected PDF",
                        blob,
                        filename + "-protected.pdf",
                        "application/pdf",
                        on_click="ignore",
                    )
    if r.get("patient"):
        import demo_cases as demos

        prior = sorted(
            (
                x
                for x in demos.rows(S)
                if x["patient"] == r["patient"]
                and (x["date"], x.get("created", ""))
                < (r["date"], r.get("created", ""))
            ),
            key=lambda x: (x["date"], x.get("created", "")),
            reverse=True,
        )
        pairs = []
        for eye, v in views(r).items():
            prev = next((row for row in prior if eye in views(row)), None)
            if prev:

                def value(i):
                    return "Inconclusive" if flags(i) else NAMES[top(i["scores"])]

                pairs.append(
                    {
                        "Eye": eye,
                        "Earlier date": prev["date"],
                        "Earlier estimate": value(views(prev)[eye]),
                        "This estimate": value(v),
                    }
                )
        if pairs:
            with st.expander("Compare with previous screening"):
                st.dataframe(pairs, hide_index=True)
                st.caption(
                    "The same eye is compared across visits. Changes in quality or camera position can change the estimate."
                )
    with st.expander("Give feedback"):
        reason = st.selectbox(
            "What needs attention?",
            ["Unclear result", "Image issue", "Download issue", "Other"],
            key="reason" + key,
        )
        st.caption(
            "This feedback stays in this session. Never put photographs or patient details in public issues."
        )
        if st.button("Record feedback", key="feedback" + key):
            S.setdefault("feedback42", {})[key] = reason
            st.success("Feedback recorded in session analytics.")


def reminder_summary():
    if not casework.user():
        return
    latest = casework.latest_reviews(S.db, casework.settings())
    today = str(date.today())
    items = []
    for r in S.db["rows"]:
        item = latest.get(r["id"], {})
        due = item.get("due", "")
        state = item.get("decision", "Awaiting review")
        when = (
            ("Overdue" if due < today else "Today" if due == today else "Upcoming")
            if due and state != "Follow-up complete"
            else ""
        )
        items.append(
            {
                "Patient": r["patient"],
                "Report": r["id"],
                "Status": state,
                "Reminder": when,
                "Due": due,
            }
        )
    if items:
        st.subheader("Reviews and follow-up")
        a, b, c = st.columns(3)
        a.metric("Awaiting review", len(items) - len(latest))
        b.metric("Overdue", sum(i["Reminder"] == "Overdue" for i in items))
        c.metric("Completed", sum(i["Status"] == "Follow-up complete" for i in items))
        with st.expander("Follow-up list"):
            st.dataframe(
                sorted(items, key=lambda x: x["Due"] or "9999"),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Open History to review a case or download a calendar reminder. No messages are sent."
            )


def trends(rows):
    if rows:
        st.subheader("Screening activity")
        unit = st.selectbox("Group visits by", ["Day", "Week", "Month"])
        counts = Counter()
        for r in rows:
            d = date.fromisoformat(r["date"])
            label = (
                d.isoformat()
                if unit == "Day"
                else d.strftime("%G-W%V")
                if unit == "Week"
                else d.strftime("%Y-%m")
            )
            counts[
                (
                    label,
                    "Demo"
                    if r.get("demo")
                    else "Retakes"
                    if r.get("retake_of")
                    else "Other visits",
                )
            ] += 1
        df = pd.DataFrame(
            [(x, y, z) for (x, y), z in counts.items()],
            columns=["Period", "Kind", "Visits"],
        )
        st.bar_chart(df, x="Period", y="Visits", color="Kind")
    for title, key in [
        ("Rejected uploads", "rejections42"),
        ("Feedback", "feedback42"),
    ]:
        items = Counter(S.get(key, {}).values())
        if items:
            st.caption(title + " · This session only")
            st.dataframe(
                [{"Reason": k, "Count": v} for k, v in items.items()], hide_index=True
            )
    reminder_summary()


def explore(original, layer):
    # Inline only the rendered JPEGs. No external scripts or page-level handlers.
    def uri(im):
        buf = io.BytesIO()
        ImageOps.contain(im.convert("RGB"), (1200, 1200)).save(buf, "JPEG", quality=92)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    st.iframe(
        '''<!doctype html><html lang="en"><style>body{margin:0;font:14px Arial;color:#163f47}
    #box{overflow:hidden;border-radius:14px;background:#09232b;position:relative;height:320px;touch-action:none}
    img{position:absolute;width:100%;height:100%;object-fit:contain;pointer-events:none}input{width:100%;accent-color:#037366}label{display:block;margin-top:8px}</style>
    <div id="box"><img alt="Original" src="'''
        + uri(original)
        + '''"><img id="view" alt="Selected layer" src="'''
        + uri(layer)
        + """"></div>
    <label>Original ↔ selected layer<input id="mix" type="range" min="0" max="100" value="50"></label>
    <label>Magnification · drag to pan or pinch to zoom<input type="range" id="zoom" min="1" max="5" step=".05" value="1"></label>
    <script>const box=document.querySelector('#box'),mix=document.querySelector('#mix'),zoom=document.querySelector('#zoom'),view=document.querySelector('#view');
    let x=0,y=0,p=new Map();function draw(){let z=Number(zoom.value);x=Math.max(-box.clientWidth*(z-1)/2,Math.min(box.clientWidth*(z-1)/2,x));y=Math.max(-160*(z-1),Math.min(160*(z-1),y));view.style.opacity=mix.value/100;for(const el of box.children)el.style.transform='translate('+x+'px,'+y+'px) scale('+z+')'}
    zoom.oninput=mix.oninput=draw;
    box.onpointerdown=e=>{box.setPointerCapture(e.pointerId);p.set(e.pointerId,e)};
    function dist(){let [a,b]=p.values();return Math.hypot(a.clientX-b.clientX,a.clientY-b.clientY)}
    box.onpointermove=e=>{if(!p.has(e.pointerId))return;let a=p.get(e.pointerId),d=p.size===2?dist():0;p.set(e.pointerId,e);
    if(d)zoom.value=zoom.value*dist()/d;else{x+=e.clientX-a.clientX;y+=e.clientY-a.clientY}draw()};
    box.onlostpointercapture=e=>p.delete(e.pointerId);draw()</script></html>""",
        height=450,
        alt="Synchronized original and layer comparison",
    )


def guarded_start(pid, action):
    import visit_flow

    active = visit_flow.active()
    if active and not S.get("current32"):
        if pid == active["pid"]:
            visit_flow.navigate("Predict")
        S.replace42 = (pid, action)
        st.rerun()
    else:
        S.next_action42 = (pid, action)
        visit_flow.navigate("Predict")


def recycle():
    import visit_flow

    trash = S.setdefault("removed42", [])
    if not casework.may_manage() or not trash:
        return
    with st.expander(f"Recycle bin · {len(trash)} earlier removals"):
        for entry in list(trash):
            kind, data = entry
            key = data[0] if kind == "Patient" else data[0]["id"]
            if st.button(
                "Restore " + kind.lower() + " · " + key, key="recover" + kind + key
            ):
                try:
                    S.db = (
                        visit_flow.restore_patient(S.db, data)
                        if kind == "Patient"
                        else visit_flow.restore_screening(S.db, *data)
                    )
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    trash.remove(entry)
                    records.audit(
                        S.db, kind + " restored", key, S.get("staff33", "Session")
                    )
                    casework.sync()
                    st.rerun()
        st.caption(
            "Session only · up to five earlier removals. The most recent removal has its own Undo button."
        )


def remember_removed(kind):
    stamp = (
        S.get("trashed_patient37")
        if kind == "Patient"
        else (S.get("trash33"), S.get("trashnotes33", []))
    )
    if not stamp or not stamp[0]:
        return
    trash = S.setdefault("removed42", [])
    trash.insert(0, (kind, stamp))
    del trash[5:]


def benchmark():
    import json

    with st.expander("Portable models · errors by grade"):
        matrices = json.loads(
            (Path(__file__).parent / "docs" / "portable-metrics.json").read_text()
        )
        cohort = st.selectbox("Historical set", list(matrices))
        model = st.selectbox("Scoring mode", list(matrices[cohort]))
        m = matrices[cohort][model]
        st.caption(
            "Reference grade down the left, model estimate across the top. Historical counts predate the new upload checks."
        )
        st.dataframe(pd.DataFrame(m, index=NAMES, columns=NAMES), width="stretch")
        n = sum(map(sum, m))
        a, b, c = st.columns(3)
        a.metric("Exact grades", f"{sum(m[i][i] for i in range(5)) / n:.2%}")
        b.metric("Mild correctly graded", f"{m[1][1]} / {sum(m[1])}")
        c.metric("Normal flagged as DR", f"{sum(m[0][1:])} / {sum(m[0])}")
        st.caption(
            f"{m[1][0]} mild cases were scored No DR. A clear model lead cannot rule out missed disease. These are single-model counts, not accuracy for the current combined workflow."
        )


def reference_panel(r):
    if (
        not casework.user()
        or casework.user()["role"] != "Clinician"
        or not S.db["patients"].get(r["patient"], {}).get("consent")
    ):
        return
    with st.expander("Reference grading for research"):
        st.caption(
            "Record an independently assigned reference grade only with permission for evaluation. Exclude any training cases. No model training or external sharing takes place."
        )
        with st.form("reference42" + r["id"] + str(len(S.db.get("reviews", [])))):
            labels = {
                side: st.selectbox(
                    side + " · independent grade", NAMES + ["Ungradable"], index=None
                )
                for side in views(r)
            }
            attested = st.checkbox(
                "I checked the original and have permission for this evaluation."
            )
            if st.form_submit_button("Save reference grades"):
                if not attested or not all(labels.values()):
                    st.warning("Select a grade for each eye and confirm permission.")
                elif (
                    len(S.db.get("reviews", [])) >= 500
                    or len(records.as_text(S.db)) > 31 * 1024**2
                ):
                    st.warning("Workspace full.")
                else:
                    import json

                    item = dict(
                        at=records.now(),
                        id=r["id"],
                        reviewer=S.staff33,
                        decision="Reference grades",
                        plan="",
                        findings=json.dumps(labels),
                        due="",
                        kind="evaluation",
                    )
                    item["receipt"] = casework.seal(r, item, casework.settings())
                    S.db.setdefault("reviews", []).append(item)
                    records.audit(S.db, "Reference grading", r["id"], S.staff33)
                    casework.sync()
                    S.notice37 = "Reference labels saved for research. Follow-up status is unchanged."
                    st.rerun()


def reference_results():
    if not casework.user():
        return
    import json
    from tools.evaluate33 import evaluate

    samples = []
    excluded = 0
    cfg = casework.settings()
    for r in S.db["rows"]:
        if not S.db["patients"].get(r["patient"], {}).get("consent") or r.get(
            "retake_of"
        ):
            continue
        candidates = [
            e
            for e in S.db.get("reviews", [])
            if e["id"] == r["id"]
            and e.get("kind") == "evaluation"
            and casework.approved(r, e, cfg)
        ]
        if not candidates:
            continue
        grades = json.loads(
            max(enumerate(candidates), key=lambda item: (item[1]["at"], item[0]))[1][
                "findings"
            ]
        )
        for side, v in views(r).items():
            if grades.get(side) in NAMES:
                samples.append((NAMES.index(grades[side]), v))
            else:
                excluded += 1
    if not samples:
        return
    res = evaluate(samples)
    st.subheader("Staff reference comparison")
    st.caption(
        f"{len(samples)} labelled eyes · {excluded} ungradable · Retakes excluded. This selected sample is not an independent validation set."
    )
    st.dataframe(
        [
            {
                "Model": k,
                "Exact grade": f"{v['accuracy']:.1%}"
                if v["accuracy"] is not None
                else "—",
                "Mild called No DR": v["mild_as_no_dr"],
                "Normal flagged": v["no_dr_as_disease"],
            }
            for k, v in res["results"].items()
            if k in ("consensus", "mild_review")
        ],
        hide_index=True,
    )
    st.download_button(
        "Aggregate evaluation",
        records.as_text(res),
        "evaluation.json",
        "application/json",
        on_click="ignore",
    )


def related_profiles(db, pid):
    # Link only. Preserve original patient and report identifiers for audit and undo.
    people = db["patients"]
    p = people[pid]
    others = [
        k
        for k in people
        if k != pid
        and (
            p.get("linked") == k
            or records.duplicate({k: people[k]}, p["name"], p["phone"], p["email"])
        )
    ]
    if not others:
        return
    with st.expander("Review possible duplicate profiles"):
        st.caption(
            "Link records only for the same person. Both IDs and all original reports remain separate."
        )
        other = st.selectbox(
            "Compare patient",
            others,
            format_func=lambda x: people[x]["name"] + " · " + x,
            key="other" + pid,
        )
        st.dataframe(
            [
                {
                    "ID": k,
                    "Alias": people[k]["name"],
                    "Birth date": people[k].get("dob"),
                    "Visits": sum(r["patient"] == k for r in db["rows"]),
                }
                for k in (pid, other)
            ],
            hide_index=True,
        )
        if p.get("linked") == other:
            if st.button("Unlink profiles"):
                p.pop("linked", None)
                people[other].pop("linked", None)
                records.audit(db, "Unlinked profiles", pid, S.get("staff33", "Session"))
                casework.sync()
                st.rerun()
            if st.button("Open linked record"):
                S.pick37 = other
                S.tab37 = "Search patients"
                st.rerun()
        elif not (p.get("linked") or people[other].get("linked")) and all(
            people[k].get("consent") for k in (pid, other)
        ):
            if (
                p.get("dob")
                and people[other].get("dob")
                and p["dob"] != people[other]["dob"]
            ):
                st.warning("Birth dates conflict. Resolve this before linking.")
            elif st.checkbox(
                "I verified these IDs belong to the same person.",
                key="link" + pid + other,
            ) and st.button("Link profiles"):
                p["linked"] = other
                people[other]["linked"] = pid
                records.audit(db, "Linked profiles", pid, S.get("staff33", "Session"))
                casework.sync()
                st.rerun()


def backup_payload(db, include):
    import visit_flow

    draft = visit_flow.active()
    if include and draft and draft["pid"] in db["patients"] and not S.get("current32"):
        return dict(db, questionnaire=records.checked_draft(draft, db["patients"]))
    return db
