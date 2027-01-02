"""RetinaAI V1.0 multilingual private inference web app and local workstation."""

from pathlib import Path
import streamlit as st

if not (Path(__file__).resolve().parent / "model" / "final_model.keras").is_file():
    import importlib
    import sys

    # A warm Streamlit worker can retain imported modules across a Git sync.
    # Refresh the report and UI together, in dependency order, once per change.
    web_modules = (
        "private_inference",
        "patient_language",
        "ui_language",
        "screening_pdf",
        "demo_cases",
        "cloud_records",
        "casework",
        "visit_flow",
        "experience",
        "web32",
    )

    @st.cache_resource(show_spinner=False, max_entries=1)
    def web_entry(revision):
        for name in web_modules:
            if name in sys.modules:
                importlib.reload(sys.modules[name])
            else:
                importlib.import_module(name)
        return sys.modules["web32"].run

    revision = tuple(
        Path(__file__).with_name(name + ".py").stat().st_mtime_ns
        for name in web_modules
    )
    revision += (Path(__file__).with_name("translations.json").stat().st_mtime_ns,)
    web_entry(revision)()
    st.stop()

from utils.language import tr
import os
from utils import coordination
import time

os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
from utils import workflow as wf, care, research, studies
from utils.ui import hero, user
from utils.reports_v2 import LANG

st.set_page_config(
    page_title="RetinaAI V1.0",
    page_icon=":material/visibility:",
    layout="wide",
    initial_sidebar_state="auto",
)
st.html("""<style>
.stMainBlockContainer{max-width:1390px;padding-top:3.9rem;padding-bottom:4rem}
h1,h2,h3{letter-spacing:-.035em}div[data-testid=stMetric]{background:white;border:1px solid #dae7e7;border-radius:16px;padding:16px 20px}
[data-testid=stSidebar]{background:#edf3f3;border-right:1px solid #d8e5e5}
[data-testid=stSidebarNav] a[aria-current=page]{background:#d2e9e5;color:#00645f}
[data-testid=stForm],[data-testid=stVerticalBlockBorderWrapper]{border-radius:16px}
[data-testid=stForm]{background:white;padding:1.35rem}button{font-weight:600!important}
[data-testid=stHeader]{background:transparent;pointer-events:none}[data-testid=stHeader] button{pointer-events:auto}
@media(max-width:700px){.stMainBlockContainer{padding:3.5rem 1rem 2rem}}
.stApp{background:radial-gradient(ellipse at 92% 15%,#ffdbca65,transparent 44%),radial-gradient(ellipse at 18% 85%,#caedea88,transparent 56%),#f5faf9}
[data-testid=stSidebar],[data-testid=stForm],div[data-testid=stMetric],[data-testid=stExpander]{background:#ffffffbd;backdrop-filter:blur(16px);border:1px solid #d5e6e5;border-radius:18px;box-shadow:0 8px 32px #15424d08}
[data-testid=stSidebar]{border-radius:0}
.stButton button{border-radius:12px;transition:box-shadow .2s ease}
.stButton button:hover{box-shadow:0 4px 18px #006e7220}
</style>""")


def logout():
    if "actor" in st.session_state:
        wf.audit(user(), "Signed out")
    st.session_state.clear()
    st.rerun()


def authenticate():
    wf.init()
    if "actor" in st.session_state:
        if (
            time.time() - st.session_state.seen > 1200
            or wf.session_stamp(user()) != st.session_state.get("stamp")
            or not wf.rows(
                "SELECT 1 FROM staff WHERE name=? AND enabled=1 AND role=?",
                (user(), st.session_state.role),
            )
        ):
            logout()
        st.session_state.seen = time.time()
        return
    # Register only a public login screen until the user has authenticated.
    st.navigation(
        [st.Page(lambda: None, title="RetinaAI", default=True)], position="hidden"
    )
    hero()
    fresh = not wf.rows("SELECT 1 FROM staff LIMIT 1")
    a, b = st.columns([1.2, 1], gap="large")
    with a.form("login", clear_on_submit=True):
        st.subheader("Set up this workstation" if fresh else "Staff sign in")
        if fresh:
            st.caption(
                "Create the local administrator. Use 3–48 letters or digits for the username and at least 12 characters for the password."
            )
        name = st.text_input("Username", max_chars=48)
        pwd = st.text_input("Password", type="password", max_chars=256)
        if fresh:
            repeat = st.text_input("Confirm password", type="password")
        if st.form_submit_button(
            "Create administrator" if fresh else "Sign in",
            type="primary",
            width="stretch",
        ):
            if fresh:
                if pwd != repeat:
                    st.error("Passwords differ.")
                    st.stop()
                wf.add_user(None, name, pwd, "Admin")
            role = wf.login(name, pwd)
            if role:
                st.session_state.update(
                    actor=name,
                    role=role,
                    seen=time.time(),
                    stamp=wf.session_stamp(name),
                )
                st.rerun()
            st.error("Sign-in failed. After repeated attempts, wait a minute.")
    with b:
        st.subheader("Local research workspace")
        st.write(
            "Process retinal images on this computer. Review the two eyes separately and prepare patient copies in five languages."
        )
        st.info(
            "Use only synthetic or authorized de-identified records. Clinical performance has not been established."
        )
        st.caption("If this is a shared computer, sign out before leaving.")
    st.stop()


def dashboard():
    hero()
    counts = wf.rows("""SELECT (SELECT count(*) FROM patients) patients,count(*) visits,
                COALESCE(sum(overall_status='Awaiting review'),0) pending,
                COALESCE(sum(quality_status='Retake required'),0) retakes FROM screening_sessions""")[
        0
    ]
    for col, k, label in zip(
        st.columns(4),
        counts,
        ["Patients", "Examinations", "Awaiting review", "Retakes flagged"],
    ):
        col.metric(tr(label), f"{counts[k]:,}")
    links = st.session_state.routes
    if "New screening" in links:
        a, b, c = st.columns(3)
        for col, name in zip(
            (a, b, c),
            (
                "New screening",
                "Patients",
                "Clinician review" if "Clinician review" in links else "Reports",
            ),
        ):
            if col.button(
                tr(name), width="stretch", type="primary" if col == a else "secondary"
            ):
                st.switch_page(links[name])
        from datetime import date, timedelta

        pending = wf.rows(
            "SELECT count(*) n FROM followups WHERE status='Pending' AND followup_date<=?",
            ((date.today() + timedelta(days=7)).isoformat(),),
        )[0]["n"]
        if pending:
            st.warning(
                f"{pending} pending follow-ups due by next week, including overdue visits. See Reminders."
            )
        st.subheader(tr("Recent examinations"))
        visits = wf.rows(
            "SELECT screening_date AS Date,patient_id AS Patient,eye_examined AS Eyes,quality_status AS Quality,overall_status AS Status FROM screening_sessions ORDER BY created_at DESC LIMIT 8"
        )
        if visits:
            st.dataframe(visits, hide_index=True, width="stretch")
        else:
            st.info(
                "Register a patient and record consent to start the first screening."
            )
    if st.session_state.role == "Admin":
        st.caption("Create a Clinician account under Team access to sign off reviews.")
    st.caption("Academic prototype · Scores and overlays require professional review.")


def main():
    authenticate()
    role = st.session_state.role
    groups = {}
    routes = {}

    def add(group, title, src, icon, slug):
        page = st.Page(
            src,
            title=tr(title),
            icon=":material/" + icon + ":",
            url_path=slug,
            default=not routes,
        )
        routes[title] = page
        groups.setdefault(group, []).append(page)

    add("RetinaAI", "Dashboard", dashboard, "dashboard", "home")
    if role != "Analyst":
        add("RetinaAI", "Patients", "workstation/6_Patients.py", "groups", "Patients")
        add(
            "RetinaAI",
            "New screening",
            "workstation/1_Predict.py",
            "add_a_photo",
            "Predict",
        )
        if role == "Clinician":
            add("Care", "Clinician review", care.review, "fact_check", "Review")
        for args in [
            ("Reports", care.reports, "description", "Reports"),
            ("History", care.history, "history", "History"),
            ("Progression", care.progression, "timeline", "Progression"),
            ("Referrals", care.referrals, "event", "Referrals"),
            ("Reminders", coordination.reminders, "notifications", "Reminders"),
            ("Consultations", care.exchange, "sync", "Consultations"),
            ("Verify report", care.verify, "qr_code", "Verify"),
        ]:
            add("Care", *args)
    for args in [
        ("Training results", studies.studies_page, "biotech", "Training"),
        ("Analytics", research.analytics, "analytics", "Analytics"),
        ("District twin", research.twin, "hub", "District"),
        ("Model registry", research.registry, "layers", "Model_Info"),
        ("Validation", research.validation, "science", "Validation"),
    ]:
        add("Research", *args)
    if role == "Admin":
        add("Administration", "Team access", research.staff, "manage_accounts", "Team")
        add("Administration", "Audit trail", research.log, "policy", "Audit")
        add(
            "Administration",
            "System checks",
            research.checks,
            "monitor_heart",
            "System",
        )
    add("Project", "About", research.about, "info", "About")
    st.session_state.routes = routes
    page = st.navigation(groups, expanded=True)
    with st.sidebar:
        st.caption("RetinaAI V1.0  /  " + user() + "  /  " + role)
        st.selectbox("Language · ಭಾಷೆ", list(LANG), key="language")
        st.toggle(
            tr("Compact mode"),
            key="compact",
            help="Smaller previews, no U-Net overlays or dashboard animation and smaller transfers.",
        )
        with st.expander("Change password"):
            with st.form("password_change", clear_on_submit=True):
                current = st.text_input(
                    "Current password", type="password", max_chars=256
                )
                new = st.text_input("New password", type="password", max_chars=256)
                again = st.text_input(
                    "Repeat new password", type="password", max_chars=256
                )
                if st.form_submit_button("Update and sign out"):
                    if new != again:
                        raise ValueError("Passwords differ.")
                    wf.change_password(user(), current, new)
                    logout()
        if st.button(tr("Sign out"), width="stretch"):
            logout()
    if st.session_state.pop("notice", None):
        st.success("Review saved.")
    if st.session_state.get("last_page") != page.title:
        wf.audit(user(), "Opened", page.title)
        st.session_state.last_page = page.title
    page.run()


try:
    main()
except (ValueError, PermissionError) as exc:
    st.error(str(exc))
