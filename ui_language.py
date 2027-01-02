"""Session-local display strings. Keep record values, widget keys and model inputs canonical."""

import functools
import re
import json
from pathlib import Path
import streamlit as native
import patient_language as patient

LANGUAGES = tuple(patient.LANG)
CODES = dict(zip(LANGUAGES, ("en", "kn", "hi", "te", "ta")))
CATALOG = json.loads(
    Path(__file__).with_name("translations.json").read_text(encoding="utf8")
)
TABS = ("Register patient", "Search patients", "Backup & restore")


def locale():
    return native.session_state.get("locale33", "English")


@functools.lru_cache(maxsize=5)
def vocabulary(lang):
    if lang == "English":
        return {}
    index = LANGUAGES.index(lang)
    d = {key: row[index - 1] for key, row in CATALOG.items()}
    d.update({row[0]: row[index] for row in patient.COPY.values()})
    d.update(zip(patient.LANG["English"][1:], patient.LANG[lang][1:]))
    for k in ("options", "sides"):
        d.update(
            zip(
                patient.local("English", k).split(" / "),
                patient.local(lang, k).split(" / "),
            )
        )
    for i in range(5):
        d[patient.grade("English", i)] = patient.grade(lang, i)
        if i:
            d[patient.grade("English", i)[:-3]] = patient.grade(lang, i).removesuffix(
                " DR"
            )
    for a, b in [
        (
            "Any sudden vision loss, new flashes, many new floaters or a curtain-like shadow?",
            "sudden",
        ),
        ("Any other vision problems, such as persistent blurred vision?", "other"),
        ("Has the patient had retinal treatment before?", "prior"),
    ]:
        d[a] = patient.local(lang, b)
    for key in (
        "For sudden vision changes, seek emergency eye care immediately. Do not wait for this screening.",
    ):
        d[key] = patient.local(lang, "urgent")
    # Longer units take precedence over labels inside a sentence.
    return d


@functools.lru_cache(maxsize=4)
def pattern(lang):
    return re.compile(
        r"(?<![\w/])(?:"
        + "|".join(
            re.escape(k) for k in sorted(vocabulary(lang), key=len, reverse=True) if k
        )
        + r")(?![\w/])"
    )


def tr(text, lang=None):
    lang = lang or locale()
    if lang == "English" or not isinstance(text, str) or not text:
        return text
    word = vocabulary(lang)
    if text in word:
        return word[text]
    # Preserve original link destinations and proper names in research credits.
    parts = re.split(
        r"(https?://[^\s)]+|Aravind Eye Hospital and Asia Pacific Tele-Ophthalmology Society|1-Prepare-Offline\.bat|SCR-[0-9A-F]+)",
        text,
    )

    def replace(m):
        k = m[0]
        # A negative answer must not be substituted into an untranslated sentence.
        if (
            k in ("Yes", "No", "All", "Both")
            and m.string[m.end() : m.end() + 1] == " "
            and not m.string[m.end() :].startswith(" ·")
        ):
            return k
        return word[k]

    return "".join(
        piece if i % 2 else pattern(lang).sub(replace, piece)
        for i, piece in enumerate(parts)
    )


def clear_session():
    language = locale()
    native.session_state.clear()
    native.session_state.locale33 = language


def change_language():
    state = native.session_state
    old = locale()
    new = state.picklanguage33
    if "patient_tab37" in state:
        for name in TABS:
            if state.patient_tab37 == tr(name, old):
                state.patient_tab37 = tr(name, new)
                break
    # Re-serialize keyed choices with the new display language. The Python
    # value is unchanged, so no patient-change or upload callbacks are fired.
    for key in state.get("_display_choices", ()):
        if key in state:
            state[key] = state[key]
    state.locale33 = new


def picker():
    state = native.session_state
    if state.get("picklanguage33") not in LANGUAGES:
        state.picklanguage33 = locale()
    state["_display_choices"] = set()
    native.selectbox(
        tr("Language"),
        LANGUAGES,
        key="picklanguage33",
        on_change=change_language,
        width=156,
        label_visibility="collapsed",
        icon=":material/translate:",
    )


def table(data):
    import pandas as pd

    if not isinstance(data, (list, pd.DataFrame)):
        return data
    if isinstance(data, list) and (not data or not isinstance(data[0], dict)):
        return data
    frame = pd.DataFrame(data).copy()
    for name in (
        "Grade",
        "AI result",
        "Reference grade",
        "Consensus",
        "Mild review",
        "Eye",
        "Visit",
        "Source",
        "Status",
        "Decision",
        "Priority",
        "Action",
        "Mode",
        "View",
        "Kind",
        "Earlier estimate",
        "This estimate",
    ):
        if name in frame:
            frame[name] = frame[name].map(tr)
    return frame.rename(columns=tr)


_LABELS = set(
    """title subheader header text_input number_input text_area date_input time_input
    slider file_uploader camera_input pills segmented_control selectbox radio multiselect
    toggle checkbox button link_button download_button form_submit_button expander popover
    metric spinner status success error warning info toast""".split()
)
_CHOICES = {"selectbox", "radio", "multiselect", "segmented_control", "pills"}


class UI:
    """Localize display-only arguments. Streamlit still handles original Python options."""

    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        self.obj.__enter__()
        return self

    def __exit__(self, *args):
        return self.obj.__exit__(*args)

    def __getattr__(self, name):
        fn = getattr(self.obj, name)
        if name not in _LABELS | {
            "page_link",
            "columns",
            "container",
            "write",
            "caption",
            "markdown",
            "tabs",
            "image",
            "progress",
            "dataframe",
            "bar_chart",
            "line_chart",
        }:
            return fn

        def show(*args, **kwargs):
            if name in _CHOICES and kwargs.get("key"):
                native.session_state.setdefault("_display_choices", set()).add(
                    kwargs["key"]
                )
            if locale() == "English" and name not in (
                "columns",
                "container",
                "tabs",
                "expander",
                "popover",
                "progress",
            ):
                return fn(*args, **kwargs)
            args = list(args)
            for k in (
                "help",
                "label",
                "placeholder",
                "caption",
                "text",
                "x_label",
                "y_label",
            ):
                if k in kwargs:
                    kwargs[k] = tr(kwargs[k])
            if args:
                if (
                    name == "button"
                    and isinstance(args[0], str)
                    and args[0].startswith("Start screening for ")
                ):
                    args[0] = (
                        tr("Start screening for")
                        + " "
                        + args[0][len("Start screening for ") :]
                    )
                elif name in _LABELS or name in ("caption", "markdown", "write"):
                    args[0] = tr(args[0])
                elif name == "tabs":
                    args[0] = [tr(t) for t in args[0]]
                elif name in ("dataframe", "bar_chart", "line_chart"):
                    args[0] = table(args[0])
                    for k in ("x", "y", "color"):
                        if k in kwargs:
                            x = kwargs[k]
                            kwargs[k] = (
                                [tr(t) for t in x] if isinstance(x, list) else tr(x)
                            )
            if name in _CHOICES:
                fmt = kwargs.get("format_func", str)
                lang = locale()
                if "format_func" not in kwargs:
                    kwargs["format_func"] = lambda value: tr(fmt(value), lang)
                elif kwargs.get("key") in (
                    "home_demo52",
                    "patient32",
                    "patient_record37",
                ):
                    kwargs["format_func"] = lambda value: (
                        tr(fmt(value), lang)
                        if str(value).startswith("DEMO")
                        else fmt(value)
                    )
                if name == "selectbox" and "placeholder" not in kwargs:
                    kwargs["placeholder"] = tr("Select one")
            result = fn(*args, **kwargs)
            if name in ("columns", "tabs"):
                return [UI(x) for x in result]
            if name in ("container", "expander", "popover", "progress"):
                return UI(result)
            return result

        return show


st = UI(native)

ANSWERS = {
    "Eye examined",
    "Sudden vision changes",
    "Other vision symptoms",
    "Prior retinal treatment",
    "Eye surgery",
    "Previous DR",
    "Pregnancy",
}


def art(html):
    lang = locale()
    if lang == "English":
        return html
    for text in (
        "Fundus view",
        "Hover to inspect",
        "Interactive illustration of the retina. Move the pointer to magnify it.",
        "Retina magnifier. Use arrow keys to move and Escape to close.",
    ):
        html = html.replace(text, tr(text))
    return html.replace('lang="en"', f'lang="{CODES[lang]}"')


STYLE = """<style>
.st-key-navlinks p,.st-key-footbar p,.stMain button p {letter-spacing:normal;line-height:1.55;white-space:normal;overflow-wrap:anywhere}
.st-key-navlinks a {padding-inline:7px}
.stMain h1,.stMain h2,.stMain h3,.main-title,.main-title em {letter-spacing:normal!important;line-height:1.4!important}
.stMain .eyebrow {letter-spacing:normal}
.stMain .main-title {font-size:clamp(2rem,3.9vw,3.6rem)!important}
@media(max-width:1000px){.st-key-topbar{flex-wrap:wrap}.st-key-navlinks p{font-size:13px}}
@media(max-width:640px){.st-key-navlinks a{padding-inline:2px}.st-key-navlinks p{font-size:12px}.st-key-navlinks>div{min-width:0}}
</style>"""
