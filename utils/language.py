"""Stable English keys keep database values independent of display language."""

import csv
import streamlit as st
from config import PROJECT_DIR

with (PROJECT_DIR / "assets/languages.tsv").open(encoding="utf8") as f:
    STRINGS = {r["English"]: r for r in csv.DictReader(f, delimiter="|")}


def tr(label):
    return STRINGS.get(label, {}).get(
        st.session_state.get("language", "English"), label
    )
