"""CURLFIND : plateforme de recommandation capillaire multimodale.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from curlfind.common import (
    ASSETS_DIR,
    COPY,
    get_index,
    init_session_state,
    get_theme_colors,
    inject_css,
)
from curlfind.screens.about import render_about
from curlfind.screens.catalog import render_catalog
from curlfind.screens.discover import render_discover
from curlfind.screens.home import render_home
from curlfind.screens.profile import render_profile

st.set_page_config(
    page_title="CURLFIND | Haircare discovery",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_session_state()

lang = st.session_state.cf_language
T = COPY[lang]
dark = st.session_state.cf_theme == "Dark"

inject_css(get_theme_colors(dark))

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    logo_path = ASSETS_DIR / ("CURLFIND_logo.png" if dark else "CURLFIND_logo_light.png")
    if logo_path.exists():
        st.image(str(logo_path), use_container_width=True)
    else:
        st.markdown(
            '<div class="cf-logo">CURL<span>FIND</span>.</div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="cf-tagline">Your hair deserves the right match.</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown(f'<div class="cf-section-kicker">{T["nav"]}</div>', unsafe_allow_html=True)

    page_labels = [T["home"], T["discover"], T["profile"], T["catalog"], T["about"]]
    page_map = {
        T["home"]: "Accueil",
        T["discover"]: "Découvrir",
        T["profile"]: "Profil",
        T["catalog"]: "Catalogue",
        T["about"]: "À propos",
    }
    reverse_page_map = {v: k for k, v in page_map.items()}
    current_label = reverse_page_map.get(st.session_state.cf_page, T["home"])
    selected_label = st.radio(
        "Navigation",
        page_labels,
        index=page_labels.index(current_label) if current_label in page_labels else 0,
        label_visibility="collapsed",
    )
    st.session_state.cf_page = page_map[selected_label]

    st.markdown("---")
    st.markdown(f'<div class="cf-section-kicker">{T["appearance"]}</div>', unsafe_allow_html=True)
    st.session_state.cf_language = st.selectbox(
        T["language"], ["FR", "EN"],
        index=0 if st.session_state.cf_language == "FR" else 1,
    )
    st.session_state.cf_theme = st.radio(
        T["theme"], ["Dark", "Light"],
        index=0 if st.session_state.cf_theme == "Dark" else 1,
        format_func=lambda x: T["dark"] if x == "Dark" else T["light"],
        horizontal=True,
    )
    st.markdown("---")
    st.caption("BEAUTY · TECHNOLOGY · PERSONALIZATION")

# Rafraîchir les traductions après les contrôles de la sidebar
lang = st.session_state.cf_language
T = COPY[lang]

# ---------------------------------------------------------------------------
# Routage
# ---------------------------------------------------------------------------

page = st.session_state.cf_page
if page == "Accueil":
    render_home(T)
elif page == "Découvrir":
    try:
        with st.spinner(""):
            index = get_index()
        render_discover(index, T, lang)
    except Exception as exc:
        st.error(f"Impossible de charger le moteur de recommandation : {exc}")
elif page == "Profil":
    try:
        index = get_index()
        render_profile(index, T, lang)
    except Exception as exc:
        st.error(f"Impossible de charger le moteur de recommandation : {exc}")
elif page == "Catalogue":
    try:
        index = get_index()
        render_catalog(index, T, lang)
    except Exception as exc:
        st.error(f"Impossible de charger le catalogue : {exc}")
else:
    render_about(T, lang)

st.markdown(
    f'<div class="cf-footer">{T["footer"]}</div>',
    unsafe_allow_html=True,
)
