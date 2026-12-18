"""Page Accueil."""

from __future__ import annotations
import streamlit as st
from curlfind.common import ASSETS_DIR

def render_home(T: dict) -> None:
    st.markdown(
        f"""
        <div class="cf-hero">
            <div class="cf-hero-text">
                <div class="cf-kicker">{T['hero_kicker']}</div>
                <h1>{T['hero_title_1']}<br><em>{T['hero_title_2']}</em></h1>
                <p>{T['hero_desc']}</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hero_photo = ASSETS_DIR / "hero.jpg"
    if hero_photo.exists():
        st.write("")
        st.markdown('<div class="cf-hero-photo">', unsafe_allow_html=True)
        st.image(str(hero_photo), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="cf-stat"><strong>2,642</strong><span>{T["stat_products"]}</span></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="cf-stat"><strong>03</strong><span>{T["stat_modes"]}</span></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="cf-stat"><strong>FR / EN</strong><span>{T["stat_languages"]}</span></div>', unsafe_allow_html=True)

    st.write("")
    st.markdown(
        f'<div class="cf-section-kicker">DISCOVER CURLFIND</div>'
        f'<div class="cf-section-title">{T["ways_title"]}</div>'
        f'<div class="cf-section-desc">{T["ways_desc"]}</div>',
        unsafe_allow_html=True,
    )
    modes = [
        ("⌕", T["text_mode"], T["text_desc"]),
        ("▧", T["image_mode"], T["image_desc"]),
        ("✧", T["hybrid_mode"], T["hybrid_desc"]),
    ]
    cols = st.columns(3, gap="medium")
    for col, (icon, title, desc) in zip(cols, modes):
        with col:
            st.markdown(
                f'<div class="cf-mode-card"><div class="cf-mode-icon">{icon}</div>'
                f'<h3>{title}</h3><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )
    st.write("")
    left, mid, right = st.columns([1, 1, 1])
    with left:
        if st.button(T["start"], use_container_width=True):
            st.session_state.cf_page = "Découvrir"
            st.rerun()
    with mid:
        if st.button(T["profile_cta"], use_container_width=True):
            st.session_state.cf_page = "Profil"
            st.rerun()
    with right:
        if st.button(T["explore"], use_container_width=True):
            st.session_state.cf_page = "Catalogue"
            st.rerun()
