"""Page Profil : questionnaire -> top 3 / voir plus -> PDF."""

from __future__ import annotations
import tempfile
from pathlib import Path
import streamlit as st

from curlfind.common import (
    ClientProfile,
    build_pdf,
    get_filter_options,
    recommend_for_profile,
    show_results,
)


def render_profile(index, T: dict, lang: str) -> None:
    st.markdown(
        f'<div class="cf-section-kicker">YOUR ROUTINE</div>'
        f'<div class="cf-section-title">{T["profile_title"]}</div>'
        f'<div class="cf-section-desc">{T["profile_desc"]}</div>',
        unsafe_allow_html=True,
    )

    texture_options = get_filter_options(index.catalog, "hair_texture")
    needs_options = get_filter_options(index.catalog, "hair_needs")
    budget_options = sorted(
        [str(x) for x in index.catalog["price_range"].dropna().unique()]
    ) if "price_range" in index.catalog else []

    with st.container(border=True):
        prenom = st.text_input(T["profile_name"], placeholder=T["profile_name_placeholder"])
        problematique = st.text_input(T["profile_problem"], placeholder=T["profile_problem_placeholder"])

        c1, c2, c3 = st.columns(3)
        with c1:
            texture = st.selectbox(T["profile_texture"], [T["no_preference"]] + texture_options)
        with c2:
            needs = st.selectbox(T["profile_needs"], [T["no_preference"]] + needs_options)
        with c3:
            budget = st.selectbox(T["profile_budget"], [T["no_preference"]] + budget_options)

        if st.button(T["profile_generate"], use_container_width=True):
            if not prenom.strip() or not problematique.strip():
                st.warning(T["profile_missing"])
            else:
                with st.spinner(T["profile_building"]):
                    profile = ClientProfile(
                        prenom=prenom.strip(),
                        problematique=problematique.strip(),
                        hair_texture=None if texture == T["no_preference"] else texture,
                        hair_needs=None if needs == T["no_preference"] else needs,
                        budget=None if budget == T["no_preference"] else budget,
                    )
                    results = recommend_for_profile(index, profile, k=10)
                    st.session_state.cf_profile = profile
                    st.session_state.cf_profile_results = results
                    st.session_state.cf_profile_expanded = False
                    st.session_state.cf_pdf_path = None  # invalide un éventuel PDF précédent

    results = st.session_state.get("cf_profile_results")
    profile = st.session_state.get("cf_profile")
    if results is not None and profile is not None:
        n_shown = len(results) if st.session_state.get("cf_profile_expanded") else min(3, len(results))
        heading = T["profile_top3"] if n_shown <= 3 else T["profile_top10"]
        show_results(results.head(n_shown), T, lang, heading=heading.format(prenom=profile.prenom))

        if not st.session_state.get("cf_profile_expanded") and len(results) > 3:
            if st.button(T["profile_see_more"], use_container_width=True):
                st.session_state.cf_profile_expanded = True
                st.rerun()

        if st.session_state.cf_pdf_path is None:
            output_path = Path(tempfile.gettempdir()) / f"curlfind_{profile.prenom.lower()}.pdf"
            build_pdf(profile, results, output_path)
            st.session_state.cf_pdf_path = str(output_path)

    if st.session_state.get("cf_pdf_path") and Path(st.session_state.cf_pdf_path).exists():
        with open(st.session_state.cf_pdf_path, "rb") as fh:
            st.download_button(
                T["profile_download"], fh.read(),
                file_name=Path(st.session_state.cf_pdf_path).name,
                mime="application/pdf",
                use_container_width=True,
            )

    st.markdown(f'<div class="cf-note">{T["profile_note"]}</div>', unsafe_allow_html=True)
