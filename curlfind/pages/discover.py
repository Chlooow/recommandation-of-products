"""Page Découvrir : recherche texte / image / combinée."""

from __future__ import annotations
import tempfile
from pathlib import Path
import streamlit as st

from curlfind.common import (
    encode_uploaded_image,
    filter_mask,
    format_price,
    get_filter_options,
    get_image_extractor,
    search_by_image,
    search_by_text,
    search_combined,
    show_results,
    store_results,
    tlabel,
)

def render_discover(index, T: dict, lang: str) -> None:
    st.markdown(
        f'<div class="cf-section-kicker">PERSONALIZED DISCOVERY</div>'
        f'<div class="cf-section-title">{T["search_title"]}</div>'
        f'<div class="cf-section-desc">{T["search_subtitle"]}</div>',
        unsafe_allow_html=True,
    )

    texture_options = get_filter_options(index.catalog, "hair_texture")
    needs_options = get_filter_options(index.catalog, "hair_needs")

    with st.container(border=True):
        mode_labels = [T["text_mode"], T["image_mode"], T["hybrid_mode"]]
        mode_to_key = {
            T["text_mode"]: "Texte",
            T["image_mode"]: "Image",
            T["hybrid_mode"]: "Combinée",
        }
        mode_label = st.radio(T["mode"], mode_labels, horizontal=True)
        mode = mode_to_key[mode_label]

        query = ""
        product_choice = None
        uploaded_vector = None
        uploaded_file = None

        if mode == "Texte":
            query = st.text_input(T["query"], placeholder=T["query_placeholder"])
        else:
            source = st.radio(
                T["image_source"],
                [T["catalog_product"], T["upload_photo"]],
                horizontal=True,
            )
            if source == T["catalog_product"]:
                valid_positions = index.catalog.index[index.has_image].tolist()
                product_choice = st.selectbox(
                    T["choose_product"],
                    valid_positions,
                    format_func=lambda i: (
                        f"{index.catalog.loc[i, 'name']} · "
                        f"{index.catalog.loc[i, 'brand']}"
                    ),
                )
                selected_row = index.catalog.loc[product_choice]
                preview_col, info_col = st.columns([1, 2])
                with preview_col:
                    if isinstance(selected_row.get("image_url"), str):
                        st.image(selected_row["image_url"], use_container_width=True)
                with info_col:
                    st.markdown(f"**{tlabel(selected_row.get('name', ''))}**", unsafe_allow_html=True)
                    st.caption(str(selected_row.get("brand", "")))
                    st.caption(format_price(selected_row.get("price"), lang))
            else:
                uploaded_file = st.file_uploader(
                    T["upload_help"], type=["jpg", "jpeg", "png"],
                    key="cf_uploaded_image",
                )
                if uploaded_file is not None:
                    st.image(uploaded_file, width=230)

            if mode == "Combinée":
                query = st.text_input(
                    T["combined_query"],
                    placeholder=T["combined_placeholder"],
                )
                alpha = st.slider(
                    T["weight"], min_value=0.0, max_value=1.0,
                    value=0.5, step=0.05,
                    help=T["weight_help"],
                    format="%.0f%%",
                )
                st.caption(
                    f'{T["image_weight"]} : {alpha:.0%}  ·  '
                    f'{T["text_weight"]} : {1-alpha:.0%}'
                )
            else:
                alpha = 1.0

        with st.expander(T["filters"], expanded=False):
            f1, f2 = st.columns(2)
            with f1:
                k = st.slider(T["number_results"], 5, 20, 10, 1)
            with f2:
                dedupe = st.checkbox(T["dedupe"], value=True, help=T["dedupe_help"])
            f3, f4 = st.columns(2)
            with f3:
                texture_choice = st.selectbox(
                    T["hair_texture_filter"], [T["all_textures"]] + texture_options,
                )
            with f4:
                needs_choice = st.selectbox(
                    T["hair_needs_filter"], [T["all_needs"]] + needs_options,
                )

        mask = filter_mask(
            index.catalog,
            hair_texture=None if texture_choice == T["all_textures"] else texture_choice,
            hair_needs=None if needs_choice == T["all_needs"] else needs_choice,
        )

        submitted = st.button(T["run_search"], use_container_width=True)

        if submitted:
            if mode in ("Texte", "Combinée") and not query.strip():
                st.warning(T["no_query"])
            else:
                try:
                    if mode in ("Image", "Combinée") and uploaded_file is not None:
                        suffix = Path(uploaded_file.name).suffix or ".jpg"
                        temp_path = None
                        try:
                            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                                tmp.write(uploaded_file.getvalue())
                                temp_path = Path(tmp.name)
                            with st.spinner(T["encoding"]):
                                extractor = get_image_extractor()
                                uploaded_vector = encode_uploaded_image(extractor, temp_path)
                        finally:
                            if temp_path and temp_path.exists():
                                temp_path.unlink(missing_ok=True)

                    if mode == "Texte":
                        with st.spinner(T["searching"]):
                            results = search_by_text(index, query.strip(), k=k, dedupe=dedupe, mask=mask)
                    elif mode == "Image":
                        if product_choice is not None:
                            with st.spinner(T["searching"]):
                                results = search_by_image(
                                    index, product_pos=product_choice, k=k, dedupe=dedupe, mask=mask,
                                )
                        elif uploaded_vector is not None:
                            with st.spinner(T["searching"]):
                                results = search_by_image(
                                    index, query_vector=uploaded_vector, k=k, dedupe=dedupe, mask=mask,
                                )
                        else:
                            st.warning(T["select_image"])
                            results = None
                    else:
                        if product_choice is not None:
                            with st.spinner(T["searching"]):
                                results = search_combined(
                                    index, query.strip(), alpha,
                                    product_pos=product_choice, k=k, dedupe=dedupe, mask=mask,
                                )
                        elif uploaded_vector is not None:
                            with st.spinner(T["searching"]):
                                results = search_combined(
                                    index, query.strip(), alpha,
                                    image_vector=uploaded_vector, k=k, dedupe=dedupe, mask=mask,
                                )
                        else:
                            st.warning(T["select_image"])
                            results = None

                    if results is not None:
                        store_results(results, mode, query)
                except Exception as exc:
                    st.error(f"Une erreur est survenue pendant la recherche : {exc}")

    if st.session_state.cf_results is not None:
        st.write("")
        show_results(st.session_state.cf_results, T, lang, heading=T["results"])
        if st.button(T["search_again"]):
            st.session_state.cf_results = None
            st.rerun()

    st.markdown(f'<div class="cf-note">{T["photo_note"]}</div>', unsafe_allow_html=True)
