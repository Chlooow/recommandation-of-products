"""Page Catalogue : parcours/filtrage de tous les produits."""

from __future__ import annotations
import streamlit as st
from curlfind.common import format_price, tlabel

def render_catalog(index, T: dict, lang: str) -> None:
    st.markdown(
        f'<div class="cf-section-kicker">PRODUCT SELECTION</div>'
        f'<div class="cf-section-title">{T["catalog_title"]}</div>'
        f'<div class="cf-section-desc">{T["catalog_desc"]}</div>',
        unsafe_allow_html=True,
    )
    catalog = index.catalog.copy()
    f1, f2, f3 = st.columns([1.2, 1, 1])
    with f1:
        search_term = st.text_input(
            "⌕",
            placeholder=T["query_placeholder"],
            label_visibility="collapsed",
            key="cf_catalog_search",
        )
    brands = sorted(
        [str(x) for x in catalog["brand"].dropna().unique() if str(x).strip()]
    ) if "brand" in catalog else []
    with f2:
        brand = st.selectbox(T["brand"], [T["all_brands"]] + brands)
    price_values = sorted(
        [str(x) for x in catalog["price_range"].dropna().unique()]
    ) if "price_range" in catalog else []
    with f3:
        price_range = st.selectbox(T["price"], [T["all_prices"]] + price_values)

    if search_term.strip():
        mask = (
            catalog["name"].fillna("").astype(str).str.contains(search_term, case=False, na=False)
            | catalog.get("description", catalog["name"]).fillna("").astype(str).str.contains(search_term, case=False, na=False)
        )
        catalog = catalog[mask]
    if brand != T["all_brands"]:
        catalog = catalog[catalog["brand"].astype(str) == brand]
    if price_range != T["all_prices"] and "price_range" in catalog:
        catalog = catalog[catalog["price_range"].astype(str) == price_range]

    st.caption(f'{len(catalog):,} {T["showing"]}')
    if catalog.empty:
        st.info(T["empty_catalog"])
        return

    page_size = 12
    page_count = max(1, (len(catalog) + page_size - 1) // page_size)
    page = st.number_input("Page", min_value=1, max_value=page_count, value=1, step=1)
    subset = catalog.iloc[(page - 1) * page_size: page * page_size]

    cols_per_row = 4
    for start in range(0, len(subset), cols_per_row):
        cols = st.columns(cols_per_row, gap="medium")
        for col, (_, row) in zip(cols, subset.iloc[start:start + cols_per_row].iterrows()):
            with col:
                image_url = row.get("image_url")
                if isinstance(image_url, str) and image_url.strip():
                    st.image(image_url, use_container_width=True)
                st.markdown(
                    f'<div class="cf-product">'
                    f'<div class="cf-product-name">{tlabel(row.get("name", ""))}</div>'
                    f'<div class="cf-product-meta">{tlabel(row.get("brand", ""))}</div>'
                    f'<div class="cf-price">{tlabel(format_price(row.get("price"), lang))}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                url = row.get("product_url")
                if isinstance(url, str) and url.startswith(("http://", "https://")):
                    st.link_button(T["view_product"], url, use_container_width=True)
