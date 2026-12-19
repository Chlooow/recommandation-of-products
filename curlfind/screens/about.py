"""Page À propos : storytelling + méthodes + limites."""

from __future__ import annotations
import streamlit as st

def render_about(T: dict, lang: str) -> None:
    st.markdown(
        f'<div class="cf-section-kicker">THE PROBLEM</div>'
        f'<div class="cf-section-title">{T["about_title"]}</div>',
        unsafe_allow_html=True,
    )

    if lang == "FR":
        st.markdown(
            """
            60 à 70 % de la population mondiale aurait les cheveux texturés, ondulés, bouclés
            ou crépus *(Croda Beauty, 2025)*. Pourtant, trouver le bon produit reste, pour
            beaucoup, un parcours semé d'embûches.

            Une étude ak-a (2012, 816 répondants) rapporte que 83 % des consommateurs
            afro-français estiment avoir des besoins capillaires spécifiques, et 73 % déclarent
            rencontrer des difficultés à trouver des produits adaptés. Aux États-Unis, une étude
            relayée par *OTC Beauty Magazine* indique que 37 % des femmes aux cheveux crépus
            peinent à trouver un produit adapté, contre 13 % pour les cheveux lisses.

            Ce n'est pas qu'une question de disponibilité. McKinsey & Company identifie trois
            formes d'exclusion : des produits moins présents en rayon, des campagnes marketing
            où les consommateurs ne se reconnaissent pas, et une offre qui, même présente, reste
            difficile à évaluer sans essais coûteux et répétés.
            """
        )
        st.markdown(
            '<div class="cf-note">Chiffres cités à titre d\'illustration du contexte, tirés de '
            'sources tierces (Croda Beauty 2025, étude ak-a 2012, OTC Beauty Magazine, '
            'McKinsey &amp; Company). Les méthodologies et populations étudiées diffèrent d\'une '
            'étude à l\'autre : ces chiffres ne sont pas directement comparables entre eux.</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            '<div class="cf-section-kicker">THE SOLUTION</div>'
            '<div class="cf-section-title">CURLFIND</div>'
            '<div class="cf-section-desc">CURLFIND est une jeune entreprise Beauty Tech '
            'spécialisée dans la découverte intelligente de soins capillaires. Notre moteur de '
            'recommandation permet de trouver des produits à partir d\'une description, d\'une '
            'photo, ou des deux.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            An estimated 60 to 70% of the world's population has textured hair: wavy, curly
            or coily *(Croda Beauty, 2025)*. Yet for many, finding the right product remains an
            obstacle course.

            A 2012 ak-a study (816 respondents) found that 83% of Afro-French consumers report
            specific hair care needs, and 73% say they struggle to find suitable products. In
            the US, a study cited by *OTC Beauty Magazine* found that 37% of women with coily
            hair struggle to find a suitable product, versus 13% for straight hair.

            It isn't only about availability. McKinsey & Company identifies three forms of
            exclusion: products that are less present on shelves, marketing campaigns
            consumers don't recognize themselves in, and an offer that, even when present,
            remains hard to evaluate without costly trial and error.
            """
        )
        st.markdown(
            '<div class="cf-note">Figures cited for context only, from third-party sources '
            '(Croda Beauty 2025, ak-a study 2012, OTC Beauty Magazine, McKinsey &amp; Company). '
            'Methodologies and study populations differ: these figures are not directly '
            'comparable to one another.</div>',
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown(
            '<div class="cf-section-kicker">THE SOLUTION</div>'
            '<div class="cf-section-title">CURLFIND</div>'
            '<div class="cf-section-desc">CURLFIND is a young Beauty Tech company specialized '
            'in intelligent haircare discovery. Our recommendation engine helps you find '
            'products from a description, a photo, or both.</div>',
            unsafe_allow_html=True,
        )

    items = [
        ("▧", T["about_image"], T["about_image_desc"]),
        ("⌕", T["about_text"], T["about_text_desc"]),
        ("✧", T["about_hybrid"], T["about_hybrid_desc"]),
    ]
    for icon, title, desc in items:
        st.markdown(
            f'<div class="cf-mode-card" style="margin-bottom:1rem;">'
            f'<div class="cf-mode-icon">{icon}</div><h3>{title}</h3><p>{desc}</p></div>',
            unsafe_allow_html=True,
        )

    if lang == "FR":
        st.markdown(
            '<div class="cf-note">CURLFIND fournit des recommandations fondées sur une '
            'similarité de contenu (visuelle et textuelle) entre produits. Ces scores de '
            'similarité ne constituent ni un diagnostic capillaire, ni une garantie de '
            'compatibilité ou d\'efficacité pour un type de cheveux donné.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="cf-note">CURLFIND provides recommendations based on content '
            'similarity (visual and textual) between products. These similarity scores are '
            'neither a hair diagnosis nor a guarantee of compatibility or effectiveness for a '
            'given hair type.</div>',
            unsafe_allow_html=True,
        )
