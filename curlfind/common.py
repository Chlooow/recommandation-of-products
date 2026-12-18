"""Code partagé par toutes les pages de l'app CURLFIND.
"""
from __future__ import annotations

import sys
import html
from pathlib import Path

import streamlit as st

CURLFIND_DIR = Path(__file__).resolve().parent
ROOT_DIR = CURLFIND_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

ASSETS_DIR = CURLFIND_DIR / "assets"

from src.partie4.report import ClientProfile, build_pdf, recommend_for_profile
from src.partie4.similarity import (
    build_index,
    encode_uploaded_image,
    filter_mask,
    load_image_extractor,
    search_by_image,
    search_by_text,
    search_combined,
)

__all__ = [
    "ASSETS_DIR",
    "ClientProfile",
    "build_pdf",
    "recommend_for_profile",
    "build_index",
    "encode_uploaded_image",
    "filter_mask",
    "load_image_extractor",
    "search_by_image",
    "search_by_text",
    "search_combined",
    "COPY",
    "init_session_state",
    "get_theme_colors",
    "inject_css",
    "get_index",
    "get_image_extractor",
    "get_filter_options",
    "tlabel",
    "safe_float",
    "format_price",
    "show_results",
    "store_results",
    "current_lang",
]

# ---------------------------------------------------------------------------
# Traductions
# ---------------------------------------------------------------------------

COPY = {
    "FR": {
        "nav": "NAVIGATION",
        "home": "Accueil",
        "discover": "Découvrir",
        "catalog": "Catalogue",
        "profile": "Mon profil",
        "about": "À propos",
        "appearance": "APPARENCE",
        "language": "Langue",
        "theme": "Thème",
        "light": "Clair",
        "dark": "Sombre",
        "hero_kicker": "VOTRE ESPACE BEAUTÉ PERSONNALISÉ",
        "hero_title_1": "Trouvez les produits",
        "hero_title_2": "faits pour vos boucles.",
        "hero_desc": "Une nouvelle façon de découvrir les soins capillaires, grâce à la recherche intelligente par image et par texte.",
        "start": "Commencer ma recherche",
        "profile_cta": "Rechercher selon mon profil",
        "explore": "Explorer le catalogue",
        "stat_products": "produits référencés",
        "stat_modes": "modes de recherche",
        "stat_languages": "langues de recherche",
        "ways_title": "Une recherche, trois possibilités",
        "ways_desc": "Choisissez la méthode qui correspond le mieux à votre besoin.",
        "text_mode": "Recherche textuelle",
        "image_mode": "Recherche visuelle",
        "hybrid_mode": "Recherche combinée",
        "text_desc": "Décrivez votre besoin, votre texture ou le résultat souhaité.",
        "image_desc": "Importez la photo d'un produit ou choisissez-en un dans le catalogue.",
        "hybrid_desc": "Combinez une photo et une description pour affiner les résultats.",
        "search_title": "Votre prochaine routine commence ici",
        "search_subtitle": "Décrivez ce que vous recherchez ou trouvez des produits visuellement similaires.",
        "mode": "TYPE DE RECHERCHE",
        "query": "Que recherchez-vous ?",
        "query_placeholder": "Ex. : crème nourrissante pour cheveux 4C secs et cassants",
        "image_source": "SOURCE DE L'IMAGE",
        "catalog_product": "Choisir un produit du catalogue",
        "upload_photo": "Importer une photo",
        "choose_product": "Sélectionner un produit",
        "upload_help": "Ajoutez une photo de produit (JPG ou PNG).",
        "combined_query": "Quel besoin souhaitez-vous privilégier ?",
        "combined_placeholder": "Ex. : hydratation, définition des boucles, anti-casse...",
        "weight": "ÉQUILIBRE IMAGE / TEXTE",
        "weight_help": "0 % privilégie le texte, 100 % privilégie l'image.",
        "image_weight": "Image",
        "text_weight": "Texte",
        "filters": "AFFINER LES RÉSULTATS",
        "number_results": "Nombre de résultats",
        "dedupe": "Masquer les doublons visuels",
        "dedupe_help": "Une seule fiche par photo de produit.",
        "hair_texture_filter": "Texture de cheveux",
        "hair_needs_filter": "Besoin capillaire",
        "all_textures": "Toutes les textures",
        "all_needs": "Tous les besoins",
        "run_search": "Trouver mes produits",
        "results": "Vos recommandations",
        "results_desc": "Les produits les plus proches de votre recherche.",
        "score": "Similarité",
        "view_product": "Voir le produit",
        "no_results": "Aucun résultat pour cette recherche.",
        "no_query": "Saisissez une recherche pour continuer.",
        "select_image": "Choisissez un produit ou importez une photo.",
        "encoding": "Analyse de votre image...",
        "searching": "Recherche des meilleures correspondances...",
        "catalog_title": "Le catalogue CURLFIND",
        "catalog_desc": "Parcourez les produits disponibles dans notre sélection.",
        "all_products": "Tous les produits",
        "brand": "Marque",
        "price": "Prix",
        "all_brands": "Toutes les marques",
        "all_prices": "Tous les prix",
        "showing": "produits affichés",
        "about_title": "Quand trouver le bon produit devient un parcours du combattant",
        "about_desc": "",
        "about_image": "Recherche par image",
        "about_image_desc": "Un ResNet50 fine-tuné compare les caractéristiques visuelles des images.",
        "about_text": "Recherche par texte",
        "about_text_desc": "Un encodeur multilingue E5-small représente les noms et descriptions des produits.",
        "about_hybrid": "Recherche combinée",
        "about_hybrid_desc": "Une fusion pondérée combine les deux scores de similarité.",
        "footer": "CURLFIND · YOUR HAIR DESERVES THE RIGHT MATCH. · Projet M2 Big Data par Chloé Makoundou",
        "photo_note": "La recherche visuelle compare les photos de produits du catalogue. Elle ne réalise pas un diagnostic capillaire à partir d'une photo de cheveux.",
        "empty_catalog": "Aucun produit ne correspond à ces filtres.",
        "search_again": "Modifier ma recherche",
        "profile_title": "Votre routine sur-mesure",
        "profile_desc": "Répondez à quelques questions : nous générons un PDF personnalisé avec vos 10 produits recommandés.",
        "profile_name": "Votre prénom",
        "profile_name_placeholder": "Ex. : Awa",
        "profile_problem": "Quelle est votre problématique capillaire ?",
        "profile_problem_placeholder": "Ex. : pousse des cheveux, frisottis, cuir chevelu sec...",
        "profile_texture": "Votre texture de cheveux",
        "profile_needs": "Votre besoin principal",
        "profile_budget": "Votre budget",
        "no_preference": "Pas de préférence",
        "profile_top3": "Les 3 produits faits pour {prenom}",
        "profile_top10": "Les 10 produits faits pour {prenom}",
        "profile_see_more": "Voir les 10 recommandations",
        "profile_generate": "Voir mes recommandations",
        "profile_missing": "Indiquez au moins votre prénom et votre problématique.",
        "profile_building": "Préparation de votre routine...",
        "profile_ready": "Votre PDF est prêt !",
        "profile_download": "Télécharger mon PDF",
        "profile_note": "Les recommandations sont fondées sur une similarité de contenu (texte/image) et ne remplacent pas un diagnostic capillaire professionnel.",
    },
    "EN": {
        "nav": "NAVIGATION",
        "home": "Home",
        "discover": "Discover",
        "catalog": "Catalog",
        "profile": "My profile",
        "about": "About",
        "appearance": "APPEARANCE",
        "language": "Language",
        "theme": "Theme",
        "light": "Light",
        "dark": "Dark",
        "hero_kicker": "YOUR PERSONALIZED HAIRCARE SPACE",
        "hero_title_1": "Find products",
        "hero_title_2": "made for your curls.",
        "hero_desc": "A smarter way to discover haircare, with intelligent image and text search.",
        "start": "Start my search",
        "profile_cta": "Search by my profile",
        "explore": "Explore the catalog",
        "stat_products": "products in catalog",
        "stat_modes": "search modes",
        "stat_languages": "search languages",
        "ways_title": "One goal, three ways to search",
        "ways_desc": "Choose the method that best matches what you are looking for.",
        "text_mode": "Text search",
        "image_mode": "Visual search",
        "hybrid_mode": "Combined search",
        "text_desc": "Describe your hair needs, texture or desired result.",
        "image_desc": "Upload a product photo or select one from the catalog.",
        "hybrid_desc": "Combine a photo and a description to refine your results.",
        "search_title": "Your next haircare match starts here",
        "search_subtitle": "Describe what you need or find visually similar products.",
        "mode": "SEARCH TYPE",
        "query": "What are you looking for?",
        "query_placeholder": "E.g. nourishing cream for dry, brittle 4C hair",
        "image_source": "IMAGE SOURCE",
        "catalog_product": "Choose a catalog product",
        "upload_photo": "Upload a photo",
        "choose_product": "Select a product",
        "upload_help": "Add a product photo (JPG or PNG).",
        "combined_query": "What would you like to prioritize?",
        "combined_placeholder": "E.g. moisture, curl definition, breakage...",
        "weight": "IMAGE / TEXT BALANCE",
        "weight_help": "0% prioritizes text, 100% prioritizes the image.",
        "image_weight": "Image",
        "text_weight": "Text",
        "filters": "REFINE YOUR RESULTS",
        "number_results": "Number of results",
        "dedupe": "Hide visual duplicates",
        "dedupe_help": "Only one product card per image.",
        "hair_texture_filter": "Hair texture",
        "hair_needs_filter": "Hair need",
        "all_textures": "All textures",
        "all_needs": "All needs",
        "run_search": "Find my products",
        "results": "Your recommendations",
        "results_desc": "The closest products to your search.",
        "score": "Similarity",
        "view_product": "View product",
        "no_results": "No results for this search.",
        "no_query": "Enter a search query to continue.",
        "select_image": "Choose a product or upload a photo.",
        "encoding": "Analyzing your image...",
        "searching": "Finding your best matches...",
        "catalog_title": "The CURLFIND catalog",
        "catalog_desc": "Explore the products in our selection.",
        "all_products": "All products",
        "brand": "Brand",
        "price": "Price",
        "all_brands": "All brands",
        "all_prices": "All prices",
        "showing": "products displayed",
        "about_title": "When finding the right product becomes an obstacle course",
        "about_desc": "",
        "about_image": "Image search",
        "about_image_desc": "A fine-tuned ResNet50 compares visual image features.",
        "about_text": "Text search",
        "about_text_desc": "A multilingual E5-small encoder represents product names and descriptions.",
        "about_hybrid": "Combined search",
        "about_hybrid_desc": "A weighted late fusion combines both similarity scores.",
        "footer": "CURLFIND · YOUR HAIR DESERVES THE RIGHT MATCH. · M2 Big Data project by Chloé Makoundou",
        "photo_note": "Visual search compares product photos from the catalog. It does not diagnose hair characteristics from a hair photo.",
        "empty_catalog": "No products match these filters.",
        "search_again": "Edit my search",
        "profile_title": "Your tailor-made routine",
        "profile_desc": "Answer a few questions: we generate a personalized PDF with your 10 recommended products.",
        "profile_name": "Your first name",
        "profile_name_placeholder": "E.g. Awa",
        "profile_problem": "What is your hair concern?",
        "profile_problem_placeholder": "E.g. hair growth, frizz, dry scalp...",
        "profile_texture": "Your hair texture",
        "profile_needs": "Your main need",
        "profile_budget": "Your budget",
        "no_preference": "No preference",
        "profile_top3": "The 3 products made for {prenom}",
        "profile_top10": "The 10 products made for {prenom}",
        "profile_see_more": "See all 10 recommendations",
        "profile_generate": "See my recommendations",
        "profile_missing": "Please fill in at least your first name and your concern.",
        "profile_building": "Building your routine...",
        "profile_ready": "Your PDF is ready!",
        "profile_download": "Download my PDF",
        "profile_note": "Recommendations are based on content similarity (text/image) and do not replace professional hair advice.",
    },
}


def current_lang() -> str:
    return st.session_state.cf_language


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def init_session_state() -> None:
    defaults = {
        "cf_theme": "Dark",
        "cf_language": "FR",
        "cf_page": "Accueil",
        "cf_results": None,
        "cf_last_mode": None,
        "cf_last_query": "",
        "cf_pdf_path": None,
        "cf_profile_results": None,
        "cf_profile": None,
        "cf_profile_expanded": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ---------------------------------------------------------------------------
# Thème / CSS
# ---------------------------------------------------------------------------

def get_theme_colors(dark: bool) -> dict:
    if dark:
        return {
            "bg": "#211915", "panel": "#30241E", "panel2": "#3B2D25",
            "text": "#F5EFE6", "muted": "#B9A99D", "accent": "#B86F52",
            "accent_hover": "#C98565", "line": "#514037", "input": "#3B2D25",
            "soft": "#D8C3AD", "card": "#30241E", "shadow": "rgba(0,0,0,.20)",
        }
    return {
        "bg": "#F5EFE6", "panel": "#FFFFFF", "panel2": "#EDE2D6",
        "text": "#493126", "muted": "#806B5D", "accent": "#A85F43",
        "accent_hover": "#914E36", "line": "#DDCDBD", "input": "#FFFFFF",
        "soft": "#806B5D", "card": "#FFFFFF", "shadow": "rgba(73,49,38,.08)",
    }

def inject_css(C: dict) -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:ital,wght@0,500;0,600;0,700;1,500;1,600&display=swap');

        :root {{
            --cf-bg: {C['bg']};
            --cf-panel: {C['panel']};
            --cf-panel2: {C['panel2']};
            --cf-text: {C['text']};
            --cf-muted: {C['muted']};
            --cf-accent: {C['accent']};
            --cf-accent-hover: {C['accent_hover']};
            --cf-line: {C['line']};
            --cf-input: {C['input']};
            --cf-soft: {C['soft']};
            --cf-card: {C['card']};
            --cf-shadow: {C['shadow']};
        }}

        html, body, [class*="css"] {{
            font-family: 'DM Sans', sans-serif;
        }}
        .stApp {{
            background: var(--cf-bg);
            color: var(--cf-text);
        }}
        [data-testid="stHeader"] {{
            background: transparent;
        }}
        [data-testid="stSidebar"] {{
            background: var(--cf-panel);
            border-right: 1px solid var(--cf-line);
        }}
        [data-testid="stSidebar"] > div:first-child {{
            padding-top: 1.5rem;
        }}
        .block-container {{
            max-width: 1440px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }}
        h1, h2, h3 {{
            color: var(--cf-text) !important;
            letter-spacing: -.025em;
        }}
        h1, h2 {{
            font-family: 'Playfair Display', serif !important;
        }}
        p, label, .stMarkdown, [data-testid="stCaptionContainer"] {{
            color: var(--cf-text);
        }}
        [data-testid="stCaptionContainer"] p {{
            color: var(--cf-muted) !important;
        }}
        .cf-logo {{
            font-family: 'Playfair Display', serif;
            color: var(--cf-text);
            font-size: 1.75rem;
            font-weight: 700;
            letter-spacing: .06em;
            margin: .25rem 0 0;
        }}
        .cf-logo span {{ color: var(--cf-accent); }}
        .cf-tagline {{
            color: var(--cf-muted);
            text-transform: uppercase;
            letter-spacing: .16em;
            font-size: .62rem;
            margin-top: .2rem;
            text-align: center;
        }}
        .cf-kicker {{
            color: var(--cf-accent);
            font-size: .70rem;
            font-weight: 700;
            letter-spacing: .17em;
            text-transform: uppercase;
            margin-bottom: .7rem;
        }}
        .cf-hero {{
            background:
                radial-gradient(circle at 88% 18%, rgba(184,111,82,.24), transparent 28%),
                linear-gradient(125deg, var(--cf-panel) 0%, var(--cf-panel2) 100%);
            border: 1px solid var(--cf-line);
            border-radius: 26px;
            padding: clamp(2rem, 5vw, 4.2rem);
            min-height: 280px;
            box-shadow: 0 18px 50px var(--cf-shadow);
            position: relative;
            overflow: hidden;
        }}
        .cf-hero-text {{
            position: relative;
            z-index: 1;
            max-width: 680px;
        }}
        .cf-hero h1 {{
            font-family: 'Playfair Display', serif !important;
            font-size: clamp(2.3rem, 4vw, 3.6rem) !important;
            line-height: 1.08;
            margin: 0 0 1rem 0;
        }}
        .cf-hero h1 em {{
            color: var(--cf-accent);
            font-weight: 500;
        }}
        .cf-hero p {{
            max-width: 560px;
            color: var(--cf-muted);
            font-size: 1.0rem;
            line-height: 1.7;
        }}
        .cf-hero-photo img {{
            border-radius: 22px;
            box-shadow: 0 18px 50px var(--cf-shadow);
        }}
        .cf-stat {{
            background: var(--cf-panel);
            border: 1px solid var(--cf-line);
            border-radius: 16px;
            padding: 1rem 1.1rem;
        }}
        .cf-stat strong {{
            display: block;
            color: var(--cf-text);
            font-family: 'Playfair Display', serif;
            font-size: 1.7rem;
        }}
        .cf-stat span {{
            color: var(--cf-muted);
            font-size: .76rem;
        }}
        .cf-section-kicker {{
            color: var(--cf-accent);
            font-size: .68rem;
            letter-spacing: .15em;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: .35rem;
        }}
        .cf-section-title {{
            color: var(--cf-text);
            font-family: 'Playfair Display', serif;
            font-size: 2rem;
            margin: 0;
        }}
        .cf-section-desc {{
            color: var(--cf-muted);
            margin-top: .25rem;
            margin-bottom: 1rem;
        }}
        .cf-mode-card {{
            background: var(--cf-panel);
            border: 1px solid var(--cf-line);
            border-radius: 18px;
            padding: 1.25rem;
            min-height: 165px;
            box-shadow: 0 8px 26px var(--cf-shadow);
        }}
        .cf-mode-icon {{
            width: 42px; height: 42px;
            display: grid; place-items: center;
            background: var(--cf-panel2);
            border-radius: 13px;
            color: var(--cf-accent);
            font-size: 1.2rem;
            margin-bottom: .9rem;
        }}
        .cf-mode-card h3 {{
            font-family: 'DM Sans', sans-serif !important;
            font-size: 1rem !important;
            font-weight: 700;
            margin: 0 0 .4rem;
        }}
        .cf-mode-card p {{
            color: var(--cf-muted);
            font-size: .84rem;
            line-height: 1.55;
            margin: 0;
        }}
        .cf-panel {{
            background: var(--cf-panel);
            border: 1px solid var(--cf-line);
            border-radius: 20px;
            padding: 1.35rem;
        }}
        .cf-product {{
            background: var(--cf-card);
            border: 1px solid var(--cf-line);
            border-radius: 16px;
            padding: .85rem;
            min-height: 128px;
            box-shadow: 0 8px 24px var(--cf-shadow);
        }}
        .cf-product-name {{
            color: var(--cf-text);
            font-weight: 700;
            line-height: 1.35;
            font-size: .92rem;
            margin: .2rem 0 .35rem;
        }}
        .cf-product-meta {{
            color: var(--cf-muted);
            font-size: .77rem;
            line-height: 1.45;
        }}
        .cf-price {{
            color: var(--cf-accent);
            font-weight: 700;
            font-size: .95rem;
            margin-top: .5rem;
        }}
        .cf-score {{
            display: inline-block;
            border: 1px solid var(--cf-line);
            background: var(--cf-panel2);
            color: var(--cf-text);
            border-radius: 999px;
            padding: .22rem .55rem;
            font-size: .68rem;
            font-weight: 700;
            margin-top: .55rem;
        }}
        .cf-note {{
            color: var(--cf-muted);
            background: var(--cf-panel2);
            border-left: 3px solid var(--cf-accent);
            border-radius: 8px;
            padding: .8rem 1rem;
            font-size: .78rem;
            line-height: 1.5;
        }}
        .cf-stat-source {{
            color: var(--cf-muted);
            font-size: .65rem;
            margin-top: .2rem;
            display: block;
        }}
        .cf-footer {{
            border-top: 1px solid var(--cf-line);
            margin-top: 3rem;
            padding-top: 1.2rem;
            color: var(--cf-muted);
            text-align: center;
            font-size: .65rem;
            letter-spacing: .1em;
        }}
        div.stButton > button,
        div[data-testid="stDownloadButton"] > button,
        div[data-testid="stLinkButton"] a {{
            background: var(--cf-accent);
            color: #fff !important;
            border: 1px solid var(--cf-accent);
            border-radius: 11px;
            padding: .62rem 1.15rem;
            font-weight: 700;
            min-height: 2.8rem;
            transition: all .2s ease;
        }}
        div.stButton > button:hover,
        div[data-testid="stDownloadButton"] > button:hover,
        div[data-testid="stLinkButton"] a:hover {{
            background: var(--cf-accent-hover);
            border-color: var(--cf-accent-hover);
            color: #fff !important;
            transform: translateY(-1px);
        }}
        div.stButton > button:disabled {{
            background: var(--cf-panel2);
            color: var(--cf-muted) !important;
            border-color: var(--cf-line);
        }}
        div[data-testid="stTextInput"] input,
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
        div[data-testid="stFileUploader"] section {{
            background: var(--cf-input);
            border-color: var(--cf-line);
            border-radius: 11px;
            color: var(--cf-text);
        }}
        div[data-baseweb="select"] span {{
            color: var(--cf-text) !important;
        }}
        div[data-baseweb="popover"] ul[role="listbox"],
        div[data-baseweb="menu"] {{
            background: var(--cf-panel) !important;
            border: 1px solid var(--cf-line);
        }}
        div[data-baseweb="popover"] li,
        div[data-baseweb="menu"] li {{
            background: var(--cf-panel) !important;
            color: var(--cf-text) !important;
        }}
        div[data-baseweb="popover"] li:hover,
        div[data-baseweb="menu"] li:hover {{
            background: var(--cf-panel2) !important;
        }}
        div[data-testid="stRadio"] label,
        div[data-testid="stCheckbox"] label {{
            color: var(--cf-text) !important;
        }}
        div[data-testid="stSlider"] [data-baseweb="slider"] {{
            padding-top: .4rem;
        }}
        hr {{
            border-color: var(--cf-line);
        }}
        .stTabs [data-baseweb="tab-list"] {{
            gap: .5rem;
            border-bottom: 1px solid var(--cf-line);
        }}
        .stTabs [data-baseweb="tab"] {{
            color: var(--cf-muted);
        }}
        @media (max-width: 700px) {{
            .block-container {{ padding: 1rem 1rem 2rem; }}
            .cf-hero {{ padding: 1.6rem; min-height: 280px; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Moteur (cache)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_index():
    return build_index()


@st.cache_resource(show_spinner=False)
def get_image_extractor():
    return load_image_extractor()


@st.cache_data(show_spinner=False)
def get_filter_options(_catalog, column):
    values = set()
    for cell in _catalog[column].dropna():
        values.update(v.strip() for v in str(cell).split(";") if v.strip())
    return sorted(values)


# ---------------------------------------------------------------------------
# Petits utilitaires
# ---------------------------------------------------------------------------

def tlabel(text: str) -> str:
    return html.escape(str(text or ""))


def safe_float(value, default=None):
    try:
        if value is None:
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def format_price(value, lang: str) -> str:
    number = safe_float(value)
    if number is None:
        return "-"
    return f"{number:.2f} €" if lang == "FR" else f"€{number:.2f}"


def show_results(results, T: dict, lang: str, heading: str | None = None) -> None:
    if results is None or results.empty:
        st.info(T["no_results"])
        return

    st.markdown(
        f'<div class="cf-section-kicker">CURLFIND MATCHES</div>'
        f'<div class="cf-section-title">{tlabel(heading or T["results"])}</div>'
        f'<div class="cf-section-desc">{tlabel(T["results_desc"])}</div>',
        unsafe_allow_html=True,
    )

    cols_per_row = 4
    for start in range(0, len(results), cols_per_row):
        cols = st.columns(cols_per_row, gap="medium")
        batch = results.iloc[start:start + cols_per_row]
        for col, (_, row) in zip(cols, batch.iterrows()):
            with col:
                image_url = row.get("image_url")
                if isinstance(image_url, str) and image_url.strip():
                    try:
                        st.image(image_url, use_container_width=True)
                    except Exception:
                        st.markdown(
                            '<div class="cf-panel" style="height:180px;display:grid;place-items:center;">'
                            'Image unavailable</div>',
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown(
                        '<div class="cf-panel" style="height:180px;display:grid;place-items:center;">'
                        'CURLFIND</div>',
                        unsafe_allow_html=True,
                    )

                name = tlabel(row.get("name", "Product"))
                brand = tlabel(row.get("brand", ""))
                price = format_price(row.get("price"), lang)
                score = safe_float(row.get("score"))
                score_label = f'{T["score"]} · {score:.3f}' if score is not None else ""
                st.markdown(
                    f'<div class="cf-product">'
                    f'<div class="cf-product-name">{name}</div>'
                    f'<div class="cf-product-meta">{brand}</div>'
                    f'<div class="cf-price">{tlabel(price)}</div>'
                    f'<span class="cf-score">{tlabel(score_label)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
                product_url = row.get("product_url")
                if isinstance(product_url, str) and product_url.startswith(("http://", "https://")):
                    st.link_button(T["view_product"], product_url, use_container_width=True)


def store_results(results, mode_name, query_text=""):
    st.session_state.cf_results = results
    st.session_state.cf_last_mode = mode_name
    st.session_state.cf_last_query = query_text