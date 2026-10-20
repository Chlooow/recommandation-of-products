from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "intermediate"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_MODELS = ROOT / "models"
IMAGES_DIR = ROOT / "data" / "images"

FIGURES_DIR = ROOT / "reports" / "figures"

RAW_FILE = DATA_RAW / "produits_cheveux_afro_2026-10-03.xlsx"
SEED = 42

# nom d'origine -> nom de travail
COLUMNS = {
    "Nom du produit": "name",
    "Marque": "brand",
    "Volume/poids": "volume",
    "Prix(Euro)": "price",
    "Prix au litre": "price_per_liter",
    "Gamme de prix": "price_range",
    "categorie de produit": "category",
    "Type de produit": "product_type",
    "type de cheveux ciblés": "hair_type",
    "promo": "promo",
    "disponibilité": "availability",
    "note_client": "rating",
    "product_url": "product_url",
    "image_url": "image_url",
    "description": "description",
    "date_scraping": "scraping_date",
}