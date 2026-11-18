from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "intermediate"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_MODELS = ROOT / "models"
IMAGES_DIR = ROOT / "data" / "images"

FIGURES_DIR = ROOT / "reports" / "figures"

RAW_FILE = DATA_RAW / "hair_product_2026.csv"
SEED = 42

# EMBEDDINGS_DIR = DATA_PROCESSED / "embeddings"

# nom dans le CSV -> nom de travail
COLUMNS = {
    "name": "name",
    "brand": "brand",
    "price": "price",
    "price_range": "price_range",
    "Category1_product": "category_1",
    "Category2_product": "category_2",
    "Category3_product": "category_3",
    "hair_texture": "hair_texture",
    "hair_needs": "hair_needs",
    "product_url": "product_url",
    "image_url": "image_url",
    "description": "description",
}

# valeurs attendues (utilisées pour valider le chargement)
PRICE_RANGES = ("affordable", "mid-range", "luxury")

# hair_texture et hair_needs peuvent contenir plusieurs valeurs : "Kinky; Curly"
MULTI_VALUE_COLUMNS = ("hair_texture", "hair_needs")
MULTI_VALUE_SEP = ";"

IMAGE_CACHE_SIZE = 256  # côté (px) des images carrées mises en cache sur disque
MODEL_INPUT_SIZE = 224  # côté (px) attendu par ResNet, EfficientNet-B0 et CLIP ViT-B/32
