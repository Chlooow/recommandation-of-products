from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_INTERIM = ROOT / "data" / "intermediate"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_MODELS = ROOT / "models"
IMAGES_DIR = ROOT / "data" / "images"

REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = ROOT / "reports" / "figures"

RAW_FILE = DATA_RAW / "hair_product_2026.csv"
SEED = 42

# ------------DESCRIPTEURS DES IMAGES
# split train / val / test
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train, val, test
MIN_CLASS_SIZE = 30                # groupes minimum pour qu'une classe soit apprise et évaluée
EXCLUDED_LABELS = ("Unclassified",)
SPLIT_FILE = DATA_INTERIM / "split.csv"

# CNN from scratch (partie 2, deep learning)
SCRATCH_IMAGE_SIZE = 128   # côté (px) des images en entrée du réseau
SCRATCH_EMBED_DIM = 128    # dimension de l'embedding (couche avant le classifieur)
SCRATCH_BATCH_SIZE = 64
SCRATCH_EPOCHS = 60
SCRATCH_LR = 1e-3
SCRATCH_WEIGHT_DECAY = 1e-4
SCRATCH_DROPOUT = 0.3
SCRATCH_PATIENCE = 10      # epochs sans gain de macro-F1 (validation) avant l'arrêt anticipé
SCRATCH_NUM_WORKERS = 0    # 0 : sûr sous Windows ; 2 est possible sur Colab
SCRATCH_CHECKPOINT_DIR = DATA_MODELS / "scratch"

EMBEDDINGS_DIR = DATA_PROCESSED / "embeddings"

# fine-tuning
# PROBE_C_GRID = (0.1, 1.0, 10.0, 100.0)
PROBE_C_GRID = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
FINETUNE_UNFREEZE = ("layer4",)   # blocs de ResNet50 dégelés (en plus de la tête)
FINETUNE_BATCH_SIZE = 32
FINETUNE_EPOCHS = 15
FINETUNE_LR_HEAD = 1e-3           # tête neuve : apprentissage rapide
FINETUNE_LR_BACKBONE = 1e-4       # layer4 pré-entraîné : modifié doucement
FINETUNE_WEIGHT_DECAY = 1e-4
FINETUNE_DROPOUT = 0.3
FINETUNE_PATIENCE = 5             # epochs sans gain de macro-F1 (validation) avant l'arrêt
FINETUNE_NUM_WORKERS = 0          # 0 : sûr sous Windows
FINETUNE_CHECKPOINT_DIR = DATA_MODELS / "finetune"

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
