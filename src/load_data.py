import logging
from pathlib import Path

import pandas as pd

from src.config import COLUMNS, PRICE_RANGES, RAW_FILE

logger = logging.getLogger(__name__)


def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    """Charge hair_product_2026.csv, vérifie le schéma et renomme les colonnes."""
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    df = pd.read_csv(path, encoding="utf-8-sig")  # utf-8-sig : le CSV a un BOM

    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")

    df = df.rename(columns=COLUMNS)[list(COLUMNS.values())]

    if not pd.api.types.is_numeric_dtype(df["price"]) or df["price"].isna().any():
        raise ValueError("La colonne 'price' doit être numérique et sans valeur manquante")
    unknown = set(df["price_range"].dropna()) - set(PRICE_RANGES)
    if unknown:
        raise ValueError(f"Valeurs inattendues dans price_range : {sorted(unknown)}")

    logger.info("Chargé %s : %d lignes, %d colonnes", path.name, *df.shape)
    return df