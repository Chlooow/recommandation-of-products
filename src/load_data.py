import logging
from pathlib import Path

import pandas as pd

from src.config import COLUMNS, RAW_FILE

logger = logging.getLogger(__name__)

def load_raw(path: Path = RAW_FILE) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")
    df = pd.read_excel(path)
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes : {sorted(missing)}")
    df = df.rename(columns=COLUMNS)[list(COLUMNS.values())]
    logger.info("Chargé %s : %d lignes, %d colonnes", path.name, *df.shape)
    return df