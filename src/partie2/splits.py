""" Groupes de variantes et split train/val/test"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold

from src.config import EXCLUDED_LABELS, MIN_CLASS_SIZE, SEED, SPLIT_FILE, SPLIT_RATIOS

__all__ = [
    "assign_splits",
    "build_groups",
    "build_split_table",
    "group_label_table",
    "image_hash",
    "load_split",
    "normalize_text",
    "product_key",
    "save_split",
    "strip_size",
    "validate_split",
]

logger = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "val", "test")
N_BUCKETS = 20  # plis de 5 % : 14 / 3 / 3 plis donnent 70 / 15 / 15
UNLABELED = "__sans_label__"  # strate des groupes sans label exploitable

# Formats et tailles retirés du nom pour regrouper les variantes d'un même produit.
_SIZE_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?\s*(?:ml|cl|l|g|kg|oz|fl\.?\s*oz)\b"
    r"|\b(?:full|travel|mini|trial|sample)\s*size\b"
    r"|\b(?:packet|sachet)\b"
)


def _ascii_lower(value: str) -> str:
    return unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode().lower()


def normalize_text(value: object) -> str:
    """Minuscules, sans accents ni ponctuation, espaces unifiés ('' si valeur manquante)."""
    if not isinstance(value, str):
        return ""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", _ascii_lower(value)).split())


def strip_size(name: object) -> str:
    """Nom normalisé, sans taille ni format ('250ml', '2 oz', 'Travel Size', 'Packet'...)."""
    if not isinstance(name, str):
        return ""
    return normalize_text(_SIZE_RE.sub(" ", _ascii_lower(name)))


def product_key(brand: object, name: object) -> str | None:
    """Clé « marque|nom sans taille ». None si le nom est vide (une clé vide ne relie rien)."""
    stripped = strip_size(name)
    if not stripped:
        return None
    return f"{normalize_text(brand)}|{stripped}"


def image_hash(url: object, path_for: Callable[[str], Path | str]) -> str | None:
    """MD5 du fichier image en cache (None si URL manquante ou image absente du cache)."""
    if not isinstance(url, str):
        return None
    try:
        data = Path(path_for(url)).read_bytes()
    except OSError:
        logger.debug("Image absente du cache : %s", url)
        return None
    return hashlib.md5(data, usedforsecurity=False).hexdigest()


def build_groups(keys: pd.DataFrame) -> np.ndarray:
    """Identifiant de groupe par ligne : composantes connexes des clés partagées.

    Deux lignes sont dans le même groupe si elles partagent une valeur sur une colonne de
    `keys`, directement ou par transitivité (A~B par le nom, B~C par l'image => A, B, C).
    Une clé manquante (None / NaN) ne relie aucune ligne.
    """
    n_rows = len(keys)
    sources, targets = [], []
    for column in keys.columns:
        codes, _ = pd.factorize(keys[column])  # -1 pour les valeurs manquantes
        positions = np.flatnonzero(codes >= 0)
        first = pd.Series(positions).groupby(codes[positions]).transform("min").to_numpy()
        sources.append(positions)
        targets.append(first)
    if not sources:
        return np.arange(n_rows)
    rows, cols = np.concatenate(sources), np.concatenate(targets)
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_rows, n_rows))
    return connected_components(graph, directed=False)[1]


def group_label_table(
    groups: np.ndarray,
    labels: Sequence[object],
    min_class_size: int = MIN_CLASS_SIZE,
    excluded_labels: Sequence[str] = EXCLUDED_LABELS,
) -> pd.DataFrame:
    """Un label par groupe, plus l'indicateur `trainable` (index = group_id).

    - un groupe aux labels contradictoires reçoit label=None et conflict=True ;
    - `trainable` est faux pour : label manquant ou en conflit, label exclu (ex. Unclassified),
      classe de moins de `min_class_size` groupes.
    Les groupes non entraînables restent dans le split et gardent leur embedding.
    """
    frame = pd.DataFrame({"group_id": groups, "label": list(labels)})
    labelled = frame.dropna(subset=["label"])
    n_distinct = labelled.groupby("group_id")["label"].nunique()
    first_label = labelled.groupby("group_id")["label"].first()

    table = pd.DataFrame(index=pd.Index(np.unique(groups), name="group_id"))
    table["conflict"] = (n_distinct > 1).reindex(table.index, fill_value=False).astype(bool)
    table["label"] = first_label.where(n_distinct == 1).reindex(table.index)

    n_conflicts = int(table["conflict"].sum())
    if n_conflicts:
        logger.warning("%d groupe(s) à labels contradictoires, exclus du classifieur", n_conflicts)

    sizes = table["label"].value_counts()  # nombre de groupes par classe
    small = sorted(str(label) for label in sizes[sizes < min_class_size].index)
    if small:
        logger.info("Classes sous %d groupes (exclues du classifieur) : %s", min_class_size, small)

    long_enough = table["label"].map(sizes).ge(min_class_size)
    table["trainable"] = (
        table["label"].notna() & ~table["label"].isin(list(excluded_labels)) & long_enough
    )
    return table


def assign_splits(
    groups: np.ndarray,
    strata: Sequence[object],
    ratios: Sequence[float] = SPLIT_RATIOS,
    seed: int = SEED,
    n_buckets: int = N_BUCKETS,
) -> np.ndarray:
    """Nom du split ('train'/'val'/'test') par ligne, sans jamais séparer un groupe.

    Les lignes sont réparties en `n_buckets` plis par StratifiedGroupKFold (groupes
    respectés, strates équilibrées), puis les plis sont attribués dans l'ordre :
    avec 20 plis, (0.70, 0.15, 0.15) donne 14 plis train, 3 val, 3 test.
    """
    counts = np.asarray(ratios, dtype=float) * n_buckets
    if len(ratios) != len(SPLIT_NAMES) or not np.isclose(sum(ratios), 1.0):
        raise ValueError(f"Il faut 3 ratios de somme 1, reçu : {tuple(ratios)}")
    if not np.allclose(counts, np.round(counts)):
        raise ValueError(f"Les ratios {tuple(ratios)} ne tombent pas sur {n_buckets} plis entiers")

    n_train, n_val = int(round(counts[0])), int(round(counts[1]))
    splitter = StratifiedGroupKFold(n_splits=n_buckets, shuffle=True, random_state=seed)
    folds = np.empty(len(groups), dtype=int)
    for fold, (_, held_out) in enumerate(splitter.split(np.zeros(len(groups)), strata, groups)):
        folds[held_out] = fold
    return np.array(SPLIT_NAMES)[np.searchsorted([n_train, n_train + n_val], folds, side="right")]


def validate_split(table: pd.DataFrame) -> None:
    """Lève ValueError si un groupe est réparti sur plusieurs splits (fuite entre variantes)."""
    per_group = table.groupby("group_id")["split"].nunique()
    leaking = per_group[per_group > 1]
    if not leaking.empty:
        raise ValueError(f"{len(leaking)} groupe(s) présents dans plusieurs splits")


def build_split_table(
    df: pd.DataFrame,
    *,
    path_for: Callable[[str], Path | str],
    label_col: str = "category_2",
    brand_col: str = "brand",
    name_col: str = "name",
    image_col: str = "image_url",
    id_cols: Sequence[str] = ("product_url", "image_url"),
    ratios: Sequence[float] = SPLIT_RATIOS,
    min_class_size: int = MIN_CLASS_SIZE,
    excluded_labels: Sequence[str] = EXCLUDED_LABELS,
    seed: int = SEED,
    n_buckets: int = N_BUCKETS,
) -> pd.DataFrame:
    """Table du split : une ligne par offre, avec group_id, label, trainable et split.

    `path_for` associe une URL d'image à son fichier en cache (ex. `ImageCache.path_for`).
    Les lignes de même `image_url` ont le même fichier, donc le même groupe, donc le même split :
    on peut relier les embeddings (indexés par URL) au split sans ambiguïté.
    """
    product_keys = [
        product_key(brand, name) for brand, name in zip(df[brand_col], df[name_col], strict=True)
    ]
    keys = pd.DataFrame(
        {
            "product": product_keys,
            "image": [image_hash(url, path_for) for url in df[image_col]],
        }
    )
    groups = build_groups(keys)
    table = group_label_table(groups, df[label_col].to_numpy(), min_class_size, excluded_labels)

    row_label = table["label"].loc[groups].to_numpy()
    row_trainable = table["trainable"].loc[groups].to_numpy()
    strata = np.where(row_trainable, row_label, UNLABELED)

    result = df[list(id_cols)].copy()
    result["group_id"] = groups
    result["label"] = row_label
    result["trainable"] = row_trainable
    result["split"] = assign_splits(groups, strata, ratios, seed, n_buckets)
    validate_split(result)

    logger.info("Split (lignes) : %s", result["split"].value_counts().to_dict())
    return result


def save_split(table: pd.DataFrame, path: Path = SPLIT_FILE) -> None:
    """Écrit la table du split en CSV (crée le dossier au besoin)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def load_split(path: Path = SPLIT_FILE) -> pd.DataFrame:
    """Relit la table du split et vérifie ses colonnes et l'absence de fuite entre groupes."""
    table = pd.read_csv(path)
    missing = {"group_id", "label", "trainable", "split"} - set(table.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {path} : {sorted(missing)}")
    validate_split(table)
    return table