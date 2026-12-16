"""Validation croisée en plis groupés, commune aux parties 2 (images) et 3 (texte).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.model_selection import StratifiedGroupKFold

from src.config import DATA_INTERIM, SEED
from src import comparison

__all__ = [
    "FOLDS_FILE",
    "CVResult",
    "cross_validate",
    "fold_view",
    "load_folds",
    "make_folds",
    "pool_per_class",
    "save_folds",
    "summarize_folds",
]

logger = logging.getLogger(__name__)

FOLDS_FILE = DATA_INTERIM / "folds.csv"
N_SPLITS = 5
UNLABELED = "__sans_label__"  # strate des lignes sans label exploitable (même convention que splits.py)
_REQUIRED = ("group_id", "label", "trainable", "split")

EmbeddingsOrBuilder = Mapping[str, "np.ndarray | sparse.spmatrix"] | Callable[
    [np.ndarray], Mapping[str, "np.ndarray | sparse.spmatrix"]
]


@dataclass(frozen=True)
class CVResult:
    """Résultats par pli : une ligne par (descripteur, variante, pli) ; colonne `fold`."""

    auc: pd.DataFrame
    precision: pd.DataFrame
    per_class: pd.DataFrame


def _check(table: pd.DataFrame) -> None:
    missing = [c for c in _REQUIRED if c not in table.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")


def make_folds(
    table: pd.DataFrame,
    *,
    n_splits: int = N_SPLITS,
    seed: int = SEED,
    pool_splits: Sequence[str] = ("train", "val"),
) -> pd.DataFrame:
    """Pli de chaque groupe, pour les lignes des splits `pool_splits` (le test est exclu).

    `table` : colonnes group_id, label, trainable, split (table du split, ou `aligned`).
    Renvoie un tableau (group_id, fold) avec un seul pli par groupe. Les lignes non entraînables
    (classe trop petite, « Unclassified »...) reçoivent un pli : elles ne sont jamais évaluées
    mais servent à ajuster centrage et vocabulaire quand elles ne sont pas dans le pli évalué.
    """
    _check(table)
    pool = table[table["split"].isin(pool_splits)]
    if pool.empty:
        raise ValueError(f"Aucune ligne dans les splits {tuple(pool_splits)}")
    if (pool.groupby("group_id")["split"].nunique() > 1).any():
        raise ValueError("Des groupes sont répartis sur plusieurs splits")
    strata = np.where(pool["trainable"], pool["label"].astype(str), UNLABELED)
    groups = pool["group_id"].to_numpy()
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold = np.full(len(pool), -1)
    for index, (_, held_out) in enumerate(splitter.split(np.zeros(len(pool)), strata, groups)):
        fold[held_out] = index
    folds = pd.DataFrame({"group_id": groups, "fold": fold}).drop_duplicates()
    if folds["group_id"].duplicated().any():  # ne doit jamais arriver (garantie de sklearn)
        raise RuntimeError("Un groupe est réparti sur plusieurs plis")
    return folds.sort_values("group_id").reset_index(drop=True)


def save_folds(folds: pd.DataFrame, path: Path = FOLDS_FILE) -> None:
    """Écrit le tableau des plis en CSV (crée le dossier au besoin)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    folds.to_csv(path, index=False)


def load_folds(path: Path = FOLDS_FILE) -> pd.DataFrame:
    """Relit les plis (colonnes group_id, fold)."""
    folds = pd.read_csv(path)
    if set(folds.columns) != {"group_id", "fold"} or folds["group_id"].duplicated().any():
        raise ValueError(f"{path} : attendu une ligne par groupe, colonnes group_id et fold")
    return folds


def fold_view(aligned: pd.DataFrame, folds: pd.DataFrame, fold: int) -> pd.DataFrame:
    """Copie de `aligned` où le pli `fold` est « val » et les autres plis « train ».

    Les lignes hors des plis (le test) gardent leur split d'origine : elles ne sont ni évaluées
    ni utilisées pour apprendre.
    """
    _check(aligned)
    row_fold = aligned["group_id"].map(folds.set_index("group_id")["fold"])
    view = aligned.copy()
    in_pool = row_fold.notna()
    view.loc[in_pool, "split"] = np.where(row_fold[in_pool] == fold, "val", "train")
    return view


def cross_validate(
    embeddings: EmbeddingsOrBuilder,
    aligned: pd.DataFrame,
    folds: pd.DataFrame,
    *,
    seed: int = SEED,
    variants: Sequence[str] = comparison.VARIANTS,
    k: int = 5,
    n_boot: int = 0,
) -> CVResult:
    """AUC de séparation, précision@k et AUC par classe, pli par pli.

    `embeddings` : soit un dictionnaire nom -> matrice (descripteurs gelés, calculés une fois),
    soit une fonction `build(train_mask)` qui renvoie ce dictionnaire en n'apprenant que sur les
    lignes `train_mask` (TF-IDF, Word2Vec...). Les matrices creuses sont évaluées en « raw » uniquement (le centrage est ignoré pour elles).
    `n_boot=0` : pas d'intervalle par pli (l'incertitude se lit sur l'écart entre plis).
    """
    _check(aligned)
    parts: dict[str, list[pd.DataFrame]] = {"auc": [], "precision": [], "per_class": []}
    for fold in sorted(folds["fold"].unique()):
        view = fold_view(aligned, folds, int(fold))
        train_mask = (view["split"] == "train").to_numpy()
        embs = embeddings(train_mask) if callable(embeddings) else embeddings
        logger.info("Pli %d : %d lignes évaluées", fold, int(((view["split"] == "val") & view["trainable"]).sum()))
        # Les matrices creuses (BoW, TF-IDF) ne se centrent pas : on les évalue en « raw » seulement.
        groups = [
            ({n: m for n, m in embs.items() if sparse.issparse(m)}, tuple(v for v in variants if v == "raw")),
            ({n: m for n, m in embs.items() if not sparse.issparse(m)}, tuple(variants)),
        ]
        for subset, subset_variants in groups:
            if not subset or not subset_variants:
                continue
            parts["auc"].append(
                comparison.compare_descriptors(subset, view, seed=seed, variants=subset_variants, n_boot=n_boot).assign(fold=int(fold))
            )
            parts["precision"].append(
                comparison.precision_at_k(subset, view, k=k, seed=seed, variants=subset_variants, n_boot=n_boot).assign(fold=int(fold))
            )
            parts["per_class"].append(
                comparison.per_class_separation(subset, view, variants=subset_variants).assign(fold=int(fold))
            )
    return CVResult(**{name: pd.concat(frames, ignore_index=True) for name, frames in parts.items()})


def summarize_folds(
    table: pd.DataFrame, value: str, *, by: Sequence[str] = ("descripteur", "variante")
) -> pd.DataFrame:
    """Moyenne, écart-type (entre plis), min, max et nombre de plis de la colonne `value`."""
    summary = (
        table.groupby(list(by))[value]
        .agg(moyenne="mean", ecart_type="std", min="min", max="max", n_plis="count")
        .reset_index()
    )
    return summary.sort_values(["variante", "moyenne"], ascending=[True, False], ignore_index=True)


def pool_per_class(per_class: pd.DataFrame) -> pd.DataFrame:
    """AUC par classe regroupée sur les plis : support total, AUC moyenne pondérée, écart entre plis.

    Pondération par le nombre de paires internes de chaque pli (un pli à 2 produits d'une classe
    pèse peu). Les plis sans paire interne (AUC indéfinie) sont ignorés et comptés à part.
    """
    rows = []
    for (name, variant, label), part in per_class.groupby(["descripteur", "variante", "classe"]):
        valid = part[part["auc"].notna() & (part["n_paires_intra"] > 0)]
        weights = valid["n_paires_intra"].to_numpy(dtype=float)
        rows.append(
            {
                "descripteur": name,
                "variante": variant,
                "classe": label,
                "support": int(part["support"].sum()),
                "auc": float(np.average(valid["auc"], weights=weights)) if len(valid) else np.nan,
                "auc_ecart_plis": float(valid["auc"].std()) if len(valid) > 1 else np.nan,
                "n_plis_valides": len(valid),
            }
        )
    return pd.DataFrame(rows)