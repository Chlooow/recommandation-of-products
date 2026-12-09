"""Comparaison des descripteurs : cohérence intra-classe et séparation inter-classe.

Pour chaque descripteur, on regarde si deux produits de MÊME catégorie (`category_2`) sont plus
proches que deux produits de catégories DIFFÉRENTES. Deux mesures :

- distances cosinus moyennes intra-classe et inter-classe (descriptif : leur échelle dépend du
  descripteur, donc elles ne se comparent pas d'un descripteur à l'autre) ;
- AUC de séparation : probabilité qu'une paire de même classe soit plus similaire qu'une paire
  de classes différentes. 0,5 = hasard, 1 = séparation parfaite. Elle ne dépend pas de l'échelle
  des similarités, donc elle permet de classer les descripteurs.

Règles de validité :
- les paires de variantes d'un même produit (même `group_id`) sont exclues, sinon la cohérence
  intra-classe est gonflée par des quasi-doublons ;
- la population est un split précis (validation par défaut) : le CNN scratch et le ResNet50
  fine-tuné ont vu les étiquettes du train, seule la validation est équitable pour tous. Elle a
  servi à choisir le meilleur epoch de ces deux modèles : leurs scores restent légèrement
  optimistes. Le test n'est pas lu ici ;
- la variante « centrée » soustrait la moyenne calculée sur les images de TRAIN uniquement.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.partie2.base import l2_normalize

__all__ = [
    "center_embeddings",
    "compare_descriptors",
    "nearest_neighbors",
    "pair_percentiles",
    "per_class_separation",
    "pick_queries",
    "precision_at_k",
]

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ("split", "label", "trainable", "group_id")
VARIANTS = ("raw", "centered")
CI_LEVEL = (0.025, 0.975)


def center_embeddings(embeddings: np.ndarray, fit_mask: np.ndarray) -> np.ndarray:
    """Soustrait la moyenne des lignes `fit_mask` (train) puis renormalise en L2."""
    fit_mask = np.asarray(fit_mask, dtype=bool)
    if not fit_mask.any():
        raise ValueError("Aucune ligne pour calculer la moyenne de centrage")
    return l2_normalize(embeddings - embeddings[fit_mask].mean(axis=0))


def _check_inputs(embeddings: Mapping[str, np.ndarray], aligned: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in aligned.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans `aligned` : {missing}")
    for name, matrix in embeddings.items():
        if len(matrix) != len(aligned):
            raise ValueError(f"« {name} » et `aligned` n'ont pas la même longueur")


def _population(
    aligned: pd.DataFrame, population: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Masque de la population et codes entiers des classes et des groupes."""
    mask = ((aligned["split"] == population) & aligned["trainable"]).to_numpy()
    if not mask.any():
        raise ValueError(f"Aucune image entraînable dans le split « {population} »")
    labels, _ = pd.factorize(aligned.loc[mask, "label"])
    groups, _ = pd.factorize(aligned.loc[mask, "group_id"])
    return mask, labels, groups


def _pairs(
    similarity: np.ndarray, labels: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Similarités des paires i<j de groupes différents, et indicateur « même classe »."""
    i, j = np.triu_indices(len(labels), k=1)
    keep = groups[i] != groups[j]
    i, j = i[keep], j[keep]
    return similarity[i, j], labels[i] == labels[j]


def _separation(similarity: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    sims, intra = _pairs(similarity, labels, groups)
    n_intra, n_inter = int(intra.sum()), int((~intra).sum())
    if n_intra == 0 or n_inter == 0:
        nan = float("nan")
        return {"n_intra": n_intra, "n_inter": n_inter, "dist_intra": nan, "dist_inter": nan,
                "auc": nan}  # fmt: skip
    return {
        "n_intra": n_intra,
        "n_inter": n_inter,
        "dist_intra": float(1.0 - sims[intra].mean()),
        "dist_inter": float(1.0 - sims[~intra].mean()),
        "auc": float(roc_auc_score(intra, sims)),
    }


def _bootstrap_auc(
    similarity: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float]:
    """Intervalle à 95 % de l'AUC par rééchantillonnage des IMAGES (pas des paires).

    Le même `seed` donne les mêmes tirages d'images pour tous les descripteurs. Une image tirée
    deux fois forme une paire de même groupe, donc exclue automatiquement.
    """
    rng = np.random.default_rng(seed)
    m = len(labels)
    values = []
    for _ in range(n_boot):
        pick = rng.integers(0, m, size=m)
        sims, intra = _pairs(similarity[np.ix_(pick, pick)], labels[pick], groups[pick])
        if intra.any() and (~intra).any():
            values.append(roc_auc_score(intra, sims))
    if not values:
        return float("nan"), float("nan")
    low, high = np.quantile(values, CI_LEVEL)
    return float(low), float(high)


def compare_descriptors(
    embeddings: Mapping[str, np.ndarray],
    aligned: pd.DataFrame,
    *,
    seed: int,
    population: str = "val",
    variants: Sequence[str] = VARIANTS,
    n_boot: int = 200,
) -> pd.DataFrame:
    """Distances intra/inter-classe et AUC de séparation, par descripteur et par variante.

    `embeddings` : nom -> matrice (une ligne par image, dans l'ordre de `aligned`, colonnes
    split / label / trainable / group_id). Colonnes renvoyées : descripteur, variante, dim,
    n_images, n_intra, n_inter, dist_intra, dist_inter, auc, auc_lo, auc_hi (IC bootstrap).
    """
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Variantes inconnues : {sorted(unknown)} (choix : {VARIANTS})")
    _check_inputs(embeddings, aligned)
    mask, labels, groups = _population(aligned, population)
    train_mask = (aligned["split"] == "train").to_numpy()

    rows = []
    for name, matrix in embeddings.items():
        for variant in variants:
            x = matrix if variant == "raw" else center_embeddings(matrix, train_mask)
            x_pop = x[mask]
            similarity = x_pop @ x_pop.T
            auc_lo, auc_hi = (
                _bootstrap_auc(similarity, labels, groups, n_boot, seed)
                if n_boot > 0
                else (float("nan"), float("nan"))
            )
            rows.append(
                {
                    "descripteur": name,
                    "variante": variant,
                    "dim": int(matrix.shape[1]),
                    "n_images": int(mask.sum()),
                    **_separation(similarity, labels, groups),
                    "auc_lo": auc_lo,
                    "auc_hi": auc_hi,
                }
            )
            logger.info("%s (%s) : AUC = %.3f", name, variant, rows[-1]["auc"])
    return pd.DataFrame(rows)


def per_class_separation(
    embeddings: Mapping[str, np.ndarray],
    aligned: pd.DataFrame,
    *,
    population: str = "val",
    variants: Sequence[str] = ("raw",),
) -> pd.DataFrame:
    """Séparation de chaque classe : ses paires internes contre ses paires avec les autres classes.

    Pour la classe c : AUC = probabilité qu'une paire (c, c) soit plus similaire qu'une paire
    (c, autre classe). `support` est le nombre d'images de la classe dans la population : à citer
    systématiquement, car les petites classes donnent des valeurs très instables (NaN s'il n'y a
    aucune paire interne de produits différents).
    """
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Variantes inconnues : {sorted(unknown)} (choix : {VARIANTS})")
    _check_inputs(embeddings, aligned)
    mask, labels, groups = _population(aligned, population)
    names = pd.factorize(aligned.loc[mask, "label"])[1]
    train_mask = (aligned["split"] == "train").to_numpy()

    rows = []
    for name, matrix in embeddings.items():
        for variant in variants:
            x = matrix if variant == "raw" else center_embeddings(matrix, train_mask)
            x_pop = x[mask]
            similarity = x_pop @ x_pop.T
            for code, label in enumerate(names):
                inside = np.flatnonzero(labels == code)
                outside = np.flatnonzero(labels != code)
                i, j = np.triu_indices(len(inside), k=1)
                keep = groups[inside][i] != groups[inside][j]
                intra = similarity[inside[i[keep]], inside[j[keep]]]
                cross_all = similarity[np.ix_(inside, outside)]
                cross = cross_all[groups[inside][:, None] != groups[outside][None, :]]
                auc = float("nan")
                if len(intra) and len(cross):
                    truth = np.r_[np.ones(len(intra)), np.zeros(len(cross))]
                    auc = float(roc_auc_score(truth, np.r_[intra, cross]))
                rows.append(
                    {
                        "descripteur": name,
                        "variante": variant,
                        "classe": str(label),
                        "support": len(inside),
                        "n_paires_intra": len(intra),
                        "sim_intra": float(intra.mean()) if len(intra) else float("nan"),
                        "sim_croisee": float(cross.mean()) if len(cross) else float("nan"),
                        "auc": auc,
                    }
                )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- exemples


def pick_queries(
    aligned: pd.DataFrame, *, seed: int, population: str = "val", min_support: int = 10
) -> pd.DataFrame:
    """Une image de requête par classe, tirée au hasard (reproductible, sans choix manuel).

    Les classes de moins de `min_support` images dans la population sont ignorées. Colonnes :
    classe, support, index (position dans `aligned`, donc dans les matrices d'embeddings).
    """
    mask = ((aligned["split"] == population) & aligned["trainable"]).to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for label in sorted(aligned.loc[mask, "label"].unique()):
        positions = np.flatnonzero(mask & (aligned["label"] == label).to_numpy())
        if len(positions) >= min_support:
            rows.append(
                {
                    "classe": str(label),
                    "support": len(positions),
                    "index": int(rng.choice(positions)),
                }
            )
    return pd.DataFrame(rows)


def nearest_neighbors(
    embeddings: np.ndarray,
    aligned: pd.DataFrame,
    query: int,
    *,
    k: int = 5,
    population: str = "val",
    centered: bool = False,
) -> pd.DataFrame:
    """k plus proches voisins de l'image `query` parmi la population (cosinus).

    Les images du même groupe que la requête (variantes du même produit) sont exclues : elles
    seraient des voisins triviaux. Colonnes : rang, index, similarite, classe, meme_classe.
    """
    if len(embeddings) != len(aligned):
        raise ValueError("`embeddings` et `aligned` n'ont pas la même longueur")
    x = (
        center_embeddings(embeddings, (aligned["split"] == "train").to_numpy())
        if centered
        else (embeddings)
    )
    same_group = (aligned["group_id"] == aligned["group_id"].iloc[query]).to_numpy()
    pool = ((aligned["split"] == population) & aligned["trainable"]).to_numpy() & ~same_group
    positions = np.flatnonzero(pool)
    sims = x[positions] @ x[query]
    top = np.argsort(-sims, kind="stable")[:k]
    labels = aligned["label"].to_numpy()
    return pd.DataFrame(
        {
            "rang": np.arange(1, len(top) + 1),
            "index": positions[top],
            "similarite": sims[top],
            "classe": labels[positions[top]],
            "meme_classe": labels[positions[top]] == labels[query],
        }
    )


def pair_percentiles(
    embeddings: Mapping[str, np.ndarray],
    aligned: pd.DataFrame,
    pairs: Sequence[tuple[int, int]],
    *,
    population: str = "val",
    centered: bool = False,
) -> pd.DataFrame:
    """Place chaque paire dans la distribution des similarités de la population.

    Percentile = part des paires (groupes différents) MOINS similaires que celle-ci : 99 signifie
    que la paire est plus proche que 99 % des autres. Comme il ne dépend pas de l'échelle du
    descripteur, il permet de comparer des descripteurs dont les cosinus ne sont pas comparables.
    """
    _check_inputs(embeddings, aligned)
    pool = ((aligned["split"] == population) & aligned["trainable"]).to_numpy()
    groups = aligned["group_id"].to_numpy()
    train_mask = (aligned["split"] == "train").to_numpy()
    rows = []
    for name, matrix in embeddings.items():
        x = center_embeddings(matrix, train_mask) if centered else matrix
        x_pool = x[pool]
        similarity = x_pool @ x_pool.T
        i, j = np.triu_indices(len(x_pool), k=1)
        keep = groups[pool][i] != groups[pool][j]
        reference = similarity[i[keep], j[keep]]
        for a, b in pairs:
            value = float(x[a] @ x[b])
            rows.append(
                {
                    "descripteur": name,
                    "paire": f"{a}-{b}",
                    "similarite": value,
                    "percentile": float((reference < value).mean() * 100),
                }
            )
    return pd.DataFrame(rows)


def precision_at_k(
    embeddings: Mapping[str, np.ndarray],
    aligned: pd.DataFrame,
    *,
    k: int = 5,
    seed: int,
    population: str = "val",
    variants: Sequence[str] = VARIANTS,
    n_boot: int = 1000,
) -> pd.DataFrame:
    """Précision@k : part des k plus proches voisins de même classe, moyennée sur la population.

    Chaque image de la population sert de requête ; ses voisins sont cherchés dans la même
    population, en excluant les images du même groupe (variantes du même produit).
    `hasard` = précision attendue d'un tirage aléatoire (part moyenne de la classe de la requête
    dans l'ensemble des candidats) ; `gain` = precision / hasard. L'intervalle à 95 % est un
    bootstrap sur les images requêtes.
    """
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        raise ValueError(f"Variantes inconnues : {sorted(unknown)} (choix : {VARIANTS})")
    _check_inputs(embeddings, aligned)
    mask, labels, groups = _population(aligned, population)
    train_mask = (aligned["split"] == "train").to_numpy()
    same_group = groups[:, None] == groups[None, :]
    same_class = labels[:, None] == labels[None, :]
    candidates = ~same_group
    n_candidates = candidates.sum(axis=1)
    if (n_candidates < k).any():
        raise ValueError(f"Moins de {k} candidats pour certaines requêtes")
    chance = float(((same_class & candidates).sum(axis=1) / n_candidates).mean())

    rows = []
    for name, matrix in embeddings.items():
        for variant in variants:
            x = matrix if variant == "raw" else center_embeddings(matrix, train_mask)
            similarity = x[mask] @ x[mask].T
            similarity[~candidates] = -np.inf
            top = np.argsort(-similarity, axis=1, kind="stable")[:, :k]
            per_query = np.take_along_axis(same_class, top, axis=1).mean(axis=1)
            rng = np.random.default_rng(seed)
            boots = [
                per_query[rng.integers(0, len(per_query), len(per_query))].mean()
                for _ in range(n_boot)
            ]
            low, high = np.quantile(boots, CI_LEVEL) if n_boot else (np.nan, np.nan)
            value = float(per_query.mean())
            rows.append(
                {
                    "descripteur": name,
                    "variante": variant,
                    "k": k,
                    "n_requetes": len(per_query),
                    "precision": value,
                    "p_lo": float(low),
                    "p_hi": float(high),
                    "hasard": chance,
                    "gain": value / chance,
                }
            )
    return pd.DataFrame(rows)