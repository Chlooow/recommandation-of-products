"""Comparaison des descripteurs : cohérence intra-classe et séparation inter-classe.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import sparse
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
    "project_2d",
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


def _rows(
    matrix: np.ndarray | sparse.spmatrix,
    rows: np.ndarray,
    *,
    centered: bool,
    train_mask: np.ndarray,
) -> np.ndarray:
    """Lignes `rows` en dense, centrées sur le train si demandé.

    Une matrice creuse (TF-IDF) n'est jamais centrée : le centrage détruirait la parcimonie.
    """
    if sparse.issparse(matrix):
        if centered:
            raise ValueError("Matrice creuse : seule la variante « raw » est possible")
        return matrix[rows].toarray()
    x = center_embeddings(matrix, train_mask) if centered else matrix
    return x[rows]


def _check_inputs(embeddings: Mapping[str, np.ndarray], aligned: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in aligned.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes dans `aligned` : {missing}")
    for name, matrix in embeddings.items():
        if matrix.shape[0] != len(aligned):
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
            x_pop = _rows(matrix, mask, centered=variant != "raw", train_mask=train_mask)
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
            x_pop = _rows(matrix, mask, centered=variant != "raw", train_mask=train_mask)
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
    one_per_group: bool = False,
) -> pd.DataFrame:
    """k plus proches voisins de l'image `query` parmi la population (cosinus).

    Les images du même groupe que la requête (variantes du même produit) sont exclues : elles
    seraient des voisins triviaux. Si `one_per_group`, chaque groupe (produit) n'apparaît qu'une
    fois, par son image la plus proche : sans cela, un produit à plusieurs variantes occupe
    plusieurs places du top-k. Colonnes : rang, index, similarite, classe, meme_classe.
    """
    if embeddings.shape[0] != len(aligned):
        raise ValueError("`embeddings` et `aligned` n'ont pas la même longueur")
    train_mask = (aligned["split"] == "train").to_numpy()
    same_group = (aligned["group_id"] == aligned["group_id"].iloc[query]).to_numpy()
    pool = ((aligned["split"] == population) & aligned["trainable"]).to_numpy() & ~same_group
    positions = np.flatnonzero(pool)
    sims = (
        _rows(embeddings, positions, centered=centered, train_mask=train_mask)
        @ _rows(embeddings, np.array([query]), centered=centered, train_mask=train_mask)[0]
    )
    order = np.argsort(-sims, kind="stable")
    if one_per_group:
        _, first = np.unique(aligned["group_id"].to_numpy()[positions][order], return_index=True)
        order = order[np.sort(first)]
    top = order[:k]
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
        x_pool = _rows(matrix, pool, centered=centered, train_mask=train_mask)
        similarity = x_pool @ x_pool.T
        i, j = np.triu_indices(len(x_pool), k=1)
        keep = groups[pool][i] != groups[pool][j]
        reference = similarity[i[keep], j[keep]]
        for a, b in pairs:
            pair = _rows(matrix, np.array([a, b]), centered=centered, train_mask=train_mask)
            value = float(pair[0] @ pair[1])
            rows.append(
                {
                    "descripteur": name,
                    "paire": f"{a}-{b}",
                    "similarite": value,
                    "percentile": float((reference < value).mean() * 100),
                }
            )
    return pd.DataFrame(rows)


def _top_distinct_groups(similarity_row: np.ndarray, groups: np.ndarray, k: int) -> np.ndarray:
    """Positions des k meilleurs candidats, un seul par groupe (le plus similaire)."""
    order = np.argsort(-similarity_row, kind="stable")
    order = order[np.isfinite(similarity_row[order])]  # écarte les exclus (-inf)
    _, first = np.unique(groups[order], return_index=True)
    return order[np.sort(first)][:k]


def precision_at_k(
    embeddings: Mapping[str, np.ndarray],
    aligned: pd.DataFrame,
    *,
    k: int = 5,
    seed: int,
    population: str = "val",
    variants: Sequence[str] = VARIANTS,
    n_boot: int = 1000,
    one_per_group: bool = False,
) -> pd.DataFrame:
    """Précision@k : part des k plus proches voisins de même classe, moyennée sur la population.

    Si `one_per_group`, les k voisins sont k produits (groupes) distincts, chacun représenté par
    son image la plus proche ; le hasard est alors calculé sur les groupes candidats.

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
    if one_per_group:
        group_label = pd.Series(labels).groupby(groups).first().to_numpy()
        n_groups = len(group_label)
        if n_groups - 1 < k:
            raise ValueError(f"Moins de {k} groupes candidats")
        per_label = np.bincount(group_label)
        own = (group_label[groups] == labels).astype(int)
        chance = float(((per_label[labels] - own) / (n_groups - 1)).mean())
    else:
        chance = float(((same_class & candidates).sum(axis=1) / n_candidates).mean())

    rows = []
    for name, matrix in embeddings.items():
        for variant in variants:
            x_pop = _rows(matrix, mask, centered=variant != "raw", train_mask=train_mask)
            similarity = x_pop @ x_pop.T
            similarity[~candidates] = -np.inf
            if one_per_group:
                per_query = np.array(
                    [
                        same_class[i, _top_distinct_groups(similarity[i], groups, k)].mean()
                        for i in range(len(similarity))
                    ]
                )
            else:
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
                    "un_par_groupe": one_per_group,
                    "n_requetes": len(per_query),
                    "precision": value,
                    "p_lo": float(low),
                    "p_hi": float(high),
                    "hasard": chance,
                    "gain": value / chance,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- projection 2D

PROJECTION_METHODS = ("tsne", "umap")


def project_2d(
    embeddings: np.ndarray,
    aligned: pd.DataFrame,
    *,
    seed: int,
    method: str = "tsne",
    population: str = "val",
    centered: bool = True,
    perplexity: float = 30.0,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
) -> pd.DataFrame:
    """Projette en 2D les embeddings d'une population (t-SNE ou UMAP, métrique cosinus).

    Une seule image par groupe (variantes d'un même produit) est gardée : sinon les quasi-doublons
    forment de faux petits amas de même classe. Colonnes : index (position dans `aligned`),
    classe, x, y. La projection est non supervisée mais sert à ILLUSTRER : seules les distances
    locales ont un sens, ni la distance entre amas ni leur taille ne sont interprétables.
    """
    if method not in PROJECTION_METHODS:
        raise ValueError(f"Méthode inconnue : {method} (choix : {PROJECTION_METHODS})")
    if embeddings.shape[0] != len(aligned):
        raise ValueError("`embeddings` et `aligned` n'ont pas la même longueur")
    mask = ((aligned["split"] == population) & aligned["trainable"]).to_numpy()
    positions = np.flatnonzero(mask)
    if len(positions) < 5:
        raise ValueError(f"Trop peu d'images dans « {population} » pour une projection")
    first_of_group = ~aligned.loc[mask, "group_id"].duplicated().to_numpy()
    positions = positions[first_of_group]
    points = _rows(
        embeddings, positions, centered=centered,
        train_mask=(aligned["split"] == "train").to_numpy(),
    )  # fmt: skip

    if method == "tsne":
        from sklearn.manifold import TSNE

        coords = TSNE(
            n_components=2,
            metric="cosine",
            init="pca",
            perplexity=min(perplexity, (len(points) - 1) / 3),
            random_state=seed,
        ).fit_transform(points)
    else:
        try:
            import umap
        except ImportError as error:  # dépendance optionnelle
            raise ImportError("UMAP absent : `uv add umap-learn`") from error
        coords = umap.UMAP(
            n_components=2,
            metric="cosine",
            n_neighbors=min(n_neighbors, len(points) - 1),
            min_dist=min_dist,
            random_state=seed,
        ).fit_transform(points)
    return pd.DataFrame(
        {
            "index": positions,
            "classe": aligned["label"].to_numpy()[positions],
            "x": coords[:, 0],
            "y": coords[:, 1],
        }
    )