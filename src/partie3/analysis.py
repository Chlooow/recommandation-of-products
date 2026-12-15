"""Analyses de la partie 3 : calcule les données des figures (le tracé est dans `viz.py`).

Rien ici n'apprend quoi que ce soit : les fonctions lisent des matrices déjà calculées.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import sparse

from src.partie2.comparison import center_embeddings

__all__ = ["intra_inter_similarities", "word_neighborhood_coords"]


def intra_inter_similarities(
    matrix: np.ndarray | sparse.spmatrix,
    aligned: pd.DataFrame,
    *,
    centered: bool = False,
    population: str = "val",
) -> tuple[np.ndarray, np.ndarray]:
    """Similarités cosinus des paires de la population : (même classe, classes différentes).

    Mêmes règles que `comparison.compare_descriptors` : population entraînable du split
    `population`, paires de groupes différents seulement (les variantes d'un même produit sont
    exclues), centrage appris sur le train. Une matrice creuse ne peut pas être centrée.
    """
    mask = ((aligned["split"] == population) & aligned["trainable"]).to_numpy()
    if not mask.any():
        raise ValueError(f"Aucune ligne entraînable dans le split « {population} »")
    if sparse.issparse(matrix):
        if centered:
            raise ValueError("Matrice creuse : seule la variante « raw » est possible")
        rows = matrix[mask].toarray()
    else:
        full = center_embeddings(matrix, (aligned["split"] == "train").to_numpy()) if centered else matrix
        rows = full[mask]
    similarity = rows @ rows.T
    labels = pd.factorize(aligned.loc[mask, "label"])[0]
    groups = pd.factorize(aligned.loc[mask, "group_id"])[0]
    i, j = np.triu_indices(len(labels), k=1)
    keep = groups[i] != groups[j]
    i, j = i[keep], j[keep]
    same_class = labels[i] == labels[j]
    sims = similarity[i, j]
    return sims[same_class], sims[~same_class]


def word_neighborhood_coords(wv, queries: Sequence[str], *, topn: int = 8) -> pd.DataFrame:
    """Projette en 2D (ACP) des mots requêtes et leurs `topn` plus proches voisins.

    `wv` : vecteurs de mots gensim (`model.wv`). Colonnes : mot, groupe (la requête dont le mot
    est voisin), requete (bool), x, y. Les requêtes sont placées d'abord ; un mot voisin de deux
    requêtes reste dans la première.
    """
    unknown = [q for q in queries if q not in wv.key_to_index]
    if unknown:
        raise ValueError(f"Mots absents du vocabulaire : {unknown}")
    rows: list[tuple[str, str, bool]] = [(q, q, True) for q in dict.fromkeys(queries)]
    seen = {q for q, _, _ in rows}
    for query in dict.fromkeys(queries):  # les requêtes d'abord : jamais reléguées au rang de voisin
        for word, _ in wv.most_similar(query, topn=topn):
            if word not in seen:
                seen.add(word)
                rows.append((word, query, False))
    vectors = np.array([wv[word] for word, _, _ in rows], dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    centered = vectors - vectors.mean(axis=0)
    _, _, components = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ components[:2].T
    return pd.DataFrame(
        {
            "mot": [r[0] for r in rows],
            "groupe": [r[1] for r in rows],
            "requete": [r[2] for r in rows],
            "x": coords[:, 0],
            "y": coords[:, 1],
        }
    )
