"""Recherche des voisins les plus proches d'une image et affichage des résultats."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

__all__ = ["plot_neighbors", "top_k_similar"]


def top_k_similar(
    embeddings: np.ndarray, query_index: int, k: int = 4
) -> tuple[np.ndarray, np.ndarray]:
    """Indices et similarités cosinus des `k` images les plus proches de la requête.

    Les lignes de `embeddings` doivent être normalisées L2. La requête elle-même est exclue.
    """
    similarities = embeddings @ embeddings[query_index]
    similarities[query_index] = -np.inf
    best = np.argsort(-similarities)[:k]
    return best, similarities[best]


def plot_neighbors(
    embeddings: np.ndarray,
    paths: Sequence[Path | str],
    query_indices: Sequence[int],
    k: int = 4,
    title: str = "",
    cell_size: float = 2.2,
) -> Figure:
    """Une ligne par requête : l'image requête, puis ses `k` voisins avec leur similarité."""
    if len(paths) != len(embeddings):
        raise ValueError("`paths` et `embeddings` doivent avoir la même longueur.")
    fig, axes = plt.subplots(
        len(query_indices),
        k + 1,
        figsize=(cell_size * (k + 1), cell_size * len(query_indices) + 0.5),
        squeeze=False,
    )
    for row, query in zip(axes, query_indices, strict=True):
        neighbors, similarities = top_k_similar(embeddings, query, k)
        shown = [
            (query, "requête"),
            *((n, f"sim = {s:.2f}") for n, s in zip(neighbors, similarities, strict=True)),
        ]
        for ax, (index, label) in zip(row, shown, strict=True):
            with Image.open(paths[index]) as img:
                ax.imshow(img)
            ax.set_title(label, fontsize=8)
            ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig