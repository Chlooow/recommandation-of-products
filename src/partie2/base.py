from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

__all__ = ["FeatureExtractor", "l2_normalize"]


class FeatureExtractor(Protocol):
    """Toute méthode de description d'images doit avoir ce nom et cette fonction."""

    name: str

    def extract(self, paths: Sequence[Path | str]) -> np.ndarray:
        """Retourne une matrice (len(paths), dim), lignes normalisées L2."""
        ...


def l2_normalize(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalise chaque ligne en norme L2. Une ligne nulle reste nulle."""
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, eps)