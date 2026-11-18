"""Descripteurs basés sur la texture."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from skimage.feature import local_binary_pattern
from scipy.ndimage import binary_erosion
from skimage.filters import gabor

from src.partie2.base import l2_normalize
from src.partie2.classique.common import WHITE_GRAY_LEVEL, load_gray

__all__ = ["LBPDescriptor", "GaborDescriptor"]


class LBPDescriptor:
    """Local Binary Patterns (variante « uniform ») sur une grille de cellules.
    """

    def __init__(self, size: int = 128, grid: int = 4, points: int = 8, radius: int = 1) -> None:
        self.size = size
        self.grid = grid
        self.points = points
        self.radius = radius
        self.n_bins = points + 2  # motifs « uniform » + un bin pour tous les autres
        self.name = "lbp"

    def _one(self, path: Path | str) -> np.ndarray:
        gray = load_gray(path, self.size)
        codes = local_binary_pattern(
            gray.astype(np.uint8), self.points, self.radius, method="uniform"
        )
        product = gray < WHITE_GRAY_LEVEL
        step = self.size // self.grid
        cells = []
        for row in range(self.grid):
            for col in range(self.grid):
                window = (slice(row * step, (row + 1) * step), slice(col * step, (col + 1) * step))
                selected = codes[window][product[window]]
                hist = np.bincount(selected.astype(int), minlength=self.n_bins).astype(np.float32)
                # fraction de produit dans la cellule : une cellule vide reste nulle
                cells.append(hist / max(product[window].sum(), 1))
        return np.concatenate(cells)

    def extract(self, paths: Sequence[Path | str]) -> np.ndarray:
        return l2_normalize(np.stack([self._one(p) for p in paths]))


class GaborDescriptor:
    """Banque de filtres de Gabor : énergie de texture par orientation et fréquence.
    """

    def __init__(
        self,
        size: int = 128,
        n_orientations: int = 4,
        frequencies: tuple[float, ...] = (0.1, 0.2, 0.4),
        border: int = 6,
    ) -> None:
        self.size = size
        self.border = border
        self.thetas = [i * np.pi / n_orientations for i in range(n_orientations)]
        self.frequencies = frequencies
        self.name = "gabor"

    def _one(self, path: Path | str) -> np.ndarray:
        gray = load_gray(path, self.size) / 255.0
        product = gray < WHITE_GRAY_LEVEL / 255.0
        if not product.any():
            return np.zeros(2 * len(self.thetas) * len(self.frequencies), dtype=np.float32)
        eroded = binary_erosion(product, iterations=self.border)
        product = eroded if eroded.any() else product
        features = []
        for frequency in self.frequencies:
            for theta in self.thetas:
                real, imag = gabor(gray, frequency=frequency, theta=theta)
                magnitude = np.hypot(real, imag)[product]
                features.extend([magnitude.mean(), magnitude.std()])
        return np.asarray(features, dtype=np.float32)

    def extract(self, paths: Sequence[Path | str]) -> np.ndarray:
        return l2_normalize(np.stack([self._one(p) for p in paths]))