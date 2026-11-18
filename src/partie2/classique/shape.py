"""Descripteurs basés sur la forme."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from skimage.feature import hog

from src.partie2.base import l2_normalize
from src.partie2.classique.common import load_gray

__all__ = ["HOGDescriptor"]


class HOGDescriptor:
    """Histogrammes de gradients orientés (HOG) sur l'image en niveaux de gris.
    """

    def __init__(self, size: int = 128, orientations: int = 9, cell: int = 16) -> None:
        self.size = size
        self.orientations = orientations
        self.cell = cell
        self.name = "hog"

    def _one(self, path: Path | str) -> np.ndarray:
        return hog(
            load_gray(path, self.size) / 255.0,
            orientations=self.orientations,
            pixels_per_cell=(self.cell, self.cell),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
        ).astype(np.float32)

    def extract(self, paths: Sequence[Path | str]) -> np.ndarray:
        return l2_normalize(np.stack([self._one(p) for p in paths]))