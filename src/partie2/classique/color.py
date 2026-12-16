"""Descripteurs basés sur la couleur."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from src.partie2.base import l2_normalize

__all__ = ["HSVHistogram"]

# Un pixel est "fond blanc" s'il est très clair et très peu saturé (échelle [0, 1]).
WHITE_MIN_VALUE = 0.92
WHITE_MAX_SATURATION = 0.08


class HSVHistogram:
    """Histogramme de couleur HSV 3D, en ignorant le fond blanc.
    """

    def __init__(self, bins: tuple[int, int, int] = (12, 4, 4), smoothing: float = 1.0) -> None:
        self.bins = bins
        self.smoothing = smoothing
        self.name = "hsv"

    def _one(self, path: Path | str) -> np.ndarray:

        with Image.open(path) as img:
            hsv = np.asarray(img.convert("RGB").convert("HSV"), dtype=np.float32) / 255.0
            
        pixels = hsv.reshape(-1, 3)
        is_white = (pixels[:, 2] >= WHITE_MIN_VALUE) & (pixels[:, 1] <= WHITE_MAX_SATURATION)
        product = pixels[~is_white]

        if len(product) == 0:  # image entièrement blanche
            return np.zeros(int(np.prod(self.bins)), dtype=np.float32)
        
        hist, _ = np.histogramdd(product, bins=self.bins, range=[(0, 1)] * 3)
        hist = gaussian_filter(hist, sigma=self.smoothing, mode=("wrap", "nearest", "nearest"))
        return (hist / len(product)).ravel().astype(np.float32)

    def extract(self, paths: Sequence[Path | str]) -> np.ndarray:
        return l2_normalize(np.stack([self._one(p) for p in paths]))