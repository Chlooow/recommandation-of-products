"""Outils partagés par les descripteurs classiques en niveaux de gris."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

__all__ = ["WHITE_GRAY_LEVEL", "load_gray"]

# Un pixel de gris supérieur ou égal à ce niveau (échelle [0, 255]) est du fond blanc.
WHITE_GRAY_LEVEL = 235


def load_gray(path: Path | str, size: int) -> np.ndarray:
    """Image en niveaux de gris, carrée de côté `size`, valeurs dans [0, 255]."""
    with Image.open(path) as img:
        return np.asarray(img.convert("L").resize((size, size), Image.BICUBIC), dtype=np.float32)