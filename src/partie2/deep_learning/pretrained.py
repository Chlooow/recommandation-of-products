"""Descripteurs deep learning par extraction directe : ResNet50, EfficientNet-B0 et CLIP.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models

from src.partie2.image_transforms import make_transform
from src.partie2.base import l2_normalize

__all__ = ["CLIPImageExtractor", "TorchvisionExtractor"]

BATCH_SIZE = 32
CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"

# nom -> (constructeur, poids par défaut, attribut de la tête de classification à retirer)
_TORCHVISION_MODELS = {
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1, "fc"),
    "efficientnet_b0": (
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.IMAGENET1K_V1,
        "classifier",
    ),
}


def _batches(items: Sequence[Path | str], size: int) -> Iterator[Sequence[Path | str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _load_batch(paths: Sequence[Path | str], transform) -> torch.Tensor:
    """Ouvre les images d'un lot en RGB et applique `transform`."""
    tensors = []
    for path in paths:
        with Image.open(path) as img:
            tensors.append(transform(img.convert("RGB")))
    return torch.stack(tensors)


class TorchvisionExtractor:
    """CNN torchvision pré-entraîné sur ImageNet, tête de classification retirée.
    """

    def __init__(
        self, arch: str = "resnet50", pretrained: bool = True, batch_size: int = BATCH_SIZE
    ) -> None:
        if arch not in _TORCHVISION_MODELS:
            raise ValueError(
                f"Architecture inconnue : {arch!r} (choix : {sorted(_TORCHVISION_MODELS)})"
            )
        builder, weights, head = _TORCHVISION_MODELS[arch]
        model = builder(weights=weights if pretrained else None)
        setattr(model, head, nn.Identity())
        self.model = model.eval()
        self.name = arch
        self.batch_size = batch_size
        self.transform = make_transform("imagenet")

    @torch.no_grad()
    def extract(self, paths: Sequence[Path | str]) -> np.ndarray:
        outputs = [
            self.model(_load_batch(batch, self.transform)).numpy()
            for batch in _batches(paths, self.batch_size)
        ]
        return l2_normalize(np.concatenate(outputs))


class CLIPImageExtractor:
    """Encodeur d'images de CLIP (ViT-B/32), 512 dimensions.
    """

    def __init__(self, model_name: str = CLIP_MODEL_NAME, batch_size: int = BATCH_SIZE) -> None:
        from transformers import CLIPModel  # import local : dépendance lourde

        self.model = CLIPModel.from_pretrained(model_name).eval()
        self.name = "clip"
        self.batch_size = batch_size
        self.transform = make_transform("clip")

    @torch.no_grad()
    def extract(self, paths: Sequence[Path | str]) -> np.ndarray:
        outputs = []
        for batch in _batches(paths, self.batch_size):
            features = self.model.get_image_features(
                pixel_values=_load_batch(batch, self.transform)
            )
            if not isinstance(features, torch.Tensor):  # selon la version de transformers
                features = features.pooler_output
            outputs.append(features.numpy())
        return l2_normalize(np.concatenate(outputs))