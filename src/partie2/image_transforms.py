import torch
from torchvision import transforms as T

from src.config import MODEL_INPUT_SIZE

__all__ = ["NORMALIZATION", "denormalize", "make_augmentation", "make_transform"]

# (moyenne, écart-type) par canal RGB, fixés par l'entraînement de chaque famille de modèles.
NORMALIZATION: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {
    "imagenet": ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),  # ResNet, EfficientNet
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
}

ROTATION_DEGREES = 15
JITTER = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "hue": 0.02}


def make_transform(stats: str = "imagenet", size: int = MODEL_INPUT_SIZE) -> T.Compose:
    """Redimensionne, convertit en tenseur [0, 1], puis normalise (statistiques de `stats`)."""
    if stats not in NORMALIZATION:
        raise ValueError(f"Statistiques inconnues : {stats!r} (choix : {sorted(NORMALIZATION)})")
    mean, std = NORMALIZATION[stats]
    return T.Compose(
        [
            T.Resize((size, size), interpolation=T.InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


def make_augmentation() -> T.Compose:
    """Augmentations simples : rotation légère, flip horizontal, color jitter modéré.

    Le fond des rotations est blanc, comme le fond des images en cache. L'interpolation
    bilinéaire évite les bords en escalier du mode par défaut (plus proche voisin).
    """
    return T.Compose(
        [
            T.RandomRotation(
                ROTATION_DEGREES,
                interpolation=T.InterpolationMode.BILINEAR,
                fill=(255, 255, 255),
            ),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(**JITTER),
        ]
    )

def denormalize(tensor: torch.Tensor, stats: str = "imagenet") -> torch.Tensor:
    """Annule `make_transform` pour afficher le tenseur comme une image (valeurs dans [0, 1])."""
    mean, std = NORMALIZATION[stats]
    mean_t = torch.tensor(mean).view(-1, 1, 1)
    std_t = torch.tensor(std).view(-1, 1, 1)
    return (tensor * std_t + mean_t).clamp(0, 1)
