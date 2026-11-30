"""CNN entraîné from scratch pour classer les images selon `category_2`, puis embeddings.
"""
from __future__ import annotations

import logging
import random
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from src.config import (
    SCRATCH_BATCH_SIZE,
    SCRATCH_CHECKPOINT_DIR,
    SCRATCH_DROPOUT,
    SCRATCH_EMBED_DIM,
    SCRATCH_EPOCHS,
    SCRATCH_IMAGE_SIZE,
    SCRATCH_LR,
    SCRATCH_NUM_WORKERS,
    SCRATCH_PATIENCE,
    SCRATCH_WEIGHT_DECAY,
    SEED,
)
from src.partie2.base import l2_normalize

__all__ = [
    "EmbeddingNet",
    "ScratchExtractor",
    "TrainConfig",
    "class_weights",
    "compute_mean_std",
    "evaluate",
    "select_split",
    "train",
]

logger = logging.getLogger(__name__)

ARCHS = ("small_cnn", "resnet18")


@dataclass(frozen=True)
class TrainConfig:
    """Hyperparamètres d'entraînement (valeurs par défaut dans config.py)."""

    arch: str = "small_cnn"
    image_size: int = SCRATCH_IMAGE_SIZE
    embed_dim: int = SCRATCH_EMBED_DIM
    batch_size: int = SCRATCH_BATCH_SIZE
    epochs: int = SCRATCH_EPOCHS
    lr: float = SCRATCH_LR
    weight_decay: float = SCRATCH_WEIGHT_DECAY
    dropout: float = SCRATCH_DROPOUT
    patience: int = SCRATCH_PATIENCE
    num_workers: int = SCRATCH_NUM_WORKERS
    seed: int = SEED


def set_seed(seed: int) -> None:
    """Fixe les graines Python, NumPy et PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- modèle


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def _small_cnn_backbone(widths: Sequence[int] = (32, 64, 128, 256)) -> tuple[nn.Module, int]:
    blocks, c_in = [], 3
    for width in widths:
        blocks.append(_conv_block(c_in, width))
        c_in = width
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten()), c_in


def _resnet18_backbone() -> tuple[nn.Module, int]:
    net = models.resnet18(weights=None)  # aucun poids pré-entraîné : from scratch
    net.fc = nn.Identity()
    return net, 512


class EmbeddingNet(nn.Module):
    """Extracteur (petit CNN ou ResNet18) -> embedding linéaire -> tête de classification.

    L'embedding est la sortie linéaire, sans ReLU : il peut être négatif, ce qui évite que tous
    les cosinus soient resserrés vers le haut (problème déjà vu avec Gabor non centré).
    """

    def __init__(self, arch: str, n_classes: int, embed_dim: int, dropout: float) -> None:
        super().__init__()
        if arch == "small_cnn":
            self.backbone, dim = _small_cnn_backbone()
        elif arch == "resnet18":
            self.backbone, dim = _resnet18_backbone()
        else:
            raise ValueError(f"Architecture inconnue : {arch!r} (choix : {ARCHS})")
        self.embed = nn.Linear(dim, embed_dim)
        self.head = nn.Sequential(nn.ReLU(), nn.Dropout(dropout), nn.Linear(embed_dim, n_classes))

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        return self.embed(self.backbone(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embedding(x))


# --------------------------------------------------------------------------- données


class _ImageDataset(Dataset):
    """Images lues sur disque ; `labels=None` pour l'extraction (la cible vaut alors -1)."""

    def __init__(self, paths: Sequence[Path], labels: np.ndarray | None, transform) -> None:
        self.paths = list(paths)
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        with Image.open(self.paths[index]) as img:
            tensor = self.transform(img.convert("RGB"))
        return tensor, -1 if self.labels is None else int(self.labels[index])


def scratch_transform(size: int, mean: Sequence[float], std: Sequence[float], train: bool):
    """Augmentation légère au train ; simple redimensionnement à l'évaluation et à l'extraction."""
    normalize = transforms.Normalize(mean, std)
    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(size, scale=(0.7, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
                transforms.ToTensor(),
                normalize,
            ]
        )
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(), normalize])


def compute_mean_std(paths: Sequence[Path], size: int) -> tuple[list[float], list[float]]:
    """Moyenne et écart-type par canal (échelle [0, 1]) sur les images redimensionnées.

    À calculer sur le train uniquement. L'écart-type est borné par 1e-6 pour éviter une division
    par zéro dans la normalisation.
    """
    to_tensor = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor()])
    total, total_sq, count = torch.zeros(3).double(), torch.zeros(3).double(), 0
    for path in paths:
        with Image.open(path) as img:
            pixels = to_tensor(img.convert("RGB")).double()
        total += pixels.sum(dim=(1, 2))
        total_sq += (pixels**2).sum(dim=(1, 2))
        count += pixels.shape[1] * pixels.shape[2]
    mean = total / count
    std = (total_sq / count - mean**2).clamp_min(0).sqrt().clamp_min(1e-6)
    return mean.tolist(), std.tolist()


def class_weights(targets: Sequence[int], n_classes: int) -> torch.Tensor:
    """Poids inversement proportionnels aux effectifs : N / (K * n_classe)."""
    counts = np.bincount(np.asarray(targets, dtype=int), minlength=n_classes).astype(float)
    if (counts == 0).any():
        raise ValueError("Une classe n'a aucun exemple dans le train")
    return torch.tensor(len(targets) / (n_classes * counts), dtype=torch.float32)


def class_names(table: pd.DataFrame) -> list[str]:
    """Classes apprises : les labels des groupes `trainable`, triés."""
    return sorted(str(label) for label in table.loc[table["trainable"], "label"].unique())


def select_split(
    table: pd.DataFrame,
    split: str,
    classes: Sequence[str],
    path_for: Callable[[str], Path | str],
) -> tuple[list[Path], np.ndarray]:
    """Chemins d'images et indices de classe d'un split (lignes `trainable`, une par URL)."""
    rows = table[(table["split"] == split) & table["trainable"] & table["image_url"].notna()]
    rows = rows.drop_duplicates("image_url")
    index = {name: i for i, name in enumerate(classes)}
    paths = [Path(path_for(url)) for url in rows["image_url"]]
    return paths, rows["label"].map(index).to_numpy()


# --------------------------------------------------------------------------- entraînement


def _resolve_device(device: str | torch.device | None) -> torch.device:
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _run_epoch(model, loader, loss_fn, device, optimizer=None):
    """Une passe sur `loader` (entraîne si `optimizer` est donné) : perte, prédictions, cibles."""
    training = optimizer is not None
    model.train(training)
    total_loss, predictions, targets = 0.0, [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            predictions.append(logits.argmax(dim=1).cpu())
            targets.append(labels.cpu())
    y_pred, y_true = torch.cat(predictions).numpy(), torch.cat(targets).numpy()
    return total_loss / len(y_true), y_pred, y_true


def train(
    table: pd.DataFrame,
    path_for: Callable[[str], Path | str],
    config: TrainConfig = TrainConfig(),  # noqa: B008 (dataclass gelé)
    checkpoint: Path | None = None,
    device: str | torch.device | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Entraîne le réseau sur le train, arrêt anticipé sur le macro-F1 de validation.

    Renvoie l'historique par epoch et le chemin du checkpoint du meilleur modèle.
    """
    set_seed(config.seed)
    device = _resolve_device(device)
    classes = class_names(table)
    train_paths, train_y = select_split(table, "train", classes, path_for)
    val_paths, val_y = select_split(table, "val", classes, path_for)
    if not train_paths or not val_paths:
        raise ValueError("Le train et la validation doivent contenir au moins une image")

    mean, std = compute_mean_std(train_paths, config.image_size)
    train_set = _ImageDataset(
        train_paths, train_y, scratch_transform(config.image_size, mean, std, train=True)
    )
    val_set = _ImageDataset(
        val_paths, val_y, scratch_transform(config.image_size, mean, std, train=False)
    )
    generator = torch.Generator().manual_seed(config.seed)
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=len(train_set) > config.batch_size,  # BatchNorm refuse un lot d'une image
        num_workers=config.num_workers,
        generator=generator,
    )
    val_loader = DataLoader(val_set, batch_size=config.batch_size, num_workers=config.num_workers)

    model = EmbeddingNet(config.arch, len(classes), config.embed_dim, config.dropout).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_y, len(classes)).to(device))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)

    all_classes = np.arange(len(classes))
    best_f1, best_epoch, best_state, stale, history = -1.0, 0, None, 0, []
    for epoch in range(1, config.epochs + 1):
        train_loss, train_pred, train_true = _run_epoch(
            model, train_loader, loss_fn, device, optimizer
        )
        val_loss, val_pred, val_true = _run_epoch(model, val_loader, loss_fn, device)
        scheduler.step()
        val_f1 = f1_score(val_true, val_pred, labels=all_classes, average="macro", zero_division=0)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": float((train_pred == train_true).mean()),
                "val_loss": val_loss,
                "val_acc": float((val_pred == val_true).mean()),
                "val_macro_f1": float(val_f1),
            }
        )
        logger.info(
            "epoch %d | train %.3f | val %.3f | val macro-F1 %.3f",
            epoch,
            train_loss,
            val_loss,
            val_f1,
        )
        if val_f1 > best_f1 + 1e-4:
            best_f1, best_epoch, stale = float(val_f1), epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= config.patience:
                logger.info("Arrêt anticipé à l'epoch %d (meilleure : %d)", epoch, best_epoch)
                break

    path = Path(checkpoint) if checkpoint else SCRATCH_CHECKPOINT_DIR / f"{config.arch}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "classes": classes,
            "mean": mean,
            "std": std,
            "config": asdict(config),
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_f1,
        },
        path,
    )
    logger.info("Checkpoint : %s (epoch %d, macro-F1 val %.3f)", path, best_epoch, best_f1)

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(path.with_name(f"{path.stem}_history.csv"), index=False)

    return history_frame, path
    # return pd.DataFrame(history), path


# --------------------------------------------------------------------------- évaluation


def _load_model(checkpoint: Path, device: torch.device) -> tuple[EmbeddingNet, dict]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    cfg = ckpt["config"]
    model = EmbeddingNet(cfg["arch"], len(ckpt["classes"]), cfg["embed_dim"], cfg["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def _eval_transform(ckpt: dict):
    return scratch_transform(ckpt["config"]["image_size"], ckpt["mean"], ckpt["std"], train=False)


@torch.no_grad()
def evaluate(
    checkpoint: Path,
    table: pd.DataFrame,
    path_for: Callable[[str], Path | str],
    split: str = "val",
    device: str | torch.device | None = None,
) -> pd.DataFrame:
    """Précision, rappel, F1 et support par classe sur un split.

    Ne regarde 'test' qu'à la fin, une seule fois, une fois les hyperparamètres figés.
    """
    device = _resolve_device(device)
    model, ckpt = _load_model(Path(checkpoint), device)
    paths, y_true = select_split(table, split, ckpt["classes"], path_for)
    loader = DataLoader(_ImageDataset(paths, y_true, _eval_transform(ckpt)), batch_size=64)
    y_pred = np.concatenate(
        [model(images.to(device)).argmax(dim=1).cpu().numpy() for images, _ in loader]
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(ckpt["classes"])),
        target_names=ckpt["classes"],
        output_dict=True,
        zero_division=0,
    )
    return pd.DataFrame(report).T


class ScratchExtractor:
    """Embeddings du CNN from scratch (couche avant la tête de classification), L2-normalisés."""

    def __init__(
        self,
        checkpoint: Path,
        batch_size: int = SCRATCH_BATCH_SIZE,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.model, ckpt = _load_model(Path(checkpoint), self.device)
        self.name = f"scratch_{ckpt['config']['arch']}"
        self.batch_size = batch_size
        self.transform = _eval_transform(ckpt)

    @torch.no_grad()
    def extract(self, paths: Sequence[Path | str]) -> np.ndarray:
        loader = DataLoader(
            _ImageDataset([Path(p) for p in paths], None, self.transform),
            batch_size=self.batch_size,
        )
        outputs = [
            self.model.embedding(images.to(self.device)).cpu().numpy() for images, _ in loader
        ]
        return l2_normalize(np.concatenate(outputs))