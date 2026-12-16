"""Descripteurs basés sur le deep learning : fine-tuning et sonde linéaire.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T

from src.config import (
    FINETUNE_BATCH_SIZE,
    FINETUNE_CHECKPOINT_DIR,
    FINETUNE_DROPOUT,
    FINETUNE_EPOCHS,
    FINETUNE_LR_BACKBONE,
    FINETUNE_LR_HEAD,
    FINETUNE_NUM_WORKERS,
    FINETUNE_PATIENCE,
    FINETUNE_UNFREEZE,
    FINETUNE_WEIGHT_DECAY,
    MODEL_INPUT_SIZE,
    SEED,
)
from src.partie2.image_transforms import make_augmentation, make_transform
from src.partie2.base import l2_normalize
from src.partie2.deep_learning.pretrained import TorchvisionExtractor

# Fonctions internes de scratch.py réutilisées telles quelles (même boucle, mêmes datasets).
from src.partie2.deep_learning.scratch import (
    _ImageDataset,
    _resolve_device,
    _run_epoch,
    class_names,
    class_weights,
    select_split,
    set_seed,
)

__all__ = [
    "FineTuneConfig",
    "FineTuneNet",
    "FineTunedExtractor",
    "ProbeResult",
    "align_labels",
    "evaluate_finetuned",
    "finetune",
    "linear_probe",
]

logger = logging.getLogger(__name__)

RESNET50_FEATURES = 2048


def align_labels(
    table: pd.DataFrame, urls: Sequence[str], *, image_col: str = "image_url"
) -> pd.DataFrame:
    """Aligne la table de split sur l'ordre des embeddings (une ligne par URL de `urls`).

    Plusieurs lignes du tableau peuvent partager la même image : elles appartiennent alors au
    même groupe donc au même split. Une ligne est « entraînable » seulement si toutes les
    lignes de cette image le sont. Les URL absentes de la table sont marquées non entraînables.

    Colonnes renvoyées : split, label, trainable.
    """
    # grouped = table.groupby(image_col).agg(
    #     split=("split", "first"),
    #     n_splits=("split", "nunique"),
    #     label=("label", "first"),
    #     trainable=("trainable", "all"),
    # )
    aggregations = {
        "split": ("split", "first"),
        "n_splits": ("split", "nunique"),
        "label": ("label", "first"),
        "trainable": ("trainable", "all"),
    }
    if "group_id" in table.columns:
        aggregations["group_id"] = ("group_id", "first")
    grouped = table.groupby(image_col).agg(**aggregations)
    
    if (grouped["n_splits"] > 1).any():
        raise ValueError("Une même image apparaît dans plusieurs splits : fuite possible")
    aligned = grouped.drop(columns="n_splits").reindex(list(urls))
    n_missing = int(aligned["split"].isna().sum())
    if n_missing:
        logger.warning("%d URL absentes de la table de split (exclues de la sonde)", n_missing)
    aligned["trainable"] = aligned["trainable"].fillna(False).astype(bool)
    return aligned


@dataclass(frozen=True)
class ProbeResult:
    """Résultat de la sonde linéaire sur la validation."""

    c: float
    val_macro_f1: float
    val_accuracy: float
    report: pd.DataFrame  # une ligne par classe : precision, recall, f1-score, support
    model: LogisticRegression


def _select(
    embeddings: np.ndarray, aligned: pd.DataFrame, split: str
) -> tuple[np.ndarray, np.ndarray]:
    mask = ((aligned["split"] == split) & aligned["trainable"]).to_numpy()
    return embeddings[mask], aligned.loc[mask, "label"].to_numpy()


def linear_probe(
    embeddings: np.ndarray,
    aligned: pd.DataFrame,
    *,
    c_grid: Sequence[float],
    seed: int,
    max_iter: int = 2000,
) -> ProbeResult:
    """Régression logistique sur embeddings gelés : train pour l'ajustement, val pour choisir C.

    `embeddings` doit être dans le même ordre que `aligned` (cf. `align_labels`). Les classes
    sont pondérées de façon équilibrée (inverse de leur fréquence dans le train).
    """
    if len(embeddings) != len(aligned):
        raise ValueError("`embeddings` et `aligned` doivent avoir la même longueur")
    x_train, y_train = _select(embeddings, aligned, "train")
    x_val, y_val = _select(embeddings, aligned, "val")
    if len(x_train) == 0 or len(x_val) == 0:
        raise ValueError("Train ou validation vide après filtrage des lignes entraînables")

    best: tuple[float, float, LogisticRegression, np.ndarray] | None = None
    for c in c_grid:
        model = LogisticRegression(
            C=c, class_weight="balanced", max_iter=max_iter, random_state=seed
        )
        model.fit(x_train, y_train)
        pred = model.predict(x_val)
        score = float(f1_score(y_val, pred, average="macro", zero_division=0))
        logger.info("Sonde linéaire C=%g : macro-F1 val = %.4f", c, score)
        if best is None or score > best[0]:
            best = (score, c, model, pred)
    assert best is not None  # c_grid non vide (sinon boucle vide)
    score, c, model, pred = best
    report = pd.DataFrame(classification_report(y_val, pred, output_dict=True, zero_division=0)).T
    return ProbeResult(
        c=c,
        val_macro_f1=score,
        val_accuracy=float(accuracy_score(y_val, pred)),
        report=report,
        model=model,
    )


# --------------------------------------------------------------------------- fine-tuning


@dataclass(frozen=True)
class FineTuneConfig:
    """Hyperparamètres du fine-tuning (valeurs par défaut dans config.py)."""

    unfreeze: tuple[str, ...] = FINETUNE_UNFREEZE
    image_size: int = MODEL_INPUT_SIZE
    batch_size: int = FINETUNE_BATCH_SIZE
    epochs: int = FINETUNE_EPOCHS
    lr_head: float = FINETUNE_LR_HEAD
    lr_backbone: float = FINETUNE_LR_BACKBONE
    weight_decay: float = FINETUNE_WEIGHT_DECAY
    dropout: float = FINETUNE_DROPOUT
    patience: int = FINETUNE_PATIENCE
    num_workers: int = FINETUNE_NUM_WORKERS
    pretrained: bool = True  # False uniquement pour les tests (évite le téléchargement)
    seed: int = SEED


class FineTuneNet(nn.Module):
    """ResNet50 (poids ImageNet épinglés) dont seuls `unfreeze` et la tête sont entraînés.

    Le backbone est celui de `TorchvisionExtractor("resnet50")` : « avant » et « après »
    partent donc exactement des mêmes poids. Les blocs gelés restent en mode évaluation même
    pendant l'entraînement, pour ne pas modifier leurs statistiques BatchNorm avec de petits lots.
    """

    def __init__(self, n_classes: int, config: FineTuneConfig) -> None:
        super().__init__()
        self.backbone = TorchvisionExtractor("resnet50", pretrained=config.pretrained).model
        children = [name for name, _ in self.backbone.named_children()]
        unknown = set(config.unfreeze) - set(children)
        if unknown:
            raise ValueError(f"Blocs inconnus : {sorted(unknown)} (choix : {children})")
        self._frozen = [name for name in children if name not in config.unfreeze]
        for name in self._frozen:
            for param in getattr(self.backbone, name).parameters():
                param.requires_grad = False
        self.head = nn.Sequential(
            nn.Dropout(config.dropout), nn.Linear(RESNET50_FEATURES, n_classes)
        )

    def train(self, mode: bool = True) -> FineTuneNet:
        super().train(mode)
        for name in self._frozen:  # les blocs gelés ne mettent jamais à jour leur BatchNorm
            getattr(self.backbone, name).eval()
        return self

    def embedding(self, x: torch.Tensor) -> torch.Tensor:
        """Vecteur de 2048 dimensions avant la tête (même espace que l'extraction gelée)."""
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.embedding(x))


def _train_transform(size: int) -> T.Compose:
    return T.Compose([make_augmentation(), make_transform("imagenet", size)])


def finetune(
    table: pd.DataFrame,
    path_for: Callable[[str], Path | str],
    config: FineTuneConfig = FineTuneConfig(),  # noqa: B008 (dataclass gelé)
    checkpoint: Path | None = None,
    device: str | torch.device | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Fine-tune ResNet50 sur le train, arrêt anticipé sur le macro-F1 de validation.

    Seuls les splits `train` et `val` sont lus. Renvoie l'historique par epoch et le chemin du
    checkpoint du meilleur epoch (choisi sur la validation : score légèrement optimiste).
    """
    set_seed(config.seed)
    device = _resolve_device(device)
    classes = class_names(table)
    train_paths, train_y = select_split(table, "train", classes, path_for)
    val_paths, val_y = select_split(table, "val", classes, path_for)
    if not train_paths or not val_paths:
        raise ValueError("Le train et la validation doivent contenir au moins une image")

    train_set = _ImageDataset(train_paths, train_y, _train_transform(config.image_size))
    val_set = _ImageDataset(val_paths, val_y, make_transform("imagenet", config.image_size))
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=len(train_set) > config.batch_size,  # BatchNorm refuse un lot d'une image
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.seed),
    )
    val_loader = DataLoader(val_set, batch_size=config.batch_size, num_workers=config.num_workers)

    model = FineTuneNet(len(classes), config).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weights(train_y, len(classes)).to(device))
    groups = [{"params": model.head.parameters(), "lr": config.lr_head}]
    backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": config.lr_backbone})
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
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
                logger.info("Arrêt anticipé à l'epoch %d (meilleur : %d)", epoch, best_epoch)
                break

    default_name = "resnet50_" + "_".join(config.unfreeze) + ".pt"
    path = Path(checkpoint) if checkpoint else FINETUNE_CHECKPOINT_DIR / default_name
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "classes": classes,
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


def _load_finetuned(checkpoint: Path, device: torch.device) -> tuple[FineTuneNet, dict]:
    ckpt = torch.load(checkpoint, map_location=device, weights_only=True)
    config = FineTuneConfig(**{**ckpt["config"], "pretrained": False})  # poids lus du checkpoint
    model = FineTuneNet(len(ckpt["classes"]), config)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


@torch.no_grad()
def evaluate_finetuned(
    checkpoint: Path,
    table: pd.DataFrame,
    path_for: Callable[[str], Path | str],
    split: str = "val",
    device: str | torch.device | None = None,
) -> pd.DataFrame:
    """Précision, rappel, F1 et support par classe sur un split (même format que `evaluate`).

    Ne regarde 'test' qu'à la fin, une seule fois, une fois les hyperparamètres figés.
    """
    device = _resolve_device(device)
    model, ckpt = _load_finetuned(Path(checkpoint), device)
    size = ckpt["config"]["image_size"]
    paths, y_true = select_split(table, split, ckpt["classes"], path_for)
    loader = DataLoader(
        _ImageDataset(paths, y_true, make_transform("imagenet", size)), batch_size=32
    )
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


class FineTunedExtractor:
    """Embeddings 2048-d du ResNet50 fine-tuné (avant la tête), L2-normalisés."""

    def __init__(
        self,
        checkpoint: Path,
        batch_size: int = FINETUNE_BATCH_SIZE,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = _resolve_device(device)
        self.model, ckpt = _load_finetuned(Path(checkpoint), self.device)
        self.name = "resnet50_ft"
        self.batch_size = batch_size
        self.transform = make_transform("imagenet", ckpt["config"]["image_size"])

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