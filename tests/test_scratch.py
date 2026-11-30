"""Tests de src/partie2/deep_learning/scratch.py sur des images synthétiques."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.partie2.deep_learning import scratch

COLORS = {"Gel": (200, 30, 30), "Cream": (30, 200, 30), "Spray": (30, 30, 200)}
PER_SPLIT = {"train": 18, "val": 6, "test": 6}


def _make_dataset(tmp_path):
    """3 classes séparables par la couleur, bruitées ; 18 train / 6 val / 6 test par classe."""
    rng = np.random.default_rng(0)
    rows = []
    for label, color in COLORS.items():
        for split, count in PER_SPLIT.items():
            for i in range(count):
                url = f"{label}-{split}-{i}"
                noise = rng.normal(0, 15, size=(48, 48, 3))
                pixels = np.clip(np.array(color) + noise, 0, 255).astype(np.uint8)
                Image.fromarray(pixels).save(tmp_path / f"{url}.png")
                rows.append(
                    {"image_url": url, "label": label, "trainable": True, "split": split}
                )
    return pd.DataFrame(rows), lambda url: tmp_path / f"{url}.png"


def _small_config(**overrides):
    params = {
        "image_size": 32,
        "embed_dim": 16,
        "batch_size": 16,
        "epochs": 12,
        "lr": 3e-3,
        "patience": 12,
        "dropout": 0.0,
        "num_workers": 0,
    }
    return scratch.TrainConfig(**{**params, **overrides})


@pytest.mark.parametrize("arch", scratch.ARCHS)
def test_embedding_net_shapes(arch):
    net = scratch.EmbeddingNet(arch, n_classes=4, embed_dim=8, dropout=0.0)
    images = torch.randn(2, 3, 64, 64)
    assert net(images).shape == (2, 4)
    assert net.embedding(images).shape == (2, 8)


def test_embedding_net_rejects_unknown_architecture():
    with pytest.raises(ValueError):
        scratch.EmbeddingNet("vit", n_classes=4, embed_dim=8, dropout=0.0)


def test_class_weights_are_inverse_to_frequency():
    weights = scratch.class_weights([0, 0, 0, 1], n_classes=2)
    assert weights.tolist() == pytest.approx([4 / (2 * 3), 4 / (2 * 1)])
    with pytest.raises(ValueError):
        scratch.class_weights([0, 0], n_classes=2)  # la classe 1 n'a aucun exemple


def test_compute_mean_std_on_a_solid_image(tmp_path):
    Image.new("RGB", (20, 20), (255, 0, 0)).save(tmp_path / "red.png")
    mean, std = scratch.compute_mean_std([tmp_path / "red.png"], size=8)
    assert mean == pytest.approx([1.0, 0.0, 0.0])
    assert min(std) >= 1e-6  # borné, jamais nul


def test_select_split_keeps_trainable_rows_once_per_url():
    table = pd.DataFrame(
        {
            "image_url": ["a", "a", "b", None, "c"],
            "label": ["Gel", "Gel", "Cream", "Gel", "Cream"],
            "trainable": [True, True, False, True, True],
            "split": ["train", "train", "train", "train", "val"],
        }
    )
    paths, labels = scratch.select_split(table, "train", ["Cream", "Gel"], lambda u: f"{u}.png")
    assert [p.name for p in paths] == ["a.png"]  # doublon retiré, non entraînable et NaN écartés
    assert labels.tolist() == [1]


def test_train_learns_then_extracts_and_evaluates(tmp_path):
    table, path_for = _make_dataset(tmp_path)
    history, checkpoint = scratch.train(
        table, path_for, _small_config(), checkpoint=tmp_path / "ckpt" / "model.pt"
    )

    assert checkpoint.exists()
    saved_history = pd.read_csv(checkpoint.with_name("model_history.csv"))
    assert len(saved_history) == len(history)  # l'historique est écrit à côté du checkpoint
    assert history["val_macro_f1"].max() > 0.9  # classes triviales : le réseau doit les apprendre

    extractor = scratch.ScratchExtractor(checkpoint, batch_size=8)
    paths = [path_for(url) for url in table["image_url"]]
    embeddings = extractor.extract(paths)
    assert embeddings.shape == (len(paths), 16)
    assert np.linalg.norm(embeddings, axis=1) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(embeddings, extractor.extract(paths), atol=1e-5)  # déterministe en éval

    report = scratch.evaluate(checkpoint, table, path_for, split="test")
    assert report.loc[list(COLORS), "support"].sum() == PER_SPLIT["test"] * len(COLORS)
    assert report.loc["accuracy", "f1-score"] > 0.8


def test_train_is_reproducible_with_the_same_seed(tmp_path):
    table, path_for = _make_dataset(tmp_path)
    config = _small_config(epochs=2)
    first, _ = scratch.train(table, path_for, config, checkpoint=tmp_path / "a.pt")
    second, _ = scratch.train(table, path_for, config, checkpoint=tmp_path / "b.pt")
    assert first["train_loss"].tolist() == pytest.approx(second["train_loss"].tolist(), rel=1e-4)