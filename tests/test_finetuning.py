import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from src.partie2.deep_learning import finetuning


def _make_data(n_per_class: int = 30, seed: int = 0):
    """3 classes bien séparées en 8 dimensions, split 60 % train / 40 % val."""
    rng = np.random.default_rng(seed)
    centers = np.eye(3, 8) * 5
    labels = np.repeat(["a", "b", "c"], n_per_class)
    x = centers[np.repeat(np.arange(3), n_per_class)] + rng.normal(size=(3 * n_per_class, 8))
    urls = [f"u{i}" for i in range(len(labels))]
    split = np.where(rng.random(len(labels)) < 0.6, "train", "val")
    table = pd.DataFrame({"image_url": urls, "label": labels, "split": split, "trainable": True})
    return x, urls, table


def test_align_labels_follows_url_order():
    _, urls, table = _make_data()
    shuffled = list(reversed(urls))
    aligned = finetuning.align_labels(table.sample(frac=1, random_state=1), shuffled)
    expected = table.set_index("image_url").loc[shuffled, "label"].to_numpy()
    assert aligned["label"].to_numpy().tolist() == expected.tolist()


def test_align_labels_marks_missing_urls_untrainable():
    _, urls, table = _make_data()
    aligned = finetuning.align_labels(table.iloc[:-5], urls)
    assert not aligned["trainable"].iloc[-5:].any()
    assert aligned["trainable"].iloc[:-5].all()


def test_align_labels_untrainable_if_any_row_of_image_untrainable():
    table = pd.DataFrame(
        {
            "image_url": ["x", "x"],
            "label": ["a", "b"],
            "split": ["train", "train"],
            "trainable": [True, False],
        }
    )
    assert not finetuning.align_labels(table, ["x"])["trainable"].iloc[0]


def test_align_labels_rejects_image_in_two_splits():
    table = pd.DataFrame(
        {
            "image_url": ["x", "x"],
            "label": ["a", "a"],
            "split": ["train", "val"],
            "trainable": [True, True],
        }
    )
    with pytest.raises(ValueError, match="plusieurs splits"):
        finetuning.align_labels(table, ["x"])


def test_linear_probe_separable_data():
    x, urls, table = _make_data()
    aligned = finetuning.align_labels(table, urls)
    result = finetuning.linear_probe(x, aligned, c_grid=(0.1, 1.0), seed=0)
    assert result.val_macro_f1 > 0.95
    assert result.c in (0.1, 1.0)
    assert {"a", "b", "c"} <= set(result.report.index)
    assert result.report.loc["a", "support"] > 0


def test_linear_probe_ignores_untrainable_rows():
    """Des lignes non entraînables (même mal étiquetées) équivalent à des lignes supprimées."""
    x, urls, table = _make_data()
    noisy = table.copy()
    flip = noisy.index[::4]
    noisy.loc[flip, "label"] = "c"
    noisy.loc[flip, "trainable"] = False
    aligned = finetuning.align_labels(noisy, urls)
    with_flagged = finetuning.linear_probe(x, aligned, c_grid=(1.0,), seed=0)
    keep = aligned["trainable"].to_numpy()
    removed = finetuning.linear_probe(x[keep], aligned[keep], c_grid=(1.0,), seed=0)
    assert with_flagged.val_macro_f1 == pytest.approx(removed.val_macro_f1)
    assert np.allclose(with_flagged.model.coef_, removed.model.coef_)


def test_linear_probe_never_reads_test_split():
    """Les lignes `test` ne doivent pas être utilisées : les supprimer ne change rien."""
    x, urls, table = _make_data()
    table.loc[table.index[::5], "split"] = "test"
    aligned = finetuning.align_labels(table, urls)
    with_test = finetuning.linear_probe(x, aligned, c_grid=(1.0,), seed=0)
    keep = (aligned["split"] != "test").to_numpy()
    without_test = finetuning.linear_probe(x[keep], aligned[keep], c_grid=(1.0,), seed=0)
    assert with_test.val_macro_f1 == pytest.approx(without_test.val_macro_f1)


def test_linear_probe_is_reproducible():
    x, urls, table = _make_data()
    aligned = finetuning.align_labels(table, urls)
    first = finetuning.linear_probe(x, aligned, c_grid=(0.1, 1.0), seed=3)
    second = finetuning.linear_probe(x, aligned, c_grid=(0.1, 1.0), seed=3)
    assert first.val_macro_f1 == second.val_macro_f1
    assert first.c == second.c


def test_linear_probe_rejects_length_mismatch():
    x, urls, table = _make_data()
    aligned = finetuning.align_labels(table, urls)
    with pytest.raises(ValueError, match="même longueur"):
        finetuning.linear_probe(x[:-1], aligned, c_grid=(1.0,), seed=0)


# --------------------------------------------------------------------------- fine-tuning

SIZE = 64


def _tiny_config(**overrides):
    base = {
        "unfreeze": ("layer4",),
        "image_size": SIZE,
        "batch_size": 8,
        "epochs": 2,
        "patience": 5,
        "pretrained": False,
        "seed": 0,
    }
    return finetuning.FineTuneConfig(**{**base, **overrides})


def test_only_unfrozen_blocks_and_head_are_trainable():
    model = finetuning.FineTuneNet(2, _tiny_config())
    trainable = {name.split(".")[0] for name, p in model.named_parameters() if p.requires_grad}
    assert trainable == {"backbone", "head"}
    backbone_trainable = {
        name.split(".")[1]
        for name, p in model.named_parameters()
        if p.requires_grad and name.startswith("backbone")
    }
    assert backbone_trainable == {"layer4"}


def test_unknown_block_is_rejected():
    with pytest.raises(ValueError, match="Blocs inconnus"):
        finetuning.FineTuneNet(2, _tiny_config(unfreeze=("layer9",)))


def test_frozen_batchnorm_stays_in_eval_mode_while_training():
    model = finetuning.FineTuneNet(2, _tiny_config())
    model.train()
    assert not model.backbone.bn1.training
    assert not model.backbone.layer1[0].bn1.training
    assert not model.backbone.layer3[0].bn1.training
    assert model.backbone.layer4[0].bn1.training
    assert model.head.training


def test_training_step_changes_only_unfrozen_parameters_and_buffers():
    torch.manual_seed(0)
    model = finetuning.FineTuneNet(2, _tiny_config())
    before = {k: v.clone() for k, v in model.state_dict().items()}
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    model.train()
    for _ in range(2):
        loss = torch.nn.functional.cross_entropy(
            model(torch.randn(4, 3, SIZE, SIZE)), torch.tensor([0, 1, 0, 1])
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    after = model.state_dict()
    frozen_keys = [k for k in before if not k.startswith(("backbone.layer4", "head"))]
    assert frozen_keys  # le test a bien quelque chose à vérifier
    for key in frozen_keys:
        assert torch.equal(before[key], after[key]), f"{key} (gelé) a changé"
    assert any(not torch.equal(before[k], after[k]) for k in before if k.startswith("head"))
    assert any(
        not torch.equal(before[k], after[k]) for k in before if k.startswith("backbone.layer4")
    )


def _tiny_dataset(tmp_path, n_train=16, n_val=8, n_test=8):
    """Deux classes de couleurs différentes ; les images du test n'existent PAS sur disque."""
    rng = np.random.default_rng(0)
    rows = []
    for split, count in (("train", n_train), ("val", n_val), ("test", n_test)):
        for i in range(count):
            label = "a" if i % 2 == 0 else "b"
            url = f"{split}_{i}"
            rows.append({"image_url": url, "label": label, "split": split, "trainable": True})
            if split != "test":
                base = np.array([220, 40, 40] if label == "a" else [40, 40, 220])
                pixels = np.clip(base + rng.normal(0, 15, (SIZE, SIZE, 3)), 0, 255)
                Image.fromarray(pixels.astype("uint8")).save(tmp_path / f"{url}.png")
    return pd.DataFrame(rows), lambda url: tmp_path / f"{url}.png"


def test_finetune_runs_never_reads_test_and_writes_outputs(tmp_path):
    table, path_for = _tiny_dataset(tmp_path)
    history, ckpt = finetuning.finetune(
        table, path_for, _tiny_config(), checkpoint=tmp_path / "ft.pt", device="cpu"
    )
    assert ckpt.exists()
    assert ckpt.with_name("ft_history.csv").exists()
    assert list(history["epoch"]) == [1, 2]
    assert {"train_loss", "val_macro_f1"} <= set(history.columns)
    saved = torch.load(ckpt, weights_only=True)
    assert saved["classes"] == ["a", "b"]
    assert 1 <= saved["best_epoch"] <= 2


def test_evaluate_and_extractor_from_checkpoint(tmp_path):
    table, path_for = _tiny_dataset(tmp_path)
    _, ckpt = finetuning.finetune(
        table, path_for, _tiny_config(), checkpoint=tmp_path / "ft.pt", device="cpu"
    )
    report = finetuning.evaluate_finetuned(ckpt, table, path_for, split="val", device="cpu")
    assert report.loc["a", "support"] + report.loc["b", "support"] == 8
    paths = [path_for(f"val_{i}") for i in range(4)]
    embeddings = finetuning.FineTunedExtractor(ckpt, device="cpu").extract(paths)
    assert embeddings.shape == (4, 2048)
    assert np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-5)


def test_finetune_is_reproducible(tmp_path):
    table, path_for = _tiny_dataset(tmp_path)
    first, _ = finetuning.finetune(
        table, path_for, _tiny_config(), checkpoint=tmp_path / "a.pt", device="cpu"
    )
    second, _ = finetuning.finetune(
        table, path_for, _tiny_config(), checkpoint=tmp_path / "b.pt", device="cpu"
    )
    assert first["train_loss"].tolist() == pytest.approx(second["train_loss"].tolist())