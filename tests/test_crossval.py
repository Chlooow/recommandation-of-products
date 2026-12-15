import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.partie2 import crossval


def _table(n_groups=60, per_group=2, seed=0):
    rng = np.random.default_rng(seed)
    labels = np.array(["a", "b", "c"])
    rows = []
    for g in range(n_groups):
        split = "train" if g < 36 else "val" if g < 48 else "test"
        label = labels[g % 3]
        trainable = g % 20 != 0  # quelques groupes non entraînables
        for _ in range(per_group):
            rows.append((g, label if trainable else None, trainable, split))
    return pd.DataFrame(rows, columns=["group_id", "label", "trainable", "split"])


def test_make_folds_one_fold_per_group_and_test_excluded():
    table = _table()
    folds = crossval.make_folds(table, n_splits=4, seed=1)
    assert folds["group_id"].is_unique
    pool_groups = set(table.loc[table["split"] != "test", "group_id"])
    assert set(folds["group_id"]) == pool_groups  # le test n'a aucun pli
    assert sorted(folds["fold"].unique()) == [0, 1, 2, 3]


def test_make_folds_is_deterministic_and_seed_dependent():
    table = _table()
    a = crossval.make_folds(table, n_splits=4, seed=1)
    b = crossval.make_folds(table, n_splits=4, seed=1)
    c = crossval.make_folds(table, n_splits=4, seed=2)
    assert a.equals(b) and not a["fold"].equals(c["fold"])


def test_make_folds_stratified_every_class_in_every_fold():
    table = _table()
    folds = crossval.make_folds(table, n_splits=4, seed=1)
    merged = table.merge(folds, on="group_id")
    merged = merged[merged["trainable"]]
    assert (merged.groupby("fold")["label"].nunique() == 3).all()


def test_make_folds_rejects_group_split_across_splits_and_missing_columns():
    table = _table()
    table.loc[0, "split"] = "val"  # le groupe 0 a une ligne train... et une ligne val
    table.loc[1, "split"] = "train"
    with pytest.raises(ValueError, match="plusieurs splits"):
        crossval.make_folds(table)
    with pytest.raises(ValueError, match="manquantes"):
        crossval.make_folds(table.drop(columns=["label"]))


def test_fold_view_roles_and_test_untouched():
    table = _table()
    folds = crossval.make_folds(table, n_splits=4, seed=1)
    view = crossval.fold_view(table, folds, 2)
    row_fold = table["group_id"].map(folds.set_index("group_id")["fold"])
    assert (view.loc[row_fold == 2, "split"] == "val").all()
    assert (view.loc[(row_fold != 2) & row_fold.notna(), "split"] == "train").all()
    assert (view.loc[row_fold.isna(), "split"] == "test").all()  # test jamais utilisé
    assert table["split"].isin(["train", "val", "test"]).all() and "val" in set(table["split"])  # original intact


def test_cross_validate_frozen_and_builder_masks():
    table = _table()
    folds = crossval.make_folds(table, n_splits=4, seed=1)
    rng = np.random.default_rng(0)
    x = rng.normal(size=(len(table), 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    seen = []

    def build(train_mask):
        seen.append(train_mask.copy())
        return {"fake": x}

    result = crossval.cross_validate(build, table, folds, variants=("raw", "centered"), k=3)
    assert len(seen) == 4
    row_fold = table["group_id"].map(folds.set_index("group_id")["fold"])
    for fold, mask in enumerate(seen):  # jamais de ligne du pli évalué ni du test dans l'apprentissage
        assert not mask[(row_fold == fold).to_numpy()].any()
        assert not mask[(table["split"] == "test").to_numpy()].any()
    assert sorted(result.auc["fold"].unique()) == [0, 1, 2, 3]
    assert len(result.auc) == 4 * 2 and len(result.precision) == 4 * 2
    frozen = crossval.cross_validate({"fake": x}, table, folds, variants=("raw",), k=3)
    assert frozen.auc["fold"].nunique() == 4


def test_cross_validate_sparse_raw_only():
    table = _table()
    folds = crossval.make_folds(table, n_splits=4, seed=1)
    x = sparse.random(len(table), 12, density=0.5, format="csr", random_state=0)
    crossval.cross_validate({"sp": x}, table, folds, variants=("raw",), k=3)
    # mélange creux + dense avec « centered » : le creux est évalué en raw, le dense dans les deux variantes
    dense = np.random.default_rng(0).normal(size=(len(table), 6)).astype(np.float32)
    mixed = crossval.cross_validate({"sp": x, "de": dense}, table, folds, variants=("raw", "centered"), k=3)
    seen = set(zip(mixed.auc["descripteur"], mixed.auc["variante"]))
    assert seen == {("sp", "raw"), ("de", "raw"), ("de", "centered")}
    assert mixed.auc["fold"].nunique() == 4


def test_summarize_folds_and_pool_per_class():
    auc = pd.DataFrame(
        {"descripteur": ["d"] * 3, "variante": ["raw"] * 3, "fold": [0, 1, 2], "auc": [0.6, 0.7, 0.8]}
    )
    s = crossval.summarize_folds(auc, "auc").iloc[0]
    assert s["moyenne"] == pytest.approx(0.7) and s["ecart_type"] == pytest.approx(0.1) and s["n_plis"] == 3
    per_class = pd.DataFrame(
        {
            "descripteur": "d", "variante": "raw", "classe": "x", "fold": [0, 1, 2],
            "support": [5, 7, 4], "n_paires_intra": [10, 30, 0], "auc": [0.5, 0.9, np.nan],
        }
    )  # fmt: skip
    pooled = crossval.pool_per_class(per_class).iloc[0]
    assert pooled["support"] == 16 and pooled["n_plis_valides"] == 2
    assert pooled["auc"] == pytest.approx((0.5 * 10 + 0.9 * 30) / 40)


def test_save_and_load_folds_roundtrip(tmp_path):
    folds = crossval.make_folds(_table(), n_splits=4, seed=1)
    crossval.save_folds(folds, tmp_path / "sub" / "folds.csv")
    assert crossval.load_folds(tmp_path / "sub" / "folds.csv").equals(folds)