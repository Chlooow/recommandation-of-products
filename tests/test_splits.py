"""Tests de src/partie2/splits.py sur des données synthétiques."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.partie2 import splits


def test_normalize_text_strips_accents_and_punctuation():
    assert splits.normalize_text("Aloé  Locks • Shampoing") == "aloe locks shampoing"
    assert splits.normalize_text(float("nan")) == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hold it Right There! Gel (2oz)", "hold it right there gel"),
        ("Detangling Nectar 1.75 fl oz", "detangling nectar"),
        ("MOUSSE DEF Texture Foam Travel Size 3.4 oz", "mousse def texture foam"),
        ("No.4D DRY SHAMPOO FULL SIZE", "no 4d dry shampoo"),
        ("Huile de Nigelle 50ml", "huile de nigelle"),
        ("Indigo Rain Leave-In Conditioner Packet", "indigo rain leave in conditioner"),
    ],
)
def test_strip_size(raw, expected):
    assert splits.strip_size(raw) == expected


def test_product_key_without_name_links_nothing():
    assert splits.product_key("Brand", None) is None
    assert splits.product_key("Brand", "Gel 2oz") == splits.product_key("Brand", "Gel")


def test_build_groups_is_transitive_and_ignores_missing_keys():
    keys = pd.DataFrame(
        {
            "product": ["x", "x", None, None, "z"],
            "image": [None, "h", "h", None, None],
        }
    )
    groups = splits.build_groups(keys)
    assert groups[0] == groups[1] == groups[2]  # 0~1 par le nom, 1~2 par l'image
    assert groups[3] != groups[4]  # deux clés manquantes ne relient rien
    assert len(set(groups)) == 3


def test_group_label_table_flags_conflicts_rare_and_excluded_classes():
    groups = np.array([0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9])
    labels = ["A", "A", "A", "A", "B", "B", "B", "B", "Unclassified", "R", None]
    table = splits.group_label_table(
        groups, labels, min_class_size=3, excluded_labels=("Unclassified",)
    )

    assert bool(table.loc[3, "conflict"]) and pd.isna(table.loc[3, "label"])
    assert not table.loc[9, "conflict"]  # label manquant : pas un conflit
    expected = [True, True, True, False, True, True, True, False, False, False]
    assert table["trainable"].tolist() == expected


def _stratified_rows(n_groups=200):
    rng = np.random.default_rng(0)
    sizes = rng.integers(1, 4, size=n_groups)
    groups = np.repeat(np.arange(n_groups), sizes)
    strata = np.where(groups % 2 == 0, "A", "B")
    return groups, strata


def test_assign_splits_never_splits_a_group_and_is_deterministic():
    groups, strata = _stratified_rows()
    first = splits.assign_splits(groups, strata, seed=1)
    again = splits.assign_splits(groups, strata, seed=1)
    other = splits.assign_splits(groups, strata, seed=2)

    assert (first == again).all()
    assert (first != other).any()
    assert pd.Series(first).groupby(groups).nunique().eq(1).all()

    shares = pd.Series(first).value_counts(normalize=True)
    for name, ratio in zip(splits.SPLIT_NAMES, (0.70, 0.15, 0.15), strict=True):
        assert abs(shares[name] - ratio) < 0.06
    for stratum in ("A", "B"):  # chaque strate est présente dans chaque split
        assert set(first[strata == stratum]) == set(splits.SPLIT_NAMES)


def test_assign_splits_rejects_ratios_that_do_not_fit_the_buckets():
    groups, strata = _stratified_rows(60)
    with pytest.raises(ValueError):
        splits.assign_splits(groups, strata, ratios=(0.7, 0.2, 0.2))  # somme != 1
    with pytest.raises(ValueError):
        splits.assign_splits(groups, strata, ratios=(0.72, 0.14, 0.14))  # pas multiples de 5 %


def _make_catalog(tmp_path, n_per_class=40):
    rows = []
    contents = {}

    def add(label, pid, suffix, name):
        url = f"{pid}-{suffix}"
        contents[url] = pid
        rows.append(
            {
                "brand": "Brand",
                "name": name,
                "image_url": url,
                "product_url": f"p/{url}",
                "category_2": label,
            }
        )

    for label in ("Shampoo", "Gel", "Cream"):
        for i in range(n_per_class):
            pid = f"{label}-{i}"
            add(label, pid, "a", f"{pid} item")
            if i % 2 == 0:  # variante de format : autre URL, même image
                add(label, pid, "b", f"{pid} item 250ml")
    for i in range(6):  # classe rare
        add("Co-wash", f"Co-wash-{i}", "a", f"Co-wash-{i} item")
    contents["Gel-3-a"] = contents["Gel-1-a"] = "partagee"  # deux produits, une même image

    for url, content in contents.items():
        (tmp_path / f"{url}.jpg").write_text(content)
    df = pd.DataFrame(rows)
    df.loc[len(df)] = ["Brand", "Sans image", None, "p/none", "Gel"]  # image_url manquante
    return df, lambda url: tmp_path / f"{url}.jpg"


def test_build_split_table_end_to_end(tmp_path):
    df, path_for = _make_catalog(tmp_path)
    table = splits.build_split_table(
        df, path_for=path_for, ratios=(0.6, 0.2, 0.2), min_class_size=10, n_buckets=5
    )

    assert len(table) == len(df)
    splits.validate_split(table)
    assert set(table["split"]) == set(splits.SPLIT_NAMES)
    assert abs((table["split"] == "train").mean() - 0.6) < 0.1

    by_url = table.set_index("image_url")["group_id"]
    assert by_url["Shampoo-0-a"] == by_url["Shampoo-0-b"]  # variante de format regroupée
    assert by_url["Gel-1-a"] == by_url["Gel-3-a"]  # regroupés par l'image seule
    assert not table.loc[table["label"] == "Co-wash", "trainable"].any()
    assert table.loc[table["label"] == "Shampoo", "trainable"].all()


def test_validate_split_detects_a_leaking_group():
    table = pd.DataFrame({"group_id": [0, 0, 1], "split": ["train", "test", "val"]})
    with pytest.raises(ValueError):
        splits.validate_split(table)


def test_save_and_load_round_trip(tmp_path):
    df, path_for = _make_catalog(tmp_path)
    table = splits.build_split_table(
        df, path_for=path_for, ratios=(0.6, 0.2, 0.2), min_class_size=10, n_buckets=5
    )
    target = tmp_path / "out" / "split.csv"
    splits.save_split(table, target)
    loaded = splits.load_split(target)
    pd.testing.assert_frame_equal(loaded, table.reset_index(drop=True), check_dtype=False)