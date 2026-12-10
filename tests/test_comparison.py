"""Tests de la comparaison des descripteurs (séparation intra/inter-classe)."""

import numpy as np
import pandas as pd
import pytest

from src.partie2 import comparison


def _aligned(n_per_class=25, classes=("a", "b", "c"), seed=0):
    """Table alignée : train / val par image, un groupe distinct par image."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(classes, n_per_class)
    split = np.where(rng.random(len(labels)) < 0.5, "train", "val")
    return pd.DataFrame(
        {
            "split": split,
            "label": labels,
            "trainable": True,
            "group_id": np.arange(len(labels)),
        }
    )


def _normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _separated(aligned, seed=1, dim=8):
    rng = np.random.default_rng(seed)
    codes = pd.factorize(aligned["label"])[0]
    centers = np.eye(len(set(codes)), dim) * 5
    return _normalize(centers[codes] + rng.normal(size=(len(aligned), dim)))


def _random(aligned, seed=2, dim=8):
    return _normalize(np.random.default_rng(seed).normal(size=(len(aligned), dim)))


def test_separated_descriptor_scores_high_and_random_near_chance():
    aligned = _aligned(n_per_class=40)
    out = comparison.compare_descriptors(
        {"good": _separated(aligned), "noise": _random(aligned)},
        aligned,
        seed=0,
        variants=("raw",),
        n_boot=0,
    ).set_index("descripteur")
    assert out.loc["good", "auc"] > 0.95
    assert 0.4 < out.loc["noise", "auc"] < 0.6
    assert out.loc["good", "dist_intra"] < out.loc["good", "dist_inter"]


def test_same_group_pairs_are_excluded():
    """Des quasi-doublons (même groupe, mêmes vecteurs) ne doivent pas gonfler l'AUC."""
    n_groups, copies = 40, 3
    labels = np.repeat(["a", "b"], n_groups // 2 * copies)
    groups = np.repeat(np.arange(n_groups), copies)
    base = np.random.default_rng(3).normal(size=(n_groups, 8))
    x = _normalize(np.repeat(base, copies, axis=0))
    aligned = pd.DataFrame({"split": "val", "label": labels, "trainable": True, "group_id": groups})
    out = comparison.compare_descriptors(
        {"dup": x}, aligned, seed=0, variants=("raw",), n_boot=0
    ).iloc[0]
    assert 0.35 < out["auc"] < 0.65  # étiquettes sans lien avec les vecteurs : hasard
    no_groups = aligned.assign(group_id=np.arange(len(aligned)))
    inflated = comparison.compare_descriptors(
        {"dup": x}, no_groups, seed=0, variants=("raw",), n_boot=0
    ).iloc[0]
    assert inflated["auc"] > out["auc"]


def test_only_requested_split_is_used():
    aligned = _aligned(n_per_class=30)
    x = _separated(aligned)
    first = comparison.compare_descriptors(
        {"x": x}, aligned, seed=0, variants=("raw",), n_boot=0
    ).iloc[0]
    changed = x.copy()
    changed[(aligned["split"] == "train").to_numpy()] = _random(aligned)[
        (aligned["split"] == "train").to_numpy()
    ]
    second = comparison.compare_descriptors(
        {"x": changed}, aligned, seed=0, variants=("raw",), n_boot=0
    ).iloc[0]
    assert first["auc"] == pytest.approx(second["auc"])
    assert first["n_images"] == int((aligned["split"] == "val").sum())


def test_centering_uses_train_rows_only_and_normalizes():
    aligned = _aligned()
    x = _separated(aligned) + 3.0  # forte composante commune
    train = (aligned["split"] == "train").to_numpy()
    centered = comparison.center_embeddings(x, train)
    assert np.allclose(np.linalg.norm(centered, axis=1), 1.0)
    shifted = x.copy()
    shifted[~train] += 10.0  # changer val ne doit pas changer la moyenne de centrage
    mean_before = x[train].mean(axis=0)
    mean_after = shifted[train].mean(axis=0)
    assert np.allclose(mean_before, mean_after)
    assert np.allclose(centered[train], comparison.center_embeddings(shifted, train)[train])


def test_centering_changes_a_compressed_descriptor():
    aligned = _aligned(n_per_class=40)
    x = _normalize(_separated(aligned) * 0.3 + 5.0)  # tous les vecteurs dans un même cône
    out = comparison.compare_descriptors(
        {"x": x}, aligned, seed=0, variants=("raw", "centered"), n_boot=0
    ).set_index("variante")
    assert out.loc["centered", "dist_intra"] > out.loc["raw", "dist_intra"]  # échelle étalée
    assert out.loc["centered", "auc"] >= out.loc["raw", "auc"] - 1e-9


def test_bootstrap_interval_is_reproducible_and_brackets_estimate():
    aligned = _aligned(n_per_class=40)
    x = _separated(aligned)
    first = comparison.compare_descriptors(
        {"x": x}, aligned, seed=5, variants=("raw",), n_boot=30
    ).iloc[0]
    second = comparison.compare_descriptors(
        {"x": x}, aligned, seed=5, variants=("raw",), n_boot=30
    ).iloc[0]
    assert first["auc_lo"] == second["auc_lo"] and first["auc_hi"] == second["auc_hi"]
    assert first["auc_lo"] <= first["auc"] <= first["auc_hi"] + 1e-9
    assert 0.0 <= first["auc_lo"] <= first["auc_hi"] <= 1.0


def test_per_class_reports_support_and_nan_for_tiny_class():
    aligned = _aligned(n_per_class=30, classes=("a", "b", "c"))
    # classe « rare » : une seule image de validation
    rare = aligned.index[aligned["label"] == "c"]
    aligned.loc[rare, "split"] = "train"
    aligned.loc[rare[0], "split"] = "val"
    out = comparison.per_class_separation({"x": _separated(aligned)}, aligned)
    by_class = out.set_index("classe")
    assert by_class.loc["c", "support"] == 1
    assert np.isnan(by_class.loc["c", "auc"])
    assert by_class.loc["a", "auc"] > 0.9
    assert by_class.loc["a", "support"] == int(
        ((aligned["label"] == "a") & (aligned["split"] == "val")).sum()
    )


def test_input_validation():
    aligned = _aligned()
    x = _separated(aligned)
    with pytest.raises(ValueError, match="Colonnes manquantes"):
        comparison.compare_descriptors({"x": x}, aligned.drop(columns="group_id"), seed=0)
    with pytest.raises(ValueError, match="même longueur"):
        comparison.compare_descriptors({"x": x[:-1]}, aligned, seed=0)
    with pytest.raises(ValueError, match="Variantes inconnues"):
        comparison.compare_descriptors({"x": x}, aligned, seed=0, variants=("zscore",))
    with pytest.raises(ValueError, match="Aucune image"):
        comparison.compare_descriptors({"x": x}, aligned, seed=0, population="test")


def test_pick_queries_is_reproducible_one_per_class_and_skips_small_classes():
    aligned = _aligned(n_per_class=40, classes=("a", "b", "c"))
    rare = aligned.index[aligned["label"] == "c"]
    aligned.loc[rare, "split"] = "train"
    aligned.loc[rare[:3], "split"] = "val"  # classe « c » : 3 images en validation
    first = comparison.pick_queries(aligned, seed=1, min_support=10)
    second = comparison.pick_queries(aligned, seed=1, min_support=10)
    assert first.equals(second)
    assert set(first["classe"]) == {"a", "b"}
    chosen = aligned.loc[first["index"]]
    assert (chosen["split"] == "val").all()
    assert list(chosen["label"]) == list(first["classe"])


def test_nearest_neighbors_excludes_same_group_and_other_splits():
    aligned = _aligned(n_per_class=20)
    x = _separated(aligned)
    query = int(aligned.index[aligned["split"] == "val"][0])
    aligned.loc[query + 1, ["split", "group_id"]] = ["val", aligned.loc[query, "group_id"]]
    x[query + 1] = x[query]  # variante identique de la requête : ne doit pas sortir
    out = comparison.nearest_neighbors(x, aligned, query, k=5)
    assert len(out) == 5 and list(out["rang"]) == [1, 2, 3, 4, 5]
    assert query not in set(out["index"]) and query + 1 not in set(out["index"])
    assert (aligned.loc[out["index"], "split"] == "val").all()
    assert out["similarite"].is_monotonic_decreasing
    assert out["meme_classe"].mean() >= 0.6  # descripteur bien séparé


def test_pair_percentile_orders_close_above_far_pair():
    aligned = _aligned(n_per_class=30)
    x = _separated(aligned)
    val = np.flatnonzero((aligned["split"] == "val").to_numpy())
    label = aligned["label"]
    same = next((a, b) for a in val for b in val if a < b and label[a] == label[b])
    diff = next((a, b) for a in val for b in val if a < b and label[a] != label[b])
    out = comparison.pair_percentiles({"x": x}, aligned, [same, diff])
    assert out.loc[0, "percentile"] > out.loc[1, "percentile"]
    assert out["percentile"].between(0, 100).all()


def test_precision_at_k_good_descriptor_beats_chance_and_noise_is_near_it():
    aligned = _aligned(n_per_class=60)
    out = comparison.precision_at_k(
        {"good": _separated(aligned), "noise": _random(aligned)},
        aligned,
        k=5,
        seed=0,
        variants=("raw",),
        n_boot=50,
    ).set_index("descripteur")
    assert out.loc["good", "precision"] > 0.9
    assert abs(out.loc["noise", "gain"] - 1.0) < 0.25
    assert out.loc["good", "hasard"] == pytest.approx(1 / 3, abs=0.05)
    assert out.loc["good", "p_lo"] <= out.loc["good", "precision"] <= out.loc["good", "p_hi"]


def test_precision_at_k_ignores_same_group_duplicates():
    n_groups, copies = 30, 3
    labels = np.repeat(["a", "b"], n_groups // 2 * copies)
    groups = np.repeat(np.arange(n_groups), copies)
    base = np.random.default_rng(4).normal(size=(n_groups, 8))
    x = _normalize(np.repeat(base, copies, axis=0))
    aligned = pd.DataFrame({"split": "val", "label": labels, "trainable": True, "group_id": groups})
    out = comparison.precision_at_k(
        {"dup": x}, aligned, k=3, seed=0, variants=("raw",), n_boot=0
    ).iloc[0]
    assert out["gain"] < 1.5  # sans exclusion, les 2 doublons donneraient un gain ~ 2


def test_project_2d_one_per_group_val_only_reproducible_and_validates():
    aligned = _aligned(n_per_class=40)
    aligned.loc[:5, "group_id"] = 0  # 6 images d'un même produit
    x = _separated(aligned)
    first = comparison.project_2d(x, aligned, seed=0, method="tsne")
    second = comparison.project_2d(x, aligned, seed=0, method="tsne")
    assert first.equals(second)
    assert set(first.columns) == {"index", "classe", "x", "y"}
    assert (aligned.loc[first["index"], "split"] == "val").all()
    assert not aligned.loc[first["index"], "group_id"].duplicated().any()
    with pytest.raises(ValueError, match="Méthode inconnue"):
        comparison.project_2d(x, aligned, seed=0, method="pca")
    with pytest.raises(ValueError, match="Trop peu"):
        comparison.project_2d(x, aligned, seed=0, population="test")


def test_one_per_group_gives_distinct_products_and_matches_default_for_singletons():
    n_groups, copies = 30, 3
    groups = np.repeat(np.arange(n_groups), copies)
    labels = np.repeat(np.tile(["a", "b", "c"], n_groups // 3), copies)
    base = np.random.default_rng(6).normal(size=(n_groups, 8))
    x = _normalize(np.repeat(base, copies, axis=0) + 0.01)
    aligned = pd.DataFrame({"split": "val", "label": labels, "trainable": True, "group_id": groups})
    out = comparison.nearest_neighbors(x, aligned, 0, k=5, one_per_group=True)
    assert aligned.loc[out["index"], "group_id"].is_unique
    assert 0 not in set(aligned.loc[out["index"], "group_id"])
    repeated = comparison.nearest_neighbors(x, aligned, 0, k=5, one_per_group=False)
    assert not aligned.loc[repeated["index"], "group_id"].is_unique  # copies : doublons de produit

    single = _aligned(n_per_class=30)
    emb = {"x": _separated(single)}
    plain = comparison.precision_at_k(emb, single, k=5, seed=0, variants=("raw",), n_boot=0)
    dedup = comparison.precision_at_k(
        emb, single, k=5, seed=0, variants=("raw",), n_boot=0, one_per_group=True
    )
    assert dedup["precision"].iloc[0] == pytest.approx(plain["precision"].iloc[0])
    assert dedup["hasard"].iloc[0] == pytest.approx(plain["hasard"].iloc[0], abs=0.02)
    assert bool(dedup["un_par_groupe"].iloc[0]) and not bool(plain["un_par_groupe"].iloc[0])