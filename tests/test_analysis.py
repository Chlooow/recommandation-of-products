import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.partie3 import analysis


def _aligned():
    return pd.DataFrame(
        {
            "split": ["train", "val", "val", "val", "val", "val"],
            "trainable": [True, True, True, True, True, False],
            "group_id": [0, 1, 2, 3, 3, 4],
            "label": ["a", "a", "a", "b", "b", "a"],
        }
    )


def test_intra_inter_counts_exclude_same_group_and_untrainable():
    x = np.eye(6, dtype=np.float32)
    intra, inter = analysis.intra_inter_similarities(x, _aligned())
    # val entraînable = lignes 1, 2, 3, 4 ; paires de groupes différents : (1,2) a-a, (1,3),(1,4),(2,3),(2,4)
    assert len(intra) == 1 and len(inter) == 4


def test_intra_inter_sparse_equals_dense_and_rejects_centering():
    x = np.random.default_rng(0).random((6, 4)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    dense = analysis.intra_inter_similarities(x, _aligned())
    sp = analysis.intra_inter_similarities(sparse.csr_matrix(x), _aligned())
    assert np.allclose(dense[0], sp[0]) and np.allclose(dense[1], sp[1])
    with pytest.raises(ValueError, match="creuse"):
        analysis.intra_inter_similarities(sparse.csr_matrix(x), _aligned(), centered=True)


def test_intra_inter_rejects_empty_population():
    with pytest.raises(ValueError, match="Aucune"):
        analysis.intra_inter_similarities(np.eye(6), _aligned(), population="test")


class _FakeKV:
    def __init__(self):
        self.key_to_index = {w: i for i, w in enumerate(["a", "b", "c", "d"])}
        self._v = np.array([[1, 0, 0], [0.9, 0.1, 0], [0, 1, 0], [0, 0.9, 0.1]], dtype=float)

    def __getitem__(self, word):
        return self._v[self.key_to_index[word]]

    def most_similar(self, word, topn):
        pairs = {"a": [("b", 0.9), ("c", 0.1)], "c": [("d", 0.9), ("b", 0.1)]}
        return pairs[word][:topn]


def test_word_neighborhood_coords_groups_and_dedup():
    frame = analysis.word_neighborhood_coords(_FakeKV(), ["a", "c"], topn=2)
    # requêtes d'abord (« c » reste une requête bien qu'elle soit voisine de « a »)
    assert list(frame["mot"]) == ["a", "c", "b", "d"]
    assert frame.loc[frame["mot"] == "b", "groupe"].item() == "a"  # voisin des deux : 1re requête
    assert frame["requete"].tolist() == [True, True, False, False]
    assert frame[["x", "y"]].notna().all().all()


def test_word_neighborhood_coords_unknown_query():
    with pytest.raises(ValueError, match="absents"):
        analysis.word_neighborhood_coords(_FakeKV(), ["zzz"])
