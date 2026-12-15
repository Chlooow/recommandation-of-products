"""Tests des encodeurs textuels et de leur usage avec les mesures de comparaison."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from src.partie2 import comparison
from src.partie3 import text_features as tf

TRAIN = [
    "curl cream for dry hair",
    "leave in conditioner",
    "gel for strong hold",
    "shampoo clarifying",
]


def test_build_texts_joins_lowercases_and_handles_missing():
    table = pd.DataFrame({"name": ["Curl CREAM", "Gel"], "description": ["Soft", None]})
    assert tf.build_texts(table, ("name",)) == ["curl cream", "gel"]
    assert tf.build_texts(table, ("name", "description")) == ["curl cream . soft", "gel"]
    assert tf.build_texts(table, ("name",), lowercase=False)[0] == "Curl CREAM"
    with pytest.raises(ValueError, match="Colonnes absentes"):
        tf.build_texts(table, ("titre",))


def test_tfidf_is_sparse_l2_normalized_and_learns_vocabulary_from_train_only():
    texts = TRAIN + ["unseenword only in validation"]
    train_mask = np.array([True] * 4 + [False])
    encoder = tf.TfidfEncoder("tfidf_word", min_df=1)
    matrix = tf.encode_with_train_fit(encoder, texts, train_mask)
    assert sparse.issparse(matrix) and matrix.shape[0] == 5
    assert "unseenword" not in encoder.vectorizer.vocabulary_
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    assert np.allclose(norms[:4], 1.0, atol=1e-5)
    assert norms[4] > 0  # « in » est connu du train : le texte de validation n'est pas vide


def test_tfidf_char_ngrams_tolerate_plural():
    encoder = tf.TfidfEncoder("tfidf_char", analyzer="char_wb", ngram_range=(3, 5), min_df=1)
    encoder.fit(["curl cream", "gel hold"])
    a, b, c = encoder.transform(["cream", "creams", "gel"])
    assert (a @ b.T).toarray()[0, 0] > (a @ c.T).toarray()[0, 0]


def test_encode_with_train_fit_validates_inputs():
    encoder = tf.TfidfEncoder("t", min_df=1)
    with pytest.raises(ValueError, match="même longueur"):
        tf.encode_with_train_fit(encoder, ["a", "b"], np.array([True]))
    with pytest.raises(ValueError, match="Aucune ligne"):
        tf.encode_with_train_fit(encoder, ["a", "b"], np.array([False, False]))


def test_word_vectors_reproducible_and_zero_vector_without_known_word():
    pytest.importorskip("gensim")
    encoder = tf.WordVectorEncoder("word2vec", vector_size=8, min_count=1, epochs=5, seed=1)
    first = tf.encode_with_train_fit(encoder, TRAIN + ["zzz"], np.array([True] * 4 + [False]))
    again = tf.WordVectorEncoder("word2vec", vector_size=8, min_count=1, epochs=5, seed=1)
    second = tf.encode_with_train_fit(again, TRAIN + ["zzz"], np.array([True] * 4 + [False]))
    assert np.allclose(first, second)
    assert np.allclose(first[4], 0.0)
    with pytest.raises(ValueError, match="Type inconnu"):
        tf.WordVectorEncoder("glove")


def test_comparison_accepts_sparse_raw_and_rejects_centering():
    rng = np.random.default_rng(0)
    n = 120
    labels = np.repeat(["a", "b", "c"], n // 3)
    aligned = pd.DataFrame(
        {
            "split": rng.choice(["train", "val"], size=n),
            "label": labels,
            "trainable": True,
            "group_id": np.arange(n),
        }
    )
    dense = np.eye(3, 30)[pd.factorize(labels)[0]] + 0.3 * rng.random((n, 30))
    dense /= np.linalg.norm(dense, axis=1, keepdims=True)
    csr = sparse.csr_matrix(dense)
    on_dense = comparison.compare_descriptors(
        {"x": dense}, aligned, seed=0, variants=("raw",), n_boot=0
    )
    on_sparse = comparison.compare_descriptors(
        {"x": csr}, aligned, seed=0, variants=("raw",), n_boot=0
    )
    assert on_sparse["auc"].iloc[0] == pytest.approx(on_dense["auc"].iloc[0])
    assert comparison.precision_at_k({"x": csr}, aligned, k=3, seed=0, variants=("raw",),
                                     n_boot=0)["precision"].iloc[0] > 0.5  # fmt: skip
    query = int(np.flatnonzero((aligned["split"] == "val").to_numpy())[0])
    assert len(comparison.nearest_neighbors(csr, aligned, query, k=3)) == 3
    with pytest.raises(ValueError, match="creuse"):
        comparison.compare_descriptors({"x": csr}, aligned, seed=0, variants=("centered",))


BOW_TRAIN = ["Curl cream for dry hair", "Leave-in conditioner", "Crème de boucles", "gel for strong hold", "shampoo clarifying"]


def test_bow_counts_l2_and_vocab_from_train_only():
    texts = BOW_TRAIN + ["unseenword only"]
    mask = np.array([True]*5 + [False])
    enc = tf.BagOfWordsEncoder(min_df=1)
    m = tf.encode_with_train_fit(enc, texts, mask)
    assert sparse.issparse(m) and m.shape[0] == 6
    assert "unseenword" not in enc.vectorizer.vocabulary_
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    assert np.allclose(norms[:5], 1.0, atol=1e-5)

def test_bow_counts_repeated_words_and_zero_row_for_unknown():
    enc = tf.BagOfWordsEncoder(min_df=1, max_df=1.0).fit(["gel gel curl", "curl"])
    v = enc.vectorizer.vocabulary_
    row = enc.transform(["gel gel curl"]).toarray()[0]
    assert row[v["gel"]] == pytest.approx(2/np.sqrt(5)) and row[v["curl"]] == pytest.approx(1/np.sqrt(5))
    assert enc.transform(["zzz"]).nnz == 0

def test_bow_strips_accents_and_lowercases():
    enc = tf.BagOfWordsEncoder(min_df=1, max_df=1.0).fit(["Crème Après"])
    assert set(enc.vectorizer.vocabulary_) == {"creme", "apres"}

def test_bilingual_stop_words_remove_function_words_keep_domain_words():
    enc = tf.BagOfWordsEncoder(min_df=1, stop_words="bilingual").fit(
        ["leave in conditioner for the curls", "huile de coco et or", "sans sulfates no poo"])
    vocab = set(enc.vectorizer.vocabulary_)
    assert not vocab & {"for", "the", "de", "et"}
    assert {"in", "conditioner", "curls", "huile", "coco", "or", "sans", "no", "poo"} <= vocab

def test_stop_words_consistent_with_tokenizer_no_warning():
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tf.BagOfWordsEncoder(min_df=1, max_df=1.0, stop_words="bilingual").fit(["a b cc"])

def test_stop_words_invalid_and_stoplist_has_no_accents():
    with pytest.raises(ValueError, match="stop_words inconnu"):
        tf.BagOfWordsEncoder(stop_words="klingon")
    assert all(w.isascii() and w == w.lower() and len(w) > 1 for w in tf.BILINGUAL_STOP_WORDS)


def test_sentence_encoder_adds_prefix_and_normalizes_output_type():
    class FakeModel:
        def __init__(self):
            self.seen = None

        def encode(self, texts, **kwargs):
            self.seen = list(texts)
            return np.ones((len(self.seen), 3))

    encoder = object.__new__(tf.SentenceEncoder)  # évite le téléchargement d'un vrai modèle
    encoder.model, encoder.name, encoder.batch_size, encoder.prefix = FakeModel(), "e5", 8, "query: "
    out = encoder.transform(["curl cream", "gel"])
    assert encoder.model.seen == ["query: curl cream", "query: gel"]
    assert out.dtype == np.float32 and out.shape == (2, 3)