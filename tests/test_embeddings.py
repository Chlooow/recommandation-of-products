"""Tests de src/partie2/embeddings.py."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.partie2 import embeddings

URLS = ["u1", "u2", "u3"]


class _CountingExtractor:
    """Extracteur factice : une ligne par chemin, et un compteur d'appels."""

    def __init__(self):
        self.calls = 0

    def extract(self, paths):
        self.calls += 1
        return np.arange(len(paths) * 4, dtype=np.float64).reshape(len(paths), 4)


def test_save_then_load_round_trip(tmp_path):
    matrix = np.random.default_rng(0).normal(size=(3, 4))
    embeddings.save_embeddings("hsv", matrix, URLS, meta={"seed": 42}, directory=tmp_path)

    loaded = embeddings.load_embeddings("hsv", URLS, directory=tmp_path)
    assert loaded.dtype == np.float32
    np.testing.assert_allclose(loaded, matrix, rtol=1e-6)

    info = json.loads((tmp_path / "hsv.json").read_text(encoding="utf-8"))
    assert (info["n"], info["dim"], info["meta"]) == (3, 4, {"seed": 42})
    assert info["urls_sha1"] == embeddings.urls_fingerprint(URLS)


def test_save_rejects_wrong_number_of_rows(tmp_path):
    with pytest.raises(ValueError):
        embeddings.save_embeddings("hsv", np.zeros((2, 4)), URLS, directory=tmp_path)


def test_load_detects_a_different_url_list_or_order(tmp_path):
    embeddings.save_embeddings("hsv", np.zeros((3, 4)), URLS, directory=tmp_path)
    with pytest.raises(ValueError):
        embeddings.load_embeddings("hsv", ["u1", "u3", "u2"], directory=tmp_path)  # ordre changé
    with pytest.raises(FileNotFoundError):
        embeddings.load_embeddings("absent", URLS, directory=tmp_path)


def test_incomplete_write_is_not_considered_saved(tmp_path):
    np.save(tmp_path / "hsv.npy", np.zeros((3, 4)))  # le JSON (écrit en dernier) manque
    assert not embeddings.has_embeddings("hsv", tmp_path)


def test_get_or_compute_computes_once_then_reads_the_cache(tmp_path):
    extractor, paths = _CountingExtractor(), ["a", "b", "c"]
    first = embeddings.get_or_compute("m", extractor, URLS, paths, directory=tmp_path)
    second = embeddings.get_or_compute("m", extractor, URLS, paths, directory=tmp_path)
    assert extractor.calls == 1
    np.testing.assert_allclose(first, second)

    embeddings.get_or_compute("m", extractor, URLS, paths, force=True, directory=tmp_path)
    assert extractor.calls == 2


def test_get_or_compute_recomputes_when_the_url_list_changed(tmp_path):
    extractor = _CountingExtractor()
    embeddings.get_or_compute("m", extractor, URLS, ["a", "b", "c"], directory=tmp_path)
    new_urls = [*URLS, "u4"]
    result = embeddings.get_or_compute(
        "m", extractor, new_urls, ["a", "b", "c", "d"], directory=tmp_path
    )
    assert extractor.calls == 2 and result.shape == (4, 4)


def test_get_or_compute_rejects_urls_and_paths_of_different_length(tmp_path):
    with pytest.raises(ValueError):
        embeddings.get_or_compute("m", _CountingExtractor(), URLS, ["a"], directory=tmp_path)