"""Descripteurs textuels : TF-IDF (mots, caractères), modèle de phrases, CLIP texte, word vectors.

Interface commune : `encoder.fit(textes)` puis `encoder.transform(textes)`. Les encodeurs
pré-entraînés (phrases, CLIP) n'apprennent rien dans `fit`. Les encodeurs appris sur le corpus
(TF-IDF, Word2Vec/fastText) ne doivent voir QUE le train : utiliser `encode_with_train_fit`.
Les dépendances lourdes (sentence-transformers, transformers, gensim) sont importées à la
demande, pour que le reste du projet fonctionne sans elles.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer

from src.partie2.base import l2_normalize

__all__ = [
    "CLIPTextEncoder",
    "SentenceEncoder",
    "TextEncoder",
    "TfidfEncoder",
    "WordVectorEncoder",
    "build_texts",
    "encode_with_train_fit",
]

logger = logging.getLogger(__name__)

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
CLIP_MAX_TOKENS = 77  # au-delà, CLIP texte tronque : les longues descriptions sont coupées
_TOKEN = re.compile(r"\w+", flags=re.UNICODE)


class TextEncoder(Protocol):
    """Contrat commun des encodeurs textuels."""

    name: str

    def fit(self, texts: Sequence[str]) -> TextEncoder: ...

    def transform(self, texts: Sequence[str]) -> np.ndarray | sparse.csr_matrix: ...


def build_texts(table: pd.DataFrame, fields: Sequence[str] = ("name",), *, lowercase: bool = True
                ) -> list[str]:  # fmt: skip
    """Texte d'entrée de chaque ligne : colonnes `fields` jointes (NaN -> vide).

    Les originaux restent dans la table (affichage) ; la mise en minuscules est faite ici.
    """
    missing = [f for f in fields if f not in table.columns]
    if missing:
        raise ValueError(f"Colonnes absentes : {missing}")
    joined = table[list(fields)].fillna("").astype(str).agg(" . ".join, axis=1).str.strip(" .")
    return (joined.str.lower() if lowercase else joined).tolist()


class TfidfEncoder:
    """TF-IDF creux, normalisé L2. `analyzer="word"` (mots) ou `"char_wb"` (n-grammes de lettres).

    Le vocabulaire et les IDF sont appris sur le texte passé à `fit` (le train).
    """

    def __init__(self, name: str, *, analyzer: str = "word", ngram_range: tuple[int, int] = (1, 2),
                 min_df: int = 2, max_df: float = 0.95) -> None:  # fmt: skip
        self.name = name
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            strip_accents="unicode",
            sublinear_tf=True,
            dtype=np.float32,
        )

    def fit(self, texts: Sequence[str]) -> TfidfEncoder:
        self.vectorizer.fit(texts)
        logger.info("%s : %d termes", self.name, len(self.vectorizer.vocabulary_))
        return self

    def transform(self, texts: Sequence[str]) -> sparse.csr_matrix:
        return self.vectorizer.transform(texts).tocsr()


class SentenceEncoder:
    """Modèle de phrases (famille BERT) via sentence-transformers, normalisé L2.

    Pour des requêtes FR et EN, choisir un modèle multilingue ; épingler `revision`.
    """

    def __init__(self, model_name: str, *, revision: str | None = None, name: str = "sbert",
                 batch_size: int = 32) -> None:  # fmt: skip
        from sentence_transformers import SentenceTransformer  # import local : dépendance lourde

        self.model = SentenceTransformer(model_name, revision=revision, device="cpu")
        self.name = name
        self.batch_size = batch_size

    def fit(self, texts: Sequence[str]) -> SentenceEncoder:
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=False,
        )  # fmt: skip
        return np.asarray(vectors, dtype=np.float32)


class CLIPTextEncoder:
    """Encodeur de texte de CLIP (même espace que les images CLIP), tronqué à 77 jetons."""

    def __init__(self, model_name: str = CLIP_MODEL_NAME, *, revision: str | None = None,
                 batch_size: int = 64) -> None:  # fmt: skip
        import torch
        from transformers import CLIPModel, CLIPTokenizer

        self._torch = torch
        self.model = CLIPModel.from_pretrained(model_name, revision=revision).eval()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name, revision=revision)
        self.name = "clip_text"
        self.batch_size = batch_size

    def fit(self, texts: Sequence[str]) -> CLIPTextEncoder:
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        outputs = []
        with self._torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                tokens = self.tokenizer(
                    texts[start : start + self.batch_size], padding=True, truncation=True,
                    max_length=CLIP_MAX_TOKENS, return_tensors="pt",
                )  # fmt: skip
                features = self.model.get_text_features(**tokens)
                if not isinstance(features, self._torch.Tensor):  # selon la version
                    features = features.pooler_output
                outputs.append(features.numpy())
        return l2_normalize(np.concatenate(outputs))


class WordVectorEncoder:
    """Word2Vec ou fastText ENTRAÎNÉ sur le corpus d'apprentissage ; moyenne des vecteurs de mots.

    Corpus très petit (quelques milliers de textes) : vecteurs probablement peu fiables, à
    présenter comme comparaison et non comme méthode principale. `workers=1` : reproductible.
    """

    def __init__(self, kind: str = "word2vec", *, vector_size: int = 100, window: int = 5,
                 min_count: int = 2, epochs: int = 30, seed: int = 0) -> None:  # fmt: skip
        if kind not in ("word2vec", "fasttext"):
            raise ValueError(f"Type inconnu : {kind!r} (choix : word2vec, fasttext)")
        self.kind, self.name = kind, kind
        self.params = {"vector_size": vector_size, "window": window, "min_count": min_count,
                       "epochs": epochs, "seed": seed, "workers": 1}  # fmt: skip
        self.model = None

    @staticmethod
    def _tokens(text: str) -> list[str]:
        return _TOKEN.findall(text.lower())

    def fit(self, texts: Sequence[str]) -> WordVectorEncoder:
        from gensim.models import FastText, Word2Vec  # import local : dépendance optionnelle

        model_class = Word2Vec if self.kind == "word2vec" else FastText
        self.model = model_class(sentences=[self._tokens(t) for t in texts], **self.params)
        return self

    def transform(self, texts: Sequence[str]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("`fit` doit être appelé avant `transform`")
        size = self.params["vector_size"]
        out = np.zeros((len(texts), size), dtype=np.float32)
        for i, text in enumerate(texts):
            words = [w for w in self._tokens(text) if w in self.model.wv]
            if words:
                out[i] = np.mean([self.model.wv[w] for w in words], axis=0)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)  # texte sans mot connu : vecteur nul


def encode_with_train_fit(
    encoder: TextEncoder, texts: Sequence[str], train_mask: np.ndarray
) -> np.ndarray | sparse.csr_matrix:
    """Apprend l'encodeur sur les textes de TRAIN uniquement, puis encode toutes les lignes."""
    train_mask = np.asarray(train_mask, dtype=bool)
    if len(texts) != len(train_mask):
        raise ValueError("`texts` et `train_mask` n'ont pas la même longueur")
    if not train_mask.any():
        raise ValueError("Aucune ligne de train pour apprendre l'encodeur")
    encoder.fit([t for t, keep in zip(texts, train_mask, strict=True) if keep])
    return encoder.transform(texts)