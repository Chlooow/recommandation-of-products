"""Moteur de similarité pour la plateforme de recommandation (partie 4).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import COLUMNS, DATA_INTERIM, EMBEDDINGS_DIR, FINETUNE_CHECKPOINT_DIR, FINETUNE_UNFREEZE
from src.embeddings import get_or_compute, load_embeddings
from src.partie2.base import l2_normalize
from src.partie2.deep_learning.finetuning import FineTunedExtractor
from src.partie3.text_features import SentenceEncoder, TextExtractor

IMAGE_DESCRIPTOR = "resnet50_ft"
TEXT_DESCRIPTOR = "e5_small_name_description"
TEXT_MODEL_NAME = "intfloat/multilingual-e5-small"
TEXT_PREFIX = "query: "
DEFAULT_CHECKPOINT = FINETUNE_CHECKPOINT_DIR / ("resnet50_" + "_".join(FINETUNE_UNFREEZE) + ".pt")


def load_image_extractor(checkpoint=None) -> FineTunedExtractor:
    """Charge le ResNet50 fine-tuné une fois ; à appeler avec un cache côté app (Streamlit)."""
    return FineTunedExtractor(checkpoint or DEFAULT_CHECKPOINT)


def encode_uploaded_image(extractor: FineTunedExtractor, image_path) -> np.ndarray:
    """Encode une image externe (upload) dans le même espace que `resnet50_ft`, L2-normalisée."""
    vector = extractor.extract([image_path])[0]
    return vector / np.linalg.norm(vector)


@dataclass
class ProductIndex:
    """Catalogue + embeddings alignés, prêts pour la recherche."""

    catalog: pd.DataFrame          # une ligne par produit, index = position 0..n-1
    image_vectors: np.ndarray      # (n, d_img), L2-normalisés ; ligne nulle si image absente
    text_vectors: np.ndarray       # (n, d_txt), L2-normalisés
    has_image: np.ndarray          # (n,) bool : produit associé à une image réellement encodée


def _load_catalog(csv_path) -> pd.DataFrame:
    df = pd.read_csv(csv_path).rename(columns=COLUMNS)
    return df.reset_index(drop=True)


def build_index(csv_path=None) -> ProductIndex:
    """Charge le catalogue et aligne les embeddings image/texte dessus.

    Les embeddings texte sont recalculés automatiquement (via `get_or_compute`)
    si le cache `e5_small_name_description.npy` est absent du disque.
    """
    csv_path = csv_path or (DATA_INTERIM / "hair_products_final.csv")
    df = _load_catalog(csv_path)

    # --- texte : un vecteur par produit, indexé sur product_url ---
    product_urls = df["product_url"].tolist()
    texts = (df["name"].fillna("") + " " + df["description"].fillna("")).tolist()
    encoder = SentenceEncoder(TEXT_MODEL_NAME, name="e5_small", prefix=TEXT_PREFIX)
    encoder.fit([])  # pas d'apprentissage pour un Transformer pré-entraîné, juste l'instancier
    text_vectors = get_or_compute(
        TEXT_DESCRIPTOR, TextExtractor(lambda: encoder), product_urls, texts,
        directory=EMBEDDINGS_DIR,
    )
    text_vectors = l2_normalize(text_vectors)

    # --- image : un vecteur par image_url unique, reporté sur chaque produit qui la partage ---
    has_image = df["image_url"].notna().to_numpy()
    unique_urls = df.loc[has_image, "image_url"].drop_duplicates().tolist()
    image_by_url = load_embeddings(IMAGE_DESCRIPTOR, unique_urls, directory=EMBEDDINGS_DIR)
    image_by_url = l2_normalize(image_by_url)
    url_to_row = {url: i for i, url in enumerate(unique_urls)}

    image_vectors = np.zeros((len(df), image_by_url.shape[1]), dtype=np.float32)
    for i, (url, present) in enumerate(zip(df["image_url"], has_image)):
        if present:
            image_vectors[i] = image_by_url[url_to_row[url]]

    return ProductIndex(
        catalog=df, image_vectors=image_vectors, text_vectors=text_vectors, has_image=has_image,
    )


def _dedupe(order: np.ndarray, image_urls: pd.Series, k: int) -> np.ndarray:
    """Garde le premier (meilleur score) représentant de chaque `image_url`, dans l'ordre."""
    seen: set[str] = set()
    kept = []
    for pos in order:
        url = image_urls.iat[pos]
        key = url if isinstance(url, str) else f"__no_image_{pos}"
        if key in seen:
            continue
        seen.add(key)
        kept.append(pos)
        if len(kept) == k:
            break
    return np.array(kept, dtype=int)


def _contains_value(series: pd.Series, value: str) -> np.ndarray:
    """Teste l'appartenance à une colonne multi-valeurs séparée par ';' (hair_texture, hair_needs)."""
    return series.fillna("").str.split(";").apply(
        lambda values: value in {v.strip() for v in values}
    ).to_numpy()


def filter_mask(
    catalog: pd.DataFrame,
    hair_texture: str | None = None,
    hair_needs: str | None = None,
    price_range: str | None = None,
) -> np.ndarray:
    """Masque booléen combinant les filtres actifs (None = filtre ignoré)."""
    mask = np.ones(len(catalog), dtype=bool)
    if hair_texture:
        mask &= _contains_value(catalog["hair_texture"], hair_texture)
    if hair_needs:
        mask &= _contains_value(catalog["hair_needs"], hair_needs)
    if price_range:
        mask &= (catalog["price_range"] == price_range).to_numpy()
    return mask


def _topk(
    scores: np.ndarray,
    index: ProductIndex,
    k: int,
    exclude: int | None,
    dedupe: bool,
    mask: np.ndarray | None = None,
) -> pd.DataFrame:
    if mask is not None:
        scores = np.where(mask, scores, -np.inf)
    order = np.argsort(-scores, kind="stable")
    order = order[np.isfinite(scores[order])]  # retire les produits exclus par le masque
    if exclude is not None:
        order = order[order != exclude]
    order = _dedupe(order, index.catalog["image_url"], k) if dedupe else order[:k]
    result = index.catalog.iloc[order].copy()
    result["score"] = scores[order]
    return result.reset_index(drop=True)


def search_by_text(
    index: ProductIndex, query: str, k: int = 10, dedupe: bool = True, mask: np.ndarray | None = None,
) -> pd.DataFrame:
    encoder = SentenceEncoder(TEXT_MODEL_NAME, name="e5_small", prefix=TEXT_PREFIX)
    encoder.fit([])
    q = encoder.transform([query])[0]
    q = q / np.linalg.norm(q)
    scores = index.text_vectors @ q
    return _topk(scores, index, k, exclude=None, dedupe=dedupe, mask=mask)


def search_by_image(
    index: ProductIndex,
    product_pos: int | None = None,
    query_vector: np.ndarray | None = None,
    k: int = 10,
    dedupe: bool = True,
    mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Requête = un produit du catalogue (`product_pos`) OU un vecteur déjà encodé (upload)."""
    if (product_pos is None) == (query_vector is None):
        raise ValueError("Fournir soit `product_pos`, soit `query_vector`, jamais les deux.")
    if product_pos is not None:
        if not index.has_image[product_pos]:
            raise ValueError("Ce produit n'a pas d'image encodée : recherche par image impossible.")
        query_vector = index.image_vectors[product_pos]
    scores = index.image_vectors @ query_vector
    return _topk(scores, index, k, exclude=product_pos, dedupe=dedupe, mask=mask)

def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Ramène un vecteur de scores à [0, 1] (min-max sur le catalogue entier pour
    cette requête), pour que deux modalités à des échelles différentes (ex. cosinus
    e5 très resserrés vs cosinus ResNet50 plus étalés) pèsent réellement à parts
    égales dans une fusion pondérée par alpha. Sans ça, alpha=0.5 ne donne pas
    un poids égal aux deux modalités, seulement un poids égal à leurs coefficients.
    """
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-12:
        return np.full_like(scores, 0.5)
    return (scores - lo) / (hi - lo)

def search_combined(
    index: ProductIndex,
    query_text: str,
    alpha: float,
    product_pos: int | None = None,
    image_vector: np.ndarray | None = None,
    k: int = 10,
    dedupe: bool = True,
    mask: np.ndarray | None = None,
) -> pd.DataFrame:
    """Fusion pondérée : score = alpha * similarité_image + (1 - alpha) * similarité_texte.

    `alpha` vient du slider Streamlit (0 = texte seul, 1 = image seule). L'image de requête
    vient soit d'un produit du catalogue (`product_pos`), soit d'un upload déjà encodé
    (`image_vector`, via `encode_uploaded_image`).
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha doit être entre 0 et 1")
    if product_pos is not None and image_vector is not None:
        raise ValueError("Fournir soit `product_pos`, soit `image_vector`, jamais les deux.")

    encoder = SentenceEncoder(TEXT_MODEL_NAME, name="e5_small", prefix=TEXT_PREFIX)
    encoder.fit([])
    q_text = encoder.transform([query_text])[0]
    q_text = q_text / np.linalg.norm(q_text)
    text_scores = index.text_vectors @ q_text

    if image_vector is not None:
        image_scores = index.image_vectors @ image_vector
    elif product_pos is not None and index.has_image[product_pos]:
        image_scores = index.image_vectors @ index.image_vectors[product_pos]
    else:
        image_scores = np.zeros_like(text_scores)  # pas d'image : la requête retombe sur le texte seul
        alpha = 0.0

    #scores = alpha * image_scores + (1 - alpha) * text_scores
    scores = alpha * _normalize_scores(image_scores) + (1 - alpha) * _normalize_scores(text_scores)
    return _topk(scores, index, k, exclude=product_pos, dedupe=dedupe, mask=mask)