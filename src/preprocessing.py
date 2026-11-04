import html
import re
import unicodedata

import pandas as pd

__all__ = [
    "BRAND_CORRECTIONS",
    "TECHNICAL_DESCRIPTION_PATTERN",
    "clean_description",
    "clean_product_name",
    "clean_text",
    "extract_matching_sentences",
    "inspect_candidates",
    "normalize_brand",
    "remove_technical_products",
    "remove_urls",
    "remove_emojis",
    "clean_image_url",
]

# Variantes de marque (clé en minuscules) -> graphie retenue.
BRAND_CORRECTIONS: dict[str, str] = {
    "adwoa beauty": "Adwoa Beauty",
    "waam": "WAAM",
}

# Motif des fausses descriptions de produits factices (boutique Kitenzo).
TECHNICAL_DESCRIPTION_PATTERN = r"Do not add this product to your cart"

_EMOJI = re.compile(
    r"[\U0001F000-\U0001FAFF"
    r"\U00002600-\U000027BF"
    r"\U00002B00-\U00002BFF"
    r"\U0000FE00-\U0000FE0F"
    r"\U0001F1E6-\U0001F1FF"
    r"\U000020E3]+"
)

_INVISIBLE = re.compile(r"[\u200b-\u200d\u2060\ufeff\ue000-\uf8ff]")
_MULTI_SPACES = re.compile(r" {2,}")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_URL_IN_DICT = re.compile(r"'(?:url|contentUrl)': '(https?://[^']+)'")
_TRADEMARK_SYMBOLS = re.compile(r"[™®©℠]")
_TRADEMARK_WORDS = re.compile(r"\b(?:copyright|copyrigh|trademark)\b|\btm\b", re.IGNORECASE)
_SPACES = re.compile(r"\s+")
_NAME_SYMBOLS = re.compile(r"[™®©]")
_NAME_NUMBER_SIGN = re.compile(r"N[°º]\.")
_NAME_DASH_SUFFIX = re.compile(r"\s+[–—]\s+(.+)$")
_SPACE_BEFORE_PUNCTUATION = re.compile(r"\s+([,.!?;:])")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")

def remove_emojis(text: str | None) -> str | None:
    """Retire les emojis et les caractères invisibles d'un texte.
 
    Les espaces laissés en double par la suppression sont réduits à un seul.
    """
    if pd.isna(text):
        return text
 
    cleaned = _INVISIBLE.sub("", _EMOJI.sub("", str(text)))
    return _MULTI_SPACES.sub(" ", cleaned).strip()

def remove_urls(text: str | None) -> str | None:
    """Retire les URL d'un texte et renvoie pd.NA s'il devient vide."""
    if pd.isna(text):
        return text
    cleaned = _SPACES.sub(" ", _URL.sub("", str(text)))
    cleaned = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", cleaned).strip()
    return cleaned if cleaned else pd.NA

def clean_image_url(value: str | None) -> str | None:
    """Renvoie une URL d'image exploitable, ou pd.NA.
 
    Accepte une URL http(s) telle quelle, ou extrait l'URL d'un dictionnaire
    sérialisé en texte (``{'@type': 'ImageObject', 'url': 'https://…'}``).
    """
    if not isinstance(value, str):
        return pd.NA
 
    value = value.strip()
    if value.startswith(("http://", "https://")):
        return value
    match = _URL_IN_DICT.search(value)
    return match.group(1) if match else pd.NA

def clean_text(text: str | None) -> str | None:
    """Nettoie un texte : entités HTML, normalisation Unicode, emojis, marques, espaces.

    Returns:
        Le texte nettoyé, ``pd.NA`` s'il est vide après nettoyage, ou la valeur
        d'origine si elle est manquante.
    """
    if pd.isna(text):
        return text

    cleaned = unicodedata.normalize("NFKC", html.unescape(str(text)))
    cleaned = remove_emojis(cleaned)
    cleaned = _TRADEMARK_SYMBOLS.sub("", cleaned)
    cleaned = _TRADEMARK_WORDS.sub("", cleaned)
    cleaned = _SPACES.sub(" ", cleaned).strip()

    return cleaned if cleaned else pd.NA


def normalize_brand(brand: str | None) -> str | None:
    """Nettoie une marque et applique la graphie de `BRAND_CORRECTIONS`."""
    cleaned = clean_text(brand)
    if pd.isna(cleaned):
        return cleaned
    return BRAND_CORRECTIONS.get(cleaned.casefold(), cleaned)


def clean_product_name(name: str | None) -> str | None:
    """Nettoie un nom de produit sans supprimer les informations commerciales.

    Retire les symboles de marque, uniformise « N° » en « No. » et met entre
    parenthèses le descriptif placé après un tiret long.
    """
    if pd.isna(name):
        return name

    cleaned = _NAME_SYMBOLS.sub("", remove_emojis(str(name)))
    cleaned = _NAME_NUMBER_SIGN.sub("No.", cleaned)
    cleaned = _NAME_DASH_SUFFIX.sub(r" (\1)", cleaned)
    return _SPACES.sub(" ", cleaned).strip()


def clean_description(description: str | None) -> str | None:
    """Retire les espaces avant la ponctuation et aux extrémités d'une description."""
    if pd.isna(description):
        return description
 
    cleaned = _SPACE_BEFORE_PUNCTUATION.sub(r"\1", remove_emojis(str(description))).strip()
    return cleaned if cleaned else pd.NA


def remove_technical_products(df: pd.DataFrame) -> pd.DataFrame:
    """Supprime les produits factices dont la description est technique.

    À appeler avant de vider les descriptions : le motif est lu dans la
    colonne `description`.
    """
    is_technical = df["description"].str.contains(
        TECHNICAL_DESCRIPTION_PATTERN, case=False, na=False
    )
    print(f"Produits techniques retirés : {is_technical.sum()}")
    return df.loc[~is_technical].reset_index(drop=True)


def inspect_candidates(
    df: pd.DataFrame,
    detection_results: dict[str, pd.Series],
    need: str,
    status: str,
    batch_size: int = 30,
) -> list[pd.DataFrame]:
    """Prépare la relecture manuelle des produits détectés pour un besoin.

    Args:
        df: produits.
        detection_results: pour chaque besoin, une série de statuts alignée sur `df`.
        need: besoin à inspecter (clé de `detection_results`).
        status: statut de détection à retenir.
        batch_size: nombre de produits par lot.

    Returns:
        La liste des lots (nom, description, besoins). Le résumé est affiché.
    """
    candidates = df.loc[
        detection_results[need] == status, ["name", "description", "hair_needs"]
    ].copy()

    print(f"Besoin : {need}")
    print(f"Statut : {status}")
    print(f"Nombre de candidats : {len(candidates)}")

    batches = []
    for start in range(0, len(candidates), batch_size):
        end = min(start + batch_size, len(candidates))
        print(f"\nProduits {start + 1} à {end}")
        batches.append(candidates.iloc[start:end])
    return batches


def extract_matching_sentences(description: str | None, patterns: list[str]) -> str:
    """Renvoie les phrases d'une description qui contiennent l'un des motifs.

    Les phrases retenues sont séparées par `` | ``. Une description manquante
    donne une chaîne vide.
    """
    if pd.isna(description):
        return ""

    pattern = re.compile("|".join(patterns), flags=re.IGNORECASE)
    sentences = _SENTENCE_SPLIT.split(description)
    return " | ".join(s.strip() for s in sentences if pattern.search(s))
