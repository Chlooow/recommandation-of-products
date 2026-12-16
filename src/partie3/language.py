from langdetect import DetectorFactory, detect
from langdetect.lang_detect_exception import LangDetectException

from src.config import SEED

__all__ = ["MIN_CHARS", "UNKNOWN", "detect_language"]

UNKNOWN = "unknown"
MIN_CHARS = 30  # en dessous, la détection n'est pas fiable

DetectorFactory.seed = SEED

def detect_language(text: object, min_chars: int = MIN_CHARS) -> str:
    """Détecte la langue d'un texte.

    Args:
        text: texte à analyser (les valeurs manquantes sont acceptées).
        min_chars: longueur minimale, en caractères, pour tenter une détection.

    Returns:
        Un code de langue (``"fr"``, ``"en"``…), ou ``"unknown"`` si le texte
        est absent, trop court ou indécidable.
    """
    if not isinstance(text, str) or len(text.strip()) < min_chars:
        return UNKNOWN
    try:
        return detect(text)
    except LangDetectException:
        return UNKNOWN