"""Sauvegarde et rechargement des embeddings : un .npy par descripteur, même liste d'URL.

Chaque descripteur écrit `<nom>.npy` (matrice float32, une ligne par URL, dans l'ordre de la
liste d'URL) et `<nom>.json` (métadonnées et empreinte de la liste d'URL). Le JSON est écrit en
dernier : s'il existe, le .npy est complet.

Le cache repose sur le NOM : si le modèle ou ses poids changent (nouveau checkpoint, autre
version de poids), il faut un nouveau nom ou `force=True`, sinon d'anciens embeddings seraient
relus.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

import numpy as np

from src.config import EMBEDDINGS_DIR

__all__ = [
    "get_or_compute",
    "has_embeddings",
    "load_embeddings",
    "save_embeddings",
    "urls_fingerprint",
]

logger = logging.getLogger(__name__)


class Extractor(Protocol):
    """Tout descripteur : `extract(paths)` renvoie une matrice (n_images, dim)."""

    def extract(self, paths: Sequence[Path | str]) -> np.ndarray: ...


def urls_fingerprint(urls: Sequence[str]) -> str:
    """Empreinte SHA-1 de la liste d'URL (contenu et ordre)."""
    return hashlib.sha1("\n".join(urls).encode("utf-8")).hexdigest()


def _files(name: str, directory: Path) -> tuple[Path, Path]:
    return directory / f"{name}.npy", directory / f"{name}.json"


def has_embeddings(name: str, directory: Path = EMBEDDINGS_DIR) -> bool:
    """Vrai si les embeddings `name` ont été écrits en entier (le JSON est écrit en dernier)."""
    npy, meta = _files(name, directory)
    return npy.exists() and meta.exists()


def save_embeddings(
    name: str,
    embeddings: np.ndarray,
    urls: Sequence[str],
    *,
    meta: dict | None = None,
    directory: Path = EMBEDDINGS_DIR,
) -> Path:
    """Écrit `<nom>.npy` et `<nom>.json` ; renvoie le chemin du .npy."""
    if embeddings.ndim != 2 or embeddings.shape[0] != len(urls):
        raise ValueError(
            f"Forme {embeddings.shape} incompatible avec {len(urls)} URL : "
            "attendu (n_urls, dim)"
        )
    directory.mkdir(parents=True, exist_ok=True)
    npy, meta_file = _files(name, directory)
    tmp = npy.with_name(npy.name + ".tmp")
    with tmp.open("wb") as handle:  # écriture puis renommage : pas de fichier à moitié écrit
        np.save(handle, embeddings.astype(np.float32))
    tmp.replace(npy)
    info = {
        "name": name,
        "n": int(embeddings.shape[0]),
        "dim": int(embeddings.shape[1]),
        "urls_sha1": urls_fingerprint(urls),
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "meta": meta or {},
    }
    meta_file.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Embeddings « %s » écrits : %s (%d x %d)", name, npy, info["n"], info["dim"])
    return npy


def load_embeddings(
    name: str, urls: Sequence[str], *, directory: Path = EMBEDDINGS_DIR
) -> np.ndarray:
    """Relit `<nom>.npy` après avoir vérifié qu'il correspond à la même liste d'URL.

    Lève FileNotFoundError si les fichiers manquent, ValueError si la liste d'URL a changé.
    """
    if not has_embeddings(name, directory):
        raise FileNotFoundError(f"Embeddings « {name} » introuvables dans {directory}")
    npy, meta_file = _files(name, directory)
    info = json.loads(meta_file.read_text(encoding="utf-8"))
    if info["urls_sha1"] != urls_fingerprint(urls):
        raise ValueError(f"« {name} » a été calculé sur une autre liste d'URL (contenu ou ordre)")
    embeddings = np.load(npy)
    if embeddings.shape != (info["n"], info["dim"]) or len(embeddings) != len(urls):
        raise ValueError(f"« {name} » : fichier .npy incohérent avec ses métadonnées")
    return embeddings


def get_or_compute(
    name: str,
    extractor: Extractor,
    urls: Sequence[str],
    paths: Sequence[Path | str],
    *,
    force: bool = False,
    meta: dict | None = None,
    directory: Path = EMBEDDINGS_DIR,
) -> np.ndarray:
    """Relit les embeddings s'ils existent, sinon les calcule avec `extractor` et les écrit.

    `urls` et `paths` doivent désigner les mêmes images dans le même ordre. Si le fichier existe
    mais correspond à une autre liste d'URL, il est recalculé (avec un avertissement).
    """
    if len(urls) != len(paths):
        raise ValueError("`urls` et `paths` doivent avoir la même longueur")
    if not force and has_embeddings(name, directory):
        try:
            logger.info("Embeddings « %s » relus depuis le disque", name)
            return load_embeddings(name, urls, directory=directory)
        except ValueError as error:
            logger.warning("%s : recalcul", error)
    embeddings = np.asarray(extractor.extract(paths))
    save_embeddings(name, embeddings, urls, meta=meta, directory=directory)
    return embeddings