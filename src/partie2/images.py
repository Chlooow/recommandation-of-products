"""Téléchargement, mise en forme et statistiques des images produits."""

import hashlib
import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

from src.config import IMAGE_CACHE_SIZE, IMAGES_DIR

__all__ = ["ImageCache", "fetch_image_info", "collect_image_stats", "to_rgb", "resize_pad", "load_original"]

logger = logging.getLogger(__name__)
_HEADERS = {"User-Agent": "Mozilla/5.0"}
_THUMB = (256, 256)
_WHITE = (255, 255, 255)
_local = threading.local()


def _session() -> requests.Session:
    """Une session par thread : réutilise les connexions vers le même hôte (CDN)."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(_HEADERS)
    return _local.session


# --------------------------------------------------------------------------- #
# Statistiques (EDA)
# --------------------------------------------------------------------------- #
def fetch_image_info(url: str, timeout: int = 10) -> dict:
    """Télécharge une image en mémoire et mesure format, taille, couleur dominante."""
    try:
        resp = _session().get(url, timeout=timeout)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content))
        width, height, fmt, mode = (
            img.width,
            img.height,
            img.format,
            img.mode,
        )  # mesures avant réduction

        if fmt == "JPEG":
            img.draft("RGB", _THUMB)  # décodage JPEG directement à taille réduite
        img.thumbnail(_THUMB)  # la couleur dominante n'a pas besoin de la pleine résolution

        rgb = to_rgb(img)
        small = rgb.resize((64, 64)).quantize(colors=5)

        palette = small.getpalette()
        _, idx = max(small.getcolors())  # couleur la plus fréquente
        return {
            "url": url,
            "ok": True,
            "format": fmt,
            "mode": mode,
            "width": width,
            "height": height,
            "bytes": len(resp.content),
            "dominant_rgb": tuple(palette[3 * idx : 3 * idx + 3]),
        }
    except Exception as exc:
        logger.debug("Échec %s : %s", url, exc)
        return {"url": url, "ok": False, "error": type(exc).__name__}


def collect_image_stats(urls: list[str], workers: int = 16) -> list[dict]:
    """Analyse un lot d'images en parallèle (I/O réseau dominant)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fetch_image_info, urls))


# --------------------------------------------------------------------------- #
# Prétraitement : mise en forme commune à toutes les méthodes
# --------------------------------------------------------------------------- #
def to_rgb(img: Image.Image) -> Image.Image:
    """Convertit une image en RGB ; la transparence est composée sur fond blanc."""
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (*_WHITE, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")


def resize_pad(img: Image.Image, size: int) -> Image.Image:
    """Redimensionne sans déformer (plus grand côté = `size`), puis centre sur un carré blanc."""
    scale = size / max(img.size)
    new_size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    resized = img.resize(new_size, Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), _WHITE)
    canvas.paste(resized, ((size - new_size[0]) // 2, (size - new_size[1]) // 2))
    return canvas


class ImageCache:
    """Télécharge chaque image une fois, la met au carré et la range sur disque.

    Le fichier d'une URL est déterministe (`path_for`) : relancer le
    téléchargement ne retélécharge que les images manquantes ou en échec.
    """

    def __init__(
        self,
        directory: Path = IMAGES_DIR,
        size: int = IMAGE_CACHE_SIZE,
        workers: int = 8,
        timeout: int = 10,
    ) -> None:
        self.directory = Path(directory)
        self.size = size
        self.workers = workers
        self.timeout = timeout
        self.directory.mkdir(parents=True, exist_ok=True)

    def path_for(self, url: str) -> Path:
        """Chemin du fichier en cache pour une URL (empreinte SHA-1 de l'URL)."""
        digest = hashlib.sha1(url.encode("utf-8")).hexdigest()
        return self.directory / f"{digest}.jpg"

    def fetch(self, url: str) -> dict:
        """Télécharge et met en cache une image ; renvoie un compte rendu sans lever d'erreur."""
        path = self.path_for(url)
        if path.exists():
            return {"url": url, "ok": True, "cached": True, "error": None}
        try:
            response = _session().get(url, timeout=self.timeout)
            response.raise_for_status()
            with Image.open(BytesIO(response.content)) as img:
                if img.format == "JPEG":
                    img.draft("RGB", (self.size * 2, self.size * 2))  # décodage allégé
                square = resize_pad(to_rgb(img), self.size)
            tmp_path = path.with_suffix(".tmp")  # écriture atomique : pas de fichier partiel
            square.save(tmp_path, format="JPEG", quality=95)
            tmp_path.replace(path)
            return {"url": url, "ok": True, "cached": False, "error": None}
        except Exception as exc:
            logger.debug("Échec %s : %s", url, exc)
            return {"url": url, "ok": False, "cached": False, "error": type(exc).__name__}

    def fetch_all(self, urls: list[str]) -> pd.DataFrame:
        """Met en cache toutes les URLs distinctes et renvoie le compte rendu par URL."""
        unique_urls = list(dict.fromkeys(urls))
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            report = pd.DataFrame(pool.map(self.fetch, unique_urls))
        logger.info(
            "Images : %d en cache, %d téléchargées, %d en échec",
            report["cached"].sum(),
            (report["ok"] & ~report["cached"]).sum(),
            (~report["ok"]).sum(),
        )
        return report

def load_original(url: str) -> Image.Image:
    """Image d'origine, telle que servie par la boutique (avant tout traitement)."""
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    return Image.open(BytesIO(response.content))

