import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import requests
from PIL import Image

logger = logging.getLogger(__name__)
_HEADERS = {"User-Agent": "Mozilla/5.0"}
_THUMB = (256, 256)
_local = threading.local()


def _session() -> requests.Session:
    """Une session par thread : réutilise les connexions vers le même hôte (CDN)."""
    if not hasattr(_local, "session"):
        _local.session = requests.Session()
        _local.session.headers.update(_HEADERS)
    return _local.session


def fetch_image_info(url: str, timeout: int = 10) -> dict:
    """Télécharge une image en mémoire et mesure format, taille, couleur dominante."""
    try:
        resp = _session().get(url, timeout=timeout)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content))
        width, height, fmt, mode = img.width, img.height, img.format, img.mode  # mesures avant réduction

        if fmt == "JPEG":
            img.draft("RGB", _THUMB)      # décodage JPEG directement à taille réduite
        img.thumbnail(_THUMB)             # la couleur dominante n'a pas besoin de la pleine résolution

        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
        small = rgb.resize((64, 64)).quantize(colors=5)

        palette = small.getpalette()
        _, idx = max(small.getcolors())   # couleur la plus fréquente
        return {"url": url, "ok": True, "format": fmt, "mode": mode,
                "width": width, "height": height, "bytes": len(resp.content),
                "dominant_rgb": tuple(palette[3 * idx: 3 * idx + 3])}
    except Exception as exc:
        logger.debug("Échec %s : %s", url, exc)
        return {"url": url, "ok": False, "error": type(exc).__name__}


def collect_image_stats(urls: list[str], workers: int = 16) -> list[dict]:
    """Analyse un lot d'images en parallèle (I/O réseau dominant)."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fetch_image_info, urls))