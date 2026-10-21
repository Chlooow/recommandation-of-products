import logging
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO

import requests
from PIL import Image

logger = logging.getLogger(__name__)
_HEADERS = {"User-Agent": "Mozilla/5.0"}


def fetch_image_info(url: str, timeout: int = 10) -> dict:
    """Télécharge une image en mémoire et mesure format, taille, couleur dominante."""
    try:
        resp = requests.get(url, timeout=timeout, headers=_HEADERS)
        resp.raise_for_status()
        img = Image.open(BytesIO(resp.content))

        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")
        small = rgb.resize((64, 64)).quantize(colors=5)
        
        palette = small.getpalette()
        _, idx = max(small.getcolors())          # couleur la plus fréquente
        return {"url": url, "ok": True, "format": img.format, "mode": img.mode,
                "width": img.width, "height": img.height, "bytes": len(resp.content),
                "dominant_rgb": tuple(palette[3 * idx: 3 * idx + 3])}
    except Exception as exc:
        logger.debug("Échec %s : %s", url, exc)
        return {"url": url, "ok": False, "error": type(exc).__name__}


def collect_image_stats(urls: list[str], workers: int = 8) -> list[dict]:
    """Analyse un lot d'images en parallèle léger."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fetch_image_info, urls))