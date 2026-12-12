"""Conservative, bounded OCR preprocessing for low-resolution scanned text pages."""

from __future__ import annotations

import io
import math
import os
from typing import Any

_MAX_PIXELS = 10_000_000
_MAX_SIDE = 4096


def _level(hist: list[int], quantile: float) -> int:
    limit = sum(hist) * quantile
    for i, n in enumerate(hist):
        limit -= n
        if limit <= 0:
            return i
    return 255


def _text_probe(image: Any, source_dpi: float) -> bool:
    from PIL import ImageChops

    r, g, b = image.split()
    spread = ImageChops.subtract(ImageChops.lighter(r, ImageChops.lighter(g, b)),
                                 ImageChops.darker(r, ImageChops.darker(g, b)))
    # Preserve colour annotations, plots, photos and heatmaps.
    if sum(spread.histogram()[26:]) > image.width * image.height * 0.001:
        return False
    gray = image.convert("L")
    hist = gray.histogram()
    lo, bg = _level(hist, 0.01), _level(hist, 0.75)
    if bg < 162 or bg - lo < 14 or (source_dpi >= 180 and bg - lo >= 108):
        return False
    # A light background interrupted by multiple distinct rows of ink.
    mask = gray.point(lambda x: 255 if x < bg - max(10, (bg - lo) * 0.35) else 0)
    frac = mask.histogram()[255] / (image.width * image.height)
    if not 0.008 <= frac <= 0.29:
        return False
    from PIL import Image
    density = mask.resize((1, gray.height), resample=Image.Resampling.BOX).tobytes()
    bands = sum(v >= 7 and (not i or density[i - 1] < 7) for i, v in enumerate(density))
    return bands >= 5


def scan_render_dpi(page: Any, speed_mode: str, base_dpi: int) -> int | None:
    """None leaves the pre-existing renderer, colour and speed policy unchanged."""
    if speed_mode not in ("normal", "full_llm"):
        return None
    try:
        if int(os.environ.get("KB_PDF_VISION_DPI") or 0) > 0 or getattr(page, "rotation", 0):
            return None
        import fitz
        from PIL import Image

        width, height = float(page.rect.width), float(page.rect.height)
        if min(width, height) < 72:
            return None
        area = width * height
        layers = [(item, rect) for item in page.get_image_info()
                  if (rect := fitz.Rect(item["bbox"]) & page.rect).width * rect.height >= area * 0.86]
        if len(layers) != 1:
            return None
        item, rect = layers[0]
        source_dpi = 72 * min(item["width"] / rect.width, item["height"] / rect.height)
        if not 30 <= source_dpi <= 400:
            return None
        # Hidden OCR can accompany a scan. A real visible text layer wins.
        if sum(len(s.get("chars", ())) for s in page.get_texttrace()
               if s.get("type") in (0, 1) and s.get("opacity", 0) >= 0.5) >= 80:
            return None
        zoom = 540 / max(width, height)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        if pix.width * pix.height > 550 * 550 or pix.n != 3:
            return None
        probe = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if not _text_probe(probe, source_dpi):
            return None
        cap = math.floor(72 * min((_MAX_SIDE - 2) / max(width, height),
                                  math.sqrt((_MAX_PIXELS - 2 * _MAX_SIDE) / area)))
        target = min(300 if speed_mode == "full_llm" else 280, cap)
        return target if target > base_dpi else None
    except Exception:
        return None


def prepare_scan_png(png: bytes) -> bytes:
    """Keep the PDF, extracted assets and page coordinates intact. Process OCR bytes only."""
    try:
        from PIL import Image, ImageFilter

        with Image.open(io.BytesIO(png)) as image:
            if image.width * image.height > _MAX_PIXELS or max(image.size) > _MAX_SIDE:
                return png
            gray = image.convert("L")
            hist = gray.histogram()
            low, high = _level(hist, 0.004), _level(hist, 0.98)
            contrast = high - low
            if contrast < 15:
                return png
            if contrast < 215:
                gain = min(2.2, 225 / contrast)
                gray = gray.point(lambda x: 245 + gain * (x - high))
                contrast *= gain
            # Magnifying raster letters produces stepped edges. Sharpening
            # these directly splits glyphs, especially below 120 source DPI.
            gray = gray.filter(ImageFilter.GaussianBlur(radius=0.85))
            if contrast < 128:
                gray = gray.filter(ImageFilter.UnsharpMask(radius=1.6, percent=20, threshold=5))
            out = io.BytesIO()
            gray.save(out, format="PNG", compress_level=2)
            return out.getvalue()
    except Exception:
        return png
