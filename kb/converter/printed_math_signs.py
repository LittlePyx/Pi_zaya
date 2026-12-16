"""Verify two misleading text-layer signs using only the ink inside their own glyph boxes."""
from __future__ import annotations

import math

from kb.pdf_page_access import PAGE_GEOMETRY_LOCK


def _shape(pixels: bytes, width: int, height: int) -> str:
    """Reject clipped, disconnected or superimposed strokes."""
    if not 8 <= width <= 320 or not 8 <= height <= 320 or len(pixels) != width * height:
        return ""
    ink = [(i % width, i // width) for i, grey in enumerate(pixels) if grey < 150]
    if not ink:
        return ""
    left, right = min(x for x, _ in ink), max(x for x, _ in ink)
    top, bottom = min(y for _, y in ink), max(y for _, y in ink)
    w, h = right - left, bottom - top
    if left == 0 or right == width - 1 or min(w, h) < 9:
        return ""
    rows = [[] for _ in range(h + 1)]
    for x, y in ink:
        rows[y - top].append(x - left)
    if any(not xs or xs[-1] - xs[0] + 1 != len(xs) for xs in rows):
        return ""

    if .76 <= w / h <= 1.26 and w > width * .55 and h > height * .38:
        # A centered, thin, continuous vertical stroke crossed by one horizontal.
        bars = []
        for y, xs in enumerate(rows):
            if len(xs) > .88 * w and abs(y / h - .5) < .12:
                bars.append(y)
            elif xs[0] > w / 2 or xs[-1] < w / 2 or max(abs(x / w - .5) for x in xs) > .13:
                return ""
        if bars and bars[-1] - bars[0] + 1 == len(bars) <= .22 * h and top and bottom < height - 1:
            return "+"
    if .20 < w / h < .65 and h > height * .68 and w > width * .40:
        # A forward slash can descend to the edge of the font's nominal box.
        # Two horizontal strokes of a real equals sign cannot satisfy this.
        mid = [(xs[0] + xs[-1]) / 2 for xs in rows]
        if (mid[0] - mid[-1] > .58 * w and all(len(xs) <= .44 * w for xs in rows)
                and all(abs(x - (mid[0] + (mid[-1] - mid[0]) * i / h)) < .12 * w
                        for i, x in enumerate(mid))):
            return "/"
    return ""


def printed_sign(page, glyph) -> str:
    import fitz

    x, end, y, size = glyph.x, glyph.end, glyph.y, glyph.size
    if not all(math.isfinite(v) for v in (x, end, y, size)) or not 3 <= size < 22 or not 0 < end - x < 1.5 * size:
        return ""
    rect = fitz.Rect(x, y - .8 * size, end, y + .2 * size)
    if not page.rect.contains(rect) or page.rotation:
        return ""
    with PAGE_GEOMETRY_LOCK:
        pix = page.get_pixmap(matrix=fitz.Matrix(9, 9), colorspace=fitz.csGRAY, clip=rect, annots=False)
    return _shape(pix.samples, pix.width, pix.height)
