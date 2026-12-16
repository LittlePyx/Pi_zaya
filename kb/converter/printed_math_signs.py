"""Verify misleading text-layer signs using only the ink inside their own glyph boxes."""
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
    # The head of a comma curls inward before the narrow tail.
    if (.32 < w / h < .68 and .17 < h / height < .32 and top > .62 * height
            and bottom < height - 1 and .28 < w / width < .66 and all(rows)
            and max(map(len, rows[:h//2])) >= .9 * w
            and all(len(xs) < .56 * w for xs in rows[h*3//5:])
            and rows[h//2][-1] > .7 * w and rows[-1][-1] < .45 * w
            and all(a[-1] >= b[0] and b[-1] >= a[0] for a, b in zip(rows, rows[1:]))
            and all(xs[-1] - xs[0] + 1 - len(xs) <= (.25 * w if .3 < y / h < .55 else 0)
                    for y, xs in enumerate(rows))):
        return ","
    if any(xs and xs[-1] - xs[0] + 1 != len(xs) for xs in rows):
        return ""
    if any(not xs for xs in rows):
        # Two full-width rails with unobstructed space between them.
        if (w > width * .7 and 1.95 < w / h < 4 and .13 < h / height < .38
                and top > 0 and bottom < height - 1):
            gap = [i for i, xs in enumerate(rows) if not xs]
            if (gap[-1] - gap[0] + 1 == len(gap) and .48 < len(gap) / h < .88
                    and abs(gap[0] - (h - gap[-1])) <= max(1, .08 * h)
                    and all(len(xs) >= .90 * w for xs in rows if xs)):
                return "="
        return ""

    if .2 < w / h < .35 and h > height * .86 and w > width * .44:
        # Tall curved parentheses. Exclude straight diagonals and square brackets.
        for leftward in (True, False):
            mid = [(xs[0] + xs[-1]) / (2 * w) for xs in rows]
            if not leftward:
                mid = [1 - x for x in mid]
            if (mid[0] > .8 and mid[-1] > .6 and max(mid[h*2//5:h*3//5]) < .25
                    and all(len(xs) < .4 * w for xs in rows)
                    and all(abs(x - (.12 + .78 * (2 * i / h - 1) ** 2)) < .25
                            for i, x in enumerate(mid))):
                return "(" if leftward else ")"

    if .76 <= w / h <= 1.26 and w > width * .55 and h > height * .38:
        # A plus-minus sign also has a rail at the foot of the vertical stroke.
        bars, foot = [], []
        for y, xs in enumerate(rows):
            if len(xs) > .88 * w and abs(y / h - .5) < .12:
                bars.append(y)
            elif len(xs) > .88 * w and y > .84 * h:
                foot.append(y)
            elif (xs[0] > math.ceil(w / 2) or xs[-1] < math.floor(w / 2)
                  or max(abs(x / w - .5) for x in xs) > .13):
                return ""
        if bars and bars[-1] - bars[0] + 1 == len(bars) <= .22 * h and top and bottom < height - 1:
            if foot:
                return "±" if foot[-1] == h and h - foot[0] + 1 == len(foot) else ""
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


def printed_sign(page, glyph, *, display=None) -> str:
    import fitz

    x, end, y, size = glyph.x, glyph.end, glyph.y, glyph.size
    if not all(math.isfinite(v) for v in (x, end, y, size)) or not 3 <= size < 22 or not 0 < end - x < 1.5 * size:
        return ""
    rect = fitz.Rect(x, y - .8 * size, end, y + .2 * size)
    if not page.rect.contains(rect) or page.rotation:
        return ""
    with PAGE_GEOMETRY_LOCK:
        opts = dict(matrix=fitz.Matrix(9, 9), colorspace=fitz.csGRAY, clip=rect)
        pix = display.get_pixmap(**opts) if display is not None else page.get_pixmap(**opts, annots=False)
    return _shape(pix.samples, pix.width, pix.height)
