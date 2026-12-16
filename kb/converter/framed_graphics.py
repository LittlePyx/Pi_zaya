"""Recover labelled graphics with explicit PDF clips but no white background."""
from __future__ import annotations

import re

from .clipped_figures import Panel, _lines
from .vector_figures import _isolated, _rectangles

try:
    import fitz
except ImportError:
    fitz = None


def _small_unit(data, detail):
    # A rotated superscript below 5pt can disappear at fit-to-width zoom.
    # Keep a separate, magnifiable scale only when those glyphs are present.
    for block in (data or {}).get("blocks", []):
        for line in block.get("lines", []):
            spans = line.get("spans")
            direction = line.get("dir")
            if (not spans or not direction or len(direction) != 2 or abs(direction[1]) < .99
                    or not detail.contains(fitz.Rect(line["bbox"]))):
                continue
            largest = max(s["size"] for s in spans)
            if (any(re.search(r"[A-Za-z]", s["text"]) for s in spans)
                    and any(s["text"].isdigit() and 0 < s["size"] < min(.8 * largest, 5) for s in spans)):
                return True
    return False


def _raster_strip(page, data, rectangles, detected, caption):
    """One clipped stack of equal-sized rasters beside a vertical colour scale."""
    if len(rectangles) != 1 or len(detected) not in (1, 2):
        return []
    frame, _ = rectangles[0]
    cap = fitz.Rect(caption["bbox"])
    clip = frame + (-2, -2, 2, 2)
    if not (page.rect.contains(clip) and frame.height >= .35 * page.rect.height
            and abs(frame.x0 + frame.x1 - cap.x0 - cap.x1) < 12
            and 5 <= cap.y0 - frame.y1 <= 24 and frame.width >= .7 * cap.width):
        return []
    images = [r for r in page.get_image_info() if frame.contains(fitz.Rect(r["bbox"]))]
    if not 3 <= len(images) <= 8:
        return []
    bars = [r for r in images if r["height"] > 10 * r["width"]]
    if len(bars) != 1:
        return []
    scale = fitz.Rect(bars[0]["bbox"])
    rasters = sorted([fitz.Rect(r["bbox"]) for r in images if r is not bars[0]], key=lambda r: r.y0)
    region = rasters[0] | rasters[-1]
    if (region.width < .7 * frame.width or not 2 < scale.x0 - region.x1 < .12 * frame.width
            or not .2 * region.height < scale.height < .8 * region.height
            or any(min(r.width, r.height) < 52 or abs(r.height - rasters[0].height) > 2
                   or max(abs(r[i] - region[i]) for i in (0, 2)) > 1 for r in rasters)
            or any(not 5 < b.y0 - a.y1 < 32 for a, b in zip(rasters, rasters[1:]))):
        return []
    labels = [(r, s) for r, s in _lines(page, data) if r.intersects(clip)]
    if (any(not clip.contains(r) or len(s) > 64 for r, s in labels)
            or not all(any(r.x0 >= z.x0 and r.x1 <= z.x1 and abs(r.y1 - z.y0) < 4 for r, _ in labels)
                       for z in rasters)):
        return []
    side = [(r, s) for r, s in labels if r.x0 >= scale.x1]
    if sum(bool(re.fullmatch(r"[-−+]?\d+(?:\.\d+)?", s)) for _, s in side) < 4:
        return []
    detail = fitz.Rect(scale)
    for r, _ in side:
        detail |= r
    detail = (detail + (-2, -2, 2, 2)) & clip

    def same(a, b):
        return max(abs(x - y) for x, y in zip(a, b)) < 1
    if len(detected) == 1 and same(detected[0], region):
        return [Panel(region, clip, caption=caption)]
    if (len(detected) == 2 and sum(same(r, region) for r in detected) == 1
            and sum(same(r, scale) for r in detected) == 1):
        chart, key = ("plot", "scale") if _small_unit(data, detail) else ("", "")
        return [Panel(r, clip, chart, caption=caption) if same(r, region)
                else Panel(r, detail, key, caption=caption) for r in detected]
    return []


def _secondary_drawing(page, data, paths, rectangles, detected, captions):
    """Recover a full-width clipped diagram and a separate inset with its own caption."""
    if len(detected) != 2 or len(captions) != 2 or captions[0]["fig_no"] == captions[1]["fig_no"]:
        return []
    diagrams = [r for r, count in rectangles if count >= 4 and r.width > .6 * page.rect.width]
    if len(diagrams) != 1:
        return []
    diagram = diagrams[0]
    top, low = sorted(detected, key=lambda r: r.y0)
    first, last = sorted(captions, key=lambda c: c["bbox"][1])
    a, b = fitz.Rect(first["bbox"]), fitz.Rect(last["bbox"])
    if not (diagram.contains(low) and top.y1 < a.y0 < a.y1 < diagram.y0 and 4 < b.y0 - diagram.y1 < 24
            and abs(b.x0 + b.x1 - diagram.x0 - diagram.x1) < 6 and b.width > .4 * diagram.width):
        return []
    small = [r for r, count in rectangles if count >= 2 and r.contains(top) and 4 < a.y0 - r.y1 < 28
             and abs(a.x0 + a.x1 - r.x0 - r.x1) < 22]
    if len(small) != 1 or not .8 * a.width < small[0].width < 1.2 * a.width:
        return []
    full = diagram + (-3, -3, 3, 3)
    labels = list(_lines(page, data))
    inside = [(r, s) for r, s in labels if full.intersects(r)]
    if (len(inside) < 10 or any(not full.contains(r) or len(s) > 48 for r, s in inside)
            or sum(p["type"] == "s" and full.contains(p["rect"]) for p in paths) < 12):
        return []
    upper = small[0] + (-16, -5, 5, a.y0 - small[0].y1 - 2)
    nearby = [(r, s) for r, s in labels if upper.intersects(r)]
    if (not nearby or not all(upper.contains(r) and len(s) < 16 for r, s in nearby)
            or not _isolated(page, full) or not _isolated(page, upper)):
        return []
    return [Panel(r, full if r == low else upper, caption=last if r == low else first) for r in detected]


def paired_graphics(page, data, paths, detected, captions):
    if not (1 <= len(detected) <= 2 and 1 <= len(captions) <= 2):
        return []
    rectangles = _rectangles(paths)
    if len(captions) == 1:
        return _raster_strip(page, data, rectangles, detected, captions[0])
    return _secondary_drawing(page, data, paths, rectangles, detected, captions)
