"""Partition a labelled two-row drawing without losing axes or shared keys."""
from __future__ import annotations

import re

from .clipped_figures import Panel, _lines
from .plot_columns import _blank
from .vector_figures import _rectangles

try:
    import fitz
except ImportError:
    fitz = None


def _halves(page, area, axes, local):
    a, b = axes
    if not .1 * a.width < b.x0 - a.x1 < .5 * a.width:
        return []
    upright = [r for r, s in local if a.x1 < r.x0 < r.x1 < b.x0
               and len(s) >= 4 and r.height > 2 * r.width and not s.isdecimal()]
    if len(upright) != 1:
        return []
    edge = upright[0].x0
    last = max([a.x1] + [r.x1 for r, _ in local if r.x0 < edge])
    cut = (last + edge) / 2
    if edge - last < .5:
        return []
    if edge - last < 2:
        # A long title may leave only a fraction of a point between
        # font boxes. Inspect the actual strokes at a finer resolution.
        pix = page.get_pixmap(clip=fitz.Rect(cut-.6, area.y0, cut+.6, area.y1), dpi=432,
                              colorspace=fitz.csGRAY, alpha=False)
        if pix.width < 6 or min(pix.samples) < 248:
            return []
    elif not _blank(page, fitz.Rect(cut-1, area.y0, cut+1, area.y1)):
        return []
    return [fitz.Rect(area.x0, area.y0, cut, area.y1), fitz.Rect(cut, area.y0, area.x1, area.y1)]


def _bands(page, upper, lower, axes, detected):
    # The bottom row is a strip of bitmaps sharing tick labels with each
    # other. A partial detection of the first curve does not own the row.
    if not any(a.contains(detected[0]) or a.contains(detected[1]) for a in axes):
        return []
    images = [fitz.Rect(r["bbox"]) for r in page.get_image_info() if lower.contains(fitz.Rect(r["bbox"]))]
    if len(images) < 3:
        return []
    union = images[0]
    for rect in images[1:]:
        union = union | rect
    if union.width < .75 * lower.width or not any(max(abs(x-y) for x, y in zip(r, union)) < 1 for r in detected):
        return []
    return [upper, lower]


def labelled_rows(page, data, paths, frame, detected, caption):
    if len(detected) not in (2, 4) or not all(frame.contains(b) for b in detected):
        return []
    if list(dict.fromkeys(re.findall(r"\(([a-z])\)", caption["caption"]))) != list("abcd"):
        return []
    ax = [r for r, count in _rectangles(paths) if count >= 2 and frame.contains(r) and min(r.width, r.height) >= 48]
    if len(ax) != (3 if len(detected) == 2 else 4):
        return []
    if any(abs(r.width - ax[0].width) + abs(r.height - ax[0].height) > 2 for r in ax):
        return []
    area = frame + (-1, -1, 1, 1)
    labels = [(r, s) for r, s in _lines(page, data) if area.intersects(r)]
    titles = [(r, m[1]) for r, s in labels if (m := re.match(r"^\(?([a-z])\)\s+\w", s))]
    if sorted(t for _, t in titles) != list("abcd") or not all(area.contains(r) for r, _ in labels):
        return []
    top = sorted((r for r in ax if r.y0 - min(a.y0 for a in ax) < 1), key=lambda r: r.x0)
    if len(top) != (3 if len(detected) == 2 else 2):
        return []
    lower = [r for r, _ in titles if r.y0 > top[0].y1]
    if len(lower) != 4 - len(top) or max(r.y0 for r in lower) - min(r.y0 for r in lower) > 2:
        return []
    start = min(r.y0 for r in lower)
    end = max(r.y1 for r, _ in labels if r.y0 < start)
    cut = (start + end) / 2
    if not (3 <= start - end and top[0].y1 < end < top[0].y1 + 45
            and _blank(page, fitz.Rect(area.x0, cut-1, area.x1, cut+1))):
        return []
    upper, lower = fitz.Rect(area.x0, area.y0, area.x1, cut), fitz.Rect(area.x0, cut, area.x1, area.y1)
    if len(detected) == 2:
        parts = _bands(page, upper, lower, ax, detected)
        names = ["band", "band"]
        if [s for r, s in sorted(titles, key=lambda pair: (lower.contains(pair[0]), pair[0].x0))] != list("abcd"):
            return []
    else:
        bottom = sorted((r for r in ax if lower.contains(r)), key=lambda r: r.x0)
        if len(bottom) != 2 or any(abs(a.x0 - b.x0) > 1 for a, b in zip(top, bottom)):
            return []
        parts = []
        names = []
        for box, row in ((upper, top), (lower, bottom)):
            split = _halves(page, box, row, [(r, s) for r, s in labels if box.contains(r)])
            for half in split:
                head = [s for r, s in titles if half.contains(r)]
                if len(head) != 1:
                    return []
                names.append(head[0])
            parts.extend(split)
    if len(parts) != len(detected) or any(sum(a.contains(r) for a in parts) != 1 for r, _ in labels):
        return []
    order = []
    for d in detected:
        hits = [i for i, f in enumerate(parts) if f.contains(d)]
        if len(hits) != 1 or hits[0] in order:
            return []
        order.append(hits[0])
    return [Panel(parts[i], parts[i], names[i], caption=caption) for i in order]
