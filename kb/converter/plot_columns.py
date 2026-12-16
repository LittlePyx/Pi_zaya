"""Split aligned PDF plots only between the last tick and the next vertical axis label."""

from __future__ import annotations

import re

from .clipped_figures import Panel, _lines
from .vector_figures import _rectangles

try:
    import fitz
except ImportError:
    fitz = None


def _blank(page, strip) -> bool:
    pix = page.get_pixmap(clip=strip, dpi=216, colorspace=fitz.csGRAY, alpha=False)
    return min(pix.width, pix.height) >= 5 and min(pix.samples) >= 248


def _cut(page, area, left, right, labels, *, stacked=False):
    # A large gap between the tick numbers and their own label would
    # separate the units from the wrong axis. Use the inner label edge.
    vertical = [r for r, s in labels if left.x1 < r.x0 and r.x1 < right.x0 and not s.isdecimal()
                and r.height > 1.5 * r.width and r.y0 < left.y1 and left.y0 < r.y1]
    if vertical:
        end = min(r.x0 for r in vertical)
    elif stacked:
        # Only the first column may print the shared vertical title. The
        # following columns still have right-aligned ticks beside the axis.
        ticks = [r for r, s in labels if left.x1 <= r.x0 and 0 < right.x0 - r.x1 < 10
                 and re.fullmatch(r"[+−-]?\d+(?:\.\d+)?", s)]
        if len(ticks) < 3 or max(r.x1 for r in ticks) - min(r.x1 for r in ticks) > 1:
            return None
        end = min(r.x0 for r in ticks)
    else:
        return None
    start = max([left.x1] + [r.x1 for r, _ in labels if r.x0 < end and r.x1 > left.x1])
    if end - start < 3:
        return None
    # A minus sign may be a separate vector just left of the tick text.
    for fraction in (.5, .33):
        x = start + (end - start) * fraction
        if _blank(page, fitz.Rect(x-1, area.y0, x+1, area.y1)):
            return x
    return None


def _legend(page, area, axes, labels, paths):
    # Shared legend above all the axes. Keep it as a single crop when
    # the row contains both words and independently coloured swatches.
    row = [(r, s) for r, s in labels if r.y1 <= axes[0].y0 - 3]
    if (len(row) < 2 or max(r.y1 for r, _ in row) - min(r.y0 for r, _ in row) > 13
            or any(len(s) < 5 for _, s in row)):
        return None
    edge = max(r.y1 for r, _ in row)
    top = min([axes[0].y0] + [r.y0 for r, s in labels if (r, s) not in row])
    if top - edge < 3 or top - area.y0 > 32:
        return None
    cut = (edge + top) / 2
    if not _blank(page, fitz.Rect(area.x0, cut-1, area.x1, cut+1)):
        return None
    cap = fitz.Rect(area.x0, area.y0, area.x1, cut)
    colours = {tuple(item["fill"]) for item in paths
               if item.get("fill") and len(item["fill"]) == 3 and cap.contains(item["rect"])
               and max(item["fill"]) - min(item["fill"]) > .2 and item["rect"].width > 5}
    return cap if len(colours) >= 2 else None


def combine_colour_scale(page, data, paths, boxes, detected):
    """Keep an embedded vertical scale with the plot its ticks describe."""
    if len(detected) != len(boxes) + 1:
        return {}
    for b in boxes:
        hits = [i for i, r in enumerate(detected) if b.intersects(r)]
        if len(hits) != 2 or not all(b.contains(detected[i]) for i in hits):
            continue
        marks, bar = sorted((detected[i] for i in hits), key=lambda r: r.x0)
        if not (bar.height > .55 * b.height and bar.height > 10 * bar.width
                and marks.width > .2 * b.width and marks.height > .2 * b.height):
            continue
        axes = [r for r, count in _rectangles(paths) if count >= 2 and b.contains(r)
                and r.contains(marks) and 1 < bar.x0 - r.x1 < .1 * b.width
                and abs(bar.y0 - r.y0) + abs(bar.y1 - r.y1) < 2]
        if len(axes) != 1 or not any(
            image["height"] >= 10 * image["width"] and image["width"] >= 2
            and max(abs(a - z) for a, z in zip(image["bbox"], bar)) < 1
            for image in page.get_image_info()
        ):
            continue
        ticks = [r for r, s in _lines(page, data) if b.contains(r) and r.x0 > bar.x1
                 and bar.y0 < (r.y0 + r.y1) / 2 < bar.y1 and re.fullmatch(r"[-+−]?\d+(?:\.\d+)?", s)]
        if len(ticks) < 3 or max(r.x0 for r in ticks) - min(r.x0 for r in ticks) > 2:
            continue
        # Keep the number closest to the caption and never renumber a neighbour.
        owner = max(hits, key=lambda i: detected[i].y1)
        return {i: marks | bar if i == owner else r for i, r in enumerate(detected) if i == owner or i not in hits}
    return {}


def _lower_legend(page, canvas, bottom, labels, paths):
    strokes = [path["rect"] for path in paths if path["type"] == "s" and canvas.contains(path["rect"])
               and path["rect"].height < .2 and 6 <= path["rect"].width <= 26
               and path["rect"].y0 > bottom + 14 and path.get("color") is not None]
    if not 2 <= len(strokes) <= 8:
        return None
    # Require each line sample to be followed by its own printed name.
    keys = [(r, s) for r, s in labels if len(s) >= 3 and any(
        r.y0 < a.y0 < r.y1 and 0 < r.x0 - a.x1 < 9 for a in strokes)]
    if len(keys) != len(strokes) or any(
        sum(r.y0 < a.y0 < r.y1 and 0 < r.x0 - a.x1 < 9 for r, _ in keys) != 1 for a in strokes
    ):
        return None
    edge = min(r.y0 for r, _ in keys)
    limit = max([bottom] + [r.y1 for r, s in labels if (r, s) not in keys])
    if edge - limit < 3:
        return None
    cut = (edge + limit) / 2
    if canvas.y1 - cut >= 32 or not _blank(page, fitz.Rect(canvas.x0, cut-1, canvas.x1, cut+1)):
        return None
    return fitz.Rect(canvas.x0, cut, canvas.x1, canvas.y1)


def grid_columns(page, data, paths, canvas, detected, caption):
    if not 3 <= len(detected) <= 4 or not all(canvas.contains(b) for b in detected):
        return []
    frames = [r for r, count in _rectangles(paths)
              if count >= 2 and canvas.contains(r) and min(r.width, r.height) >= 50]
    if not frames:
        return []
    first = min(r.y0 for r in frames)
    axes = sorted([r for r in frames if r.y0 - first <= 1], key=lambda r: r.x0)
    if len(axes) != len(detected):
        return []
    if (any(abs(r.height - axes[0].height) > 1 or abs(r.width - axes[0].width) > 1 for r in axes)
            or any(not 8 <= b.x0 - a.x1 <= .6 * a.width for a, b in zip(axes, axes[1:]))):
        return []
    owners = []
    for rect in detected:
        indices = [i for i, a in enumerate(axes) if a.x0 - 1 <= rect.x0 < rect.x1 <= a.x1 + 1
                   and rect.intersects(a)]
        if len(indices) != 1 or indices[0] in owners:
            return []
        owners.append(indices[0])
    all_labels = [(r, s) for r, s in _lines(page, data) if r.intersects(canvas)]
    area = canvas + (-1, -1, 1, 1)
    stacked = len(frames) > len(axes)
    if stacked:
        columns = [sorted((f for f in frames if max(abs(a[i] - f[i]) for i in (0, 2)) < 1),
                          key=lambda f: f.y0) for a in axes]
        if sum(map(len, columns)) != len(frames) or not 2 <= len(columns[0]) <= 8:
            return []
        for i, col in enumerate(columns):
            if (any(a.y1 > b.y0 for a, b in zip(col, col[1:]))
                    or any(max(abs(a[j] - b[j]) for j in (1, 3)) > 1 for a, b in zip(col, columns[0]))):
                return []
            if len(col) != len(columns[0]):
                # A legend can occupy the last cell instead of an axis.
                # It remains in this column, never split into a new row.
                keys = [r for r, s in all_labels if r.x0 > col[0].x0 and r.y0 > col[-1].y1
                        and len(s) >= 5 and any(p["type"] == "s" and p["rect"].height < .5
                                                and r.y0 < p["rect"].y0 < r.y1
                                                and 0 < r.x0 - p["rect"].x1 < 10 for p in paths)]
                if i != len(columns)-1 or len(col) != len(columns[0])-1 or len(keys) < 3:
                    return []
        legend = _lower_legend(page, canvas, columns[0][-1].y1, all_labels, paths)
        if legend:
            area.y1 = legend.y0
    else:
        legend = _legend(page, canvas, axes, all_labels, paths)
        if legend:
            area.y0 = legend.y1
    labels = [(r, s) for r, s in all_labels if area.contains(r)]
    if len(labels) < 4 * len(axes) or any(
        not (area.contains(r) or (legend and legend.contains(r))) for r, _ in all_labels
    ):
        return []
    cuts = [area.x0]
    for a, b in zip(axes, axes[1:]):
        mid = _cut(page, area, a, b, labels, stacked=stacked)
        if mid is None:
            return []
        cuts.append(mid)
    cuts.append(area.x1)
    results = []
    for i in owners:
        clip = fitz.Rect(cuts[i], area.y0, cuts[i+1], area.y1)
        ticks = [s for r, s in labels if clip.contains(r) and re.search(r"\d", s)]
        if len(ticks) < 3 or not clip.contains(axes[i]):
            return []
        results.append(Panel(clip, clip, "column", caption=caption))
    if not all(sum(p.clip.contains(r) for p in results) == 1 for r, _ in labels):
        return []
    if legend:
        results.append(Panel(legend, legend, "legend", caption=caption))
    return results


def verified_legend(doc, rows, row, asset) -> bool:
    """Before accepting a thin strip, reconstruct the entire grid and check its pixels."""
    if doc is None or row.get("panel_label") != "legend" or not row.get("fig_no"):
        return False
    from kb.pdf_page_access import get_pdf_text
    from .plot_canvases import _canvases

    try:
        n = row["page"]
        if not 1 <= n <= len(doc):
            return False
        siblings = [r for r in rows if r.get("page") == n and r.get("fig_no") == row["fig_no"]]
        columns = [r for r in siblings if r.get("panel_label") == "column"]
        if len(columns) not in (3, 4) or len(siblings) != len(columns) + 1:
            return False
        page = doc[n-1]
        data = get_pdf_text(page, "dict", flags=0)
        paths = page.get_drawings(extended=True)
        canvases = _canvases(page, data, paths)
        if len(canvases) != 1:
            return False
        canvas, = canvases
        axes = [r for r, count in _rectangles(paths)
                if count >= 2 and canvas.contains(r) and min(r.width, r.height) >= 50]
        if not axes:
            return False
        top = min(r.y0 for r in axes)
        first_row = [r for r in axes if r.y0 - top <= 1]
        panels = grid_columns(page, data, paths, canvas, first_row, dict(fig_no=row["fig_no"]))
        if (len(panels) != len(siblings) or panels[-1].label != "legend"
                or panels[-1].clip != fitz.Rect(row["crop_bbox"])
                or sorted(tuple(p.clip) for p in panels[:-1]) != sorted(tuple(r["crop_bbox"]) for r in columns)):
            return False
        pix = fitz.Pixmap(str(asset))
        if pix.xres != pix.yres or not 144 <= pix.xres <= 600:
            return False
        original = page.get_pixmap(clip=panels[-1].clip, dpi=pix.xres)
        return (pix.width == original.width and pix.height == original.height
                and pix.n == original.n and pix.samples == original.samples)
    except (AttributeError, KeyError, IndexError, OSError, TypeError, ValueError, RuntimeError, OverflowError):
        return False
