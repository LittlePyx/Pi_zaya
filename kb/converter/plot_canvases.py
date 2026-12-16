"""Recover an entire vector figure only when the PDF and its caption agree."""
from __future__ import annotations

from dataclasses import replace
import re

from .clipped_figures import Panel, _lines
from .labelled_plot_rows import labelled_rows
from .plot_columns import combine_colour_scale, grid_columns
from .vector_figures import _rectangles

try:
    import fitz
except ImportError:
    fitz = None


def _behind_top_edge(page, frame, label):
    # Some running titles are painted first and then covered by the plot's
    # opaque background. Require a clear strip in the final rendered page.
    if not (frame.y0 < .09 * page.rect.height and frame.width > .6 * page.rect.width
            and frame.x0 < label.x0 < label.x1 < frame.x1 and label.y0 < frame.y0
            and label.y1 <= frame.y0 + 4 and label.width > frame.width * .4):
        return False
    strip = fitz.Rect(frame.x0 - 1, frame.y0 + .45, frame.x1 + 1, frame.y0 + 1.8)
    pix = page.get_pixmap(clip=strip, dpi=288, colorspace=fitz.csGRAY, alpha=False)
    return bool(pix.height >= 4 and min(pix.samples) >= 250)


def _canvases(page, data, paths):
    # An axes clipping path can occur once per stroke. Do not count these
    # repetitions as figures. Require a visible page-local, opaque background
    # that matches the outer clip, independent of the plotting primitives.
    clips = {}
    white = []
    for item in paths:
        if len(item.get("items", ())) != 1 or item["items"][0][0] != "re":
            continue
        if item["type"] == "clip":
            box = item["scissor"]
            if min(box.width, box.height) >= 48 and page.rect.contains(box):
                clips[tuple(box)] = box
        if (item["type"] == "f" and item.get("fill_opacity") == 1
                and min(item.get("fill") or (0,)) >= .99):
            white.append(item["rect"])
        if len(clips) > 512 or len(white) > 512:
            return []
    if not clips or not white:
        return []
    outer = [b for b in clips.values() if not any(o != b and o.contains(b) for o in clips.values())]
    if len(outer) > 6:
        return []
    labels = list(_lines(page, data))
    found = []
    for b in outer:
        if (b.width < .2 * page.rect.width or b.height > .85 * page.rect.height
                or not page.rect.contains(b + (-1, -1, 1, 1))
                or not (any(max(abs(x - y) for x, y in zip(b, w)) <= 1 for w in white)
                        or (b.width > .75 * page.rect.width and any(w.contains(b) for w in white)
                            and sum(b.contains(c) and c.width > b.width * .75 and c != b
                                    and any(max(abs(x - y) for x, y in zip(c, w)) <= 1 for w in white)
                                    for c in clips.values()) >= 3))):
            continue
        local = [(r, s) for r, s in labels if b.intersects(r)]
        if len(local) < 6 or any(
            (not (b + (-2, -1, 2, 1)).contains(r) and not _behind_top_edge(page, b, r)) or len(s) > 72
            or re.match(r"(?i)^(?:fig(?:ure)?|table)\.?\s*\d", s)
            for r, s in local
        ):
            continue
        if not any(re.search(r"\d", s) for _, s in local):
            continue
        found.append(b)
    return found


def _caption_group(boxes, cap):
    # One figure can consist of aligned canvases with a single caption.
    row = sorted([b for b in boxes if 3 <= cap.y0 - b.y1 <= 32
                  and cap.x0 - 12 <= b.x0 and (b.x1 <= cap.x1 + 12 or b.x0 - cap.x0 < 16)], key=lambda b: b.x0)
    if not 1 <= len(row) <= 3:
        return []
    if any(abs(a.y0 - b.y0) > 2 or abs(a.y1 - b.y1) > 2 or not 0 <= b.x0 - a.x1 <= 16
           for a, b in zip(row, row[1:])):
        return []
    if len(row) == 1:
        bottom, = row
        top = [b for b in boxes if 0 <= bottom.y0 - b.y1 <= 3
               and max(abs(b[i] - bottom[i]) for i in (0, 2)) < 2]
        if len(top) > 1:
            return []
        row = top + row
    union = row[0] | row[-1]
    centered = abs(cap.x0 + cap.x1 - union.x0 - union.x1) <= 18 and .48 * cap.width <= union.width <= 1.1 * cap.width
    left = len(row) == 1 and abs(union.x0 - cap.x0) < 16 and .75 * union.width <= cap.width < union.width
    if not (centered or left):
        return []
    return row


def _whole_rasters(page, boxes, detected, captions):
    """An adjacent panel may be one original bitmap, not a vector canvas."""
    if len(boxes) != 1 or len(detected) != 2:
        return boxes
    result = list(boxes)
    for r in detected:
        if (r.intersects(boxes[0]) or min(r.width, r.height) < 70 or r.width < .25 * page.rect.width
                or abs(boxes[0].y0 - r.y0) > 3 or not page.rect.contains(r)):
            continue
        if not any(abs(r.x0 - c["bbox"][0]) + abs(r.x1 - c["bbox"][2]) < 3
                   and 3 <= c["bbox"][1] - r.y1 < 24 for c in captions):
            continue
        for image in page.get_image_info():
            if (min(image["width"], image["height"]) > 128
                    and max(abs(a-b) for a, b in zip(image["bbox"], r)) < 1):
                result.append(r)
                break
    return result


def _overdrawn(full, old, page, paths):
    # A plot with lines continuing outside a wide clipping path may have
    # a loose detection that also contains a caption or the next column.
    # Only trust a full-width canvas if it already covers most of the
    # detection and its printed inner axes enclose labelled data.
    overlap = full & old
    return (full.width > .75 * page.rect.width and full.height > 125 and old.width >= .7 * full.width
            and overlap.width * overlap.height > .65 * old.width * old.height
            and overlap.height > .55 * full.height and abs(old.y0 - full.y0) < .25 * full.height
            and any(count >= 2 and min(r.width, r.height) >= 50 and full.contains(r)
                    and r.intersects(old) for r, count in _rectangles(paths)))


def _match(group, detected, page, paths):
    full = group[0] | group[-1]
    owners = [i for i, rect in enumerate(detected) if rect.intersects(full)]
    if len(owners) <= 1:
        if owners:
            old = detected[owners[0]]
            # Unclipped strokes can overrun an axis by a few points.
            overlap = full & old
            if (not (full + (-8, -2, 8, 2)).contains(old)
                    or overlap.width * overlap.height < .96 * old.width * old.height):
                if not _overdrawn(full, old, page, paths):
                    return []
        return [(owners[0] if owners else None, Panel(full, full + (-1, -1, 1, 1)))]
    # Keep distinct files if each already denotes one of two stacked plots.
    if len(owners) != 2 or len(group) != 2 or group[0].y1 > group[1].y0:
        return []
    result = []
    for i, b in enumerate(group):
        matches = [j for j in owners if b.contains(detected[j])]
        if len(matches) != 1:
            return []
        # Do not pad over an adjoining plot.
        clip = b + (-1, 0 if i else -1, 1, 1 if i else 0)
        result.append((matches[0], Panel(b, clip)))
    return result


def verified_canvases(page, data, paths, detected, captions, *, ordinary=None):
    """Require a unique physical match for each recovered caption and each old file."""
    boxes = _canvases(page, data, paths)
    if not boxes:
        return []
    boxes = _whole_rasters(page, boxes, detected, captions)
    if len(boxes) == len(captions) == 1 and len(detected) == 2 and ordinary is not None:
        # Some plots have two clouds of points. If both would already be
        # saved as the very same image, retain one complete physical crop.
        a, b = detected
        full = boxes[0]
        if (not a.intersects(b) and all((full + (-1, -1, 1, 1)).contains(r) for r in detected)
                and ordinary(a) == ordinary(b)):
            detected = [a | b]
    combined = combine_colour_scale(page, data, paths, boxes, detected)
    if combined:
        detected = list(combined.values())
    matched = {}
    extra = []
    used = set()
    for caption in captions:
        cap = fitz.Rect(caption["bbox"])
        group = _caption_group(boxes, cap)
        if not group and len(boxes) == len(detected) == 2:
            a, b = sorted(boxes, key=lambda r: r.y0)
            if (a.width > .75 * page.rect.width and 0 <= b.y0 - a.y1 <= 3
                    and 32 < cap.y0 - b.y1 <= 40 and abs((a.x0+a.x1)-(cap.x0+cap.x1)) <= 18
                    and max(abs(a[i] - b[i]) for i in (0, 2)) < 2
                    and not any(b.y1 < r.y0 < cap.y0 for r, _ in _lines(page, data))):
                group = [a, b]
        if not group:
            # A sentence mentioning the same figure elsewhere on the page
            # must never take its caption's place.
            continue
        if (caption["fig_no"] in used or not re.match(
                r"(?i)^fig(?:ure)?\.?\s*\d+[a-z]?\s*[.|:–—-]\s*\S.{10,}", caption["caption"])
        ):
            return []
        if len(captions) == len(boxes) == len(group) == 1:
            if rows := labelled_rows(page, data, paths, group[0], detected, caption):
                return rows
            if columns := grid_columns(page, data, paths, group[0], detected, caption):
                return columns
        if not (pairs := _match(group, detected, page, paths)):
            return []
        used.add(caption["fig_no"])
        for index, panel in pairs:
            clip = panel.clip
            for r, _ in _lines(page, data):
                if not panel.frame.intersects(r) or clip.contains(r):
                    continue
                if _behind_top_edge(page, panel.frame, r):
                    # Rounding down to the device grid would include the last
                    # pixels of the running title just above the opaque edge.
                    clip = fitz.Rect(clip.x0, panel.frame.y0 + .5, clip.x1, clip.y1)
                elif panel.frame.y0 <= r.y0 < r.y1 <= panel.frame.y1:
                    clip = clip | r
                else:
                    return []
            panel = replace(panel, caption=caption, clip=clip)
            if any(other.clip.intersects(panel.clip) for other in [*matched.values(), *extra]):
                return []
            if index is None:
                extra.append(panel)
            elif index in matched:
                return []
            else:
                matched[index] = panel
    if len(matched) != len(detected):
        return []
    if combined:
        if extra:
            return []
        return [replace(matched[i], asset_number=old + 1) for i, old in enumerate(combined)]
    return [matched[i] for i in range(len(detected))] + extra


def appendix_label(page, data):
    """Only an explicit compound label. Do not assign it the main figure's number."""
    found = [(m[1], r) for r, s in _lines(page, data) if (
        m := re.match(r"^(?:Fig\.|Figure)\s+([A-Z]\.\d{1,3})[.:|]\s+\S.{12,}", s))]
    return found[0] if len(found) == 1 else None


def _outlined_row(page, data, paths, cap):
    """A row of plots may use strokes even for letters, with no PDF text or bitmap."""
    frames = []
    strokes = []
    for p in paths:
        if p.get("level") == 0:
            if p["type"] != "clip" or len(p["items"]) != 1 or p["items"][0][0] != "re":
                return []
            frames.append(p["scissor"])
            strokes.append(0)
        elif frames and p["type"] == "s" and frames[-1].contains(p["rect"]):
            strokes[-1] += 1
    if not 2 <= len(frames) <= 4 or min(strokes) < 100:
        return []
    frames.sort(key=lambda b: b.x0)
    area = frames[0] | frames[-1]
    if (not 4 <= cap.y0 - area.y1 <= 24 or area.width < .65 * page.rect.width
            or abs(area.x0 - cap.x0) + abs(area.x1 - cap.x1) > 24
            or not page.rect.contains(area + (-2, -2, 2, 2))
            or any(min(b.height, b.width) < 80 or abs(b.y0 - area.y0) + abs(b.y1 - area.y1) > 1
                   for b in frames)
            or any(not -5 <= b.x0 - a.x1 <= 8 for a, b in zip(frames, frames[1:]))
            or any((area + (-2, -2, 2, 2)).intersects(r) for r, _ in _lines(page, data))):
        return []
    return [Panel(area, area + (-1, -1, 1, 1))]


def appendix_panel(page, data, detected):
    if (len(detected) > 1 or (detected and detected[0].width < .5 * page.rect.width)
            or not (label := appendix_label(page, data))):
        return []
    paths = page.get_drawings(extended=True)
    if not detected:
        return _outlined_row(page, data, paths, label[1])
    frames = _canvases(page, data, paths)
    if len(frames) != 1:
        return []
    frame = frames[0]
    cap = label[1]
    if (not frame.contains(detected[0]) or not 4 <= cap.y0 - frame.y1 <= 24
            or abs(frame.x0 - cap.x0) + abs(frame.x1 - cap.x1) > 24):
        return []
    return [Panel(frame, frame + (-1, -1, 1, 1))]
