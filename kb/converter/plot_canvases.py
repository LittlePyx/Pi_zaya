"""Recover an entire vector figure only when the PDF and its caption agree."""
from __future__ import annotations

from dataclasses import replace
import re

from .clipped_figures import Panel, _lines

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
    strip = fitz.Rect(label.x0, frame.y0 + .6, label.x1, frame.y0 + 1.8)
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
                or not any(max(abs(x - y) for x, y in zip(b, w)) <= 1 for w in white)):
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


def _match(group, detected):
    full = group[0] | group[-1]
    owners = [i for i, rect in enumerate(detected) if rect.intersects(full)]
    if len(owners) <= 1:
        if owners:
            old = detected[owners[0]]
            # Unclipped strokes can overrun an axis by a few points.
            overlap = full & old
            if (not (full + (-8, -2, 8, 2)).contains(old)
                    or overlap.width * overlap.height < .96 * old.width * old.height):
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
    if len(boxes) == len(captions) == 1 and len(detected) == 2 and ordinary is not None:
        # Some plots have two clouds of points. If both would already be
        # saved as the very same image, retain one complete physical crop.
        a, b = detected
        full = boxes[0]
        if (not a.intersects(b) and all((full + (-1, -1, 1, 1)).contains(r) for r in detected)
                and ordinary(a) == ordinary(b)):
            detected = [a | b]
    matched = {}
    extra = []
    used = set()
    for caption in captions:
        group = _caption_group(boxes, fitz.Rect(caption["bbox"]))
        if not group:
            # A sentence mentioning the same figure elsewhere on the page
            # must never take its caption's place.
            continue
        if (caption["fig_no"] in used or not re.match(
                r"(?i)^fig(?:ure)?\.?\s*\d+[a-z]?\s*[.|:–—-]\s*\S.{10,}", caption["caption"])
                or not (pairs := _match(group, detected))):
            return []
        used.add(caption["fig_no"])
        for index, panel in pairs:
            clip = panel.clip
            for r, _ in _lines(page, data):
                if not panel.frame.intersects(r) or clip.contains(r):
                    continue
                if _behind_top_edge(page, panel.frame, r):
                    clip = fitz.Rect(clip.x0, panel.frame.y0, clip.x1, clip.y1)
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
    return [matched[i] for i in range(len(detected))] + extra
