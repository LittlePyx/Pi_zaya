"""Keep isolated numbered ratios as source images when TeX delimiters lost their meaning."""
from __future__ import annotations

import re

from .pdf_delimiters import _named_glyphs


_CONDITION = re.compile(r"^\(\d{1,3}\s*%,[^()]{1,100}\)[.;,]?\s*\(([1-9]\d{0,3}[a-z]?)\)$")
_VALUE = re.compile(r"=\s*[−+-]?\s*\d+(?:\.\d+)?\s*±\s*\d+(?:\.\d+)?")


def fraction_labels(blocks):
    if not any("!" in (text := getattr(b, "text", "") or "") and len(text) < 48 for b in blocks):
        return []
    return [(b, m[1]) for b in blocks if not getattr(b, "verified_estimate", False)
            and "%" in (value := getattr(b, "text", "") or "") and (m := _CONDITION.fullmatch(value.strip()))]


def _region(page, blocks, rows, label, tag, delimiters, bars):
    import fitz

    # Walk left from the condition. All parts must be isolated on the
    # same horizontal band, and contiguous even when PDF reading order varies.
    anchor = fitz.Rect(label.bbox)
    h = anchor.height
    if not 14 <= h <= 36:
        return None
    mid = (anchor.y0 + anchor.y1) / 2
    parts = [(i, fitz.Rect(b.bbox)) for i, b in enumerate(blocks)
             if b.bbox[2] <= anchor.x0 and mid - .7*h < (b.bbox[1] + b.bbox[3]) / 2 < mid + .7*h]
    area = fitz.Rect(anchor)
    selected = []
    for i, rect in sorted(parts, key=lambda p: -p[1].x1):
        if rect.x1 < area.x0 - .75*h:
            break
        area |= rect
        selected.append(i)
    if (not 4 <= len(selected) <= 14 or area.height > 1.8*h
            or not .25*page.rect.width < area.width < .7*page.rect.width):
        return None

    clip = area + (-3, -3, 3, 4)
    if not page.rect.contains(clip):
        return None
    indices = []
    for i, b in enumerate(blocks):
        if not clip.intersects(fitz.Rect(b.bbox)):
            continue
        if (not (i in selected or b is label) or b.heading_level or b.is_caption
                or b.is_table or b.is_code or b.insert_image or b.verified_estimate):
            return None
        if b is not label and (len(b.text) > 64 or re.search(r"[A-Za-z]{5,}", b.text)):
            return None
        rect = fitz.Rect(b.bbox)
        for previous in indices:
            other = fitz.Rect(blocks[previous].bbox)
            overlap = rect & other
            if overlap.width * overlap.height > .15 * min(rect.width * rect.height, other.width * other.height):
                return None
        indices.append(i)
    if len(indices) != len(selected) + 1:
        return None

    # Each pair of actual delimiter glyphs must enclose a drawn fraction
    # rule, a numerator and a denominator. The right hand side is numeric.
    bounds = area + (-.5, -.5, .5, .5)
    parens = sorted((x, y, name) for (_, x, y), name in delimiters
                    if (x, y) in bounds and x < anchor.x0)
    if len(parens) not in {2, 4, 6}:
        return None
    ratio_bars = [(x, right, y) for x, right, y in bars if (x, y) in area]
    if len(ratio_bars) != len(parens) // 2:
        return None
    visible, values, condition = [], [], []
    for row in rows:
        box = fitz.Rect(row["bbox"])
        if not clip.intersects(box):
            continue
        if tuple(row["dir"]) != (1, 0) or not bounds.contains(box):
            return None
        line = "".join(s["text"] for s in row["spans"]).strip()
        if box.x0 >= anchor.x0 - .5:
            condition.append(line)
        elif box.x0 > parens[-1][0] + 1:
            values.append(line)
        elif any(re.search(r"[A-Za-z]{5,}", s["text"]) for s in row["spans"]):
            return None
        else:
            visible.extend(s for s in row["spans"] if s["text"].strip())
    if (not _VALUE.fullmatch(" ".join(values))
            or not (match := _CONDITION.fullmatch(" ".join(condition))) or match[1] != tag):
        return None
    for (a, y, left), (b, z, right) in zip(parens[::2], parens[1::2]):
        if left != "parenleftBigg" or right != "parenrightBigg" or abs(y - z) > .2:
            return None
        rules = [(x, end, v) for x, end, v in ratio_bars
                 if a < x < end < b and abs(v - mid) < h * .15 and y < v]
        if len(rules) != 1:
            return None
        x, end, v = rules[0]
        inside = [s["origin"][1] for s in visible if x-.5 <= s["bbox"][0] and s["bbox"][2] <= end+.5]
        if not inside or not min(inside) < v < max(inside):
            return None
    return tuple(indices), tuple(clip), tag


def fraction_regions(page, blocks, rows, labels):
    if not labels:
        return
    delimiters = [(point, name) for _, point, name in _named_glyphs(page, {"!", " "})
                  if name in {"parenleftBigg", "parenrightBigg"}]
    if not delimiters:
        return
    bars = []
    for path in page.get_drawings():
        if path["type"] != "s" or not 0 < path["width"] <= 1.5:
            continue
        for item in path["items"]:
            if item[0] == "l" and abs(item[1].y - item[2].y) < .1:
                x, right = sorted((item[1].x, item[2].x))
                if 4 <= right - x <= 120:
                    bars.append((x, right, item[1].y))
    regions = [proof for label, tag in labels
               if (proof := _region(page, blocks, rows, label, tag, delimiters, bars))]
    for indices, clip, tag in regions:
        if sum(bool(set(indices).intersection(other)) or label == tag for other, _, label in regions) == 1:
            yield indices, clip, tag
