"""Identify aligned limits tied by a printed brace to a condition and a tag.

Require the complete brace in an extensible math font. Bounding boxes alone
do not establish that adjacent numbers belong to one expression.
"""
from __future__ import annotations

import re

_BRACE = re.compile(r"\uf8fc(\uf8f4{1,16})\uf8fd\1\uf8fe")
_NUMBER = re.compile(r"\(([1-9]\d{0,2}[a-z]?)\)")


def _script_label(box, rows, left):
    """A detached variable with both scripts can resemble a short heading."""
    import fitz

    spans = [s for line in rows if box.contains(fitz.Rect(line["bbox"]))
             for s in line["spans"] if s["text"].strip()]
    if len(spans) != 3 or not all(re.fullmatch("[a-zA-Z]{1,4}", s["text"]) for s in spans):
        return False
    base, *indices = sorted(spans, key=lambda s: -s["size"])
    x, y = base["origin"]
    size = base["size"]
    if (len(base["text"]) != 1 or not 5 <= size <= 20
            or not all(.55 <= s["size"] / size < .82 for s in indices)
            or abs(indices[0]["origin"][0] - indices[1]["origin"][0]) > size * .15
            or not all(x < s["origin"][0] <= x + size for s in indices)
            or not min(s["origin"][1] for s in indices) < y < max(s["origin"][1] for s in indices)):
        return False
    return any(0 <= r.x0 - box.x1 < .8 * size and r.y0 < y < r.y1 and t.lstrip().startswith("=")
               for r, t in left)


def _case_braces(page, rows):
    """A short TeX brace can be a single glyph whose text layer says '('.

    The extraction bbox describes one em, even though the glyph spans two
    rows. Use the font program to verify the opening brace, and both rows
    and the detached tag below to prove the extent of the display.
    """
    import fitz
    from .pdf_delimiters import _key, _named_glyphs

    spans = [s for row in rows for s in row["spans"]
             if len(s["text"]) == 1 and s["text"].strip()
             and re.fullmatch(r"CMEX\d{1,2}|txexs?", s.get("font", ""))]
    by_point = {_key(s["font"], s["origin"]): s for s in spans}
    if not by_point or len(by_point) != len(spans):
        return
    for code, key, name in _named_glyphs(page, {s["text"] for s in spans}):
        if name != "braceleftBigg" or key not in by_point:
            continue
        span = by_point[key]
        x, y = span["origin"]
        size = span["size"]
        if span["text"] == code and 6 <= size <= 18:
            yield fitz.Rect(x, y - .2 * size, span["bbox"][2], y + 2.35 * size)


def _two_cases(left, right, boxes, brace):
    if len(right) != 2 or not 3 <= len(left) <= 9:
        return False
    a, b = sorted(boxes, key=lambda box: box.y0)
    if (abs(a.x0 - b.x0) > 1 or not 0 < a.x0 - brace.x1 < 8
            or not a.y0 < b.y0 or a.y1 > b.y0 + 1 or b.y1 - a.y0 < .62 * brace.height):
        return False
    return (sum("=" in line for line in left) == 1 and "×" in left
            and all(re.fullmatch(r"\d{1,3}\s*/\s*\d{1,3}\s+[a-zA-Z]{2,24}\s*[,.;]?", line)
                    for line in right))


def _region(page, blocks, rows, brace, *, cases=False):
    import fitz

    candidates = []
    for i, block in enumerate(blocks):
        b = fitz.Rect(block.bbox)
        if not (brace.y0 - 1 < (b.y0 + b.y1) / 2 < brace.y1 + 1):
            continue
        if b.x0 < brace.x0 - .36 * page.rect.width or b.x1 > brace.x1 + .36 * page.rect.width:
            continue
        if not (brace.y0 - 6 <= b.y0 and b.y1 <= brace.y1 + 6):
            continue
        candidates.append((i, b))
    # Keep a neighbouring column out even when its line ends inside
    # the search area. Only the numbered tag may be detached to the right.
    edge = brace.x0
    for _, box in sorted(candidates, key=lambda item: -item[1].x1):
        if box.x0 < edge and edge - box.x1 <= 10:
            edge = box.x0
    candidates = [(i, b) for i, b in candidates if b.x0 >= edge]
    if not 3 <= len(candidates) <= 10:
        return None
    # Never replace prose, a figure, a table or a section.
    left = [(b, blocks[i].text) for i, b in candidates if b.x1 <= brace.x0]
    for i, b in candidates:
        item = blocks[i]
        if (item.is_table or item.is_caption or item.is_code or item.insert_image
                or (item.heading_level and not _script_label(b, rows, left)) or len(item.text) > 240):
            return None
    area = fitz.Rect()
    for _, b in candidates:
        area |= b
    if (not area.contains(brace) or not .28 * page.rect.width < area.width < .75 * page.rect.width
            or min(brace.x0 - area.x0, area.x1 - brace.x1) < 45):
        return None
    indices = tuple(i for i, _ in candidates)
    # A space before the numerator can reach the previous line. For the
    # compact two-case display require clear margins within the top edge.
    clip = area + (-4, 0 if cases else -3, 4, 3)
    if not page.rect.contains(clip):
        return None
    for i, other in enumerate(blocks):
        box = fitz.Rect(other.bbox)
        if i in indices or not clip.intersects(box):
            continue
        # A space in the preceding line can inherit the tall bbox of a
        # delimiter. Only non-ink below that line is admissible (see rows).
        if (other.is_table or other.is_caption or other.insert_image or other.is_code
                or box.y1 > area.y0 + 2 or box.y0 > clip.y0 - 8):
            return None
    containing = area + (-.4, -.4, .4, .4)
    tags = []
    left = []
    right = []
    right_boxes = []
    case_glyphs = 0
    for row in rows:
        box = fitz.Rect(row["bbox"])
        if not clip.intersects(box):
            continue
        if box.y0 < clip.y0 and all(not s["text"].strip() or s["bbox"][3] <= clip.y0
                                    for s in row["spans"]):
            continue
        if not containing.contains(box) or tuple(row["dir"]) != (1, 0):
            return None
        text = "".join(s["text"] for s in row["spans"]).strip()
        if not text:
            continue
        if m := _NUMBER.fullmatch(text):
            if box.x1 < area.x1 - 4 or box.x0 < brace.x1 + 36:
                return None
            tags.append(m[1])
        elif box.x1 <= brace.x0 + 1:
            left.append(text)
        elif box.x0 >= brace.x1 - 1:
            right.append(text)
            right_boxes.append(box)
        elif cases and brace.contains(box) and len(text) == 1:
            case_glyphs += 1
        elif m := _BRACE.match(text):
            if extra := text[m.end():].strip():
                right.append(extra)
        else:
            return None
    if cases:
        if case_glyphs == len(tags) == 1 and _two_cases(left, right, right_boxes, brace):
            return indices, tuple(clip), tags[0]
        return None
    if (len(tags) != 1 or len(left) < 2 or not right or len(right) > 5
            or not re.search(r"\b\d{1,3}\s*%", " ".join(right))
            or any(len(re.findall(r"[A-Za-z]{3,}", t)) > 4 for t in left + right)
            or sum(bool(re.search(r"[=<>≤≥±]", t)) for t in left) < 2
            or sum(bool(re.search(r"\d", t)) for t in left) < 2):
        return None
    return indices, tuple(clip), tags[0]


def grouped_limits(page, blocks, rows, *, cases=False):
    import fitz

    regions = []
    for row in rows:
        for span in row["spans"]:
            if not _BRACE.fullmatch(span.get("text", "")):
                continue
            if not re.fullmatch(r"(?:[A-Z]{6}\+)?(?:CMEX\d{1,2}|txexs?)", span.get("font", "")):
                continue
            brace = fitz.Rect(span["bbox"])
            if not (2 < brace.width < 20 and 20 <= brace.height <= 100 and brace.height > 3 * brace.width):
                continue
            if result := _region(page, blocks, rows, brace):
                regions.append(result)
    if cases:
        for brace in _case_braces(page, rows):
            if result := _region(page, blocks, rows, brace, cases=True):
                regions.append(result)
    for indices, clip, tag in regions:
        if sum(bool(set(indices).intersection(other)) or label == tag for other, _, label in regions) == 1:
            yield indices, clip, tag
