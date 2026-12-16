"""Locate damaged multi-level math using an isolated printed tag and blank scan lines."""
from __future__ import annotations

from functools import lru_cache
import re

from kb.pdf_page_access import PAGE_GEOMETRY_LOCK


_TAG = re.compile(r"\(([1-9]\d{0,2}[a-z]?)\)")
_MATH = re.compile(r"(?:CM(?:MI|SY|EX|BX|MIB)\d{1,2}|rtxmi|tx(?:exs?|sys?|miaX)|\w+MathMI)$")


def _value(line):
    return "".join(s.get("text", "") for s in line.get("spans", ())).strip()


def _math(span):
    return _MATH.fullmatch(re.sub(r"^[A-Z]{6}\+", "", span.get("font", "")))


def _breaks(lines):
    # A common TeX layout packs consecutive numbered rows into one block.
    # Keep an initial word on the next row (e.g. 'each') off the preceding tag.
    tags = [i for i, line in enumerate(lines) if _TAG.fullmatch(_value(line))]
    if (len(tags) > 1 and tags[-1] == len(lines) - 1
            and all(_value(lines[i])[1:-1].isdecimal() for i in tags)
            and all(int(_value(lines[a])[1:-1]) + 1 == int(_value(lines[b])[1:-1])
                    for a, b in zip(tags, tags[1:]))):
        markers = [lines[i]["bbox"] for i in tags]
        if (all(abs(b[2] - a[2]) < 1 and b[1] > a[3] for a, b in zip(markers, markers[1:]))
                and all(any(_math(s) for r in lines[a+1:b] for s in r["spans"])
                        for a, b in zip([-1, *tags], tags))):
            return [i+1 for i in tags[:-1]]
    # The left operand sometimes trails the end of the preceding paragraph.
    for i in range(max(1, len(lines)-5), len(lines)):
        if not _value(lines[i-1]).endswith(":"):
            continue
        left = lines[i-1]["bbox"]
        tail = lines[i:]
        if (min(r["bbox"][0] for r in tail) > left[2] + 8
                and min(r["bbox"][1] for r in tail) >= left[3] - 1
                and all(len(_value(r)) <= 16 for r in tail)
                and sum(bool(_math(s)) for r in tail for s in r["spans"]) >= 3):
            return [i]
    return []


def separate_displays(blocks, exclude):
    """Separate complete neighboring lines without mutating shared PDF data."""
    import fitz

    if not any(_TAG.fullmatch(_value(r)) for b in blocks for r in b.get("lines", ())):
        return blocks
    out = []
    for block in blocks:
        lines = block.get("lines", ())
        try:
            cuts = _breaks(lines) if 2 <= len(lines) <= 48 else []
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, ArithmeticError):
            cuts = []
        if not cuts or any(exclude(line) for line in lines):
            out.append(block)
            continue
        for a, b in zip([0, *cuts], [*cuts, len(lines)]):
            rect = fitz.Rect()
            for row in lines[a:b]:
                rect |= fitz.Rect(row["bbox"])
            out.append(dict(block, bbox=tuple(rect), lines=lines[a:b]))
    return out


def _middle(line):
    return (line["bbox"][1] + line["bbox"][3]) / 2


def _underbraces(rows, mid, size):
    """Find printed explanation labels under TeX braces, not a following paragraph."""
    braces = [r for r in rows if mid < _middle(r) < mid + 3.2*size
              and _value(r).replace(" ", "") == "|{z}"]
    notes = []
    for brace in braces:
        if not all(re.fullmatch(r"txexa?s?", s["font"]) for s in brace["spans"]):
            return None
        x, _, right, _ = brace["bbox"]
        matches = [r for r in rows if .5*size < _middle(r) - _middle(brace) < 1.5*size
                   and abs(sum(r["bbox"][::2]) - x - right) < size
                   and re.fullmatch(r"[A-Za-z-]+(?: [A-Za-z-]+){0,3}", _value(r))
                   and all(.55*size < s["size"] < .85*size for s in r["spans"])]
        if len(matches) != 1:
            return None
        notes.append(matches[0])
    if len(set(map(id, notes))) != len(braces):
        return None
    return notes


def _limits(rows, mid, size):
    """A blank strip can separate a large operator from its upper/lower limit."""
    operators = [s["bbox"] for r in rows if abs(_middle(r)-mid) < 1.2*size for s in r["spans"]
                 if re.fullmatch(r"(?:CMEX\d+|txexs?)", s["font"])
                 and re.fullmatch("[XYPZ]", s["text"].strip())]
    return [r for r in rows if abs(_middle(r)-mid) < 1.95*size
            and all(s["size"] < .85*size for s in r["spans"])
            and any(x - .3*size < sum(r["bbox"][::2])/2 < right + .3*size
                    for x, _, right, _ in operators)]


def _band(page, start, box, size, keep):
    """Locate whitespace outside *all* expected ink including detached indices."""
    import fitz

    mid = (box.y0 + box.y1) / 2
    top = min([mid, *(_middle(r) for r in keep)])
    bottom = max([mid, *(_middle(r) for r in keep)])
    zone = fitz.Rect(start, top-3*size, box.x1+3, bottom+3*size)
    if not page.rect.contains(zone) or not 4*size <= zone.width <= 1500:
        return
    with PAGE_GEOMETRY_LOCK:
        pix = page.get_pixmap(clip=zone, dpi=240, colorspace=fitz.csGRAY, annots=False)
    raw, w = pix.samples, pix.stride
    # A tag in an invisible text layer alone is not a printed number.
    x, right = int(box.x0/.3)-pix.x, int(box.x1/.3)-pix.x
    y, end = int(box.y0/.3)-pix.y, int(box.y1/.3)-pix.y
    if x < 0 or not any(min(raw[i+x:i+right]) < 110 for i in range(y*w, end*w, w)):
        return
    scan = bytes(min(raw[i:i+w]) >= 220 for i in range(0, len(raw), w))
    gaps = [(pix.y + (m.start() + m.end()) / 2) * .3 for m in re.finditer(rb"\x01+", scan)
            if (m.end() - m.start()) * .3 >= max(1.8, .19*size)]
    above = [y for y in gaps if y < top]
    below = [y for y in gaps if y > bottom]
    if above and below and size <= below[0] - above[-1] <= 7*size:
        return above[-1], below[0]


def _drawn_fraction(drawings, spans, size):
    """A separate denominator can look like a one-letter paragraph."""
    if not any(s["text"].strip() == "=" and re.fullmatch(r"rtxr|CMR\d+", s["font"]) for s in spans):
        return False
    # Use actual strokes. A minus glyph near a subscript is not a rule.
    top = min(s["origin"][1] for s in spans)
    bottom = max(s["origin"][1] for s in spans)
    if bottom-top < size:
        return False
    for path in drawings():
        if path["type"] != "s" or not 0 < path["width"] < 1.5:
            continue
        for item in path["items"]:
            if item[0] != "l" or abs(item[1].y-item[2].y) > .1:
                continue
            a, b = sorted([item[1].x, item[2].x])
            y = item[1].y
            if not top < y < bottom or not .5*size < b-a < 12*size:
                continue
            runs = [s["origin"][1] for s in spans if a-.5 <= s["bbox"][0] and s["bbox"][2] <= b+.5]
            if runs and min(runs) < y-.2*size and max(runs) > y+.5*size:
                return True
    return False


def _fragile(drawings, rows, size):
    spans = [s for r in rows for s in r["spans"] if s["text"].strip()]
    text = " ".join(word for r in rows for word in _value(r).split())
    if (not re.search("[≡=∼]", text) or len(text) > 300 or re.search(r"[±%]", text)):
        return False
    if sum(bool(_math(s)) for s in spans) >= 3:
        # Broken braces, lost delimiter pairs, or multiple levels of indices.
        if ("\uf8ee" in text and "\uf8fb" in text or "\0" in text and "\1" in text
                or text.count("∂") >= 2 and re.search(r"\blim\b", text)):
            return True
        small = [s for s in spans if s["size"] < .8*size]
        if len(small) >= 3 and max(s["size"] for s in small) > 1.22 * min(s["size"] for s in small):
            return True
        ys = [s["origin"][1] for s in small]
        if len(ys) >= 4 and max(ys) - min(ys) > .6*size:
            return True
    return _drawn_fraction(drawings, spans, size)


def _prose(line):
    text = _value(line)
    return (len(re.findall(r"[A-Za-z]{3,}", text)) >= 3
            or bool(re.search(r"\b(?:[a-zA-Z]{2,}|[Aa]) [a-z]{2,} [a-z]{2,}\b", text)))


def _protected(block):
    return (block.is_caption or block.is_code or block.is_table or block.verified_estimate
            or block.insert_image or block.text.startswith("!["))


def _members(blocks, clip, area, tag, size, rows):
    import fitz

    members = []
    bounds = area + (-.25, -.25, .25, .25)
    covered = fitz.Rect()
    for i, block in enumerate(blocks):
        b = fitz.Rect(block.bbox)
        if not clip.intersects(b):
            continue
        if _protected(block):
            return
        if not clip.y0 < (b.y0 + b.y1)/2 < clip.y1:
            # A text block can have a tall box when the typeface has
            # extended ascenders. It mustn't cross the entire display.
            if b.y1 > clip.y1 + size and b.y0 < clip.y0 - size:
                return
            continue
        if not bounds.contains(b):
            return
        if block.heading_level and not any(
                fitz.Rect(r["bbox"]) == b and any(
                    re.fullmatch(r"txexs?", s["font"]) and s["text"].strip() in {"X", "Y", "Z"}
                    for s in r["spans"]) for r in rows):
            return
        members.append(i)
        covered |= b
    if (len(members) >= 2 and any(blocks[i].is_math for i in members)
            and (covered + (-.25, -.25, .25, .25)).contains(area)
            and sum(blocks[i].text.count(f"({tag})") for i in members) == 1):
        return tuple(members), tuple(clip), tag


def _region(page, blocks, rows, label, tag, columns, drawings):
    import fitz

    box = fitz.Rect(label["bbox"])
    size = label["spans"][0]["size"]
    mid = _middle(label)
    width = page.rect.width
    if (any(s.get("alpha", 255) == 0 for s in label["spans"])
            or not 6 <= size <= 18 or not .75*size < box.height < 1.6*size
            or not (.74 <= box.x1/width <= .96 or columns and .41 <= box.x1/width <= .515)):
        return
    left = .51*width if columns and box.x1 > .74*width else 0
    column = [r for r in rows if r["bbox"][2] > left and r["bbox"][0] < box.x1+3
              and abs(_middle(r) - mid) <= 7*size and _value(r)]
    near = [r for r in column if r is not label and r["bbox"][0] >= left
            and abs(_middle(r)-mid) < size*1.16 and not _prose(r)]
    if not any(re.search("[≡=∼]", _value(r)) for r in near):
        return
    start = min(r["bbox"][0] for r in near) - 3
    notes = _underbraces(column, mid, size)
    if notes is None:
        return
    keep = _limits(column, mid, size) + notes
    interval = _band(page, start, box, size, keep)
    if not interval:
        return
    top, bottom = interval
    parts = [r for r in column if top < _middle(r) < bottom
             and not (r["bbox"][2] < start and r["bbox"][3] < mid - .7*size and _value(r).endswith(":"))]
    if (any(tuple(r["dir"]) != (1, 0) for r in parts)
            or any(_TAG.fullmatch(_value(r)) for r in parts if r is not label)):
        return
    body = [r for r in parts if r is not label]
    if not body or any(_prose(r) and r not in notes for r in body) or not _fragile(drawings, body, size):
        return
    area = fitz.Rect(box)
    for r in body:
        b = fitz.Rect(r["bbox"])
        if (b.x0 < start or b.x1 > box.x0 - size or b.y0 < top - size or b.y1 > bottom + size):
            return
        area |= b
    clip = fitz.Rect(area.x0 - 3, top, box.x1+3, bottom)
    if page.rect.contains(clip):
        return _members(blocks, clip, area, tag, size, body)


def numbered_regions(page, blocks, rows):
    labels = [(r, m[1]) for r in rows if (m := _TAG.fullmatch(_value(r)))]
    if not labels or len(labels) > 32:
        return
    width = page.rect.width
    columns = (sum(.39*width < r["bbox"][2] < .515*width and r["bbox"][0] < .18*width for r in rows) >= 3
               and sum(.51*width < r["bbox"][0] < .59*width and r["bbox"][2] > .82*width for r in rows) >= 3)

    @lru_cache(maxsize=1)
    def drawings():
        return page.get_drawings()

    for label, tag in labels:
        if sum(value == tag for _, value in labels) != 1:
            continue
        try:
            proof = _region(page, blocks, rows, label, tag, columns, drawings)
        except (AttributeError, KeyError, IndexError, TypeError, RuntimeError, ValueError, ArithmeticError):
            continue
        if proof:
            yield proof
