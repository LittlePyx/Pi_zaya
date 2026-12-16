"""Recognize isolated, fragmented display math that needs the printed source.

An overlay from a TeX drawing font is part of the formula. Likewise a
displaced accent in a nested sum cannot be assigned by reading order.
Require both the fragmented layout and the original font runs. If the
paper's own margins cannot separate the display, keep the normal renderer.
"""
from __future__ import annotations

from dataclasses import dataclass
import re

from kb.pdf_page_access import get_pdf_text

from .fraction_regions import fraction_labels, fraction_regions
from .grouped_limits import grouped_limits
from .models import TextBlock
from .numbered_displays import numbered_regions


_TAG = re.compile(r"\(\s*((?:[A-Z]\.)?[1-9]\d{0,3})\s*\)\s*$")
_LARGE = re.compile(r"(?:CMEX\d{1,2}|txexs?)")
_MATH = re.compile(r"(?:CM(?:R|MI|SY|EX|BX|MIB)\d{1,2}|rtxmi|txexs?|txsy)")


@dataclass(frozen=True)
class FormulaRegion:
    start: int
    stop: int
    clip: tuple[float, float, float, float]
    label: str
    members: tuple[int, ...] = ()


def _fragment(block: TextBlock) -> bool:
    if block.is_caption or block.is_table or block.is_code or block.insert_image:
        return False
    text = re.sub(r"\\[A-Za-z]+", "", block.text).strip()
    if not text or len(text) > 170 or block.bbox[3] - block.bbox[1] > 45:
        return False
    words = re.findall(r"[A-Za-z]{3,}", text)
    # An underbrace can carry a short description in a smaller font. Check
    # the type size in the source below, not the block's maximum font size.
    if len(words) > 2 or sum(len(word) > 3 for word in words) >= 2:
        return len(words) <= 6 and block.bbox[3] - block.bbox[1] < 12
    return True


def _groups(blocks: list[TextBlock]):
    start = None
    bottom = top = 0.0
    for i, b in enumerate(blocks):
        ok = _fragment(b)
        if start is not None and (not ok or b.bbox[1] > bottom + 4.8 or b.bbox[3] < top - 1):
            yield start, i
            start = None
        if ok:
            if start is None:
                start = i
                top, bottom = b.bbox[1], b.bbox[3]
            else:
                top, bottom = min(top, b.bbox[1]), max(bottom, b.bbox[3])
    if start is not None:
        yield start, len(blocks)


def _printed(spans: list[dict], tag: str) -> bool:
    def face(s):
        return re.sub(r"^[A-Z]{6}\+", "", s["font"])

    drawing = sum(s["text"].count("\x18") for s in spans if re.fullmatch(r"LINE\d+", face(s)))
    large = sum(len(re.findall("[XPZY]", s["text"])) for s in spans if _LARGE.fullmatch(face(s)))
    hats = sum(s["text"].count("ˆ") for s in spans)
    if not ((drawing >= 3 and tag) or (large and hats >= 2 and (tag or large >= 4))):
        return False
    sizes = [s["size"] for s in spans if _MATH.fullmatch(face(s))]
    if len(sizes) < 6:
        return False
    body = max(sizes)
    # Refuse normal-size words, even if they were classified as formulas.
    for s in spans:
        if _MATH.fullmatch(face(s)):
            if re.search(r"[A-Za-z]{6,}", s["text"]):
                return False
        elif re.search(r"[A-Za-z]{3,}", s["text"]) and s["size"] > .81 * body:
            return False
    return True


def _clip(area, rows: list[dict]):
    import fitz

    bounds = area + (-.35, -.35, .35, .35)
    outer = area + (-4, -3.5, 4, 3.5)
    spans = []
    tags = []
    for row in rows:
        box = fitz.Rect(row["bbox"])
        if not outer.intersects(box):
            continue
        if bounds.contains(box):
            if tuple(row["dir"]) != (1, 0):
                return None
            spans.extend(row["spans"])
            tag = _TAG.search("".join(s["text"] for s in row["spans"]))
            if tag:
                if box.x1 <= area.x0 + .86 * area.width:
                    return None
                tags.append(tag[1])
            continue
        # A line cut in two or superimposed on another block is unsafe.
        if area.intersects(box):
            return None
        if box.y1 <= area.y0:
            outer.y0 = max(outer.y0, (area.y0 + box.y1) / 2)
        elif box.y0 >= area.y1:
            outer.y1 = min(outer.y1, (area.y1 + box.y0) / 2)
        elif box.x1 <= area.x0:
            outer.x0 = max(outer.x0, (area.x0 + box.x1) / 2)
        else:
            outer.x1 = min(outer.x1, (area.x1 + box.x0) / 2)
    if len(tags) > 1 or not _printed(spans, tags[0] if tags else ""):
        return None
    return tuple(outer), tags[0] if tags else ""


def formula_regions(page, blocks: list[TextBlock]) -> dict[int, FormulaRegion]:
    if page is None:
        return {}
    # Some TeX fonts expose a large right bracket as '#' before a product.
    cases = any("#" in (t := getattr(b, "text", "") or "") and "×" in t for b in blocks)
    fractions = fraction_labels(blocks)
    numbers = any(getattr(b, "is_math", False) for b in blocks) and any(
        re.search(r"\([1-9]\d{0,2}[a-z]?\)", getattr(b, "text", "") or "") for b in blocks
    )
    if not (cases or fractions or numbers
            or any(re.search(r"[\x18ˆ\uf8fd]", getattr(b, "text", "") or "") for b in blocks)):
        return {}
    try:
        import fitz

        if page.rotation:
            return {}
        regions = {}
        rows = None
        for start, stop in _groups(blocks):
            group = blocks[start:stop]
            if not 7 <= len(group) <= 64 or sum(bool(b.is_math) for b in group) < 3:
                continue
            text = "".join(b.text for b in group)
            if text.count("\x18") < 3 and text.count("ˆ") < 2:
                continue
            area = fitz.Rect()
            for b in group:
                area |= fitz.Rect(b.bbox)
            if not (20 <= area.height <= 155 and .23 * page.rect.width <= area.width <= .94 * page.rect.width):
                continue
            if rows is None:
                data = get_pdf_text(page, "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
                rows = [row for block in data["blocks"] for row in block.get("lines", ())]
            proof = _clip(area, rows)
            if not proof or not page.rect.contains(fitz.Rect(proof[0])):
                continue
            if any(fitz.Rect(proof[0]).intersects(fitz.Rect(b.bbox)) for i, b in enumerate(blocks)
                   if not start <= i < stop):
                continue
            regions[start] = FormulaRegion(start, stop, *proof)
        if fractions or cases or numbers or any("\uf8fd" in b.text for b in blocks):
            if rows is None:
                data = get_pdf_text(page, "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
                rows = [row for block in data["blocks"] for row in block.get("lines", ())]
            occupied = {i for r in regions.values() for i in range(r.start, r.stop)}
            proofs = [*grouped_limits(page, blocks, rows, cases=cases),
                      *fraction_regions(page, blocks, rows, fractions)]
            if numbers:
                proofs.extend(numbered_regions(page, blocks, rows))
            for members, clip, label in proofs:
                if not occupied.intersection(members):
                    start = members[0]
                    regions[start] = FormulaRegion(start, members[-1] + 1, clip, label, members)
                    occupied.update(members)
        return regions
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, IndexError, OverflowError):
        return {}


def clean_margin(pix) -> bool:
    """Require ink in the crop and a continuous blank rim after rasterization."""
    w, h, n = pix.width, pix.height, pix.n
    if w < 12 or h < 12 or n not in (1, 3):
        return False
    raw = pix.samples
    stride = pix.stride
    if min(raw[:2 * stride]) < 220 or min(raw[-2 * stride:]) < 220:
        return False
    if any(min(raw[y:y+2*n]) < 220 or min(raw[y-2*n:y]) < 220 for y in range(stride, len(raw), stride)):
        return False
    return min(raw) < 110
