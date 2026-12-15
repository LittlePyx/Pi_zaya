"""Recognize isolated, repeated corner page numbers in the physical PDF."""

from __future__ import annotations

from collections import Counter

from kb.pdf_page_access import get_pdf_text


Corner = tuple[int, int, str, int, int, str, float]


def corner_number(blocks: list[dict], width: float, height: float, number: int) -> tuple[int, Corner] | None:
    """Return a block index, never a document-wide string to remove."""
    if not 1 <= number <= 9999 or min(width, height) <= 0:
        return None
    lower = [(i, b) for i, b in enumerate(blocks) if b.get("lines") and b.get("bbox") and b["bbox"][3] > height * .9]
    if not lower:
        return None
    i, block = max(lower, key=lambda pair: pair[1]["bbox"][3])
    x0, y0, x1, y1 = block["bbox"]
    if not (height * .92 < y0 < y1 <= height and 0 < x1 - x0 <= width * .065):
        return None
    if len(block["lines"]) != 1 or any(b["bbox"][3] + (y1 - y0) * .5 > y0 for j, b in lower if i != j):
        return None
    line = block["lines"][0]
    spans = line.get("spans") or []
    if (len(spans) != 1 or (line.get("dir") or (1, 0))[0] < .99
            or spans[0].get("text", "").strip() != str(number)):
        return None
    if 0 <= x0 and x1 < width * .18:
        side, edge = "left", x0
    elif width * .82 < x0 and x1 <= width:
        side, edge = "right", x1
    else:
        return None
    font, size = spans[0].get("font"), spans[0].get("size")
    if not font or not size:
        return None
    return i, (round(width), round(height), side, round(edge), round(y1), font, round(size, 1))


def document_corner_numbers(doc) -> frozenset[Corner]:
    """Require multiple physical page numbers in the same typesetting and position."""
    import fitz

    total = len(doc)
    if total < 3:
        return frozenset()
    sample = sorted(set(range(min(6, total))) | set(range(max(total - 6, 0), total)))
    counts = Counter()
    for i in sample:
        try:
            page = doc[i]
            if page.rotation:
                continue
            raw = get_pdf_text(page, "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
            match = corner_number(raw["blocks"], page.rect.width, page.rect.height, i + 1)
            if match:
                counts[match[1]] += 1
        except (AttributeError, KeyError, TypeError, ValueError, IndexError, RuntimeError):
            continue
    return frozenset(style for style, count in counts.items() if count >= 3 and count * 3 >= len(sample))


def drop_corner_number(blocks: list, styles: frozenset[Corner], raw: list[dict],
                       width: float, height: float, number: int) -> list:
    match = corner_number(raw, width, height, number)
    if not match or match[1] not in styles:
        return blocks
    box = tuple(raw[match[0]]["bbox"])
    return [b for b in blocks if (b.text or "").strip() != str(number) or tuple(b.bbox) != box
            or b.is_math or b.is_table or b.is_code or b.is_caption]
