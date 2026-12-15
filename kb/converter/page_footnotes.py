"""Keep a ruled footnote crossing the gutter out of both body columns."""
from __future__ import annotations

import re

from .models import TextBlock


def _raised_number(line: dict) -> str:
    spans = line.get("spans") or []
    if len(spans) < 2:
        return ""
    marker, body = spans[:2]
    number = str(marker.get("text", ""))
    size = body.get("size") or 0
    if (re.fullmatch(r"[1-9]\d{0,2}", number) and size > 0
            and marker.get("origin") and body.get("origin")
            and 0.48 <= (marker.get("size") or 0) / size <= 0.86
            and 0.16 <= (body["origin"][1] - marker["origin"][1]) / size <= 0.7):
        return number
    return ""


def _ruled_pair(page, left: TextBlock, right: TextBlock) -> bool:
    try:
        rules = [d["rect"] for d in page.get_drawings() if d.get("rect") is not None]
    except (AttributeError, RuntimeError, ValueError):
        return False
    for block in (left, right):
        x, y, x1, _ = block.bbox
        if not any(abs(r.x0 - x) <= 2 and 1 <= y - r.y1 <= 8
                   and r.height < 1 and 0.25 <= r.width / (x1 - x) <= 0.6 for r in rules):
            return False
    return True


def order_page_notes(page, blocks: list[TextBlock], raw: list, page_number: int) -> list[TextBlock]:
    width, height = page.rect.width, page.rect.height
    # Sorting by column can put the outside folio between two halves of
    # the same paragraph. Keep its text at the very end of the page.
    footer = [b for b in blocks if b.text == str(page_number) and b.bbox[1] >= height * 0.92
              and not (b.is_math or b.is_table or b.is_caption or b.is_code)
              and b.bbox[2] - b.bbox[0] < width * 0.05 and b.bbox[0] < width * 0.15
              and all(c is b or c.bbox[3] < b.bbox[1] - 5 for c in blocks)]
    if footer:
        blocks = [b for b in blocks if b is not footer[0]] + footer

    candidates = [b for b in blocks if b.bbox[1] >= height * 0.74 and not (b.is_table or b.is_code or b.is_caption)
                  and b.bbox[2] - b.bbox[0] >= width * 0.30]
    for left in candidates:
        if (left.bbox[2] > width * 0.51 or left.is_math or left.max_font_size <= 0
                or not re.match(r"^[1-9]\d{0,2} [A-Z]", left.text)
                or not left.text[-1:].islower()):
            continue
        marker = left.text.split(" ", 1)[0]
        if not any(b.get("lines") and b.get("bbox") and abs(b["bbox"][1] - left.bbox[1]) < 1
                   and abs(b["bbox"][0] - left.bbox[0]) < 1 and _raised_number(b["lines"][0]) == marker
                   for b in raw):
            continue
        for right in candidates:
            if (right.bbox[0] < width * 0.49 or right.is_math or not re.match(r"^[a-z]{2,}", right.text)
                    or not any(b.get("bbox") and abs(b["bbox"][0] - right.bbox[0]) < 1
                               and abs(b["bbox"][1] - right.bbox[1]) < 1
                               and abs(b["bbox"][3] - left.bbox[3]) <= 4 for b in raw)
                    or abs(right.max_font_size - left.max_font_size) > 0.2
                    or not _ruled_pair(page, left, right)):
                continue
            # Move only the callout's paragraph. Mathematical blocks in the
            # continuation keep their individual coordinates and styling.
            result = [b for b in blocks if b is not left]
            # A bare number is promoted to a heading in post-processing,
            # and bracketed digits denote a bibliography citation.
            note = left.model_copy(update={"text": f"**{marker}**" + left.text[len(marker):], "heading_level": None})
            result.insert(result.index(right), note)
            return result
    return blocks
