"""Check actual rendered boxes against the fixed fixture's PDF text layer."""
from __future__ import annotations

import unicodedata
from pathlib import Path


def _letters(value: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", value).casefold() if ch.isalnum())


def check_centers(pdf: Path, number: int, quote: str, boxes: list[list[float]]) -> dict[str, int]:
    """Independent of passage selection. Count omissions and spillover on unique test quotes."""
    import fitz

    letters, centers = [], []
    with fitz.open(pdf) as document:
        page = document[number - 1]
        width, height = page.rect.width, page.rect.height
        rotation = page.rotation_matrix
        blocks = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)["blocks"]
        for block in blocks:
            for line in block.get("lines", ()):
                for span in line["spans"]:
                    for char in span["chars"]:
                        value = _letters(char["c"])
                        if not value:
                            continue
                        x0, y0, x1, y1 = char["bbox"]
                        pt = fitz.Point((x0 + x1) / 2, (y0 + y1) / 2) * rotation
                        letters.append(value)
                        centers.extend([(pt.x / width, pt.y / height)] * len(value))

    text, target = "".join(letters), _letters(quote)
    start = text.find(target)
    if not target or start < 0 or text.find(target, start + 1) >= 0:
        raise ValueError("This fixture requires a unique alphanumeric passage on its physical page")
    expected = set(range(start, start + len(target)))
    marked = set()
    for left, top, w, h in boxes:
        if not (-0.001 <= left < left + w <= 1.001 and -0.001 <= top < top + h <= 1.001):
            raise ValueError("Rendered highlight is outside the PDF frame")
        marked.update(i for i, (x, y) in enumerate(centers) if left <= x <= left + w and top <= y <= top + h)
    missing, extra = len(expected - marked), len(marked - expected)
    if missing or extra:
        raise ValueError(f"PDF selection missed {missing} and included {extra} other character centers")
    return {"alphanumeric": len(target), "digits": sum(c.isdigit() for c in target)}
