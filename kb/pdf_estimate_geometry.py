"""Locate a transcribed two-column estimate without matching isolated numbers."""
from __future__ import annotations

from collections import Counter
import math

from kb.pdf_page_access import get_pdf_text


def _boxes(frame, raw: dict, pair: tuple) -> list[dict[str, float]]:
    # Use two disjoint bands. Include both signs, both offsets and any
    # trailing unit, but reject even one unrelated character centre.
    expected = Counter()
    rects = []
    for cell in pair:
        if not cell or any(not g.bounds for g in cell):
            return []
        bounds = [g.bounds for g in cell]
        expected.update(bounds)
        left = min(b[0] for b in bounds)
        right = max(b[2] for b in bounds)
        top = min(b[1] for b in bounds)
        bottom = max(b[3] for b in bounds)
        if (not all(map(math.isfinite, (left, right, top, bottom))) or not 0 <= left < right <= frame.width
                or not 0 <= top < bottom <= frame.height or (rects and rects[-1][2] >= left)):
            return []
        rects.append((left, top, right, bottom))

    for block in raw.get("blocks", ()):
        for line in block.get("lines", ()):
            for span in line["spans"]:
                for char in span["chars"]:
                    if not char["c"].strip():
                        continue
                    bb = char["bbox"]
                    x, y = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2
                    if any(l <= x <= r and t <= y <= b for l, t, r, b in rects):
                        if not expected[bb]:
                            return []
                        expected[bb] -= 1
    if any(expected.values()):
        return []
    return [{"x": x / frame.width, "y": y / frame.height, "w": (r-x) / frame.width,
             "h": (b-y) / frame.height} for x, y, r, b in rects]


def estimate_geometry(page, quote: str) -> tuple[str, list[dict[str, float]]] | None:
    """Only intercept a literal row in a positively identified estimate frame."""
    if (quote.count("|") != 3 or "\n" in quote
            or ("%" not in quote and not ("^{+" in quote and "}_{" in quote))):
        return None
    import fitz

    from .converter.estimate_tables import estimate_frames, estimate_rows

    try:
        data = get_pdf_text(page, "dict", flags=fitz.TEXTFLAGS_TEXT)
        frames = estimate_frames(page, data)
    except (AttributeError, KeyError, IndexError, RuntimeError, TypeError, ValueError, OverflowError):
        return None
    if not frames:
        return None
    raw = get_pdf_text(page, "rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
    # Markdown normalization may insert a space before a standalone
    # subscript. No other spaces, operators, digits or units are folded.
    cells = [s.strip().replace(" ${}_{", "${}_{") for s in quote[1:-1].split("|")]
    targets = []
    for area in frames:
        positions = []
        try:
            rows = estimate_rows(page, area, raw, positions=positions)
        except (AttributeError, KeyError, IndexError, RuntimeError, TypeError, ValueError, OverflowError):
            return "none", []
        if not rows or len(rows) != len(positions) + 1:
            return "none", []
        targets.extend(pair for pair, row in zip(positions, rows[1:]) if row == cells)
    if len(targets) > 1:
        return "ambiguous", []
    if not targets:
        return "none", []
    boxes = _boxes(page.rect, raw, targets[0])
    return ("passage" if boxes else "none"), boxes
