"""Map a unique continuous passage to glyphs on one physical PDF page."""
from __future__ import annotations

import re
import unicodedata
from typing import Any

# A soft wrap inside a word may disappear during conversion. Never join
# numbers, separate blocks (two newlines), or a dash inside an equation.
_WRAP = re.compile(r"(?<=[A-Za-z])-\n(?=[a-z])")
_SCIENTIFIC_TOKEN = re.compile(r"[a-zA-Z0-9\u0370-\u03ff²³¹\u2070-\u209f]")
_SIGN = re.compile(r"[+−±-]\s*$")
_MAX_GLYPHS = 100_000
_MAX_BOXES = 256


def _fold(char: str) -> str:
    # Normalize ligatures and compatibility characters like the text importer.
    # In particular, do not turn 10³ into 103, or H₂ into H2.
    if char.isascii() or unicodedata.decomposition(char).startswith(("<super>", "<sub>")):
        return char
    return unicodedata.normalize("NFKC", char)


def _page_text(page: Any) -> tuple[str, list]:
    import fitz

    data = page.get_text("rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
    text, glyphs = [], []
    line_no = 0
    for block in data["blocks"]:
        for line in block.get("lines", ()):
            line_no += 1
            dx, dy = line.get("dir", (1, 0))
            vertical = abs(dy) > abs(dx)
            for span in line["spans"]:
                for char in span["chars"]:
                    value = _fold(char["c"])
                    text.append(value)
                    glyphs.extend([(line_no, vertical, char["bbox"])] * len(value))
                if len(glyphs) > _MAX_GLYPHS:
                    return "", []
            text.append("\n")
            glyphs.append(None)
        text.append("\n")
        glyphs.append(None)
    return "".join(text), glyphs


def _fragment(text: str, start: int, end: int) -> bool:
    """Reject cut words, exponents, signs and decimal parts. Keep CJK substrings."""
    left, right = text[max(0, start - 16):start], text[end:end + 16]
    first, last = text[start], text[end - 1]
    if ((_SCIENTIFIC_TOKEN.fullmatch(first) and _SCIENTIFIC_TOKEN.fullmatch(left[-1:]))
            or (_SCIENTIFIC_TOKEN.fullmatch(last) and _SCIENTIFIC_TOKEN.fullmatch(right[:1]))):
        return True
    if first.isdigit() and (_SIGN.search(left) or left.endswith((".", ",", "^", "_"))):
        return True
    if last.isdigit() and re.match(r"(?:[.,]\d|\s*[%‰°^_])", right):
        return True
    if _SCIENTIFIC_TOKEN.fullmatch(last) and right.startswith(("^", "_")):
        return True
    if first in ".,+−-" and text[start + 1:start + 2].isdigit():
        if left[-1:].isdigit() or re.search(r"\d[eE]$", left):
            return True
    return last in ".," and text[max(0, end - 2):end - 1].isdigit() and right[:1].isdigit()


def _occurrences(text: str, phrase: str):
    """Yield original offsets, including overlapping and line-wrapped matches."""
    pattern = re.compile(r"(?=(" + r"\s+".join(re.escape(w) for w in phrase.split()) + r"))")
    wraps = {m.start() for m in _WRAP.finditer(text)}
    for skip in (set(), wraps | {i + 1 for i in wraps}):
        if skip:
            offsets = [i for i in range(len(text)) if i not in skip]
            candidate = "".join(text[i] for i in offsets)
        else:
            offsets = range(len(text))
            candidate = text
        for match in pattern.finditer(candidate):
            start, end = match.span(1)
            if _fragment(candidate, start, end):
                continue
            yield offsets[start], offsets[end - 1] + 1
        if not wraps:
            break


def _line_boxes(page: Any, glyphs: list, text: str) -> list[dict[str, float]]:
    import fitz

    runs: list[tuple[int, Any]] = []
    for item, char in zip(glyphs, text):
        if not item or char.isspace():
            continue
        line, vertical, bounds = item
        rect = fitz.Rect(bounds)
        if rect.is_empty or rect.is_infinite:
            return []
        # Font ascent and descent can extend into the next line, particularly
        # around inline math. Form the band before merging mixed font sizes.
        thickness = rect.width if vertical else rect.height
        inset = thickness * 0.2
        if vertical:
            rect.x0, rect.x1 = rect.x0 + inset, rect.x1 - inset
        else:
            rect.y0, rect.y1 = rect.y0 + inset, rect.y1 - inset
        # Only merge adjacent glyphs on the same PDF line. A table gap or
        # the opposite column must not become part of a highlight.
        if runs and runs[-1][0] == line:
            prev = runs[-1][1]
            gap = max(rect.x0 - prev.x1, prev.x0 - rect.x1, rect.y0 - prev.y1, prev.y0 - rect.y1)
            if gap <= max(2, thickness * 0.6):
                prev.include_rect(rect)
                continue
        runs.append((line, rect))
        if len(runs) > _MAX_BOXES:
            return []

    frame, transform = page.rect, page.rotation_matrix
    boxes = []
    for _, run in runs:
        # PyMuPDF returns glyphs in unrotated space, while the PNG is rotated.
        area = (run * transform) & frame
        if area.is_empty:
            return []
        x0, y0 = area.x0 / frame.width, area.y0 / frame.height
        x1, y1 = area.x1 / frame.width, area.y1 / frame.height
        boxes.append({"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0})
    return boxes


def passage_geometry(page: Any, quote: str) -> tuple[str, list[dict[str, float]]]:
    """Distinguish repetition from a miss before any approximate locator runs."""
    if not quote.strip() or len(quote) > 1600:
        return "none", []
    text, glyphs = _page_text(page)
    phrase = "".join(_fold(c) for c in quote)
    found = None
    for start, end in _occurrences(text, phrase):
        if found is not None and found != (start, end):
            return "ambiguous", []
        found = (start, end)
    if found is None:
        return "none", []
    start, end = found
    boxes = _line_boxes(page, glyphs[start:end], text[start:end])
    return ("passage" if boxes else "none"), boxes
