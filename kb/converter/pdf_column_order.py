"""Repair a misplaced column only when both complete columns can be proven."""
from __future__ import annotations

import re

_TRANSLATE = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "–": "-", "≈": r"\approx"})
_WRAP = re.compile(r"(?<=[a-z])-\r?\n(?=[a-z])")
_PROTECTED = re.compile(r"(?m)^(?:\t| {4})|[#|\x60$<>]|!\[|\]\(|~~~|\*\*|\\[\[\]()]")


def _source_key(text: str) -> str:
    return "".join(_WRAP.sub("", text).translate(_TRANSLATE).split())


def column_pages(text: str, occurrences: list[dict]) -> set[int]:
    """Consider only unique, ordered, standalone markers outside protected blocks."""
    pages = [m["page"] for m in occurrences]
    if pages != sorted(set(pages)):
        return set()
    result = set()
    fence = ""
    for line in text.splitlines():
        token = line.strip()
        if fence:
            if token.startswith(fence) and not token[len(fence):].strip():
                fence = ""
        elif match := re.match(r"^(\x60{3,}|~{3,})", token):
            fence = match[1]
        elif token in ("$$", r"\["):
            fence = "$$" if token == "$$" else r"\]"
        elif match := re.fullmatch(r"<!--\s*kb_page:\s*(\d{1,8})\s*-->", line, re.I):
            result.add(int(match[1]))
    return result


def column_swap(segment: str, blocks: list, width: float) -> tuple[int, int, int] | None:
    """Find R1 L R2 in the Markdown, checking L and R1+R2 against the page.

    The former layout fallback could place an entire left column between
    two parts of a right column, or append it after the full right column.
    Require two tall, horizontally separated PDF paragraphs sharing a top
    and bottom, and match punctuation, case and numbers along both runs.
    """
    if width <= 0 or not 800 <= len(segment) <= 40_000:
        return None
    if any(len(r) < 5 or not all(isinstance(v, (int, float)) for v in r[:4]) for r in blocks):
        return None
    columns = [r for r in blocks if isinstance(r[4], str) and r[3] - r[1] >= 120
               and width * 0.27 <= r[2] - r[0] <= width * 0.48 and len(r[4]) >= 400]
    if len(columns) != 2:
        return None
    left, right = sorted(columns, key=lambda r: r[0])
    if (not width * 0.005 <= right[0] - left[2] <= width * 0.12
            or left[2] > width * 0.53 or right[0] < width * 0.47
            or abs(left[1] - right[1]) > 6 or abs(left[3] - right[3]) > 16
            or not re.match(r"[a-z]", left[4]) or not re.match(r"[A-Z]", right[4])
            or not segment.lstrip().startswith(right[4][0])):
        return None
    if any(r is not left and r is not right and str(r[4]).strip()
           and min(r[3], left[3]) - max(r[1], left[1]) > 6 for r in blocks):
        return None
    lhs, rhs = _source_key(left[4]), _source_key(right[4])
    if min(len(lhs), len(rhs)) < 300 or lhs == rhs:
        return None

    positions = []
    pieces = []
    for i, char in enumerate(segment):
        if not char.isspace():
            value = char.translate(_TRANSLATE)
            positions.extend([i] * len(value))
            pieces.append(value)
    key = "".join(pieces)
    start = key.find(lhs)
    end = start + len(lhs)
    total = len(lhs) + len(rhs)
    if (start < 80 or end > total or key.find(lhs, start + 1) >= 0
            or key[:start] + key[end:total] != rhs or key.count(rhs[:80]) != 1):
        return None
    a, b, c = positions[0], positions[start], positions[end - 1] + 1
    tail = positions[total - 1] + 1
    if (_PROTECTED.search(segment[:tail]) or not segment[b - 1].isspace()
            or segment[c:c + 1].strip() or segment[tail:tail + 1].strip()
            or re.search(r"(?m)^(?:References|Bibliography)\s*$", segment, re.I)):
        return None
    return a, b, c


def restore_column(segment: str, span: tuple[int, int, int]) -> str:
    """Move an intact substring. Never transcribe PDF glyphs into the document."""
    a, b, c = span
    return segment[:a] + segment[b:c] + "\n\n" + segment[a:b].rstrip() + segment[c:]
