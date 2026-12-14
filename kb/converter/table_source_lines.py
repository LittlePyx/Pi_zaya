"""Keep a text-only table guess from swallowing the paragraphs around a ruled table."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .pdf_numeric_spans import line_text
from .table_header_grid import _UNSAFE


@dataclass(frozen=True)
class _Cell:
    left: float
    right: float
    y: float
    text: str


_Grid = tuple[tuple[float, float, float, float], list[list[str]]]


def _source_lines(page_dict: dict) -> list[_Cell]:
    cells = []
    for block in page_dict.get("blocks") or ():
        for line in block.get("lines") or ():
            if len(line.get("bbox") or ()) != 4 or (line.get("dir") or (1, 0))[0] < 0.99:
                continue
            left, top, right, bottom = line["bbox"]
            value = line_text(line.get("spans") or [], table=True)
            if value:
                cells.append(_Cell(left, right, (top + bottom) / 2, value))
    return cells


def swallows_prose(page_dict: dict, rect: Any, markdown: str) -> bool:
    """Require repeated evidence of lost spaces in long, originally separate phrases."""
    # A detector can align whole columns of prose as a table. Many references
    # and measurements make the resulting rows look numeric despite the damage.
    # Look inside individual cells, not across legitimate column boundaries.
    rendered = markdown.casefold()
    damaged = 0
    for cell in _source_lines(page_dict):
        if not (rect.y0 <= cell.y <= rect.y1 and rect.x0 <= (cell.left + cell.right) / 2 <= rect.x1):
            continue
        for match in re.finditer(r"(?:[A-Za-z]{2,}\s+){3}[A-Za-z]{2,}", cell.text):
            phrase = match[0].casefold()
            compact = "".join(phrase.split())
            if compact in rendered:
                damaged += 1
                break
        if damaged >= 2:
            return True
    return False


def _aligned(cells: list[_Cell]) -> bool:
    """One consistent left edge, centre or right edge over the entire column."""
    for values in ([c.left for c in cells], [c.right for c in cells], [(c.left + c.right) / 2 for c in cells]):
        if max(values) - min(values) <= 2:
            return True
    return False


@dataclass(frozen=True)
class _Dividers:
    columns: tuple[float, ...]
    bands: tuple[tuple[float, float], ...]


def _open_top_dividers(
    verticals: list[tuple[float, float, float]], left: float, right: float, divider: float, bottom: float,
) -> _Dividers | None:
    """A split vertical rule can bound each row even when the top border is absent."""
    columns = defaultdict(list)
    for x, y0, y1 in verticals:
        if left + 2 < x < right - 2 and y0 < bottom - 1 and y1 >= divider - 1:
            columns[round(x)].append((y0, y1))
    if not 1 <= len(columns) <= 15:
        return None
    bands = tuple(sorted(next(iter(columns.values()))))
    if not 3 <= len(bands) <= 250 or abs(bands[0][1] - divider) > 1 or abs(bands[-1][1] - bottom) > 1:
        return None
    for pairs in columns.values():
        spans = sorted(pairs)
        if len(spans) != len(bands):
            return None
        for i, (top, end) in enumerate(spans):
            if (not 6 <= end - top <= 54 or (i and abs(top - spans[i - 1][1]) > 1)
                    or abs(top - bands[i][0]) > 1 or abs(end - bands[i][1]) > 1):
                return None
    return _Dividers(tuple(sorted(columns)), bands)


def _grid(
    lines: list[_Cell], left: float, right: float, top: float, divider: float, bottom: float,
    divisions: _Dividers | None = None,
) -> list[list[str]] | None:
    rows: list[list[_Cell]] = []
    for c in sorted(lines, key=lambda c: c.y):
        if not (top < c.y < bottom and left < (c.left + c.right) / 2 < right):
            continue
        if c.left < left - 1 or c.right > right + 1 or _UNSAFE.search(re.sub(r"[<>](?=\s*\d)", "", c.text)):
            return None
        if not rows or c.y - rows[-1][0].y > 2:
            rows.append([])
        rows[-1].append(c)
    if not 3 <= len(rows) <= 250 or not (rows[0][0].y < divider < rows[1][0].y):
        return None
    header = sorted(rows[0], key=lambda c: c.left)
    width = len(header)
    if not 2 <= width <= 16 or len({c.text for c in header}) != width:
        return None
    if divisions and (width != len(divisions.columns) + 1 or len(rows) != len(divisions.bands)):
        return None
    columns: list[list[_Cell]] = [[] for _ in header]
    result = []
    for j, row in enumerate(rows):
        row.sort(key=lambda c: c.left)
        if divisions:
            y0, y1 = divisions.bands[j]
            edges = (left, *divisions.columns, right)
            if len(row) != width or any(
                c.left < edges[i] or c.right > edges[i + 1] or not y0 < c.y < y1
                for i, c in enumerate(row)
            ):
                return None
        if len(row) == width:
            offset = 0
        elif width == 2 and len(row) == 1 and abs(row[0].left - header[1].left) <= 2:
            # Retain empty labels in multi-line specifications without inferring a value.
            offset = 1
        else:
            return None
        for i, c in enumerate(row, offset):
            columns[i].append(c)
        result.append([""] * offset + [c.text for c in row])
    if any(len(col) < 3 or not _aligned(col) for col in columns):
        return None
    if any(max(c.right for c in a) + 1 >= min(c.left for c in b) for a, b in zip(columns, columns[1:])):
        return None
    return result


def simple_ruled_tables(page: Any, page_dict: dict) -> list[_Grid]:
    """Only trust explicit horizontal rules, a local caption and complete aligned columns."""
    if getattr(page, "rotation", 0):
        return []
    try:
        lines = _source_lines(page_dict)
        caption = re.compile(r"^(?:Table\s+(?:[A-Z]?\d+|[IVXLC]+)|表\s*\d+)\s*[:.：]", re.I)
        captions = [c for c in lines if caption.match(c.text)]
        if not captions:
            return []
        rules = defaultdict(list)
        verticals = []
        for drawing in page.get_drawings():
            r = drawing["rect"]
            if r.width >= 90 and 0 <= r.height <= 2:
                rules[round(r.x0), round(r.x1)].append((r.y0 + r.y1) / 2)
            elif drawing.get("type") == "s" and r.width <= 1 and r.height >= 6:
                verticals.append(((r.x0 + r.x1) / 2, r.y0, r.y1))
        if len(rules) > 128:
            return []
        found = []
        for (left, right), ys in rules.items():
            lines_y = []
            for y in sorted(ys):
                if not lines_y or y - lines_y[-1] > 2:
                    lines_y.append(y)
            divisions = None
            if len(lines_y) == 2 and 0 < len(verticals) <= 4096:
                divider, bottom = lines_y
                divisions = _open_top_dividers(verticals, left, right, divider, bottom)
                if not divisions:
                    continue
                top = divisions.bands[0][0]
            elif len(lines_y) == 3:
                top, divider, bottom = lines_y
                if not 6 <= divider - top <= 54 or bottom - divider < 12:
                    continue
            elif 4 <= len(lines_y) <= 100:
                # Some tables put a rule between rows instead of around the outside.
                gaps = [b - a for a, b in zip(lines_y, lines_y[1:])]
                if min(gaps) < 6 or max(gaps) > min(gaps) + 2:
                    continue
                top, divider, bottom = lines_y[0] - gaps[0], lines_y[0], lines_y[-1] + gaps[-1]
            else:
                continue
            if not any(c.left < right and c.right > left and
                       (0 < top - c.y <= 36 or 0 < c.y - bottom <= 24) for c in captions):
                continue
            rows = _grid(lines, left, right, top, divider, bottom, divisions)
            if rows and (len(lines_y) <= 3 or len(rows) == len(lines_y) + 1):
                found.append(((left, top, right, bottom), rows))
        return found
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, RuntimeError):
        return []
