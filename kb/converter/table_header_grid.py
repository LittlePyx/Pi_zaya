"""Read spanning headers from the original PDF grid, never from value order alone."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

_VALUE = re.compile(r"^[+−-]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:[%*]|\s*±\s*[\d.]+)?$")
_UNSAFE = re.compile(r"<!--|-->|!\[|\]\(|[<>]|\x00")


@dataclass(frozen=True)
class HeaderGrid:
    columns: tuple[str, ...]
    data: tuple[tuple[str, ...], ...]
    bbox: tuple[float, float, float, float]
    first_row_bottom: float
    depth: int


def _values(row: list[str]) -> bool:
    return sum(bool(_VALUE.fullmatch(t)) for t in row[1:]) >= max(2, len(row) // 2)


def header_grid(table: Any, raw_rows: list | None = None) -> HeaderGrid | None:
    """Require positive evidence of a merged box above two numeric data rows.

    Missing cells in PyMuPDF are not by themselves proof of a merged header.
    Map each box to physical column centres in the first complete data row.
    """
    try:
        raw = table.extract() if raw_rows is None else raw_rows
        if not raw or not 4 <= len(raw) <= 250 or not 3 <= len(raw[0]) <= 32:
            return None
        width = len(raw[0])
        if any(len(row) != width for row in raw):
            return None
        rows = [[" ".join(str(c or "").split()) for c in row] for row in raw]
        depth = next((i for i, row in enumerate(rows[:5]) if _values(row)), 0)
        if not 2 <= depth <= 4 or len(rows) < depth + 2 or not _values(rows[depth + 1]):
            return None
        if any(not any(row) or any(len(s) > 120 or _UNSAFE.search(s) for s in row) for row in rows[:depth]):
            return None
        cells = [row.cells for row in table.rows[:depth + 1]]
        data_boxes = cells[depth]
        if any(len(row) != width for row in cells) or not all(data_boxes):
            return None
        midpoints = [(r[0] + r[2]) / 2 for r in data_boxes]
        if any(right <= left for left, right in zip(midpoints, midpoints[1:])):
            return None
        paths = [[] for _ in midpoints]
        y_bounds = [min(r[1] for r in cells[y] if r) for y in range(depth + 1)]
        if any(a >= b for a, b in zip(y_bounds, y_bounds[1:])):
            return None
        occupied = [set() for _ in range(depth)]
        spanned = False
        for y, row in enumerate(rows[:depth]):
            for x, text in enumerate(row):
                if not text:
                    continue
                box = cells[y][x]
                if not box or box[3] > data_boxes[0][1] + 2:
                    return None
                covered = [i for i, mid in enumerate(midpoints) if box[0] < mid < box[2]]
                if not covered or covered[0] != x or abs(box[1] - y_bounds[y]) > 2:
                    return None
                if abs(box[0] - data_boxes[x][0]) > 2 or abs(box[2] - data_boxes[covered[-1]][2]) > 2:
                    return None
                end = next((k for k in range(y + 1, depth + 1) if abs(y_bounds[k] - box[3]) <= 2), None)
                if end is None:
                    return None
                for part in occupied[y:end]:
                    if part.intersection(covered):
                        return None
                    part.update(covered)
                # A single full-width title may be a caption, not a parent label.
                if len(covered) == width:
                    return None
                spanned |= len(covered) > 1 or end > y + 1
                for i in covered:
                    if not paths[i] or paths[i][-1] != text:
                        paths[i].append(text)
        if not spanned or not all(paths) or not any(len(path) > 1 for path in paths):
            return None
        columns = tuple(" / ".join(path) for path in paths)
        if len(set(columns)) != width:
            return None
        return HeaderGrid(columns, tuple(tuple(row) for row in rows[depth:]),
                          tuple(table.bbox), float(data_boxes[0][3]), depth)
    except (ValueError, TypeError, AttributeError, IndexError, KeyError):
        return None
