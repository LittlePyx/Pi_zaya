"""Recover numeric subcolumns inside a ruled table with two printed header bands."""

from __future__ import annotations

import re

from .table_header_grid import _UNSAFE, _VALUE
from .table_source_lines import _Cell, _aligned

_POWER = re.compile(r"(?:[<>≤≥]\s*)?(?:[+−-]?\d+(?:\.\d+)?\s*×\s*)?\$10\^\{[+-]?\d{1,3}\}\$")
_Segment = tuple[float, float, float]


def _edges(verticals: list[_Segment], y: float, left: float, right: float) -> list[float]:
    """Coalesce the two strokes sometimes drawn on a shared cell boundary."""
    result = []
    for x, start, stop in verticals:
        if left - 1 <= x <= right + 1 and start < y < stop and (not result or x - result[-1] > 1):
            result.append(x)
    return result


def grouped_grid(
    cells: list[_Cell], verticals: list[_Segment], left: float, right: float, rules: list[float],
) -> list[list[str]] | None:
    top, middle, divider, bottom = rules
    if not (6 <= middle - top <= 54 and 6 <= divider - middle <= 54 and bottom - divider >= 12):
        return None
    verticals = sorted(verticals)
    inside = [c for c in cells if top < c.y < bottom and left < (c.left + c.right) / 2 < right]
    if not inside or any(c.baseline is None or "|" in c.text for c in inside):
        return None
    rows: list[list[_Cell]] = []
    for c in sorted(inside, key=lambda c: c.baseline):
        if not rows or c.baseline - rows[-1][0].baseline > 1.5:
            rows.append([])
        rows[-1].append(c)
    if not 4 <= len(rows) <= 250:
        return None
    parents, children, *body = rows
    groups = len(parents) - 1
    width = len(children)
    if not 2 <= groups <= 8 or not 1 + 2 * groups <= width <= 32 or (width - 1) % groups:
        return None
    repeat = (width - 1) // groups
    edges = _edges(verticals, parents[0].baseline, left, right)
    if len(edges) != groups + 2 or abs(edges[0] - left) > 1 or abs(edges[-1] - right) > 1:
        return None
    for i, row in enumerate(rows):
        row.sort(key=lambda c: c.left)
        lower, upper = (rules[i], rules[i + 1]) if i < 2 else (divider, bottom)
        if len(row) != (groups + 1 if i == 0 else width):
            return None
        cuts = _edges(verticals, row[0].baseline, left, right)
        if len(cuts) != len(edges) or any(abs(a - b) > 1 for a, b in zip(cuts, edges)):
            return None
        for j, c in enumerate(row):
            group = j if i == 0 or j == 0 else 1 + (j - 1) // repeat
            if not lower < c.baseline < upper or c.left < cuts[group] or c.right > cuts[group + 1]:
                return None
            if i == 0 and abs(c.left + c.right - cuts[group] - cuts[group + 1]) > 5:
                return None
            if i < 2 or j == 0:
                if len(c.text) > 96 or _UNSAFE.search(c.text):
                    return None
            elif not (_VALUE.fullmatch(c.text) or _POWER.fullmatch(c.text)):
                return None

    names = [c.text for c in children[1:1 + repeat]]
    if (len(set(names)) != repeat or [c.text for c in children[1:]] != names * groups
            or len({p.text for p in parents}) != len(parents) or len({r[0].text for r in body}) != len(body)):
        return None
    columns = list(zip(*body))
    for head, column in zip(children, columns):
        center = (head.left + head.right) / 2
        if not _aligned(column) or not min(c.left for c in column) - 2 <= center <= max(c.right for c in column) + 2:
            return None
    if any(max(c.right for c in a) + 1 >= min(c.left for c in b) for a, b in zip(columns, columns[1:])):
        return None
    header = [parents[0].text + " / " + children[0].text]
    header.extend(p.text + " / " + name for p in parents[1:] for name in names)
    return [header, *[[c.text for c in row] for row in body]]
