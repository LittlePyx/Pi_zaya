"""Keep a text-only table guess from swallowing the paragraphs around a ruled table."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .pdf_numeric_spans import line_text
from .table_header_grid import _UNSAFE, _VALUE


@dataclass(frozen=True)
class _Cell:
    left: float
    right: float
    y: float
    text: str
    baseline: float | None = None


_Grid = tuple[tuple[float, float, float, float], list[list[str]]]


def _overmarks(text: str, spans: list[dict]) -> str:
    """Reattach a TeX tilde only where its box actually overlaps the letter below it."""
    if "˜" not in text:
        return text
    for mark, base in zip(spans, spans[1:]):
        letter = base["text"].strip()
        if mark["text"].strip() != "˜" or not re.fullmatch(r"[a-zA-Z]", letter):
            continue
        if not mark.get("bbox") or not base.get("bbox"):
            continue
        center = (mark["bbox"][0] + mark["bbox"][2]) / 2
        if (base["bbox"][0] <= center <= base["bbox"][2]
                and 0 < base["origin"][1] - mark["origin"][1] < base.get("size", 0)):
            text = text.replace("˜" + letter, letter + "\u0303", 1)
    return text


def _source_lines(page_dict: dict) -> list[_Cell]:
    cells = []
    for block in page_dict.get("blocks") or ():
        for line in block.get("lines") or ():
            if len(line.get("bbox") or ()) != 4 or (line.get("dir") or (1, 0))[0] < 0.99:
                continue
            left, top, right, bottom = line["bbox"]
            value = line_text(line.get("spans") or [], table=True)
            if value:
                spans = [s for s in line.get("spans") or () if s.get("origin") and s.get("text", "").strip()]
                base = max(spans, key=lambda s: (s.get("size", 0), len(s["text"])), default=None)
                baseline = float(base["origin"][1]) if base else None
                cells.append(_Cell(left, right, (top + bottom) / 2, _overmarks(value, spans), baseline))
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


def _blank_corner_grid(
    lines: list[_Cell], left: float, right: float, top: float, divider: float, bottom: float,
) -> list[list[str]] | None:
    """A blank stub above a complete column of row labels. Never infer interior cells."""
    inside = [c for c in lines if top < c.y < bottom and left < (c.left + c.right) / 2 < right]
    if not inside or any(c.baseline is None or c.left < left - 1 or c.right > right + 1
                         or _UNSAFE.search(c.text) for c in inside):
        return None
    # Formula fonts can have very different bounding-box heights on one baseline.
    rows: list[list[_Cell]] = []
    for cell in sorted(inside, key=lambda c: c.baseline):
        if not rows or cell.baseline - rows[-1][0].baseline > 1.5:
            rows.append([])
        rows[-1].append(cell)
    if not 4 <= len(rows) <= 250 or not rows[0][0].baseline < divider < rows[1][0].baseline:
        return None
    for row in rows:
        row.sort(key=lambda c: c.left)
    header, *body = rows
    width = len(header) + 1
    if (not 3 <= width <= 16 or len({c.text for c in header}) != len(header)
            or any(len(row) != width for row in body) or len({row[0].text for row in body}) != len(body)):
        return None
    if any(not re.search(r"[^\W\d_]", row[0].text) or not any(re.search(r"\d", c.text) for c in row[1:])
           for row in body):
        return None
    columns = [[row[0] for row in body], *map(list, zip(header, *(row[1:] for row in body)))]
    if not all(_aligned(col) for col in columns):
        return None
    if any(max(c.right for c in a) + 1 >= min(c.left for c in b) for a, b in zip(columns, columns[1:])):
        return None
    return [["", *(c.text for c in header)], *[[c.text for c in row] for row in body]]


def _single_rule_grid(
    lines: list[_Cell], captions: list[_Cell], left: int, right: int, divider: float,
) -> _Grid | None:
    """A lone header rule needs explicit evidence for both open ends of the table."""
    nearby = [c for c in captions if left <= c.left < c.right <= right and 14 <= divider - c.y <= 42]
    if len(nearby) != 1:
        return None
    caption = nearby[0]
    bands: list[list[_Cell]] = []
    for c in sorted(lines, key=lambda c: c.y):
        if c.y <= caption.y + 2 or c.left >= right or c.right <= left:
            continue
        if not bands or c.y - bands[-1][0].y > 2:
            bands.append([])
        bands[-1].append(c)
    if len(bands) < 4 or len(bands[0]) < 3:
        return None
    head, first, second = (r[0].y for r in bands[:3])
    step = second - first
    if (not 7 <= step <= 24 or head - caption.y < step or not 3 <= divider - head <= step
            or not 3 <= first - divider <= step):
        return None
    for i in range(3, min(len(bands), 251)):
        gap = bands[i][0].y - bands[i - 1][0].y
        if abs(gap - step) <= 2:
            continue
        # A full line of prose beyond a blank band closes the table. Do not
        # take a gap between data groups or a missing cell for the bottom.
        if gap < step * 1.7 or not any(c.left < left and c.right > right for c in bands[i]):
            return None
        if any(c.left < left - 1 or c.right > right + 1 for band in bands[:i] for c in band):
            return None
        top, bottom = head - step / 2, bands[i - 1][0].y + step / 2
        rows = _grid(lines, left, right, top, divider, bottom)
        if not rows or len(rows) != i or len({row[0] for row in rows[1:]}) != i - 1:
            return None
        if any(not re.search(r"[^\W\d_]", row[0]) or not all(_VALUE.fullmatch(v) for v in row[1:])
               for row in rows[1:]):
            return None
        return (left, top, right, bottom), rows
    return None


def simple_ruled_tables(page: Any, page_dict: dict, *, include_groups: bool = False) -> list[_Grid]:
    """Only trust explicit horizontal rules, a local caption and complete aligned columns."""
    if getattr(page, "rotation", 0):
        return []
    try:
        lines = _source_lines(page_dict)
        caption = re.compile(r"^(?:Table\s+(?:[A-Z]?\d+|[IVXLC]+)|表\s*\d+)\s*[:.：]", re.I)
        captions = [c for c in lines if caption.match(c.text)]
        grouped_captions = captions
        if include_groups:
            grouped_captions = captions + [c for c in lines if re.match(r"^Table\s+(?:[A-Z]?\d+|[IVXLC]+)\s*\|", c.text, re.I)]
        if not grouped_captions:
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
            if include_groups and len(lines_y) == 4 and 4 <= len(verticals) <= 4096:
                from .table_grouped_rules import grouped_grid

                top, bottom = lines_y[0], lines_y[-1]
                if any(c.left < right and c.right > left and
                       (0 < top - c.y <= 36 or 0 < c.y - bottom <= 24) for c in grouped_captions):
                    rows = grouped_grid(lines, verticals, left, right, lines_y)
                    if rows:
                        found.append(((left, top, right, bottom), rows))
                        continue
            if len(lines_y) == 1:
                grid = _single_rule_grid(lines, captions, left, right, lines_y[0])
                if grid:
                    (_, top, _, bottom), _ = grid
                    if not any(left < x < right and a < bottom and b > top for x, a, b in verticals):
                        found.append(grid)
                continue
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
            if rows is None and len(lines_y) == 3 and not any(left < x < right and a < bottom and b > top for x, a, b in verticals):
                rows = _blank_corner_grid(lines, left, right, top, divider, bottom)
            if rows and (len(lines_y) <= 3 or len(rows) == len(lines_y) + 1):
                found.append(((left, top, right, bottom), rows))
        return found
    except (AttributeError, KeyError, TypeError, ValueError, IndexError, RuntimeError):
        return []



def keep_table_captions(blocks: list) -> list:
    """A paragraph wrapping around a floating table can sort between its caption and its data."""
    output = list(blocks)
    for i, block in enumerate(output):
        if not getattr(block, "is_table", False) or i < 2:
            continue
        x0, y0, x1, y1 = block.bbox
        for j in range(i - 1, max(-1, i - 6), -1):
            other = output[j]
            left, top, right, bottom = other.bbox
            if getattr(other, "is_caption", False):
                overlap = min(x1, right) - max(x0, left)
                if (j < i - 1 and 0 <= y0 - bottom <= 36 and overlap >= .75 * (x1 - x0)
                        and re.match(r"^(?:Table\s+(?:[A-Z]?\d+|[IVXLC]+)|表\s*\d+)\s*[:.：]", other.text.strip(), re.I)):
                    output.insert(j + 1, output.pop(i))
                break
            if (getattr(other, "is_table", False) or getattr(other, "is_code", False)
                    or getattr(other, "heading_level", None) or getattr(other, "insert_image", None)):
                break
            # A paragraph genuinely between the caption and rule must stay put.
            wraps = top < y0 and bottom >= y1 and (left < x0 - 12 or right > x1 + 12)
            if not wraps and not (left >= x1 or right <= x0):
                break
    return output
