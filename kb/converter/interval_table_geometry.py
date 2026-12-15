"""Bound double-ruled measurement tables before searching for text-aligned columns."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re

from .table_header_grid import _UNSAFE


@dataclass(frozen=True)
class Region:
    box: tuple[float, float, float, float]
    divider: float
    groups: tuple[tuple[float, float, float], ...]
    number: str


@dataclass(frozen=True)
class Heading:
    label: str
    center: float


_LABEL = re.compile(r"^\s*(?:Table\s+|表\s*)([A-Z]?\d+|[IVXLC]+)\s*[.:：]", re.I)


def _line_text(line: dict) -> str:
    return "".join(s.get("text") or "" for s in line.get("spans", ()))


def _split_caption(lines: list[dict]) -> tuple | None:
    """The bold label and its paragraph can be separate lines on the same baseline."""
    if not 2 <= len(lines) <= 24:
        return None
    left, top, end, bottom = lines[0]["bbox"]
    size = bottom - top
    x, y, right, base = lines[1]["bbox"]
    if (size <= 0 or not 0 <= x - end <= 2 * size or abs(y - top) > .4 * size
            or abs(base - bottom) > .4 * size or right - x < 4 * size):
        return None
    for i, line in enumerate(lines[1:], 1):
        text = _line_text(line).strip()
        if not text or _LABEL.match(text) or re.match(r"(?i)^fig(?:ure)?\.?\s*\d+", text):
            return None
        if i == 1:
            continue
        x, y, r, b = line["bbox"]
        if (abs(x - left) > size or r > right + size or not .55 * size <= b - base <= 1.65 * size
                or y - base > .65 * size or (i < len(lines) - 1 and r < right - 3 * size)):
            return None
        base = b
    return left, top, right, base


def _captions(data: dict) -> list[tuple]:
    captions = []
    for block in data.get("blocks") or ():
        lines = block.get("lines") or []
        for i, line in enumerate(lines):
            text = _line_text(line)
            if match := _LABEL.match(text):
                split = _split_caption(lines) if not i and not text[match.end():].strip() else None
                captions.append((*line["bbox"], match[1].upper(), split))
    return captions


def _frame_runs(borders: dict):
    """Two consecutive tables often share the exact same horizontal extent."""
    for (left, right), lines in borders.items():
        if not 4 <= len(lines) <= 80 or right - left < 145:
            continue
        ys = sorted(set(lines))
        starts = [i for i in range(len(ys) - 1) if .6 <= ys[i + 1] - ys[i] <= 3]
        for first, stop in zip(starts, [*starts[1:], len(ys)]):
            if stop - first >= 4:
                yield left, right, ys[first:stop]


def regions(page, data: dict) -> list[Region]:
    """Require a nearby caption, a double top border and a full-width header divider."""
    if page.rotation or not (captions := _captions(data)):
        return []
    borders = defaultdict(list)
    for draw in page.get_drawings():
        r = draw["rect"]
        if r.width >= 48 and 0 <= r.height <= 1.5:
            borders[round(r.x0, 1), round(r.x1, 1)].append((r.y0 + r.y1) / 2)
            if len(borders) > 128:
                return []

    found = []
    for left, right, ys in _frame_runs(borders):
        top, _, divider, *ends = ys
        bottom = ends[-1]
        if not 9 <= divider - top <= 64 or not 28 <= bottom - divider <= 580:
            continue
        if any(b - a < 5 for a, b in zip(ys[1:], ys[2:])):
            continue
        candidates = [(y, num) for x, y, r, b, num, _ in captions if 0 < top - b <= 140
                      and min(right, r) - max(left, x) >= .5 * min(right - left, r - x)]
        if not candidates:
            for _, y, _, _, num, split in captions:
                if split and 0 < top - split[3] <= 24 and split[0] <= left and right <= split[2]:
                    candidates.append((y, num))
        if not candidates:
            continue
        caption, number = max(candidates)
        if any(caption < y < bottom and x < right and r > left for x, y, r, _, _, _ in captions):
            continue
        groups = sorted((x0, x1, y) for (x0, x1), values in borders.items()
                        if x0 > left + 2 and x1 <= right + 1 for y in values if top < y < divider)
        # Restrict this path to measurement grids. Ordinary double-ruled
        # tables without this evidence retain the standard extraction path.
        values = []
        for block in data.get("blocks", ()):
            for line in block.get("lines", ()):
                x, y, r, b = line["bbox"]
                if left < (x + r) / 2 < right and divider < (y + b) / 2 < bottom:
                    values.append("".join(span["text"] for span in line["spans"]))
        body = "\n".join(values)
        if len(re.findall(r"\d+", body)) < 6 or not (groups or body.count("±") >= 2
                                                       or re.search(r"\d\s*\+\s*\d+\.", body)):
            continue
        found.append(Region((left, top, right, bottom), divider, tuple(groups), number))
    if len(set(a.number for a in found)) != len(found):
        return []
    return sorted(found, key=lambda r: (r.box[1], r.box[0]))


def _match_group(parents: list[Heading], groups: tuple, children: list[Heading]) -> list[str]:
    """Every merged label needs its own horizontal rule spanning complete children."""
    if len(groups) != len(parents) or len(groups) < 2:
        return []
    if any(a[1] >= b[0] for a, b in zip(groups, groups[1:])):
        return []
    labels = [""] * len(children)
    for (left, right, _), parent in zip(groups, parents):
        if abs((left + right) / 2 - parent.center) > 2:
            return []
        leaves = [i for i, col in enumerate(children) if left < col.center < right]
        if len(leaves) < 2:
            return []
        for i in leaves:
            labels[i] = parent.label
    return labels


def _header_scripts(fragments: list) -> list:
    """Attach raised/lowered labels. A separate, smaller line must overlap exactly one parent."""
    size = max((s["size"] for spans, _, _ in fragments for s in spans), default=0)
    result, detached = [], []
    for spans, x, right in fragments:
        base = next((s for s in spans if abs(s["size"] - size) < .5 and s["text"].strip()), None)
        if not base:
            detached.append((spans, x, right))
            continue
        text = ""
        y = base["origin"][1]
        for span in spans:
            part = span["text"]
            if abs(span["size"] - size) < .5:
                text += part
            elif (text and part.strip() and .5 * size < span["size"] < .85 * size
                  and .1 * size < abs(span["origin"][1] - y) <= .55 * size):
                kind = "_" if span["origin"][1] > y else "^"
                text += "${}" + kind + "{" + part.strip() + "}$"
            else:
                return []
        result.append([y, x, right, text.strip()])
    for spans, x, right in detached:
        sub = "".join(s["text"] for s in spans).strip()
        parents = [r for r in result if r[1] < x < r[2] and r[3].endswith("}$")
                   and .1 * size < spans[0]["origin"][1] - r[0] <= .55 * size]
        if len(parents) != 1 or not re.fullmatch(r"[A-Za-z0-9]{1,6}", sub):
            return []
        parent = parents[0]
        parent[2] = max(right, parent[2])
        parent[3] = parent[3][:-1] + "_{" + sub + "}$"
    return [(y, Heading(text, (x + right) / 2)) for y, x, right, text in result]


def headings(region: Region, data: dict) -> list[Heading]:
    left, top, right, _ = region.box
    raw = []
    for block in data.get("blocks") or ():
        for line in block.get("lines") or ():
            x, y, r, b = line["bbox"]
            if not (left < (x + r) / 2 < right and top < (y + b) / 2 < region.divider):
                continue
            spans = line["spans"]
            value = "".join(s["text"] for s in spans).strip()
            if not value:
                continue
            if (x < left - 1 or r > right + 1 or _UNSAFE.search(value)
                    or any(char in value for char in "|$\\{}") or len(value) > 96):
                return []
            raw.append((spans, x, r))
    raw = _header_scripts(raw)
    rows = []
    for y, item in sorted(raw, key=lambda pair: (pair[0], pair[1].center)):
        if not rows or y - rows[-1][0] > 2:
            rows.append((y, []))
        rows[-1][1].append(item)
    if not 1 <= len(rows) <= 3:
        return []
    for _, members in rows:
        members.sort(key=lambda item: item.center)
    parents = []
    if region.groups:
        h, parents = rows.pop(0)
        if not rows or any(not h < line_y < rows[0][0] for _, _, line_y in region.groups):
            return []
    if len(rows) == 1:
        label, *leaves = rows[0][1]
        columns = [h.label for h in leaves]
    elif len(rows) == 2:
        leaves = rows[0][1]
        label, *attributes = rows[1][1]
        if label.center >= leaves[0].center - 8:
            return []
        columns = [col.label for col in leaves]
        seen = set()
        for a in attributes:
            positions = [i for i, h in enumerate(leaves) if abs(h.center - a.center) <= 2]
            if len(positions) != 1 or positions[0] in seen:
                return []
            i = positions[0]
            seen.add(i)
            columns[i] += ("" if a.label.startswith(("+", "−")) else " / ") + a.label
    else:
        return []
    if not 2 <= len(leaves) <= 16:
        return []
    if parents:
        names = _match_group(parents, region.groups, leaves)
        if not names:
            return []
        columns = [p + " / " + c if p else c for p, c in zip(names, columns)]
    result = [label, *(Heading(value, col.center) for value, col in zip(columns, leaves))]
    if len(set(h.label for h in result)) != len(result):
        return []
    if any(b.center - a.center < 24 for a, b in zip(result, result[1:])):
        return []
    return result
