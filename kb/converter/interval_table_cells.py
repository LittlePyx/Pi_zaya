"""Read complete measurements and their aligned upper/lower limits from original PDF glyphs."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import re

from kb.pdf_page_access import get_pdf_text

from .interval_table_geometry import Heading, Region, headings, regions


@dataclass(frozen=True)
class Glyph:
    value: str
    x: float
    end: float
    y: float
    size: float
    space_before: bool
    bounds: tuple[float, float, float, float] | None = None


def _segments(line: dict, names: list[Heading]):
    items = []
    space = False
    for span in line["spans"]:
        for c in span["chars"]:
            if c["c"].strip():
                items.append(Glyph(c["c"], c["origin"][0], c["bbox"][2], c["origin"][1],
                                   span["size"], space, tuple(c["bbox"])))
            space = not c["c"].strip()
    if not items:
        return
    start = 0
    # Adjacent numbers can share one PDF text run. A split needs both a real
    # inter-word gap and two header centres. No cut through a number is legal.
    for left, right in zip(names, names[1:]):
        if not items[0].x < left.center < right.center < items[-1].end:
            continue
        mid = (left.center + right.center) / 2
        cuts = [i for i in range(1, len(items)) if items[i].space_before
                and items[i].x - items[i-1].end > .45 * items[i].size
                and items[i-1].end < mid < items[i].x]
        if len(cuts) != 1 or cuts[0] <= start:
            raise ValueError("Unresolved column boundary")
        yield items[start:cuts[0]]
        start = cuts[0]
    yield items[start:]


def _columns(raw: dict, area: Region, names: list[Heading]) -> list[list[Glyph]]:
    left, _, right, bottom = area.box
    columns: list[list[Glyph]] = [[] for _ in names]
    for block in raw.get("blocks", ()):
        for line in block.get("lines", ()):
            x, y, r, b = line["bbox"]
            center = (x + r) / 2
            if not (left < center < right and area.divider < (y + b) / 2 < bottom):
                continue
            if x < left - 1 or r > right + 1 or line["dir"][0] < .99:
                return []
            for segment in _segments(line, names):
                center = (segment[0].x + segment[-1].end) / 2
                index = min(range(len(names)), key=lambda i: abs(names[i].center - center))
                columns[index].extend(segment)
    if any(not col for col in columns):
        return []
    bounds = [(min(g.x for g in col), max(g.end for g in col)) for col in columns]
    if any(a[1] + 1 >= b[0] for a, b in zip(bounds, bounds[1:])):
        return []
    # A centered stub header may be wider than its left-aligned labels.
    if names[0].center >= bounds[1][0]:
        return []
    if any(not low - 1 <= col.center <= high + 1 for col, (low, high) in zip(names[1:], bounds[1:])):
        return []
    return columns


def _baselines(columns: list[list[Glyph]]) -> tuple[float, list[float]]:
    digits = [g for col in columns[1:] for g in col if g.value.isdigit()]
    counts = Counter(round(g.size, 1) for g in digits)
    size = max((s for s, n in counts.items() if n >= 6), default=0)
    if not 4 <= size <= 18:
        return 0, []
    bases = []
    for y in sorted(g.y for g in digits if abs(g.size - size) < .25):
        if not bases or y - bases[-1] > .8:
            bases.append(y)
    if not 3 <= len(bases) <= 160 or any(not .99 * size < b - a < 3 * size for a, b in zip(bases, bases[1:])):
        return 0, []
    return size, bases


def _level(glyph: Glyph, base: float, size: float) -> str:
    delta = (glyph.y - base) / size
    if abs(delta) < .1 and abs(glyph.size - size) < .5:
        return ""
    if .5 * size < glyph.size <= .85 * size and .1 < abs(delta) <= .56:
        return "^" if delta < 0 else "_"
    raise ValueError("Unresolved glyph baseline")


_NUMBER = r"\d+(?:\.\d+)?"
_SIGMA = rf"\({_NUMBER}σ\)"
_PLAIN = re.compile(rf"([−+-]?{_NUMBER})(?:±({_NUMBER}))?({_SIGMA})?")


def _measurement(items: list[Glyph], base: float, size: float) -> str:
    if not items:
        return ""
    levels: dict[str, list[Glyph]] = {"": [], "^": [], "_": []}
    for g in sorted(items, key=lambda item: item.x):
        levels[_level(g, base, size)].append(g)
    for group in levels.values():
        for a, b in zip(group, group[1:]):
            if a.value.isdigit() and b.value.isdigit() and (b.space_before or b.x - a.end > .18 * size):
                raise ValueError("Separated digits in a measurement")
    main, upper, lower = ("".join(g.value for g in group) for group in levels.values())
    if not upper and not lower:
        if main in {"...", "…"}:
            return main
        if re.fullmatch(rf"[<>≤≥]{_NUMBER}", main):
            return main[0] + " " + main[1:]
    simple = _PLAIN.fullmatch(main)
    if not simple:
        raise ValueError("Unconfirmed measurement")
    value, error, sigma = simple.groups()
    if upper or lower:
        if (error or not re.fullmatch(rf"\+{_NUMBER}", upper) or not re.fullmatch(rf"[−-]{_NUMBER}", lower)
                or abs(levels["^"][0].x - levels["_"][0].x) > 1.5
                or levels["^"][0].x < levels[""][len(value) - 1].end - 1):
            raise ValueError("Unmatched limits")
        value = f"${value}^{{{upper}}}_{{{lower}}}$"
    elif error:
        value += " ± " + error
    return value + (" " + sigma if sigma else "")


def _label(items: list[Glyph], base: float, size: float, *, allow_relation: bool = False) -> str:
    # Remove the dot leader, never a decimal point inside the label.
    while items and items[-1].value == ".":
        items.pop()
    if not items or len(items) > 64 or not any(g.value.isalpha() for g in items):
        raise ValueError("Missing parameter label")
    parts = []
    for i, g in enumerate(items):
        relation = (allow_relation and g.value in "<>" and 0 < i < len(items) - 1
                    and g.space_before and items[i + 1].space_before and items[i + 1].value.isdigit())
        if g.value in "<>|$\\{}_\x00" and not relation:
            raise ValueError("Unsafe label")
        kind = _level(g, base, size)
        if not parts or kind != parts[-1][0]:
            parts.append((kind, []))
        if (not kind and i and g.value != "]" and items[i-1].value != "["
                and (g.space_before or g.x - items[i-1].end > .19 * size or g.value == "["
                     or (g.value.isalpha() and items[i-1].value.isdigit() and "[" in (c.value for c in items[:i])))):
            parts[-1][1].append(" ")
        parts[-1][1].append(g.value)
    if parts[0][0]:
        raise ValueError("Leading footnote")
    output = []
    for kind, chars in parts:
        token = "".join(chars)
        if not kind:
            output.append(token)
        elif output[-1].endswith("$"):
            output[-1] = output[-1][:-1] + kind + "{" + token + "}$"
        else:
            output.append("${}" + kind + "{" + token + "}$")
    return "".join(output).strip()


def rows(raw: dict, area: Region, names: list[Heading]) -> list[list[str]]:
    if not names or not (cols := _columns(raw, area, names)):
        return []
    size, bases = _baselines(cols)
    if not bases:
        return []
    grid = [[[] for _ in cols] for _ in bases]
    for i, col in enumerate(cols):
        for glyph in col:
            j = min(range(len(bases)), key=lambda n: abs(glyph.y - bases[n]))
            grid[j][i].append(glyph)
    if any(sum(bool(r[i]) for r in grid) < .6 * len(grid) for i in range(1, len(cols))):
        return []
    pitch = [min(abs(h.center - other.center) for other in names if other != h) for h in names]
    result = [[h.label for h in names]]
    for row, base in zip(grid, bases):
        if sum(bool(c) for c in row[1:]) < max(2, (len(cols) - 1) / 2):
            return []
        for i, cell in enumerate(row[1:], 1):
            if cell:
                center = names[i].center
                if max(min(c.x for c in cell) - center, center - max(c.end for c in cell)) > .15 * pitch[i]:
                    return []
        label = _label(row[0], base, size)
        result.append([label, *(_measurement(c, base, size) for c in row[1:])])
    if len({r[0] for r in result}) != len(result):
        return []
    if not area.groups and not any("±" in c or "^{" in c for r in result[1:] for c in r[1:]):
        return []
    return result


def interval_tables(page, data: dict) -> list[tuple[Region, list[list[str]]]]:
    """Keep the source rectangle available even if the table can't be transcribed safely."""
    import fitz

    try:
        areas = regions(page, data)
        if not areas or len(areas) > 6:
            return []
        if sum(len(span["text"]) for b in data.get("blocks", ()) for line in b.get("lines", ())
               for span in line["spans"]) > 32000:
            return []
        raw = get_pdf_text(page, "rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
    except (AttributeError, KeyError, IndexError, RuntimeError, TypeError, ValueError):
        return []
    result = []
    for area in areas:
        try:
            cells = rows(raw, area, headings(area, data))
        except (AttributeError, KeyError, IndexError, RuntimeError, TypeError, ValueError):
            cells = []
        result.append((area, cells))
    return result
