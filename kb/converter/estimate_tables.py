"""Two-column measurement tables with a single printed stub heading and paired errors."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import re

from kb.caption_mentions import narrative_mention
from kb.pdf_page_access import get_pdf_text

from .interval_table_cells import Glyph, _baselines, _label, _level, _measurement, _segments
from .printed_math_signs import printed_sign


@dataclass(frozen=True)
class EstimateFrame:
    box: tuple[float, float, float, float]
    number: str
    divider: float
    header: str


def _text(line: dict) -> str:
    return "".join(span["text"] for span in line["spans"]).strip()


def _caption(block: dict) -> str:
    lines = block.get("lines", ())
    if not 1 <= len(lines) <= 24:
        return ""
    # A justified first line can be extracted as one text run per word.
    text = " ".join(_text(line) for line in lines)
    match = re.match(r"^Table\s+([IVXLC]+|\d+)[.:]\s+\S", text, re.I)
    if not match or narrative_mention(text):
        return ""
    if _text(lines[0]).lower() == "table":
        _, y, r, bottom = lines[0]["bbox"]
        left, top, _, end = lines[1]["bbox"]
        if not (0 <= left - r <= 2 * (bottom - y) and abs(y - top) < 1 and abs(bottom - end) < 1):
            return ""
    return match[1].upper()


def estimate_frames(page, data: dict) -> list[EstimateFrame]:
    """Require double rules at both ends, a stub, a full divider and stacked errors."""
    captions = [(b["bbox"], name) for b in data.get("blocks", ()) if (name := _caption(b))]
    if page.rotation or not captions or len(captions) > 6:
        return []
    lines = [line for b in data["blocks"] for line in b.get("lines", ())]
    if (len(lines) > 1800 or sum(len(s["text"]) for line in lines for s in line["spans"]) > 32000
            or sum(bool(re.search(r"[þ+]\s*\d", _text(line))) for line in lines) < 3):
        return []
    edges = defaultdict(set)
    for drawing in page.get_drawings():
        r = drawing["rect"]
        if r.width >= 140 and 0 <= r.height < 1.5:
            edges[round(r.x0, 1), round(r.x1, 1)].add((r.y0 + r.y1) / 2)
            if len(edges) > 128:
                return []
    result = []
    for (left, right), ys in edges.items():
        if len(ys) != 5:
            continue
        top, inner, divider, lower, bottom = sorted(ys)
        if not (.6 <= inner - top <= 3 and .6 <= bottom - lower <= 3
                and 9 <= divider - inner <= 40 and 36 <= lower - divider <= 570):
            continue
        nearby = [number for (x, _, end, y), number in captions
                  if 0 < top - y <= 18 and abs(left - x) < 3 and abs(right - end) < 10]
        if len(nearby) != 1:
            continue
        headers = []
        stacked = 0
        for line in lines:
            x, y, end, b = line["bbox"]
            if not left < (x + end) / 2 < right:
                continue
            if inner < (y + b) / 2 < divider:
                headers.append(line)
            elif divider < (y + b) / 2 < lower and x > (left + right) / 2:
                stacked += bool(re.search(r"[þ+]\s*\d", _text(line)))
        if len(headers) != 1 or stacked < 3:
            continue
        x, y, end, b = headers[0]["bbox"]
        header = _text(headers[0])
        if (abs(x - left) < 2 and end < (left + right) / 2 and inner < y < b < divider
                and re.fullmatch(r"[^\W\d_][\w -]{1,44}", header)):
            result.append(EstimateFrame((left, top, right, bottom), nearby[0], divider, header))
    return result if len({r.number for r in result}) == len(result) else []


def _correct(page, glyphs: list[Glyph], expected: dict[str, str]) -> list[Glyph]:
    # Only a single ambiguous operator per field is supported. Bound the
    # number of local renders before trying to interpret any of them.
    if sum(g.value in expected for g in glyphs) > 1:
        raise ValueError("Multiple uncertain operators in one field")
    out = []
    for g in glyphs:
        if g.value in expected:
            sign = printed_sign(page, g)
            if sign != expected[g.value]:
                raise ValueError("Printed operator is uncertain")
            g = replace(g, value=sign)
        out.append(g)
    return out


def _estimate(page, glyphs: list[Glyph], base: float, size: float) -> str:
    items = sorted(_correct(page, glyphs, {"þ": "+"}), key=lambda g: g.x)
    if not items:
        raise ValueError("Empty estimate")
    if items[-1].value == "%" and all(not _level(g, base, size) for g in items):
        if not re.fullmatch(r"\d+(?:\.\d+)?", "".join(g.value for g in items[:-1])):
            raise ValueError("Malformed percentage")
        return _measurement(items[:-1], base, size) + "%"
    cut = next((i for i, g in enumerate(items) if g.value.isalpha()), len(items))
    number, unit = items[:cut], items[cut:]
    if not number or not any(g.value == "+" and _level(g, base, size) == "^" for g in number):
        raise ValueError("Missing paired errors")
    value = _measurement(number, base, size)
    if not unit:
        return value
    if (unit[0].x < max(g.end for g in number) - .5 or not unit[0].space_before
            or not re.fullmatch(r"[A-Za-zµμΩ]{1,7}⊙?", "".join(g.value for g in unit))):
        raise ValueError("Unit boundary is uncertain")
    return value + " " + _label(unit, base, size)


def estimate_rows(
    page, area: EstimateFrame, raw: dict, *, positions: list[tuple[list[Glyph], list[Glyph]]] | None = None,
) -> list[list[str]]:
    """Expose original glyphs to the reader only after checking the complete grid."""
    left, _, right, bottom = area.box
    labels, values = [], []
    for block in raw.get("blocks", ()):
        for line in block.get("lines", ()):
            x, y, end, b = line["bbox"]
            if not (left < (x + end) / 2 < right and area.divider < (y + b) / 2 < bottom):
                continue
            if x < left - 1 or end > right + 1 or line["dir"][0] < .99:
                return []
            for run in _segments(line, []):
                if abs(run[0].x - left) < 2:
                    labels.append(run)
                elif run[0].x > (left + right) / 2:
                    values.extend(run)
                else:
                    return []
    if (not labels or not values or len(values) > 4800
            or max(g.end for row in labels for g in row) + 3 >= min(g.x for g in values)):
        return []
    size, bases = _baselines([[], values])
    if len(bases) != len(labels) or not 4 <= len(bases) <= 80:
        return []
    grouped: list[list[Glyph]] = [[] for _ in bases]
    for g in values:
        grouped[min(range(len(bases)), key=lambda n: abs(g.y - bases[n]))].append(g)

    rows = [[area.header, ""]]
    labels.sort(key=lambda r: r[0].y)
    for base, label, digits in zip(bases, labels, grouped):
        if not digits or abs(max(g.end for g in digits) - right) > 3:
            return []
        if any(g.value == "þ" for g in label):
            return []
        name = _label(_correct(page, label, {"=": "/"}), base, size, allow_relation=True)
        rows.append([name, _estimate(page, digits, base, size)])
    if len({r[0] for r in rows}) != len(rows) or sum("^{" in r[1] for r in rows) < 3:
        return []
    if positions is not None:
        positions.extend(zip(labels, grouped))
    return rows


def estimate_tables(page, data: dict) -> list[tuple[EstimateFrame, list[list[str]]]]:
    """A damaged row invalidates the grid. Keep its physical rectangle for image fallback."""
    import fitz

    exceptions = (AttributeError, KeyError, IndexError, RuntimeError, TypeError, ValueError, OverflowError)
    try:
        frames = estimate_frames(page, data)
        if not frames:
            return []
        raw = get_pdf_text(page, "rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
    except exceptions:
        return []
    out = []
    for frame in frames:
        try:
            grid = estimate_rows(page, frame, raw)
        except exceptions:
            grid = []
        out.append((frame, grid))
    return out
