"""Map a unique continuous passage to glyphs on one physical PDF page."""
from __future__ import annotations

import re
import unicodedata
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import chain
from typing import Any

from kb.pdf_page_access import get_pdf_text

from .pdf_passage_layout import WORD_WRAP, PassageLayout, TableLayout, TooManyLayoutMatches, printed_phrases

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


def _page_text(page: Any, layout: PassageLayout | TableLayout | None = None) -> tuple[str, list]:
    import fitz

    data = get_pdf_text(page, "rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
    text, glyphs = [], []
    line_no = 0
    blocks = data["blocks"]
    estimates = None
    if isinstance(layout, PassageLayout):
        from .converter.pdf_inline_measurements import inline_measurements

        blocks = inline_measurements(page, blocks, raw=True)
        if layout.estimates is not None:
            from .converter.measured_displays import PrintedEstimates

            estimates = PrintedEstimates(page, outlines=True)
            blocks = estimates.blocks(blocks)
    starts = []
    for block in blocks:
        starts.append(len(glyphs))
        lines = block.get("lines", ())
        offsets = []
        for index, line in enumerate(lines):
            line_no += 1
            dx, dy = line.get("dir", (1, 0))
            vertical = abs(dy) > abs(dx)
            line_start = len(glyphs)
            if estimates:
                offsets.append(line_start)
            values = []
            for span in line["spans"]:
                first = len(text)
                for i, char in enumerate(span["chars"]):
                    value = _fold(char["c"])
                    text.append(value)
                    bounds = char["bbox"]
                    # Some fonts split an ff/fi/fl glyph into two characters
                    # and put the second at the right edge with zero width.
                    # Share only that glyph, in this span, on the same baseline.
                    if i and not vertical and value in {"f", "i", "l"} and bounds[0] == bounds[2]:
                        prior = span["chars"][i - 1]
                        left = prior["bbox"]
                        if (prior["c"] == "f" and left[0] < left[2] == bounds[0]
                                and left[1] == bounds[1] and left[3] == bounds[3]):
                            bounds = left
                    glyphs.extend([(line_no, vertical, bounds)] * len(value))
                if len(glyphs) > _MAX_GLYPHS:
                    return "", []
                if layout is not None and not vertical:
                    values.append("".join(text[first:]))
            if layout is not None and values:
                layout.record(line["spans"], values, line_start)
                if isinstance(layout, PassageLayout) and layout.printed is not None and (dx, dy) == (1, 0):
                    nxt = lines[index + 1] if index + 1 < len(lines) else {}
                    following = nxt.get("spans") if tuple(nxt.get("dir", ())) == (1, 0) else None
                    layout.printed.record(line["spans"], values, line_start, following)
                if line.get("verified_prose") and isinstance(layout, PassageLayout):
                    tokens = r"\$[^$]+\$|[−-]?\d+(?:\.\d+)?\s*±\s*\d+(?:\.\d+)?"
                    layout.inline.extend((line_start + m.start(), line_start + m.end())
                                         for m in re.finditer(tokens, "".join(values)))
            text.append("\n")
            glyphs.append(None)
        if estimates:
            offsets.append(len(glyphs))
            for row in estimates.rows(lines):
                pos = offsets[row.start]
                layout.estimates.append((pos, offsets[row.stop] - 1, "".join(_fold(c) for c in row.text)))
                if row.text.startswith(r"$\sum$ ") and (box := estimates.operator_box(lines[row.start]["spans"][0])):
                    layout.operator_boxes[glyphs[pos][0]] = box
        text.append("\n")
        glyphs.append(None)
    if isinstance(layout, PassageLayout) and len(blocks) >= 4 and not getattr(page, "rotation", 0):
        from .converter.column_figures import column_break

        if gap := column_break(blocks, page.rect.width, page.rect.height):
            layout.plot = (starts[gap.left + 1], starts[gap.right])
    return "".join(text), glyphs


def _fragment(text: str, start: int, end: int, *, note: bool = False, leading_note: bool = False) -> bool:
    """Reject cut words, exponents, signs and decimal parts. Keep CJK substrings."""
    left, right = text[max(0, start - 16):start], text[end:end + 16]
    first, last = text[start], text[end - 1]
    if ((_SCIENTIFIC_TOKEN.fullmatch(first) and _SCIENTIFIC_TOKEN.fullmatch(left[-1:]))
            or (_SCIENTIFIC_TOKEN.fullmatch(last) and _SCIENTIFIC_TOKEN.fullmatch(right[:1]))):
        return True
    if first.isdigit() and not leading_note and (_SIGN.search(left) or left.endswith((".", ",", "^", "_"))):
        return True
    if last.isdigit() and re.match(r"(?:[.,]\d|\s*[%‰°^_])", right):
        return True
    if _SCIENTIFIC_TOKEN.fullmatch(last) and right.startswith(("^", "_")):
        return True
    if first in ".,+−-" and text[start + 1:start + 2].isdigit():
        if left[-1:].isdigit() or re.search(r"\d[eE]$", left):
            return True
    if note and last == ".":
        return False
    return last in ".," and text[max(0, end - 2):end - 1].isdigit() and right[:1].isdigit()


def _occurrences(text: str, phrase: str, layout: PassageLayout | None = None):
    """Yield original offsets, including overlapping and line-wrapped matches."""
    pattern = re.compile(r"(?=(" + r"\s+".join(re.escape(w) for w in phrase.split()) + r"))")
    callouts = [p for p in layout.markers if text[p - 2:p - 1].isdigit()] if layout else []
    # Some conversions retain a raised footnote number at the start of
    # the next sentence. Keep the glyph, and require its matching footnote
    # lower on the page before allowing a digit immediately after a stop.
    prefix = re.match(r"[1-9]\d?\s+[A-Z][a-z]", phrase)

    def leading_note(pos: int) -> bool:
        return bool(prefix and layout and layout.has_note(pos))

    wraps = {m.start() for m in WORD_WRAP.finditer(text)}
    for skip in (set(), wraps | {i + 1 for i in wraps}):
        if skip:
            offsets = [i for i in range(len(text)) if i not in skip]
            candidate = "".join(text[i] for i in offsets)
        else:
            offsets = range(len(text))
            candidate = text
        for match in pattern.finditer(candidate):
            start, end = match.span(1)
            a, b = offsets[start], offsets[end - 1] + 1
            if _fragment(candidate, start, end, note=bool(layout and layout.has_note(b)), leading_note=leading_note(a)):
                continue
            if callouts and bisect_right(callouts, a) < bisect_left(callouts, b):
                # A superscript after the stop must not be read as a decimal digit.
                continue
            yield a, b
        if layout is not None:
            for start, end in layout.ranges(text, phrase, skip):
                if not _fragment(text, start, end, note=layout.has_note(end), leading_note=leading_note(start)):
                    yield start, end
        if not wraps:
            break


def _estimate_context(text: str, phrase: str, layout: PassageLayout) -> set[tuple[int, int]]:
    """Bind prose directly adjoining one verified measured display, never across a missing tag."""
    wanted = " ".join(phrase.split())
    spans = set()
    for start, stop, literal in layout.estimates or ():
        body, _, tag = literal.rpartition(" ")
        raw = text[start:stop]
        if not tag or not raw.rstrip().endswith(tag):
            continue
        if wanted.endswith(" " + body):
            # A sentence can end before a separately printed equation number.
            value, left, right = raw.rstrip()[:-len(tag)].rstrip(), wanted[:-len(body)], ""
        else:
            left, token, right = wanted.partition(literal)
            if not token or (left and not left.endswith(" ")) or (right and not right.startswith(" ")):
                continue
            value = raw.rstrip()
        a = start + len(raw) - len(raw.lstrip())
        b = start + len(value)
        starts, ends = {a}, {b}
        if before := left.strip():
            adjacent = len(text[:a].rstrip())
            starts = {x for x, y in _occurrences(text, before, layout) if y == adjacent and y < a}
        if after := right.strip():
            adjacent = len(text) - len(text[b:].lstrip())
            ends = {y for x, y in _occurrences(text, after, layout) if x == adjacent and x > b}
        # Surrounding prose cannot serve as a second, unchecked display.
        for x in starts:
            for y in ends:
                if not any(u != start and x < v and y > u for u, v, _ in layout.estimates):
                    spans.add((x, y))
    return spans


def _line_boxes(page: Any, glyphs: list, text: str, operator_boxes=None) -> list[dict[str, float]]:
    import fitz

    runs: list[tuple[int, Any]] = []
    for item, char in zip(glyphs, text):
        if not item or char.isspace():
            continue
        line, vertical, bounds = item
        outline = operator_boxes.get(line) if operator_boxes else None
        rect = fitz.Rect(outline or bounds)
        if rect.is_empty or rect.is_infinite:
            return []
        # Font ascent and descent can extend into the next line, particularly
        # around inline math. Form the band before merging mixed font sizes.
        thickness = rect.width if vertical else rect.height
        # Keep the center half. A following radical or superscript can
        # protrude into the lower quarter of the preceding line.
        inset = 0 if outline else thickness * 0.25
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


def is_table_row(quote: str) -> bool:
    return quote.startswith("|") and quote.endswith("|") and quote.count("|") >= 3


@dataclass(frozen=True)
class _Row:
    start: int
    end: int
    cells: tuple[tuple[float, float, float, float], ...]


def _table_row(
    text: str, glyphs: list, phrase: str, layout: TableLayout | None,
) -> tuple[str, _Row | None]:
    """A Markdown pipe is a cell boundary. Require separate cells on one physical row."""
    cells = [s.strip() for s in phrase[1:-1].split("|")]
    if not all(cells) or len(cells) > 32 or r"\|" in phrase:
        return "none", None
    pattern = re.compile(r"(?=(" + r"\s+".join(
        "(" + r"\s+".join(map(re.escape, cell.split())) + ")" for cell in cells
    ) + r"))")
    literal = ([match.span(2 + i) for i in range(len(cells))] for match in pattern.finditer(text))
    converted = layout.ranges(text, cells) if layout else ()
    found = None
    for spans in chain(literal, converted):
        start, end = spans[0][0], spans[-1][1]
        if _fragment(text, start, end):
            continue
        rects = []
        for a, b in spans:
            group = [g for g, c in zip(glyphs[a:b], text[a:b]) if g and not c.isspace()]
            if not group or any(g[1] or g[0] != group[0][0] for g in group):
                break
            bounds = [g[2] for g in group]
            left, top = min(r[0] for r in bounds), min(r[1] for r in bounds)
            right, bottom = max(r[2] for r in bounds), max(r[3] for r in bounds)
            height, center = bottom - top, (top + bottom) / 2
            if rects and (left - rects[-1][2] < height * 0.45
                          or abs(center - (rects[0][1] + rects[0][3]) / 2) > height * 0.35):
                break
            rects.append((left, top, right, bottom))
        if len(rects) != len(cells):
            continue
        row = _Row(start, end, tuple(rects))
        if found is not None and found != row:
            return "ambiguous", None
        found = row
    return ("passage", found) if found else ("none", None)


def _aligned_rows(top: _Row, bottom: _Row, text: str) -> bool:
    # Require adjacent printed rows with the same left, right, or center
    # alignment per column. Compare before page rotation, just like a single row.
    if len(top.cells) != len(bottom.cells) or top.end > bottom.start or text[top.end:bottom.start].strip():
        return False
    for (x, y, r, b), (x2, y2, r2, b2) in zip(top.cells, bottom.cells):
        height = max(b - y, b2 - y2)
        if not 0.65 * height <= y2 - y <= 2.5 * height:
            return False
        if min(abs(x - x2), abs(r - r2), abs(x + r - x2 - r2) / 2) > 0.65 * height:
            return False
    return True


def _table_geometry(
    page: Any, text: str, glyphs: list, phrase: str, layout: TableLayout | None,
) -> tuple[str, list[dict[str, float]]]:
    lines = [s.strip() for s in phrase.splitlines()]
    if len(lines) == 3 and all(is_table_row(line) for line in lines):
        dividers = lines[1][1:-1].split("|")
        if (len(dividers) != lines[0].count("|") - 1
                or not all(re.fullmatch(r":?-{2,}:?", s.strip()) for s in dividers)):
            return "none", []
        state, header = _table_row(text, glyphs, lines[0], layout)
        if not header:
            return state, []
    elif len(lines) == 1:
        header = None
    else:
        return "none", []
    state, row = _table_row(text, glyphs, lines[-1], layout)
    if not row:
        return state, []
    if header and not _aligned_rows(header, row, text):
        return "none", []
    start = header.start if header else row.start
    boxes = _line_boxes(page, glyphs[start:row.end], text[start:row.end])
    return ("passage" if boxes else "none"), boxes


def _streams(text: str, phrase: str, plot: tuple[int, int] | None):
    yield text, None
    if not plot:
        return
    # Also require an unbroken sequence across both column edges. Retain
    # every offset in the original page, including those inside the plot.
    a, b = plot
    letters = lambda s: "".join(c for c in s if c.isalnum())
    left, right = letters(text[max(0, a-90):a])[-12:], letters(text[b:b+90])[:12]
    if len(left) == len(right) == 12 and left + right in letters(phrase):
        yield text[:a] + " " * (b - a) + text[b:], plot


def passage_geometry(page: Any, quote: str) -> tuple[str, list[dict[str, float]]]:
    """Distinguish repetition from a miss before any approximate locator runs."""
    if not quote.strip() or len(quote) > 1600:
        return "none", []
    phrase = "".join(_fold(c) for c in quote)
    if is_table_row(phrase.strip()):
        from .pdf_estimate_geometry import estimate_geometry

        if (result := estimate_geometry(page, quote.strip())) is not None:
            return result
        table = TableLayout() if "$" in phrase or "\u0303" in phrase else None
        text, glyphs = _page_text(page, table)
        return _table_geometry(page, text, glyphs, phrase.strip(), table)
    layout = PassageLayout()
    if ("%" in phrase or " (" in phrase) and re.search("[<=>≤≥±]", phrase):
        layout.estimates = []
    if "$" in phrase:
        from .pdf_printed_runs import PrintedRuns

        layout.printed = PrintedRuns(page, phrase)
    text, glyphs = _page_text(page, layout)
    layout.locate_estimates(text, phrase)
    found = None
    try:
        if layout.estimates and not layout.matches:
            layout.matches = _estimate_context(text, phrase, layout)
        for stream, plot in _streams(text, phrase, layout.plot):
            for printed in printed_phrases(phrase):
                for start, end in _occurrences(stream, printed, layout):
                    if plot and not (start < plot[0] < plot[1] < end):
                        continue
                    if layout.estimates and (start, end) not in layout.matches and any(
                        a < end and b > start for a, b, _ in layout.estimates
                    ):
                        # A literal CID or flattened script is not the measured quantity.
                        continue
                    if any(a < start < b or a < end < b for a, b in layout.inline):
                        continue
                    if found is not None and found != (start, end, plot):
                        return "ambiguous", []
                    found = (start, end, plot)
    except TooManyLayoutMatches:
        return "ambiguous", []
    if found is None:
        return "none", []
    start, end, plot = found
    if plot:
        a, b = plot
        glyphs[a:b] = [None] * (b - a)
    boxes = _line_boxes(page, glyphs[start:end], text[start:end], layout.operator_boxes)
    return ("passage" if boxes else "none"), boxes
