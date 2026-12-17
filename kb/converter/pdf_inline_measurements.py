"""Recover misencoded signs and paired limits in horizontal PDF prose.

MuPDF may end one line at an upper limit and start another at the lower
limit. Reunite only a whole physical line. Conversion and passage lookup
use the same glyphs, bounds, and ink tests.
"""
from __future__ import annotations

from dataclasses import replace
import re

from kb.pdf_page_access import PAGE_GEOMETRY_LOCK, get_pdf_text

from .formula_markdown import GREEK_TO_LATEX
from .interval_table_cells import Glyph, _level, _measurement, _segments
from .printed_math_signs import printed_sign


_TRIGGER = re.compile(r"\x02|\dþ\d|¼")
_INLINE_TRIGGER = re.compile(_TRIGGER.pattern + r"|7→")
_UPPER = re.compile(r"\dþ\d+(?:\.\d+)?$")
_NUMBER = re.compile(r"(?<![\d.−-])[−-]?\d+(?:\.\d+)?$")
_SIGNS = {"þ": "+", "¼": "=", "ð": "(", "Þ": ")", "\x02": "±"}
_ERRORS = (AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError, OverflowError)


def _source(line: dict) -> str:
    return "".join(s["text"] if "text" in s else "".join(c["c"] for c in s["chars"]) for s in line["spans"])


def _key(line: dict) -> tuple:
    return tuple(line["bbox"]), _source(line)


def _symbols(page, items: list[Glyph], levels: str, display) -> list[Glyph]:
    out = []
    depth = 0
    for i, g in enumerate(items):
        expected = _SIGNS.get(g.value)
        if g.value == "=" and levels[i] == "_":
            expected = "/"
        if (g.value == "=" and 0 < i < len(items) - 1 and levels[i-1:i+2] == "..."
                and items[i-1].value.isdigit() and items[i+1].value.isdigit()
                and not g.space_before and not items[i+1].space_before):
            # Some embedded fonts encode a fraction bar as "=" on the
            # same line that encodes equality as "¼". Check both signs.
            ink = printed_sign(page, g, display=display)
            if ink not in {"/", "="}:
                raise ValueError("Unresolved numeric operator")
            g = replace(g, value=ink)
        if g.value == ";" and depth:
            expected = ","
        if expected:
            if printed_sign(page, g, display=display) != expected:
                raise ValueError("Unrecognized printed sign")
            if expected == "(":
                depth += 1
            elif expected == ")":
                depth -= 1
            if not 0 <= depth <= 1:
                raise ValueError("Unbalanced delimiters")
            if expected == "±" and not (0 < i < len(items) - 1 and levels[i-1:i+2] == "..."
                                        and items[i+1].value.isdigit()
                                        and (out[-1].value.isdigit() or out[-1].value == ",")):
                raise ValueError("Missing signed value")
            g = replace(g, value=expected)
        out.append(g)
    if depth:
        raise ValueError("Incomplete inline expression")
    return out


def _scripts(items: list[Glyph], levels: str, base: float, size: float) -> list[str]:
    """Keep syntax attached to its own printed glyph for exact highlight bounds."""
    pieces = [g.value for g in items]
    values = "".join(pieces)
    for match in re.finditer(r"\^+_+|\^+|_+", levels):
        i, end = match.span()
        if not i or levels[i-1] != "." or items[i].space_before:
            raise ValueError("Detached script")
        if not -.07 < (items[i].x - items[i-1].end) / size < .15:
            raise ValueError("Detached script")
        for j in range(i+1, end):
            if levels[j] == levels[j-1] and (items[j].space_before or
                    not -.07 < (items[j].x - items[j-1].end) / size < .15
                    or abs(items[j].y - items[j-1].y) > .045 * size):
                raise ValueError("Discontinuous script")
        if levels[i] == "^" and "_" not in match[0]:
            # A signed integer printed above a short unit expression.
            start = i - 1
            while start and not items[start].space_before and values[start - 1].isalpha():
                start -= 1
            if (not re.fullmatch(r"[A-Za-z]{1,4}", values[start:i])
                    or not re.fullmatch(r"[−-]\d{1,2}", values[i:end])):
                raise ValueError("Missing paired errors")
            pieces[start] = "$" + pieces[start]
            pieces[i] = "^{-"
        elif levels[i] == "^":
            value = _NUMBER.search(values[:i])
            if not value:
                raise ValueError("Missing paired errors")
            start = value.start()
            cut = levels.index("_", i, end)
            if any(items[k].space_before for k in range(start + 1, i)):
                raise ValueError("Split decimal")
            measured = _measurement(items[start:end], base, size)
            if measured != "$" + f"{values[start:i]}^{{{values[i:cut]}}}_{{{values[cut:end]}}}$":
                raise ValueError("Out-of-order errors")
            for j in range(start, end):
                pieces[j] = pieces[j].replace("−", "-")
            pieces[start] = "$" + pieces[start]
            pieces[i] = "^{" + pieces[i]
            pieces[cut] = "}_{" + pieces[cut]
        else:
            start = i-3 if values[:i].endswith("log") else i-1
            if (not re.fullmatch(r"log|[A-Za-zα-ωΑ-Ω]", values[start:i])
                    or (start and items[start-1].value.isalpha() and not items[start].space_before)
                    or not re.fullmatch(r"[a-zA-Z0-9]{1,4}(?:/[a-zA-Z0-9]{1,4})?|⊙", values[i:end])):
                raise ValueError("Unconfirmed subscript")
            symbol = GREEK_TO_LATEX.get(pieces[start], pieces[start])
            pieces[start] = ("$\\" if i-start == 3 else "$") + symbol
            pieces[i] = "_{" + (r"\odot" if pieces[i] == "⊙" else pieces[i])
        pieces[end-1] += "}$"
    return pieces


def _inline(page, lines: list[dict], display) -> dict:
    import fitz

    items = []
    area = fitz.Rect()
    for line in lines:
        if tuple(line["dir"]) != (1, 0):
            raise ValueError("Rotated text")
        area |= fitz.Rect(line["bbox"])
        items.extend(next(_segments(line, []), []))
    if not 4 <= len(items) <= 200:
        raise ValueError("Outside inline bounds")
    size = max(g.size for g in items)
    base = next(g.y for g in items if g.size == size)
    if not 5 <= size <= 18:
        raise ValueError("Outside body size")
    if any(len(g.value) != 1 or (ord(g.value) < 32 and g.value != "\x02") for g in items):
        raise ValueError("Unresolved source character")
    levels = "".join(_level(g, base, size) or "." for g in items)
    for i, (a, b) in enumerate(zip(items, items[1:])):
        if levels[i:i+2] != "^_" and not -.1 < (b.x - a.end) / size < .95:
            raise ValueError("Overlapping or separated columns")
    corrected = _symbols(page, items, levels, display)
    parts = _scripts(corrected, levels, base, size)
    chars = []
    for i, (g, part) in enumerate(zip(items, parts)):
        if i and (g.space_before or (levels[i] == "." and levels[i-1] == "_"
                                    and g.x - items[i-1].end > .16 * size and (g.value.isalpha() or g.value == "("))):
            part = " " + part
        chars.extend({"c": c, "bbox": g.bounds} for c in part)
    text = "".join(c["c"] for c in chars)
    return dict(lines[0], bbox=tuple(area), verified_prose=True, spans=[
        dict(lines[0]["spans"][0], bbox=tuple(area), size=size, text=text, chars=chars)
    ])


def _changes(page, data: dict) -> dict:
    result = {}
    if any("7→" in _source(line) for b in data.get("blocks", ()) for line in b.get("lines", ())):
        from .inline_mapping_rows import mapping_rows

        for parts, converted in mapping_rows(page, data["blocks"], _source):
            key = _key(parts[0])
            result[key] = (list(map(_key, parts)), converted) if key not in result else None
    budget = 40
    display = None
    for block in data.get("blocks", ()):
        lines = block.get("lines", ())
        i = 0
        while i < len(lines):
            start = i
            i += 1
            text = _source(lines[start])
            if not _TRIGGER.search(text):
                continue
            while i < min(len(lines), start + 3) and _UPPER.search(text):
                tail = _source(lines[i])
                if not re.match(r"[−-]\d", tail):
                    break
                text += tail
                i += 1
            prose = len(re.findall(r"[A-Za-z]{2,}", text)) >= 2
            if ((not prose and not ("¼" in text and "þ" in text and text.endswith("."))) or re.search(r"[$\\|{}_^]", text)
                    or _UPPER.search(text) or len(text) > 300):
                continue
            cost = sum(c in _SIGNS or c in "=;" for c in text)
            if cost > 10 or budget < cost:
                continue
            budget -= cost
            parts = lines[start:i]
            try:
                if display is None:
                    with PAGE_GEOMETRY_LOCK:
                        display = page.get_displaylist(annots=False)
                converted = _inline(page, parts, display)
            except _ERRORS:
                continue
            key = _key(lines[start])
            result[key] = (list(map(_key, parts)), converted) if key not in result else None
    return result


def _operators_only(keys: list[tuple], converted: dict) -> bool:
    # Bibliography entries may contain notes, but must not gain formatting,
    # reordered text or merged lines. Each sign has already passed the ink test.
    before = " ".join(keys[0][1].split())
    after = " ".join(_source(converted).split())
    return (len(keys) == 1 and "¼" in before and len(before) == len(after)
            and all(a == b or (a, b) in {("¼", "="), ("=", "/")} for a, b in zip(before, after)))


def inline_measurements(page, blocks: list[dict], *, raw: bool = False, operators_only: bool = False) -> list[dict]:
    """Leave the shared page dictionary and every unproven line untouched."""
    try:
        trigger = (lambda text: "¼" in text) if operators_only else _INLINE_TRIGGER.search
        if not any(trigger(_source(line)) for b in blocks for line in b.get("lines", ())):
            return blocks
        if raw:
            data = {"blocks": blocks}
        else:
            import fitz

            data = get_pdf_text(page, "rawdict", flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
        changes = _changes(page, data)
        if not changes:
            return blocks
        out = []
        for block in blocks:
            lines = block.get("lines", ())
            merged = []
            i = 0
            while i < len(lines):
                change = changes.get(_key(lines[i]))
                if change:
                    keys, converted = change
                    if (list(map(_key, lines[i:i+len(keys)])) == keys
                            and (not operators_only or _operators_only(keys, converted))):
                        merged.append(converted)
                        i += len(keys)
                        continue
                merged.append(lines[i])
                i += 1
            out.append(dict(block, lines=merged) if merged else block)
        return out
    except _ERRORS:
        return blocks
