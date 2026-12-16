"""Use the printed baseline and gaps when numeric tokens cross PDF font runs."""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right

from .pdf_math_geometry import styled_span_text
from .pdf_script_runs import prose_relation


_NUMBER = re.compile(
    r"(?i:\bfig(?:ure)?\.?) \d{1,3}[A-Za-z]\b|"
    r"(?<![\w.])\d+(?:\.\d+)?[eE][+−-]\d{1,3}(?!\w|\.\d)"
    r"(?: \((?:Figure|Table) \d{1,3}[a-z]?\))?|"
    r"(?<!\d)\d+(?:[.×–]\d+)+(?:[fpnµμmkMG]?(?:s|Hz|V|W|A|J|m|g)(?!\w))?|(?<!\w)\d+[kK](?!\w)"
)
_SIGNED_EXPONENT = re.compile(r"[+−-]\d{1,3}")
_TEX_NUMBER_FONT = re.compile(r"(?:[A-Z]{6}\+)?CMR\d+")


def _gap(left: dict, right: dict) -> tuple[float, float, float] | None:
    """Return baseline displacement in ems and font sizes for horizontally adjacent runs."""
    if not (left.get("origin") and right.get("origin") and left.get("bbox") and right.get("bbox")):
        return None
    size, other = float(left.get("size") or 0), float(right.get("size") or 0)
    if min(size, other) <= 0 or abs(right["bbox"][0] - left["bbox"][2]) > 0.06 * size:
        return None
    return (right["origin"][1] - left["origin"][1]) / size, size, other


def _level(left: dict, right: dict) -> bool:
    gap = _gap(left, right)
    return bool(gap and abs(gap[0]) <= 0.05 and min(gap[1:]) >= max(gap[1:]) * 0.9)


def raised_note_number(base: dict, marker: dict, value: str) -> bool:
    """Confirm a compact superscript marker immediately after a printed stop."""
    if not re.fullmatch(r"[1-9]\d?", value) or not (marker.get("flags", 0) & 1):
        return False
    gap = _gap(base, marker)
    return bool(gap and -0.70 <= gap[0] <= -0.16 and 0.48 <= gap[2] / gap[1] <= 0.86)


def _numeric_joins(spans: list[dict], parts: list[str]) -> set[int]:
    # A separator on a different baseline or across a real gap must not
    # connect either side of the token. Explicit source spaces stay intact.
    offsets, pos = [], 0
    for part in parts:
        offsets.append(pos)
        pos += len(part)
    joins = set()
    for match in _NUMBER.finditer("".join(parts)):
        start, end = bisect_right(offsets, match.start()), bisect_left(offsets, match.end())
        boundaries = range(start, end)
        if all(_level(spans[i - 1], spans[i]) for i in boundaries):
            joins.update(boundaries)
    # A sentence-ending dot in a separate font run belongs to the
    # preceding number. Keep a raised note marker out of the decimal.
    for i in range(1, len(parts) - 1):
        if (parts[i] == "." and parts[i - 1][-1:].isdigit() and _level(spans[i - 1], spans[i])
                and raised_note_number(spans[i], spans[i + 1], parts[i + 1])):
            joins.add(i)
    return joins


def _ligature_joins(spans: list[dict], parts: list[str]) -> set[int]:
    # A ligature may have a font of its own. Only restore a touching
    # letter boundary. Never remove a printed space or merge a script.
    size = max(float(span.get("size") or 0) for span in spans)
    joins = set()
    for i, part in enumerate(parts):
        if float(spans[i].get("size") or 0) < size * 0.9 or len(part) != 1 or not "\ufb00" <= part <= "\ufb06":
            continue
        if i and re.search(r"[A-Za-z]$", parts[i - 1]) and _level(spans[i - 1], spans[i]):
            joins.add(i)
        if i + 1 < len(parts) and re.match(r"[A-Za-z]", parts[i + 1]) and _level(spans[i], spans[i + 1]):
            joins.add(i + 1)
    return joins


def _script(spans: list[dict], start: int) -> tuple[int, str, str] | None:
    gap = _gap(spans[start - 1], spans[start])
    if not gap or not 0.12 <= abs(gap[0]) <= 0.75 or gap[2] > gap[1] * 0.88:
        return None
    end = start + 1
    while end < len(spans) and spans[end]["text"].strip() and _level(spans[end - 1], spans[end]):
        if end - start >= 6:
            return None
        end += 1
    glyphs = "".join(s["text"] for s in spans[start:end])
    if not re.fullmatch(r"[+−-]?[A-Za-z0-9]{1,5}", glyphs):
        return None
    return end, "^" if gap[0] < 0 else "_", glyphs


def _tex_power(spans: list[dict], start: int, end: int, glyphs: str) -> bool:
    """An isolated TeX base and superscript run, not a note after ordinary prose."""
    base = spans[start - 1]
    return (
        base["text"].strip() == "10"
        and bool(re.fullmatch(r"[0-9]{1,3}", glyphs))
        and all(_TEX_NUMBER_FONT.fullmatch(s.get("font") or "") for s in spans[start - 1:end])
        and all((s.get("flags") or 0) & 1 for s in spans[start:end])
        and not ((base.get("flags") or 0) & 1)
    )


_VARIABLE_FONT = re.compile(r"(?:[A-Z]{6}\+)?CMMI\d+")
_SUBSCRIPT = re.compile(r"[A-Za-z0-9]{1,6}(?:,[A-Za-z0-9]{1,2})?")
_ASSIGNMENT = re.compile(r"\s*=\s*[+−-]?\d+(?:\.\d+)?(?![\w.])")


def assigned_subscripts(spans: list[dict], values: list[str]) -> dict[int, tuple[int, str]]:
    """Require a touching lower run and a full-size numeric assignment on the same line."""
    result = {}
    if len(values) < 3 or not any("=" in v for v in values):
        return result
    # Work backwards so a chain can only inherit a confirmed assignment.
    for i in range(len(values) - 3, -1, -1):
        value = values[i]
        if (not re.fullmatch(r"[,;:(\s]*[A-Za-z]", value) or not _VARIABLE_FONT.fullmatch(spans[i].get("font") or "")
                or spans[i].get("flags", 0) & 1):
            continue
        gap = _gap(spans[i], spans[i + 1])
        if not gap or not .12 <= gap[0] <= .45 or not .50 <= gap[2] / gap[1] <= .84:
            continue
        end = i + 2
        while end < len(spans) and end <= i + 4 and _level(spans[end - 1], spans[end]):
            end += 1
        if end == len(spans) or end > i + 4:
            continue
        if not _ASSIGNMENT.match(values[end]) and not (
            values[end].strip() == "=" and end + 1 in result and _gap(spans[end], spans[end + 1])
        ):
            continue
        size = gap[1]
        script = "".join(values[i+1:end])
        if (not _SUBSCRIPT.fullmatch(script) or not _gap(spans[end-1], spans[end])
                or any(s.get("flags", 0) & 1 or abs(s["origin"][1] - spans[i+1]["origin"][1]) > .05 * size
                       or not .50 <= s["size"] / size <= .84 for s in spans[i+1:end])
                or not .94 <= spans[end]["size"] / size <= 1.06):
            continue
        # A synthesized leading space can start at the previous run's
        # origin. In that case verify the printed equals sign when present.
        equal = spans[end]
        offset = len(values[end]) - len(values[end].lstrip())
        chars = equal.get("chars") or []
        if offset < len(chars) and chars[offset].get("c") == "=":
            baseline = chars[offset]["origin"][1]
            tolerance = .07
        else:
            baseline = equal["origin"][1]
            tolerance = .24 if offset else .07
        if abs(baseline - spans[i]["origin"][1]) <= tolerance * size:
            result[i] = (end, script)
    return result


def assigned_powers(
    spans: list[dict], values: list[str], assignments: dict[int, tuple[int, str]],
) -> dict[int, tuple[str, str]]:
    """Only an isolated italic variable attached above the assigned integer."""
    powers = {}
    for start, (end, _) in assignments.items():
        if end + 1 == len(values):
            continue
        rhs, exponent = values[end:end + 2]
        match = re.fullmatch(r"\s*=\s*(\d{1,6})", rhs)
        if not match or not re.fullmatch(r"[A-Za-z]", exponent):
            continue
        mark = spans[end + 1]
        gap = _gap(spans[end], mark)
        if not (gap and -.7 <= gap[0] <= -.2 and .5 <= gap[2] / gap[1] <= .84
                and -.65 <= (mark["origin"][1] - spans[start]["origin"][1]) / gap[1] <= -.20
                and mark.get("flags", 0) & 1 and _VARIABLE_FONT.fullmatch(mark.get("font") or "")):
            continue
        if end + 2 < len(values) and not re.match(r"[\s.,;:)]", values[end + 2]):
            continue
        powers[end] = (match[1], exponent)
    return powers


def printed_power(spans: list[dict], start: int, base: str) -> tuple[int, str] | None:
    """Share the exact same geometry checks between conversion and PDF lookup."""
    if not re.search(r"(?<![\w.])10$", base):
        return None
    script = _script(spans, start)
    if not script:
        return None
    end, kind, glyphs = script
    if kind == "^" and (_SIGNED_EXPONENT.fullmatch(glyphs) or _tex_power(spans, start, end, glyphs)):
        return end, glyphs.replace("−", "-")
    return None


def line_text(spans: list[dict], *, table: bool = False, prose: bool = False) -> str:
    """Preserve source spaces in cells and repair only confirmed numeric boundaries in prose."""
    spans = [s for s in spans if s.get("text")]
    parts = [s["text"] if table else styled_span_text(s, inline=True) for s in spans]
    if len(parts) <= 1:
        return "".join(parts).strip()
    if prose and not table and (relation := prose_relation(spans)):
        before = spans[:relation.start]
        # A font switch inside a hyphenated term is not a word break.
        for i in reversed(range(1, len(before))):
            if (re.search(r"[A-Za-z]-$", before[i - 1]["text"]) and len(before[i]["text"]) == 1
                    and before[i]["text"].isalpha() and _level(before[i - 1], before[i])):
                before[i - 1:i + 1] = [dict(before[i - 1], text=before[i - 1]["text"] + before[i]["text"])]
        prefix = line_text(before, prose=True)
        suffix = line_text(spans[relation.end:], prose=True)
        return prefix + relation.tex + suffix
    joins = set() if table else _numeric_joins(spans, parts)
    if prose and not table:
        joins.update(_ligature_joins(spans, parts))
    assignments = assigned_subscripts(spans, parts) if prose and not table else {}
    powers = assigned_powers(spans, parts, assignments)
    rendered: list[str] = []
    i = 0
    while i < len(parts):
        value = parts[i]
        if i in powers:
            number, exponent = powers[i]
            rendered.append(value[:-len(number)] + "$" + number + "^{" + exponent + "}$")
            i += 2
            continue
        if i in assignments:
            i, subscript = assignments[i]
            rendered.append(value[:-1] + "$" + value[-1] + "_{" + subscript + "}$")
            continue
        if rendered and parts[i - 1][-1].isalnum() and (table or rendered[-1].endswith("10")):
            power = printed_power(spans, i, rendered[-1])
            if power:
                i, exponent = power
                rendered[-1] = rendered[-1][:-2] + "$10^{" + exponent + "}$"
                continue
            script = _script(spans, i) if table else None
            if script:
                end, kind, glyphs = script
                rendered[-1] += f"${{}}{kind}{{{glyphs}}}$"
                i = end
                continue
        if i in joins or (rendered and rendered[-1].endswith("}$") and value[0] in ".,;:，。"):
            rendered[-1] += value
        elif value.strip() or table:
            rendered.append(value)
        i += 1
    return ("" if table else " ").join(rendered).strip()
