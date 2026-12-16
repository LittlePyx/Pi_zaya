"""Resolve printed scripts before turning font spans into Markdown."""
from __future__ import annotations

import re
from typing import NamedTuple

from .formula_markdown import GREEK_TO_LATEX


_SYMBOLS = {"∝": r"\propto", "≈": r"\approx", "=": "="}
_POWER = re.compile(r"[+−-][0-9]{1,3}(?:\.[0-9]{1,3})?[α-ω]?")
_VARIABLE = re.compile(r"[A-Za-z]")


def _adjacent(a: dict, b: dict, size: float, limit: float = .10) -> bool:
    if not a.get("bbox") or not b.get("bbox"):
        return False
    return -.06 <= (b["bbox"][0] - a["bbox"][2]) / size <= limit


def signed_exponent_end(spans: list[dict], start: int) -> int | None:
    """Require a complete raised run on one baseline, including the sign."""
    if not 0 < start < len(spans) or spans[start].get("text", "")[:1] not in {"−", "+", "-"}:
        return None
    base, first = spans[start - 1:start + 1]
    size = base.get("size") or 0
    small = first.get("size") or 0
    if (size <= 0 or not .48 <= small / size <= .88 or not base.get("origin") or not first.get("origin")
            or not .16 <= (base["origin"][1] - first["origin"][1]) / size <= .75
            or not _adjacent(base, first, size) or not re.search(r"[A-Za-z0-9α-ωΑ-Ω)]$", base.get("text", ""))):
        return None
    end = start + 1
    while end < len(spans) and (spans[end].get("size") or 0) < size * .9:
        fragment = spans[end]
        if (end - start >= 9 or not fragment.get("origin")
                or not .95 <= (fragment.get("size") or 0) / small <= 1.05
                or abs(fragment["origin"][1] - first["origin"][1]) > .05 * small
                or not _adjacent(spans[end - 1], fragment, small)):
            return None
        end += 1
    value = "".join(span["text"] for span in spans[start:end])
    return end if _POWER.fullmatch(value) else None


class InlineRelation(NamedTuple):
    start: int
    end: int
    tex: str


def _symbol(value: str) -> str:
    return r"\ell" if value == "ℓ" else GREEK_TO_LATEX.get(value, value)


def prose_relation(spans: list[dict]) -> InlineRelation | None:
    """Recognize a small parenthesized relation between two stretches of prose.

    Only one level of scripts is allowed. Require the brackets, operator and
    variables to share a baseline and all glyphs to occur in reading order.
    """
    if len(spans) < 7:
        return None
    values = [s.get("text") or "" for s in spans]
    if not any(v in _SYMBOLS for v in values):
        return None
    left = [i for i, v in enumerate(values) if v.endswith("(")]
    right = [i for i, v in enumerate(values) if v.startswith(")")]
    if len(left) != 1 or len(right) != 1:
        return None
    start, end = left[0] + 1, right[0]
    if not 5 <= end - start <= 16:
        return None
    for context in ("".join(values[:start]), "".join(values[end:])):
        if len(re.findall(r"[A-Za-z]{2,}", context)) < 2 or re.search(r"[$\\=∝≈_^{}]", context):
            return None
    anchor = spans[start - 1]
    size = anchor.get("size") or 0
    if size <= 0 or not all(s.get("origin") for s in spans[start - 1:end + 1]):
        return None

    def aligned(s: dict) -> bool:
        return (.95 <= (s.get("size") or 0) / size <= 1.05
                and abs(s["origin"][1] - anchor["origin"][1]) < .06 * size)

    if not aligned(spans[end]) or not _adjacent(spans[end - 1], spans[end], size, .25):
        return None
    parts = []
    operator = raised = lowered = False
    i = start
    while i < end:
        value = values[i]
        around_operator = value in _SYMBOLS or values[i - 1] in _SYMBOLS
        if not aligned(spans[i]) or not _adjacent(spans[i - 1], spans[i], size, .75 if around_operator else .2):
            return None
        if value in _SYMBOLS and not operator and i not in {start, end - 1}:
            parts.append(" " + _SYMBOLS[value] + " ")
            operator = True
            i += 1
            continue
        if not _VARIABLE.fullmatch(value) or re.search(r"CMSY\d+$", spans[i].get("font", "")):
            return None
        parts.append(value)
        i += 1
        if stop := signed_exponent_end(spans, i):
            power = "".join(values[i:stop]).replace("−", "-")
            parts.append("^{" + "".join(map(_symbol, power)) + "}")
            i = stop
            raised = True
        elif (.48 <= (spans[i].get("size") or 0) / size <= .88
              and .12 <= (spans[i]["origin"][1] - anchor["origin"][1]) / size <= .45
              and _adjacent(spans[i - 1], spans[i], size) and re.fullmatch(r"[A-Za-zℓ0-9]", values[i])):
            parts.append("_{" + _symbol(values[i]) + "}")
            i += 1
            lowered = True
    if operator and raised and lowered:
        return InlineRelation(start, end, "$" + "".join(parts) + "$")
    return None
