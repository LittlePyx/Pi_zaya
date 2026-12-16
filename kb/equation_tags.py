"""Literal equation identifiers in direct requests. A.2, 2a and 2 are different tags."""
from __future__ import annotations

import re


_TAG = r"(?:[A-Za-z]\.)?[1-9]\d{0,3}[a-zA-Z]?(?![a-zA-Z0-9]|\.\d)"
_ITEM = rf"(?:[（(]\s*{_TAG}\s*[)）]|{_TAG})"
_LIST = re.compile(
    rf"(?i)(?:\b(?:equations?|(?:eq|eqn)s?\.?|formulas?)|公式|方程|等式|(?<![方模样形表范格算仪制])式(?=\s*[（(]))\s*"
    rf"({_ITEM}(?:\s*(?:and\b|与|和|及|,|，|、)\s*{_ITEM}){{0,3}})"
)


def requested_equation_tags(prompt: str) -> set[str]:
    """Keep the printed appendix and subnumber distinct even on the same page."""
    return {item.casefold() for group in _LIST.finditer(prompt)
            for item in re.findall(_TAG, group[1])}


_TEX_TAG = re.compile(rf"\\tag\*?\s*\{{\s*({_TAG})\s*\}}", re.I)
_END_TAG = re.compile(rf"(?<!\S)\(\s*({_TAG})\s*\)\s*(?:[$]{{1,2}}|\\\]|\\end\{{(?:equation|align)\*?\}})?\s*$")
_RELATION = re.compile(r"[=<>≈≡≤≥±]|\\(?:approx|sim|leq?|geq?|equiv|propto)\b")
_BARE_NUMBER = re.compile(r"^\(\s*([1-9]\d{0,3})\s*\)$")


def display_tag(text: str) -> str:
    """Read a display label, never an arbitrary argument or parenthesized citation."""
    if r"\tag" in text:
        labels = _TEX_TAG.findall(text)
        return labels[0] if len(labels) == 1 else ""
    if not text or not (match := _END_TAG.search(text)):
        return ""
    prefix, tag = text[:match.start()].rstrip(), match[1]
    if tag.isdigit() and 1800 <= int(tag) <= 2199:
        return ""
    if not prefix or not _RELATION.search(prefix):
        return ""
    return tag


def equation_number(text: str) -> int:
    """A direct question names its equation. A display must supply its own tag."""
    src = text.strip()
    if not src:
        return 0
    if " (" in src and src.endswith(")"):
        from .converter.measured_displays import estimate_tag

        if tag := estimate_tag(src):
            return int(tag) if tag.isdecimal() else 0
    if r"\tag" in src or src.startswith(("$$", r"\[", r"\begin{")):
        tag = display_tag(src)
    elif single := _BARE_NUMBER.fullmatch(src):
        tag = single[1] if not 1800 <= int(single[1]) <= 2199 else ""
    elif tags := requested_equation_tags(src):
        tag = next(iter(tags)) if len(tags) == 1 else ""
    else:
        tag = display_tag(src)
    return int(tag) if tag.isdecimal() else 0


def matches_equation_tag(block: dict, raw: str, tags: set[str]) -> bool:
    if block.get("kind") != "equation":
        return False
    tag = str(block.get("equation_tag") or "").strip()
    if not tag:
        tag = display_tag(raw) or str(equation_number(raw) or "")
    return tag.casefold() in tags
