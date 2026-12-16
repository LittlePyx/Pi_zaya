"""Literal equation identifiers in direct requests. A.2, 2a and 2 are different tags."""
from __future__ import annotations

import re


_TAG = r"(?:[A-Za-z]\.)?[1-9]\d{0,3}[a-zA-Z]?(?![a-zA-Z0-9]|\.\d)"
_ITEM = rf"(?:[（(]\s*{_TAG}\s*[)）]|{_TAG})"
_LIST = re.compile(
    rf"(?i)(?:\b(?:equations?|eqs?\.?|formulas?)|公式|方程|等式)\s*"
    rf"({_ITEM}(?:\s*(?:and\b|与|和|及|,|，|、)\s*{_ITEM}){{0,3}})"
)


def requested_equation_tags(prompt: str) -> set[str]:
    """Keep the printed appendix and subnumber distinct even on the same page."""
    return {item.casefold() for group in _LIST.finditer(prompt)
            for item in re.findall(_TAG, group[1])}


def matches_equation_tag(block: dict, raw: str, tags: set[str]) -> bool:
    from .source_blocks import extract_equation_number

    if block.get("kind") != "equation":
        return False
    tag = str(block.get("equation_tag") or "").strip()
    if not tag:
        tag = str(extract_equation_number(raw) or "")
    return tag.casefold() in tags
