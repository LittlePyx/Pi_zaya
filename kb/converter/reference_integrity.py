"""Keep the physical source of non-bibliographic evidence during reference cleanup."""

from __future__ import annotations

import re
from collections import Counter


_PAGE = re.compile(r"<!--\s*kb_page:\s*(\d+)\s*-->", re.I)
_IMAGE = re.compile(r"!\[[^\]]*\]\(([^)]+)\)")
_BODY_OBJECT = re.compile(
    r"^(?:\|.*\||<table\b|<img\b|(?:[*_]{0,2}\s*)"
    r"(?:fig(?:ure)?\.?|table|图|表)\s*(?:[A-Z]?\d+[a-z]?|[IVXLCM]+)\b)", re.I,
)
_STRONG_TITLE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+|abstract\b|introduction\b|background\b|"
    r"related\s+work\b|method(?:s|ology)?\b|experiment(?:s|al)?\b|results?\b|"
    r"discussion\b|conclusions?\b|challenges?\b|outlooks?\b|future\s+work\b|"
    r"acknowledg(?:e)?ments?\b|conflict\s+of\s+interest\b|keywords?\b|"
    r"appendix\b|appendices\b|supplementary\b|supplemental\b|annex\b)", re.I,
)


def include_boundary_markers(lines: list[str], index: int, start: int) -> int:
    """Markers directly above an appendix belong to it, even across empty pages."""
    boundary = max(index, start)
    for i in range(boundary - 1, start - 1, -1):
        value = lines[i].strip()
        if not value:
            continue
        if not _PAGE.fullmatch(value):
            break
        boundary = i
    return boundary


def has_body_object(lines: list[str]) -> bool:
    return any(_IMAGE.search(line) or _BODY_OBJECT.match(line.strip()) for line in lines)


def _protected_objects(text: str, *, paged: bool) -> Counter[tuple[str, int, str]]:
    objects: Counter[tuple[str, int, str]] = Counter()
    pieces = _PAGE.split(text)
    for i in range(0, len(pieces), 2):
        page = int(pieces[i - 1]) if i and paged else 0
        for line in pieces[i].splitlines():
            line = line.strip()
            for raw in _IMAGE.findall(line):
                target = raw.strip()
                if target.startswith("<") and ">" in target:
                    target = target[1 : target.index(">")].strip()
                else:
                    target = re.split(r"\s+[\"']", target, maxsplit=1)[0]
                if target:
                    objects["image_links_dropped", page, target] += 1
            if _BODY_OBJECT.match(line):
                objects["body_objects_dropped", page, " ".join(line.split())] += 1
            heading = re.match(r"^#{1,6}\s+(.+)$", line)
            if heading and _STRONG_TITLE.match(heading[1]):
                objects["body_headings_dropped", page, " ".join(heading[1].lower().split())] += 1
    return objects


def reference_recovery_regression_reasons(before: str, candidate: str) -> list[str]:
    """Allow recovered pages, never a lost marker, reordered page or displaced figure."""
    previous = [int(n) for n in _PAGE.findall(before)]
    updated = [int(n) for n in _PAGE.findall(candidate)]
    reasons = []
    if not set(previous).issubset(updated):
        reasons.append("page_markers_dropped")
    if updated != sorted(set(updated)):
        reasons.append("page_marker_sequence_regressed")
    missing = _protected_objects(before, paged=bool(previous)) - _protected_objects(candidate, paged=bool(previous))
    reasons.extend(dict.fromkeys(reason for reason, _, _ in missing))
    return reasons
