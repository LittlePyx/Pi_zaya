"""Physical scopes for a paper and separately numbered supplementary bibliographies."""
from __future__ import annotations

import re
from dataclasses import dataclass

PAGE = re.compile(r"(?im)^[ \t]*<!--\s*kb_page:\s*(\d+)\s*-->[ \t]*$")
HEADING = re.compile(
    r"(?im)^#{1,6}[ \t]+(?:r[ \t]*eferences?(?:[ \t]+and[ \t]+(?:notes|links))?|b[ \t]*ibliography|参考文献)[ \t]*[:：]?[ \t]*$"
)
_SUPPLEMENT = r"(?:supplement(?:ary|al)?(?:[ \t]+(?:materials?|information|data|appendix))?|appendi(?:x|ces)|annex|补充材料|附录)"
SUPPLEMENT_HEADING = re.compile(
    rf"(?im)^#{{1,6}}[ \t]+(?:(?:\d+(?:\.\d+)*|[A-Z])[.)]?[ \t]+)?{_SUPPLEMENT}(?=$|[ \t:：.、-])"
)
_SUPPLEMENT_REFS = re.compile(rf"(?im)^#{{1,6}}[ \t]+{_SUPPLEMENT}[ \t]+references?[ \t]*$")
_NUMBER = re.compile(r"(?m)^[ \t]*(?:\[(\d{1,4})\]|(\d{1,4})[.)])[ \t]+\S")
_SPLIT_CAPS = re.compile(
    r"(?im)^(#{1,6}[ \t]+(?:(?:\d+(?:\.\d+)*|[A-Z])[.)]?[ \t]+)?)"
    r"(R[ \t]+EFERENCES|B[ \t]+IBLIOGRAPHY|A[ \t]+PPENDIX|S[ \t]+UPPLEMENTARY|S[ \t]+UPPLEMENTAL)\b"
)
_BYLINE = re.compile(r"(?:\b[A-Z]\.[ \t]*){1,4}[\w'’.-]+,\s*\d+(?:,\d+)*\s+")


def normalize_headings(text: str) -> str:
    """Repair only split small capitals in standalone Markdown headings."""
    def join(m: re.Match) -> str:
        word = "".join(m[2].split()).capitalize()
        return m[1] + word

    return _SPLIT_CAPS.sub(join, text)


_FENCE = re.compile(r"^[ ]{0,3}(\x60{3,}|~{3,})(.*)$")


def _without_examples(text: str) -> str:
    """Ignore headings and numerical examples in code without shifting line numbers."""
    if "\x60" * 3 not in text and "~~~" not in text:
        return text
    fence = ""
    lines = text.split("\n")
    for i, line in enumerate(lines):
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
        elif marker:
            fence = marker[1]
        else:
            continue
        lines[i] = ""
    return "\n".join(lines)


_FIGURE_LINK = re.compile(r"!\[fig(?:ure)?\.?\s+([Ss]?\d{1,4}[a-z]?)\]\([^)]+\)", re.I)
_FIGURE_LABEL = re.compile(r"^[_*]{0,2}fig(?:ure)?\.?\s+([Ss]?\d{1,4}[a-z]?)\s*[.:|]", re.I)


def numbered_lines(lines: list[str]) -> list[str]:
    """Exclude a labelled float from numbered entries without moving page or line boundaries."""
    pending = ""
    result = []
    for line in lines:
        text = line.strip()
        if image := _FIGURE_LINK.fullmatch(text):
            pending = image[1].casefold()
            line = ""
        elif text and pending:
            if (label := _FIGURE_LABEL.match(text)) and label[1].casefold() == pending:
                line = ""
            pending = ""
        result.append(line)
    return result


def publisher_byline(value: str) -> bool:
    """Affiliation indices in a long author list, not a bibliographic continuation."""
    return len(_BYLINE.findall(value[:550])) >= 3


def _number(match: re.Match) -> int:
    return int(match[1] or match[2])


@dataclass(frozen=True)
class ReferenceScope:
    key: str
    text: str
    line: int
    page: int
    last_page: int
    shared_start: bool = False


def reference_scopes(md: str) -> list[ReferenceScope]:
    """Split only at a real second bibliography. Keep continuing lists together."""
    text = normalize_headings(_without_examples((md or "").replace("\r\n", "\n").replace("\r", "\n")))
    heads = sorted([*HEADING.finditer(text), *_SUPPLEMENT_REFS.finditer(text)], key=lambda m: m.start())
    if len(heads) < 2:
        return [ReferenceScope("main", _SUPPLEMENT_REFS.sub("## References", text), 1, 0, 0)]
    starts = [0]
    for prev, head in zip(heads, heads[1:]):
        between = text[prev.end():head.start()]
        split = SUPPLEMENT_HEADING.search(between)
        direct = _SUPPLEMENT_REFS.fullmatch(head[0])
        # Pages often repeat the running heading. Also keep publishers'
        # continuously numbered lists following an Online Methods section.
        if not (split or direct):
            continue
        previous = [_number(m) for m in _NUMBER.finditer(between[:split.start()] if split else between)]
        following = _NUMBER.search(text, head.end(), min(len(text), head.end() + 4096))
        if previous and following and _number(following) > max(previous) and not direct:
            continue
        boundary = prev.end() + split.start() if split else head.start()
        starts.append(boundary)
    starts.append(len(text))
    scopes: list[ReferenceScope] = []
    line, initial, shared = 1, 0, False
    for i, (a, b) in enumerate(zip(starts, starts[1:])):
        part = text[a:b]
        markers = list(PAGE.finditer(part))
        end = int(markers[-1][1]) if markers else initial
        # A marker immediately before the supplement belongs to its body.
        # If text precedes the heading on that page, the page alone is ambiguous.
        boundary = markers[-1].end() if markers else 0
        next_shared = bool(end and part[boundary:].strip())
        last = end
        if i < len(starts) - 2 and markers and not next_shared:
            last = int(markers[-2][1]) if len(markers) > 1 else initial
        scopes.append(ReferenceScope(
            f"supplement_{i}" if i else "main", _SUPPLEMENT_REFS.sub("## References", part),
            line, initial, last, shared,
        ))
        line += part.count("\n")
        initial, shared = end, next_shared
    return scopes


def scope_for_page(scopes: list[ReferenceScope], page: int | None) -> ReferenceScope | None:
    """A shared physical page alone cannot disambiguate duplicate numbers."""
    if not page or len(scopes) < 2:
        return scopes[0]
    if any(not group.page for group in scopes[1:]):
        return None
    for group in reversed(scopes[1:]):
        if group.page and page >= group.page:
            if (group.shared_start and page == group.page) or (group.last_page and page > group.last_page):
                return None
            return group
    return scopes[0]


def reference_rows(document: dict, *, page: int | None = None, scope: str = "") -> dict:
    """Never use a main-document number to fill a missing supplementary entry."""
    groups = document.get("supplementary_sections") or []
    if not scope and page:
        if any(not s.get("start_page") for s in groups):
            return {}
        for s in reversed(groups):
            start = int(s.get("start_page") or 0)
            if start and page >= start:
                end = int(s.get("end_page") or 0)
                if (s.get("shared_start") and page == start) or (end and page > end):
                    return {}
                scope = str(s.get("scope") or "")
                break
    if scope and scope != "main":
        return next((s["refs"] for s in groups if s.get("scope") == scope), {})
    return document.get("refs") or {}
