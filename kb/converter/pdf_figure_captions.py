"""Collapse converter copies of one printed caption without merging the panels."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

_PAGE = re.compile(r"<!--\s*kb_page:\s*([1-9]\d{0,5})\s*-->")
_IMAGE = re.compile(r"!\[Figure (\d{1,4})\]\(\./assets/page_(\d+)_fig_\d+\.png\)")
_CAPTION = re.compile(r"\*\*Figure (\d{1,4})\.\*\* (.+)")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def _page_copies(lines: list[str], page: int, document) -> set[int]:
    """Only the explicitly numbered panel can own a repeated paragraph."""
    captions: dict[str, dict[int, str]] = defaultdict(dict)
    images: dict[str, list[int]] = defaultdict(list)
    for i, line in enumerate(lines):
        value = line.rstrip("\r\n")
        if match := _IMAGE.fullmatch(value):
            if match[2] != str(page):
                return set()
            images[match[1]].append(i)
        elif match := _CAPTION.fullmatch(value):
            captions[match[1]][i] = match[2]

    remove: set[int] = set()
    source = None
    for number, copies in captions.items():
        if len(copies) < 2 or len(images[number]) != 1:
            continue
        owner = images[number][0]
        keep = next((i for i in copies if i > owner), None)
        if keep is None or any(s.strip() for s in lines[owner + 1:keep]):
            continue
        # A wrapped caption may have a different continuation.
        if any(lines[i - 1].strip() or (i + 1 < len(lines) and lines[i + 1].strip()) for i in copies):
            continue
        tails = copies.values()
        body = copies[keep].removeprefix("| ")
        if len(body) < 60 or any(t.removeprefix("| ") != body for t in tails):
            continue
        if any(token in body for token in ("![", "](", "<", "$$", "|")):
            continue
        if source is None:
            try:
                source = " ".join(document[page - 1].get_text("text").split())
            except Exception:
                return set()
        # Compare the whole case-sensitive text, including signs and numbers.
        # A pipe after the figure number is a separator only if printed there.
        sep = r" \| " if any(t.startswith("| ") for t in tails) else r"(?: [|] |[.:]? )"
        label = rf"\bFigure {number}{sep}"
        if source.count(body) != 1 or not re.search(label + re.escape(body) + r"(?= |$)", source):
            continue
        remove.update(i for i in copies if i != keep)
    return remove


def collapse_pdf_caption_copies(text: str, document) -> str:
    """Apply only to generated Markdown, with its original PDF still open."""
    if text.count("**Figure ") < 2 or "![Figure " not in text:
        return text
    # Keep original line endings. Exclude pages with code or display math,
    # including blocks that straddle a marker.
    lines = text.splitlines(keepends=True)
    starts: list[tuple[int, int]] = []
    blocked: set[int] = set()
    page = 0
    fence = ""
    math = False
    for i, line in enumerate(lines):
        if match := _PAGE.fullmatch(line.strip()):
            page = int(match[1])
            starts.append((i, page))
            if math or fence:
                blocked.add(page)
        if match := _FENCE.match(line):
            blocked.add(page)
            if not fence:
                fence = match[1]
            elif line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = ""
        elif not fence and "$$" in line:
            blocked.add(page)
            if line.count("$$") % 2:
                math = not math
    counts = Counter(number for _, number in starts)
    remove: set[int] = set()
    for pos, (start, number) in enumerate(starts):
        if number in blocked or counts[number] != 1:
            continue
        end = starts[pos + 1][0] if pos + 1 < len(starts) else len(lines)
        for i in _page_copies(lines[start:end], number, document):
            remove.add(start + i)
            if start + i + 1 < end and not lines[start + i + 1].strip():
                remove.add(start + i + 1)
    return "".join(line for i, line in enumerate(lines) if i not in remove) if remove else text
