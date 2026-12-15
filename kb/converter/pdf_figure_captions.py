"""Collapse converter copies of one printed caption without merging the panels."""

from __future__ import annotations

import re
from collections import Counter, defaultdict

from kb.pdf_page_access import get_pdf_text

from .text_utils import LIGATURES

_PAGE = re.compile(r"<!--\s*kb_page:\s*([1-9]\d{0,5})\s*-->")
_IMAGE = re.compile(r"!\[Figure (\d{1,4})\]\(\./assets/page_(\d+)_fig_\d+\.png\)")
_CAPTION = re.compile(r"\*\*Figure (\d{1,4})\.\*\* (.+)")
_LIGATURES = str.maketrans(LIGATURES)
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


def _tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+|\S", text)


def _same_caption(number: str, owner: str, copies: list[str], raw: str) -> bool:
    """Require one printed occurrence of the entire numbered caption."""
    body = owner.removeprefix("| ")
    if len(body.strip()) < 60:
        return False
    full = _tokens(body)
    joined = "".join(full)
    numbers = re.findall(r"\d+(?:[.,]\d+)*", body)
    for value in copies:
        other = value.removeprefix("| ")
        if len(other.strip()) < 36 or any(ch in other for ch in ("![", "](", "<", "$", "|")):
            return False
        # Font boundaries can add spaces. Only the retained text may define
        # word breaks, and those must also match the printed source below.
        part = _tokens(other)
        if joined == "".join(part):
            if numbers != re.findall(r"\d+(?:[.,]\d+)*", other):
                return False
            continue
        # A panel may repeat the opening words. Do not treat a complete
        # sentence, number, sign or symbol as a truncated line of prose.
        if not part or len(part) >= len(full) or full[:len(part)] != part:
            return False
        if not other[-1].isalpha() or not full[len(part)][0].isalpha():
            return False

    sep = r"[ \t]*\|" if any(s.startswith("| ") for s in copies) else r"(?:[ \t]*\||[.:])"
    label = rf"(?m)^[ \t]*(?:Figure|Fig\.)[ \t]+{number}{sep}[ \t]*"
    if len(re.findall(label, raw)) != 1:
        return False
    # The PDF can wrap a word at the end of a printed line. This is a
    # comparison only. Keep the actual text under the numbered panel.
    raw = raw.translate(_LIGATURES)
    for source in (raw, re.sub(r"(?<=[A-Za-z]{2})-[ \t]*\r?\n(?=[a-z]{2})", "", raw)):
        start = re.search(label, source)
        if not start or _tokens(source[start.end():])[:len(full)] != full:
            continue
        compact = "".join(source.split())
        if all(compact.count("".join(c.removeprefix("| ").split())) == 1 for c in copies):
            return True
    return False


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
        if source is None:
            try:
                source = get_pdf_text(document[page - 1], "text")
            except Exception:
                return set()
        if not _same_caption(number, copies[keep], list(copies.values()), source):
            continue
        remove.update(i for i in copies if i != keep)
    return remove


def collapse_pdf_caption_copies(text: str, document) -> str:
    """Apply only to generated Markdown, with its original PDF still open."""
    if text.count("**Figure ") < 2 or "![Figure " not in text:
        return text
    # Match only outside fences and display math. Preserve original delimiters
    # and line endings, including on pages with unrelated equations.
    lines = text.splitlines(keepends=True)
    starts: list[tuple[int, int]] = []
    blocked: set[int] = set()
    visible = lines.copy()
    page = 0
    fence = ""
    math = False
    for i, line in enumerate(lines):
        if match := _PAGE.fullmatch(line.strip()):
            page = int(match[1])
            starts.append((i, page))
            if math or fence:
                blocked.add(page)
        if math:
            visible[i] = "\0"
        if match := _FENCE.match(line):
            blocked.add(page)
            if not fence:
                fence = match[1]
            elif line.strip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = ""
        elif not fence and "$$" in line:
            visible[i] = "\0"
            if line.count("$$") % 2:
                math = not math
    counts = Counter(number for _, number in starts)
    remove: set[int] = set()
    for pos, (start, number) in enumerate(starts):
        if number in blocked or counts[number] != 1:
            continue
        end = starts[pos + 1][0] if pos + 1 < len(starts) else len(lines)
        for i in _page_copies(visible[start:end], number, document):
            remove.add(start + i)
            if start + i + 1 < end and not lines[start + i + 1].strip():
                remove.add(start + i + 1)
    if not remove:
        return text
    output = "".join(line for i, line in enumerate(lines) if i not in remove)
    if len(lines) - 1 in remove:
        # Do not turn the blank line before a terminal copy into a new suffix.
        return output.rstrip("\r\n") + text[len(text.rstrip("\r\n")):]
    return output
