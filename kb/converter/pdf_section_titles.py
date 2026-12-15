"""Recover existing subsection titles when both the PDF outline and the printed lines agree."""
from __future__ import annotations

from collections import Counter
import re
import unicodedata

from kb.pdf_page_access import get_pdf_text

_NUMBER = re.compile(r"(?:[1-9]\d{0,2}|[A-Z])(?:\.\d{1,3}){1,4}")
_SUBSECTION = re.compile(rf"^({_NUMBER.pattern})\.? +(\S.*)$")
_UNSAFE = re.compile(r"[\x60#*|\\$<>\[\]]|(?:\.\s*){3}|https?://")


def _compact(text: str) -> str:
    return "".join(text.split())


def _key(text: str) -> str:
    return _compact(unicodedata.normalize("NFKC", text)).casefold()


def _printed_rows(page) -> list[tuple[str, float, float, float]]:
    import fitz

    raw = get_pdf_text(page, "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
    rows = []
    for block in raw["blocks"]:
        for line in block.get("lines", ()):
            if line.get("dir", (1, 0)) != (1, 0) or not line["spans"]:
                continue
            value = "".join(s["text"] for s in line["spans"]).strip()
            x, y = line["bbox"][:2]
            size = max(s["size"] for s in line["spans"])
            # Some PDFs put the section number and the title in separate
            # runs sharing a baseline. Never join runs in different columns.
            if rows and _NUMBER.fullmatch(rows[-1][0].removesuffix(".")):
                last, left, top, _ = rows[-1]
                if 0 < x - left < size * 7 and abs(y - top) < size * .3:
                    rows[-1] = (last + " " + value, left, top, size)
                    continue
            rows.append((value, x, y, size))
    return rows


def _match(line: str, label: str, rows: list[tuple[str, float, float, float]]) -> tuple[str, str] | None:
    candidates = [j for j, (value, *_) in enumerate(rows) if _key(value) == _key(label)]
    if len(candidates) != 1:
        return None
    j = candidates[0]
    printed, x, y, size = rows[j]
    end = next((m.end() for m in re.finditer(r"\S+", line[:300]) if _compact(line[:m.end()]) == _compact(printed)), 0)
    if not end or (len(line) > end and not line[end].isspace()) or _UNSAFE.search(line[:end]):
        return None
    body = line[end:].lstrip()
    if body:
        if j + 1 >= len(rows) or body.startswith(("#", ">", "-", "*", "!", "|", "<", "$", "[")):
            return None
        first, left, top, _ = rows[j + 1]
        if (abs(left - x) > 2 * size or not size * 0.85 < top - y < size * 5
                or len(_key(first)) < 18 or not _key(body).startswith(_key(first)[:32])):
            return None
    return printed, body


def section_levels(lines: list[str]) -> dict[str, set[int]]:
    levels = {}
    for s in lines:
        if match := re.match(rf"^(#{{2,6}}) +({_NUMBER.pattern})\.? ", s):
            levels.setdefault(match[2].rsplit(".", 1)[0], set()).add(len(match[1]))
    return levels


def section_titles(
    page, lines: list[str], bookmarks: list[tuple[int, str]], levels: dict[str, set[int]],
) -> dict[int, tuple[int, str, str]]:
    """Return the level, literal printed heading and any original attached body."""
    candidates = {}
    for i, line in enumerate(lines):
        if line.startswith("<!-- kb_source_recovery:"):
            break
        if (not (m := _SUBSECTION.match(line)) or _UNSAFE.search(line[:12])
                or (i > 1 and lines[i - 1].strip()) or (i + 1 < len(lines) and lines[i + 1].strip())):
            continue
        for depth, raw in bookmarks:
            title = raw.strip()
            if not 1 <= depth <= 6:
                continue
            if section := _SUBSECTION.match(title):
                if section[1] != m[1]:
                    continue
                title = section[2]
            if len(title) < 4 or not _key(m[2][:300]).startswith(_key(title)):
                continue
            label = line.split(" ", 1)[0] + " " + title
            candidates.setdefault(i, []).append((m[1], label, depth))
    if not candidates:
        return {}
    printed = _printed_rows(page)
    existing = Counter(s.split(" ", 1)[0].rstrip(".") for s in (line.lstrip("# ") for line in lines) if s)
    results = {}
    for i, options in candidates.items():
        if len(options) != 1:
            continue
        number, label, depth = options[0]
        if existing[number] != 1 or not (match := _match(lines[i], label, printed)):
            continue
        parent = number.rsplit(".", 1)[0]
        siblings = levels.get(parent, set())
        if len(siblings) > 1:
            continue
        level = next(iter(siblings), min(6, max(2, depth + 1)))
        results[i] = level, match[0], match[1]
    return results
