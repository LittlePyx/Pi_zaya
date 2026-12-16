"""Source-backed, page-local bibliography restoration with a fail-closed write boundary."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
import re
import unicodedata

from kb.reference_sections import HEADING, PAGE, publisher_byline
from .formula_markdown import GREEK_TO_LATEX, MATH_SYMBOL_TO_LATEX
from .text_utils import normalize_detached_accents
from .reference_integrity import has_body_object, reference_recovery_regression_reasons
from .reference_lines import END, HEADING as PDF_HEADING, NUMBER, Entry, Line, join_lines, locate_entries, page_lines, without_headers


@dataclass(frozen=True)
class Region:
    page: int
    start: int
    end: int
    text: str


_START = re.compile(r"(?m)^[ \t]*\[1\][ \t]+\S")
_BRACKET = re.compile(r"(?m)^[ \t]*\[(\d{1,4})\][ \t]+\S")
_AFTER = re.compile(r"(?im)^#{1,6}[ \t]+(?!references\b)|^(?=(?:[A-Z]\.\s*){1,3}\w+,\d)")
_OBJECT = re.compile(r"^(?:figure|fig\.|table)\s+\d+\s*[.:]", re.I)


def _end(page: str, start: int) -> int:
    for m in _AFTER.finditer(page, start):
        if m[0].startswith("#") or publisher_byline(page[m.start():m.start() + 550].split("\n", 1)[0]):
            return m.start()
    return len(page)


def _numbered_lead(pages: dict[int, str], first: int, head: re.Match) -> tuple[int, int]:
    """A late inferred heading can fall several columns into one printed list."""
    unchanged = first, head.start()
    after = _BRACKET.match(pages[first][head.end():].lstrip())
    if not after or int(after[1]) <= 1:
        return unchanged
    following = int(after[1])
    count = 0
    # This only extends the candidate window. The PDF must independently
    # supply a complete numbered run starting at one, including every page.
    for number in range(first, max(first - 48, 0), -1):
        text = pages[number][:head.start()] if number == first else pages[number]
        if number == first and not text.strip():
            continue
        lead = _START.search(text)
        start = lead.start() if lead else 0
        fragment = text[start:]
        labels = [int(m[1]) for m in _BRACKET.finditer(fragment)]
        if (not labels or labels[-1] >= following or any(a >= b for a, b in zip(labels, labels[1:]))
                or HEADING.search(text) or _AFTER.search(fragment) or has_body_object(fragment.splitlines())):
            break
        count += len(labels)
        if lead:
            if count >= 3:
                return number, start
            break
        following = labels[0]
    return unchanged


def _regions(pages: dict[int, str], first: int) -> list[Region]:
    """Bound changes by the same page markers and the first non-bibliography heading."""
    head = HEADING.search(pages[first])
    if not head:
        return []
    first, start = _numbered_lead(pages, first, head)
    result = []
    for page in range(first, first + 48):
        if page not in pages:
            return result
        value = pages[page]
        a = start if page == first else 0
        # Preserve figures and captions above a column of numbered references.
        stop = _end(value, a + 1 if page == first else a)
        if page != first and "![" in value[:stop]:
            anchor = _BRACKET.search(value, 0, stop)
            if not anchor and stop < len(value) and value.lstrip().startswith("!["):
                return result
            if not anchor or not has_body_object(value[:anchor.start()].splitlines()):
                return []
            a = anchor.start()
        block = value[a:stop]
        if block.strip() or page == first:
            if has_body_object(block.splitlines()):
                return []
            result.append(Region(page, a, stop, block))
        if stop < len(value):
            return result
    return []


def _header_before_appendix(section: Region, raw: dict[int, list[Line]], text: str) -> bool:
    """An older conversion can leave only a running title before an appendix."""
    heading = re.match(r"#{1,6}[ \t]+([^\n]+)", text[section.end:])
    if section.start or not heading or not END.match(heading[1]):
        return False
    body = without_headers(raw)[section.page]
    printed = raw[section.page]
    if not body or not END.match(body[0].text) or printed[0] == body[0]:
        return False
    prefix = printed[:printed.index(body[0])]
    # Every character must come from a repeated line at the top of this
    # physical page. The only tolerated difference is small-cap spacing.
    header = "".join("".join(r.text.split()) for r in prefix)
    return bool(header and "".join(section.text.split()) == header)


def _source_window(regions: list[Region], raw: dict[int, list[Line]]) -> list[Line]:
    pages = without_headers(raw)
    rows: list[Line] = []
    first, last = regions[0].page, regions[-1].page
    for section in regions:
        group = pages[section.page]
        if not group:
            return []
        if section.page == first:
            offset = next((i + 1 for i, line in enumerate(group) if PDF_HEADING.match(line.text)), None)
            if offset is None and _START.match(section.text):
                offset = next((i for i, line in enumerate(group) if _START.match(line.text)), None)
            if offset is None:
                return []
            group = group[offset:]
        elif any(_OBJECT.match(r.text) for r in group):
            # Numbered references below spanning figures in a two-column layout.
            first_ref = next((r for r in group if NUMBER.match(r.text)), None)
            if first_ref is None or any(_OBJECT.match(r.text) and r.y >= first_ref.y for r in group):
                return []
            group = [r for r in group if r.y + 2 >= first_ref.y]
        for row in group:
            if END.match(row.text) or publisher_byline(row.text):
                return rows if row.page == last else []
            if PDF_HEADING.match(row.text):
                continue
            rows.append(row)
    return rows


_NAME_MARKS = {"¨": "\u0308", "˜": "\u0303", "ˇ": "\u030c", "\x60": "\u0300"}
_NAME_ACCENT = re.compile(r"(?<=[^\W\d_])([¨˜ˇ\x60])([aeiounzcı])(?=[^\W\d_]|[,.])")


def _printed_accents(value: str) -> str:
    """Only join separated accent glyphs in text recovered directly from the PDF."""
    def attach(m: re.Match) -> str:
        letter = m[2].replace("ı", "i")
        composed = unicodedata.normalize("NFC", letter + _NAME_MARKS[m[1]])
        return composed if len(composed) == 1 else m[0]

    return _NAME_ACCENT.sub(attach, normalize_detached_accents(value))


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]{4,}", unicodedata.normalize("NFKC", text).casefold()))


_YEAR = re.compile(r"(?<!\d)(?:18|19|20)\d\d(?!\d)")
_GENERATED_COMMENT = re.compile(r"<!--\s*kb_source_recovery:\s*\d+\s*-->")
_FENCE = re.compile(r"(?m)^[ ]{0,3}(?:\x60{3,}|~{3,})")


def _unknown_content(old: str, printed: list[Line], retained: set[str]) -> bool:
    """A few words of an annotation can disappear in an otherwise perfect long page."""
    text = _GENERATED_COMMENT.sub("", HEADING.sub("", old))
    if "<!--" in text or _FENCE.search(text):
        return True
    source = "\n".join(line.text for line in printed)
    if set(_YEAR.findall(text)) - set(_YEAR.findall(source)):
        return True
    known = retained | _tokens(source)
    for block in re.split(r"\n[ \t]*\n", text):
        words = _tokens(block)
        unknown = words - known
        if unknown and (len(unknown) == len(words) or len(unknown) >= max(2, .4 * len(words))):
            return True
        if any(word not in source for word in re.findall(r"[\u3400-\u9fff]{2,}", block)):
            return True
    return False


def _render(
    regions: list[Region], entries: list[Entry], pages: dict[int, str], raw: dict[int, list[Line]],
) -> dict[int, str]:
    fragments: dict[int, list[str]] = defaultdict(list)
    fragments[regions[0].page].append("## References")
    for entry in entries:
        for page, rows in groupby(entry.lines, key=lambda line: line.page):
            # An indented continuation stays on the page where it was printed.
            fragment = _printed_accents(join_lines([r.text for r in rows]))
            if page != entry.lines[0].page:
                fragment = "  " + fragment
            fragments[page].append(fragment)
    updated = {}
    for section in regions:
        page = section.page
        if page not in fragments:
            return {}
        left, right = pages[page][:section.start], pages[page][section.end:]
        replacement = "\n\n".join(fragments[page])
        # A body paragraph, a manual note or a different edition must not
        # silently disappear. Repeated prose from recovery is still present
        # in the untouched part of this same page.
        retained = _tokens(left + "\n" + replacement + "\n" + right)
        original = _tokens(section.text)
        if len(original - retained) > max(3, .14 * len(original)):
            return {}
        if original and len(original & retained) < min(2, len(original)):
            return {}
        if _unknown_content(section.text, raw[page], retained):
            return {}
        if re.search(r"(?m)^#{1,6}\s+", HEADING.sub("", section.text)):
            return {}
        separator = "" if left.endswith("\n\n") else "\n" if left.endswith("\n") else "\n\n"
        updated[page] = left + separator + replacement + "\n\n" + right
    return updated


def restore_reference_layout(markdown: str, doc, *, min_entries: int = 3) -> tuple[str, list[dict]]:
    """Validate each independent bibliography. Do not rewrite a partial page selection."""
    text = markdown
    markers = list(PAGE.finditer(text))
    if not markers or not HEADING.search(text) or not hasattr(doc, "page_count"):
        return markdown, []
    if [int(m[1]) for m in markers] != list(range(1, doc.page_count + 1)):
        return markdown, []
    pages = {i: text[m.end():markers[i].start() if i < len(markers) else len(text)]
             for i, m in enumerate(markers, 1)}
    fences = [m.start() for m in _FENCE.finditer(text)]
    changes: dict[int, str] = {}
    records = []
    for first, value in pages.items():
        if first in changes or not HEADING.search(value):
            continue
        regions = _regions(pages, first)
        if not regions or any(s.page in changes for s in regions):
            continue
        # Old paragraph cleanup sometimes retained the marker while losing
        # the entire intervening column. Never join across a missing page.
        present = {r.page: r for r in regions}
        span = range(regions[0].page, regions[-1].page + 1)
        gaps = [p for p in span if p not in present]
        if any(pages[p].strip() or p in changes for p in gaps):
            continue
        for p in gaps:
            present[p] = Region(p, 0, len(pages[p]), pages[p])
        regions = [present[p] for p in span]
        absolute = markers[regions[0].page - 1].end() + regions[0].start
        if bisect_left(fences, absolute) % 2:
            continue
        raw = {s.page: page_lines(doc[s.page - 1], s.page) for s in regions}
        trailing = None
        if len(regions) > 1 and _header_before_appendix(regions[-1], raw, pages[regions[-1].page]):
            trailing = regions.pop()
        rows = _source_window(regions, raw)
        if not rows:
            continue
        numbered = bool(NUMBER.match(rows[0].text))
        entries = locate_entries(rows, numbered=numbered)
        if len(entries) < min_entries:
            continue
        if _START.match(regions[0].text):
            # Ascending numbers alone do not prove that both editions
            # contain those entries on the same pages.
            printed = {(e.lines[0].page, e.number) for e in entries}
            if not numbered or any((s.page, int(m[1])) not in printed for s in regions
                                   for m in _BRACKET.finditer(s.text)):
                continue
        # A blank segment has no retained words to cross-check. Accept only
        # a bounded interior page with multiple independently dated entries.
        if any(sum(e.lines[0].page == p and bool(_YEAR.search(e.text)) for e in entries) < 2 for p in gaps):
            continue
        updated = _render(regions, entries, pages, raw)
        if not updated:
            continue
        if trailing:
            updated[trailing.page] = "\n\n" + pages[trailing.page][trailing.end:]
        changes.update(updated)
        records.append({"start_page": regions[0].page, "end_page": regions[-1].page,
                        "entry_count": len(entries), "style": "numbered" if numbered else "author_year"})
    if not changes:
        return markdown, []
    # Normalization outside an accepted block never changes the source body.
    parts = PAGE.split(markdown)
    for i in range(1, len(parts), 2):
        page = int(parts[i])
        if page in changes:
            parts[i + 1] = changes[page]
        parts[i] = markers[page - 1][0]
    result = "".join(parts)
    if markdown.count("$$") > result.count("$$") and not reference_display_reflow(markdown, result):
        return markdown, []
    if result == markdown or reference_recovery_regression_reasons(markdown, result):
        return markdown, []
    return result, records


def restore_from_path(text: str, path) -> tuple[str, list[dict]]:
    """The quality center can operate without a source PDF."""
    if not path or not PAGE.search(text) or not HEADING.search(text):
        return text, []
    try:
        import fitz

        with fitz.open(str(path)) as doc:
            return restore_reference_layout(text, doc)
    except (ImportError, OSError, RuntimeError, ValueError, IndexError, KeyError, TypeError):
        return text, []


def source_proves_missing_entries(text: str, path, count: int) -> bool:
    """Only flag a collapsed list if the source-backed repair really recovers more records."""
    if not path or not (head := HEADING.search(text)):
        return False
    tail = text[head.end():]
    if count >= 3 and len(_YEAR.findall(tail)) <= count and len(_BRACKET.findall(tail)) <= count:
        return False
    restored, details = restore_from_path(text, path)
    if not details:
        return False
    from kb.reference_index import extract_references_map_from_md
    from kb.reference_sections import reference_scopes

    return sum(len(extract_references_map_from_md(s.text)) for s in reference_scopes(restored)) > count


_DISPLAY = re.compile(r"\$\$([^$]+)\$\$")
_WEB_PATH = re.compile(r"(?:[\w.-]+\.)+[a-z]{2,9}(?:/[\w.-]+){2,}", re.I)
_EVENT_DATE = re.compile(
    r"(?i)[A-Za-z][A-Za-z .-]*\([A-Z]{2,10}\),\s*[A-Za-z]{3,9}\s*\d{1,2}\s*[-–]\s*\d{1,2},\s*"
    r"(?:19|20)\d\d(?:\.\s*\d{1,3})?"
)


_PRINTED_TEX = str.maketrans({symbol: command for symbol, command in
                              (GREEK_TO_LATEX | MATH_SYMBOL_TO_LATEX).items() if command.startswith("\\")})
_PRINTED_JOIN = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "¯": "\u0304"})


def _printed_title_fragment(value: str, after: str) -> bool:
    """Recognize prose with inline notation only when a dated record retains the whole string."""
    if len(re.findall(r"[A-Za-z]{3,}", value)) < 4 and "doi.org" not in value:
        return False

    def compact(s: str) -> str:
        return re.sub(r"\s+", "", s.translate(_PRINTED_TEX).translate(_PRINTED_JOIN))

    # A line ending in "cos-" at the start of a word can have been
    # classified as a trigonometric operator by the page renderer.
    needle = compact(re.sub(r"\\(cos|sin|tan)(?=\s*-$)", r"\1", value))
    cut = re.search(r"[a-zA-Z]{3,}-$", needle)
    for line in after.splitlines():
        if not _YEAR.search(line):
            continue
        kept = compact(line)
        if needle in kept and (not needle[-1:].isdigit() or re.search(re.escape(needle) + r"(?!\d)", kept)):
            return True
        if cut and re.search(re.escape(needle[:-1]) + "[a-z]", kept):
            return True
    return False


def _bibliographic_prose(value: str, after: str) -> bool:
    """Only prose fragments actually retained on that page can lose a stray display wrapper."""
    def tight(text: str) -> str:
        return re.sub(r"\s+", "", text).replace("–", "-").lower()

    value = value.strip()
    if _WEB_PATH.fullmatch(tight(value)):
        return tight(value) in tight(after)
    citations = _EVENT_DATE.findall(value)
    if not citations or _EVENT_DATE.sub("", value).strip(" .,"):
        return _printed_title_fragment(value, after)
    retained = tight(after)
    return all(tight(phrase) in retained for phrase in citations)


def reference_display_reflow(before: str, after: str) -> bool:
    """Every removed display must be a verified bibliographic string on the same physical page."""
    a, b = PAGE.split(before), PAGE.split(after)
    if len(a) < 3 or a[1::2] != b[1::2]:
        return False
    changed = False
    for old, new in zip(a[::2], b[::2]):
        if "$$" not in old or old == new:
            continue
        displays = _DISPLAY.findall(old)
        if old.count("$$") != len(displays) * 2:
            return False
        present = _DISPLAY.findall(new)
        for value in displays:
            if value in present:
                present.remove(value)
                continue
            if not _bibliographic_prose(value, new):
                return False
            changed = True
    return changed
