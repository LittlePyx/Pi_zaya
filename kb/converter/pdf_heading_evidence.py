"""Demote spurious Markdown headings only with evidence on their PDF page."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from kb.pdf_page_access import get_pdf_text

from .page_footnotes import _raised_number
from .pdf_body_fragments import body_fragments, body_hint, body_math_title
from .pdf_heading_geometry import geometry_fragments, geometry_hint
from .pdf_section_titles import section_levels, section_titles

PAGE = re.compile(r"<!--\s*kb_page:\s*([1-9]\d{0,5})\s*-->")
FENCE = re.compile(r"^\s*(\x60{3,}|~{3,})")
_HEADING = re.compile(r"^#{2,6} +([^$|\x60<>\[\]\\#\r\n]{1,280})$")
_NUMBER = re.compile(r"^(?:[A-Z]|\d{1,3}(?:\.\d{1,3})*)\.? +(?=\S)")
_LEADER = re.compile(r"(?:\. *){4,}")
_FIGURE = re.compile(r"^\*\*Figure (\d{1,4})\.\*\* ")
_PRINTED = re.compile(r"^Figure\s+(\d{1,4})(?:\s*[.|:]|\s+)")
_TICK = re.compile(r"[+−-]?\d+(?:\.\d+)?")
_FRAGMENT = re.compile(r"[A-Z] [A-Z0-9]+ +\( *[a-z].{1,48}\)")
_CANDIDATE = re.compile(r"^\d{1,3}(?: |\.|\b)|^[A-Z] [A-Z0-9]+ +\(")


def _fold(value: str) -> str:
    return "".join(unicodedata.normalize("NFKC", value).casefold().split()).replace("’", "'")


def _section_key(label: str) -> str:
    return _fold(re.sub(r"^(\d+(?:\.\d+)*)\. +", r"\1 ", label))


def _labels(value: str) -> set[str]:
    return {_section_key(value), _fold(_NUMBER.sub("", value))} - {""}


def _title(line: str, outline: set[str]) -> str:
    if m := _HEADING.fullmatch(line):
        return m[1]
    if (m := re.fullmatch(r"#{2,6} +(.{1,160})", line)) and (equivalent := body_math_title(m[1])):
        if not _labels(equivalent) & outline:
            return m[1]
    return ""


def _entry(title: str, tail: str) -> tuple[str, int] | None:
    """Parse the page printed at the end of an entry, including a wrapped line."""
    if not _NUMBER.match(title):
        return None
    if m := re.match(r"^(\d{1,5}) +\d+\.\d+ ", tail):
        return title, int(m[1])
    if tail and not tail.startswith("#") and not re.search(r" \d{1,5}$", title):
        title += " " + tail
    value = _LEADER.sub(" ", title)
    if m := re.fullmatch(r"(.+?) +(\d{1,5})", value.strip()):
        return m[1].strip(), int(m[2])
    return None


def _contents(page, lines: list[str], titles: dict[int, str], outline: dict[int, set[str]]) -> set[int]:
    if len(titles) < 3 or sum(len(_LEADER.findall(s)) for s in lines) < 3:
        return set()
    targets = {}
    for link in page.get_links():
        if isinstance(link.get("page"), int) and link["page"] >= 0 and not link.get("file"):
            targets.setdefault(link["page"] + 1, set()).add(str(link.get("nameddest") or ""))
    rows = set()
    for i, title in titles.items():
        entry = _entry(title, lines[i + 1] if i + 1 < len(lines) else "")
        if not entry:
            continue
        label, target = entry
        if target in targets and _labels(label) & outline.get(target, set()):
            rows.add(i)
            continue
        # A destination can land before a page break. Do not assume an
        # offset. Verify the named section AND its full printed heading.
        number, _, body = label.partition(" ")
        if not _LEADER.search(title) or not 1 <= target <= len(page.parent):
            continue
        if any(_labels(label) & outline.get(p, set())
               and any(name.partition(".")[2] == number for name in names) for p, names in targets.items()):
            printed = get_pdf_text(page.parent[target - 1], "text").splitlines()
            if any(_fold(s) in {_fold(label), _fold(number + ". " + body)} for s in printed):
                rows.add(i)
    return rows if len(rows) >= 3 else set()


def _chart_labels(printed: list[tuple[str, float]], figures: set[str], titles: dict[int, str]) -> set[int]:
    sizes = [size for s, size in printed if (m := _PRINTED.match(s)) and m[1] in figures]
    if not sizes:
        return set()
    limit = min(sizes) * 0.8
    # Require actual tick marks, then match entire, consecutive printed
    # labels. The extractor sometimes joins a tick with two legend entries.
    small = [_fold(s) if 0 < size <= limit and len(s) <= 64 else "" for s, size in printed]
    if sum(bool(_TICK.fullmatch(s)) for s in small) < 4:
        return set()
    large = {_fold(s) for s, size in printed if size > limit}
    counts = Counter(_fold(s) for s in titles.values())
    keys = {_fold(s): i for i, s in titles.items() if s[0].isdigit() and counts[_fold(s)] == 1}
    suffixes = Counter(re.sub(r"^\d+", "", s) for s in small if s and s[0].isdigit())
    hits = set()
    repeated = set()
    for j, label in enumerate(small):
        if not label:
            continue
        value = ""
        for part in small[j:j + 3]:
            if not part:
                break
            value += part
            if value in keys and value not in large:
                hits.add(keys[value])
                suffix = re.sub(r"^\d+", "", label)
                if len(suffix) >= 6 and suffixes[suffix] >= 3:
                    repeated.add(keys[value])
    return hits if len(hits) >= 2 else repeated


def _equation(i: int, title: str, lines: list[str], printed: list[tuple[str, float]]) -> bool:
    after = [s for s in lines[i + 1:i + 9] if s]
    if "$$" not in after[:2]:
        return False
    before = [s for s in lines[max(0, i - 5):i] if s]
    key = _fold(title)
    if any(_fold(s) == key for s, _ in printed):
        return False
    if _FRAGMENT.fullmatch(title):
        # Multiple left/right fragments of aligned equations. Require a
        # matching subexpression as well as equality in the following block.
        return (sum(bool(_FRAGMENT.fullmatch(s.lstrip("# "))) for s in lines) >= 2
                and any("=" in s for s in after[after.index("$$") + 1:][:5])
                and any(len(s) >= 4 and _fold(s).startswith("(") and _fold(s) in key for s, _ in printed))
    if "$$" not in before[-2:] or not re.match(r"^\d+ ", title):
        return False
    for j, (first, size) in enumerate(printed[:-1]):
        second, next_size = printed[j + 1]
        if not first.isdigit() or _fold(first + second) != key:
            continue
        # Either a subscript leads into running text, or the numerator and
        # denominator were split immediately before a summation.
        if 0 < size < next_size * 0.85 and second[:1].islower() and len(second) > 16:
            return True
        if (j + 2 < len(printed) and printed[j + 2][0].startswith(("∑", "∏"))
                and any(s.startswith((r"\sum", r"\prod")) for s in after[:3])):
            return True
    return False


def _note_matches(title: str, marker: str, printed: list[tuple[str, float]]) -> bool:
    if not title.startswith(marker + " "):
        return False
    key = _fold(title)
    if len(key) < 8:
        return False
    prefix = ""
    for line, _ in printed:
        for word in line.split():
            prefix += _fold(word)
            if len(prefix) >= len(key):
                return prefix == key
    return False


def _page_reasons(page, lines: list[str], titles: dict[int, str], outline: dict[int, set[str]]) -> dict[int, str]:
    import fitz

    reasons = dict.fromkeys(_contents(page, lines, titles, outline), "contents")
    candidates = {i: s for i, s in titles.items() if i not in reasons and _CANDIDATE.match(s)}
    figures = {m[1] for s in lines if (m := _FIGURE.match(s))}
    if not candidates and not any(body_hint(s) or geometry_hint(s, bool(figures)) for s in titles.values()):
        return reasons
    raw = get_pdf_text(page, "dict", flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)
    verified = body_fragments(raw["blocks"], lines, titles, page.rect.height)
    for i, reason in verified.items():
        reasons.setdefault(i, reason)
    printed = []
    notes = []
    lower = page.rect.height * 0.74
    for block in raw["blocks"]:
        for line in block.get("lines", ()):
            spans = line["spans"]
            if not spans:
                continue
            value = "".join(span["text"] for span in spans).strip()
            if line["bbox"][1] >= lower and (marker := _raised_number(line)):
                notes.append((marker, len(printed)))
            printed.append((value, max(s["size"] for s in spans)))

    for i, reason in geometry_fragments(page, raw["blocks"], lines, titles, figures).items():
        reasons.setdefault(i, reason)
    if figures:
        reasons.update(dict.fromkeys(_chart_labels(printed, figures, candidates), "chart"))
    for i, title in candidates.items():
        if i in reasons:
            continue
        if any(_note_matches(title, marker, printed[j:j + 8]) for marker, j in notes):
            reasons[i] = "footnote"
        elif _equation(i, title, lines, printed):
            reasons[i] = "equation"
    return reasons


@dataclass
class HeadingRepairs:
    demotions: dict[int, str] = field(default_factory=dict)
    sections: dict[int, tuple[int, str, str]] = field(default_factory=dict)

    def diagnostics(self) -> dict[str, int]:
        counts = Counter(self.demotions.values())
        counts.update("split_title" if body else "bare_title" for _, _, body in self.sections.values())
        return dict(counts)

    def apply(self, text: str, *, include_sections: bool = True) -> str:
        lines = text.splitlines(keepends=True)
        for i in self.demotions:
            lines[i] = re.sub(r"^#{2,6} +", "", lines[i])
        if include_sections:
            for i, (level, title, body) in self.sections.items():
                ending = lines[i][len(lines[i].rstrip("\r\n")):]
                separator = ending or ("\r\n" if "\r\n" in text else "\n")
                tail = separator * 2 + body if body else ""
                lines[i] = "#" * level + " " + title + tail + ending
        return "".join(lines)


def heading_repairs(text: str, document) -> HeadingRepairs:
    """Plan edits against the original line numbers. Uncertain pages stay intact."""
    result = HeadingRepairs()
    lines = text.splitlines()
    starts = [(i, int(m[1])) for i, s in enumerate(lines) if (m := PAGE.fullmatch(s.strip()))]
    numbers = [n for _, n in starts]
    if (not numbers or numbers != sorted(set(numbers))
            or len(re.findall(r"<!--\s*kb_page\s*:", text, re.I)) != len(numbers)):
        return result
    outline = defaultdict(set)
    bookmarks = defaultdict(list)
    try:
        if numbers[-1] > len(document):
            return result
        for depth, label, page in document.get_toc():
            outline[page].add(_section_key(label))
            bookmarks[page].append((depth, label))
    except Exception:
        return result
    # A marker inside a fenced example cannot establish a physical page.
    # Reject cross-page blocks rather than guessing the next valid anchor.
    fence = ""
    visible = []
    context = lines.copy()
    for i, line in enumerate(lines):
        token = line.strip()
        if fence:
            if fence[0] in "\x60~":
                context[i] = ""
            if PAGE.fullmatch(token):
                return result
            if token == fence or (fence[0] in "\x60~" and token.startswith(fence) and not token.strip(fence[0])):
                fence = ""
            visible.append("")
        elif m := FENCE.match(line):
            fence = m[1]
            context[i] = ""
            visible.append("")
        elif token.startswith(("$$", r"\[")):
            end = "$$" if token.startswith("$$") else r"\]"
            if end not in token[2:]:
                fence = end
            visible.append("")
        else:
            visible.append(line)
    if fence:
        return result
    levels = section_levels(visible)
    for pos, (start, number) in enumerate(starts):
        end = starts[pos + 1][0] if pos + 1 < len(starts) else len(lines)
        part = context[start:end]
        titles = {i: t for i, s in enumerate(visible[start:end])
                  if (t := _title(s, outline[number])) and not _labels(t) & outline[number]}
        has_figures = any(_FIGURE.match(s) for s in part)
        if any(_CANDIDATE.match(s) or _NUMBER.match(s) or body_hint(s) or geometry_hint(s, has_figures)
               for s in titles.values()):
            try:
                reasons = _page_reasons(document[number - 1], part, titles, outline)
            except Exception:
                continue
            result.demotions.update({start + i: reason for i, reason in reasons.items()})
        if bookmarks[number]:
            try:
                edits = section_titles(document[number - 1], visible[start:end], bookmarks[number], levels)
            except Exception:
                continue
            result.sections.update({start + i: edit for i, edit in edits.items()})
    return result


def repair_pdf_headings(text: str, document) -> str:
    return heading_repairs(text, document).apply(text)


def heading_diagnostics(text: str, source_pdf: Path | None) -> dict[str, int]:
    """Expose counts only when the same repair can verify the source."""
    if not source_pdf or not (re.search(r"(?m)^(?:#{2,6} +(?:\d|[A-Za-z] |.{0,270}©)|(?:[A-Z]|\d+)\.\d)", text)
                              or ("**Figure " in text and re.search(r"(?m)^#{2,6} +[A-Z]\w+ ", text))):
        return {}
    try:
        import fitz

        with fitz.open(str(source_pdf)) as document:
            return heading_repairs(text, document).diagnostics()
    except Exception:
        return {}
