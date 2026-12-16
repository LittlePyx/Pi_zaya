"""Bibliography records with the printed label, local identity and actual source page kept separate."""
from __future__ import annotations

import re
from collections.abc import Callable

from kb.reference_sections import HEADING, PAGE, ReferenceScope, numbered_lines, publisher_byline

_LABEL = re.compile(r"^(?:\[(\d{1,4})\]|(\d{1,4})\.)\s*\S")
_YEAR = r"(?:18|19|20)\d\d"
_DATE = re.compile(rf"\b{_YEAR}[a-z]?\b")
_AUTHOR_DATE = re.compile(rf"^(.{{2,450}}?)(?:\.\s+|\s+\()({_YEAR})[a-z]?\)?\.\s+(.+)")
_TITLE_DATE = re.compile(rf"^(.+?)[.?!]\s+({_YEAR})[a-z]?,\s+(.+)")
_LAST_INITIAL = re.compile(r"(?:\b[A-ZÀ-Þ]|\bet al)\.,\s+")
_CONSORTIUM = re.compile(r"^(.{2,100}?\b(?i:collaborations?|consortium|team)(?:\s+Int\.)?(?:\s+[A-Z]+)?),\s+")
_END_SENTENCE = re.compile(r"(?<!\b[A-Z])(?<!\bDr)(?<!\bJr)[.?!]\s+(?=\S)")


def paragraph_records(lines: list[tuple[int, str]], initial_page: int) -> list[dict]:
    """A full reference per paragraph. Defer ambiguously wrapped lists to the legacy parser."""
    page = initial_page
    rows: list[dict] = []
    for _, raw in lines:
        text = raw.strip()
        if marker := PAGE.fullmatch(text):
            page = int(marker[1])
            continue
        if not text or HEADING.match(text) or text == str(page):
            continue
        if publisher_byline(text):
            break
        if text.startswith(("#", "![", "|", "<!--")) or _LABEL.match(text):
            return []
        if rows and raw.startswith("  ") and page > rows[-1]["page_end"]:
            rows[-1]["reference_text"] += " " + text
            rows[-1]["page_end"] = page
            continue
        rows.append({
            "reference_number": len(rows) + 1, "reference_text": text, "reference_style": "author_year",
            "synthetic_reference_number": True, "source_page": page, "page_start": page, "page_end": page,
        })
    if len(rows) < 2 or any(not _DATE.search(row["reference_text"]) or
                            not 18 <= len(row["reference_text"]) <= 2400 for row in rows):
        return []
    # Avoid interpreting sentences reporting a series of observations by
    # year as a list of works, or merged paragraphs as single records.
    starts = 0
    for row in rows:
        value = row["reference_text"]
        if value.count(" et al. (") > 1 or len(re.findall(rf"\.\s+{_YEAR}[a-z]?\.\s+", value)) > 1:
            return []
        starts += bool(_AUTHOR_DATE.match(value) or _TITLE_DATE.match(value) or
                       re.match(r"^[^\W\d_][^.!?]{1,90}(?:\.\s+|,\s*|\s+and\s+)", value))
    return rows if starts >= .75 * len(rows) else []


def _name_first(raw: str) -> tuple[str, str] | None:
    """Full first names, sentence boundary, title, then publication details."""
    boundary = _END_SENTENCE.search(raw)
    if not boundary:
        return None
    authors = raw[:boundary.start()]
    if len(authors) > 1400 or re.search(r"[:;()?!0-9]", authors):
        return None
    names = re.split(r",\s*(?:and\s+)?|\s+and\s+", authors.removesuffix(", et al"))
    if not names or any(not 2 <= len(name.split()) <= 7 for name in names):
        return None
    if any(not (word[0].isupper() or word in {"van", "von", "der", "den", "del", "de", "della", "da", "di", "al"})
           for name in names for word in name.split()):
        return None
    tail = raw[boundary.end():]
    if not (end := _END_SENTENCE.search(tail)) or end.start() < 6:
        return None
    title = tail[:end.start()]
    if not _DATE.search(tail[end.end():]) or _DATE.match(title):
        return None
    return authors, title


def author_year_identity(text: str, parse: Callable[[str], dict]) -> dict[str, str]:
    """Handle year before or after the title without interpreting a venue as a title."""
    raw = re.sub(r"\s+", " ", text).strip()
    if pair := _name_first(raw):
        values = parse(raw)
        authors, title = pair
        values.update(authors=authors, title=title)
    elif match := _AUTHOR_DATE.match(raw):
        authors, year, tail = match.groups()
        if quote := re.match(r'["“](.+?)["”]', tail):
            title = quote[1]
        else:
            title = re.split(r"\.\s+(?=(?:In\b|Proceedings\b|arXiv\b|CoRR\b|[A-Z][\w& -]{2,80},\s*\d))",
                             tail, maxsplit=1, flags=re.I)[0]
        if len(authors) >= 3 and len(title) >= 8 and not re.match(r"(?i)^(?:preprint|arxiv|corr)\b", authors):
            return {"year": year, "authors": authors.strip(" .;,"), "title": title.strip(" .;,")}
        values = parse(raw)
    elif match := _TITLE_DATE.match(raw):
        prefix, year, suffix = match.groups()
        authors = list(_LAST_INITIAL.finditer(prefix))
        organization = _CONSORTIUM.match(prefix)
        author_end = re.search(r"(?:,\s+[A-ZÀ-Þ]|\b(?i:collaborations?|consortium|team)(?:\s+[A-Z]+)?)$", prefix)
        if author_end and not organization:
            result = {"year": year, "authors": prefix + ("." if author_end[0].startswith(",") else "")}
            if re.match(r"(?i)^in\s", suffix):
                result["venue"] = suffix[3:].split(",", 1)[0].strip()
            elif re.search(r",\s*https?://|\s+\([^)]+\)$", suffix):
                result["title"] = re.split(r",\s*https?://|\s+\([^)]+\)$", suffix)[0]
            return result
        if authors or organization:
            pos = organization.end() if organization else authors[-1].end()
            return {"year": year, "authors": prefix[:pos].rstrip(" ,"), "title": prefix[pos:],
                    "venue": suffix.split(",", 1)[0].strip()}
        values = parse(raw)
    else:
        values = parse(raw)
    # URLs, ISSNs and page ranges can contain plausible but unrelated years.
    printed = re.split(r"\s+(?:URL|ISSN|doi:|https?://)", raw, maxsplit=1, flags=re.I)[0]
    years = re.findall(rf"(?<![\w/.:–-])({_YEAR})[a-z]?(?![\w–-])", printed)
    values["year"] = years[-1] if years else ""
    return {k: str(values[k]).strip() for k in ("year", "title", "authors", "venue", "doi") if values.get(k)}


def numbered_pages(scope: ReferenceScope) -> dict[int, tuple[int, int]]:
    page = scope.page
    active = False
    current = 0
    out: dict[int, tuple[int, int]] = {}
    for line in numbered_lines(scope.text.splitlines()):
        text = line.strip()
        if marker := PAGE.fullmatch(text):
            page = int(marker[1])
        elif HEADING.fullmatch(text):
            active = True
            current = 0
        elif not active or not text:
            continue
        elif text.startswith("#") or publisher_byline(text):
            active = False
        elif label := _LABEL.match(text):
            current = int(label[1] or label[2])
            if page:
                out[current] = page, page
        elif current in out and page > out[current][1] and line.startswith("  "):
            out[current] = out[current][0], page
    return out


def enrich_catalog(
    catalog: dict, scope: ReferenceScope, author_records: list[dict], parse: Callable[[str], dict],
) -> None:
    author_rows = {int(row["reference_number"]): row for row in author_records}
    pages = numbered_pages(scope)
    prior = ""
    for row in catalog["refs"]:
        number = row["reference_number"]
        raw = row["reference_text"]
        if scope.key != "main":
            row["reference_entry_id"] = f"{scope.key}_{row['reference_entry_id']}"
            row["reference_scope"] = scope.key
        record = author_rows.get(number)
        first, last = pages.get(number, (0, 0))
        if record and record["reference_text"] == raw and not _LABEL.match(raw):
            row["reference_style"] = "author_year"
            row["synthetic_reference_number"] = True
            first = int(record.get("source_page") or scope.page or 0)
            last = int(record.get("page_end") or first)
            if prior and re.match(r"^(?:—|–|---)\s+\(\d{4}", raw):
                repeated = re.sub(r"^(?:—|–|---)", lambda _: prior, raw)
                row.update(author_year_identity(repeated, parse))
            else:
                row.update(author_year_identity(raw, parse))
            prior = str(row.get("authors") or "")
        if first:
            row.update(source_page=first, page_start=first, page_end=last)


def supplementary_index(catalog: dict, parse: Callable[[str], dict]) -> list[dict]:
    """Local-only secondary rows. Main-work Crossref ordinal hints must never be applied here."""
    index = []
    for section in catalog.get("supplementary_sections") or ():
        refs = {}
        for row in section.get("refs") or ():
            raw = row["reference_text"]
            number = int(row["reference_number"])
            values = {k: v for k, v in row.items() if k not in {"reference_number", "reference_text"}}
            if not values.get("synthetic_reference_number"):
                values.update(parse(raw))
            refs[str(number)] = {**values, "num": number, "raw": raw, "match_method": "supplementary_catalog"}
        index.append({**{k: section[k] for k in ("scope", "start_page", "end_page", "shared_start")}, "refs": refs})
    return index


_COMPACT_TAIL = re.compile(
    r"^(?P<authors>.+),\s*(?P<venue>[^,\d]{2,70}?)\s+(?P<volume>\d{1,5}),\s*"
    r"(?P<pages>[A-Za-z]?\d{1,8}(?:[-–]\d{1,8})?[a-z]?)\s*\((?P<year>(?:18|19|20)\d\d)\)"
    r"(?:;\s*\d+,\s*\d+\([A-Z]\)\s*\(\d{4}\))?\.?$"
)
_PREPRINT_ONLY = re.compile(r"^(.+),\s*arXiv:\s*(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?\.?$", re.I)
_INITIALS = re.compile(
    r"^(?:[A-ZÀ-Þ]\.[ -]*){1,5}(?:(?:de|den|der|van|von|da|di|la|del|della|du)\s+)*"
    r"[A-ZÀ-Þ][\w’'.-]*(?:\s+[A-ZÀ-Þ][\w’'.-]*){0,3}$"
)


def untitled_citation(value: str) -> dict[str, str]:
    """Recognize initials-only author lists immediately followed by a journal locator or arXiv ID."""
    if len(value) > 1600 or not re.match(r"^[A-ZÀ-Þ]\.", value):
        return {}
    journal = _COMPACT_TAIL.match(value)
    preprint = None if journal else _PREPRINT_ONLY.match(value)
    if not (journal or preprint):
        return {}
    authors = (journal["authors"] if journal else preprint[1]).strip()
    names = re.sub(r"(?:,?\s+et al\.?)?(?:\s+\([^()]{2,120}\))?$", "", authors)
    parts = re.split(r",\s*(?:and\s+)?|\s+and\s+", names)
    if not parts or not all(_INITIALS.fullmatch(name) for name in parts):
        return {}
    if journal:
        return {**journal.groupdict(), "match_method": "raw_meta"}
    return {"authors": authors, "venue": "arXiv", "match_method": "raw_meta"}
