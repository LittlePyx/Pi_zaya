from __future__ import annotations

import re
from pathlib import Path, PurePath
from typing import Any


_INVALID_FILENAME_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_CANONICAL_STEM_RE = re.compile(r"^([A-Za-z][A-Za-z0-9.&-]{1,28})-((?:19|20)\d{2})-(.+)$")
_YEARLESS_VENUE_STEM_RE = re.compile(
    r"^(arXiv|bioRxiv|medRxiv|ChemRxiv|ssrn|Preprint)-(.+)$",
    flags=re.IGNORECASE,
)
_SURNAME_INITIALS_RE = re.compile(r"^([A-Z][A-Za-z'’-]{1,40})\s+([A-Z]{1,4}\.?)$")
_ET_AL_RE = re.compile(r"(?:,?\s*\bet\s+al\.?$|\bothers$)", flags=re.IGNORECASE)
_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_KEY_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {"the", "and", "for", "with", "from", "using", "based", "into", "via", "under", "over"}


def _clean_text(value: object, *, limit: int = 500) -> str:
    text = str(value or "").replace("\x00", " ").strip()
    return re.sub(r"\s+", " ", text)[:limit]


def research_note_bibtex_filename(title: str) -> str:
    cleaned = _INVALID_FILENAME_RE.sub("-", _clean_text(title, limit=120))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-")
    return f"{cleaned or 'Pi_zaya research note'}.bib"


def _strip_doc_suffix(name: str) -> str:
    clean = str(name or "").strip()
    for suffix in (".en.md", ".zh.md", ".md", ".pdf"):
        if clean.lower().endswith(suffix):
            return clean[: -len(suffix)].strip()
    return clean


def _source_stem_key(path_or_name: object) -> str:
    raw = str(path_or_name or "").strip().replace("\\", "/")
    if not raw:
        return ""
    base = PurePath(raw).name or raw
    return _strip_doc_suffix(base).lower()


def _escape_bibtex(value: object) -> str:
    text = _clean_text(value, limit=1000)
    text = text.replace("\\", "\\textbackslash ")
    for ch in ("{", "}", "%", "&", "#", "_"):
        text = text.replace(ch, f"\\{ch}")
    return text


def _format_single_author_token(raw_author: str) -> str:
    token = _clean_text(raw_author, limit=120).strip(" ,;")
    if not token:
        return ""
    if token.lower() in {"others", "et al", "et al."}:
        return "others"
    m = _SURNAME_INITIALS_RE.match(token)
    if m:
        return f"{m.group(1)}, {m.group(2)}"
    return token


def _split_author_text(raw_text: str) -> list[str]:
    text = _clean_text(raw_text, limit=800).strip(" ,;")
    if not text:
        return []
    has_et_al = bool(_ET_AL_RE.search(text))
    if has_et_al:
        text = _ET_AL_RE.sub("", text).strip(" ,;")

    parts: list[str]
    if " and " in text:
        parts = [p.strip() for p in text.split(" and ") if p.strip()]
    elif ";" in text:
        parts = [p.strip() for p in text.split(";") if p.strip()]
    elif "," in text:
        comma_segs = [p.strip() for p in text.split(",") if p.strip()]
        # Distinguish "Zhang, Kai" (1 author: Family, Given) from
        # "Song K, Bian Y, Wang D" or "Kai Zhang, Wangmeng Zuo" (multiple authors).
        is_single_family_given = (
            len(comma_segs) == 2
            and not has_et_al
            and len(comma_segs[0].split()) == 1
            and not _SURNAME_INITIALS_RE.match(comma_segs[1])
            and len(comma_segs[1].split()) <= 2
        )
        parts = [text] if is_single_family_given else comma_segs
    else:
        parts = [text] if text else []

    normalized = [fmt for p in parts if (fmt := _format_single_author_token(p))]
    if has_et_al and "others" not in normalized:
        normalized.append("others")
    return normalized[:24]


def _normalize_authors(raw: Any) -> list[str]:
    if isinstance(raw, list):
        out: list[str] = []
        for entry in raw:
            if isinstance(entry, dict):
                given = _clean_text(entry.get("given") or entry.get("first_name"), limit=80)
                family = _clean_text(entry.get("family") or entry.get("last_name") or entry.get("name"), limit=80)
                joined = f"{family}, {given}".strip(", ") if family and given else (family or given)
                if joined:
                    out.append(joined)
            else:
                out.extend(_split_author_text(str(entry or "")))
        deduped: list[str] = []
        for item in out:
            if item and item not in deduped:
                deduped.append(item)
        return deduped[:24]
    return _split_author_text(str(raw or ""))


def _extract_links_from_source_state(source_state: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(source_state, dict):
        return []
    out: list[dict[str, Any]] = []
    for key in ("links", "sources"):
        items = source_state.get(key)
        if isinstance(items, list):
            out.extend(item for item in items if isinstance(item, dict))
    outline_sources = source_state.get("outline_sources")
    if isinstance(outline_sources, list):
        for group in outline_sources:
            if not isinstance(group, dict):
                continue
            nested = group.get("links") or group.get("sources")
            if isinstance(nested, list):
                out.extend(item for item in nested if isinstance(item, dict))
    return out


def _index_library_citation_meta(library_records: list[dict[str, Any]] | None) -> dict[str, dict[str, Any]]:
    by_stem: dict[str, dict[str, Any]] = {}
    for rec in list(library_records or []):
        if not isinstance(rec, dict):
            continue
        meta = rec.get("citation_meta")
        if not isinstance(meta, dict) or not meta:
            continue
        stem = _source_stem_key(rec.get("path"))
        if stem and stem not in by_stem:
            by_stem[stem] = meta
    return by_stem


def _extract_full_title_from_markdown(raw_path: str) -> str:
    if not raw_path or not raw_path.lower().endswith(".md"):
        return ""
    try:
        md_file = Path(raw_path)
        if not md_file.is_file():
            return ""
        with md_file.open("r", encoding="utf-8", errors="ignore") as handle:
            for _ in range(40):
                line = handle.readline()
                if not line:
                    break
                s = line.strip()
                if s.startswith("# "):
                    candidate = _clean_text(s[2:].strip(), limit=600)
                    if len(candidate) >= 12 and "..." not in candidate and "…" not in candidate:
                        return candidate
    except Exception:
        return ""
    return ""


def _build_citekey(
    *,
    authors: list[str],
    year: str,
    title: str,
    used_keys: set[str],
) -> str:
    named_authors = [a for a in authors if a and a.lower() != "others"]
    first_author = named_authors[0] if named_authors else ""
    family_part = ""
    if first_author:
        if "," in first_author:
            family_part = first_author.split(",")[0].strip().split()[-1]
        else:
            m = _SURNAME_INITIALS_RE.match(first_author)
            family_part = m.group(1) if m else first_author.strip().split()[-1]
    author_tokens = _KEY_TOKEN_RE.findall(family_part.lower())
    author_slug = author_tokens[0] if author_tokens else "ref"

    year_slug = year if re.fullmatch(r"(?:19|20)\d{2}", year) else "nd"

    title_tokens = [
        tok for tok in _KEY_TOKEN_RE.findall(title.lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    ]
    keyword_slug = title_tokens[0] if title_tokens else "source"

    base = f"{author_slug}_{year_slug}_{keyword_slug}"
    candidate = base
    suffix_ord = 0
    while candidate in used_keys:
        suffix_ord += 1
        suffix = chr(ord("a") + ((suffix_ord - 1) % 26))
        if suffix_ord > 26:
            suffix = f"{suffix}{suffix_ord // 26}"
        candidate = f"{base}_{suffix}"
    used_keys.add(candidate)
    return candidate


def _format_link_locator(link: dict[str, Any], *, prefer_zh: bool) -> str:
    heading = _clean_text(link.get("heading_path"), limit=200)
    try:
        p_start = int(link.get("page_start") or 0)
        p_end = int(link.get("page_end") or p_start or 0)
    except Exception:
        p_start, p_end = 0, 0
    page_label = ""
    if p_start > 0:
        if p_end > p_start:
            page_label = f"第 {p_start}-{p_end} 页" if prefer_zh else f"pp. {p_start}-{p_end}"
        else:
            page_label = f"第 {p_start} 页" if prefer_zh else f"p. {p_start}"
    parts = [part for part in (page_label, heading) if part]
    return " · ".join(parts)


def collect_resolved_research_note_sources(
    source_state: dict[str, Any] | None,
    *,
    library_records: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    links = _extract_links_from_source_state(source_state)
    lib_meta_by_stem = _index_library_citation_meta(library_records)

    by_dedupe_key: dict[str, dict[str, Any]] = {}
    used_keys: set[str] = set()

    for link in links:
        if str(link.get("kind") or "").strip().lower() == "answer":
            if not (link.get("source_path") or link.get("doi")):
                continue
        raw_path = _clean_text(link.get("source_path"), limit=1200)
        raw_name = _clean_text(link.get("source_name"), limit=500)
        raw_doi = _clean_text(link.get("doi"), limit=300)
        stem = _source_stem_key(raw_path or raw_name)
        dedupe_key = (raw_doi.lower() if raw_doi else "") or stem or _clean_text(link.get("title"), limit=300).lower()
        if not dedupe_key:
            continue

        existing = by_dedupe_key.get(dedupe_key)
        if existing is not None:
            existing["excerpts"].append(link)
            continue

        lib_meta = lib_meta_by_stem.get(stem, {})
        fallback_stem_display = _strip_doc_suffix(PurePath((raw_path or raw_name).replace("\\", "/")).name)

        parsed_venue = ""
        parsed_year = ""
        parsed_title = fallback_stem_display
        stem_match = _CANONICAL_STEM_RE.match(fallback_stem_display)
        if stem_match:
            parsed_venue, parsed_year, parsed_title = (
                stem_match.group(1).strip(),
                stem_match.group(2).strip(),
                stem_match.group(3).replace("_", " ").strip(),
            )
        else:
            yearless_match = _YEARLESS_VENUE_STEM_RE.match(fallback_stem_display)
            if yearless_match:
                raw_v = yearless_match.group(1).strip()
                parsed_venue = "arXiv" if raw_v.lower() == "arxiv" else raw_v
                parsed_title = yearless_match.group(2).replace("_", " ").strip()

        entry_title = (
            _clean_text(lib_meta.get("title"), limit=600)
            or _clean_text(link.get("title"), limit=600)
            or parsed_title
            or raw_name
            or "Untitled Library Source"
        )
        if ("..." in entry_title or "…" in entry_title) and raw_path:
            recovered_md_title = _extract_full_title_from_markdown(raw_path)
            if recovered_md_title:
                entry_title = recovered_md_title
        authors = _normalize_authors(lib_meta.get("authors") or lib_meta.get("author") or link.get("authors"))
        raw_year = _clean_text(lib_meta.get("year") or link.get("year") or parsed_year, limit=32)
        year_match = _YEAR_RE.search(raw_year)
        year = year_match.group(1) if year_match else ""
        venue = _clean_text(
            lib_meta.get("venue")
            or lib_meta.get("journal")
            or lib_meta.get("container_title")
            or link.get("venue")
            or parsed_venue,
            limit=300,
        )
        doi = _clean_text(lib_meta.get("doi") or raw_doi, limit=300)
        if doi.lower().startswith("https://doi.org/"):
            doi = doi[16:].strip()
        elif doi.lower().startswith("http://doi.org/"):
            doi = doi[15:].strip()

        volume = _clean_text(lib_meta.get("volume"), limit=60)
        number = _clean_text(lib_meta.get("issue") or lib_meta.get("number"), limit=60)
        pages = _clean_text(lib_meta.get("pages") or lib_meta.get("page"), limit=80)
        publisher = _clean_text(lib_meta.get("publisher"), limit=160)

        entry_type = "article"
        if venue and re.search(r"\b(?:proc\.?|conference|symposium|workshop|cvpr|iccv|eccv|neurips|icml|iclr|aaai)\b", venue, flags=re.I):
            entry_type = "inproceedings"
        elif not venue and not doi:
            entry_type = "misc"

        citekey = _build_citekey(
            authors=authors,
            year=year,
            title=entry_title,
            used_keys=used_keys,
        )

        by_dedupe_key[dedupe_key] = {
            "citekey": citekey,
            "entry_type": entry_type,
            "title": entry_title,
            "authors": authors,
            "year": year,
            "venue": venue,
            "doi": doi,
            "volume": volume,
            "number": number,
            "pages": pages,
            "publisher": publisher,
            "local_source": fallback_stem_display,
            "excerpts": [link],
        }

    return list(by_dedupe_key.values())


def build_research_note_bibtex(
    title: str,
    source_state: dict[str, Any] | None,
    *,
    library_records: list[dict[str, Any]] | None = None,
) -> tuple[str, int]:
    """Generate a deterministic BibTeX (.bib) file for all traceable sources linked to a research note."""
    resolved_sources = collect_resolved_research_note_sources(
        source_state,
        library_records=library_records,
    )
    entries: list[str] = []
    for item in resolved_sources:
        entry_type = item["entry_type"]
        citekey = item["citekey"]
        fields: list[tuple[str, str]] = [("title", _escape_bibtex(item["title"]))]
        if item["authors"]:
            fields.append(("author", " and ".join(_escape_bibtex(a) for a in item["authors"])))
        if item["venue"]:
            venue_key = (
                "booktitle"
                if entry_type == "inproceedings"
                else ("journal" if entry_type == "article" else "howpublished")
            )
            fields.append((venue_key, _escape_bibtex(item["venue"])))
        if item["year"]:
            fields.append(("year", item["year"]))
        if item["volume"]:
            fields.append(("volume", _escape_bibtex(item["volume"])))
        if item["number"]:
            fields.append(("number", _escape_bibtex(item["number"])))
        if item["pages"]:
            fields.append(("pages", _escape_bibtex(item["pages"])))
        if item["publisher"]:
            fields.append(("publisher", _escape_bibtex(item["publisher"])))
        if item["doi"]:
            fields.append(("doi", _escape_bibtex(item["doi"])))
        if item["local_source"]:
            fields.append(("note", f"Local library source: {_escape_bibtex(item['local_source'])}"))

        body_lines = [f"  {k} = {{{v}}}" for k, v in fields if v]
        entries.append(f"@{entry_type}{{{citekey},\n" + ",\n".join(body_lines) + "\n}")

    safe_note_title = _clean_text(title, limit=180) or "Pi_zaya research note"
    header = [
        f"% Pi_zaya Research Note Bibliography: {safe_note_title}",
        f"% Linked library sources: {len(entries)}",
    ]
    if not entries:
        return "\n".join([*header, "% No linked library papers found in this note."]) + "\n", 0
    return "\n".join(header) + "\n\n" + "\n\n".join(entries) + "\n", len(entries)


def build_research_note_sources_appendix(
    source_state: dict[str, Any] | None,
    *,
    library_records: list[dict[str, Any]] | None = None,
    locale: str = "zh",
) -> tuple[str, int]:
    """Build a traceable Markdown appendix mapping each linked source & excerpt to its exact BibTeX citekey."""
    resolved_sources = collect_resolved_research_note_sources(
        source_state,
        library_records=library_records,
    )
    if not resolved_sources:
        return "", 0

    prefer_zh = str(locale or "").strip().lower().startswith("zh")
    heading = "## 关联文献与 Citekey 证据索引" if prefer_zh else "## Linked Sources & Citekey Evidence Index"
    lines: list[str] = ["---", "", heading, ""]

    for item in resolved_sources:
        citekey = item["citekey"]
        meta_bits: list[str] = []
        if item["authors"]:
            author_preview = ", ".join(item["authors"][:3])
            if len(item["authors"]) > 3:
                author_preview += " et al."
            meta_bits.append(author_preview)
        if item["venue"]:
            meta_bits.append(item["venue"])
        if item["year"]:
            meta_bits.append(item["year"])
        if item["doi"]:
            meta_bits.append(f"DOI: {item['doi']}")
        meta_suffix = f" ({' · '.join(meta_bits)})" if meta_bits else ""
        lines.append(f"- **`[@{citekey}]`** **{item['title']}**{meta_suffix}")

        seen_quotes: set[str] = set()
        for link in list(item["excerpts"])[:8]:
            locator = _format_link_locator(link, prefer_zh=prefer_zh)
            quote = _clean_text(link.get("evidence_quote") or link.get("label"), limit=320)
            sig = f"{locator}|{quote}".lower()
            if not (locator or quote) or sig in seen_quotes:
                continue
            seen_quotes.add(sig)
            if locator and quote:
                lines.append(f"  - *{locator}*: \"{quote}\"")
            elif locator:
                lines.append(f"  - *{locator}*")
            else:
                lines.append(f"  - \"{quote}\"")

    return "\n".join(lines).strip(), len(resolved_sources)


def compose_research_note_markdown_with_sources(
    content_markdown: str,
    source_state: dict[str, Any] | None,
    *,
    library_records: list[dict[str, Any]] | None = None,
    include_sources_appendix: bool = False,
    locale: str = "zh",
) -> tuple[str, int]:
    base = str(content_markdown or "").rstrip()
    if not include_sources_appendix:
        return base, 0
    appendix, count = build_research_note_sources_appendix(
        source_state,
        library_records=library_records,
        locale=locale,
    )
    if not appendix:
        return base, 0
    return f"{base}\n\n{appendix}\n", count
