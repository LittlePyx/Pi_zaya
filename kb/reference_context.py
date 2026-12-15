"""Disambiguate a repeated printed reference number using only the citing evidence."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from kb.inpaper_citation_grounding import iter_inpaper_numeric_citations, parse_ref_num_set
from kb.reference_index_fs import _extract_author_year_reference_records_from_md, _norm_source_key


@lru_cache(maxsize=16)
def _unindexed_document(path: Path, modified_ns: int, size: int) -> dict | None:
    """When showing old chats before reindex, do not use stale global ordinals."""
    from kb.reference_index import build_reference_catalog_from_md, parse_reference_line_metadata
    from kb.reference_records import supplementary_index
    from kb.reference_sections import reference_scopes

    if size > 1_500_000:
        # The legacy index cannot prove where a reused ordinal belongs.
        # Leave it unlinked until indexing completes instead of guessing.
        return {"scope_unverified": True}
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    scopes = reference_scopes(text)
    if len(scopes) == 1:
        if _extract_author_year_reference_records_from_md(scopes[0].text):
            return {"scope_unverified": True}
        return None
    catalog = build_reference_catalog_from_md(text)
    return {
        "refs": {str(row["reference_number"]): dict(row, raw=row["reference_text"]) for row in catalog["refs"]},
        "supplementary_sections": supplementary_index(catalog, parse_reference_line_metadata),
    }


def _document(index: dict, path: str, key: str, sha1: str) -> dict:
    docs = index.get("docs") if isinstance(index, dict) else None
    docs = docs if isinstance(docs, dict) else {}
    doc = docs.get(key)
    if not isinstance(doc, dict) and sha1:
        doc = next((z for z in docs.values() if isinstance(z, dict)
                    and str(z.get("sha1") or "").lower() == sha1.lower()), None)
    doc = doc if isinstance(doc, dict) else {}
    if "supplementary_sections" not in doc and key.endswith((".md", ".markdown")) and not key.startswith(("\\\\", "//")):
        try:
            file = Path(path)
            stat = file.stat()
            if file.is_file():
                return _unindexed_document(file, stat.st_mtime_ns, stat.st_size) or doc
        except (OSError, ValueError, RuntimeError):
            pass
    return doc


def rows_for_evidence(
    index: dict, source_path: str, hits: list[dict], number: int = 0, *, sha1: str = "",
) -> dict[int, dict] | None:
    """None keeps normal lookup. An empty mapping means a multi-list match was ambiguous."""
    key = _norm_source_key(source_path)
    doc = _document(index, source_path, key, sha1)
    if doc.get("scope_unverified"):
        return {}
    sections = doc.get("supplementary_sections")
    if not sections:
        refs = doc.get("refs")
        first_row = next(iter(refs.values()), None) if isinstance(refs, dict) else None
        if isinstance(first_row, dict) and first_row.get("synthetic_reference_number"):
            return {}
        return None
    if not isinstance(sections, list) or not all(isinstance(s, dict) for s in sections):
        return {}
    try:
        starts = [int(s.get("start_page") or 0) for s in sections]
        ends = [int(s.get("end_page") or 0) for s in sections]
    except (TypeError, ValueError, OverflowError):
        return {}
    if starts[0] <= 0 or sorted(starts) != starts:
        return {}

    def section_at(page: int) -> int:
        if page <= 0:
            return -1
        for i in range(len(sections), 0, -1):
            section = sections[i-1]
            start = starts[i-1]
            if page == start and section.get("shared_start"):
                return -1
            if page >= start:
                return -1 if ends[i-1] and page > ends[i-1] else i
        return 0

    mentioned, all_scopes = set(), set()
    for h in hits or ():
        meta = h.get("meta") if isinstance(h, dict) else None
        if not isinstance(meta, dict) or _norm_source_key(meta.get("source_path", "")) != key:
            continue
        try:
            first = int(meta.get("page_start") or meta.get("page") or 0)
            last = int(meta.get("page_end") or first)
        except (TypeError, ValueError, OverflowError):
            first = last = 0
        group = section_at(first)
        if first > last or group != section_at(last):
            group = -1
        all_scopes.add(group)
        if number and any(number in parse_ref_num_set(spec, max_items=256)
                          for spec, *_ in iter_inpaper_numeric_citations(str(h.get("text") or "")[:32000])):
            mentioned.add(group)
    possible = mentioned or all_scopes
    if len(possible) != 1 or -1 in possible:
        return {}
    group = possible.pop()
    records = (sections[group-1] if group else doc).get("refs") or {}
    if not isinstance(records, dict):
        return {}
    return {int(k): v for k, v in records.items() if str(k).isdecimal() and len(str(k)) <= 5
            and isinstance(v, dict) and not v.get("synthetic_reference_number")}


def lookup_cited_reference(resolve, index: dict, path: str, n: int, hits: list[dict], **kwargs):
    """Return a separate signal to prohibit cross-list fallback on an absent entry."""
    rows = rows_for_evidence(index, path, hits, n, sha1=kwargs.get("source_sha1", ""))
    if rows is None:
        return resolve(index, path, n, **kwargs), False
    if n not in rows:
        return None, True
    return {"source_path": path, "source_name": Path(path).name, "ref_num": n, "ref": rows[n]}, True
