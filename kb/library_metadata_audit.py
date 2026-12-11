from __future__ import annotations

import hashlib
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

from kb.citation_meta import extract_first_doi, fetch_best_crossref_meta
from kb.file_ops import _list_pdf_paths_fast, _resolve_md_output_paths
from kb.library_store import LibraryStore

METADATA_AUDIT_FIELDS: tuple[str, ...] = ("title", "authors", "year", "venue", "doi")

_PLACEHOLDER_VALUES = {
    "",
    "unknown",
    "[unknown]",
    "[unknown authors]",
    "unknown authors",
    "unknown author",
    "n/a",
    "na",
    "none",
    "null",
    "-",
    "—",
}

_FILENAME_VENUE_ALIASES: dict[str, str] = {
    "natphoton": "Nature Photonics",
    "natcommun": "Nature Communications",
    "natmethods": "Nature Methods",
    "natphys": "Nature Physics",
    "nature": "Nature",
    "science": "Science",
    "sciadv": "Science Advances",
    "oe": "Optics Express",
    "ol": "Optics Letters",
    "optica": "Optica",
    "lpr": "Laser & Photonics Reviews",
    "lsa": "Light: Science & Applications",
    "apl": "Applied Physics Letters",
    "prl": "Physical Review Letters",
    "pra": "Physical Review A",
    "cvpr": "CVPR",
    "iccv": "ICCV",
    "eccv": "ECCV",
    "neurips": "NeurIPS",
    "nips": "NeurIPS",
    "icml": "ICML",
    "iclr": "ICLR",
    "aaai": "AAAI",
    "icip": "ICIP",
    "icassp": "ICASSP",
    "tpami": "IEEE TPAMI",
    "tip": "IEEE TIP",
    "tci": "IEEE Transactions on Computational Imaging",
    "spm": "IEEE Signal Processing Magazine",
    "arxiv": "arXiv",
}

_FILENAME_PREFIX_YEAR_RE = re.compile(
    r"^(?P<venue>[A-Za-z][A-Za-z0-9 &.,]{0,44})-(?P<year>19\d{2}|20\d{2})-(?P<title>.+)$"
)
_FILENAME_ARXIV_NO_YEAR_RE = re.compile(r"^arXiv-(?P<title>.+)$", re.IGNORECASE)
_ARXIV_ID_RE = re.compile(r"\barXiv\s*:\s*(?P<yy>\d{2})(?P<mm>\d{2})\.(?P<num>\d{4,5})(?:v\d+)?\b", re.IGNORECASE)
_HEADING_RE = re.compile(r"^\s*#\s+(.+?)\s*$")
_NON_AUTHOR_KEYWORDS_RE = re.compile(
    r"\b(?:abstract|introduction|universit\w*|institute|department|laboratory|school|college|center|centre|hospital|"
    r"email|correspondence|received|accepted|published|keywords|index\s+terms|copyright|ieee|osa|optica|springer|"
    r"elsevier|nature|arxiv|doi|http|www|camera|imaging|learning|network|system|method|review|supplement)\b|@",
    re.IGNORECASE,
)


def _normalize_ligatures(text: str) -> str:
    s = unicodedata.normalize("NFKC", str(text or ""))
    return re.sub(r"\s+", " ", s).strip()


def _clean_field_value(field: str, value: Any) -> str:
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                fam = str(item.get("family") or "").strip()
                giv = str(item.get("given") or "").strip()
                name = str(item.get("name") or f"{fam} {giv}".strip()).strip()
                if name:
                    parts.append(name)
            else:
                txt = str(item or "").strip()
                if txt:
                    parts.append(txt)
        raw = ", ".join(parts)
    else:
        raw = str(value or "")
    clean = _normalize_ligatures(raw)
    if clean.lower() in _PLACEHOLDER_VALUES:
        return ""
    if field == "doi":
        clean = re.sub(r"^https?://(?:dx\.)?doi\.org/", "", clean, flags=re.IGNORECASE).strip(" .,;()[]<>")
        return clean if clean.lower().startswith("10.") else ""
    if field == "year":
        m = re.search(r"\b(19\d{2}|20\d{2})\b", clean)
        return m.group(1) if m else ""
    return clean


def _expand_venue_hint(raw_venue: str) -> str:
    clean = _normalize_ligatures(raw_venue).strip(" -_.,")
    if not clean:
        return ""
    key = re.sub(r"[^a-z0-9]+", "", clean.lower())
    return _FILENAME_VENUE_ALIASES.get(key, clean)


def _extract_current_fields(meta: dict[str, Any]) -> dict[str, str]:
    venue_val = (
        meta.get("venue")
        or meta.get("journal")
        or meta.get("conference")
        or ""
    )
    return {
        "title": _clean_field_value("title", meta.get("title") or meta.get("display_title")),
        "authors": _clean_field_value("authors", meta.get("authors")),
        "year": _clean_field_value("year", meta.get("year")),
        "venue": _clean_field_value("venue", venue_val),
        "doi": _clean_field_value("doi", meta.get("doi") or meta.get("doi_url")),
    }


def _extract_authors_from_md_header(head_lines: list[str], title_line_idx: int) -> str:
    if title_line_idx < 0:
        return ""
    candidates: list[str] = []
    for line in head_lines[title_line_idx + 1 : title_line_idx + 12]:
        raw_trim = line.strip()
        if raw_trim.startswith("[") and raw_trim.endswith("]"):
            continue
        stripped = _normalize_ligatures(re.sub(r"\{[^}]*\}|[*_`$^~∗†‡§¶]|<!--[^>]*-->", " ", raw_trim))
        stripped = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", stripped)
        stripped = re.sub(r"(?<=[A-Za-z])\d+(?:,\d+)*\b", "", stripped)
        stripped = re.sub(r"\b\d+\b", " ", stripped)
        stripped = re.sub(r"\s+", " ", stripped).strip(" ,;·•[]()")
        if not stripped:
            continue
        if stripped.startswith("#"):
            break
        if _NON_AUTHOR_KEYWORDS_RE.search(stripped):
            if candidates:
                break
            continue
        if len(stripped) > 220 or len(stripped) < 4:
            continue
        tokens = [tok.strip(" ,;·•") for tok in re.split(r",|\band\b|&|;", stripped) if tok.strip(" ,;·•")]
        valid_names = [
            tok
            for tok in tokens
            if 2 <= len(tok.split()) <= 5 and re.search(r"[A-Za-z\u4e00-\u9fff]{2,}", tok)
        ]
        if len(valid_names) >= 1 and len(valid_names) >= max(1, len(tokens) - 1):
            candidates.extend(valid_names)
            break
    if not candidates:
        return ""
    if len(candidates) > 6:
        return ", ".join(candidates[:5]) + ", et al."
    return ", ".join(candidates)


def infer_local_citation_suggestions(
    *,
    pdf_path: Path,
    md_path: Path | None,
    existing_meta: dict[str, Any],
) -> dict[str, str]:
    suggested: dict[str, str] = {}

    hint_title = _clean_field_value("title", existing_meta.get("_kb_name_title"))
    hint_venue = _expand_venue_hint(str(existing_meta.get("_kb_name_venue") or ""))
    hint_year = _clean_field_value("year", existing_meta.get("_kb_name_year"))
    if hint_title and "..." not in hint_title:
        suggested["title"] = hint_title.replace("- ", ": ") if hint_title.count("- ") == 1 else hint_title
    if hint_venue:
        suggested["venue"] = hint_venue
    if hint_year:
        suggested["year"] = hint_year

    display_full = str(existing_meta.get("_kb_display_full_name") or pdf_path.name).strip()
    stem = re.sub(r"\.pdf$", "", display_full, flags=re.IGNORECASE).strip()
    m = _FILENAME_PREFIX_YEAR_RE.match(stem)
    if m:
        v = _expand_venue_hint(m.group("venue"))
        y = _clean_field_value("year", m.group("year"))
        t = _normalize_ligatures(m.group("title")).strip(" -_")
        if v and "venue" not in suggested:
            suggested["venue"] = v
        if y and "year" not in suggested:
            suggested["year"] = y
        if t and "..." not in t and "title" not in suggested:
            suggested["title"] = t
    else:
        m_arxiv = _FILENAME_ARXIV_NO_YEAR_RE.match(stem)
        if m_arxiv:
            suggested.setdefault("venue", "arXiv")
            t = _normalize_ligatures(m_arxiv.group("title")).strip(" -_")
            if t and "..." not in t:
                suggested.setdefault("title", t)

    if md_path is not None and md_path.is_file():
        try:
            raw_md = md_path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            raw_md = ""
        if raw_md:
            head_chunk = raw_md[:4500]
            doi = extract_first_doi(head_chunk)
            if doi:
                clean_doi = _clean_field_value("doi", doi)
                if clean_doi:
                    suggested["doi"] = clean_doi
            arxiv_match = _ARXIV_ID_RE.search(head_chunk)
            if arxiv_match:
                yy = arxiv_match.group("yy")
                mm = arxiv_match.group("mm")
                num = arxiv_match.group("num")
                suggested.setdefault("doi", f"10.48550/arXiv.{yy}{mm}.{num}")
                suggested.setdefault("venue", "arXiv")
                year_num = int(yy)
                inferred_year = f"19{yy}" if year_num >= 91 else f"20{yy}"
                suggested.setdefault("year", inferred_year)

            head_lines = head_chunk.splitlines()[:45]
            title_idx = -1
            for idx, line in enumerate(head_lines):
                hm = _HEADING_RE.match(line)
                if hm:
                    cand_h = _normalize_ligatures(re.sub(r"[*_`]", "", hm.group(1))).strip()
                    if len(cand_h) >= 8 and not cand_h.lower().startswith(("abstract", "contents", "references")):
                        suggested["title"] = cand_h
                        title_idx = idx
                        break
            authors = _extract_authors_from_md_header(head_lines, title_idx)
            if authors:
                suggested["authors"] = authors

    return {k: v for k, v in suggested.items() if k in METADATA_AUDIT_FIELDS and v}


def _compute_file_sha1(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_store_records_by_path(lib_store: LibraryStore) -> dict[str, dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for rec in lib_store.list_citation_records(limit=10000):
        raw_p = str(rec.get("path") or "").strip()
        if not raw_p:
            continue
        p = Path(raw_p)
        by_key[str(p.resolve(strict=False)).casefold()] = rec
        by_key[p.name.casefold()] = rec
    return by_key


def audit_library_citation_metadata(
    *,
    lib_store: LibraryStore,
    pdf_dir: Path,
    md_dir: Path,
) -> dict[str, Any]:
    pdf_paths = sorted(_list_pdf_paths_fast(pdf_dir), key=lambda p: p.name.casefold())
    records_by_key = _load_store_records_by_path(lib_store)

    items: list[dict[str, Any]] = []
    missing_counts: dict[str, int] = {field: 0 for field in METADATA_AUDIT_FIELDS}
    complete_count = 0

    for pdf_path in pdf_paths:
        resolved_key = str(pdf_path.resolve(strict=False)).casefold()
        rec = records_by_key.get(resolved_key) or records_by_key.get(pdf_path.name.casefold()) or {}
        raw_meta = rec.get("citation_meta") if isinstance(rec.get("citation_meta"), dict) else {}
        current = _extract_current_fields(raw_meta)

        _, md_main, md_exists = _resolve_md_output_paths(md_dir, pdf_path)
        local_suggestions = infer_local_citation_suggestions(
            pdf_path=pdf_path,
            md_path=md_main if md_exists else None,
            existing_meta=raw_meta,
        )

        missing_fields = [field for field in METADATA_AUDIT_FIELDS if not current.get(field)]
        for field in missing_fields:
            missing_counts[field] += 1
        if not missing_fields:
            complete_count += 1

        fill_suggestions = {
            field: local_suggestions[field]
            for field in missing_fields
            if local_suggestions.get(field)
        }
        display_name = str(raw_meta.get("_kb_display_full_name") or pdf_path.name).strip() or pdf_path.name

        items.append(
            {
                "pdf_name": pdf_path.name,
                "display_name": display_name,
                "sha1": str(rec.get("sha1") or ""),
                "md_exists": md_exists,
                "status": "complete" if not missing_fields else "incomplete",
                "missing_fields": missing_fields,
                "current": current,
                "suggested": fill_suggestions,
                "has_suggestions": bool(fill_suggestions),
            }
        )

    return {
        "ok": True,
        "summary": {
            "total": len(items),
            "complete": complete_count,
            "incomplete": len(items) - complete_count,
            "missing_counts": missing_counts,
        },
        "items": items,
    }


def _persist_merged_citation_meta(
    *,
    lib_store: LibraryStore,
    pdf_path: Path,
    existing_rec: dict[str, Any],
    merged_meta: dict[str, Any],
) -> None:
    resolved_str = str(pdf_path.resolve(strict=False))
    stored_path_str = str(existing_rec.get("path") or "").strip()
    sha1 = str(existing_rec.get("sha1") or "").strip()
    if stored_path_str:
        lib_store.set_citation_meta(Path(stored_path_str), merged_meta)
    elif sha1:
        lib_store.upsert(sha1, Path(resolved_str), citation_meta=merged_meta)
    else:
        computed_sha1 = _compute_file_sha1(pdf_path)
        lib_store.upsert(computed_sha1, Path(resolved_str), citation_meta=merged_meta)


def enrich_library_citation_metadata(
    *,
    lib_store: LibraryStore,
    pdf_dir: Path,
    md_dir: Path,
    pdf_names: list[str] | None = None,
    use_crossref: bool = False,
    crossref_budget_s: float = 12.0,
    apply: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    pdf_paths = sorted(_list_pdf_paths_fast(pdf_dir), key=lambda p: p.name.casefold())
    target_set = {str(name or "").strip().casefold() for name in (pdf_names or []) if str(name or "").strip()}
    records_by_key = _load_store_records_by_path(lib_store)
    deadline = time.monotonic() + max(1.0, float(crossref_budget_s or 12.0))

    updated_items: list[dict[str, Any]] = []
    updated_count = 0
    crossref_hits = 0

    for pdf_path in pdf_paths:
        if target_set and pdf_path.name.casefold() not in target_set:
            continue
        resolved_key = str(pdf_path.resolve(strict=False)).casefold()
        rec = records_by_key.get(resolved_key) or records_by_key.get(pdf_path.name.casefold()) or {}
        raw_meta = dict(rec.get("citation_meta") if isinstance(rec.get("citation_meta"), dict) else {})
        current = _extract_current_fields(raw_meta)
        missing_before = [f for f in METADATA_AUDIT_FIELDS if not current.get(f)]
        if not missing_before and not overwrite and not target_set:
            continue

        _, md_main, md_exists = _resolve_md_output_paths(md_dir, pdf_path)
        local_cand = infer_local_citation_suggestions(
            pdf_path=pdf_path,
            md_path=md_main if md_exists else None,
            existing_meta=raw_meta,
        )

        proposed = dict(current)
        changed_fields: list[str] = []
        for field in METADATA_AUDIT_FIELDS:
            val = _clean_field_value(field, local_cand.get(field))
            if val and (overwrite or not proposed.get(field)):
                if proposed.get(field) != val:
                    proposed[field] = val
                    changed_fields.append(field)

        still_missing = [f for f in METADATA_AUDIT_FIELDS if not proposed.get(f)]
        if (
            use_crossref
            and still_missing
            and time.monotonic() < deadline
            and (proposed.get("title") or proposed.get("doi"))
        ):
            try:
                cr = fetch_best_crossref_meta(
                    query_title=proposed.get("title", ""),
                    expected_year=proposed.get("year", ""),
                    expected_venue=proposed.get("venue", ""),
                    doi_hint=proposed.get("doi", ""),
                    min_score=0.88,
                    allow_title_only=True,
                )
            except Exception:
                cr = None
            if isinstance(cr, dict):
                cr_used = False
                for field in METADATA_AUDIT_FIELDS:
                    val = _clean_field_value(field, cr.get(field))
                    if val and (overwrite or not proposed.get(field)):
                        if proposed.get(field) != val:
                            proposed[field] = val
                            if field not in changed_fields:
                                changed_fields.append(field)
                            cr_used = True
                if cr_used:
                    crossref_hits += 1

        if changed_fields and apply:
            merged_meta = dict(raw_meta)
            for field in METADATA_AUDIT_FIELDS:
                if proposed.get(field):
                    merged_meta[field] = proposed[field]
            _persist_merged_citation_meta(
                lib_store=lib_store,
                pdf_path=pdf_path,
                existing_rec=rec,
                merged_meta=merged_meta,
            )
            updated_count += 1

        updated_items.append(
            {
                "pdf_name": pdf_path.name,
                "changed": bool(changed_fields),
                "changed_fields": changed_fields,
                "proposed": proposed,
                "missing_after": [f for f in METADATA_AUDIT_FIELDS if not proposed.get(f)],
            }
        )

    audit_after = audit_library_citation_metadata(lib_store=lib_store, pdf_dir=pdf_dir, md_dir=md_dir)
    return {
        "ok": True,
        "applied": bool(apply),
        "updated_count": updated_count,
        "crossref_hits": crossref_hits,
        "results": updated_items,
        "audit": audit_after,
    }


def save_library_citation_metadata_override(
    *,
    lib_store: LibraryStore,
    pdf_dir: Path,
    md_dir: Path,
    pdf_name: str,
    fields: dict[str, Any],
) -> dict[str, Any]:
    clean_name = Path(str(pdf_name or "").strip()).name
    if not clean_name:
        raise ValueError("pdf_name is required")
    pdf_path = (pdf_dir / clean_name).resolve(strict=False)
    if not pdf_path.is_file() or pdf_dir.resolve(strict=False) not in pdf_path.parents:
        raise FileNotFoundError(f"PDF not found in library: {clean_name}")

    records_by_key = _load_store_records_by_path(lib_store)
    rec = records_by_key.get(str(pdf_path).casefold()) or records_by_key.get(clean_name.casefold()) or {}
    merged_meta = dict(rec.get("citation_meta") if isinstance(rec.get("citation_meta"), dict) else {})

    for field in METADATA_AUDIT_FIELDS:
        if field not in fields:
            continue
        cleaned = _clean_field_value(field, fields.get(field))
        if cleaned:
            merged_meta[field] = cleaned
        else:
            merged_meta.pop(field, None)

    _persist_merged_citation_meta(
        lib_store=lib_store,
        pdf_path=pdf_path,
        existing_rec=rec,
        merged_meta=merged_meta,
    )
    audit_after = audit_library_citation_metadata(lib_store=lib_store, pdf_dir=pdf_dir, md_dir=md_dir)
    saved_item = next((item for item in audit_after["items"] if item["pdf_name"] == clean_name), None)
    return {
        "ok": True,
        "item": saved_item,
        "summary": audit_after["summary"],
    }
