from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from kb.store import doc_chunks_path, load_docs_index


def _source_variants(value: object) -> set[str]:
    raw = str(value or "").strip().replace("\\", "/")
    if not raw:
        return set()
    variants = {raw.lower()}
    try:
        p = Path(raw)
        if p.name:
            variants.add(p.name.lower())
        if p.stem:
            variants.add(p.stem.lower())
            if p.stem.lower().endswith(".en"):
                variants.add(p.stem[:-3].lower())
        variants.add(str(p.expanduser().resolve(strict=False)).replace("\\", "/").lower())
    except Exception:
        pass
    return {item for item in variants if item}


def _clean_source_display_name(raw_path_or_name: str) -> str:
    clean = str(raw_path_or_name or "").strip()
    if not clean:
        return ""
    if "/" in clean or "\\" in clean:
        clean = Path(clean).name or clean
    for suffix in (".en.md", ".md", ".pdf"):
        if clean.lower().endswith(suffix):
            return clean[: -len(suffix)]
    return clean


def _normalize_positive_pages(values: Any, *, limit: int = 120) -> list[int]:
    if not isinstance(values, (list, tuple, set)):
        return []
    pages: set[int] = set()
    for raw in values:
        try:
            page = int(raw)
        except Exception:
            continue
        if page > 0:
            pages.add(page)
    return sorted(pages)[:limit]


def _extract_excluded_pages_from_chunks(db_path: Path, doc_id: str) -> tuple[list[int], int]:
    chunks_file = doc_chunks_path(db_path, doc_id)
    if not chunks_file.is_file():
        return [], 0
    pages: set[int] = set()
    excluded_chunks = 0
    try:
        with chunks_file.open("r", encoding="utf-8") as handle:
            for line in handle:
                raw = line.strip()
                if not raw:
                    continue
                row = json.loads(raw)
                meta = row.get("meta") if isinstance(row, dict) and isinstance(row.get("meta"), dict) else {}
                if meta.get("evidence_ready") is not False:
                    continue
                excluded_chunks += 1
                explicit = _normalize_positive_pages(meta.get("conversion_quality_unreliable_pages"))
                if explicit:
                    pages.update(explicit)
                    continue
                try:
                    p_start = int(meta.get("page_start") or meta.get("page") or 0)
                    p_end = int(meta.get("page_end") or p_start or 0)
                except Exception:
                    p_start, p_end = 0, 0
                if p_start > 0:
                    for p_num in range(p_start, min(max(p_start, p_end), p_start + 25) + 1):
                        pages.add(p_num)
    except Exception:
        return sorted(pages)[:120], excluded_chunks
    return sorted(pages)[:120], excluded_chunks


def sanitize_excluded_page_sources(value: Any, *, limit: int = 6) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in value:
        if not isinstance(raw, dict):
            continue
        source_path = str(raw.get("source_path") or "").strip()[:800]
        source_name = str(raw.get("source_name") or "").strip()[:240] or _clean_source_display_name(source_path)
        key = (source_path or source_name).replace("\\", "/").lower()
        if not key or key in seen:
            continue
        pages = _normalize_positive_pages(raw.get("excluded_pages"))
        excluded_chunk_count = 0
        try:
            excluded_chunk_count = max(0, int(raw.get("excluded_chunk_count") or 0))
        except Exception:
            excluded_chunk_count = 0
        if not pages and excluded_chunk_count <= 0:
            continue
        seen.add(key)
        out.append(
            {
                "source_name": source_name or "Document",
                "source_path": source_path,
                "excluded_pages": pages,
                "excluded_page_count": len(pages),
                "excluded_chunk_count": excluded_chunk_count,
            }
        )
        if len(out) >= limit:
            break
    return out


def _select_disclosable_hits_for_completed_answer(
    hit_list: list[dict[str, Any]],
    answer: str,
) -> list[dict[str, Any]]:
    if not hit_list:
        return []
    text = str(answer or "")
    cited_nums: set[int] = set()
    for match in re.finditer(r"(?<!\[)\[(\d{1,3})\](?!\])", text):
        num = int(match.group(1))
        if 1 <= num <= len(hit_list):
            cited_nums.add(num)
    for match in re.finditer(r"\[\[CITE:[^:\]\n]+:(\d{1,3})\]\]", text):
        num = int(match.group(1))
        if 1 <= num <= len(hit_list):
            cited_nums.add(num)
    if cited_nums:
        return [hit_list[num - 1] for num in sorted(cited_nums)]
    if len(hit_list) == 1:
        meta_single = hit_list[0].get("meta") if isinstance(hit_list[0].get("meta"), dict) else {}
        try:
            if float(meta_single.get("explicit_doc_match_score") or 0.0) > 0.0:
                return hit_list
        except Exception:
            pass
        return []
    explicit_hits: list[dict[str, Any]] = []
    for hit in hit_list:
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        try:
            explicit_score = float(meta.get("explicit_doc_match_score") or 0.0)
        except Exception:
            explicit_score = 0.0
        if explicit_score > 0.0:
            explicit_hits.append(hit)
    return explicit_hits


_SINGLE_PAPER_SCOPES = {"current_paper", "paper_guide", "single_paper"}
_SELECTED_BASKET_SCOPES = {
    "selected_sources",
    "selected",
    "basket",
    "shelf",
    "research_basket",
    "literature_basket",
}


def collect_excluded_page_sources(
    *,
    db_dir: str | Path | None,
    scope_context: dict[str, Any] | None = None,
    selected_research_context: dict[str, Any] | None = None,
    hits: list[dict[str, Any]] | None = None,
    answer: str | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Identify active scoped or cited documents that have conversion-quarantined pages."""
    if not db_dir:
        return []
    db_path = Path(db_dir).expanduser()
    docs_index = load_docs_index(db_path)
    if not isinstance(docs_index, dict) or not docs_index:
        return []

    explicit_variants: set[str] = set()
    ctx = scope_context if isinstance(scope_context, dict) else {}
    scope = str(ctx.get("query_scope") or "").strip().lower()

    if scope in _SINGLE_PAPER_SCOPES or (
        not scope and (ctx.get("current_source_path") or ctx.get("current_source_name"))
    ):
        explicit_variants.update(_source_variants(ctx.get("current_source_path")))
        explicit_variants.update(_source_variants(ctx.get("current_source_name")))

    if scope in _SELECTED_BASKET_SCOPES and isinstance(selected_research_context, dict):
        for item in list(selected_research_context.get("items") or []):
            if not isinstance(item, dict):
                continue
            for field in ("sourcePath", "source_path", "sourceName", "source_name", "title"):
                explicit_variants.update(_source_variants(item.get(field)))

    candidate_variants = set(explicit_variants)
    hit_list = [hit for hit in list(hits or []) if isinstance(hit, dict)]
    if answer is not None:
        effective_hits = _select_disclosable_hits_for_completed_answer(hit_list, answer)
    elif explicit_variants:
        effective_hits = hit_list
    else:
        effective_hits = []

    for hit in effective_hits:
        meta = hit.get("meta") if isinstance(hit.get("meta"), dict) else {}
        candidate_variants.update(_source_variants(meta.get("source_path")))
        candidate_variants.update(_source_variants(meta.get("source_name")))

    if not candidate_variants:
        return []

    disclosures: list[dict[str, Any]] = []
    for doc_id, rec in docs_index.items():
        if not isinstance(rec, dict):
            continue
        doc_path = str(rec.get("path") or "").strip()
        rec_variants = _source_variants(doc_path)
        if not (candidate_variants & rec_variants):
            continue

        index_status = str(rec.get("index_status") or "").strip().lower()
        gate = rec.get("quality_gate") if isinstance(rec.get("quality_gate"), dict) else {}
        gate_pages = _normalize_positive_pages(gate.get("evidence_unreliable_pages"))
        if index_status != "quality_degraded" and not gate_pages:
            continue

        chunk_pages, excluded_chunks = _extract_excluded_pages_from_chunks(db_path, str(doc_id))
        pages = sorted(set(gate_pages) | set(chunk_pages))[:120]
        if not pages and excluded_chunks <= 0:
            continue

        disclosures.append(
            {
                "source_name": _clean_source_display_name(doc_path) or str(doc_id),
                "source_path": doc_path,
                "excluded_pages": pages,
                "excluded_page_count": len(pages),
                "excluded_chunk_count": excluded_chunks,
            }
        )
        if len(disclosures) >= limit:
            break

    return sanitize_excluded_page_sources(disclosures, limit=limit)
