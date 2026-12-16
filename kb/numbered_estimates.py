"""Find literal, numbered confidence results in the already scoped BM25 snapshot."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import re

from .equation_tags import requested_equation_tags
from .evidence_coverage import bibliography_heading
from .evidence_tables import page_key
from .evidence_title import split_title
from .retrieval_source_scope import scoped_source_groups
from .excerpt_boundaries import MAX_PREVIEW, numbered_labels


_OTHER_OBJECT = re.compile(r"\b(?:fig(?:ure)?s?\.?|tables?)\s*[sS]?\d|[图表]\s*[sS]?\d", re.I)
_PAGE = re.compile(r"第\s*(\d+)\s*页|\bpage\s+(\d+)\b", re.I)


@dataclass(frozen=True)
class Result:
    position: int
    line: int
    source: str
    page: str
    quote: str


def _eligible(chunk: dict):
    meta = chunk.get("meta") or {}
    if (meta.get("structured_kind") or meta.get("citation_plan_evidence_quote")
            or meta.get("local_evidence_excerpt") or bibliography_heading(chunk)):
        return None
    return page_key(chunk)


def index_estimates(chunks: list[dict]) -> dict[str, tuple[Result, ...]]:
    """Store offsets into this index only. Overlapping chunks do not get a second vote."""
    from .converter.measured_displays import estimate_tag

    by_tag = {}
    for i, chunk in enumerate(chunks):
        text = str(chunk.get("text") or "")
        if "%" not in text or ")" not in text or "\x60\x60\x60" in text or "~~~" in text:
            continue
        for number, line in enumerate(text.splitlines()):
            if "%" not in line or not (tag := estimate_tag(line.strip())):
                continue
            if not (key := _eligible(chunk)):
                break
            source, page = key
            quote = line.strip()
            if quote == line:
                by_tag.setdefault(tag, {}).setdefault((source, page, quote), Result(i, number, source, page, quote))
    return {tag: tuple(rows.values()) for tag, rows in by_tag.items()}


def verified_estimate(hit: dict, quote: str) -> bool:
    """On replay neither an arbitrary stored label nor a free-standing value grants support."""
    meta = hit.get("meta") or {}
    if not meta.get("local_numbered_estimate") or not page_key(hit):
        return False
    from .converter.measured_displays import estimate_tag

    return bool(quote and quote == meta.get("citation_plan_evidence_quote")
                and quote in str(hit.get("text") or "").splitlines()
                and estimate_tag(quote) == meta.get("equation_tag") and meta.get("equation_tag"))


def requested_estimates(
    query: str, retriever, hits: list[dict], limit: int, *, source_paths: list[str], selection: list[dict] | None,
) -> list[dict] | None:
    """Use only complete rows from the same source for a list of numbered results."""
    if len(query) > 1600:
        return None
    prompt = re.split(r"(?im)^QUERY SCOPE:", query, maxsplit=1)[0]
    tags = requested_equation_tags(prompt)
    if (not tags or len(tags) > min(limit, 4) or split_title(prompt) or numbered_labels(prompt)
            or _OTHER_OBJECT.search(prompt) or re.search(r"[?？]\s*\S", prompt)):
        return None
    pages = {a or b for a, b in _PAGE.findall(prompt)}
    if len(pages) > 1:
        return None
    index = retriever.numbered_estimates
    sources = {}
    for tag in tags:
        for r in index.get(tag, ()):
            if not pages or r.page in pages:
                sources.setdefault(r.source, {}).setdefault(tag, []).append(r)
    if not sources:
        return None
    rank = {}
    for i, hit in enumerate(hits):
        if key := page_key(hit):
            rank.setdefault(key[0], i)
    selected = []
    for source in sorted(sources, key=lambda k: (rank.get(k, len(hits)), k)):
        matches = sources[source]
        if set(matches) != tags or any(len(rows) != 1 for rows in matches.values()):
            continue
        if selected and len(selected) + len(matches) > limit:
            break
        for tag, (row,) in sorted(matches.items(), key=lambda item: (item[1][0].position, item[1][0].line)):
            chunk = retriever._chunks[row.position]
            if _eligible(chunk) != (row.source, row.page) or len(row.quote) > MAX_PREVIEW:
                return None
            meta = deepcopy(chunk["meta"])
            meta.update(equation_tag=tag, local_numbered_estimate=True, anchor_match_score=4.0,
                        citation_plan_evidence_quote=row.quote)
            hit = dict(text=chunk["text"], meta=meta, score=0.0, id=chunk.get("id", str(row.position)))
            if not verified_estimate(hit, row.quote):
                return None
            selected.append(hit)
    if selection and source_paths and selected:
        # A chunk can contain several displays. Match the actual quotation
        # against the basket item as well as checking the parent chunk.
        quotes = [dict(hit, text=hit["meta"]["citation_plan_evidence_quote"]) for hit in selected]
        allowed = {page_key(h) + (h["text"],) for group in scoped_source_groups(quotes, source_paths, selection)
                   for h in group}
        return [h for h in selected if page_key(h) + (h["meta"]["citation_plan_evidence_quote"],) in allowed]
    return selected or None
