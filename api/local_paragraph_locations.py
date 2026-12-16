"""Locate an unpaginated local excerpt only inside its original complete paragraph."""
from __future__ import annotations

from hashlib import sha256
import re

from api.local_excerpt_source import live_markdown, unique_excerpt
from kb.agent.excerpt_context import detached_cells, title_or_ticks
from kb.evidence_coverage import bibliography_fragment
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_BINDING
from kb.source_blocks import build_source_blocks, doc_id_for_path


_SPECIAL = (
    "heading_path", "block_id", "block_ids", "anchor_id", "anchor", "anchor_kind",
    "structured_kind", "local_table_row", "local_figure_tag", "local_equation_image",
    "citation_plan_evidence_quote", "conversion_fallback_kinds", "conversion_fallback_kind",
)
_NON_PROSE = re.compile(
    r"(?im)^[ \t]*(?:[-*+]\s|[•●]|(?:figure|fig\.?|table|algorithm)\s*\w?\d|[图表]\s*\d)"
    r"|[|<>\x60]|\s&\s[^\n]{0,160}\s&\s|!\[|\]\("
)


def _read(source: str):
    if not (live := live_markdown(source, 4 * 1024 * 1024)):
        return None
    path, text = live
    if re.search(r"<!--\s*kb_page\b", text, re.I):
        return None
    return text, build_source_blocks(text, doc_id=doc_id_for_path(path))


def bind_paragraph(slot: dict, hit: dict, cache: dict) -> None:
    """The slot, not a row number from an old index, carries the live reader identity."""
    meta = hit["meta"]
    if ("page_start" in meta or "page_end" in meta or meta.get("evidence_ready") is False
            or not isinstance(hit.get("text"), str)
            or any(meta.get(key) for key in _SPECIAL) or not (meta.get("chunk_id") or hit.get("id"))):
        return
    quote, source = slot["evidence_quote"], slot["source_path"]
    passage = str(hit.get("text") or "").strip()
    if (not 16 <= len(quote) <= MAX_BINDING or len(passage) > 32000
            or quote != meta.get("local_evidence_excerpt") or not unique_excerpt(passage, quote)):
        return
    try:
        if source not in cache:
            cache[source] = _read(source)
        if not cache[source]:
            return
        text, blocks = cache[source]
        if not unique_excerpt(text, quote):
            return
        found = [b for b in blocks if quote in b.get("raw_text", "")]
        if len(found) != 1:
            return
        block = found[0]
        raw = block["raw_text"]
        lines = text.splitlines()
        original = "\n".join(lines[block["line_start"] - 1:block["line_end"]]).strip()
        if (block["kind"] != "paragraph" or block["heading_path"] or not block["block_id"] or not block["anchor_id"]
                or original != raw or f"\n{raw}\n" not in f"\n{passage}\n" or BLOCK_BOUNDARY.search(raw)
                or _NON_PROSE.search(raw) or detached_cells(raw) or title_or_ticks(raw) or bibliography_fragment(raw)):
            return
        slot.update(block_id=block["block_id"], anchor_id=block["anchor_id"], anchor_kind="paragraph",
                    paragraph_sha256=sha256(raw.encode("utf-8")).hexdigest())
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        # Source changed, missing or unreadable. No guessed page or block.
        return
