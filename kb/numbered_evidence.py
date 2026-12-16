"""Shared page and excerpt constraints for literal lookups in a scoped index."""
from __future__ import annotations

import re

from .evidence_tables import page_key
from .retrieval_source_scope import scoped_source_groups


_PAGE = re.compile(r"第\s*(\d+)\s*页|\bpage\s+(\d+)\b", re.I)


def requested_pages(prompt: str) -> set[str]:
    return {a or b for a, b in _PAGE.findall(prompt)}


def selected_quotes(hits: list[dict], source_paths: list[str], selection: list[dict] | None) -> list[dict]:
    """A selected chunk may contain multiple objects. Bind the literal quotation too."""
    if not (selection and source_paths and hits):
        return hits
    from .equation_images import location_only

    quotes = [hit if location_only(hit) else dict(hit, text=hit["meta"]["citation_plan_evidence_quote"])
              for hit in hits]
    allowed = {(page_key(h), h["text"]) for group in scoped_source_groups(quotes, source_paths, selection) for h in group}
    return [hit for hit, q in zip(hits, quotes) if (page_key(q), q["text"]) in allowed]
