"""Request-local views of the existing ranked lists, before public truncation."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import islice

from kb.evidence_excerpt_cues import fixed_selection
from kb.excerpt_boundaries import single_page
from kb.product_query_policy import candidate_identity

# Independent of both the BM25 search limit and the number of references.
INITIAL_DEPTH = 12
MAX_DEPTH = 20


@dataclass
class Block:
    hit: dict
    ranks: dict[str, int] = field(default_factory=dict)


class QuestionPool:
    """Deduplicate blocks without dropping each complete question's own rank."""

    def __init__(self, source: str):
        self.source = source
        self.deferred = False
        self.blocks: dict[tuple[str, str], Block] = {}

    def add(self, question: str, rows) -> None:
        # The empty key denotes the joint query. Keep the actual positions
        # even if a row is ineligible for sentence-level competition.
        for rank, hit in enumerate(islice(rows, MAX_DEPTH), 1):
            key = candidate_identity(hit)
            meta = hit.get("meta") or {}
            score = float(hit.get("score") or 0)
            if (key[0] != self.source or not meta.get("chunk_id") or fixed_selection(hit)
                    or not single_page(meta) or not (math.isfinite(score) and score > 0)):
                continue
            block = self.blocks.setdefault(key, Block(hit))
            if block.hit.get("text") != hit.get("text") or block.hit["meta"]["page_start"] != meta["page_start"]:
                continue
            block.ranks.setdefault(question, rank)
