"""Merge complete-question lookups only within one offline BM25 paper."""
from __future__ import annotations

import math
import re
from pathlib import Path

from kb.evidence_excerpt_cues import Cue, _NUMERIC, _REFERENCE, excerpt_cues, fixed_selection, ranking_body
from kb.evidence_page_spans import PageSpan
from kb.evidence_questions import QuestionPart, _MEASUREMENT, complete_questions, question_parts
from kb.excerpt_boundaries import MAX_PREVIEW, numbered_labels, single_page
from kb.multi_evidence_retrieval import search_hits_with_fallback
from kb.product_query_policy import candidate_identity
from kb.render_computation_cache import with_render_computation_cache
from kb.retriever import BM25Retriever
from kb.retrieval_terms import local_term_expansion

from .evidence_sections import body_positions
from .local_passage import prepare_local_passages


def _quote(hit: dict) -> str:
    meta = hit.get("meta") or {}
    return str(meta.get("local_evidence_excerpt") or "")


def _strength(cue: Cue) -> float:
    return cue.score + 3 * cue.value + cue.technical_phrase


def _quantity_supported(part: QuestionPart, cue: Cue) -> bool:
    """An isolated calendar year, label or citation cannot supply a count."""
    if not part.quantity:
        return True
    if "year" in part.keywords:
        return cue.number
    # Keep a four-digit count that resembles a year when it modifies a data unit.
    if re.search(r"\b(?:19|20)\d{2}\s+(?:(?:training|test|validation)\s+)?"
                 r"(?:pairs|samples|images|examples|frames)\b", cue.sentence, re.I):
        return True
    return cue.number and bool(_NUMERIC.search(_REFERENCE.sub(" ", cue.sentence)))


def _passages(part: QuestionPart, retriever: BM25Retriever, root: Path, limit: int) -> list[tuple[dict, str]]:
    query = part.text + "？"
    hits, scores, used, translated, variants = search_hits_with_fallback(
        query, retriever, limit, None, local_db_dir=root, current_paper=True,
        allow_translate=False, allow_expand=False, local_terms=[],
    )
    if translated or len(scores) != len(hits):
        return []
    clean = [hits[i] for i in body_positions(query, hits)[:limit]]
    previews = prepare_local_passages(clean, query, [used, *variants], [])
    return [(hit, _quote(preview)) for hit, preview in zip(clean, previews)
            if not any(preview.get("meta", {}).get(flag) for flag in
                       ("excerpt_left_clipped", "excerpt_right_clipped", "local_excerpt_joined"))]


@with_render_computation_cache
def merge_question_candidates(
    query: str, hits: list[dict], retriever: BM25Retriever, root: Path, limit: int, variants: list[str],
) -> list[dict]:
    parts = complete_questions(query)
    if not parts or limit != 6 or not hits or numbered_labels(query):
        return hits
    if any(fixed_selection(h) for h in hits):
        return hits
    source = candidate_identity(hits[0])[0]
    if not source or any(candidate_identity(h)[0] != source for h in hits):
        return hits
    if any(aliases or exact for aliases, exact in (local_term_expansion(root, p.text + "？") for p in parts)):
        return hits
    joint = prepare_local_passages(hits, query, variants, [])
    rows = [excerpt_cues(parts, _quote(hit)) for hit in joint]
    fragmented = not question_parts(query)
    # A joint hit can be valuable even when its strongest signal ties another.
    # Keep the first four, bound measurements and strong direct topics.
    available = [i for i, row in enumerate(rows) if i >= 4 and "_page_span" not in hits[i]
                 and (fragmented or max(c.score for c in row) < 4)
                 and not _MEASUREMENT.search(_quote(joint[i]) or ranking_body(hits[i], query))
                 and not re.search(r"\d\s*[×x]\s*(?:smaller|larger|faster|slower|more|less)", _quote(joint[i]), re.I)
                 and not any(c.value for c in row)]
    if not available and len(hits) == limit:
        return hits
    leaders = set()
    choices = []
    existing = {candidate_identity(h) for h in hits}
    for j, part in enumerate(parts):
        best = max(range(len(hits)), key=lambda i: _strength(rows[i][j]))
        peak = _strength(rows[best][j])
        if peak:
            leaders.add(best)
        try:
            proposals = _passages(part, retriever, root, limit)
        except (OSError, RuntimeError, ValueError):
            # An unavailable independent lookup cannot invalidate the joint answer.
            return hits
        for rank, (hit, quote) in enumerate(proposals):
            key = candidate_identity(hit)
            meta = hit.get("meta") or {}
            relevance = float(hit.get("score") or 0)
            if (key in existing or key[0] != source or fixed_selection(hit) or not single_page(meta)
                    or not meta.get("chunk_id") or meta.get("structured_kind") or not math.isfinite(relevance)
                    or relevance <= 0
                    or not 30 <= len(quote) <= MAX_PREVIEW or quote not in ranking_body(hit, query)):
                continue
            cue = excerpt_cues([part], quote)[0]
            if not _quantity_supported(part, cue):
                continue
            score = _strength(cue)
            # Names are literal identifiers. A stemmer may shorten the last
            # letter of a name like Atlas, or conflate it with another model.
            named = not part.names or any(
                re.search(r"(?<![\w-])" + re.escape(name) + r"(?![\w-])", cue.sentence, re.I)
                for name in part.names
            )
            if named and score >= 2 and score > peak:
                choices.append((score - peak, score, -rank, part.text, hit, quote))
    if not choices:
        return hits
    available = [i for i in available if i not in leaders]
    result = hits.copy()
    taken = set()
    for _, score, _, topic, proposal, quote in sorted(choices, key=lambda row: row[:4], reverse=True):
        key = candidate_identity(proposal)
        if topic in taken or key in existing:
            continue
        if len(result) < limit:
            pos = len(result)
        elif available:
            pos = min(available, key=lambda i: (max(_strength(c) for c in rows[i]), -i))
            if max(_strength(c) for c in rows[pos]) >= score:
                continue
            available.remove(pos)
        else:
            break
        # A newly retrieved sentence must be pinned to its original chunk, not a normalized copy.
        start = proposal["text"].find(quote)
        if start < 0:
            continue
        hit = dict(proposal, _page_span=PageSpan(start, start + len(quote)))
        result[pos:pos + 1] = [hit]
        existing.add(key)
        taken.add(topic)
    return result
