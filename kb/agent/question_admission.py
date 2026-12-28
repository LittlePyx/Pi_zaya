"""Add independently verified sentences without evicting a different question's answer."""
from __future__ import annotations

import re

from kb.chinese_answer_slots import _REASON
from kb.evidence_excerpt_cues import excerpt_cues, fixed_selection, ranking_body
from kb.evidence_questions import QuestionPart, _MEASUREMENT
from kb.excerpt_boundaries import SENTENCE_SPLIT, single_page
from kb.product_query_policy import candidate_identity

from .local_passage import prepare_local_passages
from .question_pool import QuestionPool
from .question_spans import combine_spans
from .question_sentences import _RELATION, _SETTING, _sentences, _supports, rank_sentences


def _other_answer(hit: dict, query: str, others: list[QuestionPart]) -> bool:
    # A table fragment or a heading can hide the only procedure or result
    # for a different question later in the same chunk.
    text = ranking_body(hit, query)
    if any(re.search("原因|归因|为什么|为何", p.text) for p in others) and any(
        _REASON.search(s) and _RELATION.search(s) for s in SENTENCE_SPLIT.split(text)
    ):
        return True
    for sentence, _ in _sentences(text, allow_qualified=True):
        for p, c in zip(others, excerpt_cues(others, sentence)):
            if _supports(p, sentence, c) or c.value:
                return True
            if c.score >= 2 and ((_SETTING.search(sentence) and _MEASUREMENT.search(sentence))
                                 or _RELATION.search(sentence) and len(c.terms) >= 2):
                return True
    return False


def admit_sentences(
    query: str, parts: tuple[QuestionPart, ...], pool: QuestionPool, hits: list[dict], variants: list[str],
) -> list[dict]:
    if not pool.blocks or len(hits) != 6 or any(
        fixed_selection(h) or not single_page(h.get("meta") or {}) for h in hits
    ):
        return hits
    answers = rank_sentences(query, parts, pool)
    if not any(answers.values()):
        return hits
    previews = prepare_local_passages(hits, query, variants, [])
    raw = [str(h["meta"].get("local_evidence_excerpt") or "") for h in previews]
    rows = [excerpt_cues(parts, s) for s in raw]
    existing = {candidate_identity(h): i for i, h in enumerate(hits)}
    protected = {i for i, row in enumerate(rows)
                 if i < 4 or "_page_span" in hits[i] or _MEASUREMENT.search(raw[i])
                 or any(c.value or _supports(p, c.sentence, c) for p, c in zip(parts, row))}
    ordered = sorted(parts, key=lambda p: (-answers[p.text][0].score if answers[p.text] else 0, p.text))
    result = hits.copy()
    for p in ordered:
        proposals = answers[p.text]
        if not proposals:
            continue
        best = proposals[0]
        hit = pool.blocks[best.key].hit
        quote = hit["text"][best.span.start:best.span.end]
        if any(quote in s for s in raw):
            continue
        j = parts.index(p)
        if any(_supports(p, row[j].sentence, row[j]) >= best.score for row in rows):
            continue
        if best.key in existing:
            i = existing[best.key]
            if (result[i].get("text") != hit["text"] or not raw[i]
                    or result[i]["meta"]["page_start"] != hit["meta"]["page_start"]):
                continue
            span = combine_spans(result[i], [best.span], raw[i])
            if span is None:
                continue
            meta = {**result[i]["meta"], "local_excerpt_joined": True}
            result[i] = dict(result[i], _page_span=span, meta=meta)
            raw[i] = hit["text"][span.start:span.end]
            rows[i] = excerpt_cues(parts, raw[i])
            protected.add(i)
            continue
        slots = [i for i in range(4, 6) if i not in protected and all(
            c.score < 2 or (col == j and best.score > c.score)
            or any(k != i and other[col].score >= c.score for k, other in enumerate(rows))
            for col, c in enumerate(rows[i]))]
        # A second timing number elsewhere in a chunk is not a reason to
        # withhold an answer when the requested setting already has a value.
        others = [other for col, other in enumerate(parts) if col != j and not any(
            row[col].value or _supports(other, row[col].sentence, row[col]) >= 4 for row in rows
        )]
        slots = [i for i in slots if not others or not _other_answer(result[i], query, others)]
        if not slots:
            continue
        i = min(slots, key=lambda n: (max(c.score for c in rows[n]), -n))
        result[i] = dict(hit, _page_span=best.span)
        raw[i] = quote
        rows[i] = excerpt_cues(parts, quote)
        protected.add(i)
        existing[best.key] = i
    return result
