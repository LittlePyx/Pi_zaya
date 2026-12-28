"""Recover a requested measurement from the same block without changing its citation."""
from __future__ import annotations

import re

from kb.evidence_excerpt_cues import excerpt_cues, fixed_selection, ranking_body
from kb.evidence_questions import QuestionPart, complete_questions
from kb.excerpt_boundaries import (
    MAX_PAIRED_PREVIEW, SENTENCE_SPLIT, displayed_excerpt, numbered_labels, single_page,
)

from .paragraph_context import _safe
from .question_display import visible_scores
from .question_relations import _METRIC, requested_metrics, result_matches
from .question_sentences import _RELATION, _RESULT, _sentences, _supports

_GAIN = re.compile(r"(?<!\w)\d+(?:\.\d+)?\s*(?:%|dB\b)", re.I)
_RESULT_QUERY = re.compile(_RESULT.pattern + r"|分贝|改善")
_AMBIGUOUS = re.compile(r"\b(?:unreported|unknown|unclear|unavailable|except|unless|cannot|never)\b", re.I)


def _eligible(part: QuestionPart, sentence: str) -> bool:
    if not _RELATION.search(sentence) or not result_matches(part.text, sentence):
        return False
    measured = _GAIN.search(sentence)
    if not measured and (part.quantity or len(part.names) < 2):
        return False
    return bool(_METRIC.search(sentence) or measured)


def _bind(hit: dict, sentence: str) -> dict:
    """Keep both adjacent statements when the existing two-sentence renderer permits it."""
    meta = dict(hit["meta"])
    old = meta["local_evidence_excerpt"]
    clipped = meta.get("excerpt_left_clipped") or meta.get("excerpt_right_clipped")
    for key in ("local_excerpt_gaps", "local_excerpt_joined", "excerpt_left_clipped", "excerpt_right_clipped"):
        meta.pop(key, None)
    text = hit["text"]
    if not clipped and text.count(old) == 1 and len(SENTENCE_SPLIT.split(old)) == 1:
        first, last = sorted((old, sentence), key=text.index)
        pair = text[text.index(first):text.index(last) + len(last)]
        if (len(pair) <= MAX_PAIRED_PREVIEW and pair[len(first):-len(last)].isspace()
                and _safe(pair) and first.endswith(".") and last.endswith(".")):
            joined = {**meta, "local_evidence_excerpt": pair, "local_excerpt_joined": True}
            if displayed_excerpt(pair, joined) == pair:
                return {**hit, "meta": joined}
    return {**hit, "meta": {**meta, "local_evidence_excerpt": sentence}}


def result_previews(query: str, hits: list[dict]) -> list[dict]:
    parts = complete_questions(query)
    requested = [j for j, p in enumerate(parts) if _RESULT_QUERY.search(p.text)
                 and (requested_metrics(p.text) or "分贝" in p.text or len(p.names) >= 2)]
    if (not requested or len(hits) < 4 or numbered_labels(query) or re.search("原文|引用编号|参考文献", query)
            or any(fixed_selection(h) for h in hits)
            or len({(h.get("meta") or {}).get("source_path") for h in hits}) != 1):
        return hits
    previews, proposals = {}, {j: [] for j in requested}
    for i, hit in enumerate(hits):
        meta = hit.get("meta") or {}
        raw = meta.get("local_evidence_excerpt")
        body = ranking_body(hit, query)
        if (not raw or raw not in body or not meta.get("source_path") or not meta.get("chunk_id")
                or not single_page(meta) or not isinstance(hit.get("score"), (int, float))
                or not hit["score"] > 0 or meta.get("local_excerpt_sentence")):
            continue
        previews[i] = displayed_excerpt(raw, meta) or raw
        if not _RELATION.search(body):
            continue
        for sentence, _ in _sentences(body):
            if not (_METRIC.search(sentence) or _GAIN.search(sentence)):
                continue
            for j in requested:
                p = parts[j]
                if not _eligible(p, sentence):
                    continue
                score = _supports(p, sentence, excerpt_cues([p], sentence)[0])
                if score >= 4 and hit["text"].count(sentence) == 1:
                    proposals[j].append((score, i, sentence))
    result = hits.copy()
    for j in sorted(requested, key=lambda n: parts[n].text):
        ranked = sorted(proposals[j], reverse=True)
        if not ranked or len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            continue
        _, i, sentence = ranked[0]
        if result[i] is not hits[i] or any(sentence in shown for shown in previews.values()):
            continue
        if _AMBIGUOUS.search(previews[i]) and not (
            len(parts[j].names) >= 2 and "except" in previews[i].casefold()
            and any(n not in previews[i].casefold() for n in parts[j].names)
            and all(n in sentence.casefold() for n in parts[j].names)
        ):
            continue
        if any(visible_scores((parts[j],), hits[k], quote)[0] for k, quote in previews.items()):
            continue
        old = excerpt_cues(parts, previews[i])
        if any(n != j and (cue.value or _supports(p, cue.sentence, cue))
               for n, (p, cue) in enumerate(zip(parts, old))):
            continue
        if any(visible_scores(parts, hits[i], previews[i])):
            continue
        result[i] = _bind(hits[i], sentence)
    return result
