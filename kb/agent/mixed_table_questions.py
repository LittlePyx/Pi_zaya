"""Recover one independent setup answer without changing a numbered table or its pair."""
from __future__ import annotations

import math
import re
from pathlib import Path

from kb.evidence_excerpt_cues import _GRID, _NUMERIC, _REFERENCE, excerpt_cues, fixed_selection, ranking_body
from kb.evidence_fields import field_value, requested_fields
from kb.evidence_page_spans import PageSpan
from kb.evidence_questions import QuestionPart, _MEASUREMENT, complete_questions, mentions_name, settings
from kb.evidence_tables import _labels, page_key, roman_table_labels, table_request
from kb.excerpt_boundaries import MAX_PREVIEW, SENTENCE_SPLIT, numbered_labels
from kb.product_query_policy import candidate_identity
from kb.render_computation_cache import with_render_computation_cache
from kb.retrieval_terms import local_term_expansion
from kb.retriever import BM25Retriever

from .local_passage import prepare_local_passages
from .question_candidates import _passages, _quote


_COUNT = re.compile(
    r"\b(?:contains?|comprises?|consists? of|includes?|has)\s+(?:a total of\s+)?"
    r"\d+(?:,\d{3})*\s+(?:[a-z-]+\s+){0,2}(images?|samples?|frames?|videos?)\b", re.I,
)
_EXAMPLE_ID = re.compile(
    r"\b(?:images?|samples?|frames?|examples?)\s+(?:labelled|labeled|numbered)\s+\d+"
    r"(?:\s*(?:,|and|or)\s*\d+)*\b", re.I,
)
_UNSAFE = re.compile(r"\b(?:no|not|never|may|could|might|unless|except|if|previous|prior|without)\b", re.I)
_HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z][A-Za-z -]{1,45}\r?\n){1,2}")


def _kind(part: QuestionPart) -> str:
    if len(part.names) > 1:
        return ""
    if {"crop", "dataset"} <= part.keywords and not part.names:
        return "crop"
    if part.quantity and part.names and re.search(r"(?:多少|几)[张幅个段帧]?(?:图像|图片|样本|视频|帧)", part.text):
        return "count"
    if part.quantity and not part.names and len(requested_fields(part)) == 1 and part.conditions:
        return "parameter"
    return ""


def _setup(part: QuestionPart, sentence: str) -> bool:
    if _UNSAFE.search(sentence) or not part.conditions <= settings(sentence):
        return False
    kind = _kind(part)
    if kind == "crop":
        return bool(re.search(r"\d+\s*[x×]\s*\d+\s+(?:(?:center|random)\s+)?crops?\b", sentence, re.I)
                    and re.search(r"\bdata\s*sets?\b", sentence, re.I))
    if kind == "parameter":
        return (field_value(requested_fields(part), sentence) and excerpt_cues([part], sentence)[0].value
                and bool(re.search(r"\bwe (?:set|train|use|adopt|choose)\b", sentence, re.I)))
    if kind != "count" or not (match := _COUNT.search(sentence)):
        return False
    return bool(match[1].lower().rstrip("s") in part.keywords and re.search(
        r"(?<![\w-])" + re.escape(part.names[0]) + r"(?:\s+data\s*set)?(?:\s*\[\d+\])?"
        r"(?:,?\s+(?:which|that))?\s+$", sentence[:match.start()], re.I,
    ))


def _open(hit: dict) -> bool:
    """Protect bound answers, table labels, markup and existing page anchors."""
    text = str(hit.get("text") or "")
    return bool(page_key(hit) and not fixed_selection(hit) and "_page_span" not in hit
                and not _labels(text) and not roman_table_labels(text) and "|" not in text
                and "<table" not in text.lower() and not (hit.get("meta") or {}).get("local_evidence_excerpt"))


def _unique_passage(part, query, retriever, root, limit, hits):
    existing = {candidate_identity(h) for h in hits}
    source = candidate_identity(hits[0])[0]
    found = {}
    for hit, quote in _passages(part, retriever, root, limit, existing):
        key = candidate_identity(hit)
        score = float(hit.get("score") or 0)
        if (key in existing or key[0] != source or not _open(hit) or not hit["meta"].get("chunk_id")
                or not math.isfinite(score) or score <= 0):
            continue
        body = ranking_body(hit, query)
        if not quote or quote not in body:
            continue
        for raw in SENTENCE_SPLIT.split(quote):
            # A heading may precede the statement. Never drop a qualifying line.
            sentence = _HEADING.sub("", raw.strip())
            if (30 <= len(sentence) <= MAX_PREVIEW and sentence.endswith(".") and "\n" not in sentence
                    and re.match("[A-Z]", sentence) and body.count(sentence) == 1 and _setup(part, sentence)):
                start = body.index(sentence)
                if start and body[start - 1] != "\n" and not body[:start].rstrip().endswith("."):
                    continue
                found[key, sentence] = hit
    if len(found) == 1:
        (_, sentence), hit = next(iter(found.items()))
        start = hit["text"].index(sentence)
        return {**hit, "_page_span": PageSpan(start, start + len(sentence))}


def _replaceable(i, j, parts, hits, quotes, rows):
    """Only a same-topic background passage may yield to a specific answer."""
    part, row, quote = parts[j], rows[i], quotes[i]
    if not i or not _open(hits[i]) or row[j].score < 2:
        return False
    if part.names and not mentions_name(part, row[j].sentence):
        return False
    if _MEASUREMENT.search(quote) or _GRID.search(quote) or _UNSAFE.search(quote):
        return False
    # Keep every measured or counted answer, but distinguish example IDs
    # and a scale label from actual dataset sizes and requested parameters.
    if re.search(r"\b(?:19|20)\d{2}\s+(?:(?:training|test|validation)\s+)?(?:samples|frames|images|pairs)\b", quote, re.I):
        return False
    visible = _EXAMPLE_ID.sub("", _REFERENCE.sub(" ", quote))
    if not any(re.search(r"倍|尺度|倍率|放大", p.text) and p.quantity for p in parts):
        visible = re.sub(r"×\s*\d+\s+scale factor\b", "", visible, flags=re.I)
    if _NUMERIC.search(visible) or any(c.value for c in row):
        return False
    for k, cue in enumerate(row):
        if k != j and cue.score >= 2 and not any(m != i and other[k].score >= cue.score for m, other in enumerate(rows)):
            return False
    return True


@with_render_computation_cache
def merge_table_questions(
    query: str, hits: list[dict], retriever: BM25Retriever, root: Path, limit: int, variants: list[str],
) -> list[dict]:
    if not hits or limit != 6 or not table_request(query) or roman_table_labels(query) or numbered_labels(query):
        return hits
    # Never look up an anaphoric clause. An explicitly named, independent
    # dataset can still be checked without moving or changing its neighbour.
    parts = complete_questions(query)
    if not parts and query.count("，它的") == 1:
        parts = complete_questions(query.replace("，它的", "，"))
    if len(parts) != 3 or sum(bool(_labels(p.text)) for p in parts) != 1:
        return hits
    sources = {candidate_identity(h)[0] for h in hits}
    if len(sources) != 1 or not all(sources):
        return hits
    clauses = [x.strip() for x in query[:-1].split("？")]
    setup = [i for i, part in enumerate(parts) if part.text == clauses[i] and not _labels(part.text)
             and ("，它的" not in query or part.names) and _kind(part)]
    if len(setup) != 1:
        return hits
    j = setup[0]
    part = parts[j]
    if any(local_term_expansion(root, part.text + "？")):
        return hits
    joint = prepare_local_passages(hits, query, variants, [])
    quotes = [_quote(h) for h in joint]
    if any(_setup(part, s) for q in quotes for s in SENTENCE_SPLIT.split(q)):
        return hits
    rows = [excerpt_cues(parts, s) for s in quotes]
    if len(hits) >= limit:
        slots = [i for i in range(len(hits)) if _replaceable(i, j, parts, hits, quotes, rows)]
        if not slots:
            return hits
        pos = max(slots, key=lambda i: (rows[i][j].score, i))
    else:
        pos = len(hits)
    try:
        proposal = _unique_passage(part, query, retriever, root, limit, hits)
    except (OSError, RuntimeError, ValueError):
        return hits
    if not proposal:
        return hits
    result = hits.copy()
    result[pos:pos + 1] = [proposal]
    return result
