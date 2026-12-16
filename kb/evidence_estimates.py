"""Bind an uncertain measurement to abbreviations defined on the same source page."""
from __future__ import annotations

import re
from collections import defaultdict
from typing import NamedTuple

from kb.acronym_glossary import extract_acronym_pairs_from_text
from kb.evidence_coverage import bibliography_fragment, ranking_body
from kb.evidence_questions import QuestionPart
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT, single_page
from kb.product_query_policy import candidate_identity

_REQUEST = re.compile(r"\b(?:infer(?:red)?|estimat(?:e[ds]?|ion)|measur(?:e[ds]?|ement)|uncertainty)\b|估计|测得|推断|不确定度", re.I)
_ERROR = re.compile(
    r"\b([A-Z]{2,8})\s+(?:(?:implied|inferred|estimated|measured|observed)\s+)?"
    r"(?:in|from|by|for|during|under|at|of)\s+(?:the\s+)?([A-Z]{2,8})\s*"
    r"(?:is|was|=|:)\s*(?:(?:thus|estimated (?:at|as))\s+)?[−+-]?\d+(?:\.\d+)?\s*±\s*\d"
)
_CODE = re.compile(r"\b[A-Z]{2,8}\b")


class EstimateSpan(NamedTuple):
    """Only the offsets travel with the candidate, never rewritten or generated text."""
    start: int
    end: int


def _letters(text: str) -> str:
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "


def _matching_codes(part: QuestionPart, definitions: dict[str, set[str]]) -> dict[str, str]:
    query = _letters(part.text)
    matches = {}
    for code, names in definitions.items():
        if len(names) != 1:
            continue
        phrase, = names
        words = phrase.split()
        if len(words) >= 2 and phrase in query:
            matches[code] = phrase
        elif len(words) >= 3 and (tail := " " + " ".join(words[1:]) + " ") in query:
            matches[code] = tail
    # Require two distinct names in this part and at least one in full.
    # A shared suffix such as "test group" cannot distinguish two groups.
    if len(matches) != 2 or not any(name in definitions[code] for code, name in matches.items()):
        return {}
    a, b = matches.values()
    return {} if a in b or b in a else matches


def rank_estimates(parts: list[QuestionPart], rows: list[dict], scores: list[list[float]]) -> dict[int, EstimateSpan]:
    """Only compete on a literal, page-local assignment. Do not expand the search."""
    requests = [(j, p) for j, p in enumerate(parts) if p.numeric and _REQUEST.search(p.text)]
    if not requests:
        return {}
    pages = defaultdict(list)
    for i, row in enumerate(rows):
        meta = row.get("meta") or {}
        if (meta.get("structured_kind") or meta.get("evidence_ready") is False or not single_page(meta)
                or not meta.get("source_path") or not (source := candidate_identity(row)[0])):
            continue
        pages[source, str(meta["page_start"])].append(i)

    windows = {}
    for indices in pages.values():
        if not any("±" in str(rows[i].get("text") or "")[:6000] for i in indices):
            continue
        definitions = defaultdict(set)
        results = []
        for i in indices:
            text = ranking_body(rows[i], "")
            if not text or BLOCK_BOUNDARY.search(text) or bibliography_fragment(text):
                continue
            for code, phrase in extract_acronym_pairs_from_text(text):
                if _CODE.fullmatch(code):
                    definitions[code].add(_letters(phrase))
            if "±" not in text:
                continue
            for raw in SENTENCE_SPLIT.split(text):
                sentence = raw.strip()
                if len(sentence) > MAX_PREVIEW or not sentence.endswith((".", "。")):
                    continue
                if (value := _ERROR.search(sentence)) and not _ERROR.search(sentence, value.end()):
                    results.append((i, sentence, set(value.groups())))
        for j, part in requests:
            names = _matching_codes(part, definitions)
            if not names:
                continue
            for i, sentence, codes in results:
                if codes != names.keys():
                    continue
                # Same term and bigram weights as a spelled-out measurement.
                count = sum(len(name.split()) for name in names.values())
                value = 1.4 * count + 1.6 * (count - 2) + 1
                start = rows[i]["text"].find(sentence)
                if start >= 0 and scores[i][j] < value:
                    scores[i][j] = value
                    windows[i] = EstimateSpan(start, start + len(sentence))
    return windows
