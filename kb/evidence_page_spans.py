"""Bind a statement to definitions or dataset labels on its own source page."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from typing import NamedTuple

from kb.acronym_glossary import extract_acronym_pairs_from_text
from kb.evidence_coverage import bibliography_fragment, ranking_body
from kb.evidence_fields import declared_groups, group_list, requests_groups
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


class PageSpan(NamedTuple):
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


def _group_spans(entries: dict[int, str]) -> Iterator[tuple[int, str, float]]:
    # A method, instrument or metric can also have a capitalized name.
    # Require an independent dataset label for every member of the list.
    labels = set().union(*(declared_groups(t) for t in entries.values()))
    if len(labels) < 3:
        return
    for i, text in entries.items():
        for raw in SENTENCE_SPLIT.split(text):
            sentence = raw.strip()
            if not sentence.endswith((".", "。")):
                continue
            if (names := group_list(sentence)) and names <= labels:
                # The same points as one keyword, explicit names and a
                # new list entry, all within a single sentence.
                yield i, sentence, 1.4 + 2 * min(4, len(names)) + 4


def _estimates(
    parts: list[QuestionPart], requests: list[int], entries: dict[int, str],
) -> Iterator[tuple[int, int, str, float]]:
    definitions = defaultdict(set)
    results = []
    for i, text in entries.items():
        for code, phrase in extract_acronym_pairs_from_text(text):
            if _CODE.fullmatch(code):
                definitions[code].add(_letters(phrase))
        if "±" in text:
            for raw in SENTENCE_SPLIT.split(text):
                sentence = raw.strip()
                if len(sentence) > MAX_PREVIEW or not sentence.endswith((".", "。")):
                    continue
                if (value := _ERROR.search(sentence)) and not _ERROR.search(sentence, value.end()):
                    results.append((i, sentence, set(value.groups())))
    for j in requests:
        names = _matching_codes(parts[j], definitions)
        if not names:
            continue
        for i, sentence, codes in results:
            if codes == names.keys():
                count = sum(len(name.split()) for name in names.values())
                yield i, j, sentence, 1.4 * count + 1.6 * (count - 2) + 1


def rank_page_spans(
    parts: list[QuestionPart], rows: list[dict], scores: list[list[float]], hints: list[dict[str, float]],
) -> dict[int, PageSpan]:
    """Compete only on a literal single-page statement. Never expand the search."""
    requests = [j for j, p in enumerate(parts) if p.numeric and _REQUEST.search(p.text)]
    groups = [j for j, p in enumerate(parts) if requests_groups(p)]
    if not requests and not groups:
        return {}
    pages = defaultdict(list)
    for i, row in enumerate(rows):
        meta = row.get("meta") or {}
        if (meta.get("structured_kind") or meta.get("evidence_ready") is False or not single_page(meta)
                or not meta.get("source_path") or not (source := candidate_identity(row)[0])):
            continue
        pages[source, str(meta["page_start"])].append(i)

    windows = {}
    for (source, _), indices in pages.items():
        estimates = requests and any("±" in str(rows[i].get("text") or "")[:6000] for i in indices)
        if not estimates and not groups:
            continue
        entries = {i: text for i in indices if (text := ranking_body(rows[i], ""))
                   and not BLOCK_BOUNDARY.search(text) and not bibliography_fragment(text)}
        spans = list(_estimates(parts, requests, entries)) if estimates else []
        if groups:
            for i, text, base in _group_spans(entries):
                for j in groups:
                    weight = hints[j].get(source, 0)
                    if len(hints[j]) == 1 or weight >= max(6, max(hints[j].values(), default=0)):
                        spans.append((i, j, text, base * (1 + 0.11 * min(12, weight))))
        for i, j, sentence, value in sorted(spans, key=lambda x: -x[-1]):
            start = rows[i]["text"].find(sentence)
            if i not in windows and start >= 0 and scores[i][j] < value:
                scores[i][j] = value
                windows[i] = PageSpan(start, start + len(sentence))
    return windows
