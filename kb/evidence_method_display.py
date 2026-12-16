"""Use a spare display position for stronger evidence in the same paper."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from kb.evidence_coverage import (
    Excerpt, _CAPTION, _label_block, bibliography_fragment, covered_aspects, excerpt_cues,
)
from kb.evidence_method_balance import distinctive_terms, study_voice
from kb.evidence_method_statements import declared_roles, requested_role, sample_count
from kb.evidence_methods import (
    MethodHints, is_method_statement, matches_method_subject, method_answers, method_requests,
)
from kb.evidence_questions import QuestionPart, _EXPERIMENT_ID, question_parts
from kb.excerpt_boundaries import BLOCK_BOUNDARY, SENTENCE_SPLIT, numbered_labels, single_page
from kb.retrieval_source_scope import source_path_key


@dataclass(frozen=True)
class _Support:
    strength: list[float]
    literal: list[float]
    aspects: set[tuple[int, str]]
    reported: bool
    protected: bool
    topics: set[tuple[int, str]]


def _support(
    parts: list[QuestionPart], requests: list[tuple[bool, ...]], quote: str, keywords: list[set[str]],
) -> _Support:
    cues = excerpt_cues(parts, quote)
    aspects = covered_aspects(cues, requests)
    words = distinctive_terms(quote)
    hints = MethodHints.read(quote)
    action, report = study_voice(quote, hints)
    roles = declared_roles(quote)
    protected = sample_count(quote)
    reported = False
    strength, topics = [], set()
    for j, (part, cue, answer) in enumerate(zip(parts, cues, method_answers(parts, requests, quote))):
        if requested_role(part) in roles:
            answer = 4
        if answer:
            aspects.add((j, "statement"))
        # "Topic present" alone cannot distinguish two requested conditions.
        aspects.update((j, "term/" + word) for word in cue.terms)
        if cue.pairs:
            aspects.add((j, "phrase"))
        if cue.technical_phrase:
            aspects.add((j, "technical"))
        if cue.value or (cue.terms and cue.number and part.numeric):
            protected = True
        common = words & keywords[j]
        topics.update((j, term) for term in common)
        matches = matches_method_subject(part, quote)
        if matches and (part.names or part.context) and cue.terms:
            aspects.add((j, "subject"))
        if answer or (matches and common and hints.owned and is_method_statement(quote)):
            reported = True
        voice = action + report if matches and (cue.score or answer) else 0
        strength.append(max(0.0, cue.score + answer + voice + 0.5 * len(common)))
    return _Support(strength, [cue.score for cue in cues], aspects, reported, protected, topics)


def _replacement(items: list[_Support], *, partial: bool) -> tuple[int, int] | None:
    """Protect the lead, the best visible match for every part and all previous roles."""
    columns = list(zip(*(row.strength for row in items)))
    scaled = [[value / max(1.0, max(col)) for value in col] for col in columns]
    prior = [max(col[:4]) for col in scaled]
    # A first-person report can win on salience alone. Preserve the strongest
    # literal clue for every question independently of that reporting bonus.
    literal = list(zip(*(row.literal for row in items)))
    peaks = [max(col[:4]) for col in literal]
    before = set.union(*(row.aspects for row in items[:4]))

    def relevance(i: int) -> float:
        values = [col[i] for col in scaled]
        return 0.5 * (max(values) + sum(values) / len(values))

    # Give close calls to the incumbent. A new leader for one question
    # is worth more than another mention of an already covered topic.
    best, choice = 0.25, None
    for new in range(4, len(items)):
        if not items[new].reported:
            continue
        adds = items[new].aspects - before
        if not (any(col[new] > score for col, score in zip(scaled, prior)) or
                any(kind in {"statement", "method", "specific", "condition", "subject", "phrase", "technical"}
                    for _, kind in adds)):
            continue
        for old in (3, 2):
            if items[old].protected:
                continue
            # When some slots cannot be scored we cannot assume the same
            # subject is covered elsewhere. Require the incoming sentence
            # itself to preserve those terms on the same subquestion.
            if partial and not items[old].topics <= items[new].topics:
                continue
            group = [i for i in range(4) if i != old] + [new]
            if not before <= set.union(*(items[i].aspects for i in group)):
                continue
            if any(max(col[i] for i in group) < score for col, score in zip(literal, peaks)):
                continue
            after = [max(col[i] for i in group) for col in scaled]
            if any(a < b for a, b in zip(after, prior)):
                continue
            gain = sum(after) - sum(prior) + relevance(new) - relevance(old)
            if gain > best:
                best, choice = gain, (old, new)
    return choice


def prefer_visible_statement(
    prompt: str, hits: list[dict], result: list[tuple[int, dict]], candidates: dict[int, Excerpt],
    preview: Callable[[dict], str],
) -> None:
    """Only reconsider an untouched first four. Never change the hit set or citation numbers."""
    if (not 4 < len(hits) <= 6 or [i for i, _ in result] != [1, 2, 3, 4]
            or len({source_path_key((h.get("meta") or {}).get("source_path")) for h in hits}) != 1
            or _EXPERIMENT_ID.search(prompt) or numbered_labels(prompt)):
        return
    requests = method_requests(prompt)
    if not requests:
        return
    parts = question_parts(prompt)
    # A single cut quotation stays fixed. If cuts affect both the visible
    # set and its alternatives we lack a complete side for comparing roles.
    clipped = [bool(h["meta"].get("excerpt_left_clipped") or h["meta"].get("excerpt_right_clipped"))
               for h in hits]
    if any(clipped[:4]) and any(clipped[4:]):
        return
    keywords = [distinctive_terms(part.text) for part in parts]
    blank = _Support([0.0] * len(parts), [0.0] * len(parts), set(), False, True, set())
    items, indices, seen = [], [], set()
    for i, hit in enumerate(hits, 1):
        meta, item = hit["meta"], candidates.get(i)
        if (meta.get("local_excerpt_joined") or meta.get("local_companion_of") or meta.get("local_phrase_match")
                or meta.get("structured_kind") or meta.get("local_table_row") or meta.get("citation_plan_evidence_quote")
                or meta.get("evidence_ready") is False
                or (meta.get("page_start") or meta.get("page_end")) and not single_page(meta)):
            return
        if item and (item.diagram or item.identifiers or BLOCK_BOUNDARY.search(item.quote)
                     or _CAPTION.search(item.quote) or _label_block(item.quote) or bibliography_fragment(item.quote)):
            return
        sentence = preview(hit)
        if (not item or not sentence or sentence in seen or sentence not in item.quote
                or clipped[i-1]
                or len([s for s in SENTENCE_SPLIT.split(sentence) if s.strip()]) != 1):
            if i <= 4:
                items.append(blank)
                indices.append(i)
        else:
            items.append(_support(parts, requests, sentence, keywords))
            indices.append(i)
        seen.add(sentence)
    partial = len(items) < len(hits) or any(item is blank for item in items)
    if len(items) > 4 and (change := _replacement(items, partial=partial)):
        old, new = change
        index = indices[new]
        result[old] = index, hits[index - 1]
