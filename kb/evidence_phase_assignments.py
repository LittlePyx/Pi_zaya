"""Separate explicit phase assignments when comparing the same training parameter."""
from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator

from kb.evidence_coverage import bibliography_fragment, fixed_selection, ranking_body
from kb.evidence_fields import field_value, requested_fields
from kb.evidence_questions import QuestionPart, settings
from kb.excerpt_boundaries import BLOCK_BOUNDARY, MAX_PREVIEW, SENTENCE_SPLIT, single_page
from kb.product_query_policy import candidate_identity

_PHASES = frozenset({"pretraining", "finetuning"})
_COMPARE = re.compile(r"\b(?:compare|contrast|differ\w*|versus|vs)\b|比较|对比|分别|区别", re.I)
_HEADING = re.compile(
    r"(?m)^[ \t]*(?:(?:[A-Z]\.)?\d+(?:\.\d+)*[.)]?[ \t]+)?"
    r"(?:pre[ -]?training|fine[ -]?tuning|预训练|微调)(?: (?:procedure|settings|setup|details|parameters))?[:：]?[ \t]*$",
    re.I,
)
_END = re.compile(r"[.!?。？！]$")


def comparison_field(part: QuestionPart) -> frozenset[str]:
    if _PHASES <= part.conditions and _COMPARE.search(part.text):
        fields = requested_fields(part)
        if len(fields) == 1:
            return fields
    return frozenset()


def _sections(body: str) -> Iterator[tuple[str, str]]:
    for heading in _HEADING.finditer(body):
        # A separate paragraph or section cannot inherit the heading.
        after = re.split(r"\n[ \t]*\n|\n[ \t]*(?:[A-Z]\.)?\d+(?:\.\d+)*[ \t]+", body[heading.end():], maxsplit=1)[0]
        stages = settings(heading[0]) & _PHASES
        if len(stages) == 1 and not (_PHASES - stages) & settings(after):
            yield next(iter(stages)), after


def section_assignment(body: str, fields: frozenset[str]) -> bool:
    return any(field_value(fields, section) for _, section in _sections(body))


def _assignments(
    rows: list[dict], indices: list[int], fields: frozenset[str],
) -> dict[str, set[int]]:
    """A truncated assignment can locate its exact continuation on that same page."""
    direct = defaultdict(set)
    tails = defaultdict(list)
    full = defaultdict(list)
    for i in indices:
        row = rows[i]
        meta = row.get("meta") or {}
        if meta.get("structured_kind") or not single_page(meta) or meta.get("evidence_ready") is False:
            continue
        body = ranking_body(row, "")
        if not body or BLOCK_BOUNDARY.search(body) or bibliography_fragment(body):
            continue
        page = str(meta["page_start"])
        for raw in SENTENCE_SPLIT.split(body):
            sentence = raw.strip()
            if len(sentence) > MAX_PREVIEW or not field_value(fields, sentence):
                continue
            stages = settings(sentence) & _PHASES
            if _END.search(sentence):
                if len(stages) == 1:
                    direct[next(iter(stages))].add(i)
                elif not stages:
                    full[page].append((i, sentence))
        for stage, after in _sections(body):
            for raw in SENTENCE_SPLIT.split(after):
                sentence = raw.strip()
                if not field_value(fields, sentence) or len(sentence) > MAX_PREVIEW:
                    continue
                if _END.search(sentence):
                    direct[stage].add(i)
                elif len(sentence) >= 48 and body.endswith(sentence):
                    tails[page].append((stage, sentence))
    for page, values in full.items():
        for i, sentence in values:
            stages = {stage for stage, prefix in tails[page] if sentence.startswith(prefix)}
            if len(stages) == 1:
                direct[next(iter(stages))].add(i)
    return direct


def phase_columns(
    parts: list[QuestionPart], rows: list[dict], scores: list[list[float]], hints: list[dict[str, float]],
) -> list[tuple[int, list[float]]]:
    """Give the second phase the same reservation rules as any missing subquestion."""
    columns = []
    for j, part in enumerate(parts):
        if not (fields := comparison_field(part)):
            continue
        leader = max(range(len(rows)), key=lambda i: scores[i][j])
        source = candidate_identity(rows[leader])[0]
        weight = hints[j].get(source, 0)
        if not source or (len(hints[j]) > 1 and (
                weight < 6 or any(n >= weight for key, n in hints[j].items() if key != source))):
            continue
        indices = [i for i, row in enumerate(rows) if scores[i][j] > 0 and candidate_identity(row)[0] == source]
        answers = _assignments(rows, indices, fields)
        if not any(leader in group for group in answers.values()):
            continue
        for stage in sorted(_PHASES):
            if answers.get(stage) and leader not in answers[stage]:
                columns.append((j, [s[j] if i in answers[stage] else 0. for i, s in enumerate(scores)]))
    return columns


def lead_with_phases(
    rows: list[dict], ranked: list[int], primary: list[float], paired: list[float],
    limit: int, slots: dict[str, tuple[int, int]], pinned: set[int],
) -> None:
    """Keep both verified phase assignments together through basket round-robin."""
    if len(set(slots.values())) != 2 or not ranked:
        return
    a = max(ranked, key=primary.__getitem__)
    b = max(ranked, key=paired.__getitem__)
    if a == b or min(primary[a], paired[b]) < 7 or not {a, b} <= set(ranked[:limit]):
        return
    source = candidate_identity(rows[a])[0]
    if not source or source not in slots or candidate_identity(rows[b])[0] != source:
        return
    quota = slots[source][1]
    positions = [n for n, i in enumerate(ranked) if slots.get(candidate_identity(rows[i])[0]) == slots[source]][:quota]
    members = [ranked[n] for n in positions]
    if not {a, b} <= set(members) or pinned.intersection(members) or any(
        candidate_identity(rows[i])[0] != source or fixed_selection(rows[i]) for i in members
    ):
        return
    for n, i in zip(positions, sorted(members, key=lambda index: index not in (a, b))):
        ranked[n] = i
