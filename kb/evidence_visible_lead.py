"""Choose which already selected excerpt to read first for a multi-part library question."""
from __future__ import annotations

import re

from kb.evidence_priorities import regional_scores
from kb.evidence_questions import question_parts
from kb.excerpt_boundaries import EXPLICIT_IDENTIFIER, numbered_labels
from kb.retrieval_source_scope import source_path_key

_PINNED = (
    "local_phrase_match", "local_table_row", "structured_kind", "citation_plan_evidence_quote",
    "local_companion_of", "local_page_context_of", "local_symbol_sentence", "local_figure_tag",
    "local_numbered_estimate", "local_equation_image",
)
# In regional_scores two direct words contribute 2.8. A numeric question
# discounts a passage without a number by a quarter. One numeric bonus is 1.
_TWO_TERMS = 2.8


def joint_lead(prompt: str, hits: list[dict], previews: dict[int, str]) -> int | None:
    """Return one original citation index. No score may admit a hidden candidate."""
    parts = question_parts(prompt)
    if len(parts) < 2 or len(previews) != 4 or numbered_labels(prompt):
        return None
    groups: dict[str, list[int]] = {}
    fragments, positions = [], []
    for rank, quote in previews.items():
        if not quote or not 1 <= rank <= len(hits):
            return None
        meta = hits[rank-1].get("meta") or {}
        source = source_path_key(meta.get("source_path"))
        if not source or meta.get("evidence_ready") is False or any(meta.get(k) for k in _PINNED):
            return None
        groups.setdefault(source, []).append(rank)
        # Regional scoring can pair two neighboring sentences. Never let a
        # term before a gap score against a measurement after it.
        for span in re.split(r"\[(?:…|\.{3})\]|…", quote):
            if span.strip():
                fragments.append({"meta": meta, "text": span})
                positions.append(rank)

    original, *others = groups.values()
    if not any(len(group) > 1 for group in others):
        return None
    scores = {rank: [0.0] * len(parts) for rank in previews}
    for rank, row in zip(positions, regional_scores(parts, fragments, [{} for _ in parts])):
        scores[rank] = [max(a, b) for a, b in zip(scores[rank], row)]

    def profile(group: list[int]) -> list[float]:
        return [max(column) for column in zip(*(scores[i] for i in group))]

    previous = profile(original)
    labels = {s.casefold() for s in EXPLICIT_IDENTIFIER.findall(prompt)}
    pinned = labels.intersection(s.casefold() for s in EXPLICIT_IDENTIFIER.findall(previews[original[0]]))
    for group in others:
        if len(group) < 2 or not pinned.issubset(
            s.casefold() for i in group for s in EXPLICIT_IDENTIFIER.findall(previews[i])
        ):
            continue
        best = profile(group)
        if (any(a > b + 1 for a, b in zip(previous, best))
                or sum(best) < max(sum(previous) * 1.25, sum(previous) + _TWO_TERMS)):
            continue
        # Require separate excerpts to win on different subquestions.
        winners = {max(group, key=lambda i: scores[i][j]) for j, part in enumerate(parts)
                   if best[j] >= _TWO_TERMS * (0.75 if part.numeric else 1)}
        if len({" ".join(previews[i].split()) for i in winners}) >= 2:
            return max(group, key=lambda i: (sum(scores[i]), scores[i][0]))
    return None
