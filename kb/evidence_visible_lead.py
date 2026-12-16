"""Choose which already selected excerpt to read first for a multi-part library question."""
from __future__ import annotations

import re

from kb.evidence_coverage import _PLANNED, excerpt_cues, fixed_selection
from kb.evidence_fields import period_phases
from kb.evidence_priorities import regional_scores
from kb.evidence_questions import QuestionPart, question_parts
from kb.excerpt_boundaries import EXPLICIT_IDENTIFIER, numbered_labels
from kb.retrieval_source_scope import source_path_key

# In regional_scores two direct words contribute 2.8. A numeric question
# discounts a passage without a number by a quarter. One numeric bonus is 1.
_TWO_TERMS = 2.8


def _measurement(part: QuestionPart) -> bool:
    return part.asks_for_value or ("year" in part.keywords and bool(part.conditions))


def _two_values(parts: list[QuestionPart], quote: str) -> bool:
    """Two distinct quantitative answers inside one uninterrupted preview."""
    if "…" in quote or "..." in quote or _PLANNED.search(quote):
        return False
    periods = period_phases(quote)
    answered = []
    for part, cue in zip(parts, excerpt_cues(parts, quote)):
        if not _measurement(part) or len(cue.terms) < 2:
            continue
        if "year" in part.keywords and part.conditions and part.conditions <= periods:
            fields = part.conditions
        elif cue.value:
            fields = cue.terms.difference(part.names)
        else:
            continue
        numbers = set(re.findall(r"(?<![\w.])\d+(?:\.\d+)?\b", re.sub(r"\[[\d, –-]+\]", "", cue.sentence)))
        if fields and numbers:
            if any(previous.isdisjoint(fields) and len(values | numbers) >= 2 for previous, values in answered):
                return True
            answered.append((fields, numbers))
    return False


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
        meta = hits[rank - 1].get("meta") or {}
        source = source_path_key(meta.get("source_path"))
        if not source or fixed_selection(hits[rank - 1]):
            return None
        groups.setdefault(source, []).append(rank)
        # Regional scoring can pair two neighboring sentences. Never let a
        # term before a gap score against a measurement after it.
        for span in re.split(r"\[(?:…|\.{3})\]|…", quote):
            if span.strip():
                fragments.append({"meta": meta, "text": span})
                positions.append(rank)

    original, *others = groups.values()
    measurements = (bool(others) and sum(_measurement(p) for p in parts) >= 2
                    and len({p.names for p in parts if p.names}) <= 1
                    and not re.search(r"\b(?:compar\w*|contrast|versus|vs|other|another)\b|对比|比较|另一", prompt, re.I))
    if not any(len(group) > 1 for group in others) and not measurements:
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
        supported = {j for j, part in enumerate(parts) if best[j] >= _TWO_TERMS * (0.75 if part.numeric else 1)}
        winners = {max(group, key=lambda i: scores[i][j]) for j in supported}
        # An identifier may be the only literal term in a short opening
        # clause. A separate passage in that paper still has to win a
        # different question. Never count an identifier in the hidden text.
        if len(labels) == len(winners) == 1 and any(
            j not in supported and labels.intersection(part.names) for j, part in enumerate(parts)
        ):
            winners.update(i for i in group if labels == {
                s.casefold() for s in EXPLICIT_IDENTIFIER.findall(previews[i])
            })
        if len({" ".join(previews[i].split()) for i in winners}) >= 2:
            return max(group, key=lambda i: (sum(scores[i]), scores[i][0]))

    # A single passage can report multiple settings without a second
    # passage from its paper. Preserve every named subject in the lead.
    if measurements and not labels:
        first = previews[original[0]].casefold()
        names = [p for part in parts for name in part.names
                 if (p := re.compile(r"(?<![a-z0-9])" + re.escape(name) + r"(?![a-z0-9])")).search(first)]
        for rank in sorted(previews, key=lambda i: -sum(scores[i])):
            best = scores[rank]
            if sum(best) < max(sum(previous) * 1.25, sum(previous) + _TWO_TERMS):
                break
            if (all(a <= b + 1 for a, b in zip(previous, best))
                    and all(p.search(previews[rank].casefold()) for p in names)
                    and _two_values(parts, previews[rank])):
                return rank
    return None
