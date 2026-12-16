"""Recover a requested detail hidden by repeated previews in a library comparison."""
from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING

from kb.evidence_fields import repeated_assignment
from kb.evidence_questions import QuestionPart, _MEASUREMENT, _words, concepts

if TYPE_CHECKING:
    from kb.evidence_coverage import Cue, Excerpt


_COMPARATIVE = re.compile(r"\b(?:more|better|worse|higher|lower|outperforms?|less)\b|更[高低大小]|优于|低于", re.I)
_DENOTES = re.compile(r"\b(?:denotes?|means?|indicates?|stands for|refers? to)\b|表示|指的是", re.I)
_DEFINITION = re.compile(r"\b(?:means?|denote|indicate|encode|notation|definition|stand for|define)\b|表示|含义|定义", re.I)
_SAME = re.compile(r"\b(?:same (?:values?|settings?|parameters?)|corresponding|respectively)\b|对应|分别|相同", re.I)


def _claims(parts: list[QuestionPart], row: list[Cue], owners: set[str]) -> set[int]:
    """A comparison needs both names and a direction in the visible statement."""
    return {j for j, (p, c) in enumerate(zip(parts, row)) if len(c.terms) >= 2 and (
        (_COMPARATIVE.search(p.text) and _COMPARATIVE.search(c.sentence)
         and len(owners.intersection(concepts(_words(c.sentence)))) >= 2)
        or (_DEFINITION.search(p.text) and _DENOTES.search(c.sentence) and c.pairs)
    )}


def restore_detail(
    parts: list[QuestionPart], hits: list[dict], result: list[tuple[int, dict]],
    candidates: dict[int, Excerpt], cues: dict[int, list[Cue]], terms: dict[int, set[str]],
) -> None:
    """Make at most one exchange. Score only the rendered text and retain its original citation slot."""
    shown = {i for i, _ in result}
    if len(shown) != 4 or not shown <= candidates.keys() or not 4 < len(candidates) <= 6:
        return
    # A source-specific setting cannot be borrowed from a different experiment.
    sources = Counter(candidates[i].source for i in shown)
    owners = {word for p in parts for name in p.names for word in _words(name)}
    direct = {t for part in parts for t in part.direct}
    seen = set().union(*(terms[i] for i in shown))
    claims = {i: _claims(parts, row, owners) for i, row in cues.items()}
    stated = set().union(*(claims[i] for i in shown))
    compare_values = any(_SAME.search(p.text) for p in parts[1:])
    locked = {
        i for i, hit in enumerate(hits, 1) if any(
            (hit.get("meta") or {}).get(k) for k in ("structured_kind", "local_table_row")
        )
    }
    paired_slots = set()
    for i, hit in enumerate(hits, 1):
        parent = (hit.get("meta") or {}).get("local_companion_of")
        if type(parent) is int and 1 <= parent <= len(hits):
            paired_slots.update((parent, i))
    moves = {}
    for i, alt in candidates.items():
        if i in shown or i in locked or alt.source not in sources or alt.diagram or alt.identifiers:
            continue
        peers = [k for k in shown if candidates[k].source == alt.source]
        new = terms[i].intersection(direct) - seen
        gain = claims[i] - stated
        paired = {j for j, c in enumerate(cues[i]) if c.value and not any(cues[k][j].value for k in peers)
                  and (compare_values or c.condition and owners and any(owners <= terms[k] for k in peers))}
        # A condition by itself is not an answer. A percentage next to
        # an unrelated phrase does not establish a requested measurement.
        specific = any(new & c.terms and (
            (c.condition and len(new.intersection(p.direct)) >= 2)
            or (c.technical_phrase and _MEASUREMENT.search(c.sentence))
            or len(_MEASUREMENT.findall(c.sentence)) >= 2
        ) for p, c in zip(parts, cues[i]))
        # A later study can explicitly reuse a setting. Keep the original
        # source when it covers both named subjects and the same assignment.
        matches = [j for j, p in enumerate(parts) if p.conditions and p.names and cues[i][j].condition
                   and set(p.names) <= terms[i] and any(terms[k] & set(p.names) for k in peers)]
        if not (gain or paired or specific or matches):
            continue
        for pos, (index, _) in enumerate(result):
            item = candidates[index]
            if not pos or index in locked or index in paired_slots or item.identifiers or item.diagram:
                continue
            retained = shown - {index} | {i}
            same = item.source == alt.source
            remaining = set().union(*(terms[k] for k in retained))
            lost = (terms[index] & direct) - remaining
            if lost and (not paired or len(lost) > 1 or lost & owners):
                continue
            reused = not same and not lost and terms[index] < terms[i] and any(
                cues[i][j].score >= cues[index][j].score and not set(parts[j].names) <= terms[index]
                and repeated_assignment(parts[j], cues[index][j].sentence, cues[i][j].sentence) for j in matches
            )
            if not (gain or paired or specific or reused):
                continue
            if not reused and item.measured and (not same or any(c.value for c in cues[index])):
                if not paired or not any(candidates[k].source == item.source and candidates[k].measured
                                         and terms[index] <= terms[k] for k in retained):
                    continue
            if not (reused or same) and sources[item.source] == 1 and (lost or not new or item.measured):
                continue
            if not claims[index] <= set().union(*(claims[k] for k in retained)):
                continue
            if any((c.value and not any(cues[k][j].value for k in retained))
                   or (c.condition and not any(cues[k][j].condition for k in retained))
                   or (j not in gain and c.score >= 4 and max(cues[k][j].score for k in retained) < min(4, c.score * 0.6))
                   for j, c in enumerate(cues[index])):
                continue
            moves[pos, i] = (bool(paired), len(gain), max(c.score for c in cues[i]), len(new) - len(lost),
                             -max(c.score for c in cues[index]), same, pos, -i)
    if moves:
        pos, best = max(moves, key=moves.get)
        result[pos] = best, hits[best - 1]
