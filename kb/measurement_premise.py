from __future__ import annotations

import re

from kb.provided_premises import _provided_cited_passages, _source_identity
from kb.source_question_facets import measurement_conditions_question


_RELATION = re.compile(r'\b(?:suppose|assume)\s+([a-z]\s+is\s+an?\s+unbiased\s+estimator\s+of\s+[a-z])\b', re.I)
_CONDITION = re.compile(r'\b(noise\s+is\s+independent\s+conditional\s+on\s+(?:the\s+)?(?:true|clean|latent)\s+signal)\b', re.I)


def ensure_measurement_premise(answer: str, *, prompt: str, citation_plan: dict | None, answer_hits: list[dict] | None, slot_hit_numbers) -> str:
    """Quote a requested premise that survived retrieval but not the answer.

    A topic label does not state the estimator relation. Only one literal,
    physically verified relation from the already cited source is eligible;
    the missing formal equation is never reconstructed.
    """
    if not measurement_conditions_question(prompt):
        return answer
    slots = [s for s in (citation_plan or {}).get('slots') or [] if isinstance(s, dict)
             and s.get('preferred_system') == 'system_a' and s.get('source_path')]
    if len({_source_identity(str(s['source_path'])) for s in slots}) != 1:
        return answer
    candidates = [{}, {}]
    for row in _provided_cited_passages(answer, citation_plan=citation_plan, answer_hits=answer_hits, slot_hit_numbers=slot_hit_numbers):
        quote = row['quote']
        for pattern, group in zip((_RELATION, _CONDITION), candidates):
            match = pattern.search(quote)
            if match and not re.search(r'\b(?:not|never|false|incorrect)\b', quote[:match.end()], re.I):
                group.setdefault(match[1], (match[0], row['number']))
    surface = re.sub(r'\s+', ' ', answer.replace('$', ''))
    label = '已核对的原文要点：' if re.search(r'[\u4e00-\u9fff]', prompt) else 'Source-grounded detail: '
    for group in candidates:
        if len(group) != 1:
            continue
        relation, (literal, number) = next(iter(group.items()))
        if re.sub(r'\s+', ' ', relation).casefold() not in surface.casefold():
            answer = f'{answer.rstrip()}\n\n{label}"{literal}" [{number}].'
    return answer
