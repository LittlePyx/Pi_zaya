from __future__ import annotations

import re

from kb.citation_sentences import citation_sentence_spans
from kb.measurement_premise import ensure_measurement_premise
from kb.provided_premises import _provided_cited_passages, _source_identity
from kb.requested_core_evidence import ensure_requested_core_evidence
from kb.source_question_facets import (
    _DROPOUT_PHASE, _PREDICTION_INDEPENDENCE, _additive_training_pair_question,
    _statistical_justification_question, information_cost_score, information_tradeoff_question,
    requests_sample_relation_evidence, sample_relation_priority, source_facet_score,
)


def _append_literal(answer: str, literal: str, number: int, prompt: str) -> str:
    # Typesetting may remove spaces around math punctuation between passes.
    if re.sub(r'\s+', '', literal) in re.sub(r'\s+', '', answer):
        return answer
    label = '已核对的原文要点：' if re.search(r'[\u4e00-\u9fff]', prompt) else 'Source-grounded detail: '
    return f'{answer.rstrip()}\n\n{label}"{literal}" [{number}].'


def _phase_priority(text: str, prompt: str) -> int:
    return int(bool(re.search(r'using\s+dropout\s+in\s+both\s+training\s+and\s+test', text, re.I))
               and source_facet_score(prompt, text) == 18
               and not re.search(r'\b(?:not|never)\b', text, re.I))


def ensure_requested_source_premises(answer: str, *, prompt: str, citation_plan: dict | None, answer_hits: list[dict] | None, slot_hit_numbers) -> str:
    """Complete requested premises only from supplied, verified local passages.

    This quotes an existing noise-variable definition or statistical condition;
    it cannot reconstruct an equation, choose an unprovided source, or change
    input/target roles. The usual final support and citation gates still run.
    """
    answer = ensure_requested_core_evidence(answer, prompt=prompt, citation_plan=citation_plan, answer_hits=answer_hits, slot_hit_numbers=slot_hit_numbers)
    answer = ensure_measurement_premise(answer, prompt=prompt, citation_plan=citation_plan, answer_hits=answer_hits, slot_hit_numbers=slot_hit_numbers)
    training = _additive_training_pair_question(prompt)
    statistical = _statistical_justification_question(prompt)
    phase = bool(_DROPOUT_PHASE.search(prompt))
    cost = information_tradeoff_question(prompt)
    relation = requests_sample_relation_evidence(prompt)
    if not any((training, statistical, phase, cost, relation)):
        return answer
    rows = _provided_cited_passages(answer, citation_plan=citation_plan, answer_hits=answer_hits, slot_hit_numbers=slot_hit_numbers)
    for requested, score in (
        (phase, lambda text: _phase_priority(text, prompt)),
        (cost, information_cost_score),
        (relation, lambda text: int(sample_relation_priority(prompt, text) == 3)),
        (statistical, lambda text: int(bool(_PREDICTION_INDEPENDENCE.search(text)))),
    ):
        if not requested:
            continue
        candidates = {}
        for row in rows:
            for left, right in citation_sentence_spans(row['quote']):
                literal = row['quote'][left:right].strip()
                priority = score(literal)
                if priority and not re.search(r'\b(?:false|incorrect|untrue)\b', literal, re.I):
                    candidates.setdefault((priority, _source_identity(row['source_path']), literal), row['number'])
        if candidates:
            best = max(key[0] for key in candidates)
            winners = [(key, number) for key, number in candidates.items() if key[0] == best]
            if len(winners) == 1:
                (_, _, literal), number = winners[0]
                if literal not in answer:
                    answer = _append_literal(answer, literal, number, prompt)
    if training and len({_source_identity(row['source_path']) for row in rows}) == 1:
        candidates = {}
        surface = answer.replace('$', '')
        for row in rows:
            for left, right in citation_sentence_spans(row['quote']):
                sentence = row['quote'][left:right].strip()
                match = re.search(r'additional\s+synthetic\s+noise\s+sample\s+\$?\s*([A-Z])(?![A-Za-z])', sentence)
                if not match or re.search(r'\b(?:not|never|false|incorrect)\b', sentence[:match.end()], re.I):
                    continue
                variable = re.escape(match[1])
                # Input/target questions need this supplied definition even
                # when an unsupported composite lost its variable entirely.
                defined = (rf'\b{variable}\b\s+(?:is|denotes|represents)\s+(?:(?:a|an|the)\s+)?(?:synthetic|additional)[^.;\n]{{0,45}}(?:sample|noise)'
                           rf'|(?:synthetic|additional)\s+noise\s+sample\s+{variable}\b|{variable}\s*(?:是|为|表示)[^。；\n]{{0,8}}(?:合成|额外)噪声')
                if not re.search(defined, surface, re.I):
                    candidates.setdefault((match[1], sentence), row['number'])
        if len(candidates) == 1:
            (_, literal), number = next(iter(candidates.items()))
            answer = _append_literal(answer, literal, number, prompt)
    if statistical:
        candidates = {}
        condition = re.compile(r'\binput[- ]conditioned\s+target\s+distributions?[^.;\n]{0,180}same\s+conditional\s+expected\s+values\b', re.I)
        for row in rows:
            quote = row['quote']
            if source_facet_score('statistical justification', quote) != 26:
                continue
            match = condition.search(quote)
            if match:
                # Keep the stated loss qualifier. A bare conditional-target
                # fragment must not become a claim about every loss function.
                opening = re.search(r'\bproperty\s+of\s+L\s*_?\s*2\s+minimization[^.;\n]{0,320}expectations?\s+match\s+the\s+targets\b', quote, re.I)
                literals = (opening[0], match[0]) if opening else ()
                if not literals:
                    for left, right in citation_sentence_spans(quote):
                        sentence = quote[left:right].strip()
                        if left <= match.start() and match.end() <= right and len(sentence) <= 600 and re.search(r'\bL\s*_?\s*2\b', sentence):
                            literals = (sentence,)
                            break
                if literals:
                    candidates.setdefault((_source_identity(row['source_path']), literals), row['number'])
        if len(candidates) == 1:
            (_, literals), number = next(iter(candidates.items()))
            for literal in literals:
                if literal not in answer:
                    answer = _append_literal(answer, literal, number, prompt)
    return answer
