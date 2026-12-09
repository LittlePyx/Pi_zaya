from __future__ import annotations

import pytest

from kb.measurement_premise import ensure_measurement_premise
from kb.source_blocks import load_source_blocks_cached


PROMPT = 'Proposition 1 uses two conditions on the measurement: what are unbiasedness and conditional independence here?'


def _inputs(tmp_path, quote='Proposition 1. Suppose x is an unbiased estimator of y , i.e.'):
    source = tmp_path/'paper.md'
    source.write_text('# Paper\n\n<!-- kb_page: 2 -->\n\n'+quote, encoding='utf8')
    block = next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    slot = {**block, 'source_path':str(source), 'preferred_system':'system_a', 'evidence_quote':quote, 'candidate_hits':[1]}
    hits = [{'meta':{'source_path':str(source)}}]
    return {'prompt':PROMPT, 'citation_plan':{'slots':[slot]}, 'answer_hits':hits, 'slot_hit_numbers':lambda slot,hits:slot['candidate_hits']}


def test_a_topic_label_does_not_replace_the_requested_literal_premise(tmp_path):
    kw = _inputs(tmp_path)
    original = 'Unbiasedness. The measurement is x and the target signal is y. Conditional independence is required [1].'
    text = ensure_measurement_premise(original, **kw)
    assert text.startswith(original)
    assert '"Suppose x is an unbiased estimator of y" [1].' in text
    assert 'E[' not in text
    assert ensure_measurement_premise(text, **kw) == text


def test_an_already_asserted_relation_is_unchanged(tmp_path):
    text = '$x$ is an unbiased estimator of $y$ [1].'
    assert ensure_measurement_premise(text, **_inputs(tmp_path)) == text


@pytest.mark.parametrize('invalid', ['stale','unrelated','code','scope'])
def test_no_missing_or_ambiguous_source_can_supply_a_premise(tmp_path, invalid):
    kw = _inputs(tmp_path)
    text = 'Unbiasedness is discussed. Conditional independence is required [1].'
    if invalid=='stale':
        kw['citation_plan']['slots'][0]['anchor_id']='invented'
    elif invalid=='unrelated':
        kw['prompt']='How does dropout work?'
    elif invalid=='code':
        text='`'+text+'`'
    else:
        kw['citation_plan']['slots'].append({'preferred_system':'system_a','source_path':str(tmp_path/'other.md')})
    assert ensure_measurement_premise(text, **kw) == text


def test_an_unbiasedness_topic_in_the_source_is_not_the_relation(tmp_path):
    kw = _inputs(tmp_path, 'The discussion of unbiasedness and conditional independence is deferred to another section.')
    text = 'Unbiasedness is discussed [1].'
    assert ensure_measurement_premise(text, **kw) == text
