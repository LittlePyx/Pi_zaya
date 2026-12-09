from __future__ import annotations

import pytest
from api.claim_passage_plan import _supports
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from kb.explicit_source_attribution import source_attribution_covered
from test_requested_core_completeness58 import _inputs
from captured_data72 import KNOWN, IID
from captured_data73 import QUESTION, RECIPE, RAW_INPUTS


DEFINITION = KNOWN[KNOWN.index('Because '):]


@pytest.mark.parametrize('mode,answer', RAW_INPUTS)
def test_removed_composite_keeps_the_supplied_sampling_definition(tmp_path, mode, answer):
    inputs = _inputs(tmp_path, [('Noisier2Noise', [RECIPE, KNOWN])])
    out = _normalize_citation_plan_supported_terms(answer, prompt=QUESTION, **inputs)
    assert DEFINITION in out
    assert not source_attribution_covered('The input adds synthetic noise M.', RECIPE, 'Noisier2Noise.pdf')
    assert _normalize_citation_plan_supported_terms(out, prompt=QUESTION, **inputs) == out


@pytest.mark.parametrize('damage', ['missing', 'stale', 'negated', 'ambiguous', 'unrequested', 'uncited'])
def test_no_unprovided_or_unrequested_sampling_definition_is_created(tmp_path, damage):
    quote = KNOWN if damage != 'negated' else 'It is false that we can draw an additional synthetic noise sample M.'
    inputs = _inputs(tmp_path, [('Noisier2Noise', [RECIPE] + ([] if damage == 'missing' else [quote]))])
    if damage == 'stale':
        inputs['answer_hits'][0]['meta']['source_passages'][-1]['anchor_id'] = 'stale'
    if damage == 'ambiguous':
        inputs = _inputs(tmp_path, [('Noisier2Noise', [RECIPE, KNOWN, 'We can draw an additional synthetic noise sample K.'])])
    question = QUESTION if damage != 'unrequested' else 'What are the reported image denoising results?'
    answer = 'The network predicts Y from input Z' + ('.' if damage == 'uncited' else ' [1].')
    out = _normalize_citation_plan_supported_terms(answer, prompt=question, **inputs)
    assert DEFINITION not in out


def test_iid_symbols_still_cannot_substitute_for_synthetic_sample_roles():
    claim = 'Noisier2Noise 的 i.i.d. 关系针对原始噪声 $N$ 与额外采样的合成噪声 $M$。'
    assert not _supports(claim, IID, '', 'noisier2noise.pdf')


def test_math_typesetting_spaces_do_not_hide_the_supplied_quote():
    from kb.quoted_source_detail import literal_detail_candidates
    claim = 'Source-grounded detail: "' + DEFINITION.replace(' .$', '.$') + '" [1].'
    assert literal_detail_candidates(claim, {'known': {'text': KNOWN}}) == {'known': {'text': KNOWN}}


@pytest.mark.parametrize('change', [
    lambda s: s.replace('$M', '$N'),
    lambda s: s.replace('is known', 'is not known'),
    lambda s: s.replace('is known', 'isknown'),
    lambda s: s.replace('synthetic', 'synthet ic'),
    lambda s: s.replace('∼', '='),
])
def test_quote_resolution_preserves_words_negation_variables_and_operators(change):
    from kb.quoted_source_detail import literal_detail_candidates
    claim = 'Source-grounded detail: "' + change(DEFINITION) + '" [1].'
    assert not literal_detail_candidates(claim, {'known': {'text': KNOWN}})


def test_restored_quote_gets_its_own_verified_passage_slot(tmp_path):
    from api.claim_passage_plan import prepare_claim_passage_plan, message_citation_plan
    inputs = _inputs(tmp_path, [('Noisier2Noise', [RECIPE, KNOWN])])
    source = inputs['answer_hits'][0]['meta']['source_path']
    answer = 'Source-grounded detail: "' + DEFINITION.replace(' .$', '.$') + '" [1].'
    record = {'meta': {'canonical_hit_paths': [source], 'paper_guide_contracts': {'citation_plan': inputs['citation_plan']}}}
    prepared = prepare_claim_passage_plan(record, {'hits': inputs['answer_hits']}, answer)
    assert any(s['evidence_quote'] == KNOWN and s['block_id'] == inputs['answer_hits'][0]['meta']['source_passages'][1]['block_id'] for s in message_citation_plan(prepared)['slots'])
