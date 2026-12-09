from __future__ import annotations

import re
import pytest
from api.claim_passage_plan import _supports
from api.collective_citation_occurrences import complete_collective_citations
from kb.explicit_training_assignments import _named_training_roles_covered
from kb.explicit_source_attribution import source_attribution_covered
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from test_requested_core_completeness58 import _inputs
from portable_source_rows61 import local_rows
from captured_data71 import QUESTION, PREMISE, PREDICTION, METHOD, CAPTION, RAW_NOISE, PAIR, NOISE_ROLES, PAIR_QUESTION


def test_chinese_requirement_question_restores_the_supplied_noise_premise(tmp_path):
    inputs = _inputs(tmp_path, [('Self2Self', [PREMISE.split('The expectation', 1)[0]])])
    result = _normalize_citation_plan_supported_terms('当前证据未表述 dropout 自动保证这些条件。', prompt=QUESTION, **inputs)
    assert '命题假设噪声分量独立且零均值' in result
    assert 'Assume the noise components are independent and of zero mean' in result
    assert '[1]' in result
    assert _normalize_citation_plan_supported_terms(result, prompt=QUESTION, **inputs) == result


@pytest.mark.parametrize('claim', [
    'Here the network predicts E[Y|Z], where Y is the singly-noisy target and Z is the doubly-noisy input.',
    'The best strategy predicts E[Y|Z], where Z is the doubly-noisy input.',
])
def test_prediction_fragment_cannot_supply_the_missing_noise_level_roles(claim):
    assert not _named_training_roles_covered(claim, PREDICTION)
    assert not _supports(claim, PREDICTION, '3.2. Noisier2Noise', 'noisier2noise.pdf')


@pytest.mark.parametrize('quote,claim', [
    (METHOD, 'Y is the singly-noisy target and Z is the doubly-noisy input.'),
    (METHOD.replace('Z ≜ Y + M = X + N + M', '$Z \\triangleq Y + M = X + N + M$'), 'Y is the singly-noisy target and Z is the doubly-noisy input.'),
    (CAPTION, 'The singly-noisy realization is the training target and the doubly-noisy realization is the input.'),
])
def test_actual_additive_definition_or_caption_preserves_the_correct_roles(quote,claim):
    assert _named_training_roles_covered(claim, quote)


def test_unlabelled_conditional_prediction_does_not_acquire_extra_role_requirements():
    assert _named_training_roles_covered('The best achievable strategy is to predict E[Y|Z].', PREDICTION)


def test_named_figure_statement_cannot_use_the_raw_noisy_warning():
    claim = 'Figure 2 likewise separates the raw network output from the final reconstruction after the correction step.'
    assert not source_attribution_covered(claim, RAW_NOISE, 'noisier2noise.pdf')
    assert not _supports(claim, RAW_NOISE, '3.2. Noisier2Noise', 'noisier2noise.pdf')
    assert source_attribution_covered(claim, CAPTION, 'noisier2noise.pdf')


def test_source_warning_without_a_figure_attribution_stays_supported():
    assert source_attribution_covered('Without the correction step, the raw output of the network is still noisy.', RAW_NOISE, 'noisier2noise.pdf')


def test_two_method_coexistence_cannot_keep_only_the_applicability_link(tmp_path):
    rows = local_rows(tmp_path, PAIR['rows'])
    plan = {'slots': [{**r, 'preferred_system': 'system_a'} for r in rows], 'per_paragraph_budget': {'system_a': 2}}
    result = complete_collective_citations(PAIR['body'], rows, plan)
    first = result.split('\n\n')[0]
    links = re.findall(r'\[\d+\]\(#(kb-cite-[^\s)]+)', first)
    sources = {r['source_name'] for r in rows if r['anchor'] in links}
    assert not links or len(sources) == 2
    assert '可以并存' in result
    assert 'Assume the noise components are independent and of zero mean.' in result


def test_requested_sample_relation_retains_the_supplied_variable_definitions(tmp_path):
    inputs = _inputs(tmp_path, [('Self2Self', [PREMISE.split('The expectation', 1)[0]]), ('Noisier2Noise', [NOISE_ROLES])])
    result = _normalize_citation_plan_supported_terms('Self2Self 要求噪声独立且零均值 [1]。Noisier2Noise 的额外噪声是另一个样本 [2]。', prompt=PAIR_QUESTION, **inputs)
    assert 'X + N is the original noisy image' in result
    assert 'M is a synthetic sample from the same noise distribution' in result
    assert '[2]' in result


def test_iid_symbols_alone_cannot_create_unprovided_noise_definitions(tmp_path):
    quote = 'Recall that M and N are i.i.d. and therefore have the same expectation given Z.'
    inputs = _inputs(tmp_path, [('Noisier2Noise', [quote])])
    result = _normalize_citation_plan_supported_terms('M and N are i.i.d. [1].', prompt=PAIR_QUESTION, **inputs)
    assert 'original noisy image' not in result and 'synthetic sample' not in result
