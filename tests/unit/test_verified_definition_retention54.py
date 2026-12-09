from __future__ import annotations

import pytest

from api.claim_passage_plan import _supports
from kb.claim_evidence_runtime import audit_and_repair_claim_evidence
from kb.source_blocks import load_source_blocks_cached


SIGNAL_NOISE = 'In this work we make two simple statistical assumptions: (i) the signal s is not pixel-wise independent, (ii) the noise n is conditionally pixel-wise independent given the signal s.'
NOISE_ONLY = 'The noise n is conditionally pixel-wise independent given the signal s. This enables prediction from the surrounding measurement dimensions.'
OUTSIDE = 'We minimize over J-invariant functions f. Since f has to use information from outside of each subset of dimensions J to predict the values inside of J, it cannot merely be the identity.'
GROUPS = 'We use groups of features whose noise is independent conditional on the true signal to predict one another. This allows learning from single noisy measurements.'


def _repair(tmp_path, quote, answer):
    source = tmp_path/'paper.md'
    source.write_text('# Theory\n\n<!-- kb_page: 2 -->\n\n'+quote, encoding='utf8')
    block = next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    meta = {**block, 'source_path':str(source), 'source_name':'paper.pdf',
            'citation_plan_evidence_authoritative':True, 'citation_plan_full_evidence_quote':quote,
            'citation_plan_evidence_selection_reason':'prompt_contract_block',
            'primary_block_id':block['block_id'], 'primary_anchor_id':block['anchor_id']}
    result, _ = audit_and_repair_claim_evidence(answer, [{'text':quote,'meta':meta}],
        allowed_citation_numbers={1}, drop_unsupported_high_risk_claims=True,
        drop_unsupported_unplanned_claims=True, enforce_user_visible_binding=True)
    return result.replace('**','')


def test_a_supported_signal_condition_survives_the_strict_claim_gate(tmp_path):
    fact = '对信号 $s$ 的假设：信号不是逐像素独立的，即相邻像素之间存在统计依赖。'
    result = _repair(tmp_path, SIGNAL_NOISE, '- **'+fact+'** [1]。')
    assert '信号不是逐像素独立' in result
    assert '[1]' in result


def test_a_supported_invariance_assertion_keeps_its_input_explanation(tmp_path):
    fact = 'J-invariance requires that the output on the held-out coordinates J be computed without looking at the input values on those same coordinates.'
    answer = '**'+fact+'** Formally, for a function $f$, the restriction $f(x)_J$ must not depend on $x_J$ [1].'
    result = _repair(tmp_path, OUTSIDE + " " + '(a) The box represents the dimensions of the measurement x. J is a subset of the dimensions, and f is a J-invariant function: it has the property that the value of f(x) restricted to dimensions in J, f(x)J, does not depend on the value of x restricted to J, xJ. This enables self-supervision when the noise in the data is conditionally independent between sets of dimensions.', answer)
    assert fact in result
    assert 'f(x)_J' in result


def test_a_noise_condition_cannot_supply_the_missing_signal_condition():
    assert not _supports('信号不是逐像素独立的，因此相邻像素之间存在统计依赖。', NOISE_ONLY, '', 'paper.pdf')


def test_a_signal_condition_does_not_prove_its_opposite():
    assert not _supports('信号是逐像素独立的。', SIGNAL_NOISE, '', 'paper.pdf')


def test_group_prediction_does_not_name_a_formal_coordinate_dependency():
    assert not _supports('A J-invariant function has output on J that does not depend on the input restricted to J.', GROUPS, '', 'paper.pdf')


@pytest.mark.parametrize('subset', ['J', 'the held-out coordinates J'])
def test_invariance_cannot_require_looking_at_the_same_input_coordinates(subset):
    assert not _supports(f'J-invariance requires the output on {subset} to depend directly on the input values on those same coordinates.', OUTSIDE, '', 'paper.pdf')


def test_the_existing_outside_subset_definition_remains_valid():
    assert _supports('A J-invariant function must use information from outside J to predict the values inside J, so it cannot merely be the identity.', OUTSIDE, '', 'paper.pdf')
