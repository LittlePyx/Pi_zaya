from __future__ import annotations

import pytest
from api.claim_passage_plan import _supports
from kb.explicit_noise_relations import _nominal_sample_roles_covered
from kb.explicit_source_attribution import source_attribution_covered
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from test_requested_core_completeness58 import _inputs
from captured_data72 import RAW_CORRECTION, CORRECTION_QUESTION, RECOVERY, PREDICTION, LOSS, IDENTITY, KNOWN, IID, ROLES, RELATED


LOSS_CLAIM = 'The retrieved evidence states the loss is measured on the masked pixels and asserts that Bernoulli sampling avoids identity mapping.'
COMPARISON = '因此，Noisier2Noise 省掉的是干净/配对图像，而不是噪声模型；噪声分布的可采样性正是它相对所比较方法额外要求的先验。'
SAMPLES = 'Noisier2Noise 的 i.i.d. 关系针对原始噪声 $N$ 与额外采样的合成噪声 $M$ 这两个随机变量/样本。'


def test_actual_correct_operation_is_restored_from_its_own_supplied_literal(tmp_path):
    inputs = _inputs(tmp_path, [('Noisier2Noise', [PREDICTION, RECOVERY])])
    out = _normalize_citation_plan_supported_terms(RAW_CORRECTION, prompt=CORRECTION_QUESTION, **inputs)
    assert RECOVERY in out and '[1]' in out
    assert _normalize_citation_plan_supported_terms(out, prompt=CORRECTION_QUESTION, **inputs) == out


@pytest.mark.parametrize('damage', ['missing', 'stale', 'negated', 'incomplete'])
def test_no_recovery_operation_is_created_from_missing_or_invalid_evidence(tmp_path, damage):
    quote = RECOVERY
    if damage == 'negated': quote = 'It is false that ' + quote
    if damage == 'incomplete': quote = 'We can recover an estimate by doubling our network’s output.'
    inputs = _inputs(tmp_path, [('Noisier2Noise', [PREDICTION] + ([] if damage == 'missing' else [quote]))])
    if damage == 'stale': inputs['answer_hits'][0]['meta']['source_passages'][-1]['anchor_id'] = 'stale'
    out = _normalize_citation_plan_supported_terms('The network predicts a conditional expectation [1].', prompt=CORRECTION_QUESTION, **inputs)
    assert RECOVERY not in out


def test_masked_loss_cannot_prove_an_attributed_identity_avoidance_statement():
    assert not _supports(LOSS_CLAIM, LOSS, '', 'self2self.pdf')
    assert _supports(LOSS_CLAIM, LOSS + ' ' + IDENTITY, '', 'self2self.pdf')
    assert not source_attribution_covered(LOSS_CLAIM, LOSS + ' It is false that Bernoulli sampling avoids identity mapping.', 'self2self.pdf')


def test_sampling_comparison_cannot_use_only_the_own_method_known_distribution():
    assert not source_attribution_covered(COMPARISON, KNOWN, 'noisier2noise.pdf')
    assert source_attribution_covered(COMPARISON, KNOWN + ' ' + RELATED, 'noisier2noise.pdf')
    assert source_attribution_covered('噪声分布已知，因此能够从中采样。', KNOWN, 'noisier2noise.pdf')


def test_named_synthetic_role_cannot_be_inferred_from_an_iid_symbol_pair():
    assert not _nominal_sample_roles_covered(SAMPLES, IID)
    assert not _supports(SAMPLES, IID, '', 'noisier2noise.pdf')
    assert _nominal_sample_roles_covered(SAMPLES, ROLES)
    assert _nominal_sample_roles_covered('M and N are i.i.d.', IID)
    assert not _nominal_sample_roles_covered(SAMPLES.replace('$M$', '$N$'), ROLES)
