from __future__ import annotations

import pytest

from kb.explicit_noise_relations import sampling_ability_covered
from kb.noise_model_prerequisites import objective_term_covered


KNOWN='We consider a scenario in which we wish to train a neural network to perform image denoising under a fixed, known noise model. We observe a single noisy realization Y = X + N, where A is a known noise distribution.'
DRAW='Because A is known, we can draw an additional synthetic noise sample M from A.'
CONTRAST='On the other hand, we require the ability to sample from the noise distribution, which the three aforementioned methods do not.'
ASSUMPTION='Assume the noise components are independent and of zero mean.'
THEOREM=ASSUMPTION+' The expectation of the loss function (7) with respect to noise is the same as that of the supervised loss plus a constant variance term.'


@pytest.mark.parametrize('claim',[
    '正因为 A 已知，才能额外抽取一个合成的噪声样本用于训练。',
    '方法要求能够从该噪声分布中采样。',
    '方法可以从此噪声分布采样。',
    'We can draw an additional synthetic noise sample.',
])
def test_known_distribution_does_not_prove_a_sampling_action(claim):
    assert not sampling_ability_covered(claim,KNOWN)
    assert sampling_ability_covered(claim,KNOWN+' '+DRAW)


@pytest.mark.parametrize('claim',[
    '方法要求能够从该噪声分布中采样，论文指出这是它与所对比的三种方法的不同之处。',
    'Unlike the three other methods, we require the ability to sample from the noise distribution.',
])
def test_drawing_a_sample_does_not_prove_a_three_method_requirement_comparison(claim):
    assert not sampling_ability_covered(claim,KNOWN+' '+DRAW)
    assert sampling_ability_covered(claim,CONTRAST)


@pytest.mark.parametrize('evidence',[
    'We cannot draw an additional synthetic noise sample.',
    'We do not sample from the noise distribution.',
])
def test_a_denied_sampling_ability_cannot_support_the_positive_action(evidence):
    assert not sampling_ability_covered('方法要求能够从该噪声分布中采样。',evidence)


@pytest.mark.parametrize('claim',[
    '这里的独立是推导该期望等价性的前提条件。',
    'Self2Self：独立性作用于同一幅图内的噪声分量，用于期望等价推导。',
    'This is used for the expected loss equivalence derivation.',
])
def test_noise_assumptions_alone_do_not_state_expected_loss_equivalence(claim):
    assert not objective_term_covered(claim,ASSUMPTION)
    assert objective_term_covered(claim,THEOREM)


@pytest.mark.parametrize('evidence',[
    ASSUMPTION,
    'The expectation of the loss is not the same as that of the supervised objective.',
    'The expectation of the loss is never equal to the supervised objective.',
])
def test_omitted_or_denied_equivalence_is_not_a_positive_theorem(evidence):
    assert not objective_term_covered('用于期望等价推导。',evidence)


def test_an_assumption_only_claim_does_not_require_the_whole_theorem():
    assert objective_term_covered('噪声分量相互独立且零均值。',ASSUMPTION)
