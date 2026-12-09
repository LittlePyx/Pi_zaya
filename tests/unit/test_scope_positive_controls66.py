from __future__ import annotations

from kb.explicit_source_attribution import source_attribution_covered,section_location_covered
from kb.explicit_noise_relations import iid_relation_covered


def test_the_is_a_determiner_not_a_named_reporting_paper():
    quote='Clearly, the Bernoulli sampling we adopt can avoid the convergence of the NN to an identity mapping.'
    claim='Why this avoids the identity mapping: the paper states that the Bernoulli sampling it adopts can avoid convergence of the network to an identity mapping.'
    assert source_attribution_covered(claim,quote,'self2self.pdf')


def test_named_reporter_does_not_borrow_the_described_paper():
    quote='We can dispose of the clean targets entirely as long as we observe each source image twice.'
    assert not source_attribution_covered('Noise2Void 论文复述 Noise2Noise 时说明可以对每个源图像观测两次。',quote,'noise2noise.pdf')


def test_explicit_section_requires_the_actual_section_number():
    claim='核对 Noisier2Noise 第 3.1 节中 M、N、Z 的定义。'
    assert section_location_covered(claim,'Noisier2Noise / 3.1. Motivation')
    assert not section_location_covered(claim,'Noisier2Noise / 3.2. Noisier2Noise')


def test_reverse_iid_word_order_keeps_the_named_sample_pair():
    claim='M 与 N 同分布且相互独立。'
    assert iid_relation_covered(claim,'Recall that M and N are i.i.d. and thus have the same expectation given Z.')
    assert not iid_relation_covered(claim,'Our method is applicable to both pixel-wise i.i.d. white noise and spatially correlated noise.')
