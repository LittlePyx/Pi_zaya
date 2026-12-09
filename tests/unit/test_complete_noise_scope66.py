from __future__ import annotations

from kb.explicit_noise_relations import signal_dependency_covered
from kb.explicit_source_attribution import source_attribution_covered


def test_signal_subpredicate_does_not_waive_complete_noise_conditioning():
    claim='噪声在给定信号下独立，而真实信号存在某种相关性。'
    source='The signal exhibits some correlation, while noise is independent.'
    assert signal_dependency_covered(claim,source)
    assert not source_attribution_covered(claim,source,'noise2self.pdf')
    assert source_attribution_covered(claim,'The signal exhibits some correlation, while noise is independent conditional on the true signal.','noise2self.pdf')


def test_bare_literal_noise_phrase_is_not_a_new_applicability_assertion():
    literal='a wide variety of noise models, including spatially structured noise'
    assert source_attribution_covered(f'论文称“{literal}”。',literal,'paper.pdf')
    assert not source_attribution_covered(f'论文称“{literal}”。','Our method is applicable to white noise and spatially correlated noise.','paper.pdf')
