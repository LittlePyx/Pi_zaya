from __future__ import annotations

import pytest

from kb.theory_evidence import signal_noise_assumptions_covered


CLAIM='We assume the noise to be pixel-wise independent given the signal.'


@pytest.mark.parametrize('evidence',[
    CLAIM,
    'The noise n is pixel-wise independent given the signal s.',
    'The noise is assumed to be pixel-wise independent given the true signal.',
    'The noise n is conditionally pixel-wise independent given the signal s.',
])
def test_given_signal_states_the_noise_condition_explicitly(evidence):
    assert signal_noise_assumptions_covered(CLAIM,evidence)


@pytest.mark.parametrize('evidence',[
    'The noise is pixel-wise independent.',
    'The signal is pixel-wise independent given the noise.',
    'The noise is not pixel-wise independent given the signal.',
    'The noise n is pixel-wise independent given the camera.',
])
def test_noise_condition_cannot_borrow_unconditional_reversed_or_negated_premises(evidence):
    assert not signal_noise_assumptions_covered(CLAIM,evidence)
