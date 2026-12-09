from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest

from kb.claim_polarity_guard import claim_polarity_conflicts
from kb.waived_data_requirements import waived_data_requirements_covered


@pytest.mark.parametrize('reverse', [False, True])
def test_selection_exception_cannot_leak_into_training_data_waiver(reverse):
    evidence = ('The self-supervised loss is the sum of the ordinary supervised loss and the variance of the noise. '
                'By minimizing the self-supervised loss over a class of J-invariant functions, one may find the optimal denoiser.')
    checks = [
        ('无需干净参照选择最优去噪器，最小化自监督损失；方差项与去噪器无关。', True),
        ('The method requires no clean training images.', False),
    ]
    if reverse:
        checks.reverse()
    for claim, expected in checks * 3:
        assert waived_data_requirements_covered(claim, evidence) is expected


def test_repeated_and_concurrent_action_checks_follow_actual_evidence_text():
    claim = 'The system stores previous user prompts.'
    evidence = ['The system discards previous user prompts.', 'The system stores previous user prompts.'] * 16
    with ThreadPoolExecutor(max_workers=4) as workers:
        actual = list(workers.map(lambda text: claim_polarity_conflicts(claim, text), evidence))
    assert actual == [True, False] * 16
