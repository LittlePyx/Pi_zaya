from __future__ import annotations

import pytest

from api.claim_passage_plan import _supports
from kb.explicit_training_assignments import noise_augmentation_training_covered

PREMISE = 'We consider a scenario in which we wish to train a neural network to perform image denoising under a fixed, known noise model. Let $\\mathcal{X}$ be the distribution of natural images, and let X ∼$\\mathcal{X}$ . We are unable to observe X , but are able to capture a single noisy realizationY≜ X + N, where N ∼$\\mathcal{A}$ and $\\mathcal{A}$ is a known noise distribution. Because $\\mathcal{A}$ is known, we can draw an additional synthetic noise sample $M ∼\\mathcal{A} .$'
RECIPE = 'Our training procedure is as follows. Given Y , we create a noisier version, Z ≜ Y + M = X + N + M . We then train the network to predict Y given Z as input, using a pixel-wise L 2 loss function and standard stochastic gradient descent. Let f ( · ; θ ) be the neural network parameterized by θ . Our training process seeks to perform the following minimization:'
CLAIMS = ['The added term M is a synthetic noise sample drawn from the known noise distribution and is added to the network input.', 'The added term M is a synthetic noise sample drawn from the known noise distribution before being added to the noisy input image.']

@pytest.mark.parametrize('claim', CLAIMS)
def test_a_nominal_subject_cannot_hide_an_added_training_operation(claim):
    assert not _supports(claim, PREMISE, '', 'noisier2noise.pdf')


@pytest.mark.parametrize('claim', CLAIMS)
def test_passive_addition_still_needs_the_actual_operation(claim):
    assert not noise_augmentation_training_covered(claim, PREMISE)


def test_the_actual_variable_identity_remains_supported():
    assert _supports('The added term M is a synthetic noise sample drawn from the known noise distribution.', PREMISE, '', 'noisier2noise.pdf')


def test_the_recipe_covers_the_operation_part_of_a_compound_claim():
    assert noise_augmentation_training_covered(CLAIMS[0], RECIPE)
