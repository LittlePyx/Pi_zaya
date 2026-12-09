from __future__ import annotations

from api.claim_passage_plan import _supports
from kb.explicit_training_assignments import noise_augmentation_training_covered

PREMISE = 'We consider a scenario in which we wish to train a neural network to perform image denoising under a fixed, known noise model. Let $\\mathcal{X}$ be the distribution of natural images, and let X ∼$\\mathcal{X}$ . We are unable to observe X , but are able to capture a single noisy realizationY≜ X + N, where N ∼$\\mathcal{A}$ and $\\mathcal{A}$ is a known noise distribution. Because $\\mathcal{A}$ is known, we can draw an additional synthetic noise sample $M ∼\\mathcal{A} .$'
RECIPE = 'Our training procedure is as follows. Given Y , we create a noisier version, Z ≜ Y + M = X + N + M . We then train the network to predict Y given Z as input, using a pixel-wise L 2 loss function and standard stochastic gradient descent. Let f ( · ; θ ) be the neural network parameterized by θ . Our training process seeks to perform the following minimization:'
CLAIM = "whereas Noisier2Noise's comes from adding a fresh noise draw from the assumed noise model to the noisy observation"

def test_fresh_noise_draw_is_an_operation_not_just_a_distribution():
    assert not _supports(CLAIM, PREMISE, '', 'noisier2noise.pdf')


def test_a_draw_needs_the_addition_recipe_without_training_keywords():
    assert not noise_augmentation_training_covered(CLAIM, PREMISE)


def test_the_recipe_covers_the_addition_operation():
    assert noise_augmentation_training_covered(CLAIM, RECIPE)


def test_drawing_fresh_noise_alone_does_not_assert_addition():
    assert noise_augmentation_training_covered('We draw fresh noise from the known distribution.', PREMISE)
