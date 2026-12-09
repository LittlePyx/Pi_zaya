from __future__ import annotations

from kb.explicit_training_assignments import noise_augmentation_training_covered


PREMISE = 'We consider a scenario in which we wish to train a neural network to perform image denoising under a fixed, known noise model. We are unable to observe X, but are able to capture a single noisy realization Y = X + N, where N is drawn from a known noise distribution. Because that distribution is known, we can draw an additional synthetic noise sample M.'


def test_an_added_term_noun_does_not_assert_an_augmentation_operation():
    assert noise_augmentation_training_covered(
        'The added term M is a synthetic noise sample drawn from the known noise distribution.', PREMISE,
    )


def test_actual_training_augmentation_still_needs_the_addition_recipe():
    assert not noise_augmentation_training_covered('We added synthetic noise to the noisy image for training.', PREMISE)


def test_variable_definition_does_not_hide_a_second_augmentation_assertion():
    assert not noise_augmentation_training_covered(
        'The added term M is synthetic noise and the network adds this noise to the input.', PREMISE,
    )
