from __future__ import annotations

import pytest
from kb.requested_core_evidence import requested_core_quote,requested_core_facet

PREFIX='Taking one step further, this paper proposes a self-supervised learning method which only uses the input noisy image itself for training.'
TRAIN='In the proposed method, the network is trained with dropout on the pairs of Bernoulli-sampled instances of the input image, and the result is estimated by averaging the predictions generated from multiple instances of the trained model with dropout.'
PROMPT='What images does Self2Self actually train on, and how does it obtain multiple training instances without an external dataset?'
DEFINITION='Figure 1. J is a subset of the dimensions, and f is a J-invariant function: it has the property that the value of f(x) restricted to dimensions in J, f(x)J, does not depend on the value of x restricted to J, xJ.'


def test_training_preview_keeps_the_contiguous_author_owned_noisy_observation_premise():
    text=PREFIX+' '+TRAIN
    assert requested_core_quote(PROMPT,text)==text


@pytest.mark.parametrize('prefix',['','Other methods only use the input noisy image itself for training.','It is false that this paper only uses the input noisy image itself for training.'])
def test_missing_foreign_or_denied_noisy_premise_is_never_invented(prefix):
    assert requested_core_quote(PROMPT,prefix+' '+TRAIN)==TRAIN


def test_formal_coordinate_question_prioritizes_the_actual_definition():
    assert requested_core_facet('What does J-invariance require of the output on subset J?',DEFINITION)=='coordinate_exclusion'


def test_outside_information_and_denials_cannot_supply_the_formal_exclusion_definition():
    prompt='What does J-invariance require of the output on subset J?'
    assert not requested_core_facet(prompt,'A J-invariant function uses information from outside J to predict inside J.')
    assert not requested_core_facet(prompt,'It is false that a J-invariant function does not depend on the input on J.')
