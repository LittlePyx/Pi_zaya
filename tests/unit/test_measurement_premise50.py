from __future__ import annotations

from kb.source_question_facets import source_facet_score


PROMPT = 'Proposition 1 uses two conditions on the measurement: what are unbiasedness and conditional independence here?'
PREMISE = 'Proposition 1. Suppose x is an unbiased estimator of y , i.e.'
CAPTION = 'This enables self-supervision when the noise in the data is conditionally independent between sets of dimensions.'


def test_the_explicit_unbiasedness_premise_precedes_a_caption():
    assert source_facet_score(PROMPT, PREMISE) > source_facet_score(PROMPT, CAPTION) > 0


def test_a_topic_label_does_not_become_an_explicit_premise():
    assert source_facet_score(PROMPT, 'Discussion of unbiasedness.') == 0


def test_a_denied_premise_does_not_gain_priority():
    assert source_facet_score(PROMPT, 'It is incorrect to assume x is an unbiased estimator of y.') == 0
