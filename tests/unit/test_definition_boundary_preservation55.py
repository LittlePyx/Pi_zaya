from __future__ import annotations

import pytest

from kb.citation_sentences import split_definition_bridges
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from tests.unit.test_provided_premise_completion53 import NOISE, RECIPE, _inputs


@pytest.mark.parametrize('adjective',['single','observed'])
def test_an_observation_definition_stays_separate_from_the_noisier_equation(adjective):
    text=f'The procedure forms $Z = Y + M$, where $Y$ is the {adjective} noisy realization and $M$ is an additional synthetic noise sample.'
    units=split_definition_bridges(text)
    assert len(units)==2
    assert units[0]=='The procedure forms $Z = Y + M$,'
    assert units[1].startswith('where $Y$')


def test_a_real_compound_definition_keeps_its_equation_and_provided_noise_origin(tmp_path):
    inputs=_inputs(tmp_path,[RECIPE,NOISE])
    question='In the standard additive procedure, distinguish the network input and training target.'
    answer=('The network predicts Y from input Z [1].\n\n'
            'The procedure first forms a noisier version $Z = Y + M = X + N + M$, where $Y$ is the single noisy realization and $M$ is an additional synthetic noise sample [1].')
    result=_normalize_citation_plan_supported_terms(answer,prompt=question,**inputs)
    assert 'Z = Y + M' in result
    assert '$M$ is an additional synthetic noise sample' in result
    assert _normalize_citation_plan_supported_terms(result,prompt=question,**inputs)==result


@pytest.mark.parametrize('text',[
    '"The procedure forms Z = Y + M, where Y is the single noisy realization and M is an additional synthetic noise sample."',
    'The procedure forms Z = Y + M (where Y is the single noisy realization and M is an additional synthetic noise sample).',
    'The procedure forms Z = Y + M, where Y is not the single noisy realization and M is an additional synthetic noise sample.',
])
def test_quotation_parenthesis_and_negation_boundaries_stay_intact(text):
    assert split_definition_bridges(text)==[text]
