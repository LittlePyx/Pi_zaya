from __future__ import annotations

import pytest

from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from kb.source_blocks import load_source_blocks_cached


CONDITION = 'We use groups of features whose noise is independent conditional on the true signal to predict one another.'
NOISE = 'We train under a fixed, known noise model. Because the noise distribution is known, we can draw an additional synthetic noise sample M.'
RECIPE = 'Given Y, we create a noisier version, Z = Y + M = X + N + M. We then train the network to predict Y given Z as input, using a pixel-wise L2 loss.'
THEORY = 'In L2 minimization, optimal network parameters remain unchanged if input-conditioned target distributions are replaced with arbitrary distributions that have the same conditional expected values.'
PARITY = 'Performance is close or equal to clean-target training.'


def _inputs(tmp_path, paragraphs, primary=0):
    source = tmp_path/'paper.md'
    source.write_text('# Method\n\n<!-- kb_page: 2 -->\n\n'+'\n\n'.join(paragraphs), encoding='utf8')
    blocks = [b for b in load_source_blocks_cached(source) if b['kind']=='paragraph']
    rows = [{**b,'source_path':str(source),'text':b['raw_text']} for b in blocks]
    slot = {**rows[primary],'preferred_system':'system_a','evidence_quote':rows[primary]['text'],'candidate_hits':[1],'direct_source_evidence':[row for i,row in enumerate(rows) if i!=primary]}
    return dict(citation_plan={'slots':[slot]}, answer_hits=[{'text':rows[primary]['text'],'meta':{'source_path':str(source),'source_passages':rows}}])


def _normalize(text, question, **kwargs):
    return _normalize_citation_plan_supported_terms(text,prompt=question,**kwargs)


def test_the_provided_condition_names_the_actual_conditioning_signal(tmp_path):
    kwargs = _inputs(tmp_path,['Suppose x is an unbiased estimator of y, i.e.',CONDITION])
    question = 'What are unbiasedness and conditional independence in Proposition 1?'
    answer = 'Suppose x is an unbiased estimator of y [1]. Conditional independence is mentioned [1].'
    result = _normalize(answer,question,**kwargs)
    assert 'noise is independent conditional on the true signal' in result
    assert _normalize(result,question,**kwargs)==result


def test_an_additive_input_defines_its_provided_synthetic_noise_variable(tmp_path):
    kwargs = _inputs(tmp_path,[RECIPE,NOISE])
    question = 'For the standard additive procedure, distinguish network input Z and training target Y.'
    answer = 'The network predicts Y from input Z, with $Z = Y + M$ [1].'
    result = _normalize(answer,question,**kwargs)
    assert 'additional synthetic noise sample M' in result
    assert _normalize(result,question,**kwargs)==result


def test_requested_statistical_justification_is_more_than_an_outcome(tmp_path):
    kwargs = _inputs(tmp_path,[PARITY,THEORY],primary=1)
    question = 'Compare the statistical justification and information trade-off.'
    result = _normalize(PARITY+' [1].',question,**kwargs)
    assert 'same conditional expected values' in result
    assert 'L2' in result or 'L 2' in result
    assert _normalize(result,question,**kwargs)==result


@pytest.mark.parametrize('kind',['noise','condition','statistical'])
def test_stale_source_identity_cannot_supply_missing_premises(tmp_path,kind):
    if kind=='noise':
        kwargs=_inputs(tmp_path,[RECIPE,NOISE]);question='For the additive procedure, distinguish input and target.';answer='The network predicts Y from input Z, with $Z = Y + M$ [1].';missing='additional synthetic noise sample M';kwargs['citation_plan']['slots'][0]['direct_source_evidence'][0]['anchor_id']='invented'
    elif kind=='condition':
        kwargs=_inputs(tmp_path,[CONDITION]);question='What are unbiasedness and conditional independence?';answer='The condition is discussed [1].';missing='noise is independent conditional on the true signal';kwargs['citation_plan']['slots'][0]['anchor_id']='invented'
    else:
        kwargs=_inputs(tmp_path,[THEORY]);question='What is the statistical justification?';answer='The outcome is discussed [1].';missing='same conditional expected values';kwargs['citation_plan']['slots'][0]['anchor_id']='invented'
    assert missing not in _normalize(answer,question,**kwargs)


def test_a_code_only_citation_cannot_authorize_a_noise_definition(tmp_path):
    kwargs=_inputs(tmp_path,[RECIPE,NOISE]);question='For the additive procedure, distinguish input and target.'
    answer='```text\nThe network predicts Y from input Z, with Z = Y + M [1].\n```'
    assert _normalize(answer,question,**kwargs)==answer
