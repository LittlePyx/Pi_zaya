from __future__ import annotations

import pytest
from api.claim_passage_plan import _supports
from kb.direct_question_evidence import direct_question_evidence_hits
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from kb.requested_core_evidence import requested_core_quote
from test_requested_core_completeness58 import _inputs, LOSS


@pytest.mark.parametrize('claim,quote',[
    ('对任意 $\\mathcal{F}_{\\theta}$ 成立，且 sigma(i) 表示 n(i) 的标准差。',r'for arbitrary $\\mathcal{F}_{\\theta}$, where sigma(i) denotes the standard deviation of n(i).'),
    ('The recovered images are averaged to obtain the final result.', 'Multiple recovered images are generated from the trained networks. The recovered images are then averaged to obtain the final result.'),
    ('The output estimates Y and therefore still requires correction to estimate X.', 'We train the network to predict Y given Z as input. The output estimates Y; it still requires correction to estimate X.'),
    ('噪声方差是相对去噪函数不变的常数项，因此在同一 J-invariant 函数类内最小化自监督损失也最小化有监督损失。', LOSS),
    ('The target pixels cannot be seen in the input because the receptive field excludes the pixel itself.', 'The receptive field excludes the pixel itself, so the target pixel cannot be seen in the input.'),
])
def test_explicit_relations_still_support_faithful_paraphrases(claim,quote):
    assert _supports(claim,quote,'Method','paper.pdf')


def test_generic_unbiasedness_definition_does_not_reconstruct_the_missing_formula(tmp_path):
    quote='Proposition 1. Suppose x is an unbiased estimator of y, i.e.'
    kwargs=_inputs(tmp_path,[('Noise2Self',[quote])])
    result=_normalize_citation_plan_supported_terms('Unbiasedness is discussed [1].',prompt='What are unbiasedness and conditional independence here?',**kwargs)
    assert 'no systematic offset' in result and '[1]' in result
    assert 'fixed true signal' in result and 'averages to that signal' in result
    assert 'E[' not in result and 'E(' not in result
    assert _normalize_citation_plan_supported_terms(result,prompt='What are unbiasedness and conditional independence here?',**kwargs)==result


def test_explicit_names_also_match_lowercase_bibliographic_filenames(tmp_path):
    from test_requested_core_completeness58 import RESIDUAL, BLIND
    kwargs=_inputs(tmp_path,[('dncnn',[RESIDUAL]),('noise2void',[BLIND])])
    result=_normalize_citation_plan_supported_terms('Noise2Void excludes the target pixel [2].',prompt='Compare the predicted quantity and training supervision of DnCNN and Noise2Void.',**kwargs)
    assert RESIDUAL in result and '[1]' in result


def test_training_construction_selects_the_own_method_clause_before_implementation_details(tmp_path):
    background='Earlier supervised networks are trained on external clean/noisy image pairs.'
    own='In the proposed method, the network is trained with dropout on the pairs of Bernoulli-sampled instances of the input image, and the result is estimated by averaging multiple predictions.'
    implementation='The dropout and Bernoulli sampling probabilities are set to 0.3.'
    path=tmp_path/'paper.md';path.write_text('# Abstract\n\n<!-- kb_page: 1 -->\n\n'+background+' '+own+'\n\n# Implementation\n\n'+implementation,encoding='utf8')
    prompt='How does Self2Self obtain multiple training instances without an external dataset?'
    rows=direct_question_evidence_hits(path,prompt)
    assert rows and rows[0]['text']==own
    assert requested_core_quote(prompt,background+' '+own)==own


def test_one_literal_is_not_repeated_when_the_same_source_has_multiple_hit_numbers(tmp_path):
    kwargs=_inputs(tmp_path,[('Noise2Self',[LOSS])])
    kwargs['answer_hits'].append(kwargs['answer_hits'][0])
    kwargs['citation_plan']['slots'][0]['candidate_hits']=[2]
    result=_normalize_citation_plan_supported_terms('"'+LOSS+'" [1]. The noise variance is constant with respect to the denoising function [1].',prompt='What is the difference between supervised and self-supervised loss?',**kwargs)
    assert result.count(LOSS)==1


def test_a_retained_literal_gets_its_own_link_after_a_previous_gate_removed_it(tmp_path):
    kwargs=_inputs(tmp_path,[('Noise2Self',[LOSS])])
    result=_normalize_citation_plan_supported_terms('Source-grounded detail: "'+LOSS+'".',prompt='What is the difference between supervised and self-supervised loss?',**kwargs)
    assert result.count(LOSS)==1
    assert '[1]' in result and 'constant' in result
    assert _normalize_citation_plan_supported_terms(result,prompt='What is the difference between supervised and self-supervised loss?',**kwargs)==result


def test_comparison_recovery_starts_the_corresponding_papers_section(tmp_path):
    from test_requested_core_completeness58 import RESIDUAL, BLIND
    kwargs=_inputs(tmp_path,[('DnCNN',[RESIDUAL]),('Noise2Void',[BLIND])])
    result=_normalize_citation_plan_supported_terms('## Noise2Void.pdf\n\nNoise2Void excludes the target pixel [2].',prompt='Compare the predicted quantity and training supervision of DnCNN and Noise2Void.',**kwargs)
    assert '## DnCNN.pdf' in result
    assert result.index('## DnCNN.pdf')<result.index(RESIDUAL)
    assert result.rindex('## Noise2Void.pdf')<result.index(BLIND)


def test_an_added_term_explanation_cannot_be_inserted_into_a_source_attribution(tmp_path):
    kwargs=_inputs(tmp_path,[('Noise2Self',['Proposition 1. Suppose x is an unbiased estimator of y, i.e.'])])
    result=_normalize_citation_plan_supported_terms('Proposition 1 opens with "Suppose x is an unbiased estimator of y, i.e." [1].',prompt='What are unbiasedness and conditional independence here?',**kwargs)
    assert 'opens with Unbiasedness means' not in result
    assert 'Source-grounded detail: Unbiasedness means' in result
