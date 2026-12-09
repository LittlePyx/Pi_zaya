from __future__ import annotations

import pytest

from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from kb.source_blocks import load_source_blocks_cached
from kb.source_question_facets import source_facet_score
from kb.citation_sentences import split_definition_bridges


PHASE = 'This paper shows that using dropout in both training and test is very effective on boosting the performance when training a denoising NN on only an input noisy image.'
VARIANCE = 'Owing to model uncertainty introduced by dropout, the predictions from these models are likely to have certain degree of statistical independence, and thus the average of these predictions will reduce the variance of the result.'
THEORY = 'A property of L 2 minimization is that on expectation, the estimate remains unchanged if we replace the targets with random numbers whose expectations match the targets. The optimal network parameters also remain unchanged, if input-conditioned target distributions are replaced with arbitrary distributions that have the same conditional expected values.'
COST = 'Intuitively, N2V cannot be expected to outperform methods that have more information available during training.'
CONTEXT_COST = 'The blindspot network has a little bit less information available for its predictions, and we can expect its accuracy to be slightly impaired compared to a normal network.'
SAMPLE_RELATION = 'Recall that M and N are i.i.d. and therefore and thus have the same expectation given Z,'
NOISE_PREDICTION = 'Since we assume the noise to be pixel-wise independent given the signal (see Eq. 3), the neighboring pixels carry no information about the value of n i.'


def _inputs(tmp_path, primary, supplements):
    path = tmp_path/'paper.md'
    path.write_text('# Method\n\n<!-- kb_page: 2 -->\n\n'+'\n\n'.join([primary,*supplements]), encoding='utf8')
    blocks = [b for b in load_source_blocks_cached(path) if b['kind']=='paragraph']
    rows = [{**b,'source_path':str(path),'text':b['raw_text']} for b in blocks]
    return dict(citation_plan={'slots':[{**rows[0],'preferred_system':'system_a','evidence_quote':rows[0]['text'],'candidate_hits':[1],'direct_source_evidence':rows[1:]}]},answer_hits=[{'text':rows[0]['text'],'meta':{'source_path':str(path),'source_passages':rows}}])


def _normalize(answer, prompt, inputs):
    return _normalize_citation_plan_supported_terms(answer,prompt=prompt,**inputs)


@pytest.mark.parametrize('primary,supplement,prompt,literal',[
    (VARIANCE,PHASE,'Dropout 只用于训练吗？测试时如何组合预测？',PHASE),
    ('Noisy observations can be used as targets.',THEORY,'带噪目标为什么可以替代干净目标？条件期望需要满足什么？','same conditional expected values'),
    ('N2V does not require noisy image pairs.',COST,'Compare the statistical justification and information trade-off.','more information available during training'),
    ('A blind-spot network cannot learn the identity.',CONTEXT_COST,'Compare the statistical justification and information trade-off.','accuracy to be slightly impaired'),
    ('Our method is applicable to spatially correlated noise.',SAMPLE_RELATION,'区分空间相关噪声与额外生成噪声的独立关系，分别给出原文依据。','Recall that M and N are i.i.d.'),
    ('A blind-spot network cannot learn the identity.',NOISE_PREDICTION,'Compare the statistical justification and information trade-off.',NOISE_PREDICTION),
])
def test_requested_fact_comes_only_from_supplied_verified_passage(tmp_path,primary,supplement,prompt,literal):
    inputs=_inputs(tmp_path,primary,[supplement]);answer=primary+' [1].'
    result=_normalize(answer,prompt,inputs)
    assert literal in result
    assert _normalize(result,prompt,inputs)==result
    inputs['citation_plan']['slots'][0]['direct_source_evidence']=[]
    inputs['answer_hits'][0]['meta']['source_passages']=inputs['answer_hits'][0]['meta']['source_passages'][:1]
    assert literal not in _normalize(answer,prompt,inputs)


@pytest.mark.parametrize('kind',['stale','uncited','unrelated','negated'])
def test_phase_completion_preserves_source_and_question_boundaries(tmp_path,kind):
    phase=PHASE if kind!='negated' else 'It is false that '+PHASE
    inputs=_inputs(tmp_path,VARIANCE,[phase]);prompt='Dropout 只用于训练吗？测试时如何组合预测？';answer=VARIANCE+' [1].'
    if kind=='stale':inputs['citation_plan']['slots'][0]['direct_source_evidence'][0]['anchor_id']='invented'
    if kind=='uncited':answer=VARIANCE
    if kind=='unrelated':prompt='What is the network size?'
    assert PHASE not in _normalize(answer,prompt,inputs)


def test_training_information_cost_has_priority_over_architecture_cost():
    question='Compare the statistical justification and information trade-off.'
    assert source_facet_score(question,COST)>source_facet_score(question,CONTEXT_COST)>0


def test_where_can_define_observation_before_additional_sample():
    claim='We train with $Z = Y + M$ as input, where $Y$ is the observed noisy realization and $M$ is an additional synthetic noise sample.'
    units=split_definition_bridges(claim)
    assert len(units)==2
    assert units[0]=='We train with $Z = Y + M$ as input,'
    assert units[1].startswith('where $Y$')


def test_quoted_where_definition_stays_literal():
    literal='"We train with Z = Y + M as input, where Y is the observed noisy realization and M is an additional synthetic noise sample."'
    assert split_definition_bridges(literal)==[literal]


def test_verified_supplied_passages_need_not_have_a_direct_facet_flag(tmp_path):
    inputs=_inputs(tmp_path,'A blind-spot network cannot learn the identity.',[CONTEXT_COST])
    inputs['citation_plan']['slots'][0]['direct_source_evidence']=[]
    result=_normalize('A blind-spot network cannot learn the identity [1].','Compare the information trade-off.',inputs)
    assert CONTEXT_COST in result


def test_a_stale_named_plan_passage_cannot_be_rescued_by_duplicate_hit_metadata(tmp_path):
    inputs=_inputs(tmp_path,'A blind-spot network cannot learn the identity.',[CONTEXT_COST])
    inputs['citation_plan']['slots'][0]['direct_source_evidence'][0]['anchor_id']='invented'
    result=_normalize('A blind-spot network cannot learn the identity [1].','Compare the information trade-off.',inputs)
    assert CONTEXT_COST not in result


@pytest.mark.parametrize('fabricated',[False,True])
def test_only_literal_supplied_prefix_survives_a_terminal_preview_ellipsis(tmp_path,fabricated):
    inputs=_inputs(tmp_path,'A blind-spot network cannot learn the identity.',[CONTEXT_COST+' The signal is assumed to contain statistical dependencies.'])
    inputs['citation_plan']['slots'][0]['direct_source_evidence']=[]
    supplied=inputs['answer_hits'][0]['meta']['source_passages'][1]
    supplied['text']=CONTEXT_COST+' The signal is assumed to contain statistical...'
    if fabricated:supplied['text']=supplied['text'].replace('slightly impaired','substantially improved')
    result=_normalize('A blind-spot network cannot learn the identity [1].','Compare the information trade-off.',inputs)
    assert (CONTEXT_COST in result) is (not fabricated)
    assert 'statistical dependencies' not in result


def test_source_detail_is_not_duplicated_after_typesetting_space_normalization(tmp_path):
    literal='Since we assume the noise to be pixel-wise independent given the signal (see Eq. 3 ), the neighboring pixels carry no information about the value of n i .'
    inputs=_inputs(tmp_path,'A blind-spot network cannot learn the identity.',[literal])
    answer='A blind-spot network cannot learn the identity [1].'
    prompt='Compare the statistical justification and information trade-off.'
    first=_normalize(answer,prompt,inputs)
    formatted=first.replace('Eq. 3 )','Eq. 3)').replace('n i .','n i.')
    result=_normalize(formatted,prompt,inputs)
    assert result.count('Since we assume the noise')==1
    assert formatted in result
