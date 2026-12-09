from __future__ import annotations

import pytest
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from kb.source_blocks import load_source_blocks_cached
from context_data61 import MEAN36,EQUATION

QUESTION='In Noisier2Noise, what does the network output estimate and what correction recovers the clean image?'


def _inputs(tmp_path,sources):
    name,quotes=sources[0]
    quote=quotes[0];path=tmp_path/(name+'.md')
    path.write_text('# Method\n\n<!-- kb_page: 3 -->\n\n'+quote,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(path) if quote in b['raw_text'])
    row={**block,'source_path':str(path),'source_name':name+'.pdf','text':quote}
    return dict(citation_plan={'slots':[{**row,'preferred_system':'system_a','evidence_quote':quote,'candidate_hits':[1]}]},answer_hits=[{'text':quote,'meta':{'source_path':str(path),'source_name':name+'.pdf','source_passages':[row]}}])


def test_the_requested_output_quantity_is_restored_from_the_actual_supplied_prediction_statement(tmp_path):
    kwargs=_inputs(tmp_path,[('Noisier2Noise',[MEAN36['raw_text']])])
    result=_normalize_citation_plan_supported_terms('## Answer',prompt=QUESTION,**kwargs)
    assert MEAN36['raw_text'] in result and '[1]' in result
    assert 'predict E [ Y | Z ]' in result
    assert _normalize_citation_plan_supported_terms(result,prompt=QUESTION,**kwargs)==result


@pytest.mark.parametrize('damage',['anchor','cross-source','only-recovery-formula'])
def test_recovery_notation_or_invalid_evidence_cannot_invent_the_prediction_role(tmp_path,damage):
    quote=EQUATION['raw_text'] if damage=='only-recovery-formula' else MEAN36['raw_text']
    kwargs=_inputs(tmp_path,[('Noisier2Noise',[quote])])
    if damage=='anchor':kwargs['citation_plan']['slots'][0]['anchor_id']='stale'
    elif damage=='cross-source':kwargs['answer_hits'][0]['meta']['source_path']=str(tmp_path/'another.md')
    result=_normalize_citation_plan_supported_terms('## Answer',prompt=QUESTION,**kwargs)
    assert MEAN36['raw_text'] not in result and 'best achievable strategy' not in result


def test_other_questions_do_not_gain_an_unrequested_output_quantity(tmp_path):
    kwargs=_inputs(tmp_path,[('Noisier2Noise',[MEAN36['raw_text']])])
    result=_normalize_citation_plan_supported_terms('## Answer',prompt='What noise model is required?',**kwargs)
    assert MEAN36['raw_text'] not in result
