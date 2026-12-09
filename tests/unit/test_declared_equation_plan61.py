from __future__ import annotations

import copy
import pytest
from api.claim_passage_plan import prepare_claim_passage_plan,message_citation_plan
from api.citation_occurrence_support import verified_occurrence_candidates
from kb.source_blocks import load_source_blocks_cached
from context_data61 import EQUATION as ACTUAL_EQUATION,EQUATION55

EQUATION=ACTUAL_EQUATION['raw_text']
FORMULA='$$E[X|Z]=2E[Y|Z]-Z$$'
OPERATION='We can therefore recover an estimate of the clean image by doubling our network output and subtracting its input.'


def _inputs(tmp_path,equation=EQUATION):
    path=tmp_path/'noisier2noise.md'
    path.write_text('# Noisier2Noise\n\n<!-- kb_page: 3 -->\n\n'+OPERATION+'\n\n'+equation,encoding='utf8')
    blocks=load_source_blocks_cached(path)
    first=next(b for b in blocks if OPERATION in b['raw_text'])
    math=next(b for b in blocks if equation in b['raw_text'])
    child={**math,'text':equation}
    parent={**first,'source_path':str(path),'source_name':'noisier2noise.pdf','evidence_quote':OPERATION,'preferred_system':'system_a','candidate_hits':[1],'evidence_selection_reason':'prompt_contract_block','source_passage_bundle':True,'direct_source_evidence':[child]}
    plan={'slots':[parent],'per_paragraph_budget':{'system_a':2}}
    rec={'meta':{'answer_quality':{'citation_plan':plan},'canonical_hit_paths':[str(path)]}}
    pack={'hits':[{'text':OPERATION,'meta':{'source_path':str(path)}}]}
    return rec,pack,math,path


def test_a_formula_note_can_bind_its_already_declared_literal_math_child(tmp_path):
    rec,pack,math,_=_inputs(tmp_path)
    body=FORMULA+'\n\n原文等式 / Source equation [1].'
    before=copy.deepcopy((rec,pack))
    result=prepare_claim_passage_plan(rec,pack,body)
    assert any(s['block_id']==math['block_id'] and FORMULA in s.get('passage_bound_claims',[]) for s in message_citation_plan(result)['slots'])
    assert (rec,pack)==before
    assert prepare_claim_passage_plan(result,pack,body)==result


def test_a_declared_actual_optimization_formula_keeps_its_own_numbered_source(tmp_path):
    import re
    formula=re.search(r'\$\$.*?\$\$',EQUATION55['text'],re.S)[0]
    rec,pack,math,_=_inputs(tmp_path,EQUATION55['text'])
    body=formula+'\n\n原文等式 / Source equation [1].'
    result=prepare_claim_passage_plan(rec,pack,body)
    assert any(s['block_id']==math['block_id'] and re.sub(r'\s+',' ',formula).strip() in s.get('passage_bound_claims',[]) for s in message_citation_plan(result)['slots'])


@pytest.mark.parametrize('damage',['anchor','page','block','quote','absent','changed-formula'])
def test_an_invalid_or_unprovided_formula_cannot_gain_a_note_binding(tmp_path,damage):
    rec,pack,math,_=_inputs(tmp_path)
    child=message_citation_plan(rec)['slots'][0]['direct_source_evidence'][0]
    body=FORMULA+'\n\n原文等式 / Source equation [1].'
    if damage=='anchor':child['anchor_id']='stale'
    elif damage=='block':child['block_id']='stale'
    elif damage=='page':child['page_start']=99
    elif damage=='quote':child['text']=EQUATION.replace('- Z','+ Z')
    elif damage=='absent':message_citation_plan(rec)['slots'][0]['direct_source_evidence']=[]
    else:body=body.replace('-Z','+Z')
    result=prepare_claim_passage_plan(rec,pack,body)
    assert not any(s['block_id']==math['block_id'] for s in message_citation_plan(result)['slots'])


def test_a_physically_verified_claim_passage_formula_remains_valid_on_each_occurrence(tmp_path):
    _,_,math,path=_inputs(tmp_path)
    row={**math,'source_path':str(path),'source_name':'noisier2noise.pdf','evidence_quote':EQUATION,'evidence_source':'verified_source_excerpt','citation_plan_slot':True,'citation_plan_evidence_selection_reason':'claim_source_passage'}
    assert verified_occurrence_candidates(row,[row],FORMULA)==[row]
    row['anchor_id']='stale'
    assert verified_occurrence_candidates(row,[row],FORMULA)==[]
