from __future__ import annotations

import copy
import pytest

from kb.claim_evidence_runtime import audit_and_repair_claim_evidence
from kb.direct_question_evidence import attach_direct_source_evidence
from kb.generation_answer_finalize_runtime import _claim_evidence_hits_with_citation_plan
from kb.source_blocks import load_source_blocks_cached


PREMISE='Since we assume the noise to be pixel-wise independent given the signal (see Eq. 3 ), the neighboring pixels carry no information about the value of n i .'


@pytest.mark.parametrize('invalid',['','stale_row','stale_parent','foreign'])
def test_verified_supplied_premise_is_visible_to_the_strict_audit(tmp_path,invalid):
    primary='Our training scheme can work without clean target images or noisy image pairs.'
    path=tmp_path/'paper.md';path.write_text('# Method\n\n<!-- kb_page: 1 -->\n\n'+primary+'\n\n<!-- kb_page: 5 -->\n\n'+PREMISE+' The signal is assumed to contain statistical dependencies.',encoding='utf8')
    block=next(b for b in load_source_blocks_cached(path) if PREMISE in b.get('raw_text',''))
    row={**block,'source_path':str(path),'text':PREMISE+' The signal is assumed to contain statistical...'}
    parent={'source_path':str(path),'source_name':'paper.pdf','preferred_system':'system_a','candidate_hits':[1],'evidence_quote':primary,'block_id':'','anchor_id':''}
    if invalid=='stale_row':row['anchor_id']='invented'
    if invalid=='stale_parent':parent['block_id']='invented'
    if invalid=='foreign':row['source_path']=str(tmp_path/'other.md')
    plan={'slots':[parent]};hits=[{'text':row['text'],'meta':{'source_path':str(path),'source_name':'paper.pdf','source_passages':[row]}}];before=copy.deepcopy((plan,hits))
    attached=attach_direct_source_evidence(plan,hits)
    if invalid:
        assert not attached['slots'][0].get('direct_source_evidence')
    else:
        child=attached['slots'][0]['direct_source_evidence'][0]
        assert child['block_id']==block['block_id'] and child['page_start']==5
        assert attached['slots'][0]['evidence_quote']==primary
        audit_hits=_claim_evidence_hits_with_citation_plan(hits,attached)
        answer='Source-grounded detail: "'+PREMISE+'" [1].'
        result,_=audit_and_repair_claim_evidence(answer,audit_hits,allowed_citation_numbers={1},drop_unsupported_high_risk_claims=True,drop_unsupported_unplanned_claims=True,enforce_user_visible_binding=True)
        assert 'Since we assume the noise' in result and '[1]' in result
    assert (plan,hits)==before
