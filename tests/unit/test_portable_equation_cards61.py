from __future__ import annotations

import pytest
from api.citation_display_registry import remap_system_a_citations_for_display
from api.claim_passage_plan import _supports
from context_data61 import EQUATION
from portable_source_rows61 import local_rows


@pytest.mark.parametrize('formula',['$$E[X|Z]=2E[Y|Z]-Z$$',r'$$\mathbb{E}[X\mid Z]=2E[Y|Z]-Z$$'])
def test_an_actual_equation_note_keeps_its_literal_physically_verified_card(tmp_path,formula):
    row={**EQUATION,'source_name':'noisier2noise.pdf','evidence_quote':EQUATION['raw_text'],'anchor':'equation','num':1,'citation_route':'system_a','evidence_source':'verified_source_excerpt','citation_plan_slot':True,'citation_plan_evidence_selection_reason':'prompt_contract_block'}
    rows=local_rows(tmp_path,[row])
    plan={'slots':[{**c,'preferred_system':'system_a'} for c in rows],'per_paragraph_budget':{'system_a':2}}
    body=formula+'\n\n原文等式 / Source equation [1](#equation).'
    rendered,cards,_=remap_system_a_citations_for_display(body,rows,citation_plan=plan)
    assert '](#' in rendered
    assert len(cards)==1 and cards[0]['evidence_quote']==EQUATION['raw_text']
    assert cards[0]['block_id']==rows[0]['block_id']


def test_a_literal_equality_keeps_its_subscript_operands(tmp_path):
    quote=r'$$f(x)_J=x_J+1$$'
    source={**EQUATION,'source_name':'paper.pdf','evidence_quote':quote,'anchor':'equation','num':1,'citation_route':'system_a','evidence_source':'verified_source_excerpt'}
    row=local_rows(tmp_path,[source])[0]
    proof={'citation_plan_evidence_selection_reason':'prompt_contract_block','primary_block_id':row['block_id'],'primary_anchor_id':row['anchor_id'],'page_start':2}
    assert _supports(quote,quote,row['heading_path'],'paper.pdf',binding_meta=proof)
    assert not _supports(r'$$f(x)_K=x_J+1$$',quote,row['heading_path'],'paper.pdf',binding_meta=proof)
