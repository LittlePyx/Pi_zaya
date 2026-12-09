from __future__ import annotations

import pytest
from api.citation_display_registry import _citation_claim_context
from api.claim_passage_plan import _supports
from context_data61 import ROWS,EQUATION


@pytest.mark.parametrize('row',ROWS[:2],ids=lambda r:r['id'])
def test_actual_formula_introductions_include_the_immediately_following_display(row):
    claim=_citation_claim_context(row['body'],row['start'],row['end'])
    assert '$$' in claim and '=' in claim
    card=row['card']
    assert not _supports(claim,card['evidence_quote'],card['heading_path'],card['source_name'])


@pytest.mark.parametrize('bridge',['Different topic.','## Another section','```tex\n'])
def test_a_later_unintroduced_equation_does_not_change_a_local_citation(bridge):
    body='A statement [1](#a).\n\n'+bridge+'\n\n$$x=y$$'
    start=body.index('[1]')
    assert '$$' not in _citation_claim_context(body,start,start+len('[1](#a)'))


def test_same_exact_conditional_identity_can_still_use_its_actual_equation_quote():
    quote=EQUATION['raw_text']
    assert _supports(quote,quote,EQUATION['heading_path'],'noisier2noise.pdf',binding_meta={'citation_plan_evidence_selection_reason':'prompt_contract_block','primary_block_id':EQUATION['block_id'],'primary_anchor_id':EQUATION['anchor_id'],'page_start':EQUATION['page_start']})
