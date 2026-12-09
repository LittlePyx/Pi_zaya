from __future__ import annotations

import re
import pytest
from api.citation_display_registry import _citation_claim_context
from api.claim_passage_plan import _supports
from context_data61 import EQUATION


def test_a_source_equation_note_checks_the_actual_preceding_display():
    body='$$E[X|Z]=2E[Y|Z]-Z$$\n\n原文等式 / Source equation [1](#equation).'
    start=body.index('[1]')
    claim=_citation_claim_context(body,start,start+len('[1](#equation)'))
    assert '$$E[X|Z]=2E[Y|Z]-Z$$' in claim
    assert _supports(claim,EQUATION['raw_text'],EQUATION['heading_path'],'noisier2noise.pdf',binding_meta={'citation_plan_evidence_selection_reason':'prompt_contract_block','primary_block_id':EQUATION['block_id'],'primary_anchor_id':EQUATION['anchor_id'],'page_start':EQUATION['page_start']})


def test_an_independently_cited_equation_does_not_borrow_the_introductory_prose_marker():
    body='The correction step doubles output and subtracts input: [1](#operation)\n\n$$E[X|Z]=2E[Y|Z]-Z$$\n\n原文等式 / Source equation [1](#equation).'
    start=body.index('[1]')
    assert '$$' not in _citation_claim_context(body,start,start+len('[1](#operation)'))


def test_display_math_keeps_the_exact_subscripts_in_its_claim_context():
    body='$$f(x)_J=x_J$$\n\n原文等式 / Source equation [1](#equation).'
    start=body.index('[1]')
    assert 'f(x)_J=x_J' in _citation_claim_context(body,start,start+len('[1](#equation)'))


@pytest.mark.parametrize('bridge',['Another statement.','## Another section'])
def test_a_source_equation_note_cannot_reach_past_unrelated_prose(bridge):
    body='$$x=y$$\n\n'+bridge+'\n\n原文等式 / Source equation [1](#equation).'
    start=body.index('[1]')
    assert '$$' not in _citation_claim_context(body,start,start+len('[1](#equation)'))
