from __future__ import annotations

import pytest

from api.citation_display_registry import remap_system_a_citations_for_display
from tests.unit.test_collective_citations47 import _inputs


def _body(quote):
    return ('Both papers require conditionally independent noise given the clean signal, therefore this is a statistical restriction.\n\n'
            +quote+' [1](#first)\n\n'+quote+' [2](#second)')


def test_a_joint_premise_can_reuse_both_proofs_after_its_donor_was_removed(tmp_path):
    quote,rows,plan=_inputs(tmp_path);rendered,cards,_=remap_system_a_citations_for_display(_body(quote),rows,citation_plan=plan)
    first=rendered.split('\n\n')[0]
    assert 'signal [1](#first) [2](#second),' in first
    assert first.count('](#')==2
    assert remap_system_a_citations_for_display(rendered,cards,citation_plan=plan)[0]==rendered


@pytest.mark.parametrize('invalid',['budget','stale','scope','unverified','uncited_source','unproved_predicate','code'])
def test_a_missing_donor_does_not_relax_evidence_scope_or_paragraph_budget(tmp_path,invalid):
    quote,rows,plan=_inputs(tmp_path);body=_body(quote)
    if invalid=='budget':plan['per_paragraph_budget']['system_a']=1
    elif invalid=='stale':rows[1]['anchor_id']='invented'
    elif invalid=='scope':plan['slots'].append({'preferred_system':'system_a','source_path':str(tmp_path/'third.md')})
    elif invalid=='unverified':rows[1]['evidence_source']='retrieved_chunk'
    elif invalid=='uncited_source':body=body.replace(' [2](#second)','')
    elif invalid=='unproved_predicate':body=body.replace('Both papers require conditionally','Both papers require unbiased, conditionally')
    else:body='`'+body.split('\n\n')[0]+'`\n\n'+quote+' [1](#first)\n\n'+quote+' [2](#second)'
    rendered,_,_=remap_system_a_citations_for_display(body,rows,citation_plan=plan)
    assert 'signal [1](#first) [2](#second),' not in rendered.split('\n\n')[0]
