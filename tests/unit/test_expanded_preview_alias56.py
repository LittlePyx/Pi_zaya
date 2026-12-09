from __future__ import annotations

import pytest

from api.citation_display_registry import _ANSWER_CITATION_LINK_RE,_citation_claim_context,remap_system_a_citations_for_display
from api.citation_occurrence_support import expand_verified_occurrence_quotes,restore_expanded_preview_aliases
from tests.unit.test_misbound_preview_expansion54 import OPENING,CONDITION
from kb.source_blocks import load_source_blocks_cached


def _inputs(tmp_path):
    p=tmp_path/'source.md';p.write_text('# Theory\n\n<!-- kb_page: 1 -->\n\n'+OPENING+' '+CONDITION,encoding='utf8')
    b=next(b for b in load_source_blocks_cached(p) if b['kind']=='paragraph')
    row={**b,'source_path':str(p),'source_name':'source.pdf','anchor':'old','num':1,'evidence_quote':OPENING,'evidence_source':'verified_source_excerpt','citation_route':'system_a','citation_plan_slot':True,'selection_reason':'prompt_contract_block'}
    text=OPENING+' [1](#old).\n\n'+CONDITION+' [1](#old).'
    return text,row


def test_a_selected_expansion_retains_the_old_occurrence_connection(tmp_path):
    text,row=_inputs(tmp_path);expanded=expand_verified_occurrence_quotes(text,[row],_ANSWER_CITATION_LINK_RE,_citation_claim_context)[0]
    body,cards,_=remap_system_a_citations_for_display(text,[expanded])
    assert CONDITION in cards[0]['evidence_quote']
    assert len(list(_ANSWER_CITATION_LINK_RE.finditer(body)))==2
    assert all(m[2]==cards[0]['anchor'] for m in _ANSWER_CITATION_LINK_RE.finditer(body))


@pytest.mark.parametrize('invalid',['present','ambiguous','stale','nonliteral','number','code'])
def test_preview_aliases_cannot_replace_present_or_unverified_occurrences(tmp_path,invalid):
    text,row=_inputs(tmp_path);expanded=expand_verified_occurrence_quotes(text,[row],_ANSWER_CITATION_LINK_RE,_citation_claim_context)[0]
    rows=[expanded]
    if invalid=='present':rows.append(row)
    elif invalid=='ambiguous':rows.append({**expanded,'anchor':'another'})
    elif invalid=='stale':expanded['anchor_id']='invented'
    elif invalid=='nonliteral':expanded['evidence_quote']='An invented proof is neither a literal excerpt nor a provided theorem.'
    elif invalid=='number':expanded['num']=2
    elif invalid=='code':text='```text\n'+text+'\n```'
    assert restore_expanded_preview_aliases(text,rows,_ANSWER_CITATION_LINK_RE)==text
