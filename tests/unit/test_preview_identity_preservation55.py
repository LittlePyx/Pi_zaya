from __future__ import annotations

import pytest

from api.citation_display_registry import _ANSWER_CITATION_LINK_RE, _citation_claim_context, remap_system_a_citations_for_display
from kb.source_blocks import load_source_blocks_cached


OPENING='A property of L2 minimization is that replacing targets by random numbers with matching expectations leaves the estimate unchanged.'
CONDITION='The optimal parameters remain unchanged if input-conditioned target distributions are replaced with arbitrary distributions that have the same conditional expected values.'
OBSERVATION='We can observe each source image twice and dispose of the clean targets.'


def _inputs(tmp_path,extra=''):
    path=tmp_path/'source.md';path.write_text('# Theory\n\n<!-- kb_page: 2 -->\n\n'+OPENING+' '+CONDITION+extra+'\n\n'+OBSERVATION,encoding='utf8')
    blocks=[b for b in load_source_blocks_cached(path) if b['kind']=='paragraph']
    def detail(block,anchor,quote):
        return {**block,'source_path':str(path),'source_name':'source.pdf','anchor':anchor,'num':1,'evidence_quote':quote,'evidence_source':'verified_source_excerpt','citation_route':'system_a','citation_plan_slot':True,'selection_reason':'prompt_contract_block'}
    return blocks,[detail(blocks[0],'opening',OPENING),detail(blocks[1],'observation',OBSERVATION)]


def _condition_links(body):
    return [m for m in _ANSWER_CITATION_LINK_RE.finditer(body) if CONDITION in _citation_claim_context(body,m.start(),m.end())]


def test_new_evidence_does_not_replace_a_still_correct_existing_quote(tmp_path):
    blocks,rows=_inputs(tmp_path);body=OPENING+' [1](#opening).\n\n'+CONDITION+' [1](#observation).\n\n'+OBSERVATION+' [1](#observation).'
    rendered,cards,_=remap_system_a_citations_for_display(body,rows)
    by_anchor={c['anchor']:c for c in cards}
    assert by_anchor['opening']['evidence_quote']==OPENING
    assert by_anchor['observation']['evidence_quote']==OBSERVATION
    link,=_condition_links(rendered);assert link[2] not in ('opening','observation')
    assert CONDITION in by_anchor[link[2]]['evidence_quote']
    assert by_anchor[link[2]]['block_id']==blocks[0]['block_id']
    assert remap_system_a_citations_for_display(rendered,cards)[0]==rendered


def test_another_existing_correct_quote_already_covers_the_other_occurrence(tmp_path):
    blocks,rows=_inputs(tmp_path);rows.append({**rows[0],'anchor':'conditional','evidence_quote':blocks[0]['raw_text']})
    body=OPENING+' [1](#opening).\n\n'+CONDITION+' [1](#conditional).\n\n'+OBSERVATION+' [1](#observation).'
    rendered,cards,_=remap_system_a_citations_for_display(body,rows)
    assert next(c for c in cards if c['anchor']=='opening')['evidence_quote']==OPENING
    assert len(cards)==3
    assert rendered==body


def test_a_second_pass_can_recover_a_shortened_expanded_candidate(tmp_path):
    _,rows=_inputs(tmp_path)
    body=OPENING+' [1](#opening).\n\n'+CONDITION+' [1](#observation).\n\n'+OBSERVATION+' [1](#observation).'
    rendered,cards,_=remap_system_a_citations_for_display(body,rows)
    link,=_condition_links(rendered)
    shortened=[{**c,**{k:OPENING for k in ('evidence_quote','card_evidence','raw','summary_line')}} if c['anchor']==link[2] else c for c in cards]
    repaired,cards,_=remap_system_a_citations_for_display(rendered,shortened)
    link,=_condition_links(repaired)
    assert CONDITION in next(c for c in cards if c['anchor']==link[2])['evidence_quote']
    assert next(c for c in cards if c['anchor']=='opening')['evidence_quote']==OPENING
    assert len({c['anchor'] for c in cards})==len(cards)
    assert remap_system_a_citations_for_display(repaired,cards)[0]==repaired


@pytest.mark.parametrize('invalid',['oversized','foreign','stale','unsupported','nonliteral'])
def test_an_expanded_candidate_cannot_bypass_the_old_source_contract(tmp_path,invalid):
    blocks,rows=_inputs(tmp_path,' Extra source context.'*100 if invalid=='oversized' else '')
    if invalid=='foreign':
        other=tmp_path/'other.md';other.write_text((tmp_path/'source.md').read_text('utf8'),encoding='utf8');rows[0]['source_path']=str(other)
    elif invalid=='stale':rows[0]['anchor_id']='invented'
    elif invalid=='nonliteral':rows[0]['evidence_quote']='The estimate is invariant ... those expectations provide an unrelated proof.'
    claim=CONDITION if invalid!='unsupported' else 'The noisy targets took twice as long to converge.'
    body=OPENING+' [1](#opening).\n\n'+claim+' [1](#observation).\n\n'+OBSERVATION+' [1](#observation).'
    rendered,_,_=remap_system_a_citations_for_display(body,rows)
    if invalid=='unsupported':
        assert 'converge. [' not in rendered
    else:
        assert not _condition_links(rendered)
