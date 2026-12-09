from __future__ import annotations

import copy
import re
import pytest
from api.claim_passage_plan import prepare_claim_passage_plan,message_citation_plan
from api.citation_display_registry import _citation_claim_context
from kb.explicit_source_details import explicit_source_details_covered
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms
from portable_source_rows61 import local_rows
from invariance_data63 import RAW_ANSWER,ROWS

CLAIM=RAW_ANSWER.split('\n\n')[0]
QUOTE=ROWS[0]['evidence_quote']
QUESTION='What does J-invariance require of output on J, and why does it rule out the identity predictor?'


def _inputs(tmp_path):
    rows=local_rows(tmp_path,ROWS)
    children=[{**p,'text':p['evidence_quote']} for p in rows]
    primary=rows[-1]
    slot={**primary,'preferred_system':'system_a','candidate_hits':[1],
          'evidence_selection_reason':'prompt_contract_block','source_passage_bundle':True,'direct_source_evidence':children}
    plan={'slots':[slot],'per_paragraph_budget':{'system_a':2,'system_b':0}}
    hit={'text':primary['evidence_quote'],'meta':{**primary,'source_passages':children,'ref_answer_citation_num':1}}
    rec={'id':2,'role':'assistant','meta':{'canonical_hit_paths':[primary['source_path']],'answer_quality':{'citation_plan':plan},'paper_guide_contracts':{'citation_plan':copy.deepcopy(plan)}}}
    return rec,{'hits':[hit],'render_locale':'en'},rows


def test_the_actual_scoped_input_dependency_is_not_global_input_independence():
    assert explicit_source_details_covered(CLAIM,QUOTE)


@pytest.mark.parametrize('claim,evidence',[
    (CLAIM,ROWS[-1]['evidence_quote']),
    (CLAIM,'The network predicts the conditional expectation E[Y|Z].'),
    (CLAIM.replace('input restricted to J','input restricted to K'),QUOTE),
    (CLAIM.replace('output restricted to J','output restricted to K'),QUOTE),
    (CLAIM,QUOTE.replace('x restricted to J, xJ','x restricted to K, xK')),
    ('The output is independent of the input.',QUOTE),
    ('J-invariance means the noise is independent of the input.',QUOTE),
    (CLAIM+' The entire output is independent of the input.',QUOTE),
])
def test_unscoped_changed_or_unproved_independence_stays_rejected(claim,evidence):
    assert not explicit_source_details_covered(claim,evidence)


@pytest.mark.parametrize('plain_label',[False,True])
def test_a_verified_literal_is_not_appended_again_after_label_formatting(tmp_path,plain_label):
    rec,pack,_=_inputs(tmp_path)
    literal=QUOTE.replace('**Figure 1.**','Figure 1.') if plain_label else QUOTE
    answer='Source-grounded detail: "'+literal+'".'
    kwargs=dict(prompt=QUESTION,citation_plan=message_citation_plan(rec),answer_hits=pack['hits'])
    once=_normalize_citation_plan_supported_terms(answer,**kwargs)
    twice=_normalize_citation_plan_supported_terms(once,**kwargs)
    assert once.count('The box represents the dimensions')==1 and twice==once
    assert '[1]' in once


@pytest.mark.parametrize('plain_label',[False,True])
def test_the_complete_labelled_quotation_remains_one_citation_context(plain_label):
    literal=QUOTE.replace('**Figure 1.**','Figure 1.') if plain_label else QUOTE
    body='Source-grounded detail: "'+literal+'" [1].'
    start=body.index('[1]');context=_citation_claim_context(body,start,start+3)
    assert 'Figure 1.' in context and 'The box represents' in context and 'does not depend' in context


def test_a_complete_supplied_literal_selects_its_own_physical_caption(tmp_path):
    rec,pack,rows=_inputs(tmp_path)
    body='Source-grounded detail: "'+QUOTE+'" [1].'
    result=prepare_claim_passage_plan(rec,pack,body)
    slots=message_citation_plan(result)['slots']
    assert any(s['block_id']==rows[0]['block_id'] and s.get('passage_bound_claims') for s in slots)
    assert not any(s['block_id'] in {rows[1]['block_id'],rows[2]['block_id']} and s.get('passage_bound_claims') for s in slots)


@pytest.mark.parametrize('damage',['anchor','page','foreign','changed-quote','unprovided'])
def test_a_broken_caption_cannot_be_rescued_by_a_nearby_definition(tmp_path,damage):
    rec,pack,rows=_inputs(tmp_path)
    slot=message_citation_plan(rec)['slots'][0]
    for container in (rec['meta']['answer_quality']['citation_plan'],rec['meta']['paper_guide_contracts']['citation_plan']):
        child=container['slots'][0]['direct_source_evidence'][0]
        if damage=='anchor':child['anchor_id']='stale'
        elif damage=='page':child['page_start']=9
        elif damage=='foreign':child['source_path']=str(tmp_path/'else.md')
        elif damage=='changed-quote':child['text']=child['text'].replace('does not depend','does depend')
        elif damage=='unprovided':container['slots'][0]['direct_source_evidence'].pop(0)
    pack['hits'][0]['meta']['source_passages']=[p for p in pack['hits'][0]['meta']['source_passages'] if p['block_id']!=rows[0]['block_id']]
    result=prepare_claim_passage_plan(rec,pack,'Source-grounded detail: "'+QUOTE+'" [1].')
    assert not any(s['block_id']==rows[0]['block_id'] and s.get('passage_bound_claims') for s in message_citation_plan(result)['slots'])


@pytest.mark.parametrize('before,after',[
    ('Figure 1.','Figure 2.'),('does not depend','does depend'),
    ('xJ','xK'),('xJ','xj'),('f(x)','g(x)'),
])
def test_caption_formatting_cannot_change_the_quoted_fact(before,after):
    from api.claim_passage_plan import _supports
    changed=QUOTE.replace(before,after).replace('**','')
    assert not _supports('Source-grounded detail: "'+changed+'".',QUOTE,ROWS[0]['heading_path'],'noise2self.pdf')


def test_two_exact_physical_caption_matches_remain_ambiguous(tmp_path):
    from kb.source_blocks import load_source_blocks_cached
    rec,pack,rows=_inputs(tmp_path)
    path=tmp_path/'noise2self.pdf.md'
    path.write_text(path.read_text('utf8')+'\n\n## Duplicate caption\n\n'+QUOTE,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(path) if b['heading_path'].endswith('Duplicate caption') and QUOTE in b['raw_text'])
    extra={**block,'source_path':str(path),'text':QUOTE,'evidence_quote':QUOTE}
    for key in ('answer_quality','paper_guide_contracts'):
        rec['meta'][key]['citation_plan']['slots'][0]['direct_source_evidence'].append(extra)
    result=prepare_claim_passage_plan(rec,pack,'Source-grounded detail: "'+QUOTE+'" [1].')
    assert not any(s.get('passage_bound_claims') for s in message_citation_plan(result)['slots'])


@pytest.mark.parametrize('kind',['extra-claim','fence','other-paragraph'])
def test_quotation_context_does_not_absorb_unrelated_claims(kind):
    from kb.quoted_source_detail import quoted_detail_context
    quote='Source-grounded detail: "'+QUOTE+'"'
    body=quote+'; an additional unsupported claim [1].' if kind=='extra-claim' else '```\n'+quote+' [1].\n```' if kind=='fence' else quote+'\n\nAnother statement [1].'
    pos=body.index('[1]')
    assert not quoted_detail_context(body,pos,pos+3)


def test_complete_message_render_keeps_the_direct_input_role_and_caption(tmp_path,monkeypatch):
    from api import chat_render
    rec,pack,rows=_inputs(tmp_path)
    rec['content']=CLAIM.replace('[[SUPPORT:DOC-1]]','[1]')+'\n\nSource-grounded detail: "'+QUOTE+'" [1].'
    monkeypatch.setattr('ui.refs_renderer._is_temp_source_path',lambda _p:False)
    monkeypatch.setattr('ui.refs_renderer._load_reference_index_cached',lambda:{})
    monkeypatch.setattr(chat_render,'_effective_reference_render_pack',lambda value:value)
    monkeypatch.setattr(chat_render,'_answer_aligned_reference_render_pack',lambda value,*args:value)
    monkeypatch.setattr(chat_render,'_effective_citation_render_locale',lambda value:'en')
    before=copy.deepcopy((rec,pack))
    for _ in range(2):
        out=chat_render.enrich_messages_with_reference_render([{'id':1,'role':'user','content':QUESTION},rec],{1:pack},conv_id='coordinate-literal')[-1]
        assert 'input restricted to J' in out['rendered_body'] and '](#' in out['rendered_body']
        card=next(c for c in out['cite_details'] if c['block_id']==rows[0]['block_id'])
        assert card['evidence_quote']==QUOTE and card['card_evidence']==QUOTE
        assert all(card[k]==rows[0][k] for k in ('source_path','block_id','anchor_id','heading_path','page_start','page_end'))
    assert (rec,pack)==before
