from __future__ import annotations

import copy

import pytest

from api import chat_render
from api.claim_passage_plan import _supports
from kb.generation_answer_finalize_runtime import _normalize_citation_plan_supported_terms, _citation_plan_slot_hit_numbers
from kb.requested_core_evidence import ensure_requested_core_evidence, requested_core_score
from masked_loss_data67 import CAPTURED
from portable_source_rows61 import local_rows


def _inputs(tmp_path):
    rows=local_rows(tmp_path,CAPTURED['rows'])
    passages=[{**r,'text':r['evidence_quote']} for r in rows]
    slot={**rows[0],'preferred_system':'system_a','candidate_hits':[1],
          'direct_source_evidence':passages,'source_passage_bundle':True}
    hits=[{'text':rows[0]['evidence_quote'],'meta':{**rows[0],'source_passages':passages}}]
    return {'citation_plan':{'slots':[slot],'per_paragraph_budget':{'system_a':2,'system_b':0}},'answer_hits':hits}


def _complete(answer,kwargs,prompt=None):
    return _normalize_citation_plan_supported_terms(answer,prompt=prompt or CAPTURED['question'],**kwargs)


def test_actual_loss_answer_retains_independently_cited_pixel_scope(tmp_path,monkeypatch):
    kwargs=_inputs(tmp_path)
    answer=_complete(CAPTURED['answer'],kwargs)
    assert _complete(answer,kwargs)==answer
    plan=kwargs['citation_plan']
    rec={'id':2,'role':'assistant','content':answer,'meta':{
        'canonical_hit_paths':[kwargs['answer_hits'][0]['meta']['source_path']],
        'answer_quality':{'minimum_ok':True,'citation_plan':plan},
        'paper_guide_contracts':{'citation_plan':copy.deepcopy(plan)}}}
    pack={'render_locale':'en','hits':kwargs['answer_hits']}
    monkeypatch.setattr('ui.refs_renderer._is_temp_source_path',lambda _p:False)
    monkeypatch.setattr('ui.refs_renderer._load_reference_index_cached',lambda:{})
    monkeypatch.setattr(chat_render,'_effective_reference_render_pack',lambda value:value)
    monkeypatch.setattr(chat_render,'_answer_aligned_reference_render_pack',lambda value,*args:value)
    monkeypatch.setattr(chat_render,'_effective_citation_render_locale',lambda value:'en')
    out=chat_render.enrich_messages_with_reference_render(
        [{'id':1,'role':'user','content':CAPTURED['question']},rec],{1:pack},conv_id='masked-loss67')[-1]
    loss_cards=[c for c in out['cite_details'] if 'loss of each pair is measured only' in c['evidence_quote']]
    assert loss_cards
    assert any('#'+c['anchor'] in out['rendered_body'] for c in loss_cards)
    for card in loss_cards:
        assert card['block_id']==kwargs['citation_plan']['slots'][0]['block_id']
        assert card['page_start']==4
    note=answer.split('Source-grounded detail:')[-1]
    assert 'loss of each pair is measured only' in note and '[1]' in note
    assert 'Equation (7)' not in note and 'weighted norm' not in note


@pytest.mark.parametrize('damage',['not-supplied','invalid-anchor','invented-quote','cross-source','ambiguous'])
def test_retention_cannot_repair_missing_invalid_or_ambiguous_proof(tmp_path,damage):
    kwargs=_inputs(tmp_path);slot=kwargs['citation_plan']['slots'][0]
    if damage=='not-supplied':
        slot.update(kwargs['answer_hits'][0]['meta']['source_passages'][1])
        slot['direct_source_evidence']=[]
        kwargs['answer_hits'][0]['meta']['source_passages']=[]
    elif damage=='invalid-anchor':
        slot['anchor_id']='invented'
        slot['direct_source_evidence'][0]['anchor_id']='invented'
    elif damage=='invented-quote':
        slot['evidence_quote']=slot['evidence_quote'].replace('only','entirely')
        slot['direct_source_evidence'][0]['evidence_quote']=slot['evidence_quote']
    elif damage=='cross-source':
        kwargs['answer_hits'][0]['meta']['source_path']=str(tmp_path/'other.md')
    else:
        other=local_rows(tmp_path,[{**CAPTURED['rows'][0], 'source_name':'second.pdf',
               'evidence_quote':'The loss of each pair is measured only on those pixels that are masked by another mask.'}])[0]
        slot['direct_source_evidence'].append({**other,'source_path':slot['source_path']})
        # A second independently valid, non-nested literal in the same source
        # must not be picked arbitrarily.
        source=tmp_path/'self2self.pdf.md'
        source.write_text(source.read_text('utf8')+'\n\n'+other['evidence_quote'],encoding='utf8')
        from kb.source_blocks import load_source_blocks_cached
        block=next(b for b in load_source_blocks_cached(source) if other['evidence_quote']==b['raw_text'])
        slot['direct_source_evidence'][-1]={**block,'text':other['evidence_quote'],'source_path':str(source)}
    result=ensure_requested_core_evidence('## Answer',prompt=CAPTURED['question'],
           slot_hit_numbers=_citation_plan_slot_hit_numbers,**kwargs)
    assert 'Source-grounded detail:' not in result


@pytest.mark.parametrize('prompt',[
    CAPTURED['question'], 'Self2Self 的掩码损失计算在哪些像素上？',
])
def test_requested_masked_loss_scope_is_restored_in_both_languages(tmp_path,prompt):
    result=_complete('## Answer',_inputs(tmp_path),prompt)
    assert 'loss of each pair is measured only' in result
    assert '[1]' in result


@pytest.mark.parametrize('text',[
    'It is incorrect that the loss of each pair is measured only on those pixels that are masked.',
    'The loss of each pair is not measured only on those pixels that are masked.',
])
def test_denied_masked_loss_is_not_promoted(text):
    assert requested_core_score(CAPTURED['question'],text)==0


def test_unrelated_question_does_not_gain_masked_loss_detail(tmp_path):
    assert 'Source-grounded detail:' not in _complete('## Answer',_inputs(tmp_path),'What optimizer is used?')


def test_loss_prose_cannot_prove_a_numbered_equation():
    quote=CAPTURED['rows'][0]['evidence_quote']
    assert not _supports('The weighted norm in Equation (7) measures the loss on masked pixels.',quote,'Training Scheme','self2self.pdf')
