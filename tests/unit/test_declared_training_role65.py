from __future__ import annotations

import copy
import re
import pytest
from api import chat_render
from portable_source_rows61 import local_rows
from training_data65 import ANSWERS,ROWS


def _inputs(tmp_path,answer):
    rows=local_rows(tmp_path,ROWS)
    slots=[{**row,'preferred_system':'system_a','candidate_hits':[1],
            'evidence_selection_reason':'prompt_contract_block','source_passage_bundle':True} for row in rows]
    plan={'slots':slots,'per_paragraph_budget':{'system_a':2,'system_b':0}}
    rec={'id':2,'role':'assistant','content':answer,'meta':{'canonical_hit_paths':[rows[0]['source_path']],
        'answer_quality':{'minimum_ok':True,'citation_plan':plan},'paper_guide_contracts':{'citation_plan':copy.deepcopy(plan)}}}
    pack={'render_locale':'en','hits':[{'text':rows[0]['evidence_quote'],'meta':{**rows[0],
        'ref_answer_citation_num':1,'source_passages':[{**r,'text':r['evidence_quote']} for r in rows]}}]}
    return rec,pack,rows


def _render(rec,pack,monkeypatch):
    monkeypatch.setattr('ui.refs_renderer._is_temp_source_path',lambda _p:False)
    monkeypatch.setattr('ui.refs_renderer._load_reference_index_cached',lambda:{})
    monkeypatch.setattr(chat_render,'_effective_reference_render_pack',lambda value:value)
    monkeypatch.setattr(chat_render,'_answer_aligned_reference_render_pack',lambda value,*args:value)
    monkeypatch.setattr(chat_render,'_effective_citation_render_locale',lambda value:'en')
    return chat_render.enrich_messages_with_reference_render([{'id':1,'role':'user','content':'For the standard additive Noisier2Noise procedure, distinguish input Z from target Y.'},rec],{1:pack},conv_id='declared-training-role')[-1]


@pytest.mark.parametrize('mode',['bm25','hybrid_local'])
def test_the_two_actual_retained_answers_keep_their_declared_training_role_card(tmp_path,monkeypatch,mode):
    rec,pack,rows=_inputs(tmp_path,ANSWERS[mode]);before=copy.deepcopy((rec,pack))
    for _ in range(2):
        out=_render(rec,pack,monkeypatch)
        card=next(c for c in out['cite_details'] if c['block_id']==rows[0]['block_id'])
        assert card['evidence_quote']==rows[0]['evidence_quote']
        assert card['card_evidence']==rows[0]['evidence_quote']
        assert 'predict Y given Z as input' in card['evidence_quote']
        prose=re.sub(r'\[\d+\]\(#[^\n]*?"\)', '', out['rendered_body'])
        assert re.sub(r'\s+', '', rows[0]['evidence_quote']) in re.sub(r'\s+', '', prose)
        assert out['rendered_body'].count('Source-grounded detail:')==1
        assert out['content']==ANSWERS[mode]
    assert (rec,pack)==before


@pytest.mark.parametrize('damage',['anchor','page','quote','unprovided','mixed-source'])
def test_invalid_or_unprovided_training_prose_cannot_restore_a_role_card(tmp_path,monkeypatch,damage):
    rec,pack,rows=_inputs(tmp_path,ANSWERS['bm25'])
    for key in ('answer_quality','paper_guide_contracts'):
        slots=rec['meta'][key]['citation_plan']['slots'];row=slots[0]
        if damage=='anchor':row['anchor_id']='stale'
        elif damage=='page':row['page_start']=9
        elif damage=='quote':row['evidence_quote']=row['evidence_quote'].replace('predict Y given Z','predict Z given Y')
        elif damage=='unprovided':slots.pop(0)
    if damage=='mixed-source':rec['meta']['canonical_hit_paths'].append(str(tmp_path/'other.md'))
    # A valid duplicate raw retrieval row must not rescue a stale named slot.
    out=_render(rec,pack,monkeypatch)
    assert rows[0]['evidence_quote'] not in out['rendered_body']


@pytest.mark.parametrize('answer',[
    'Noisier2Noise uses the clean image X as its training target.',
    'Noisier2Noise training target is X.',
    'Noise2Void training target is the noisy image Y.',
    'Noisier2Noise estimates the noise model.',
])
def test_unrelated_or_wrong_role_answers_do_not_gain_a_supporting_quotation(tmp_path,monkeypatch,answer):
    rec,pack,rows=_inputs(tmp_path,answer)
    out=_render(rec,pack,monkeypatch)
    assert rows[0]['evidence_quote'] not in out['rendered_body']
