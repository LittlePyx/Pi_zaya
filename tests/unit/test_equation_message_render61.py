from __future__ import annotations

import copy
import re
from api import chat_render
from api.claim_passage_plan import message_citation_plan
from test_declared_equation_plan61 import _inputs,FORMULA,EQUATION


def test_a_declared_formula_note_survives_the_complete_message_renderer(tmp_path,monkeypatch):
    rec,pack,math,_=_inputs(tmp_path)
    body=FORMULA+'\n\n原文等式 / Source equation [1].'
    rec={**rec,'id':2,'role':'assistant','content':body}
    rec['meta']['paper_guide_contracts']={'citation_plan':copy.deepcopy(message_citation_plan(rec))}
    pack['render_locale']='en'
    pack['hits'][0]['meta']['ref_answer_citation_num']=1
    pack['hits'][0]['meta']['source_name']='noisier2noise.pdf'
    monkeypatch.setattr('ui.refs_renderer._is_temp_source_path',lambda _p:False)
    monkeypatch.setattr('ui.refs_renderer._load_reference_index_cached',lambda:{})
    monkeypatch.setattr(chat_render,'_effective_reference_render_pack',lambda value:value)
    monkeypatch.setattr(chat_render,'_answer_aligned_reference_render_pack',lambda value,*args:value)
    monkeypatch.setattr(chat_render,'_effective_citation_render_locale',lambda value:'en')
    user={'id':1,'role':'user','content':'What is the Noisier2Noise recovery equation?'}
    before=copy.deepcopy((rec,pack))
    for _ in range(2):
        rendered=chat_render.enrich_messages_with_reference_render([user,rec],{1:pack},conv_id='formula-note')[-1]
        assert '](#' in rendered['rendered_body']
        card=next(c for c in rendered['cite_details'] if c['block_id']==math['block_id'])
        flat=lambda value:re.sub(r'\s+','',value)
        assert flat(card['evidence_quote'])==flat(EQUATION)
        assert flat(card['card_evidence'])==flat(EQUATION)
    assert (rec,pack)==before
