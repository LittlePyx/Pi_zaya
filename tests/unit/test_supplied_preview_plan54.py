from __future__ import annotations

import copy
import pytest

from api.claim_passage_plan import message_citation_plan, prepare_claim_passage_plan
from kb.source_blocks import load_source_blocks_cached


COST='The blindspot network has a little bit less information available for its predictions, and we can expect its accuracy to be slightly impaired compared to a normal network.'


@pytest.mark.parametrize('invalid',['','stale','fabricated','foreign'])
def test_a_literal_supplied_prefix_keeps_its_own_plan_locator(tmp_path,invalid):
    path=tmp_path/'paper.md';path.write_text('# Method\n\n<!-- kb_page: 2 -->\n\nOur training scheme does not require noisy image pairs or clean target images.\n\n<!-- kb_page: 5 -->\n\n'+COST+' The signal is assumed to contain statistical dependencies.',encoding='utf8')
    blocks=[b for b in load_source_blocks_cached(path) if b['kind']=='paragraph']
    primary,supplement=blocks
    slot={**primary,'source_path':str(path),'source_name':'paper.pdf','preferred_system':'system_a','evidence_quote':primary['raw_text'],'candidate_hits':[1]}
    row={**supplement,'text':COST+' The signal is assumed to contain statistical...','source_path':str(path)}
    if invalid=='stale':row['anchor_id']='invented'
    if invalid=='fabricated':row['text']=row['text'].replace('slightly impaired','substantially improved')
    if invalid=='foreign':row['source_path']=str(tmp_path/'other.md')
    message={'meta':{'canonical_hit_paths':[str(path)],'paper_guide_contracts':{'citation_plan':{'slots':[slot]}}}}
    pack={'hits':[{'text':primary['raw_text'],'meta':{'source_path':str(path),'source_passages':[row]}}]}
    before=copy.deepcopy((message,pack))
    result=prepare_claim_passage_plan(message,pack,COST+' [1].')
    slots=message_citation_plan(result)['slots']
    assert len(slots)==(1 if invalid else 2)
    if not invalid:
        assert slots[-1]['block_id']==supplement['block_id']
        assert slots[-1]['page_start']==5
        assert COST in slots[-1]['evidence_quote']
        assert 'dependencies' not in slots[-1]['evidence_quote']
        assert 'The signal is assumed' not in slots[-1]['evidence_quote']
    assert (message,pack)==before
