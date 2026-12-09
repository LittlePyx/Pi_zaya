from __future__ import annotations

import pytest

from api.citation_display_registry import _ANSWER_CITATION_LINK_RE, _citation_claim_context
from api.citation_occurrence_support import expand_verified_occurrence_quotes
from kb.source_blocks import load_source_blocks_cached


OPENING = 'A property of L2 minimization is that replacing targets by random numbers with matching expectations leaves the estimate unchanged.'
CONDITION = 'The optimal parameters remain unchanged if input-conditioned target distributions are replaced with arbitrary distributions that have the same conditional expected values.'


@pytest.mark.parametrize('other_source',[False,True])
def test_a_misbound_occurrence_can_use_another_verified_preview_of_the_same_source(tmp_path,other_source):
    path=tmp_path/'source.md'
    path.write_text('# Theory\n\n<!-- kb_page: 2 -->\n\n'+OPENING+' '+CONDITION+'\n\nWe can observe each source image twice and dispose of the clean targets.',encoding='utf8')
    blocks=[b for b in load_source_blocks_cached(path) if b['kind']=='paragraph']
    def detail(block,anchor,quote):
        return {**block,'source_path':str(path),'source_name':'source.pdf','anchor':anchor,'evidence_quote':quote,'evidence_source':'verified_source_excerpt','citation_route':'system_a','citation_plan_slot':True,'selection_reason':'prompt_contract_block'}
    preview=detail(blocks[0],'opening',OPENING)
    misplaced=detail(blocks[1],'observation',blocks[1]['raw_text'])
    if other_source:
        other=tmp_path/'other.md';other.write_text(path.read_text('utf8'),encoding='utf8');misplaced['source_path']=str(other)
    body=OPENING+' [1](#opening).\n\n'+CONDITION+' [1](#observation).'
    expanded=expand_verified_occurrence_quotes(body,[preview,misplaced],_ANSWER_CITATION_LINK_RE,_citation_claim_context)
    assert (CONDITION in expanded[0]['evidence_quote']) is (not other_source)
    assert expanded[0]['block_id']==preview['block_id']
    assert preview['evidence_quote']==OPENING
