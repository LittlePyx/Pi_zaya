from __future__ import annotations

import pytest

from api.claim_passage_plan import keep_verified_occurrence_excerpt
from kb.source_blocks import load_source_blocks_cached


def _compacted(tmp_path,extra=''):
    source=tmp_path/'model.md'
    short='We can draw an additional synthetic noise sample from the noise distribution.'
    full='We train under a fixed, known noise model. '+short+extra
    source.write_text('# Model\n\n<!-- kb_page: 3 -->\n\n'+full,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    slot={**block,'source_path':str(source),'evidence_quote':short}
    detail={**slot,'source_name':'model.pdf','evidence_source':'verified_source_excerpt','citation_route':'system_a','reader_evidence_source':'verified_source_block','reader_evidence_quote':full,'answer_claim':'We require a known noise model and can draw an additional synthetic noise sample from the noise distribution.'}
    return detail,slot,full


@pytest.mark.parametrize('reader_source',['verified_source_block','citation_plan_located_block'])
@pytest.mark.parametrize('preview',['literal','nonliteral'])
def test_only_a_literal_current_excerpt_may_restore_provided_reader_context(tmp_path,reader_source,preview):
    detail,slot,full=_compacted(tmp_path);detail['reader_evidence_source']=reader_source
    if preview=='nonliteral':detail['evidence_quote']='The model supports sampled noise ... the training example supplies additional synthetic samples.'
    previous=detail['evidence_quote']
    result=keep_verified_occurrence_excerpt(detail,[slot])
    if preview=='nonliteral':
        assert result is None
        assert detail['evidence_quote']==previous
        return
    assert result is not None and result['evidence_quote']==full
    assert all(result[k]==detail[k] for k in ('source_path','block_id','anchor_id','heading_path','page_start','page_end'))
    assert detail['evidence_quote']==previous


@pytest.mark.parametrize('invalid',['foreign','unverified','oversized','stale'])
def test_reader_metadata_cannot_borrow_text_or_bypass_physical_limits(tmp_path,invalid):
    detail,slot,full=_compacted(tmp_path,' Additional context.'*100 if invalid=='oversized' else '')
    if invalid=='foreign':detail['reader_evidence_quote']='Another paper assumes a known noise model and permits sampling independent synthetic noise samples.'
    elif invalid=='unverified':detail['reader_evidence_source']='model_generated_summary'
    elif invalid=='stale':detail['anchor_id']='invented'
    assert keep_verified_occurrence_excerpt(detail,[slot]) is None
