from pathlib import Path

from api.citation_occurrence_support import refresh_verified_occurrence_claims
from kb.source_blocks import load_source_blocks_cached
from api.claim_passage_plan import keep_verified_occurrence_excerpt
from api.citation_occurrence_support import verified_occurrence_candidates
import copy
import pytest


def _card(tmp_path: Path) -> dict:
    path=tmp_path/'paper.md'
    quote='We allow spatially correlated noise models and require the ability to sample from the noise distribution.'
    path.write_text('# Paper\n\n<!-- kb_page: 2 -->\n\n'+quote,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(path) if b['kind']=='paragraph')
    return {**block,'source_path':str(path),'source_name':'paper.pdf','anchor':'spatial','citation_route':'system_a','evidence_source':'verified_source_excerpt','evidence_quote':quote}


def test_an_incidental_heading_is_not_the_claim_of_a_used_verified_passage(tmp_path):
    card=_card(tmp_path)
    text='Training observations and additional assumptions: [1](#spatial)\n\n'+card['evidence_quote']+' [1](#spatial).'
    rows=refresh_verified_occurrence_claims(text,[card])
    assert len(rows)==1
    assert 'spatially correlated' in rows[0]['answer_claim']
    assert 'sample from the noise distribution' in rows[0]['answer_claim']
    assert rows[0]['block_id']==card['block_id'] and rows[0]['evidence_quote']==card['evidence_quote']


def test_a_later_supported_occurrence_does_not_inherit_an_unsupported_first_claim(tmp_path):
    card=_card(tmp_path)
    text='The model predicts the unseen clean target directly [1](#spatial).\n\n'+card['evidence_quote']+' [1](#spatial).'
    rows=refresh_verified_occurrence_claims(text,[card])
    assert len(rows)==1 and 'spatially correlated' in rows[0]['answer_claim']


def test_a_stale_locator_or_wholly_unsupported_occurrence_cannot_reauthorize_a_card(tmp_path):
    card=_card(tmp_path)
    text=card['evidence_quote']+' [1](#spatial).'
    assert refresh_verified_occurrence_claims(text,[{**card,'anchor_id':'invented'}])==[]
    assert refresh_verified_occurrence_claims('The network predicts the clean target [1](#spatial).',[card])==[]


def test_legacy_metadata_only_cards_keep_their_existing_projection(tmp_path):
    card={**_card(tmp_path),'evidence_source':'legacy','answer_claim':'Old statement'}
    assert refresh_verified_occurrence_claims('Heading [1](#spatial)',[card])==[card]


def _compacted(tmp_path):
    source=tmp_path/'model.md'
    short='We can draw an additional synthetic noise sample from the noise distribution.'
    full='We train under a fixed, known noise model. '+short
    source.write_text('# Model\n\n<!-- kb_page: 3 -->\n\n'+full,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    slot={**block,'source_path':str(source),'evidence_quote':full}
    detail={**slot,'source_name':'model.pdf','evidence_quote':short,'evidence_source':'verified_source_excerpt','citation_route':'system_a',
            'answer_claim':'We require a known noise model and can draw an additional synthetic noise sample from the noise distribution.'}
    return detail,slot


def test_compacted_card_recovers_only_its_own_verified_plan_span(tmp_path):
    detail,slot=_compacted(tmp_path);before=copy.deepcopy(detail)
    assert not verified_occurrence_candidates(detail,[detail],detail['answer_claim'])
    restored=keep_verified_occurrence_excerpt(detail,[slot])
    assert isinstance(restored,dict)
    assert restored['evidence_quote']==slot['evidence_quote']
    assert verified_occurrence_candidates(restored,[restored],detail['answer_claim'])
    assert all(restored[k]==detail[k] for k in ('source_path','block_id','anchor_id','heading_path','page_start','page_end'))
    assert detail==before


@pytest.mark.parametrize('invalid',['foreign','different_block','oversized'])
def test_compaction_cannot_borrow_another_location_or_expand_the_budget(tmp_path,invalid):
    detail,slot=_compacted(tmp_path)
    if invalid=='foreign':
        other=tmp_path/'other.md';other.write_text(Path(slot['source_path']).read_text('utf8'),encoding='utf8')
        block=next(b for b in load_source_blocks_cached(other) if b['kind']=='paragraph')
        slot={**block,'source_path':str(other),'evidence_quote':slot['evidence_quote']}
    elif invalid=='different_block':
        path=Path(slot['source_path']);path.write_text(path.read_text('utf8')+'\n\n'+slot['evidence_quote'],encoding='utf8')
        block=[b for b in load_source_blocks_cached(path) if b['kind']=='paragraph'][-1]
        slot={**slot,**block}
    else:
        path=Path(slot['source_path']);full=slot['evidence_quote']+' Additional context.'*100
        path.write_text('# Model\n\n<!-- kb_page: 3 -->\n\n'+full,encoding='utf8')
        block=next(b for b in load_source_blocks_cached(path) if b['kind']=='paragraph')
        slot={**slot,**block,'evidence_quote':full}
    assert not keep_verified_occurrence_excerpt(detail,[slot])
