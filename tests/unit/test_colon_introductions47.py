from __future__ import annotations

import pytest

from api.citation_occurrence_support import refresh_verified_occurrence_claims
from kb.source_blocks import load_source_blocks_cached


def _card(tmp_path,quote):
    source=tmp_path/'paper.md'
    source.write_text('# Paper\n\n<!-- kb_page: 2 -->\n\n'+quote,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    return {**block,'source_path':str(source),'source_name':'paper.pdf','anchor':'evidence','citation_route':'system_a','evidence_source':'verified_source_excerpt','evidence_quote':quote}


@pytest.mark.parametrize('quote',[
    'In Equation (6) the image is split by a Bernoulli vector into a visible part and a masked part.',
    '命题的前提明确写作“Assume the noise components are independent and of zero mean”，在此假设下，损失函数关于噪声的期望等于下式。',
])
def test_a_supported_declarative_formula_introduction_keeps_its_colon_citation(tmp_path,quote):
    card=_card(tmp_path,quote)
    claim=quote[:-1]+('：' if '命题' in quote else ':')
    rows=refresh_verified_occurrence_claims(claim+' [1](#evidence)',[card])
    assert len(rows)==1
    assert rows[0]['answer_claim']==claim
    assert rows[0]['evidence_quote']==quote and rows[0]['block_id']==card['block_id']


def test_an_incidental_topic_label_cannot_authorize_a_verified_card(tmp_path):
    quote='We allow spatially correlated noise models and require the ability to sample from the noise distribution.'
    card=_card(tmp_path,quote)
    assert refresh_verified_occurrence_claims('Training observations and additional assumptions: [1](#evidence)',[card])==[]


def test_a_later_supported_fact_is_preferred_to_an_incidental_label(tmp_path):
    quote='We allow spatially correlated noise models and require the ability to sample from the noise distribution.'
    card=_card(tmp_path,quote)
    rows=refresh_verified_occurrence_claims('Training observations and additional assumptions: [1](#evidence)\n\n'+quote+' [1](#evidence)',[card])
    assert len(rows)==1 and rows[0]['answer_claim']==quote


@pytest.mark.parametrize('invalid',['stale','unsupported'])
def test_a_colon_still_requires_a_verified_supported_occurrence(tmp_path,invalid):
    quote='In Equation (6) the image is split by a Bernoulli vector into a visible part and a masked part.'
    card=_card(tmp_path,quote)
    claim=quote[:-1]+':'
    if invalid=='stale':card['anchor_id']='invented'
    else:claim='The network predicts the clean image directly without any noise assumptions:'
    assert refresh_verified_occurrence_claims(claim+' [1](#evidence)',[card])==[]
