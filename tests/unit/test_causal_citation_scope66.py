from __future__ import annotations

from api.citation_display_registry import _citation_claim_context
from api.claim_passage_plan import _supports
from relation_data66 import NEGATIVE,POSITIVE


def _context(text: str, anchor: str = 'new') -> str:
    at=text.index('[1](#'+anchor+')')
    return _citation_claim_context(text,at,at+len('[1](#'+anchor+')'))


def test_trailing_cause_keeps_the_uncited_performance_antecedent():
    row=NEGATIVE['performance_antecedent'];text=row['claim']+' [1](#new)'
    claim=_context(text)
    assert claim.startswith('The blind-spot network')
    assert 'accuracy' in claim
    assert not _supports(claim,row['quote'],row['heading'],row['source'])


def test_an_actual_previous_citation_ends_the_pending_scope():
    text='An unrelated earlier finding [2](#old). The network has less information; since one pixel is removed it can still perform reasonably well [1](#new).'
    claim=_context(text)
    assert 'unrelated' not in claim
    assert claim.startswith('The network has less information')


def test_math_index_content_does_not_end_the_pending_scope():
    text='The output $u[1]$ loses information; since one pixel is removed it can still perform reasonably well [1](#new).'
    assert '$u[1]$' in _context(text)


def test_adjacent_source_citations_share_the_same_causal_scope():
    text='The network has less information; since one pixel is removed it can still perform reasonably well [1](#new) [1](#second).'
    assert _context(text)==_context(text,'second')


def test_source_equation_note_still_names_its_actual_display():
    text='$$E[X|Z]=2E[Y|Z]-Z$$\n\nSource equation [1](#new).'
    assert _context(text)=='$$E[X|Z]=2E[Y|Z]-Z$$'


def test_retrieval_limit_cannot_authorize_the_preceding_dropout_premise():
    row=NEGATIVE['arbitrary_function']
    assert not _supports('这段证据没有说明 dropout 会保证噪声独立或零均值。',row['quote'],row['heading'],row['source'])


def test_causal_scope_does_not_consume_a_heading_on_the_previous_line():
    text='**结论与阅读建议**\n因此它们不声称处理任意相关噪声 [1](#new).'
    assert _context(text).startswith('因此它们')
    assert '结论与阅读建议' not in _context(text)
