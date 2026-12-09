from __future__ import annotations

import copy
import pytest
from api.claim_passage_plan import _supports
from api.citation_display_registry import _ANSWER_CITATION_LINK_RE
from anonymous_data64 import CLAIM,PARAGRAPH,BAD_QUOTE
from invariance_data63 import ROWS
from test_coordinate_quote_binding63 import _inputs,QUESTION,QUOTE


def test_actual_anonymous_function_exclusion_cannot_use_outside_only_text():
    assert 'invarian' not in CLAIM.lower()
    assert not _supports(CLAIM,BAD_QUOTE,'1. Introduction / J minimizing (1) satisfies','noise2self.pdf')


@pytest.mark.parametrize('quote',[ROWS[0]['evidence_quote'],ROWS[1]['evidence_quote'],
    'For a function f on a measurement x and subset J of its dimensions, the restriction f(x)_J must not depend on x_J.'])
def test_an_anonymous_exclusion_keeps_an_explicit_matching_definition(quote):
    assert _supports(CLAIM,quote,'1. Introduction','noise2self.pdf')


@pytest.mark.parametrize('before,after',[
    ('f(x)_J','f(x)_K'),('f(x)_J','g(x)_J'),('f(x)_J','f(y)_J'),
    ('x_J','x_K'),
])
def test_different_function_argument_or_subset_cannot_borrow_the_definition(before,after):
    assert not _supports(CLAIM.replace(before,after),QUOTE,ROWS[0]['heading_path'],'noise2self.pdf')


@pytest.mark.parametrize('quote',[
    'It is false that f(x)_J does not depend on the value of x_J.',
    'If f(x)_J does not depend on the value of x_J, a special solution might exist.',
    'The value of f(x)_K does not depend on the value of x_K.',
])
def test_a_denied_conditional_or_different_relation_is_not_an_asserted_definition(quote):
    assert not _supports(CLAIM,quote,'1. Introduction','noise2self.pdf')


def test_anonymous_positive_dependency_in_another_domain_is_not_a_J_invariance_claim():
    fact='The value of f(x)_J depends directly on the value of x_J.'
    assert _supports(fact,fact,'Technical definition','paper.pdf')


def test_actual_message_rebinds_the_anonymous_occurrence_to_its_explicit_definition(tmp_path,monkeypatch):
    from api import chat_render
    rec,pack,rows=_inputs(tmp_path)
    paragraph=_ANSWER_CITATION_LINK_RE.sub('[1]',PARAGRAPH)
    rec['content']=paragraph+'\n\nSource-grounded detail: "'+QUOTE+'" [1].'
    monkeypatch.setattr('ui.refs_renderer._is_temp_source_path',lambda _p:False)
    monkeypatch.setattr('ui.refs_renderer._load_reference_index_cached',lambda:{})
    monkeypatch.setattr(chat_render,'_effective_reference_render_pack',lambda value:value)
    monkeypatch.setattr(chat_render,'_answer_aligned_reference_render_pack',lambda value,*args:value)
    monkeypatch.setattr(chat_render,'_effective_citation_render_locale',lambda value:'en')
    before=copy.deepcopy((rec,pack))
    for _ in range(2):
        out=chat_render.enrich_messages_with_reference_render([{'id':1,'role':'user','content':QUESTION},rec],{1:pack},conv_id='anonymous-coordinate')[-1]
        first=next(_ANSWER_CITATION_LINK_RE.finditer(out['rendered_body']))
        card=next(c for c in out['cite_details'] if c['anchor']==first[2])
        assert card['block_id']==rows[0]['block_id']
        assert card['evidence_quote']==QUOTE and 'does not depend' in card['card_evidence']
    assert (rec,pack)==before
