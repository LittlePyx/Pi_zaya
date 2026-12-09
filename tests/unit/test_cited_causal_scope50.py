from __future__ import annotations

from kb.citation_sentences import citation_sentence_context, citation_sentence_spans


def test_cited_premise_does_not_borrow_its_following_consequence():
    text = 'Both papers require conditionally independent noise [1] [2], therefore arbitrary correlated noise is excluded.'
    at = text.index('[1]')
    assert citation_sentence_context(text, at, at + 3) == 'Both papers require conditionally independent noise [1] [2],'


def test_uncited_causal_assertion_keeps_its_original_scope():
    text = 'Both papers require conditionally independent noise, therefore arbitrary correlated noise is excluded.'
    assert len(citation_sentence_spans(text)) == 1


def test_a_cited_conditional_premise_cannot_become_an_independent_assertion():
    text = 'If the noise were independent [1], therefore this hypothetical method would apply.'
    at = text.index('[1]')
    assert 'hypothetical' in citation_sentence_context(text, at, at + 3)


def test_literal_code_does_not_gain_a_causal_claim_boundary():
    text = '`Both papers require independent noise [1], therefore they work.`'
    assert len(citation_sentence_spans(text)) == 1
