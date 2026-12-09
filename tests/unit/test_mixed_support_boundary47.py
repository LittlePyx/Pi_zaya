from __future__ import annotations

import pytest

from kb.citation_sentences import citation_sentence_context
from kb.paper_guide_grounding_runtime import _resolve_paper_guide_support_markers
from kb.source_blocks import load_source_blocks_cached


def _slot(tmp_path):
    source=tmp_path/'paper.md';quote='Proposition 1. Suppose x is an unbiased estimator of y, i.e.'
    source.write_text('# Paper\n\n<!-- kb_page: 2 -->\n\n'+quote,encoding='utf8')
    block=next(b for b in load_source_blocks_cached(source) if b['kind']=='paragraph')
    return {**block,'source_path':str(source),'source_name':'paper.pdf','support_id':'DOC-1','doc_idx':1,'sid':'SID-1','snippet':quote,'evidence_atom_text':quote,'locate_anchor':quote,'cite_policy':'locate_only','evidence_selection_reason':'citation_plan_support_bridge'}


@pytest.mark.parametrize('marker_position',['before_period','after_period'])
def test_an_independent_evidence_gap_does_not_discard_the_factual_support_occurrence(tmp_path,marker_position):
    premise='Proposition 1 opens with the assumption that $x$ is an unbiased estimator of $y$'
    marked=premise+' [[SUPPORT:DOC-1]].' if marker_position=='before_period' else premise+'. [[SUPPORT:DOC-1]]'
    boundary='The retrieved passage does not show the explicit expectation form; that exact equation is not present in the retrieved context.'
    answer,rows=_resolve_paper_guide_support_markers(marked+' '+boundary,support_slots=[_slot(tmp_path)],prompt_family='theory')
    assert premise in answer and boundary in answer
    assert len(rows)==1
    assert 'unbiased estimator' in rows[0]['segment_text']
    assert 'retrieved' not in rows[0]['segment_text']
    assert rows[0]['segment_text']==premise+'.'


def test_a_routing_marker_after_a_period_belongs_to_the_preceding_sentence():
    text='The measurement is unbiased. [[SUPPORT:DOC-1]] The retrieved passage has no explicit equation.'
    start=text.index('[[SUPPORT:');end=text.index(']]',start)+2
    assert citation_sentence_context(text,start,end)=='The measurement is unbiased. [[SUPPORT:DOC-1]]'


def test_a_pure_retrieval_boundary_still_cannot_receive_source_support(tmp_path):
    text='The retrieved context does not explicitly provide this equation. [[SUPPORT:DOC-1]]'
    answer,rows=_resolve_paper_guide_support_markers(text,support_slots=[_slot(tmp_path)],prompt_family='theory')
    assert '[[CITE:' not in answer and not rows
