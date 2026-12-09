from __future__ import annotations

import pytest

from api.citation_display_registry import remap_system_a_citations_for_display
from kb.source_blocks import load_source_blocks_cached


def _inputs(tmp_path):
    quote = 'The noise components are conditionally independent given the clean signal.'
    rows = []
    for name in ('first', 'second'):
        source = tmp_path / (name + '.md')
        source.write_text('# Paper\n\n<!-- kb_page: 2 -->\n\n' + quote, encoding='utf8')
        block = next(b for b in load_source_blocks_cached(source) if b['kind'] == 'paragraph')
        rows.append({**block, 'source_path': str(source), 'source_name': name + '.pdf',
                     'anchor': name, 'num': len(rows) + 1, 'citation_route': 'system_a',
                     'evidence_source': 'verified_source_excerpt', 'evidence_quote': quote})
    plan = {'slots': [{**r, 'preferred_system': 'system_a'} for r in rows],
            'per_paragraph_budget': {'system_a': 2}}
    return quote, rows, plan


@pytest.mark.parametrize('claim', [
    'Both papers require conditionally independent noise given the clean signal.',
    '两篇论文都要求噪声在给定干净信号的条件下相互独立。',
])
def test_collective_statement_reuses_both_provided_verified_sources(tmp_path, claim):
    quote, rows, plan = _inputs(tmp_path)
    body = claim + ' [1](#first)\n\n' + quote + ' [2](#second)'
    rendered, cards, _ = remap_system_a_citations_for_display(body, rows, citation_plan=plan)
    assert '[1](#first) [2](#second)' in rendered.split('\n\n')[0]
    assert {c['block_id'] for c in cards} == {r['block_id'] for r in rows}
    assert all(c['evidence_quote'] == quote for c in cards)
    assert remap_system_a_citations_for_display(rendered, cards, citation_plan=plan)[0] == rendered


@pytest.mark.parametrize('invalid', ['stale', 'unsupported', 'unverified'])
def test_one_paper_cannot_authorize_a_collective_claim(tmp_path, invalid):
    quote, rows, plan = _inputs(tmp_path)
    if invalid == 'stale':
        rows[1]['anchor_id'] = 'invented'
    elif invalid == 'unverified':
        rows[1]['evidence_source'] = 'retrieved_chunk'
    else:
        source = tmp_path / 'unsupported.md'
        unsupported = 'This study evaluates a network on several images without making statistical assumptions.'
        source.write_text('# Paper\n\n<!-- kb_page: 2 -->\n\n' + unsupported, encoding='utf8')
        block = next(b for b in load_source_blocks_cached(source) if b['kind'] == 'paragraph')
        rows[1] = {**rows[1], **block, 'source_path': str(source), 'evidence_quote': unsupported}
        plan['slots'][1] = {**rows[1], 'preferred_system': 'system_a'}
    body = 'Both papers require conditionally independent noise given the clean signal. [1](#first)\n\n' + quote + ' [2](#second)'
    rendered, _, _ = remap_system_a_citations_for_display(body, rows, citation_plan=plan)
    assert '](#' not in rendered.split('\n\n')[0]


@pytest.mark.parametrize('limit', ['budget', 'ambiguous', 'absent'])
def test_collective_completion_never_expands_an_undeclared_scope_or_budget(tmp_path, limit):
    quote, rows, plan = _inputs(tmp_path)
    if limit == 'budget':
        plan['per_paragraph_budget']['system_a'] = 1
    elif limit == 'ambiguous':
        plan['slots'].append({'source_path': str(tmp_path / 'third.md'), 'preferred_system': 'system_a'})
    else:
        plan = None
    body = 'Both papers require conditionally independent noise given the clean signal. [1](#first)\n\n' + quote + ' [2](#second)'
    rendered, _, _ = remap_system_a_citations_for_display(body, rows, citation_plan=plan)
    assert '[2](#second)' not in rendered.split('\n\n')[0]


def test_a_correct_pair_and_code_examples_are_unchanged(tmp_path):
    quote, rows, plan = _inputs(tmp_path)
    body = 'Both papers require conditionally independent noise given the clean signal. [1](#first) [2](#second)'
    assert remap_system_a_citations_for_display(body, rows, citation_plan=plan)[0] == body


def test_multiple_collective_sentences_share_the_original_paragraph_budget(tmp_path):
    quote, rows, plan = _inputs(tmp_path)
    plan['per_paragraph_budget']['system_a'] = 3
    assertion = 'Both papers require conditionally independent noise given the clean signal. [1](#first)'
    body = assertion + ' ' + assertion + '\n\n' + quote + ' [2](#second)'
    rendered, _, _ = remap_system_a_citations_for_display(body, rows, citation_plan=plan)
    assert rendered.split('\n\n')[0].count('](#') <= 3
    assert rendered.split('\n\n')[0].count('[2](#second)') == 1
    body = '`Both papers require conditionally independent noise given the clean signal. [1](#first)`\n\n' + quote + ' [2](#second)'
    assert remap_system_a_citations_for_display(body, rows, citation_plan=plan)[0] == body
