from __future__ import annotations

import pytest

from api.citation_display_registry import remap_system_a_citations_for_display
from tests.unit.test_collective_citations47 import _inputs


def _body(quote):
    return ('Both papers require conditionally independent noise given the clean signal, '
            'therefore this is a statistical restriction; ' + quote + ' [1](#first)\n\n' + quote + ' [2](#second)')


def test_joint_premise_gets_the_verified_pair_within_the_original_budget(tmp_path):
    quote, rows, plan = _inputs(tmp_path)
    body = _body(quote)
    rendered, cards, _ = remap_system_a_citations_for_display(body, rows, citation_plan=plan)
    first = rendered.split('\n\n')[0]
    assert 'signal [1](#first) [2](#second),' in first
    assert first.count('](#') == 2
    assert remap_system_a_citations_for_display(rendered, cards, citation_plan=plan)[0] == rendered


@pytest.mark.parametrize('invalid', ['budget', 'stale', 'scope'])
def test_a_premise_cannot_expand_the_budget_scope_or_stale_source(tmp_path, invalid):
    quote, rows, plan = _inputs(tmp_path)
    if invalid == 'budget':
        plan['per_paragraph_budget']['system_a'] = 1
    elif invalid == 'stale':
        rows[1]['anchor_id'] = 'invented'
    else:
        plan['slots'].append({'preferred_system': 'system_a', 'source_path': str(tmp_path/'third.md')})
    rendered, _, _ = remap_system_a_citations_for_display(_body(quote), rows, citation_plan=plan)
    assert 'signal [1](#first) [2](#second),' not in rendered.split('\n\n')[0]


def test_a_coded_collective_premise_is_unchanged(tmp_path):
    quote, rows, plan = _inputs(tmp_path)
    body = '`' + _body(quote).split('\n\n')[0] + '`\n\n' + quote + ' [2](#second)'
    assert remap_system_a_citations_for_display(body, rows, citation_plan=plan)[0] == body
