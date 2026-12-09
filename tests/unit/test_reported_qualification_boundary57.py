from __future__ import annotations

import pytest

from api.citation_display_registry import _ANSWER_CITATION_LINK_RE,_citation_claim_context
from kb.citation_clause_boundaries import explicit_clause_boundaries


WARNING='注意这里的“期望不变”是 L2 损失下的性质，且论文强调“bar potential numerical issues”（排除潜在数值问题）这一前提 [1](#observation)。'


def test_an_independently_reported_qualification_has_its_own_occurrence_scope():
    marker=next(_ANSWER_CITATION_LINK_RE.finditer(WARNING));claim=_citation_claim_context(WARNING,marker.start(),marker.end())
    assert 'bar potential numerical issues' in claim
    assert 'L2' not in claim and '期望不变' not in claim
    assert len(explicit_clause_boundaries(WARNING))==1


@pytest.mark.parametrize('text',[
    '“'+WARNING+'”',
    '如果'+WARNING,
    '并非'+WARNING,
    '('+WARNING+')',
    '```text\n'+WARNING+'\n```',
])
def test_reported_qualification_does_not_escape_literal_or_conditional_scopes(text):
    assert not explicit_clause_boundaries(text)
