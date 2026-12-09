from __future__ import annotations

import pytest
from kb.theory_evidence import literal_display_equation_covered

FORMULA='$$E[X|Z]=2E[Y|Z]-Z$$'


@pytest.mark.parametrize('claim',[
    '$$E[X|Z]=2E[Y|Z]+Z$$',
    '$$E[X|Z]=3E[Y|Z]-Z$$',
    '$$E[Y|Z]=2E[X|Z]-Z$$',
    '$$E[X|Y]=2E[Y|Z]-Z$$',
    '$$E[X|Z]=2E[Y|Z]-Z^2$$',
    '$$E[X|Z]=2E[Y|Z]-Z+1$$',
    '$$E[X|Z]=2E[Y|Z]-Z\\tag{999}$$',
    'The method needs no noise model. '+FORMULA,
    FORMULA+' Therefore the noise is independent of the input.',
])
def test_a_literal_formula_cannot_change_its_operators_variables_labels_or_assert_extra_prose(claim):
    assert not literal_display_equation_covered(claim,FORMULA)


@pytest.mark.parametrize('source',[
    '$$It is false that E[X|Z]=2E[Y|Z]-Z$$',
    'This identity is false: '+FORMULA,
    'The following equation is incorrect: '+FORMULA,
    'E[X|Z]=2E[Y|Z]-Z',
    '$$Q+E[X|Z]=2E[Y|Z]-Z$$',
    '$$E[X|Z]=2E[Y|Z]-Z+Q$$',
])
def test_an_unprovided_partial_or_denied_display_cannot_grant_literal_formula_support(source):
    assert not literal_display_equation_covered(FORMULA,source)


def test_only_cosmetic_math_formatting_changes_are_allowed():
    assert literal_display_equation_covered('$$\\mathbb{E}[X\\mid Z]=2E[Y|Z]-Z$$',FORMULA)
