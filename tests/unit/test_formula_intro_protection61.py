from __future__ import annotations

import copy
import pytest
from kb.theory_evidence import protect_source_equations,drop_conflicting_source_equations
from test_declared_equation_plan61 import FORMULA,EQUATION,OPERATION


def test_the_actual_introductory_words_cannot_hide_a_supplied_formula_from_protection():
    hits=[{'text':OPERATION,'meta':{'citation_plan_full_evidence_quote':OPERATION+'\n\n'+EQUATION}}]
    before=copy.deepcopy(hits)
    protected,mapping=protect_source_equations('The correction is:\n\n'+FORMULA,hits)
    assert len(mapping)==1 and 'source_equation_0' in protected
    assert FORMULA in mapping[next(iter(mapping))]
    assert 'Source equation [1]' in mapping[next(iter(mapping))]
    assert hits==before


@pytest.mark.parametrize('altered',[
    '$$E[X|Z]=2E[Y|Z]+Z$$',
    '$$E[X|Z]=3E[Y|Z]-Z$$',
    '$$E[X|Z]=2E[Y|Z]-Z\\tag{999}$$',
])
def test_an_altered_source_formula_cannot_gain_a_protection_token(altered):
    hits=[{'text':EQUATION}]
    protected,mapping=protect_source_equations(altered,hits)
    assert mapping=={} and protected==altered


def test_a_changed_formula_with_the_same_source_subject_is_removed_after_the_intro_is_read():
    altered='$$E[X|Z]=2E[Y|Z]+Z$$'
    hits=[{'text':EQUATION}]
    result,removed=drop_conflicting_source_equations(altered,hits)
    assert altered in removed and altered not in result
