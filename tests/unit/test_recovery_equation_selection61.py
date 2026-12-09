from __future__ import annotations

from kb.requested_core_evidence import requested_core_score
from context_data61 import EQUATION,MEAN36


def test_the_recovery_question_selects_its_actual_conditional_mean_equation():
    assert requested_core_score('In standard Noisier2Noise, why must the output be doubled and its input subtracted?',EQUATION['raw_text'])==26


def test_output_quantity_question_selects_the_actual_conditional_prediction_statement():
    assert requested_core_score('In Noisier2Noise, what does the network output estimate and why is correction needed?',MEAN36['raw_text'])==26


def test_a_conditional_other_variant_does_not_replace_the_standard_recovery_identity():
    quote='$$When alpha=1, this reduces to E[X|Z]=2E[Y|Z]-Z$$'
    assert requested_core_score('Why must Noisier2Noise double the output for correction?',quote)==0


def test_unrelated_questions_or_denials_do_not_gain_equation_priority():
    assert requested_core_score('What training images does Self2Self use?',EQUATION['raw_text'])==0
    assert requested_core_score('Why must Noisier2Noise double the output for correction?','It is false that '+EQUATION['raw_text'])==0
