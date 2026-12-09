from __future__ import annotations

from kb.source_question_facets import requests_source_facets, source_facet_score


MEASUREMENT = 'Proposition 1 uses two conditions on the measurement: what are unbiasedness and conditional independence here?'
CONDITION = 'We use groups of features whose noise is independent conditional on the true signal to predict one another.'
CAPTION = 'This enables self-supervision when the noise in the data is conditionally independent between sets of dimensions.'
UNBIASED = 'Proposition 1. Suppose x is an unbiased estimator of y, i.e.'
COMPARISON = 'Do these papers justify saying that removing the requirement for paired noisy observations necessarily improves denoising quality? Compare the statistical justification and the stated information trade-off.'
THEORY = 'A property of L2 minimization is that the estimate is unchanged on expectation. Optimal network parameters also remain unchanged if input-conditioned target distributions are replaced with arbitrary distributions that have the same conditional expected values.'


def test_the_stated_conditioning_signal_precedes_a_general_caption():
    assert source_facet_score(MEASUREMENT, UNBIASED) >= source_facet_score(MEASUREMENT, CONDITION) > source_facet_score(MEASUREMENT, CAPTION) > 0


def test_statistical_justification_requests_actual_source_facets():
    assert requests_source_facets(COMPARISON)
    assert source_facet_score(COMPARISON, THEORY) > source_facet_score(COMPARISON, 'Under common circumstances, performance is close or equal to clean-target training.')


def test_a_denied_statistical_result_does_not_gain_priority():
    assert source_facet_score(COMPARISON, THEORY.replace('also remain unchanged', 'do not remain unchanged')) == 0


def test_an_unrelated_question_cannot_promote_the_training_condition():
    assert source_facet_score('What is the upload date?', THEORY) == 0


def test_a_requested_proposition_keeps_its_separately_located_condition(tmp_path):
    from kb.direct_question_evidence import attach_direct_source_evidence, direct_question_evidence_hits
    from kb.paper_guide_answer_selection import _merge_same_source_answer_hits

    source = tmp_path / 'paper.md'
    source.write_text('# Introduction\n\n<!-- kb_page: 1 -->\n\n'+CONDITION+
                      '\n\n<!-- kb_page: 2 -->\n\n'+UNBIASED, encoding='utf8')
    hits = _merge_same_source_answer_hits(direct_question_evidence_hits(source, MEASUREMENT, limit=6))
    primary = hits[0]['meta']['source_passages'][0]
    plan = attach_direct_source_evidence({'slots': [{**primary, 'source_path': str(source),
        'preferred_system': 'system_a', 'evidence_quote': primary['text'], 'candidate_hits': [1]}]}, hits)
    rows = plan['slots'][0]['direct_source_evidence']
    assert any(row['text'] == CONDITION and row['page_start'] == 1 for row in rows)
    assert plan['slots'][0]['page_start'] == 2
