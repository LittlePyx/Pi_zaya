from __future__ import annotations

import pytest

from api.reference_source_projection import reference_question_facet_priority
from api.routers.references import _overlay_refs_payload_with_answer_citations
from kb.source_blocks import load_source_blocks_cached


ASSUMPTIONS = "In this work we make two simple statistical assumptions: ( i ) the signal s is not pixel-wise independent, ( ii ) the noise n is conditionally pixel-wise independent given the signal s ."
BACKGROUND = "Discriminative deep learning methods are trained offline, extracting information from ground truth annotated training sets before they are applied to test data. Their CNN attempts to predict not the clean signal, but instead the noise at every pixel, allowing for the computation of the signal in a subsequent step."
QUESTION = "这种只看周围位置来预测目标位置的办法，对真实信号和噪声分别作了哪两条统计假设？"


@pytest.mark.parametrize('reverse', [False, True])
@pytest.mark.parametrize('prompt', [QUESTION, 'What assumptions are made about signal and noise when predicting the target from surrounding pixels?'])
def test_requested_assumptions_win_over_a_background_prediction_occurrence(tmp_path, monkeypatch, prompt, reverse):
    monkeypatch.setattr('api.routers.references._ref_card_user_locale', lambda _: 'zh')
    path = tmp_path / 'noise2void.en.md'
    path.write_text('<!-- kb_page: 2 -->\n## Introduction\n\n' + ASSUMPTIONS + '\n\n<!-- kb_page: 5 -->\n## Related Work\n\n' + BACKGROUND, encoding='utf8')
    rows = [{**b, 'source_path': str(path), 'source_name': 'noise2void.pdf',
             'evidence_quote': b['raw_text'], 'evidence_source': 'verified_source_excerpt',
             'binding_status': 'grounded'}
            for b in load_source_blocks_cached(path) if b['kind'] == 'paragraph']
    expected = rows[0]
    if reverse:
        rows.reverse()
    result = _overlay_refs_payload_with_answer_citations(store=None, conv_id='noise-premise',
        payload={'1': {'prompt': prompt, 'hits': []}}, answer_citation_state=({1: rows}, set()))
    hit = result['1']['hits'][0]; ui = hit['ui_meta']; primary = ui['primary_evidence']
    assert hit['text'] == primary['snippet'] == ui['reader_open']['snippet'] == ASSUMPTIONS
    assert all(primary[k] == expected[k] for k in ('source_path', 'block_id', 'anchor_id', 'heading_path', 'page_start', 'page_end'))
    assert ui['reader_open']['blockId'] == expected['block_id']
    assert ui['reader_open']['anchorId'] == expected['anchor_id']
    assert '信号' in ui['summary_line'] and '噪声' in ui['summary_line']
    assert len(ui['summary_line']) >= 12 and len(ui['why_line']) >= 12


def test_statistical_priority_does_not_apply_to_a_background_question():
    assert reference_question_facet_priority('How does the related work predict the clean signal from noise?', ASSUMPTIONS) == 0
    assert reference_question_facet_priority(QUESTION, BACKGROUND) == 0


@pytest.mark.parametrize('quote', [
    ASSUMPTIONS.replace('we make', 'we never make'),
    'We do not assume the noise to be pixel-wise independent given the signal.',
])
def test_negated_noise_premises_do_not_gain_statistical_priority(quote):
    assert reference_question_facet_priority(QUESTION, quote) == 0
