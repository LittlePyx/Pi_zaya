from __future__ import annotations

import pytest

from api.source_relation_copy import source_relation_copy


OBSERVED = (
    'Such networks are typically trained using pairs of inputs and ground-truth target outputs, '
    'but there also exist training al- gorithms which remove the need for ground-truth targets. '
    'In the standard formulation of the image denoising task, a network takes as input a noisy '
    'image, and produces an estimate of the corresponding clean image. A loss function compares '
    'this estimate to the true clean image, providing a supervised learning signal which is used '
    'to update the weights of the network. However, there exist many domains in which it is '
    'difficult or impossible to collect true clean images, due to limitations of imaging technology, '
    'limited illumination, or a variety of other reasons. In such cases, we would like to be able '
    'to train a network to perform denoising without it ever having access to a clean image. '
    'We propose a training algorithm which requires only a single noisy realization of each '
    'training image, no clean im- ages, and a statistical model of the noise distribution.'
)
SENTENCE = OBSERVED[OBSERVED.index('We propose'):]


@pytest.mark.parametrize('quote', [OBSERVED, SENTENCE.replace('im- ages', 'images')])
def test_complete_observation_and_model_requirements_get_complementary_localized_copy(quote):
    copy = source_relation_copy(quote)
    assert copy is not None
    summary, why = copy
    assert len(summary) >= 14 and len(why) >= 14 and summary != why
    assert '一份' in summary and '干净' in summary and '统计模型' in summary
    assert '采样' not in summary
    assert '另' in why and '采样' in why


@pytest.mark.parametrize('quote', [
    SENTENCE.replace('We propose', 'We do not propose'),
    SENTENCE.replace('requires only', 'does not require only'),
    SENTENCE.replace('a single noisy realization', 'two noisy realizations'),
    SENTENCE.replace(', no clean im- ages', ''),
    SENTENCE.replace('and a statistical model', 'but no statistical model'),
    'Single noisy realization, no clean images and a statistical noise model / Introduction',
    'A training algorithm requires only a single noisy realization. No clean images were evaluated. We discuss a statistical model of the noise distribution.',
])
def test_incomplete_denied_or_title_only_relations_do_not_gain_the_complete_training_copy(quote):
    assert source_relation_copy(quote) is None


def test_actual_projected_intro_passage_keeps_copy_and_its_own_exact_physical_quote(tmp_path, monkeypatch):
    from api.routers import references
    from api.reference_card_quality import ref_card_hit_quality
    from kb.source_blocks import load_source_blocks_cached

    path = tmp_path / 'Noisier2Noise.md'
    path.write_text('# Introduction\n\n<!-- kb_page: 1 -->\n\n' + OBSERVED, encoding='utf8')
    block = next(b for b in load_source_blocks_cached(path) if b['kind'] == 'paragraph')
    detail = {**block, 'source_path': str(path), 'source_name': 'Noisier2Noise.pdf',
              'evidence_quote': OBSERVED, 'evidence_source': 'verified_source_excerpt',
              'binding_status': 'grounded', 'answer_claim': '每张训练图像只需一份含噪观测，仍需噪声模型。'}
    monkeypatch.setattr(references, '_ref_card_user_locale', lambda _prompt: 'zh')
    result = references._overlay_refs_payload_with_answer_citations(
        store=object(), conv_id='conv', answer_citation_state=({69: [detail]}, set()),
        payload={69: {'prompt': '不需要干净或配对图像是否也不需要噪声模型？',
                      'render_status': 'fast', 'hits': []}},
    )
    hit = result[69]['hits'][0]
    ui = hit['ui_meta']
    assert ref_card_hit_quality(hit)['ok']
    assert '统计模型' in ui['summary_line'] and ui['summary_line'] != ui['why_line']
    assert ui['primary_evidence']['snippet'] == OBSERVED
    for field in ('block_id', 'anchor_id', 'page_start', 'page_end'):
        assert ui['primary_evidence'][field] == block[field]
    assert path.read_text('utf8').endswith(OBSERVED)
