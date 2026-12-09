from __future__ import annotations

from api.reference_card_copy import build_grounded_ref_why_line, build_localized_ref_summary_line
from api.source_relation_copy import source_relation_copy


SELF = 'Taking one step further, this paper proposes a self-supervised learning method which only uses the input noisy image itself for training. In the proposed method, the network is trained with dropout on the pairs of Bernoulli-sampled instances of the input image.'


def test_single_image_training_cannot_become_single_pixel_imaging_copy():
    why = build_grounded_ref_why_line(prefer_zh=True, focus_terms=[], heading_path='Abstract', summary_line=SELF)
    assert '单像素成像' not in why
    summary = build_localized_ref_summary_line(prefer_zh=True, evidence_text=SELF + ' The self-supervised network does not need ground-truth images.')
    assert '单像素成像' not in summary


def test_explicit_single_pixel_imaging_retains_its_domain_specific_copy():
    text = 'We propose a self-supervised network for single-pixel imaging without ground truth at low sampling rates.'
    why = build_grounded_ref_why_line(prefer_zh=True, focus_terms=[], heading_path='Method', summary_line=text)
    summary = build_localized_ref_summary_line(prefer_zh=True, evidence_text=text)
    assert '单像素成像' in why and '单像素成像' in summary


def test_complete_single_image_training_and_averaging_copy_uses_only_stated_relations():
    text = SELF + ' The result is estimated by averaging the predictions generated from multiple instances of the trained model with dropout.'
    copy = source_relation_copy(text)
    assert copy and '伯努利采样' in copy[0] and '取平均' in copy[1]
    assert '单像素成像' not in ''.join(copy)
    assert source_relation_copy(SELF) is None
    assert source_relation_copy(text.replace('trained with dropout', 'not trained with dropout')) is None
