"""Method previews should preserve the literal explanation and nearby requested values."""
from __future__ import annotations

from itertools import permutations

import pytest

from kb.agent.excerpt_windows import ExcerptFocus

_QUESTIONS = ["Nova 的网络结构和预测目标是什么？", "训练时批量和学习率是多少？", "如何划分评估数据集？"]
_PURPOSE = "We introduce a network called Nova that is designed to reconstruct missing image features."
_MENTION = "We employ a three-layer network Nova to process feature maps in a network of 4 layers."
_SETTING = "We set the batch size to 32 and the learning rate to 0.005 during training."


def test_prefer_declared_purpose_to_repeated_network_terms_for_all_orders():
    for order in permutations(_QUESTIONS):
        focus = ExcerptFocus("".join(order))
        text = _MENTION + " " + _PURPOSE
        assert focus.select(text, set(), same_page=True)["local_evidence_excerpt"] == _PURPOSE


def test_method_does_not_erase_adjacent_requested_setting_or_cross_page_marker():
    focus = ExcerptFocus("".join(_QUESTIONS))
    text = _PURPOSE + " " + _SETTING
    assert focus.select(text, set(), same_page=True)["local_evidence_excerpt"] == text
    assert focus.select(text, set(), same_page=False)["local_evidence_excerpt"] == _SETTING
    marked = _PURPOSE + "\n<!-- kb_page: 3 -->\n" + _SETTING
    assert focus.select(marked, set(), same_page=True)["local_evidence_excerpt"] in {_PURPOSE, _SETTING}


@pytest.mark.parametrize("clipped", [(False, False), (True, False), (False, True)])
def test_method_bonus_is_local_to_the_relevant_question_and_requires_a_full_sentence(clipped):
    focus = ExcerptFocus("".join(_QUESTIONS))
    sentence = _PURPOSE
    before, after = [focus._sentence(sentence, 0, len(sentence), set(), clipped, same_page=single).scores
                     for single in (False, True)]
    assert after[1:] == before[1:]
    if any(clipped):
        assert after == before
    else:
        assert after[0] > before[0]


def test_subjects_do_not_leak_between_method_and_setting():
    focus = ExcerptFocus("".join(_QUESTIONS))
    sentence = _PURPOSE.replace("Nova", "Sable")
    original, local = [focus._sentence(sentence, 0, len(sentence), set(), (False, False), same_page=single)
                       for single in (False, True)]
    assert local == original


@pytest.mark.parametrize(("phase", "verb"), [("预训练", "pretrain"), ("微调", "fine-tune")])
def test_named_training_action_beats_a_general_model_description(phase, verb):
    prompt = f"{phase} Nova 时用什么图像提取纹理特征？学习率是多少？评估指标是什么？"
    focus = ExcerptFocus(prompt)
    mention = "We propose Nova to extract texture features from high-resolution images."
    action = f"We {verb} Nova on color images for texture recognition."
    text = mention + "\n\n" + action
    assert focus.select(text, set(), same_page=True)["local_evidence_excerpt"] == action
