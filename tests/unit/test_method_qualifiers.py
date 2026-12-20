"""Chinese method qualifiers stay within a single independent request."""
from __future__ import annotations

import pytest

from kb.chinese_method_evidence import method_targets
from kb.evidence_questions import question_parts

_TAIL = "训练批量是多少？指标是什么？"


def test_initialization_does_not_make_the_network_an_initial_baseline():
    prompt = "Nova 的图结构如何初始化？" + _TAIL
    target, = method_targets(prompt)
    assert target.score("We construct the graph for Nova with randomly initialized edge weights.") >= 5
    strict, = method_targets("训练 Nova 时，作者如何初始化网络？" + _TAIL)
    assert strict.score("We design a network for Nova and initialize the layers randomly.") == 0


def test_comma_keeps_the_subject_and_training_phase_on_the_action_part():
    prompt = "在预训练 Nova 时，作者如何融合颜色和纹理？" + _TAIL
    target, = method_targets(prompt)
    assert question_parts(prompt).index(target.part) == 1
    sentence = "We pretrain Nova to combine color and texture in one representation."
    assert target.score(sentence) >= 5
    assert not target.score(sentence.replace("Nova", "Vega"))
    assert not target.score(sentence.replace("pretrain", "fine-tune"))


@pytest.mark.parametrize("separator", ["？", "；", ";", "。"])
def test_separate_requests_do_not_share_subjects_or_conditions(separator):
    prompt = "在预训练 Nova 时" + separator + "作者如何融合颜色和纹理？" + _TAIL
    target, = method_targets(prompt)
    assert not target.names and not target.conditions
    assert target.score("We design a network to combine color and texture across views.") >= 5


def test_two_questions_joined_by_comma_keep_separate_subjects():
    prompt = "Nova 为什么使用注意力，作者怎样融合颜色和纹理？" + _TAIL
    first, second = method_targets(prompt)
    assert first.names and not second.names


def test_trainable_parameter_property_does_not_require_training_stage():
    prompt = "为减少可训练参数，作者如何调整网络结构？" + _TAIL
    target, = method_targets(prompt)
    assert target.score("We design a smaller network to reduce the number of trainable parameters.") >= 5
    assert question_parts(prompt).index(target.part) == 1
