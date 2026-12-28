"""Intra-question references cannot borrow a subject from another question."""
from __future__ import annotations

from itertools import permutations

import pytest

from kb.evidence_questions import complete_questions


def _orders(clause):
    return permutations((clause, "训练时使用多少样本", "基准数据集上的误差是多少"))


@pytest.mark.parametrize("clause", [
    "输入子带先经过哪种滤波，再怎样处理其余三个子带",
    "先训练表示网络，再训练分类网络，精度如何变化",
    "先用相机校准输入图像，是否会影响测量结果",
    "这个图像分割模型的 ResNet 编码器有几层",
    "第二阶段训练时如何采样",
    "再采样模块如何插值",
    "数据按什么顺序划分训练集和验证集",
])
def test_procedure_keeps_original_questions_and_conditions(clause):
    for order in _orders(clause):
        parts = complete_questions("？".join(order) + "？")
        assert tuple(p.text for p in parts) == order
        assert not any(p.context for p in parts)


@pytest.mark.parametrize("clause", [
    "如何处理其余三个模型", "其余数据用什么算法", "这个模型如何训练",
    "先训练该网络，再训练分类模型，指标是多少", "再训练它多久",
    "先用哪些数据，再回答模型精度", "第二个问题是批量多少", "这个实验用了什么设备",
    "按什么顺序回答训练和验证问题", "先训练网络，再问它的结果",
    "先问精度再问误差", "第一阶段训练时如何用上述数据",
])
def test_ordering_or_cross_question_reference_still_abstains(clause):
    for order in _orders(clause):
        assert not complete_questions("？".join(order) + "？")


def test_antecedent_cannot_cross_question_boundary():
    assert not complete_questions("如何拆分子带？如何处理其余三个子带？误差有多大？")
