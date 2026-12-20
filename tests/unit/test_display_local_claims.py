"""Display literal comparative claims and keep hardware counts attached to the processor."""
from __future__ import annotations

import pytest

from kb.chinese_answer_slots import answer_slots
from kb.evidence_method_display import prefer_visible_method

_DEVICE_QUERY = "训练使用几块什么型号的 GPU？优化器参数是多少？推理时间是多少？"
_WEIGHT_QUERY = "训练时怎样调整不同图像像素的预测误差权重？优化器参数是多少？推理时间是多少？"
_WEIGHTS = "Prediction errors for bright image pixels are weighted 4 times more than those for dark image pixels."


@pytest.mark.parametrize("bad", [
    "We train using a machine with an A100 GPU and two batches per update.",
    "We train using two A100 CPUs with an additional GPU for validation.",
    "We train the network on 2 T600 GPU for this experiment.",
    "We train on a single T600 GPUs for this experiment.",
    "We train using two 80 GB GPUs for this experiment.",
    "We train using two 80GB GPUs for this experiment.",
    "We train on 24 GB of memory using T600 GPUs.",
    "We train on 2 GB 100 GPUs for this experiment.",
    "We train on two GPUs using a T600 model.",
    "We train with two batches per step on T600 GPUs.",
    "We train the model, then test on two T600 GPUs.",
    "We train on four A100 GPUs and evaluate on two T600 GPUs.",
    "We pretrain on two T600 GPUs and compare results.",
    "We did not train on two T600 GPUs for this experiment.",
])
def test_count_model_and_kind_belong_to_the_same_device(bad):
    slot = next(s for s in answer_slots(_DEVICE_QUERY) if "GPU" in s.text)
    assert slot.matches("We train using a machine with two NVIDIA GeForce RTX 4080 GPUs.")
    assert slot.matches("We train the model on 4 A100 80 GB GPUs.")
    assert slot.matches("We train the model on one T600 GPU for all experiments.")
    assert not slot.matches(bad)


def _shown(prompt, extra, *, context="Further details are given in our supplementary material.", raw=None):
    texts = [
        "We report the main experimental protocol in the next section.",
        "The initial learning rate is fixed at 0.002 for all experiments.",
        "The training batch size is set to 32 for all experiments.",
        context, extra,
    ]
    hits = [{"text": s, "meta": {"source_path": "example.md", "page_start": i, "page_end": i}}
            for i, s in enumerate(texts, 1)]
    if raw is not None:
        hits[-1]["text"] = raw
    shown = prefer_visible_method(prompt, hits, list(enumerate(hits[:4], 1)),
                                  lambda h: texts[h["meta"]["page_start"] - 1].rstrip("."))
    return [i for i, _ in shown]


def test_literal_weight_comparison_requires_a_complete_bound_claim():
    assert _shown(_WEIGHT_QUERY, _WEIGHTS) == [1, 2, 3, 5]
    assert _shown(_WEIGHT_QUERY, _WEIGHTS, raw=_WEIGHTS.rstrip(".")) == [1, 2, 3, 4]
    assert _shown(_WEIGHT_QUERY, _WEIGHTS.replace("are weighted", "are not weighted")) == [1, 2, 3, 4]
    assert _shown(_WEIGHT_QUERY, "Classes are weighted 4 times more than other classes.") == [1, 2, 3, 4]


def test_named_comparison_may_replace_only_a_weak_shared_context():
    query = "在增强区域显著性方面，本文方法与 Orchid 的效果和真实感有什么差别？初始学习率是多少？训练批次如何设置？"
    old = "We enhance the salient region in the image."
    extra = "Orchid amplifies saliency in image regions, and we achieve similar performance with higher realism."
    assert _shown(query, extra, context=old) == [1, 2, 3, 5]
    assert _shown(query, extra, context=old[:-1] + " by 15%.") == [1, 2, 3, 4]


@pytest.mark.parametrize("separator", [", whereas we ", " and ", "; we "])
def test_device_count_cannot_borrow_the_subject_of_an_earlier_clause(separator):
    query = "Alpha 训练使用几块 GPU？实验使用什么优化器？Zeta 的模型如何评价？"
    slot = next(s for s in answer_slots(query) if "GPU" in s.text)
    assert slot.matches("We trained Alpha on two V100 GPUs for this experiment.")
    assert not slot.matches("We trained Alpha on a workstation" + separator + "trained Zeta on two V100 GPUs.")
