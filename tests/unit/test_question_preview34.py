"""Only a unique direct statement can replace a weaker whole-question preview."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.companion_passages import companion_passages

_BACKGROUND = "We compare several approaches on a validation dataset."
_TAIL = ("评测时的误差范围是多少？", "验证集包含哪些样本？")
_METHOD = "Nova 如何设计 Atlas 的特征网络？"
_CLAIM = "We design the feature network of Nova to support Atlas on a range of inputs."


def _hits(sentence, *, old=_BACKGROUND, **meta):
    return [
        {"score": 0.08, "text": old + " " + sentence,
         "meta": {"source_path": "paper.md", "chunk_id": "1", "page_start": 2, "page_end": 2,
                  "local_evidence_excerpt": old, **meta}},
        {"score": 0.04, "text": "We include additional validation data.",
         "meta": {"source_path": "paper.md", "chunk_id": "2", "page_start": 3, "page_end": 3,
                  "local_evidence_excerpt": "We include additional validation data."}},
    ]


@pytest.mark.parametrize(("prompt", "claim"), [
    (_METHOD, _CLAIM),
    ("如何选取 XYZ 数据并定义变量 ξ？", "We select the highest XYZ values and define the threshold ξ."),
    ("为什么选择 Nova 作为优化器？", "We adopt Nova as our optimizer because it uses less memory."),
    ("训练时随机裁剪多少个图块，尺寸是多少？", "In training, we crop 12 patches of size 160 × 160 per sample."),
    ("Nova 在 VISTA 上的哪些指标优于基线？", "Nova performs better than the baseline on all metrics on VISTA."),
])
def test_complete_question_same_chunk_all_orders(prompt, claim):
    hits = _hits(claim)
    original = deepcopy(hits)
    for order in permutations([prompt, *_TAIL]):
        after = companion_passages("".join(order), hits, current_paper=True)
        assert hits == original and len(after) == len(hits)
        assert after[1] == hits[1]
        assert after[0] == {**hits[0], "meta": {**hits[0]["meta"], "local_evidence_excerpt": claim}}


@pytest.mark.parametrize("hits", [
    _hits(_CLAIM, page_end=3),
    _hits(_CLAIM, evidence_ready=False),
    _hits(_CLAIM, local_table_row=True),
    _hits(_CLAIM, local_phrase_match=True),
    _hits(_CLAIM, citation_plan_evidence_quote=_BACKGROUND),
    _hits(_CLAIM, old="Validation samples may not represent all tasks."),
    _hits(_CLAIM[:-1]),
    _hits(_CLAIM.replace("Atlas", "Atlas-X")),
    _hits(_CLAIM.replace("We design", "We may design")),
    _hits(_CLAIM.replace("We design", "We do not design")),
    _hits(_CLAIM + " " + _CLAIM.replace("design", "adopt")),
    _hits("We design the feature network of Nova. Atlas is shown separately."),
])
def test_reject_unbound_or_ambiguous_preview(hits):
    assert companion_passages(_METHOD + "".join(_TAIL), hits, current_paper=True) == hits


@pytest.mark.parametrize(("prompt", "claim"), [
    ("如何选取 XYZ 数据并定义变量 ξ？", "We select the highest XYZ values and define the threshold Ξ."),
    ("为什么选择 Nova 作为优化器？", "We adopt Nova as our optimizer in this experiment."),
    ("训练时随机裁剪多少个图块，尺寸是多少？", "In testing, we crop 12 patches of size 160 × 160 per sample."),
    ("训练时随机裁剪多少个图块，尺寸是多少？", "In training, we crop 12 patches and the inputs are 160 × 160."),
    ("Nova 在 VISTA 上的哪些指标优于基线？", "Nova performs better than the baseline on all metrics on CAM."),
])
def test_reject_other_conditions_and_missing_relation(prompt, claim):
    hits = _hits(claim)
    assert companion_passages(prompt + "".join(_TAIL), hits, current_paper=True) == hits


def test_only_offline_current_paper_and_three_complete_questions():
    hits = _hits(_CLAIM)
    text = _METHOD + "".join(_TAIL)
    for scope in ({}, {"full_library": True}, {"current_paper": True, "full_library": True}):
        assert companion_passages(text, hits, **scope) == hits
    for query in (_METHOD, _METHOD + _TAIL[0], "按顺序" + text, "提取原文" + text):
        assert companion_passages(query, hits, current_paper=True) == hits
