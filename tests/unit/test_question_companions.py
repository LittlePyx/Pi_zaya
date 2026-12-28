"""Preserve the only directly answering sentence during companion selection."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.companion_passages import companion_passages, visible_companions
from kb.agent.question_display import direct_excerpt

_PARTS = ("训练使用什么优化器和学习率？", "实验使用哪款 GPU？", "为了在边缘层面监督采样结果，作者对结构图像做什么变换？")
_METHOD = "We perform the gradient transform on the structural image to supervise the sampling results at the edge level."
_SETUP = "The learning rate is set to 0.004 with the AdamW optimizer."
_DEVICE = "All experiments were conducted on a single T400 GPU with 16 GB of memory."
_OTHER = "The experimental setup is described in the following sections."


def _hit(i, quote, extra=""):
    return {"text": quote + extra, "score": 1.0 / i, "meta": {
        "source_path": "study.md", "chunk_id": str(i), "page_start": i, "page_end": i,
        "local_evidence_excerpt": quote,
    }}


def test_unique_method_survives_candidate_and_visible_companions():
    hits = [_hit(1, _SETUP, " " + _DEVICE), _hit(2, _OTHER), _hit(3, _OTHER), _hit(4, _METHOD)]
    before = deepcopy(hits)
    for order in permutations(_PARTS):
        prompt = "".join(order)
        assert direct_excerpt(prompt, hits[3])
        paired = companion_passages(prompt, hits, current_paper=True)
        assert paired[3] == hits[3]
        assert paired[2]["meta"]["local_evidence_excerpt"] == _DEVICE
        chosen = [(i + 1, paired[i]) for i in (0, 1, 3)]
        final = visible_companions(prompt, paired, chosen, current_paper=True)
        assert {n for n, _ in final} == {1, 3, 4}
    assert hits == before


def test_only_real_surviving_sibling_counts_as_a_second_answer():
    q = "".join(_PARTS)
    h = _hit(3, _METHOD)
    assert not direct_excerpt(q, h, [_hit(4, _METHOD)])
    other = _hit(4, _METHOD)
    other["meta"]["source_path"] = "other.md"
    assert direct_excerpt(q, h, [other])
    assert direct_excerpt(q, h, [_hit(4, _OTHER, " " + _METHOD)])


@pytest.mark.parametrize("change", [
    {"excerpt_right_clipped": True}, {"page_end": 5}, {"local_evidence_excerpt": _OTHER},
])
def test_unbound_preview_cannot_lock_a_slot(change):
    h = _hit(3, _METHOD)
    h["meta"].update(change)
    assert not direct_excerpt("".join(_PARTS), h)
