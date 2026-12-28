"""Whole-question previews keep direct answers in the original page and hit."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.agent.question_preview import question_previews
from kb.excerpt_boundaries import ELLIPSIS, displayed_excerpt

_ROLES = "前向和后向特征图像分别充当什么角色？"
_GRID = "生成图像时像素如何采样，输出图像分辨率是多少？"
_METRICS = "作者用哪两个指标比较输出图像质量？"
_METHOD = "The forward feature image serves as input and the backward feature image acts as context."
_OUTPUT = "We generate the output image by sampling pixels at 160 × 90 resolution."
_SCORES = "We report two metrics of output image quality: precision [2] and recall [3]."
_OLD = "We describe our approach in the following section."


def _hit(text, chunk="1"):
    return {"score": 0.5, "text": _OLD + " " + text, "meta": {
        "source_path": "paper.md", "chunk_id": chunk, "page_start": 3, "page_end": 3,
        "local_evidence_excerpt": _OLD,
    }}


@pytest.mark.parametrize("gap", [" ", " Evaluation Measures. "])
def test_pair_bound_to_original_source_in_every_order(gap):
    pair = _OUTPUT + gap + _SCORES
    hits = [_hit(pair), _hit(_METHOD, "2")]
    before = deepcopy(hits)
    for order in permutations([_ROLES, _GRID, _METRICS]):
        after = question_previews("".join(order), hits)
        assert hits == before and len(after) == 2
        meta = after[0]["meta"]
        assert meta["local_evidence_excerpt"] == pair
        assert displayed_excerpt(pair, meta) == _OUTPUT + (ELLIPSIS if gap.strip() else " ") + _SCORES
        assert after[0] == {**hits[0], "meta": meta}
        assert after[1] == {**hits[1], "meta": {**hits[1]["meta"], "local_evidence_excerpt": _METHOD}}


@pytest.mark.parametrize("text", [
    _METHOD.replace("backward", "forward"),
    _METHOD.replace("acts as", "provides"),
    _OUTPUT.replace("We generate", "We may generate"),
    _OUTPUT.replace("We generate", "We do not generate"),
    _OUTPUT.replace("We generate", "We record"),
    _SCORES.replace("two", "three"),
    _SCORES.replace(": precision [2] and recall [3]", " in additional experiments"),
    _OUTPUT + " " + _OUTPUT.replace("160", "240"),
    _OUTPUT + " Training. " + _SCORES,
    _OUTPUT + " Correction. " + _SCORES,
    _OUTPUT + " Baseline Model. " + _SCORES,
    _OUTPUT + " Earlier Experiments. " + _SCORES,
    _OUTPUT + " Ablation Study. " + _SCORES,
    _OUTPUT + " Synthetic Data. " + _SCORES,
    "We generate an output image from input pixels at 960 × 540 resolution.",
    "We generate the output image from raw pixels of 800 × 600 resolution.",
    "We report two metrics of output image quality: precision and recall are unavailable.",
    "We report two metrics of output image quality: see sections 2 and 3.",
    _OUTPUT + " We report a different experiment. " + _SCORES,
    _OUTPUT + "\n<!-- kb_page: 4 -->\n" + _SCORES,
])
def test_reject_incomplete_ambiguous_or_unsafe_matches(text):
    hits = [_hit(text)]
    assert question_previews(_ROLES + _GRID + _METRICS, hits) == hits


def test_name_must_be_bound_to_same_sentence():
    hits = [_hit("Our first dataset is named Zenith. " + _OUTPUT)]
    assert question_previews(_ROLES + "在 Zenith 上" + _GRID + _METRICS, hits) == hits


@pytest.mark.parametrize("shown", [
    "We use Atlas for 240 epochs before the main experiments.",
    "We do not recommend resizing images before evaluation.",
])
def test_keep_named_numeric_or_negative_statement(shown):
    hit = _hit(_OUTPUT)
    hit["text"] = hit["text"].replace(_OLD, shown)
    hit["meta"]["local_evidence_excerpt"] = shown
    assert question_previews("Atlas 用于哪个阶段？" + _GRID + _METRICS, [hit]) == [hit]


def test_role_answer_survives_display_beside_numerical_evidence():
    from kb.question_display_coverage import reserve_question_displays

    snippets = [_OLD, _OUTPUT, _SCORES, "We introduce the organization of the following chapters.", _METHOD]
    hits = [_hit(sentence, str(i)) for i, sentence in enumerate(snippets)]
    for hit, sentence in zip(hits, snippets):
        hit["meta"]["local_evidence_excerpt"] = sentence
    initial = list(enumerate(hits[:4], 1))
    for order in permutations([_ROLES, _GRID, _METRICS]):
        shown = reserve_question_displays(
            "".join(order), hits, initial, lambda h: h["meta"]["local_evidence_excerpt"],
        )
        assert [i for i, _ in shown] == [1, 2, 3, 5]
