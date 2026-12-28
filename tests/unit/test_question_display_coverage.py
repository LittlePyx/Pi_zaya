"""A complete question gets a single citation preference, regardless of comma splits."""
from __future__ import annotations

from copy import deepcopy
from itertools import permutations

import pytest

from kb.evidence_method_display import prefer_visible_method
from kb.question_display_coverage import reserve_question_displays

_QUESTIONS = ("对 Atlas 特征，注意力模块如何结合空间信息？", "学习率是多少？", "训练批量大小是多少？")
_NAMED = "We exploit a feature attention module for Atlas to combine spatial information."
_SIZE = "We use patches of spatial size 24 × 24 and consider 6 × 6 views during training."
_SYMBOLS = "The three weights, kre, kgr and khr, are introduced to balance the three loss terms, respectively."


def _hits(*extra):
    texts = ("The baseline results were obtained from the complete system.",
             "The learning rate was set to 0.002 for all experiments.",
             "We train with a batch size of 16 for every experiment.",
             "The remaining details of the experiments are in the appendix.", *extra)
    return [{"text": text, "score": 0.1, "meta": {
        "source_path": "paper.md", "page_start": i, "page_end": i, "local_evidence_excerpt": text,
    }} for i, text in enumerate(texts, 1)]


def _order(hits, questions=_QUESTIONS, *, full=False):
    chosen = list(enumerate(hits[:4], 1))
    before = deepcopy(hits)
    fn = prefer_visible_method if full else reserve_question_displays
    result = fn("".join(questions), hits, chosen, lambda h: h["meta"]["local_evidence_excerpt"].rstrip("."))
    assert before == hits and chosen == list(enumerate(hits[:4], 1))
    assert len(result) == 4 and all(h is hits[i-1] for i, h in result)
    return [i for i, h in result]


def test_full_question_keeps_its_subject_and_original_reference_index():
    for order in permutations(_QUESTIONS):
        assert _order(_hits(_NAMED.replace("Atlas", "Beta"), _NAMED), order, full=True) == [1, 2, 3, 6]


def test_paired_answers_require_both_values_or_all_variables_in_one_sentence():
    sizes = ("在训练时，图块和视图尺寸分别是多少？", *_QUESTIONS[1:])
    weights = ("三个权重 kre、kgr 和 khr 分别针对什么目标？", *_QUESTIONS[1:])
    assert _order(_hits(_SIZE), sizes) == [1, 2, 3, 5]
    assert _order(_hits(_SIZE.replace("6 × 6", "several")), sizes) == [1, 2, 3, 4]
    assert _order(_hits(_SYMBOLS), weights) == [1, 2, 3, 5]
    assert _order(_hits(_SYMBOLS.replace("kgr", "kxr")), weights) == [1, 2, 3, 4]


@pytest.mark.parametrize("other", [
    _NAMED.replace("Atlas", "Atlas-X"), _NAMED.replace("We exploit", "We may exploit"),
    _NAMED.replace("We exploit", "Previous studies found that we exploit"), _NAMED.rstrip("."),
    "Atlas is the baseline system. " + _NAMED.replace("Atlas", "Delta"),
])
def test_no_inference_from_another_subject_or_incomplete_claim(other):
    assert _order(_hits(other)) == [1, 2, 3, 4]


@pytest.mark.parametrize("change", [
    {"source_path": "other.md"}, {"page_end": 9}, {"excerpt_right_clipped": True},
    {"local_table_row": True}, {"evidence_ready": False},
])
def test_scope_and_fixed_targets_take_precedence(change):
    hits = _hits(_NAMED)
    hits[-1]["meta"].update(change)
    assert _order(hits, full=True) == [1, 2, 3, 4]


def test_no_displacement_of_measurements_or_ordered_answers():
    hits = _hits(_NAMED)
    hits[-2]["text"] = hits[-2]["meta"]["local_evidence_excerpt"] = "Other measurements reached 18 dB."
    assert _order(hits) == [1, 2, 3, 4]
    assert _order(_hits(_NAMED), ("按顺序" + _QUESTIONS[0], *_QUESTIONS[1:])) == [1, 2, 3, 4]
