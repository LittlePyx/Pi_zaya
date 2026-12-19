"""A method match must be local to the statement, its subject and the selected paper."""
from __future__ import annotations

from copy import deepcopy

import pytest

from kb.chinese_method_evidence import method_targets, prioritize_method_claim
from kb.evidence_method_display import prefer_visible_method

QUERY = "Iris 如何融合颜色和纹理？初始学习率是多少？使用哪些评价指标？"
CLAIM = "We design Iris to combine color and texture across several scales."


def _hit(i, sentence):
    return {"id": str(i), "text": sentence, "score": 0.05, "meta": {
        "source_path": "study.md", "chunk_id": str(i), "page_start": i, "page_end": i,
        "local_evidence_excerpt": sentence,
    }}


def _rows():
    return [_hit(n, text) for n, text in enumerate([
        "We report the indicators in the appendix.", "The initial learning rate was set to 0.001.",
        "The quality metrics are MAE and RMSE.", "We provide the full description below.",
        "An overview of the design follows.", "The results are described below.", CLAIM,
    ], 1)]


@pytest.mark.parametrize("sentence", [
    "We design IrisXL to combine color with texture.",
    "We design Iris for infrared images. Color and texture are restored later.",
    "Future work will explore how we design Iris to exploit color.",
    "We design Iris without any use of color or texture.",
    "We design a color and texture encoder for Rose.",
    "We propose Iris for the control task instead.",
    "We design Iris to combine color and texture across several scales",
])
def test_method_requires_complete_statement_and_correct_subject(sentence):
    target, = method_targets(QUERY)
    assert target.score(CLAIM) > 0
    assert target.score(sentence) == 0


def test_method_slot_keeps_other_answer_leaders_and_identity():
    rows = _rows()
    before = deepcopy(rows)
    scores = [[1, 1, 1], [1, 9, 0], [0, 1, 9], [0, 0, 0], [2, 0, 0], [1, 1, 0], [3, 0, 0]]
    order = list(range(len(rows)))
    result = prioritize_method_claim(QUERY, rows, order, 6, scores)
    assert result[0] == 0 and {1, 2, 6} <= set(result[:6])
    assert sorted(result) == order and rows == before
    for change in ({"page_end": 8}, {"evidence_ready": False}, {"structured_kind": "table"}):
        altered = deepcopy(rows)
        altered[-1]["meta"].update(change)
        assert prioritize_method_claim(QUERY, altered, order, 6, scores) == order


def test_method_in_visible_slots_is_attested_even_when_ui_omits_last_period():
    rows = [*_rows()[:4], _rows()[-1]]
    shown = list(enumerate(rows[:4], 1))

    def preview(hit):
        return hit["meta"]["local_evidence_excerpt"].rstrip(".")

    assert [i for i, _ in prefer_visible_method(QUERY, rows, shown, preview)] == [1, 2, 3, 5]
    for changes in ({"excerpt_right_clipped": True}, {"source_path": "second.md"}, {"local_table_row": True},
                    {"local_evidence_excerpt": CLAIM.replace("several", "three")}, {"page_end": 8}):
        altered = deepcopy(rows)
        altered[-1]["meta"].update(changes)
        assert prefer_visible_method(QUERY, altered, shown, preview) == shown
