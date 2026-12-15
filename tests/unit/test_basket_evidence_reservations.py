from __future__ import annotations

import pytest

from kb.evidence_priorities import reorder
from kb.evidence_questions import question_parts
from kb.evidence_rank_slots import basket_slots


def _case():
    # Three places per paper. In the second paper the lead and two
    # provisional answers leave no unreserved place for the second question.
    parts = question_parts(
        "How is station RX320 calibrated? How large is the calibration sample? "
        "Which statistics were recorded during validation?"
    )
    rows = [
        {"text": f"passage {i}", "meta": {"source_path": path, "chunk_id": str(i)}}
        for i, path in enumerate(["b.md", "a.md", "b.md", "b.md", "a.md", "a.md", "b.md"])
    ]
    scores = [[0, 0, 0], [13, 0, 0], [4, 1, 3], [3, 2, 5], [4, 0, 1], [0, 0, 9], [6, 10, 6]]
    slots = basket_slots([[r for r in rows if r["meta"]["source_path"] == path] for path in ("a.md", "b.md")], 6)
    assert len(parts) == 3
    return parts, rows, scores, list(range(7)), slots


def test_stronger_passage_in_same_paper_can_take_one_reserved_place():
    parts, rows, scores, order, slots = _case()
    ranked = reorder(parts, rows, scores, order, 6, slots)
    assert ranked[0] == 0 and sorted(ranked) == order
    assert set(ranked[:6]) == {0, 1, 3, 4, 5, 6}
    assert order == list(range(7))
    assert 2 in reorder(parts, rows, scores, order, 6, {})[:6]


@pytest.mark.parametrize("replacement", [[4, 10, 5], [3, 10, 2], [8, 10, 2], [2, 10, 8]])
def test_a_tie_on_the_reserved_question_or_a_loss_on_another_keeps_the_slot(replacement):
    parts, rows, scores, order, slots = _case()
    scores[6] = replacement
    assert reorder(parts, rows, scores, order, 6, slots) == order


@pytest.mark.parametrize("reason", ["identifier", "condition", "alias", "protected", "unrelated"])
def test_score_advantage_cannot_override_existing_source_or_literal_guards(reason):
    parts, rows, scores, order, slots = _case()
    scores[3][2] = 6  # Only row 2 is strictly weaker on its reserved question.
    if reason == "identifier":
        rows[2]["text"] = "This is the only place where station RX320 is identified."
    elif reason == "condition":
        rows[2]["text"] = "We report statistics. All samples were recorded during validation."
    elif reason == "alias":
        rows[6]["meta"]["source_path"] = "other.md"
        slots["other.md"] = slots["b.md"]
    elif reason == "protected":
        scores[2][0] = scores[6][0] = 14
    else:
        rows[6]["meta"]["source_path"] = "other.md"
    assert reorder(parts, rows, scores, order, 6, slots) == order
