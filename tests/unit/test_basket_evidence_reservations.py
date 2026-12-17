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


def _two_targets():
    parts = question_parts(
        "Compare the Daylight learning rate in pretraining and fine-tuning. "
        "What datasets did Moonbeam evaluate?"
    )
    assert len(parts) == 2 and parts[1].names
    parts.append(parts[0])
    rows = [
        {"text": text, "meta": {"source_path": path, "chunk_id": str(i)}} for i, (path, text) in enumerate([
            ("a.md", "Additional experiments for Daylight."),
            ("b.md", "Moonbeam evaluated the three sensor datasets."),
            ("a.md", "For fine-tuning, the learning rate was 0.012."),
            ("b.md", "These datasets are small."),
            ("a.md", "We used three test datasets."),
            ("b.md", "A benchmark in the study."),
            ("a.md", "For pretraining, the learning rate was 0.026."),
        ])
    ]
    slots = {"a.md": (0, 3), "b.md": (1, 3)}
    hints = [{"a.md": 8, "b.md": 0}, {"a.md": 0, "b.md": 7}, {"a.md": 8, "b.md": 0}]
    scores = [[12, 0, 0], [0, 12, 0], [18, 1, 0], [0, 5, 0], [2, 4, 0], [0, 4, 0], [11, 0, 11]]
    return parts, rows, scores, slots, hints


@pytest.mark.parametrize("conflict", ["", "tie", "named", "missing", "weak", "strong", "prior"])
def test_weak_overlap_does_not_reserve_space_for_a_different_named_basket_paper(conflict):
    parts, rows, scores, slots, hints = _two_targets()
    if conflict == "tie":
        hints[1]["c.md"] = 7
    elif conflict == "named":
        rows[4]["text"] = "We used the Moonbeam datasets."
    elif conflict == "missing":
        hints[1].pop("a.md")
    elif conflict == "weak":
        hints[1]["b.md"] = 5
    elif conflict == "strong":
        scores[4][1] = 8
    elif conflict == "prior":
        hints[1]["a.md"] = 2
    order = list(range(7))
    result = reorder(parts, rows, scores, order, 6, slots, hints=hints)
    assert (6 in result[:6]) == (not conflict)
    assert sorted(result) == order


@pytest.mark.parametrize("guard", ["", "outside", "pinned", "weak", "alias", "protected"])
def test_pair_phase_assignments_within_the_existing_two_paper_basket_quota(guard):
    from kb.evidence_phase_assignments import lead_with_phases

    _, rows, scores, slots, _ = _two_targets()
    order = [0, 1, 2, 3, 6, 5, 4]
    pinned = {1}
    if guard == "outside":
        order[4], order[-1] = order[-1], order[4]
    elif guard == "pinned":
        pinned.add(0)
    elif guard == "weak":
        scores[6][-1] = 4
    elif guard == "alias":
        slots["c.md"] = slots["a.md"]
        rows[6]["meta"]["source_path"] = "c.md"
    elif guard == "protected":
        rows[0]["meta"]["evidence_ready"] = False
    before = order.copy()
    lead_with_phases(rows, order, [v[0] for v in scores], [v[-1] for v in scores], 6, slots, pinned)
    assert order == (before if guard else [2, 1, 6, 3, 0, 5, 4])


@pytest.mark.parametrize("target_last", [False, True])
@pytest.mark.parametrize("other_setting", [False, True])
def test_each_winner_can_only_transfer_the_lexical_match_for_its_own_part(target_last, other_setting):
    parts = question_parts("What batch size did Arrow use? What learning rate did Snowcap use?")
    rows = [
        {"text": "We describe the optimizer.", "meta": {"source_path": "snow.md"}},
        {"text": "The batch size for Arrow.", "meta": {"source_path": "snow.md"}},
        {"text": "Arrow used a batch size of 64.", "meta": {"source_path": "arrow.md"}},
    ]
    if other_setting:
        rows[1]["text"] = "Details are given below."
        for row in rows[1:]:
            row["text"] += " See also the Snowcap learning rate."
    scores = [[0, 15], [5, 2], [12, 1]]
    hints = [{"arrow.md": 7, "snow.md": 0}, {"arrow.md": 0, "snow.md": 7}]
    if target_last:
        parts.reverse()
        hints.reverse()
        scores = [pair[::-1] for pair in scores]
    order = [0, 1, 2]
    result = reorder(parts, rows, scores, order, 2, {}, hints=hints)
    # An Arrow passage cannot replace the only full match for Snowcap,
    # even if both settings are mentioned there.
    assert result == (order if other_setting else [0, 2, 1])
