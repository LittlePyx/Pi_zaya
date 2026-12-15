"""The comparison scores actual displayed text, preserving the original source slot."""
from __future__ import annotations

import pytest

from tools.research_qa.visible_evidence_control import LocalTurn, sentence_goals, sentence_scores, visible_fragments

_A = "The maximum gain changed by −0.745 dB at 32 MHz in test A."
_B = "The minimum gain changed by +2.530 dB in the second test."


def _hit(slot: str, passage: str) -> dict:
    return dict(id="store/" + slot, text=passage, meta={
        "source_path": "atlas.md", "chunk_id": slot, "local_evidence_excerpt": passage,
        "page_start": 12, "page_end": 12,
    })


def _turn(answer, hits=None):
    return LocalTurn.read({
        "agent_trace": {"status": "done"}, "hits": hits or [_hit("a", _A), _hit("b", _B)], "answer": answer,
    }, "atlas.md")


def test_only_the_same_annotator_and_original_paragraph_can_supply_a_sentence():
    rows = [{"id": "a", "text": _A + " " + _B}, {"id": "b", "text": _B}]
    questions = [{"question_id": 12, "answers": [
        {"answer": {"evidence": [_B], "highlighted_evidence": [_A]}},
        {"answer": {"evidence": [_A + " " + _B], "highlighted_evidence": ["in test A.", _B]}},
    ]}]
    assert sentence_goals(rows, questions, [(12, "unused", {"a", "b"})]) == [{"a": {_B}}]


def test_candidate_preview_and_shown_are_independent_and_never_cross_a_gap_or_source():
    goals = [{"a": {_A}}, {"b": {_B}}]
    text = _B[:-1]  # The actual renderer moves the terminal full stop after the citation.
    for s in [text, text.replace("changed by", "changed   by")]:
        turn = _turn(f"- **{_A}** (page 12) — {s} [2].")
        assert turn.paragraph_scores([{"a"}, {"b"}]) == {"found": [1, 1], "shown": [0, 1]}
        assert sentence_scores(turn, goals) == {
            "eligible": [1, 1], "found": [1, 1], "preview": [1, 1], "shown": [0, 1],
        }
        assert sentence_scores(turn, [{}, {"b": {_B[:-1] + " ."}}])["shown"] == [0, 1]
    for s in [_B, _A.lower(), _A.replace("−", "+"), _A.replace("32", "320"), _A.replace("changed", "[…]")]:
        assert sentence_scores(_turn(f"- {s} [1]."), goals)["shown"] == [0, 0]
    assert visible_fragments("before […] after") == ["before", "after"]


@pytest.mark.parametrize("answer", [
    "- unbound", "- bad [0].", "- bad [3].", "- same [2].\n- twice [2].", "- **T** (page 11) — wrong [1].",
])
def test_reject_invalid_or_duplicate_citations(answer):
    with pytest.raises(ValueError):
        _turn(answer)


def test_budget_and_scope_are_checked_before_scoring():
    with pytest.raises(ValueError):
        _turn("", [_hit(str(i), "a") for i in range(7)])
    with pytest.raises(ValueError):
        _turn("\n".join(f"- x [{i}]." for i in range(1, 6)), [_hit(str(i), "x") for i in range(5)])
    wrong = _hit("a", _A)
    wrong["meta"]["source_path"] = "other.md"
    with pytest.raises(ValueError):
        _turn("", [wrong])
